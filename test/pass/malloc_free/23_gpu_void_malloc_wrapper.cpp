// TypeART library
//
// Copyright (c) 2017-2026 TypeART Authors
// Distributed under the BSD 3-Clause license.
// (See accompanying file LICENSE.txt or copy at
// https://opensource.org/licenses/BSD-3-Clause)
//
// Project home: https://github.com/tudasc/TypeART
//
// SPDX-License-Identifier: BSD-3-Clause
//

// clang-format off
// RUN: %cpp-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | \
// RUN:   %filecheck %s --implicit-check-not='call void @__typeart_alloc'
// RUN: %cpp-to-llvm %s | %opt -passes=mem2reg | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | \
// RUN:   %filecheck %s --implicit-check-not='call void @__typeart_alloc'
// RUN: %cpp-to-llvm %s | env TYPEART_GPU=0 %apply-typeart -S 2>&1 | %filecheck %s --check-prefix=DISABLED
// DISABLED-NOT: call void @__typeart_alloc
// DISABLED-NOT: call void @__typeart_free_gpu
// REQUIRES: dimeta
// clang-format on

#include <cstddef>

struct Pool;
struct Stream;
struct Guard {
  ~Guard();
};

extern "C" int hipMalloc(void**, std::size_t);
extern "C" int hipMallocManaged(void**, std::size_t, unsigned);
extern "C" int hipHostMalloc(void**, std::size_t, unsigned);
extern "C" int hipHostAlloc(void**, std::size_t, unsigned);
extern "C" int hipHostFree(void*);
extern "C" int hipExtMallocWithFlags(void**, std::size_t, unsigned);
extern "C" int hipMemAllocHost(void**, std::size_t);
extern "C" int hipMallocFromPoolAsync(void**, std::size_t, Pool*, Stream*);
extern "C" int cudaMalloc(void**, std::size_t);
extern "C" int cudaHostAlloc(void**, std::size_t, unsigned);
extern "C" int cudaMallocManaged(void**, std::size_t, unsigned);
extern "C" int cudaMallocFromPoolAsync(void**, std::size_t, Pool*, Stream*);
extern "C" int cudaMallocAsync_ptsz(void**, std::size_t, Stream*);
extern "C" int cudaMallocFromPoolAsync_ptsz(void**, std::size_t, Pool*, Stream*);
extern "C" int cudaFreeAsync_ptsz(void*, Stream*);

template <class T>
static inline int hipHostMalloc(T** ptr, std::size_t size, unsigned flags = 0) {
  return hipHostMalloc(reinterpret_cast<void**>(ptr), size, flags);
}

// Fallback cases: non-pure body (modifies size) and escaped wrapper address.
template <class T>
static inline int hipMalloc(T** ptr, std::size_t size) {
  size += 8;
  return hipMalloc(reinterpret_cast<void**>(ptr), size);
}

template <class T>
static inline int hipMallocManaged(T** ptr, std::size_t size, unsigned flags = 1) {
  return hipMallocManaged(reinterpret_cast<void**>(ptr), size, flags);
}

template <class T>
static inline int hipHostAlloc(T** ptr, std::size_t size, unsigned flags = 0) {
  return hipHostAlloc(reinterpret_cast<void**>(ptr), size, flags);
}

static inline int hipMallocAsync(void** ptr, std::size_t size, Pool* pool, Stream* stream) {
  return hipMallocFromPoolAsync(ptr, size, pool, stream);
}

template <class T>
static inline int cudaMalloc(T** ptr, std::size_t size) {
  return cudaMalloc(reinterpret_cast<void**>(ptr), size);
}

// CUDA's template forwards through the three-argument overload to cudaHostAlloc.
static inline int cudaMallocHost(void** ptr, std::size_t size, unsigned flags) {
  return cudaHostAlloc(ptr, size, flags);
}

template <class T>
static inline int cudaMallocHost(T** ptr, std::size_t size, unsigned flags = 0) {
  return cudaMallocHost(static_cast<void**>(static_cast<void*>(ptr)), size, flags);
}

template <class T>
static inline int cudaMallocManaged(T** ptr, std::size_t size, unsigned flags = 1) {
  return cudaMallocManaged(static_cast<void**>(static_cast<void*>(ptr)), size, flags);
}

static inline int cudaMallocAsync(void** ptr, std::size_t size, Pool* pool, Stream* stream) {
  return cudaMallocFromPoolAsync(ptr, size, pool, stream);
}

// CHECK-LABEL: define {{.*}}@alloc_with_hip(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 16)
// CHECK: call {{.*}}i32 @hipHostFree(
// CHECK: call void @__typeart_free_gpu(
// CHECK: ret void
extern "C" void alloc_with_hip() {
  double* buffer = nullptr;
  hipHostMalloc(reinterpret_cast<void**>(&buffer), 16 * sizeof(double));
  hipHostFree(buffer);
}

// A C++ RAII caller emits an invoke; forwarding must still apply to all callers.
// CHECK-LABEL: define {{.*}}@alloc_with_raii_invoke(
// CHECK: invoke {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 12)
extern "C" void alloc_with_raii_invoke() {
  Guard g;
  float* buffer = nullptr;
  hipHostMalloc(reinterpret_cast<void**>(&buffer), 12 * sizeof(float));
}

// CHECK-LABEL: define {{.*}}@alloc_pointer_elements(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 1, i64 10)
extern "C" int alloc_pointer_elements() {
  double** buffer = nullptr;
  return hipHostMalloc(reinterpret_cast<void**>(&buffer), 10 * sizeof(double*));
}

// CHECK-LABEL: define {{.*}}@alloc_hip_host_overloads(
// CHECK: call {{.*}}i32 @{{.*}}hipHostAllocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 3)
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 5)
extern "C" void alloc_hip_host_overloads() {
  double* default_flags = nullptr;
  float* explicit_flags = nullptr;
  hipHostAlloc(reinterpret_cast<void**>(&default_flags), 3 * sizeof(double));
  hipHostAlloc(reinterpret_cast<void**>(&explicit_flags), 5 * sizeof(float), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_from_pool(
// CHECK: call {{.*}}i32 @{{.*}}hipMallocAsyncPPv
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 7)
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocAsyncPPv
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 11)
extern "C" void alloc_from_pool(Pool* pool, Stream* stream) {
  double* hip_buffer = nullptr;
  float* cuda_buffer = nullptr;
  hipMallocAsync(reinterpret_cast<void**>(&hip_buffer), 7 * sizeof(double), pool, stream);
  cudaMallocAsync(reinterpret_cast<void**>(&cuda_buffer), 11 * sizeof(float), pool, stream);
}

// CHECK-LABEL: define {{.*}}@alloc_cuda_wrappers(
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 20)
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocManagedIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 19)
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocHostIdE
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocHostIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 13)
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocHostPPv
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 17)
// CHECK-LABEL: define internal {{.*}}cudaMallocHostIdE
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocHostPPv{{[^\(]*}}({{.*}}, i64{{( noundef)?}} [[BYTES:%[a-zA-Z0-9._]+]],
// CHECK: [[COUNT:%[a-zA-Z0-9._]+]] = udiv i64 [[BYTES]], 8
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 [[COUNT]])
extern "C" void alloc_cuda_wrappers() {
  float* dev         = nullptr;
  float* managed     = nullptr;
  double* typed_host = nullptr;
  float* void_host   = nullptr;
  double* plain_host = nullptr;
  cudaMalloc<void>(reinterpret_cast<void**>(&dev), 20 * sizeof(float));
  cudaMallocManaged<void>(reinterpret_cast<void**>(&managed), 19 * sizeof(float));
  cudaMallocHost(&typed_host, 3 * sizeof(double));
  cudaMallocHost<void>(reinterpret_cast<void**>(&void_host), 13 * sizeof(float));
  cudaMallocHost(reinterpret_cast<void**>(&plain_host), 17 * sizeof(double), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_typed_hip(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIdE
// CHECK: ret i32
// CHECK-LABEL: define internal {{.*}}hipHostMallocIdE
// CHECK: call {{.*}}i32 @hipHostMalloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64
extern "C" int alloc_typed_hip() {
  double* buffer = nullptr;
  return hipHostMalloc(&buffer, sizeof(double));
}

// CHECK-LABEL: define {{.*}}@alloc_and_free_direct(
// CHECK: call {{.*}}i32 @hipExtMallocWithFlags(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 23)
// CHECK: call {{.*}}i32 @hipMemAllocHost(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 29)
// CHECK: call {{.*}}i32 @cudaMallocAsync_ptsz(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 31)
// CHECK: call {{.*}}i32 @cudaMallocFromPoolAsync_ptsz(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 37)
// CHECK: call {{.*}}i32 @cudaFreeAsync_ptsz(
// CHECK: call void @__typeart_free_gpu(
extern "C" void alloc_and_free_direct(Pool* pool, Stream* stream) {
  double* hip_ext    = nullptr;
  float* hip_host    = nullptr;
  double* cuda_async = nullptr;
  float* cuda_pool   = nullptr;
  hipExtMallocWithFlags(reinterpret_cast<void**>(&hip_ext), 23 * sizeof(double), 0);
  hipMemAllocHost(reinterpret_cast<void**>(&hip_host), 29 * sizeof(float));
  cudaMallocAsync_ptsz(reinterpret_cast<void**>(&cuda_async), 31 * sizeof(double), stream);
  cudaMallocFromPoolAsync_ptsz(reinterpret_cast<void**>(&cuda_pool), 37 * sizeof(float), pool, stream);
  cudaFreeAsync_ptsz(cuda_async, stream);
}

// Offset pointers passed to C/GPU free must not be treated as C++ array-cookie GEPs.
// CHECK-LABEL: define {{.*}}@free_offset_pointer(
// CHECK: getelementptr
// CHECK: call {{.*}}i32 @hipHostFree({{(ptr|i8\*)}} {{.*}}[[PTR:%[0-9a-z_.]+]])
// CHECK: call void @__typeart_free_gpu({{(ptr|i8\*)}} [[PTR]])
extern "C" int free_offset_pointer(float* interior) {
  return hipHostFree(interior - 1);
}

// Fallback: wrapper modifies size, so callback stays inside the wrapper.
// CHECK-LABEL: define {{.*}}@alloc_fallback_modified_size(
// CHECK: call {{.*}}i32 @{{.*}}hipMallocIvE
// CHECK: ret i32
// CHECK-LABEL: define internal {{.*}}hipMallocIvE
// CHECK: call {{.*}}i32 @hipMalloc(
// CHECK-NOT: ret i32
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 3, i64
// CHECK: ret i32
extern "C" int alloc_fallback_modified_size() {
  double* buffer = nullptr;
  return hipMalloc<void>(reinterpret_cast<void**>(&buffer), 16 * sizeof(double));
}

// Fallback: wrapper address escapes, so callback stays inside the wrapper.
// CHECK-LABEL: define {{.*}}@alloc_fallback_escaped_wrapper(
// CHECK: call {{.*}}i32 @{{.*}}hipMallocManagedIvE
// CHECK: ret i32
// CHECK-LABEL: define internal {{.*}}hipMallocManagedIvE
// CHECK: call {{.*}}i32 @hipMallocManaged(
// CHECK-NOT: ret i32
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 3, i64
// CHECK: ret i32
extern "C" int alloc_fallback_escaped_wrapper() {
  float* buffer = nullptr;
  return hipMallocManaged<void>(reinterpret_cast<void**>(&buffer), 12 * sizeof(float));
}

auto escaped_hip_managed = &hipMallocManaged<void>;
