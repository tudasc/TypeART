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
// REQUIRES: dimeta
// clang-format on

#include <cstddef>

extern "C" int hipHostMalloc(void**, std::size_t, unsigned);
extern "C" int hipHostAlloc(void**, std::size_t, unsigned);

template <class T>
static inline int hipHostMalloc(T** pointer, std::size_t size, unsigned flags = 0) {
  return hipHostMalloc(reinterpret_cast<void**>(pointer), size, flags);
}

struct Holder {
  float* buf;
};

// CHECK-LABEL: define {{.*}}@alloc_through_output(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 13)
extern "C" int alloc_through_output(float** out) {
  return hipHostMalloc(reinterpret_cast<void**>(out), 13 * sizeof(float));
}

// CHECK-LABEL: define {{.*}}@alloc_through_pointer_output(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 1, i64 15)
extern "C" int alloc_through_pointer_output(float*** out) {
  return hipHostMalloc(reinterpret_cast<void**>(out), 15 * sizeof(float*));
}

// CHECK-LABEL: define {{.*}}@alloc_indexed_output(
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 10)
extern "C" int alloc_indexed_output(float** bufs, int i) {
  return hipHostAlloc(reinterpret_cast<void**>(&bufs[i]), 10 * sizeof(float), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_struct_field(
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 9)
extern "C" int alloc_struct_field(Holder* holder) {
  return hipHostAlloc(reinterpret_cast<void**>(&holder->buf), 9 * sizeof(float), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_fixed_array_slot(
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 8)
extern "C" int alloc_fixed_array_slot(int i) {
  float* slots[4] = {};
  return hipHostAlloc(reinterpret_cast<void**>(&slots[i]), 8 * sizeof(float), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_unknown_output(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 3, i64 19)
extern "C" int alloc_unknown_output() {
  extern float* external_buffer;
  return hipHostMalloc(reinterpret_cast<void**>(&external_buffer), 19);
}

// CHECK-LABEL: define {{.*}}@alloc_direct_through_output(
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 17)
extern "C" int alloc_direct_through_output(float** out) {
  return hipHostAlloc(reinterpret_cast<void**>(out), 17 * sizeof(float), 0);
}

// CHECK-LABEL: define {{.*}}@alloc_direct_pointer_elements(
// CHECK: call {{.*}}i32 @hipHostAlloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 1, i64 11)
extern "C" int alloc_direct_pointer_elements() {
  float** buffer = nullptr;
  return hipHostAlloc(reinterpret_cast<void**>(&buffer), 11 * sizeof(float*), 0);
}
