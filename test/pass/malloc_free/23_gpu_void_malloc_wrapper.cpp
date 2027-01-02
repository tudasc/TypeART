// RUN: %cpp-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s
// RUN: %clang-cpp -O0 -g -S -emit-llvm -o - %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s
// RUN: %cpp-to-llvm %s | env TYPEART_GPU=0 %apply-typeart -S 2>&1 | %filecheck %s --check-prefix=DISABLED
// RUN: %cpp-to-llvm -DCHANGE_SIZE %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s --check-prefix=FALLBACK
// RUN: %cpp-to-llvm -DTAKE_ADDRESS %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | \
// RUN:   %filecheck %s --check-prefix=FALLBACK
// REQUIRES: dimeta

#include <cstddef>

extern "C" int hipHostMalloc(void**, std::size_t, unsigned);
extern "C" int hipHostFree(void*);
extern "C" int cudaMalloc(void**, std::size_t);

template <class T>
static inline int hipHostMalloc(T** pointer, std::size_t size, unsigned flags = 0) {
#ifdef CHANGE_SIZE
  size += 8;
#endif
  return hipHostMalloc(reinterpret_cast<void**>(pointer), size, flags);
}

template <class T>
static inline int cudaMalloc(T** pointer, std::size_t size) {
  return cudaMalloc(reinterpret_cast<void**>(pointer), size);
}

// CHECK-LABEL: define {{.*}}@alloc_with_hip(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 16)
// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @hipHostFree({{(ptr|i8\*)}} {{.*}}[[PTR:%[0-9a-z_.]+]])
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu({{(ptr|i8\*)}} [[PTR]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:
// CHECK-NOT: call void @__typeart_free_gpu(
// CHECK: ret void
// CHECK-LABEL: define internal {{.*}}hipHostMallocIvE
// CHECK: call {{.*}}i32 @hipHostMalloc(
// CHECK-NOT: @__typeart_alloc_gpu(
// CHECK: ret i32
// FALLBACK-LABEL: define {{.*}}@alloc_with_hip(
// FALLBACK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// FALLBACK-NOT: @__typeart_alloc_gpu(
// FALLBACK: ret void
// FALLBACK-LABEL: define internal {{.*}}hipHostMallocIvE
// FALLBACK: call {{.*}}i32 @hipHostMalloc(
// FALLBACK: call void @__typeart_alloc_gpu(
extern "C" void alloc_with_hip() {
  double* buffer = nullptr;
  hipHostMalloc(reinterpret_cast<void**>(&buffer), 16 * sizeof(double));
  hipHostFree(buffer);
}

// CHECK-LABEL: define {{.*}}@alloc_with_cuda(
// CHECK: call {{.*}}i32 @{{.*}}cudaMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 23, i64 20)
// CHECK-LABEL: define internal {{.*}}cudaMallocIvE
// CHECK: call {{.*}}i32 @cudaMalloc(
// CHECK-NOT: @__typeart_alloc_gpu(
// CHECK: ret i32
extern "C" int alloc_with_cuda() {
  float* buffer = nullptr;
  return cudaMalloc<void>(reinterpret_cast<void**>(&buffer), 20 * sizeof(float));
}

// CHECK-LABEL: define {{.*}}@alloc_with_typed_hip(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIdE
// CHECK-NOT: @__typeart_alloc_gpu(
// CHECK: ret i32
// CHECK-LABEL: define internal {{.*}}hipHostMallocIdE
// CHECK: call {{.*}}i32 @hipHostMalloc(
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64
extern "C" int alloc_with_typed_hip() {
  double* buffer = nullptr;
  return hipHostMalloc(&buffer, sizeof(double));
}

// CHECK-LABEL: define {{.*}}@alloc_pointer_elements_with_hip(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 1, i64 10)
extern "C" int alloc_pointer_elements_with_hip() {
  double** buffer = nullptr;
  return hipHostMalloc(reinterpret_cast<void**>(&buffer), 10 * sizeof(double*));
}

// DISABLED-LABEL: define {{.*}}@alloc_with_hip(
// DISABLED-NOT: call void @__typeart_alloc_gpu(
// DISABLED-NOT: call void @__typeart_free_gpu(
// DISABLED: ret void
// DISABLED-NOT: call void @__typeart_alloc_gpu(
// DISABLED-NOT: call void @__typeart_free_gpu(

#ifdef TAKE_ADDRESS
auto hip_allocator = &hipHostMalloc<void>;
#endif
