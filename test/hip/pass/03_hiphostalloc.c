// RUN: %hip-cpp-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s

// REQUIRES: hip && !llvm-14

// CHECK: [[RET:%[0-9a-z_]+]] = call i32 @hipHostMalloc(ptr {{.*}}[[HIP_POINTER:%[_0-9a-z]+]],
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[LABEL:[0-9a-z_.]+]], label %[[SKIP:[0-9a-z_.]+]]
// CHECK: [[LABEL]]:
// CHECK-NEXT: [[HIP_PTR:%[0-9a-z_]+]] = load ptr, ptr [[HIP_POINTER]]
// CHECK-NEXT: call void @__typeart_alloc_gpu(ptr {{.*}}[[HIP_PTR]],

#include <hip/hip_runtime.h>
int main() {
  const int N = 20;
  float* d_x;

  hipHostMalloc((void**)&d_x, N * sizeof(float), hipHostMallocDefault);

  return 0;
}

// CHECK-LABEL: define {{.*}}host_malloc_void_wrapper
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 24, i64 16)
// CHECK-LABEL: define internal {{.*}}hipHostMallocIvE
// CHECK: call {{.*}}i32 @hipHostMalloc(
// CHECK-NOT: @__typeart_alloc_gpu(
// CHECK: ret i32
int host_malloc_void_wrapper() {
  double* h_buf = nullptr;
  return hipHostMalloc(reinterpret_cast<void**>(&h_buf), 16 * sizeof(double));
}
