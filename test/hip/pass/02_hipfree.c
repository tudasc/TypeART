// RUN: %hip-cpp-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s \
// RUN:   --implicit-check-not='call void @__typeart_free_gpu'

// REQUIRES: hip && !llvm-14

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @hipFree(ptr {{.*}}[[HIP_POINTER:%[0-9a-z_.]+]])
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu(ptr [[HIP_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @hipFreeHost(ptr {{.*}}[[HIP_POINTER:%[0-9a-z_.]+]])
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu(ptr [[HIP_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @hipFreeAsync(ptr {{.*}}[[HIP_POINTER:%[0-9a-z_.]+]],
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu(ptr [[HIP_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

#include <hip/hip_runtime.h>
int main() {
  float* d_x;

  hipFree(d_x);

  hipFreeHost(d_x);

  hipStream_t stream;
  hipFreeAsync(d_x, stream);

  return 0;
}
