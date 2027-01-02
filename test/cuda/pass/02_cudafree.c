// RUN: %cuda-c-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | %filecheck %s \
// RUN:   --implicit-check-not='call void @__typeart_free_gpu'

// REQUIRES: cuda

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @cudaFree({{(ptr|i8\*)}} {{.*}}[[CU_POINTER:%[0-9a-z_.]+]])
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu({{(ptr|i8\*)}} [[CU_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @cudaFreeHost({{(ptr|i8\*)}} {{.*}}[[CU_POINTER:%[0-9a-z_.]+]])
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu({{(ptr|i8\*)}} [[CU_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

// CHECK: [[RET:%[0-9a-z_.]+]] = call {{.*}}i32 @cudaFreeAsync({{(ptr|i8\*)}} {{.*}}[[CU_POINTER:%[0-9a-z_.]+]],
// CHECK-NEXT: [[SUCCESS:%[0-9a-z_.]+]] = icmp eq i32 [[RET]], 0
// CHECK-NEXT: br i1 [[SUCCESS]], label %[[THEN:[0-9a-z_.]+]], label %[[CONT:[0-9a-z_.]+]]
// CHECK: {{^}}[[THEN]]:
// CHECK-NEXT: call void @__typeart_free_gpu({{(ptr|i8\*)}} [[CU_POINTER]])
// CHECK-NEXT: br label %[[CONT]]
// CHECK: {{^}}[[CONT]]:

int main() {
  float* d_x;

  cudaFree(d_x);

  cudaFreeHost(d_x);

  cudaStream_t stream;
  cudaFreeAsync(d_x, stream);

  return 0;
}
