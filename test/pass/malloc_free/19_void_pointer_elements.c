// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart --typeart-stack=true -S 2>&1 | %filecheck %s
// REQUIRES: dimeta
// clang-format on

#include <stdlib.h>

extern void use(void*);

void** test_malloc_void_ptr(void) {
  void** p = malloc(32);
  return p;
}

void** test_realloc_void_ptr(void** p) {
  void** q = realloc(p, 64);
  return q;
}

void** test_calloc_void_ptr(void) {
  void** p = calloc(5, 8);
  return p;
}

void test_stack_void_ptr_array(void) {
  void* arr[4];
  use(arr);
}

// clang-format off
// CHECK-LABEL: define{{.*}} @test_malloc_void_ptr(
// CHECK: [[P1:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} 32)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P1]], i32 30, i64 4)

// CHECK-LABEL: define{{.*}} @test_realloc_void_ptr(
// CHECK: [[P2:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @realloc({{i8\*|ptr}}{{( noundef)?}} {{%[0-9a-z.]+}}, i64{{( noundef)?}} 64)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P2]], i32 30, i64 8)

// CHECK-LABEL: define{{.*}} @test_calloc_void_ptr(
// CHECK: [[P3:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} 5, i64{{( noundef)?}} 8)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P3]], i32 30, i64 5)

// CHECK-LABEL: define{{.*}} @test_stack_void_ptr_array(
// CHECK: [[A:%[0-9a-z.]+]] = alloca [4 x {{i8\*|ptr}}]
// CHECK: call void @__typeart_alloc_stack({{i8\*|ptr}} {{.*}}, i32 30, i64 4)
// clang-format on
