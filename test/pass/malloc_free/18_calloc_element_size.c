// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart -S 2>&1 | %filecheck %s
// REQUIRES: dimeta
// clang-format on

#include <stddef.h>
#include <stdlib.h>

void* test_void_const(void) {
  void* p = calloc(10, 4);
  return p;
}

void* test_void_dyn_one(size_t n) {
  void* p = calloc(n, 1);
  return p;
}

int* test_int_total_bytes(void) {
  int* p = calloc(1, 40);
  return p;
}

int* test_int_matching_elem(size_t n) {
  int* p = calloc(n, 4);
  return p;
}

int* test_int_dyn_both(size_t n, size_t m) {
  int* p = calloc(n, m);
  return p;
}

// clang-format off
// CHECK-LABEL: define{{.*}} @test_void_const(
// CHECK: [[P1:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} 10, i64{{( noundef)?}} 4)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P1]], i32 3, i64 40)

// CHECK-LABEL: define{{.*}} @test_void_dyn_one(
// CHECK: [[P2:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} [[N2:%[0-9a-z.]+]], i64{{( noundef)?}} 1)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P2]], i32 3, i64 [[N2]])

// CHECK-LABEL: define{{.*}} @test_int_total_bytes(
// CHECK: [[P3:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} 1, i64{{( noundef)?}} 40)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P3]], i32 13, i64 10)

// CHECK-LABEL: define{{.*}} @test_int_matching_elem(
// CHECK: [[P4:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} [[N4:%[0-9a-z.]+]], i64{{( noundef)?}} 4)
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P4]], i32 13, i64 [[N4]])

// CHECK-LABEL: define{{.*}} @test_int_dyn_both(
// CHECK: [[P5:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} [[N5:%[0-9a-z.]+]], i64{{( noundef)?}} [[M5:%[0-9a-z.]+]])
// CHECK-NEXT: [[BYTES:%[0-9a-z.]+]] = mul i64 [[N5]], [[M5]]
// CHECK-NEXT: [[COUNT:%[0-9a-z.]+]] = udiv i64 [[BYTES]], 4
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P5]], i32 13, i64 [[COUNT]])
// clang-format on
