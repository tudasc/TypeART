// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart -S 2>&1 | %filecheck %s --implicit-check-not=poison --implicit-check-not=udiv
// REQUIRES: dimeta
// clang-format on

#include <stdlib.h>

struct Empty {};
struct Fwd;

struct Empty* test_malloc_empty(void) {
  struct Empty* p = malloc(sizeof(struct Empty));
  return p;
}

struct Fwd* test_malloc_fwd(void) {
  struct Fwd* p = malloc(16);
  return p;
}

struct Fwd* test_calloc_fwd(void) {
  struct Fwd* p = calloc(2, 16);
  return p;
}

struct Fwd* test_malloc_fwd_dyn(size_t n) {
  struct Fwd* p = malloc(n);
  return p;
}

struct Fwd* test_calloc_fwd_dyn(size_t n) {
  struct Fwd* p = calloc(n, 1);
  return p;
}

struct Empty* test_calloc_empty(void) {
  struct Empty* p = calloc(5, sizeof(struct Empty));
  return p;
}

struct Fwd* test_realloc_fwd(struct Fwd* p) {
  struct Fwd* q = realloc(p, 16);
  return q;
}

// clang-format off
// CHECK-LABEL: define{{.*}} @test_malloc_empty(
// CHECK: [[P1:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} 0)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P1]], {{.*}}, i64 0)

// CHECK-LABEL: define{{.*}} @test_malloc_fwd(
// CHECK: [[P2:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} 16)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P2]], {{.*}}, i64 1)

// CHECK-LABEL: define{{.*}} @test_calloc_fwd(
// CHECK: [[P3:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} 2, i64{{( noundef)?}} 16)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P3]], {{.*}}, i64 1)

// CHECK-LABEL: define{{.*}} @test_malloc_fwd_dyn(
// CHECK: [[P4:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} [[N1:%[0-9a-z.]+]])
// CHECK-NEXT: [[NZ1:%[0-9a-z.]+]] = icmp ne i64 [[N1]], 0
// CHECK-NEXT: [[CNT1:%[0-9a-z.]+]] = zext i1 [[NZ1]] to i64
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P4]], {{.*}}, i64 [[CNT1]])

// CHECK-LABEL: define{{.*}} @test_calloc_fwd_dyn(
// CHECK: [[P5:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} [[N2:%[0-9a-z.]+]], i64{{( noundef)?}} 1)
// CHECK-NEXT: [[NZ2:%[0-9a-z.]+]] = icmp ne i64 [[N2]], 0
// CHECK-NEXT: [[CNT2:%[0-9a-z.]+]] = zext i1 [[NZ2]] to i64
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P5]], {{.*}}, i64 [[CNT2]])

// CHECK-LABEL: define{{.*}} @test_calloc_empty(
// CHECK: [[P6:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @calloc(i64{{( noundef)?}} 5, i64{{( noundef)?}} 0)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P6]], {{.*}}, i64 0)

// CHECK-LABEL: define{{.*}} @test_realloc_fwd(
// CHECK: call void @__typeart_free({{i8\*|ptr}} [[P7_IN:%[0-9a-z.]+]])
// CHECK-NEXT: [[P7:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @realloc({{i8\*|ptr}}{{( noundef)?}} [[P7_IN]], i64{{( noundef)?}} 16)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P7]], {{.*}}, i64 1)
// clang-format on
