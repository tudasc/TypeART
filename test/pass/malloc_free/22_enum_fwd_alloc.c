// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart -S 2>&1 | %filecheck %s --implicit-check-not=poison --implicit-check-not=udiv
// REQUIRES: dimeta
// clang-format on

#include <stdlib.h>

enum CFwd;

enum CFwd* test_malloc_cfwd(void) {
  return (enum CFwd*)malloc(16);
}

enum CFwd* test_malloc_cfwd_dyn(size_t n) {
  return (enum CFwd*)malloc(n);
}

// clang-format off
// CHECK-LABEL: define{{.*}} @test_malloc_cfwd(
// CHECK: [[P1:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} 16)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P1]], {{.*}}, i64 1)

// CHECK-LABEL: define{{.*}} @test_malloc_cfwd_dyn(
// CHECK: [[P2:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @malloc(i64{{( noundef)?}} [[N1:%[0-9a-z.]+]])
// CHECK-NEXT: [[NZ1:%[0-9a-z.]+]] = icmp ne i64 [[N1]], 0
// CHECK-NEXT: [[CNT1:%[0-9a-z.]+]] = zext i1 [[NZ1]] to i64
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P2]], {{.*}}, i64 [[CNT1]])
// clang-format on
