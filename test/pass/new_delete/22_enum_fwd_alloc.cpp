// clang-format off
// RUN: %cpp-to-llvm -std=c++17 %s | %apply-typeart -S 2>&1 | %filecheck %s --implicit-check-not=poison --implicit-check-not=udiv
// REQUIRES: dimeta
// clang-format on

enum class Opaque : short;

Opaque* test_new_opaque() {
  return new Opaque[4];
}

// clang-format off
// CHECK-LABEL: define{{.*}} @_Z15test_new_opaquev(
// CHECK: [[P1:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @_Znam(i64{{( noundef)?}} 8)
// CHECK-NEXT: call void @__typeart_alloc{{(_mty)?}}({{i8\*|ptr}} [[P1]], {{.*}}, i64 4)
// clang-format on
