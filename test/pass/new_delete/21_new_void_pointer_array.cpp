// clang-format off
// RUN: %cpp-to-llvm %s | %apply-typeart -S 2>&1 | %filecheck %s
// REQUIRES: dimeta
// clang-format on

#include <cstddef>
#include <new>

void** test_new_void_ptr_array(std::size_t n) {
  void** p = new void*[n];
  return p;
}

// CHECK-LABEL: define{{.*}} @_Z23test_new_void_ptr_arraym(
// CHECK: [[P:%[0-9a-z.]+]] = call{{.*}} {{i8\*|ptr}} @_Znam(i64{{( noundef)?}} [[BYTES:%[0-9a-z.]+]])
// CHECK-NEXT: [[COUNT:%[0-9a-z.]+]] = udiv i64 [[BYTES]], 8
// CHECK-NEXT: call void @__typeart_alloc({{i8\*|ptr}} [[P]], i32 30, i64 [[COUNT]])
