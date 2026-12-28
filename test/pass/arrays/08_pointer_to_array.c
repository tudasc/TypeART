// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart --typeart-stack=true --typeart-analysis-filter-pointer-alloca=false -S 2>&1 | %filecheck %s
// REQUIRES: dimeta
// clang-format on

typedef int arr_t[4];

extern void use(const void*);

void foo(void) {
  int (*spa)[4];
  arr_t* spb[3];
  use(&spa);
  use(&spb);
}

// clang-format off
// CHECK-LABEL: define {{.*}}void @foo()
// CHECK-DAG: call void @__typeart_alloc_stack({{(i8\*|ptr)}} %{{[^,]+}}, i32 1, i64 1)
// CHECK-DAG: call void @__typeart_alloc_stack({{(i8\*|ptr)}} %{{[^,]+}}, i32 1, i64 3)
// clang-format on
