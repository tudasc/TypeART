// clang-format off
// RUN: %c-to-llvm %s | %apply-typeart --typeart-global=true -S 2>&1 | %filecheck %s --check-prefixes CHECK,%llvm-version-check
// REQUIRES: dimeta
// clang-format on

typedef float float4 __attribute__((vector_size(16)));

struct S {
  int x;
  double y;
};

int* gi;
int* giarr[4];
struct S* gs;
int (*pa)[4];
int (*gpa[3])[4];
int a[4];
int m[2][3];
void* g;
void* garr[4];
float4* gv;
float4* gvarr[3];

extern void use(const void*);

void foo(void) {
  use(&gi);
  use(&giarr);
  use(&gs);
  use(&pa);
  use(&gpa);
  use(&a);
  use(&m);
  use(&g);
  use(&garr);
  use(&gv);
  use(&gvarr);
}

// CHECK: void @__typeart_init_module_
// CHECK-NEXT: entry:
// LLVM-DAG: call void @__typeart_alloc_global(ptr @gi, i32 1, i64 1)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast (i32** @gi to i8*), i32 1, i64 1)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @giarr, i32 1, i64 4)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([4 x i32*]* @giarr to i8*), i32 1, i64 4)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @gs, i32 1, i64 1)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast (%struct.S** @gs to i8*), i32 1, i64 1)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @pa, i32 1, i64 1)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([4 x i32]** @pa to i8*), i32 1, i64 1)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @gpa, i32 1, i64 3)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([3 x [4 x i32]*]* @gpa to i8*), i32 1, i64 3)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @a, i32 13, i64 4)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([4 x i32]* @a to i8*), i32 13, i64 4)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @m, i32 13, i64 6)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([2 x [3 x i32]]* @m to i8*), i32 13, i64 6)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @g, i32 30, i64 1)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast (i8** @g to i8*), i32 30, i64 1)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @garr, i32 30, i64 4)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([4 x i8*]* @garr to i8*), i32 30, i64 4)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @gv, i32 1, i64 1)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast (<4 x float>** @gv to i8*), i32 1, i64 1)
// LLVM-DAG: call void @__typeart_alloc_global(ptr @gvarr, i32 1, i64 3)
// LLVM_LEGACY-DAG: call void @__typeart_alloc_global(i8* bitcast ([3 x <4 x float>*]* @gvarr to i8*), i32 1, i64 3)
// CHECK: ret void
