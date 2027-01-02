// RUN: %c-to-llvm %s | %apply-typeart -typeart-type-serialization=inline -S | %filecheck --match-full-lines %s
// RUN: %c-to-llvm %s | sed '/^target datalayout/s/"$/-G1"/' > %t.g1.ll
// RUN: %apply-typeart -typeart-type-serialization=hybrid -S %t.g1.ll -o %t.ll
// RUN: %opt -passes=verify -disable-output %t.ll
// RUN: %filecheck --check-prefix=G1 %s < %t.ll

// REQUIRES: !llvm-14

#include <stdlib.h>

struct DataNested {
  struct DataNested* nested_pointer;
};

struct DataHolder {
  double a;
  float b;
  int c;
  struct DataNested nested;
};

int main(void) {
  struct DataHolder* p = (struct DataHolder*)malloc(2 * sizeof(struct DataHolder));
  free(p);
  return 0;
}

// clang-format off
// CHECK-DAG: @_typeart_member_types_DataNested = private constant [1 x ptr] [ptr @_typeart_ptr], comdat($_typeart_DataNested)
// CHECK-DAG: @_typeart_DataHolder = linkonce_odr global %struct._typeart_struct_layout_t { i32 256, i32 24, ptr @_typeart_DataHolder_info }, comdat
// CHECK-DAG: @_typeart_member_types_DataHolder = private constant [4 x ptr] [ptr @_typeart_double, ptr @_typeart_float, ptr @_typeart_int, ptr @_typeart_DataNested], comdat($_typeart_DataHolder)
// CHECK-DAG: @_typeart_typename_DataHolder = private unnamed_addr constant [11 x i8] c"DataHolder\00", comdat($_typeart_DataHolder), align 1
// G1: target datalayout = "{{.*}}-G1"
// G1-DAG: @_typeart_DataHolder = linkonce_odr global %struct._typeart_struct_layout_t { i32 256, i32 24, ptr @_typeart_DataHolder_info }
// G1-DAG: @_typeart_DataHolder_info = private constant %struct._typeart_struct_layout_info_t { ptr @_typeart_typename_DataHolder, ptr @_typeart_info_data_DataHolder, ptr @_typeart_member_types_DataHolder }
// G1-DAG: @_typeart_typename_DataHolder = private unnamed_addr constant
// G1-DAG: @_typeart_info_data_DataHolder = private constant
// G1-DAG: @_typeart_member_types_DataHolder = private constant
// G1: call void @__typeart_alloc_mty(ptr {{.*}}, ptr @_typeart_DataHolder, i64 2)
// G1: call void @__typeart_register_type(ptr @_typeart_DataHolder)
