// clang-format off
// RUN: export TYPEART_TYPE_SERIALIZATION=hybrid
// RUN: %wrapper-cc -O1 %s -o %s.exe
// RUN: %s.exe 2>&1 | %filecheck %s

// REQUIRES: softcounter && !llvm-14
// clang-format on

typedef float vec4_t __attribute__((ext_vector_type(4)));

struct DataHolder {
  double a;
  float b;
  int c;
};

struct DataHolder global_struct = {1.0, 2.0f, 3};
vec4_t global_vec               = {1.0f, 2.0f, 3.0f, 4.0f};

int main(void) {
  return (global_struct.c == 3 && global_vec[0] == 1.0f) ? 0 : 1;
}

// CHECK: Allocation type detail (heap, stack, global)
// CHECK-DAG: {{[0-9]+}} :   0 ,    0 ,    1 , DataHolder
// CHECK-DAG: {{[0-9]+}} :   0 ,    0 ,    1 , vec4_t
