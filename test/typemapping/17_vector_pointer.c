// clang-format off
// RUN: %remove %tu_yaml
// RUN: %c-to-llvm %s | %apply-typeart --typeart-global=true --typeart-stack=true --typeart-type-serialization=file -S > /dev/null
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=VEC
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=STRUCT

// REQUIRES: dimeta
// clang-format on

typedef float float4 __attribute__((vector_size(16)));

struct H {
  float4* p;
};

float4* gv;

extern void use(const void*);

void foo(void) {
  float4 v = {1.0f, 2.0f, 3.0f, 4.0f};
  struct H h;
  use(&gv);
  use(&v);
  use(&h);
}

// VEC:      name:            float4
// VEC-NEXT: extent:          16
// VEC-NEXT: member_count:    4
// VEC-NEXT: offsets:         [ 0, 4, 8, 12 ]
// VEC-NEXT: types:           [ 23, 23, 23, 23 ]
// VEC-NEXT: sizes:           [ 1, 1, 1, 1 ]

// STRUCT:      name:            H
// STRUCT-NEXT: extent:          8
// STRUCT-NEXT: member_count:    1
// STRUCT-NEXT: offsets:         [ 0 ]
// STRUCT-NEXT: types:           [ 1 ]
// STRUCT-NEXT: sizes:           [ 1 ]
