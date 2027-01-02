// clang-format off
// RUN: %remove %tu_yaml
// RUN: %c-to-llvm %s | %apply-typeart --typeart-global=true --typeart-stack=true --typeart-type-serialization=file -S > /dev/null
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=NESTED
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=VEC
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=WITHVEC
// RUN: cat %tu_yaml | %filecheck %s --check-prefix=PTRARR

// REQUIRES: dimeta
// clang-format on

typedef int arr_t[4];
typedef float vec4_t __attribute__((ext_vector_type(4)));

struct Nested {
  arr_t a[2];       // 8 ints: 2 arrays of 4
  int plain[2][3];  // 6 ints
  int t;
};

struct WithVec {
  vec4_t v;      // 1 vector
  vec4_t va[3];  // 3 vectors (not 12 scalars)
  int t;
};

struct PtrToArr {
  int (*pa)[4];  // 1 pointer (not 4)
  arr_t* pb[3];  // 3 pointers (not 12)
  int t;
};

extern void use(const void*);

void foo(void) {
  struct Nested n;
  struct WithVec w;
  struct PtrToArr p;
  use(&n);
  use(&w);
  use(&p);
}

// NESTED:      name:            {{(struct.)?}}Nested
// NESTED-NEXT: extent:          60
// NESTED-NEXT: member_count:    3
// NESTED-NEXT: offsets:         [ 0, 32, 56 ]
// NESTED-NEXT: types:           [ 13, 13, 13 ]
// NESTED-NEXT: sizes:           [ 8, 6, 1 ]

// VEC:      name:            vec4_t
// VEC-NEXT: extent:          16
// VEC-NEXT: member_count:    4
// VEC-NEXT: offsets:         [ 0, 4, 8, 12 ]
// VEC-NEXT: types:           [ 23, 23, 23, 23 ]
// VEC-NEXT: sizes:           [ 1, 1, 1, 1 ]

// WITHVEC:      name:            {{(struct.)?}}WithVec
// WITHVEC-NEXT: extent:          80
// WITHVEC-NEXT: member_count:    3
// WITHVEC-NEXT: offsets:         [ 0, 16, 64 ]
// WITHVEC-NEXT: types:           [ {{[0-9]+}}, {{[0-9]+}}, 13 ]
// WITHVEC-NEXT: sizes:           [ 1, 3, 1 ]

// PTRARR:      name:            {{(struct.)?}}PtrToArr
// PTRARR-NEXT: extent:          40
// PTRARR-NEXT: member_count:    3
// PTRARR-NEXT: offsets:         [ 0, 8, 32 ]
// PTRARR-NEXT: types:           [ 1, 1, 13 ]
// PTRARR-NEXT: sizes:           [ 1, 3, 1 ]
