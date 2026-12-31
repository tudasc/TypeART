// clang-format off
// RUN: %remove %tu_yaml
// RUN: %c-to-llvm %s | %apply-typeart --typeart-global=true --typeart-heap=true --typeart-stack=true --typeart-type-serialization=file -S > /dev/null
// RUN: cat %tu_yaml | %filecheck %s

// REQUIRES: dimeta
// clang-format on

#include <stdlib.h>

// Enums are recorded as first-class ENUM types (flags: 32) with a single member
// at offset 0 holding their underlying builtin type.
enum Color { RED, GREEN, BLUE };      // unsigned int (18)
enum Signed { NEG = -1, ZERO, ONE };  // int (13)
enum CFwd;                            // incomplete forward declaration (extent 0)
enum CFwdPtrOnly;                     // only referenced via pointer
struct SFwd;                          // forward-declared struct (flags: USER_DEFINED | FWD_DECL = 5)
union UFwd;                           // forward-declared union (flags: UNION | FWD_DECL = 12)

struct S {
  enum Color c;       // 0
  enum Signed s;      // 4
  enum Color arr[3];  // 8
  enum Color* p;      // 24
  int t;              // 32
};

extern void use(const void*);

void foo(void) {
  struct S s;
  enum Color c  = GREEN;
  enum Signed g = ONE;
  enum Color arr2[2];
  enum { ANON_A, ANON_B } a  = ANON_A;
  enum CFwdPtrOnly* ptr_only = NULL;
  enum CFwd* fwd             = (enum CFwd*)malloc(16);
  struct SFwd* sfwd          = (struct SFwd*)malloc(16);
  union UFwd* ufwd           = (union UFwd*)malloc(16);
  use(&s);
  use(&c);
  use(&g);
  use(&arr2);
  use(&a);
  use(&ptr_only);
  use(fwd);
  use(sfwd);
  use(ufwd);
  free(fwd);
  free(sfwd);
  free(ufwd);
}

// CHECK-NOT: CFwdPtrOnly

// CHECK:      name:            CFwd
// CHECK-NEXT: extent:          0
// CHECK-NEXT: member_count:    0
// CHECK-NEXT: offsets:         [  ]
// CHECK-NEXT: types:           [  ]
// CHECK-NEXT: sizes:           [  ]
// CHECK-NEXT: flags:           36

// CHECK:      name:            SFwd
// CHECK-NEXT: extent:          0
// CHECK-NEXT: member_count:    0
// CHECK-NEXT: offsets:         [  ]
// CHECK-NEXT: types:           [  ]
// CHECK-NEXT: sizes:           [  ]
// CHECK-NEXT: flags:           5

// CHECK:      name:            UFwd
// CHECK-NEXT: extent:          0
// CHECK-NEXT: member_count:    0
// CHECK-NEXT: offsets:         [  ]
// CHECK-NEXT: types:           [  ]
// CHECK-NEXT: sizes:           [  ]
// CHECK-NEXT: flags:           12

// CHECK:      id:              [[COLOR_ID:[0-9]+]]
// CHECK-NEXT: name:            Color
// CHECK-NEXT: extent:          4
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 18 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      id:              [[SIGNED_ID:[0-9]+]]
// CHECK-NEXT: name:            Signed
// CHECK-NEXT: extent:          4
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 13 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      name:            S
// CHECK-NEXT: extent:          40
// CHECK-NEXT: member_count:    5
// CHECK-NEXT: offsets:         [ 0, 4, 8, 24, 32 ]
// CHECK-NEXT: types:           [ [[COLOR_ID]], [[SIGNED_ID]], [[COLOR_ID]], 1, 13 ]
// CHECK-NEXT: sizes:           [ 1, 1, 3, 1, 1 ]
// CHECK-NEXT: flags:           1

// CHECK:      name:            anonymous_enum_
// CHECK-NEXT: extent:          4
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 18 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32
