// clang-format off
// RUN: %remove %tu_yaml
// RUN: %cpp-to-llvm -std=c++17 %s | %apply-typeart --typeart-global=true --typeart-heap=true --typeart-stack=true --typeart-type-serialization=file -S > /dev/null
// RUN: cat %tu_yaml | %filecheck %s

// REQUIRES: dimeta
// clang-format on

#include <cstddef>

// Enums are recorded as first-class ENUM types (flags: 32) with a single member
// at offset 0 holding their underlying builtin type.
enum Color3 { R, G, B };               // unsigned int (18)
enum class Small : char { A, B };      // char (6)
enum class Big : long long { X = 1 };  // long long (14)
enum class Empty {};                   // int (13)
enum class Opaque : short;             // forward-declared with fixed base (extent 2)
enum class OpaquePtrOnly : short;      // only referenced via pointer

struct S {
  Small s;       // 0
  Big b;         // 8
  Color3 c;      // 16
  Small arr[2];  // 20
  int t;         // 24
};

struct WithOpaque {
  Opaque o;  // 0
  int x;     // 4
};

extern void use(const void*);

void foo(void) {
  S s;
  Small sm = Small::A;
  Big bg   = Big::X;
  Empty e{};
  std::byte byte_val{};
  OpaquePtrOnly* p = nullptr;
  Opaque o{};
  WithOpaque wo{};
  use(&s);
  use(&sm);
  use(&bg);
  use(&e);
  use(&byte_val);
  use(&p);
  use(&o);
  use(&wo);
}

// CHECK-NOT: OpaquePtrOnly

// CHECK:      id:              [[SMALL_ID:[0-9]+]]
// CHECK-NEXT: name:            _ZTS5Small
// CHECK-NEXT: extent:          1
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 6 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      id:              [[BIG_ID:[0-9]+]]
// CHECK-NEXT: name:            _ZTS3Big
// CHECK-NEXT: extent:          8
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 14 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      id:              [[COLOR3_ID:[0-9]+]]
// CHECK-NEXT: name:            _ZTS6Color3
// CHECK-NEXT: extent:          4
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 18 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      name:            _ZTS1S
// CHECK-NEXT: extent:          32
// CHECK-NEXT: member_count:    5
// CHECK-NEXT: offsets:         [ 0, 8, 16, 20, 24 ]
// CHECK-NEXT: types:           [ [[SMALL_ID]], [[BIG_ID]], [[COLOR3_ID]], [[SMALL_ID]], 13 ]
// CHECK-NEXT: sizes:           [ 1, 1, 1, 2, 1 ]
// CHECK-NEXT: flags:           1

// CHECK:      name:            _ZTS5Empty
// CHECK-NEXT: extent:          4
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 13 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      name:            _ZTSSt4byte
// CHECK-NEXT: extent:          1
// CHECK-NEXT: member_count:    1
// CHECK-NEXT: offsets:         [ 0 ]
// CHECK-NEXT: types:           [ 7 ]
// CHECK-NEXT: sizes:           [ 1 ]
// CHECK-NEXT: flags:           32

// CHECK:      id:              [[OPAQUE_ID:[0-9]+]]
// CHECK-NEXT: name:            _ZTS6Opaque
// CHECK-NEXT: extent:          2
// CHECK-NEXT: member_count:    0
// CHECK-NEXT: offsets:         [  ]
// CHECK-NEXT: types:           [  ]
// CHECK-NEXT: sizes:           [  ]
// CHECK-NEXT: flags:           36

// CHECK:      name:            _ZTS10WithOpaque
// CHECK-NEXT: extent:          8
// CHECK-NEXT: member_count:    2
// CHECK-NEXT: offsets:         [ 0, 4 ]
// CHECK-NEXT: types:           [ [[OPAQUE_ID]], 13 ]
// CHECK-NEXT: sizes:           [ 1, 1 ]
// CHECK-NEXT: flags:           1
