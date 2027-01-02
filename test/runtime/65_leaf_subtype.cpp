// RUN: %run %s --compile_flags "-std=c++17" 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <cstddef>
#include <cstdio>
#include <cstring>

typedef float float4 __attribute__((vector_size(16)));

enum Color { R, G, B };
enum class Opaque : short;

struct alignas(16) Empty16 {};

struct Inner {
  int a;
  double b;
  float c[2];
};

struct Mid {
  Inner in;
  int tail;
};

struct Outer {
  Mid mid;
  double z;
};

struct ArrOuter {
  Inner arr[3];
};

struct Base {
  int a;
  double b;
};

struct Derived : Base {
  float c;
};

struct DeepDerived : Derived {
  int d;
};

union DataUnion {
  int i;
  double d;
};

struct CompositeStops {
  Color color;
  Opaque opaque;
  Empty16 empty;
  DataUnion u[2];
  float4 vec;
};

static bool resolve_layout(const void* addr, typeart_struct_layout* layout) {
  typeart_type_info info;
  if (typeart_get_type(addr, &info) != TYPEART_OK) {
    return false;
  }
  return typeart_resolve_type_id(info.type_id, layout) == TYPEART_OK;
}

static void check_leaf(const char* label, const typeart_struct_layout* layout, const void* base, size_t offset,
                       const void* expected_addr) {
  typeart_base_type_info leaf{};
  size_t leaf_off       = 99;
  typeart_status status = typeart_get_leaf_subtype(layout, base, offset, &leaf, &leaf_off);
  if (status != TYPEART_OK) {
    std::fprintf(stderr, "[%s] status=%s\n", label, err_code_to_string(status));
    return;
  }
  int addr_ok = (leaf.address == expected_addr) ? 1 : 0;
  int inv_ok =
      (reinterpret_cast<const char*>(leaf.address) + leaf_off == reinterpret_cast<const char*>(base) + offset) ? 1 : 0;
  std::fprintf(stderr, "[%s] status=TYPEART_OK type_id=%d count=%zu off=%zu addr_ok=%d inv_ok=%d\n", label,
               leaf.type_id, leaf.count, leaf_off, addr_ok, inv_ok);
}

int main() {
  // 1. Deeply nested structs: Outer -> Mid -> Inner
  Outer o{};
  typeart_struct_layout outer_layout{};
  resolve_layout(&o, &outer_layout);

  // CHECK: [nested-0] status=TYPEART_OK type_id=13 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("nested-0", &outer_layout, &o, 0, &o.mid.in.a);
  // CHECK: [nested-b] status=TYPEART_OK type_id=24 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("nested-b", &outer_layout, &o, offsetof(Outer, mid) + offsetof(Mid, in) + offsetof(Inner, b), &o.mid.in.b);
  // CHECK: [nested-c1] status=TYPEART_OK type_id=23 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("nested-c1", &outer_layout, &o,
             offsetof(Outer, mid) + offsetof(Mid, in) + offsetof(Inner, c) + sizeof(float), &o.mid.in.c[1]);
  // CHECK: [nested-pad] status=TYPEART_BAD_ALIGNMENT
  check_leaf("nested-pad", &outer_layout, &o, 4, nullptr);
  // CHECK: [nested-oob] status=TYPEART_BAD_OFFSET
  check_leaf("nested-oob", &outer_layout, &o, sizeof(Outer), nullptr);

  // 2. Nested struct array: ArrOuter.arr[3]
  ArrOuter ao{};
  typeart_struct_layout ao_layout{};
  resolve_layout(&ao, &ao_layout);

  // CHECK: [arr0-a] status=TYPEART_OK type_id=13 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("arr0-a", &ao_layout, &ao, 0, &ao.arr[0].a);
  // CHECK: [arr1-b] status=TYPEART_OK type_id=24 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("arr1-b", &ao_layout, &ao, sizeof(Inner) + offsetof(Inner, b), &ao.arr[1].b);
  // CHECK: [arr1-c1] status=TYPEART_OK type_id=23 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("arr1-c1", &ao_layout, &ao, sizeof(Inner) + offsetof(Inner, c) + sizeof(float), &ao.arr[1].c[1]);
  // CHECK: [arr1-pad] status=TYPEART_BAD_ALIGNMENT
  check_leaf("arr1-pad", &ao_layout, &ao, sizeof(Inner) + 4, nullptr);

  // 3. C++ inheritance: DeepDerived -> Derived -> Base
  DeepDerived dd{};
  typeart_struct_layout dd_layout{};
  resolve_layout(&dd, &dd_layout);

  const auto dd_off = [&](const void* field) -> size_t {
    return static_cast<size_t>(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(&dd));
  };
  // CHECK: [inh-base-a] status=TYPEART_OK type_id=13 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("inh-base-a", &dd_layout, &dd, 0, &dd.a);
  // CHECK: [inh-base-b] status=TYPEART_OK type_id=24 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("inh-base-b", &dd_layout, &dd, dd_off(&dd.b), &dd.b);
  // CHECK: [inh-base-pad] status=TYPEART_BAD_ALIGNMENT
  check_leaf("inh-base-pad", &dd_layout, &dd, 4, nullptr);
  // CHECK: [inh-derived-c] status=TYPEART_OK type_id=23 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("inh-derived-c", &dd_layout, &dd, dd_off(&dd.c), &dd.c);
  // CHECK: [inh-deep-d] status=TYPEART_OK type_id=13 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("inh-deep-d", &dd_layout, &dd, dd_off(&dd.d), &dd.d);

  // 4. Stopping conditions: enum, opaque enum, empty struct, union, SIMD vector
  CompositeStops cs{};
  typeart_struct_layout cs_layout{};
  resolve_layout(&cs, &cs_layout);

  {
    typeart_base_type_info leaf{};
    size_t leaf_off   = 99;
    typeart_status st = typeart_get_leaf_subtype(&cs_layout, &cs, offsetof(CompositeStops, color), &leaf, &leaf_off);
    // CHECK: [stop-enum] status=TYPEART_OK is_enum=1 is_fwd=0 off=0 addr_ok=1
    std::fprintf(stderr, "[stop-enum] status=%s is_enum=%d is_fwd=%d off=%zu addr_ok=%d\n", err_code_to_string(st),
                 typeart_is_enum(leaf.type_id) ? 1 : 0, typeart_is_forward_decl(leaf.type_id) ? 1 : 0, leaf_off,
                 leaf.address == &cs.color ? 1 : 0);
  }
  // CHECK: [stop-enum-mid] status=TYPEART_BAD_ALIGNMENT
  check_leaf("stop-enum-mid", &cs_layout, &cs, offsetof(CompositeStops, color) + 1, nullptr);

  {
    typeart_base_type_info leaf{};
    size_t leaf_off   = 99;
    typeart_status st = typeart_get_leaf_subtype(&cs_layout, &cs, offsetof(CompositeStops, opaque), &leaf, &leaf_off);
    // CHECK: [stop-opaque] status=TYPEART_OK is_enum=1 is_fwd=1 off=0 addr_ok=1
    std::fprintf(stderr, "[stop-opaque] status=%s is_enum=%d is_fwd=%d off=%zu addr_ok=%d\n", err_code_to_string(st),
                 typeart_is_enum(leaf.type_id) ? 1 : 0, typeart_is_forward_decl(leaf.type_id) ? 1 : 0, leaf_off,
                 leaf.address == &cs.opaque ? 1 : 0);
  }
  // CHECK: [stop-opaque-mid] status=TYPEART_BAD_ALIGNMENT
  check_leaf("stop-opaque-mid", &cs_layout, &cs, offsetof(CompositeStops, opaque) + 1, nullptr);

  {
    typeart_base_type_info leaf{};
    size_t leaf_off   = 99;
    typeart_status st = typeart_get_leaf_subtype(&cs_layout, &cs, offsetof(CompositeStops, empty), &leaf, &leaf_off);
    // CHECK: [stop-empty] status=TYPEART_OK is_struct=1 off=0 addr_ok=1
    std::fprintf(stderr, "[stop-empty] status=%s is_struct=%d off=%zu addr_ok=%d\n", err_code_to_string(st),
                 typeart_is_struct_type(leaf.type_id) ? 1 : 0, leaf_off, leaf.address == &cs.empty ? 1 : 0);
  }
  // CHECK: [stop-empty-mid] status=TYPEART_BAD_ALIGNMENT
  check_leaf("stop-empty-mid", &cs_layout, &cs, offsetof(CompositeStops, empty) + 4, nullptr);

  {
    typeart_base_type_info leaf{};
    size_t leaf_off   = 99;
    typeart_status st = typeart_get_leaf_subtype(&cs_layout, &cs, offsetof(CompositeStops, u), &leaf, &leaf_off);
    // CHECK: [stop-union-0] status=TYPEART_OK is_union=1 count=2 off=0 addr_ok=1
    std::fprintf(stderr, "[stop-union-0] status=%s is_union=%d count=%zu off=%zu addr_ok=%d\n", err_code_to_string(st),
                 typeart_is_union(leaf.type_id) ? 1 : 0, leaf.count, leaf_off, leaf.address == &cs.u[0] ? 1 : 0);
  }
  {
    typeart_base_type_info leaf{};
    size_t leaf_off     = 99;
    const size_t u1_off = offsetof(CompositeStops, u) + sizeof(DataUnion) + 4;
    typeart_status st   = typeart_get_leaf_subtype(&cs_layout, &cs, u1_off, &leaf, &leaf_off);
    // CHECK: [stop-union-1-mid] status=TYPEART_OK is_union=1 count=1 off=4 addr_ok=1
    std::fprintf(stderr, "[stop-union-1-mid] status=%s is_union=%d count=%zu off=%zu addr_ok=%d\n",
                 err_code_to_string(st), typeart_is_union(leaf.type_id) ? 1 : 0, leaf.count, leaf_off,
                 leaf.address == &cs.u[1] ? 1 : 0);
  }

  // SIMD vector descends to float lane
  // CHECK: [vec-0] status=TYPEART_OK type_id=23 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("vec-0", &cs_layout, &cs, offsetof(CompositeStops, vec), &cs.vec);
  // CHECK: [vec-lane1] status=TYPEART_OK type_id=23 count=1 off=0 addr_ok=1 inv_ok=1
  check_leaf("vec-lane1", &cs_layout, &cs, offsetof(CompositeStops, vec) + sizeof(float),
             reinterpret_cast<const char*>(&cs.vec) + sizeof(float));
  // CHECK: [vec-mid] status=TYPEART_BAD_ALIGNMENT
  check_leaf("vec-mid", &cs_layout, &cs, offsetof(CompositeStops, vec) + 5, nullptr);

  // 5. Defensive error handling
  typeart_base_type_info dummy{};
  size_t dummy_off = 0;
  // CHECK: [err-null] l=TYPEART_ERROR b=TYPEART_ERROR o=TYPEART_ERROR off=TYPEART_ERROR
  std::fprintf(stderr, "[err-null] l=%s b=%s o=%s off=%s\n",
               err_code_to_string(typeart_get_leaf_subtype(nullptr, &o, 0, &dummy, &dummy_off)),
               err_code_to_string(typeart_get_leaf_subtype(&outer_layout, nullptr, 0, &dummy, &dummy_off)),
               err_code_to_string(typeart_get_leaf_subtype(&outer_layout, &o, 0, nullptr, &dummy_off)),
               err_code_to_string(typeart_get_leaf_subtype(&outer_layout, &o, 0, &dummy, nullptr)));

  typeart_struct_layout empty_layout{};
  std::memset(&empty_layout, 0, sizeof(empty_layout));
  empty_layout.type_id = TYPEART_NUM_RESERVED_IDS;
  empty_layout.extent  = 16;
  // CHECK: [err-empty-container] status=TYPEART_ERROR
  std::fprintf(stderr, "[err-empty-container] status=%s\n",
               err_code_to_string(typeart_get_leaf_subtype(&empty_layout, &o, 0, &dummy, &dummy_off)));

  return 0;
}
