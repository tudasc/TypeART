// clang-format off
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cxx -std=c++17 -c -O1 -DTYPEART_TU_ONE %s -o %t.h1.o
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cxx -std=c++17 -c -O1 %s -o %t.h2.o
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cxx -std=c++17 -O1 %t.h1.o %t.h2.o -o %t.h12.exe
// RUN: %t.h12.exe 2>&1 | %filecheck %s
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cxx -std=c++17 -O1 %t.h2.o %t.h1.o -o %t.h21.exe
// RUN: %t.h21.exe 2>&1 | %filecheck %s

// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cxx -std=c++17 -c -O1 -DTYPEART_TU_ONE %s -o %t.i1.o
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cxx -std=c++17 -c -O1 %s -o %t.i2.o
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cxx -std=c++17 -O1 %t.i1.o %t.i2.o -o %t.i12.exe
// RUN: %t.i12.exe 2>&1 | %filecheck %s
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cxx -std=c++17 -O1 %t.i2.o %t.i1.o -o %t.i21.exe
// RUN: %t.i21.exe 2>&1 | %filecheck %s

// REQUIRES: dimeta && !llvm-14
// clang-format on

#include "RuntimeInterface.h"

#include <cstdio>

#ifdef TYPEART_TU_ONE

enum class Opaque : short;

struct Holder {
  Opaque o;
  int x;
};

Opaque* alloc_opaque_array() {
  return new Opaque[4]{};
}

Holder* alloc_holder() {
  return new Holder{};
}

void* holder_opaque_addr(Holder* h) {
  return &h->o;
}

void free_opaque_array(Opaque* p) {
  delete[] p;
}

void free_holder(Holder* h) {
  delete h;
}

#else

enum class Opaque : short { A = 1, B = 2 };

struct Holder;
Opaque* alloc_opaque_array();
Holder* alloc_holder();
void* holder_opaque_addr(Holder* h);
void free_opaque_array(Opaque* p);
void free_holder(Holder* h);

int main() {
  // Reference Opaque in TU2 so TU2 emits the full ENUM descriptor.
  Opaque local = Opaque::A;
  typeart_type_info local_info;
  typeart_status local_status = typeart_get_type(&local, &local_info);
  typeart_struct_layout local_layout{};
  typeart_resolve_type_id(local_info.type_id, &local_layout);
  // CHECK: [local] status=0 is_enum=1 size=2 num_members=1 member0=12
  std::fprintf(stderr, "[local] status=%d is_enum=%d size=%zu num_members=%zu member0=%d\n",
               static_cast<int>(local_status), typeart_is_enum(local_info.type_id) ? 1 : 0,
               typeart_get_type_size(local_info.type_id), local_layout.num_members,
               local_layout.num_members > 0 ? local_layout.member_types[0] : -1);

  Opaque* arr = alloc_opaque_array();
  typeart_type_info arr_info;
  typeart_status arr_status = typeart_get_type(arr, &arr_info);
  typeart_struct_layout arr_layout{};
  typeart_resolve_type_id(arr_info.type_id, &arr_layout);
  // CHECK: [tu1-arr] status=0 same_id=1 is_enum=1 is_fwd=0 count=4 size=2 num_members=1 member0=12
  std::fprintf(stderr,
               "[tu1-arr] status=%d same_id=%d is_enum=%d is_fwd=%d count=%zu size=%zu num_members=%zu member0=%d\n",
               static_cast<int>(arr_status), arr_info.type_id == local_info.type_id ? 1 : 0,
               typeart_is_enum(arr_info.type_id) ? 1 : 0, typeart_is_forward_decl(arr_info.type_id) ? 1 : 0,
               arr_info.count, typeart_get_type_size(arr_info.type_id), arr_layout.num_members,
               arr_layout.num_members > 0 ? arr_layout.member_types[0] : -1);
  free_opaque_array(arr);

  Holder* h = alloc_holder();
  typeart_type_info h_info;
  typeart_status h_status = typeart_get_type(holder_opaque_addr(h), &h_info);
  typeart_struct_layout h_layout{};
  typeart_resolve_type_id(h_info.type_id, &h_layout);
  const int member0_id = h_layout.num_members > 0 ? h_layout.member_types[0] : -1;
  typeart_struct_layout member0_layout{};
  typeart_resolve_type_id(member0_id, &member0_layout);
  // CHECK: [tu1-holder-o] status=0 member0_same_id=1 member0_is_enum=1 member0_size=2 member0_underlying=12
  std::fprintf(
      stderr, "[tu1-holder-o] status=%d member0_same_id=%d member0_is_enum=%d member0_size=%zu member0_underlying=%d\n",
      static_cast<int>(h_status), member0_id == local_info.type_id ? 1 : 0, typeart_is_enum(member0_id) ? 1 : 0,
      typeart_get_type_size(member0_id), member0_layout.num_members > 0 ? member0_layout.member_types[0] : -1);
  free_holder(h);

  return 0;
}

#endif
