// RUN: %run %s --compile_flags "-std=c++17" 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <cstddef>
#include <cstdio>

enum Color { R, G, B };
enum class Small : char { A, B };
enum class Big : long long { X = 1 };
enum class Empty {};
enum class Opaque : short;

struct WithOpaque {
  Opaque o;
  int x;
};

struct WithEnum {
  Color c;
  int x;
};

static void check_defined_enum(const char* label, const void* addr, int expected_underlying) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  typeart_struct_layout layout{};
  typeart_status lstatus = (status == TYPEART_OK) ? typeart_resolve_type_id(info.type_id, &layout) : TYPEART_ERROR;

  typeart_base_type_info sub{};
  size_t sub_off = 99;
  typeart_status sstatus =
      (lstatus == TYPEART_OK) ? typeart_get_subtype(&layout, addr, 0, &sub, &sub_off) : TYPEART_ERROR;

  typeart_type_info mid_info;
  typeart_status mid_status = typeart_get_type(reinterpret_cast<const char*>(addr) + 1, &mid_info);

  int resolved_underlying = -1;
  typeart_status enum_rstatus =
      (status == TYPEART_OK) ? typeart_resolve_enum_type(info.type_id, &resolved_underlying) : TYPEART_ERROR;

  const char* mid_str = (typeart_get_type_size(info.type_id) > 1) ? err_code_to_string(mid_status) : "N/A";

  std::fprintf(stderr,
               "[%s] status=%s is_enum=%d is_fwd=%d is_udef=%d is_struct=%d is_builtin=%d "
               "num_members=%zu member0=%d expected=%d resolve=%s/%d sub=%s sub_id=%d sub_off=%zu mid=%s\n",
               label, err_code_to_string(status), typeart_is_enum(info.type_id) ? 1 : 0,
               typeart_is_forward_decl(info.type_id) ? 1 : 0, typeart_is_userdefined_type(info.type_id) ? 1 : 0,
               typeart_is_struct_type(info.type_id) ? 1 : 0, typeart_is_builtin_type(info.type_id) ? 1 : 0,
               layout.num_members, layout.num_members > 0 ? layout.member_types[0] : -1, expected_underlying,
               err_code_to_string(enum_rstatus), resolved_underlying, err_code_to_string(sstatus), sub.type_id, sub_off,
               mid_str);
}

int main() {
  // clang-format off
  Color c = G;
  // CHECK: [color] status=TYPEART_OK is_enum=1 is_fwd=0 is_udef=1 is_struct=1 is_builtin=0 num_members=1 member0=18 expected=18 resolve=TYPEART_OK/18 sub=TYPEART_OK sub_id=18 sub_off=0 mid=TYPEART_BAD_ALIGNMENT
  check_defined_enum("color", &c, TYPEART_UINT_32);

  Small s = Small::A;
  // CHECK: [small] status=TYPEART_OK is_enum=1 is_fwd=0 is_udef=1 is_struct=1 is_builtin=0 num_members=1 member0=6 expected=6 resolve=TYPEART_OK/6 sub=TYPEART_OK sub_id=6 sub_off=0 mid=N/A
  check_defined_enum("small", &s, TYPEART_CHAR_8);

  Big b = Big::X;
  // CHECK: [big] status=TYPEART_OK is_enum=1 is_fwd=0 is_udef=1 is_struct=1 is_builtin=0 num_members=1 member0=14 expected=14 resolve=TYPEART_OK/14 sub=TYPEART_OK sub_id=14 sub_off=0 mid=TYPEART_BAD_ALIGNMENT
  check_defined_enum("big", &b, TYPEART_INT_64);

  Empty e{};
  // CHECK: [empty] status=TYPEART_OK is_enum=1 is_fwd=0 is_udef=1 is_struct=1 is_builtin=0 num_members=1 member0=13 expected=13 resolve=TYPEART_OK/13 sub=TYPEART_OK sub_id=13 sub_off=0 mid=TYPEART_BAD_ALIGNMENT
  check_defined_enum("empty", &e, TYPEART_INT_32);

  std::byte byte_val{};
  // CHECK: [byte] status=TYPEART_OK is_enum=1 is_fwd=0 is_udef=1 is_struct=1 is_builtin=0 num_members=1 member0=7 expected=7 resolve=TYPEART_OK/7 sub=TYPEART_OK sub_id=7 sub_off=0 mid=N/A
  check_defined_enum("byte", &byte_val, TYPEART_UCHAR_8);
  // clang-format on

  Opaque** op_ptr_heap = new Opaque*(nullptr);
  typeart_type_info ptr_info;
  typeart_status ptr_status = typeart_get_type(op_ptr_heap, &ptr_info);
  // CHECK: [opaque-ptr] status=TYPEART_OK type_id=1
  std::fprintf(stderr, "[opaque-ptr] status=%s type_id=%d\n", err_code_to_string(ptr_status), ptr_info.type_id);
  delete op_ptr_heap;

  Opaque arr[4]{};
  typeart_type_info arr_info;
  typeart_status arr_status = typeart_get_type(&arr[0], &arr_info);
  int opaque_underlying     = -1;
  typeart_status op_rstatus = typeart_resolve_enum_type(arr_info.type_id, &opaque_underlying);
  // CHECK: [opaque-stack] status=TYPEART_OK count=4 size=2 is_enum=1 is_fwd=1 is_udef=1 resolve=TYPEART_ERROR/0
  std::fprintf(stderr, "[opaque-stack] status=%s count=%zu size=%zu is_enum=%d is_fwd=%d is_udef=%d resolve=%s/%d\n",
               err_code_to_string(arr_status), arr_info.count, typeart_get_type_size(arr_info.type_id),
               typeart_is_enum(arr_info.type_id) ? 1 : 0, typeart_is_forward_decl(arr_info.type_id) ? 1 : 0,
               typeart_is_userdefined_type(arr_info.type_id) ? 1 : 0, err_code_to_string(op_rstatus),
               opaque_underlying);

  typeart_type_info arr2_info;
  typeart_status arr2_status = typeart_get_type(&arr[2], &arr2_info);
  // CHECK: [opaque-stack-idx2] status=TYPEART_OK count=2
  std::fprintf(stderr, "[opaque-stack-idx2] status=%s count=%zu\n", err_code_to_string(arr2_status), arr2_info.count);

  typeart_type_info arr_mid_info;
  typeart_status arr_mid_status = typeart_get_type(reinterpret_cast<const char*>(&arr[0]) + 1, &arr_mid_info);
  // CHECK: [opaque-stack-mid] status=TYPEART_BAD_ALIGNMENT
  std::fprintf(stderr, "[opaque-stack-mid] status=%s\n", err_code_to_string(arr_mid_status));

  Opaque* heap_arr = new Opaque[4]{};
  typeart_type_info heap_info;
  typeart_status heap_status = typeart_get_type(heap_arr, &heap_info);
  // CHECK: [opaque-heap] status=TYPEART_OK count=4 size=2 is_enum=1 is_fwd=1 is_udef=1
  std::fprintf(stderr, "[opaque-heap] status=%s count=%zu size=%zu is_enum=%d is_fwd=%d is_udef=%d\n",
               err_code_to_string(heap_status), heap_info.count, typeart_get_type_size(heap_info.type_id),
               typeart_is_enum(heap_info.type_id) ? 1 : 0, typeart_is_forward_decl(heap_info.type_id) ? 1 : 0,
               typeart_is_userdefined_type(heap_info.type_id) ? 1 : 0);
  delete[] heap_arr;

  WithOpaque w{};
  typeart_type_info wx_info;
  typeart_status wx_status = typeart_get_type(&w.x, &wx_info);
  // CHECK: [with-opaque-x] status=TYPEART_OK type_id=13
  std::fprintf(stderr, "[with-opaque-x] status=%s type_id=%d\n", err_code_to_string(wx_status), wx_info.type_id);

  typeart_type_info w_info;
  typeart_get_type(&w, &w_info);
  typeart_struct_layout w_layout{};
  typeart_resolve_type_id(w_info.type_id, &w_layout);
  typeart_base_type_info w_sub{};
  size_t w_sub_off         = 99;
  typeart_status w_mid_sub = typeart_get_subtype(&w_layout, &w, 1, &w_sub, &w_sub_off);
  // CHECK: [with-opaque-mid-subtype] status=TYPEART_BAD_ALIGNMENT
  std::fprintf(stderr, "[with-opaque-mid-subtype] status=%s\n", err_code_to_string(w_mid_sub));

  WithEnum we{};
  typeart_type_info we_info;
  typeart_get_type(&we, &we_info);
  typeart_struct_layout we_layout{};
  typeart_resolve_type_id(we_info.type_id, &we_layout);
  typeart_base_type_info we_sub{};
  size_t we_sub_off         = 99;
  typeart_status we_mid_sub = typeart_get_subtype(&we_layout, &we, 1, &we_sub, &we_sub_off);
  // CHECK: [with-enum-mid-subtype] status=TYPEART_BAD_ALIGNMENT
  std::fprintf(stderr, "[with-enum-mid-subtype] status=%s\n", err_code_to_string(we_mid_sub));
  int dummy_underlying      = -1;
  // clang-format off
  // CHECK: [resolve-enum-errors] null=TYPEART_ERROR builtin=TYPEART_WRONG_KIND/0 struct=TYPEART_WRONG_KIND/0 invalid=TYPEART_INVALID_ID/0
  // clang-format on
  typeart_status rs_null    = typeart_resolve_enum_type(arr_info.type_id, nullptr);
  typeart_status rs_builtin = typeart_resolve_enum_type(TYPEART_INT_32, &dummy_underlying);
  int b_val                 = dummy_underlying;
  typeart_status rs_struct  = typeart_resolve_enum_type(w_info.type_id, &dummy_underlying);
  int s_val                 = dummy_underlying;
  typeart_status rs_invalid = typeart_resolve_enum_type(99999, &dummy_underlying);
  int i_val                 = dummy_underlying;
  std::fprintf(stderr, "[resolve-enum-errors] null=%s builtin=%s/%d struct=%s/%d invalid=%s/%d\n",
               err_code_to_string(rs_null), err_code_to_string(rs_builtin), b_val, err_code_to_string(rs_struct), s_val,
               err_code_to_string(rs_invalid), i_val);

  return 0;
}
