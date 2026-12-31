// RUN: %run %s 2>&1 | %filecheck %s

#include "RuntimeInterface.h"
#include "util.h"

#include <stddef.h>
#include <stdio.h>

typedef struct {
  int a;
  double b;
  float c[2];
} Inner;

typedef struct {
  Inner arr[3];
} Outer;

static int resolve_layout(const void* addr, typeart_struct_layout* layout) {
  typeart_type_info info;
  if (typeart_get_type(addr, &info) != TYPEART_OK) {
    return 0;
  }
  return typeart_resolve_type_id(info.type_id, layout) == TYPEART_OK;
}

int main(void) {
  Inner in = {1, 2.0, {3.0f, 4.0f}};
  typeart_struct_layout inner_layout;
  if (!resolve_layout(&in, &inner_layout)) {
    fprintf(stderr, "Failed to resolve Inner layout\n");
    return 1;
  }

  // 1-level array member: querying &in.c[1] must return address == &in.c[1] (not &in.c[0]).
  {
    const size_t off = offsetof(Inner, c) + sizeof(float);
    typeart_base_type_info sub;
    size_t sub_off        = 99;
    typeart_status status = typeart_get_subtype(&inner_layout, &in, off, &sub, &sub_off);
    int addr_ok           = (sub.address == &in.c[1]);
    int inv_ok            = (((const char*)sub.address + sub_off) == ((const char*)&in + off));
    // CHECK: [inner-c1] status=TYPEART_OK type_id=23 count=1 sub_off=0 addr_ok=1 inv_ok=1
    fprintf(stderr, "[inner-c1] status=%s type_id=%d count=%zu sub_off=%zu addr_ok=%d inv_ok=%d\n",
            err_code_to_string(status), sub.type_id, sub.count, sub_off, addr_ok, inv_ok);
  }

  // 2-level struct array: manual two-step typeart_get_subtype chaining on Outer.arr[1].
  Outer outer = {{{1, 2.0, {3.0f, 4.0f}}, {5, 6.0, {7.0f, 8.0f}}, {9, 10.0, {11.0f, 12.0f}}}};
  typeart_struct_layout outer_layout;
  if (!resolve_layout(&outer, &outer_layout)) {
    fprintf(stderr, "Failed to resolve Outer layout\n");
    return 1;
  }

  // Step 1 + Step 2 for &outer.arr[1].b
  {
    const size_t off1 = offsetof(Outer, arr) + sizeof(Inner) + offsetof(Inner, b);
    typeart_base_type_info step1;
    size_t off2       = 99;
    typeart_status s1 = typeart_get_subtype(&outer_layout, &outer, off1, &step1, &off2);
    int step1_addr_ok = (step1.address == &outer.arr[1]);
    int step1_inv_ok  = (((const char*)step1.address + off2) == ((const char*)&outer + off1));
    // CHECK: [outer-arr1-b-step1] status=TYPEART_OK count=2 sub_off=8 addr_ok=1 inv_ok=1
    fprintf(stderr, "[outer-arr1-b-step1] status=%s count=%zu sub_off=%zu addr_ok=%d inv_ok=%d\n",
            err_code_to_string(s1), step1.count, off2, step1_addr_ok, step1_inv_ok);

    typeart_struct_layout step1_layout;
    typeart_resolve_type_id(step1.type_id, &step1_layout);
    typeart_base_type_info step2;
    size_t final_off  = 99;
    typeart_status s2 = typeart_get_subtype(&step1_layout, step1.address, off2, &step2, &final_off);
    int step2_addr_ok = (step2.address == &outer.arr[1].b);
    int step2_inv_ok  = (((const char*)step2.address + final_off) == ((const char*)&outer + off1));
    // CHECK: [outer-arr1-b-step2] status=TYPEART_OK type_id=24 count=1 sub_off=0 addr_ok=1 inv_ok=1
    fprintf(stderr, "[outer-arr1-b-step2] status=%s type_id=%d count=%zu sub_off=%zu addr_ok=%d inv_ok=%d\n",
            err_code_to_string(s2), step2.type_id, step2.count, final_off, step2_addr_ok, step2_inv_ok);
  }

  // Step 1 + Step 2 for &outer.arr[1].c[1]
  {
    const size_t off1 = offsetof(Outer, arr) + sizeof(Inner) + offsetof(Inner, c) + sizeof(float);
    typeart_base_type_info step1;
    size_t off2       = 99;
    typeart_status s1 = typeart_get_subtype(&outer_layout, &outer, off1, &step1, &off2);
    typeart_struct_layout step1_layout;
    typeart_resolve_type_id(step1.type_id, &step1_layout);
    typeart_base_type_info step2;
    size_t final_off  = 99;
    typeart_status s2 = typeart_get_subtype(&step1_layout, step1.address, off2, &step2, &final_off);
    int step2_addr_ok = (step2.address == &outer.arr[1].c[1]);
    int step2_inv_ok  = (((const char*)step2.address + final_off) == ((const char*)&outer + off1));
    // CHECK: [outer-arr1-c1] s1=TYPEART_OK s2=TYPEART_OK type_id=23 count=1 sub_off=0 addr_ok=1 inv_ok=1
    fprintf(stderr, "[outer-arr1-c1] s1=%s s2=%s type_id=%d count=%zu sub_off=%zu addr_ok=%d inv_ok=%d\n",
            err_code_to_string(s1), err_code_to_string(s2), step2.type_id, step2.count, final_off, step2_addr_ok,
            step2_inv_ok);
  }

  return 0;
}
