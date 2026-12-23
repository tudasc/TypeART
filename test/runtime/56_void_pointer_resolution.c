// RUN: %run %s --manual 2>&1 | %filecheck %s

#include "../../lib/runtime/CallbackInterface.h"
#include "../../lib/typelib/TypeInterface.h"
#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>

// Desired semantics (pinning test):
//  - TYPEART_VOID represents untyped memory with element size 1 byte, so
//    allocations record a byte count.
//  - TYPEART_POINTER allocations are recorded as pointer elements, so the
//    element size stays sizeof(void*) == 8.

static void check_type(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    fprintf(stderr, "[%s] OK type=%i count=%zu\n", label, info.type_id, info.count);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
  }
}

static void check_containing(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status != TYPEART_OK) {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
    return;
  }
  typeart_base_type_info containing;
  size_t offset = 0;
  status        = typeart_get_containing_type(&info, &containing, &offset);
  if (status == TYPEART_OK) {
    fprintf(stderr, "[%s] OK type=%i count=%zu offset=%zu\n", label, containing.type_id, containing.count, offset);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
  }
}

int main(void) {
  // One buffer, recorded twice in sequence: the second __typeart_alloc for
  // the same address overwrites the first record. This keeps every query
  // address inside a single tracked extent (no neighbouring allocations).
  char buf[32];

  __typeart_alloc(buf, TYPEART_VOID, 32);

  // CHECK: [void-base] OK type=3 count=32
  check_type("void-base", buf);
  // CHECK: [void-plus1] OK type=3 count=31
  check_type("void-plus1", buf + 1);
  // CHECK: [void-plus8] OK type=3 count=24
  check_type("void-plus8", buf + 8);
  // CHECK: [void-plus31] OK type=3 count=1
  check_type("void-plus31", buf + 31);
  // CHECK: [void-end] ERR TYPEART_UNKNOWN_ADDRESS
  check_type("void-end", buf + 32);

  // CHECK: [void-containing] OK type=3 count=24 offset=0
  check_containing("void-containing", buf + 8);

  __typeart_alloc(buf, TYPEART_POINTER, 4);

  // CHECK: [ptr-base] OK type=1 count=4
  check_type("ptr-base", buf);
  // CHECK: [ptr-plus8] OK type=1 count=3
  check_type("ptr-plus8", buf + 8);
  // CHECK: [ptr-plus1] ERR TYPEART_BAD_ALIGNMENT
  check_type("ptr-plus1", buf + 1);
  // CHECK: [ptr-end] ERR TYPEART_UNKNOWN_ADDRESS
  check_type("ptr-end", buf + 32);

  // CHECK: [ptr-containing] OK type=1 count=3 offset=0
  check_containing("ptr-containing", buf + 8);

  return 0;
}
