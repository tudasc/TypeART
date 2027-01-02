// RUN: %run %s 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

// End-to-end counterpart of 56_void_pointer_resolution.c: an uncast
// void* malloc is recorded by the pass as TYPEART_VOID with a byte count
// (dimeta path), and resolution must address it byte-wise.

static void check_type(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    fprintf(stderr, "[%s] OK type=%i count=%zu\n", label, info.type_id, info.count);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
  }
}

int main(void) {
  void* p = malloc(32);

  // CHECK: [malloc-base] OK type=3 count=32
  check_type("malloc-base", p);
  // CHECK: [malloc-plus1] OK type=3 count=31
  check_type("malloc-plus1", (char*)p + 1);
  // CHECK: [malloc-plus8] OK type=3 count=24
  check_type("malloc-plus8", (char*)p + 8);
  // CHECK: [malloc-end] ERR TYPEART_UNKNOWN_ADDRESS
  check_type("malloc-end", (char*)p + 32);

  free(p);
  return 0;
}
