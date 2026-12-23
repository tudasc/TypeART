// RUN: %run %s --manual 2>&1 | %filecheck %s

#include "../../lib/runtime/CallbackInterface.h"
#include "../../lib/typelib/TypeInterface.h"
#include "RuntimeInterface.h"
#include "util.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

// Desired semantics (pinning test): the public C API must validate its
// arguments instead of dereferencing NULL pointers, trusting forged
// type_info values, or relying on assert() for input validation.
// Invalid inputs yield TYPEART_ERROR / TYPEART_UNKNOWN_ADDRESS and must
// never crash, regardless of build type (debug vs. NDEBUG).

static void report(const char* label, typeart_status status) {
  fprintf(stderr, "[%s] %s\n", label, err_code_to_string(status));
}

int main(void) {
  // The tracked allocation starts inside storage, so that an address before its base is still a valid pointer.
  char storage[40];
  memset(storage, 0, sizeof(storage));
  char* buf = storage + 8;
  __typeart_alloc(buf, TYPEART_CHAR_8, 32);

  typeart_type_info info;
  typeart_status status = typeart_get_type(buf, &info);
  report("valid-base", status);

  // Forged query past the end of the allocation: already rejected today.
  {
    typeart_type_info forged = info;
    forged.address           = buf + 32;
    typeart_base_type_info containing;
    size_t offset = 0;
    report("forged-end", typeart_get_containing_type(&forged, &containing, &offset));
  }

  // Forged query before the allocation base: must be rejected, not UB.
  // CHECK: [forged-before-base] TYPEART_UNKNOWN_ADDRESS
  {
    typeart_type_info forged = info;
    forged.address           = storage;
    typeart_base_type_info containing;
    size_t offset = 0;
    report("forged-before-base", typeart_get_containing_type(&forged, &containing, &offset));
  }

  // Forged layout: positive extent but no members / arrays at all.
  // CHECK: [empty-layout] TYPEART_ERROR
  {
    typeart_struct_layout empty;
    memset(&empty, 0, sizeof(empty));
    empty.type_id = TYPEART_NUM_RESERVED_IDS;
    empty.extent  = 16;
    typeart_base_type_info subtype;
    size_t subtype_offset = 0;
    report("empty-layout", typeart_get_subtype(&empty, buf, 0, &subtype, &subtype_offset));
  }

  // Forged layout: first member starts at offset 8, query in the leading
  // padding at offset 4.
  // CHECK: [leading-padding] TYPEART_BAD_ALIGNMENT
  {
    static const size_t offsets[]       = {8, 16};
    static const int member_types[]     = {TYPEART_INT_32, TYPEART_FLOAT_32};
    static const size_t member_counts[] = {1, 2};
    typeart_struct_layout layout;
    memset(&layout, 0, sizeof(layout));
    layout.type_id      = TYPEART_NUM_RESERVED_IDS;
    layout.extent       = 24;
    layout.num_members  = 2;
    layout.offsets      = offsets;
    layout.member_types = member_types;
    layout.count        = member_counts;
    typeart_base_type_info subtype;
    size_t subtype_offset = 0;
    report("leading-padding", typeart_get_subtype(&layout, buf, 4, &subtype, &subtype_offset));
  }

  // NULL argument handling: must return TYPEART_ERROR, never crash.
  // CHECK: [null-type-out] TYPEART_ERROR
  report("null-type-out", typeart_get_type(buf, NULL));

  // CHECK: [null-containing-type] TYPEART_ERROR
  {
    typeart_base_type_info containing;
    size_t offset = 0;
    report("null-containing-type", typeart_get_containing_type(NULL, &containing, &offset));
  }

  // CHECK: [null-containing-offset] TYPEART_ERROR
  {
    typeart_base_type_info containing;
    report("null-containing-offset", typeart_get_containing_type(&info, &containing, NULL));
  }

  // CHECK: [null-layout] TYPEART_ERROR
  {
    typeart_base_type_info subtype;
    size_t subtype_offset = 0;
    report("null-layout", typeart_get_subtype(NULL, buf, 0, &subtype, &subtype_offset));
  }

  // CHECK: [null-layout-out] TYPEART_ERROR
  report("null-layout-out", typeart_resolve_type_id(TYPEART_INT_32, NULL));

  return 0;
}
