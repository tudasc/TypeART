// RUN: %run %s --manual 2>&1 | %filecheck %s

#include "../../lib/runtime/CallbackInterface.h"
#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
  const int addr      = 2;
  const int type      = -1;
  const size_t extent = 2;
  __typeart_alloc((const void*)addr, type, extent);

  typeart_type_info info;
  typeart_status status = typeart_get_type((const void*)addr, &info);
  fprintf(stderr, "[base] %s\n", err_code_to_string(status));

  status = typeart_get_type((const void*)(addr + 1), &info);
  fprintf(stderr, "[inside] %s\n", err_code_to_string(status));

  typeart_type_info query;
  query.address                = (const void*)addr;
  query.base_type_info.address = (const void*)addr;
  query.base_type_info.type_id = type;
  query.base_type_info.count   = extent;
  typeart_base_type_info containing;
  size_t byte_offset = 0;
  status             = typeart_get_containing_type(&query, &containing, &byte_offset);
  fprintf(stderr, "[containing-base] %s\n", err_code_to_string(status));

  query.address = (const void*)(addr + 1);
  status        = typeart_get_containing_type(&query, &containing, &byte_offset);
  fprintf(stderr, "[containing-inside] %s\n", err_code_to_string(status));

  return 0;
}

// TODO the runtime continues and still tracks the allocation, even if type is unknown.

// CHECK: [Error]{{.*}}Allocation of unknown type 0x2 -1 typeart_unknown_struct 0 2
// CHECK: [Trace] Alloc 0x2 -1 typeart_unknown_struct 0 2
// CHECK: [base] TYPEART_INVALID_ID
// CHECK: [inside] TYPEART_INVALID_ID
// CHECK: [containing-base] TYPEART_INVALID_ID
// CHECK: [containing-inside] TYPEART_INVALID_ID
