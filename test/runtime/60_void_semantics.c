// RUN: %run %s 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "../../lib/runtime/CallbackInterface.h"
#include "../../lib/typelib/TypeInterface.h"
#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

static void check_type(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    size_t sz = typeart_get_type_size(info.type_id);
    fprintf(stderr, "[%s] OK type=%i count=%zu size=%zu bytes=%zu\n", label, info.type_id, info.count, sz,
            info.count * sz);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
  }
}

int main(void) {
  // CHECK-DAG: [id-void] id=3 name=void size=1 valid=1 builtin=1
  fprintf(stderr, "[id-void] id=%i name=%s size=%zu valid=%i builtin=%i\n", TYPEART_VOID,
          typeart_get_type_name(TYPEART_VOID), typeart_get_type_size(TYPEART_VOID), typeart_is_valid_type(TYPEART_VOID),
          typeart_is_builtin_type(TYPEART_VOID));
  // CHECK-DAG: [id-void-ptr] id=30 name=void* size=8 valid=1 builtin=1
  fprintf(stderr, "[id-void-ptr] id=%i name=%s size=%zu valid=%i builtin=%i\n", TYPEART_VOID_POINTER,
          typeart_get_type_name(TYPEART_VOID_POINTER), typeart_get_type_size(TYPEART_VOID_POINTER),
          typeart_is_valid_type(TYPEART_VOID_POINTER), typeart_is_builtin_type(TYPEART_VOID_POINTER));

  // CHECK: [Trace] Alloc [[P:0x[0-9a-f]+]] 3 void 1 10
  void* raw = malloc(10);
  // CHECK: [raw-base] OK type=3 count=10 size=1 bytes=10
  check_type("raw-base", raw);
  // CHECK: [Trace] Free [[P]] 3 void 1 10
  free(raw);

  // CHECK: [Trace] Alloc [[PP:0x[0-9a-f]+]] 30 void* 8 4
  void** ptrs = malloc(32);
  // CHECK: [ptrs-base] OK type=30 count=4 size=8 bytes=32
  check_type("ptrs-base", ptrs);
  // CHECK: [Trace] Free [[PP]] 30 void* 8 4
  free(ptrs);

  // Manually registered stack void*[4] (stack tracking is off in default %run).
  void* arr[4];
  __typeart_alloc_stack(arr, TYPEART_VOID_POINTER, 4);
  // CHECK: [stack-elem1] OK type=30 count=3 size=8 bytes=24
  check_type("stack-elem1", &arr[1]);
  // CHECK: [stack-misaligned] ERR TYPEART_BAD_ALIGNMENT
  check_type("stack-misaligned", (char*)arr + 1);
  // CHECK: [stack-end] ERR TYPEART_UNKNOWN_ADDRESS
  check_type("stack-end", arr + 4);
  __typeart_leave_scope(1);

  return 0;
}
