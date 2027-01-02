// RUN: %run %s 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

struct Empty {};
struct Fwd;
struct Wrapper {
  int header;
  struct Empty empty;
  double d;
};

static void check_type(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    fprintf(stderr, "[%s] OK count=%zu\n", label, info.count);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
  }
}

static void check_flags(const char* label, const void* addr) {
  typeart_type_info info;
  if (typeart_get_type(addr, &info) == TYPEART_OK) {
    fprintf(stderr, "[%s] is_fwd=%d is_udef=%d is_enum=%d is_union=%d\n", label,
            typeart_is_forward_decl(info.type_id) ? 1 : 0, typeart_is_userdefined_type(info.type_id) ? 1 : 0,
            typeart_is_enum(info.type_id) ? 1 : 0, typeart_is_union(info.type_id) ? 1 : 0);
  }
}

int main(void) {
  volatile size_t zero_n = 0;

  // CHECK: [begin-empty]
  // CHECK: Zero-size allocation
  // CHECK: [end-empty]
  fprintf(stderr, "[begin-empty]\n");
  struct Empty* e = malloc(sizeof(struct Empty));
  fprintf(stderr, "[end-empty]\n");
  if (e != NULL) {
    free(e);
  }

  // CHECK: [begin-fwd-zero]
  // CHECK: Zero-size allocation
  // CHECK: [end-fwd-zero]
  fprintf(stderr, "[begin-fwd-zero]\n");
  struct Fwd* fz = malloc(zero_n);
  fprintf(stderr, "[end-fwd-zero]\n");
  if (fz != NULL) {
    free(fz);
  }

  // CHECK: [begin-fwd-16]
  // CHECK-NOT: Zero-size allocation
  // CHECK: [fwd-16] OK count=1
  // CHECK: [fwd-16-flags] is_fwd=1 is_udef=1 is_enum=0 is_union=0
  // CHECK: [fwd-16-plus-1] ERR TYPEART_UNKNOWN_ADDRESS
  // CHECK: [fwd-16-plus-16] ERR TYPEART_UNKNOWN_ADDRESS
  // CHECK: [untracked-above-fwd] ERR TYPEART_UNKNOWN_ADDRESS
  // CHECK-NOT: Zero-size allocation
  // CHECK: [end-fwd-16]
  fprintf(stderr, "[begin-fwd-16]\n");
  struct Fwd* f16 = malloc(16);
  check_type("fwd-16", f16);
  check_flags("fwd-16-flags", f16);
  check_type("fwd-16-plus-1", (const char*)f16 + 1);
  check_type("fwd-16-plus-16", (const char*)f16 + 16);
  void* untracked_local = NULL;
  check_type("untracked-above-fwd", &untracked_local);
  fprintf(stderr, "[end-fwd-16]\n");
  if (f16 != NULL) {
    free(f16);
  }

  // CHECK: [begin-wrapper]
  // CHECK: [wrapper-empty] OK count=1
  // CHECK: [wrapper-empty-pad] ERR TYPEART_BAD_ALIGNMENT
  // CHECK: [wrapper-d] OK count=1
  // CHECK: [end-wrapper]
  fprintf(stderr, "[begin-wrapper]\n");
  struct Wrapper* w = malloc(sizeof(struct Wrapper));
  if (w != NULL) {
    check_type("wrapper-empty", &w->empty);
    check_type("wrapper-empty-pad", (const char*)&w->empty + 1);
    check_type("wrapper-d", &w->d);
    free(w);
  }
  fprintf(stderr, "[end-wrapper]\n");

  return 0;
}
