// RUN: %run %s 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

struct Empty {};
struct Fwd;

static void check_type(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    fprintf(stderr, "[%s] OK count=%zu\n", label, info.count);
  } else {
    fprintf(stderr, "[%s] ERR %s\n", label, err_code_to_string(status));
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
  // CHECK-NOT: Zero-size allocation
  // CHECK: [end-fwd-16]
  fprintf(stderr, "[begin-fwd-16]\n");
  struct Fwd* f16 = malloc(16);
  check_type("fwd-16", f16);
  fprintf(stderr, "[end-fwd-16]\n");
  if (f16 != NULL) {
    free(f16);
  }

  return 0;
}
