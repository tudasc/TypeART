// clang-format off
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cc -c -O1 -DTYPEART_TU_ONE %s -o %t.h1.o
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cc -c -O1 %s -o %t.h2.o
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cc -O1 %t.h1.o %t.h2.o -o %t.h12.exe
// RUN: %t.h12.exe 2>&1 | %filecheck %s
// RUN: env TYPEART_TYPE_SERIALIZATION=hybrid %wrapper-cc -O1 %t.h2.o %t.h1.o -o %t.h21.exe
// RUN: %t.h21.exe 2>&1 | %filecheck %s

// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cc -c -O1 -DTYPEART_TU_ONE %s -o %t.i1.o
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cc -c -O1 %s -o %t.i2.o
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cc -O1 %t.i1.o %t.i2.o -o %t.i12.exe
// RUN: %t.i12.exe 2>&1 | %filecheck %s
// RUN: env TYPEART_TYPE_SERIALIZATION=inline %wrapper-cc -O1 %t.i2.o %t.i1.o -o %t.i21.exe
// RUN: %t.i21.exe 2>&1 | %filecheck %s

// RUN: rm -f %t.types.yaml
// RUN: env TYPEART_TYPE_SERIALIZATION=file TYPEART_TYPES=%t.types.yaml %wrapper-cc -c -O1 -DTYPEART_TU_ONE %s -o %t.f1.o
// RUN: env TYPEART_TYPE_SERIALIZATION=file TYPEART_TYPES=%t.types.yaml %wrapper-cc -c -O1 %s -o %t.f2.o
// RUN: env TYPEART_TYPE_SERIALIZATION=file TYPEART_TYPES=%t.types.yaml %wrapper-cc -O1 %t.f1.o %t.f2.o -o %t.f12.exe
// RUN: env TYPEART_TYPES=%t.types.yaml %t.f12.exe 2>&1 | %filecheck %s

// REQUIRES: dimeta && !llvm-14
// clang-format on

#include "RuntimeInterface.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef TYPEART_TU_ONE

struct Fwd;
enum CFwd;

struct Fwd* alloc_fwd_malloc(size_t bytes) {
  return (struct Fwd*)malloc(bytes);
}

struct Fwd* alloc_fwd_calloc(size_t n, size_t elem_size) {
  return (struct Fwd*)calloc(n, elem_size);
}

struct Fwd* alloc_fwd_realloc(struct Fwd* ptr, size_t bytes) {
  return (struct Fwd*)realloc(ptr, bytes);
}

enum CFwd* alloc_cfwd_malloc(size_t bytes) {
  return (enum CFwd*)malloc(bytes);
}

void free_fwd(struct Fwd* ptr) {
  free(ptr);
}

void free_cfwd(enum CFwd* ptr) {
  free(ptr);
}

#else

struct Fwd {
  int a;
  double d;
};

enum CFwd { C_A = 1, C_B = 2 };

struct Fwd* alloc_fwd_malloc(size_t bytes);
struct Fwd* alloc_fwd_calloc(size_t n, size_t elem_size);
struct Fwd* alloc_fwd_realloc(struct Fwd* ptr, size_t bytes);
enum CFwd* alloc_cfwd_malloc(size_t bytes);
void free_fwd(struct Fwd* ptr);
void free_cfwd(enum CFwd* ptr);

int main(void) {
  // Reference full definitions in TU2 so TU2 emits the complete descriptors.
  struct Fwd local_fwd = {1, 2.0};
  enum CFwd local_enum = C_A;

  typeart_type_info local_fwd_info;
  typeart_status local_fwd_status = typeart_get_type(&local_fwd, &local_fwd_info);
  typeart_type_info local_enum_info;
  typeart_status local_enum_status = typeart_get_type(&local_enum, &local_enum_info);

  // CHECK: [local] fwd_status=0 fwd_size=16 enum_status=0 enum_is_enum=1
  fprintf(stderr, "[local] fwd_status=%d fwd_size=%zu enum_status=%d enum_is_enum=%d\n", (int)local_fwd_status,
          typeart_get_type_size(local_fwd_info.type_id), (int)local_enum_status,
          typeart_is_enum(local_enum_info.type_id) ? 1 : 0);

  // 1. Array malloc(4 * sizeof(struct Fwd)) from TU1 (incomplete there)
  struct Fwd* arr = alloc_fwd_malloc(4 * sizeof(struct Fwd));
  typeart_type_info info0, info1, infod;
  typeart_status s0 = typeart_get_type(&arr[0], &info0);
  typeart_status s1 = typeart_get_type(&arr[1], &info1);
  typeart_status sd = typeart_get_type(&arr[2].d, &infod);
  // CHECK: [malloc-arr] s0=0 same_id=1 is_fwd=0 count0=4 s1=0 count1=3 sd=0 is_double=1 countd=1
  fprintf(stderr, "[malloc-arr] s0=%d same_id=%d is_fwd=%d count0=%zu s1=%d count1=%zu sd=%d is_double=%d countd=%zu\n",
          (int)s0, info0.type_id == local_fwd_info.type_id ? 1 : 0, typeart_is_forward_decl(info0.type_id) ? 1 : 0,
          info0.count, (int)s1, info1.count, (int)sd, infod.type_id == TYPEART_FLOAT_64 ? 1 : 0, infod.count);

  // 2. realloc(arr, 6 * sizeof(struct Fwd)) from TU1
  arr = alloc_fwd_realloc(arr, 6 * sizeof(struct Fwd));
  typeart_type_info rinfo0, rinfod;
  typeart_status rs0 = typeart_get_type(&arr[0], &rinfo0);
  typeart_status rsd = typeart_get_type(&arr[5].d, &rinfod);
  // CHECK: [realloc-arr] s0=0 count0=6 sd=0 is_double=1 countd=1
  fprintf(stderr, "[realloc-arr] s0=%d count0=%zu sd=%d is_double=%d countd=%zu\n", (int)rs0, rinfo0.count, (int)rsd,
          rinfod.type_id == TYPEART_FLOAT_64 ? 1 : 0, rinfod.count);
  free_fwd(arr);

  // 3. calloc(3, sizeof(struct Fwd)) from TU1
  struct Fwd* carr = alloc_fwd_calloc(3, sizeof(struct Fwd));
  typeart_type_info cinfo0, cinfo2, cinfod;
  typeart_status cs0 = typeart_get_type(&carr[0], &cinfo0);
  typeart_status cs2 = typeart_get_type(&carr[2].a, &cinfo2);
  typeart_status csd = typeart_get_type(&carr[2].d, &cinfod);
  // CHECK: [calloc-arr] s0=0 count0=3 s2=0 same_id2=1 count2=1 sd=0 is_double=1 countd=1
  fprintf(stderr, "[calloc-arr] s0=%d count0=%zu s2=%d same_id2=%d count2=%zu sd=%d is_double=%d countd=%zu\n",
          (int)cs0, cinfo0.count, (int)cs2, cinfo2.type_id == local_fwd_info.type_id ? 1 : 0, cinfo2.count, (int)csd,
          cinfod.type_id == TYPEART_FLOAT_64 ? 1 : 0, cinfod.count);
  free_fwd(carr);

  // 4. Under-sized malloc(sizeof(struct Fwd) / 2) from TU1
  // CHECK: [begin-undersized]
  // CHECK: Under-sized allocation
  // CHECK: Zero-size allocation
  // CHECK: [undersized] s0=0 count0=0 sd=1
  // CHECK: [end-undersized]
  fprintf(stderr, "[begin-undersized]\n");
  struct Fwd* under = alloc_fwd_malloc(sizeof(struct Fwd) / 2);
  typeart_type_info uinfo0, uinfod;
  typeart_status us0 = typeart_get_type(under, &uinfo0);
  typeart_status usd = typeart_get_type(&under->d, &uinfod);
  fprintf(stderr, "[undersized] s0=%d count0=%zu sd=%d\n", (int)us0, uinfo0.count, (int)usd);
  fprintf(stderr, "[end-undersized]\n");
  free_fwd(under);

  // 5. Zero-byte malloc(0) from TU1
  // CHECK: [begin-zero]
  // CHECK-NOT: Under-sized allocation
  // CHECK: Zero-size allocation
  // CHECK: [end-zero]
  fprintf(stderr, "[begin-zero]\n");
  struct Fwd* zero = alloc_fwd_malloc(0);
  fprintf(stderr, "[end-zero]\n");
  if (zero != NULL) {
    free_fwd(zero);
  }

  // 6. Incomplete C enum array malloc(4 * sizeof(enum CFwd)) from TU1
  enum CFwd* earr = alloc_cfwd_malloc(4 * sizeof(enum CFwd));
  typeart_type_info einfo0, einfo3;
  typeart_status es0 = typeart_get_type(&earr[0], &einfo0);
  typeart_status es3 = typeart_get_type(&earr[3], &einfo3);
  // CHECK: [enum-arr] s0=0 same_id=1 is_enum=1 count0=4 s3=0 count3=1 size_ok=1
  fprintf(stderr, "[enum-arr] s0=%d same_id=%d is_enum=%d count0=%zu s3=%d count3=%zu size_ok=%d\n", (int)es0,
          einfo0.type_id == local_enum_info.type_id ? 1 : 0, typeart_is_enum(einfo0.type_id) ? 1 : 0, einfo0.count,
          (int)es3, einfo3.count, typeart_get_type_size(einfo0.type_id) == sizeof(enum CFwd) ? 1 : 0);
  free_cfwd(earr);

  return 0;
}

#endif
