// clang-format off
// RUN: %clang-cc -DMPI_STUB -c %s -o %t.o
// RUN: env TYPEART_FILTER=1 %wrapper-cc -g -UNDEBUG %s %t.o -o %t.exe
// RUN: %t.exe 2>&1 | %filecheck %s
// clang-format on

int MPI_Alloc_mem(int size, void* info, void* baseptr);
int MPI_Free_mem(void* base);

#ifdef MPI_STUB

double buffer[16];
int free_status;

int MPI_Alloc_mem(int size, void* info, void* baseptr) {
  if (size < 0) {
    return 1;
  }
  *(double**)baseptr = size == 0 ? 0 : buffer;
  return 0;
}

int MPI_Free_mem(void* base) {
  return free_status;
}

#else

#include "RuntimeInterface.h"

#include <assert.h>
#include <stdio.h>

extern double buffer[16];
extern int free_status;

int main(void) {
  typeart_type_info info;
  double* ptr = buffer;
  assert(MPI_Alloc_mem(-1, NULL, &ptr) != 0);
  assert(ptr == buffer);
  assert(typeart_get_type(ptr, &info) == TYPEART_UNKNOWN_ADDRESS);

  assert(MPI_Alloc_mem(0, NULL, &ptr) == 0);
  assert(ptr == NULL);

  assert(MPI_Alloc_mem(sizeof(buffer), NULL, &ptr) == 0);
  assert(typeart_get_type(ptr, &info) == TYPEART_OK);
  assert(info.type_id == TYPEART_FLOAT_64 && info.count == 16);

  free_status = 1;
  assert(MPI_Free_mem(ptr) != 0);
  assert(typeart_get_type(ptr, &info) == TYPEART_OK);

  free_status = 0;
  assert(MPI_Free_mem(ptr) == 0);
  assert(typeart_get_type(ptr, &info) == TYPEART_UNKNOWN_ADDRESS);
  puts("MPI allocation status checks passed");
}

// CHECK-NOT: [Error]
// CHECK: MPI allocation status checks passed
// CHECK-NOT: [Error]

#endif
