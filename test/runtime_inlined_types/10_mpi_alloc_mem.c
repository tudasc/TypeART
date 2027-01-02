// RUN: %wrapper-mpicc -g -UNDEBUG %s -o %t.exe
// RUN: %mpi-exec -np 1 %t.exe
// REQUIRES: mpicc
// UNSUPPORTED: sanitizer

#include "RuntimeInterface.h"

#include <assert.h>
#include <mpi.h>
#include <stdint.h>

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  double* ptr = NULL;
  assert(MPI_Alloc_mem(16 * sizeof(double), MPI_INFO_NULL, &ptr) == MPI_SUCCESS);

  typeart_type_info info;
  assert(typeart_get_type(ptr, &info) == TYPEART_OK);
  assert(info.type_id == TYPEART_FLOAT_64 && info.count == 16);

  uintptr_t address = (uintptr_t)ptr;
  assert(MPI_Free_mem(ptr) == MPI_SUCCESS);
  assert(typeart_get_type((const void*)address, &info) == TYPEART_UNKNOWN_ADDRESS);

  MPI_Finalize();
}
