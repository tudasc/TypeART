// TypeART library
//
// Copyright (c) 2017-2026 TypeART Authors
// Distributed under the BSD 3-Clause license.
// (See accompanying file LICENSE.txt or copy at
// https://opensource.org/licenses/BSD-3-Clause)
//
// Project home: https://github.com/tudasc/TypeART
//
// SPDX-License-Identifier: BSD-3-Clause
//

// clang-format off
// RUN: %cpp-to-llvm %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | \
// RUN:   %filecheck %s --implicit-check-not='call void @__typeart_alloc{{(_bytes)?(_gpu)?}}('
// RUN: %cpp-to-llvm -DSKIPPED_NAME %s | env TYPEART_GPU=1 %apply-typeart -S 2>&1 | \
// RUN:   %filecheck %s --implicit-check-not='call void @__typeart_alloc{{(_bytes)?(_gpu)?}}('
// REQUIRES: dimeta
// clang-format on

#include <cstddef>

extern "C" int hipHostMalloc(void**, std::size_t, unsigned);

template <class T>
static inline int hipHostMalloc(T** ptr, std::size_t size, unsigned flags = 0) {
  return hipHostMalloc(reinterpret_cast<void**>(ptr), size, flags);
}

// The finder sees both the direct allocation and the one in the wrapper.
// Only the wrapper receives a callback.
// CHECK: Heap alloc{{[ :]+}}2
// CHECK: Malloc{{[ :]+}}1

// Both a module constructor and a sanitizer helper are skipped by the pass.
// In either case all callers must share the wrapper's callback.
// CHECK-LABEL: define {{.*}}@{{(alloc_in_ctor|__sanitizer_alloc)}}(
// CHECK: call {{.*}}i32 @hipHostMalloc(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: ret void
#ifdef SKIPPED_NAME
extern "C" void __sanitizer_alloc() {
#else
extern "C" __attribute__((constructor)) void alloc_in_ctor() {
#endif
  float* direct = nullptr;
  float* buffer = nullptr;
  hipHostMalloc(reinterpret_cast<void**>(&direct), 3 * sizeof(float), 0);
  hipHostMalloc<void>(reinterpret_cast<void**>(&buffer), 11 * sizeof(float));
}

// CHECK-LABEL: define internal {{.*}}hipHostMallocIvE
// CHECK: call {{.*}}i32 @hipHostMalloc({{.*}}, i64{{( noundef)?}} [[SIZE:%[a-zA-Z0-9._]+]],
// CHECK: call void @__typeart_alloc_gpu({{.*}}, i32 3, i64 [[SIZE]])
// CHECK: ret i32

// CHECK-LABEL: define {{.*}}@alloc_in_function(
// CHECK: call {{.*}}i32 @{{.*}}hipHostMallocIvE
// CHECK: ret i32
extern "C" int alloc_in_function() {
  double* buffer = nullptr;
  return hipHostMalloc<void>(reinterpret_cast<void**>(&buffer), 7 * sizeof(double));
}
