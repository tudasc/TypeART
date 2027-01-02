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

#ifndef TYPEART_GPUMEMOPHANDLER_H
#define TYPEART_GPUMEMOPHANDLER_H

#include "MemOpData.h"

#include "llvm/ADT/DenseMap.h"

#include <optional>

namespace typeart::analysis {

/// A HIP or CUDA allocation can appear at two call sites in the host IR.
/// `hipHostMalloc` supplies default flags only in its C++ wrapper.
/// \code
///   extern "C" int hipHostMalloc(void**, size_t, unsigned);
///
///   template <class T>
///   static int hipHostMalloc(T** ptr, size_t size, unsigned flags = 0) {
///     return hipHostMalloc((void**)ptr, size, flags);  // A: C allocator
///   }
///
///   void foo() {
///     float* buffer;
///     hipHostMalloc((void**)&buffer, 60);             // B: hipHostMalloc<void>
///   }
/// \endcode
///
/// Only B retains the information that the 60 bytes hold 15 floats. Track B
/// if every caller can be instrumented. Otherwise keep the callback at A.
/// Resolve the same wrapper from either site so function order does not matter.
class GpuMemOpHandler {
 public:
  explicit GpuMemOpHandler(FunctionPredicate should_instrument) : should_instrument(should_instrument) {
  }

  [[nodiscard]] std::optional<MemOpKind> allocationKind(const llvm::CallBase& call, const MemOps& operations);

 private:
  [[nodiscard]] std::optional<const llvm::Function*> forwardedAllocator(const llvm::Function& wrapper,
                                                                        const MemOps& operations);

  FunctionPredicate should_instrument;
  llvm::DenseMap<const llvm::Function*, std::optional<const llvm::Function*>> wrappers;
};

}  // namespace typeart::analysis

#endif  // TYPEART_GPUMEMOPHANDLER_H
