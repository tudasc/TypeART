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

#ifndef TYPEART_MEMOPVISITOR_H
#define TYPEART_MEMOPVISITOR_H

#include "GpuMemOpHandler.h"
#include "MemOpData.h"
#include "configuration/Configuration.h"

#include "llvm/IR/InstVisitor.h"

namespace llvm {
class AllocaInst;
class CallBase;
class InstrinsicInst;
class Function;
}  // namespace llvm

namespace typeart::analysis {

struct MemOpVisitor : public llvm::InstVisitor<MemOpVisitor> {
  MallocDataList mallocs;
  FreeDataList frees;
  AllocaDataList allocas;
  llvm::SmallVector<std::pair<llvm::IntrinsicInst*, llvm::AllocaInst*>, 16> lifetime_starts;

 private:
  MemOps mem_operations{};
  GpuMemOpHandler gpu_handler{};

  bool collect_allocas;
  bool collect_heap;
  bool collect_gpu;

 public:
  MemOpVisitor();
  explicit MemOpVisitor(const config::Configuration& config);
  MemOpVisitor(bool stack, bool heap);
  MemOpVisitor(bool stack, bool heap, bool gpu);
  void collect(llvm::Function& function);
  void clear();

  void visitCallBase(llvm::CallBase& cb);
  void visitMallocLike(llvm::CallBase& ci, MemOpKind k);
  void visitFreeLike(llvm::CallBase& ci, MemOpKind k);
  void visitAllocaInst(llvm::AllocaInst& ai);
  void visitIntrinsicInst(llvm::IntrinsicInst& inst);
};

}  // namespace typeart::analysis

#endif  // TYPEART_MEMOPVISITOR_H
