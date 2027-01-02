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

#include "GpuMemOpHandler.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/Casting.h"

#include <cstdlib>
#include <memory>

namespace typeart::analysis {

using namespace llvm;

namespace {

std::optional<const Value*> forwarded_argument(const Value* value) {
  // CUDA writes (void**)(void*)ptr, which can leave pointer bitcasts with typed LLVM pointers.
  while (const auto* cast = dyn_cast<BitCastInst>(value)) {
    value = cast->getOperand(0);
  }
  const auto* load = dyn_cast<LoadInst>(value);
  if (load == nullptr) {
    return value;
  }

  // At O0, Clang forwards parameters through stack slots.
  const auto* slot = dyn_cast<AllocaInst>(load->getPointerOperand());
  if (slot == nullptr) {
    return std::nullopt;
  }

  const StoreInst* argument_store = nullptr;
  for (const auto* user : slot->users()) {
    if (const auto* store = dyn_cast<StoreInst>(user)) {
      if (argument_store != nullptr || !store->isSimple() || store->getPointerOperand() != slot ||
          !store->comesBefore(load)) {
        return std::nullopt;
      }
      argument_store = store;
    } else if (const auto* slot_load = dyn_cast<LoadInst>(user); slot_load == nullptr || !slot_load->isSimple()) {
      return std::nullopt;
    }
  }
  if (!argument_store) {
    return std::nullopt;
  }
  return argument_store->getValueOperand();
}

bool is_gpu_wrapper_name(StringRef symbol, StringRef allocator) {
  llvm::ItaniumPartialDemangler demangler;
  const auto name = symbol.str();
  if (demangler.partialDemangle(name.c_str()) || !demangler.isFunction()) {
    return false;
  }
  const std::unique_ptr<char, decltype(&std::free)> function_name(demangler.getFunctionName(nullptr, nullptr),
                                                                  &std::free);
  if (!function_name) {
    return false;
  }

  StringRef wrapper(function_name.get());
  const bool void_template = wrapper.consume_back("<void>");
  if (wrapper == allocator) {
    return void_template;
  }
  // The pool and pinned-host overloads have a different name from their C entry point.
  // E.g. hipMallocAsync((void**)&p, bytes, pool, stream) calls hipMallocFromPoolAsync.
  return (allocator == "cudaHostAlloc" && wrapper == "cudaMallocHost") ||
         (allocator == "hipMallocFromPoolAsync" && wrapper == "hipMallocAsync") ||
         (allocator == "cudaMallocFromPoolAsync" && wrapper == "cudaMallocAsync") ||
         (allocator == "cudaMallocFromPoolAsync_ptsz" && wrapper == "cudaMallocAsync_ptsz");
}

std::optional<const Function*> forwarded_callee(const Function& wrapper, FunctionPredicate should_instrument) {
  if (wrapper.size() != 1 || wrapper.isVarArg() || wrapper.use_empty() || wrapper.arg_size() < 2 ||
      !wrapper.getArg(0)->getType()->isPointerTy() || !wrapper.getArg(1)->getType()->isIntegerTy()) {
    return std::nullopt;
  }

  const auto* returned   = dyn_cast<ReturnInst>(wrapper.front().getTerminator());
  const auto* allocation = returned ? dyn_cast_or_null<CallInst>(returned->getReturnValue()) : nullptr;
  const auto* callee     = allocation ? allocation->getCalledFunction() : nullptr;
  if (!callee || allocation->arg_size() != wrapper.arg_size() || !allocation->getType()->isIntegerTy()) {
    return std::nullopt;
  }

  // Make sure moving the callback across the wrapper cannot change what it observes.
  if (!llvm::all_of(wrapper.front(), [allocation, returned](const Instruction& instruction) {
        if (&instruction == allocation || &instruction == returned ||
            isa<AllocaInst, BitCastInst, DbgInfoIntrinsic>(instruction)) {
          return true;
        }
        if (const auto* load = dyn_cast<LoadInst>(&instruction)) {
          return load->isSimple() && isa<AllocaInst>(load->getPointerOperand());
        }
        if (const auto* store = dyn_cast<StoreInst>(&instruction)) {
          return store->isSimple() && isa<AllocaInst>(store->getPointerOperand());
        }
        return false;
      })) {
    return std::nullopt;
  }

  for (const auto& argument : wrapper.args()) {
    if (forwarded_argument(allocation->getArgOperand(argument.getArgNo())) != &argument) {
      return std::nullopt;
    }
  }

  // One escaped or skipped use needs the callback in the wrapper for all its callers.
  const bool all_callers_eligible = llvm::all_of(wrapper.uses(), [&](const Use& use) {
    const auto* call = dyn_cast<CallInst>(use.getUser());
    return call && call->isCallee(&use) && call->getCalledFunction() == &wrapper && !call->isMustTailCall() &&
           should_instrument(*call->getFunction());
  });
  if (!all_callers_eligible) {
    return std::nullopt;
  }
  return callee;
}

}  // namespace

std::optional<const Function*> GpuMemOpHandler::forwardedAllocator(const Function& wrapper, const MemOps& operations) {
  const auto name = wrapper.getName();
  if (!wrapper.hasLocalLinkage() || (!name.contains("hip") && !name.contains("cuda"))) {
    return std::nullopt;
  }

  // Cache failures too. An empty entry during recursion also breaks cycles.
  const auto [it, inserted] = wrappers.try_emplace(&wrapper, std::nullopt);
  if (!inserted) {
    return it->second;
  }

  const auto callee = forwarded_callee(wrapper, should_instrument);
  if (!callee) {
    return std::nullopt;
  }

  // cudaMallocHost<void> calls the three-argument cudaMallocHost overload, which calls cudaHostAlloc.
  const auto kind = operations.allocKind((*callee)->getName());
  const auto allocator =
      kind && is_kind(*kind, MemOpKind::GpuMallocLike) ? callee : forwardedAllocator(**callee, operations);
  if (!allocator || !is_gpu_wrapper_name(name, (*allocator)->getName())) {
    return std::nullopt;
  }

  // The recursive lookup may have grown the map and invalidated the original iterator.
  wrappers[&wrapper] = allocator;
  return allocator;
}

std::optional<MemOpKind> GpuMemOpHandler::allocationKind(const CallBase& call, const MemOps& operations) {
  const auto* callee = call.getCalledFunction();
  if (callee == nullptr) {
    return {};
  }

  // At site B in the class example, follow hipHostMalloc<void> to the underlying C allocator.
  callee = forwardedAllocator(*callee, operations).value_or(callee);

  // Classify direct and wrapped calls using the same GPU allocator registry.
  const auto kind = operations.allocKind(callee->getName());
  if (!kind || !is_kind(*kind, MemOpKind::GpuMallocLike)) {
    return {};
  }

  // Suppress site A when the enclosing wrapper's callers will already track the allocation.
  if (forwardedAllocator(*call.getFunction(), operations)) {
    return {};
  }

  // Track this call, including site A when forwarding is unsafe.
  return kind;
}

}  // namespace typeart::analysis
