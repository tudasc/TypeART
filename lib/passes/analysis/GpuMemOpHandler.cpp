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
#include <string>
#include <utility>

namespace typeart::analysis {

using namespace llvm;

namespace {

bool is_lifetime_intrinsic(const Value* value) {
  const auto* intr = dyn_cast<IntrinsicInst>(value);
  return intr &&
         (intr->getIntrinsicID() == Intrinsic::lifetime_start || intr->getIntrinsicID() == Intrinsic::lifetime_end);
}

bool is_gpu_alloc(const MemOps& operations, StringRef name) {
  const auto kind = operations.allocKind(name);
  return kind && is_kind(*kind, MemOpKind::GpuMallocLike);
}

std::optional<std::string> demangle_function_name(StringRef symbol) {
  llvm::ItaniumPartialDemangler demangler;
  const auto name = symbol.str();
  if (demangler.partialDemangle(name.c_str()) || !demangler.isFunction()) {
    return std::nullopt;
  }
  const std::unique_ptr<char, decltype(&std::free)> function_name(demangler.getFunctionName(nullptr, nullptr),
                                                                  &std::free);
  if (!function_name) {
    return std::nullopt;
  }
  return std::string(function_name.get());
}

// Pool and pinned-host overloads have a different name from their underlying C entry point.
// E.g., hipMallocAsync((void**)&p, bytes, pool, stream) forwards to hipMallocFromPoolAsync.
StringRef aliased_allocator(StringRef wrapper) {
  static constexpr std::pair<const char*, const char*> kAliases[] = {
      {"cudaMallocHost", "cudaHostAlloc"},
      {"hipMallocAsync", "hipMallocFromPoolAsync"},
      {"cudaMallocAsync", "cudaMallocFromPoolAsync"},
      {"cudaMallocAsync_ptsz", "cudaMallocFromPoolAsync_ptsz"},
  };
  for (const auto& [alias, allocator] : kAliases) {
    if (wrapper == alias) {
      return allocator;
    }
  }
  return {};
}

const Value* forwarded_argument(const Value* value) {
  // CUDA writes (void**)(void*)ptr, which can leave pointer bitcasts with typed LLVM pointers (LLVM 14).
  while (const auto* cast = dyn_cast<BitCastInst>(value)) {
    value = cast->getOperand(0);
  }
  const auto* load = dyn_cast<LoadInst>(value);
  if (!load) {
    return value;
  }

  // In unoptimized IR, Clang forwards parameters through stack allocas.
  const auto* slot = dyn_cast<AllocaInst>(load->getPointerOperand());
  if (!slot) {
    return nullptr;
  }

  const StoreInst* arg_store = nullptr;
  for (const auto* user : slot->users()) {
    if (const auto* store = dyn_cast<StoreInst>(user); store && store->getPointerOperand() == slot) {
      if (arg_store) {
        return nullptr;
      }
      arg_store = store;
    } else if (!isa<LoadInst>(user) && !is_lifetime_intrinsic(user)) {
      return nullptr;
    }
  }
  return arg_store ? arg_store->getValueOperand() : nullptr;
}

const Function* forwarded_callee(const Function& wrapper) {
  if (wrapper.size() != 1 || wrapper.use_empty() || wrapper.arg_size() < 2 ||
      !wrapper.getArg(0)->getType()->isPointerTy() || !wrapper.getArg(1)->getType()->isIntegerTy()) {
    return nullptr;
  }

  const auto* returned   = dyn_cast<ReturnInst>(wrapper.front().getTerminator());
  const auto* allocation = returned ? dyn_cast_or_null<CallInst>(returned->getReturnValue()) : nullptr;
  const auto* callee     = allocation ? allocation->getCalledFunction() : nullptr;
  if (!callee || allocation->arg_size() != wrapper.arg_size() || !allocation->getType()->isIntegerTy()) {
    return nullptr;
  }

  // Ensure moving instrumentation to the call site cannot skip side effects in the wrapper.
  const bool pure_forwarder = llvm::all_of(wrapper.front(), [allocation, returned](const Instruction& inst) {
    if (&inst == allocation || &inst == returned || isa<AllocaInst, BitCastInst, DbgInfoIntrinsic>(inst) ||
        is_lifetime_intrinsic(&inst)) {
      return true;
    }
    if (const auto* load = dyn_cast<LoadInst>(&inst)) {
      return isa<AllocaInst>(load->getPointerOperand());
    }
    if (const auto* store = dyn_cast<StoreInst>(&inst)) {
      return isa<AllocaInst>(store->getPointerOperand());
    }
    return false;
  });
  if (!pure_forwarder) {
    return nullptr;
  }

  for (const auto& argument : wrapper.args()) {
    if (forwarded_argument(allocation->getArgOperand(argument.getArgNo())) != &argument) {
      return nullptr;
    }
  }

  // One escaped use (e.g. function pointer) or musttail call keeps instrumentation inside the wrapper.
  const bool all_direct_calls = llvm::all_of(wrapper.uses(), [](const Use& use) {
    const auto* call = dyn_cast<CallBase>(use.getUser());
    if (!call || !call->isCallee(&use)) {
      return false;
    }
    if (const auto* call_inst = dyn_cast<CallInst>(call); call_inst && call_inst->isMustTailCall()) {
      return false;
    }
    return true;
  });
  return all_direct_calls ? callee : nullptr;
}

}  // namespace

const Function* GpuMemOpHandler::forwardedAllocator(const Function& wrapper, const MemOps& operations) {
  const auto name = wrapper.getName();
  if (!wrapper.hasLocalLinkage() || (!name.contains("hip") && !name.contains("cuda"))) {
    return nullptr;
  }

  // Cache failures too; storing nullptr before resolving also breaks cycles.
  const auto [it, inserted] = wrappers.try_emplace(&wrapper, nullptr);
  if (!inserted) {
    return it->second;
  }

  const auto demangled = demangle_function_name(name);
  if (!demangled) {
    return nullptr;
  }
  StringRef base               = *demangled;
  const bool void_template     = base.consume_back("<void>");
  const StringRef alias        = aliased_allocator(base);
  const bool is_void_gpu_alloc = void_template && is_gpu_alloc(operations, base);
  if (alias.empty() && !is_void_gpu_alloc) {
    return nullptr;
  }

  const Function* callee = forwarded_callee(wrapper);
  if (!callee) {
    return nullptr;
  }

  // cudaMallocHost<void> forwards through the three-argument cudaMallocHost overload to cudaHostAlloc.
  const Function* allocator =
      is_gpu_alloc(operations, callee->getName()) ? callee : forwardedAllocator(*callee, operations);
  if (!allocator) {
    return nullptr;
  }
  const StringRef target = allocator->getName();
  if (target != alias && !(is_void_gpu_alloc && target == base)) {
    return nullptr;
  }

  // The nested lookup may have grown the map and invalidated the original iterator.
  wrappers[&wrapper] = allocator;
  return allocator;
}

std::optional<MemOpKind> GpuMemOpHandler::allocationKind(const CallBase& call, const MemOps& operations) {
  const auto* callee = call.getCalledFunction();
  if (callee == nullptr) {
    return {};
  }

  // At site B in the class example, follow hipHostMalloc<void> to the underlying C allocator.
  if (const Function* forwarded = forwardedAllocator(*callee, operations)) {
    callee = forwarded;
  }

  // Classify direct and wrapped calls using the same GPU allocator registry.
  const auto kind = operations.allocKind(callee->getName());
  if (!kind || !is_kind(*kind, MemOpKind::GpuMallocLike)) {
    return {};
  }

  // Suppress site A when the enclosing wrapper's callers will already track the allocation.
  if (forwardedAllocator(*call.getFunction(), operations) != nullptr) {
    return {};
  }

  // Track this call, including site A when forwarding is unsafe.
  return kind;
}

}  // namespace typeart::analysis
