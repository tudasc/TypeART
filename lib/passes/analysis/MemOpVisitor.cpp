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

#include "MemOpVisitor.h"

#include "analysis/MemOpData.h"
#include "compat/CallSite.h"
#include "configuration/Configuration.h"
#include "support/ConfigurationBase.h"
#include "support/Error.h"
#include "support/GpuUtil.h"
#include "support/Logger.h"
#include "support/TypeUtil.h"
#include "support/Util.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"

#include <llvm/IR/Instruction.h>
#include <llvm/Support/Error.h>
#include <type_traits>

#if LLVM_VERSION_MAJOR >= 12
#include "llvm/Analysis/ValueTracking.h"  // llvm::findAllocaForValue
#else
#include "llvm/Transforms/Utils/Local.h"  // llvm::findAllocaForValue
#endif
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <optional>

namespace typeart::analysis {

using namespace llvm;

MemOpVisitor::MemOpVisitor() : MemOpVisitor(true, true) {
}

MemOpVisitor::MemOpVisitor(const config::Configuration& config)
    : MemOpVisitor(config[config::ConfigStdArgs::stack], config[config::ConfigStdArgs::heap],
                   config[config::ConfigStdArgs::gpu]) {
}
MemOpVisitor::MemOpVisitor(bool stack, bool heap) : MemOpVisitor(stack, heap, true) {
}

MemOpVisitor::MemOpVisitor(bool stack, bool heap, bool gpu)
    : collect_allocas(stack), collect_heap(heap), collect_gpu(gpu) {
}

void MemOpVisitor::collect(llvm::Function& function) {
  visit(function);

  for (auto& [lifetime, alloc] : lifetime_starts) {
    auto* data = llvm::find_if(
        allocas, [alloc_ = std::ref(alloc)](const AllocaData& alloca_data) { return alloca_data.alloca == alloc_; });
    if (data != std::end(allocas)) {
      data->lifetime_start.insert(lifetime);
    }
  }

  for (const auto& alloc : allocas) {
    if (alloc.lifetime_start.size() > 1) {
      LOG_DEBUG("Lifetime: " << alloc.lifetime_start.size());
      LOG_DEBUG(*alloc.alloca);
      for (auto* lifetime : alloc.lifetime_start) {
        LOG_DEBUG(*lifetime);
      }
    }
  }
}

void MemOpVisitor::collectGlobals(Module& module) {
  for (auto& g : module.globals()) {
    globals.emplace_back(GlobalData{&g});
  }
}

namespace {

const Value* forwarded_argument(const Value* value) {
  const auto* load = dyn_cast<LoadInst>(value);
  if (load == nullptr) {
    return value;
  }

  // At O0, Clang forwards parameters through stack slots.
  const auto* slot = dyn_cast<AllocaInst>(load->getPointerOperand());
  if (slot == nullptr) {
    return nullptr;
  }

  const StoreInst* argument_store = nullptr;
  for (const auto* user : slot->users()) {
    if (const auto* store = dyn_cast<StoreInst>(user)) {
      if (argument_store != nullptr || !store->isSimple() || store->getPointerOperand() != slot ||
          !store->comesBefore(load)) {
        return nullptr;
      }
      argument_store = store;
    } else if (const auto* slot_load = dyn_cast<LoadInst>(user); slot_load == nullptr || !slot_load->isSimple()) {
      return nullptr;
    }
  }
  return argument_store == nullptr ? nullptr : argument_store->getValueOperand();
}

const CallInst* forwarded_gpu_allocation(const Function& wrapper, MemOpKind kind) {
  if (!wrapper.hasLocalLinkage() || wrapper.size() != 1 || wrapper.isVarArg()) {
    return nullptr;
  }

  const auto* returned   = dyn_cast<ReturnInst>(wrapper.front().getTerminator());
  const auto* allocation = returned == nullptr ? nullptr : dyn_cast_or_null<CallInst>(returned->getReturnValue());
  const auto* callee     = allocation == nullptr ? nullptr : allocation->getCalledFunction();
  const bool hip         = kind == MemOpKind::HipMallocLike;
  if (callee == nullptr || callee->getName() != (hip ? "hipHostMalloc" : "cudaMalloc") ||
      wrapper.arg_size() != (hip ? 3 : 2) || allocation->arg_size() != wrapper.arg_size() ||
      !allocation->getType()->isIntegerTy() || !wrapper.getArg(0)->getType()->isPointerTy() ||
      !wrapper.getArg(1)->getType()->isIntegerTy()) {
    return nullptr;
  }

  // Make sure moving the callback across the wrapper cannot change what it observes.
  if (!llvm::all_of(wrapper.front(), [allocation, returned](const Instruction& instruction) {
        if (&instruction == allocation || &instruction == returned || isa<AllocaInst, DbgInfoIntrinsic>(instruction)) {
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
    return nullptr;
  }

  for (const auto& argument : wrapper.args()) {
    if (forwarded_argument(allocation->getArgOperand(argument.getArgNo())) != &argument) {
      return nullptr;
    }
  }

  if (!llvm::all_of(wrapper.uses(), [](const Use& use) {
        const auto* call = dyn_cast<CallInst>(use.getUser());
        return call != nullptr && call->isCallee(&use) && !call->isMustTailCall();
      })) {
    return nullptr;
  }
  return allocation;
}

}  // namespace

const CallBase* MemOpVisitor::forwardedGpuAllocation(const Function& wrapper, MemOpKind kind) {
  const auto [entry, inserted] = forwarded_gpu_allocations.try_emplace(&wrapper, nullptr);
  if (inserted) {
    entry->second = forwarded_gpu_allocation(wrapper, kind);
  }
  return entry->second;
}

void MemOpVisitor::visitCallBase(llvm::CallBase& cb) {
  const auto* called_function = cb.getCalledFunction();
  if (!collect_heap || called_function == nullptr) {
    return;
  }
  if (!collect_gpu && gpu::is_gpu_function(*called_function)) {
    return;
  }

  const auto name = called_function->getName();
  if (const auto alloc_kind = mem_operations.allocKind(name)) {
    if (is_kind(*alloc_kind, MemOpKind::GpuMallocLike) &&
        gpu::void_malloc_wrapper_kind(cb.getFunction()->getName()) == alloc_kind &&
        forwardedGpuAllocation(*cb.getFunction(), *alloc_kind) == &cb) {
      return;
    }
    visitMallocLike(cb, *alloc_kind);
  } else if (const auto free_kind = mem_operations.deallocKind(name)) {
    visitFreeLike(cb, *free_kind);
  } else if (collect_gpu && called_function->hasLocalLinkage()) {
    if (const auto wrapper_kind = gpu::void_malloc_wrapper_kind(name);
        wrapper_kind && forwardedGpuAllocation(*called_function, *wrapper_kind) != nullptr) {
      visitMallocLike(cb, *wrapper_kind);
    }
  }
}

template <class InstTy>
std::optional<InstTy*> getSingleUserAs(llvm::Instruction* value) {
  auto users            = value->users();
  const auto num_stores = llvm::count_if(users, [](llvm::User* use) { return llvm::isa<InstTy>(*use); });
  RETURN_NONE_IF((num_stores == 0), "Expected a single store on call \"{0}\". It has no users!", *value);

  const auto num_asan_call = llvm::count_if(users, [](llvm::User* user) {
    CallSite csite(user);
    if (!(csite.isCall() || csite.isInvoke()) || csite.getCalledFunction() == nullptr) {
      return false;
    }
    const auto name = csite.getCalledFunction()->getName();
    return util::starts_with_any_of(name, "__asan");
  });

  RETURN_NONE_IF(num_asan_call > 1, "Expected one ASAN call for array cookie.");

  auto* target_instruction =
      dyn_cast<InstTy>(*llvm::find_if(users, [](llvm::User* use) { return llvm::isa<InstTy>(*use); }));

  if constexpr (std::is_same_v<InstTy, llvm::StoreInst>) {
    // if (llvm::isa<CallBase>(value)) {
    RETURN_NONE_IF((target_instruction->getValueOperand() == value),
                   "Did not expect malloc-like \"{0}\" as store value operand.", *value);
    // }
  }

  if (num_asan_call != 0) {
    const auto* asan_call = dyn_cast<CallBase>(*llvm::find_if(users, [](llvm::User* user) {
      CallSite csite(user);
      if (!(csite.isCall() || csite.isInvoke()) || csite.getCalledFunction() == nullptr) {
        return false;
      }
      const auto name = csite.getCalledFunction()->getName();
      return util::starts_with_any_of(name, "__asan");
    }));
    if constexpr (std::is_same_v<InstTy, llvm::StoreInst>) {
      RETURN_NONE_IF(target_instruction->getPointerOperand() != asan_call->getArgOperand(0),
                     "Expected a single user on value \"{0}\" but found multiple potential candidates!", *value);
    } else {
      if constexpr (std::is_same_v<InstTy, llvm::BitCastInst>) {
        RETURN_NONE_IF(target_instruction != asan_call->getArgOperand(0),
                       "Expected a single user on value \"{0}\" but found multiple potential candidates!", *value);
      }
    }
  }

  return {target_instruction};
}

using MallocGeps   = SmallPtrSet<GetElementPtrInst*, 2>;
using MallocBcasts = SmallPtrSet<BitCastInst*, 4>;

// std::pair<MallocGeps, MallocBcasts> collectRelevantMallocUsers(llvm::CallBase& ci) {
//   auto geps   = MallocGeps{};
//   auto bcasts = MallocBcasts{};
//   for (auto user : ci.users()) {
//     // Simple case: Pointer is immediately casted
//     if (auto inst = dyn_cast<BitCastInst>(user)) {
//       bcasts.insert(inst);
//     }
//     // Pointer is first stored, then loaded and subsequently casted
//     if (auto storeInst = dyn_cast<StoreInst>(user)) {
//       auto storeAddr = storeInst->getPointerOperand();
//       if (!(storeAddr == nullptr || llvm::isa<llvm::ConstantPointerNull>(storeAddr))) {
//         for (auto storeUser : storeAddr->users()) {  // TODO: Ensure that load occurs after store?
//           if (auto loadInst = dyn_cast<LoadInst>(storeUser)) {
//             for (auto loadUser : loadInst->users()) {
//               if (auto bcastInst = dyn_cast<BitCastInst>(loadUser)) {
//                 // LOG_MSG(*bcastInst)
//                 bcasts.insert(bcastInst);
//               }
//             }
//           }
//         }
//       } else {
//         LOG_DEBUG("Null, must skip")
//       }
//     }
//     // GEP indicates that an array cookie is added to the allocation. (Fixes #13)
//     if (auto gep = dyn_cast<GetElementPtrInst>(user)) {
//       geps.insert(gep);
//     }
//   }
//   return {geps, bcasts};
// }

void collect_casts_from_stack(llvm::StoreInst* store_inst, MallocBcasts& out_bcasts) {
  auto* slot = store_inst->getPointerOperand();

  // Guard: Skip invalid or null storage locations
  if (llvm::isa<llvm::ConstantPointerNull>(slot)) {
    LOG_DEBUG("Skipping null storage");
    return;
  }

  for (auto* slot_user : slot->users()) {
    // TODO: Ensure that load occurs after store?
    if (auto* load_inst = llvm::dyn_cast<llvm::LoadInst>(slot_user)) {
      for (auto* load_user : load_inst->users()) {
        if (auto* bit_cast = llvm::dyn_cast<llvm::BitCastInst>(load_user)) {
          out_bcasts.insert(bit_cast);
        }
      }
    }
  }
}

std::pair<MallocGeps, MallocBcasts> collectRelevantMallocUsers(llvm::CallBase& call_inst, MemOpKind kind) {
  auto geps   = MallocGeps{};
  auto bcasts = MallocBcasts{};

  if (is_kind(kind, MemOpKind::GpuMallocLike)) {
    if (auto bitcast = gpu::bitcast_for(call_inst, kind); bitcast.has_value()) {
      bcasts.insert(*bitcast);
    }
    return {geps, bcasts};
  }

  for (auto* user : call_inst.users()) {
    if (auto* bit_cast = llvm::dyn_cast<llvm::BitCastInst>(user)) {
      bcasts.insert(bit_cast);
    } else if (auto* gep_inst = llvm::dyn_cast<llvm::GetElementPtrInst>(user)) {
      geps.insert(gep_inst);
    } else if (auto* store_inst = llvm::dyn_cast<llvm::StoreInst>(user)) {
      collect_casts_from_stack(store_inst, bcasts);
    }
  }

  return {geps, bcasts};
}

std::optional<ArrayCookieData> handleUnpaddedArrayCookie(llvm::CallBase& ci, const MallocGeps& geps,
                                                         MallocBcasts& bcasts, BitCastInst*& primary_cast) {
  using namespace util::type;
#if LLVM_VERSION_MAJOR < 15
  // We expect only the bitcast to size_t for the array cookie store.
  RETURN_NONE_IF(bcasts.size() != 1, "Couldn't identify bitcast instruction of an unpadded array cookie!");
  auto cookie_bcast = *bcasts.begin();
  RETURN_NONE_IF(!isi64Ptr(cookie_bcast->getDestTy()), "Found non-i64Ptr bitcast instruction for an array cookie!");

  auto cookie_store = getSingleUserAs<StoreInst>(cookie_bcast);
  RETURN_ON_NONE(cookie_store);

  auto array_gep = *geps.begin();
  RETURN_NONE_IF(array_gep->getNumIndices() != 1, "Found multidimensional array cookie gep!");

  auto array_bcast = getSingleUserAs<BitCastInst>(array_gep);
  RETURN_ON_NONE(array_bcast);

  bcasts.insert(*array_bcast);
  primary_cast = *array_bcast;
#else
  auto cookie_store = getSingleUserAs<StoreInst>(&ci);
  RETURN_ON_NONE(cookie_store);
  // RETURN_NONE_IF(cookie_store.get()->getValueOperand() == &ci, "Cookie store has CallBase as value operand.")
  auto array_gep = *geps.begin();
  RETURN_NONE_IF(array_gep->getNumIndices() != 1, "Found multidimensional array cookie gep!");
#endif
  return {ArrayCookieData{*cookie_store, array_gep}};
}

std::optional<ArrayCookieData> handlePaddedArrayCookie(llvm::CallBase& ci, const MallocGeps& geps, MallocBcasts& bcasts,
                                                       BitCastInst*& primary_cast) {
  using namespace util::type;
#if LLVM_VERSION_MAJOR < 15
  // We expect bitcasts only after the GEP instructions in this case.
  RETURN_NONE_IF(!bcasts.empty(), "Found unrelated bitcast instructions on a padded array cookie!");

  auto gep_it     = geps.begin();
  auto array_gep  = *gep_it++;
  auto cookie_gep = *gep_it++;

  auto cookie_bcast = getSingleUserAs<BitCastInst>(cookie_gep);
  RETURN_ON_NONE(cookie_bcast);
  RETURN_NONE_IF(!isi64Ptr((*cookie_bcast)->getDestTy()), "Found non-i64Ptr bitcast instruction for an array cookie!");

  auto cookie_store = getSingleUserAs<StoreInst>(*cookie_bcast);
  RETURN_ON_NONE(cookie_store);
  RETURN_NONE_IF(array_gep->getNumIndices() != 1, "Found multidimensional array cookie gep!");

  auto array_bcast = getSingleUserAs<BitCastInst>(array_gep);
  RETURN_ON_NONE(array_bcast);

  bcasts.insert(*array_bcast);
  primary_cast = *array_bcast;
#else
  auto gep_it       = geps.begin();
  auto array_gep    = *gep_it++;
  auto cookie_gep   = *gep_it++;
  auto cookie_store = getSingleUserAs<StoreInst>(cookie_gep);
  RETURN_ON_NONE(cookie_store);
  RETURN_NONE_IF(array_gep->getNumIndices() != 1, "Found multidimensional array cookie gep!");
#endif
  return {ArrayCookieData{*cookie_store, array_gep}};
}

std::optional<ArrayCookieData> handleArrayCookie(llvm::CallBase& ci, const MallocGeps& geps, MallocBcasts& bcasts,
                                                 BitCastInst*& primary_cast) {
  if (geps.size() == 1) {
    return handleUnpaddedArrayCookie(ci, geps, bcasts, primary_cast);
  } else if (geps.size() == 2) {
    return handlePaddedArrayCookie(ci, geps, bcasts, primary_cast);
  } else if (geps.size() > 2) {
    // Found a case where the address of an allocation is used more than two
    // times as an argument to a GEP instruction. This is unexpected as at most
    // two GEPs, for calculating the offsets of an array cookie itself and the
    // array pointer, are expected.
    auto exit_on_error = llvm::ExitOnError{"Array Cookie Detection failed!"};
    auto err           = "Expected at most two GEP instructions!";
    LOG_FATAL(err);
    exit_on_error({error::make_string_error(err)});
    return {};
  }
  return {};
}

void MemOpVisitor::visitMallocLike(llvm::CallBase& ci, MemOpKind k) {
  auto [geps, bcasts] = collectRelevantMallocUsers(ci, k);
  auto primary_cast   = bcasts.empty() ? nullptr : *bcasts.begin();
  auto array_cookie   = handleArrayCookie(ci, geps, bcasts, primary_cast);
  if (primary_cast == nullptr) {
    LOG_DEBUG("Primary bitcast null: " << ci)
  }
  mallocs.push_back(MallocData{&ci, array_cookie, primary_cast, bcasts, k, isa<InvokeInst>(ci)});
}

void MemOpVisitor::visitFreeLike(llvm::CallBase& ci, MemOpKind k) {
  //  LOG_DEBUG(ci.getCalledFunction()->getName());
  MemOpKind kind = k;

  // FIXME is that superfluous?
  if (auto f = ci.getCalledFunction()) {
    auto dkind = mem_operations.deallocKind(f->getName());
    if (dkind) {
      kind = dkind.value();
    }
  }

  auto gep              = dyn_cast<GetElementPtrInst>(ci.getArgOperand(0));
  auto array_cookie_gep = gep != nullptr ? std::optional<llvm::GetElementPtrInst*>{gep} : std::nullopt;
  frees.emplace_back(FreeData{&ci, array_cookie_gep, kind, isa<InvokeInst>(ci)});
}

// void MemOpVisitor::visitIntrinsicInst(llvm::IntrinsicInst& ii) {
//
//}

void MemOpVisitor::visitAllocaInst(llvm::AllocaInst& ai) {
  if (!collect_allocas) {
    return;
  }
  //  LOG_DEBUG("Found alloca " << ai);
  Value* arraySizeOperand = ai.getArraySize();
  size_t arraySize{0};
  bool is_vla{false};
  if (auto arraySizeConst = llvm::dyn_cast<ConstantInt>(arraySizeOperand)) {
    arraySize = arraySizeConst->getZExtValue();
  } else {
    is_vla = true;
  }

  allocas.push_back({&ai, arraySize, is_vla});
  //  LOG_DEBUG("Alloca: " << util::dump(ai) << " -> lifetime marker: " << util::dump(lifetimes));
}

void MemOpVisitor::visitIntrinsicInst(llvm::IntrinsicInst& inst) {
  if (inst.getIntrinsicID() != Intrinsic::lifetime_start) {
    return;
  }
  AllocaInst* alloca{nullptr};
#if LLVM_VERSION_MAJOR > 21
  auto* operand = inst.getArgOperand(0);
  alloca        = llvm::findAllocaForValue(operand);
#elif LLVM_VERSION_MAJOR >= 12
  auto* operand = inst.getOperand(1);
  alloca        = llvm::findAllocaForValue(operand);
#else
  auto* operand = inst.getOperand(1);
  DenseMap<Value*, AllocaInst*> alloca_for_value;
  alloca = llvm::findAllocaForValue(operand, alloca_for_value);
#endif

  if (alloca != nullptr) {
    lifetime_starts.emplace_back(&inst, alloca);
  }
}
void MemOpVisitor::clear() {
  allocas.clear();
  mallocs.clear();
  frees.clear();
}

}  // namespace typeart::analysis
