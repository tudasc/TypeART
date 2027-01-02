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

#include "MemOpInstrumentation.h"

#include "Instrumentation.h"
#include "InstrumentationHelper.h"
#include "TransformUtil.h"
#include "TypeARTFunctions.h"
#include "TypeInterface.h"
#include "analysis/MemOpData.h"
#include "configuration/Configuration.h"
#include "instrumentation/CallBackFunctionInserter.h"
#include "instrumentation/TypeIDProvider.h"
#include "support/ConfigurationBase.h"
#include "support/Logger.h"
#include "support/OmpUtil.h"
#include "support/Util.h"
#include "typegen/TypeGenerator.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include <llvm/IR/InstrTypes.h>
#include <memory>
#include <string>

namespace llvm {
class Value;
}  // namespace llvm

using namespace llvm;

namespace typeart {

namespace {
Instruction* mpi_return_insert_point(CallBase* call) {
  if (auto* invoke = dyn_cast<InvokeInst>(call)) {
    auto* normal_edge = SplitEdge(invoke->getParent(), invoke->getNormalDest());
    return &*normal_edge->getFirstInsertionPt();
  }
  return call->getNextNode();
}

void insert_on_success(IRBuilder<>& builder, Instruction* call, Instruction* insert_before) {
  auto* success   = builder.CreateICmpEQ(call, ConstantInt::get(call->getType(), 0));
  auto* then_term = SplitBlockAndInsertIfThen(success, insert_before, false);
  builder.SetInsertPoint(then_term);
}
}  // namespace

MemOpInstrumentation::MemOpInstrumentation(const config::Configuration& typeart_conf, TAFunctionQuery* fquery,
                                           InstrumentationHelper& instr,
                                           std::unique_ptr<InstrumentationInserter> function_instrumenter)
    : MemoryInstrument(),
      typeart_config(typeart_conf),
      function_query(fquery),
      instrumentation_helper(&instr),
      function_instrumenter_(std::move(function_instrumenter)) {
  instrument_lifetime = typeart_config[config::ConfigStdArgs::stack_lifetime];
}

InstrCount MemOpInstrumentation::instrumentHeap(const HeapArgList& heap) {
  InstrCount counter{0};

  for (const auto& [malloc, args] : heap) {
    auto kind = malloc.kind;
    Instruction* malloc_call{nullptr};
    if (is_kind(kind, MemOpKind::OutParamMallocLike)) {
      malloc_call = llvm::cast<Instruction>(malloc.call);
    } else {
      malloc_call = args.get_as<llvm::Instruction>(ArgMap::ID::pointer);
    }

    Instruction* insertBefore = malloc_call->getNextNode();
    if (kind == MemOpKind::MpiMallocLike) {
      insertBefore = mpi_return_insert_point(malloc.call);
    } else if (malloc.array_cookie) {
      insertBefore = malloc.array_cookie.value().array_ptr_gep->getNextNode();
    } else {
      if (malloc.is_invoke) {
        const auto* inv = dyn_cast<InvokeInst>(malloc_call);
        insertBefore    = &(*inv->getNormalDest()->getFirstInsertionPt());
      }
    }

    IRBuilder<> IRB(insertBefore);

    auto typeid_value    = args.get_as<ConstantInt>(ArgMap::ID::type_id);
    auto type_size_value = args.get_value(ArgMap::ID::type_size);
    Value* pointer_value = args.get_value(ArgMap::ID::pointer);

    bool single_byte_type{false};
    bool zero_size_type{false};
    if (auto* const_int = llvm::dyn_cast<ConstantInt>(type_size_value)) {
      single_byte_type = const_int->equalsInt(1);
      zero_size_type   = const_int->equalsInt(0);
    }

    Value* element_count{nullptr};
    bool use_bytes_callback{false};

    // auto parent_f = malloc.call->getFunction();
    // const bool omp = util::omp::isOmpContext(parent_f);

    const auto calculate_element_count = [&](const auto bytes) -> Value* {
      if (zero_size_type) {
        // Unknown (forward-declared) or empty type at compile time: defer division to the runtime
        // so cross-TU definitions resolve the true element count without div-by-zero.
        use_bytes_callback = true;
        return bytes;
      }
      if (!single_byte_type) {
        return IRB.CreateUDiv(bytes, type_size_value);
      }
      return bytes;
    };

    switch (kind) {
      case MemOpKind::AlignedAllocLike:
        [[fallthrough]];
      case MemOpKind::NewLike:
        [[fallthrough]];
      case MemOpKind::MallocLike: {
        element_count = args.lookup(ArgMap::ID::element_count);
        if (element_count == nullptr) {
          auto bytes    = args.get_value(ArgMap::ID::byte_count);  // can be null (for calloc, realloc)
          element_count = calculate_element_count(bytes);
        }
        break;
      }
      case MemOpKind::CallocLike: {
        auto elems     = args.get_value(ArgMap::ID::element_count);
        auto elem_size = args.get_value(ArgMap::ID::calloc_elem_size);
        bool elem_size_is_one{false};
        bool matches_type_size{false};
        if (auto* const_elem_size = llvm::dyn_cast<ConstantInt>(elem_size)) {
          elem_size_is_one = const_elem_size->equalsInt(1);
          if (!zero_size_type) {
            if (auto* const_type_size = llvm::dyn_cast<ConstantInt>(type_size_value)) {
              matches_type_size = const_elem_size->equalsInt(const_type_size->getZExtValue());
            }
          }
        }
        if (matches_type_size) {
          element_count = elems;
        } else {
          auto bytes    = elem_size_is_one ? elems : IRB.CreateMul(elems, elem_size);
          element_count = calculate_element_count(bytes);
        }
        break;
      }
      case MemOpKind::ReallocLike: {
        auto bytes                 = args.get_value(ArgMap::ID::byte_count);
        auto target_memory_address = args.get_value(ArgMap::ID::realloc_ptr);
        element_count              = calculate_element_count(bytes);

        IRBuilder<> free_before_realloc(malloc_call);
        function_instrumenter_->insert_free_instrumentation(free_before_realloc, llvm::dyn_cast<CallBase>(malloc_call),
                                                            target_memory_address);
        break;
      }
      case MemOpKind::CudaMallocLike:
        [[fallthrough]];
      case MemOpKind::HipMallocLike:
        [[fallthrough]];
      case MemOpKind::MpiMallocLike: {
        insert_on_success(IRB, malloc_call, insertBefore);

        auto* runtime_ptr_type = instrumentation_helper->getTypeFor(IType::ptr);
#if LLVM_VERSION_MAJOR >= 15
        auto* loaded_ptr = IRB.CreateLoad(runtime_ptr_type, pointer_value);
#else
        auto* pointer_slot_type = llvm::PointerType::get(runtime_ptr_type, 0);
        auto* pointer_slot      = IRB.CreateBitOrPointerCast(pointer_value, pointer_slot_type);
        auto* loaded_ptr        = IRB.CreateLoad(runtime_ptr_type, pointer_slot);
#endif
        pointer_value = IRB.CreateBitOrPointerCast(loaded_ptr, instrumentation_helper->getTypeFor(IType::ptr));
        auto* bytes   = args.get_value(ArgMap::ID::byte_count);
        if (kind == MemOpKind::MpiMallocLike) {
          bytes = IRB.CreateZExtOrTrunc(bytes, type_size_value->getType());
          // A successful zero-byte MPI allocation can return a null pointer.
          auto* nonnull   = IRB.CreateIsNotNull(pointer_value);
          auto* then_term = SplitBlockAndInsertIfThen(nonnull, &*IRB.GetInsertPoint(), false);
          IRB.SetInsertPoint(then_term);
        }
        element_count = calculate_element_count(bytes);
        break;
      }
      default:
        LOG_ERROR("Unknown malloc kind. Not instrumenting. " << util::dump(*malloc_call));
        continue;
    }

    function_instrumenter_->insert_heap_instrumentation(
        IRB, malloc.call, {pointer_value, element_count, typeid_value, use_bytes_callback});

    // const auto callback_id = ifunc_for_function(IFunc::heap, malloc.call);
    // auto type_id_param     = function_instrumenter->getOrRegister(typeid_value);
    // IRB.CreateCall(function_query->getFunctionFor(callback_id),
    //                ArrayRef<Value*>{malloc_call, type_id_param, element_count});
    ++counter;
  }

  return counter;
}

InstrCount MemOpInstrumentation::instrumentFree(const FreeArgList& frees) {
  InstrCount counter{0};
  for (const auto& [fdata, args] : frees) {
    auto free_call       = fdata.call;
    const bool is_invoke = fdata.is_invoke;

    Instruction* insertBefore = free_call->getNextNode();
    if (fdata.kind == MemOpKind::MpiFreeLike) {
      insertBefore = mpi_return_insert_point(free_call);
    } else if (is_invoke) {
      auto* inv    = dyn_cast<InvokeInst>(free_call);
      insertBefore = &(*inv->getNormalDest()->getFirstInsertionPt());
    }

    Value* free_arg{nullptr};
    switch (fdata.kind) {
      case MemOpKind::MpiFreeLike:
        [[fallthrough]];
      case MemOpKind::DeleteLike:
        [[fallthrough]];
      case MemOpKind::FreeLike:
        free_arg = args.get_value(ArgMap::ID::pointer);
        break;
      default:
        LOG_ERROR("Unknown free kind. Not instrumenting. " << util::dump(*free_call));
        continue;
    }

    IRBuilder<> IRB(insertBefore);
    if (fdata.kind == MemOpKind::MpiFreeLike) {
      insert_on_success(IRB, free_call, insertBefore);
    }

    function_instrumenter_->insert_free_instrumentation(IRB, fdata.call, free_arg);

    // auto parent_f          = fdata.call->getFunction();
    // const auto callback_id = util::omp::isOmpContext(parent_f) ? IFunc::free_omp : IFunc::free;
    // const auto callback_id = ifunc_for_function(IFunc::free, fdata.call);

    // IRB.CreateCall(function_query->getFunctionFor(callback_id), ArrayRef<Value*>{free_arg});
    ++counter;
  }

  return counter;
}

InstrCount MemOpInstrumentation::instrumentStack(const StackArgList& stack) {
  using namespace transform;
  InstrCount counter{0};
  StackCounter::StackOpCounter allocCounts;
  Function* function{nullptr};
  for (const auto& [sdata, args] : stack) {
    auto* alloca         = args.get_as<Instruction>(ArgMap::ID::pointer);
    auto* typeIdConst    = args.get_value(ArgMap::ID::type_id);
    auto* numElementsVal = args.get_value(ArgMap::ID::element_count);

    const auto instrument_stack = [&](IRBuilder<>& IRB, Value* data_ptr, Instruction* anchor) {
      // const auto callback_id = util::omp::isOmpContext(anchor->getFunction()) ? IFunc::stack_omp : IFunc::stack;
      // const auto callback_id = ifunc_for_function(IFunc::stack, alloca);
      // auto type_id_param     = function_instrumenter->getOrRegister(typeIdConst);
      // IRB.CreateCall(function_query->getFunctionFor(callback_id),
      //                ArrayRef<Value*>{data_ptr, type_id_param, numElementsVal});
      function_instrumenter_->insert_stack_instrumentation(IRB, alloca, {data_ptr, numElementsVal, typeIdConst});
      ++counter;

      auto* bblock = anchor->getParent();
      allocCounts[bblock]++;
      if (function == nullptr) {
        function = bblock->getParent();
      }
    };

    const auto& lifetime_starts = sdata.lifetime_start;
    if (lifetime_starts.empty() || !instrument_lifetime) {
      IRBuilder<> IRB(alloca->getNextNode());
      auto* data_ptr = IRB.CreateBitOrPointerCast(alloca, instrumentation_helper->getTypeFor(IType::ptr));
      instrument_stack(IRB, data_ptr, alloca);
    } else {
      for (auto* lifetime_s : lifetime_starts) {
        IRBuilder<> IRB(lifetime_s->getNextNode());
#if LLVM_VERSION_MAJOR < 22
        auto ptr = lifetime_s->getOperand(1);
#else
        auto ptr = lifetime_s->getArgOperand(0);
#endif
        instrument_stack(IRB, ptr, lifetime_s->getNextNode());
      }
    }
  }

  if (function != nullptr) {
    StackCounter scount(function, instrumentation_helper, function_query);
    scount.addStackHandling(allocCounts);
  }

  return counter;
}

InstrCount MemOpInstrumentation::instrumentGlobal(const GlobalArgList& globals) {
  InstrCount counter{0};

  const auto instrumentGlobalsInCtor = [&](auto& IRB) {
    for (const auto& [gdata, args] : globals) {
      // Instruction* global = args.get_as<llvm::Instruction>("pointer");
      auto global         = gdata.global;
      auto typeIdConst    = args.get_value(ArgMap::ID::type_id);
      auto numElementsVal = args.get_value(ArgMap::ID::element_count);
      auto globalPtr      = IRB.CreateBitOrPointerCast(global, instrumentation_helper->getTypeFor(IType::ptr));
      // const auto callback_id = ifunc_for_function(IFunc::global, global);
      // auto type_id_param     = function_instrumenter->getOrRegister(typeIdConst);
      // IRB.CreateCall(function_query->getFunctionFor(callback_id),
      //                ArrayRef<Value*>{globalPtr, type_id_param, numElementsVal});
      function_instrumenter_->insert_global_instrumentation(IRB, global, {globalPtr, numElementsVal, typeIdConst});
      ++counter;
    }
  };

  const auto makeCtorFuncBody = [&]() -> BasicBlock* {
    auto m  = instrumentation_helper->getModule();
    auto& c = m->getContext();
    auto ctorFunctionName =
        "__typeart_init_module_globals";  // + m->getSourceFileName();  // needed -- will not work with piping?

    FunctionType* ctorType = FunctionType::get(llvm::Type::getVoidTy(c), false);
    Function* ctorFunction = Function::Create(ctorType, Function::InternalLinkage, ctorFunctionName, m);

    BasicBlock* entry = BasicBlock::Create(c, "entry", ctorFunction);

    // Priority 1 runs after the type-registration ctor (i.e., __typeart_init_module_type_globals,
    // with priority 0 in TypeIDProvider.cpp), whose types this ctor's callbacks rely on.
    llvm::appendToGlobalCtors(*m, ctorFunction, 1, nullptr);

    return entry;
  };

  auto* entry = makeCtorFuncBody();
  IRBuilder<> IRB(entry);
  instrumentGlobalsInCtor(IRB);
  IRB.CreateRetVoid();

  return counter;
}

}  // namespace typeart
