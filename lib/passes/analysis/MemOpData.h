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

#ifndef TYPEART_MEMOPDATA_H
#define TYPEART_MEMOPDATA_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <optional>

namespace llvm {
class CallBase;
class Function;
class BitCastInst;
class AllocaInst;
class GlobalVariable;
class StoreInst;
class Value;
class GetElementPtrInst;
class IntrinsicInst;
}  // namespace llvm

namespace typeart {
using FunctionPredicate = llvm::function_ref<bool(const llvm::Function&)>;

enum class MemOpKind : uint16_t {
  NewLike            = 1 << 0,            // allocates, never null
  MallocLike         = 1 << 1 | NewLike,  // allocates, maybe null
  AlignedAllocLike   = 1 << 2,            // allocates aligned, maybe null
  CallocLike         = 1 << 3,            // allocates zeroed
  ReallocLike        = 1 << 4,            // re-allocated (existing) memory
  FreeLike           = 1 << 5,            // free memory
  DeleteLike         = 1 << 6,            // delete (cpp) memory
  CudaMallocLike     = 1 << 7,            // cuda out-parameter allocation
  HipMallocLike      = 1 << 8,            // hip out-parameter allocation
  MallocOrCallocLike = MallocLike | CallocLike | AlignedAllocLike,
  AllocLike          = MallocOrCallocLike,
  AnyAlloc           = AllocLike | ReallocLike,
  AnyFree            = FreeLike | DeleteLike,
  GpuMallocLike      = CudaMallocLike | HipMallocLike
};

inline bool is_kind(MemOpKind kind, MemOpKind mask) {
  return (static_cast<std::underlying_type_t<MemOpKind>>(kind) &
          static_cast<std::underlying_type_t<MemOpKind>>(mask)) != 0;
}

struct MemOps {
  inline std::optional<MemOpKind> kind(llvm::StringRef function) const {
    if (auto alloc = allocKind(function)) {
      return alloc;
    }
    if (auto dealloc = deallocKind(function)) {
      return dealloc;
    }
    return {};
  }

  inline std::optional<MemOpKind> allocKind(llvm::StringRef function) const {
    if (auto it = alloc_map.find(function); it != std::end(alloc_map)) {
      return {(*it).second};
    }
    return {};
  }

  inline std::optional<MemOpKind> deallocKind(llvm::StringRef function) const {
    if (auto it = dealloc_map.find(function); it != std::end(dealloc_map)) {
      return {(*it).second};
    }
    return {};
  }

  const llvm::StringMap<MemOpKind>& allocs() const {
    return alloc_map;
  }

  const llvm::StringMap<MemOpKind>& deallocs() const {
    return dealloc_map;
  }

 private:
  //clang-format off
  const llvm::StringMap<MemOpKind> alloc_map{
      {"malloc", MemOpKind::MallocLike},
      {"calloc", MemOpKind::CallocLike},
      {"realloc", MemOpKind::ReallocLike},
      {"aligned_alloc", MemOpKind::AlignedAllocLike},
      {"_Znwm", MemOpKind::NewLike},                                 /*new(unsigned long)*/
      {"_Znwj", MemOpKind::NewLike},                                 /*new(unsigned int)*/
      {"_Znam", MemOpKind::NewLike},                                 /*new[](unsigned long)*/
      {"_Znaj", MemOpKind::NewLike},                                 /*new[](unsigned int)*/
      {"_ZnwjRKSt9nothrow_t", MemOpKind::MallocLike},                /*new(unsigned int, nothrow)*/
      {"_ZnwmRKSt9nothrow_t", MemOpKind::MallocLike},                /*new(unsigned long, nothrow)*/
      {"_ZnajRKSt9nothrow_t", MemOpKind::MallocLike},                /*new[](unsigned int, nothrow)*/
      {"_ZnamRKSt9nothrow_t", MemOpKind::MallocLike},                /*new[](unsigned long, nothrow)*/
      {"_ZnwjSt11align_val_t", MemOpKind::NewLike},                  /*new(unsigned int, align_val_t)*/
      {"_ZnwjSt11align_val_tRKSt9nothrow_t", MemOpKind::MallocLike}, /*new(unsigned int, align_val_t, nothrow)*/
      {"_ZnwmSt11align_val_t", MemOpKind::NewLike},                  /*new(unsigned long, align_val_t)*/
      {"_ZnwmSt11align_val_tRKSt9nothrow_t", MemOpKind::MallocLike}, /*new(unsigned long, align_val_t, nothrow)*/
      {"_ZnajSt11align_val_t", MemOpKind::NewLike},                  /*new[](unsigned int, align_val_t)*/
      {"_ZnajSt11align_val_tRKSt9nothrow_t", MemOpKind::MallocLike}, /*new[](unsigned int, align_val_t, nothrow)*/
      {"_ZnamSt11align_val_t", MemOpKind::NewLike},                  /*new[](unsigned long, align_val_t)*/
      {"_ZnamSt11align_val_tRKSt9nothrow_t", MemOpKind::MallocLike}, /*new[](unsigned long, align_val_t, nothrow)*/
      {"cudaMalloc", MemOpKind::CudaMallocLike},
      {"cudaHostAlloc", MemOpKind::CudaMallocLike},
      {"cudaMallocHost", MemOpKind::CudaMallocLike},
      {"cudaMallocManaged", MemOpKind::CudaMallocLike},
      {"cudaMallocAsync", MemOpKind::CudaMallocLike},
      {"cudaMallocAsync_ptsz", MemOpKind::CudaMallocLike},
      {"cudaMallocFromPoolAsync", MemOpKind::CudaMallocLike},
      {"cudaMallocFromPoolAsync_ptsz", MemOpKind::CudaMallocLike},
      {"hipMalloc", MemOpKind::HipMallocLike},
      {"hipExtMallocWithFlags", MemOpKind::HipMallocLike},
      {"hipMallocHost", MemOpKind::HipMallocLike},
      {"hipMemAllocHost", MemOpKind::HipMallocLike},
      {"hipHostMalloc", MemOpKind::HipMallocLike},
      {"hipHostAlloc", MemOpKind::HipMallocLike},
      {"hipMallocManaged", MemOpKind::HipMallocLike},
      {"hipMallocAsync", MemOpKind::HipMallocLike},
      {"hipMallocFromPoolAsync", MemOpKind::HipMallocLike},
  };

  const llvm::StringMap<MemOpKind> dealloc_map{
      {"free", MemOpKind::FreeLike},
      {"_ZdlPv", MemOpKind::DeleteLike},                              /*delete(void*)*/
      {"_ZdaPv", MemOpKind::DeleteLike},                              /*delete[](void*)*/
      {"_ZdlPvj", MemOpKind::DeleteLike},                             /*delete(void*, uint)*/
      {"_ZdlPvm", MemOpKind::DeleteLike},                             /*delete(void*, ulong)*/
      {"_ZdlPvRKSt9nothrow_t", MemOpKind::DeleteLike},                /*delete(void*, nothrow)*/
      {"_ZdaPvj", MemOpKind::DeleteLike},                             /*delete[](void*, uint)*/
      {"_ZdaPvm", MemOpKind::DeleteLike},                             /*delete[](void*, ulong)*/
      {"_ZdaPvRKSt9nothrow_t", MemOpKind::DeleteLike},                /*delete[](void*, nothrow)*/
      {"_ZdaPvSt11align_val_tRKSt9nothrow_t", MemOpKind::DeleteLike}, /* delete(void*, align_val_t, nothrow) */
      {"_ZdlPvSt11align_val_tRKSt9nothrow_t", MemOpKind::DeleteLike}, /* delete[](void*, align_val_t, nothrow) */
      {"_ZdlPvjSt11align_val_t", MemOpKind::DeleteLike},              /* delete(void*, unsigned long, align_val_t) */
      {"_ZdlPvmSt11align_val_t", MemOpKind::DeleteLike},              /* delete(void*, unsigned long, align_val_t) */
      {"_ZdaPvjSt11align_val_t", MemOpKind::DeleteLike},              /* delete[](void*, unsigned int, align_val_t) */
      {"_ZdaPvmSt11align_val_t", MemOpKind::DeleteLike},              /* delete[](void*, unsigned long, align_val_t) */
      {"cudaFree", MemOpKind::FreeLike},
      {"cudaFreeHost", MemOpKind::FreeLike},
      {"cudaFreeAsync", MemOpKind::FreeLike},
      {"cudaFreeAsync_ptsz", MemOpKind::FreeLike},
      {"hipFree", MemOpKind::FreeLike},
      {"hipFreeHost", MemOpKind::FreeLike},
      {"hipHostFree", MemOpKind::FreeLike},
      {"hipFreeAsync", MemOpKind::FreeLike},
  };
  //clang-format off
};

struct ArrayCookieData {
  llvm::StoreInst* cookie_store{nullptr};
  llvm::GetElementPtrInst* array_ptr_gep{nullptr};
};

struct MallocData {
  llvm::CallBase* call{nullptr};
  std::optional<ArrayCookieData> array_cookie{};
  llvm::BitCastInst* primary{nullptr};  // Non-null if non (void*) cast exists
  llvm::SmallPtrSet<llvm::BitCastInst*, 4> bitcasts;
  MemOpKind kind;
  bool is_invoke{false};
};

struct FreeData {
  llvm::CallBase* call{nullptr};
  std::optional<llvm::GetElementPtrInst*> array_cookie_gep{};
  MemOpKind kind;
  bool is_invoke{false};
};

struct AllocaData {
  llvm::AllocaInst* alloca{nullptr};
  size_t array_size;
  bool is_vla{false};
  llvm::SmallPtrSet<llvm::IntrinsicInst*, 4> lifetime_start{};
};

struct GlobalData {
  llvm::GlobalVariable* global{nullptr};
};

using GlobalDataList = llvm::SmallVector<GlobalData, 8>;
using MallocDataList = llvm::SmallVector<MallocData, 8>;
using FreeDataList   = llvm::SmallVector<FreeData, 8>;
using AllocaDataList = llvm::SmallVector<AllocaData, 8>;

}  // namespace typeart
#endif  // TYPEART_MEMOPDATA_H
