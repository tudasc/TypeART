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

#include "TypeResolution.h"

#include "AllocationTracking.h"
#include "Runtime.h"
#include "RuntimeData.h"
#include "RuntimeInterface.h"
#include "TypeDB.h"
#include "TypeInterface.h"
#include "support/Logger.h"
#include "support/System.h"

#include <cassert>
#include <charconv>
#include <cstddef>
#include <utility>
#include <vector>

namespace typeart {

namespace detail {

template <typename P, typename T>
inline const void* add_byte_offset(const P* addr, T offset) {
  assert(addr != nullptr);
  return static_cast<const P*>(static_cast<const char*>(addr) + offset);
}

template <typename T>
inline std::ptrdiff_t substract_pointer(const T* addr_a, const T* addr_b) {
  assert(addr_a != nullptr);
  assert(addr_b != nullptr);
  return static_cast<const char*>(addr_a) - static_cast<const char*>(addr_b);
}

inline size_t get_member_index_at(const typeart_struct_layout& structInfo, size_t offset) {
  const size_t num_members = structInfo.num_members;

  if (num_members == 0) {
    return 0;
  }

  const auto* struct_offsets = structInfo.offsets;

  if (offset > struct_offsets[num_members - 1]) {
    return num_members - 1;
  }

  size_t member_index{0};
  while (member_index < (num_members - 1) && offset >= struct_offsets[member_index + 1]) {
    ++member_index;
  }
  return member_index;
}

inline typeart_struct_layout to_struct_layout_info(const StructTypeInfo& struct_type_info) {
  typeart_struct_layout struct_layout;
  struct_layout.type_id      = struct_type_info.type_id;
  struct_layout.name         = struct_type_info.name.c_str();
  struct_layout.num_members  = struct_type_info.num_members;
  struct_layout.extent       = struct_type_info.extent;
  struct_layout.offsets      = struct_type_info.offsets.data();
  struct_layout.member_types = struct_type_info.member_types.data();
  struct_layout.count        = struct_type_info.array_sizes.data();
  return struct_layout;
}

}  // namespace detail

TypeResolution::TypeResolution(const TypeDB& type_db, Recorder& recorder)
    : type_database{type_db}, runtime_recorder{recorder} {
}

TypeResolution::TypeArtStatus TypeResolution::getSubTypeInfo(const void* baseAddr, size_t offset,
                                                             const typeart_struct_layout& containerInfo, int* subType,
                                                             const void** subTypeBaseAddr, size_t* subTypeOffset,
                                                             size_t* subTypeCount) const {
  if (containerInfo.type_id < 0) {
    return TYPEART_ERROR;
  }

  if (offset >= containerInfo.extent) {
    return TYPEART_BAD_OFFSET;
  }

  if (containerInfo.num_members == 0 || containerInfo.offsets == nullptr || containerInfo.member_types == nullptr ||
      containerInfo.count == nullptr) {
    return TYPEART_ERROR;
  }

  // Get index of the struct member at the address
  const size_t memberIndex = detail::get_member_index_at(containerInfo, offset);
  const int memberType     = containerInfo.member_types[memberIndex];
  const size_t baseOffset  = containerInfo.offsets[memberIndex];

  if (offset < baseOffset) {
    // Address points to leading padding
    return TYPEART_BAD_ALIGNMENT;
  }

  const size_t internalOffset = offset - baseOffset;
  if (!type_database.isValid(memberType)) {
    return TYPEART_INVALID_ID;
  }
  const size_t typeSize = type_database.getTypeSize(memberType);
  if (typeSize == 0) {
    if (internalOffset != 0 || containerInfo.count[memberIndex] == 0) {
      return TYPEART_BAD_ALIGNMENT;
    }
    *subType         = memberType;
    *subTypeBaseAddr = detail::add_byte_offset(baseAddr, baseOffset);
    *subTypeOffset   = 0;
    *subTypeCount    = containerInfo.count[memberIndex];
    return TYPEART_OK;
  }
  const size_t offsetInTypeSize = internalOffset / typeSize;
  const size_t newOffset        = internalOffset % typeSize;

  // If newOffset != 0, the subtype cannot be atomic, an enum, or a memberless type
  if (newOffset != 0) {
    if (type_database.isReservedType(memberType) || type_database.isEnum(memberType)) {
      return TYPEART_BAD_ALIGNMENT;
    }
    const auto* subStruct = type_database.getStructInfo(memberType);
    if (subStruct == nullptr || subStruct->num_members == 0) {
      return TYPEART_BAD_ALIGNMENT;
    }
  }

  // Ensure that the array index is in bounds
  if (offsetInTypeSize >= containerInfo.count[memberIndex]) {
    // Address points to padding
    return TYPEART_BAD_ALIGNMENT;
  }

  *subType         = memberType;
  *subTypeBaseAddr = detail::add_byte_offset(baseAddr, offset - newOffset);
  *subTypeOffset   = newOffset;
  *subTypeCount    = containerInfo.count[memberIndex] - offsetInTypeSize;

  return TYPEART_OK;
}

TypeResolution::TypeArtStatus TypeResolution::getLeafSubTypeInfo(const void* baseAddr, size_t offset,
                                                                 const typeart_struct_layout& containerInfo,
                                                                 int* leafType, const void** leafBaseAddr,
                                                                 size_t* leafOffset, size_t* leafCount) const {
  typeart_struct_layout currentLayout = containerInfo;
  const void* currentBase             = baseAddr;
  size_t currentOffset                = offset;

  int subType{-1};
  const void* subTypeBaseAddr{nullptr};
  size_t subTypeOffset{0};
  size_t subTypeCount{0};

  while (true) {
    const auto status = getSubTypeInfo(currentBase, currentOffset, currentLayout, &subType, &subTypeBaseAddr,
                                       &subTypeOffset, &subTypeCount);
    if (status != TYPEART_OK) {
      return status;
    }

    const auto set_leaf = [&]() {
      *leafType     = subType;
      *leafBaseAddr = subTypeBaseAddr;
      *leafOffset   = subTypeOffset;
      *leafCount    = subTypeCount;
    };

    if (!type_database.isStructType(subType)) {
      set_leaf();
      return TYPEART_OK;
    }

    const StructTypeInfo* nextStruct{nullptr};
    const auto structStatus = getStructInfo(subType, &nextStruct);
    if (structStatus != TYPEART_OK) {
      return structStatus;
    }

    constexpr auto kStopFlags = StructTypeFlag::ENUM | StructTypeFlag::UNION | StructTypeFlag::FWD_DECL;
    if (has_flag(nextStruct->flag, kStopFlags) || nextStruct->num_members == 0) {
      set_leaf();
      return TYPEART_OK;
    }

    currentBase   = subTypeBaseAddr;
    currentOffset = subTypeOffset;
    currentLayout = detail::to_struct_layout_info(*nextStruct);
  }
}

TypeResolution::TypeArtStatus TypeResolution::getTypeInfoInternal(const void* baseAddr, size_t offset,
                                                                  const StructTypeInfo& containerInfo, int* type,
                                                                  size_t* count) const {
  assert(offset < containerInfo.extent && "Something went wrong with the base address computation");

  int subType{-1};
  const void* subTypeBaseAddr;
  size_t subTypeOffset{0};
  size_t subTypeCount{0};

  const StructTypeInfo* structInfo = &containerInfo;

  // Resolve type recursively, until the address matches exactly
  bool resolve{true};
  while (resolve) {
    if (structInfo->num_members == 0) {
      // Every byte inside a memberless struct is padding
      return TYPEART_BAD_ALIGNMENT;
    }
    const auto status_subtype_info = getSubTypeInfo(baseAddr, offset, detail::to_struct_layout_info(*structInfo),
                                                    &subType, &subTypeBaseAddr, &subTypeOffset, &subTypeCount);

    if (status_subtype_info != TYPEART_OK) {
      return status_subtype_info;
    }

    baseAddr = subTypeBaseAddr;
    offset   = subTypeOffset;

    // Continue as long as there is a byte offset
    resolve = offset != 0;

    // Get layout of the nested struct
    if (resolve) {
      const auto status_struct_info = getStructInfo(subType, &structInfo);
      if (status_struct_info != TYPEART_OK) {
        return status_struct_info;
      }
    }
  }
  *type  = subType;
  *count = subTypeCount;
  return TYPEART_OK;
}

TypeResolution::TypeArtStatus TypeResolution::getTypeInfo(const void* addr, const void* basePtr,
                                                          const PointerInfo& ptrInfo, int* type, size_t* count) const {
  const int containing_type = ptrInfo.typeId;
  size_t containing_type_count{0};
  size_t internal_byte_offset{0};

  // First, retrieve the containing type
  TypeArtStatus status = getContainingTypeInfo(addr, basePtr, ptrInfo, &containing_type_count, &internal_byte_offset);
  if (status != TYPEART_OK) {
    if (status == TYPEART_UNKNOWN_ADDRESS) {
      runtime_recorder.incAddrMissing(addr);
    }
    return status;
  }

  // Check for exact address match
  if (internal_byte_offset == 0) {
    *type  = containing_type;
    *count = containing_type_count;
    return TYPEART_OK;
  }

  if (type_database.isBuiltinType(containing_type)) {
    // Address points to the middle of a builtin type
    return TYPEART_BAD_ALIGNMENT;
  }

  // Resolve struct recursively
  const auto* structInfo = type_database.getStructInfo(containing_type);
  if (structInfo != nullptr) {
    const void* containingTypeAddr = detail::add_byte_offset(addr, -std::ptrdiff_t(internal_byte_offset));
    return getTypeInfoInternal(containingTypeAddr, internal_byte_offset, *structInfo, type, count);
  }

  return TYPEART_INVALID_ID;
}

TypeResolution::TypeArtStatus TypeResolution::getContainingTypeInfo(const void* addr, const void* basePtr,
                                                                    const PointerInfo& ptrInfo, size_t* count,
                                                                    size_t* offset) const {
  const auto& basePtrInfo = ptrInfo;
  if (!type_database.isValid(basePtrInfo.typeId)) {
    return TYPEART_INVALID_ID;
  }

  if (addr < basePtr) {
    return TYPEART_UNKNOWN_ADDRESS;
  }

  size_t typeSize = type_database.getTypeSize(basePtrInfo.typeId);

  // Check for exact match -> no further checks and offsets calculations needed
  if (basePtr == addr) {
    *count  = ptrInfo.count;
    *offset = 0;
    return TYPEART_OK;
  }

  if (typeSize == 0) {
    return TYPEART_UNKNOWN_ADDRESS;
  }

  // The address points inside a known array
  const void* blockEnd = detail::add_byte_offset(basePtr, basePtrInfo.count * typeSize);

  // Ensure that the given address is in bounds and points to the start of an element
  if (addr >= blockEnd) {
    const std::ptrdiff_t byte_offset_to_base = detail::substract_pointer(addr, basePtr);

    const auto elements  = byte_offset_to_base / typeSize;
    const auto oob_index = elements - basePtrInfo.count + 1;
    LOG_WARNING("Out of bounds for the lookup: (" << debug::toString(addr, basePtrInfo)
                                                  << ") #Elements too far: " << oob_index);
    return TYPEART_UNKNOWN_ADDRESS;
  }

  const std::ptrdiff_t addrDif = detail::substract_pointer(addr, basePtr);

  // Offset of the pointer w.r.t. the start of the containing type
  const size_t internalOffset = addrDif % typeSize;

  // Array index
  const size_t typeOffset = addrDif / typeSize;
  const size_t typeCount  = basePtrInfo.count - typeOffset;

  // Retrieve and return type information
  *count  = typeCount;
  *offset = internalOffset;
  return TYPEART_OK;
}

TypeResolution::TypeArtStatus TypeResolution::getStructInfo(int type_id, const StructTypeInfo** structInfo) const {
  // Requested ID must correspond to a struct
  if (!type_database.isStructType(type_id)) {
    return TYPEART_WRONG_KIND;
  }

  const auto* result = type_database.getStructInfo(type_id);

  if (result != nullptr) {
    *structInfo = result;
    return TYPEART_OK;
  }
  return TYPEART_INVALID_ID;
}

// const TypeDB& TypeResolution::db() const {
//   return type_database;
// }

namespace detail {
// inline typeart_status query_type(const void* addr, int* type, size_t* count) {
//   auto alloc = typeart::RuntimeSystem::get().allocTracker.findBaseAlloc(addr);
//   typeart::RuntimeSystem::get().recorder.incUsedInRequest(addr);
//   if (alloc) {
//     return typeart::RuntimeSystem::get().getTypeResolution().getTypeInfo(addr, alloc->first, alloc->second, type,
//     count);
//   }
//   return TYPEART_UNKNOWN_ADDRESS;
// }

inline typeart_status query_type(const void* addr, typeart_type_info& info) {
  auto alloc = typeart::RuntimeSystem::get().allocation_tracker().findBaseAlloc(addr);
  typeart::RuntimeSystem::get().recorder.incUsedInRequest(addr);
  if (alloc) {
    typeart_base_type_info base;
    base.address        = alloc->first;
    base.type_id        = alloc->second.typeId;
    base.count          = alloc->second.count;
    info.base_type_info = base;
    info.address        = addr;

    const auto result = typeart::RuntimeSystem::get().get_type_resolution().getTypeInfo(
        addr, alloc->first, alloc->second, &info.type_id, &info.count);

    typeart::RuntimeSystem::get().recorder.incTypeQuery(base.type_id);
    return result;
  }
  return TYPEART_UNKNOWN_ADDRESS;
}

inline typeart_status query_struct_layout(int type_id, typeart_struct_layout* struct_layout) {
  const typeart::StructTypeInfo* struct_info;
  typeart_status status = typeart::RuntimeSystem::get().get_type_resolution().getStructInfo(type_id, &struct_info);
  if (status == TYPEART_OK) {
    *struct_layout = to_struct_layout_info(*struct_info);
  } else {
    struct_layout->type_id      = std::numeric_limits<decltype(typeart_struct_layout::type_id)>::min();
    struct_layout->name         = "";
    struct_layout->num_members  = 0;
    struct_layout->extent       = 0;
    struct_layout->offsets      = nullptr;
    struct_layout->member_types = nullptr;
    struct_layout->count        = nullptr;
  }
  return status;
}

char* string2char(std::string_view src) {
  // const void* ret_addr       = __builtin_return_address(0);
  const size_t source_length = src.size() + 1;  // +1 for '\0'
  char* string_copy          = (char*)malloc(sizeof(char) * source_length);

  if (string_copy == nullptr) {
    return nullptr;
  }

  // typeart::RuntimeSystem::get().allocTracker.onAlloc(string_copy, TYPEART_CHAR_8, source_length, ret_addr);

  memcpy(string_copy, src.data(), source_length);

  return string_copy;
}

}  // namespace detail
}  // namespace typeart

/**
 * Runtime interface implementation
 *
 */

typeart_status typeart_get_type(const void* addr, typeart_type_info* base_type) {
  typeart::RTGuard guard;
  if (base_type == nullptr) {
    return TYPEART_ERROR;
  }
  return typeart::detail::query_type(addr, *base_type);
}

typeart_status typeart_get_containing_type(const typeart_type_info* type, typeart_base_type_info* containing_type,
                                           size_t* byte_offset) {
  typeart::RTGuard guard;
  if (type == nullptr || containing_type == nullptr || byte_offset == nullptr) {
    return TYPEART_ERROR;
  }
  containing_type->type_id = type->base_type_info.type_id;
  containing_type->count   = type->base_type_info.count;
  containing_type->address = type->base_type_info.address;
  const typeart::PointerInfo info{type->base_type_info.type_id, type->base_type_info.count};
  const auto result = typeart::RuntimeSystem::get().type_resolution().getContainingTypeInfo(
      type->address, containing_type->address, info, &containing_type->count, byte_offset);

  return result;
}

typeart_status typeart_get_subtype(const typeart_struct_layout* container_layout, const void* base_addr, size_t offset,
                                   typeart_base_type_info* subtype_info, size_t* subtype_byte_offset) {
  typeart::RTGuard guard;
  if (container_layout == nullptr || base_addr == nullptr || subtype_info == nullptr ||
      subtype_byte_offset == nullptr) {
    return TYPEART_ERROR;
  }
  auto status = typeart::RuntimeSystem::get().get_type_resolution().getSubTypeInfo(
      base_addr, offset, *container_layout, &subtype_info->type_id, &subtype_info->address, subtype_byte_offset,
      &subtype_info->count);
  return status;
}

typeart_status typeart_get_leaf_subtype(const typeart_struct_layout* container_layout, const void* base_addr,
                                        size_t offset, typeart_base_type_info* leaf_info, size_t* leaf_byte_offset) {
  typeart::RTGuard guard;
  if (container_layout == nullptr || base_addr == nullptr || leaf_info == nullptr || leaf_byte_offset == nullptr) {
    return TYPEART_ERROR;
  }
  return typeart::RuntimeSystem::get().get_type_resolution().getLeafSubTypeInfo(
      base_addr, offset, *container_layout, &leaf_info->type_id, &leaf_info->address, leaf_byte_offset,
      &leaf_info->count);
}

typeart_status typeart_resolve_type_id(int type_id, typeart_struct_layout* struct_layout) {
  typeart::RTGuard guard;
  if (struct_layout == nullptr) {
    return TYPEART_ERROR;
  }
  return typeart::detail::query_struct_layout(type_id, struct_layout);
}

typeart_status typeart_resolve_enum_type(int type_id, int* underlying_type_id) {
  typeart::RTGuard guard;
  if (underlying_type_id == nullptr) {
    return TYPEART_ERROR;
  }
  const auto& db = typeart::RuntimeSystem::get().database();
  if (!db.isValid(type_id)) {
    *underlying_type_id = TYPEART_UNKNOWN_TYPE;
    return TYPEART_INVALID_ID;
  }
  if (!db.isEnum(type_id)) {
    *underlying_type_id = TYPEART_UNKNOWN_TYPE;
    return TYPEART_WRONG_KIND;
  }
  const auto* struct_info = db.getStructInfo(type_id);
  if (struct_info == nullptr || struct_info->num_members == 0) {
    *underlying_type_id = TYPEART_UNKNOWN_TYPE;
    return TYPEART_ERROR;
  }
  *underlying_type_id = struct_info->member_types[0];
  return TYPEART_OK;
}

typeart_status typeart_get_return_address(const void* addr, const void** return_addr) {
  typeart::RTGuard guard;
  if (return_addr == nullptr) {
    return TYPEART_ERROR;
  }
  auto alloc = typeart::RuntimeSystem::get().allocation_tracker().findBaseAlloc(addr);

  if (alloc) {
    *return_addr = alloc.value().second.debug;
    return TYPEART_OK;
  }
  *return_addr = nullptr;
  return TYPEART_UNKNOWN_ADDRESS;
}

// typeart_status_t typeart_get_source_location(const void* addr, char** file, char** function, char** line) {
//   using namespace typeart::detail;
//   typeart::RTGuard guard;

//   auto source_loc = typeart::SourceLocation::create(addr);

//   if (source_loc) {
//     *file     = string2char(source_loc->file);
//     *function = string2char(source_loc->function);
//     *line     = string2char(source_loc->line);

//     if (*file == nullptr || *function == nullptr || *line == nullptr) {
//       return TYPEART_ERROR;
//     }

//     return TYPEART_OK;
//   }

//   return TYPEART_UNKNOWN_ADDRESS;
// }

typeart_status_t typeart_get_source_location(const void* addr, typeart_source_location* source_location) {
  using namespace typeart::detail;
  typeart::RTGuard guard;
  if (source_location == nullptr) {
    return TYPEART_ERROR;
  }

  auto source_loc = typeart::SourceLocation::create(addr);

  if (source_loc) {
    source_location->file     = string2char(source_loc->file);
    source_location->function = string2char(source_loc->function);
    source_location->line     = 0;
    const auto& line          = source_loc->line;
    auto [ptr, ec]            = std::from_chars(line.data(), line.data() + line.size(), source_location->line);

    if (source_location->file == nullptr || source_location->function == nullptr || ec != std::errc{}) {
      return TYPEART_ERROR;
    }

    return TYPEART_OK;
  }

  return TYPEART_UNKNOWN_ADDRESS;
}

typeart_status_t typeart_free_source_location(typeart_source_location* source_location) {
  using namespace typeart::detail;
  typeart::RTGuard guard;

  if (source_location == nullptr) {
    return TYPEART_ERROR;
  }

  free(source_location->file);
  free(source_location->function);

  source_location->file     = nullptr;
  source_location->function = nullptr;
  source_location->line     = 0;

  return TYPEART_OK;
}

const char* typeart_get_type_name(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().getTypeName(type_id).c_str();
}

bool typeart_is_vector_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isVectorType(type_id);
}

bool typeart_is_valid_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isValid(type_id);
}

bool typeart_is_reserved_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isReservedType(type_id);
}

bool typeart_is_builtin_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isBuiltinType(type_id);
}

bool typeart_is_struct_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isStructType(type_id);
}

bool typeart_is_userdefined_type(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isUserDefinedType(type_id);
}

bool typeart_is_union(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isUnion(type_id);
}

bool typeart_is_enum(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isEnum(type_id);
}

bool typeart_is_forward_decl(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().isForwardDecl(type_id);
}

size_t typeart_get_type_size(int type_id) {
  typeart::RTGuard guard;
  return typeart::RuntimeSystem::get().database().getTypeSize(type_id);
}
