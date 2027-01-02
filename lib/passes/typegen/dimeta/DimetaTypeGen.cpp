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

#include "../TypeIDGenerator.h"
#include "Dimeta.h"
#include "DimetaData.h"
#include "analysis/MemOpData.h"
#include "support/Logger.h"
#include "typegen/TypeGenerator.h"
#include "typelib/TypeDatabase.h"
#include "typelib/TypeInterface.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MD5.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <llvm/ADT/STLExtras.h>
#include <llvm/IR/Argument.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/Casting.h>
#include <memory>
#include <string>
#include <type_traits>

namespace llvm {
class DataLayout;
class StructType;
class Type;
class VectorType;
}  // namespace llvm

namespace typeart::types {

template <class... Ts>
struct overload : Ts... {
  using Ts::operator()...;
};
template <class... Ts>
overload(Ts...) -> overload<Ts...>;

template <typename Type>
std::pair<std::optional<typeart_builtin_type>, int> typeid_if_ptr(const Type& type) {
  using namespace dimeta;
  const auto& quals = type.qual;
  const int count =
      llvm::count_if(quals, [](auto& qual) { return qual == Qualifier::kPtr || qual == Qualifier::kRef; });

  if constexpr (std::is_same_v<Type, typename dimeta::QualifiedFundamental>) {
    switch (type.type.encoding) {
      case FundamentalType::Encoding::kVtablePtr:
        return {TYPEART_VTABLE_POINTER, count};
      case FundamentalType::Encoding::kNullptr:
        return {TYPEART_NULLPOINTER, count};
      case FundamentalType::Encoding::kVoid:
        return {TYPEART_VOID_POINTER, count};
      default:
        break;
    }
  }
  if (count > 0) {
    return {{TYPEART_POINTER}, count};
  }

  return {{}, count};
}

namespace detail {

template <typename Type, typename Func>
auto apply_function(const Type& type, Func&& handle_qualified_type) {
  using namespace dimeta;

  if constexpr (std::is_same_v<Type, typename dimeta::QualifiedCompound> ||
                std::is_same_v<Type, typename dimeta::QualifiedFundamental>) {
    return std::forward<Func>(handle_qualified_type)(type);
  } else {
    return std::visit(
        [&](auto&& qualified_type) {
          return apply_function(qualified_type, std::forward<Func>(handle_qualified_type));
        },
        type);
  }
}

}  // namespace detail

namespace workaround {
void remove_pointer_level(dimeta::LocatedType& val) {
  const auto remove_pointer_qualifier = [](auto& qual) {
    auto pointer_like_iter = llvm::find_if(qual, [](auto qualifier) {
      switch (qualifier) {
        case dimeta::Qualifier::kPtr:
        case dimeta::Qualifier::kRef:
        case dimeta::Qualifier::kPtrToMember:
          return true;
        default:
          break;
      }
      return false;
    });
    if (pointer_like_iter != std::end(qual)) {
      LOG_DEBUG("Removing pointer level " << static_cast<int>(*pointer_like_iter))
      qual.erase(pointer_like_iter);
    }
  };
  std::visit([&](auto&& qualified_type) { remove_pointer_qualifier(qualified_type.qual); }, val.type);
}

void remove_pointer_level(const llvm::AllocaInst* alloc, dimeta::LocatedType& val) {
  // If the alloca instruction is not a pointer, but the located_type has a pointer-like qualifier, we remove it.
  // Workaround for inlining issue, see test typemapping/05_milc_inline_metadata.c
  // TODO Should be removed if dimeta fixes it.
  // Further refinement, array-like allocas to pointers stay untouched (second condition):
  // this will cause MPI handle arrays (typedef "ptr to opaque struct") to be considered a pointer
  if (!alloc->getAllocatedType()->isPointerTy() && !alloc->getAllocatedType()->isArrayTy()) {
    LOG_DEBUG("Alloca is not a pointer type: " << *alloc->getAllocatedType())
    remove_pointer_level(val);
  }
}

// Dimeta's backward query returns the type of the storage expression passed as arg 0:
// - Indirect (returns float**, needs one pointer level removed):
//     float** out;              -> alloc((void**)out)
//     float** arr;              -> alloc((void**)&arr[i])
// - Direct (returns float*, already at the target pointer level):
//     float* p;                 -> alloc((void**)&p)
//     struct S { float* p; } s; -> alloc((void**)&s.p)
//     float* fixed_arr[4];      -> alloc((void**)&fixed_arr[i])
// TODO: Handle pointer-level adjustment directly in llvm-dimeta's kArgumentBackward path.
bool is_indirect_output(const llvm::Value* output) {
  while (true) {
    if (llvm::isa<llvm::BitCastOperator, llvm::AddrSpaceCastOperator>(output)) {
      output = llvm::cast<llvm::Operator>(output)->getOperand(0);
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(output);
               gep && gep->getSourceElementType()->isPointerTy()) {
      output = gep->getPointerOperand();
    } else {
      break;
    }
  }
  return llvm::isa<llvm::LoadInst, llvm::Argument, llvm::CallBase>(output);
}

}  // namespace workaround

template <typename Type>
dimeta::ArraySize vector_num_elements(const Type& type) {
  return detail::apply_function(type, [](const auto& t) -> dimeta::Extent {
    if (t.is_vector) {
      int pos{-1};
      // Find kVector tag-position to determine vector size
      for (const auto& qualifier : t.qual) {
        if (qualifier == dimeta::Qualifier::kVector) {
          pos++;
          break;
        }
        if (qualifier == dimeta::Qualifier::kArray) {
          pos++;
        }
      }
      if (pos == -1) {
        return 1;
      }
      return t.array_size.at(pos);
    }

    return 1;
  });
}

std::string get_anon_struct_identifier(const dimeta::QualifiedCompound& compound) {
  llvm::MD5 compound_hash;
  const bool is_enum = compound.type.type == dimeta::CompoundType::Tag::kEnum ||
                       compound.type.type == dimeta::CompoundType::Tag::kEnumClass;
  if (is_enum) {
    if (compound.type.enum_info) {
      if (compound.type.enum_info->underlying_type) {
        const auto& underlying = compound.type.enum_info->underlying_type.value();
        compound_hash.update(std::to_string(static_cast<int>(underlying.encoding)) +
                             std::to_string(static_cast<int>(underlying.extent)));
      }
      for (const auto& enumerator : compound.type.enum_info->enumerators) {
        compound_hash.update(enumerator.name);
        compound_hash.update(std::to_string(enumerator.value));
        compound_hash.update("\0");
      }
    }
    compound_hash.update(compound.type.extent);
    compound_hash.update("\0");
    llvm::MD5::MD5Result hash_result;
    compound_hash.final(hash_result);
    return "anonymous_enum_" + std::string(hash_result.digest().str());
  }
  if (compound.type.members.empty()) {
    LOG_WARNING("Anonymous struct has no members")
  }
  for (const auto& [member, offset, size] :
       llvm::zip(compound.type.members, compound.type.offsets, compound.type.sizes)) {
    compound_hash.update(member->name);
    compound_hash.update(offset);
    compound_hash.update(size);
    compound_hash.update(std::visit(overload{[&](const dimeta::QualifiedFundamental& member_fundamental) {
                                               return std::to_string(
                                                          static_cast<int>(member_fundamental.type.encoding)) +
                                                      std::to_string(static_cast<int>(member_fundamental.type.extent));
                                             },
                                             [&](const dimeta::QualifiedCompound& member_compound) {
                                               return get_anon_struct_identifier(member_compound);
                                             }},
                                    member->member));
    compound_hash.update("\0");
  }
  compound_hash.update(compound.type.extent);
  compound_hash.update("\0");
  llvm::MD5::MD5Result hash_result;
  compound_hash.final(hash_result);
  return "anonymous_compound_" + std::string(hash_result.digest().str());
}

template <typename Type>
dimeta::ArraySize array_size(const Type& type) {
  return detail::apply_function(type, [](const auto& t) -> dimeta::Extent {
    // Multiply outer kArray levels only (nested typedefs add levels, e.g., typedef'ed arr_t[4]
    // used as arr_t[2] gives {2, 4} -> 8). Stop at any pointer/reference (remaining array levels
    // belong to the pointee) or kVector (vector lanes are modeled via the vector's own members).
    dimeta::ArraySize array_size_factor = 1;
    size_t array_idx                    = 0;
    for (const auto& qual : t.qual) {
      if (qual == dimeta::Qualifier::kArray) {
        if (array_idx < t.array_size.size()) {
          array_size_factor *= t.array_size.at(array_idx);
        }
        ++array_idx;
      } else if (qual == dimeta::Qualifier::kPtr || qual == dimeta::Qualifier::kRef ||
                 qual == dimeta::Qualifier::kPtrToMember || qual == dimeta::Qualifier::kVector) {
        break;
      }
    }
    return array_size_factor;
  });
}

template <typename Type>
std::string name_or_typedef_of(const Type& type) {
  return detail::apply_function(type, [](const auto& qual_type) {
    const bool no_name = qual_type.type.name.empty();
    if constexpr (std::is_same_v<Type, typename dimeta::QualifiedCompound>) {
      const bool no_identifier = qual_type.type.identifier.empty();
      const bool no_typedef    = qual_type.typedef_name.empty();
      if (no_identifier && no_name && no_typedef) {
        return get_anon_struct_identifier(qual_type);
      }
      if (no_identifier && no_name) {
        return qual_type.typedef_name;
      }
      if (no_identifier) {
        return qual_type.type.name;
      }
      return qual_type.type.identifier;
    }

    return no_name ? qual_type.typedef_name : qual_type.type.name;
  });
}

std::optional<typeart_builtin_type> get_builtin_typeid(const dimeta::QualifiedFundamental& type,
                                                       bool top_level = false) {
  using namespace dimeta;
  const auto [ptr_type_id, count] = typeid_if_ptr(type);

  if ((top_level && count > 1) || (!top_level && count > 0)) {
    LOG_DEBUG((top_level ? "Top level, ptr ptr" : "NOT Top level, ptr ptr"));
    return ptr_type_id.value();
  }

  const auto extent   = type.type.extent;
  const auto encoding = type.type.encoding;

  if (type.type.name == "wchar_t" || type.typedef_name == "wchar_t") {
    // Clang 18 typedef's wchar_t
    return TYPEART_WCHAR;
  }

  switch (encoding) {
    case FundamentalType::Encoding::kVtablePtr:
      return TYPEART_VTABLE_POINTER;
    case FundamentalType::Encoding::kUnknown:
      return TYPEART_UNKNOWN_TYPE;
    case FundamentalType::Encoding::kVoid:
      return TYPEART_VOID;
    case FundamentalType::kNullptr:
      return TYPEART_NULLPOINTER;
    case FundamentalType::Encoding::kUTFChar: {
      switch (extent) {
        case 4:
          return TYPEART_UTF_CHAR_32;
        case 2:
          return TYPEART_UTF_CHAR_16;
        case 1:
          return TYPEART_UTF_CHAR_8;
        default:
          return TYPEART_UNKNOWN_TYPE;
      }
    }
    case FundamentalType::Encoding::kChar:
    case FundamentalType::Encoding::kSignedChar:
      return TYPEART_CHAR_8;
    case FundamentalType::Encoding::kUnsignedChar:
      return TYPEART_UCHAR_8;
    case FundamentalType::Encoding::kBool:
      return TYPEART_BOOL;
    case FundamentalType::Encoding::kUnsignedInt: {
      switch (extent) {
        case 4:
          return TYPEART_UINT_32;
        case 8:
          return TYPEART_UINT_64;
        case 2:
          return TYPEART_UINT_16;
        case 1:
          return TYPEART_UINT_8;
        case 16:
          return TYPEART_UINT_128;
        default:
          return TYPEART_UNKNOWN_TYPE;
      }
    }
    case FundamentalType::Encoding::kSignedInt: {
      switch (extent) {
        case 4:
          return TYPEART_INT_32;
        case 8:
          return TYPEART_INT_64;
        case 2:
          return TYPEART_INT_16;
        case 1:
          return TYPEART_INT_8;
        case 16:
          return TYPEART_INT_128;
        default:
          return TYPEART_UNKNOWN_TYPE;
      }
    }
    case FundamentalType::Encoding::kComplex: {
      switch (extent) {
        case 8:
          return TYPEART_COMPLEX_64;
        case 16:
          return TYPEART_COMPLEX_128;
        case 32:
          return TYPEART_COMPLEX_256;
        default:
          return TYPEART_UNKNOWN_TYPE;
      }
    }
    case FundamentalType::Encoding::kFloat: {
      switch (extent) {
        case 4:
          return TYPEART_FLOAT_32;
        case 8:
          return TYPEART_FLOAT_64;
        case 2:
          return TYPEART_FLOAT_16;
        case 16:
          return TYPEART_FLOAT_128;
        default:
          return TYPEART_UNKNOWN_TYPE;
      }
    }
    default:
      break;
  }

  return TYPEART_UNKNOWN_TYPE;
}

class DimetaTypeManager final : public TypeIDGenerator {
 public:
  // explicit DimetaTypeManager(std::string file_) : TypeIDGenerator(std::move(file_)) {
  // }

  using TypeIDGenerator::TypeIDGenerator;

  std::optional<int> fetch_id(const std::string& name) {
    if (auto it = structMap.find(name); it != structMap.end()) {
      const auto type_id = it->second;
      return type_id;
    }
    return {};
  }

  int registerVectorType(const dimeta::QualifiedFundamental& f, bool top_level) {
    LOG_DEBUG("Vector-like type found")
    const auto [ptr_type_id, count] = typeid_if_ptr(f);
    if ((top_level && count > 1) || (!top_level && count > 0)) {
      return ptr_type_id.value();
    }

    assert(!f.typedef_name.empty() && "Vector types need to be typedef'ed.");

    const auto vec_name    = f.typedef_name;
    const auto existing_id = fetch_id(vec_name);
    if (existing_id) {
      LOG_DEBUG("Registered type found with id " << existing_id.value())
      return existing_id.value();
    }

    const int id = reserveNextTypeId();
    StructTypeInfo struct_info;
    struct_info.type_id     = id;
    struct_info.name        = vec_name;
    const auto num_elements = vector_num_elements(f);
    struct_info.extent      = f.vector_size;  // f.type.extent * array_size_factor;

    const auto vec_member_id = get_builtin_typeid(f, top_level).value();
    // FIXME assume vector offsets are "packed":
    for (std::uint64_t i = 0; i < num_elements; ++i) {
      struct_info.offsets.push_back(i * f.type.extent);
      struct_info.array_sizes.push_back(1);
      struct_info.member_types.push_back(vec_member_id);
    }

    struct_info.num_members = num_elements;
    struct_info.flag        = StructTypeFlag::LLVM_VECTOR;

    LOG_DEBUG("Registering vector-like type with id " << id)
    typeDB->registerStruct(struct_info);
    structMap.insert({struct_info.name, id});

    return id;
  }

  int registerStructType(const dimeta::QualifiedCompound& q, bool top_level) {
    const std::string name_or_typedef = name_or_typedef_of(q);
    LOG_DEBUG("QualifiedCompound \"" << name_or_typedef << "\"");
    using namespace dimeta;
    if (q.type.name.empty() && q.type.type == CompoundType::Tag::kUnknown) {
      LOG_DEBUG("Potentially pointer to (member) function, skipping.")
      return TYPEART_UNKNOWN_TYPE;
    }

    const auto& compound            = q.type;
    const auto [ptr_type_id, count] = typeid_if_ptr(q);

    if ((top_level && count > 1) || (!top_level && count > 0)) {
      // First: if top level allocation then the first pointer can be ignored, but
      // the second is not. Second: if it's not a top level allocation, we assume
      // it's a pointer type
      return ptr_type_id.value();
    }

    const bool is_enum = compound.type == CompoundType::Tag::kEnum || compound.type == CompoundType::Tag::kEnumClass;
    const bool has_enum_underlying = is_enum && compound.enum_info && compound.enum_info->underlying_type.has_value();

    bool is_forward_declaration = false;
    const auto existing_id      = fetch_id(name_or_typedef);
    if (existing_id) {
      const auto* struct_info = typeDB->getStructInfo(existing_id.value());
      if (has_flag(struct_info->flag, StructTypeFlag::FWD_DECL)) {
        is_forward_declaration = true;
      } else {
        return existing_id.value();
      }
    }

    const int id = is_forward_declaration ? existing_id.value() : reserveNextTypeId();
    StructTypeInfo struct_info;
    struct_info.type_id = id;
    struct_info.name    = name_or_typedef;

    if (is_enum) {
      if (has_enum_underlying) {
        // Defined enum (populated or empty, e.g. `enum class Empty {}`, `std::byte`), or any
        // forward-declared enum whose DWARF provides a baseType: single-member ENUM record.
        const auto& underlying_fundamental = compound.enum_info->underlying_type.value();
        QualifiedFundamental underlying;
        underlying.type         = underlying_fundamental;
        struct_info.flag        = StructTypeFlag::ENUM;
        struct_info.extent      = compound.extent > 0 ? compound.extent : underlying_fundamental.extent;
        struct_info.num_members = 1;
        struct_info.offsets.push_back(0);
        struct_info.member_types.push_back(getOrRegister(underlying));
        struct_info.array_sizes.push_back(1);
      } else {
        // Forward-declared enum without baseType in DWARF (e.g. `enum class Opaque : short;`
        // with extent=2, or C `enum CFwd;` with extent=0).
        struct_info.flag = q.is_forward_decl ? (StructTypeFlag::ENUM | StructTypeFlag::FWD_DECL) : StructTypeFlag::ENUM;
        struct_info.extent      = compound.extent;
        struct_info.num_members = 0;
      }

      LOG_DEBUG("Registering enum type with id " << id)
      typeDB->registerStruct(struct_info, is_forward_declaration);
      structMap.insert({struct_info.name, id});
      return id;
    }
    const StructTypeFlag base_flag =
        (q.type.type == CompoundType::Tag::kUnion) ? StructTypeFlag::UNION : StructTypeFlag::USER_DEFINED;
    struct_info.flag = q.is_forward_decl ? (base_flag | StructTypeFlag::FWD_DECL) : base_flag;

    struct_info.extent = compound.extent;

    size_t num_bases{0};
    for (const auto& base : compound.bases) {
      if (base->is_empty_base_class) {
        continue;
      }
      num_bases++;
      struct_info.member_types.push_back(getOrRegister(base->base));
      struct_info.array_sizes.push_back(array_size(base->base));
      struct_info.offsets.push_back(base->offset);
    }

    struct_info.num_members = compound.members.size() + num_bases;
    struct_info.offsets.insert(std::end(struct_info.offsets),  //
                               std::begin(compound.offsets),   //
                               std::end(compound.offsets));

    for (const auto& member : compound.members) {
      struct_info.member_types.push_back(getOrRegister(member->member));
      struct_info.array_sizes.push_back(array_size(member->member));
    }

    LOG_DEBUG("Registering struct-like type with id " << id)
    typeDB->registerStruct(struct_info, is_forward_declaration);
    structMap.insert({struct_info.name, id});

    return id;
  }

  int getOrRegister(const dimeta::QualifiedType& type, bool top_level = false) {
    auto type_id = std::visit(
        overload{[&](const dimeta::QualifiedFundamental& f) -> int {
                   LOG_DEBUG("QualifiedFundamental \"" << f.type.name << "\"");
                   if (f.is_vector) {
                     return registerVectorType(f, top_level);
                   }
                   return get_builtin_typeid(f, top_level).value();
                 },
                 [&](const dimeta::QualifiedCompound& q) -> int { return registerStructType(q, top_level); }},
        type);

    LOG_DEBUG("Returning type-id " << type_id);
    return type_id;
  }

  [[nodiscard]] TypeIdentifier getOrRegisterTypeValue(llvm::Value* type) {
    if (auto* alloc = llvm::dyn_cast<llvm::AllocaInst>(type)) {
      LOG_DEBUG("Alloca found")
      auto val = dimeta::located_type_for(alloc);
      if (val) {
        LOG_DEBUG("Registering alloca")
        workaround::remove_pointer_level(alloc, val.value());
        const auto type_id        = getOrRegister(val->type, false);
        const auto array_size_val = array_size(val->type);
        LOG_DEBUG("Array size of alloca " << array_size_val)
        return {type_id, array_size_val};
      }
    } else if (auto* global = llvm::dyn_cast<llvm::GlobalVariable>(type)) {
      auto val = dimeta::located_type_for(global);
      if (val) {
        LOG_DEBUG("Registering global")

        return {getOrRegister(val->type, false), array_size(val->type)};
      }
    }
    return {TYPEART_UNKNOWN_TYPE, 0};
  }

  bool registerModule(ModuleData& module) override {
    using namespace dimeta;
    // std::optional<CompileUnitTypeList> compile_unit_types(const llvm::Module*)
    LOG_DEBUG("Register module types")
    auto cu_types_list = dimeta::compile_unit_types(module.module).value_or(dimeta::CompileUnitTypeList{});

    std::vector<TypeIdentifier> cu_types;
    for (const auto& cu : cu_types_list) {
      const QualifiedTypeList& list = cu.types;
      for (const auto& cu_type : list) {
        cu_types.emplace_back(TypeIdentifier{getOrRegister(cu_type)});
      }
    }
    const bool has_cu_types = !cu_types.empty();
    module.types_list       = std::move(cu_types);
    LOG_DEBUG("Done: Register module types")
    return has_cu_types;
  }

  TypeIdentifier getOrRegisterType(const MallocData& data) override {
    const bool gpu_allocation = is_kind(data.kind, MemOpKind::GpuMallocLike);
    // TypeART knows which calls write to argument 0, including names absent from dimeta's allocator registry.
    using Dataflow            = dimeta::CallBaseTypeConfig::Dataflow;
    const dimeta::CallBaseTypeConfig config{gpu_allocation ? Dataflow::kArgumentBackward : Dataflow::kAuto};
    auto val = dimeta::located_type_for(data.call, config);
    if (!val) {
      return {TYPEART_UNKNOWN_TYPE, 0};
    }

    if (gpu_allocation && workaround::is_indirect_output(data.call->getArgOperand(0))) {
      workaround::remove_pointer_level(*val);
    }
    LOG_DEBUG("Registering malloc-like")
    return {getOrRegister(val->type, true), array_size(val->type)};
  }

  TypeIdentifier getOrRegisterType(const AllocaData& data) override {
    // LOG_INFO("Start register alloca \"" << *data.alloca << "\"")
    const auto alloc_type = getOrRegisterTypeValue(data.alloca);
    return {alloc_type.type_id, alloc_type.num_elements};
  }

  TypeIdentifier getOrRegisterType(const GlobalData& data) override {
    // LOG_INFO("Start register global \"" << *data.global << IR"\"")
    return getOrRegisterTypeValue(data.global);
  }

  ~DimetaTypeManager() = default;
};

std::unique_ptr<typeart::TypeGenerator> make_dimeta_typeidgen(std::string_view file,
                                                              std::unique_ptr<TypeDatabase> database_of_types) {
  return std::make_unique<typeart::types::DimetaTypeManager>(std::string{file}, std::move(database_of_types));
}

}  // namespace typeart::types
