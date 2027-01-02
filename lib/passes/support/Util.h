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

#ifndef TYPEART_UTIL_H
#define TYPEART_UTIL_H

// #include "Logger.h"

#include "compat/CallSite.h"

#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdlib>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Value.h>
#include <memory>
#include <optional>
#include <string>

namespace typeart::util {

inline std::optional<llvm::BitCastInst*> bitcast_for(llvm::Value* ptr_value) {
  if (auto* arg_bitcast = llvm::dyn_cast<llvm::BitCastInst>(ptr_value)) {
    return arg_bitcast;
  }

  std::optional<llvm::BitCastInst*> fallback;
  for (auto& use : ptr_value->uses()) {
    auto* use_value = use.get();
    auto* bitcast   = llvm::dyn_cast<llvm::BitCastInst>(use_value);
    if (bitcast == nullptr) {
      continue;
    }

    if (auto* primary_bitcast = llvm::dyn_cast<llvm::BitCastInst>(bitcast->getOperand(0))) {
      return primary_bitcast;
    }

    fallback = bitcast;
    return fallback;
  }
  return fallback;
}

namespace detail {
// http://www.open-std.org/jtc1/sc22/wg21/docs/papers/2015/n4502.pdf :
template <class>
struct type_sink {
  using type = void;
};
template <class T>
using type_sink_t = typename type_sink<T>::type;

#define has_member(_NAME_)                  \
  template <class T, class = void>          \
  struct has_##_NAME_ : std::false_type {}; \
  template <class T>                        \
  struct has_##_NAME_<T, type_sink_t<decltype(std::declval<T>()._NAME_())>> : std::true_type {};

// clang-format off
has_member(begin)
has_member(end)
#undef has_member

template <typename T>
using has_begin_end_t = typename std::integral_constant<bool,
      has_begin<T>{} && has_end<T>{}>::type;
// clang-format on

template <typename Val>
inline std::string dump(const Val& s, std::false_type) {
  std::string tmp;
  llvm::raw_string_ostream out(tmp);
  s.print(out);

  return tmp;
}

template <typename Val>
inline std::string dump(const Val& s, std::true_type) {
  auto beg = s.begin();
  auto end = s.end();
  if (beg == end) {
    return "[ ]";
  }

  std::string tmp;
  llvm::raw_string_ostream out(tmp);
  auto next = std::next(beg);
  out << "[ " << *(*(beg));
  std::for_each(next, end, [&out](auto v) { out << " , " << *v; });
  out << " ]";
  return out.str();
}

}  // namespace detail

template <typename Val>
inline std::string dump(const Val& s) {
  using namespace detail;
  return dump(s, has_begin_end_t<Val>{});
}

template <typename String>
inline std::string demangle(String&& s) {
  std::string name = std::string{s};
#if LLVM_VERSION_MAJOR < 15
  std::unique_ptr<char, decltype(&std::free)> demangled(llvm::itaniumDemangle(name.data(), nullptr, nullptr, nullptr),
                                                        &std::free);
#else
  std::unique_ptr<char, decltype(&std::free)> demangled(llvm::itaniumDemangle(name.data(), false), &std::free);
#endif
  if (demangled && demangled.get()[0] != '\0') {
    return {demangled.get()};
  }
  return name;
}

template <typename T>
inline std::string try_demangle(const T& site) {
  if constexpr (std::is_same_v<T, llvm::CallSite>) {
    if (site.isIndirectCall()) {
      return "";
    }
    return demangle(site.getCalledFunction()->getName());
  } else {
    if constexpr (std::is_same_v<T, llvm::Function>) {
      return demangle(site.getName());
    } else {
      return demangle(site);
    }
  }
}

template <typename Predicate>
inline std::vector<llvm::Instruction*> find_all(llvm::Function* f, Predicate&& p) {
  std::vector<llvm::Instruction*> v;
  for (auto& bb : *f) {
    for (auto& inst : bb) {
      if (p(inst)) {
        v.push_back(&inst);
      }
    }
  }
  return v;
}

inline bool regex_matches(const std::string& regex, const std::string& in, bool case_sensitive = false) {
  using namespace llvm;
  Regex r(regex, !case_sensitive ? Regex::IgnoreCase : Regex::NoFlags);
  return r.match(in);
}

inline std::string glob2regex(const std::string& glob) {
  // Handles glob with no error checking:
  // Choice: '{a,b,c}' eq. (a|b|c)
  // Any char in bracket: '[abc]' eq. [abc]
  // Any char: '?' eq. .
  // Any string: '*' eq. .*
  std::string glob_reg{"^"};
  int in_curly{0};
  for (char c : glob) {
    switch (c) {
      case '?':
        glob_reg += ".";
        break;
      case '*':
        glob_reg += ".*";
        break;
      case '{':
        ++in_curly;
        glob_reg += "(";
        break;
      case '}':
        if (in_curly > 0) {
          --in_curly;
          glob_reg += ")";
        } else {
          glob_reg += c;
        }
        break;
      case ',':
        glob_reg += (in_curly > 0 ? "|" : ",");
        break;
      default:
        if (strchr("()^$|*+.\\", c) != nullptr) {
          glob_reg += '\\';
        }
        glob_reg += c;
        break;
    }
  }
  glob_reg += "$";
  return glob_reg;
}

template <typename... StringTy>
bool with_any_of(llvm::StringRef lhs, StringTy&&... rhs) {
  return !lhs.empty() && ((lhs == rhs) || ...);
}

template <typename... StringTy>
inline bool starts_with_any_of(llvm::StringRef lhs, StringTy... rhs) {
#if LLVM_VERSION_MAJOR > 15
  return !lhs.empty() && ((lhs.starts_with(rhs)) || ...);
#else
  return !lhs.empty() && ((lhs.startswith(rhs)) || ...);
#endif
}

template <typename... StringTy>
inline bool ends_with_any_of(llvm::StringRef lhs, StringTy... rhs) {
#if LLVM_VERSION_MAJOR > 15
  return !lhs.empty() && ((lhs.ends_with(rhs)) || ...);
#else
  return !lhs.empty() && ((lhs.endswith(rhs)) || ...);
#endif
}

template <typename Matcher>
void for_each_cdtor(llvm::StringRef name, llvm::Module& module, Matcher&& matching_fn) {
  using namespace llvm;
  auto* GVCtor = module.getNamedGlobal(name);
  if (!GVCtor) {
    return;
  }
  if (Constant* Init = GVCtor->getInitializer()) {
    for (Value* OP : Init->operands()) {
      auto* const_struct = dyn_cast<ConstantStruct>(OP);
      if (!const_struct || const_struct->getNumOperands() < 3) {
        continue;
      }

      if (matching_fn(const_struct->getOperand(1))) {
        return;
      }
    }
  }
}

}  // namespace typeart::util

#endif  // TYPEART_UTIL_H
