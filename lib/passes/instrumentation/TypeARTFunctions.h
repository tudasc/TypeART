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

#ifndef TYPEART_TYPEARTFUNCTIONS_H
#define TYPEART_TYPEARTFUNCTIONS_H

#include "InstrumentationHelper.h"
#include "configuration/Configuration.h"
#include "instrumentation/TypeIDProvider.h"

#include <memory>

namespace llvm {
class Function;
class Type;
class Module;
}  // namespace llvm

namespace typeart {
class InstrumentationHelper;

namespace config {
class Configuration;
}

enum class IFunc : unsigned {
  heap,
  heap_bytes,
  stack,
  global,
  free,
  scope,
  heap_omp,
  heap_bytes_omp,
  stack_omp,
  free_omp,
  scope_omp,
  heap_cuda,
  heap_bytes_cuda,
  free_cuda,
  heap_hip,
  heap_bytes_hip,
  free_hip,
  type
};

IFunc ifunc_for_function(IFunc general_type, llvm::Value* value);

class TAFunctionQuery {
 public:
  [[nodiscard]] virtual llvm::Function* getFunctionFor(
      IFunc id, TypeSerializationImplementation impl = TypeSerializationImplementation::FILE) const = 0;
  virtual ~TAFunctionQuery()                                                                        = default;
};

std::unique_ptr<TAFunctionQuery> declare_instrumentation_functions(llvm::Module& m,
                                                                   const config::Configuration& configuration);

}  // namespace typeart

#endif  // TYPEART_TYPEARTFUNCTIONS_H
