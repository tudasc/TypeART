// RUN: %run %s 2>&1 | %filecheck %s
// REQUIRES: dimeta

#include "RuntimeInterface.h"
#include "util.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

struct alignas(16) Empty {};

struct Wrapper {
  int header;
  Empty empty;
};

static void check_addr(const char* label, const void* addr) {
  typeart_type_info info;
  typeart_status status = typeart_get_type(addr, &info);
  if (status == TYPEART_OK) {
    std::fprintf(stderr, "[%s] %s name=%s count=%zu\n", label, err_code_to_string(status),
                 typeart_get_type_name(info.type_id), info.count);
  } else {
    std::fprintf(stderr, "[%s] %s\n", label, err_code_to_string(status));
  }
}

int main() {
  Empty* e = static_cast<Empty*>(std::malloc(sizeof(Empty)));
  // CHECK: [empty-base] TYPEART_OK name={{(_ZTS5Empty|Empty)}} count=1
  check_addr("empty-base", e);
  // CHECK: [empty-plus4] TYPEART_BAD_ALIGNMENT
  check_addr("empty-plus4", reinterpret_cast<const char*>(e) + 4);
  std::free(e);

  Wrapper* w = static_cast<Wrapper*>(std::malloc(sizeof(Wrapper)));
  // CHECK: [wrapper-base] TYPEART_OK name={{(_ZTS7Wrapper|Wrapper)}} count=1
  check_addr("wrapper-base", w);
  // CHECK: [wrapper-empty-base] TYPEART_OK name={{(_ZTS5Empty|Empty)}} count=1
  check_addr("wrapper-empty-base", &w->empty);
  // CHECK: [wrapper-empty-plus4] TYPEART_BAD_ALIGNMENT
  check_addr("wrapper-empty-plus4", reinterpret_cast<const char*>(&w->empty) + 4);
  {
    typeart_type_info w_info;
    typeart_get_type(w, &w_info);
    typeart_struct_layout w_layout{};
    typeart_resolve_type_id(w_info.type_id, &w_layout);
    typeart_base_type_info sub{};
    size_t sub_off            = 99;
    typeart_status sub_status = typeart_get_subtype(&w_layout, w, offsetof(Wrapper, empty) + 4, &sub, &sub_off);
    // CHECK: [wrapper-empty-plus4-subtype] TYPEART_BAD_ALIGNMENT
    std::fprintf(stderr, "[wrapper-empty-plus4-subtype] %s\n", err_code_to_string(sub_status));
  }
  std::free(w);

  return 0;
}
