// Tensor element types. The numeric values are the plugin ABI's zethus_dtype codes (checked by a
// static_assert below), so a dtype read from a checkpoint header can be handed to a backend as is.
//
// The set is the one the reference checkpoint reader supports: 15 types, every one a whole number
// of bytes. Sub-byte and complex types are rejected by name at the file-format layer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "zethus/abi/backend.h"

namespace zethus {

enum class DType : std::int32_t {
  Invalid = 0,
  F32 = 1,
  F16 = 2,
  BF16 = 3,
  F64 = 4,
  I8 = 5,
  U8 = 6,
  I16 = 7,
  U16 = 8,
  I32 = 9,
  U32 = 10,
  I64 = 11,
  U64 = 12,
  Bool = 13,
  F8E4M3 = 14,
  F8E5M2 = 15,
};

static_assert(static_cast<std::int32_t>(DType::F32) == ZETHUS_DTYPE_F32);
static_assert(static_cast<std::int32_t>(DType::F16) == ZETHUS_DTYPE_F16);
static_assert(static_cast<std::int32_t>(DType::BF16) == ZETHUS_DTYPE_BF16);
static_assert(static_cast<std::int32_t>(DType::F64) == ZETHUS_DTYPE_F64);
static_assert(static_cast<std::int32_t>(DType::I8) == ZETHUS_DTYPE_I8);
static_assert(static_cast<std::int32_t>(DType::U8) == ZETHUS_DTYPE_U8);
static_assert(static_cast<std::int32_t>(DType::I16) == ZETHUS_DTYPE_I16);
static_assert(static_cast<std::int32_t>(DType::U16) == ZETHUS_DTYPE_U16);
static_assert(static_cast<std::int32_t>(DType::I32) == ZETHUS_DTYPE_I32);
static_assert(static_cast<std::int32_t>(DType::U32) == ZETHUS_DTYPE_U32);
static_assert(static_cast<std::int32_t>(DType::I64) == ZETHUS_DTYPE_I64);
static_assert(static_cast<std::int32_t>(DType::U64) == ZETHUS_DTYPE_U64);
static_assert(static_cast<std::int32_t>(DType::Bool) == ZETHUS_DTYPE_BOOL);
static_assert(static_cast<std::int32_t>(DType::F8E4M3) == ZETHUS_DTYPE_F8_E4M3);
static_assert(static_cast<std::int32_t>(DType::F8E5M2) == ZETHUS_DTYPE_F8_E5M2);

// Bytes per element; 0 for DType::Invalid.
constexpr std::size_t dtype_size(DType t) noexcept {
  switch (t) {
    case DType::F64:
    case DType::I64:
    case DType::U64: return 8;
    case DType::F32:
    case DType::I32:
    case DType::U32: return 4;
    case DType::F16:
    case DType::BF16:
    case DType::I16:
    case DType::U16: return 2;
    case DType::I8:
    case DType::U8:
    case DType::Bool:
    case DType::F8E4M3:
    case DType::F8E5M2: return 1;
    case DType::Invalid: return 0;
  }
  return 0;
}

// The names the safetensors format uses ("BF16", "F8_E4M3", ...).
constexpr const char* dtype_name(DType t) noexcept {
  switch (t) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::F64: return "F64";
    case DType::I8: return "I8";
    case DType::U8: return "U8";
    case DType::I16: return "I16";
    case DType::U16: return "U16";
    case DType::I32: return "I32";
    case DType::U32: return "U32";
    case DType::I64: return "I64";
    case DType::U64: return "U64";
    case DType::Bool: return "BOOL";
    case DType::F8E4M3: return "F8_E4M3";
    case DType::F8E5M2: return "F8_E5M2";
    case DType::Invalid: return "invalid";
  }
  return "invalid";
}

constexpr std::optional<DType> dtype_from_name(std::string_view name) noexcept {
  constexpr DType all[] = {DType::F32, DType::F16, DType::BF16, DType::F64,    DType::I8,     DType::U8,
                           DType::I16, DType::U16, DType::I32,  DType::U32,    DType::I64,    DType::U64,
                           DType::Bool, DType::F8E4M3, DType::F8E5M2};
  for (DType t : all) {
    if (name == dtype_name(t)) return t;
  }
  return std::nullopt;
}

}  // namespace zethus
