// Overflow-checked unsigned arithmetic for offsets, extents and sizes read from untrusted input.
//
// Every size or offset that comes out of a file header or a descriptor goes through these before it
// is compared, multiplied or used to index memory. A result of std::nullopt means "does not fit in
// 64 bits"; callers turn that into a rejection, never into a wrapped value.
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace zethus::checked {

inline constexpr std::uint64_t kU64Max = std::numeric_limits<std::uint64_t>::max();

constexpr std::optional<std::uint64_t> add(std::uint64_t a, std::uint64_t b) noexcept {
  if (a > kU64Max - b) return std::nullopt;
  return a + b;
}

constexpr std::optional<std::uint64_t> sub(std::uint64_t a, std::uint64_t b) noexcept {
  if (b > a) return std::nullopt;
  return a - b;
}

constexpr std::optional<std::uint64_t> mul(std::uint64_t a, std::uint64_t b) noexcept {
  if (a != 0 && b > kU64Max / a) return std::nullopt;
  return a * b;
}

// Product of a list of extents. The empty product is 1 (a scalar has one element).
constexpr std::optional<std::uint64_t> product(std::span<const std::uint64_t> extents) noexcept {
  std::uint64_t acc = 1;
  for (std::uint64_t e : extents) {
    auto next = mul(acc, e);
    if (!next) return std::nullopt;
    acc = *next;
  }
  return acc;
}

constexpr std::optional<std::uint64_t> align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
  if (alignment == 0) return std::nullopt;
  const std::uint64_t rem = value % alignment;
  if (rem == 0) return value;
  return add(value, alignment - rem);
}

constexpr std::optional<std::uint64_t> to_u64(std::int64_t v) noexcept {
  if (v < 0) return std::nullopt;
  return static_cast<std::uint64_t>(v);
}

constexpr std::optional<std::int64_t> to_i64(std::uint64_t v) noexcept {
  if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return std::nullopt;
  return static_cast<std::int64_t>(v);
}

constexpr std::optional<std::int32_t> to_i32(std::int64_t v) noexcept {
  if (v < std::numeric_limits<std::int32_t>::min() || v > std::numeric_limits<std::int32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<std::int32_t>(v);
}

// True when [offset, offset + length) lies inside [0, limit), without overflowing.
constexpr bool range_within(std::uint64_t offset, std::uint64_t length, std::uint64_t limit) noexcept {
  auto end = add(offset, length);
  return end && *end <= limit;
}

}  // namespace zethus::checked
