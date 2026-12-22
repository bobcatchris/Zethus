// The protobuf wire format, written by hand: exactly as much of it as the gateway <-> core protocol uses,
// with no generated code and no third-party runtime in the core binary.
//
// The encoder produces what the gateway's own codec (backend/app/engine/ipc/wire.py) produces for the same
// message, byte for byte: fields in ascending number order, singular scalars left out at their default
// value, `optional` scalars written whenever they are set (a 0.0 that has to reach the wire does), and
// embedded messages written whether or not they are empty (the field's presence is what selects a oneof
// member).
//
// The decoder is for untrusted input. A length is checked against what is left of the input before
// anything is read, a varint is bounded to ten bytes with its overflow bit checked, a known field that
// arrives with the wrong wire type is an error rather than a guess, and unknown fields are skipped by
// their wire type so an additive field from a newer peer does not break this reader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::ipc::wire {

enum class WireType : std::uint8_t { Varint = 0, Fixed64 = 1, Len = 2, Fixed32 = 5 };

// The largest field number protobuf allows.
inline constexpr std::uint32_t kMaxFieldNumber = (1u << 29) - 1u;

// CRC-32/ISO-HDLC, the checksum zlib, Ethernet and PNG use: reflected polynomial 0xEDB88320, initial value
// and final xor 0xFFFFFFFF. crc32("123456789") is 0xCBF43926.
std::uint32_t crc32(std::span<const std::uint8_t> bytes) noexcept;

// ---------------------------------------------------------------------------------------------- encoder

class Writer {
 public:
  // Singular proto3 scalars: written only when the value is not the type's default.
  Writer& put_uint(std::uint32_t field, std::uint64_t value);
  Writer& put_int(std::uint32_t field, std::int64_t value);  // int64: a negative value is ten bytes
  Writer& put_bool(std::uint32_t field, bool value);
  Writer& put_double(std::uint32_t field, double value);
  Writer& put_string(std::uint32_t field, std::string_view value);
  Writer& put_bytes(std::uint32_t field, std::span<const std::uint8_t> value);

  // `float` (fixed32), the one the protocol has is GenerateSpec.attention_sparsity: written when its bits are not all zero.
  Writer& put_float(std::uint32_t field, float value);

  // `optional double`: written when the value is set, including 0.0.
  Writer& put_double_if_set(std::uint32_t field, const std::optional<double>& value);

  // `optional int64`: written when the value is set, 0 included. A named 0 is a value (EnhancePromptSpec.thinking_tokens: no
  // thinking), where put_int leaves a zero out like a default and the reader would see "not named".
  Writer& put_int_if_set(std::uint32_t field, const std::optional<std::int64_t>& value);

  // An embedded message or a repeated element: always written.
  Writer& put_message(std::uint32_t field, std::span<const std::uint8_t> encoded);
  Writer& put_message(std::uint32_t field, const Writer& body) { return put_message(field, body.bytes()); }

  std::span<const std::uint8_t> bytes() const noexcept { return buf_; }
  std::size_t size() const noexcept { return buf_.size(); }
  std::vector<std::uint8_t> take() && { return std::move(buf_); }

 private:
  void put_tag(std::uint32_t field, WireType type);
  void put_varint(std::uint64_t value);
  void put_fixed64(std::uint64_t bits);
  void put_fixed32(std::uint32_t bits);

  std::vector<std::uint8_t> buf_;
};

// ---------------------------------------------------------------------------------------------- decoder

struct Field {
  std::uint32_t number{0};
  WireType type{WireType::Varint};
  std::uint64_t scalar{0};                  // the varint, or the raw bits of a fixed64 / fixed32 field
  std::span<const std::uint8_t> payload{};  // the content of a length-delimited field
};

class Reader {
 public:
  explicit Reader(std::span<const std::uint8_t> input) noexcept : rest_(input) {}

  // Reads the next field into *out. True when a field was read, false at the clean end of the input, an
  // error when what is left is not a well formed field.
  Result<bool> next(Field* out);

 private:
  std::span<const std::uint8_t> rest_;
};

// Checked conversions of a field whose schema type is known. Each fails with Errc::Corrupt, naming the
// field, when the wire type or the value does not fit.
Result<std::uint32_t> as_u32(const Field& field);
Result<std::uint64_t> as_u64(const Field& field);
Result<std::int64_t> as_i64(const Field& field);
Result<bool> as_bool(const Field& field);
Result<double> as_double(const Field& field);
// A `float`: a fixed32 as the schema says, or a fixed64 holding a double, which the gateway's own encoder writes for the one float
// field of the protocol (GenerateSpec.attention_sparsity, protocol 1.2; backend/app/engine/ipc/messages.py spells it "d"). A peer that
// read only the schema's wire type would skip that field as unknown, so a nonzero override would never arrive; this reads both. A
// double that is finite but beyond the float range is refused, not rounded to an infinity.
Result<float> as_float(const Field& field);
Result<std::string> as_string(const Field& field);  // valid UTF-8 only, as `string` requires
Result<std::vector<std::uint8_t>> as_bytes(const Field& field);  // `bytes`: any octets
Result<std::string> as_byte_string(const Field& field);          // `bytes` that hold text (JSON), kept as is
Result<std::span<const std::uint8_t>> as_message(const Field& field);

}  // namespace zethus::ipc::wire
