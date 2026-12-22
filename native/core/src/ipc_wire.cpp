#include "zethus/core/ipc/wire.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>

#include "zethus/formats/utf8.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc::wire {

namespace {

constexpr std::array<std::uint32_t, 256> make_crc_table() noexcept {
  std::array<std::uint32_t, 256> table{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int bit = 0; bit < 8; ++bit) c = (c & 1u) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    table[i] = c;
  }
  return table;
}

constexpr std::array<std::uint32_t, 256> kCrcTable = make_crc_table();

Error corrupt(std::string message) { return make_error(Errc::Corrupt, std::move(message)); }

// A varint is at most ten bytes, and the tenth may only carry the top bit of a 64-bit value.
bool read_varint(std::span<const std::uint8_t>& input, std::uint64_t* out) noexcept {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 10; ++i) {
    if (i >= input.size()) return false;
    const std::uint8_t byte = input[i];
    if (i == 9 && byte > 1) return false;
    value |= static_cast<std::uint64_t>(byte & 0x7Fu) << (7 * i);
    if ((byte & 0x80u) == 0) {
      input = input.subspan(i + 1);
      *out = value;
      return true;
    }
  }
  return false;
}

std::uint64_t load_le(std::span<const std::uint8_t> bytes) noexcept {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) value |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  return value;
}

Error wrong_type(const Field& field, const char* wanted) {
  return corrupt(strf("field %u: expected %s, found wire type %u", field.number, wanted,
                      static_cast<unsigned>(field.type)));
}

}  // namespace

std::uint32_t crc32(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t c = 0xFFFFFFFFu;
  for (const std::uint8_t b : bytes) c = kCrcTable[(c ^ b) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------------------------- Writer

void Writer::put_varint(std::uint64_t value) {
  while (value >= 0x80u) {
    buf_.push_back(static_cast<std::uint8_t>(value | 0x80u));
    value >>= 7;
  }
  buf_.push_back(static_cast<std::uint8_t>(value));
}

void Writer::put_fixed64(std::uint64_t bits) {
  for (std::size_t i = 0; i < 8; ++i) buf_.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
}

void Writer::put_fixed32(std::uint32_t bits) {
  for (std::size_t i = 0; i < 4; ++i) buf_.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
}

void Writer::put_tag(std::uint32_t field, WireType type) {
  assert(field >= 1 && field <= kMaxFieldNumber);
  put_varint((static_cast<std::uint64_t>(field) << 3) | static_cast<std::uint64_t>(type));
}

Writer& Writer::put_uint(std::uint32_t field, std::uint64_t value) {
  if (value == 0) return *this;
  put_tag(field, WireType::Varint);
  put_varint(value);
  return *this;
}

Writer& Writer::put_int(std::uint32_t field, std::int64_t value) {
  if (value == 0) return *this;
  put_tag(field, WireType::Varint);
  put_varint(static_cast<std::uint64_t>(value));
  return *this;
}

Writer& Writer::put_bool(std::uint32_t field, bool value) {
  if (!value) return *this;
  put_tag(field, WireType::Varint);
  put_varint(1);
  return *this;
}

Writer& Writer::put_double(std::uint32_t field, double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  if (bits == 0) return *this;
  put_tag(field, WireType::Fixed64);
  put_fixed64(bits);
  return *this;
}

Writer& Writer::put_float(std::uint32_t field, float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if (bits == 0) return *this;
  put_tag(field, WireType::Fixed32);
  put_fixed32(bits);
  return *this;
}

Writer& Writer::put_double_if_set(std::uint32_t field, const std::optional<double>& value) {
  if (!value.has_value()) return *this;
  put_tag(field, WireType::Fixed64);
  put_fixed64(std::bit_cast<std::uint64_t>(*value));
  return *this;
}

Writer& Writer::put_int_if_set(std::uint32_t field, const std::optional<std::int64_t>& value) {
  if (!value.has_value()) return *this;
  put_tag(field, WireType::Varint);
  put_varint(static_cast<std::uint64_t>(*value));
  return *this;
}

Writer& Writer::put_string(std::uint32_t field, std::string_view value) {
  if (value.empty()) return *this;
  put_tag(field, WireType::Len);
  put_varint(value.size());
  buf_.insert(buf_.end(), value.begin(), value.end());
  return *this;
}

Writer& Writer::put_bytes(std::uint32_t field, std::span<const std::uint8_t> value) {
  if (value.empty()) return *this;
  return put_message(field, value);
}

Writer& Writer::put_message(std::uint32_t field, std::span<const std::uint8_t> encoded) {
  put_tag(field, WireType::Len);
  put_varint(encoded.size());
  buf_.insert(buf_.end(), encoded.begin(), encoded.end());
  return *this;
}

// ---------------------------------------------------------------------------------------------- Reader

Result<bool> Reader::next(Field* out) {
  if (rest_.empty()) return false;

  std::uint64_t tag = 0;
  if (!read_varint(rest_, &tag)) return corrupt("a field tag is truncated or longer than ten bytes");
  const std::uint64_t number = tag >> 3;
  if (number == 0 || number > kMaxFieldNumber) {
    return corrupt(strf("field number %llu is out of range", static_cast<unsigned long long>(number)));
  }

  Field field;
  field.number = static_cast<std::uint32_t>(number);
  switch (tag & 7u) {
    case 0:
      field.type = WireType::Varint;
      if (!read_varint(rest_, &field.scalar)) {
        return corrupt(strf("field %u: the varint is truncated or does not fit in 64 bits", field.number));
      }
      break;
    case 1:
      field.type = WireType::Fixed64;
      if (rest_.size() < 8) return corrupt(strf("field %u: fixed64 is truncated", field.number));
      field.scalar = load_le(rest_.first(8));
      rest_ = rest_.subspan(8);
      break;
    case 2: {
      field.type = WireType::Len;
      std::uint64_t length = 0;
      if (!read_varint(rest_, &length)) return corrupt(strf("field %u: the length is truncated", field.number));
      if (length > rest_.size()) {
        return corrupt(strf("field %u: length %llu runs past the %zu bytes that are left", field.number,
                            static_cast<unsigned long long>(length), rest_.size()));
      }
      field.payload = rest_.first(static_cast<std::size_t>(length));
      rest_ = rest_.subspan(static_cast<std::size_t>(length));
      break;
    }
    case 5:
      field.type = WireType::Fixed32;
      if (rest_.size() < 4) return corrupt(strf("field %u: fixed32 is truncated", field.number));
      field.scalar = load_le(rest_.first(4));
      rest_ = rest_.subspan(4);
      break;
    default:
      return corrupt(strf("field %u: wire type %llu is not supported", field.number,
                          static_cast<unsigned long long>(tag & 7u)));
  }
  *out = field;
  return true;
}

// ---------------------------------------------------------------------------------------------- as_*

Result<std::uint64_t> as_u64(const Field& field) {
  if (field.type != WireType::Varint) return wrong_type(field, "a varint");
  return field.scalar;
}

Result<std::uint32_t> as_u32(const Field& field) {
  if (field.type != WireType::Varint) return wrong_type(field, "a varint");
  if (field.scalar > 0xFFFFFFFFull) {
    return corrupt(strf("field %u: %llu does not fit in 32 bits", field.number,
                        static_cast<unsigned long long>(field.scalar)));
  }
  return static_cast<std::uint32_t>(field.scalar);
}

Result<std::int64_t> as_i64(const Field& field) {
  if (field.type != WireType::Varint) return wrong_type(field, "a varint");
  return static_cast<std::int64_t>(field.scalar);
}

Result<bool> as_bool(const Field& field) {
  if (field.type != WireType::Varint) return wrong_type(field, "a varint");
  return field.scalar != 0;
}

Result<double> as_double(const Field& field) {
  if (field.type != WireType::Fixed64) return wrong_type(field, "a fixed64");
  return std::bit_cast<double>(field.scalar);
}

Result<float> as_float(const Field& field) {
  if (field.type == WireType::Fixed32) return std::bit_cast<float>(static_cast<std::uint32_t>(field.scalar));
  if (field.type != WireType::Fixed64) return wrong_type(field, "a fixed32 (or a fixed64 double)");
  const double wide = std::bit_cast<double>(field.scalar);
  // An infinity or a NaN keeps its meaning in a float; a finite value the float cannot hold has no defined conversion.
  if (std::isfinite(wide) && std::fabs(wide) > static_cast<double>(std::numeric_limits<float>::max())) {
    return corrupt(strf("field %u: the double does not fit in a float", field.number));
  }
  return static_cast<float>(wide);
}

Result<std::string> as_string(const Field& field) {
  if (field.type != WireType::Len) return wrong_type(field, "a length-delimited string");
  const std::string_view text(reinterpret_cast<const char*>(field.payload.data()), field.payload.size());
  if (!is_valid_utf8(text)) return corrupt(strf("field %u: the string is not valid UTF-8", field.number));
  return std::string(text);
}

Result<std::vector<std::uint8_t>> as_bytes(const Field& field) {
  if (field.type != WireType::Len) return wrong_type(field, "length-delimited bytes");
  return std::vector<std::uint8_t>(field.payload.begin(), field.payload.end());
}

Result<std::string> as_byte_string(const Field& field) {
  if (field.type != WireType::Len) return wrong_type(field, "length-delimited bytes");
  return std::string(reinterpret_cast<const char*>(field.payload.data()), field.payload.size());
}

Result<std::span<const std::uint8_t>> as_message(const Field& field) {
  if (field.type != WireType::Len) return wrong_type(field, "an embedded message");
  return field.payload;
}

}  // namespace zethus::ipc::wire
