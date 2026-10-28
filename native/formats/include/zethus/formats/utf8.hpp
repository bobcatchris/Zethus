// Strict UTF-8 validation (RFC 3629): no overlong forms, no surrogates, nothing above U+10FFFF.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace zethus {

// Decodes one code point starting at s[pos]. On success returns the number of bytes consumed (1..4)
// and sets *cp; returns 0 when the bytes at pos are not well-formed UTF-8.
std::size_t utf8_decode(std::string_view s, std::size_t pos, std::uint32_t* cp) noexcept;

bool is_valid_utf8(std::string_view s) noexcept;

// Appends the UTF-8 encoding of cp, which must be a valid scalar value (not a surrogate, <= 0x10FFFF).
void utf8_append(std::string& out, std::uint32_t cp);

}  // namespace zethus
