// Standard-alphabet base64 (RFC 4648 section 4), strict: padding required, no whitespace, no other
// characters. Checkpoint metadata stores structured values as "<name>_base64" strings.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus {

Result<std::vector<std::uint8_t>> base64_decode(std::string_view text);
std::string base64_encode(std::span<const std::uint8_t> bytes);

}  // namespace zethus
