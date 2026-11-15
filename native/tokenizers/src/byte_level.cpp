#include "zethus/tokenizers/byte_level.hpp"

#include <array>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

struct ByteMap {
  std::array<char32_t, 256> b2c{};
  ByteMap() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      if (direct[i]) {
        b2c[i] = static_cast<char32_t>(b);
      } else {
        b2c[i] = static_cast<char32_t>(256 + n);
        ++n;
      }
    }
  }
};

const ByteMap kMap;

}  // namespace

char32_t byte_to_char(unsigned char b) { return kMap.b2c[b]; }

std::u32string to_byte_level(std::u32string_view text) {
  const std::string utf8 = unicode::encode_utf8(text);
  std::u32string out;
  out.reserve(utf8.size());
  for (const unsigned char b : utf8) out.push_back(byte_to_char(b));
  return out;
}

}  // namespace zethus::tokenizers