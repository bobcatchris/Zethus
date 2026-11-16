#include "zethus/tokenizers/byte_level.hpp"

#include <array>
#include <unordered_map>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

struct ByteMap {
  std::array<char32_t, 256> b2c{};
  std::unordered_map<char32_t, unsigned char> c2b{};
  ByteMap() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      char32_t c;
      if (direct[i]) {
        c = static_cast<char32_t>(b);
      } else {
        c = static_cast<char32_t>(256 + n);
        ++n;
      }
      b2c[i] = c;
      c2b[c] = static_cast<unsigned char>(b);
    }
  }
};

const ByteMap kMap;

}  // namespace

char32_t byte_to_char(unsigned char b) { return kMap.b2c[b]; }

unsigned char char_to_byte(char32_t c) {
  auto it = kMap.c2b.find(c);
  return (it != kMap.c2b.end()) ? it->second : static_cast<unsigned char>('?');
}

std::u32string to_byte_level(std::u32string_view text) {
  const std::string utf8 = unicode::encode_utf8(text);
  std::u32string out;
  out.reserve(utf8.size());
  for (const unsigned char b : utf8) out.push_back(byte_to_char(b));
  return out;
}

std::string from_byte_level(std::u32string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const char32_t c : text) {
    out.push_back(static_cast<char>(char_to_byte(c)));
  }
  return out;
}

}  // namespace zethus::tokenizers