#include "zethus/formats/utf8.hpp"

namespace zethus {

std::size_t utf8_decode(std::string_view s, std::size_t pos, std::uint32_t* cp) noexcept {
  if (pos >= s.size()) return 0;
  const auto b0 = static_cast<std::uint8_t>(s[pos]);
  if (b0 < 0x80) {
    *cp = b0;
    return 1;
  }
  auto cont = [&](std::size_t i) -> int {
    if (pos + i >= s.size()) return -1;
    const auto b = static_cast<std::uint8_t>(s[pos + i]);
    return (b & 0xc0u) == 0x80u ? static_cast<int>(b & 0x3fu) : -1;
  };
  if (b0 >= 0xc2 && b0 <= 0xdf) {
    const int c1 = cont(1);
    if (c1 < 0) return 0;
    *cp = (static_cast<std::uint32_t>(b0 & 0x1fu) << 6) | static_cast<std::uint32_t>(c1);
    return 2;
  }
  if (b0 >= 0xe0 && b0 <= 0xef) {
    const int c1 = cont(1);
    const int c2 = cont(2);
    if (c1 < 0 || c2 < 0) return 0;
    const std::uint32_t v = (static_cast<std::uint32_t>(b0 & 0x0fu) << 12) |
                            (static_cast<std::uint32_t>(c1) << 6) | static_cast<std::uint32_t>(c2);
    if (v < 0x800u) return 0;                    // overlong
    if (v >= 0xd800u && v <= 0xdfffu) return 0;  // surrogate
    *cp = v;
    return 3;
  }
  if (b0 >= 0xf0 && b0 <= 0xf4) {
    const int c1 = cont(1);
    const int c2 = cont(2);
    const int c3 = cont(3);
    if (c1 < 0 || c2 < 0 || c3 < 0) return 0;
    const std::uint32_t v = (static_cast<std::uint32_t>(b0 & 0x07u) << 18) |
                            (static_cast<std::uint32_t>(c1) << 12) | (static_cast<std::uint32_t>(c2) << 6) |
                            static_cast<std::uint32_t>(c3);
    if (v < 0x10000u || v > 0x10ffffu) return 0;  // overlong or beyond Unicode
    *cp = v;
    return 4;
  }
  return 0;  // stray continuation byte, 0xc0/0xc1, or 0xf5..0xff
}

bool is_valid_utf8(std::string_view s) noexcept {
  std::size_t i = 0;
  while (i < s.size()) {
    std::uint32_t cp = 0;
    const std::size_t n = utf8_decode(s, i, &cp);
    if (n == 0) return false;
    i += n;
  }
  return true;
}

void utf8_append(std::string& out, std::uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xc0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xe0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
  } else {
    out.push_back(static_cast<char>(0xf0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
  }
}

}  // namespace zethus
