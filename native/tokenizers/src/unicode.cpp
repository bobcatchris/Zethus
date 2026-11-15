// Unicode foundation: UTF-8, properties, and NFC/NFKC (Z-839 Step 1b). See unicode.hpp.
#include "zethus/tokenizers/unicode.hpp"

#include <algorithm>

namespace zethus::tokenizers::unicode {

// ---------------------------------------------------------------------------------------- UTF-8

void encode_utf8_cp(char32_t cp, std::string& out) {
  const auto c = static_cast<std::uint32_t>(cp);
  if (c <= 0x7F) {
    out.push_back(static_cast<char>(c));
  } else if (c <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (c >> 6)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (c >> 12)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (c >> 18)));
    out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

std::string encode_utf8(std::u32string_view cps) {
  std::string out;
  out.reserve(cps.size());
  for (char32_t cp : cps) encode_utf8_cp(cp, out);
  return out;
}

std::u32string decode_utf8(std::string_view utf8) {
  std::u32string out;
  out.reserve(utf8.size());
  std::size_t i = 0;
  const auto n = utf8.size();
  const auto cont = [&](std::size_t k) -> bool {
    return k < n && (static_cast<unsigned char>(utf8[k]) & 0xC0) == 0x80;
  };
  while (i < n) {
    const auto b0 = static_cast<unsigned char>(utf8[i]);
    char32_t cp = 0xFFFD;
    std::size_t len = 1;
    if (b0 <= 0x7F) {
      cp = b0;
    } else if ((b0 & 0xE0) == 0xC0 && cont(i + 1)) {
      cp = static_cast<char32_t>(((b0 & 0x1F) << 6) | (static_cast<unsigned char>(utf8[i + 1]) & 0x3F));
      len = 2;
      if (cp < 0x80) cp = 0xFFFD;
    } else if ((b0 & 0xF0) == 0xE0 && cont(i + 1) && cont(i + 2)) {
      cp = static_cast<char32_t>(((b0 & 0x0F) << 12) | ((static_cast<unsigned char>(utf8[i + 1]) & 0x3F) << 6) |
                                 (static_cast<unsigned char>(utf8[i + 2]) & 0x3F));
      len = 3;
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
    } else if ((b0 & 0xF8) == 0xF0 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
      cp = static_cast<char32_t>(((b0 & 0x07) << 18) | ((static_cast<unsigned char>(utf8[i + 1]) & 0x3F) << 12) |
                                 ((static_cast<unsigned char>(utf8[i + 2]) & 0x3F) << 6) |
                                 (static_cast<unsigned char>(utf8[i + 3]) & 0x3F));
      len = 4;
      if (cp < 0x10000 || cp > 0x10FFFF) cp = 0xFFFD;
    }
    out.push_back(cp);
    i += len;
  }
  return out;
}

// ---------------------------------------------------------------------------------------- properties

Cat category(char32_t cp) {
  if (cp > 0x10FFFF) return Cat::Cn;
  std::size_t lo = 0, hi = kCatRangesN;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (kCatRanges[mid].lo <= cp) lo = mid + 1;
    else hi = mid;
  }
  return kCatRanges[lo - 1].cat;
}

bool is_letter(char32_t cp) {
  const Cat c = category(cp);
  return c == Cat::Lu || c == Cat::Ll || c == Cat::Lt || c == Cat::Lm || c == Cat::Lo;
}

bool is_number(char32_t cp) {
  const Cat c = category(cp);
  return c == Cat::Nd || c == Cat::Nl || c == Cat::No;
}

bool is_mark(char32_t cp) {
  const Cat c = category(cp);
  return c == Cat::Mn || c == Cat::Mc || c == Cat::Me;
}

bool is_whitespace(char32_t cp) {
  return std::binary_search(kWhiteSpace, kWhiteSpace + kWhiteSpaceN, cp);
}

std::uint8_t combining_class(char32_t cp) {
  const CccEntry* it = std::lower_bound(kCcc, kCcc + kCccN, cp,
                                        [](const CccEntry& e, char32_t v) { return e.cp < v; });
  if (it != kCcc + kCccN && it->cp == cp) return it->ccc;
  return 0;
}

// ---------------------------------------------------------------------------------------- normalization

namespace {

constexpr char32_t kHangulSBase = 0xAC00;
constexpr char32_t kHangulLBase = 0x1100;
constexpr char32_t kHangulVBase = 0x1161;
constexpr char32_t kHangulTBase = 0x11A7;
constexpr char32_t kHangulLCount = 19;
constexpr char32_t kHangulVCount = 21;
constexpr char32_t kHangulTCount = 28;
constexpr char32_t kHangulNCount = kHangulVCount * kHangulTCount;
constexpr char32_t kHangulSCount = kHangulLCount * kHangulNCount;

const DecompEntry* find_decomp(const DecompEntry* table, std::size_t n, char32_t cp) {
  const DecompEntry* it = std::lower_bound(table, table + n, cp,
                                           [](const DecompEntry& e, char32_t v) { return e.cp < v; });
  if (it != table + n && it->cp == cp) return it;
  return nullptr;
}

void decompose_cp(char32_t cp, bool compat, std::u32string& out) {
  if (cp >= kHangulSBase && cp < kHangulSBase + kHangulSCount) {
    const char32_t s = cp - kHangulSBase;
    out.push_back(static_cast<char32_t>(kHangulLBase + s / kHangulNCount));
    out.push_back(static_cast<char32_t>(kHangulVBase + (s % kHangulNCount) / kHangulTCount));
    const char32_t t = s % kHangulTCount;
    if (t != 0) out.push_back(static_cast<char32_t>(kHangulTBase + t));
    return;
  }
  const DecompEntry* e = find_decomp(kCanonDecomp, kCanonDecompN, cp);
  if (e == nullptr && compat) e = find_decomp(kCompatDecomp, kCompatDecompN, cp);
  if (e == nullptr) {
    out.push_back(cp);
    return;
  }
  for (std::uint8_t k = 0; k < e->len; ++k) {
    decompose_cp(kDecompData[e->off + k], compat, out);
  }
}

void canonical_order(std::u32string& s) {
  for (std::size_t i = 1; i < s.size(); ++i) {
    const std::uint8_t ci = combining_class(s[i]);
    if (ci == 0) continue;
    std::size_t j = i;
    while (j > 0) {
      const std::uint8_t cj = combining_class(s[j - 1]);
      if (cj <= ci) break;
      std::swap(s[j - 1], s[j]);
      --j;
    }
  }
}

char32_t compose_pair(char32_t a, char32_t b) {
  // Hangul: L + V -> LV, LV + T -> LVT.
  if (a >= kHangulLBase && a < kHangulLBase + kHangulLCount &&
      b >= kHangulVBase && b < kHangulVBase + kHangulVCount) {
    return static_cast<char32_t>(kHangulSBase + (a - kHangulLBase) * kHangulNCount +
                                 (b - kHangulVBase) * kHangulTCount);
  }
  if (a >= kHangulSBase && a < kHangulSBase + kHangulSCount &&
      (a - kHangulSBase) % kHangulTCount == 0 &&
      b > kHangulTBase && b < kHangulTBase + kHangulTCount) {
    return static_cast<char32_t>(a + (b - kHangulTBase));
  }
  const CompEntry* it = std::lower_bound(kComp, kComp + kCompN, a,
                                         [](const CompEntry& e, char32_t v) { return e.a < v; });
  for (; it != kComp + kCompN && it->a == a; ++it) {
    if (it->b == b) return it->cp;
  }
  return 0;
}

std::u32string compose(const std::u32string& in) {
  std::u32string out;
  out.reserve(in.size());
  std::size_t starter = 0;
  bool have_starter = false;
  std::uint8_t last_ccc = 0;
  for (char32_t cp : in) {
    const std::uint8_t ccc = combining_class(cp);
    if (have_starter && (last_ccc == 0 || last_ccc < ccc)) {
      const char32_t c = compose_pair(out[starter], cp);
      if (c != 0) {
        out[starter] = c;
        continue;
      }
    }
    if (ccc == 0) {
      starter = out.size();
      have_starter = true;
    }
    out.push_back(cp);
    last_ccc = ccc;
  }
  return out;
}

std::u32string normalize(std::u32string_view cps, bool compat) {
  std::u32string decomposed;
  decomposed.reserve(cps.size());
  for (char32_t cp : cps) decompose_cp(cp, compat, decomposed);
  canonical_order(decomposed);
  return compose(decomposed);
}

}  // namespace

std::u32string normalize_nfc(std::u32string_view cps) { return normalize(cps, false); }
std::u32string normalize_nfkc(std::u32string_view cps) { return normalize(cps, true); }

}  // namespace zethus::tokenizers::unicode