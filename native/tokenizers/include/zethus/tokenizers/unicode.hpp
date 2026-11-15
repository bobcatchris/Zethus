// Unicode foundation for the native tokenizer (Z-839 Step 1b, from-scratch C++20).
//
// HF tokenizers normalize with NFC/NFKC and pre-tokenize with a Unicode-property regex; matching them
// bit-for-bit needs real Unicode data, not std::regex (which has no \p{L}). The tables in
// unicode_tables.cpp are generated from Python's unicodedata (gen_unicode_tables.py); the composition
// map is derived from that interpreter's own NFC so this NFC agrees with the reference. Hangul is
// algorithmic here. No third-party Unicode dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace zethus::tokenizers::unicode {

// The 30 Unicode general categories, in the canonical order.
enum class Cat : std::uint8_t {
  Lu, Ll, Lt, Lm, Lo, Mn, Mc, Me, Nd, Nl, No,
  Pc, Pd, Ps, Pe, Pi, Pf, Po, Sm, Sc, Sk, So,
  Zs, Zl, Zp, Cc, Cf, Cs, Co, Cn
};

struct CatRange { char32_t lo, hi; Cat cat; };
struct DecompEntry { char32_t cp; std::uint32_t off; std::uint8_t len; };
struct CccEntry { char32_t cp; std::uint8_t ccc; };
struct CompEntry { char32_t a, b, cp; };

// Generated tables (unicode_tables.cpp).
extern const CatRange kCatRanges[];
extern const std::size_t kCatRangesN;
extern const char32_t kWhiteSpace[];
extern const std::size_t kWhiteSpaceN;
extern const char32_t kDecompData[];
extern const DecompEntry kCanonDecomp[];
extern const std::size_t kCanonDecompN;
extern const DecompEntry kCompatDecomp[];
extern const std::size_t kCompatDecompN;
extern const CccEntry kCcc[];
extern const std::size_t kCccN;
extern const CompEntry kComp[];
extern const std::size_t kCompN;

// UTF-8 <-> codepoints. decode replaces an invalid byte with U+FFFD (input from JSON is valid UTF-8).
std::u32string decode_utf8(std::string_view utf8);
std::string encode_utf8(std::u32string_view cps);
void encode_utf8_cp(char32_t cp, std::string& out);

// Properties.
Cat category(char32_t cp);
bool is_letter(char32_t cp);      // \p{L}: Lu Ll Lt Lm Lo
bool is_number(char32_t cp);      // \p{N}: Nd Nl No
bool is_mark(char32_t cp);        // \p{M}: Mn Mc Me
bool is_whitespace(char32_t cp);  // the White_Space property (\s in the regex crate)
std::uint8_t combining_class(char32_t cp);

// Normalization (canonical / compatibility composition).
std::u32string normalize_nfc(std::u32string_view cps);
std::u32string normalize_nfkc(std::u32string_view cps);

}  // namespace zethus::tokenizers::unicode