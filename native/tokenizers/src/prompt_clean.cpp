// The Wan 2.2 raw-prompt preprocessing (Z-842 increment 2a). See prompt_clean.hpp for the chain and
// the honest fix_encoding refusal. Tables are generated (prompt_clean_tables.cpp, by
// native/tokenizers/tools/gen_prompt_clean_tables.py); normalization reuses unicode.cpp. No third-
// party dependency, no std::regex.

#include "zethus/tokenizers/prompt_clean.hpp"

#include <cstring>
#include <string>
#include <string_view>

#include "prompt_clean_tables.hpp"
#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

using unicode::decode_utf8;
using unicode::encode_utf8;
using unicode::normalize_nfc;
namespace pc = prompt_clean_tables;

// Coalesced, sorted ranges: binary search.
bool in_ranges(const pc::CpRange* ranges, std::size_t n, char32_t cp) {
  std::size_t lo = 0, hi = n;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < ranges[mid].lo) {
      hi = mid;
    } else if (cp > ranges[mid].hi) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

bool is_all_ascii(const std::u32string& text) {
  for (const char32_t cp : text)
    if (cp >= 0x80) return false;
  return true;
}

bool u32_equals_ascii(std::u32string_view s, const char* name, std::size_t len) {
  if (s.size() != len) return false;
  for (std::size_t i = 0; i < len; ++i)
    if (s[i] != static_cast<unsigned char>(name[i])) return false;
  return true;
}

// stdlib html.unescape (Python 3.13's _charref/_replace_charref), on codepoints.
const std::u32string* html5_exact(const std::u32string& s) {
  for (std::size_t i = 0; i < pc::kHtml5NamesN; ++i) {
    if (u32_equals_ascii(s, pc::kHtml5Names[i], std::strlen(pc::kHtml5Names[i]))) {
      static thread_local std::u32string hold;
      hold.assign(pc::kHtml5Data + pc::kHtml5Entries[i].value_off, pc::kHtml5Entries[i].value_len);
      return &hold;
    }
  }
  return nullptr;
}

std::u32string numeric_charref(std::u32string_view digits, bool hex) {
  // int(digits, base) with saturation: any value past 0x7FFFFFFF is past 0x10FFFF as well.
  std::uint64_t num = 0;
  for (const char32_t c : digits) {
    const std::uint64_t digit = c <= U'9' ? static_cast<std::uint64_t>(c - U'0')
                                          : static_cast<std::uint64_t>((c | 0x20) - U'a') + 10u;
    num = num * (hex ? 16u : 10u) + digit;
    if (num > 0x7FFFFFFFu) num = 0x7FFFFFFFu;
  }
  const std::uint32_t n = static_cast<std::uint32_t>(num);
  for (std::size_t i = 0; i < pc::kInvalidCharrefsN; ++i)
    if (pc::kInvalidCharrefs[i].cp == n) return std::u32string(1, pc::kInvalidCharrefs[i].repl);
  if ((n >= 0xD800 && n <= 0xDFFF) || n > 0x10FFFF) return std::u32string(1, U'\uFFFD');
  if (in_ranges(pc::kInvalidCodepoints, pc::kInvalidCodepointsN, static_cast<char32_t>(n)))
    return std::u32string();
  return std::u32string(1, static_cast<char32_t>(n));
}

bool named_char_ok(char32_t cp) {
  return cp != U'\t' && cp != U'\n' && cp != U'\f' && cp != U' ' && cp != U'<' && cp != U'&' &&
         cp != U'#' && cp != U';';
}

std::u32string stdlib_unescape(const std::u32string& text) {
  if (text.find(U'&') == std::u32string::npos) return text;
  std::u32string out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    if (text[i] != U'&') {
      out.push_back(text[i]);
      ++i;
      continue;
    }
    bool matched = false;
    std::size_t end = i + 1;  // one past the consumed charref
    if (i + 1 < n && text[i + 1] == U'#') {
      std::size_t j = i + 2, d = j;
      while (d < n && text[d] >= U'0' && text[d] <= U'9') ++d;
      if (d > j) {  // #[0-9]+;?
        end = d;
        if (end < n && text[end] == U';') ++end;
        out += numeric_charref(text.substr(j, d - j), false);
        i = end;
        matched = true;
      } else if (j < n && (text[j] == U'x' || text[j] == U'X')) {  // #[xX][0-9a-fA-F]+;?
        std::size_t h = j + 1, x = h;
        while (x < n && ((text[x] >= U'0' && text[x] <= U'9') || (text[x] | 0x20) >= U'a' && (text[x] | 0x20) <= U'f')) ++x;
        if (x > h) {
          end = x;
          if (end < n && text[end] == U';') ++end;
          out += numeric_charref(text.substr(h, x - h), true);
          i = end;
          matched = true;
        }
      }
      // '#' is outside the named class: nothing else can match.
    } else {
      std::size_t j = i + 1, d = j;
      while (d < n && d - j < 32 && named_char_ok(text[d])) ++d;
      if (d > j) {  // [^\t\n\f <&#;]{1,32};?
        end = d;
        if (end < n && text[end] == U';') ++end;
        const std::u32string s = text.substr(j, end - j);
        if (const std::u32string* v = html5_exact(s)) {
          out += *v;
        } else {
          bool hit = false;
          // _replace_charref's longest matching name: s[:x] for x from len(s)-1 down to 2.
          for (std::size_t x = s.size(); x > 2 && !hit;) {
            --x;
            if (const std::u32string* p = html5_exact(s.substr(0, x))) {
              out += *p;
              out += s.substr(x);
              hit = true;
            }
          }
          if (!hit) {
            out.push_back(U'&');  // '&' + s, unchanged
            out += s;
          }
        }
        i = end;
        matched = true;
      }
    }
    if (!matched) {
      out.push_back(U'&');
      ++i;
    }
  }
  return out;
}

// ftfy.unescape_html: HTML_ENTITY_RE = &#?[0-9A-Za-z]{1,24}; over ftfy.chardata.HTML_ENTITIES.
const std::u32string* ftfy_exact(const std::u32string& s) {
  for (std::size_t i = 0; i < pc::kFtfyNamesN; ++i) {
    if (u32_equals_ascii(s, pc::kFtfyNames[i], std::strlen(pc::kFtfyNames[i]))) {
      static thread_local std::u32string hold;
      hold.assign(pc::kFtfyData + pc::kFtfyEntries[i].value_off, pc::kFtfyEntries[i].value_len);
      return &hold;
    }
  }
  return nullptr;
}

bool entity_alnum(char32_t cp) {
  return (cp >= U'0' && cp <= U'9') || (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}

std::u32string ftfy_unescape_html(const std::u32string& text) {
  std::u32string out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    if (text[i] != U'&') {
      out.push_back(text[i]);
      ++i;
      continue;
    }
    std::size_t j = i + 1;
    if (j < n && text[j] == U'#') ++j;
    std::size_t k = j;
    while (k < n && k - j < 24 && entity_alnum(text[k])) ++k;
    if (k > j && k < n && text[k] == U';') {
      const std::u32string candidate = text.substr(i, k - i + 1);
      if (const std::u32string* v = ftfy_exact(candidate)) {
        out += *v;
      } else if (candidate.size() >= 2 && candidate[1] == U'#') {
        const std::u32string decoded = stdlib_unescape(candidate);
        // html.unescape decoding only part of the string is not what we want: keep the original.
        if (decoded.find(U';') == std::u32string::npos) {
          out += decoded;
        } else {
          out += candidate;
        }
      } else {
        out += candidate;
      }
      i = k + 1;
      continue;
    }
    out.push_back(U'&');
    ++i;
  }
  return out;
}

// ANSI_RE = \033\[((?:\d|;)*)([a-zA-Z])
std::u32string remove_terminal_escapes(const std::u32string& text) {
  std::u32string out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    if (text[i] != 0x1B || i + 1 >= n || text[i + 1] != U'[') {
      out.push_back(text[i]);
      ++i;
      continue;
    }
    std::size_t j = i + 2, k = j;
    while (k < n && ((text[k] >= U'0' && text[k] <= U'9') || text[k] == U';')) ++k;
    if (k < n && ((text[k] >= U'A' && text[k] <= U'Z') || (text[k] >= U'a' && text[k] <= U'z'))) {
      i = k + 1;
      continue;
    }
    out.push_back(text[i]);
    ++i;
  }
  return out;
}

// SINGLE_QUOTE_RE -> '\'': U+02BC, U+2018..U+201B. DOUBLE_QUOTE_RE -> '"': U+201C..U+201F
// (uncurl_quotes runs the double replacement first, but the sets are disjoint).
std::u32string uncurl_quotes(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (const char32_t cp : text) {
    if (cp == 0x02BC || (cp >= 0x2018 && cp <= 0x201B)) out.push_back(U'\'');
    else if (cp >= 0x201C && cp <= 0x201F) out.push_back(U'"');
    else out.push_back(cp);
  }
  return out;
}

const pc::CpValue* cp_value_lookup(const pc::CpValue* table, std::size_t n, char32_t cp) {
  std::size_t lo = 0, hi = n;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < static_cast<char32_t>(table[mid].cp)) hi = mid;
    else if (cp > static_cast<char32_t>(table[mid].cp)) lo = mid + 1;
    else return &table[mid];
  }
  return nullptr;
}

// text.translate(LIGATURES)
std::u32string fix_latin_ligatures(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (const char32_t cp : text) {
    if (const pc::CpValue* e = cp_value_lookup(pc::kLigatures, pc::kLigaturesN, cp))
      out.append(pc::kLigData + e->value_off, e->value_len);
    else out.push_back(cp);
  }
  return out;
}

// text.translate(WIDTH_MAP)
std::u32string fix_character_width(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (const char32_t cp : text) {
    if (const pc::CpValue* e = cp_value_lookup(pc::kWidthMap, pc::kWidthMapN, cp))
      out.append(pc::kWidthData + e->value_off, e->value_len);
    else out.push_back(cp);
  }
  return out;
}

// fix_line_breaks: \r\n, \r, U+2028, U+2029, U+0085 -> "\n" (the sequential replaces in one scan).
std::u32string fix_line_breaks(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char32_t cp = text[i];
    if (cp == U'\r') {
      if (i + 1 < text.size() && text[i + 1] == U'\n') ++i;
      out.push_back(U'\n');
    } else if (cp == 0x2028 || cp == 0x2029 || cp == 0x85) {
      out.push_back(U'\n');
    } else {
      out.push_back(cp);
    }
  }
  return out;
}

// fix_surrogates: paired surrogates join, lone ones become U+FFFD.
std::u32string fix_surrogates(const std::u32string& text) {
  bool has_surrogate = false;
  for (const char32_t cp : text)
    if (cp >= 0xD800 && cp <= 0xDFFF) { has_surrogate = true; break; }
  if (!has_surrogate) return text;
  std::u32string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char32_t cp = text[i];
    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < text.size() && text[i + 1] >= 0xDC00 && text[i + 1] <= 0xDFFF) {
      const std::uint32_t joined = 0x10000 + (cp - 0xD800) * 0x400 + (text[i + 1] - 0xDC00);
      out.push_back(static_cast<char32_t>(joined));
      ++i;
    } else if (cp >= 0xD800 && cp <= 0xDFFF) {
      out.push_back(U'\uFFFD');
    } else {
      out.push_back(cp);
    }
  }
  return out;
}

// remove_control_chars: text.translate(CONTROL_CHARS)
std::u32string remove_control_chars(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (const char32_t cp : text)
    if (!in_ranges(pc::kControlChars, pc::kControlCharsN, cp)) out.push_back(cp);
  return out;
}

// fix_c1_controls: every C1 control becomes its sloppy-windows-1252 render.
std::u32string fix_c1_controls(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  for (const char32_t cp : text) {
    if (cp >= 0x80 && cp <= 0x9F) out.push_back(pc::kC1Replacements[cp - 0x80]);
    else out.push_back(cp);
  }
  return out;
}

// --------------------------------------------------------------------------- the badness matcher

enum AltKind : std::uint8_t {
  kAltSet = 0, kAltLit = 1, kAltWs = 2, kAltWord = 3,
  kAltNotaz = 4, kAltAny = 5, kAltAnchor = 6, kAltWsopt = 7,
};

bool alt_node_matches(const pc::AltNode& node, const std::u32string& s, std::size_t i) {
  switch (static_cast<AltKind>(node.kind)) {
    case kAltSet: {
      if (i >= s.size()) return false;
      const pc::Span span = pc::kBadSetSpans[node.a];
      return in_ranges(pc::kBadSets + span.offset, span.count, s[i]);
    }
    case kAltLit: return i < s.size() && s[i] == static_cast<char32_t>(node.a);
    case kAltWs: return i < s.size() && in_ranges(pc::kReWs, pc::kReWsN, s[i]);
    case kAltWord: return i < s.size() && in_ranges(pc::kWordChars, pc::kWordCharsN, s[i]);
    case kAltNotaz: {
      if (i >= s.size()) return false;
      const char32_t c = s[i];
      return !((c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z'));
    }
    case kAltAny: return i < s.size();
    case kAltAnchor: return i == 0;
    case kAltWsopt: return true;
  }
  return false;
}

// Every BADNESS_RE alternative is a fixed-length node sequence (\s? consumes one optional
// whitespace character), so a left-to-right walk without backtracking decides each one.
bool alt_matches(const pc::Alt& alt, const std::u32string& s, std::size_t pos) {
  std::size_t i = pos;
  for (std::uint32_t n = 0; n < alt.count; ++n) {
    const pc::AltNode& node = alt.nodes[n];
    if (static_cast<AltKind>(node.kind) == kAltWsopt) {
      if (i < s.size() && in_ranges(pc::kReWs, pc::kReWsN, s[i])) ++i;
      continue;
    }
    if (!alt_node_matches(node, s, i)) return false;
    if (static_cast<AltKind>(node.kind) != kAltAnchor) ++i;
  }
  return true;
}

bool mojibake_suspected_u32(const std::u32string& s) {
  for (std::size_t pos = 0; pos <= s.size(); ++pos) {
    for (std::size_t a = 0; a < pc::kAlternativesN; ++a)
      if (alt_matches(pc::kAlternatives[a], s, pos)) return true;
  }
  return false;
}

// --------------------------------------------------------------------------- ftfy.fix_text

// One fix_and_explain pass over one segment, with the fix_encoding call replaced by the refusal.
Result<std::u32string> fix_segment(std::u32string text, bool unescape_html_enabled) {
  while (true) {
    const std::u32string orig = text;
    if (unescape_html_enabled) text = ftfy_unescape_html(text);
    // fix_encoding's own first-step guard: possible_encoding(text, "ascii") or not is_bad(text)
    // leaves it unchanged. Everything else it could touch, we refuse rather than approximate.
    if (!is_all_ascii(text) && mojibake_suspected_u32(text)) {
      return zethus::make_error(
          Errc::Unsupported,
          "the prompt contains mojibake that the reference pipeline would repair with ftfy."
          "fix_encoding, which the native route does not port; it is refused instead of being "
          "tokenized differently from the staged reference");
    }
    text = fix_c1_controls(text);
    text = fix_latin_ligatures(text);
    text = fix_character_width(text);
    text = uncurl_quotes(text);
    text = fix_line_breaks(text);
    text = fix_surrogates(text);
    text = remove_terminal_escapes(text);
    text = remove_control_chars(text);
    text = normalize_nfc(text);
    if (text == orig) return text;
  }
}

// str.strip(): remove leading/trailing str.isspace() characters.
std::u32string strip_ws(const std::u32string& text) {
  std::size_t begin = 0, end = text.size();
  while (begin < end && in_ranges(pc::kStripWs, pc::kStripWsN, text[begin])) ++begin;
  while (end > begin && in_ranges(pc::kStripWs, pc::kStripWsN, text[end - 1])) --end;
  return text.substr(begin, end - begin);
}

// regex.sub(r"\s+", " ", text): every maximal run becomes one space.
std::u32string collapse_ws(const std::u32string& text) {
  std::u32string out;
  out.reserve(text.size());
  bool in_run = false;
  for (const char32_t cp : text) {
    if (in_ranges(pc::kCollapseWs, pc::kCollapseWsN, cp)) {
      in_run = true;
      continue;
    }
    if (in_run) {
      out.push_back(U' ');
      in_run = false;
    }
    out.push_back(cp);
  }
  if (in_run) out.push_back(U' ');
  return out;
}

}  // namespace

bool mojibake_suspected(std::string_view utf8) { return mojibake_suspected_u32(decode_utf8(utf8)); }

Result<std::string> clean_wan_prompt(std::string_view utf8) {
  // fix_text: independent segments ending after each "\n", or every max_decode_length codepoints.
  constexpr std::size_t kMaxDecodeLength = 1000000;  // TextFixerConfig.max_decode_length
  const std::u32string text = decode_utf8(utf8);
  bool unescape_html_enabled = true;  // TextFixerConfig.unescape_html == "auto"
  std::u32string fixed;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t textbreak = text.find(U'\n', pos);
    textbreak = textbreak == std::u32string::npos ? text.size() : textbreak + 1;
    if (textbreak - pos > kMaxDecodeLength) textbreak = pos + kMaxDecodeLength;
    // The "auto" rule lives in fix_text itself and is global: one segment containing '<' disables
    // the ftfy-side entity decode for every following segment.
    if (unescape_html_enabled) {
      if (text.find(U'<', pos) != std::u32string::npos && text.find(U'<', pos) < textbreak)
        unescape_html_enabled = false;
    }
    Result<std::u32string> segment = fix_segment(text.substr(pos, textbreak - pos), unescape_html_enabled);
    if (!segment) return Result<std::string>(std::move(segment).take_error());
    fixed += *segment;
    pos = textbreak;
  }

  // The staging tail: html.unescape twice, strip, collapse, strip.
  std::u32string unescaped = stdlib_unescape(stdlib_unescape(fixed));
  unescaped = strip_ws(unescaped);
  unescaped = collapse_ws(unescaped);
  unescaped = strip_ws(unescaped);
  return encode_utf8(unescaped);
}

}  // namespace zethus::tokenizers
