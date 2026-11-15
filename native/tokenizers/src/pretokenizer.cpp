#include "zethus/tokenizers/pretokenizer.hpp"

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

bool is_crlf(char32_t c) { return c == U'\r' || c == U'\n'; }

struct Contraction {
  const char* suffix;
  std::size_t len;
};

// The regex alternation order: 's 't 're 've 'm 'll 'd. The apostrophe anchors each, so order only
// matters for shared prefixes; keeping HF's order is exact.
const Contraction kContractions[] = {
    {"s", 1}, {"t", 1}, {"re", 2}, {"ve", 2}, {"m", 1}, {"ll", 2}, {"d", 1},
};

char32_t lower_ascii(char32_t c) {
  if (c >= U'A' && c <= U'Z') return c + (U'a' - U'A');
  return c;
}

}  // namespace

std::vector<std::u32string> split_qwen(std::u32string_view text, bool marks_in_word) {
  const auto word_char = [marks_in_word](char32_t c) {
    return unicode::is_letter(c) || (marks_in_word && unicode::is_mark(c));
  };
  const auto punct_char = [marks_in_word](char32_t c) {
    return !unicode::is_whitespace(c) && !unicode::is_letter(c) && !unicode::is_number(c) &&
           !(marks_in_word && unicode::is_mark(c));
  };

  std::vector<std::u32string> out;
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    const std::size_t start = i;

    // alt1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (text[i] == U'\'') {
      bool matched = false;
      for (const auto& c : kContractions) {
        if (i + 1 + c.len > n) continue;
        bool ok = true;
        for (std::size_t k = 0; k < c.len; ++k) {
          if (lower_ascii(text[i + 1 + k]) != static_cast<char32_t>(c.suffix[k])) {
            ok = false;
            break;
          }
        }
        if (ok) {
          i += 1 + c.len;
          out.emplace_back(text.substr(start, i - start));
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }

    // alt2: [^\r\n\p{L}\p{N}]?(\p{L}|[\p{L}\p{M}])+
    if (word_char(text[i])) {
      std::size_t k = i;
      while (k < n && word_char(text[k])) ++k;
      i = k;
      out.emplace_back(text.substr(start, i - start));
      continue;
    }
    if (!is_crlf(text[i]) && !unicode::is_number(text[i]) && i + 1 < n && word_char(text[i + 1])) {
      std::size_t k = i + 1;
      while (k < n && word_char(text[k])) ++k;
      i = k;
      out.emplace_back(text.substr(start, i - start));
      continue;
    }

    // alt3: \p{N} (single)
    if (unicode::is_number(text[i])) {
      i += 1;
      out.emplace_back(text.substr(start, i - start));
      continue;
    }

    // alt4:  ?[^\s\p{L}(\p{M})?\p{N}]+[\r\n]*
    {
      std::size_t j = i;
      if (text[j] == U' ') ++j;
      std::size_t k = j;
      while (k < n && punct_char(text[k])) ++k;
      if (k > j) {
        while (k < n && is_crlf(text[k])) ++k;
        i = k;
        out.emplace_back(text.substr(start, i - start));
        continue;
      }
    }

    // alt5/6/7: whitespace runs
    if (unicode::is_whitespace(text[i])) {
      std::size_t k = i;
      while (k < n && unicode::is_whitespace(text[k])) ++k;
      // alt5: \s*[\r\n]+ -> the run through its last CR/LF.
      std::size_t last_crlf = k;
      for (std::size_t p = i; p < k; ++p) {
        if (is_crlf(text[p])) last_crlf = p;
      }
      if (last_crlf < k) {
        i = last_crlf + 1;
        out.emplace_back(text.substr(start, i - start));
        continue;
      }
      // alt6: \s+(?!\S) -> whole run at end, else run minus its last char (needs length >= 2).
      if (k == n) {
        i = k;
        out.emplace_back(text.substr(start, i - start));
        continue;
      }
      if (k - i >= 2) {
        i = k - 1;
        out.emplace_back(text.substr(start, i - start));
        continue;
      }
      // alt7: \s+ -> the whole run (a single whitespace char before a non-letter).
      i = k;
      out.emplace_back(text.substr(start, i - start));
      continue;
    }

    // Unreachable for well-formed text (every char falls in some alternative); advance one to be safe.
    i += 1;
    out.emplace_back(text.substr(start, i - start));
  }
  return out;
}

std::vector<std::u32string> split_merged_with_previous(std::u32string_view text, std::u32string_view pattern) {
  std::vector<std::u32string> out;
  if (text.empty()) return out;
  if (pattern.empty()) {
    out.emplace_back(text);
    return out;
  }
  std::u32string cur;
  std::size_t start = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    if (i + pattern.size() <= text.size() && text.compare(i, pattern.size(), pattern) == 0) {
      cur.append(text.substr(start, i - start));
      cur.append(pattern);
      out.push_back(std::move(cur));
      cur.clear();
      i += pattern.size();
      start = i;
    } else {
      ++i;
    }
  }
  cur.append(text.substr(start));
  if (!cur.empty() || out.empty()) out.push_back(std::move(cur));
  return out;
}

std::vector<std::u32string> split_merged_with_next(std::u32string_view text, std::u32string_view pattern) {
  std::vector<std::u32string> out;
  if (text.empty()) return out;
  if (pattern.empty()) {
    out.emplace_back(text);
    return out;
  }
  std::size_t start = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    if (i + pattern.size() <= text.size() && text.compare(i, pattern.size(), pattern) == 0) {
      if (i > start) out.emplace_back(text.substr(start, i - start));
      start = i;
      i += pattern.size();
    } else {
      ++i;
    }
  }
  if (start < text.size()) out.emplace_back(text.substr(start));
  return out;
}

std::vector<std::u32string> split_metaspace(std::u32string_view text, std::u32string_view replacement,
                                            bool add_prefix_space) {
  if (text.empty()) return {};
  std::u32string s;
  s.reserve(text.size());
  for (const char32_t c : text) {
    if (c == U' ') {
      s.append(replacement);
    } else {
      s.push_back(c);
    }
  }
  if (add_prefix_space && !replacement.empty() && s.compare(0, replacement.size(), replacement) != 0) {
    s.insert(0, replacement);
  }
  return split_merged_with_next(s, replacement);
}

}  // namespace zethus::tokenizers