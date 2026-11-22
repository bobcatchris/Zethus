#include "zethus/tokenizers/bpe.hpp"

#include <cstdio>
#include <limits>
#include <utility>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {

std::string BpeModel::token_for(std::int64_t id) const {
  for (const auto& [token, value] : vocab_) {
    if (value == id) return token;
  }
  return {};
}

namespace {

std::string merge_key(std::string_view a, std::string_view b) {
  std::string k;
  k.reserve(a.size() + b.size() + 1);
  k.append(a);
  k.push_back('\0');
  k.append(b);
  return k;
}

std::string byte_token(unsigned char b) {
  char buf[8];
  std::snprintf(buf, sizeof buf, "<0x%02X>", static_cast<unsigned int>(b));
  return buf;
}

}  // namespace

std::vector<std::int64_t> BpeModel::encode_word(std::u32string_view word) const {
  std::vector<std::string> syms;
  syms.reserve(word.size());
  for (const char32_t c : word) {
    std::string s;
    unicode::encode_utf8_cp(c, s);
    if (config_.byte_fallback && vocab_.find(s) == vocab_.end()) {
      // A character absent from the vocab becomes its UTF-8 bytes as <0xNN> tokens. No merge rule
      // touches these, so they pass through the merge loop unchanged (verified against HF).
      for (const unsigned char b : s) syms.push_back(byte_token(b));
    } else {
      syms.push_back(std::move(s));
    }
  }

  while (syms.size() >= 2) {
    std::int64_t best_rank = std::numeric_limits<std::int64_t>::max();
    std::size_t best_pos = syms.size();  // sentinel: no ranked pair
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      const auto it = merges_.find(merge_key(syms[i], syms[i + 1]));
      if (it != merges_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = i;
      }
    }
    if (best_pos == syms.size()) break;
    syms[best_pos] += syms[best_pos + 1];
    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
  }

  std::int64_t unk_id = -1;
  if (!config_.unk_token.empty()) {
    const auto it = vocab_.find(config_.unk_token);
    if (it != vocab_.end()) unk_id = it->second;
  }

  std::vector<std::int64_t> ids;
  ids.reserve(syms.size());
  bool prev_unk = false;
  for (const auto& s : syms) {
    const auto it = vocab_.find(s);
    if (it != vocab_.end()) {
      ids.push_back(it->second);
      prev_unk = false;
    } else if (unk_id >= 0) {
      if (!(config_.fuse_unk && prev_unk)) ids.push_back(unk_id);
      prev_unk = true;
    }
  }
  return ids;
}

}  // namespace zethus::tokenizers