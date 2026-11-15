#include "zethus/tokenizers/unigram.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

// Codepoint count of a UTF-8 string: every byte that is not a continuation byte (10xxxxxx) starts one.
std::size_t codepoint_len(std::string_view utf8) {
  std::size_t n = 0;
  for (const unsigned char b : utf8) {
    if ((b & 0xC0) != 0x80) ++n;
  }
  return n;
}

}  // namespace

UnigramModel::UnigramModel(std::unordered_map<std::string, Entry> vocab, std::int64_t unk_id, double unk_score)
    : vocab_(std::move(vocab)), unk_id_(unk_id), unk_score_(unk_score) {
  for (const auto& kv : vocab_) {
    max_len_ = std::max(max_len_, codepoint_len(kv.first));
    const auto cps = unicode::decode_utf8(kv.first);
    if (!cps.empty()) first_chars_.insert(cps.front());
  }
}

std::vector<std::int64_t> UnigramModel::encode_word(std::u32string_view word) const {
  const std::size_t n = word.size();
  if (n == 0) return {};

  // Encode the piece once and index codepoint -> byte offset, so each candidate token is a cheap
  // substring of the UTF-8 rather than a re-encode.
  std::string utf8;
  std::vector<std::size_t> off(n + 1);
  for (std::size_t i = 0; i < n; ++i) {
    off[i] = utf8.size();
    unicode::encode_utf8_cp(word[i], utf8);
  }
  off[n] = utf8.size();

  const double neg_inf = -std::numeric_limits<double>::infinity();
  std::vector<double> best(n + 1, neg_inf);
  std::vector<std::size_t> start(n + 1, 0);
  std::vector<std::int64_t> tok(n + 1, -1);
  best[0] = 0.0;

  for (std::size_t i = 0; i < n; ++i) {
    if (best[i] == neg_inf) continue;
    bool matched = false;
    const std::size_t max_l = std::min(max_len_, n - i);
    // Shorter candidates first, strict > on update: ties keep the earlier (shorter) token, matching the
    // HF trie walk which extends one codepoint at a time.
    for (std::size_t l = 1; l <= max_l; ++l) {
      const std::string key = utf8.substr(off[i], off[i + l] - off[i]);
      const auto it = vocab_.find(key);
      if (it == vocab_.end()) continue;
      matched = true;
      const double cand = best[i] + it->second.score;
      if (cand > best[i + l]) {
        best[i + l] = cand;
        start[i + l] = i;
        tok[i + l] = it->second.id;
      }
    }
    if (!matched && unk_id_ >= 0) {
      // No token begins with word[i]: consume the whole run of consecutive unknown characters as one
      // unk (HF fuses them). The run ends at the next character some token begins with, or the piece end.
      std::size_t j = i + 1;
      while (j < n && first_chars_.find(word[j]) == first_chars_.end()) ++j;
      const double cand = best[i] + unk_score_;
      if (cand > best[j]) {
        best[j] = cand;
        start[j] = i;
        tok[j] = unk_id_;
      }
    }
  }

  std::vector<std::int64_t> rev;
  for (std::size_t pos = n; pos > 0; pos = start[pos]) rev.push_back(tok[pos]);
  return std::vector<std::int64_t>(rev.rbegin(), rev.rend());
}

}  // namespace zethus::tokenizers