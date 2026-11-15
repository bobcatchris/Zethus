#include "zethus/tokenizers/bpe.hpp"

#include <limits>
#include <utility>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

std::string merge_key(std::string_view a, std::string_view b) {
  std::string k;
  k.reserve(a.size() + b.size() + 1);
  k.append(a);
  k.push_back('\0');
  k.append(b);
  return k;
}

}  // namespace

std::vector<std::int64_t> BpeModel::encode_word(std::u32string_view word) const {
  std::vector<std::string> syms;
  syms.reserve(word.size());
  for (const char32_t c : word) {
    std::string s;
    unicode::encode_utf8_cp(c, s);
    syms.push_back(std::move(s));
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

  std::vector<std::int64_t> ids;
  ids.reserve(syms.size());
  for (const auto& s : syms) {
    const auto it = vocab_.find(s);
    if (it != vocab_.end()) ids.push_back(it->second);
  }
  return ids;
}

}  // namespace zethus::tokenizers