// The Unigram language model (Z-839 Step 1b.3, UMT5 SentencePiece). Unlike BPE, Unigram starts from the
// whole piece and picks the segmentation that maximizes the sum of token log-probabilities (Viterbi over
// a trie of the vocab). A character no vocab token begins with is unknown; a maximal run of consecutive
// unknown characters becomes ONE unk_id token (HF fuses them). UMT5 sets byte_fallback false. Vocab keys
// are the tokens' UTF-8 and ids are their indices in the tokenizer.json vocab list. Scores are log-probs.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace zethus::tokenizers {

class UnigramModel {
 public:
  struct Entry {
    std::int64_t id;
    double score;
  };

  UnigramModel() = default;
  // unk_score is the penalty for an unknown character (HF uses min_score - 10). max token length in
  // codepoints is derived from the vocab so the per-position search stays bounded.
  UnigramModel(std::unordered_map<std::string, Entry> vocab, std::int64_t unk_id, double unk_score);

  // word is one Metaspace pre-tokenized piece (raw unicode, leading U+2581 included).
  std::vector<std::int64_t> encode_word(std::u32string_view word) const;

  std::size_t vocab_size() const noexcept { return vocab_.size(); }

 private:
  std::unordered_map<std::string, Entry> vocab_;
  std::unordered_set<char32_t> first_chars_;  // first codepoint of every token: a char absent here is unknown
  std::int64_t unk_id_{-1};
  double unk_score_{0.0};
  std::size_t max_len_{0};
};

}  // namespace zethus::tokenizers