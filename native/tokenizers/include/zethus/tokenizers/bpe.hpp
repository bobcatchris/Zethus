// The BPE model (Z-839 Step 1b). Reproduces HF tokenizers' Rust BPE: repeatedly merge the adjacent
// symbol pair with the lowest merge rank, breaking ties leftmost, one merge at a time, until no pair
// has a rank. The symbols live in the byte-level unicode space; vocab and merge keys are their UTF-8.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace zethus::tokenizers {

class BpeModel {
 public:
  BpeModel() = default;
  BpeModel(std::unordered_map<std::string, std::int64_t> vocab,
           std::unordered_map<std::string, std::int64_t> merge_ranks)
      : vocab_(std::move(vocab)), merges_(std::move(merge_ranks)) {}

  // word is one pre-tokenized piece already mapped into the byte-level space.
  std::vector<std::int64_t> encode_word(std::u32string_view word) const;

  std::size_t vocab_size() const noexcept { return vocab_.size(); }

 private:
  std::unordered_map<std::string, std::int64_t> vocab_;
  std::unordered_map<std::string, std::int64_t> merges_;  // key: a + '\0' + b
};

}  // namespace zethus::tokenizers