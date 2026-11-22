// The BPE model (Z-839 Step 1b). Reproduces HF tokenizers' Rust BPE: repeatedly merge the adjacent
// symbol pair with the lowest merge rank, breaking ties leftmost, one merge at a time, until no pair
// has a rank. Qwen symbols live in the byte-level unicode space; Gemma (SentencePiece) symbols are raw
// unicode with the U+2581 metaspace. Vocab and merge keys are the symbols' UTF-8.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace zethus::tokenizers {

// SentencePiece BPE options (Gemma). Qwen leaves all three at their defaults: every byte-level symbol
// is in the vocab, so nothing falls back or fuses. byte_fallback expands a character absent from the
// vocab into its UTF-8 bytes as <0xNN> tokens before merging; fuse_unk collapses a run of symbols still
// absent after merging into one unk_token.
struct BpeConfig {
  bool byte_fallback{false};
  bool fuse_unk{false};
  std::string unk_token;
};

class BpeModel {
 public:
  BpeModel() = default;
  BpeModel(std::unordered_map<std::string, std::int64_t> vocab,
           std::unordered_map<std::string, std::int64_t> merge_ranks, BpeConfig config = {})
      : vocab_(std::move(vocab)), merges_(std::move(merge_ranks)), config_(std::move(config)) {}

  // word is one pre-tokenized piece: byte-level mapped for Qwen, raw unicode for Gemma.
  std::vector<std::int64_t> encode_word(std::u32string_view word) const;

  std::size_t vocab_size() const noexcept { return vocab_.size(); }

  // The vocab symbol (byte-level UTF-8 for Qwen) for a token id, or empty when unknown.
  std::string token_for(std::int64_t id) const;

 private:
  std::unordered_map<std::string, std::int64_t> vocab_;
  std::unordered_map<std::string, std::int64_t> merges_;  // key: a + '\0' + b
  BpeConfig config_;
};

}  // namespace zethus::tokenizers