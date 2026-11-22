// The native tokenizer (Z-839 Step 1b). Loads an HF tokenizer.json and reproduces the encode pipeline
// (normalize -> extract added tokens -> pre-tokenize -> model -> post-process) bit-for-bit. Covers the
// Qwen3-VL / Qwen3.5 family (NFC, Qwen Split + ByteLevel, plain BPE), Gemma 3/4 SentencePiece (Replace
// " "->U+2581, Split MergedWithPrevious, BPE with byte_fallback/fuse_unk, TemplateProcessing BOS), and
// UMT5 (Replace-regex " {2,}"->" ", Metaspace, Unigram Viterbi, TemplateProcessing EOS). Unsupported
// configurations refuse with Errc::Unsupported rather than emit wrong IDs.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <memory>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::tokenizers {

struct Encoding {
  std::vector<std::int64_t> ids;
};

class Tokenizer {
 public:
  Tokenizer();
  ~Tokenizer();
  Tokenizer(const Tokenizer&);
  Tokenizer& operator=(const Tokenizer&);
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;

  static Result<Tokenizer> from_file(const std::filesystem::path& tokenizer_json);

  Result<Encoding> encode(std::string_view text, bool add_special_tokens = true) const;

  // Decodes token ids back to text (the ByteLevel vocabulary is mapped back to bytes).
  Result<std::string> decode(std::span<const std::int64_t> ids) const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace zethus::tokenizers