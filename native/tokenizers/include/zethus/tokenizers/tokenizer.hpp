// The native tokenizer (Z-839 Step 1b). Loads an HF tokenizer.json and reproduces the encode pipeline
// (normalize -> extract added tokens -> pre-tokenize -> model -> post-process) bit-for-bit. Step 1b.1
// covers the Qwen3-VL / Qwen3.5 family: NFC normalizer, Qwen Split + ByteLevel pre-tokenizer, BPE model,
// ByteLevel post-processor, literal added tokens. Unsupported configurations refuse with Errc::Unsupported
// rather than emit wrong IDs. Gemma (Replace/TemplateProcessing) and UMT5 (Unigram/Metaspace/NFKC) land
// in later 1b sub-increments.
#pragma once

#include <cstdint>
#include <filesystem>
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

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace zethus::tokenizers