// Gemma 3 & Gemma 4 text encoder for LTX 2.3 / 2.5 and Sulphur families.
// Runs the 48-layer Gemma backbone on the Zethus ABI, returning multi-layer hidden states
// [tokens, 3840, 49] in-memory to feed Ltx25TextProjection directly.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/tokenizers/tokenizer.hpp"

namespace zethus::ltx25 {

enum class GemmaVariant : std::uint8_t {
  Gemma3,  // quanto_bf16_int8 (Gemma 3 12B, used in ltx23_distilled, ltx23_uncensored, sulphur)
  Gemma4,  // int8_convrot (Gemma 4 12B, used in ltx25_distilled, ltx25_uncensored)
};

struct GemmaConfig {
  GemmaVariant variant{GemmaVariant::Gemma4};
  std::uint32_t vocab{262144};
  std::uint32_t dim{3840};
  std::uint32_t intermediate_dim{15360};
  std::uint32_t num_layers{48};
  std::uint32_t num_heads{16};     // query heads (dim 4096 = 16 * 256)
  std::uint32_t num_kv_heads{8};   // key/value heads (dim 2048 = 8 * 256)
  std::uint32_t head_dim{256};
  float eps{1e-6f};
  float embed_scale{61.9677335f};  // std::sqrt(3840.0f)
  float query_scale{0.0625f};      // 1.0f / std::sqrt(256.0f)
  double rope_theta{1000000.0};
  std::uint32_t fixed_tokens{1024};
  DType activation{DType::BF16};
};

class GemmaEncoder {
 public:
  static Result<GemmaEncoder> create(host::Context& context,
                                     const SafetensorsFile& file,
                                     GemmaConfig config = {},
                                     const std::function<bool()>& cancel = {});
  GemmaEncoder(GemmaEncoder&&) noexcept;
  GemmaEncoder& operator=(GemmaEncoder&&) noexcept;
  GemmaEncoder(const GemmaEncoder&) = delete;
  GemmaEncoder& operator=(const GemmaEncoder&) = delete;
  ~GemmaEncoder();

  const GemmaConfig& config() const noexcept;

  // Encodes token IDs into StagedText [tokens, 3840, 49]
  Result<StagedText> encode(std::span<const std::int64_t> token_ids,
                            std::span<const std::uint8_t> attention_mask,
                            const std::function<bool()>& cancel = {});

  // Encodes a prompt text string using the native SentencePiece tokenizer
  Result<StagedText> encode_prompt(const std::string& prompt,
                                   const tokenizers::Tokenizer& tokenizer,
                                   const std::function<bool()>& cancel = {});

 private:
  struct Impl;
  explicit GemmaEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
