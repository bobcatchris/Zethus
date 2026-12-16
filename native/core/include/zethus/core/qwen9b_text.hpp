// Qwen 9B unified text encoder and prompt enhancer for native pipelines.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::qwen9b {

struct Qwen9bConfig {
  std::uint32_t vocab_size{248320};
  std::uint32_t hidden_size{4096};
  std::uint32_t intermediate_size{12288};
  std::uint32_t num_layers{32};
  std::uint32_t num_heads{16};
  std::uint32_t num_key_value_heads{4};
  float eps{1e-6F};
};

struct TextEmbedding {
  std::vector<float> values;       // [tokens, hidden_size] in row-major order
  std::uint32_t tokens{0};
  std::uint32_t hidden_size{4096};
};

struct EnhanceOutcome {
  std::string text;
  double duration_seconds{0.0};
  std::uint32_t tokens_generated{0};
};

namespace detail {
// Nucleus (top-p) pick over temperature-scaled logits. Orders only the nucleus prefix instead of the
// whole vocab; advances rng exactly as a full-sort reference sampler so the chosen token is identical.
// scratch is a reusable ranking buffer carried across decode steps to avoid a fresh multi-MB alloc.
std::size_t nucleus_pick(std::span<const float> logits, float temp, float top_p,
                         std::mt19937_64& rng,
                         std::vector<std::pair<float, std::size_t>>& scratch);
}  // namespace detail

using ProgressCallback = std::function<void(std::uint32_t step, std::uint32_t total, std::string_view stage)>;
using CancelFn = std::function<bool()>;

class Qwen9bEngine {
 public:
  static Result<std::shared_ptr<Qwen9bEngine>> load(const std::filesystem::path& checkpoint_dir,
                                                    host::Context* context = nullptr,
                                                    const CancelFn& cancel = {});

  Qwen9bEngine(Qwen9bConfig config, std::filesystem::path checkpoint_dir, host::Context* context);
  ~Qwen9bEngine();

  Qwen9bEngine(const Qwen9bEngine&) = delete;
  Qwen9bEngine& operator=(const Qwen9bEngine&) = delete;

  // Encodes prompt text into normalized 4096-dim token embeddings
  Result<TextEmbedding> encode_text(std::string_view prompt,
                                    std::uint32_t max_tokens = 512,
                                    const CancelFn& cancel = {});

  // Encodes pre-tokenized token IDs into 4096-dim token embeddings
  Result<TextEmbedding> encode_ids(std::span<const std::int64_t> ids,
                                   std::span<const std::uint8_t> attention_mask = {},
                                   const CancelFn& cancel = {});

  // Autoregressively rewrites prompt using the Qwen 9B instruction templates
  Result<EnhanceOutcome> enhance_prompt(std::string_view prompt,
                                        std::string_view mode,
                                        std::string_view family,
                                        std::string_view generation_kind,
                                        std::int64_t seed = 42,
                                        const ProgressCallback& on_progress = {},
                                        const CancelFn& cancel = {});

  // The same rewrite with the attached picture actually read: the image bytes are decoded,
  // smart-resized, run through the native Qwen3.5 vision tower, and the merger rows are
  // spliced into the prefill at the <|image_pad|> positions (the reference VL flow). Refuses
  // by name when the vision checkpoint is absent - never silently text-only.
  Result<EnhanceOutcome> enhance_prompt_with_image(std::string_view prompt,
                                                   std::string_view mode,
                                                   std::string_view family,
                                                   std::string_view generation_kind,
                                                   std::span<const std::uint8_t> image_bytes,
                                                   std::int64_t seed = 42,
                                                   const ProgressCallback& on_progress = {},
                                                   const CancelFn& cancel = {});

  const Qwen9bConfig& config() const noexcept { return config_; }

  // The decoder's host state is exposed so the forward helpers in qwen9b_text.cpp can drive it.
  struct Impl;

 private:
  // Shared rewrite body; image_feats (nullable) splice vision rows into the prefill.
  Result<EnhanceOutcome> enhance_impl(std::string_view prompt, std::string_view mode, std::string_view family,
                                      std::string_view generation_kind, const std::vector<float>* image_feats,
                                      std::uint32_t image_tokens, std::int64_t seed,
                                      const ProgressCallback& on_progress, const CancelFn& cancel);

  Qwen9bConfig config_;
  std::filesystem::path checkpoint_dir_;
  host::Context* context_{nullptr};
  std::unique_ptr<Impl> impl_;
};

// Formats prompt enhancement instructions for specific model family and kind
std::string format_instructions(std::string_view family, std::string_view kind, bool is_i2v = false, bool has_image = false);
// The answer token budget for a family's rewrite (its instruction's word target plus headroom).
std::uint32_t answer_token_budget(std::string_view family);
// The model's answer with any <think> block removed: the answer follows the first </think>; a
// <think> block left in the answer is dropped; an unclosed think block means the budget ran out
// mid-reasoning and returns empty (the caller falls back to the user's prompt).
std::string strip_thinking(std::string_view text);
// Repairs the H3 video answer's field layout and dialogue grammar without changing the scene:
// the 9B model sometimes writes `<d>English</d> Made it.</d>` (or leaves the block unclosed) and
// runs the three field headers together on one line; every field ends up on its own line with
// `<d>[Language] speech</d>` blocks (reference prompt_enhancer_adapter.py's repair, the part
// that never invents content).
std::string normalize_h3_prompt(std::string_view text);

}  // namespace zethus::core::qwen9b
