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

// A rewrite's two allowances, kept apart so the reasoning block can never use up the rewrite.
struct RewriteBudget {
  std::uint32_t thinking{0};  // the reasoning block's allowance, its closing token included; 0 asks for none (the closed-think turn)
  std::uint32_t answer{0};     // the answer's own allowance
};

// How the reasoning block ended: there was none; the model closed it itself; its allowance ran out and the closing token was fed
// through the state once, so the answer starts from a closed block; or the turn ended inside it (an end token sampled while
// thinking), and there is no answer.
enum class ThinkingEnd { None, Natural, Capped, EarlyStop };
const char* thinking_end_name(ThinkingEnd end) noexcept;

// The rewrite's delimiter token ids, as the checkpoint's tokenizer spells them. qwen9b_text_test pins them against the installed
// tokenizer, and a rewrite that thinks checks before it starts: it feeds the closing token through the state by id.
struct RewriteTokens {
  std::int64_t think_close{248069};  // </think>
  std::int64_t im_end{248046};       // <|im_end|>
  std::int64_t end_of_text{248044};  // <|endoftext|>
};

// The most reasoning a request may ask for. A larger allowance is refused by name, here and at the gateway, which reads the same
// number from the core's capability `prompt.enhancer.thinking`.
inline constexpr std::uint32_t kMaxThinkingTokens = 512;
// Brief thinking: the allowance the Krea 2 routes are meant to run by default (rewrite_budget_for says when they do).
inline constexpr std::uint32_t kBriefThinkingTokens = 64;

// The 3D rope position of one prefill row under Qwen3.5's interleaved mrope (mrope_section [11, 11, 10], the reference's
// get_rope_index / get_vision_position_ids). A text token carries its linear position on all three axes; an image token
// carries the image's first position as its temporal coordinate and its row / column in the merged grid as height and
// width. After an image the text position advances by the larger grid side, not by the token count.
struct RopePos {
  std::uint32_t t{0}, h{0}, w{0};
};

// Which axis a partial-rotary frequency pair i (0 <= i < 32) reads: 0 temporal, 1 height, 2 width (mrope_section [11, 11, 10]:
// H on i % 3 == 1, W on i % 3 == 2, T otherwise).
std::uint32_t mrope_axis(std::uint32_t i) noexcept;

// The rope positions of a prefill of `total` rows that carries one image span: `image_tokens` image rows starting at
// `image_start` over a merged grid of `merge_h` x `merge_w` (image_tokens == merge_h * merge_w). `next_decode_pos`, when
// given, receives the position the first decode token takes: one past the plan's largest position. An empty plan is
// returned when the span does not fit the rows or the grid does not match the token count.
std::vector<RopePos> vision_rope_plan(std::size_t total, std::size_t image_start, std::uint32_t image_tokens,
                                      std::uint32_t merge_h, std::uint32_t merge_w, std::uint32_t* next_decode_pos);

struct EnhanceOutcome {
  std::string text;
  double duration_seconds{0.0};
  std::uint32_t tokens_generated{0};  // the answer's tokens
  // What the reasoning block took (its closing token included) and how it ended. Its text is kept nowhere: not in the outcome,
  // not in an event, not in a log.
  std::uint32_t thinking_tokens{0};
  ThinkingEnd thinking_end{ThinkingEnd::None};
  // False when the model gave no rewrite: its answer was empty, or the prompt as it came. `text` is the prompt then, as it always
  // was, and a caller that reports a rewrite as applied reads this and not the text.
  bool rewritten{false};
  // The decode ran on the device stage; false: the host's scalar forward.
  bool on_device{false};
};

namespace detail {
// Nucleus (top-p) pick over temperature-scaled logits. Orders only the nucleus prefix instead of the
// whole vocab; advances rng exactly as a full-sort reference sampler so the chosen token is identical.
// scratch is a reusable ranking buffer carried across decode steps to avoid a fresh multi-MB alloc.
std::size_t nucleus_pick(std::span<const float> logits, float temp, float top_p,
                         std::mt19937_64& rng,
                         std::vector<std::pair<float, std::size_t>>& scratch);

// What the decode loop does next: sample a token from the logits it has; feed the verified closing token through the state (the
// allowance's last slot, with no token sampled); or stop.
enum class RewriteStep { Sample, Close, Stop };

// One rewrite's token state, Thinking -> Answer, the same for the device and the scalar decode. It never sees a logit: the loop
// asks next(), samples when told to, and hands the token to take(). The closing token's slot is reserved in the thinking allowance,
// so a model that never closes itself thinks one token less than its allowance and is closed by the loop.
class RewriteState {
 public:
  RewriteState(const RewriteBudget& budget, const RewriteTokens& tokens) noexcept;
  RewriteStep next() const noexcept;
  // What happens to a sampled token: `keep` says it is part of the answer (the only tokens kept anywhere); `stop` says the turn
  // ended with it (an end token) and nothing is fed after it.
  struct Taken {
    bool keep;
    bool stop;
  };
  Taken take(std::int64_t token) noexcept;
  // The loop fed the closing token through the state, as next() asked: the reasoning block is over.
  void closed_by_cap() noexcept;

  std::uint32_t thought() const noexcept;   // thinking tokens so far, the closing one included
  std::uint32_t answered() const noexcept;  // answer tokens kept so far
  ThinkingEnd thinking_end() const noexcept;

 private:
  RewriteBudget budget_;
  RewriteTokens tokens_;
  bool thinking_{false};
  bool done_{false};
  std::uint32_t thought_{0};
  std::uint32_t answered_{0};
  ThinkingEnd end_{ThinkingEnd::None};
};
}  // namespace detail

using ProgressCallback = std::function<void(std::uint32_t step, std::uint32_t total, std::string_view stage)>;
using CancelFn = std::function<bool()>;

// The job one rewrite runs: what the request asked for, with the thinking allowance it named (absent: the family's own).
struct RewriteJob {
  std::string prompt;
  std::string mode;
  std::string family;
  std::string generation_kind;
  std::vector<std::uint8_t> image_bytes;  // the attached picture; empty for a text-only rewrite
  std::int64_t seed{42};
  std::optional<std::uint32_t> thinking;
  ProgressCallback on_progress;
  CancelFn cancel;
};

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

  // Autoregressively rewrites prompt using the Qwen 9B instruction templates. `thinking` is the reasoning allowance the
  // request named (0: none; absent: the family's own, rewrite_budget_for). The reasoning block is closed by the loop when its
  // allowance runs out, and the answer has an allowance of its own.
  Result<EnhanceOutcome> enhance_prompt(std::string_view prompt,
                                        std::string_view mode,
                                        std::string_view family,
                                        std::string_view generation_kind,
                                        std::int64_t seed = 42,
                                        const ProgressCallback& on_progress = {},
                                        const CancelFn& cancel = {},
                                        std::optional<std::uint32_t> thinking = std::nullopt);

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
                                                   const CancelFn& cancel = {},
                                                   std::optional<std::uint32_t> thinking = std::nullopt);

  // One rewrite as a job: the text route or the picture's, by whether a picture is attached.
  Result<EnhanceOutcome> rewrite(const RewriteJob& job);

  const Qwen9bConfig& config() const noexcept { return config_; }

  // The decoder's host state is exposed so the forward helpers in qwen9b_text.cpp can drive it.
  struct Impl;

 private:
  // Shared rewrite body; image_feats (nullable) splice vision rows into the prefill. `image_merge_h` / `image_merge_w`
  // are the image's merged grid (its vision rows laid over merge_h rows x merge_w columns), for the mrope plan.
  Result<EnhanceOutcome> enhance_impl(std::string_view prompt, std::string_view mode, std::string_view family,
                                      std::string_view generation_kind, const std::vector<float>* image_feats,
                                      std::uint32_t image_tokens, std::uint32_t image_merge_h,
                                      std::uint32_t image_merge_w, std::int64_t seed,
                                      const ProgressCallback& on_progress, const CancelFn& cancel,
                                      std::optional<std::uint32_t> thinking);

  Qwen9bConfig config_;
  std::filesystem::path checkpoint_dir_;
  host::Context* context_{nullptr};
  std::unique_ptr<Impl> impl_;
};

// Formats prompt enhancement instructions for specific model family and kind
std::string format_instructions(std::string_view family, std::string_view kind, bool is_i2v = false, bool has_image = false);
// The answer token budget for a family's rewrite (its instruction's word target plus headroom).
std::uint32_t answer_token_budget(std::string_view family);
// A family's allowances when a request names none: the three H3 still families think for 128 tokens, a hard cap, and answer in
// 384; every other family runs as it did before, without thinking and within answer_token_budget. The Krea 2 routes' target is
// Brief thinking (kBriefThinkingTokens), and it becomes their default only once a device run has shown parity, cancellation and
// the context budget hold (handoff Section 5): no default is promoted on a mock-only result.
RewriteBudget rewrite_budget_for(std::string_view family);
// The assistant turn a rewrite opens, as text for the tokenizer: inside the reasoning block when the budget thinks, and after an
// empty one (the chat template's enable_thinking=False turn) when it does not.
const char* assistant_turn_open(const RewriteBudget& budget) noexcept;

namespace detail {
// One step of the model: the token goes through the state (the device stage's or the host's scalar forward) and the logits that
// follow come back.
using RewriteForward = std::function<Result<std::vector<float>>(std::int64_t)>;

// What the decode loop kept: the answer's token ids and nothing else (the reasoning block's tokens are kept nowhere), with the counts.
struct RewriteTrace {
  std::vector<std::int64_t> answer;
  std::uint32_t thought{0};
  std::uint32_t answered{0};
  ThinkingEnd end{ThinkingEnd::None};
};

// The decode loop of a rewrite: samples from `logits` (the last prefill token's), feeds each token it takes through `forward`, and
// follows the token state until the answer's allowance is used, an end token is sampled, or `cancel` says so (Cancelled, then).
// This is the loop the engine runs; a test hands it a scripted `forward` and no model.
Result<RewriteTrace> decode_rewrite(const RewriteBudget& budget, const RewriteTokens& tokens, std::vector<float> logits,
                                    float temperature, float top_p, std::mt19937_64& rng, const RewriteForward& forward,
                                    const CancelFn& cancel, const ProgressCallback& on_progress);

// The device stage's fixed context, in rows.
std::size_t device_context_capacity() noexcept;
// Whether that context takes a job: the rows its prefill prepared (the prompt's tokens and the picture's vision rows), both
// allowances and two spare rows fit.
bool device_context_takes(std::size_t prefill_rows, const RewriteBudget& budget) noexcept;
}  // namespace detail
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
