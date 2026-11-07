// An LTX 2.5 transformer stream as a whole, executed through the backend plugin ABI: the input projection, the timestep
// conditioning, the position tables, the blocks one after another, and the output head. It is the engine's LTXModel for one
// stream on its own, the video stream (width 4096, three position axes) or the audio stream (width 2048, one position axis; see
// video_stream_dims() and audio_stream_dims(); the audio/video cross attention between the two is not run), a text context that
// is already at the stream's width, and one noise level for the pass, which every token follows unless ModelInputs::token_scale
// gives some tokens a share of it (image conditioning: a held token's timestep is its denoise mask times sigma). In the order it
// runs (T tokens, S context tokens):
//
//   x0       = patchify(latent)                                  Linear, in_channels -> dim
//   t_proj   = sinusoid((scale * sigma) * timestep_scale)        width timestep_channels, cosines first (ltx25_conditioning.hpp);
//                                                                one row for each run of tokens with the same scale
//   t_emb    = Linear(silu(Linear(t_proj)))                      the main AdaLN's embedder
//   mod      = Linear(silu(t_emb))                               9 * dim: shift, scale, gate for attention, FFN, cross-attention
//   p_emb    = the same with the prompt AdaLN's own weights      prompt_mod: 2 * dim, shift and scale of the context; from the
//                                                                pass's sigma alone, as the engine does
//   cos, sin = the split RoPE tables of the token positions
//   x_i      = block_i(x_{i-1}, context, mod, prompt_mod, cos, sin)       for i in 0 .. layers - 1 (ltx25_block.hpp)
//   shift, scale = scale_shift_table (2 rows) + t_emb           per run, the run's tokens taking the run's
//   out_norm = layer_norm(x_last) * (1 + scale) + shift          mean-centred, no learned affine
//   velocity = Linear(out_norm)                                  dim -> out_channels
//
// Tokens with different timesteps: the engine forms the main AdaLN once per latent frame and broadcasts it over the frame's
// tokens, in the blocks and in the output head. Here the tokens are cut into runs of consecutive tokens with exactly the same
// scale, the conditioning is formed once per run, and the blocks and the head apply each run's vectors to the run's rows with
// the same operations as for one run; the number of runs is bounded (kMaxModulationRuns) and a pass with more is refused.
// With no token_scale there is one run and the arithmetic is the one of a single timestep, bit for bit.
//
// The products run on the backend as GEMMs, the way the blocks do, in the activation type (F32 or BF16, which is also the weight
// type on the device). Three small things run on the host in float32 between device calls, because the plugin ABI (1.1) has no
// operation for them: the sinusoid and the SiLU of the conditioning vectors (a vector of 4096 values each), and the output head's
// mean-centred LayerNorm (the ABI's row norm is RMS or none). The blocks stay on the device; only the stream, a [T, dim] float32
// tensor, crosses between blocks.
//
// Blocks are loaded one at a time during run() from the weight source and freed before the next, the way a 22B model has to be
// run on a card that does not hold it. The head's layers are uploaded once, by create(). Not thread safe. The context and the
// weight source must outlive the model.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_conditioning.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The shape of the whole model. The defaults are the 22B model's video stream; audio_stream_dims() is its audio stream.
struct ModelDims {
  BlockDims block;                       // the stream's width and every block's shape
  std::uint32_t layers{48};
  std::uint32_t in_channels{128};        // channels of one latent token
  std::uint32_t out_channels{128};
  std::uint32_t timestep_channels{256};  // width of the sinusoidal timestep embedding
  float timestep_scale{1000.0F};         // sigma is multiplied by this before it is embedded
  double rope_theta{10000.0};
  std::array<std::uint32_t, 3> rope_max_pos{20, 2048, 2048};  // the extent of each position axis; the first `rope_axes` count
  bool rope_middle_grid{true};
  std::uint32_t rope_axes{3};  // position axes: 3 (time, height, width) for the video stream, 1 (time) for the audio stream
};

// The 22B model's two streams: the video stream (the defaults) and the audio stream, which is 48 blocks of width 2048 (32 heads of
// 64, a feed-forward of 8192, a text context of 2048), 128 latent channels, a one-axis RoPE over time with an extent of 20
// seconds, and the same timestep conditioning.
inline ModelDims video_stream_dims() {
  ModelDims d;
  d.block = video_block_dims();
  return d;
}
inline ModelDims audio_stream_dims() {
  ModelDims d;
  d.block = audio_block_dims();
  d.rope_max_pos = {20, 0, 0};
  d.rope_axes = 1;
  return d;
}

// The layers outside the blocks, each a Linear with a bias.
enum class HeadLinear : std::uint8_t {
  Patchify,          // [dim, in_channels]
  TimeEmbed1,        // [dim, timestep_channels]
  TimeEmbed2,        // [dim, dim]
  TimeModulation,    // [9 * dim, dim]
  PromptEmbed1,      // [dim, timestep_channels]
  PromptEmbed2,      // [dim, dim]
  PromptModulation,  // [2 * dim, dim]
  ProjOut,           // [out_channels, dim]
};
inline constexpr std::size_t kHeadLinearCount = 8;

// The layer's key stem inside the checkpoint, without the file's "model.diffusion_model." prefix ("patchify_proj", ...).
const char* head_linear_name(HeadLinear slot) noexcept;

class ModelWeightSource {
 public:
  virtual ~ModelWeightSource() = default;
  virtual Result<LinearWeights> head_linear(HeadLinear slot) = 0;
  // The low-rank adapters that ride beside one of the head's layers, in stack order (see BlockWeightSource::adapters); none by default.
  virtual Result<std::vector<LowRankFactors>> head_adapters(HeadLinear slot);
  // The output head's scale_shift_table, [2, dim]: the shift row, then the scale row.
  virtual Result<std::vector<float>> output_table() = 0;
  // The weights of block `index`; the source must stay valid until the block has been created.
  virtual Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) = 0;
};

// Reads the model from the distilled transformer checkpoint. `file` must outlive the source and everything made from it. The audio
// stream's layers carry the video stream's names with "audio_" in front ("audio_patchify_proj", "audio_adaln_single.linear", ...).
class CheckpointModelSource final : public ModelWeightSource {
 public:
  explicit CheckpointModelSource(const SafetensorsFile& file, Stream stream = Stream::Video) : file_(file), stream_(stream) {}

  Stream stream() const noexcept { return stream_; }

  Result<LinearWeights> head_linear(HeadLinear slot) override;
  Result<std::vector<float>> output_table() override;
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override;

 private:
  const SafetensorsFile& file_;
  Stream stream_;
};

// Reads the model from a GGUF transformer file (the tensor names carry no "model.diffusion_model." prefix; the audio
// stream's layers carry "audio_" in front, as in the checkpoint). `file` must outlive the source and everything made
// from it.
class GgufModelSource final : public ModelWeightSource {
 public:
  explicit GgufModelSource(const GgufFile& file, Stream stream = Stream::Video) : file_(file), stream_(stream) {}

  Stream stream() const noexcept { return stream_; }

  Result<LinearWeights> head_linear(HeadLinear slot) override;
  Result<std::vector<float>> output_table() override;
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override;

 private:
  const GgufFile& file_;
  Stream stream_;
};

struct ModelInputs {
  std::uint32_t tokens{0};          // T
  std::uint32_t context_tokens{0};  // S
  float sigma{0.0F};                // the noise level; the timestep embedded is sigma * ModelDims::timestep_scale
  std::span<const float> latent;    // [T, in_channels]
  std::span<const float> positions; // [rope_axes, T, 2]: each token's patch bounds, lower then upper, along time, height, width (video) or time (audio)
  std::span<const float> context;   // [S, context_dim]
  // Each token's share of the noise level, [T], or empty for every token at 1. A token's timestep is then
  // (token_scale * sigma) * ModelDims::timestep_scale, in float32 in that order, which is what the engine embeds: its token_scale
  // is the base timestep it caches once per pass (the compression plan's per-frame timesteps over the pass's first sigma), so a
  // token held at a clean latent has 0 and a token at strength s has 1 - s. Values must be finite. The prompt's conditioning
  // does not see this: it follows sigma alone.
  std::span<const float> token_scale;
};

// A stretch of consecutive tokens that share one timestep scale.
struct TokenRun {
  std::uint32_t first{0};   // index of its first token
  std::uint32_t tokens{0};  // how many
  float scale{1.0F};
};

// Cuts [tokens] scales into runs of consecutive exactly-equal values (an empty span is one run of all the tokens, at 1). Refuses
// a value that is not finite (InvalidArgument), a span of the wrong size (InvalidArgument) and more than kMaxModulationRuns runs
// (Unsupported): the caller learns that the pass has more distinct stretches than the model handles, instead of getting an
// approximation.
Result<std::vector<TokenRun>> partition_token_scale(std::span<const float> token_scale, std::uint32_t tokens);

// A named float32 tensor of the forward: the conditioning vectors as 1-D, token-major ones as [T, width], the tables as
// [heads, T, head_dim / 2], one per block as "x_block00" ... in order, then the output head's.
struct ModelStage {
  std::string name;
  std::vector<float> values;
};

struct ModelResult {
  std::vector<float> velocity;      // [T, out_channels]
  std::vector<ModelStage> stages;   // in execution order; empty unless they were asked for
  double seconds{0.0};              // wall time of the run: conditioning, blocks (loading included), head
  double block_load_seconds{0.0};   // of which: reading and uploading the blocks' weights
  double block_run_seconds{0.0};    // of which: running the blocks
};

// What a stream is before its first block: the input projection of the latent, the timestep conditioning and the position tables of
// a pass. run() forms it, then runs the blocks and the head; the joint model (ltx25_joint.hpp) forms one for each stream and runs
// the blocks of the two streams together.
struct StreamStart {
  std::vector<float> x;                   // [T, dim]: the input projection of the latent
  std::vector<std::uint32_t> run_rows;    // the tokens of each run of equal timestep scale, in order (one run unless token_scale cuts the sequence)
  std::vector<float> embedded_timestep;   // [runs, dim]: the main AdaLN's embedder output (the "t_emb" stage)
  std::vector<float> modulation;          // [runs, 9 * dim]: the main AdaLN's modulation (the "mod" stage)
  std::vector<float> prompt_modulation;   // [2 * dim]: the prompt AdaLN's modulation (the "prompt_mod" stage)
  std::vector<float> cos, sin;            // [heads, T, head_dim / 2]: the split RoPE tables of the token positions
  std::vector<ModelStage> stages;         // x0, t_proj, t_h1, t_emb, mod, p_h1, p_emb, prompt_mod, cos, sin, when they were asked for
};

// What the output head makes of a stream.
struct HeadResult {
  std::vector<float> shift;     // [dim] for one run, [runs, dim] otherwise
  std::vector<float> scale;     // the same
  std::vector<float> normed;    // [T, dim]: the mean-centred norm, modulated
  std::vector<float> velocity;  // [T, out_channels]
};

class Ltx25Model {
 public:
  // Reads and uploads the head's layers. `activation` is F32 or BF16. `options` apply to every block. `cancel` (null: nothing to ask) is asked before each
  // layer is read, as `site` (host::ask_cancel names the place for the poll gauge); a yes ends the create with Errc::Cancelled. The head's layers are the
  // biggest single tensors of a joint model's create, and without the ask the create was one stretch of the job with no ask in it (Z-351).
  static Result<Ltx25Model> create(host::Context& context, const ModelDims& dims, DType activation, ModelWeightSource& weights,
                                   BlockOptions options = {}, const std::function<bool()>* cancel = nullptr,
                                   const char* site = "while the model's weights load");

  Ltx25Model(Ltx25Model&&) noexcept;
  Ltx25Model& operator=(Ltx25Model&&) noexcept;
  Ltx25Model(const Ltx25Model&) = delete;
  Ltx25Model& operator=(const Ltx25Model&) = delete;
  ~Ltx25Model();

  const ModelDims& dims() const noexcept;
  DType activation() const noexcept;

  // One forward. With capture_stages every intermediate tensor comes back too (the block outputs cost nothing extra; the
  // conditioning stages each cost a download).
  Result<ModelResult> run(const ModelInputs& inputs, bool capture_stages = false);

  // The first part of run() on its own: everything the blocks are given (see StreamStart). The checks of run() on the inputs are
  // this function's.
  Result<StreamStart> start(const ModelInputs& inputs, bool capture_stages = false);

  // The output head on its own, the last part of run(): `stream` is [tokens, dim] and `embedded_timestep` the main AdaLN's
  // embedder output (the "t_emb" stage): [dim], or [runs, dim] with `run_rows` giving the tokens of each run in order (they add
  // up to `tokens`; empty is one run). It exists so that a test or a bring-up can feed the head the engine's stream and judge
  // the head by itself, without the blocks in front of it.
  Result<HeadResult> output_head(std::span<const float> stream, std::span<const float> embedded_timestep, std::uint32_t tokens,
                                 std::span<const std::uint32_t> run_rows = {});

 private:
  struct Impl;
  explicit Ltx25Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
