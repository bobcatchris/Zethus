// The MiniMax H3 diffusion transformer as a whole, on the backend plugin ABI: the model call the sampler makes once per step
// (backend/engine/models/minimax_h3/transformer.py, MiniMaxH3Model.forward) for a first/last-frame (FL2VA) job.
//
// A job fixes everything that does not change from one step to the next: the packed layout and its RoPE tables, the text states run
// through the condition projection and the two-block token refiner (once, as the engine's preprocess_text_embeds does), and the
// keyframe rows through the video patch projection. A step then takes the noisy video and audio latents and the two noise levels and
// returns what the engine returns, the model's video and audio outputs in latent layout:
//
//   patches   video latent -> tokens [F * H/2 * W/2, 96] -> Linear (float32) -> rows of `hidden`; audio latent -> [2A, 32] -> Linear
//   hidden    text | keyframe video | audio | target video, rows of the activation type (the packed order of h3_layout.hpp)
//   time      the distinct timesteps of the sequence, sinusoid (float32) -> Linear -> SiLU -> Linear, one embedding each
//   blocks    50 of them, each given the whole sequence and the time embedding; the residual stream stays on the device
//   head      the final layer: its own AdaLN (shift and scale per timestep), RMS norm with those, then two float32 Linears for the
//             video rows and the audio rows
//
// The blocks do not fit on the device together. The transformer owns ONE H3Block and streams the model's blocks through its buffers
// (H3Block::reload): the cost of a step is then the decode and upload of 50 blocks as much as their arithmetic, which is the reason
// the block source is an interface and the reload is where a cache or a device-side dequantization goes.
//
// Everything the engine runs in float32 here runs in float32 (the patch projections, the time embedder, the two heads); the rest runs
// in the activation type (F32 or BF16), which is also the type the layers sit in on the device. Not thread safe: one context, one job
// at a time. The context and the weight source must outlive the transformer.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

struct TransformerDims {
  BlockDims block;                    // hidden 5376, 56 heads of 128, ffn 14336, time_dim 2688, 48 rotated pairs, eps 1e-5
  std::uint32_t blocks{50};
  std::uint32_t refiner_blocks{2};
  std::uint32_t text_dim{5120};       // the text encoder's width: the condition projection's input
  std::uint32_t time_freq{256};       // the width of the time sinusoid, the time embedder's input
  std::uint32_t time_hidden{5376};    // the time embedder's hidden width
  float final_norm_eps{1e-5F};        // the final layer's norm and the token refiner's closing norm
};

// The weights of the transformer by the checkpoint's names. A layer outside the blocks is read by its stem ("video_patch_proj",
// "audio_patch_proj", "condition_proj", "time_embedder.proj_in", "time_embedder.proj_out", "final_layer.adaln_proj.linear",
// "final_layer.video_out", "final_layer.audio_out") and decoded to float32 with its bias; a vector by its key
// ("final_layer.norm.weight", "token_refiner.final_norm.weight", "rope.inv_freq"). The blocks come as sources the block decodes one
// layer at a time: the refiner's carry no AdaLN layer.
class TransformerWeights {
 public:
  virtual ~TransformerWeights() = default;
  virtual Result<LinearWeights> layer(std::string_view stem) = 0;
  virtual Result<std::vector<float>> vector(std::string_view key) = 0;
  virtual std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) = 0;
  virtual std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) = 0;
};

// The checkpoint's tensors: "blocks.<i>.*", "token_refiner.blocks.<i>.*" and the rest by their names. `file` must outlive it.
class CheckpointTransformerWeights final : public TransformerWeights {
 public:
  explicit CheckpointTransformerWeights(const SafetensorsFile& file) : file_(file) {}

  Result<LinearWeights> layer(std::string_view stem) override;
  Result<std::vector<float>> vector(std::string_view key) override;
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override;
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override;

 private:
  const SafetensorsFile& file_;
};

struct TransformerOptions {
  BlockOptions block;                         // the score budget of the dense attention, the GEMM implementation
  Attention attention{Attention::Dense};      // Flash for bfloat16 on the device; Provided hands every layer to `provider`
  AttentionProvider* provider{nullptr};       // not owned; must outlive the transformer
  // Asked before every block (and every layer of a block's weights while they are decoded); true ends the call with Errc::Cancelled,
  // after the work already queued on the device has finished, so that a cancel is seen within about one layer's decode.
  std::function<bool()> cancel;
  // Tests and bring-up: called with the tensors of the forward as they come (float32, row-major): "time_embedding" [timesteps, time_dim],
  // "text_embeds" [text rows, hidden], "cond_embeds" [keyframe rows, hidden], "video_embeds" [target video rows, hidden], "audio_embeds"
  // [audio rows, hidden], "hidden" [tokens, hidden] before the first block, "block.<i>" [tokens, hidden] after block i, "video_rows"
  // [target video rows, 96] and "audio_rows" [audio rows, 32] out of the heads. Each block's tensor costs a wait and a download. An
  // error from the callback ends the forward with that error.
  std::function<Status(std::string_view, std::span<const float>)> observe;
};

struct JobInputs {
  LayoutSpec layout;
  // The text encoder's output, [text tokens, text_dim] (the rows the layout's text_tags describe), or the same already refined,
  // [text tokens, hidden]: the width tells which.
  std::span<const float> text_states;
  // The keyframes as patch tokens, [condition video rows, 96] float32, exactly what the engine feeds its video patch projection for them
  // (the pipeline mixes the noise in); empty for a job without keyframes.
  std::span<const float> condition_rows;
};

struct StepInputs {
  std::span<const float> video;  // the noisy target video latent, [24, frames, height, width]
  std::span<const float> audio;  // the noisy audio latent, [32, 2, audio latents]
  float sigma_video{0.0F};       // the noise levels of the call, as the sampler holds them (float32)
  float sigma_audio{0.0F};
};

struct StepTimings {
  double embed_s{0.0};     // time embedder, patch projections, hidden assembly and upload
  double decode_s{0.0};    // the blocks' weights decoded and uploaded (the host's share of streaming)
  double compute_s{0.0};   // waiting for the device to finish the blocks (what the host did not overlap)
  double head_s{0.0};      // the final layer and the download of its result
  double total_s{0.0};
  // Where the streamed blocks' layers were decoded this step: on the device (ABI 1.6's DEQUANT_INT8, the int8 rows uploaded as stored) or on
  // the host (decoded and uploaded as bfloat16 or float32). All of them are one or the other unless the backend or a layer says otherwise.
  std::uint64_t device_decoded_layers{0};
  std::uint64_t host_decoded_layers{0};
};

struct StepOutputs {
  std::vector<float> video;  // the model's video output, [24, frames, height, width]
  std::vector<float> audio;  // the model's audio output, [32, 2, audio latents]
  StepTimings timings;
};

class H3Transformer {
 public:
  // Loads what stays resident (the patch projections, the time embedder, the final layer) and builds the streaming block from block 0.
  // `activation` is F32 or BF16.
  static Result<H3Transformer> create(host::Context& context, const TransformerDims& dims, DType activation, TransformerWeights& weights,
                                      TransformerOptions options = {});

  H3Transformer(H3Transformer&&) noexcept;
  H3Transformer& operator=(H3Transformer&&) noexcept;
  H3Transformer(const H3Transformer&) = delete;
  H3Transformer& operator=(const H3Transformer&) = delete;
  ~H3Transformer();

  const TransformerDims& dims() const noexcept;
  DType activation() const noexcept;

  // Prepares a job: the layout, the RoPE tables, the text and keyframe embeddings. Replaces the previous job. The text is refined
  // here, so this is the call that streams the two refiner blocks.
  Status begin_job(const JobInputs& job);
  bool has_job() const noexcept;
  // The current job's packed layout and the spans the Veda module tiles (an attention provider sets its per-job state from them).
  const PackedLayout& layout() const;
  const VedaLayout& veda_layout() const;
  // Releases the job's device memory.
  void end_job();

  // One model call of the current job.
  Result<StepOutputs> forward(const StepInputs& step);

 private:
  struct Impl;
  explicit H3Transformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::h3
