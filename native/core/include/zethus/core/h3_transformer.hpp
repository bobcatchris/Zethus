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
//
// FastH3 (TransformerDims::adaln_curve_grid and pdd_steps, Z-148) is the same model with two parts exchanged, both float32 and both
// decided by the checkpoint: the time embedder becomes a table that is interpolated at 1 - sigma, with every AdaLN a float32 Linear of
// that embedding (no SiLU) made on the host, one block's at a time, and handed to the block as its modulation; and each output head
// becomes a stack of heads, of which a step's plan fuses the deltas into a second Linear that is added to the base head's product.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/prefault.hpp"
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

  // FastH3 (Z-148), the model distilled from the base one. Both fields are 0 for the base model, which changes nothing above.
  //
  // adaln_curve_grid > 0: there is no time embedder. The embedding of a timestep is the interpolation of the table "adaln_t_table"
  // ([adaln_curve_grid, block.time_dim], float32) at clamp(t, 0, 1) * (grid - 1), and every AdaLN (each block's, the final layer's) is a
  // float32 Linear of it with no SiLU in front, run on the host: the six vectors of every (timestep, modality) row are made once per
  // block and step and handed to the block as BlockInputs::modulation, so the streamed block carries no AdaLN layer. time_freq and
  // time_hidden are not read. FastH3: grid 1025, block.time_dim 8.
  std::uint32_t adaln_curve_grid{0};
  // pdd_steps > 0: each of the two output heads is `pdd_steps` stacked heads ("pdd_heads.video_out.weight" [steps, 96, hidden] and the
  // bias [steps, 96]; "pdd_heads.audio_out.*" [steps, 32, hidden]) fused by the plan of the step (StepInputs::plan_video/plan_audio):
  // head 0 is the base Linear, the others are held as deltas against it. FastH3: 32.
  std::uint32_t pdd_steps{0};
  // The sampler steps the heads were distilled for (the checkpoint's own "fasth3_inference": len(pdd_step_indices) - 1; FastH3: 8, each
  // spanning pdd_steps / 8 = 4 fine intervals). The pipeline runs exactly this many Euler steps and refuses any other count, as the
  // engine does; 0 (no PDD heads) takes whatever the job asks.
  std::uint32_t pdd_sampler_steps{0};
  // Every block of the model has the trained VSA compression gate ("blocks.<i>.attn.gate_proj", [inner, hidden]): FastH3's attention is VSA,
  // a tile-selected sparse attention with a gated coarse branch, and the gate is its weights. A run whose provider wants_gate() makes the
  // streaming block with the layer (H3Block::create's with_gate) and is handed the product; a dense or flash run (or a provider that does not
  // want it) neither computes it nor streams the layer's weights through the card. The token refiner's blocks have none. The base model has
  // no such layer: false.
  bool attention_gate{false};
  // has_audio false: the checkpoint is image-only (no audio_patch_proj, no audio output head). The audio rows are
  // always zero, the audio layers are neither loaded nor run. P-H3-Image and MiniMax-H3-Image are image-only.
  bool has_audio{true};
};

// FastH3 Omni's transformer (Z-148): the base model's block and counts (hidden 5376, 56 heads of 128, ffn 14336, 48 rotated pairs, 50 blocks,
// 2 refiner blocks) with the AdaLN curve table in place of the time embedder (grid 1025; the curve's width, 8, is the AdaLN linear's input),
// the 32 stacked PDD heads distilled for 8 sampler steps, and the VSA gate layer in every block. The checkpoint's own metadata
// ("adaln_curve_grid", "fasth3_inference") says the same; a file that disagrees fails on the first tensor shape it is asked for, by name.
TransformerDims fasth3_transformer_dims();

// 10Eros Max H3 FL2VA NVFP4-HQ transformer (Z-834): the base model's block and counts with the AdaLN curve table
// in place of the time embedder (grid 4097, time_dim 16), dense output heads (no PDD stacks), and standard attention.
TransformerDims eros_transformer_dims();

// A transformer of the base model's architecture whose AdaLN is a curve table and whose output heads are the plain ones (10Eros NVFP4-HQ: grid
// 4097, rank 16): the dimensions the file itself states, read from the shape of its "adaln_t_table" [grid, rank] (the Python reader does the
// same, probe_h3_checkpoint). No PDD heads and no VSA gate layer; a file without the table, or whose table is not a float32 matrix of at
// least two rows, is refused by name.
Result<TransformerDims> curve_transformer_dims(const SafetensorsFile& file);

// The weights of the transformer by the checkpoint's names. A layer outside the blocks is read by its stem ("video_patch_proj",
// "audio_patch_proj", "condition_proj", "time_embedder.proj_in", "time_embedder.proj_out", "final_layer.adaln_proj.linear",
// "final_layer.video_out", "final_layer.audio_out") and decoded to float32 with its bias; a vector by its key
// ("final_layer.norm.weight", "token_refiner.final_norm.weight", "rope.inv_freq"). The blocks come as sources the block decodes one
// layer at a time: the refiner's carry no AdaLN layer. With AdaLN curves there is no time embedder: the table is the vector
// "adaln_t_table", the final layer's AdaLN layer is read as before and each block's AdaLN layer by its stem
// ("blocks.<i>.adaln_proj.linear"), not through the block source; with PDD heads the stacks are the vectors "pdd_heads.video_out.weight",
// ".bias" and "pdd_heads.audio_out.weight", ".bias" (head 0 first) in place of the two final_layer heads.
class TransformerWeights {
 public:
  virtual ~TransformerWeights() = default;
  virtual Result<LinearWeights> layer(std::string_view stem) = 0;
  virtual Result<std::vector<float>> vector(std::string_view key) = 0;
  virtual std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) = 0;
  virtual std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) = 0;
  // A hint that block `index`'s tensors will be asked for soon (TransformerOptions::prefault_blocks says how far ahead the transformer gives it).
  // A source over a memory-mapped file makes the pages ready on helper threads, so that the stream does not wait out the first touch of each
  // of them; a source that has no such pages does nothing. It never changes a value and never fails.
  virtual void will_need_block(std::uint32_t /*index*/) {}
};

// The checkpoint's tensors: "blocks.<i>.*", "token_refiner.blocks.<i>.*" and the rest by their names. `file` must outlive it.
class CheckpointTransformerWeights final : public TransformerWeights {
 public:
  explicit CheckpointTransformerWeights(const SafetensorsFile& file) : file_(file) {}

  Result<LinearWeights> layer(std::string_view stem) override;
  Result<std::vector<float>> vector(std::string_view key) override;
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override;
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override;
  // Queues the pages of the block's tensors on the helper threads of a Prefaulter, made when the first hint comes (ZETHUS_H3_PREFAULT=<n> sets
  // its threads; the transformer does not hint at all under ZETHUS_H3_PREFAULT=0).
  void will_need_block(std::uint32_t index) override;

 private:
  const SafetensorsFile& file_;
  // [block][run]: the file's byte ranges (offset, length) of "blocks.<i>.*", adjacent tensors joined; built at the first hint.
  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> block_ranges_;
  bool ranges_built_{false};
  std::unique_ptr<Prefaulter> prefaulter_;
};

struct TransformerOptions {
  BlockOptions block;                         // the score budget of the dense attention, the GEMM implementation
  Attention attention{Attention::Dense};      // Flash for bfloat16 on the device; Provided hands every layer to `provider`
  AttentionProvider* provider{nullptr};       // not owned; must outlive the transformer
  // Asked before every block, at every layer of a block's weights while they are decoded, inside each block (BlockInputs::cancel: where its
  // scores come to the host, between its attention and feed-forward, half way through the feed-forward), after every slice of the embeddings
  // and of the heads' inputs (host_slice_bytes), and between the heads' products; true ends the call with Errc::Cancelled, after the work
  // already queued on the device has finished. A transformer that has one also keeps the device's queue to about one stage of a block: it
  // waits for the device to finish a block before it queues the next one's work behind it (the weights it queued for that block copy
  // meanwhile), so that a cancel is seen within a stage of a block or a slice of host work, and finds at most a stage queued behind it.
  std::function<bool()> cancel;
  // Tests and bring-up: called with the tensors of the forward as they come (float32, row-major): "time_embedding" [timesteps, time_dim],
  // "text_embeds" [text rows, hidden], "cond_embeds" [keyframe rows, hidden], "video_embeds" [target video rows, hidden], "audio_embeds"
  // [audio rows, hidden], "hidden" [tokens, hidden] before the first block, "block.<i>" [tokens, hidden] after block i, "video_rows"
  // [target video rows, 96] and "audio_rows" [audio rows, 32] out of the heads. Each block's tensor costs a wait and a download. An
  // error from the callback ends the forward with that error.
  std::function<Status(std::string_view, std::span<const float>)> observe;
  // With `observe` set: asked before each block's "block.<i>" tensor is downloaded; false skips the wait, the download and the report. Empty =
  // every block. The other tensors are already on the host and are reported whatever this says.
  std::function<bool(std::uint32_t)> observe_block;
  // The engine does not call the model bare. Its call goes through the memory manager's hook (mmgp offload, check_change_module), which casts
  // every float32 tensor argument of the forward to the model's dtype before the forward runs, and the model returns its outputs in the dtype
  // of its inputs. With bfloat16 activations that is: the noisy latents and the two noise levels reach the model rounded to bfloat16 (the first
  // step's 0.999 arrives as 1.0, so its timestep is 0, not 0.001; the timestep is then `1 - sigma` as a bfloat16 subtraction, rounded once more),
  // and the two velocities leave it rounded to bfloat16. The keyframe rows ride in the payload, which is no tensor argument, and keep their
  // float32. True makes this transformer that call, the arithmetic the engine's outputs are made with; false is the model alone, exact float32
  // inputs and outputs, which is what a unit test against a float64 definition wants. Ignored for float32 activations (nothing to cast to).
  bool engine_call_casts{false};
  // Weight streaming that overlaps the compute (ABI 1.10). The original sequence reloads block i after the device has finished block i - 1,
  // so every step pays the compute and then the upload of fifty blocks. When the blocks' layers are all W8A8 layers, the next block's weights
  // are instead queued on the plugin's copy stream (H3Block::prefetch) as soon as the current block's work is queued, into a second set of
  // buffers, and the device switches to them by itself (H3Block::activate_prefetched): the step pays the larger of the two. Any other kind of
  // layer, false here or ZETHUS_H3_PREFETCH=0 in the environment (a diagnostic) keeps the original sequence. The values are the same either
  // way, bit for bit; only the schedule differs.
  bool prefetch_blocks{true};
  // Resident blocks (the image families' weight residency): create() makes one block instance per index, each loaded
  // once through its own buffers, and the forward walks the instances - no reload, no streaming-ahead, no resident
  // cache. A block whose buffers the device cannot hold (an allocation refused for want of memory) falls back to the
  // streaming block, as every job ran before.
  bool resident_blocks{false};
  // Optional LoRA adapter provider bound to this transformer's blocks (not owned; must outlive the transformer).
  const ltx25::AdapterProvider* adapters{nullptr};
  // The patch embeddings come back from the device, and the heads' inputs go there, a matrix of the sequence's size at a time (a few hundred
  // megabytes of float32): they cross a slice of rows at a time instead, and `cancel` is asked after each slice, so that a cancel does not wait
  // for the whole of a pass over the matrix. 0 = a slice is about 24 MiB of float32 values; a test sets a small one to make a matrix many slices.
  // The values are the same whatever the size, bit for bit.
  std::uint64_t host_slice_bytes{0};
  // ABI 1.14's CONVERT_ROWS. The patch embeddings stay on the device: the video's and the audio's rows are rounded to the activation type straight
  // into the hidden buffer (the host passes brought them down a slice of rows at a time, rounded them into the staging and sent the whole
  // sequence up again), and the heads' inputs are formed there too (the normalized rows widened to float32, with the head's x * (1 + scale) +
  // shift: the host passes brought them down, widened them and sent them up again): 0.11 to 0.13 s a step each, the card idle. Auto = where the
  // backend has the operation for the activation type and nothing observes the tensors (an `observe` callback wants the host's copies, and keeps
  // the host passes); Off = the host passes, a diagnostic; On = the operation, or an error. ZETHUS_H3_CONVERT_ROWS=off|on settles an Auto. The
  // values are the same either way, bit for bit.
  enum class ConvertRows : std::uint8_t { Auto, Off, On };
  ConvertRows convert_rows{ConvertRows::Auto};
  // A block of the real FL2VA checkpoint carries an AdaLN layer, 260 of its 645 MB, that is read with one to three rows of time embedding, and
  // is no W8A8 layer: every step reloads it with the rest and the block cannot stream ahead (the weights wait ~73 ms a block, 3.7 s of a step of
  // 13.5 s at 124 frames, and all of a step of 3.9 s at 22). What it makes depends on the time embedding alone, which a job that announced its
  // steps (H3Transformer::plan_steps) knows for every one of them: the first step makes the AdaLN products of all the steps while each block's
  // layer is on the device for its own, and from the second step on the layer is not read at all, the other four layers stream ahead, and the
  // blocks take their modulation from the tables. The values are the same either way, bit for bit. false, or ZETHUS_H3_ADALN_AHEAD=0 in the
  // environment (a diagnostic, read when the steps are announced), keeps the layer in every step. Ignored for a model with AdaLN curves, whose
  // blocks have no such layer.
  bool adaln_ahead{true};
  // What the job's AdaLN tables may hold in host memory (the tables of every step after the first, for every block: a timestep row is 387 KB a block
  // at 5376 wide, and a step has one to three rows). A plan that needs more is cut where it runs out, and the steps past the cut run the way a job
  // without a plan runs them.
  std::uint64_t adaln_tables_bytes{std::uint64_t{2} << 30};
  // The first touch of each page of a memory-mapped checkpoint is a fault the reading thread waits out, a microsecond each when the file is in the
  // system cache: the 31.7 GiB of the FL2VA transformer are 8.3 million of them, 14 of the 16.6 s of a job's first step at 22 frames (the later
  // steps run on pages that are already mapped, and take 1.9 s). Faults on different pages run in parallel, so the transformer tells its weights
  // (TransformerWeights::will_need_block) that blocks are coming this many blocks before it streams them, from the first turn of each step and
  // from the moment it is made, and a source over a mapped file has helper threads read the pages of those blocks meanwhile. The values are the
  // same either way, bit for bit; a step whose pages are all mapped already pays a thread's glance at each of them, in other threads. 0, or
  // ZETHUS_H3_PREFAULT=0 in the environment (a diagnostic; a number above 0 there sets the helper threads), gives no hints.
  std::uint32_t prefault_blocks{8};
};

// The noise levels of one step of a job, the pair StepInputs carries.
struct PlannedStep {
  float sigma_video{0.0F};
  float sigma_audio{0.0F};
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
  // PDD heads (dims.pdd_steps > 0): the plan of this step for the video and for the audio head, `pdd_steps` weights each that sum to
  // one (pdd_sampling_plans_for_sigmas makes them), as the engine's set_plan is told. Empty: the base head alone, which is what a
  // head that was never given a plan computes. Not read when the model has no PDD heads.
  std::span<const double> plan_video;
  std::span<const double> plan_audio;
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
  // Blocks whose weights were queued ahead (TransformerOptions::prefetch_blocks) and switched to without waiting: the rest were reloaded. For
  // those, decode_s is the time the host spent reading the weights and queueing the copies (the device computed meanwhile), and the wait for the
  // copies is part of the device's own time.
  std::uint64_t prefetched_blocks{0};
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
  // Announces the steps the current job will run, in order (the pipeline has its schedule before the first step); call it after begin_job and
  // before the first forward. A model whose blocks carry their own AdaLN layers (no AdaLN curves) then makes the AdaLN products of all the steps
  // in the first one and does not read those layers again (TransformerOptions::adaln_ahead). Each forward is matched against the plan, in order,
  // on its two noise levels; one that is not the next planned step ends the plan, and the model goes on the way it does without one. A job of
  // fewer than two steps, a model with curves and a transformer with the option off take the plan and do nothing with it.
  Status plan_steps(std::span<const PlannedStep> steps);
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
