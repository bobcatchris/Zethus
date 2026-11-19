// The audio/video cross attention of LTX 2.5 and the joint forward of the two streams, executed through the backend plugin ABI.
//
// The 22B model runs a video stream (width 4096) and an audio stream (width 2048) side by side, 48 blocks each. Inside every block
// the two streams meet: after each stream's self-attention and its cross-attention on the text context, and before each stream's
// feed-forward, the audio and the video attend to each other (the engine's BasicAVTransformerBlock with both streams). In the
// order the block runs (the single-stream part is Ltx25Block's, ltx25_block.hpp):
//
//   per stream     x = x + gate * self_attention(modulated norm(x))
//                  x = x + gate * text_cross_attention(modulated norm(x), context)
//   then, both directions reading the two streams AS THEY ARE NOW (neither has taken the other's update yet):
//     v2a          audio queries, video keys and values
//                    a_in  = rms_norm(audio) * (1 + scale_v2a_audio) + shift_v2a_audio
//                    v_in  = rms_norm(video) * (1 + scale_v2a_video) + shift_v2a_video
//                    v2a   = attention(q = a_in, k = v_in, v = v_in)
//     a2v          video queries, audio keys and values
//                    v_in  = rms_norm(video) * (1 + scale_a2v_video) + shift_a2v_video
//                    a_in  = rms_norm(audio) * (1 + scale_a2v_audio) + shift_a2v_audio
//                    a2v   = attention(q = v_in, k = a_in, v = a_in)
//                  video = video + a2v * gate_a2v_video
//                  audio = audio + v2a * gate_v2a_audio
//   per stream     x = x + gate * feed_forward(modulated norm(x))
//
// Each cross attention is the block's attention with its own weights: 32 heads of 64 (an inner width of 2048 in both directions
// whatever the stream widths), q and k RMS-normalised over the inner width with a learned weight, split RoPE on both (the queries
// with the queries' stream's tables, the keys with the keys' stream's: ONE position axis, time, whatever the video stream's own
// RoPE has), a learned gate per head (2 * sigmoid of a projection of the query input), and an output projection with a bias. The
// modulation rows are a learned table (5 x width, float32) plus the stream's own cross AdaLN output: four rows of scale and shift
// (a2v then v2a) from one AdaLN, one row of gate from another, each fed the stream's OWN noise level, so a stream that is further
// along than the other modulates its side of both directions by its own sigma.
//
// Ltx25JointBlock runs one such block. The two streams keep their states on the device between the phases of a block (so the
// cross attention reads and updates the very buffers the single-stream phases worked in); the states cross to the host at the
// block's boundaries, as Ltx25Block's do. Ltx25JointModel runs the two streams as wholes: each stream's input projection, timestep
// conditioning and position tables (Ltx25Model::start()), the cross conditioning, the blocks, each stream's output head.
//
// Tokens held at a clean latent (image conditioning): the VIDEO stream may carry runs of consecutive tokens that follow different shares of
// its noise level (ModelInputs::token_scale; a held token's timestep is 0, a free token's is sigma). Everything the stream's timestep
// reaches is then formed once per run and applied to that run's rows: the main AdaLN of the single-stream phases (Ltx25Block's runs), the
// output head, and here the cross AdaLN heads' output, so the video side of both directions (its modulated norm and its gate) differs between
// runs while the audio side, the keys and values that the other stream reads, stay one table each. With no token_scale there is one run and
// the arithmetic is the one of a single timestep, bit for bit.
//
// Limits, stated rather than approximated: one run of tokens for the AUDIO stream (every audio token at the stream's own noise level; the
// route never conditions the audio, and a token_scale on it is refused), at most kMaxModulationRuns runs for the video stream, and one text
// context per stream. Not thread safe. The context and the weight sources must outlive what is made from them.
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
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// ============================================================================================== one block's cross attention

enum class CrossDirection : std::uint8_t {
  AudioToVideo,  // a2v: the video stream's tokens are the queries, the audio stream's the keys and values; the video stream takes the update
  VideoToAudio,  // v2a: the audio stream's tokens are the queries, the video stream's the keys and values; the audio stream takes the update
};

// "a2v" or "v2a", for messages and stage names.
const char* cross_direction_name(CrossDirection direction) noexcept;
// The module's name in the checkpoint: "audio_to_video_attn" or "video_to_audio_attn".
const char* cross_module_name(CrossDirection direction) noexcept;

enum class CrossLinearSlot : std::uint8_t {
  Query,  // [inner, the query stream's width]
  Key,    // [inner, the key stream's width]
  Value,  // [inner, the key stream's width]
  Out,    // [the query stream's width, inner]
  Gate,   // [heads, the query stream's width]
};
inline constexpr std::size_t kCrossLinearSlotCount = 5;

enum class CrossVectorSlot : std::uint8_t {
  QueryNorm,  // [inner]
  KeyNorm,    // [inner]
};
inline constexpr std::size_t kCrossVectorSlotCount = 2;

// The layer's key stem inside the direction's module ("to_q", "to_k", "to_v", "to_out.0", "to_gate_logits") and the vector's key
// ("q_norm.weight", "k_norm.weight").
const char* cross_linear_slot_name(CrossLinearSlot slot) noexcept;
const char* cross_vector_slot_name(CrossVectorSlot slot) noexcept;
// The stream's cross modulation table inside the block: "scale_shift_table_a2v_ca_video" or "scale_shift_table_a2v_ca_audio".
const char* cross_table_name(Stream stream) noexcept;

// The shape of the cross attention. The 22B model's: 32 heads of 64 in both directions.
struct CrossDims {
  std::uint32_t heads{32};
  std::uint32_t head_dim{64};
  float norm_eps{1e-6F};

  std::uint32_t inner() const noexcept { return heads * head_dim; }
};

// Rows of a stream's cross modulation table and of the vectors the block builds from it.
inline constexpr std::uint32_t kCrossScaleA2v = 0;
inline constexpr std::uint32_t kCrossShiftA2v = 1;
inline constexpr std::uint32_t kCrossScaleV2a = 2;
inline constexpr std::uint32_t kCrossShiftV2a = 3;
inline constexpr std::uint32_t kCrossGate = 4;
inline constexpr std::uint32_t kCrossTableRows = 5;

// The weights of one block's cross attention, one layer at a time (the same discipline as BlockWeightSource).
class CrossWeightSource {
 public:
  virtual ~CrossWeightSource() = default;
  virtual Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) = 0;
  // The layer stored as `storage`, which is what the block uploads (see BlockWeightSource::linear_encoded): the default reads linear()
  // and encodes it, the checkpoint source dequantizes straight into `storage` with the same bytes.
  virtual Result<EncodedLinear> linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage);
  // The layer as the checkpoint stores it, for a device that forms the weights itself (see BlockWeightSource::linear_quantized): Unsupported
  // for a source of decoded values and for a layer that is not an int8 ConvRot one, and the caller reads linear_encoded.
  virtual Result<QuantizedLinear> linear_quantized(CrossDirection direction, CrossLinearSlot slot);
  // The layer as a GGUF file stores it, for a device that forms the weights itself (see BlockWeightSource::linear_blockquant):
  // Unsupported for a source of decoded values and for a layer that is not a Q6_K one, and the caller reads linear_encoded.
  virtual Result<BlockQuantLinear> linear_blockquant(CrossDirection direction, CrossLinearSlot slot);
  // The low-rank adapters that ride beside the layer, in stack order (see BlockWeightSource::adapters); none by default.
  virtual Result<std::vector<LowRankFactors>> adapters(CrossDirection direction, CrossLinearSlot slot);
  virtual Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) = 0;
  // The stream's cross modulation table, [5, the stream's width] float32: scale and shift of a2v, scale and shift of v2a, gate.
  virtual Result<std::vector<float>> table(Stream stream) = 0;
};

// Reads block `index` of the distilled transformer checkpoint ("model.diffusion_model.transformer_blocks.<i>."). `file` must outlive
// the source.
class CheckpointCrossSource final : public CrossWeightSource {
 public:
  CheckpointCrossSource(const SafetensorsFile& file, std::uint32_t block_index);
  CheckpointCrossSource(const SafetensorsFile& file, std::string key_prefix);

  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(CrossDirection direction, CrossLinearSlot slot) override;
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override;
  Result<std::vector<float>> table(Stream stream) override;

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
};

// Reads block `index` of a GGUF transformer file ("transformer_blocks.<i>.", no "model.diffusion_model." prefix).
// `file` must outlive the source.
class GgufCrossSource final : public CrossWeightSource {
 public:
  GgufCrossSource(const GgufFile& file, std::uint32_t block_index);
  GgufCrossSource(const GgufFile& file, std::string key_prefix);

  Result<LinearWeights> linear(CrossDirection direction, CrossLinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) override;
  Result<BlockQuantLinear> linear_blockquant(CrossDirection direction, CrossLinearSlot slot) override;
  Result<std::vector<float>> vector(CrossDirection direction, CrossVectorSlot slot) override;
  Result<std::vector<float>> table(Stream stream) override;

 private:
  const GgufFile& file_;
  std::string prefix_;
};

// What one stream gives the cross attention of a block: the output of its two cross AdaLN heads for the pass (the block adds its
// own tables) and its cross position tables.
struct CrossStreamInputs {
  // Both are given once for each run of the stream's tokens (BlockInputs::run_rows of that stream; one run when it is empty), run r's at
  // r * 4 * width and r * width: the stream's cross AdaLN heads fed that run's own timestep.
  std::span<const float> scale_shift;  // [runs, 4, width]: scale a2v, shift a2v, scale v2a, shift v2a (the cross scale/shift AdaLN's output, the "cs_mod" stage)
  std::span<const float> gate;         // [runs, width]: the gate (the cross gate AdaLN's output, the "cg_mod" stage)
  std::span<const float> cos;          // [cross heads, tokens, cross head_dim / 2]: the stream's cross RoPE tables, float32
  std::span<const float> sin;
  // The tables are already on the device, put there by a block before this one in the same forward (see BlockInputs::x_on_device): `cos` and `sin`
  // are not read.
  bool tables_on_device{false};
};

struct JointBlockInputs {
  BlockInputs video;  // any number of runs the block takes (BlockInputs::run_rows); video_cross then holds a row for each run
  BlockInputs audio;  // one run (BlockInputs::run_rows empty or of one entry)
  CrossStreamInputs video_cross;
  CrossStreamInputs audio_cross;
};

// Asked between the stages of a block and between blocks; true asks the run to stop with
// Errc::Cancelled as soon as the current stage ends (the pipeline polls it so a cancel lands
// inside a step, not at the next one). A null predicate never cancels.
using JointCancelFn = std::function<bool()>;

struct JointBlockResult {
  std::vector<float> video;  // [video tokens, video width]
  std::vector<float> audio;  // [audio tokens, audio width]
  // With capture: every stage of each stream's block, in execution order, float32. The single-stream phases carry Ltx25Block's stage
  // names (n1 ... x2: the stream after its text cross-attention is "x2"); then the cross phase, v2a (audio queries) before a2v:
  //   "ca_in_v2a", "ca_in_a2v"   the stream's modulated norm for each direction (a query input or a key/value input), captured just
  //                              before that direction's attention reads it
  //   the direction the stream is the QUERY side of: Ltx25Block's attention stages with the suffix "_v2a" (audio) or "_a2v" (video),
  //                              the last of them "a_v2a" or "a_a2v": the attention's output, before the gate
  //   "x3"                       the stream after taking the other's update
  // so the video's list reads x2, ca_in_v2a, ca_in_a2v, <the a2v attention's stages>, x3 and the audio's x2, ca_in_v2a, <the v2a
  // attention's stages>, ca_in_a2v, x3; then the feed-forward (nf, h1, f) and "out".
  std::vector<BlockStage> video_stages;
  std::vector<BlockStage> audio_stages;
  double seconds{0.0};
};

class Ltx25JointBlock {
 public:
  // Reads and uploads one block of each stream and the cross attention between them. `activation` is F32 or BF16. The two block
  // shapes must agree on the heads' use of the cross attention (cross.heads x cross.head_dim = cross.inner()) and each stream's
  // context width must equal its width (see Ltx25Block).
  static Result<Ltx25JointBlock> create(host::Context& context, const BlockDims& video, const BlockDims& audio, const CrossDims& cross,
                                        DType activation, BlockWeightSource& video_weights, BlockWeightSource& audio_weights,
                                        CrossWeightSource& cross_weights, BlockOptions options = {},
                                        const JointCancelFn* cancel = nullptr);

  Ltx25JointBlock(Ltx25JointBlock&&) noexcept;
  Ltx25JointBlock& operator=(Ltx25JointBlock&&) noexcept;
  Ltx25JointBlock(const Ltx25JointBlock&) = delete;
  Ltx25JointBlock& operator=(const Ltx25JointBlock&) = delete;
  ~Ltx25JointBlock();

  const BlockDims& video_dims() const noexcept;
  const BlockDims& audio_dims() const noexcept;
  const CrossDims& cross_dims() const noexcept;
  DType activation() const noexcept;

  // Replaces the weights of this block, the two streams' and the cross attention's, with another block's, in place (Ltx25Block::reload for each
  // stream, and the same for the cross attention): the device buffers are the ones create made, so a forward streams its blocks through one set of
  // weights and one set of scratch. Same checks as create; on a failure (or a cancel, which is asked between the three parts) part of the new
  // weights may already be in place, and the block must be reloaded before it runs again. The context is synchronized first.
  Status reload(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                const JointCancelFn* cancel = nullptr);
  // Where the layers of the reloads so far were decoded, the two streams' and the cross attention's together.
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // One block of both streams. The inputs are checked before anything runs; a failed run leaves the block usable.
  Result<JointBlockResult> run(const JointBlockInputs& inputs, bool capture_stages = false, const JointCancelFn* cancel = nullptr);

  // ------------------------------------------------------------------------------------------ streaming ahead (ABI 1.10)
  // What reload and run do in sequence (a block's weights are written, then its work is queued, then the host waits for it) can overlap: the
  // weights of block i + 1 go to the device on the plugin's copy stream while block i computes. A caller that streams a forward this way:
  //
  //   prefetch(block 0, after_mark 0);                       // the context is idle: nothing the copy has to wait for
  //   for each block i:
  //     activate_prefetched();                               // the block's weights are block i's from here on
  //     mark = context.mark();                               // everything the activation read is behind this mark
  //     queue(inputs of block i);                            // block i's work, without waiting for it
  //     context.mark();                                      // hands the queued work to the device (the driver holds launches until something does)
  //     prefetch(block i + 1, after_mark = mark);            // the host stages block i + 1's bytes while the device is on block i
  //     finish(download = (i is the last block));            // waits; the streams stay on the device in between (BlockInputs::x_on_device)
  //
  // The weights, the activations and so the results are the same bits as reload, run's.
  //
  // can_prefetch: whether the backend can form the standby set's layers on the device: int8 layers from rows and scales (DEQUANT_INT8 for the
  //   activation type) for a checkpoint source, or Q6_K layers from their blocks (DEQUANT_Q6_K) for a GGUF one. Either serves; a backend with
  //   neither cannot stream ahead. It asks once, with a small operation on scratch buffers, and a block that cannot is refused by prefetch as well.
  // prefetch: reads block's three weight sources and queues the bytes into the block's standby buffers (made by the first call, 0.4 GB of the
  //   card's memory for the 22B model), after the work `after_mark` stands for: the standby buffers must not be written before the activation that
  //   read them has run. The call returns before the copies are done; the sources' bytes are free at once (the layers' views of a mapped file
  //   included) and the source objects may go. The cancel poll is asked between the three parts.
  // activate_prefetched: the context's fence_uploads, then the forming of each int8 layer's weight from its standby rows (queued on the compute
  //   stream), the swaps of the other buffers, the host tables replaced. It does not wait for anything on the host.
  // queue / finish: run in two parts. queue checks the inputs and queues all of the block's work, without a synchronize or a download (and so
  //   without the uploads that BlockInputs::x_on_device and its siblings say are already there); finish waits for it and returns the two streams
  //   (download true) or returns at once with nothing downloaded. A cancel poll that answers true makes queue return Errc::Cancelled with part of
  //   the work queued: the caller synchronizes the context.
  bool can_prefetch();
  Status prefetch(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights, std::uint64_t after_mark,
                  const JointCancelFn* cancel = nullptr);
  bool has_prefetched() const noexcept;
  Status activate_prefetched();
  Status queue(const JointBlockInputs& inputs, const JointCancelFn* cancel = nullptr);
  Result<JointBlockResult> finish(bool download = true);

  // ------------------------------------------------------------------------------------------ the resident bank (Z-188)
  // What prefetch stages for one block and activate_prefetched consumes, kept: a block that is streamed in every forward crosses the link in every
  // forward, 20 ms of a block that computes in 2 to 6. The bank holds the standby sets (the int8 rows and scales, the encoded weights, the biases,
  // the norm weights, the tables and the adapters' factors of both streams and the cross attention) of the blocks [0, bank_slots()), on the device,
  // and an activation from it is what activate_prefetched does without a copy: DEQUANT_INT8 over the slot's rows and a few swaps of buffers. The
  // weights the block runs with are the bytes the stream would have staged, so the results are the same bits.
  //
  // bank_prefetch(slot, ...): prefetch's twin for slot `slot`, which must be the next one (bank_slots()): the three sources are read and queued into
  //   a slot of their own, after `after_mark`; the block's own standby set is not touched (a block staged for its turn waits as it was). Memory
  //   for the slot is allocated here (about a block's weights, 0.4 GB for the 22B model; more with adapters): Errc::OutOfMemory leaves the bank as
  //   it was, and the caller stops growing it. A block with a layer the bank cannot keep (Q6_K blocks of a GGUF file) is Errc::Unsupported, also
  //   with the bank as it was.
  // bank_activate(slot): the context's fence_uploads, then the slot's layers formed in the block's buffers and its swaps made, as activate_prefetched
  //   does. The slot is lent its place: the block holds what the slot gave until the next activation of any kind (or reload) takes it back. An
  //   error gives the whole bank up (the block must be reloaded before it runs again).
  // bank_release: gives the slots' memory back (after waiting for the device); the block is as it was.
  std::uint32_t bank_slots() const noexcept;
  std::uint64_t bank_bytes() const noexcept;
  Status bank_prefetch(std::uint32_t slot, BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                       std::uint64_t after_mark, const JointCancelFn* cancel = nullptr);
  Status bank_activate(std::uint32_t slot);
  void bank_release();

  // ------------------------------------------------------------------------------------------ the bank's arenas (Z-315)
  // The slots' buffers are not allocations of their own: they are views of a few large arenas (BankPool), so that the bank's five and a half
  // thousand buffers at 38 blocks are some two hundred frees (the first slot's, an arena for the pieces each later slot's work reads, and a few
  // large arenas for the int8 rows and scales, which nothing reads but the activation) and giving the bank back inside a cancel's 250 ms costs a
  // few milliseconds and not three hundred. The slots hold the same bytes and the weights the block runs with are the same bits;
  // ZETHUS_BANK_ARENA_MB=0 makes every buffer an allocation of its own again (a diagnostic knob, for a session that compares the two).
  //
  // set_bank_reserve: the device's free memory an arena leaves alone, the bank's headroom (BlockOptions::resident_bank_headroom_bytes). Without
  //   it an arena is only as large as the plan says.
  // project_bank: the bank will hold `slots` slots in all, alike, and the first is in: the shared arenas opened from then on are the configured size,
  //   the last cut to the end of the plan. Called once the first slot is staged; asked again, or before any slot is in, it is ignored.
  // bank_slack_bytes: the bytes of the shared arenas no slot has filled yet, at most what one slot's shared pieces take (all the next slot can use
  //   of them). They are device memory the bank holds, not memory that is free, and the model's growth check counts them as free (a slot that fits
  //   there needs no new allocation), so that the bank grows as far as it would have with an allocation for each buffer.
  void set_bank_reserve(std::uint64_t bytes);
  void project_bank(std::uint32_t slots);
  std::uint64_t bank_slack_bytes() const noexcept;

  // ------------------------------------------------------------------------------------------ the Q6_K caches (Z-299)
  // The block's three stages (video, audio, cross attention) each keep the Q6_K blocks of every layer they decode (StageOps' resident cache), and a
  // forward streams blocks of alike layers through them. Called after the first block that went through the caches has been staged (reload or
  // prefetch) and before the next one is, with `blocks` the number of blocks that will go through them, that one included, it tells each cache how
  // many to expect, so that it sizes its arenas by the whole and not by the one block it has seen. A cache that holds nothing yet (a checkpoint with
  // no Q6_K layer, or blocks the resident bank holds) and one that has been told already ignore it, so asking after every block until then is
  // harmless. The bytes the caches hold are the same.
  void project_q6k_cache(std::uint32_t blocks);

  // What the three stages' Q6_K caches hold and what their arenas have cost (Z-299): a line per stage on stderr (video, audio, cross attention), under
  // ZETHUS_Q6K_ARENA_STATS=1 and only for a stage whose cache has moved since it last spoke. Silent in every other run, and it changes nothing a forward
  // does or a cache holds. Called after a forward.
  void report_q6k_cache();

  // Gives the three caches back (Z-268), for the caller whose last forward is done and whose next use of the card needs the memory (the decodes that
  // follow a job's denoise): the context is waited for first, then every arena is freed. A block with a prefetched set waiting is left as it is and
  // false is returned (such a set may name an entry of a cache). The weights the block runs are not the caches' (they are decoded into the block's
  // own buffers), so a forward after this runs as one before it, and the next reload or prefetch of a Q6_K layer stages it into a cache that starts
  // empty again.
  bool release_q6k_cache();

  // The buffers the block's runs size by their tokens, given back (Z-320): the three stages' working buffers (the streams' states, the context, the
  // modulation and the position tables, the attention's projections and scores, the feed-forward's hidden activations) and what the stages keep for the
  // largest call they ran (the rotation scratch, the quantized activation and its sums, the adapters' scratch). For the caller whose last run is done and
  // whose next use of the card needs the memory (the decodes that follow a job's last pass): the context is waited for first, then every one is freed.
  // The weights are not touched, and a run after this makes the buffers again, at the size it asks for, and computes the same bits. A run that is handed
  // its streams, its context or its tables "from the device" (BlockInputs::x_on_device and the others) relies on the buffers an earlier run left, so the
  // first run after this is handed them from the host, as the first block of a model's pass is; one that is not is refused (Errc::Internal), as it is
  // after any change of size. Safe with a prefetched set waiting: the standby sets are weights.
  void release_scratch();

 private:
  struct Impl;
  explicit Ltx25JointBlock(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// =================================================================================================== the two streams as wholes

// The shape of the joint model: each stream's (ModelDims, whose layer counts must be equal) and the cross attention's.
struct JointDims {
  ModelDims video = video_stream_dims();
  ModelDims audio = audio_stream_dims();
  CrossDims cross;
  // The multiplier of the two cross GATE heads' timestep (the engine's av_ca_timestep_scale_multiplier, a model setting; the
  // distilled 22B checkpoint's is 1000). The cross scale/shift heads, like the main and prompt heads, use ModelDims::timestep_scale.
  float cross_gate_timestep_scale{1000.0F};
  // Extent of the time axis of the cross RoPE tables (the engine's cross_pe_max_pos; 20 seconds). The theta is the streams'.
  std::uint32_t cross_max_pos{20};
};

// The layers of a stream's two cross AdaLN heads, each a Linear with a bias.
enum class CrossHeadLinear : std::uint8_t {
  ScaleShiftEmbed1,      // [width, timestep_channels]
  ScaleShiftEmbed2,      // [width, width]
  ScaleShiftModulation,  // [4 * width, width]
  GateEmbed1,            // [width, timestep_channels]
  GateEmbed2,            // [width, width]
  GateModulation,        // [width, width]
};
inline constexpr std::size_t kCrossHeadLinearCount = 6;

// The layer's key stem inside the checkpoint, without the file's "model.diffusion_model." prefix: for the video stream
// "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1" and its relatives, "av_ca_a2v_gate_adaln_single..." for its
// gate; for the audio stream "av_ca_audio_scale_shift_adaln_single..." and "av_ca_v2a_gate_adaln_single...".
std::string cross_head_linear_name(Stream stream, CrossHeadLinear slot);

class JointModelWeightSource {
 public:
  virtual ~JointModelWeightSource() = default;
  // A stream's own weights: its head layers, its output table, its blocks. Valid as long as the source.
  virtual ModelWeightSource& stream(Stream which) = 0;
  virtual Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) = 0;

  // Z-820 O2: the same layer already in the activation's own float type, the weight bytes a view into the checkpoint's mapping
  // (EncodedLinear::mapped) - nothing decoded, nothing staged on the host. A source that cannot offer it (a quantized file, a
  // stored dtype that is not the activation) refuses, and the caller takes cross_head_linear's read path as main has it.
  virtual Result<EncodedLinear> cross_head_linear_encoded(Stream which, CrossHeadLinear slot, DType storage);
  // The low-rank adapters that ride beside one of the cross AdaLN heads' layers, in stack order (see BlockWeightSource::adapters); none by
  // default.
  virtual Result<std::vector<LowRankFactors>> cross_head_adapters(Stream which, CrossHeadLinear slot);
  // The cross attention's weights of block `index`; the source must stay valid until the block has been created.
  virtual Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) = 0;
  // A hint: block `index` (both streams' weights and the cross attention's) is wanted soon. A source over a memory-mapped checkpoint has helper
  // threads read its pages (zethus::Prefaulter) so that the reader does not wait out a fault for each 4 KiB of them; any other source does
  // nothing. It never fails and never changes what the reads return.
  virtual void will_need_block(std::uint32_t index) { (void)index; }
};

// Reads the joint model from the distilled transformer checkpoint. `file` must outlive the source and everything made from it.
class CheckpointJointSource final : public JointModelWeightSource {
 public:
  explicit CheckpointJointSource(const SafetensorsFile& file) : file_(file), video_(file, Stream::Video), audio_(file, Stream::Audio) {}

  ModelWeightSource& stream(Stream which) override { return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : audio_; }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override;
  Result<EncodedLinear> cross_head_linear_encoded(Stream which, CrossHeadLinear slot, DType storage) override;
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override;
  // The tensors under "model.diffusion_model.transformer_blocks.<index>." are queued on the source's helper threads (ZETHUS_LTX_PREFAULT: "0" has
  // no hints, a number names the threads). The threads are made with the first hint and joined with the source.
  void will_need_block(std::uint32_t index) override;

 private:
  const SafetensorsFile& file_;
  CheckpointModelSource video_;
  CheckpointModelSource audio_;
  std::unique_ptr<Prefaulter> prefaulter_;
  bool prefaulter_made_{false};
};

// Reads the joint model from a GGUF transformer file. `file` must outlive the source and everything made from it.
class GgufJointSource final : public JointModelWeightSource {
 public:
  explicit GgufJointSource(const GgufFile& file) : file_(file), video_(file, Stream::Video), audio_(file, Stream::Audio) {}

  ModelWeightSource& stream(Stream which) override { return which == Stream::Video ? static_cast<ModelWeightSource&>(video_) : audio_; }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear slot) override;
  Result<EncodedLinear> cross_head_linear_encoded(Stream which, CrossHeadLinear slot, DType storage) override;
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override;
  // The tensors under "transformer_blocks.<index>." are queued on the source's helper threads, as the
  // checkpoint source's are (ZETHUS_LTX_PREFAULT governs both).
  void will_need_block(std::uint32_t index) override;

 private:
  const GgufFile& file_;
  GgufModelSource video_;
  GgufModelSource audio_;
  std::unique_ptr<Prefaulter> prefaulter_;
  bool prefaulter_made_{false};
};

// What each stream is given for a pass: the single-stream inputs (the stream's own tokens, positions, text context and noise
// level). ModelInputs::token_scale may be set on the video stream (tokens held at a clean latent) and must be empty on the audio's.
struct JointInputs {
  ModelInputs video;
  ModelInputs audio;
};

struct JointResult {
  std::vector<float> video_velocity;  // [video tokens, out_channels]
  std::vector<float> audio_velocity;  // [audio tokens, out_channels]
  // With capture, every tensor of the forward by the golden's names: for each stream (prefix "v_" or "a_") x0, t_proj, t_h1, t_emb,
  // mod, p_h1, p_emb, prompt_mod, cos, sin, and the cross conditioning cs_proj, cs_h1, cs_emb, cs_mod, cg_proj, cg_h1, cg_emb,
  // cg_mod, cross_cos, cross_sin; per block, in order, v_pre_cross00, a_pre_cross00, a2v_out00, v2a_out00, v_post_cross00,
  // a_post_cross00, v_block00, a_block00, and so on; then the heads' out_shift, out_scale, out_norm, velocity of the video stream
  // and of the audio stream.
  std::vector<ModelStage> stages;
  double seconds{0.0};             // wall time of the run
  double block_load_seconds{0.0};  // of which: reading and uploading the blocks' weights (the host's time: with the blocks streamed ahead, the
                                   // staging of the next block's bytes, which goes on while the device is on the block before)
  double block_run_seconds{0.0};   // of which: running the blocks (queueing them, and waiting for them)
  // How many blocks of the pass had their weights streamed to the device while the block before computed (BlockOptions::stream_ahead): all
  // but the first when the model had no block yet, all of them otherwise, and 0 when the pass reloaded each block's weights before running it.
  // With a resident bank (BlockOptions::resident_bank_bytes) the blocks the bank filled in this pass count here too, and the blocks it served do not.
  std::uint32_t blocks_streamed_ahead{0};
  // How many blocks of the pass were formed from the resident bank, without their weights crossing the link, and how much the bank holds when the
  // pass is done (blocks, and bytes of device memory).
  std::uint32_t blocks_from_bank{0};
  std::uint32_t bank_blocks{0};
  std::uint64_t bank_bytes{0};
  // What the run-ahead bound (BlockOptions::run_ahead_ms, run_ahead.hpp) did in the streamed passes of this forward: the times the device was drained so the
  // cancel poll could read the flag, the host's time inside those drains, and the longest stretch the device was left to run between two instants the host knew
  // it idle (the pass's start, a drain, the pass's end), which is the longest a cancel could have waited for the device. All 0 when the forward was not paced (no
  // cancel to ask, the bound off, or the forward ran the reload path, which waits for every block).
  std::uint32_t run_ahead_drains{0};
  double run_ahead_wait_seconds{0.0};
  double run_ahead_longest_window_ms{0.0};
};

// What the bound did over the model's life, cancelled forwards included (a forward that ends in an error returns no JointResult): the streamed passes it paced,
// the drains, the host's time in them, and the longest window.
struct RunAheadTotals {
  std::uint64_t passes{0};
  std::uint64_t drains{0};
  double wait_seconds{0.0};
  double longest_window_ms{0.0};
};

class Ltx25JointModel {
 public:
  // Reads and uploads the two streams' head layers and the cross AdaLN heads. `activation` is F32 or BF16. `options` apply to
  // every block. `cancel` (null: nothing to ask) is asked before each of those layers is read, as "while the joint model's weights load": a yes ends
  // the create with Errc::Cancelled, and nothing is asked after it. The create was one stretch of the job with no ask in it, 6.8 s on a cold load (Z-351).
  static Result<Ltx25JointModel> create(host::Context& context, const JointDims& dims, DType activation, JointModelWeightSource& weights,
                                        BlockOptions options = {}, const JointCancelFn* cancel = nullptr);

  Ltx25JointModel(Ltx25JointModel&&) noexcept;
  Ltx25JointModel& operator=(Ltx25JointModel&&) noexcept;
  Ltx25JointModel(const Ltx25JointModel&) = delete;
  Ltx25JointModel& operator=(const Ltx25JointModel&) = delete;
  ~Ltx25JointModel();

  const JointDims& dims() const noexcept;
  DType activation() const noexcept;

  // Where the layers of the resident block's reloads were decoded (zero while the model has no resident block).
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // The resident bank (BlockOptions::resident_bank_bytes): how many blocks it holds now and how much device memory that is. release_bank gives the
  // memory back and keeps the bank from filling again: the model streams every block from then on, as one without a bank does.
  std::uint32_t bank_blocks() const noexcept;
  std::uint64_t bank_bytes() const noexcept;
  void release_bank();

  // The resident block's Q6_K caches (Z-299), given back (Z-268): for the caller whose last forward is done and who needs the card's memory for what
  // follows (a job's decodes). Unlike release_bank it keeps nothing from filling again: a forward after it stages the Q6_K layers into caches that
  // start empty, and decodes the same bytes. Does nothing for a model without a resident block, or one whose block has a prefetched set waiting.
  void release_q6k_cache();

  // The resident block's scratch (the working buffers its passes size by their tokens, Z-320), given back for the same caller as the cache above: a job's
  // last pass is done and the decodes need the card. A forward after it makes the buffers again and computes the same bits. Does nothing for a model
  // without a resident block, whose blocks are made for a pass and go when it ends.
  void release_scratch();

  // What the run-ahead bound (BlockOptions::run_ahead_ms) has done in the model's forwards so far, the cancelled ones included.
  const RunAheadTotals& run_ahead_totals() const noexcept;

  // One forward of both streams: one velocity for each. Every block's weights are loaded when the block is needed: by default into the one
  // block the model keeps (made for the first use, then written over for each later one), or, with BlockOptions::Residency::Recreate, into a
  // block made for the purpose and freed after it has run. The velocities are the same bits either way.
  Result<JointResult> run(const JointInputs& inputs, bool capture_stages = false, const JointCancelFn* cancel = nullptr);

 private:
  struct Impl;
  explicit Ltx25JointModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
