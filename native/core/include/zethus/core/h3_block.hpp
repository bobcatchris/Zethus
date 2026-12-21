// One transformer block of the MiniMax H3 diffusion transformer, executed through the backend plugin ABI.
//
// The block is the engine's block (backend/engine/models/minimax_h3/transformer.py) with the PDD and Ref2VA branches left out, which an
// FL2VA checkpoint takes neither of. The sequence is packed, `[text | keyframe video | audio | target video]`, every token of one of
// three modalities (video 0, text 1, audio 2), and every token has a timestep; the AdaLN of the block turns the time embedding into six
// vectors for every (timestep, modality) pair, and a run of consecutive tokens that share a pair is a Segment. In the order the block runs
// (x is T tokens of `hidden`, row = the Segment's AdaLN row):
//
//   ada   = Linear(silu(time_embedding)) -> [rows, 6, hidden]: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
//   n1    = rms_norm(x) * norm1 * (1 + scale_msa[row]) + shift_msa[row]            (per Segment)
//   q,k,v = Linear(n1) as three row blocks [q | k | v] of heads x head_dim, heads major
//   gate  = Linear(n1) of a fourth layer (attn.gate_proj), only in a model with VSA attention and only for a provider that reads it
//   q,k   = rms_norm over each head's 128 channels with a learned weight [head_dim]
//   q,k   = split-half RoPE of the first 2 * rope_pairs channels of every head: channel i (i < pairs) against channel i + pairs, by the
//           token's (cos, sin) of angle i; the other channels are left alone
//   core  = softmax(q k^T / sqrt(head_dim)) v over the whole sequence, no mask
//   x1    = x + Linear(core) * gate_msa[row]                                        (per Segment)
//   n2    = rms_norm(x1) * norm2 * (1 + scale_mlp[row]) + shift_mlp[row]
//   out   = x1 + Linear(silu(gate) * value) * gate_mlp[row],  (gate | value) = Linear(n2) as two row blocks of `ffn`
//
// Every Linear of the quantized checkpoint rotates its input with the orthonormal Hadamard matrix of its ConvRot group before the product
// (the AdaLN linear's group is 64, the other four's 256; see ltx25_weights.hpp, whose reader this block uses as it is). The int8 weights are
// dequantized on the host straight into the activation type, uploaded one layer at a time, and the host copy dropped.
//
// What the plugin ABI has no operation for is composed from the operations it has, and the composition is the block's business, not the
// plugin's: the partial RoPE is one product with a constant +-1 permutation matrix and three element-wise operations on expanded tables
// (RopeTables), and the SwiGLU is a SiLU, a product of two buffers. The attention is either the dense definition (the scores, the
// softmax and the values as separate operations, any activation type, what the float32 reference runs) or the fused FLASH_ATTN operation
// (bfloat16, the production path); the score matrix of the dense path is built in pieces of query rows that never hold more than
// BlockOptions::score_budget_elements, and the scores are float32 whatever the activation type, as in the LTX block.
//
// Vectors and tables (norm weights, modulation) are float32 whatever the activation type; the activation type (F32 or BF16) is also the
// weight type on the device. The AdaLN output is kept in float32 (its product is stored as float32, which skips the bfloat16 rounding the
// engine gives it, an error far below the engine's own bfloat16 noise and absent from the float32 run).
//
// Not thread safe. The context must outlive the block and the tables.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// Plain types the LTX blocks report their runs in (the stage values, the output, the wall time) and the layer types of the weight reader
// they share with this block.
using ltx25::BlockOptions;
using ltx25::BlockResult;
using ltx25::BlockStage;
using ltx25::EncodedLinear;
using ltx25::LinearWeights;
using ltx25::LowRankFactors;
using ltx25::Nvfp4Linear;
using ltx25::QuantizedLinear;
using ltx25::W4a8Linear;

struct BlockDims {
  std::uint32_t hidden{5376};
  std::uint32_t heads{56};
  std::uint32_t head_dim{128};
  std::uint32_t ffn{14336};      // the SwiGLU's width: fc1 produces twice this, gate then value
  std::uint32_t time_dim{2688};  // the time embedding's width, the AdaLN linear's input
  std::uint32_t rope_pairs{48};  // channels [0, pairs) of every head rotate against [pairs, 2 * pairs)
  float norm_eps{1e-5F};         // the block's norms and the per-head q/k norms alike

  std::uint32_t inner() const noexcept { return heads * head_dim; }
};

// Modalities of a token, the second factor of an AdaLN row.
inline constexpr std::uint32_t kModalityVideo = 0;
inline constexpr std::uint32_t kModalityText = 1;
inline constexpr std::uint32_t kModalityAudio = 2;
inline constexpr std::uint32_t kModalities = 3;

// The chunks of the AdaLN output, in the order the engine unpacks them.
inline constexpr std::uint32_t kAdaChunks = 6;

// The most Segments a block takes: every one costs five operation launches per block (two modulated norms, two gated residuals) and the
// packed sequence of one job is text, keyframes, audio and the target video, each with at most a few timestep values.
inline constexpr std::uint32_t kMaxSegments = 64;

// A run of consecutive tokens that share an AdaLN row. `row` is the timestep's index in the time embedding times kModalities plus the
// modality of the tokens.
struct Segment {
  std::uint32_t first{0};
  std::uint32_t rows{0};
  std::uint32_t row{0};
};

// Gate is FastH3's trained VSA compression gate, "attn.gate_proj" [inner, hidden]: one value per token and head channel, the product of the
// same rotated input the query, key and value read. Only a block made with_gate has it, and only a provider that wants_gate() is given it.
enum class LinearSlot : std::uint8_t { Adaln, Qkv, Out, Fc1, Fc2, Gate };
inline constexpr std::size_t kLinearSlotCount = 6;

enum class VectorSlot : std::uint8_t { Norm1, Norm2, QNorm, KNorm };
inline constexpr std::size_t kVectorSlotCount = 4;

// The name of a slot's layer or vector inside the block's key prefix: "adaln_proj.linear", "attn.qkv_proj", "attn.out_proj", "mlp.fc1",
// "mlp.fc2" and "attn.gate_proj"; "norm1.weight", "norm2.weight", "attn.q_norm.weight" and "attn.k_norm.weight".
const char* linear_slot_name(LinearSlot slot) noexcept;
const char* vector_slot_name(VectorSlot slot) noexcept;

// The four norm vectors of one weight set in one allocation (BlockOptions::vector_upload Packed), for a block of `dims`: Norm1 and Norm2 are
// the hidden width and QNorm and KNorm the head width, each float32. Every vector starts at a multiple of kVectorAlign bytes from the range's
// start and after the last one's end, and the range ends at the next multiple, so the bytes between and after the vectors are padding, which
// goes up as zero. The arithmetic is 64-bit throughout: the widest widths a block can be given do not wrap. At Krea 2's widths (two
// 6,144-element and two 128-element vectors) that is 50,176 payload bytes and no padding at all.
inline constexpr std::uint64_t kVectorAlign = 256;
struct VectorLayout {
  std::array<std::uint64_t, kVectorSlotCount> offset{};  // bytes from the range's start, by VectorSlot
  std::array<std::uint64_t, kVectorSlotCount> bytes{};   // each vector's own
  std::uint64_t payload_bytes{0};                        // the four together, before any padding
  std::uint64_t range_bytes{0};                          // the whole range
};
VectorLayout packed_vector_layout(const BlockDims& dims) noexcept;

// Writes the four vectors into `out` (at least `layout.range_bytes` long) where the layout puts them: float32, the source's values as they
// came (the bytes encode() has always made for them), and zero in the padding whatever `out` held. Errc::InvalidArgument, and nothing
// written, for a vector that is not as wide as the layout's or an `out` too short. Both are exposed so a host test can pin the layout and
// the packing without a device.
Status pack_vectors(const VectorLayout& layout, const std::array<std::span<const float>, kVectorSlotCount>& values, std::span<std::byte> out);

// Where a block's weights come from. A source decodes one layer at a time; the block uploads it and drops it before asking for the next.
class BlockWeightSource {
 public:
  virtual ~BlockWeightSource() = default;
  virtual Result<ltx25::LinearWeights> linear(LinearSlot slot) = 0;
  // The layer stored in the activation type (`storage`: F32 or BF16). The default encodes linear(slot); the checkpoint source decodes the
  // int8 weights straight into `storage`.
  virtual Result<ltx25::EncodedLinear> linear_encoded(LinearSlot slot, DType storage);
  // The layer as the checkpoint stores it (int8 rows, one float32 scale per row), for a device that decodes it itself: ABI 1.6's
  // DEQUANT_INT8 forms the same bytes linear_encoded decodes on the host, from a quarter of the upload and without the host's decode. The
  // rows are a view into the source's file. The default has nothing of the kind and says Errc::Unsupported, as does a layer the checkpoint
  // stores in a float type; the block then takes linear_encoded as it always did.
  virtual Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot);
  // The layer as a W4A8 checkpoint stores it (two 4-bit indices to a byte, E4M3 group scales, a 16-entry codebook, one float32 scale per row),
  // for a device that forms the int8 rows itself: zethus_backend_w4a8_decode gives the bytes the host decode of formats/w4a8 gives, from about
  // 0.56 of the upload of the int8 rows. The arrays are views into the source's file. The default says Errc::Unsupported.

  // The layer as an NVFP4 checkpoint stores it (packed E2M1 codes, swizzled E4M3 block scales, one tensor scale), for a device that decodes it
  // itself: ABI 1.18's DEQUANT_NVFP4 forms the same bytes linear_encoded decodes on the host, from about a quarter of the upload and without the
  // host's decode. The codes are a view into the source's file. The default has nothing of the kind and says Errc::Unsupported, as does a layer
  // the checkpoint stores in another way; the block then takes the next way (the int8 rows, the host decode).
  virtual Result<ltx25::Nvfp4Linear> linear_nvfp4(LinearSlot slot);
  // The layer as a W4A8 checkpoint stores it (two 4-bit indices to a byte, E4M3 group scales, a 16-entry codebook, one float32 scale per row), for a device that
  // forms the int8 rows itself: ABI 1.20's DEQUANT_W4A8 gives the bytes the host decode of formats/w4a8 gives, from about 0.56 of the upload of the int8 rows. The
  // arrays are views into the source's file. The default has nothing of the kind and says Errc::Unsupported, as does a layer the checkpoint stores in another way.
  virtual Result<ltx25::W4a8Linear> linear_w4a8(LinearSlot slot);
  virtual Result<std::vector<float>> vector(VectorSlot slot) = 0;
};

// The weights of one block of the real checkpoint: the tensors under `<prefix>` ("blocks.<n>." by default).
class CheckpointBlockSource final : public BlockWeightSource {
 public:
  CheckpointBlockSource(const SafetensorsFile& file, std::uint32_t block_index);
  CheckpointBlockSource(const SafetensorsFile& file, std::string key_prefix);

  Result<ltx25::LinearWeights> linear(LinearSlot slot) override;
  Result<ltx25::EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override;
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override;
  Result<ltx25::Nvfp4Linear> linear_nvfp4(LinearSlot slot) override;
  Result<ltx25::W4a8Linear> linear_w4a8(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
};

// Which two channels of a head form one complex pair. SplitHalf is the H3/FL2VA convention (channel i against channel i + pairs);
// Interleaved is the Qwen-Image-2.1 / Krea 2 convention (adjacent channels 2i and 2i + 1). Both are the same composition of an ABI
// matrix product with element-wise tables: only the +-1 swap matrix and the channel the table is written to change, so the interleaved
// rotation runs on the device through the very same operations as the split-half one.
enum class RopeMode : std::uint8_t { SplitHalf, Interleaved };

// The expanded tables and swap matrix RopeTables builds, exposed so a host test can pin both pair
// conventions without a device. [tokens, inner] cos/sin and [head_dim, head_dim] swap.
struct RopeLayout {
  std::vector<float> cos_ext, sin_ext, swap;
};
Result<RopeLayout> build_rope_layout(const BlockDims& dims, std::uint32_t tokens, std::span<const float> cos,
                                     std::span<const float> sin, RopeMode mode);

// The RoPE of one packed sequence, as the block applies it: the (cos, sin) of every token expanded over the heads and the channels of a
// head (1 and 0 where a channel is not rotated), and the +-1 matrix that swaps the two rotated channels of a head. Built once per forward
// and shared by the blocks; it lives on the device in the activation type of the blocks that use it.
class RopeTables {
 public:
  // `cos` and `sin`: [tokens, rope_pairs] float32, angle i of token t at t * rope_pairs + i.
  static Result<RopeTables> create(host::Context& context, const BlockDims& dims, DType activation, std::uint32_t tokens,
                                   std::span<const float> cos, std::span<const float> sin,
                                   RopeMode mode = RopeMode::SplitHalf);

  RopeTables(RopeTables&&) noexcept;
  RopeTables& operator=(RopeTables&&) noexcept;
  RopeTables(const RopeTables&) = delete;
  RopeTables& operator=(const RopeTables&) = delete;
  ~RopeTables();

  std::uint32_t tokens() const noexcept;
  DType activation() const noexcept;

  // The device buffers, for the code that applies the tables (the block's implementation); opaque outside it.
  struct Impl;
  const Impl& state() const noexcept;

 private:
  explicit RopeTables(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// What an attention provider is handed for one layer: the query, key and value of the packed sequence after their per-head norm and RoPE,
// each [tokens, heads * head_dim] in the block's activation type with a row stride of heads * head_dim, and the buffer the weighted sum
// goes to ([tokens, heads * head_dim], every element of the first `tokens` rows written; the buffer holds one row more, a spare that the
// provider may use as scratch, which nothing reads and whose contents on return are unspecified: the tile-order scatter of the Veda module
// sends the padding slots of a tile to it). The buffers are the block's own scratch: valid for the call, never kept.
// The provider may run any operation on `context` (the block's stream orders them after the projections and before the output
// projection); it must leave q, k and v readable by nothing that outlives the call.
struct AttentionCall {
  host::Context* context{nullptr};
  std::uint32_t layer{0};     // the block's index in the transformer, BlockInputs::layer
  std::uint32_t tokens{0};
  std::uint32_t heads{0};
  std::uint32_t head_dim{0};
  DType activation{DType::BF16};
  const host::Buffer* q{nullptr};
  const host::Buffer* k{nullptr};
  const host::Buffer* v{nullptr};
  const host::Buffer* out{nullptr};
  // The trained gate of the layer (LinearSlot::Gate applied to the same normalised input as q, k and v), [tokens, heads * head_dim] in the
  // block's activation type with the same row stride as q: set only when the provider said it wants it (AttentionProvider::wants_gate),
  // null otherwise. Valid for the call, never kept.
  const host::Buffer* gate{nullptr};
  // The caller's cancel (BlockInputs::cancel; null when it has none), for a provider whose layer waits on the device or works on the host
  // between two stretches of queued operations: asked where little is queued, true ends the call with Errc::Cancelled and whatever was
  // queued stays queued (the caller synchronizes). A provider that never asks is as correct, and a cancel then waits for its layer.
  const std::function<bool()>* cancel{nullptr};
};

// The attention of one layer, supplied by whoever owns it: the sparse (Veda, VSA) modules live behind this. State that spans a forward or a
// job (the tile layouts of the packed sequence, the step's sparsity) belongs to the provider and is set by the caller of the transformer
// before the forward, not through the block.
class AttentionProvider {
 public:
  virtual ~AttentionProvider() = default;
  virtual Status attend(const AttentionCall& call) = 0;
  // Whether the provider reads AttentionCall::gate. A block made without the gate layer (BlockInputs::attention Provided with such a
  // provider) refuses the run by name instead of handing the provider nothing; a block that has the layer skips the product when this is
  // false, so a model's dense runs do not pay for a projection they never read. Asked once per block run, before the attention.
  virtual bool wants_gate() const { return false; }
  // Frees any device scratch the provider keeps across calls; the caller synchronizes first and
  // the next attend rebuilds it. A provider that keeps none does nothing.
  virtual void release_scratch() {}
};

enum class Attention : std::uint8_t {
  Dense,     // scores, softmax and values as separate operations: any activation type, the float32 reference
  Flash,     // the fused FLASH_ATTN operation: bfloat16 activations only, heads of 128 channels (64 on a backend that has them: flash_supported)
  Provided,  // BlockInputs::provider decides (what it needs of the activation type is its own to check)
};

// The plugin ABI's row norm is RMS or none (see the LTX and Wan model ports), so a block whose
// modulated norm is a mean-centred LayerNorm cannot express it with ROW_NORM. Such a caller hands
// the block a NormProvider: for each of the two norms the block calls it with the two activation
// buffers, the run's modulation rows and its segments, and the provider writes every segment's
// rows itself (the host's float32 LayerNorm, as ltx25_model.cpp forms its output head). The rest
// of the block - projections, per-head QK norm, attention, gated residuals, SwiGLU - stays on the
// device path. A null provider keeps this block's RMS norm, which is what every other model uses.
struct NormCall {
  host::Context* context{nullptr};
  DType activation{DType::F32};
  std::uint32_t tokens{0};
  std::uint32_t hidden{0};
  const host::Buffer* src{nullptr};  // [tokens, hidden], rows in the activation type
  const host::Buffer* dst{nullptr};  // [tokens, hidden], the provider writes every segment's rows
  std::span<const float> modulation;  // [rows, kAdaChunks, hidden] float32, the run's rows
  std::span<const Segment> segments;  // in order, covering [0, tokens)
  std::uint32_t scale_chunk{0};       // the chunk of the row that scales the normed values
  std::uint32_t shift_chunk{0};       // the chunk that shifts them
  float eps{0.0F};
};

class NormProvider {
 public:
  virtual ~NormProvider() = default;
  // Writes dst rows [seg.first, seg.first + seg.rows) from src, for every segment of the call.
  virtual Status modulate(const NormCall& call) = 0;
};

struct BlockInputs {
  std::uint32_t tokens{0};                // T
  std::span<const float> x;               // [T, hidden]; not read when `hidden` is set
  // The residual stream where it lives between the blocks of a forward: [T, hidden] in the block's activation type on the context's
  // device, owned by the caller. When set, the block reads its input from it and leaves its output in it (every operation is queued
  // on the context's stream and nothing is downloaded), `x` is not read and BlockResult::x stays empty.
  const host::Buffer* hidden{nullptr};
  // The time embedder's output for every distinct timestep of the sequence, [timesteps, time_dim]; the AdaLN rows are timesteps * 3.
  std::span<const float> time_embedding;
  // The modulation itself in place of the AdaLN linear: [rows, 6, hidden] float32, row i being the AdaLN row i of `segments` (its six
  // chunks in the order of kAdaChunks). When non-empty `time_embedding` is not read, and a block created without AdaLN weights takes
  // nothing else: the token refiner's blocks run with shift 0, scale 0 and gate 1, and a job's hoisted AdaLN tables come the same way.
  std::span<const float> modulation;
  std::span<const Segment> segments;      // in order, covering [0, T) exactly
  const RopeTables* rope{nullptr};        // for this sequence, in this block's activation type
  Attention attention{Attention::Dense};
  // Attention::Provided: the provider (not owned; must outlive the call) and the block's index in the transformer, which it is told.
  AttentionProvider* provider{nullptr};
  // Non-null for a block whose two modulated norms are mean-centred LayerNorm instead of RMS: the
  // provider replaces only those two operations (see NormProvider). Not owned; must outlive the run.
  NormProvider* norm_provider{nullptr};
  std::uint32_t layer{0};
  // The caller's cancel (not owned; must outlive the call). A block's whole queue is hundreds of milliseconds of device work that a cancel
  // can only wait for, so a run that was given one keeps its queue short and asks it where the queue is shortest: handed to the provider
  // (AttentionCall::cancel), which asks it once its scores have come to the host; and, after the device has finished the attention (the run
  // waits for it), asked between the attention and the feed-forward and again half way through the feed-forward (after waiting for the first
  // product and the activation). The waits leave the device idle for the few launches the host makes to queue what follows, and the values are
  // the same bit for bit. True ends the run with Errc::Cancelled; what was queued stays queued (nothing, at the two asks the run waits for),
  // the caller synchronizes (H3Transformer does), and the block can run again afterwards. A run without a cancel queues as far ahead as it
  // likes and never waits.
  const std::function<bool()>* cancel{nullptr};
};

class H3Block {
 public:
  // Uploads the block's weights (one layer at a time from `weights`) and builds its constant matrices. `activation` is F32 or BF16.
  // `with_adaln` false makes a block without the AdaLN linear (the token refiner's): `weights` is not asked for it, and every run
  // must bring BlockInputs::modulation. `with_gate` true adds the VSA gate layer (LinearSlot::Gate): `weights` is asked for it, and a run
  // whose provider wants_gate() gets the product in AttentionCall::gate.
  static Result<H3Block> create(host::Context& context, const BlockDims& dims, DType activation, BlockWeightSource& weights,
                                BlockOptions options = {}, bool with_adaln = true, bool with_gate = false);

  // Resident weight sets (TransformerOptions::resident_blocks): every model block's layers loaded once into their own
  // buffers, through the same birth and refill paths the streaming block runs. `use_resident(i)` swaps set i in - a
  // handle move, nothing queued on the device. What the device cannot hold comes back as the OutOfMemory error that
  // stopped the load, with the block left on its own born set (the streaming fallback stays whole).
  Status make_resident(std::uint32_t blocks,
                       const std::function<std::unique_ptr<BlockWeightSource>(std::uint32_t)>& source_for,
                       const std::function<bool()>& cancel);
  Status use_resident(std::uint32_t index);
  bool resident_ready() const noexcept;
  // Frees the run scratch (activations, attention scores, quantized inputs) after a synchronize;
  // the weight layers and resident sets stay. The next run rebuilds the scratch for its tokens.
  Status release_scratch();

  H3Block(H3Block&&) noexcept;
  H3Block& operator=(H3Block&&) noexcept;
  H3Block(const H3Block&) = delete;
  H3Block& operator=(const H3Block&) = delete;
  ~H3Block();

  const BlockDims& dims() const noexcept;
  DType activation() const noexcept;

  // Whether the backend behind `context` runs the fused attention (Attention::Flash: FLASH_ATTN on bfloat16) for heads of `head_dim` channels: the
  // DiT's are 128, the video VAE's 64 (ABI 1.17). Asked of the plugin by descriptor: no buffer, no device work. A block of another activation type
  // never runs Flash whatever this says; the caller asks for the type it will use.
  static bool flash_supported(const host::Context& context, std::uint32_t head_dim);

  // Replaces the weights of this block with another block's, in place: the device buffers are the ones create made, so a forward
  // streams its fifty blocks through one set of buffers and one set of scratch. Same checks as create (shapes, storage, whether a
  // layer has a bias); on a failure part of the new weights may already be in place, and the block must be reloaded before it runs
  // again. The context is synchronized first, because a resident run (BlockInputs::hidden) leaves its work queued and the upload
  // must not overtake it. The decode of the new weights comes after that wait, so it is not yet overlapped with the previous
  // block's compute (a source that decodes ahead on another thread would be the way to hide it).
  Status reload(BlockWeightSource& weights);
  // Attaches low-rank branches beside one layer (the unmerged LoRA path: the layer's product plus
  // factor * B (A x)). Empty factors clear them. The views stay valid only for the call; the
  // factors are copied to the device. Refuses a slot the block does not carry.
  Status set_adapters(LinearSlot slot, std::span<const LowRankFactors> factors);


  // Where the layers of the reloads so far were decoded: on the device (DEQUANT_INT8, the source's linear_quantized) or on the host
  // (linear_encoded). A reload takes the device path for every layer the source and the backend allow, unless ZETHUS_WEIGHT_DECODE=host
  // asks for the host (a diagnostic: the bytes on the device are the same either way, and the tests hold that); ZETHUS_WEIGHT_DECODE=device
  // makes a layer that cannot be decoded there an error instead of a fall back to the host.
  struct WeightDecodeCounts {
    std::uint64_t device_layers{0};
    std::uint64_t host_layers{0};
    // W8A8 layers (BlockOptions::int8_linear): the int8 rows and their scales went up as they are, and nothing is decoded, on the host or on
    // the device. Each is counted in device_layers too (it had no host decode), so int8_layers is the part of that count that needed no
    // DEQUANT_INT8 either.
    std::uint64_t int8_layers{0};
    // NVFP4 layers kept as codes for the 4-bit product (BlockOptions::nvfp4_compute): counted in device_layers too, and the part of that count that needed no
    // DEQUANT_NVFP4.
    std::uint64_t fp4_layers{0};
  };
  WeightDecodeCounts weight_decode_counts() const noexcept;

  // What the norm vectors' uploads have cost the host since the block was made, by the block's own clock (steady_clock; counted whatever the
  // backend, and only timed: nothing waits for them). A job that keeps its blocks reads it before and after and reports the difference.
  struct VectorStats {
    std::uint64_t uploads{0};              // upload calls that carried vectors: four per weight set when separate, one when packed
    std::uint64_t payload_bytes{0};        // the vectors' own bytes in them
    std::uint64_t pad_bytes{0};            // the zeroed alignment bytes after them (packed only)
    std::uint64_t source_ns{0};            // reading the four vectors from the source and checking their widths
    std::uint64_t pack_ns{0};              // writing them staged: into the pack buffer (packed) or into an encode buffer each (separate)
    std::uint64_t upload_ns{0};            // in the upload calls: the plugin's staging into its own memory, and the enqueue
    std::uint64_t staging_allocations{0};  // host buffers made to stage them: one for the block's life when packed, one per vector when separate
    std::uint64_t pack_buffer_bytes{0};    // the pack buffer's size (0 when separate)

    // Two readings of one block's counters and what lies between them: `since` is what was added after `earlier`, field by field and never
    // below zero; `add` folds another reading in (the parts of a stage).
    VectorStats since(const VectorStats& earlier) const noexcept {
      const auto grown = [](std::uint64_t now, std::uint64_t before) { return now >= before ? now - before : 0; };
      VectorStats added;
      added.uploads = grown(uploads, earlier.uploads);
      added.payload_bytes = grown(payload_bytes, earlier.payload_bytes);
      added.pad_bytes = grown(pad_bytes, earlier.pad_bytes);
      added.source_ns = grown(source_ns, earlier.source_ns);
      added.pack_ns = grown(pack_ns, earlier.pack_ns);
      added.upload_ns = grown(upload_ns, earlier.upload_ns);
      added.staging_allocations = grown(staging_allocations, earlier.staging_allocations);
      added.pack_buffer_bytes = pack_buffer_bytes;
      return added;
    }
    void add(const VectorStats& other) noexcept {
      uploads += other.uploads;
      payload_bytes += other.payload_bytes;
      pad_bytes += other.pad_bytes;
      source_ns += other.source_ns;
      pack_ns += other.pack_ns;
      upload_ns += other.upload_ns;
      staging_allocations += other.staging_allocations;
      pack_buffer_bytes = other.pack_buffer_bytes;
    }
  };
  VectorStats vector_stats() const noexcept;

  // The buffer the run reads the vector `slot` from (float32): an allocation of its own, or when packed the slot's view of the weight set's
  // range (is_view, base_offset: host::Buffer). For a diagnostic or a test that reads a vector back. It belongs to the set the block holds
  // at the time: make_resident and use_resident change which set that is.
  const host::Buffer& vector_buffer(VectorSlot slot) const;

  // Weight streaming that overlaps the compute (ABI 1.10). reload waits for the device and then moves the next block's weights while the
  // device idles; this moves them while the device still computes, into a second set of device buffers:
  //
  //   prefetch(source, after_mark)   queues the layers and vectors of `source` on the plugin's copy stream into the standby set and returns
  //                                  without waiting for the copy (the source is read before it returns, so it may be freed at once). The
  //                                  copy begins after the work `after_mark` stands for (Context::mark; 0 asks for no wait): the standby
  //                                  set is the one the block before the current one read, so the mark is the one taken after that run.
  //   activate_prefetched()          the next run uses the prefetched set: the compute stream waits for the copy (it does not block the
  //                                  host) and the two sets swap roles, so the set that just ran is the next prefetch's target.
  //
  // Only for a block whose every layer is a W8A8 layer (the weights go up as they lie in the checkpoint, nothing decodes): anything else
  // is Unsupported and the caller reloads. The first prefetch allocates the second set (about one block of device memory more). A
  // prefetch that finds one not yet activated replaces it (the copies are ordered, so the later block wins), and reload may be called at
  // any time: it synchronizes, which also ends a copy in flight, and touches the set the runs read, not the prefetched one. On an
  // error nothing is staged (has_prefetched is false) and the standby set holds part of the new block, which no run reads.
  // Every int8 layer's rows and scales and the four vectors are asked for and checked before the first copy is queued and before the
  // second set is made (can_prefetch says what the block's layers are, not what the source holds): a payload a refill would refuse is
  // refused here first, by the layer and with the refill's message, and nothing is staged. The NVFP4, 16-bit and W4A8 layers keep their
  // order (nothing checks them ahead).
  Status prefetch(BlockWeightSource& weights, std::uint64_t after_mark);
  Status activate_prefetched();
  bool has_prefetched() const noexcept;
  // Forgets a block that was staged and never activated. The caller waits for the context first: a copy still in flight ends there.
  void discard_prefetched() noexcept;
  // What the second set takes when the first prefetch makes it: the int8 layers' rows and scales and the vectors, measured on the
  // working set's buffers. 0 before the block has its layers.
  std::uint64_t standby_bytes() const noexcept;
  // Whether prefetch would take the block's layers: every layer it reloads is a W8A8 layer (the AdaLN layer not counted while it is skipped).
  // False is what prefetch says as Errc::Unsupported, asked without the attempt.
  bool can_prefetch() const noexcept;

  // The AdaLN layer is the largest of a block of the real checkpoint (260 of its 645 MB) and a step reads it with one to three rows of time
  // embedding, a product of a few hundred microseconds. It is also the one layer of the block that is not a W8A8 layer, so a block that carries
  // it reloads the layer every step and cannot stream ahead. What the AdaLN makes depends on the time embedding alone, and a job knows the time
  // embedding of every one of its steps before the first begins, so its products for all the steps are made once, while the weights are on the
  // device:
  //
  //   adaln_tables(embeddings)   for each entry (one step's time embedding, [rows, time_dim]) the modulation a run with it would make,
  //                              [rows * kModalities, kAdaChunks, hidden] float32: the shape of BlockInputs::modulation. The operations are
  //                              the run's own, in the shapes the run gives them, on the same weights, so the values are the run's bit for
  //                              bit. The block must hold its AdaLN weights (not skipped, made with AdaLN). The device is waited for.
  //   set_adaln_skipped(true)    from now on reload and prefetch leave the AdaLN layer alone (its device buffers keep what they hold) and
  //                              every run must bring BlockInputs::modulation, which it does with the tables above. false makes the next
  //                              reload read the layer again, and the caller reloads before running. Discards a prefetched block.
  Result<std::vector<std::vector<float>>> adaln_tables(std::span<const std::span<const float>> time_embeddings);
  void set_adaln_skipped(bool skipped) noexcept;
  bool adaln_skipped() const noexcept;

  // Runs the block on one sequence. With capture_stages the intermediate tensors come back too, in the order the engine golden lists
  // them ("adaln" as [6, rows, hidden], "n1", "qkv" as [T, 3 * inner], "qn", "kn", "qr", "kr", "probs" [heads, T, T] for the dense
  // attention only, "core", "attn_out", "x1", "n2", "fc1" as [T, 2 * ffn], "act", "mlp_out", "out"); each costs a synchronize and a
  // download, so this is for tests and bring-up.
  Result<BlockResult> run(const BlockInputs& inputs, bool capture_stages = false);

 private:
  struct Impl;
  explicit H3Block(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::h3
