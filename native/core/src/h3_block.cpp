#include "zethus/core/h3_block.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <optional>
#include <string_view>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {
namespace {

using host::BufferRef;
using ltx25::EncodedLinear;
using ltx25::LinearWeights;
using ltx25::detail::code;
using ltx25::detail::decode;
using ltx25::detail::encode;
using ltx25::detail::GemmShape;
using ltx25::detail::kAux;
using ltx25::detail::kAuxBytes;
using ltx25::detail::LinearDevice;
using ltx25::detail::StageOps;

// Where the six vectors sit inside one AdaLN row: the order the engine unpacks them in.
constexpr std::uint32_t kShiftMsa = 0, kScaleMsa = 1, kGateMsa = 2;
constexpr std::uint32_t kShiftMlp = 3, kScaleMlp = 4, kGateMlp = 5;

constexpr std::array<const char*, kLinearSlotCount> kLinearNames = {"adaln_proj.linear", "attn.qkv_proj", "attn.out_proj", "mlp.fc1",
                                                                    "mlp.fc2",           "attn.gate_proj"};
constexpr std::array<const char*, kVectorSlotCount> kVectorNames = {"norm1.weight", "norm2.weight", "attn.q_norm.weight",
                                                                    "attn.k_norm.weight"};

constexpr std::size_t index_of(LinearSlot s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(VectorSlot s) noexcept { return static_cast<std::size_t>(s); }

// What BlockOptions::nvfp4_compute Auto means where the environment variable does not say. Fp4 multiplies on the 4-bit units where the backend has them (ComfyUI's
// own recipe for these files: the activation is rounded to NVFP4 as well); Dequant keeps the 16-bit product, 4-bit weights against 16-bit activations, which
// the layers fall back to where the backend has no 4-bit units.
constexpr BlockOptions::Nvfp4Compute kAutoNvfp4Compute = BlockOptions::Nvfp4Compute::Fp4;

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

LayerShape expected_shape(LinearSlot slot, const BlockDims& d) {
  switch (slot) {
    case LinearSlot::Adaln: return {kAdaChunks * kModalities * d.hidden, d.time_dim};
    case LinearSlot::Qkv: return {3 * d.inner(), d.hidden};
    case LinearSlot::Out: return {d.hidden, d.inner()};
    case LinearSlot::Fc1: return {2 * d.ffn, d.hidden};
    case LinearSlot::Fc2: return {d.hidden, d.ffn};
    case LinearSlot::Gate: return {d.inner(), d.hidden};
  }
  return {0, 0};
}

std::uint32_t vector_width(VectorSlot slot, const BlockDims& d) noexcept {
  return slot == VectorSlot::QNorm || slot == VectorSlot::KNorm ? d.head_dim : d.hidden;
}

std::uint64_t round_up(std::uint64_t value, std::uint64_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// float32 values stored as `type` in a new buffer.
Result<host::Buffer> upload_values(host::Context& ctx, DType type, std::span<const float> values) {
  const std::vector<std::byte> bytes = encode(type, values);
  Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(bytes.size(), 16));
  if (!buffer) return std::move(buffer).take_error();
  if (Status s = ctx.upload(buffer.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
  return buffer;
}

#define ZB_TRY(stage, expr)                                                            \
  do {                                                                                 \
    ::zethus::Status zb_status = (expr);                                               \
    if (!zb_status.ok()) return stage_error((stage), std::move(zb_status).take_error()); \
  } while (false)

// A run that was given a way to be cancelled (BlockInputs::cancel) keeps what it has queued behind the host short: it waits for the device where
// the queue would otherwise hold a feed-forward or more, and asks there. A run without one queues as far ahead as it likes.
bool bounded(const BlockInputs& in) noexcept { return in.cancel != nullptr && static_cast<bool>(*in.cancel); }

}  // namespace

constexpr std::uint32_t kNoResidentSet = 0xFFFFFFFFu;  // no resident set is swapped into `linears` (h3_transformer.cpp names it kNone)

const char* linear_slot_name(LinearSlot slot) noexcept {
  const auto index = index_of(slot);
  return index < kLinearNames.size() ? kLinearNames[index] : "?";
}

const char* vector_slot_name(VectorSlot slot) noexcept {
  const auto index = index_of(slot);
  return index < kVectorNames.size() ? kVectorNames[index] : "?";
}

VectorLayout packed_vector_layout(const BlockDims& dims) noexcept {
  VectorLayout layout;
  std::uint64_t at = 0;
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const std::uint64_t bytes = static_cast<std::uint64_t>(vector_width(static_cast<VectorSlot>(i), dims)) * kAuxBytes;
    layout.offset[i] = at;
    layout.bytes[i] = bytes;
    layout.payload_bytes += bytes;
    at = round_up(at + bytes, kVectorAlign);
  }
  layout.range_bytes = at;
  return layout;
}

Status pack_vectors(const VectorLayout& layout, const std::array<std::span<const float>, kVectorSlotCount>& values, std::span<std::byte> out) {
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    if (static_cast<std::uint64_t>(values[i].size()) * kAuxBytes != layout.bytes[i]) {
      return make_error(Errc::InvalidArgument, strf("vector '%s' has %llu values, the layout has %llu", vector_slot_name(static_cast<VectorSlot>(i)),
                                                    static_cast<unsigned long long>(values[i].size()),
                                                    static_cast<unsigned long long>(layout.bytes[i] / kAuxBytes)));
    }
  }
  if (out.size() < layout.range_bytes) {
    return make_error(Errc::InvalidArgument, strf("the four vectors' range is %llu bytes and the buffer holds %llu",
                                                  static_cast<unsigned long long>(layout.range_bytes), static_cast<unsigned long long>(out.size())));
  }
  std::fill_n(out.begin(), static_cast<std::ptrdiff_t>(layout.range_bytes), std::byte{0});  // the padding: a vector's bytes are all written below
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    std::memcpy(out.data() + layout.offset[i], values[i].data(), static_cast<std::size_t>(layout.bytes[i]));
  }
  return {};
}

// ------------------------------------------------------------------------------------------ weight sources

Result<ltx25::EncodedLinear> BlockWeightSource::linear_encoded(LinearSlot slot, DType storage) {
  Result<LinearWeights> layer = linear(slot);
  if (!layer) return std::move(layer).take_error();
  return ltx25::encode_linear_weights(layer.value(), storage);
}

CheckpointBlockSource::CheckpointBlockSource(const SafetensorsFile& file, std::uint32_t block_index)
    : file_(file), prefix_("blocks." + std::to_string(block_index) + ".") {}

CheckpointBlockSource::CheckpointBlockSource(const SafetensorsFile& file, std::string key_prefix)
    : file_(file), prefix_(std::move(key_prefix)) {}

Result<LinearWeights> CheckpointBlockSource::linear(LinearSlot slot) {
  return ltx25::read_linear(file_, prefix_ + linear_slot_name(slot));
}

Result<EncodedLinear> CheckpointBlockSource::linear_encoded(LinearSlot slot, DType storage) {
  return ltx25::read_linear_encoded(file_, prefix_ + linear_slot_name(slot), storage);
}

Result<ltx25::QuantizedLinear> BlockWeightSource::linear_quantized(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<ltx25::QuantizedLinear> CheckpointBlockSource::linear_quantized(LinearSlot slot) {
  return ltx25::read_linear_quantized(file_, prefix_ + linear_slot_name(slot));
}

Result<ltx25::Nvfp4Linear> BlockWeightSource::linear_nvfp4(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<ltx25::Nvfp4Linear> CheckpointBlockSource::linear_nvfp4(LinearSlot slot) {
  return ltx25::read_linear_nvfp4(file_, prefix_ + linear_slot_name(slot));
}

Result<ltx25::W4a8Linear> BlockWeightSource::linear_w4a8(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<ltx25::W4a8Linear> CheckpointBlockSource::linear_w4a8(LinearSlot slot) {
  return ltx25::read_linear_w4a8(file_, prefix_ + linear_slot_name(slot));
}

Result<std::vector<float>> CheckpointBlockSource::vector(VectorSlot slot) {
  return ltx25::read_vector(file_, prefix_ + vector_slot_name(slot));
}

// ---------------------------------------------------------------------------------------------- RoPE tables

struct RopeTables::Impl {
  std::uint32_t tokens{0};
  std::uint32_t pairs{0};
  std::uint32_t inner{0};
  DType act{DType::F32};
  bool interleaved{false};  // adjacent channel pairs (Qwen21/Krea) rather than the split halves of H3
  std::optional<host::Buffer> cos_ext;  // [tokens, inner]: the token's cos of angle i at channels i and i + pairs of every head, 1 elsewhere
  std::optional<host::Buffer> sin_ext;  // the same for sin, 0 elsewhere
  std::optional<host::Buffer> swap;     // [head_dim, head_dim]: x . swap puts -x[i + pairs] at channel i and x[i] at channel i + pairs, 0 elsewhere
  // ABI 1.11's HEAD_ROPE reads the angles themselves, [tokens, pairs] in the activation type: the same roundings of the same floats as the
  // expanded tables hold, in pairs / inner of their bytes (the expanded ones are [tokens, inner] each).
  std::optional<host::Buffer> cos_compact, sin_compact;
};

RopeTables::RopeTables(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RopeTables::RopeTables(RopeTables&&) noexcept = default;
RopeTables& RopeTables::operator=(RopeTables&&) noexcept = default;
RopeTables::~RopeTables() = default;

std::uint32_t RopeTables::tokens() const noexcept { return impl_->tokens; }
DType RopeTables::activation() const noexcept { return impl_->act; }
const RopeTables::Impl& RopeTables::state() const noexcept { return *impl_; }

Result<RopeLayout> build_rope_layout(const BlockDims& dims, std::uint32_t tokens, std::span<const float> cos,
                                     std::span<const float> sin, RopeMode mode) {
  if (tokens == 0 || dims.rope_pairs == 0 || dims.head_dim == 0 || dims.heads == 0) {
    return make_error(Errc::InvalidArgument, "H3 RoPE tables: tokens, rope_pairs, heads and head_dim must be non-zero");
  }
  if (2ull * dims.rope_pairs > dims.head_dim) {
    return make_error(Errc::InvalidArgument, strf("H3 RoPE tables: %u rotated pairs need %u channels, a head has %u", dims.rope_pairs,
                                                  2 * dims.rope_pairs, dims.head_dim));
  }
  const std::uint64_t angles = static_cast<std::uint64_t>(tokens) * dims.rope_pairs;
  if (cos.size() != angles || sin.size() != angles) {
    return make_error(Errc::InvalidArgument, strf("H3 RoPE tables: cos and sin need %llu values each (got %zu and %zu)",
                                                   static_cast<unsigned long long>(angles), cos.size(), sin.size()));
  }
  const std::uint64_t inner = dims.inner();
  const std::uint64_t d = dims.head_dim, p = dims.rope_pairs;
  RopeLayout layout;
  layout.cos_ext.assign(static_cast<std::size_t>(tokens * inner), 1.0F);
  layout.sin_ext.assign(static_cast<std::size_t>(tokens * inner), 0.0F);
  // x * swap puts the partner of every rotated channel at that channel, with the sign the complex
  // product needs: (a + bi)(c + si) = (a c - b s) + i (a s + b c). Only the partner's index changes
  // between the two conventions; the three operations consuming the tables are identical.
  layout.swap.assign(static_cast<std::size_t>(d * d), 0.0F);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t h = 0; h < dims.heads; ++h) {
      const std::uint64_t base = t * inner + h * d;
      for (std::uint64_t i = 0; i < p; ++i) {
        const float cv = cos[static_cast<std::size_t>(t * p + i)], sv = sin[static_cast<std::size_t>(t * p + i)];
        const std::uint64_t a = mode == RopeMode::Interleaved ? 2 * i : i;
        const std::uint64_t b = mode == RopeMode::Interleaved ? 2 * i + 1 : i + p;
        layout.cos_ext[static_cast<std::size_t>(base + a)] = cv;
        layout.cos_ext[static_cast<std::size_t>(base + b)] = cv;
        layout.sin_ext[static_cast<std::size_t>(base + a)] = sv;
        layout.sin_ext[static_cast<std::size_t>(base + b)] = sv;
      }
    }
  }
  for (std::uint64_t i = 0; i < p; ++i) {
    const std::uint64_t a = mode == RopeMode::Interleaved ? 2 * i : i;
    const std::uint64_t b = mode == RopeMode::Interleaved ? 2 * i + 1 : i + p;
    layout.swap[static_cast<std::size_t>(b * d + a)] = -1.0F;  // channel b receives -x[a]
    layout.swap[static_cast<std::size_t>(a * d + b)] = 1.0F;   // channel a receives x[b]
  }
  return layout;
}

Result<RopeTables> RopeTables::create(host::Context& context, const BlockDims& dims, DType activation, std::uint32_t tokens,
                                      std::span<const float> cos, std::span<const float> sin, RopeMode mode) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("H3 RoPE tables: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  Result<RopeLayout> layout = build_rope_layout(dims, tokens, cos, sin, mode);
  if (!layout) return std::move(layout).take_error();

  auto impl = std::make_unique<Impl>();
  impl->tokens = tokens;
  impl->pairs = dims.rope_pairs;
  impl->inner = dims.inner();
  impl->act = activation;
  impl->interleaved = mode == RopeMode::Interleaved;
  struct Item {
    std::optional<host::Buffer>* slot;
    const std::vector<float>* values;
  };
  const std::vector<float> compact_cos(cos.begin(), cos.end()), compact_sin(sin.begin(), sin.end());
  const Item items[] = {{&impl->cos_ext, &layout->cos_ext}, {&impl->sin_ext, &layout->sin_ext}, {&impl->swap, &layout->swap}, {&impl->cos_compact, &compact_cos}, {&impl->sin_compact, &compact_sin}};
  for (const Item& item : items) {
    Result<host::Buffer> buffer = upload_values(context, activation, *item.values);
    if (!buffer) {
      Error e = std::move(buffer).take_error();
      e.message = "H3 RoPE tables: " + e.message;
      return e;
    }
    item.slot->emplace(std::move(buffer).value());
  }
  return RopeTables(std::move(impl));
}

// ======================================================================================================= Impl

// The four norm vectors of one weight set: what the run reads, by VectorSlot. Separate (BlockOptions::vector_upload), every block's default:
// four allocations. Packed: one allocation (the arena) the four are views of, and `range`, a view of the whole of it, which is what an upload
// writes. A weight set is one VectorSet - the working set, the standby set, each resident set - and the active and the standby vectors are
// never views of one allocation: a plugin tracks an asynchronous upload's ownership by buffer (the shared kit refuses a copy into a buffer
// that work queued after its mark still reads, and a run reading the active views would be that work).
struct VectorSet {
  std::vector<host::Buffer> slot;     // by VectorSlot, float32
  std::optional<host::Arena> arena;   // packed: the one allocation
  std::optional<host::Buffer> range;  // packed: the whole allocation, for the uploads alone
};

using Vectors = std::array<std::vector<float>, kVectorSlotCount>;

struct H3Block::Impl : StageOps {
  Impl(host::Context& context, const BlockDims& block_dims, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), block_dims.heads, block_dims.head_dim, block_dims.norm_eps, "H3 block"),
        dims(block_dims),
        vector_layout(packed_vector_layout(block_dims)) {}

  BlockDims dims;
  std::vector<std::optional<LinearDevice>> linears;  // by LinearSlot; the AdaLN slot is empty in a block made without AdaLN, the gate slot without a gate
  // The four norm vectors of the working weight set (VectorSet), and how they go up: decided at create (BlockOptions::vector_upload). Packed,
  // the one pack buffer is made here with the block and every upload writes the range from it.
  VectorSet vectors;
  VectorLayout vector_layout{};
  bool packed_vectors{false};
  std::vector<std::byte> pack_bytes_;
  H3Block::VectorStats vector_stats_;
  bool adaln{true};
  // H3Block::set_adaln_skipped: reload and prefetch leave the AdaLN layer's buffers as they are, and a run takes its modulation from the caller
  bool adaln_skipped{false};
  // A reload that skipped the AdaLN layer left in its buffers the weights of some earlier block (until a reload that reads it): the layer is not
  // to be applied, and no table is to be made from it
  bool adaln_stale{false};
  bool gated{false};       // the block has the gate layer (and the scratch for its product)
  bool gate_ready{false};  // this run's gate product is in scratch.gate (the provider wants it)
  bool fused_head_rope{false};  // q and k's norm and RoPE are one HEAD_ROPE each (ABI 1.11), decided at create (BlockOptions::head_rope)
  // fc1's two int32 products and the SwiGLU over them are one SWIGLU_ACC (ABI 1.12): decided at create (BlockOptions::swiglu_acc); it applies to
  // a run that does not capture stages, when the fc1 layer is W8A8 (the second int32 scratch exists only then)
  bool fused_swiglu{false};
  // What the current run works on: the residual stream (the caller's `hidden`, or scratch.x) and how many AdaLN rows the run has.
  const host::Buffer* stream{nullptr};
  std::uint64_t ada_rows{0};

  struct Scratch {
    std::uint32_t tokens{0};
    std::uint32_t temb_rows{0};
    std::optional<host::Buffer> x, n, q, k, v, sw, core, delta, g, u, ada, temb, gate;
  } scratch;
  struct DenseScratch {
    std::uint32_t tokens{0};
    std::optional<host::Buffer> qh, kh, vh, ctxh, scores, probs, fused_branch;
  } dense;
  struct FlashScratch {
    std::uint32_t tokens{0};
    std::optional<host::Buffer> vt;
  } flash;

  std::vector<Segment> segments;

  const LinearDevice& layer(LinearSlot s) const { return *linears[index_of(s)]; }
  const host::Buffer& vec(VectorSlot s) const { return vectors.slot[index_of(s)]; }

  // ---- operations the plugin ABI has no name for, and the ones with a flag the shared StageOps does not carry
  // dst = rms_norm(src) * norm * (1 + scale) + shift for every Segment, with the AdaLN row's chunks `scale_chunk` and `shift_chunk`.
  Status modulate_segments(const host::Buffer& src, const host::Buffer& dst, VectorSlot norm, std::uint32_t scale_chunk, std::uint32_t shift_chunk);
  // The run's norm: the block's own RMS norm, or the caller's provider when one was supplied (a
  // mean-centred LayerNorm the plugin ABI cannot form, e.g. Qwen-Image-2.1's img_norm1/img_norm2).
  Status set_adapters(LinearSlot slot, std::span<const LowRankFactors> factors);
  Status modulate_or_delegate(const BlockInputs& in, const host::Buffer& src, const host::Buffer& dst, VectorSlot norm,
                              std::uint32_t scale_chunk, std::uint32_t shift_chunk);
  // x = x + a * gate for every Segment, with the AdaLN row's chunk `gate_chunk`.
  Status gated_residual_segments(const host::Buffer& x, const host::Buffer& a, std::uint32_t gate_chunk);
  Status silu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols);
  Status multiply(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols);  // x = x * a
  Status accumulate(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols);  // x = x + a
  Status heads_merge(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens);
  // Split-half RoPE of the first 2 * pairs channels of every head of `t` ([tokens, inner], in place), through `sw` as scratch.
  Status apply_rope(const host::Buffer& t, const RopeTables::Impl& rope, std::uint64_t tokens);
  // q, k, v = three row blocks of the qkv layer applied to the rotated `input`.
  // One row block of a layer's weight against `input`, with the matching slice of the layer's bias when it has one: the products of the qkv layer
  // (q, k, v) and of fc1 (gate, value) are separate GEMMs over the layer's row blocks, which `linear` cannot make for them.
  Status part_product(const LinearDevice& layer, const GemmShape& g, const BufferRef& input, std::uint64_t first_row, const host::Buffer& out);
  Status project_qkv(const BufferRef& input, std::uint64_t tokens);
  Status apply_fused_branches(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows,
                              const host::Buffer* outputs[], std::uint32_t parts, std::uint32_t width);
  // gate and value halves of fc1 applied to the rotated `input`.
  Status project_fc1(const BufferRef& input, std::uint64_t tokens);

  Result<std::vector<float>> fetch(const host::Buffer& buffer, std::uint64_t elements, DType type);

  Status ensure_scratch(std::uint32_t tokens, std::uint32_t temb_rows);
  Status release_scratch();
  Status ensure_dense(std::uint32_t tokens);
  Status ensure_flash(std::uint32_t tokens);
  Status dense_attention(std::uint64_t tokens, std::vector<BlockStage>* capture);
  Status flash_attention(std::uint64_t tokens);
  Status provided_attention(const BlockInputs& in);

  Status prepare(const BlockInputs& in);
  Status begin(const BlockInputs& in);
  Status attention_phase(const BlockInputs& in, bool capture, BlockResult& result);
  Status feed_forward_phase(const BlockInputs& in, bool capture, BlockResult& result);
  Status finish(const BlockInputs& in, bool capture, BlockResult& result);
  Result<BlockResult> run(const BlockInputs& in, bool capture);
  Status reload(BlockWeightSource& weights);
  Status make_resident(std::uint32_t blocks,
                       const std::function<std::unique_ptr<BlockWeightSource>(std::uint32_t)>& source_for,
                       const std::function<bool()>& cancel);
  Status use_resident(std::uint32_t index);
  bool resident_ready() const noexcept;
  Result<LinearDevice> allocate_like(const LinearDevice& like, const std::string& what);

  // A weight set's vectors with nothing in them yet: four buffers, or (packed) one allocation with the four views and the whole-range view
  // carved from it. `what` names the set in a refusal.
  Result<VectorSet> make_vector_set(const std::string& what) const;
  // The four vectors of `weights`, each read and checked against the block's widths: an error names the vector, and comes before any is written.
  Result<Vectors> fetch_vectors(BlockWeightSource& weights);
  // every int8 layer's payload checked, then the four vectors read and checked (what upload_vectors is given for a prefetch)
  Result<Vectors> check_prefetch(BlockWeightSource& weights);
  std::uint64_t second_set_bytes() const noexcept;
  // The vectors of `weights` into `set`: four uploads when separate, one of the packed range when packed; on the copy stream after
  // `after_mark` when `async` (the rule of upload_into_async), synchronously otherwise. Timed into vector_stats_.
  Status upload_vectors(VectorSet& set, BlockWeightSource& weights, bool async, std::uint64_t after_mark);
  Status upload_vectors(VectorSet& set, const Vectors& values, bool async, std::uint64_t after_mark);  // values already read and checked

  // Weight streaming that overlaps the compute (H3Block::prefetch): a second set of the layers' and vectors' buffers, written on the plugin's
  // copy stream while `linears` and `vectors` are read by the run, and swapped in by activate_prefetched.
  // Resident weight sets (TransformerOptions::resident_blocks via H3Block::make_resident): every model block's layers
  // and vectors, loaded once through the same birth and refill paths the streaming block runs. `use_resident` swaps a
  // set in - a handle move per slot, nothing queued on the device - and the run reads it. The scratch stays the one the
  // streaming block has: the blocks run one at a time, so fifty scratch sets (some nine gigabytes on the image models)
  // would only push the card's dedicated reading into the spill guard's verdict.
  std::vector<std::vector<std::optional<LinearDevice>>> resident_sets_;  // by block index, then LinearSlot
  std::vector<VectorSet> resident_vectors_;                                 // by block index
  std::uint32_t resident_set_{kNoResidentSet};                                    // the set currently swapped into `linears`
  std::vector<std::optional<LinearDevice>> standby_linears;  // by LinearSlot, like `linears`; empty until the first prefetch
  VectorSet standby_vectors;                                  // empty until the first prefetch
  bool standby_ready{false};                                  // a prefetch's uploads are queued and the set has not been activated
  // An NVFP4 model (some layer of the block was decoded from NVFP4 codes by the device): its layers that are not W8A8 layers stream ahead too, through
  // the layer's own standby (StageOps::prefetch_nvfp4_layer for the 4-bit layers, prefetch_layer for the 16-bit ones that sit beside them), and the
  // activation decodes them on the compute stream. The raw codes wait in standby buffers that the decode reads, so the copies that refill them wait
  // for `activation_mark`, the mark taken after the last activation's decodes were queued (and not only for the one the caller gives, which is the
  // mark after the run before).
  bool nvfp4_model{false};
  std::uint64_t activation_mark{0};
  // The layers an NVFP4 checkpoint stores are kept as codes and multiplied on the card's 4-bit units (BlockOptions::nvfp4_compute, ABI 1.19), decided at
  // create where the backend has them; fp4_slot says which layers of a block it takes (the others, and a layer a block brings in 16 bits, are multiplied as
  // decoded weights, one layer at a time).
  // `fp4_wanted`: the option (or its default) is the 4-bit product, so a layer stored as NVFP4 is looked at; `fp4_asked`: the option said so explicitly, so a
  // backend without the units is an error; `fp4_mode`: the first NVFP4 layer was found and the backend's probe passed. A model that is not NVFP4 never probes.
  bool fp4_wanted{false};
  bool fp4_asked{false};
  bool fp4_probed{false};
  bool fp4_mode{false};
  bool fp4_slot(LinearSlot slot, const LayerShape& shape) const;
  Status prefetch(BlockWeightSource& weights, std::uint64_t after_mark);
  Status activate_prefetched();
  // The first layer a prefetch would have to refuse: one that is not a W8A8 layer (the AdaLN layer is passed over while it is skipped).
  std::optional<LinearSlot> unstreamable_layer() const;
  // The layers asked about a block's kinds: the working set's, or the table's first while none is swapped in.
  const std::vector<std::optional<LinearDevice>>& asked_layers() const noexcept;
  // Whether prefetch and activate_prefetched leave the layer in slot `i` where it is: the AdaLN layer, while it is skipped.
  bool adaln_left_alone(std::size_t i) const noexcept { return adaln_skipped && i == index_of(LinearSlot::Adaln); }
  // Some layer of the block holds int8 rows that were formed on the device from W4A8 indices (ABI 1.20): its decodes read the resident cache's arenas and the shared scratches, and
  // the copies of the next prefetch into them wait for `activation_mark` as an NVFP4 model's do.
  bool any_w4a8() const noexcept {
    for (const std::optional<LinearDevice>& layer : linears) {
      if (layer && layer->w4a8) return true;
    }
    return false;
  }

  // H3Block::adaln_tables: silu of a time embedding, rounded to the activation type, and then the AdaLN linear into `out` (float32). The run's
  // own AdaLN is this, on the run's scratch; the tables are this, on scratch of their own (grown to the largest embedding asked for).
  static std::vector<float> activated_time_embedding(std::span<const float> time_embedding);
  Status adaln_product(std::span<const float> activated, const host::Buffer& temb, const host::Buffer& out, std::uint64_t rows);
  struct AdalnScratch {
    std::uint64_t rows{0};
    std::optional<host::Buffer> temb, ada;
  } adaln_scratch;
  Result<std::vector<std::vector<float>>> adaln_tables(std::span<const std::span<const float>> time_embeddings);

  // Where the layers of the reloads were decoded (H3Block::weight_decode_counts).
  H3Block::WeightDecodeCounts decoded;
};

bool H3Block::Impl::fp4_slot(LinearSlot slot, const LayerShape& shape) const {
  if (!fp4_mode) return false;
  // qkv is applied in three row blocks of `inner` rows and fc1 in two of `ffn`; the others whole
  std::uint64_t part = shape.out;
  if (slot == LinearSlot::Qkv) part = shape.out / 3;
  if (slot == LinearSlot::Fc1) part = shape.out / 2;
  return fp4_shape_ok(shape.out, shape.in, part);
}

Status H3Block::Impl::modulate_segments(const host::Buffer& src, const host::Buffer& dst, VectorSlot norm, std::uint32_t scale_chunk,
                                        std::uint32_t shift_chunk) {
  rotation.valid = false;
  const std::uint64_t D = dims.hidden;
  for (const Segment& seg : segments) {
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, seg.rows, D);
    d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT;
    d.aux_dtype = code(kAux);
    d.eps = static_cast<double>(norm_eps);
    const std::uint64_t at = static_cast<std::uint64_t>(seg.first) * D * act_bytes();
    const std::uint64_t base = static_cast<std::uint64_t>(seg.row) * kAdaChunks;
    if (Status s = run_op(d, {{&src, at},
                              {&dst, at},
                              {&vec(norm), 0},
                              {&*scratch.ada, (base + scale_chunk) * D * kAuxBytes},
                              {&*scratch.ada, (base + shift_chunk) * D * kAuxBytes}});
        !s.ok()) {
      return s;
    }
  }
  return {};
}

Status H3Block::Impl::modulate_or_delegate(const BlockInputs& in, const host::Buffer& src, const host::Buffer& dst, VectorSlot norm,
                                            std::uint32_t scale_chunk, std::uint32_t shift_chunk) {
  if (in.norm_provider == nullptr) return modulate_segments(src, dst, norm, scale_chunk, shift_chunk);
  rotation.valid = false;  // custom modulation overwrites dst; any cached ConvRot transform of it is stale
  NormCall call;
  call.context = ctx;
  call.activation = act;
  call.tokens = static_cast<std::uint32_t>(in.tokens);
  call.hidden = dims.hidden;
  call.src = &src;
  call.dst = &dst;
  call.modulation = in.modulation;
  call.segments = in.segments;
  call.scale_chunk = scale_chunk;
  call.shift_chunk = shift_chunk;
  call.eps = norm_eps;
  return in.norm_provider->modulate(call);
}

Status H3Block::Impl::gated_residual_segments(const host::Buffer& x, const host::Buffer& a, std::uint32_t gate_chunk) {
  for (const Segment& seg : segments) {
    if (Status s = gated_residual(x, a, seg.first, seg.rows, dims.hidden, *scratch.ada, static_cast<std::uint64_t>(seg.row) * kAdaChunks + gate_chunk);
        !s.ok()) {
      return s;
    }
  }
  return {};
}

Status H3Block::Impl::silu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
  d.flags = ZETHUS_ROWNORM_SILU;
  return run_op(d, {{&x, 0}, {&x, 0}});
}

Status H3Block::Impl::multiply(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols) {
  rotation.valid = false;
  const zethus_op_desc d = op_desc(ZETHUS_OP_MUL, act, rows, cols);
  return run_op(d, {{&x, 0}, {&a, 0}, {&x, 0}});
}

Status H3Block::Impl::accumulate(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols) {
  rotation.valid = false;
  const zethus_op_desc d = op_desc(ZETHUS_OP_ADD, act, rows, cols);
  return run_op(d, {{&x, 0}, {&a, 0}, {&x, 0}});
}

Status H3Block::Impl::heads_merge(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
  d.heads = heads;
  d.head_dim = head_dim;
  return run_op(d, {{&x, 0}, {&y, 0}});
}

Status H3Block::Impl::apply_rope(const host::Buffer& t, const RopeTables::Impl& rope, std::uint64_t tokens) {
  const std::uint64_t in = inner();
  // sw = t . swap, over every head's row of head_dim channels: the rotated halves exchanged, one of them negated
  GemmShape g;
  g.m = static_cast<std::int64_t>(tokens * heads);
  g.n = head_dim;
  g.k = head_dim;
  g.a = g.b = g.c = act;
  g.lda = g.ldb = g.ldc = head_dim;
  if (Status s = gemm(g, {&t, 0}, {&*rope.swap, 0}, {&*scratch.sw, 0}); !s.ok()) return s;
  // t = t * cos + sw * sin: a * cos - b * sin and b * cos + a * sin on the rotated channels, t itself on the others
  if (Status s = multiply(t, *rope.cos_ext, tokens, in); !s.ok()) return s;
  if (Status s = multiply(*scratch.sw, *rope.sin_ext, tokens, in); !s.ok()) return s;
  return accumulate(t, *scratch.sw, tokens, in);
}

// What `linear` does for a whole layer, for the row block that starts at `first_row` of one: a narrow product sums its bias slice in before its one
// rounding (the bias lies in the activation type as well, and a column of ones times the slice fills the output the product then accumulates onto),
// a float32 one adds the slice afterwards. A layer without a bias is the plain GEMM it always was. (The DiT's layers have no bias; the video VAE's all do.)
Status H3Block::Impl::part_product(const LinearDevice& layer, const GemmShape& g, const BufferRef& input, std::uint64_t first_row, const host::Buffer& out) {
  const BufferRef weight{&layer.weight, first_row * layer.in * act_bytes()};
  if (!layer.bias) return gemm(g, input, weight, {&out, 0});
  if (act != DType::F32) {
    if (!layer.bias_act) return make_error(Errc::Internal, "H3 block: a biased layer of a narrow block was uploaded without its bias in the activation type");
    if (Status s = ensure_ones(static_cast<std::uint64_t>(g.m)); !s.ok()) return s;
    GemmShape fill;
    fill.m = g.m;
    fill.n = g.n;
    fill.k = 1;
    fill.a = fill.b = fill.c = g.c;
    fill.lda = 1;
    fill.ldb = g.n;
    fill.ldc = g.ldc;
    if (Status s = gemm(fill, {&*ones, 0}, {&*layer.bias_act, first_row * act_bytes()}, {&out, 0}); !s.ok()) return s;
    GemmShape product = g;
    product.beta = 1.0;
    return gemm(product, input, weight, {&out, 0});
  }
  if (Status s = gemm(g, input, weight, {&out, 0}); !s.ok()) return s;
  zethus_op_desc d = op_desc(ZETHUS_OP_BIAS_ADD, act, static_cast<std::uint64_t>(g.m), static_cast<std::uint64_t>(g.n));
  d.aux_dtype = code(kAux);
  return run_op(d, {{&out, 0}, {&out, 0}, {&*layer.bias, first_row * sizeof(float)}});
}

Status H3Block::Impl::apply_fused_branches(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows,
                                            const host::Buffer* outputs[], std::uint32_t parts, std::uint32_t width) {
  if (layer.branches.empty()) return {};
  const std::uint64_t total = static_cast<std::uint64_t>(parts) * width;
  const std::uint64_t bytes = rows * total * act_bytes();
  if (!dense.fused_branch || dense.fused_branch->size_bytes() < bytes) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    Result<host::Buffer> made = ctx->allocate(std::max<std::uint64_t>(bytes, 16));
    if (!made) return std::move(made).take_error();
    dense.fused_branch.emplace(std::move(made).value());
  }
  host::Buffer& fused = *dense.fused_branch;
  // Part-major: part p's [rows, width] block starts at element p*rows*width (add_branches_written's
  // `parts`), so the flat offset below reaches it. A row-major buffer would put part p of row r at
  // r*parts*width + p*width and the add would land on the wrong tokens.
  if (Status s = add_branches_written(layer, src, rows, fused, act, parts); !s.ok()) return s;
  for (std::uint32_t part = 0; part < parts; ++part) {
    const zethus_op_desc add = op_desc(ZETHUS_OP_ADD, act, rows, width);
    if (Status s = run_op(add, {{outputs[part], 0}, {&fused, static_cast<std::uint64_t>(part) * rows * width * act_bytes()}, {outputs[part], 0}});
        !s.ok()) {
      return s;
    }
  }
  return {};
}

Status H3Block::Impl::project_qkv(const BufferRef& input, std::uint64_t tokens) {
  const std::uint64_t in = inner(), D = dims.hidden;
  const LinearDevice& qkv = layer(LinearSlot::Qkv);
  const host::Buffer* outputs[3] = {&*scratch.q, &*scratch.k, &*scratch.v};
  if (qkv.int8) {
    // W8A8: the three row blocks of the weight (and of its scales), each its own int8 product and its own epilogue
    for (std::uint64_t part = 0; part < 3; ++part) {
      if (Status s = int8_product(qkv, input, tokens, part * in, in, {outputs[part], 0}, act); !s.ok()) return s;
    }
    return apply_fused_branches(qkv, *scratch.n, tokens, outputs, 3, static_cast<std::uint32_t>(in));
  }
  if (qkv.fp4.active) {
    // NVFP4 codes: the normalised input is rounded to NVFP4 once and the three row blocks of the layer are one 4-bit product each
    if (Status s = fp4_quantize(qkv, input, tokens); !s.ok()) return s;
    for (std::uint64_t part = 0; part < 3; ++part) {
      if (Status s = fp4_part(qkv, input, tokens, part * in, in, {outputs[part], 0}, act); !s.ok()) return s;
    }
    return apply_fused_branches(qkv, *scratch.n, tokens, outputs, 3, static_cast<std::uint32_t>(in));
  }
  GemmShape g;
  g.m = static_cast<std::int64_t>(tokens);
  g.n = static_cast<std::int64_t>(in);
  g.k = static_cast<std::int64_t>(D);
  g.trans_b = true;
  g.a = g.b = g.c = act;
  g.lda = g.ldb = static_cast<std::int64_t>(D);
  g.ldc = static_cast<std::int64_t>(in);
  for (std::uint64_t part = 0; part < 3; ++part) {
    if (Status s = part_product(qkv, g, input, part * in, *outputs[part]); !s.ok()) return s;
  }
  return apply_fused_branches(qkv, *scratch.n, tokens, outputs, 3, static_cast<std::uint32_t>(in));
}

Status H3Block::Impl::project_fc1(const BufferRef& input, std::uint64_t tokens) {
  const std::uint64_t F = dims.ffn, D = dims.hidden;
  const LinearDevice& fc1 = layer(LinearSlot::Fc1);
  const host::Buffer* outputs[2] = {&*scratch.g, &*scratch.u};
  if (fc1.int8) {
    for (std::uint64_t part = 0; part < 2; ++part) {
      if (Status s = int8_product(fc1, input, tokens, part * F, F, {outputs[part], 0}, act); !s.ok()) return s;
    }
    return apply_fused_branches(fc1, *scratch.n, tokens, outputs, 2, static_cast<std::uint32_t>(F));
  }
  if (fc1.fp4.active) {
    if (Status s = fp4_quantize(fc1, input, tokens); !s.ok()) return s;
    for (std::uint64_t part = 0; part < 2; ++part) {
      if (Status s = fp4_part(fc1, input, tokens, part * F, F, {outputs[part], 0}, act); !s.ok()) return s;
    }
    return apply_fused_branches(fc1, *scratch.n, tokens, outputs, 2, static_cast<std::uint32_t>(F));
  }
  GemmShape g;
  g.m = static_cast<std::int64_t>(tokens);
  g.n = static_cast<std::int64_t>(F);
  g.k = static_cast<std::int64_t>(D);
  g.trans_b = true;
  g.a = g.b = g.c = act;
  g.lda = g.ldb = static_cast<std::int64_t>(D);
  g.ldc = static_cast<std::int64_t>(F);
  for (std::uint64_t part = 0; part < 2; ++part) {
    if (Status s = part_product(fc1, g, input, part * F, *outputs[part]); !s.ok()) return s;
  }
  return apply_fused_branches(fc1, *scratch.n, tokens, outputs, 2, static_cast<std::uint32_t>(F));
}

Result<std::vector<float>> H3Block::Impl::fetch(const host::Buffer& buffer, std::uint64_t elements, DType type) {
  if (Status s = ctx->synchronize(); !s.ok()) return std::move(s).take_error();
  std::vector<std::byte> bytes(static_cast<std::size_t>(elements * dtype_size(type)));
  if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return std::move(s).take_error();
  return decode(type, bytes);
}

Status H3Block::Impl::ensure_scratch(std::uint32_t tokens, std::uint32_t temb_rows) {
  if (scratch.x && scratch.tokens == tokens && scratch.temb_rows == temb_rows) return {};
  rotation.valid = false;
  // A run that keeps the residual stream on the device ends without a wait, so work may still be queued on the buffers about to go.
  if (scratch.x) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    // And they go now, before the new set is made, not when `fresh` replaces them: the set is keyed on the token count and on the AdaLN row count, a
    // job's first step runs on the time embedding of the rows its noise levels make and its later steps on the modulation tables, and the two do not
    // always have as many rows, so the set is made once again at the second step. Made beside the old one it held two sets for the length of the
    // replacement: +3.5 GB on the FastH3 clip, which the 9070 XT's board read for about 60 ms at that step (rocprofv3's allocation trace: the
    // eleven buffers of the new set made, then the eleven of step 0 freed), a peak no judged reading saw and a once-a-second VRAM guard can catch.
    // The mock context's peak is the test of this (h3_block_test, the scratch made again for another row count).
    scratch = Scratch{};
  }
  Scratch fresh;
  fresh.tokens = tokens;
  fresh.temb_rows = temb_rows;

  const std::uint64_t a = act_bytes();
  const std::uint64_t T = tokens, D = dims.hidden, in = inner(), F = dims.ffn, R = temb_rows;
  const std::uint64_t rot_needed = std::max({T * D, T * in, T * F, R * dims.time_dim});
  struct Item {
    std::optional<host::Buffer>* slot;
    std::uint64_t bytes;
  };
  const Item items[] = {
      {&fresh.x, T * D * a},
      {&fresh.n, T * D * a},
      {&fresh.q, T * in * a},
      {&fresh.k, T * in * a},
      {&fresh.v, T * in * a},
      {&fresh.sw, T * in * a},
      {&fresh.core, (T + 1) * in * a},  // one row more than the sequence: the sparse attention's scatter parks padding slots in it
      {&fresh.delta, T * D * a},
      {&fresh.g, T * F * a},
      {&fresh.u, T * F * a},
      {&fresh.ada, R * kAdaChunks * kModalities * D * kAuxBytes},
      {&fresh.temb, R * dims.time_dim * a},
  };
  for (const Item& item : items) {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(item.bytes, 16));
    if (!buffer) return std::move(buffer).take_error();
    item.slot->emplace(std::move(buffer).value());
  }
  if (gated) {  // the product of the gate layer, [T, inner]: what a VSA provider reads beside q, k and v
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(T * in * a, 16));
    if (!buffer) return std::move(buffer).take_error();
    fresh.gate.emplace(std::move(buffer).value());
  }
  // The scratch of the layers' inputs: a layer that rotates by GEMM needs the rotation buffer, a W8A8 layer the quantized activation, its row
  // scales and the int32 sums of its products (of one chunk of rows, with int8_chunk_rows) and no rotation buffer at all.
  bool dense_rotation = false, any_int8 = false;
  std::uint64_t quant_cols = 0, product_cols = 0;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (!linears[i]) continue;
    const LinearDevice& l = *linears[i];
    if (l.int8) {
      any_int8 = true;
      quant_cols = std::max<std::uint64_t>(quant_cols, l.in);
      const auto slot = static_cast<LinearSlot>(i);
      const std::uint64_t part = slot == LinearSlot::Qkv ? l.out / 3 : slot == LinearSlot::Fc1 ? l.out / 2 : l.out;
      product_cols = std::max<std::uint64_t>(product_cols, part);
    } else if (l.group != 0) {
      dense_rotation = true;
    }
  }
  if (dense_rotation || !any_int8) {
    if (Status s = ensure_rot(rot_needed); !s.ok()) return s;
  }
  if (fp4_mode) {
    // the activation of a layer kept as NVFP4 codes, rounded to NVFP4: codes, block scales and the alpha, for the widest input any layer reads
    std::uint64_t widest = 0;
    for (const std::optional<LinearDevice>& l : linears) {
      if (l) widest = std::max<std::uint64_t>(widest, l->in);
    }
    if (Status s = ensure_fp4_act(T, widest); !s.ok()) return s;
  }
  if (any_int8) {
    const std::uint64_t chunk_rows = int8_chunk_rows == 0 ? T : std::min<std::uint64_t>(T, int8_chunk_rows);
    if (Status s = ensure_quant(T, quant_cols); !s.ok()) return s;
    if (Status s = ensure_acc(chunk_rows * product_cols); !s.ok()) return s;
    // SWIGLU_ACC reads the sums of both halves of fc1 at once: the second half's go in a second scratch of the first's size
    const std::optional<LinearDevice>& fc1 = linears[index_of(LinearSlot::Fc1)];
    if (fused_swiglu && fc1 && fc1->int8 && !fc1->bias) {
      if (Status s = ensure_acc2(chunk_rows * F); !s.ok()) return s;
    }
  }
  scratch = std::move(fresh);
  return {};
}

Status H3Block::Impl::release_scratch() {
  if (Status s = ctx->synchronize(); !s.ok()) return s;
  rotation.valid = false;
  gate_ready = false;
  scratch = Scratch{};
  dense = DenseScratch{};
  flash = FlashScratch{};
  adaln_scratch = AdalnScratch{};
  release_activation_scratch();
  return {};
}

Status H3Block::Impl::ensure_dense(std::uint32_t tokens) {
  if (dense.qh && dense.tokens == tokens) return {};
  if (dense.qh) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;  // queued work may still read the buffers about to go
    dense = DenseScratch{};                                // and they go before the new ones are made (ensure_scratch says why)
  }
  DenseScratch fresh;
  fresh.tokens = tokens;
  const std::uint64_t a = act_bytes();
  const std::uint64_t T = tokens, H = heads, d = head_dim;
  const std::uint64_t score_elements = H * score_rows(T, T) * T;
  struct Item {
    std::optional<host::Buffer>* slot;
    std::uint64_t bytes;
  };
  const Item items[] = {
      {&fresh.qh, H * T * d * a},
      {&fresh.kh, H * T * d * a},
      {&fresh.vh, H * T * d * a},
      {&fresh.ctxh, H * T * d * a},
      {&fresh.scores, score_elements * sizeof(float)},
  };
  for (const Item& item : items) {
    Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(item.bytes, 16));
    if (!buffer) return std::move(buffer).take_error();
    item.slot->emplace(std::move(buffer).value());
  }
  if (act != DType::F32) {
    // The probabilities, in the type the product with the values reads.
    Result<host::Buffer> probs = ctx->allocate(std::max<std::uint64_t>(score_elements * a, 16));
    if (!probs) return std::move(probs).take_error();
    fresh.probs.emplace(std::move(probs).value());
  }
  dense = std::move(fresh);
  return {};
}

Status H3Block::Impl::ensure_flash(std::uint32_t tokens) {
  if (flash.vt && flash.tokens == tokens) return {};
  if (flash.vt) {
    if (Status s = ctx->synchronize(); !s.ok()) return s;  // queued work may still read the buffer about to go
    flash = FlashScratch{};                                // and it goes before the new one is made (ensure_scratch says why)
  }
  FlashScratch fresh;
  fresh.tokens = tokens;
  // vt_scratch: [batch, heads, head_dim, keys rounded up to 64], bfloat16
  const std::uint64_t bytes = static_cast<std::uint64_t>(heads) * head_dim * round_up(tokens, 64) * sizeof(std::uint16_t);
  Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(bytes, 16));
  if (!buffer) return std::move(buffer).take_error();
  fresh.vt.emplace(std::move(buffer).value());
  flash = std::move(fresh);
  return {};
}

// The dense definition of the attention, the arithmetic of the LTX block's (ltx25_stage_ops.cpp) with queries and keys of one sequence:
// the scores are float32 and never rounded to the activation type, the softmax runs on them, and only the probabilities are stored in
// the activation type for the product with the values.
Status H3Block::Impl::dense_attention(std::uint64_t tokens, std::vector<BlockStage>* capture) {
  DenseScratch& s = dense;
  const std::uint64_t T = tokens;
  const std::uint64_t H = heads, d = head_dim;
  const std::uint64_t a = act_bytes();

  ZB_TRY("query heads", heads_split(*scratch.q, *s.qh, T, nullptr, nullptr));
  ZB_TRY("key heads", heads_split(*scratch.k, *s.kh, T, nullptr, nullptr));
  ZB_TRY("value heads", heads_split(*scratch.v, *s.vh, T, nullptr, nullptr));

  const bool narrow = act != DType::F32;
  const host::Buffer& probability_buffer = narrow ? *s.probs : *s.scores;
  const std::uint64_t rows_per_piece = score_rows(T, T);
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  std::vector<float> probs;
  if (capture) probs.resize(static_cast<std::size_t>(H * T * T));
  for (std::uint64_t q0 = 0; q0 < T; q0 += rows_per_piece) {
    const std::uint64_t rows = std::min(rows_per_piece, T - q0);

    GemmShape scores;
    scores.m = static_cast<std::int64_t>(rows);
    scores.n = static_cast<std::int64_t>(T);
    scores.k = static_cast<std::int64_t>(d);
    scores.batch = static_cast<std::int64_t>(H);
    scores.trans_b = true;
    scores.a = scores.b = act;
    scores.c = DType::F32;
    scores.lda = scores.ldb = static_cast<std::int64_t>(d);
    scores.ldc = static_cast<std::int64_t>(T);
    scores.stride_a = static_cast<std::int64_t>(T * d);
    scores.stride_b = static_cast<std::int64_t>(T * d);
    scores.stride_c = static_cast<std::int64_t>(rows * T);
    scores.alpha = scale;
    ZB_TRY("attention scores", gemm(scores, {&*s.qh, q0 * d * a}, {&*s.kh, 0}, {&*s.scores, 0}));

    zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, T);
    if (narrow) {
      softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
      softmax.aux_dtype = code(act);
      ZB_TRY("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&probability_buffer, 0}}));
    } else {
      ZB_TRY("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));
    }

    if (capture) {
      ZB_TRY("capture probabilities", ctx->synchronize());
      std::vector<std::byte> bytes(static_cast<std::size_t>(H * rows * T * a));
      ZB_TRY("capture probabilities", ctx->download(probability_buffer, 0, bytes));
      const std::vector<float> piece = decode(act, bytes);
      for (std::uint64_t h = 0; h < H; ++h) {
        std::memcpy(probs.data() + (h * T + q0) * T, piece.data() + h * rows * T, rows * T * sizeof(float));
      }
    }

    GemmShape values;
    values.m = static_cast<std::int64_t>(rows);
    values.n = static_cast<std::int64_t>(d);
    values.k = static_cast<std::int64_t>(T);
    values.batch = static_cast<std::int64_t>(H);
    values.a = values.b = values.c = act;
    values.lda = static_cast<std::int64_t>(T);
    values.ldb = static_cast<std::int64_t>(d);
    values.ldc = static_cast<std::int64_t>(d);
    values.stride_a = static_cast<std::int64_t>(rows * T);
    values.stride_b = static_cast<std::int64_t>(T * d);
    values.stride_c = static_cast<std::int64_t>(T * d);
    ZB_TRY("attention values", gemm(values, {&probability_buffer, 0}, {&*s.vh, 0}, {&*s.ctxh, q0 * d * a}));
  }
  if (capture) capture->push_back({"probs", std::move(probs)});

  ZB_TRY("heads merge", heads_merge(*s.ctxh, *scratch.core, T));
  return {};
}

Status H3Block::Impl::flash_attention(std::uint64_t tokens) {
  rotation.valid = false;
  zethus_op_desc d = op_desc(ZETHUS_OP_FLASH_ATTN, DType::BF16, tokens, 0);
  d.heads = heads;
  d.head_dim = head_dim;
  // exp2 instead of exp: the scale carries log2(e), and the caller computes it in double (the ABI rounds it to float32 once)
  d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(head_dim));
  d.attn_batch = 1;
  d.attn_key_rows = static_cast<std::int64_t>(tokens);
  return run_op(d, {{&*scratch.q, 0}, {&*scratch.k, 0}, {&*scratch.v, 0}, {&*scratch.core, 0}, {&*flash.vt, 0}});
}

// The attention is somebody else's (the sparse module): it is handed the rotated query, key and value and the buffer for its result,
// and runs on the same context, so its operations are ordered between the projections and the output projection by the one stream.
Status H3Block::Impl::provided_attention(const BlockInputs& in) {
  rotation.valid = false;  // the provider is free to use any operation; the cached rotation of the norm output is not its to keep
  AttentionCall call;
  call.context = ctx;
  call.layer = in.layer;
  call.tokens = in.tokens;
  call.heads = heads;
  call.head_dim = head_dim;
  call.activation = act;
  call.q = &*scratch.q;
  call.k = &*scratch.k;
  call.v = &*scratch.v;
  call.out = &*scratch.core;
  call.gate = gate_ready ? &*scratch.gate : nullptr;
  call.cancel = in.cancel;
  return in.provider->attend(call);
}

// ---------------------------------------------------------------------------------------------------- run

Status H3Block::Impl::prepare(const BlockInputs& in) {
  const std::uint64_t T = in.tokens;
  const std::uint64_t D = dims.hidden;
  if (T == 0) return make_error(Errc::InvalidArgument, "H3 block: a sequence needs at least one token");
  auto size_error = [](const char* name, std::size_t have, std::uint64_t want) {
    return make_error(Errc::InvalidArgument, strf("H3 block: input '%s' has %llu values, expected %llu", name,
                                                  static_cast<unsigned long long>(have), static_cast<unsigned long long>(want)));
  };
  if (in.hidden == nullptr) {
    if (in.x.size() != T * D) return size_error("x", in.x.size(), T * D);
  } else if (in.hidden->size_bytes() < T * D * act_bytes()) {
    return make_error(Errc::InvalidArgument, strf("H3 block: the hidden buffer holds %llu bytes, %llu tokens of %llu values in %s need %llu",
                                                  static_cast<unsigned long long>(in.hidden->size_bytes()), static_cast<unsigned long long>(T),
                                                  static_cast<unsigned long long>(D), dtype_name(act),
                                                  static_cast<unsigned long long>(T * D * act_bytes())));
  }
  std::uint64_t temb_rows = 0;
  if (!in.modulation.empty()) {
    if (in.modulation.size() % (static_cast<std::uint64_t>(kAdaChunks) * D) != 0) {
      return make_error(Errc::InvalidArgument, strf("H3 block: the modulation has %zu values, a whole number of rows of %u x %llu is needed",
                                                    in.modulation.size(), kAdaChunks, static_cast<unsigned long long>(D)));
    }
    ada_rows = in.modulation.size() / (static_cast<std::uint64_t>(kAdaChunks) * D);
    temb_rows = (ada_rows + kModalities - 1) / kModalities;  // sizes the scratch; the time embedding is not used
  } else {
    if (!adaln) {
      return make_error(Errc::InvalidArgument, "H3 block: this block has no AdaLN weights, every run must bring the modulation");
    }
    if (adaln_skipped || adaln_stale) {
      return make_error(Errc::InvalidArgument, adaln_skipped
                                                   ? "H3 block: the AdaLN weights are skipped (set_adaln_skipped), every run must bring the modulation"
                                                   : "H3 block: the AdaLN layer holds the weights of an earlier block (a reload skipped it), reload before running");
    }
    if (in.time_embedding.empty() || in.time_embedding.size() % dims.time_dim != 0) {
      return make_error(Errc::InvalidArgument, strf("H3 block: the time embedding has %zu values, a whole number of rows of %u is needed",
                                                    in.time_embedding.size(), dims.time_dim));
    }
    temb_rows = in.time_embedding.size() / dims.time_dim;
    ada_rows = temb_rows * kModalities;
  }

  if (in.segments.empty() || in.segments.size() > kMaxSegments) {
    return make_error(Errc::InvalidArgument, strf("H3 block: %zu segments, the block takes 1 to %u", in.segments.size(), kMaxSegments));
  }
  segments.assign(in.segments.begin(), in.segments.end());
  std::uint64_t next = 0;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const Segment& seg = segments[i];
    if (seg.rows == 0) return make_error(Errc::InvalidArgument, strf("H3 block: segment %zu has no tokens", i));
    if (seg.first != next) {
      return make_error(Errc::InvalidArgument, strf("H3 block: segment %zu starts at token %u, the segments so far end at %llu", i, seg.first,
                                                    static_cast<unsigned long long>(next)));
    }
    if (seg.row >= ada_rows) {
      return make_error(Errc::InvalidArgument, strf("H3 block: segment %zu names AdaLN row %u, the time embedding has %llu", i, seg.row,
                                                    static_cast<unsigned long long>(ada_rows)));
    }
    next += seg.rows;
  }
  if (next != T) {
    return make_error(Errc::InvalidArgument, strf("H3 block: the segments cover %llu tokens, the sequence has %llu",
                                                  static_cast<unsigned long long>(next), static_cast<unsigned long long>(T)));
  }

  if (in.rope == nullptr) return make_error(Errc::InvalidArgument, "H3 block: the RoPE tables of the sequence are missing");
  if (in.rope->tokens() != T) {
    return make_error(Errc::InvalidArgument, strf("H3 block: the RoPE tables are for %u tokens, the sequence has %llu", in.rope->tokens(),
                                                  static_cast<unsigned long long>(T)));
  }
  if (in.rope->activation() != act) {
    return make_error(Errc::InvalidArgument, strf("H3 block: the RoPE tables are %s, the block's activations %s", dtype_name(in.rope->activation()),
                                                  dtype_name(act)));
  }
  if (in.attention == Attention::Flash && (act != DType::BF16 || (head_dim != 128 && head_dim != 64))) {
    return make_error(Errc::Unsupported, "H3 block: the fused attention is a bfloat16 operation on heads of 128 channels (or 64, where the backend has them)");
  }
  if (in.attention == Attention::Provided && in.provider == nullptr) {
    return make_error(Errc::InvalidArgument, "H3 block: Attention::Provided needs an attention provider");
  }
  if (in.attention == Attention::Provided && in.provider->wants_gate() && !gated) {
    return make_error(Errc::InvalidArgument,
                      "H3 block: the attention provider reads the trained gate (attn.gate_proj) and this block was made without that layer");
  }

  if (Status s = ensure_scratch(in.tokens, static_cast<std::uint32_t>(temb_rows)); !s.ok()) {
    return stage_error("scratch buffers", std::move(s).take_error());
  }
  if (in.attention == Attention::Dense) {
    if (Status s = ensure_dense(in.tokens); !s.ok()) return stage_error("attention scratch", std::move(s).take_error());
  } else if (in.attention == Attention::Flash) {
    if (Status s = ensure_flash(in.tokens); !s.ok()) return stage_error("attention scratch", std::move(s).take_error());
  }  // Provided: the provider owns whatever scratch it needs
  return {};
}

Status H3Block::Impl::begin(const BlockInputs& in) {
  Scratch& s = scratch;
  if (in.hidden != nullptr) {
    stream = in.hidden;
  } else {
    stream = &*s.x;
    ZB_TRY("upload x", upload_into(*s.x, act, in.x));
  }
  if (!in.modulation.empty()) {
    // the six vectors of every AdaLN row, already made: they are the modulation tables, in float32 as the AdaLN product would be
    ZB_TRY("upload modulation", upload_into(*s.ada, kAux, in.modulation));
    rotation.valid = false;
    return {};
  }

  // silu(time embedding) in the activation type, then the AdaLN linear: its product is kept in float32 (the modulation tables are)
  const std::vector<float> activated = activated_time_embedding(in.time_embedding);
  ZB_TRY("upload time embedding", upload_into(*s.temb, act, activated));
  rotation.valid = false;
  ZB_TRY("AdaLN", linear(layer(LinearSlot::Adaln), *s.temb, s.temb_rows, *s.ada, kAux));
  return {};
}

std::vector<float> H3Block::Impl::activated_time_embedding(std::span<const float> time_embedding) {
  std::vector<float> activated(time_embedding.size());
  for (std::size_t i = 0; i < activated.size(); ++i) {
    const double v = static_cast<double>(time_embedding[i]);
    activated[i] = static_cast<float>(v / (1.0 + std::exp(-v)));
  }
  return activated;
}

// The AdaLN of a time embedding that is not the run's: the run's own two operations (the activated embedding up, the linear), on buffers of the
// caller's. The ConvRot rotation of a dense layer goes through `rot`, which the runs share: it is grown to the rows asked for (a replacement the
// runs' own sizing finds large enough, or replaces again), and its cache is dropped on both sides, since what it holds is this embedding's.
Status H3Block::Impl::adaln_product(std::span<const float> activated, const host::Buffer& temb, const host::Buffer& out, std::uint64_t rows) {
  ZB_TRY("upload time embedding", upload_into(temb, act, activated));
  if (layer(LinearSlot::Adaln).group != 0 && (!rot || rot_elements < rows * dims.time_dim)) {
    ZB_TRY("AdaLN", ctx->synchronize());  // a run may have left work queued that reads the rotation buffer about to be replaced
    ZB_TRY("AdaLN", ensure_rot(rows * dims.time_dim));
  }
  rotation.valid = false;
  ZB_TRY("AdaLN", linear(layer(LinearSlot::Adaln), temb, rows, out, kAux));
  rotation.valid = false;
  return {};
}

Result<std::vector<std::vector<float>>> H3Block::Impl::adaln_tables(std::span<const std::span<const float>> time_embeddings) {
  if (!adaln || !linears[index_of(LinearSlot::Adaln)]) {
    return make_error(Errc::InvalidArgument, "H3 block: this block has no AdaLN weights to make tables from");
  }
  if (adaln_skipped || adaln_stale) {
    return make_error(Errc::InvalidArgument, "H3 block: the AdaLN layer does not hold this block's weights (skipped, or left by a reload that skipped it)");
  }
  const std::uint64_t width = static_cast<std::uint64_t>(kModalities) * kAdaChunks * dims.hidden;
  std::uint64_t most = 0;
  for (const std::span<const float>& embedding : time_embeddings) {
    if (embedding.empty() || embedding.size() % dims.time_dim != 0) {
      return make_error(Errc::InvalidArgument, strf("H3 block: a time embedding of %zu values, a whole number of rows of %u is needed",
                                                    embedding.size(), dims.time_dim));
    }
    most = std::max<std::uint64_t>(most, embedding.size() / dims.time_dim);
  }
  if (!adaln_scratch.ada || adaln_scratch.rows < most) {
    // replaced, not grown in place; the work queued on the old buffers is finished first (a resident run leaves its work queued)
    if (Status s = ctx->synchronize(); !s.ok()) return stage_error("AdaLN tables", std::move(s).take_error());
    Result<host::Buffer> temb = ctx->allocate(std::max<std::uint64_t>(most * dims.time_dim * act_bytes(), 16));
    if (!temb) return stage_error("AdaLN tables", std::move(temb).take_error());
    Result<host::Buffer> ada = ctx->allocate(std::max<std::uint64_t>(most * width * kAuxBytes, 16));
    if (!ada) return stage_error("AdaLN tables", std::move(ada).take_error());
    adaln_scratch.temb.emplace(std::move(temb).value());
    adaln_scratch.ada.emplace(std::move(ada).value());
    adaln_scratch.rows = most;
  }
  std::vector<std::vector<float>> tables;
  tables.reserve(time_embeddings.size());
  for (const std::span<const float>& embedding : time_embeddings) {
    const std::uint64_t rows = embedding.size() / dims.time_dim;
    const std::vector<float> activated = activated_time_embedding(embedding);
    if (Status s = adaln_product(activated, *adaln_scratch.temb, *adaln_scratch.ada, rows); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> product = fetch(*adaln_scratch.ada, rows * width, kAux);  // waits for the device
    if (!product) return stage_error("AdaLN tables", std::move(product).take_error());
    tables.push_back(std::move(product).value());
  }
  return tables;
}

Status H3Block::Impl::attention_phase(const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens;
  const std::uint64_t D = dims.hidden, inn = inner(), H = heads, d = head_dim;

  if (capture) {
    // [6, rows, hidden]: the engine's six chunks, each over every AdaLN row
    const std::uint64_t rows = ada_rows;
    Result<std::vector<float>> ada = fetch(*s.ada, rows * kAdaChunks * D, kAux);
    if (!ada) return stage_error("capture adaln", std::move(ada).take_error());
    std::vector<float> chunked(ada.value().size());
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c < kAdaChunks; ++c) {
        std::memcpy(chunked.data() + (c * rows + r) * D, ada.value().data() + (r * kAdaChunks + c) * D, D * sizeof(float));
      }
    }
    result.stages.push_back({"adaln", std::move(chunked)});
  }

  ZB_TRY("attention norm", modulate_or_delegate(in, *stream, *s.n, VectorSlot::Norm1, kScaleMsa, kShiftMsa));
  if (capture) ZB_TRY("capture n1", take(result.stages, "n1", *s.n, T * D, act));

  Result<BufferRef> input = input_for(layer(LinearSlot::Qkv), *s.n, T);
  if (!input) return stage_error("qkv rotation", std::move(input).take_error());
  ZB_TRY("qkv projection", project_qkv(input.value(), T));
  if (capture) {
    Result<std::vector<float>> q = fetch(*s.q, T * inn, act), k = fetch(*s.k, T * inn, act), v = fetch(*s.v, T * inn, act);
    if (!q) return stage_error("capture qkv", std::move(q).take_error());
    if (!k) return stage_error("capture qkv", std::move(k).take_error());
    if (!v) return stage_error("capture qkv", std::move(v).take_error());
    std::vector<float> merged(static_cast<std::size_t>(T * 3 * inn));
    for (std::uint64_t t = 0; t < T; ++t) {
      float* row = merged.data() + t * 3 * inn;
      std::memcpy(row, q.value().data() + t * inn, inn * sizeof(float));
      std::memcpy(row + inn, k.value().data() + t * inn, inn * sizeof(float));
      std::memcpy(row + 2 * inn, v.value().data() + t * inn, inn * sizeof(float));
    }
    result.stages.push_back({"qkv", std::move(merged)});
  }

  // The gate of a VSA provider: one more product of the same rotated input (the rotation is cached for the layer that read it first, and
  // the gate layer has the group of the qkv layer), before q and k are normalised in place. The capture above only read buffers.
  gate_ready = in.attention == Attention::Provided && in.provider != nullptr && in.provider->wants_gate();
  if (gate_ready) {
    ZB_TRY("gate projection", linear(layer(LinearSlot::Gate), *s.n, T, *s.gate, act));
    if (capture) ZB_TRY("capture gate", take(result.stages, "gate", *s.gate, T * inn, act));
  }

  // q and k: RMS over each head's channels with a learned weight [head_dim], then the partial RoPE
  const RopeTables::Impl& rope = in.rope->state();
  if (fused_head_rope && !capture && !rope.interleaved) {
    // ABI 1.11: both of them in one pass over each tensor, rounding where the five operations below round (the capture needs the tensor
    // between the two, so a capturing run takes them)
    ZB_TRY("query norm and rope", head_rope(*s.q, vec(VectorSlot::QNorm), *rope.cos_compact, *rope.sin_compact, T, rope.pairs));
    ZB_TRY("key norm and rope", head_rope(*s.k, vec(VectorSlot::KNorm), *rope.cos_compact, *rope.sin_compact, T, rope.pairs));
  } else {
    ZB_TRY("query norm", rms_weighted(*s.q, T * H, d, vec(VectorSlot::QNorm)));
    ZB_TRY("key norm", rms_weighted(*s.k, T * H, d, vec(VectorSlot::KNorm)));
    if (capture) {
      ZB_TRY("capture query norm", take(result.stages, "qn", *s.q, T * inn, act));
      ZB_TRY("capture key norm", take(result.stages, "kn", *s.k, T * inn, act));
    }
    ZB_TRY("query rope", apply_rope(*s.q, rope, T));
    ZB_TRY("key rope", apply_rope(*s.k, rope, T));
    if (capture) {
      ZB_TRY("capture rotated query", take(result.stages, "qr", *s.q, T * inn, act));
      ZB_TRY("capture rotated key", take(result.stages, "kr", *s.k, T * inn, act));
    }
  }

  if (in.attention == Attention::Dense) {
    ZB_TRY("attention", dense_attention(T, capture ? &result.stages : nullptr));
  } else if (in.attention == Attention::Flash) {
    ZB_TRY("attention", flash_attention(T));
  } else {
    ZB_TRY("attention", provided_attention(in));
  }
  if (capture) ZB_TRY("capture core", take(result.stages, "core", *s.core, T * inn, act));

  ZB_TRY("output projection", linear(layer(LinearSlot::Out), *s.core, T, *s.delta, act));
  if (capture) ZB_TRY("capture attention output", take(result.stages, "attn_out", *s.delta, T * D, act));
  ZB_TRY("attention residual", gated_residual_segments(*stream, *s.delta, kGateMsa));
  if (capture) ZB_TRY("capture x1", take(result.stages, "x1", *stream, T * D, act));
  return {};
}

Status H3Block::Impl::feed_forward_phase(const BlockInputs& in, bool capture, BlockResult& result) {
  Scratch& s = scratch;
  const std::uint64_t T = in.tokens;
  const std::uint64_t D = dims.hidden, F = dims.ffn;

  ZB_TRY("feed-forward norm", modulate_or_delegate(in, *stream, *s.n, VectorSlot::Norm2, kScaleMlp, kShiftMlp));
  if (capture) ZB_TRY("capture n2", take(result.stages, "n2", *s.n, T * D, act));

  Result<BufferRef> input = input_for(layer(LinearSlot::Fc1), *s.n, T);
  if (!input) return stage_error("fc1 rotation", std::move(input).take_error());
  if (fused_swiglu && !capture && layer(LinearSlot::Fc1).int8 && !layer(LinearSlot::Fc1).bias) {
    // (A layer with a bias takes the four operations below: SWIGLU_ACC has no place to add it before the activation.)
    // ABI 1.12: the two products' int32 sums and the SwiGLU over them, silu(gate) * value with the gate being the first half of fc1's rows, in
    // one pass that rounds where the four operations below store their results (the capture needs the halves and the activation between them,
    // so a capturing run takes those)
    ZB_TRY("fc1 projection and swiglu", int8_swiglu(layer(LinearSlot::Fc1), input.value(), T, F, {&*s.g, 0}));
  } else {
    ZB_TRY("fc1 projection", project_fc1(input.value(), T));
    if (capture) {
      Result<std::vector<float>> g = fetch(*s.g, T * F, act), u = fetch(*s.u, T * F, act);
      if (!g) return stage_error("capture fc1", std::move(g).take_error());
      if (!u) return stage_error("capture fc1", std::move(u).take_error());
      std::vector<float> merged(static_cast<std::size_t>(T * 2 * F));
      for (std::uint64_t t = 0; t < T; ++t) {
        float* row = merged.data() + t * 2 * F;
        std::memcpy(row, g.value().data() + t * F, F * sizeof(float));
        std::memcpy(row + F, u.value().data() + t * F, F * sizeof(float));
      }
      result.stages.push_back({"fc1", std::move(merged)});
    }

    // SwiGLU: silu(gate) * value, the gate being the first half of fc1's rows
    ZB_TRY("swiglu gate", silu(*s.g, T, F));
    ZB_TRY("swiglu product", multiply(*s.g, *s.u, T, F));
    if (capture) ZB_TRY("capture act", take(result.stages, "act", *s.g, T * F, act));
  }

  // Half way: the first product and the activation are the larger half of the feed-forward, so a caller that can cancel waits for them here and
  // asks, which leaves at most the second half (and the residual) queued when the block returns.
  if (bounded(in)) {
    ZB_TRY("feed-forward", ctx->synchronize());
    if (ask_cancel(in.cancel, "inside the feed-forward")) {
      return stage_error("feed-forward", make_error(Errc::Cancelled, "cancelled inside the feed-forward"));
    }
  }

  ZB_TRY("fc2 projection", linear(layer(LinearSlot::Fc2), *s.g, T, *s.delta, act));
  if (capture) ZB_TRY("capture mlp output", take(result.stages, "mlp_out", *s.delta, T * D, act));
  ZB_TRY("feed-forward residual", gated_residual_segments(*stream, *s.delta, kGateMlp));
  return {};
}

Status H3Block::Impl::finish(const BlockInputs& in, bool capture, BlockResult& result) {
  // A caller that keeps the residual stream on the device gets nothing back (unless the stages are wanted): no wait, no download.
  if (in.hidden != nullptr && !capture) return {};
  const std::uint64_t T = scratch.tokens;
  const std::uint64_t D = dims.hidden;
  Result<std::vector<float>> x = fetch(*stream, T * D, act);
  if (!x) return stage_error("download x", std::move(x).take_error());
  result.x = std::move(x).value();
  if (capture) result.stages.push_back({"out", result.x});
  return {};
}

Result<BlockResult> H3Block::Impl::run(const BlockInputs& in, bool capture) {
  const auto started = std::chrono::steady_clock::now();
  host::trace_mark("run_begin", in.layer);
  if (Status s = prepare(in); !s.ok()) return std::move(s).take_error();
  BlockResult result;
  if (Status s = begin(in); !s.ok()) return std::move(s).take_error();
  host::trace_mark("run_began", in.layer);
  if (Status s = attention_phase(in, capture, result); !s.ok()) return std::move(s).take_error();
  host::trace_mark("run_attn_end", in.layer);
  // The feed-forward is the longest stretch the block queues in one go (two projections of the sequence by the widest layers): a cancel
  // that arrived while the attention was queued is answered here, with that stretch not yet in the queue. A caller that can cancel has the
  // device finish the attention first (the queue is in order, so the feed-forward starts the moment the host queues it: the device idles for
  // the host's few launches, and the cancel is answered with nothing queued to wait for).
  if (bounded(in)) ZB_TRY("attention", ctx->synchronize());
  host::trace_mark("run_attn_drained", in.layer);
  if (ask_cancel(in.cancel, "between the attention and the feed-forward")) {
    return stage_error("feed-forward", make_error(Errc::Cancelled, "cancelled before the feed-forward"));
  }
  if (Status s = feed_forward_phase(in, capture, result); !s.ok()) return std::move(s).take_error();
  host::trace_mark("run_ffn_end", in.layer);
  if (Status s = finish(in, capture, result); !s.ok()) return std::move(s).take_error();
  result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return result;
}

Status H3Block::Impl::reload(BlockWeightSource& weights) {
  // The device buffers are about to be overwritten: the work queued on the stream reads the old ones.
  if (Status s = ctx->synchronize(); !s.ok()) return stage_error("reload", std::move(s).take_error());
  rotation.valid = false;

  // Where a layer is decoded: the option, else the diagnostic environment variable, else the device where it can be (read again at
  // every reload, so a test can change it between two).
  using Choice = BlockOptions::WeightDecode;
  Choice choice = options.weight_decode;
  if (choice == Choice::Auto) {
    if (const char* text = std::getenv("ZETHUS_WEIGHT_DECODE"); text != nullptr) {
      const std::string_view named(text);
      if (named == "host") choice = Choice::Host;
      if (named == "device") choice = Choice::Device;
    }
  }

  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!linears[i]) continue;
    if (adaln_skipped && i == index_of(LinearSlot::Adaln)) {  // its modulation comes as tables: the layer is not read
      adaln_stale = true;
      continue;
    }
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape shape = expected_shape(slot, dims);

    if (linears[i]->int8) {
      // A layer the source stores as W4A8 indices (ABI 1.20): they go up as they are and DEQUANT_W4A8 forms the int8 rows in the layer's buffer (or the host does, where the
      // backend has no such operation); the layer stays a W8A8 layer. A layer stored another way (the source says Unsupported) goes on to the rows below.
      {
        Result<W4a8Linear> w4a8 = weights.linear_w4a8(slot);
        if (w4a8.ok()) {
          if (Status s = refill_w4a8_layer(*linears[i], what, w4a8.value(), shape.out, shape.in); !s.ok()) return s;  // names the layer itself
          ++decoded.device_layers;
          ++decoded.int8_layers;
          continue;
        }
        if (w4a8.error().code != Errc::Unsupported) {
          Error e = std::move(w4a8).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
        linears[i]->w4a8 = false;  // the rows this layer holds from here on are not formed from indices (see StageOps::refill_w4a8_layer)
      }
      // A W8A8 layer: the int8 rows and the scales go up as they are, nothing is decoded. The buffers hold int8, so a source that cannot supply
      // the quantized rows now cannot supply this layer at all, and there is nothing to fall back to.
      Result<QuantizedLinear> quantized = weights.linear_quantized(slot);
      if (!quantized) {
        Error e = std::move(quantized).take_error();
        e.message = what + " (a W8A8 layer, which needs the quantized rows): " + e.message;
        return e;
      }
      if (Status s = refill_int8_layer(*linears[i], what, quantized.value(), shape.out, shape.in); !s.ok()) return s;
      ++decoded.device_layers;
      ++decoded.int8_layers;
      continue;
    }

    if (choice != Choice::Host) {
      // An NVFP4 layer: the packed codes and the swizzled block scales as the checkpoint stores them go up (about a quarter of the bytes of the
      // bfloat16 weight) and DEQUANT_NVFP4 forms the weight on the device. A layer stored another way (the source says Unsupported) goes on to
      // the int8 rows below; a backend without the operation sends this layer, and every layer after it, to the host decode.
      bool nvfp4_layer = false;
      {
        Result<Nvfp4Linear> nvfp4 = weights.linear_nvfp4(slot);
        if (nvfp4.ok()) {
          nvfp4_layer = true;
          const bool as_fp4 = fp4_slot(slot, shape) && nvfp4.value().bias.empty();
          Status placed = refill_nvfp4_layer(*linears[i], what, nvfp4.value(), shape.out, shape.in, as_fp4);
          if (placed.ok()) {
            ++decoded.device_layers;
            if (as_fp4) ++decoded.fp4_layers;
            nvfp4_model = true;
            continue;
          }
          Error why = std::move(placed).take_error();
          if (why.code != Errc::Unsupported) return why;  // refill_nvfp4_layer names the layer itself
          if (choice == Choice::Device) {
            why.message = strf("%s cannot be decoded on the device, and the weight decode is set to the device (ZETHUS_WEIGHT_DECODE=device or "
                               "BlockOptions::weight_decode): %s",
                               what.c_str(), why.message.c_str());
            return why;
          }
        } else if (nvfp4.error().code != Errc::Unsupported) {
          Error e = std::move(nvfp4).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
      }

      // The int8 rows as the checkpoint stores them go up and DEQUANT_INT8 forms the weight on the device. Unsupported (a layer that is not
      // int8, a source with nothing but decoded values, a backend without the operation) falls through to the host decode below.
      if (!nvfp4_layer) {
        Result<QuantizedLinear> quantized = weights.linear_quantized(slot);
        const bool rows_read = quantized.ok();
        Status placed = rows_read ? refill_quantized_layer(*linears[i], what, quantized.value(), shape.out, shape.in)
                                  : Status(std::move(quantized).take_error());
        if (placed.ok()) {
          ++decoded.device_layers;
          continue;
        }
        Error why = std::move(placed).take_error();
        if (why.code != Errc::Unsupported) {
          if (!rows_read) why.message = what + ": " + why.message;  // refill_quantized_layer names the layer itself
          return why;
        }
        if (choice == Choice::Device) {
          why.message = strf("%s cannot be decoded on the device, and the weight decode is set to the device (ZETHUS_WEIGHT_DECODE=device or "
                             "BlockOptions::weight_decode): %s",
                             what.c_str(), why.message.c_str());
          return why;
        }
      }
    }

    Result<EncodedLinear> layer = weights.linear_encoded(slot, act);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (Status s = refill_encoded_layer(*linears[i], what, layer.value(), shape.out, shape.in); !s.ok()) return s;
    ++decoded.host_layers;
  }
  if (Status s = upload_vectors(vectors, weights, false, 0); !s.ok()) return s;  // synchronously, into the working set
  if (!adaln_skipped) adaln_stale = false;  // every layer, the AdaLN one included, is this block's
  if (nvfp4_model || any_w4a8()) {
    // the decodes this reload queued read the resident cache's arenas and its scratch: what a prefetch's copies into those wait for (see activation_mark)
    Result<std::uint64_t> mark = ctx->mark();
    if (!mark) return stage_error("reload", std::move(mark).take_error());
    activation_mark = mark.value();
  }
  return {};
}

// The layers to ask about a block's kinds: the working set's, or the table's first set while none is swapped in (right after
// make_resident the working set is empty, and every set has the same kinds).
const std::vector<std::optional<LinearDevice>>& H3Block::Impl::asked_layers() const noexcept {
  if (linears.size() == kLinearSlotCount) return linears;
  static const std::vector<std::optional<LinearDevice>> none;
  return resident_sets_.empty() ? none : resident_sets_[0];
}

std::optional<LinearSlot> H3Block::Impl::unstreamable_layer() const {
  const std::vector<std::optional<LinearDevice>>& layers = asked_layers();
  if (layers.size() != kLinearSlotCount) return static_cast<LinearSlot>(0);  // no layers to speak of: nothing streams
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!layers[i] || layers[i]->int8) continue;
    if (nvfp4_model) continue;  // streams through the layer's standby, 4-bit or not
    if (adaln_skipped && i == index_of(LinearSlot::Adaln)) continue;  // not read, so not asked to stream
    return static_cast<LinearSlot>(i);
  }
  return std::nullopt;
}

Status H3Block::Impl::prefetch(BlockWeightSource& weights, std::uint64_t after_mark) {
  standby_ready = false;  // what an earlier prefetch staged is being replaced (and is lost if this one fails part way)
  if (const std::optional<LinearSlot> refused = unstreamable_layer()) {
    return make_error(Errc::Unsupported, strf("H3 block: layer '%s' is not a W8A8 layer, and only a block of W8A8 layers streams ahead of its run",
                                              linear_slot_name(*refused)));
  }
  // The whole block is checked before a copy is queued or the second set is made (check_prefetch): a block is staged whole or not at all
  Result<Vectors> values = check_prefetch(weights);
  if (!values) return std::move(values).take_error();

  if (standby_linears.empty()) {  // the second set, shaped like the first; its contents come from the copies below
    const auto abandon = [this](Error e) {
      standby_linears.clear();
      standby_vectors = {};
      return e;
    };
    standby_linears.reserve(kLinearSlotCount);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      // a layer that is not a W8A8 layer has no place in the second set: only the AdaLN layer can be one here, with the block's streaming ahead
      // allowed because it is skipped (unstreamable_layer), and it never changes places
      if (!linears[i] || !linears[i]->int8 || linears[i]->w4a8) {  // (a W4A8 layer waits in its own standby: indices decoded at the activation)
        standby_linears.emplace_back(std::nullopt);
        continue;
      }
      const std::string what = strf("layer '%s'", linear_slot_name(static_cast<LinearSlot>(i)));
      Result<LinearDevice> made = allocate_int8_like(*linears[i], what);
      if (!made) return abandon(std::move(made).take_error());
      standby_linears.push_back(std::move(made).value());
    }
    // its own allocation when packed: never the active set's (VectorSet)
    Result<VectorSet> made = make_vector_set("the standby set");
    if (!made) return abandon(std::move(made).take_error());
    standby_vectors = std::move(made).value();
  }

  std::optional<std::uint64_t> run_mark;  // taken after the work queued so far, once, by the first layer kept as codes that needs it
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!linears[i] || adaln_left_alone(i)) continue;
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape shape = expected_shape(slot, dims);
    if (!linears[i]->int8) {
      // A layer of an NVFP4 model (unstreamable_layer let it through): its codes go up as they are, behind the later of the two marks (the decodes
      // of the activation read the standby buffers), or the 16-bit weight goes up into the layer's standby, to be swapped in.
      Result<Nvfp4Linear> nvfp4 = weights.linear_nvfp4(slot);
      if (nvfp4.ok()) {
        // as 4-bit codes the layer is swapped in and nothing is decoded: its copies wait for the mark after the run that read the buffers (after_mark) and
        // for no activation (the decodes of the other layers read buffers of their own)
        const bool as_fp4 = fp4_slot(slot, shape) && nvfp4.value().bias.empty();
        std::optional<std::uint64_t> arena_mark;
        if (as_fp4) {
          // the cache's arenas are read by the runs themselves (the 4-bit product), so a new entry waits for the latest run queued: one mark for the whole call
          if (!run_mark) {
            Result<std::uint64_t> taken = ctx->mark();
            if (!taken) return stage_error("prefetch", std::move(taken).take_error());
            run_mark = taken.value();
          }
          arena_mark = *run_mark;
        }
        if (Status s = prefetch_nvfp4_layer(*linears[i], what, nvfp4.value(), shape.out, shape.in, as_fp4 ? after_mark : std::max(after_mark, activation_mark), as_fp4,
                                            arena_mark);
            !s.ok()) {
          return s;
        }
        continue;
      }
      if (nvfp4.error().code != Errc::Unsupported) {
        Error e = std::move(nvfp4).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      const auto rows = [&]() { return weights.linear_quantized(slot); };
      const auto encoded = [&]() { return weights.linear_encoded(slot, act); };
      if (Status s = prefetch_layer(*linears[i], what, shape.out, shape.in, rows, encoded, after_mark); !s.ok()) return s;
      continue;
    }
    if (linears[i]->w4a8) {
      // the indices go up as they are, behind the later of the two marks (the decodes of the activation read the standby buffers)
      Result<W4a8Linear> w4a8 = weights.linear_w4a8(slot);
      if (!w4a8) {
        Error e = std::move(w4a8).take_error();
        e.message = what + " (a W4A8 layer, which needs the indices): " + e.message;
        return e;
      }
      if (Status s = prefetch_w4a8_layer(*linears[i], what, w4a8.value(), shape.out, shape.in, std::max(after_mark, activation_mark)); !s.ok()) return s;
      continue;
    }
    if (!standby_linears[i]) {
      return make_error(Errc::Unsupported, what + ": the layer was made from W4A8 indices and now holds int8 rows, which have no place in the second set of the block that was prefetched");
    }
    Result<QuantizedLinear> quantized = weights.linear_quantized(slot);
    if (!quantized) {
      Error e = std::move(quantized).take_error();
      e.message = what + " (a W8A8 layer, which needs the quantized rows): " + e.message;
      return e;
    }
    if (Status s = refill_int8_layer_async(*standby_linears[i], what, quantized.value(), shape.out, shape.in, after_mark); !s.ok()) return s;
  }
  if (Status s = upload_vectors(standby_vectors, values.value(), true, after_mark); !s.ok()) return s;  // on the copy stream, into the standby set
  standby_ready = true;
  return {};
}

Status H3Block::Impl::activate_prefetched() {
  if (!standby_ready) return make_error(Errc::Internal, "H3 block: activate_prefetched without a prefetched block");
  if (Status s = ctx->fence_uploads(); !s.ok()) return stage_error("activate_prefetched", std::move(s).take_error());
  // every layer changes places but the AdaLN one while it is skipped: that one stays where it is, holding what an earlier block left (a reload that
  // reads it, or a prefetch of a block that is not skipped, brings it back)
  ltx25::WeightDecodeCounts plain;  // the layers that are not W8A8 layers, activated one by one through their own standby
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!linears[i] || adaln_left_alone(i)) continue;
    if (linears[i]->int8 && !linears[i]->w4a8) {
      if (!standby_linears[i]) return stage_error("activate_prefetched", make_error(Errc::Internal, "a W8A8 layer has no second set to switch to"));
      std::swap(linears[i], standby_linears[i]);
      continue;
    }
    const std::string what = strf("layer '%s'", linear_slot_name(static_cast<LinearSlot>(i)));
    if (Status s = activate_layer(*linears[i], what, plain); !s.ok()) return stage_error("activate_prefetched", std::move(s).take_error());
  }
  if (plain.device_layers > plain.fp4_layers) {
    // the decodes are queued: this mark is what the next prefetch's copies into the codes' buffers wait for
    Result<std::uint64_t> mark = ctx->mark();
    if (!mark) return stage_error("activate_prefetched", std::move(mark).take_error());
    activation_mark = mark.value();
  }
  if (adaln_skipped && linears[index_of(LinearSlot::Adaln)]) adaln_stale = true;
  if (!adaln_skipped) adaln_stale = false;  // every layer, the AdaLN one included, is the prefetched block's
  std::swap(vectors, standby_vectors);
  standby_ready = false;
  rotation.valid = false;
  std::uint64_t layers = 0, from_indices = 0;  // the W4A8 layers are counted in plain.device_layers (their activation decodes), and as int8 layers too
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!linears[i] || !linears[i]->int8 || adaln_left_alone(i)) continue;
    ++(linears[i]->w4a8 ? from_indices : layers);
  }
  decoded.device_layers += layers + plain.device_layers;  // the same count a reload gives a block of W8A8 layers
  decoded.int8_layers += layers + from_indices;
  decoded.fp4_layers += plain.fp4_layers;
  decoded.host_layers += plain.host_layers;
  return {};
}

// ====================================================================================================== public

H3Block::H3Block(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3Block::H3Block(H3Block&&) noexcept = default;
H3Block& H3Block::operator=(H3Block&&) noexcept = default;
H3Block::~H3Block() = default;

const BlockDims& H3Block::dims() const noexcept { return impl_->dims; }
DType H3Block::activation() const noexcept { return impl_->act; }

Result<BlockResult> H3Block::run(const BlockInputs& inputs, bool capture_stages) { return impl_->run(inputs, capture_stages); }

Status H3Block::reload(BlockWeightSource& weights) { return impl_->reload(weights); }
Status H3Block::set_adapters(LinearSlot slot, std::span<const LowRankFactors> factors) {
  return impl_->set_adapters(slot, factors);
}

Status H3Block::Impl::set_adapters(LinearSlot slot, std::span<const LowRankFactors> factors) {
  const std::size_t i = index_of(slot);
  if (!linears[i]) {
    return make_error(Errc::Unsupported, strf("H3 block: layer '%s' is not present", linear_slot_name(slot)));
  }
  return refill_branches(*linears[i], strf("layer '%s'", linear_slot_name(slot)), factors);
}


Status H3Block::prefetch(BlockWeightSource& weights, std::uint64_t after_mark) { return impl_->prefetch(weights, after_mark); }
Status H3Block::activate_prefetched() { return impl_->activate_prefetched(); }
bool H3Block::has_prefetched() const noexcept { return impl_->standby_ready; }
void H3Block::discard_prefetched() noexcept { impl_->standby_ready = false; }
std::uint64_t H3Block::standby_bytes() const noexcept { return impl_->second_set_bytes(); }
bool H3Block::can_prefetch() const noexcept { return !impl_->unstreamable_layer().has_value(); }

Status H3Block::make_resident(std::uint32_t blocks,
                              const std::function<std::unique_ptr<BlockWeightSource>(std::uint32_t)>& source_for,
                              const std::function<bool()>& cancel) {
  return impl_->make_resident(blocks, source_for, cancel);
}

Status H3Block::use_resident(std::uint32_t index) { return impl_->use_resident(index); }

bool H3Block::resident_ready() const noexcept { return impl_->resident_ready(); }
Status H3Block::release_scratch() { return impl_->release_scratch(); }

Result<std::vector<std::vector<float>>> H3Block::adaln_tables(std::span<const std::span<const float>> time_embeddings) {
  return impl_->adaln_tables(time_embeddings);
}
void H3Block::set_adaln_skipped(bool skipped) noexcept {
  if (impl_->adaln_skipped == skipped) return;
  impl_->adaln_skipped = skipped;
  impl_->standby_ready = false;  // what was staged was staged for the other setting
}
bool H3Block::adaln_skipped() const noexcept { return impl_->adaln_skipped; }

H3Block::WeightDecodeCounts H3Block::weight_decode_counts() const noexcept { return impl_->decoded; }

H3Block::VectorStats H3Block::vector_stats() const noexcept { return impl_->vector_stats_; }

const host::Buffer& H3Block::vector_buffer(VectorSlot slot) const {
  // a block has its four vectors from create on (make_resident and use_resident change which set, never how many), and VectorSlot has no
  // value outside them
  return impl_->vectors.slot[index_of(slot)];
}

bool H3Block::flash_supported(const host::Context& context, std::uint32_t head_dim) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = static_cast<zethus_dtype>(DType::BF16);
  d.rows = 16;
  d.heads = 2;
  d.head_dim = head_dim;
  d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(head_dim));
  d.attn_batch = 1;
  d.attn_key_rows = 16;
  return context.op_check(d).ok();
}

Result<Vectors> H3Block::Impl::fetch_vectors(BlockWeightSource& weights) {
  Vectors values;
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const auto slot = static_cast<VectorSlot>(i);
    const std::string what = strf("vector '%s'", vector_slot_name(slot));
    Result<std::vector<float>> value = weights.vector(slot);
    if (!value) {
      Error e = std::move(value).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (value.value().size() != vector_width(slot, dims)) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                    static_cast<unsigned long long>(value.value().size()), vector_width(slot, dims)));
    }
    values[i] = std::move(value).value();
  }
  return values;
}

Result<VectorSet> H3Block::Impl::make_vector_set(const std::string& what) const {
  const auto fail = [&what](Error e) {
    e.message = what + ", the vectors: " + e.message;
    return e;
  };
  VectorSet set;
  set.slot.reserve(kVectorSlotCount);
  if (!packed_vectors) {
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      Result<host::Buffer> made = ctx->allocate(std::max<std::uint64_t>(vector_layout.bytes[i], 16));
      if (!made) return fail(std::move(made).take_error());
      set.slot.push_back(std::move(made).value());
    }
    return set;
  }
  Result<host::Arena> arena = host::Arena::create(*ctx, vector_layout.range_bytes);
  if (!arena) return fail(std::move(arena).take_error());
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    Result<host::Buffer> view = arena.value().carve(vector_layout.offset[i], vector_layout.bytes[i]);
    if (!view) return fail(std::move(view).take_error());
    set.slot.push_back(std::move(view).value());
  }
  Result<host::Buffer> range = arena.value().carve(0, arena.value().size_bytes());
  if (!range) return fail(std::move(range).take_error());
  set.range.emplace(std::move(range).value());
  set.arena.emplace(std::move(arena).value());
  return set;
}

Result<Vectors> H3Block::Impl::check_prefetch(BlockWeightSource& weights) {
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!linears[i] || adaln_left_alone(i) || !linears[i]->int8 || linears[i]->w4a8) continue;
    const auto slot = static_cast<LinearSlot>(i);
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    Result<ltx25::QuantizedLinear> quantized = weights.linear_quantized(slot);
    if (!quantized) {
      Error e = std::move(quantized).take_error();
      e.message = what + " (a W8A8 layer, which needs the quantized rows): " + e.message;
      return e;
    }
    const LayerShape shape = expected_shape(slot, dims);
    if (Status s = check_int8_stream(what, quantized.value(), *linears[i], shape.out, shape.in); !s.ok()) return std::move(s).take_error();
  }
  return fetch_vectors(weights);
}

Status H3Block::Impl::upload_vectors(VectorSet& set, BlockWeightSource& weights, bool async, std::uint64_t after_mark) {
  using Clock = std::chrono::steady_clock;
  const Clock::time_point begun = Clock::now();
  Result<Vectors> fetched = fetch_vectors(weights);
  if (!fetched) return std::move(fetched).take_error();
  vector_stats_.source_ns += static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begun).count());
  return upload_vectors(set, fetched.value(), async, after_mark);
}

Status H3Block::Impl::upload_vectors(VectorSet& set, const Vectors& values, bool async, std::uint64_t after_mark) {
  using Clock = std::chrono::steady_clock;
  const auto nanoseconds = [](Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
  };
  const auto upload = [&](const host::Buffer& dst, std::span<const std::byte> bytes) {
    return async ? ctx->upload_async(dst, 0, bytes, after_mark) : ctx->upload(dst, 0, bytes);
  };
  const Clock::time_point read = Clock::now();
  if (!packed_vectors) {
    // what upload_into does, with a clock either side of the staging
    Clock::time_point at = read;
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      const std::vector<std::byte> bytes = encode(kAux, values[i]);
      const Clock::time_point staged = Clock::now();
      vector_stats_.pack_ns += nanoseconds(at, staged);
      Status s = upload(set.slot[i], bytes);
      at = Clock::now();
      vector_stats_.upload_ns += nanoseconds(staged, at);
      if (!s.ok()) {
        Error e = std::move(s).take_error();
        e.message = strf("vector '%s': %s", vector_slot_name(static_cast<VectorSlot>(i)), e.message.c_str());
        return e;
      }
      ++vector_stats_.uploads;
      vector_stats_.payload_bytes += bytes.size();
      ++vector_stats_.staging_allocations;
    }
    return {};
  }
  // the one pack buffer, filled from the four sources and sent as the range
  std::array<std::span<const float>, kVectorSlotCount> views{};
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) views[i] = values[i];
  if (Status s = pack_vectors(vector_layout, views, std::span<std::byte>(pack_bytes_)); !s.ok()) return s;  // not after fetch_vectors
  const Clock::time_point staged = Clock::now();
  vector_stats_.pack_ns += nanoseconds(read, staged);
  Status s = upload(*set.range, std::span<const std::byte>(pack_bytes_));
  const Clock::time_point ended = Clock::now();
  vector_stats_.upload_ns += nanoseconds(staged, ended);
  if (!s.ok()) {
    Error e = std::move(s).take_error();
    e.message = "the four vectors: " + e.message;
    return e;
  }
  ++vector_stats_.uploads;
  vector_stats_.payload_bytes += vector_layout.payload_bytes;
  vector_stats_.pad_bytes += vector_layout.range_bytes - vector_layout.payload_bytes;
  return {};
}


// The device buffers of a layer shaped like `like`, empty until the refill writes them: the int8 rows and their scales
// (a W4A8 layer's rows are decoded into the same shape at its birth, so it is int8-shaped here), or the dense weight in
// the activation type with its bias beside it. Nothing else rides a set: the run's scratch is the streaming block's.
Result<LinearDevice> H3Block::Impl::allocate_like(const LinearDevice& like, const std::string& what) {
  const auto fail = [&what](Error e) {
    e.message = what + ": " + e.message;
    return e;
  };
  if (like.int8) {
    if (like.bias) return fail(make_error(Errc::Unsupported, what + ": a W8A8 layer with a bias has no resident set"));
    Result<LinearDevice> made = allocate_int8_like(like, what);
    return made;
  }
  Result<host::Buffer> weight = ctx->allocate(std::max<std::uint64_t>(like.weight.size_bytes(), 16));
  if (!weight) return fail(std::move(weight).take_error());
  LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, like.out, like.in, like.group};
  if (like.bias) {
    Result<host::Buffer> bias = ctx->allocate(std::max<std::uint64_t>(like.bias->size_bytes(), 16));
    if (!bias) return fail(std::move(bias).take_error());
    device.bias.emplace(std::move(bias).value());
    if (like.bias_act) {
      Result<host::Buffer> bias_act = ctx->allocate(std::max<std::uint64_t>(like.bias_act->size_bytes(), 16));
      if (!bias_act) return fail(std::move(bias_act).take_error());
      device.bias_act.emplace(std::move(bias_act).value());
    }
  }
  return device;
}

Status H3Block::Impl::make_resident(std::uint32_t blocks,
                                    const std::function<std::unique_ptr<BlockWeightSource>(std::uint32_t)>& source_for,
                                    const std::function<bool()>& cancel) {
  // Set 0 is what the block was born with (the reload of block 0 at create): its buffers move into the table, and every
  // other set is cloned from its shapes and filled by the refills - the same writes the streaming block pays per pass,
  // paid once here. The working `linears` and `vectors` end empty; `use_resident` swaps a set in before the block runs.
  const auto what_for = [](std::uint32_t j) { return strf("resident set %u", j); };
  const auto give_up = [&]() {
    // the working vectors are empty leftovers; set 0 goes back in and the streaming fallback keeps its born block
    linears = std::move(resident_sets_[0]);
    vectors = std::move(resident_vectors_[0]);
    resident_sets_.clear();
    resident_vectors_.clear();
    resident_set_ = kNoResidentSet;
  };
  resident_sets_.resize(blocks);
  resident_vectors_.resize(blocks);
  resident_sets_[0] = std::move(linears);
  resident_vectors_[0] = std::move(vectors);
  for (std::uint32_t j = 1; j < blocks; ++j) {
    if (cancel && cancel()) {
      give_up();
      return make_error(Errc::Cancelled, "cancelled while the resident sets loaded");
    }
    // a fresh set shaped like set 0: the layer devices carry empty buffers the refill writes (the same writes the
    // streaming block pays per pass, paid once here), and the vectors carry buffers the reload uploads into
    std::vector<std::optional<LinearDevice>> fresh(kLinearSlotCount);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      if (!resident_sets_[0][i]) continue;
      const std::string layer_what =
          strf("%s, layer '%s'", what_for(j).c_str(), linear_slot_name(static_cast<LinearSlot>(i)));
      Result<LinearDevice> made = allocate_like(*resident_sets_[0][i], layer_what);
      if (!made) {
        give_up();
        return std::move(made).take_error();
      }
      fresh[i].emplace(std::move(made).value());
    }
    // the fresh set's own vectors: four buffers, or its own allocation (never a resident set's)
    Result<VectorSet> made_vectors = make_vector_set(what_for(j));
    if (!made_vectors) {
      give_up();
      return std::move(made_vectors).take_error();
    }
    VectorSet fresh_vectors = std::move(made_vectors).value();
    std::swap(linears, fresh);
    std::swap(vectors, fresh_vectors);
    const std::unique_ptr<BlockWeightSource> source = source_for(j);
    if (Status s = reload(*source); !s.ok()) {
      std::swap(linears, fresh);
      std::swap(vectors, fresh_vectors);
      give_up();
      return s;
    }
    std::swap(linears, fresh);
    std::swap(vectors, fresh_vectors);
    resident_sets_[j] = std::move(fresh);
    resident_vectors_[j] = std::move(fresh_vectors);
    // Drain each block's upload so the vendor runtime reuses one staging buffer instead of
    // accumulating concurrent pinned staging allocations across 20+ blocks. A drain the device refuses means
    // this set's upload is not known to have landed: the error comes back and the table does not keep the set
    // as a usable one (the block goes back to its born set, as after any other load that stopped).
    if (Status s = ctx->synchronize(); !s.ok()) {
      give_up();
      Error e = std::move(s).take_error();
      e.message = strf("%s, the drain after its upload: ", what_for(j).c_str()) + e.message;
      return e;
    }
  }
  return {};
}

Status H3Block::Impl::use_resident(std::uint32_t index) {
  if (resident_set_ == index) return {};
  // the set the working vectors hold is the one `resident_set_` names: its content goes back to its own slot first
  // (a plain swap against the incoming set would walk every set's content one slot per use), then the incoming set
  // comes to the working vectors
  if (resident_set_ != kNoResidentSet) {
    std::swap(linears, resident_sets_[resident_set_]);
    std::swap(vectors, resident_vectors_[resident_set_]);
  }
  std::swap(linears, resident_sets_[index]);
  std::swap(vectors, resident_vectors_[index]);
  resident_set_ = index;
  {  // the arena-stats flag doubles as the resident walk's trace
    static const bool trace = [] {
      const char* gate = std::getenv("ZETHUS_Q6K_ARENA_STATS");
      return gate != nullptr && gate[0] != 0;
    }();
    if (trace) {
      std::fprintf(stderr, "[h3set] use %u: linears %zu slots, vectors %zu buffers", index, linears.size(), vectors.slot.size());
      std::fputc(10, stderr);
    }
  }
  return {};
}

bool H3Block::Impl::resident_ready() const noexcept { return !resident_sets_.empty(); }

std::uint64_t H3Block::Impl::second_set_bytes() const noexcept {
  // what allocate_int8_like and make_vector_set make for the second set: the int8 layers' rows and scales, and the vectors' way up
  std::uint64_t bytes = packed_vectors ? vector_layout.range_bytes : 0;
  for (std::size_t i = 0; i < kVectorSlotCount && !packed_vectors; ++i) {
    bytes += vector_layout.bytes[i] > 16 ? vector_layout.bytes[i] : 16;
  }
  // measured on a set that holds its layers: the working one, or the table's first (asked_layers)
  const std::vector<std::optional<LinearDevice>>& layers = asked_layers();
  if (layers.size() != kLinearSlotCount) return 0;
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    if (!layers[i] || adaln_left_alone(i) || !layers[i]->int8 || layers[i]->w4a8) continue;
    bytes += layers[i]->weight.size_bytes();
    if (layers[i]->wscale) bytes += layers[i]->wscale->size_bytes();
  }
  return bytes;
}

Result<H3Block> H3Block::create(host::Context& context, const BlockDims& dims, DType activation, BlockWeightSource& weights,
                                BlockOptions options, bool with_adaln, bool with_gate) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("H3 block: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (dims.hidden == 0 || dims.heads == 0 || dims.head_dim == 0 || dims.ffn == 0 || dims.time_dim == 0) {
    return make_error(Errc::InvalidArgument, "H3 block: every dimension must be non-zero");
  }
  if (dims.rope_pairs == 0 || 2ull * dims.rope_pairs > dims.head_dim) {
    return make_error(Errc::InvalidArgument, strf("H3 block: %u rotated pairs do not fit a head of %u channels", dims.rope_pairs, dims.head_dim));
  }
  if (!(dims.norm_eps >= 0.0F) || !std::isfinite(dims.norm_eps)) {
    return make_error(Errc::InvalidArgument, "H3 block: norm_eps must be finite and not negative");
  }

  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  impl->adaln = with_adaln;
  impl->gated = with_gate;
  impl->int8_bias_allowed = impl->options.int8_bias;

  // The four norm vectors, separate or one packed range (BlockOptions::vector_upload): the option, else - where a creator opted in to the
  // diagnostic - the environment variable, else separate, the verified path. Decided once, here: the pack buffer is made with the block.
  {
    using Mode = BlockOptions::VectorUpload;
    Mode mode = impl->options.vector_upload;
    if (mode == Mode::Auto) {
      mode = Mode::Separate;
      if (const char* text = std::getenv("ZETHUS_VECTOR_PACK"); text != nullptr) {
        const std::string_view named(text);
        if (named == "packed") mode = Mode::Packed;
      }
    }
    impl->packed_vectors = mode == Mode::Packed;
    if (impl->packed_vectors) {
      impl->pack_bytes_.assign(static_cast<std::size_t>(impl->vector_layout.range_bytes), std::byte{0});
      ++impl->vector_stats_.staging_allocations;
      impl->vector_stats_.pack_buffer_bytes = impl->vector_layout.range_bytes;
    }
  }

  // W8A8 or W8A16 for the int8 layers: the option, else the diagnostic environment variable, else W8A8 where the source and the backend allow
  // it (decided once, here, because the two keep different bytes on the device).
  bool int8_layers = false;  // the layers that can run W8A8 do
  bool int8_forced = false;  // and one that cannot is an error
  {
    using Mode = BlockOptions::Int8Linear;
    Mode mode = impl->options.int8_linear;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_H3_LINEAR"); text != nullptr) {
        const std::string_view named(text);
        if (named == "w8a8") mode = Mode::W8A8;
        if (named == "w8a16") mode = Mode::W8A16;
      }
    }
    if (const char* text = std::getenv("ZETHUS_H3_INT8_CHUNK_ROWS"); text != nullptr && *text != '\0') {
      impl->int8_chunk_rows = std::strtoull(text, nullptr, 10);
    }
    if (mode == Mode::W8A8 && activation != DType::BF16) {
      return make_error(Errc::Unsupported, strf("H3 block: W8A8 layers need bfloat16 activations, not %s", dtype_name(activation)));
    }
    if (mode != Mode::W8A16 && activation == DType::BF16) {
      if (Status s = impl->probe_int8(); !s.ok()) return std::move(s).take_error();
      int8_layers = impl->int8_support == StageOps::Int8Support::Yes;
      if (!int8_layers && mode == Mode::W8A8) {
        return make_error(Errc::Unsupported,
                          "H3 block: W8A8 layers were asked for, and the backend has no ROTATE_QUANT_INT8, DEQUANT_ACC or I8 x I8 -> I32 GEMM for this device");
      }
      int8_forced = mode == Mode::W8A8;
    }
  }

  // q and k's norm and RoPE as one operation (ABI 1.11): the option, else the diagnostic environment variable, else where the backend has it
  // for this activation type and head width. The bits are the chain's either way.
  {
    using Mode = BlockOptions::HeadRope;
    Mode mode = impl->options.head_rope;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_H3_HEAD_ROPE"); text != nullptr) {
        const std::string_view named(text);
        if (named == "off") mode = Mode::Off;
        if (named == "on") mode = Mode::On;
      }
    }
    if (mode != Mode::Off) {
      host::trace_mark("h3b_head_rope_begin");
      if (Status s = impl->probe_head_rope(dims.rope_pairs); !s.ok()) return std::move(s).take_error();
      host::trace_mark("h3b_head_rope_done");
      impl->fused_head_rope = impl->head_rope_support == StageOps::HeadRopeSupport::Yes;
      if (!impl->fused_head_rope && mode == Mode::On) {
        return make_error(Errc::Unsupported,
                          strf("H3 block: HEAD_ROPE was asked for, and the backend has none for %s activations and heads of %u channels with %u rotated pairs",
                               dtype_name(activation), dims.head_dim, dims.rope_pairs));
      }
    }
  }

  // The SwiGLU over fc1's two int32 products as one operation (ABI 1.12): the option, else the diagnostic environment variable, else where the
  // layers can run W8A8 and the backend has the operation for this activation type. It only applies to a layer that does run W8A8 (see
  // feed_forward_phase), and the bits are the chain's either way.
  {
    using Mode = BlockOptions::SwigluAcc;
    Mode mode = impl->options.swiglu_acc;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_H3_SWIGLU_ACC"); text != nullptr) {
        const std::string_view named(text);
        if (named == "off") mode = Mode::Off;
        if (named == "on") mode = Mode::On;
      }
    }
    if (mode != Mode::Off && int8_layers) {
      host::trace_mark("h3b_swiglu_begin");
      if (Status s = impl->probe_swiglu(); !s.ok()) return std::move(s).take_error();
      host::trace_mark("h3b_swiglu_done");
      impl->fused_swiglu = impl->swiglu_support == StageOps::SwigluSupport::Yes;
    }
    if (mode == Mode::On && !impl->fused_swiglu) {
      if (!int8_layers) return make_error(Errc::Unsupported, "H3 block: SWIGLU_ACC was asked for, and the block does not run W8A8 layers");
      return make_error(Errc::Unsupported,
                        strf("H3 block: SWIGLU_ACC was asked for, and the backend has none for %s activations", dtype_name(activation)));
    }
  }

  // The layers an NVFP4 checkpoint stores, on the card's 4-bit units (ABI 1.19): the option, else the diagnostic environment variable, else the default
  // below, where the backend has QUANT_NVFP4 and GEMM_NVFP4 for this activation type (a probe asks, once, at the first layer the source stores as NVFP4, so
  // a model that is not NVFP4 never probes). The bytes on the device differ (codes, not a decoded weight), so it is decided once, here.
  {
    using Mode = BlockOptions::Nvfp4Compute;
    Mode mode = impl->options.nvfp4_compute;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_NVFP4_COMPUTE"); text != nullptr) {
        const std::string_view named(text);
        if (named == "fp4") mode = Mode::Fp4;
        if (named == "dequant") mode = Mode::Dequant;
      }
    }
    impl->fp4_asked = mode == Mode::Fp4;
    if (mode == Mode::Auto) mode = kAutoNvfp4Compute;
    impl->fp4_wanted = mode == Mode::Fp4;
  }

  host::trace_mark("h3b_create_begin");
  // layers, one at a time: decode straight to the activation type, upload, drop the host copy
  impl->linears.reserve(kLinearSlotCount);
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    if ((slot == LinearSlot::Adaln && !with_adaln) || (slot == LinearSlot::Gate && !with_gate)) {
      impl->linears.emplace_back(std::nullopt);
      continue;
    }
    const std::string what = strf("layer '%s'", linear_slot_name(slot));
    const LayerShape want = expected_shape(slot, dims);
    if (impl->fp4_wanted) {
      // a layer the source stores as NVFP4 codes and the 4-bit product takes is kept as codes, with a weight buffer beside them for the blocks that bring this
      // layer in 16 bits (nothing is decoded on the host: the codes go up as they are)
      Result<Nvfp4Linear> nvfp4 = weights.linear_nvfp4(slot);
      if (nvfp4.ok() && !impl->fp4_probed) {
        // the first layer the source stores as NVFP4: ask the backend (once) whether it has the 4-bit units for this activation type
        impl->fp4_probed = true;
        if (Status s = impl->probe_fp4(); !s.ok()) return std::move(s).take_error();
        impl->fp4_mode = impl->fp4_support == StageOps::Fp4Support::Yes;
        if (!impl->fp4_mode && impl->fp4_asked) {
          return make_error(Errc::Unsupported, strf("H3 block: the 4-bit product was asked for, and the backend has no QUANT_NVFP4 and GEMM_NVFP4 for %s activations",
                                                    dtype_name(activation)));
        }
      }
      if (nvfp4.ok() && impl->fp4_mode) {
        if (impl->fp4_slot(slot, want) && nvfp4.value().bias.empty()) {
          Result<host::Buffer> weight = context.allocate(std::max<std::uint64_t>(static_cast<std::uint64_t>(want.out) * want.in * dtype_size(activation), 16));
          if (!weight) {
            Error e = std::move(weight).take_error();
            e.message = what + ": " + e.message;
            return e;
          }
          LinearDevice device{std::move(weight).value(), std::nullopt, std::nullopt, want.out, want.in, 0};
          Status placed = impl->refill_nvfp4_layer(device, what, nvfp4.value(), want.out, want.in, true);
          if (placed.ok()) {
            impl->nvfp4_model = true;
            impl->linears.push_back(std::move(device));
            continue;
          }
          if (placed.error().code != Errc::Unsupported) return std::move(placed).take_error();
        }
      } else if (!nvfp4.ok() && nvfp4.error().code != Errc::Unsupported) {
        Error e = std::move(nvfp4).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
    }
    if (int8_layers && slot != LinearSlot::Adaln) {
      // a layer the source stores as W4A8 indices (ABI 1.20): they go up as they are and the int8 rows of a W8A8 layer are formed from them on the device
      {
        Result<W4a8Linear> w4a8 = weights.linear_w4a8(slot);
        if (w4a8.ok()) {
          Result<LinearDevice> made = impl->upload_w4a8_layer(what, w4a8.value(), want.out, want.in);
          if (made) {
            impl->linears.push_back(std::move(made).value());
            continue;
          }
          Error why = std::move(made).take_error();  // upload_w4a8_layer names the layer
          if (why.code != Errc::Unsupported || int8_forced) return why;
        } else if (w4a8.error().code != Errc::Unsupported) {
          Error e = std::move(w4a8).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
      }
      // the int8 rows as the checkpoint stores them, uploaded as they are; a layer the source or the operations cannot take runs W8A16
      Result<QuantizedLinear> quantized = weights.linear_quantized(slot);
      if (quantized) {
        Result<LinearDevice> made = impl->upload_int8_layer(what, quantized.value(), want.out, want.in);
        if (made) {
          impl->linears.push_back(std::move(made).value());
          continue;
        }
        Error why = std::move(made).take_error();  // upload_int8_layer names the layer
        if (why.code != Errc::Unsupported || int8_forced) return why;
      } else {
        Error why = std::move(quantized).take_error();
        if (why.code != Errc::Unsupported || int8_forced) {
          why.message = what + ": " + why.message;
          return why;
        }
      }
    }
    Result<EncodedLinear> layer = weights.linear_encoded(slot, activation);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    Result<LinearDevice> device = impl->upload_encoded_layer(what, layer.value(), want.out, want.in);
    if (!device) return std::move(device).take_error();
    impl->linears.push_back(std::move(device).value());
  }  // the layer's host copy is gone here, before the next one is read

  host::trace_mark("h3b_linears_done");
  // the four norm weights, float32 on the device: four buffers and four uploads, or one range and one (BlockOptions::vector_upload)
  {
    Result<VectorSet> set = impl->make_vector_set("the block");
    if (!set) return std::move(set).take_error();
    if (Status s = impl->upload_vectors(set.value(), weights, false, 0); !s.ok()) return std::move(s).take_error();
    impl->vectors = std::move(set).value();
  }

  // one rotation matrix per ConvRot group in use, in the activation type (its entries are exact in every float type)
  for (const std::optional<LinearDevice>& layer : impl->linears) {
    if (!layer || layer->int8) continue;  // a W8A8 layer rotates inside ROTATE_QUANT_INT8
    if (Status s = impl->ensure_hadamard(layer->group); !s.ok()) return std::move(s).take_error();
  }
  if (impl->any_w4a8()) {
    // the decodes queued above read the resident cache's arenas and the shared scratches: what the first prefetch's copies into those wait for (see activation_mark)
    Result<std::uint64_t> mark = context.mark();
    if (!mark) return std::move(mark).take_error();
    impl->activation_mark = mark.value();
  }
  host::trace_mark("h3b_create_done");
  return H3Block(std::move(impl));
}

}  // namespace zethus::h3

#undef ZB_TRY
