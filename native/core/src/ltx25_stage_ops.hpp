// The device operations an LTX 2.5 stage is made of, and the attention that is built from them: what the block runner
// (ltx25_block.cpp) and the audio/video cross attention (ltx25_joint.cpp) share, so that there is one implementation of each
// operation and of the attention, and a stage that is verified against the engine is verified for every user of it. Internal to
// zethus_ltx25; it is not installed and not part of the library's interface.
//
// A StageOps works on one context in one activation type (F32 or BF16) for one head layout (heads x head_dim) and one norm epsilon.
// Every method is one or a few plugin calls on buffers the caller owns; none of them allocates except ensure_rot() and
// AttentionScratch::ensure(). The ConvRot rotation of the last input is cached (a layer's rotated input is reused by the layers that
// read the same source) and every method that overwrites a buffer that may have been a source invalidates that cache.
#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ltx25_branch.hpp"
#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_bank_pool.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_q6k_pack.hpp"
#include "zethus/core/ltx25_weights.hpp"

namespace zethus::ltx25::detail {

using host::BufferRef;

// One linear layer on the device: the weight in the activation type, the bias (when there is one) in float32 and, when the activation
// type is narrower than float32, once more in the activation type (the bias of a layer whose product is stored in that type: it joins the
// product before the one rounding, see run_biased_gemm).
struct LinearDevice {
  host::Buffer weight;
  std::optional<host::Buffer> bias;      // float32
  std::optional<host::Buffer> bias_act;  // the activation type; only for a narrow activation type
  std::uint32_t out{0};
  std::uint32_t in{0};
  std::uint32_t group{0};            // ConvRot group size; 0: the layer takes its input as it is
  // A W8A8 layer (ABI 1.9, StageOps::upload_int8_layer): `weight` then holds the int8 rows as the checkpoint stores them (already rotated by
  // the ConvRot matrix), [out, in], and `wscale` their float32 scales, [out]. Such a layer has a group of 256 and a bias only where int8_bias_allowed says so, and is applied by
  // int8_product instead of the GEMM of the activation type.
  std::optional<host::Buffer> wscale{};  // `{}` so that the layers built from a weight alone, `LinearDevice{weight, ..., group}`, are complete
  bool int8{false};                      // aggregates under GCC's -Wmissing-field-initializers
  // ABI 1.20: a W8A8 layer whose int8 rows are formed on the device from 4-bit indices (StageOps::refill_w4a8_layer, DEQUANT_W4A8) rather than copied: it waits for its
  // block in the layer's own standby (Standby::Kind::W4a8: the indices, the group scales, the codebook and the row scales, decoded into `weight` at the activation), not in
  // a second set of int8 layers.
  bool w4a8{false};
  // ABI 1.21: a W8A8 layer whose int8 rows (and their row scales) sit in the resident cache (StageOps::q6k_cache) instead of in `weight` (and
  // `wscale`): the product reads the cache entries (StageOps::int8_rows_ref / ::int8_wscale_ref), and the buffers `weight` and `wscale` hold,
  // stay what the last uncached fill left them (they are read only where the cache field is empty). The entries never expire while the stage
  // lives, so a block whose rows were once cached is never copied over the bus again.
  std::optional<std::size_t> weight_cache, wscale_cache;

  // A low-rank adapter beside the layer (Z-179, StageOps::add_branches): the layer's output gets `factor * B (A x)` added, A being [rank, in] and B
  // [out, rank] in the activation type, x the layer's input as the layer received it (not its ConvRot rotation, not its int8 quantization). The
  // layer's weight is untouched. The buffers are kept between uses and replaced only by a larger rank's.
  using Branch = DeviceBranch;

  // Streaming ahead (StageOps::prefetch_layer, ABI 1.10): what the layer is to hold next, on its way to the device while the layer is in use.
  // The buffers are made by the first prefetch and kept. A layer that is int8 in the checkpoint waits as its rows and scales (Quantized) and
  // DEQUANT_INT8 forms the weight in `weight` from them when the layer is activated; any other layer waits as the weight itself (Encoded), in
  // the activation type, and the buffer is swapped with `weight`. A W8A8 layer (`int8`) waits as its rows and scales too, but they are what the
  // layer's product reads, so nothing is decoded: `weight` (the rows) and `wscale` are swapped with the standby's `weight` and `scale` (Int8).
  // Either way the biases are swapped with the layer's.
  struct Standby {
    // Nvfp4 (ABI 1.18): the layer's packed codes and swizzled block scales wait (in these buffers, or named in the resident cache), and
    // DEQUANT_NVFP4 forms the weight in `weight` from them when the layer is activated.
    enum class Kind : std::uint8_t { None, Quantized, Encoded, BlockQuant, Int8, Nvfp4, W4a8 };
    Kind kind{Kind::None};
    std::optional<host::Buffer> nvfp4_codes;   // Nvfp4: the packed E2M1 codes, [out, in / 2] bytes
    std::optional<host::Buffer> nvfp4_scales;  // Nvfp4: the swizzled E4M3 block scales, scale_storage_bytes(out, in)
    std::optional<std::size_t> nvfp4_codes_cache, nvfp4_scales_cache;  // Nvfp4: the cache entries, for the part that already sits in the resident cache
    double nvfp4_scalar{0.0};                  // Nvfp4: the tensor scale
    bool nvfp4_fp4{false};                     // Nvfp4: the layer is activated as codes for the 4-bit product (LinearDevice::Fp4) and nothing is decoded
    // W4a8 (ABI 1.20): the layer's packed 4-bit indices ([out, in / 2] bytes), group scales ([out, in / 16] E4M3 bytes) and 16-entry codebook wait (in these buffers, or named in
    // the resident cache), with the row scales in `scale`; DEQUANT_W4A8 forms the int8 rows in `weight` from them when the layer is activated, and `scale` is swapped with `wscale`.
    std::optional<host::Buffer> w4a8_codes, w4a8_scales, w4a8_book;
    std::optional<std::size_t> w4a8_codes_cache, w4a8_scales_cache;
    std::optional<host::Buffer> q;       // Quantized: the int8 rows, [out, in]
    std::optional<host::Buffer> scale;   // Quantized and Int8: the rows' float32 scales, [out]
    std::optional<host::Buffer> weight;  // Encoded: the weight in the activation type, as `weight` holds it; Int8: the int8 rows, as `weight` holds them
    // Int8, when the rows (and their scales) were staged into the resident cache (StageOps::refill_int8_layer_async): the entries the
    // activation moves onto the layer (LinearDevice::weight_cache / ::wscale_cache) instead of the buffers it swaps.
    std::optional<std::size_t> weight_cache, wscale_cache;
    std::optional<host::Buffer> blocks;  // BlockQuant (ABI 1.15): the Q6_K blocks, [out, (in / 256) * 210] as bytes
    std::optional<std::size_t> blocks_cache;  // BlockQuant, when the blocks already sit in the resident cache: its index there
    std::optional<host::Buffer> bias;    // float32, when the layer has a bias
    std::optional<host::Buffer> bias_act;
    // The adapters the layer is to carry next (StageOps::prefetch_branches): swapped with `branches` when the layer is activated.
    std::vector<Branch> branches{};
  } standby{};

  // The adapters beside the layer now, in stack order; none for a layer no adapter addresses.
  std::vector<Branch> branches{};

  // ABI 1.19 (BlockOptions::nvfp4_compute): a layer an NVFP4 checkpoint stores, kept as it is stored for the card's 4-bit product (StageOps::fp4_product). While
  // `active` the layer's product reads these, not `weight`: the packed E2M1 codes, [out, in / 2] bytes, and the swizzled E4M3 block scales (the layer's own
  // buffers, which streaming swaps with the standby's, or entries of the resident cache), and `scalar`, the tensor scale that joins the product's alpha. `weight`
  // keeps its size beside them, because the next block may bring this layer in 16 bits, and a layer that is not active is multiplied through `weight` as it always
  // was. Every function that writes the layer another way clears `active`.
  struct Fp4 {
    bool active{false};
    std::optional<host::Buffer> codes, scales;
    std::optional<std::size_t> codes_cache, scales_cache;  // StageOps::q6k_cache indices, when the bytes sit in the resident cache instead
    double scalar{0.0};
  } fp4{};
};

class StageOps {
 public:
  StageOps(host::Context& context, DType activation, BlockOptions block_options, std::uint32_t head_count, std::uint32_t head_width,
           float epsilon, const char* stage_label);

  host::Context* ctx;
  DType act;
  BlockOptions options;
  std::uint32_t heads;
  std::uint32_t head_dim;
  float norm_eps;
  const char* label;  // what an error message names: "LTX 2.5 block", "LTX 2.5 cross attention"

  std::map<std::uint32_t, host::Buffer> hadamard;  // by ConvRot group size, in the activation type

  // The ConvRot rotation of the last source, kept in `rot`, so that projections of one input rotate it once.
  struct RotationCache {
    const host::Buffer* source{nullptr};
    std::uint64_t rows{0};
    std::uint64_t cols{0};
    std::uint32_t group{0};
    bool valid{false};
    // What is cached: the rotated activations in `rot` (false) or, for W8A8 layers, the rotated and quantized ones in `qact` and `qscale` (true).
    bool quantized{false};
  } rotation;
  std::optional<host::Buffer> rot;
  std::uint64_t rot_elements{0};
  // A column of ones in the activation type, at least as long as the largest biased product so far (see run_biased_gemm).
  std::optional<host::Buffer> ones;
  std::uint64_t ones_rows{0};

  std::uint64_t act_bytes() const noexcept { return dtype_size(act); }
  std::uint32_t inner() const noexcept { return heads * head_dim; }

  // "<label>, <stage>: <message>"
  Error stage_error(const char* stage, Error e) const;

  Status upload_into(const host::Buffer& dst, DType type, std::span<const float> values);
  Result<host::Buffer> upload_new(DType type, std::span<const float> values);

  // The query rows of one piece of the attention score matrix (see BlockOptions::score_budget_elements).
  std::uint64_t score_rows(std::uint64_t tokens, std::uint64_t key_tokens) const noexcept;

  // The rotation scratch holds at least `elements` activations (replaced, not grown in place, so a failed allocation leaves the old one).
  Status ensure_rot(std::uint64_t elements);
  // The column of ones holds at least `rows` ones.
  Status ensure_ones(std::uint64_t rows);
  // The rotation matrix of a ConvRot group, once.
  Status ensure_hadamard(std::uint32_t group);
  // What the stage keeps for the largest call it has run, given back (Z-320): the rotation scratch and the column of ones (what the ltx25 joint block
  // makes), the adapters' first-product scratch, and the quantized activation with its scales and the two int32 sums. Those last four are made only by the
  // h3 block's int8 path (ensure_quant, ensure_acc and ensure_acc2 are called from h3_block.cpp alone), so the ltx25 path never reaches them; they are named
  // here so that a stage that comes to use them is not left holding them. Every one is made again, at the size a later call asks for, by the ensure
  // functions above (or by the adapters), and the rotation cache is not valid any more. The rotation matrices stay (a group's matrix is the group's
  // squared, not the sequence's). The caller waits for the context first: nothing that reads one of these buffers is still queued.
  void release_activation_scratch();

  using GemmShape = detail::GemmShape;
  Status gemm(const GemmShape& g, const BufferRef& a, const BufferRef& b, const BufferRef& c);
  Status run_op(const zethus_op_desc& d, std::initializer_list<BufferRef> refs);
  zethus_op_desc op_desc(zethus_op_kind kind, DType type, std::uint64_t rows, std::uint64_t cols) const;

  // dst = rms_norm?(src) * (1 + scale) + shift over `rows` rows from row `row0`, scale and shift being rows `scale_row` and
  // `shift_row` (each `cols` wide) of the float32 table `vec`.
  Status modulate(const host::Buffer& src, const host::Buffer& dst, std::uint64_t row0, std::uint64_t rows, std::uint64_t cols, bool rms,
                  const host::Buffer& vec, std::uint64_t scale_row, std::uint64_t shift_row);
  // In place: x = rms_norm(x) * weight over rows of `cols`.
  Status rms_weighted(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols, const host::Buffer& weight);

  // ABI 1.11's HEAD_ROPE: in place, over `tokens` rows of heads * head_dim, every head's weighted RMS norm (`weight`, [head_dim] float32) and
  // then the split-half RoPE of its first 2 * pairs channels, from the angles `cos` and `sin` ([tokens, pairs] in the activation type).
  // The same bits as rms_weighted over tokens * heads rows followed by the exchange-matrix product, the two products with the expanded
  // tables and the sum. Errc::Unsupported means the backend does not run this shape (probe_head_rope has said so before).
  Status head_rope(const host::Buffer& x, const host::Buffer& weight, const host::Buffer& cos, const host::Buffer& sin, std::uint64_t tokens,
                   std::uint32_t pairs);
  // Whether the backend has HEAD_ROPE for this activation type and `pairs` rotated pairs of a head: unknown until probe_head_rope has asked.
  // It asks with one small operation on scratch buffers (whose contents it does not set: what is asked is what the backend accepts) and
  // never fails because the operation is missing, only when the scratch cannot be allocated.
  enum class HeadRopeSupport : std::uint8_t { Unknown, Yes, No };
  HeadRopeSupport head_rope_support{HeadRopeSupport::Unknown};
  Status probe_head_rope(std::uint32_t pairs);
  Status bias_add(const host::Buffer& x, DType type, std::uint64_t rows, std::uint64_t cols, const host::Buffer& bias);
  Status gelu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols);
  // [tokens, heads * head_dim] to head-major [heads, tokens, head_dim], with split RoPE when `cos` and `sin` (float32, [heads, tokens,
  // head_dim / 2]) are given.
  Status heads_split(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, const host::Buffer* cos, const host::Buffer* sin);
  // y[t, h*d + i] = x[h, t, i] * 2 * sigmoid(gate[t, h])
  Status heads_merge_gated(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, const host::Buffer& gate);
  // x = x + a * gate over `rows` rows of `cols` from row `row0`, the gate being row `gate_row` (`cols` wide) of the float32 table `vec`.
  Status gated_residual(const host::Buffer& x, const host::Buffer& a, std::uint64_t row0, std::uint64_t rows, std::uint64_t cols,
                        const host::Buffer& vec, std::uint64_t gate_row);

  // The input a layer's product reads: the source itself, or its ConvRot rotation (computed once per source), or, for a W8A8 layer, the
  // rotated and quantized activation (an int8 [rows, in] buffer; its row scales are in `qscale`), computed once per source as well.
  Result<BufferRef> input_for(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows);
  // dst[rows, out] = input(src)[rows, in] . weight^T + bias, dst holding `dst_type`. A bias on a product stored in a narrow activation type
  // is summed into the product before its one rounding (run_biased_gemm); a result in float32 gets the float32 bias added after it. The adapters
  // beside the layer (LinearDevice::branches) are added to the finished product, one after the other (add_branches).
  Status linear(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type);
  // The product and bias alone, without the adapters: what linear did before there were any.
  Status linear_product(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type);

  // ------------------------------------------------------------------------------------------ low-rank adapters (Z-179)
  // For each of layer.branches in order: t[rows, rank] = src[rows, in] . A^T, then dst[rows, out] += factor * (t . B^T). Two products in the
  // activation type (the reference's: the adapter's factors are cast to the model's type and the branch is an addmm onto the finished output),
  // the second accumulating in float32 onto what `dst` holds with one rounding to `dst_type`. `src` is the input as the layer received it.
  Status add_branches(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type);
  // Writes the branches into a fresh destination (beta 0), for a fused slot whose parts are split afterwards. `parts` writes each part's
  // [rows, out/parts] block contiguously (part-major), so the caller's flat offset part*rows*(out/parts) reaches it.
  Status add_branches_written(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst, DType dst_type,
                              std::uint32_t parts = 1);
  // The adapters of `factors` written into the layer's own set (fill_device_branches): the layer's shape is checked against every adapter's
  // before anything is written, a factor stored in another type than the activation's is converted on the host, and the copies are done at
  // once (the context is idle) ...
  Status refill_branches(LinearDevice& device, const std::string& what, std::span<const LowRankFactors> factors);
  // ... and the adapters for the activation after next (streaming ahead), queued behind `after_mark` into the layer's standby set.
  Status prefetch_branches(LinearDevice& device, const std::string& what, std::span<const LowRankFactors> factors, std::uint64_t after_mark);
  // The scratch the first product of a branch writes ([rows, widest rank] in the activation type), grown to the largest asked for.
  std::optional<host::Buffer> branch_t;

  // The layer as the weight source decoded it, checked against the shape the stage needs and uploaded (the host copy is the
  // caller's to drop). `what` names the layer in messages.
  Result<LinearDevice> upload_layer(const std::string& what, const LinearWeights& w, std::uint32_t want_out, std::uint32_t want_in);
  // The same for a layer the source already stored in the activation type (EncodedLinear): its bytes go to the device as they are.
  Result<LinearDevice> upload_encoded_layer(const std::string& what, const EncodedLinear& w, std::uint32_t want_out, std::uint32_t want_in);
  // The checks both of those make: the shape the stage needs, the storage type, the byte count, the bias, the ConvRot group.
  Status check_encoded_layer(const std::string& what, const EncodedLinear& w, std::uint32_t want_out, std::uint32_t want_in) const;
  // The same layer's bytes written into the buffers of a layer of the same shape that is already on the device (streaming blocks
  // through one set of buffers): the weight in place, the bias in place; a layer that changes shape, group or bias presence is refused.
  Status refill_encoded_layer(LinearDevice& device, const std::string& what, const EncodedLinear& w, std::uint32_t want_out, std::uint32_t want_in);

  // The twin of refill_encoded_layer for a layer left as the checkpoint stores it (QuantizedLinear): the int8 rows and the row scales go to
  // the device as they are (a quarter of the bytes of a float32 weight, half of a bfloat16 one, no host decode) and one DEQUANT_INT8
  // (ABI 1.6) forms the weight in the activation type, in the weight buffer of the layer it replaces: the same bytes the host decode
  // would have uploaded. The checks are refill_encoded_layer's. Errc::Unsupported, with nothing written, means the backend has no such
  // operation for this activation type (it is remembered: the next calls answer at once); the caller decodes that layer on the host.
  Status refill_quantized_layer(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in);
  // One layer of a reload (Ltx25Block::reload, the joint block's cross attention): written into the buffers of `device`, decoded where
  // options.weight_decode says (when it is Auto, ZETHUS_WEIGHT_DECODE does: "host" or "device"): on the device from the int8 rows `quantized`
  // supplies, falling back to the host decode `encoded` supplies when the layer is not an int8 one, the source has no rows or the backend has no
  // DEQUANT_INT8 for the activation type (all of them Errc::Unsupported); Device makes that fall back an error. `counts` gets the layer, where it
  // was decoded. The bytes on the device are the same whichever way the layer went.
  Status reload_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                      const std::function<Result<QuantizedLinear>()>& quantized, const std::function<Result<EncodedLinear>()>& encoded,
                      WeightDecodeCounts& counts);
  // The twin of refill_quantized_layer for a layer left as a GGUF file stores it (BlockQuantLinear): the Q6_K blocks go to
  // the device as they are (210 bytes per 256 weights, no host decode) and one DEQUANT_Q6_K (ABI 1.15) forms the weight in
  // the activation type, in the weight buffer of the layer it replaces: the same bytes the host decode would have
  // uploaded. The checks are refill_quantized_layer's. Errc::Unsupported, with nothing written, means the backend has no
  // such operation for this activation type (it is remembered: the next calls answer at once); the caller decodes on the host.
  Status refill_blockquant_layer(LinearDevice& device, const std::string& what, const BlockQuantLinear& w, std::uint32_t want_out,
                                 std::uint32_t want_in);
  // reload_layer with a GGUF source added: the Q6_K blocks `blockquant` supplies are tried first (on the device, where
  // the weight decode choice allows), and Errc::Unsupported from them (a layer that is not Q6_K, a source with no blocks)
  // falls on to reload_layer's int8 and host ways, with the same choice rules.
  Status reload_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                      const std::function<Result<BlockQuantLinear>()>& blockquant,
                      const std::function<Result<QuantizedLinear>()>& quantized, const std::function<Result<EncodedLinear>()>& encoded,
                      WeightDecodeCounts& counts);
  // The twin of refill_quantized_layer for a layer left as an NVFP4 checkpoint stores it (Nvfp4Linear): the packed E2M1 codes and the swizzled
  // E4M3 block scales go to the device as they are (about 0.53 bytes per weight against 2 for bfloat16, no host decode) and one DEQUANT_NVFP4
  // (ABI 1.18) forms the weight in the activation type, in the weight buffer of the layer it replaces: the same bytes the host decode would have
  // uploaded. The checks are refill_quantized_layer's. Errc::Unsupported, with nothing written, means the backend has no such operation for this
  // activation type (it is remembered: the next calls answer at once); the caller decodes that layer on the host.
  // `as_fp4` keeps the codes for the 4-bit product instead (LinearDevice::Fp4: no decode, the layer's product reads the codes); Errc::Unsupported, with nothing
  // written, when the backend has no 4-bit units (fp4_support) or the layer has a bias.
  Status refill_nvfp4_layer(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out, std::uint32_t want_in,
                            bool as_fp4 = false);
  // Whether refill_quantized_layer has found the backend able to decode on the device: unknown until the first layer has tried.
  enum class DeviceDecode : std::uint8_t { Unknown, Yes, No };
  DeviceDecode device_decode{DeviceDecode::Unknown};
  // The same question for DEQUANT_Q6_K (refill_blockquant_layer, probe_q6k_decode).
  DeviceDecode q6k_decode{DeviceDecode::Unknown};
  // And for DEQUANT_NVFP4 (refill_nvfp4_layer).
  DeviceDecode nvfp4_decode{DeviceDecode::Unknown};
  // ABI 1.20: a layer a W4A8 checkpoint stores (W4a8Linear). The indices and group scales go to the device as they are (about 0.56 bytes per weight against 1 for the int8
  // rows, 2 for bfloat16) and one DEQUANT_W4A8 forms the int8 rows of a W8A8 layer in its `weight` buffer, the row scales going into `wscale`; the layer is applied exactly as
  // a W8A8 layer is (int8_product), so the rows are the ones the host decode would have uploaded. The first form makes the layer (LinearDevice::int8 and ::w4a8), the second
  // writes into the buffers of one that exists. A backend without DEQUANT_W4A8 (or one that declines it) has the rows decoded on the host and uploaded: the same bytes, and
  // the layer is the same layer. The checks are check_int8_layer's, and the layer has a bias only where int8_bias_allowed says so.
  Result<LinearDevice> upload_w4a8_layer(const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in);
  Status refill_w4a8_layer(LinearDevice& device, const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in);
  // The same question as nvfp4_decode, for DEQUANT_W4A8 (form_w4a8_rows).
  DeviceDecode w4a8_decode{DeviceDecode::Unknown};
  Status check_w4a8_layer(const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in) const;
  // The int8 rows of `w` into `rows` (out * in bytes): DEQUANT_W4A8 from the indices staged through the resident cache or the shared scratches, else the host decode.
  Status form_w4a8_rows(const W4a8Linear& w, const host::Buffer& rows);
  std::optional<host::Buffer> w4a8_book;  // the codebook of the layer being formed (16 float32), read by the DEQUANT_W4A8 queued right behind its upload

  // The resident Q6_K cache: the blocks of the layers this stage has decoded, kept on the device as they are (210 bytes
  // per 256 weights) so a later forward of the same checkpoint decodes them again without the upload. An entry is
  // known by the view it came from (the data pointer and size of a view into the mapped GGUF file name one tensor of
  // one file), entries are never evicted, and the cache grows only while the budget lasts: the device memory that was
  // free when the cache first filled, less a reserve for the dense weight workspace, the activations and the standby
  // set (ZETHUS_Q6K_CACHE_MB overrides the budget in MiB, 0 turns the cache off). A layer that does not fit is staged
  // through the scratch as before, so a small card streams where a large one holds.
  //
  // The entries live packed into arena buffers, not one allocation each (Z-267): a job-scale cache is some sixteen
  // hundred layer tensors, and freeing it at the end of a run was sixteen hundred device frees inside the cancel
  // law's 250 ms (about 0.13 ms each on the HIP runtime, 232-241 ms of a 245-255 ms unwind). Where an entry goes and how
  // large an arena is are ltx25_q6k_pack.hpp's (Z-299): entries are placed first fit at 256-byte-aligned offsets, so the
  // room left in an arena is used by a later entry that is small enough; and once the stage has been told how many
  // blocks it will see (q6k_cache_project, which the joint model calls after the first block) its arenas are as large
  // as ZETHUS_Q6K_ARENA_MB says (a diagnostic knob and not a setting; 0 keeps every arena at kQ6kSlabBytes, which is
  // Z-267's slab with first fit), the last of them cut to what is still expected. An entry names its arena by index, so
  // the arenas may move in their vector. The cache's byte budget still counts entry bytes as it did; an arena is never
  // larger than the part of the budget not yet reserved by arenas. Nothing is ever evicted or moved once staged, so a
  // staged copy's address is stable for the stage's life, and the decode reads the same bytes from the same contents it
  // read from a dedicated buffer: only the allocation's shape changed.
  struct Q6kCacheEntry {
    const std::byte* data{nullptr};
    std::size_t size{0};
    std::size_t slab{0};        // an index into q6k_slabs (the entry's arena)
    std::uint64_t offset{0};    // this entry's bytes inside the arena
  };
  static constexpr std::uint64_t kQ6kSlabBytes = 64ull << 20;  // the size of an arena when no plan stands
  std::vector<Q6kCacheEntry> q6k_cache;
  std::vector<host::Buffer> q6k_slabs;  // the arenas, in the order the packer opened them (an arena's index is its packer index)
  Q6kPacker q6k_packer;
  bool q6k_packer_ready{false};  // configured: the first placement does it, so the environment is read once and late
  // What the arenas have cost this stage, for the window that reads them (Z-299). Counted on every run (a few additions per arena), said on stderr only
  // under ZETHUS_Q6K_ARENA_STATS=1: a line for each arena the stage opens or fails to open, and q6k_cache_report's line per stage. Nothing here changes
  // a placement, an allocation or a byte.
  struct Q6kArenaStats {
    std::uint64_t allocate_ns{0};  // the time spent inside ctx->allocate for arenas, the refused asks included
    std::uint32_t asks{0};         // allocate calls made for arenas
    std::uint32_t halvings{0};     // asks repeated at half the size because the device refused the larger one for want of memory
    std::uint64_t reported_placed{~std::uint64_t{0}};  // the placed bytes q6k_cache_report last said, so that it speaks again only once the cache has moved
  } q6k_stats;
  std::uint64_t q6k_cache_used{0};
  std::optional<std::uint64_t> q6k_cache_budget;
  bool q6k_cache_budget_named = false;  // the budget came from ZETHUS_Q6K_CACHE_MB (settled with it): the card's ceiling then does not apply
  bool q6k_budget_reported = false;     // the one stderr line the arena-stats flag prints about the settled budget
  bool q8_refill_reported = false;      // and one about the first int8 refill's staging decision
  bool q8_pack_stream_reported = false; // and one, when a packed int4 layer's rows first stream past the budget
  int q8_verify_count = 0;              // read-backs so far (the arena-stats flag verifies the first six staged entries)
  // The host scratch a packed int4 layer is unpacked into at its refill (grown to the largest layer seen): the bytes go
  // up in the synchronous stage-or-upload that follows, so the next layer reusing the scratch is safe.
  std::vector<std::int8_t> nibble_scratch_;
  // The unpacked rows of the packed int4 layers whose rows did not fit the resident cache: kept on the host so a later
  // pass uploads them without unpacking again (a layer past the budget is re-read every pass; the unpack is the dearer
  // half of that). Bounded by what the budget refused - a couple of GB for a model whose rows just miss the card.
  std::map<std::pair<const void*, std::uint64_t>, std::shared_ptr<std::vector<std::int8_t>>> nibble_host_;
  // The resident-cache entries of the packed int4 (convrot_w4a4) layers this stage has unpacked, by the packed view the
  // mapped file keeps at one address for the whole run: the unpacked bytes have no stable host identity of their own (the
  // shared scratch they were unpacked into is reused), so the index stands in for the find the other formats use.
  std::map<std::pair<const void*, std::uint64_t>, std::size_t> nibble_rows_;
  // The cache index of these blocks, when they are already resident.
  std::optional<std::size_t> q6k_cache_find(std::span<const std::byte> blocks) const;
  // Where cache entry `index` sits on the device.
  BufferRef q6k_cache_ref(std::size_t index) const;
  // The place the next entry of `bytes` goes: an (arena, offset) pair, with a new arena allocated when no open one has
  // room (halved down to the entry's own size while the device refuses it for want of memory). The place is consumed
  // whether or not the caller's upload then succeeds (a failed upload leaves a gap, never a wrong address), and no entry
  // is recorded by this: the caller records it once its bytes are on their way. An allocation failure is the caller's
  // error and consumes nothing.
  Result<std::pair<std::size_t, std::uint64_t>> q6k_cache_place(std::uint64_t bytes);
  // What q6k_cache_place answers (as the arena) when the card has no room left for the entry: the device's own ceiling on the cache, below. Nothing
  // is allocated or consumed, and the caller stages the entry's blocks through the scratch, as for a budget with no room.
  static constexpr std::size_t kQ6kNoRoom = ~std::size_t{0};
  // The most memory the card may hold in use (everything on it, this process's and the desktop's alike) before the cache stops growing, on a card too small
  // to hold the whole model beside a job's working set: the gateway's own cap of the card (the smaller of the card's total less 2 GiB and 85% of it) less
  // the room the job's working set grows into after the cache has filled (kQ6kJobGrowth; ZETHUS_Q6K_JOB_GROWTH_MB names another, a diagnostic knob and not
  // a setting). Nothing on a card of 20 GiB or more, which holds the model and the working set and keeps the free-memory rule its claims were measured under.
  std::optional<std::uint64_t> q6k_device_ceiling_bytes(std::uint64_t total_bytes) const;
  // The plan of the cache (Z-299): the entries of one block of `blocks` alike have been staged, so the stage expects
  // that many times what it holds, and sizes the arenas it opens from here on by it. Called once by whoever knows the
  // block count, after the first block's layers and before the second's; a later call, or one before any entry, does nothing.
  void q6k_cache_project(std::uint32_t blocks);
  // One line on stderr saying what this stage's cache holds and what its arenas have cost (entries, arenas, bytes reserved, placed and planned, the slack,
  // the time spent allocating, the halvings), under ZETHUS_Q6K_ARENA_STATS=1 and only when the cache has moved since the last such line; `stage` names the
  // stage for a reader ("video", "audio", "cross attention"). Silent otherwise, and it changes nothing the stage holds (Z-299).
  void q6k_cache_report(const char* stage);
  // Gives the cache back (Z-268): the entries go and every arena is freed now, not with the stage. The caller has waited for the device (nothing queued
  // reads an arena) and has no standby set waiting that was staged from the cache: such a set names an entry that is gone. What stays is the budget,
  // which was settled when the cache first filled, so a stage that is asked to decode again fills the cache again from nothing, as it did the first
  // time, and decodes the same bytes (an entry is only ever a copy of the blocks it came from).
  void q6k_cache_release();
  // The place to decode these blocks from: the resident copy, made now if the budget has room for it, or a null
  // buffer (the caller stages the blocks through the scratch instead). An allocation or upload failure is the
  // caller's error.
  Result<BufferRef> q6k_cache_stage(std::span<const std::byte> blocks);
  // The index-returning twin of q6k_cache_stage, for a caller that keeps the entry (a W8A8 layer's rows read straight
  // out of the cache at every product): the entry's index, or nothing when the budget has no room (the caller stages
  // the bytes through the layer's own buffer instead). An allocation or upload failure is the caller's error.
  Result<std::optional<std::size_t>> q6k_cache_stage_index(std::span<const std::byte> blocks, bool allow_find = true);
  // The streaming twin: the resident copy is made with the upload queued after `after_mark`, and its index comes
  // back (nothing, when the budget has no room). An allocation or upload failure is the caller's error.
  Result<std::optional<std::size_t>> q6k_cache_stage_async(std::span<const std::byte> blocks, std::uint64_t after_mark);
  // Where a W8A8 layer's int8 rows (or its row scales) are read from: the resident cache's entry when the layer names
  // one (LinearDevice::weight_cache / ::wscale_cache), else the layer's own buffer.
  BufferRef int8_rows_ref(const LinearDevice& layer) const;
  BufferRef int8_wscale_ref(const LinearDevice& layer) const;
  std::uint64_t q6k_cache_budget_bytes();
  // The quantized rows and the scales on their way to DEQUANT_INT8, kept between layers and grown to the largest layer seen.
  std::optional<host::Buffer> dequant_q, dequant_scale;
  std::uint64_t dequant_q_bytes{0}, dequant_scale_bytes{0};
  // The layer's bias, in float32 and (for a narrow activation type) in the activation type; nothing when the layer has none.
  Status attach_bias(LinearDevice& device, const std::string& what, const std::vector<float>& values);

  // ------------------------------------------------------------------------------------------ streaming ahead (ABI 1.10)
  // The next block's layers go to the device on the plugin's copy stream while the block before computes, and become the layers at the one
  // moment between the two blocks. Per layer: prefetch_layer reads the layer from the source and queues its bytes into the layer's standby
  // buffers (the call returns before the copy is done, and the source's bytes are free at once); activate_layer, after the context's
  // fence_uploads, makes them the layer: DEQUANT_INT8 over the standby rows into the weight buffer (queued on the compute stream, so it runs
  // after the block before and before the block that follows), or a swap of buffers. The standby buffers are not written again before the
  // `after_mark` of the next prefetch_layer: the caller takes the mark after queueing the activations, and that is the point where the work
  // that read them is behind it. The bytes the layer holds afterwards are the bytes reload_layer leaves in it.
  //
  // The weight decode choice (BlockOptions::weight_decode, ZETHUS_WEIGHT_DECODE) is reload_layer's: a layer goes up as int8 rows where it can,
  // else as the decoded weight (a float layer of the checkpoint, or everything with "host").
  BlockOptions::WeightDecode weight_decode_choice() const;
  // Whether the backend has DEQUANT_INT8 for this stage's activation type, which the int8 layers' standby needs: settles `device_decode` with one
  // small operation on scratch buffers (whose contents it does not set) when it is not settled yet, and never fails because the operation is
  // missing, only when the scratch cannot be allocated.
  Status probe_device_decode();
  // Whether the backend has DEQUANT_Q6_K for this stage's activation type, which the Q6_K layers' standby needs: settles
  // `q6k_decode` with one small operation on scratch buffers when it is not settled yet, and never fails because the
  // operation is missing, only when the scratch cannot be allocated.
  Status probe_q6k_decode();
  Status prefetch_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                        const std::function<Result<QuantizedLinear>()>& quantized, const std::function<Result<EncodedLinear>()>& encoded,
                        std::uint64_t after_mark);
  // prefetch_layer with a GGUF source added: the Q6_K blocks go up as they are into the standby (DEQUANT_Q6_K forms the
  // weight at the activation), and Errc::Unsupported from `blockquant` falls on to prefetch_layer's int8 and encoded ways.
  Status prefetch_layer(LinearDevice& device, const std::string& what, std::uint32_t want_out, std::uint32_t want_in,
                        const std::function<Result<BlockQuantLinear>()>& blockquant,
                        const std::function<Result<QuantizedLinear>()>& quantized, const std::function<Result<EncodedLinear>()>& encoded,
                        std::uint64_t after_mark);
  // The NVFP4 way of prefetch_layer (ABI 1.18): the packed codes and the block scales go up as the checkpoint stores them (the resident cache takes
  // them where it has room, as for refill_nvfp4_layer), and DEQUANT_NVFP4 forms the weight at the activation, on the compute stream, after the block
  // before and before the block that follows. The standby buffers are read by that operation, so the caller's `after_mark` for them must be a mark
  // taken after the activation was queued (H3Block::prefetch takes the later of its caller's and its own). Unsupported where the backend has no
  // DEQUANT_NVFP4 for this stage's activation type, or for a layer with a bias.
  // `as_fp4`: the activation keeps the codes for the 4-bit product instead of decoding them, by swapping the standby's buffers with the layer's
  // (LinearDevice::Fp4), so the standby buffers the next prefetch fills are the ones the block before last read: the caller's `after_mark` is then the mark
  // taken after that block's run, as for a W8A8 layer, and no activation mark is needed. The resident cache's arenas are different: one buffer holds many layers,
  // and a run reads them for as long as it lasts (not for the length of a decode), so a copy that places a new entry in an arena has to wait for the latest run
  // that read it: `arena_mark` (default: `after_mark`) is a mark taken after that run was queued. An entry already in the cache costs no copy, so the wait is
  // paid by the pass that fills the cache and by no other.
  Status prefetch_nvfp4_layer(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out, std::uint32_t want_in,
                              std::uint64_t after_mark, bool as_fp4 = false, std::optional<std::uint64_t> arena_mark = std::nullopt);
  // The W4A8 way of prefetch_layer (ABI 1.20): the indices, the group scales, the codebook and the row scales go up as the checkpoint stores them (the resident cache takes the
  // two large runs where it has room), and DEQUANT_W4A8 forms the int8 rows in the layer's own buffer when the layer is activated, on the compute stream, after the block before
  // and before the block that follows, the row scales taking the place of the layer's by a swap. The standby buffers are read by that operation, so `after_mark` is the later of
  // the caller's and the activation's, as for prefetch_nvfp4_layer. Unsupported where the backend has no DEQUANT_W4A8, or for a layer with a bias.
  Status prefetch_w4a8_layer(LinearDevice& device, const std::string& what, const W4a8Linear& w, std::uint32_t want_out, std::uint32_t want_in, std::uint64_t after_mark);
  // `keep`: the activation of a set the resident bank holds (Z-188). The set stays what it is, ready to be activated again: the DEQUANT_INT8 reads
  // its rows and scales and leaves them (the weight is formed in the layer's own buffer, as always), the buffers that are swapped in (an encoded
  // weight, the biases, the adapters' factors) are swapped, not consumed, and `deactivate_layer` swaps them back. A layer waiting as Q6_K blocks
  // cannot be kept (the GGUF way has its own resident cache) and is an error.
  Status activate_layer(LinearDevice& device, const std::string& what, WeightDecodeCounts& counts, bool keep = false);
  // The undo of a kept activation: the layer's buffers that were swapped with the set's go back, so that the set is complete again (and the layer
  // holds what it held before, which no run reads until the next activation). Host work only: nothing is queued on the device.
  void deactivate_layer(LinearDevice& device);
  // What a standby set holds on the device, in bytes (the rows, scales, weights, biases and the adapters' factors), and whether the bank can keep
  // it: only the layers that wait as int8 rows or as an encoded weight can.
  static std::uint64_t standby_bytes(const LinearDevice::Standby& standby) noexcept;
  static bool standby_keepable(const LinearDevice::Standby& standby) noexcept;
  // `values` queued into `standby` (made with `like`'s size when it does not exist yet), after `after_mark`; the vectors a block swaps in.
  Status prefetch_vector(std::optional<host::Buffer>& standby, const host::Buffer& like, DType type, std::span<const float> values, std::uint64_t after_mark);
  // Where a standby buffer comes from (Z-315). The pool of the resident bank, while the joint block fills one of its slots: the buffer is a view
  // of one of the pool's arenas, so that the bank's thousands of buffers are a few allocations and giving the bank back is a few frees. A null
  // pool (every other prefetch: the block's own standby set, which the stage keeps and reuses) is the device allocator, as it always was.
  // `use` says who reads the buffer, which is where the pool may put it (see BankUse): Shared for what only the activation's DEQUANT_INT8 reads
  // (the int8 rows and the scales), Private for what the activation swaps into the layer and the block's own work then reads (the biases, the
  // vectors, an encoded weight, the Q6_K blocks).
  BankPool* standby_pool{nullptr};
  Result<host::Buffer> allocate_standby(std::uint64_t bytes, BankUse use);
  // The checks the three ways of writing a layer into buffers that exist (the refills, prefetch_layer) share: the shape, the ConvRot group and
  // whether there is a bias must be those of the layer the buffers belong to.
  Status check_target(const LinearDevice& device, const std::string& what, std::uint32_t out, std::uint32_t in, std::uint32_t group,
                      bool has_bias) const;

  // ------------------------------------------------------------------------------------------ the 4-bit product (ABI 1.19)
  // A layer kept as NVFP4 codes (LinearDevice::Fp4) is applied the way ComfyUI applies these files on a card with 4-bit matrix units: QUANT_NVFP4 rounds the
  // activation to the same format (one tensor scale, a block scale per 16 values, E2M1 codes; the alpha it writes holds the layer's tensor scale too), and
  // GEMM_NVFP4 forms `dst = alpha * (activation codes . weight codes)` for rows part_row0 .. part_row0 + part_rows of the layer, in float32 sums and one
  // rounding to `dst_type`. A layer that is applied in parts (qkv, fc1) quantizes its input once.
  //
  // Whether the backend has the two operations for this activation type: unknown until probe_fp4 has asked. It runs one small product on scratch buffers and
  // never fails because something is missing, only when the scratch cannot be allocated.
  enum class Fp4Support : std::uint8_t { Unknown, Yes, No };
  Fp4Support fp4_support{Fp4Support::Unknown};
  Status probe_fp4();
  // The quantized activation [rows, cols]: its packed codes, its swizzled block scales and its alpha (float32, one); grown to the largest asked for.
  std::optional<host::Buffer> fp4_x_codes, fp4_x_scales, fp4_alpha;
  std::uint64_t fp4_x_codes_bytes{0}, fp4_x_scales_bytes{0};
  Status ensure_fp4_act(std::uint64_t rows, std::uint64_t cols);
  static std::uint64_t fp4_scale_bytes(std::uint64_t rows, std::uint64_t cols) noexcept {
    return ((rows + 127) / 128) * ((cols + 63) / 64) * 512;
  }
  // Whether a layer of `out` rows and `in` columns, applied in parts of `part_rows` rows (out for a layer applied whole), is one the 4-bit product takes: the
  // columns a multiple of 64, the rows of a part a multiple of 16 and, when the layer is cut into parts, of 128 (a part after the first is a run of whole scale
  // tiles of the layer).
  static bool fp4_shape_ok(std::uint64_t out, std::uint64_t in, std::uint64_t part_rows) noexcept {
    return in != 0 && in % 64 == 0 && part_rows != 0 && part_rows % 16 == 0 && out % part_rows == 0 && (part_rows == out || part_rows % 128 == 0);
  }
  bool fp4_x_ok{false};  // the scratch above holds the last fp4_quantize's result (false: the backend refused the quantization, and the parts go the other way)
  // The activation `input` ([rows, layer.in], the layer's own input) rounded to NVFP4 in the scratch above, with the layer's tensor scale in the alpha.
  Status fp4_quantize(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows);
  // One part of the layer against the activation fp4_quantize just rounded. Where the backend refuses the product for this shape (Errc::Unsupported) the
  // part is formed the other way instead (DEQUANT_NVFP4 of those rows into a scratch, then the GEMM of the activation type on `input`), once said on stderr,
  // so a shape the units do not take costs time and not the job.
  Status fp4_part(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0, std::uint64_t part_rows,
                  const BufferRef& dst, DType dst_type);
  // fp4_quantize and fp4_part for the layer whole: what linear_product does for an active layer.
  Status fp4_product(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, const BufferRef& dst, DType dst_type);
  // The codes or the block scales of an active layer, wherever they are (the layer's own buffer or the resident cache).
  Result<BufferRef> fp4_bytes(const LinearDevice& layer, bool scales) const;
  std::uint64_t fp4_fallbacks{0};  // the parts that took the DEQUANT_NVFP4 and GEMM way because the 4-bit product was refused
  std::optional<host::Buffer> fp4_dense;  // the scratch of that way: [part rows, in] in the activation type, grown to the largest part
  std::uint64_t fp4_dense_bytes{0};
  Status fp4_part_dense(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0, std::uint64_t part_rows,
                        const BufferRef& dst, DType dst_type);
  // refill_nvfp4_layer's way for `as_fp4`: the codes and the block scales go into the layer's own buffers (or the resident cache's entries) as they are, and
  // the layer is active.
  Status refill_nvfp4_fp4(LinearDevice& device, const std::string& what, const Nvfp4Linear& w, std::uint32_t want_out, std::uint32_t want_in);

  // ------------------------------------------------------------------------------------------ W8A8 (ABI 1.9)
  // A linear layer the way the engine's int8 layers run it: the weight stays int8 on the device, ROTATE_QUANT_INT8 rotates and quantizes the
  // activation (once per source: input_for), an I8 x I8 -> I32 GEMM forms exact sums and DEQUANT_ACC scales them to the activation type.
  //
  // Whether the backend has what that takes (the two operations for this activation type and an int8 GEMM implementation): unknown until
  // probe_int8 has asked. It asks with a few small operations on scratch buffers and never fails because something is missing, only when the
  // scratch cannot be allocated.
  enum class Int8Support : std::uint8_t { Unknown, Yes, No };
  Int8Support int8_support{Int8Support::Unknown};
  // Whether a W8A8 layer may carry a bias (BlockOptions::int8_bias): the bias is added to the dequantized rows after DEQUANT_ACC. Off, such a layer is refused
  // as Unsupported and runs W8A16, which is what every block did before the video VAE's (all biased) layers.
  bool int8_bias_allowed{false};
  std::string int8_gemm;  // the implementation the probe found for I8 x I8 -> I32 (empty: the backend's first that fits)
  Status probe_int8();
  // The rows a product is split into: the int32 sums of one chunk are what `acc` holds, so a chunk of few rows keeps them in the GPU's cache
  // between the GEMM and the epilogue. 0 is one chunk (the whole product); ZETHUS_H3_INT8_CHUNK_ROWS sets it (a diagnostic).
  std::uint64_t int8_chunk_rows{0};
  // The quantized activation [rows, cols], its row scales [rows] and the int32 sums of one chunk of one product; grown to the largest asked
  // for (replaced, not grown in place; a replacement invalidates the cache of the quantized input).
  std::optional<host::Buffer> qact, qscale, acc;
  std::uint64_t qact_bytes{0}, qscale_bytes{0}, acc_bytes{0};
  Status ensure_quant(std::uint64_t rows, std::uint64_t cols);
  Status ensure_acc(std::uint64_t elements);
  // The second int32 scratch, for int8_swiglu (the sums of the value half beside the gate half's in `acc`); grown like `acc`.
  std::optional<host::Buffer> acc2;
  std::uint64_t acc2_bytes{0};
  Status ensure_acc2(std::uint64_t elements);
  // The checks both of the layer functions make: the shape the stage needs, the sizes, no bias and a ConvRot group of 256 (those two are
  // Errc::Unsupported: the layer then runs the other way), the group dividing the input width.
  Status check_int8_layer(const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in) const;
  // The layer as the checkpoint stores it, uploaded as it is: the int8 rows and the scales, no host decode and no DEQUANT_INT8.
  Result<LinearDevice> upload_int8_layer(const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in);
  // The same bytes written into the buffers of a W8A8 layer of the same shape (streaming blocks through one set of buffers).
  Status refill_int8_layer(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out, std::uint32_t want_in);
  // The LTX stages (the video and audio blocks, the audio/video cross attention) and W8A8. Whether the stage runs the layers its checkpoint stores as int8
  // ConvRot rows W8A8, with a bias added after DEQUANT_ACC (the LTX layers have biases; `int8_bias_allowed` is set), instead of decoding them to the
  // activation type and rotating by GEMM (W8A16, the reference path): the option (BlockOptions::int8_linear), else the diagnostic environment variable
  // ZETHUS_LTX_LINEAR ("w8a8" or "w8a16"), else Auto: W8A8 on an NVIDIA device or a Radeon RX 9070 XT when the stage can run it (architecture_takes_w8a8_by_default, bfloat16
  // activations, the int8 operations and GEMM), W8A16 everywhere else, so that the numerics another backend was qualified with change only when W8A8 is
  // asked for. Decided once, when the stage is made, because the two keep different bytes on
  // the device: the weights of a W8A8 layer are the checkpoint's int8 rows (half of bfloat16's bytes), a layer the checkpoint does not store as int8
  // ConvRot rows (the gates) is held as it always was, and W8A8 asked for where it cannot be done (activations that are not bfloat16, a backend without
  // the operations or an int8 GEMM) is an error that says so. Also reads ZETHUS_LTX_INT8_CHUNK_ROWS (a diagnostic) into `int8_chunk_rows`.
  Result<bool> decide_ltx_int8_layers();
  // The first upload of a layer of such a stage: the int8 rows as they are (upload_int8_layer) where `int8_layers` and the source has rows this stage can
  // run W8A8 (Errc::Unsupported from either, a layer stored as floats or a group other than 256, falls on to the next), else the layer encoded to the
  // activation type (upload_encoded_layer). `what` names the layer in messages.
  Result<LinearDevice> upload_stage_layer(const std::string& what, bool int8_layers, std::uint32_t want_out, std::uint32_t want_in,
                                          const std::function<Result<QuantizedLinear>()>& quantized,
                                          const std::function<Result<EncodedLinear>()>& encoded);
  // The scratch the stage's W8A8 layers need for a run: the quantized activation (`input_elements`, the largest source of any W8A8 layer, with
  // `input_rows` rows, the most any source has: that many row scales) and the int32 sums of one chunk of `product_rows` rows by `product_cols` (the widest
  // product), which int8_chunk_rows cuts down. Grown, never shrunk (ensure_quant, ensure_acc).
  Status ensure_int8_scratch(std::uint64_t input_elements, std::uint64_t input_rows, std::uint64_t product_rows, std::uint64_t product_cols);

  // ABI 1.10, weights that stream while the stage computes: the buffers of a W8A8 layer shaped like `like` and nothing in them yet, and the
  // refill queued on the plugin's copy stream (the call returns before the copy is done, and the source is free at once). The copy begins
  // after the work `after_mark` stands for; the layer is not used until the context's fence_uploads (or a synchronize).
  Result<LinearDevice> allocate_int8_like(const LinearDevice& like, const std::string& what);
  Status refill_int8_layer_async(LinearDevice& device, const std::string& what, const QuantizedLinear& w, std::uint32_t want_out,
                                 std::uint32_t want_in, std::uint64_t after_mark);
  // Whether refill_int8_layer_async would take `w` for the layer whose buffers are `device`: everything it refuses before it queues a
  // copy (a packed int4 layer, check_int8_layer's counts and ConvRot group, a bias, a shape or group unlike the buffers'). Asked by a
  // block for every layer before the first of them is queued (H3Block::prefetch), with the message the refill would give.
  Status check_int8_stream(const std::string& what, const QuantizedLinear& w, const LinearDevice& device, std::uint32_t want_out,
                           std::uint32_t want_in) const;
  Status upload_into_async(const host::Buffer& dst, DType type, std::span<const float> values, std::uint64_t after_mark);
  // dst[rows, part_rows] at `dst` = the rotated-and-quantized `input` (input_for's, int8 [rows, in]) times rows part_row0 .. part_row0 +
  // part_rows of the layer's weight, scaled by the row scales in `qscale` and the layer's scales for those rows, in `dst_type`: one GEMM and
  // one DEQUANT_ACC per chunk of rows. A layer whose product is cut into parts (the qkv projection) is applied part by part.
  Status int8_product(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t part_row0, std::uint64_t part_rows,
                      const BufferRef& dst, DType dst_type);
  // The I8 x I8 -> I32 GEMM of int8_product, for rows r0 .. r0 + n of the input and rows part_row0 .. part_row0 + part_rows of the weight: the
  // exact sums land in `sums` ([n, part_rows] int32, from its first byte).
  Status int8_sums(const LinearDevice& layer, const BufferRef& input, std::uint64_t r0, std::uint64_t n, std::uint64_t part_row0,
                   std::uint64_t part_rows, const host::Buffer& sums);

  // ABI 1.12's SWIGLU_ACC: the chain DEQUANT_ACC, DEQUANT_ACC, SiLU, MUL of a SwiGLU feed-forward in one pass over the int32 sums of its two
  // halves. out[rows, cols] = silu(deq(gate_sums)) * deq(value_sums), the sums scaled by the row scales (`row_scale`, [rows]) and each half's
  // column scales ([cols]), every step rounded to the activation type where the chain stores it. Errc::Unsupported means the backend does not
  // run this shape (probe_swiglu has said so before).
  Status swiglu_acc(const BufferRef& gate_sums, const BufferRef& value_sums, const BufferRef& row_scale, const BufferRef& gate_scale,
                    const BufferRef& value_scale, const BufferRef& out, std::uint64_t rows, std::uint64_t cols);
  // Whether the backend has SWIGLU_ACC for this activation type: unknown until probe_swiglu has asked. It asks with one small operation on
  // scratch buffers (whose contents it does not set) and never fails because the operation is missing, only when the scratch cannot be allocated.
  enum class SwigluSupport : std::uint8_t { Unknown, Yes, No };
  SwigluSupport swiglu_support{SwigluSupport::Unknown};
  Status probe_swiglu();

  // ABI 1.14's CONVERT_ROWS: dst[rows, cols] (type `to`) = src[rows, cols] (type `from`), F32 or BF16 each. With `factor` and `shift` (float32,
  // [cols] each) given, x * factor + shift in between, as two float32 operations rounded each, then one rounding to `to`: what the host passes
  // over the embeddings and the heads' inputs compute, on rows that never leave the device. Errc::Unsupported means the backend does not run
  // this pair of types (probe_convert_rows has said so before).
  Status convert_rows(const BufferRef& src, DType from, const BufferRef& dst, DType to, std::uint64_t rows, std::uint64_t cols,
                      const BufferRef* factor = nullptr, const BufferRef* shift = nullptr);
  // Whether the backend has CONVERT_ROWS between float32 and the activation type, both ways and with the affine step: unknown until
  // probe_convert_rows has asked. It asks with small operations on scratch buffers (whose contents it does not set) and never fails because
  // the operation is missing, only when the scratch cannot be allocated.
  enum class ConvertSupport : std::uint8_t { Unknown, Yes, No };
  ConvertSupport convert_support{ConvertSupport::Unknown};
  Status probe_convert_rows();
  // dst[rows, ffn] = silu(gate) * value for a W8A8 layer of 2 * ffn output rows whose first `ffn` rows are the gate half and the last `ffn` the
  // value half (fc1): the two int32 products land in `acc` and `acc2` (ensure_acc and ensure_acc2 have sized them, for a chunk of rows) and one
  // SWIGLU_ACC per chunk of rows forms the activation. The bits are those of int8_product for each half, a SiLU and a product.
  Status int8_swiglu(const LinearDevice& layer, const BufferRef& input, std::uint64_t rows, std::uint64_t ffn, const BufferRef& dst);

  // ------------------------------------------------------------------------------------------------ capture
  Status take(std::vector<BlockStage>& sink, const std::string& name, const host::Buffer& buffer, std::uint64_t elements, DType type);
  // A head-major [heads, tokens, head_dim] buffer reported token-major, [tokens, heads * head_dim].
  Status take_heads_as_tokens(std::vector<BlockStage>& sink, const std::string& name, const host::Buffer& buffer, std::uint64_t tokens);

  // ---------------------------------------------------------------------------------------------- attention
  // The buffers one attention works in. Sized for `q_tokens` queries and up to `key_tokens` keys; one scratch serves any number of
  // attentions that run one after another, each with that many keys or fewer (the scores buffer holds the largest piece of any of them: see
  // ensure_attention). The scores are always float32 (the engine's attention never rounds them); `probs` holds the
  // probabilities in the activation type when that is narrower than float32, and is empty otherwise (the softmax then runs in place).
  // `scores` and `probs` are the dense form's and are made only when an attention runs that form (a stage that runs the fused one never holds them);
  // `vt` is the fused form's transposed-values buffer (the ABI's vt_scratch), made only when an attention runs that one. `score_elements` is what the
  // dense form's pieces need, worked out with the buffers.
  struct AttentionScratch {
    std::uint64_t q_tokens{0};
    std::uint64_t key_tokens{0};
    std::uint64_t score_elements{0};
    std::optional<host::Buffer> qlin, klin, vlin, qh, kh, vh, gate, scores, probs, ctxh, core, vt;
  };
  Status ensure_attention(AttentionScratch& scratch, std::uint64_t q_tokens, std::uint64_t key_tokens);

  // The fused attention (BlockOptions::AttentionKernel). The choice: the option, else the diagnostic environment variable (read at every attention,
  // so a test can change it between two), else Auto.
  BlockOptions::AttentionKernel attention_kernel_choice() const;
  // Whether the backend takes FLASH_ATTN over this stage's heads for the activation type: unknown until probe_flash has asked, with the plugin's own
  // check of a descriptor (no buffer, no queued work).
  enum class FlashSupport : std::uint8_t { Unknown, Yes, No };
  FlashSupport flash_support{FlashSupport::Unknown};
  bool probe_flash();
  // The Wan 2.2 block's name for the probe (the AMD line's): Status-shaped, fail-closed. The caller reads
  // flash_support afterwards - a backend without the kernel answers No, never an error.
  Status probe_flash_attn() {
    probe_flash();
    return {};
  }
  // Whether an Auto choice takes the fused form on this device: on an NVIDIA device (the architecture its plugin reports is sm_<major><minor>) or a Radeon
  // RX 9070 XT (gfx1201), architecture_takes_fast_ltx_by_default, and nowhere else, so that the numerics another backend was qualified with (the dense form's)
  // change only when that backend is asked for the fused one. Unknown
  // until probe_auto_device has asked the device.
  FlashSupport flash_auto_device{FlashSupport::Unknown};
  bool auto_takes_flash();
  bool flash_if_able_requested() const;
  // The same question for an Auto choice of the stages' linears (architecture_takes_w8a8_by_default), asked of the device once.
  FlashSupport w8a8_auto_device{FlashSupport::Unknown};
  bool auto_takes_w8a8();
  // Whether an attention that captures its stages (`capture`) or not runs the fused form: false for Dense, for a capture and for an Auto choice the
  // device or the backend cannot honour; an error for a Flash choice that cannot be honoured (the message says why).
  Result<bool> use_flash(bool capture);
  // The dense form's buffers (scores, and probabilities for a narrow activation type), made once for the scratch's sizes.
  Status ensure_dense_scores(AttentionScratch& scratch);
  // The fused form's transposed-values buffer, made once for the scratch's sizes.
  Status ensure_flash_scratch(AttentionScratch& scratch);

  struct AttentionPlan {
    const LinearDevice* q{nullptr};
    const LinearDevice* k{nullptr};
    const LinearDevice* v{nullptr};
    const LinearDevice* out{nullptr};
    const LinearDevice* gate{nullptr};
    const host::Buffer* q_norm{nullptr};  // [heads * head_dim], float32
    const host::Buffer* k_norm{nullptr};
    // Split-RoPE tables of the queries and of the keys, [heads, tokens, head_dim / 2] float32; null: that side is not rotated.
    const host::Buffer* q_cos{nullptr};
    const host::Buffer* q_sin{nullptr};
    const host::Buffer* k_cos{nullptr};
    const host::Buffer* k_sin{nullptr};
    const char* tag{""};                     // suffix of the stage names ("1", "2", ...)
    const host::Buffer* q_input{nullptr};    // [q_tokens, q width]
    std::uint64_t q_tokens{0};
    const host::Buffer* kv_input{nullptr};   // [key_tokens, kv width]
    std::uint64_t key_tokens{0};
    const host::Buffer* result{nullptr};     // [q_tokens, out width]: the output projection's product
  };
  // q, k, v = projections; q and k normalised over every head with a learned weight and rotated; softmax(q k^T / sqrt(head_dim)) v,
  // each head scaled by 2 * sigmoid(gate logit); the output projection into plan.result. With `capture` the stages come back
  // ("q_proj<tag>", "k_proj<tag>", "v_proj<tag>", "gate_logits<tag>", "qn<tag>", "kn<tag>", "qr<tag>" and "kr<tag>" when the queries are
  // rotated, "probs<tag>", "core<tag>", "a<tag>").
  Status attention(const AttentionPlan& plan, AttentionScratch& scratch, std::vector<BlockStage>* capture);

 private:
  // The part of attention() between the head-major q, k, v and the head-major context: the dense form (scores, softmax and values a piece of query rows at a time),
  // and the fused one (one FLASH_ATTN over `heads` sequences of one head each, which is what a head-major tensor is).
  Status dense_attention(const AttentionPlan& plan, AttentionScratch& scratch, std::vector<BlockStage>* capture);
  Status flash_attention(AttentionScratch& scratch, std::uint64_t q_tokens, std::uint64_t key_tokens);
};

}  // namespace zethus::ltx25::detail
