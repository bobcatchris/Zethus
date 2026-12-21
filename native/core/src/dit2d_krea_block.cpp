// Stage B2: the native DiT block for Krea 2 (docs/NATIVE_DIT2D_PLAN.md).
//
// Krea 2 is the same skeleton as the Qwen21 block's H3Block (per-head QK RMS, output
// projection, SwiGLU img MLP, both residuals, zero-angle rope for the identity) plus what
// H3Block needs a source and a provider for:
//   * GQA: wk/wv are [kv_heads * head_dim, hidden] (Krea: 12 KV heads of 128 for 48 query
//     heads). KreaSource expands each KV head across its query heads, so H3Block's fused
//     Qkv slot holds the full-width q|k|v.
//   * the attention gate: "attn.gate" is a LinearSlot::Gate layer; a run in Provided mode
//     reads AttentionCall::gate and the KreaAttentionProvider applies the product
//     (2 * sigmoid of the gate, per element of the head channels) to the attention output.
//   * pre/post norms: "prenorm.scale"/"postnorm.scale" are H3Block's Norm1/Norm2 vectors.
//     "mod.lin" [6 * hidden] is the per-token modulation row the no-AdaLN path brings
//     (shift 0, scale 0, gate 1); Krea's blocks run through no AdaLN.
//
// Every product is the backend's W8A8 int8 path (H3Block's own layers).
#include "zethus/core/dit2d_krea_block.hpp"

#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
using zethus::h3::Attention;
using zethus::h3::AttentionCall;
using zethus::h3::AttentionProvider;
using zethus::h3::BlockOptions;
using zethus::h3::BlockWeightSource;
using zethus::h3::H3Block;
using zethus::h3::LinearSlot;
using zethus::h3::VectorSlot;
namespace {

// --------------------------------------------------------------------------------------------- the source

// One I8 linear as the checkpoint stores it (`read_layer` without its comfy_quant record: the
// record carries the rotation group only, which is the constant the H3Block layers use).
Result<ltx25::QuantizedLinear> read_krea_linear(const SafetensorsFile& file, const std::string& stem,
                                                std::uint32_t rows, std::uint32_t cols) {
  const bool quanto = file.index().find(stem + ".weight._data") != nullptr;
  const std::string rows_name = quanto ? stem + ".weight._data" : stem + ".weight";
  const TensorInfo* w = file.index().find(rows_name);
  if (w == nullptr || w->dtype != DType::I8 || w->rank != 2 || w->dims[0] != rows || w->dims[1] != cols) {
    return make_error(Errc::NotFound, strf("dit2d(Krea): %s is not an I8 [%u, %u] linear", rows_name.c_str(), rows, cols));
  }
  Result<std::span<const std::byte>> wb = file.tensor_bytes(*w);
  if (!wb) return std::move(wb).take_error();
  ltx25::QuantizedLinear v;
  v.out_features = rows;
  v.in_features = cols;
  v.rotation_group = quanto ? 0u : 256u;
  v.q = std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(wb.value().data()),
                                     static_cast<std::size_t>(rows) * cols);
  const std::string scale_name = quanto ? stem + ".weight._scale" : stem + ".weight_scale";
  const TensorInfo* s = file.index().find(scale_name);
  if (s == nullptr || s->element_count != rows ||
      (quanto ? s->dtype != DType::BF16 : s->dtype != DType::F32)) {
    return make_error(Errc::NotFound, strf("dit2d(Krea): %s is not a %s row scale of %u rows", scale_name.c_str(),
                                           quanto ? "BF16" : "F32", rows));
  }
  Result<std::span<const std::byte>> sb = file.tensor_bytes(*s);
  if (!sb) return std::move(sb).take_error();
  if (quanto) {
    const auto* half = reinterpret_cast<const std::uint16_t*>(sb.value().data());
    v.scale.resize(rows);
    for (std::uint32_t i = 0; i < rows; ++i) v.scale[i] = bf16_to_f32(half[i]);
  } else {
    const float* p = reinterpret_cast<const float*>(sb.value().data());
    v.scale.assign(p, p + rows);
  }
  return v;
}

// A host float vector from a F32 or BF16 tensor.
Result<std::vector<float>> read_vec(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr) return make_error(Errc::NotFound, strf("dit2d(Krea): %s is not a tensor", name.c_str()));
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(t->dims[0]);
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), bytes.value().data(), out.size() * 4);
  } else if (t->dtype == DType::BF16) {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::uint64_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
  } else {
    return make_error(Errc::InvalidArgument, strf("dit2d(Krea): %s is not F32 or BF16", name.c_str()));
  }
  return out;
}

// The GQA expansion of one KV linear [kv_heads * head_dim, hidden] to [heads * head_dim, hidden]:
// expanded row r is the source row of the KV head that query head r / head_dim reads.
struct ExpandedKV {
  std::vector<std::int8_t> q;   // [heads * head_dim, hidden]
  std::vector<float> scale;     // [heads * head_dim]
};

Result<ExpandedKV> expand_kv(const ltx25::QuantizedLinear& kv, std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim) {
  if (kv.out_features != kv_heads * head_dim || kv.scale.size() != kv_heads * head_dim) {
    return make_error(Errc::InvalidArgument, "dit2d(Krea): the KV shape does not match the block's");
  }
  if (kv_heads == 0 || heads % kv_heads != 0) {
    return make_error(Errc::InvalidArgument, "dit2d(Krea): the heads do not divide into KV heads");
  }
  const std::uint32_t repeat = heads / kv_heads;
  ExpandedKV out;
  out.q.resize(static_cast<std::size_t>(heads) * head_dim * kv.in_features);
  out.scale.resize(static_cast<std::size_t>(heads) * head_dim);
  for (std::uint32_t r = 0; r < heads * head_dim; ++r) {
    const std::uint32_t src = (r / head_dim / repeat) * head_dim + (r % head_dim);
    std::memcpy(out.q.data() + static_cast<std::size_t>(r) * kv.in_features, kv.q.data() + src * kv.in_features, kv.in_features);
    out.scale[r] = kv.scale[src];
  }
  return out;
}

// Maps every H3Block slot to the Krea checkpoint tensors it draws from (docs/native_dit2d_tensor_map.md).
// The two fused layers (qkv, fc1's gate+up) are built in the source's storage, so the QuantizedLinear
// spans they return stay valid during create()'s single pass.
class KreaSource final : public BlockWeightSource {
 public:
  KreaSource(const SafetensorsFile& file, const BlockDims& dims, std::uint32_t block_index)
      : file_(file), dims_(dims), block_(block_index) {}

  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    switch (slot) {
      case LinearSlot::Qkv: return fused_qkv();
      case LinearSlot::Out: return read_krea_linear(file_, t("attn.wo"), dims_.hidden, dims_.hidden);
      case LinearSlot::Fc1: return fused_fc1();
      case LinearSlot::Fc2: return read_krea_linear(file_, t("mlp.down"), dims_.hidden, dims_.ffn);
      case LinearSlot::Gate: return read_krea_linear(file_, t("attn.gate"), dims_.hidden, dims_.hidden);
      default:
        return make_error(Errc::Unsupported, "dit2d(Krea): the Krea block has no other slot");
    }
  }

  // The host decode of a slot (H3Block uses it when a layer is not a W8A8 int8 layer): the
  // dequantized weight is float32(int8) * scale, the same product the device path forms.
  Result<ltx25::LinearWeights> linear(LinearSlot slot) override {
    ltx25::QuantizedLinear q = linear_quantized(slot).value();
    ltx25::LinearWeights w;
    w.out_features = q.out_features;
    w.in_features = q.in_features;
    w.rotation_group = q.rotation_group;
    w.weight.resize(static_cast<std::size_t>(q.out_features) * q.in_features);
    for (std::uint64_t i = 0; i < q.q.size(); ++i) w.weight[i] = static_cast<float>(q.q[i]) * q.scale[i / q.in_features];
    return w;
  }

  Result<std::vector<float>> vector(VectorSlot slot) override {
    // Krea's RMSNorm is zero-centered (norm(x) * (1 + scale)), while H3Block scales by weight directly.
    Result<std::vector<float>> out = [&]() -> Result<std::vector<float>> {
      switch (slot) {
        case VectorSlot::QNorm: return read_vec(file_, t("attn.qknorm.qnorm.scale"));
        case VectorSlot::KNorm: return read_vec(file_, t("attn.qknorm.knorm.scale"));
        case VectorSlot::Norm1: return read_vec(file_, t("prenorm.scale"));
        case VectorSlot::Norm2: return read_vec(file_, t("postnorm.scale"));
        default:
          return make_error(Errc::Unsupported, "dit2d(Krea): the Krea block has no other vector");
      }
    }();
    if (out) {
      for (float& x : out.value()) x += 1.0F;
    }
    return out;
  }

 private:
  std::string t(const std::string& name) const { return block_tensor("krea", block_, name); }

  // The H3Block Qkv slot: [3 * inner, hidden], laid out q, then k, then v.
  Result<ltx25::QuantizedLinear> fused_qkv() {
    if (fused_qkv_.empty()) {
      Result<ltx25::QuantizedLinear> q = read_krea_linear(file_, t("attn.wq"), dims_.hidden, dims_.hidden);
      if (!q) return std::move(q).take_error();
      Result<ltx25::QuantizedLinear> k = read_krea_linear(file_, t("attn.wk"), dims_.kv_heads * dims_.head_dim, dims_.hidden);
      if (!k) return std::move(k).take_error();
      Result<ltx25::QuantizedLinear> v = read_krea_linear(file_, t("attn.wv"), dims_.kv_heads * dims_.head_dim, dims_.hidden);
      if (!v) return std::move(v).take_error();
      Result<ExpandedKV> ke = expand_kv(k.value(), dims_.heads, dims_.kv_heads, dims_.head_dim);
      if (!ke) return std::move(ke).take_error();
      Result<ExpandedKV> ve = expand_kv(v.value(), dims_.heads, dims_.kv_heads, dims_.head_dim);
      if (!ve) return std::move(ve).take_error();
      fused_qkv_rotation_ = q.value().rotation_group;
      fused_qkv_.assign(q.value().q.begin(), q.value().q.end());
      fused_qkv_.insert(fused_qkv_.end(), ke.value().q.begin(), ke.value().q.end());
      fused_qkv_.insert(fused_qkv_.end(), ve.value().q.begin(), ve.value().q.end());
      fused_qkv_scale_.insert(fused_qkv_scale_.end(), q.value().scale.begin(), q.value().scale.end());
      fused_qkv_scale_.insert(fused_qkv_scale_.end(), ke.value().scale.begin(), ke.value().scale.end());
      fused_qkv_scale_.insert(fused_qkv_scale_.end(), ve.value().scale.begin(), ve.value().scale.end());
    }
    ltx25::QuantizedLinear fused;
    fused.out_features = 3 * dims_.hidden;
    fused.in_features = dims_.hidden;
    fused.rotation_group = fused_qkv_rotation_;
    fused.q = std::span<const std::int8_t>(fused_qkv_);
    fused.scale = fused_qkv_scale_;
    return fused;
  }

  // The H3Block Fc1 slot: [2 * ffn, hidden] - the gate half, then the value half of the SwiGLU.
  Result<ltx25::QuantizedLinear> fused_fc1() {
    if (fused_fc1_.empty()) {
      Result<ltx25::QuantizedLinear> gate = read_krea_linear(file_, t("mlp.gate"), dims_.ffn, dims_.hidden);
      if (!gate) return std::move(gate).take_error();
      Result<ltx25::QuantizedLinear> up = read_krea_linear(file_, t("mlp.up"), dims_.ffn, dims_.hidden);
      if (!up) return std::move(up).take_error();
      fused_fc1_rotation_ = gate.value().rotation_group;
      fused_fc1_.insert(fused_fc1_.end(), gate.value().q.begin(), gate.value().q.end());
      fused_fc1_.insert(fused_fc1_.end(), up.value().q.begin(), up.value().q.end());
      fused_fc1_scale_.insert(fused_fc1_scale_.end(), gate.value().scale.begin(), gate.value().scale.end());
      fused_fc1_scale_.insert(fused_fc1_scale_.end(), up.value().scale.begin(), up.value().scale.end());
    }
    ltx25::QuantizedLinear fused;
    fused.out_features = 2 * dims_.ffn;
    fused.in_features = dims_.hidden;
    fused.rotation_group = fused_fc1_rotation_;
    fused.q = std::span<const std::int8_t>(fused_fc1_);
    fused.scale = fused_fc1_scale_;
    return fused;
  }

  const SafetensorsFile& file_;
  BlockDims dims_;
  std::uint32_t block_;
  mutable std::uint32_t fused_qkv_rotation_{0}, fused_fc1_rotation_{0};
  mutable std::vector<std::int8_t> fused_qkv_, fused_fc1_;
  mutable std::vector<float> fused_qkv_scale_, fused_fc1_scale_;
};

// ----------------------------------------------------------------------------- the attention gate

std::uint64_t activation_bytes(DType type) { return type == DType::F32 ? 4u : 2u; }

inline Status run_op(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
}

Result<std::vector<float>> fetch(host::Context& ctx, const host::Buffer& buffer, DType type, std::uint64_t count,
                                 std::uint64_t offset_values) {
  std::vector<float> out(static_cast<std::size_t>(count));
  const std::uint64_t offset = offset_values * activation_bytes(type);
  if (type == DType::F32) {
    if (Status s = ctx.download(buffer, offset,
                                std::span<std::byte>(reinterpret_cast<std::byte*>(out.data()), out.size() * 4));
        !s.ok()) {
      return std::move(s).take_error();
    }
  } else if (type == DType::BF16) {
    std::vector<std::uint16_t> half(out.size());
    if (Status s = ctx.download(buffer, offset,
                                std::span<std::byte>(reinterpret_cast<std::byte*>(half.data()), half.size() * 2));
        !s.ok()) {
      return std::move(s).take_error();
    }
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(half[i]);
  } else {
    return make_error(Errc::Unsupported, "the Krea attention provider runs F32 and BF16 activations");
  }
  return out;
}

Status store(host::Context& ctx, const host::Buffer& buffer, DType type, std::uint64_t offset_values,
             const std::vector<float>& values) {
  if (type == DType::F32) {
    return ctx.upload(buffer, offset_values * 4,
                      std::span<const std::byte>(reinterpret_cast<const std::byte*>(values.data()), values.size() * 4));
  }
  std::vector<std::uint16_t> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) half[i] = f32_to_bf16(values[i]);
  return ctx.upload(buffer, offset_values * 2,
                    std::span<const std::byte>(reinterpret_cast<const std::byte*>(half.data()), half.size() * 2));
}

// Krea 2's attention is full (no mask) but gated per head channel. The scores, softmax, values and
// heads merge all run on the card through the same batched GEMMs SOFTMAX_ROWS as H3Block's Dense
// attention; only the final [tokens, heads * head_dim] product by sigmoid(gate) is formed on the
// host, where the gate's per-channel layout is a single multiply. No q/k/v download.
class KreaAttentionProvider : public AttentionProvider {
 public:
  bool wants_gate() const override { return true; }

  Status attend(const AttentionCall& call) override {
    using zethus::ltx25::detail::GemmShape;
    using zethus::ltx25::detail::op_desc;
    using zethus::ltx25::detail::run_gemm;
    const std::uint32_t T = call.tokens, H = call.heads, d = call.head_dim;
    const std::uint64_t a = activation_bytes(call.activation);
    if (call.gate == nullptr) return make_error(Errc::InvalidArgument, "dit2d(Krea): the attention provider needs the gate");
    if ((call.activation == DType::F32 || call.activation == DType::BF16) && d == 128) {
      zethus_op_desc flash = op_desc(ZETHUS_OP_FLASH_ATTN, DType::BF16, T, 0);
      flash.heads = H;
      flash.head_dim = d;
      flash.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(d));
      flash.attn_batch = 1;
      flash.attn_key_rows = T;
      zethus_op_desc split = op_desc(ZETHUS_OP_HEADS_SPLIT, DType::BF16, T, 0);
      split.heads = H;
      split.head_dim = d;
      zethus_op_desc merge = op_desc(ZETHUS_OP_HEADS_MERGE, DType::BF16, T, 0);
      merge.heads = H;
      merge.head_dim = d;
      merge.aux_dtype = zethus::ltx25::detail::code(call.activation);
      merge.flags = ZETHUS_HEADS_MERGE_GATE_CHANNEL;
      merge.scalar = 1.0F;
      zethus_op_desc convert_in = op_desc(ZETHUS_OP_CONVERT_ROWS, DType::BF16, T, static_cast<std::uint64_t>(H) * d);
      convert_in.aux_dtype = ZETHUS_DTYPE_F32;
      zethus_op_desc convert_out = op_desc(ZETHUS_OP_CONVERT_ROWS, DType::F32, T, static_cast<std::uint64_t>(H) * d);
      convert_out.aux_dtype = ZETHUS_DTYPE_BF16;
      const bool converts = call.activation != DType::F32 ||
                            (call.context->op_check(convert_in).ok() && call.context->op_check(convert_out).ok());
      if (call.context->op_check(flash).ok() && call.context->op_check(split).ok() &&
          call.context->op_check(merge).ok() && converts) {
        return attend_flash(call, flash, split, merge);
      }
    }
    if (Status s = ensure_scratch(*call.context, T, call.activation); !s.ok()) return s;
    Scratch& sc = scratch_;

    zethus_op_desc split = op_desc(ZETHUS_OP_HEADS_SPLIT, call.activation, T, 0);
    split.heads = H;
    split.head_dim = d;
    if (Status s = run_op(*call.context, split, {{call.q, 0}, {&*sc.qh, 0}}); !s.ok()) return s;
    if (Status s = run_op(*call.context, split, {{call.k, 0}, {&*sc.kh, 0}}); !s.ok()) return s;
    if (Status s = run_op(*call.context, split, {{call.v, 0}, {&*sc.vh, 0}}); !s.ok()) return s;

    const bool narrow = call.activation != DType::F32;
    const host::Buffer& prob_buffer = narrow ? *sc.probs : *sc.scores;
    constexpr std::uint64_t kRows = 64;
    for (std::uint64_t q0 = 0; q0 < T; q0 += kRows) {
      const std::uint64_t rows = std::min<std::uint64_t>(kRows, T - q0);
      GemmShape scores;
      scores.m = static_cast<std::int64_t>(rows);
      scores.n = static_cast<std::int64_t>(T);
      scores.k = static_cast<std::int64_t>(d);
      scores.batch = H;
      scores.trans_b = true;
      scores.a = scores.b = call.activation;
      scores.c = DType::F32;
      scores.lda = scores.ldb = static_cast<std::int64_t>(d);
      scores.ldc = static_cast<std::int64_t>(T);
      scores.stride_a = scores.stride_b = static_cast<std::int64_t>(T) * d;
      scores.stride_c = static_cast<std::int64_t>(rows * T);
      scores.alpha = 1.0 / std::sqrt(static_cast<double>(d));
      if (Status s = run_gemm(*call.context, "", scores, {&*sc.qh, q0 * d * a}, {&*sc.kh, 0}, {&*sc.scores, 0}); !s.ok()) {
        return s;
      }
      zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, T);
      if (narrow) {
        softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
        softmax.aux_dtype = zethus::ltx25::detail::code(call.activation);
        if (Status s = run_op(*call.context, softmax, {{&*sc.scores, 0}, {&prob_buffer, 0}}); !s.ok()) return s;
      } else {
        if (Status s = run_op(*call.context, softmax, {{&*sc.scores, 0}, {&*sc.scores, 0}}); !s.ok()) return s;
      }
      GemmShape values;
      values.m = static_cast<std::int64_t>(rows);
      values.n = static_cast<std::int64_t>(d);
      values.k = static_cast<std::int64_t>(T);
      values.batch = H;
      values.a = values.b = values.c = call.activation;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = values.ldc = static_cast<std::int64_t>(d);
      values.stride_a = static_cast<std::int64_t>(rows * T);
      values.stride_b = static_cast<std::int64_t>(T * d);
      values.stride_c = static_cast<std::int64_t>(T * d);
      if (Status s = run_gemm(*call.context, "", values, {&prob_buffer, 0}, {&*sc.vh, 0}, {&*sc.ctxh, q0 * d * a}); !s.ok()) {
        return s;
      }
    }
    // Merge heads and apply per-channel sigmoid gate directly on the GPU (zero PCIe round-trips).
    zethus_op_desc merge = op_desc(ZETHUS_OP_HEADS_MERGE, call.activation, T, 0);
    merge.heads = H;
    merge.head_dim = d;
    merge.aux_dtype = call.activation == DType::BF16 ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32;
    merge.flags = ZETHUS_HEADS_MERGE_GATE_CHANNEL;
    merge.scalar = 1.0f;
    return run_op(*call.context, merge, {{&*sc.ctxh, 0}, {call.out, 0}, {call.gate, 0}});
  }

 private:
  struct FlashScratch {
    std::uint64_t tokens{0}, heads{0}, head_dim{0};
    std::optional<host::Buffer> q, k, v, out, vt;
  };

  Status ensure_flash_scratch(host::Context& ctx, std::uint32_t tokens, std::uint32_t heads, std::uint32_t head_dim) {
    if (flash_.out && flash_.tokens >= tokens && flash_.heads >= heads && flash_.head_dim >= head_dim) return {};
    if (flash_.out) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    FlashScratch fresh;
    fresh.tokens = std::max<std::uint64_t>(flash_.tokens, tokens);
    fresh.heads = std::max<std::uint64_t>(flash_.heads, heads);
    fresh.head_dim = std::max<std::uint64_t>(flash_.head_dim, head_dim);
    const std::uint64_t packed = fresh.heads * fresh.tokens * fresh.head_dim * sizeof(std::uint16_t);
    const std::uint64_t padded = (fresh.tokens + 63) / 64 * 64;
    const std::uint64_t vt = fresh.heads * fresh.head_dim * padded * sizeof(std::uint16_t);
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {{&fresh.q, packed}, {&fresh.k, packed}, {&fresh.v, packed}, {&fresh.out, packed}, {&fresh.vt, vt}};
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    flash_ = std::move(fresh);
    return {};
  }

  Status attend_flash(const AttentionCall& call, zethus_op_desc flash, zethus_op_desc split, zethus_op_desc merge) {
    const std::uint32_t T = call.tokens, H = call.heads, d = call.head_dim;
    if (Status s = ensure_flash_scratch(*call.context, T, H, d); !s.ok()) return s;
    FlashScratch& sc = flash_;
    const std::uint64_t cols = static_cast<std::uint64_t>(H) * d;
    auto convert = [&](DType to, DType from, const host::Buffer* src, const host::Buffer* dst) {
      zethus_op_desc d = zethus::ltx25::detail::op_desc(ZETHUS_OP_CONVERT_ROWS, to, T, cols);
      d.aux_dtype = zethus::ltx25::detail::code(from);
      return run_op(*call.context, d, {{src, 0}, {dst, 0}});
    };
    host::BufferRef q{call.q, 0}, k{call.k, 0}, v{call.v, 0};
    if (call.activation == DType::F32) {
      if (Status s = convert(DType::BF16, DType::F32, call.q, &*sc.q); !s.ok()) return s;
      if (Status s = convert(DType::BF16, DType::F32, call.k, &*sc.k); !s.ok()) return s;
      if (Status s = convert(DType::BF16, DType::F32, call.v, &*sc.v); !s.ok()) return s;
      q = {&*sc.q, 0};
      k = {&*sc.k, 0};
      v = {&*sc.v, 0};
    }
    if (Status s = run_op(*call.context, flash, {q, k, v, {&*sc.out, 0}, {&*sc.vt, 0}}); !s.ok()) {
      return s;
    }
    // Flash has finished reading q/k/v on this ordered stream. Reuse q for the split heads and k for the
    // gated packed result; no individual operation aliases an input with its output.
    if (Status s = run_op(*call.context, split, {{&*sc.out, 0}, {&*sc.q, 0}}); !s.ok()) return s;
    if (call.activation == DType::BF16) {
      return run_op(*call.context, merge, {{&*sc.q, 0}, {call.out, 0}, {call.gate, 0}});
    }
    if (Status s = run_op(*call.context, merge, {{&*sc.q, 0}, {&*sc.k, 0}, {call.gate, 0}}); !s.ok()) return s;
    return convert(DType::F32, DType::BF16, &*sc.k, call.out);
  }

  FlashScratch flash_;

  struct Scratch {
    std::uint32_t tokens{0};
    std::optional<host::Buffer> qh, kh, vh, scores, probs, ctxh, merged;
  };

  Status ensure_scratch(host::Context& ctx, std::uint32_t tokens, DType act) {
    if (scratch_.tokens == tokens) return {};
    if (scratch_.qh) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    Scratch fresh;
    fresh.tokens = tokens;
    const std::uint64_t H = heads_, d = head_dim_, a = activation_bytes(act);
    const std::uint64_t rows = std::min<std::uint64_t>(64, tokens ? tokens : 1);
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {{&fresh.qh, H * tokens * d * a},
                          {&fresh.kh, H * tokens * d * a},
                          {&fresh.vh, H * tokens * d * a},
                          {&fresh.scores, H * rows * tokens * 4},
                          {&fresh.probs, act == DType::F32 ? 0 : H * rows * tokens * a},
                          {&fresh.ctxh, H * tokens * d * a},
                          {&fresh.merged, tokens * H * d * a}};
    for (const Item& item : items) {
      if (item.bytes == 0) continue;
      Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    scratch_ = std::move(fresh);
    return {};
  }

  void release_scratch() override {
    scratch_ = Scratch{};
    flash_ = FlashScratch{};
  }

  Scratch scratch_;
  std::uint32_t heads_{48}, head_dim_{128};
};

}  // namespace

namespace {

Result<std::vector<float>> krea2_rope_table_impl(std::uint32_t text_tokens, std::uint32_t grid_h, std::uint32_t grid_w,
                                                 const std::vector<CondSpan>& spans, double theta) {
  constexpr std::array<std::uint32_t, 3> kAxes{32, 48, 48};
  constexpr std::uint32_t kPairs = 64;
  if (grid_h == 0 || grid_w == 0) {
    return make_error(Errc::InvalidArgument, "dit2d(Krea): an empty image grid");
  }
  std::uint64_t cond_tokens = 0;
  for (const CondSpan& s : spans) {
    if (s.grid_h == 0 || s.grid_w == 0) {
      return make_error(Errc::InvalidArgument, "dit2d(Krea): a conditioning frame has an empty grid");
    }
    cond_tokens += static_cast<std::uint64_t>(s.grid_h) * s.grid_w;
  }
  const std::uint64_t tokens = static_cast<std::uint64_t>(text_tokens) + cond_tokens + grid_h * grid_w;
  std::vector<float> freqs(static_cast<std::size_t>(tokens) * kPairs * 2);
  auto emit = [&](std::uint64_t t, const std::int64_t pos[3]) {
    std::uint32_t pair = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const std::uint32_t dim = kAxes[axis];
      for (std::uint32_t i = 0; i < dim / 2; ++i, ++pair) {
        const double omega = 1.0 / std::pow(theta, static_cast<double>(2 * i) / dim);
        const double angle = static_cast<double>(pos[axis]) * omega;
        freqs[(static_cast<std::size_t>(t) * kPairs + pair) * 2] = static_cast<float>(std::cos(angle));
        freqs[(static_cast<std::size_t>(t) * kPairs + pair) * 2 + 1] = static_cast<float>(std::sin(angle));
      }
    }
  };
  const std::int64_t zero[3] = {0, 0, 0};
  for (std::uint32_t t = 0; t < text_tokens; ++t) emit(t, zero);
  std::uint64_t row = text_tokens;
  for (std::size_t k = 0; k < spans.size(); ++k) {
    const CondSpan& s = spans[k];
    const std::int64_t off_h = (static_cast<std::int64_t>(grid_h) - static_cast<std::int64_t>(s.grid_h)) / 2;
    const std::int64_t off_w = (static_cast<std::int64_t>(grid_w) - static_cast<std::int64_t>(s.grid_w)) / 2;
    for (std::uint32_t r = 0; r < s.grid_h * s.grid_w; ++r, ++row) {
      const std::int64_t pos[3] = {static_cast<std::int64_t>(k) + 1, off_h + r / s.grid_w, off_w + r % s.grid_w};
      emit(row, pos);
    }
  }
  for (std::uint32_t r = 0; r < grid_h * grid_w; ++r, ++row) {
    const std::int64_t pos[3] = {0, static_cast<std::int64_t>(r / grid_w), static_cast<std::int64_t>(r % grid_w)};
    emit(row, pos);
  }
  return freqs;
}

}  // namespace

Result<std::vector<float>> krea2_rope_table(std::uint32_t text_tokens, std::uint32_t grid_h, std::uint32_t grid_w,
                                            double theta) {
  return krea2_rope_table_impl(text_tokens, grid_h, grid_w, {}, theta);
}

Result<std::vector<float>> krea2_rope_table(std::uint32_t text_tokens, std::uint32_t grid_h, std::uint32_t grid_w,
                                            const std::vector<CondSpan>& spans, double theta) {
  return krea2_rope_table_impl(text_tokens, grid_h, grid_w, spans, theta);
}

std::unique_ptr<AttentionProvider> make_krea_attention_provider() { return std::make_unique<KreaAttentionProvider>(); }

std::unique_ptr<BlockWeightSource> krea_block_source(const SafetensorsFile& file, const BlockDims& dims,
                                                     std::uint32_t block_index) {
  return std::make_unique<KreaSource>(file, dims, block_index);
}

float krea_gate_multiplier(float logit) noexcept {
  // sigmoid, evaluated in double then rounded once (the worker's sigmoid_(gate) on BF16/F32).
  return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(logit))));
}

float krea2_tproj_activation(float x) noexcept {
  // nn.GELU(approximate="tanh"): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), evaluated in
  // double and rounded once.
  const double v = static_cast<double>(x);
  const double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
  return static_cast<float>(0.5 * v * (1.0 + std::tanh(inner)));
}

Status krea2_reload_block(DitBlock& block, const SafetensorsFile& file, std::uint32_t block_index) {
  KreaSource source(file, kKrea2, block_index);
  return block.reload_with(source);
}

Result<DitBlock> krea2_turbo_block(host::Context& context, const SafetensorsFile& file, std::uint32_t block_index, DType activation,
                                   BlockOptions::VectorUpload vector_upload) {
  const BlockDims* d = block_dims("krea");
  if (d == nullptr) return make_error(Errc::InvalidArgument, "dit2d: family 'krea' has no native weight map");
  // H3Block's dims; a zero-angle rope pair stands in for the checkpoint's missing rope tensors
  // (apply_rope is then identity). No AdaLN (Krea uses pre/post norms + mod.lin), and the gate
  // slot is filled from "attn.gate".
  zethus::h3::BlockDims h3_dims;
  h3_dims.hidden = d->hidden;
  h3_dims.heads = d->heads;
  h3_dims.head_dim = d->head_dim;
  h3_dims.ffn = d->ffn;
  h3_dims.rope_pairs = 1;
  h3_dims.norm_eps = d->norm_eps;
  host::trace_mark("krea_block_create_begin");
  KreaSource source(file, *d, block_index);
  BlockWeightSource& src = source;
  BlockOptions options;
  options.vector_upload = vector_upload;
  Result<H3Block> block = H3Block::create(context, h3_dims, activation, src, options, /*with_adaln=*/false, /*with_gate=*/true);
  if (!block) return std::move(block).take_error();
  host::trace_mark("krea_block_created");
  Result<DitBlock> result = DitBlock::adopt(context, std::move(block).value(), *d);
  if (!result) return std::move(result).take_error();
  result.value().set_attention_provider(std::make_unique<KreaAttentionProvider>());
  host::trace_mark("krea_block_adopted");
  return result;
}

}  // namespace zethus::core::dit2d
