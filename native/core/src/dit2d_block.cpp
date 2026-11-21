// Stage B1: the native DiT block for the int8 ConvRot image models (docs/NATIVE_DIT2D_PLAN.md).
// Qwen21-style arithmetic is the shared H3Block's (per-head QK RMS, dense attention, output
// projection, SwiGLU img MLP, both residuals); DitSource maps the Qwen21 checkpoint tensors onto
// H3Block's slots: separate to_q/to_k/to_v -> qkv_proj, img_mlp.gate_layer + img_mlp.proj -> fc1
// (gate+value halves), img_mlp.out -> fc2, norm_q/norm_k -> QNorm/KNorm, and no AdaLN or gate.
// Krea 2 (stage B2) is the same skeleton plus GQA, an attention gate and pre/post norms.
#include "zethus/core/dit2d_block.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
using zethus::h3::Attention;
using zethus::h3::AttentionProvider;
using zethus::h3::BlockInputs;
using zethus::h3::BlockOptions;
using zethus::h3::BlockResult;
using zethus::h3::BlockWeightSource;
using zethus::h3::H3Block;
using zethus::h3::LinearSlot;
using zethus::h3::NormProvider;
using zethus::h3::LowRankFactors;
using zethus::h3::RopeTables;
using zethus::h3::VectorSlot;
using zethus::h3::Segment;
namespace {

Result<ltx25::QuantizedLinear> read_q8(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* w = file.index().find(name + ".weight");
  if (w == nullptr || w->dtype != DType::I8 || w->rank != 2) {
    return make_error(Errc::NotFound, strf("dit2d: %s is not an I8 linear", name.c_str()));
  }
  Result<std::span<const std::byte>> wb = file.tensor_bytes(*w);
  if (!wb) return std::move(wb).take_error();
  ltx25::QuantizedLinear v;
  v.q = std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(wb.value().data()), w->dims[0] * w->dims[1]);
  v.out_features = static_cast<std::uint32_t>(w->dims[0]);
  v.in_features = static_cast<std::uint32_t>(w->dims[1]);
  const std::string s_name = name + ".weight_scale";
  const TensorInfo* s = file.index().find(s_name);
  if (s == nullptr || s->dtype != DType::F32 || s->rank != 2 || s->dims[0] != v.out_features || s->dims[1] != 1) {
    return make_error(Errc::NotFound, strf("dit2d: %s is not an F32 row scale", s_name.c_str()));
  }
  Result<std::span<const std::byte>> sb = file.tensor_bytes(*s);
  if (!sb) return std::move(sb).take_error();
  const float* p = reinterpret_cast<const float*>(sb.value().data());
  v.scale.assign(p, p + v.out_features);
  return v;
}

Result<std::vector<float>> read_vec(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name + ".weight");
  if (t == nullptr || t->dtype != DType::BF16) {
    return make_error(Errc::NotFound, strf("dit2d: %s is not a BF16 vector", name.c_str()));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(t->dims[0]);
  for (std::uint64_t i = 0; i < t->dims[0]; ++i) out[i] = bf16_to_f32(reinterpret_cast<const std::uint16_t*>(bytes.value().data())[i]);
  return out;
}

// Maps every H3Block slot to the Qwen21 checkpoint tensors it draws from. The fused layers (qkv,
// fc1's gate+value) are kept in source-lifetime vectors so the returned QuantizedLinear spans
// stay valid during create()'s single pass.
class Qwen21Source final : public BlockWeightSource {
 public:
  Qwen21Source(const SafetensorsFile& file, BlockDims dims, std::uint32_t block_index)
      : file_(file), dims_(dims), block_(block_index) {}

  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    switch (slot) {
      case LinearSlot::Qkv: {
        if (fused_q_.empty()) fuse_q();
        return ltx25::QuantizedLinear{static_cast<std::uint32_t>(dims_.hidden) * 3, dims_.hidden, 256,
                                      std::span<const std::int8_t>(fused_q_), std::move(fused_q_scale_), {}};
      }
      case LinearSlot::Out:
        return read_q8(file_, t("attn.to_out.0"));
      case LinearSlot::Fc1: {
        if (fused_f1_.empty()) fuse_f1();
        return ltx25::QuantizedLinear{static_cast<std::uint32_t>(dims_.ffn) * 2, dims_.hidden, 256,
                                      std::span<const std::int8_t>(fused_f1_), std::move(fused_f1_scale_), {}};
      }
      case LinearSlot::Fc2:
        return read_q8(file_, t("img_mlp.out"));
      default:
        return make_error(Errc::Unsupported, "dit2d: a Qwen21 block has no other slot");
    }
  }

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

  Result<ltx25::EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override {
    return ltx25::encode_linear_weights(linear(slot).value(), storage);
  }

  Result<std::vector<float>> vector(VectorSlot slot) override {
    switch (slot) {
      case VectorSlot::QNorm:
        return read_vec(file_, t("attn.norm_q"));
      case VectorSlot::KNorm:
        return read_vec(file_, t("attn.norm_k"));
      case VectorSlot::Norm1:
        return std::vector<float>(dims_.hidden, 1.0F);
      case VectorSlot::Norm2:
        return std::vector<float>(dims_.hidden, 1.0F);
      default:
        return make_error(Errc::Unsupported, "dit2d: a Qwen21 block has no other vector");
    }
  }

 private:
  std::string t(const std::string& name) const { return block_tensor("qwen21", block_, name); }
  void fuse_q() const {
    for (const std::string& name : {t("attn.to_q"), t("attn.to_k"), t("attn.to_v")}) {
      ltx25::QuantizedLinear v = read_q8(file_, name).value();
      fused_q_.insert(fused_q_.end(), v.q.begin(), v.q.end());
      fused_q_scale_.insert(fused_q_scale_.end(), v.scale.begin(), v.scale.end());
    }
  }
  void fuse_f1() const {
    for (const std::string& name : {t("img_mlp.gate_layer"), t("img_mlp.proj")}) {
      ltx25::QuantizedLinear v = read_q8(file_, name).value();
      fused_f1_.insert(fused_f1_.end(), v.q.begin(), v.q.end());
      fused_f1_scale_.insert(fused_f1_scale_.end(), v.scale.begin(), v.scale.end());
    }
  }

  const SafetensorsFile& file_;
  BlockDims dims_;
  std::uint32_t block_;
  mutable std::vector<std::int8_t> fused_q_, fused_f1_;
  mutable std::vector<float> fused_q_scale_, fused_f1_scale_;
};

}  // namespace

struct DitBlock::Impl {
  Impl(host::Context& context, H3Block block_, const BlockDims& dims_)
      : ctx(context), block(std::move(block_)), dims(dims_) {}
  host::Context& ctx;
  H3Block block;
  BlockDims dims;
  // The Krea block's (2 * sigmoid gate) attention provider; null for the Qwen21 block, which
  // runs Attention::Dense.
  std::unique_ptr<AttentionProvider> provider;
  // The Qwen21 block's mean-centred LayerNorm (the ABI's row norm is RMS or none).
  std::unique_ptr<NormProvider> norm_provider;
};
// (using-declarations for H3Block itself are above the anonymous namespace)

Result<DitBlock> DitBlock::create(host::Context& context, const SafetensorsFile& file, const BlockDims& dims,
                                  std::uint32_t block_index, DType activation) {
  // H3Block's dims; a zero-angle rope pair stands in for the checkpoint's missing rope tensors
  // (apply_rope is then identity), and there is no AdaLN or attention gate on a Qwen21 block.
  zethus::h3::BlockDims h3_dims;
  h3_dims.hidden = dims.hidden;
  h3_dims.heads = dims.heads;
  h3_dims.head_dim = dims.head_dim;
  h3_dims.ffn = dims.ffn;
  h3_dims.rope_pairs = 1;
  h3_dims.norm_eps = dims.norm_eps;
  Qwen21Source source(file, dims, block_index);
  BlockWeightSource& src = source;
  Result<H3Block> block = H3Block::create(context, h3_dims, activation, src, BlockOptions{}, false, false);
  if (!block) return std::move(block).take_error();
  std::unique_ptr<Impl> impl(new Impl(context, std::move(block).value(), dims));
  return DitBlock(std::move(impl));
}

DitBlock::~DitBlock() = default;
DitBlock::DitBlock(DitBlock&&) noexcept = default;
DitBlock& DitBlock::operator=(DitBlock&&) noexcept = default;
DitBlock::DitBlock(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Result<DitBlock> DitBlock::adopt(host::Context& context, H3Block block, const BlockDims& dims) {
  std::unique_ptr<Impl> impl(new Impl(context, std::move(block), dims));
  return DitBlock(std::move(impl));
}

void DitBlock::set_attention_provider(std::unique_ptr<AttentionProvider> provider) noexcept {
  impl_->provider = std::move(provider);
}

void DitBlock::set_norm_provider(std::unique_ptr<NormProvider> provider) noexcept {
  impl_->norm_provider = std::move(provider);
}
Status DitBlock::set_adapters(std::string_view module, std::span<const LowRankFactors> factors) {
  const BlockDims& d = impl_->dims;
  const bool qwen = d.prefix == "transformer_blocks";
  std::string slot_name;
  std::optional<LinearSlot> slot;
  if (qwen) {
    if (module == "attn.to_out.0") slot = LinearSlot::Out;
    else if (module == "img_mlp.out") slot = LinearSlot::Fc2;
  } else {
    if (module == "attn.wo") slot = LinearSlot::Out;
    else if (module == "mlp.down") slot = LinearSlot::Fc2;
    else if (module == "attn.gate") slot = LinearSlot::Gate;
  }
  if (!slot) {
    return make_error(Errc::Unsupported,
                      strf("dit2d: checkpoint module '%s' has no one-to-one native adapter slot (fused qkv/ffn slots are not bound yet)",
                           std::string(module).c_str()));
  }
  return impl_->block.set_adapters(*slot, factors);
}


const BlockDims& DitBlock::dims() const noexcept { return impl_->dims; }

Result<DitBlockResult> DitBlock::run(const DitBlockIO& io) const {
  if (io.src == nullptr || io.tokens == 0) {
    return make_error(Errc::InvalidArgument, "dit2d: run needs an input buffer and tokens");
  }
  const std::uint32_t T = static_cast<std::uint32_t>(io.tokens), D = impl_->dims.hidden;
  BlockInputs in;
  in.tokens = T;
  in.x = std::span<const float>(io.src->data(), static_cast<std::size_t>(T) * D);
  // Krea (sigmoid attention gate) and, since B3-C, Qwen21 (real rope + prefix mask) run Provided;
  // a block without a provider runs Dense.
  in.attention = impl_->provider ? Attention::Provided : Attention::Dense;
  if (impl_->provider) in.provider = impl_->provider.get();
  std::vector<float> own_modulation;  // the broadcast rows this run builds; outlives `in`
  std::vector<Segment> own_segments;
  if (!io.modulation.empty()) {
    // Qwen21: the caller's modulation table and its segments, kept verbatim. The rows are the
    // family's [step, t=0] modulation, already mapped to the H3Block chunk order and with the
    // residual gates' tanh pre-applied (DitBlockIO::modulation).
    if (io.modulation.size() % (static_cast<std::size_t>(6) * D) != 0 || io.segments.empty()) {
      return make_error(Errc::InvalidArgument, "dit2d: a modulation table needs whole rows and at least one segment");
    }
    in.modulation = io.modulation;
    in.segments = io.segments;
  } else if (io.modulation_row != nullptr) {
    // The native Krea 2 modulation: the worker's DoubleSharedModulation row ([6 * hidden],
    // mapped by the caller to the H3Block chunk order), broadcast over the sequence.
    const std::uint64_t row = io.modulation_row->size();
    if (row == 0 || row % D != 0 || row / D != 6) {
      return make_error(Errc::InvalidArgument, "dit2d: a modulation row must be 6 * hidden values");
    }
    own_modulation.assign(static_cast<std::size_t>(T) * row, 0.0F);
    for (std::uint32_t t = 0; t < T; ++t) {
      std::memcpy(own_modulation.data() + static_cast<std::size_t>(t) * row, io.modulation_row->data(), row * 4);
    }
    in.modulation = std::span<const float>(own_modulation);
  } else {
    // No AdaLN: the modulation every run must bring is shift 0, scale 0, gate 1
    // (kAdaChunks order: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]).
    const std::uint64_t D6 = D * 6;
    own_modulation.assign(static_cast<std::size_t>(T) * D6, 0.0F);
    for (std::uint32_t t = 0; t < T; ++t) {
      for (std::uint32_t j = 0; j < D; ++j) {
        own_modulation[static_cast<std::size_t>(t) * D6 + 2 * D + j] = 1.0F;  // gate_msa = 1
        own_modulation[static_cast<std::size_t>(t) * D6 + 5 * D + j] = 1.0F;  // gate_mlp = 1
      }
    }
    in.modulation = std::span<const float>(own_modulation);
  }
  if (in.segments.empty()) {
    own_segments.push_back(Segment{0, T, 0});
    in.segments = std::span<const Segment>(own_segments);
  }
  if (impl_->norm_provider != nullptr) in.norm_provider = impl_->norm_provider.get();
  std::optional<Result<RopeTables>> zero_rope;
  if (io.rope != nullptr) {
    in.rope = io.rope;
  } else {
    const std::vector<float> zero_angles(T, 0.0F), one_cos(T, 1.0F);
    zero_rope = RopeTables::create(impl_->ctx, impl_->block.dims(), impl_->block.activation(), T,
                                   std::span<const float>(one_cos.data(), one_cos.size()),
                                   std::span<const float>(zero_angles.data(), zero_angles.size()));
    if (!zero_rope.value()) return std::move(zero_rope.value()).take_error();
    in.rope = &zero_rope.value().value();
  }
  Result<BlockResult> r = impl_->block.run(in);
  if (!r) return std::move(r).take_error();
  DitBlockResult out;
  out.x = std::move(r.value().x);
  out.tokens = T;
  out.hidden = D;
  return out;
}

}  // namespace zethus::core::dit2d
