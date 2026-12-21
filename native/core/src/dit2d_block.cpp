// Stage B1: the native DiT block for the int8 ConvRot image models (docs/NATIVE_DIT2D_PLAN.md).
// Qwen21-style arithmetic is the shared H3Block's (per-head QK RMS, dense attention, output
// projection, SwiGLU img MLP, both residuals); DitSource maps the Qwen21 checkpoint tensors onto
// H3Block's slots: separate to_q/to_k/to_v -> qkv_proj, img_mlp.gate_layer + img_mlp.proj -> fc1
// (gate+value halves), img_mlp.out -> fc2, norm_q/norm_k -> QNorm/KNorm, and no AdaLN or gate.
// Krea 2 (stage B2) is the same skeleton plus GQA, an attention gate and pre/post norms.
#include "zethus/core/dit2d_block.hpp"

#include <algorithm>
#include <cstring>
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
  v.rotation_group = 256;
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
    // NoctQ stores gate_layer+proj as one `gate_up` linear [2 * ffn, hidden] (first half gate,
    // second half up/proj, the worker's split_linear_modules_map). Turbo/base store them separate.
    if (file_.index().find(t("img_mlp.gate_up") + ".weight") != nullptr) {
      ltx25::QuantizedLinear v = read_q8(file_, t("img_mlp.gate_up")).value();
      fused_f1_.assign(v.q.begin(), v.q.end());
      fused_f1_scale_.assign(v.scale.begin(), v.scale.end());
      return;
    }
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

std::unique_ptr<BlockWeightSource> qwen21_block_source(const SafetensorsFile& file, const BlockDims& dims,
                                                       std::uint32_t block_index) {
  return std::make_unique<Qwen21Source>(file, dims, block_index);
}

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
Status DitBlock::reload_with(BlockWeightSource& source) {
  return impl_->block.reload(source);
}

Status DitBlock::reload(const SafetensorsFile& file, std::uint32_t block_index) {
  const BlockDims& d = impl_->dims;
  if (block_index >= d.blocks) {
    return make_error(Errc::InvalidArgument, "dit2d: block index outside the family's block count");
  }
  if (d.prefix == "transformer_blocks") {
    Qwen21Source source(file, d, block_index);
    return reload_with(source);
  }
  return make_error(Errc::Unsupported, "dit2d: use the family's streaming reload helper for this block");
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
namespace {

// One storage element decoded to float32 (the factor multiply happens in float32, then rounds
// back to BF16 below: identical device bytes to decoding everything to F32 and letting the
// branch upload convert, without the F32 intermediates' memory traffic).
inline float storage_to_f32(std::span<const std::byte> bytes, std::uint64_t i, DType storage) {
  if (storage == DType::F32) {
    float v;
    std::memcpy(&v, bytes.data() + i * 4, 4);
    return v;
  }
  const std::uint16_t h = reinterpret_cast<const std::uint16_t*>(bytes.data())[i];
  return storage == DType::BF16 ? bf16_to_f32(h) : f16_to_f32(h);
}

// One module's contribution to a fused slot: its factors, the output row offset and how many
// times each KV head's rows repeat (1 except for Krea's GQA k/v; `head_dim` is the KV head width
// the repeat is taken over, so the adapter lands on the same fused rows expand_kv built).
struct FusedPart {
  std::string module;
  std::uint32_t offset{0};
  std::uint32_t repeat{1};
  std::uint32_t head_dim{0};
};

// Builds the block-diagonal A [sum ranks, in] and B [total out, sum ranks] of a fused slot, in
// BF16 (the activation type the branch upload wants, so no F32 round-trip). The factor of each
// source adapter is folded into its B rows so the whole combined branch carries factor 1.
// `rows_per_part` is the unfused width of one part (q/k/v or gate/up).
Status build_fused(const models::AdapterStack& stack, const std::vector<FusedPart>& parts, std::uint32_t in,
                   std::uint32_t rows_per_part, std::vector<std::uint16_t>& a_all, std::vector<std::uint16_t>& b_all,
                   std::uint32_t& rank_all, std::uint32_t total_out) {
  rank_all = 0;
  struct Source {
    const models::AdapterFactors* f;
    std::size_t part;
  };
  std::vector<Source> sources;
  std::uint32_t total_rank = 0;
  for (std::size_t pi = 0; pi < parts.size(); ++pi) {
    const FusedPart& p = parts[pi];
    for (const models::AdapterFactors& f : stack.layers(p.module)) {
      if (f.in_features != in || f.out_features * p.repeat != rows_per_part) {
        return make_error(Errc::InvalidArgument, "dit2d: a fused adapter's factors have the wrong shape for slot '" + p.module + "'");
      }
      sources.push_back({&f, pi});
      total_rank += f.rank;
    }
  }
  if (total_rank == 0) return {};
  a_all.assign(static_cast<std::size_t>(total_rank) * in, std::uint16_t{0});
  b_all.assign(static_cast<std::size_t>(total_out) * total_rank, std::uint16_t{0});
  rank_all = total_rank;
  std::uint32_t r0 = 0;
  for (const Source& src : sources) {
    const FusedPart& p = parts[src.part];
    const models::AdapterFactors& f = *src.f;
    const std::uint32_t rank = f.rank;
    // A carries no factor: copy verbatim when already BF16, otherwise convert element-wise.
    std::uint16_t* a_dst = a_all.data() + static_cast<std::size_t>(r0) * in;
    if (f.storage == DType::BF16) {
      std::memcpy(a_dst, f.a.data(), static_cast<std::size_t>(rank) * in * 2);
    } else {
      for (std::uint64_t i = 0; i < static_cast<std::uint64_t>(rank) * in; ++i) {
        a_dst[i] = f32_to_bf16(storage_to_f32(f.a, i, f.storage));
      }
    }
    const float factor = static_cast<float>(f.factor);
    for (std::uint32_t row = 0; row < rows_per_part; ++row) {
      // Head-major for GQA (the block's expand_kv repeats each KV head's head_dim rows), identity
      // otherwise. A row-major repeat here put K/V deltas on the wrong heads.
      const std::uint32_t source_row = fused_adapter_source_row(row, p.repeat, p.head_dim);
      std::uint16_t* b_dst = b_all.data() + (static_cast<std::size_t>(p.offset + row) * total_rank) + r0;
      const std::uint64_t b_src = static_cast<std::uint64_t>(source_row) * rank;
      for (std::uint32_t j = 0; j < rank; ++j) {
        b_dst[j] = f32_to_bf16(storage_to_f32(f.b, b_src + j, f.storage) * factor);
      }
    }
    r0 += rank;
  }
  return {};
}

}  // namespace

Status DitBlock::set_adapters(const models::AdapterStack& stack, std::uint32_t block_index) {
  const BlockDims& d = impl_->dims;
  const bool qwen = d.prefix == "transformer_blocks";
  const std::string prefix = strf("%s.%u.", d.prefix.c_str(), block_index);
  std::vector<std::string> modules;
  for (const std::string& m : stack.modules()) {
    if (m.rfind(prefix, 0) == 0) modules.push_back(m.substr(prefix.size()));
  }
  if (modules.empty()) return {};

  // One-to-one slots first.
  const auto one_to_one = [&](std::string_view module, LinearSlot slot) -> Status {
    for (const std::string& m : modules) {
      if (m != module) continue;
      std::vector<h3::LowRankFactors> fs;
      for (const models::AdapterFactors& f : stack.layers(prefix + m)) {
        fs.push_back({f.rank, f.in_features, f.out_features, f.storage, f.factor, f.a, f.b});
      }
      return impl_->block.set_adapters(slot, fs);
    }
    return {};
  };
  if (Status s = one_to_one(qwen ? "attn.to_out.0" : "attn.wo", LinearSlot::Out); !s.ok()) return s;
  if (Status s = one_to_one(qwen ? "img_mlp.out" : "mlp.down", LinearSlot::Fc2); !s.ok()) return s;
  if (!qwen) {
    if (Status s = one_to_one("attn.gate", LinearSlot::Gate); !s.ok()) return s;
  }

  // Fused slots.
  struct SlotPlan {
    LinearSlot slot;
    std::vector<FusedPart> parts;
    std::uint32_t in, rows_per_part, total_out;
  };
  std::vector<SlotPlan> plans;
  if (qwen) {
    plans.push_back({LinearSlot::Qkv,
                     {{prefix + "attn.to_q", 0, 1}, {prefix + "attn.to_k", d.hidden, 1}, {prefix + "attn.to_v", 2 * d.hidden, 1}},
                     d.hidden, d.hidden, 3 * d.hidden});
    plans.push_back({LinearSlot::Fc1,
                     {{prefix + "img_mlp.gate_layer", 0, 1}, {prefix + "img_mlp.proj", d.ffn, 1}},
                     d.hidden, d.ffn, 2 * d.ffn});
  } else {
    const std::uint32_t kv = d.kv_heads * d.head_dim;
    const std::uint32_t repeat = d.heads / d.kv_heads;
    plans.push_back({LinearSlot::Qkv,
                     {{prefix + "attn.wq", 0, 1},
                      {prefix + "attn.wk", d.hidden, repeat, d.head_dim},
                      {prefix + "attn.wv", d.hidden + d.heads * d.head_dim, repeat, d.head_dim}},
                     d.hidden, d.heads * d.head_dim, 3 * d.heads * d.head_dim});
    plans.push_back({LinearSlot::Fc1,
                     {{prefix + "mlp.gate", 0, 1}, {prefix + "mlp.up", d.ffn, 1}},
                     d.hidden, d.ffn, 2 * d.ffn});
    (void)kv;
  }
  for (const SlotPlan& plan : plans) {
    bool any = false;
    for (const FusedPart& p : plan.parts) any = any || !stack.layers(p.module).empty();
    if (!any) continue;
    std::vector<std::uint16_t> a_all, b_all;
    std::uint32_t rank_all = 0;
    if (Status s = build_fused(stack, plan.parts, plan.in, plan.rows_per_part, a_all, b_all, rank_all, plan.total_out); !s.ok()) {
      return s;
    }
    if (rank_all == 0) continue;
    const std::span<const std::byte> a_bytes(reinterpret_cast<const std::byte*>(a_all.data()), a_all.size() * 2);
    const std::span<const std::byte> b_bytes(reinterpret_cast<const std::byte*>(b_all.data()), b_all.size() * 2);
    h3::LowRankFactors combined{rank_all, plan.in, plan.total_out, DType::BF16, 1.0, a_bytes, b_bytes};
    if (Status s = impl_->block.set_adapters(plan.slot, {&combined, 1}); !s.ok()) return s;
  }
  return {};
}



const BlockDims& DitBlock::dims() const noexcept { return impl_->dims; }

Status DitBlock::make_resident(
    std::uint32_t blocks,
    const std::function<std::unique_ptr<zethus::h3::BlockWeightSource>(std::uint32_t)>& source_for,
    const std::function<bool()>& cancel) {
  return impl_->block.make_resident(blocks, source_for, cancel);
}

Status DitBlock::use_resident(std::uint32_t index) { return impl_->block.use_resident(index); }

bool DitBlock::can_prefetch() const noexcept { return impl_->block.can_prefetch(); }
Status DitBlock::prefetch_with(BlockWeightSource& source, std::uint64_t after_mark) {
  return impl_->block.prefetch(source, after_mark);
}
Status DitBlock::activate_prefetched() { return impl_->block.activate_prefetched(); }
bool DitBlock::has_prefetched() const noexcept { return impl_->block.has_prefetched(); }
void DitBlock::discard_prefetched() noexcept { impl_->block.discard_prefetched(); }
std::uint64_t DitBlock::standby_bytes() const noexcept { return impl_->block.standby_bytes(); }

H3Block::VectorStats DitBlock::vector_stats() const noexcept { return impl_->block.vector_stats(); }

const host::Buffer& DitBlock::vector_buffer(VectorSlot slot) const { return impl_->block.vector_buffer(slot); }
bool DitBlock::resident_ready() const noexcept { return impl_->block.resident_ready(); }
Status DitBlock::release_scratch() {
  Status s = impl_->block.release_scratch();
  if (!s.ok()) return s;
  if (impl_->provider) impl_->provider->release_scratch();
  return {};
}

Result<DitBlockResult> DitBlock::run(const DitBlockIO& io) const {
  if ((io.src == nullptr && io.hidden == nullptr) || io.tokens == 0) {
    return make_error(Errc::InvalidArgument, "dit2d: run needs an input buffer and tokens");
  }
  const std::uint32_t T = static_cast<std::uint32_t>(io.tokens), D = impl_->dims.hidden;
  BlockInputs in;
  in.tokens = T;
  if (io.hidden != nullptr) {
    in.hidden = io.hidden;
  } else {
    in.x = std::span<const float>(io.src->data(), static_cast<std::size_t>(T) * D);
  }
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
    // mapped by the caller to the H3Block chunk order). ONE row suffices: the block indexes
    // the ada table by segment row (modulate_segments / gated_residual_segments), and the
    // default segment below covers the whole sequence with row 0 - the old per-token
    // broadcast memcpy'd and uploaded ~500 MB of identical rows per block per step.
    const std::uint64_t row = io.modulation_row->size();
    if (row == 0 || row % D != 0 || row / D != 6) {
      return make_error(Errc::InvalidArgument, "dit2d: a modulation row must be 6 * hidden values");
    }
    own_modulation = *io.modulation_row;
    in.modulation = std::span<const float>(own_modulation);
  } else {
    // No AdaLN: the modulation every run must bring is shift 0, scale 0, gate 1
    // (kAdaChunks order: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]).
    // One row, segment row 0 - same single-row contract as above.
    const std::uint64_t D6 = D * 6;
    own_modulation.assign(static_cast<std::size_t>(D6), 0.0F);
    for (std::uint64_t j = 0; j < D; ++j) {
      own_modulation[static_cast<std::size_t>(2 * D + j)] = 1.0F;  // gate_msa = 1
      own_modulation[static_cast<std::size_t>(5 * D + j)] = 1.0F;  // gate_mlp = 1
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
