// The weights of the MiniMax H3 video VAE's ViT decoder: see h3_video_vae_weights.hpp.
#include "zethus/core/h3_video_vae_weights.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::vae {

namespace {

constexpr const char* kBlocks = "decoder.transformer_blocks.";

// The checkpoint's layer behind a slot of the block; nullptr for a slot the VAE's block does not have.
const char* stem_of(LinearSlot slot) noexcept {
  switch (slot) {
    case LinearSlot::Qkv: return "attn.to_qkv";
    case LinearSlot::Out: return "attn.to_out";
    case LinearSlot::Fc1: return "ff.w1";
    case LinearSlot::Fc2: return "ff.w2";
    case LinearSlot::Adaln:
    case LinearSlot::Gate: break;
  }
  return nullptr;
}

Error no_such_slot(LinearSlot slot) {
  return make_error(Errc::Unsupported, std::string("the H3 video VAE's blocks have no ") + linear_slot_name(slot) + " layer (they are made without AdaLN and without a gate)");
}

// Row r of the result is row source[r] of `src` (`row_bytes` bytes a row).
void permute_rows(const std::byte* src, std::byte* dst, std::size_t row_bytes, const std::vector<std::uint32_t>& source) {
  for (std::size_t r = 0; r < source.size(); ++r) std::memcpy(dst + r * row_bytes, src + static_cast<std::size_t>(source[r]) * row_bytes, row_bytes);
}

template <class T>
std::vector<T> permuted(const std::vector<T>& values, std::size_t per_row, const std::vector<std::uint32_t>& source) {
  std::vector<T> out(values.size());
  if (values.size() == source.size() * per_row) {
    permute_rows(reinterpret_cast<const std::byte*>(values.data()), reinterpret_cast<std::byte*>(out.data()), per_row * sizeof(T), source);
  }
  return out;
}

Status check_qkv_rows(std::uint64_t out_features, std::size_t source_rows, const std::string& key) {
  if (out_features != source_rows || source_rows == 0U) {
    return make_error(Errc::Corrupt, strf("%s has %llu rows, a block of this size has %zu (3 x heads x head_dim)", key.c_str(), static_cast<unsigned long long>(out_features), source_rows));
  }
  return Status{};
}

}  // namespace

VaeBlockSource::VaeBlockSource(const SafetensorsFile& file, std::uint32_t block_index, const VaeDims& dims)
    : file_(file), prefix_(kBlocks + std::to_string(block_index) + "."), dims_(dims), qkv_source_(qkv_row_source(dims.heads, dims.head_dim)) {}

Result<ltx25::LinearWeights> VaeBlockSource::linear(LinearSlot slot) {
  const char* stem = stem_of(slot);
  if (stem == nullptr) return no_such_slot(slot);
  Result<ltx25::LinearWeights> layer = ltx25::read_linear(file_, prefix_ + stem);
  if (!layer) return layer;
  if (slot == LinearSlot::Qkv) {
    ltx25::LinearWeights& w = layer.value();
    if (Status s = check_qkv_rows(w.out_features, qkv_source_.size(), prefix_ + stem); !s.ok()) return s.error();
    w.weight = permuted(w.weight, w.in_features, qkv_source_);
    if (!w.bias.empty()) w.bias = permuted(w.bias, 1, qkv_source_);
  }
  return layer;
}

Result<ltx25::EncodedLinear> VaeBlockSource::linear_encoded(LinearSlot slot, DType storage) {
  const char* stem = stem_of(slot);
  if (stem == nullptr) return no_such_slot(slot);
  Result<ltx25::EncodedLinear> layer = ltx25::read_linear_encoded(file_, prefix_ + stem, storage);
  if (!layer) return layer;
  if (slot == LinearSlot::Qkv) {
    ltx25::EncodedLinear& e = layer.value();
    if (Status s = check_qkv_rows(e.out_features, qkv_source_.size(), prefix_ + stem); !s.ok()) return s.error();
    const std::span<const std::byte> bytes = e.weight_data();
    const std::size_t row_bytes = bytes.size() / e.out_features;
    auto regrouped = std::make_unique<std::byte[]>(bytes.size());
    permute_rows(bytes.data(), regrouped.get(), row_bytes, qkv_source_);
    e.weight = std::move(regrouped);
    e.weight_bytes = bytes.size();
    e.mapped = {};
    if (!e.bias.empty()) e.bias = permuted(e.bias, 1, qkv_source_);
  }
  return layer;
}

Result<ltx25::QuantizedLinear> VaeBlockSource::linear_quantized(LinearSlot slot) {
  const char* stem = stem_of(slot);
  if (stem == nullptr) return no_such_slot(slot);
  Result<ltx25::QuantizedLinear> layer = ltx25::read_linear_quantized(file_, prefix_ + stem);
  if (!layer) return layer;
  if (slot == LinearSlot::Qkv) {
    ltx25::QuantizedLinear& q = layer.value();
    if (Status s = check_qkv_rows(q.out_features, qkv_source_.size(), prefix_ + stem); !s.ok()) return s.error();
    qkv_q_.resize(q.q.size());
    permute_rows(reinterpret_cast<const std::byte*>(q.q.data()), reinterpret_cast<std::byte*>(qkv_q_.data()), q.in_features, qkv_source_);
    q.q = std::span<const std::int8_t>(qkv_q_);
    q.scale = permuted(q.scale, 1, qkv_source_);
    if (!q.bias.empty()) q.bias = permuted(q.bias, 1, qkv_source_);
  }
  return layer;
}

Result<std::vector<float>> VaeBlockSource::vector(VectorSlot slot) {
  switch (slot) {
    case VectorSlot::Norm1: return ltx25::read_vector(file_, prefix_ + "norm1.weight");
    case VectorSlot::Norm2: return ltx25::read_vector(file_, prefix_ + "norm2.weight");
    // The decoder's per-head q and k norms have no weight: the block's weighted norm with a weight of one is the same arithmetic.
    case VectorSlot::QNorm:
    case VectorSlot::KNorm: return std::vector<float>(dims_.head_dim, 1.0F);
  }
  return make_error(Errc::Internal, "VaeBlockSource: an unknown vector slot");
}

Result<std::vector<float>> VaeBlockSource::modulation() {
  Result<std::vector<float>> scale1 = ltx25::read_vector(file_, prefix_ + "scale1");
  if (!scale1) return scale1;
  Result<std::vector<float>> scale2 = ltx25::read_vector(file_, prefix_ + "scale2");
  if (!scale2) return scale2;
  if (scale1.value().size() != dims_.hidden || scale2.value().size() != dims_.hidden) {
    return make_error(Errc::Corrupt, strf("%sscale1 and scale2 have %zu and %zu values, the block is %u wide", prefix_.c_str(), scale1.value().size(), scale2.value().size(), dims_.hidden));
  }
  constexpr std::size_t kGateMsa = 2, kGateMlp = 5;
  std::vector<float> table(static_cast<std::size_t>(kAdaChunks) * dims_.hidden, 0.0F);
  std::copy(scale1.value().begin(), scale1.value().end(), table.begin() + static_cast<std::ptrdiff_t>(kGateMsa * dims_.hidden));
  std::copy(scale2.value().begin(), scale2.value().end(), table.begin() + static_cast<std::ptrdiff_t>(kGateMlp * dims_.hidden));
  return table;
}

// ----------------------------------------------------------------------------------------------------------------------- the edges

Result<VaeEdgeWeights> read_edge_weights(const SafetensorsFile& file, const VaeDims& dims) {
  constexpr std::size_t kLatent = 24;
  const auto need = [&](const char* key, std::size_t count) -> Result<std::vector<float>> {
    Result<std::vector<float>> v = ltx25::read_vector(file, key);
    if (!v) return v;
    if (v.value().size() != count) return make_error(Errc::Corrupt, strf("%s has %zu values, the decoder needs %zu", key, v.value().size(), count));
    return v;
  };
  const std::size_t hidden = dims.hidden;
  Result<std::vector<float>> embed_w = need("decoder.x_embedder.weight", hidden * kLatent);
  if (!embed_w) return embed_w.error();
  Result<std::vector<float>> embed_b = need("decoder.x_embedder.bias", hidden);
  if (!embed_b) return embed_b.error();
  Result<std::vector<float>> post_w = need("post_quant_conv.weight", kLatent * kLatent);
  if (!post_w) return post_w.error();
  Result<std::vector<float>> post_b = need("post_quant_conv.bias", kLatent);
  if (!post_b) return post_b.error();
  Result<std::vector<float>> mean = need("latents_mean", kLatent);
  if (!mean) return mean.error();
  Result<std::vector<float>> stdev = need("latents_std", kLatent);
  if (!stdev) return stdev.error();

  VaeEdgeWeights out;
  out.hidden = dims.hidden;
  // h = E (P (z * std + mean) + p) + e, with P the 24 x 24 of the 1 x 1 x 1 convolution: A = E P diag(std), c = E (P mean + p) + e, in double.
  std::vector<double> ep(hidden * kLatent, 0.0);
  for (std::size_t o = 0; o < hidden; ++o) {
    for (std::size_t k = 0; k < kLatent; ++k) {
      const double e = static_cast<double>(embed_w.value()[o * kLatent + k]);
      for (std::size_t c = 0; c < kLatent; ++c) ep[o * kLatent + c] += e * static_cast<double>(post_w.value()[k * kLatent + c]);
    }
  }
  std::vector<double> shifted(kLatent);  // P mean + p
  for (std::size_t k = 0; k < kLatent; ++k) {
    double v = static_cast<double>(post_b.value()[k]);
    for (std::size_t c = 0; c < kLatent; ++c) v += static_cast<double>(post_w.value()[k * kLatent + c]) * static_cast<double>(mean.value()[c]);
    shifted[k] = v;
  }
  out.embed_weight.resize(hidden * kLatent);
  out.embed_bias.resize(hidden);
  for (std::size_t o = 0; o < hidden; ++o) {
    double bias = static_cast<double>(embed_b.value()[o]);
    for (std::size_t k = 0; k < kLatent; ++k) bias += static_cast<double>(embed_w.value()[o * kLatent + k]) * shifted[k];
    out.embed_bias[o] = static_cast<float>(bias);
    for (std::size_t c = 0; c < kLatent; ++c) out.embed_weight[o * kLatent + c] = static_cast<float>(ep[o * kLatent + c] * static_cast<double>(stdev.value()[c]));
  }
  out.latents_mean = std::move(mean).value();
  out.latents_std = std::move(stdev).value();

  Result<std::vector<float>> registers = need("decoder.register_tokens", static_cast<std::size_t>(kRegisterTokens) * hidden);
  if (!registers) return registers.error();
  out.registers = std::move(registers).value();
  Result<std::vector<float>> norm_w = need("decoder.norm_out.weight", hidden);
  if (!norm_w) return norm_w.error();
  Result<std::vector<float>> norm_b = need("decoder.norm_out.bias", hidden);
  if (!norm_b) return norm_b.error();
  out.norm_weight = std::move(norm_w).value();
  out.norm_bias = std::move(norm_b).value();
  Result<std::vector<float>> proj_w = need("decoder.proj_out.weight", static_cast<std::size_t>(dims.patch_values()) * hidden);
  if (!proj_w) return proj_w.error();
  Result<std::vector<float>> proj_b = need("decoder.proj_out.bias", dims.patch_values());
  if (!proj_b) return proj_b.error();
  out.proj_weight = std::move(proj_w).value();
  out.proj_bias = std::move(proj_b).value();
  return out;
}

}  // namespace zethus::h3::vae
