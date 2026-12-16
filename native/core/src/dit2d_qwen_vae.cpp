// Stage B3-D: the Qwen-Image-2.1 image VAE decoder (docs/NATIVE_DIT2D_PLAN.md).
//
// The checkpoint is the Wan 2.1 causal 3D VAE under diffusers names and in BF16. This file maps
// those tensors onto the native Wan decoder weights (including its 16-channel latent/bottleneck
// convolution) and drives the existing Wan22VaeDecoder. The 64-channel DiT output is the 16
// latent channels in a 2x2 pixel patch, so the unpatchify here is the inverse of the worker's
// `_patchify`/`reshape(batch, 64, 1, h/16, w/16)` before post_quant_conv.
#include "zethus/core/dit2d_qwen_vae.hpp"

#include "zethus/core/wan22_vae_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/core/backend_host.hpp"

namespace zethus::core::dit2d {
namespace {

using models::wan22::VaeAttentionWeights;
using models::wan22::VaeConvWeights;
using models::wan22::VaeDecoderWeights;
using models::wan22::VaeNormWeights;
using models::wan22::VaeResampleWeights;
using models::wan22::VaeResidualWeights;
using models::wan22::VaeTensor;

Result<std::vector<float>> read_vec(const SafetensorsFile& file, const std::string& name, std::uint64_t count) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || t->element_count != count || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("dit2d(QwenVae): %s is not a %llu-value F32/BF16 tensor", name.c_str(),
                                           static_cast<unsigned long long>(count)));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(static_cast<std::size_t>(count));
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), bytes.value().data(), out.size() * 4);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
  }
  for (const float v : out) {
    if (!std::isfinite(v)) return make_error(Errc::Corrupt, strf("dit2d(QwenVae): %s has a non-finite value", name.c_str()));
  }
  return out;
}

// `stem.weight` is [out, in, kt, kh, kw] (a 3D causal conv) or [out, in, kh, kw] (a 2D resample).
Result<VaeConvWeights> read_conv(const SafetensorsFile& file, const std::string& stem, std::uint64_t in, std::uint64_t out,
                                 std::array<std::uint64_t, 3> kernel) {
  const TensorInfo* t = file.index().find(stem + ".weight");
  // The checkpoint stores causal convolutions (including the 1x1 shortcut and the bottleneck)
  // as 5-D [out, in, kt, kh, kw]; only the spatial resamplers are 4-D [out, in, kh, kw].
  const bool three_d = t != nullptr && t->rank == 5;
  const std::uint64_t rank_dims = three_d ? 5 : 4;
  if (t == nullptr || (t->rank != 4 && t->rank != 5) || t->dims[0] != out || t->dims[1] != in ||
      (three_d && kernel[0] > 1 && t->dims[2] != kernel[0]) || t->dims[rank_dims - 2] != kernel[1] ||
      t->dims[rank_dims - 1] != kernel[2]) {
    return make_error(Errc::NotFound, strf("dit2d(QwenVae): %s.weight has the wrong shape", stem.c_str()));
  }
  Result<std::vector<float>> w = read_vec(file, stem + ".weight", t->element_count);
  if (!w) return std::move(w).take_error();
  Result<std::vector<float>> b = read_vec(file, stem + ".bias", out);
  if (!b) return std::move(b).take_error();
  VaeConvWeights c;
  c.in_channels = static_cast<std::size_t>(in);
  c.out_channels = static_cast<std::size_t>(out);
  c.kernel = {static_cast<std::size_t>(three_d ? kernel[0] : 1), static_cast<std::size_t>(kernel[1]),
              static_cast<std::size_t>(kernel[2])};
  c.weight = std::move(w).value();
  c.bias = std::move(b).value();
  return c;
}

Result<VaeNormWeights> read_norm(const SafetensorsFile& file, const std::string& stem, std::uint64_t channels) {
  Result<std::vector<float>> g = read_vec(file, stem, channels);
  if (!g) return std::move(g).take_error();
  VaeNormWeights n;
  n.gamma = std::move(g).value();
  return n;
}

// A resnet's in/out widths come from its checkpoint conv rows; a 1x1 shortcut is present only
// when the two differ. `width` is the block's expected output width.
Result<VaeResidualWeights> read_resnet(const SafetensorsFile& file, const std::string& stem, std::uint64_t width) {
  const TensorInfo* c1 = file.index().find(stem + ".conv1.weight");
  if (c1 == nullptr || c1->rank != 5) return make_error(Errc::NotFound, strf("dit2d(QwenVae): %s is missing", stem.c_str()));
  const std::uint64_t in = c1->dims[1];
  VaeResidualWeights r;
  Result<VaeNormWeights> n1 = read_norm(file, stem + ".norm1.gamma", in);
  if (!n1) return std::move(n1).take_error();
  r.norm1 = std::move(n1).value();
  Result<VaeConvWeights> w1 = read_conv(file, stem + ".conv1", in, width, {3, 3, 3});
  if (!w1) return std::move(w1).take_error();
  r.conv1 = std::move(w1).value();
  Result<VaeNormWeights> n2 = read_norm(file, stem + ".norm2.gamma", width);
  if (!n2) return std::move(n2).take_error();
  r.norm2 = std::move(n2).value();
  Result<VaeConvWeights> w2 = read_conv(file, stem + ".conv2", width, width, {3, 3, 3});
  if (!w2) return std::move(w2).take_error();
  r.conv2 = std::move(w2).value();
  if (in != width) {
    Result<VaeConvWeights> sc = read_conv(file, stem + ".conv_shortcut", in, width, {1, 1, 1});
    if (!sc) return std::move(sc).take_error();
    r.shortcut = std::move(sc).value();
  } else if (file.index().find(stem + ".conv_shortcut.weight") != nullptr) {
    return make_error(Errc::Corrupt, strf("dit2d(QwenVae): %s has an unexpected shortcut", stem.c_str()));
  }
  return r;
}

Result<VaeResampleWeights> read_resample(const SafetensorsFile& file, const std::string& stem, std::uint64_t in, std::uint64_t out,
                                         bool temporal) {
  VaeResampleWeights r;
  r.mode = temporal ? models::wan22::VaeResampleMode::Up3d : models::wan22::VaeResampleMode::Up2d;
  Result<VaeConvWeights> spatial = read_conv(file, stem + ".resample.1", in, out, {1, 3, 3});
  if (!spatial) return std::move(spatial).take_error();
  r.spatial = std::move(spatial).value();
  if (temporal) {
    Result<VaeConvWeights> time = read_conv(file, stem + ".time_conv", in, 2 * in, {3, 1, 1});
    if (!time) return std::move(time).take_error();
    r.temporal = std::move(time).value();
  }
  return r;
}

// Qwen's latents_mean/latents_std (ckpts/qwen_2_1/qwen_vae_config.json). The Wan decoder takes
// inverse_std and applies x * inverse_std + mean before post_quant_conv.
wan22::VaeScale qwen_scale() {
  static const float kMean[16] = {-0.7571F, -0.7089F, -0.9113F, 0.1075F, -0.1745F, 0.9653F, -0.1517F, 1.5508F,
                                  0.4134F, -0.0715F, 0.5517F, -0.3632F, -0.1922F, -0.9497F, 0.2503F, -0.2921F};
  static const float kStd[16] = {2.8184F, 1.4541F, 2.3275F, 2.6558F, 1.2196F, 1.7708F, 2.6052F, 2.0743F,
                                 3.2687F, 2.1526F, 2.8652F, 1.5579F, 1.6382F, 1.1253F, 2.8251F, 1.916F};
  wan22::VaeScale s;
  s.mean.assign(kMean, kMean + 16);
  s.inverse_std.resize(16);
  for (std::uint32_t i = 0; i < 16; ++i) s.inverse_std[i] = 1.0F / kStd[i];
  return s;
}

}  // namespace

Result<VaeDecoderWeights> load_qwen_vae_decoder(const SafetensorsFile& file) {
  VaeDecoderWeights w;
  Result<VaeConvWeights> latent = read_conv(file, "post_quant_conv", 16, 16, {1, 1, 1});
  if (!latent) return std::move(latent).take_error();
  w.latent = std::move(latent).value();
  Result<VaeConvWeights> input = read_conv(file, "decoder.conv_in", 16, 384, {3, 3, 3});
  if (!input) return std::move(input).take_error();
  w.input = std::move(input).value();

  Result<VaeResidualWeights> m0 = read_resnet(file, "decoder.mid_block.resnets.0", 384);
  if (!m0) return std::move(m0).take_error();
  w.middle.first = std::move(m0).value();
  VaeAttentionWeights a;
  Result<VaeNormWeights> an = read_norm(file, "decoder.mid_block.attentions.0.norm.gamma", 384);
  if (!an) return std::move(an).take_error();
  a.norm = std::move(an).value();
  Result<VaeConvWeights> qkv = read_conv(file, "decoder.mid_block.attentions.0.to_qkv", 384, 3 * 384, {1, 1, 1});
  if (!qkv) return std::move(qkv).take_error();
  a.qkv = std::move(qkv).value();
  Result<VaeConvWeights> proj = read_conv(file, "decoder.mid_block.attentions.0.proj", 384, 384, {1, 1, 1});
  if (!proj) return std::move(proj).take_error();
  a.projection = std::move(proj).value();
  w.middle.attention = std::move(a);
  Result<VaeResidualWeights> m1 = read_resnet(file, "decoder.mid_block.resnets.1", 384);
  if (!m1) return std::move(m1).take_error();
  w.middle.second = std::move(m1).value();

  // widths of the four up stages, and the input width to each stage's first resnet
  const std::uint64_t widths[4] = {384, 384, 192, 96};
  std::uint64_t in = 384;
  for (std::uint32_t stage = 0; stage < 4; ++stage) {
    auto& target = w.stages[stage];
    target.residuals.resize(3);
    for (std::uint32_t res = 0; res < 3; ++res) {
      Result<VaeResidualWeights> r = read_resnet(file, strf("decoder.up_blocks.%u.resnets.%u", stage, res), widths[stage]);
      if (!r) return std::move(r).take_error();
      target.residuals[res] = std::move(r).value();
      in = widths[stage];
    }
    if (stage != 3) {
      const bool temporal = stage < 2;
      const std::uint64_t out = temporal ? (stage == 0 ? 192u : 192u) : 96u;
      Result<VaeResampleWeights> r =
          read_resample(file, strf("decoder.up_blocks.%u.upsamplers.0", stage), in, out, temporal);
      if (!r) return std::move(r).take_error();
      target.resample = std::move(r).value();
      in = out;
    }
  }
  Result<VaeNormWeights> hn = read_norm(file, "decoder.norm_out.gamma", 96);
  if (!hn) return std::move(hn).take_error();
  w.head_norm = std::move(hn).value();
  Result<VaeConvWeights> head = read_conv(file, "decoder.conv_out", 96, 3, {3, 3, 3});
  if (!head) return std::move(head).take_error();
  w.head = std::move(head).value();
  return w;
}

// The encoder half of the same checkpoint, in the flat Wan layout the checkpoint ships:
// down_blocks.0/1 are bare resnets, down_blocks.2 a resample, and so on - four stages of
// (2 resnets + resample) with the last stage resample-free, widths 96/192/384/384.
Result<models::wan22::VaeEncoderWeights> load_qwen_vae_encoder(const SafetensorsFile& file) {
  models::wan22::VaeEncoderWeights w;
  Result<VaeConvWeights> input = read_conv(file, "encoder.conv_in", 3, 96, {3, 3, 3});
  if (!input) return std::move(input).take_error();
  w.input = std::move(input).value();

  const std::uint64_t widths[4] = {96, 192, 384, 384};
  const int resnet_blocks[4][2] = {{0, 1}, {3, 4}, {6, 7}, {9, 10}};
  const int resample_blocks[3] = {2, 5, 8};
  std::uint64_t in = 96;
  for (std::uint32_t stage = 0; stage < 4; ++stage) {
    auto& target = w.stages[stage];
    target.residuals.resize(2);
    for (std::uint32_t res = 0; res < 2; ++res) {
      Result<VaeResidualWeights> r =
          read_resnet(file, strf("encoder.down_blocks.%d", resnet_blocks[stage][res]), widths[stage]);
      if (!r) return std::move(r).take_error();
      target.residuals[res] = std::move(r).value();
      in = widths[stage];
    }
    if (stage < 3) {
      const bool temporal = stage > 0;
      VaeResampleWeights rr;
      rr.mode = temporal ? models::wan22::VaeResampleMode::Down3d : models::wan22::VaeResampleMode::Down2d;
      Result<VaeConvWeights> spatial =
          read_conv(file, strf("encoder.down_blocks.%d.resample.1", resample_blocks[stage]), in, in, {1, 3, 3});
      if (!spatial) return std::move(spatial).take_error();
      rr.spatial = std::move(spatial).value();
      if (temporal) {
        Result<VaeConvWeights> time =
            read_conv(file, strf("encoder.down_blocks.%d.time_conv", resample_blocks[stage]), in, in, {3, 1, 1});
        if (!time) return std::move(time).take_error();
        rr.temporal = std::move(time).value();
      }
      target.resample = std::move(rr);
    }
  }

  Result<VaeResidualWeights> m0 = read_resnet(file, "encoder.mid_block.resnets.0", 384);
  if (!m0) return std::move(m0).take_error();
  w.middle.first = std::move(m0).value();
  VaeAttentionWeights a;
  Result<VaeNormWeights> an = read_norm(file, "encoder.mid_block.attentions.0.norm.gamma", 384);
  if (!an) return std::move(an).take_error();
  a.norm = std::move(an).value();
  Result<VaeConvWeights> qkv = read_conv(file, "encoder.mid_block.attentions.0.to_qkv", 384, 3 * 384, {1, 1, 1});
  if (!qkv) return std::move(qkv).take_error();
  a.qkv = std::move(qkv).value();
  Result<VaeConvWeights> proj = read_conv(file, "encoder.mid_block.attentions.0.proj", 384, 384, {1, 1, 1});
  if (!proj) return std::move(proj).take_error();
  a.projection = std::move(proj).value();
  w.middle.attention = std::move(a);
  Result<VaeResidualWeights> m1 = read_resnet(file, "encoder.mid_block.resnets.1", 384);
  if (!m1) return std::move(m1).take_error();
  w.middle.second = std::move(m1).value();

  Result<VaeNormWeights> hn = read_norm(file, "encoder.norm_out.gamma", 384);
  if (!hn) return std::move(hn).take_error();
  w.head_norm = std::move(hn).value();
  Result<VaeConvWeights> head = read_conv(file, "encoder.conv_out", 384, 32, {3, 3, 3});
  if (!head) return std::move(head).take_error();
  w.head = std::move(head).value();
  // quant_conv [32, 32, 1, 1, 1]: first 16 channels are the posterior mean the DiT reads.
  Result<VaeConvWeights> posterior = read_conv(file, "quant_conv", 32, 32, {1, 1, 1});
  if (!posterior) return std::move(posterior).take_error();
  w.posterior = std::move(posterior).value();
  return w;
}

// ----------------------------------------------------------------------------- Qwen-Image-2.1 (64-ch) VAE decoder

// Exact latents_mean / latents_std from AutoencoderKLQwenImage21 (vae_config.json).
constexpr std::array<float, 64> kQwen21Mean{
    0.5126F, 0.7721F, -0.0631F, 1.3506F, -0.7855F, -2.1025F, -0.3458F, 1.3722F,
    1.8873F, -1.7177F, -0.6510F, 0.2732F, 0.7562F, -0.6163F, -1.0277F, 3.8363F,
    2.0210F, 0.0472F, 0.9320F, 2.0087F, 2.4954F, -0.1391F, -1.4249F, 1.8464F,
    -0.5236F, 1.2826F, 3.7046F, -1.3035F, 2.7286F, -1.4518F, -1.9036F, -1.9955F,
    -0.0342F, -1.0265F, -0.7636F, 3.0555F, 0.0746F, -3.0751F, -0.1076F, 1.7376F,
    -1.0914F, -1.9435F, -0.2784F, -1.3680F, 0.4809F, -0.4433F, 0.3764F, 0.5729F,
    -2.0595F, 1.0960F, -1.3260F, -2.0211F, -5.0179F, 0.5275F, 4.0162F, 1.8505F,
    0.3026F, 1.9373F, 1.4937F, 0.2632F, 0.5547F, -1.7121F, -0.1562F, 0.0304F,
};

constexpr std::array<float, 64> kQwen21Std{
    3.2001F, 3.2936F, 3.4321F, 3.0091F, 3.1061F, 4.0379F, 4.0705F, 3.7910F,
    3.0785F, 3.6500F, 3.9308F, 3.0904F, 2.8778F, 3.7675F, 3.7320F, 5.0756F,
    3.2864F, 4.0397F, 3.1317F, 4.0443F, 2.9249F, 3.9454F, 3.0988F, 4.2489F,
    3.4896F, 3.8513F, 3.9323F, 3.4719F, 3.7498F, 4.2830F, 3.5694F, 4.2467F,
    3.9037F, 3.2947F, 5.0770F, 3.5075F, 3.2700F, 3.4767F, 2.8063F, 5.1125F,
    3.5327F, 4.7833F, 3.1286F, 4.1819F, 3.8527F, 3.8312F, 3.5605F, 4.3875F,
    3.9624F, 4.0168F, 3.5643F, 4.0550F, 5.5614F, 4.2963F, 4.4080F, 3.4959F,
    3.8747F, 3.7608F, 3.5735F, 3.1490F, 3.7662F, 3.6746F, 3.4563F, 3.8161F,
};

struct ConvDev {
  std::uint32_t in_channels{0}, out_channels{0}, kh{0}, kw{0};
  host::Buffer weight;  // [out, kh * kw, in]
  host::Buffer bias;    // [out]
};

struct ResnetDev {
  std::uint32_t in_channels{0}, out_channels{0};
  host::Buffer norm1, norm2;
  ConvDev conv1, conv2;
  std::optional<ConvDev> shortcut;
};

struct AttentionDev {
  std::uint32_t channels{0};
  host::Buffer norm;
  ConvDev qkv, proj;
};

struct StageDev {
  std::uint32_t in_channels{0}, out_channels{0};
  bool up{false};
  std::uint32_t factor_t{1};
  std::vector<ResnetDev> resnets;
  std::optional<ConvDev> upsampler;
  std::optional<host::Buffer> unit_filter, dup_filter;
};

Result<host::Buffer> upload_f32(host::Context& ctx, std::span<const float> src) {
  Result<host::Buffer> buf = ctx.allocate(std::max<std::uint64_t>(src.size() * 4, 16));
  if (!buf) return std::move(buf).take_error();
  if (Status s = ctx.upload(buf.value(), 0, std::as_bytes(src)); !s.ok()) return std::move(s).take_error();
  return std::move(buf).value();
}

Result<ConvDev> load_conv2d(host::Context& ctx, const SafetensorsFile& file, const std::string& stem,
                            std::uint32_t in, std::uint32_t out, std::uint32_t kh, std::uint32_t kw) {
  const TensorInfo* t = file.index().find(stem + ".weight");
  if (t == nullptr || t->rank != 4 || t->dims[0] != out || t->dims[1] != in || t->dims[2] != kh || t->dims[3] != kw) {
    return make_error(Errc::NotFound, strf("dit2d(Qwen21Vae): %s.weight has the wrong shape", stem.c_str()));
  }
  Result<std::vector<float>> w = read_vec(file, stem + ".weight", t->element_count);
  if (!w) return std::move(w).take_error();
  Result<std::vector<float>> b = read_vec(file, stem + ".bias", out);
  if (!b) return std::move(b).take_error();

  // Permute [out, in, kh, kw] -> [out, kh * kw, in] for ZETHUS_OP_CONV.
  const std::size_t taps = static_cast<std::size_t>(kh) * kw;
  std::vector<float> ohwi(static_cast<std::size_t>(out) * taps * in);
  for (std::size_t oc = 0; oc < out; ++oc) {
    for (std::size_t tap = 0; tap < taps; ++tap) {
      for (std::size_t ic = 0; ic < in; ++ic) {
        ohwi[(oc * taps + tap) * in + ic] = w.value()[(oc * in + ic) * taps + tap];
      }
    }
  }
  Result<host::Buffer> dw = upload_f32(ctx, ohwi);
  if (!dw) return std::move(dw).take_error();
  Result<host::Buffer> db = upload_f32(ctx, b.value());
  if (!db) return std::move(db).take_error();
  return ConvDev{in, out, kh, kw, std::move(dw).value(), std::move(db).value()};
}

Result<host::Buffer> load_norm21(host::Context& ctx, const SafetensorsFile& file, const std::string& name, std::uint32_t channels) {
  Result<std::vector<float>> v = read_vec(file, name, channels);
  if (!v) return std::move(v).take_error();
  return upload_f32(ctx, v.value());
}

Result<ResnetDev> load_resnet21(host::Context& ctx, const SafetensorsFile& file, const std::string& stem,
                                std::uint32_t in, std::uint32_t out) {
  Result<host::Buffer> n1 = load_norm21(ctx, file, stem + ".norm1.gamma", in);
  if (!n1) return std::move(n1).take_error();
  Result<ConvDev> c1 = load_conv2d(ctx, file, stem + ".conv1", in, out, 3, 3);
  if (!c1) return std::move(c1).take_error();
  Result<host::Buffer> n2 = load_norm21(ctx, file, stem + ".norm2.gamma", out);
  if (!n2) return std::move(n2).take_error();
  Result<ConvDev> c2 = load_conv2d(ctx, file, stem + ".conv2", out, out, 3, 3);
  if (!c2) return std::move(c2).take_error();
  std::optional<ConvDev> sc;
  if (in != out) {
    Result<ConvDev> sconv = load_conv2d(ctx, file, stem + ".conv_shortcut", in, out, 1, 1);
    if (!sconv) return std::move(sconv).take_error();
    sc.emplace(std::move(sconv).value());
  }
  return ResnetDev{in, out, std::move(n1).value(), std::move(n2).value(), std::move(c1).value(), std::move(c2).value(), std::move(sc)};
}

// Grouped 2x2 ConvTranspose filter realizing DupUp3D(in -> out, factor_t, factor_s=2) on first_chunk=true.
// For output pixel (fy, fx) and channel co in group co (cin_group = in / out), selects input channel
// c_in = (((co * factor_t + (factor_t - 1)) * 2 + fy) * 2 + fx) / repeats.
Result<host::Buffer> make_dup_up_filter(host::Context& ctx, std::uint32_t in, std::uint32_t out, std::uint32_t factor_t) {
  const std::uint32_t factor = factor_t * 4;
  const std::uint32_t repeats = (out * factor) / in;
  const std::uint32_t cin_group = in / out;
  std::vector<float> weights(static_cast<std::size_t>(out) * cin_group * 4, 0.0F);
  for (std::uint32_t co = 0; co < out; ++co) {
    for (std::uint32_t fy = 0; fy < 2; ++fy) {
      for (std::uint32_t fx = 0; fx < 2; ++fx) {
        const std::uint32_t flat = ((co * factor_t + (factor_t - 1)) * 2 + fy) * 2 + fx;
        const std::uint32_t c_in = flat / repeats;
        const std::uint32_t local_ci = c_in - co * cin_group;
        const std::uint32_t tap = fy * 2 + fx;
        weights[(static_cast<std::size_t>(co) * cin_group + local_ci) * 4 + tap] = 1.0F;
      }
    }
  }
  return upload_f32(ctx, weights);
}

class Qwen21VaeDecoder {
 public:
  static Result<Qwen21VaeDecoder> create(host::Context& ctx, const SafetensorsFile& file,
                                         std::uint32_t grid_h, std::uint32_t grid_w) {
    Qwen21VaeDecoder d(ctx, grid_h, grid_w);
    Result<ConvDev> pqc = load_conv2d(ctx, file, "post_quant_conv", 64, 64, 1, 1);
    if (!pqc) return std::move(pqc).take_error();
    d.post_quant_conv = std::move(pqc).value();
    Result<ConvDev> cin = load_conv2d(ctx, file, "decoder.conv_in", 64, 1152, 3, 3);
    if (!cin) return std::move(cin).take_error();
    d.conv_in = std::move(cin).value();

    Result<ResnetDev> mr0 = load_resnet21(ctx, file, "decoder.mid_block.resnets.0", 1152, 1152);
    if (!mr0) return std::move(mr0).take_error();
    Result<ResnetDev> mr1 = load_resnet21(ctx, file, "decoder.mid_block.resnets.1", 1152, 1152);
    if (!mr1) return std::move(mr1).take_error();
    Result<host::Buffer> anorm = load_norm21(ctx, file, "decoder.mid_block.attentions.0.norm.gamma", 1152);
    if (!anorm) return std::move(anorm).take_error();
    Result<ConvDev> aqkv = load_conv2d(ctx, file, "decoder.mid_block.attentions.0.to_qkv", 1152, 3456, 1, 1);
    if (!aqkv) return std::move(aqkv).take_error();
    Result<ConvDev> aproj = load_conv2d(ctx, file, "decoder.mid_block.attentions.0.proj", 1152, 1152, 1, 1);
    if (!aproj) return std::move(aproj).take_error();
    d.mid_res0 = std::move(mr0).value();
    d.mid_attn = AttentionDev{1152, std::move(anorm).value(), std::move(aqkv).value(), std::move(aproj).value()};
    d.mid_res1 = std::move(mr1).value();

    struct StageSpec {
      std::uint32_t in_c, out_c;
      bool up;
      std::uint32_t factor_t;
    };
    constexpr std::array<StageSpec, 5> kStages{{
        {1152, 1152, true, 2},
        {1152, 1152, true, 2},
        {1152, 576, true, 2},
        {576, 288, true, 1},
        {288, 144, false, 1},
    }};
    d.stages.reserve(kStages.size());
    for (std::uint32_t si = 0; si < kStages.size(); ++si) {
      const auto& sp = kStages[si];
      StageDev st;
      st.in_channels = sp.in_c;
      st.out_channels = sp.out_c;
      st.up = sp.up;
      st.factor_t = sp.factor_t;
      std::uint32_t cur = sp.in_c;
      for (std::uint32_t ri = 0; ri < 3; ++ri) {
        Result<ResnetDev> res = load_resnet21(ctx, file, strf("decoder.up_blocks.%u.resnets.%u", si, ri), cur, sp.out_c);
        if (!res) return std::move(res).take_error();
        st.resnets.push_back(std::move(res).value());
        cur = sp.out_c;
      }
      if (sp.up) {
        Result<ConvDev> up = load_conv2d(ctx, file, strf("decoder.up_blocks.%u.upsampler.resample.1", si), sp.out_c, sp.out_c, 3, 3);
        if (!up) return std::move(up).take_error();
        st.upsampler.emplace(std::move(up).value());
        std::vector<float> unit(static_cast<std::size_t>(sp.out_c) * 4, 1.0F);
        Result<host::Buffer> uf = upload_f32(ctx, unit);
        if (!uf) return std::move(uf).take_error();
        st.unit_filter.emplace(std::move(uf).value());
        Result<host::Buffer> df = make_dup_up_filter(ctx, sp.in_c, sp.out_c, sp.factor_t);
        if (!df) return std::move(df).take_error();
        st.dup_filter.emplace(std::move(df).value());
      }
      d.stages.push_back(std::move(st));
    }

    Result<host::Buffer> no = load_norm21(ctx, file, "decoder.norm_out.gamma", 144);
    if (!no) return std::move(no).take_error();
    d.norm_out = std::move(no).value();
    Result<ConvDev> co = load_conv2d(ctx, file, "decoder.conv_out", 144, 4, 3, 3);
    if (!co) return std::move(co).take_error();
    d.conv_out = std::move(co).value();
    return d;
  }

  Result<VaeTensor> decode(const std::vector<float>& latent_tokens) const {
    const std::uint64_t T = static_cast<std::uint64_t>(grid_h_) * grid_w_;
    if (latent_tokens.size() != T * 64) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21Vae): the latent is not [grid_h * grid_w, 64]");
    }
    std::vector<float> scaled(latent_tokens.size());
    for (std::uint64_t p = 0; p < T; ++p) {
      for (std::size_t c = 0; c < 64; ++c) {
        scaled[p * 64 + c] = latent_tokens[p * 64 + c] * kQwen21Std[c] + kQwen21Mean[c];
      }
    }

    std::uint32_t h = grid_h_, w = grid_w_;
    std::optional<host::Buffer> b0, b1, b2, b3, b4, b5;
    auto use = [&](std::optional<host::Buffer>& slot, std::uint64_t elems) -> Result<host::Buffer*> {
      const std::uint64_t bytes = std::max<std::uint64_t>(elems * 4, 16);
      if (!slot || slot->size_bytes() < bytes) {
        if (slot) {
          if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
        }
        Result<host::Buffer> made = ctx_.allocate(bytes);
        if (!made) return std::move(made).take_error();
        slot.emplace(std::move(made).value());
      }
      return &slot.value();
    };

    Result<host::Buffer*> x_r = use(b0, static_cast<std::uint64_t>(h) * w * 64);
    if (!x_r) return std::move(x_r).take_error();
    if (Status s = ctx_.upload(*x_r.value(), 0, std::as_bytes(std::span<const float>(scaled))); !s.ok()) {
      return std::move(s).take_error();
    }

    auto run_op = [&](const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) -> Status {
      return ctx_.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
    };

    auto run_conv = [&](const ConvDev& cv, const host::Buffer& in, std::uint32_t ch, std::uint32_t cw,
                        const host::Buffer& out) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_CONV;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.flags = ZETHUS_CONV_BIAS;
      d.channels_in = cv.in_channels;
      d.channels_out = cv.out_channels;
      d.groups = 1;
      d.extent[0] = 1;
      d.extent[1] = ch;
      d.extent[2] = cw;
      d.kernel[0] = 1;
      d.kernel[1] = cv.kh;
      d.kernel[2] = cv.kw;
      d.stride[0] = d.stride[1] = d.stride[2] = 1;
      d.dilation[0] = d.dilation[1] = d.dilation[2] = 1;
      d.pad_before[1] = d.pad_after[1] = cv.kh / 2;
      d.pad_before[2] = d.pad_after[2] = cv.kw / 2;
      const std::uint32_t wanted = ctx_.op_gate() ? std::max<std::uint32_t>(1u, ctx_.op_gate()->slices_wanted(d)) : 1u;
      if (wanted < 2 || ch < 2) {
        return run_op(d, {{&in, 0}, {&out, 0}, {&cv.weight, 0}, {&cv.bias, 0}});
      }
      const std::uint32_t pieces = std::min<std::uint32_t>(wanted, ch);
      const std::uint64_t in_row_bytes = static_cast<std::uint64_t>(cw) * cv.in_channels * 4;
      const std::uint64_t out_row_bytes = static_cast<std::uint64_t>(cw) * cv.out_channels * 4;
      for (std::uint32_t i = 0; i < pieces; ++i) {
        const std::int64_t begin = static_cast<std::int64_t>(ch) * i / pieces;
        const std::int64_t end = static_cast<std::int64_t>(ch) * (i + 1) / pieces;
        const std::int64_t first = begin - d.pad_before[1];
        const std::int64_t past = end - d.pad_before[1] + d.kernel[1] - 1;
        const std::int64_t low = std::max<std::int64_t>(0, first);
        const std::int64_t high = std::min<std::int64_t>(ch, past);
        zethus_op_desc piece = d;
        piece.extent[1] = high - low;
        piece.pad_before[1] = low - first;
        piece.pad_after[1] = past - high;
        if (Status s = run_op(piece, {{&in, static_cast<std::uint64_t>(low) * in_row_bytes},
                                      {&out, static_cast<std::uint64_t>(begin) * out_row_bytes},
                                      {&cv.weight, 0},
                                      {&cv.bias, 0}});
            !s.ok()) {
          return s;
        }
      }
      return {};
    };

    auto run_norm = [&](const host::Buffer& gamma, const host::Buffer& in, std::uint32_t rows, std::uint32_t cols,
                        bool silu, const host::Buffer& out) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_ROW_NORM;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.rows = rows;
      d.cols = cols;
      d.eps = 1e-12;
      d.flags = ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_WEIGHT | (silu ? ZETHUS_ROWNORM_SILU : 0u);
      return run_op(d, {{&in, 0}, {&out, 0}, {&gamma, 0}});
    };

    auto run_add = [&](const host::Buffer& a, const host::Buffer& b, std::uint32_t rows, std::uint32_t cols,
                       const host::Buffer& out) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_ADD;
      d.dtype = ZETHUS_DTYPE_F32;
      d.rows = rows;
      d.cols = cols;
      return run_op(d, {{&a, 0}, {&b, 0}, {&out, 0}});
    };

    auto run_resnet = [&](const ResnetDev& r, host::Buffer& x_in, std::uint32_t ch, std::uint32_t cw,
                          std::optional<host::Buffer>& x_out_slot) -> Result<host::Buffer*> {
      const std::uint64_t area = static_cast<std::uint64_t>(ch) * cw;
      Result<host::Buffer*> t1 = use(b3, area * std::max(r.in_channels, r.out_channels));
      if (!t1) return std::move(t1).take_error();
      Result<host::Buffer*> t2 = use(b4, area * r.out_channels);
      if (!t2) return std::move(t2).take_error();
      const host::Buffer* skip = &x_in;
      if (r.shortcut) {
        Result<host::Buffer*> sc = use(b5, area * r.out_channels);
        if (!sc) return std::move(sc).take_error();
        if (Status s = run_conv(*r.shortcut, x_in, ch, cw, *sc.value()); !s.ok()) return std::move(s).take_error();
        skip = sc.value();
      }
      if (Status s = run_norm(r.norm1, x_in, static_cast<std::uint32_t>(area), r.in_channels, true, *t1.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = run_conv(r.conv1, *t1.value(), ch, cw, *t2.value()); !s.ok()) return std::move(s).take_error();
      if (Status s = run_norm(r.norm2, *t2.value(), static_cast<std::uint32_t>(area), r.out_channels, true, *t1.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      Result<host::Buffer*> dst = use(x_out_slot, area * r.out_channels);
      if (!dst) return std::move(dst).take_error();
      if (Status s = run_conv(r.conv2, *t1.value(), ch, cw, *dst.value()); !s.ok()) return std::move(s).take_error();
      if (Status s = run_add(*dst.value(), *skip, static_cast<std::uint32_t>(area), r.out_channels, *dst.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      return dst.value();
    };

    // post_quant_conv -> conv_in
    Result<host::Buffer*> pqc_out = use(b1, T * 64);
    if (!pqc_out) return std::move(pqc_out).take_error();
    if (Status s = run_conv(*post_quant_conv, *x_r.value(), h, w, *pqc_out.value()); !s.ok()) return std::move(s).take_error();
    Result<host::Buffer*> cur = use(b0, T * 1152);
    if (!cur) return std::move(cur).take_error();
    if (Status s = run_conv(*conv_in, *pqc_out.value(), h, w, *cur.value()); !s.ok()) return std::move(s).take_error();

    // mid_block
    Result<host::Buffer*> r0 = run_resnet(*mid_res0, *cur.value(), h, w, b1);
    if (!r0) return std::move(r0).take_error();
    // attention
    {
      const std::uint32_t area = static_cast<std::uint32_t>(T), c = 1152;
      Result<host::Buffer*> norm_b = use(b3, static_cast<std::uint64_t>(area) * c);
      if (!norm_b) return std::move(norm_b).take_error();
      if (Status s = run_norm(mid_attn->norm, *r0.value(), area, c, false, *norm_b.value()); !s.ok()) return std::move(s).take_error();
      Result<host::Buffer*> qkv_b = use(b4, static_cast<std::uint64_t>(area) * 3 * c);
      if (!qkv_b) return std::move(qkv_b).take_error();
      if (Status s = run_conv(mid_attn->qkv, *norm_b.value(), h, w, *qkv_b.value()); !s.ok()) return std::move(s).take_error();
      Result<host::Buffer*> attn_y = use(b5, static_cast<std::uint64_t>(area) * c);
      if (!attn_y) return std::move(attn_y).take_error();
      const std::uint32_t chunk = std::min<std::uint32_t>(32, area);
      Result<host::Buffer*> scores = use(b3, static_cast<std::uint64_t>(chunk) * area);
      if (!scores) return std::move(scores).take_error();
      for (std::uint32_t start = 0; start < area; start += chunk) {
        const std::uint32_t n = std::min(chunk, area - start);
        zethus_gemm_desc qk = host::make_gemm_desc();
        qk.m = n;
        qk.n = area;
        qk.k = c;
        qk.batch = 1;
        qk.trans_b = ZETHUS_TRANS_TRANSPOSE;
        qk.a_type = qk.b_type = qk.c_type = qk.compute_type = ZETHUS_DTYPE_F32;
        qk.lda = qk.ldb = static_cast<std::int64_t>(3 * c);
        qk.ldc = area;
        qk.alpha = 1.0 / std::sqrt(static_cast<double>(c));
        if (Result<host::GemmRunReport> s = ctx_.gemm(qk, {qkv_b.value(), static_cast<std::uint64_t>(start) * 3 * c * 4},
                                                      {qkv_b.value(), static_cast<std::uint64_t>(c) * 4}, {scores.value(), 0});
            !s) {
          return std::move(s).take_error();
        }
        zethus_op_desc sm = host::make_op_desc();
        sm.kind = ZETHUS_OP_SOFTMAX_ROWS;
        sm.dtype = ZETHUS_DTYPE_F32;
        sm.rows = n;
        sm.cols = area;
        if (Status s = run_op(sm, {{scores.value(), 0}, {scores.value(), 0}}); !s.ok()) return std::move(s).take_error();
        zethus_gemm_desc pv = host::make_gemm_desc();
        pv.m = n;
        pv.n = c;
        pv.k = area;
        pv.batch = 1;
        pv.a_type = pv.b_type = pv.c_type = pv.compute_type = ZETHUS_DTYPE_F32;
        pv.lda = area;
        pv.ldb = static_cast<std::int64_t>(3 * c);
        pv.ldc = c;
        pv.alpha = 1.0;
        if (Result<host::GemmRunReport> s = ctx_.gemm(pv, {scores.value(), 0}, {qkv_b.value(), static_cast<std::uint64_t>(2 * c) * 4},
                                                      {attn_y.value(), static_cast<std::uint64_t>(start) * c * 4});
            !s) {
          return std::move(s).take_error();
        }
      }
      Result<host::Buffer*> proj_out = use(b3, static_cast<std::uint64_t>(area) * c);
      if (!proj_out) return std::move(proj_out).take_error();
      if (Status s = run_conv(mid_attn->proj, *attn_y.value(), h, w, *proj_out.value()); !s.ok()) return std::move(s).take_error();
      if (Status s = run_add(*r0.value(), *proj_out.value(), area, c, *r0.value()); !s.ok()) return std::move(s).take_error();
    }
    cur = run_resnet(*mid_res1, *r0.value(), h, w, b0);
    if (!cur) return std::move(cur).take_error();

    // up_blocks 0..4: `cur` enters each stage in `b0`, resnets ping-pong across `b1` and `b2`
    // so `b0` stays intact for `avg_shortcut` (DupUp3D).
    for (const StageDev& st : stages) {
      host::Buffer* orig = cur.value();
      Result<host::Buffer*> r0s = run_resnet(st.resnets[0], *orig, h, w, b1);
      if (!r0s) return std::move(r0s).take_error();
      Result<host::Buffer*> r1s = run_resnet(st.resnets[1], *r0s.value(), h, w, b2);
      if (!r1s) return std::move(r1s).take_error();
      Result<host::Buffer*> r2s = run_resnet(st.resnets[2], *r1s.value(), h, w, b1);
      if (!r2s) return std::move(r2s).take_error();
      host::Buffer* stage_cur = r2s.value();
      orig = cur.value();  // unchanged in b0
      if (st.up) {
        const std::uint32_t oh = h * 2, ow = w * 2;
        const std::uint64_t up_area = static_cast<std::uint64_t>(oh) * ow;
        Result<host::Buffer*> near_b = use(b3, up_area * st.out_channels);
        if (!near_b) return std::move(near_b).take_error();
        zethus_op_desc ct = host::make_op_desc();
        ct.kind = ZETHUS_OP_CONV_TRANSPOSE;
        ct.dtype = ZETHUS_DTYPE_F32;
        ct.aux_dtype = ZETHUS_DTYPE_F32;
        ct.channels_in = ct.channels_out = ct.groups = st.out_channels;
        ct.extent[0] = 1;
        ct.extent[1] = h;
        ct.extent[2] = w;
        for (std::size_t a = 0; a < 3; ++a) {
          ct.kernel[a] = ct.stride[a] = a ? 2 : 1;
          ct.dilation[a] = 1;
        }
        if (Status s = run_op(ct, {{stage_cur, 0}, {near_b.value(), 0}, {&*st.unit_filter, 0}}); !s.ok()) {
          return std::move(s).take_error();
        }
        Result<host::Buffer*> conv_out_b = use(b4, up_area * st.out_channels);
        if (!conv_out_b) return std::move(conv_out_b).take_error();
        if (Status s = run_conv(*st.upsampler, *near_b.value(), oh, ow, *conv_out_b.value()); !s.ok()) {
          return std::move(s).take_error();
        }
        Result<host::Buffer*> skip_b = use(b3, up_area * st.out_channels);
        if (!skip_b) return std::move(skip_b).take_error();
        zethus_op_desc dskip = host::make_op_desc();
        dskip.kind = ZETHUS_OP_CONV_TRANSPOSE;
        dskip.dtype = ZETHUS_DTYPE_F32;
        dskip.aux_dtype = ZETHUS_DTYPE_F32;
        dskip.channels_in = st.in_channels;
        dskip.channels_out = dskip.groups = st.out_channels;
        dskip.extent[0] = 1;
        dskip.extent[1] = h;
        dskip.extent[2] = w;
        for (std::size_t a = 0; a < 3; ++a) {
          dskip.kernel[a] = dskip.stride[a] = a ? 2 : 1;
          dskip.dilation[a] = 1;
        }
        if (Status s = run_op(dskip, {{orig, 0}, {skip_b.value(), 0}, {&*st.dup_filter, 0}}); !s.ok()) {
          return std::move(s).take_error();
        }
        Result<host::Buffer*> next_b0 = use(b0, up_area * st.out_channels);
        if (!next_b0) return std::move(next_b0).take_error();
        if (Status s = run_add(*conv_out_b.value(), *skip_b.value(), static_cast<std::uint32_t>(up_area), st.out_channels, *next_b0.value());
            !s.ok()) {
          return std::move(s).take_error();
        }
        h = oh;
        w = ow;
        cur = next_b0;
      } else {
        cur = r2s;
      }
    }

    const std::uint64_t out_pixels = static_cast<std::uint64_t>(h) * w;
    Result<host::Buffer*> hn = use(b3, out_pixels * 144);
    if (!hn) return std::move(hn).take_error();
    if (Status s = run_norm(*norm_out, *cur.value(), static_cast<std::uint32_t>(out_pixels), 144, true, *hn.value()); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer*> head = use(b4, out_pixels * 4);
    if (!head) return std::move(head).take_error();
    if (Status s = run_conv(*conv_out, *hn.value(), h, w, *head.value()); !s.ok()) return std::move(s).take_error();
    if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();

    std::vector<float> nhwc(static_cast<std::size_t>(out_pixels) * 4);
    if (Status s = ctx_.download(*head.value(), 0,
                                std::span<std::byte>(reinterpret_cast<std::byte*>(nhwc.data()), nhwc.size() * 4));
        !s.ok()) {
      return std::move(s).take_error();
    }
    VaeTensor out;
    out.shape = {3, 1, h, w};
    out.values.resize(static_cast<std::size_t>(out_pixels) * 3);
    for (std::uint64_t p = 0; p < out_pixels; ++p) {
      for (std::size_t c = 0; c < 3; ++c) {
        out.values[c * out_pixels + p] = std::clamp(nhwc[p * 4 + c], -1.0F, 1.0F);
      }
    }
    return out;
  }

 private:
  Qwen21VaeDecoder(host::Context& ctx, std::uint32_t grid_h, std::uint32_t grid_w)
      : ctx_(ctx), grid_h_(grid_h), grid_w_(grid_w) {}

  host::Context& ctx_;
  std::uint32_t grid_h_, grid_w_;
  std::optional<ConvDev> post_quant_conv, conv_in, conv_out;
  std::optional<ResnetDev> mid_res0, mid_res1;
  std::optional<AttentionDev> mid_attn;
  std::vector<StageDev> stages;
  std::optional<host::Buffer> norm_out;
};

// ------------------------------------------------------------------------------------- the decoder

struct QwenVaeDecoder::Impl {
  Impl(host::Context& c, std::uint32_t h, std::uint32_t w) : ctx(c), grid_h(h), grid_w(w) {}

  host::Context& ctx;
  std::uint32_t grid_h, grid_w;
  std::unique_ptr<wan22::Wan22VaeDecoder> decoder;
  std::unique_ptr<Qwen21VaeDecoder> qwen21;
  // A deferred 16-channel decoder's build keeps spans into the weight and scale vectors until
  // initialize_device() uploads them, so the host copy stays alive until then.
  std::shared_ptr<VaeDecoderWeights> decoder_weights_hold;
  wan22::VaeScale decoder_scale_hold;
};

Result<QwenVaeDecoder> QwenVaeDecoder::create(host::Context& context, const SafetensorsFile& file, std::uint32_t grid_h,
                                               std::uint32_t grid_w, bool defer_device) {
  if (grid_h == 0 || grid_w == 0) return make_error(Errc::InvalidArgument, "dit2d(QwenVae): an empty image grid");
  const TensorInfo* pq = file.index().find("post_quant_conv.weight");
  if (pq != nullptr && pq->rank == 4 && pq->dims[0] == 64 && pq->dims[1] == 64) {
    Result<Qwen21VaeDecoder> q21 = Qwen21VaeDecoder::create(context, file, grid_h, grid_w);
    if (!q21) return std::move(q21).take_error();
    std::unique_ptr<Impl> impl(new Impl(context, grid_h, grid_w));
    impl->qwen21 = std::make_unique<Qwen21VaeDecoder>(std::move(q21).value());
    return QwenVaeDecoder(std::move(impl));
  }
  Result<VaeDecoderWeights> weights = load_qwen_vae_decoder(file);
  if (!weights) return std::move(weights).take_error();
  host::trace_mark("qvae_weights_loaded");
  std::unique_ptr<Impl> impl(new Impl(context, grid_h, grid_w));
  const wan22::VaeShape shape{16, 1, static_cast<std::size_t>(grid_h) * 2, static_cast<std::size_t>(grid_w) * 2};
  // The decode runs on its own stage context (the denoise stage is unloaded first), so its fixed
  // plan is capped by the card, not the 16 GiB default: a 1.5K still's decoder planned past it.
  wan22::VaeDeviceOptions dec_options;
  if (Result<host::DeviceInfo> info = context.info(); info && info.value().total_memory_bytes > 0) {
    dec_options.max_device_bytes = info.value().total_memory_bytes;
  }
  std::shared_ptr<VaeDecoderWeights> weights_hold = std::make_shared<VaeDecoderWeights>(std::move(weights.value()));
  impl->decoder_weights_hold = weights_hold;
  impl->decoder_scale_hold = qwen_scale();
  Result<wan22::Wan22VaeDecoder> d =
      wan22::Wan22VaeDecoder::create(context, *weights_hold, wan22::VaeConfig{}, shape, impl->decoder_scale_hold,
                                     dec_options, !defer_device);
  if (!d) {
    impl->decoder_weights_hold.reset();
    return std::move(d).take_error();
  }
  {
    const wan22::VaeDeviceMemory m = d.value().device_memory();
    host::trace_mark("vae_mem_weights_boundary", static_cast<std::uint32_t>(m.weights_bytes >> 20),
                     static_cast<std::uint32_t>(m.boundary_bytes >> 20));
    host::trace_mark("vae_mem_scratch_history", static_cast<std::uint32_t>(m.scratch_bytes >> 20),
                     static_cast<std::uint32_t>(m.history_bytes >> 20));
  }
  impl->decoder = std::make_unique<wan22::Wan22VaeDecoder>(std::move(d).value());
  if (!defer_device) impl->decoder_weights_hold.reset();  // initialize() consumed the upload spans
  return QwenVaeDecoder(std::move(impl));
}

Status QwenVaeDecoder::initialize_device() {
  if (impl_ && impl_->decoder) {
    Status s = impl_->decoder->initialize_device();
    if (s.ok() && impl_->decoder_weights_hold) {
      impl_->decoder_weights_hold.reset();  // initialize() cleared the upload spans
      impl_->decoder_scale_hold = {};
    }
    return s;
  }
  return {};  // the 64-channel decoder is created initialized
}

QwenVaeDecoder::QwenVaeDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVaeDecoder::~QwenVaeDecoder() = default;
QwenVaeDecoder::QwenVaeDecoder(QwenVaeDecoder&&) noexcept = default;
QwenVaeDecoder& QwenVaeDecoder::operator=(QwenVaeDecoder&&) noexcept = default;

Result<VaeTensor> QwenVaeDecoder::decode(const std::vector<float>& latent_tokens) const {
  if (impl_->qwen21 != nullptr) return impl_->qwen21->decode(latent_tokens);
  const std::uint64_t T = static_cast<std::uint64_t>(impl_->grid_h) * impl_->grid_w;
  if (latent_tokens.size() != T * 64) {
    return make_error(Errc::InvalidArgument, "dit2d(QwenVae): the latent is not [grid_h * grid_w, 64]");
  }
  // Undo the DiT's 2x2 latent patch: c_patch = c * 4 + first * 2 + second becomes
  // [c, 1, y * 2 + second, x * 2 + first] (the worker's _unpatchify with patch_size 2).
  const std::size_t gh = impl_->grid_h, gw = impl_->grid_w, vh = gh * 2, vw = gw * 2;
  std::vector<float> z(static_cast<std::size_t>(16) * vh * vw);
  for (std::size_t y = 0; y < gh; ++y) {
    for (std::size_t x = 0; x < gw; ++x) {
      const float* patch = latent_tokens.data() + (y * gw + x) * 64;
      for (std::size_t c = 0; c < 16; ++c) {
        for (std::size_t first = 0; first < 2; ++first) {
          for (std::size_t second = 0; second < 2; ++second) {
            z[(c * vh + y * 2 + first) * vw + x * 2 + second] = patch[c * 4 + first * 2 + second];
          }
        }
      }
    }
  }
  wan22::VaeTensor in;
  in.shape = {16, 1, vh, vw};
  in.values = std::move(z);
  return impl_->decoder->decode(in);
}

// ----------------------------------------------------------------------------- Qwen-Image-2.1 (64-ch) VAE encoder
//
// The mirror of Qwen21VaeDecoder above: conv_in (4->96, the input is the 2x2 pixel
// patchification of RGB), five down stages (96/192/384/768/768, resnets then a stride-2
// resample except the last), mid resnet/attention/resnet, norm_out, conv_out to 128
// channels, then quant_conv whose FIRST 64 channels are the latent (the posterior mean;
// the second half is the log-variance the DiT never reads), normalized by the same
// latents_mean/std the decoder undoes. Stride-2 downsampling uses ZETHUS_OP_CONV's
// stride with pad_after 1 - the diffusers (1,1)-padded strided conv at even sizes.

// ----------------------------------------------------------------------------- Qwen-Image-2.1 (64-ch) VAE encoder
//
// The mirror of Qwen21VaeDecoder above, following the reference AutoencoderKLQwenImage21
// (backend/engine/models/qwen21/vae.py) at patch_size null: the input is a 4-channel RGBA
// tensor at FULL resolution, conv_in takes it to 96 channels, five residual down blocks
// (96/96/192/384/768, resnets then a stride-2 spatial downsample except the last) each add
// their AvgDown3D shortcut, then mid resnet/attention/resnet, norm_out + SiLU, conv_out to
// 128 channels and quant_conv whose FIRST 64 channels are the posterior mean, normalized by
// latents_mean/std. The downsamplers' time_conv is a no-op at a single frame (feature caching
// off, the reference encode path), so only the spatial resample runs. Stride-2 downsampling
// is ZeroPad2d((0,1,0,1)) + stride-2 conv: pad_after 1 here.

struct EncStageDev {
  std::uint32_t in_channels{0}, out_channels{0};
  std::vector<ResnetDev> resnets;
  std::optional<ConvDev> downsampler;  // stage resample.1, after the resnets (stage 0..3 only)
};

class Qwen21VaeEncoder {
 public:
  static Result<Qwen21VaeEncoder> create(host::Context& ctx, const SafetensorsFile& file) {
    Qwen21VaeEncoder e(ctx);
    Result<ConvDev> cin = load_conv2d(ctx, file, "encoder.conv_in", 4, 96, 3, 3);
    if (!cin) return std::move(cin).take_error();
    e.conv_in = std::move(cin).value();

    // dim_mult [1, 2, 4, 8, 8] over base 96, 2 resnets per block, the last block keeps its
    // resolution (the is_residual layout the checkpoint ships).
    struct StageSpec {
      std::uint32_t in_c, out_c;
      bool down;
    };
    constexpr std::array<StageSpec, 5> kStages{{
        {96, 96, true}, {96, 192, true}, {192, 384, true}, {384, 768, true}, {768, 768, false},
    }};
    e.stages.reserve(kStages.size());
    for (std::uint32_t si = 0; si < kStages.size(); ++si) {
      const auto& sp = kStages[si];
      EncStageDev st;
      st.in_channels = sp.in_c;
      st.out_channels = sp.out_c;
      std::uint32_t cur = sp.in_c;
      for (std::uint32_t ri = 0; ri < 2; ++ri) {
        Result<ResnetDev> res = load_resnet21(ctx, file, strf("encoder.down_blocks.%u.resnets.%u", si, ri), cur, sp.out_c);
        if (!res) return std::move(res).take_error();
        st.resnets.push_back(std::move(res).value());
        cur = sp.out_c;
      }
      if (sp.down) {
        Result<ConvDev> ds = load_conv2d(ctx, file, strf("encoder.down_blocks.%u.downsampler.resample.1", si),
                                         sp.out_c, sp.out_c, 3, 3);
        if (!ds) return std::move(ds).take_error();
        st.downsampler.emplace(std::move(ds).value());
      }
      e.stages.push_back(std::move(st));
    }

    Result<ResnetDev> mr0 = load_resnet21(ctx, file, "encoder.mid_block.resnets.0", 768, 768);
    if (!mr0) return std::move(mr0).take_error();
    Result<ResnetDev> mr1 = load_resnet21(ctx, file, "encoder.mid_block.resnets.1", 768, 768);
    if (!mr1) return std::move(mr1).take_error();
    Result<host::Buffer> anorm = load_norm21(ctx, file, "encoder.mid_block.attentions.0.norm.gamma", 768);
    if (!anorm) return std::move(anorm).take_error();
    Result<ConvDev> aqkv = load_conv2d(ctx, file, "encoder.mid_block.attentions.0.to_qkv", 768, 2304, 1, 1);
    if (!aqkv) return std::move(aqkv).take_error();
    Result<ConvDev> aproj = load_conv2d(ctx, file, "encoder.mid_block.attentions.0.proj", 768, 768, 1, 1);
    if (!aproj) return std::move(aproj).take_error();
    e.mid_res0 = std::move(mr0).value();
    e.mid_attn = AttentionDev{768, std::move(anorm).value(), std::move(aqkv).value(), std::move(aproj).value()};
    e.mid_res1 = std::move(mr1).value();

    Result<host::Buffer> no = load_norm21(ctx, file, "encoder.norm_out.gamma", 768);
    if (!no) return std::move(no).take_error();
    e.norm_out = std::move(no).value();
    Result<ConvDev> co = load_conv2d(ctx, file, "encoder.conv_out", 768, 128, 3, 3);
    if (!co) return std::move(co).take_error();
    e.conv_out = std::move(co).value();
    Result<ConvDev> qc = load_conv2d(ctx, file, "quant_conv", 128, 128, 1, 1);
    if (!qc) return std::move(qc).take_error();
    e.quant_conv = std::move(qc).value();
    return e;
  }

  // rgb interleaved [h, w, 3] in [-1, 1] -> latent tokens [gh*gw, 64] with gh = h/16 (the DiT
  // grid). The reference feeds a 4-channel RGBA tensor at FULL resolution (patch_size null in
  // the shipped config); the alpha plane is opaque, and the four downsamplers take it to /16.
  // The output normalization ((x - mean) / std) is the pipeline's (encoded - mean) / std.
  Result<std::vector<float>> encode(const std::vector<float>& rgb, std::uint32_t height, std::uint32_t width) const {
    if (height == 0 || width == 0 || height % 32 != 0 || width % 32 != 0) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21VaeEnc): the image sides must be multiples of 32");
    }
    if (rgb.size() != static_cast<std::size_t>(height) * width * 3) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21VaeEnc): the RGB planes do not match the size");
    }
    const std::uint32_t gh = height / 16, gw = width / 16;
    std::optional<host::Buffer> b0, b1, b2, b3, b4, b5;
    auto use = [&](std::optional<host::Buffer>& slot, std::uint64_t elems) -> Result<host::Buffer*> {
      const std::uint64_t bytes = std::max<std::uint64_t>(elems * 4, 16);
      if (!slot || slot->size_bytes() < bytes) {
        if (slot) {
          if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
        }
        Result<host::Buffer> made = ctx_.allocate(bytes);
        if (!made) return std::move(made).take_error();
        slot.emplace(std::move(made).value());
      }
      return &slot.value();
    };
    auto run_op = [&](const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) -> Status {
      return ctx_.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
    };
    auto run_conv = [&](const ConvDev& cv, const host::Buffer& in, std::uint32_t ch, std::uint32_t cw,
                        const host::Buffer& out, bool stride2) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_CONV;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.flags = ZETHUS_CONV_BIAS;
      d.channels_in = cv.in_channels;
      d.channels_out = cv.out_channels;
      d.groups = 1;
      d.extent[0] = 1;
      d.extent[1] = ch;
      d.extent[2] = cw;
      d.kernel[0] = 1;
      d.kernel[1] = cv.kh;
      d.kernel[2] = cv.kw;
      d.stride[0] = 1;
      d.dilation[0] = d.dilation[1] = d.dilation[2] = 1;
      if (stride2) {
        // ZeroPad2d((0, 1, 0, 1)) then a stride-2 3x3 conv with no padding: the reference's
        // downsample spatial half (its time_conv is a no-op at one frame, see below).
        d.stride[1] = d.stride[2] = 2;
        d.pad_before[1] = d.pad_before[2] = 0;
        d.pad_after[1] = d.pad_after[2] = 1;
      } else {
        d.stride[1] = d.stride[2] = 1;
        d.pad_before[1] = d.pad_after[1] = cv.kh / 2;
        d.pad_before[2] = d.pad_after[2] = cv.kw / 2;
      }
      return run_op(d, {{&in, 0}, {&out, 0}, {&cv.weight, 0}, {&cv.bias, 0}});
    };
    auto run_norm = [&](const host::Buffer& gamma, const host::Buffer& in, std::uint32_t rows, std::uint32_t cols,
                        bool silu, const host::Buffer& out) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_ROW_NORM;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.rows = rows;
      d.cols = cols;
      d.eps = 1e-12;
      d.flags = ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_WEIGHT | (silu ? ZETHUS_ROWNORM_SILU : 0u);
      return run_op(d, {{&in, 0}, {&out, 0}, {&gamma, 0}});
    };
    auto run_add = [&](const host::Buffer& a, const host::Buffer& b, std::uint32_t rows, std::uint32_t cols,
                       const host::Buffer& out) -> Status {
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_ADD;
      d.dtype = ZETHUS_DTYPE_F32;
      d.rows = rows;
      d.cols = cols;
      return run_op(d, {{&a, 0}, {&b, 0}, {&out, 0}});
    };
    auto run_resnet = [&](const ResnetDev& r, host::Buffer& x_in, std::uint32_t ch, std::uint32_t cw,
                          std::optional<host::Buffer>& x_out_slot) -> Result<host::Buffer*> {
      const std::uint64_t area = static_cast<std::uint64_t>(ch) * cw;
      Result<host::Buffer*> t1 = use(b3, area * std::max(r.in_channels, r.out_channels));
      if (!t1) return std::move(t1).take_error();
      Result<host::Buffer*> t2 = use(b4, area * r.out_channels);
      if (!t2) return std::move(t2).take_error();
      const host::Buffer* skip = &x_in;
      if (r.shortcut) {
        Result<host::Buffer*> sc = use(b5, area * r.out_channels);
        if (!sc) return std::move(sc).take_error();
        if (Status s = run_conv(*r.shortcut, x_in, ch, cw, *sc.value(), false); !s.ok()) return std::move(s).take_error();
        skip = sc.value();
      }
      if (Status s = run_norm(r.norm1, x_in, static_cast<std::uint32_t>(area), r.in_channels, true, *t1.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = run_conv(r.conv1, *t1.value(), ch, cw, *t2.value(), false); !s.ok()) return std::move(s).take_error();
      if (Status s = run_norm(r.norm2, *t2.value(), static_cast<std::uint32_t>(area), r.out_channels, true, *t1.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      Result<host::Buffer*> dst = use(x_out_slot, area * r.out_channels);
      if (!dst) return std::move(dst).take_error();
      if (Status s = run_conv(r.conv2, *t1.value(), ch, cw, *dst.value(), false); !s.ok()) return std::move(s).take_error();
      if (Status s = run_add(*dst.value(), *skip, static_cast<std::uint32_t>(area), r.out_channels, *dst.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      return dst.value();
    };
    // Host-side AvgDown3D at one frame (factor_t=1, factor_s=2), the reference's exact math:
    // the input is viewed as (C, H/2, 2, W/2, 2), permuted so the flattened channel index is
    // f = c*4 + fy*2 + fx, regrouped to (cout, group) with group = cin*4/cout, and averaged
    // over the group. Each group element picks exactly one sub-position (fy, fx) of one input
    // channel - the mean is over `group` values, not group*4.
    auto avg_down_host = [&](const std::vector<float>& x, std::uint32_t ch, std::uint32_t cw, std::uint32_t cin,
                             std::uint32_t cout) -> std::vector<float> {
      const std::uint32_t oh = ch / 2, ow = cw / 2, group = cin * 4 / cout;
      std::vector<float> y(static_cast<std::size_t>(oh) * ow * cout);
      for (std::uint32_t oy = 0; oy < oh; ++oy) {
        for (std::uint32_t ox = 0; ox < ow; ++ox) {
          for (std::uint32_t co = 0; co < cout; ++co) {
            double sum = 0.0;
            for (std::uint32_t g = 0; g < group; ++g) {
              const std::uint32_t f = co * group + g;
              const std::uint32_t ci = f / 4, fy = (f % 4) / 2, fx = f % 2;
              sum += x[((static_cast<std::size_t>(2 * oy + fy) * cw + (2 * ox + fx)) * cin) + ci];
            }
            y[(static_cast<std::size_t>(oy) * ow + ox) * cout + co] = static_cast<float>(sum / static_cast<double>(group));
          }
        }
      }
      return y;
    };

    // RGBA at full resolution: the reference pipeline converts to RGBA, /127.5-1, so alpha is
    // opaque (+1). Channels-last NHWC like every other tensor here.
    const std::uint64_t pixels = static_cast<std::uint64_t>(height) * width;
    std::vector<float> rgba(static_cast<std::size_t>(pixels) * 4);
    for (std::uint64_t p = 0; p < pixels; ++p) {
      rgba[p * 4 + 0] = rgb[p * 3 + 0];
      rgba[p * 4 + 1] = rgb[p * 3 + 1];
      rgba[p * 4 + 2] = rgb[p * 3 + 2];
      rgba[p * 4 + 3] = 1.0F;
    }
    Result<host::Buffer*> in_b = use(b0, pixels * 4);
    if (!in_b) return std::move(in_b).take_error();
    if (Status s = ctx_.upload(*in_b.value(), 0, std::as_bytes(std::span<const float>(rgba))); !s.ok()) {
      return std::move(s).take_error();
    }
    std::uint32_t h = height, w = width;
    Result<host::Buffer*> cur = use(b1, pixels * 96);
    if (!cur) return std::move(cur).take_error();
    if (Status s = run_conv(*conv_in, *in_b.value(), h, w, *cur.value(), false); !s.ok()) return std::move(s).take_error();

    // down_blocks: the stage input lives in b1 (conv_in's output slot) and stays untouched
    // until its AvgDown3D shortcut is on the host, because ZETHUS_OP_ADD may alias its output
    // only with the FIRST operand - a residual whose output slot is its input slot would put
    // the skip (second operand) under the output. Schedule per stage: shortcut to host,
    // resnets ping-pong b2 -> b0, the stride-2 downsample writes back into b1 (the shortcut
    // is already host-side), and the sum aliases the first operand in place. The last stage
    // has no downsampler: its shortcut is the identity (factor_s=1) and the sum lands in b0.
    for (const EncStageDev& st : stages) {
      host::Buffer* stage_in = cur.value();
      std::vector<float> shortcut;
      if (st.downsampler) {
        std::vector<float> host_in(static_cast<std::size_t>(h) * w * st.in_channels);
        if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
        if (Status s = ctx_.download(*stage_in, 0, std::as_writable_bytes(std::span<float>(host_in))); !s.ok()) {
          return std::move(s).take_error();
        }
        shortcut = avg_down_host(host_in, h, w, st.in_channels, st.out_channels);
      } else {
        shortcut.assign(static_cast<std::size_t>(h) * w * st.out_channels, 0.0F);
        if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
        if (Status s = ctx_.download(*stage_in, 0, std::as_writable_bytes(std::span<float>(shortcut))); !s.ok()) {
          return std::move(s).take_error();
        }
      }
      Result<host::Buffer*> r0 = run_resnet(st.resnets[0], *stage_in, h, w, b2);
      if (!r0) return std::move(r0).take_error();
      Result<host::Buffer*> r1 = run_resnet(st.resnets[1], *r0.value(), h, w, b0);
      if (!r1) return std::move(r1).take_error();
      Result<host::Buffer*> down_b = r1.value();
      std::uint32_t dh = h, dw = w;
      if (st.downsampler) {
        dh = h / 2;
        dw = w / 2;
        Result<host::Buffer*> db = use(b1, static_cast<std::uint64_t>(dh) * dw * st.out_channels);
        if (!db) return std::move(db).take_error();
        if (Status s = run_conv(*st.downsampler, *r1.value(), h, w, *db.value(), true); !s.ok()) {
          return std::move(s).take_error();
        }
        down_b = db.value();
      }
      Result<host::Buffer*> sc_b = use(b3, static_cast<std::uint64_t>(dh) * dw * st.out_channels);
      if (!sc_b) return std::move(sc_b).take_error();
      if (Status s = ctx_.upload(*sc_b.value(), 0, std::as_bytes(std::span<const float>(shortcut))); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = run_add(*down_b.value(), *sc_b.value(), dh * dw, st.out_channels,
                             *down_b.value()); !s.ok()) {
        return std::move(s).take_error();
      }
      h = dh;
      w = dw;
      cur = down_b;
    }

    // mid_block: resnet / attention / resnet.
    Result<host::Buffer*> r0 = run_resnet(*mid_res0, *cur.value(), h, w, b1);
    if (!r0) return std::move(r0).take_error();
    {
      const std::uint32_t area = h * w, c = 768;
      Result<host::Buffer*> norm_b = use(b3, static_cast<std::uint64_t>(area) * c);
      if (!norm_b) return std::move(norm_b).take_error();
      if (Status s = run_norm(mid_attn->norm, *r0.value(), area, c, false, *norm_b.value()); !s.ok()) return std::move(s).take_error();
      Result<host::Buffer*> qkv_b = use(b4, static_cast<std::uint64_t>(area) * 3 * c);
      if (!qkv_b) return std::move(qkv_b).take_error();
      if (Status s = run_conv(mid_attn->qkv, *norm_b.value(), h, w, *qkv_b.value(), false); !s.ok()) return std::move(s).take_error();
      Result<host::Buffer*> attn_y = use(b5, static_cast<std::uint64_t>(area) * c);
      if (!attn_y) return std::move(attn_y).take_error();
      const std::uint32_t chunk = std::min<std::uint32_t>(32, area);
      Result<host::Buffer*> scores = use(b3, static_cast<std::uint64_t>(chunk) * area);
      if (!scores) return std::move(scores).take_error();
      for (std::uint32_t start = 0; start < area; start += chunk) {
        const std::uint32_t n = std::min(chunk, area - start);
        zethus_gemm_desc qk = host::make_gemm_desc();
        qk.m = n;
        qk.n = area;
        qk.k = c;
        qk.batch = 1;
        qk.trans_b = ZETHUS_TRANS_TRANSPOSE;
        qk.a_type = qk.b_type = qk.c_type = qk.compute_type = ZETHUS_DTYPE_F32;
        qk.lda = qk.ldb = static_cast<std::int64_t>(3 * c);
        qk.ldc = area;
        qk.alpha = 1.0 / std::sqrt(static_cast<double>(c));
        if (Result<host::GemmRunReport> s = ctx_.gemm(qk, {qkv_b.value(), static_cast<std::uint64_t>(start) * 3 * c * 4},
                                                      {qkv_b.value(), static_cast<std::uint64_t>(c) * 4}, {scores.value(), 0});
            !s) {
          return std::move(s).take_error();
        }
        zethus_op_desc sm = host::make_op_desc();
        sm.kind = ZETHUS_OP_SOFTMAX_ROWS;
        sm.dtype = ZETHUS_DTYPE_F32;
        sm.rows = n;
        sm.cols = area;
        if (Status s = run_op(sm, {{scores.value(), 0}, {scores.value(), 0}}); !s.ok()) return std::move(s).take_error();
        zethus_gemm_desc pv = host::make_gemm_desc();
        pv.m = n;
        pv.n = c;
        pv.k = area;
        pv.batch = 1;
        pv.a_type = pv.b_type = pv.c_type = pv.compute_type = ZETHUS_DTYPE_F32;
        pv.lda = area;
        pv.ldb = static_cast<std::int64_t>(3 * c);
        pv.ldc = c;
        pv.alpha = 1.0;
        if (Result<host::GemmRunReport> s = ctx_.gemm(pv, {scores.value(), 0}, {qkv_b.value(), static_cast<std::uint64_t>(2 * c) * 4},
                                                      {attn_y.value(), static_cast<std::uint64_t>(start) * c * 4});
            !s) {
          return std::move(s).take_error();
        }
      }
      Result<host::Buffer*> proj_out = use(b3, static_cast<std::uint64_t>(area) * c);
      if (!proj_out) return std::move(proj_out).take_error();
      if (Status s = run_conv(mid_attn->proj, *attn_y.value(), h, w, *proj_out.value(), false); !s.ok()) return std::move(s).take_error();
      if (Status s = run_add(*r0.value(), *proj_out.value(), area, c, *r0.value()); !s.ok()) return std::move(s).take_error();
    }
    cur = run_resnet(*mid_res1, *r0.value(), h, w, b2);
    if (!cur) return std::move(cur).take_error();

    // norm_out -> SiLU (the reference encoder applies its nonlinearity after norm_out) ->
    // conv_out (768 -> 128) -> quant_conv (128 -> 128): first 64 channels are the posterior
    // mean, normalized by the decoder's latents_mean/std. At /16 the quant output is already
    // the DiT's [gh, gw, 64] token layout - no patchify on this path.
    const std::uint64_t area = static_cast<std::uint64_t>(h) * w;
    if (static_cast<std::uint32_t>(area) != gh * gw) {
      return make_error(Errc::Corrupt, "dit2d(Qwen21VaeEnc): the encoder did not land on the /16 grid");
    }
    Result<host::Buffer*> hn = use(b3, area * 768);
    if (!hn) return std::move(hn).take_error();
    if (Status s = run_norm(*norm_out, *cur.value(), static_cast<std::uint32_t>(area), 768, true, *hn.value()); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer*> co_b = use(b4, area * 128);
    if (!co_b) return std::move(co_b).take_error();
    if (Status s = run_conv(*conv_out, *hn.value(), h, w, *co_b.value(), false); !s.ok()) return std::move(s).take_error();
    Result<host::Buffer*> qc_b = use(b5, area * 128);
    if (!qc_b) return std::move(qc_b).take_error();
    if (Status s = run_conv(*quant_conv, *co_b.value(), h, w, *qc_b.value(), false); !s.ok()) return std::move(s).take_error();
    if (Status s = ctx_.synchronize(); !s.ok()) return std::move(s).take_error();
    std::vector<float> raw(static_cast<std::size_t>(area) * 128);
    if (Status s = ctx_.download(*qc_b.value(), 0, std::as_writable_bytes(std::span<float>(raw))); !s.ok()) {
      return std::move(s).take_error();
    }
    std::vector<float> out(static_cast<std::size_t>(gh) * gw * 64);
    for (std::uint64_t p = 0; p < area; ++p) {
      for (std::size_t c = 0; c < 64; ++c) {
        out[p * 64 + c] = (raw[p * 128 + c] - kQwen21Mean[c]) / kQwen21Std[c];
      }
    }
    return out;
  }

 private:
  Qwen21VaeEncoder(host::Context& ctx) : ctx_(ctx) {}

  host::Context& ctx_;
  std::optional<ConvDev> conv_in, conv_out, quant_conv;
  std::vector<EncStageDev> stages;
  std::optional<ResnetDev> mid_res0, mid_res1;
  std::optional<AttentionDev> mid_attn;
  std::optional<host::Buffer> norm_out;
};

struct QwenVaeEncoder::Impl {
  Impl(host::Context& c) : ctx(c) {}
  host::Context& ctx;
  std::unique_ptr<Qwen21VaeEncoder> qwen21;
};

Result<QwenVaeEncoder> QwenVaeEncoder::create(host::Context& context, const SafetensorsFile& file) {
  const TensorInfo* pq = file.index().find("post_quant_conv.weight");
  if (pq == nullptr || pq->rank != 4 || pq->dims[0] != 64) {
    return make_error(Errc::Unsupported, "dit2d(QwenVaeEnc): this checkpoint has no 64-channel Qwen21 VAE encoder");
  }
  Result<Qwen21VaeEncoder> enc = Qwen21VaeEncoder::create(context, file);
  if (!enc) return std::move(enc).take_error();
  std::unique_ptr<Impl> impl(new Impl(context));
  impl->qwen21 = std::make_unique<Qwen21VaeEncoder>(std::move(enc).value());
  return QwenVaeEncoder(std::move(impl));
}

QwenVaeEncoder::QwenVaeEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVaeEncoder::~QwenVaeEncoder() = default;
QwenVaeEncoder::QwenVaeEncoder(QwenVaeEncoder&&) noexcept = default;
QwenVaeEncoder& QwenVaeEncoder::operator=(QwenVaeEncoder&&) noexcept = default;

Result<std::vector<float>> QwenVaeEncoder::encode(const std::vector<float>& rgb, std::uint32_t height, std::uint32_t width) const {
  return impl_->qwen21->encode(rgb, height, width);
}

// ----------------------------------------------------------------------------- 16-channel encoder (Krea space)
//
// The Krea families read the Wan-shaped 16ch latent; their [tokens, 64] DiT tokens are that
// latent with the 2x2 patch folded in (the decoder's unpatchify, inverted below). The Wan
// encoder runs at /8 (three stride-2 stages); the DiT grid is /16, so the latent's own
// [gh*2, gw*2] grid is patchified 2x2 into [gh*gw, 64].

struct QwenVaeEncoder16::Impl {
  explicit Impl(host::Context& c) : ctx(c) {}
  host::Context& ctx;
  std::shared_ptr<const SafetensorsFile> file;  // kept for lazy per-size encoder creation
  std::optional<wan22::Wan22VaeEncoder> encoder;
  std::uint32_t enc_h{0}, enc_w{0};
};

Result<QwenVaeEncoder16> QwenVaeEncoder16::create(host::Context& context, const SafetensorsFile& file) {
  const TensorInfo* pq = file.index().find("post_quant_conv.weight");
  if (pq == nullptr || pq->rank != 5 || pq->dims[0] != 16) {
    return make_error(Errc::Unsupported, "dit2d(QwenVaeEnc16): this checkpoint has no 16-channel Qwen VAE encoder");
  }
  // Fail fast on a misshapen checkpoint (the loader names the first bad tensor), then keep the
  // file for the lazy per-size Wan encoder (its shape is fixed at create).
  Result<models::wan22::VaeEncoderWeights> weights = load_qwen_vae_encoder(file);
  if (!weights) return std::move(weights).take_error();
  std::unique_ptr<Impl> impl(new Impl(context));
  impl->file = std::make_shared<SafetensorsFile>(file);
  return QwenVaeEncoder16(std::move(impl));
}

QwenVaeEncoder16::QwenVaeEncoder16(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVaeEncoder16::~QwenVaeEncoder16() = default;
QwenVaeEncoder16::QwenVaeEncoder16(QwenVaeEncoder16&&) noexcept = default;
QwenVaeEncoder16& QwenVaeEncoder16::operator=(QwenVaeEncoder16&&) noexcept = default;

Result<std::vector<float>> QwenVaeEncoder16::encode(const std::vector<float>& rgb, std::uint32_t height,
                                                    std::uint32_t width) const {
  if (height == 0 || width == 0 || height % 32 != 0 || width % 32 != 0) {
    return make_error(Errc::InvalidArgument, "dit2d(QwenVaeEnc16): the image sides must be multiples of 32");
  }
  if (rgb.size() != static_cast<std::size_t>(height) * width * 3) {
    return make_error(Errc::InvalidArgument, "dit2d(QwenVaeEnc16): the RGB planes do not match the size");
  }
  // The Wan encoder is shape-fixed at create; recreate when the job size changes (one encode
  // per pipeline job, so this is at most once in practice).
  Impl& im = *impl_;
  if (!im.encoder || im.enc_h != height || im.enc_w != width) {
    Result<models::wan22::VaeEncoderWeights> weights = load_qwen_vae_encoder(*im.file);
    if (!weights) return std::move(weights).take_error();
    const wan22::VaeShape shape{3, 1, static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    // The encoder runs on its own stage context (the pipeline unloads the text stage first), so
    // its fixed-plan cap is the card, not the 8 GiB default: a 1.5K reference (1888x1248) planned
    // past 8 GiB and was refused before any allocation. The free-memory check inside still judges
    // what the card can actually hold.
    wan22::Wan22VaeEncoderOptions enc_options;
    // The per-buffer element bound defaults to 2^28; a 1.5K reference's 128-channel grid is
    // 1888*1248*128 = 302M elements, past it, and the encode was refused ("per-buffer F32 element
    // bound"). The kernels index with 32 bits, so the honest bound is their limit.
    enc_options.max_tensor_elements = (1ull << 31) - 1;
    if (Result<host::DeviceInfo> info = im.ctx.info(); info && info.value().total_memory_bytes > 0) {
      enc_options.max_device_bytes = info.value().total_memory_bytes;
    }
    Result<wan22::Wan22VaeEncoder> enc = wan22::Wan22VaeEncoder::create(im.ctx, weights.value(), wan22::VaeConfig{}, shape,
                                                                       qwen_scale(), enc_options);
    if (!enc) return std::move(enc).take_error();
    im.encoder.emplace(std::move(enc).value());
    im.enc_h = height;
    im.enc_w = width;
  }
  wan22::VaeTensor in;
  in.shape = {3, 1, static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
  in.values.resize(static_cast<std::size_t>(height) * width * 3);
  for (std::size_t p = 0; p < static_cast<std::size_t>(height) * width; ++p) {
    for (std::size_t c = 0; c < 3; ++c) {
      in.values[c * static_cast<std::size_t>(height) * width + p] = rgb[p * 3 + c];
    }
  }
  Result<wan22::VaeTensor> latent = im.encoder->encode(in);
  if (!latent) return std::move(latent).take_error();
  // The Wan encoder already applies qwen_scale (subtract mean, multiply by inverse std) to
  // the posterior mean before returning - normalizing again here would apply the affine
  // twice and crush the latent statistics (the poor-quality conditioning this fixes).
  // latent: [16, 1, h/8, w/8] channels-first, normalized. Patchify 2x2 into the DiT's
  // [gh*gw, 64], gh = h/16.
  const std::size_t lh = latent.value().shape.h, lw = latent.value().shape.w;
  const std::size_t gh = lh / 2, gw = lw / 2;
  std::vector<float> out(gh * gw * 64);
  for (std::size_t y = 0; y < gh; ++y) {
    for (std::size_t x = 0; x < gw; ++x) {
      float* dst = out.data() + (y * gw + x) * 64;
      for (std::size_t c = 0; c < 16; ++c) {
        for (std::size_t first = 0; first < 2; ++first) {
          for (std::size_t second = 0; second < 2; ++second) {
            const std::size_t sy = y * 2 + first, sx = x * 2 + second;
            dst[c * 4 + first * 2 + second] = latent.value().values[(c * lh + sy) * lw + sx];
          }
        }
      }
    }
  }
  return out;
}

}  // namespace zethus::core::dit2d
