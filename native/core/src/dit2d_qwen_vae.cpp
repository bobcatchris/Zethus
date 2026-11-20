// Stage B3-D: the Qwen-Image-2.1 image VAE decoder (docs/NATIVE_DIT2D_PLAN.md).
//
// The checkpoint is the Wan 2.1 causal 3D VAE under diffusers names and in BF16. This file maps
// those tensors onto the native Wan decoder weights (including its 16-channel latent/bottleneck
// convolution) and drives the existing Wan22VaeDecoder. The 64-channel DiT output is the 16
// latent channels in a 2x2 pixel patch, so the unpatchify here is the inverse of the worker's
// `_patchify`/`reshape(batch, 64, 1, h/16, w/16)` before post_quant_conv.
#include "zethus/core/dit2d_qwen_vae.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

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

// ------------------------------------------------------------------------------------- the decoder

struct QwenVaeDecoder::Impl {
  Impl(host::Context& c, std::uint32_t h, std::uint32_t w) : ctx(c), grid_h(h), grid_w(w) {}

  host::Context& ctx;
  std::uint32_t grid_h, grid_w;
  std::unique_ptr<wan22::Wan22VaeDecoder> decoder;
};

Result<QwenVaeDecoder> QwenVaeDecoder::create(host::Context& context, const SafetensorsFile& file, std::uint32_t grid_h,
                                               std::uint32_t grid_w) {
  if (grid_h == 0 || grid_w == 0) return make_error(Errc::InvalidArgument, "dit2d(QwenVae): an empty image grid");
  Result<VaeDecoderWeights> weights = load_qwen_vae_decoder(file);
  if (!weights) return std::move(weights).take_error();
  std::unique_ptr<Impl> impl(new Impl(context, grid_h, grid_w));
  const wan22::VaeShape shape{16, 1, static_cast<std::size_t>(grid_h) * 2, static_cast<std::size_t>(grid_w) * 2};
  Result<wan22::Wan22VaeDecoder> d =
      wan22::Wan22VaeDecoder::create(context, weights.value(), wan22::VaeConfig{}, shape, qwen_scale());
  if (!d) return std::move(d).take_error();
  impl->decoder = std::make_unique<wan22::Wan22VaeDecoder>(std::move(d).value());
  return QwenVaeDecoder(std::move(impl));
}

QwenVaeDecoder::QwenVaeDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVaeDecoder::~QwenVaeDecoder() = default;
QwenVaeDecoder::QwenVaeDecoder(QwenVaeDecoder&&) noexcept = default;
QwenVaeDecoder& QwenVaeDecoder::operator=(QwenVaeDecoder&&) noexcept = default;

Result<VaeTensor> QwenVaeDecoder::decode(const std::vector<float>& latent_tokens) const {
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
            z[(c * vh + y * 2 + second) * vw + x * 2 + first] = patch[c * 4 + first * 2 + second];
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

}  // namespace zethus::core::dit2d
