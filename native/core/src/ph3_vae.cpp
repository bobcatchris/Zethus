#include "zethus/core/ph3_vae.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "zethus/core/ltx25_weights.hpp"

namespace zethus::core::ph3 {

namespace {

constexpr float kImageMean[3] = {0.485F, 0.456F, 0.406F};
constexpr float kImageStd[3] = {0.229F, 0.224F, 0.225F};

float silu(float x) noexcept { return x / (1.0F + std::exp(-x)); }

Result<std::vector<float>> read_float_tensor(const SafetensorsFile& file, const std::string& key) {
  const TensorInfo* info = file.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, "tensor not found: " + key);
  auto bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  const std::size_t count = static_cast<std::size_t>(info->element_count);
  std::vector<float> out(count);
  if (info->dtype == DType::F32) {
    std::memcpy(out.data(), bytes->data(), count * sizeof(float));
  } else if (info->dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(bytes->data());
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
    }
  } else {
    return make_error(Errc::Unsupported, "unsupported dtype for " + key);
  }
  return out;
}

void rms_norm(std::span<const float> in, std::span<const float> weight, float eps, std::span<float> out) {
  double sum = 0.0;
  for (float value : in) sum += static_cast<double>(value) * value;
  const float inv = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(in.size()) + eps));
  for (std::size_t i = 0; i < in.size(); ++i) out[i] = in[i] * inv * (weight.empty() ? 1.0F : weight[i]);
}

void linear(const ltx25::LinearWeights& w, std::span<const float> in, std::span<float> out) {
  if (w.out_features != out.size() || w.in_features != in.size()) return;
  for (std::uint32_t r = 0; r < w.out_features; ++r) {
    const float* row = w.weight.data() + static_cast<std::size_t>(r) * w.in_features;
    double sum = 0.0;
    for (std::uint32_t c = 0; c < w.in_features; ++c) sum += static_cast<double>(in[c]) * row[c];
    out[r] = static_cast<float>(sum) + (w.bias.empty() ? 0.0F : w.bias[r]);
  }
}

void regroup_qkv(ltx25::LinearWeights& w) {
  constexpr std::uint32_t kHeads = 32;
  constexpr std::uint32_t kHeadDim = 64;
  if (w.out_features != 3 * kHeads * kHeadDim) return;
  std::vector<float> weight(w.weight.size());
  std::vector<float> bias(w.bias.size());
  const std::size_t width = w.in_features;
  for (std::uint32_t head = 0; head < kHeads; ++head) {
    for (std::uint32_t part = 0; part < 3; ++part) {
      const std::uint32_t src = (head * 3 + part) * kHeadDim;
      const std::uint32_t dst = (part * kHeads + head) * kHeadDim;
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        if (!bias.empty()) bias[dst + d] = w.bias[src + d];
        std::memcpy(weight.data() + static_cast<std::size_t>(dst + d) * width,
                    w.weight.data() + static_cast<std::size_t>(src + d) * width, width * sizeof(float));
      }
    }
  }
  w.weight = std::move(weight);
  if (!bias.empty()) w.bias = std::move(bias);
}

struct Volume {
  std::vector<float> data;
  std::uint32_t c{0};
  std::uint32_t t{0};
  std::uint32_t h{0};
  std::uint32_t w{0};

  std::size_t index(std::uint32_t cc, std::uint32_t tt, std::uint32_t hh, std::uint32_t ww) const {
    return (((static_cast<std::size_t>(cc) * t + tt) * h + hh) * w + ww);
  }
  float& at(std::uint32_t cc, std::uint32_t tt, std::uint32_t hh, std::uint32_t ww) {
    return data[index(cc, tt, hh, ww)];
  }
  float at(std::uint32_t cc, std::uint32_t tt, std::uint32_t hh, std::uint32_t ww) const {
    return data[index(cc, tt, hh, ww)];
  }
};

Volume conv3d(const Volume& input, const std::vector<float>& weight, const std::vector<float>& bias,
              std::uint32_t out_channels, std::uint32_t kernel_t, std::uint32_t stride_t, std::uint32_t stride_s,
              std::uint32_t temporal_front, bool reflect_spatial, bool bottom_right_pad) {
  const std::uint32_t pad_s = kernel_t / 2;
  const std::uint32_t ph = reflect_spatial ? pad_s : 0;
  const std::uint32_t pw = reflect_spatial ? pad_s : 0;
  const std::uint32_t extra_h = bottom_right_pad ? 1 : 0;
  const std::uint32_t extra_w = bottom_right_pad ? 1 : 0;
  Volume padded;
  padded.c = input.c;
  padded.t = input.t + temporal_front;
  padded.h = input.h + ph + ph + extra_h;
  padded.w = input.w + pw + pw + extra_w;
  padded.data.assign(static_cast<std::size_t>(padded.c) * padded.t * padded.h * padded.w, 0.0F);
  for (std::uint32_t c = 0; c < input.c; ++c) {
    for (std::uint32_t t = 0; t < input.t; ++t) {
      for (std::uint32_t y = 0; y < input.h; ++y) {
        for (std::uint32_t x = 0; x < input.w; ++x) {
          padded.at(c, t + temporal_front, y + ph, x + pw) = input.at(c, t, y, x);
        }
      }
    }
  }
  if (reflect_spatial) {
    for (std::uint32_t c = 0; c < input.c; ++c) {
      for (std::uint32_t t = 0; t < input.t; ++t) {
        for (std::uint32_t x = 0; x < input.w; ++x) {
          padded.at(c, t + temporal_front, ph - 1, x + pw) = input.at(c, t, 1, x);
          padded.at(c, t + temporal_front, ph + input.h, x + pw) =
              input.at(c, t, bottom_right_pad ? input.h - 2 : input.h - 1, x);
        }
        for (std::uint32_t y = 0; y < padded.h; ++y) {
          padded.at(c, t + temporal_front, y, pw - 1) = padded.at(c, t + temporal_front, y, pw + 1);
          padded.at(c, t + temporal_front, y, pw + input.w + extra_w) =
              padded.at(c, t + temporal_front, y, pw + input.w - 2 + extra_w);
        }
      }
    }
  }
  Volume out;
  out.c = out_channels;
  out.t = (padded.t - kernel_t) / stride_t + 1;
  out.h = (padded.h - kernel_t) / stride_s + 1;
  out.w = (padded.w - kernel_t) / stride_s + 1;
  out.data.assign(static_cast<std::size_t>(out.c) * out.t * out.h * out.w, 0.0F);
  for (std::uint32_t oc = 0; oc < out_channels; ++oc) {
    for (std::uint32_t t = 0; t < out.t; ++t) {
      for (std::uint32_t y = 0; y < out.h; ++y) {
        for (std::uint32_t x = 0; x < out.w; ++x) {
          double sum = bias.empty() ? 0.0 : static_cast<double>(bias[oc]);
          const std::size_t base = static_cast<std::size_t>(oc) * input.c * kernel_t * kernel_t * kernel_t;
          for (std::uint32_t ic = 0; ic < input.c; ++ic) {
            for (std::uint32_t kt = 0; kt < kernel_t; ++kt) {
              for (std::uint32_t ky = 0; ky < kernel_t; ++ky) {
                for (std::uint32_t kx = 0; kx < kernel_t; ++kx) {
                  const std::size_t wi = base + (((static_cast<std::size_t>(ic) * kernel_t + kt) * kernel_t + ky) * kernel_t + kx);
                  sum += static_cast<double>(padded.at(ic, t * stride_t + kt, y * stride_s + ky, x * stride_s + kx)) *
                         static_cast<double>(weight[wi]);
                }
              }
            }
          }
          out.at(oc, t, y, x) = static_cast<float>(sum);
        }
      }
    }
  }
  return out;
}

void group_norm_silu(Volume& volume, const std::vector<float>& weight, const std::vector<float>& bias,
                     std::uint32_t groups, float eps) {
  const std::uint32_t per_group = volume.c / groups;
  const std::size_t spatial = static_cast<std::size_t>(volume.h) * volume.w;
  for (std::uint32_t t = 0; t < volume.t; ++t) {
    for (std::uint32_t g = 0; g < groups; ++g) {
      double sum = 0.0;
      double sum_sq = 0.0;
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const std::uint32_t cc = g * per_group + c;
        for (std::uint32_t i = 0; i < spatial; ++i) {
          const float value = volume.at(cc, t, i / volume.w, i % volume.w);
          sum += value;
          sum_sq += static_cast<double>(value) * value;
        }
      }
      const double n = static_cast<double>(per_group) * spatial;
      const double mean = sum / n;
      const double var = sum_sq / n - mean * mean;
      const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const std::uint32_t cc = g * per_group + c;
        for (std::uint32_t i = 0; i < spatial; ++i) {
          const std::uint32_t y = static_cast<std::uint32_t>(i / volume.w);
          const std::uint32_t x = static_cast<std::uint32_t>(i % volume.w);
          float value = (volume.at(cc, t, y, x) - static_cast<float>(mean)) * inv;
          value = value * weight[cc] + bias[cc];
          volume.at(cc, t, y, x) = silu(value);
        }
      }
    }
  }
}

struct ConvLayer {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct ResBlock {
  std::vector<float> norm1_weight;
  std::vector<float> norm1_bias;
  ConvLayer conv1;
  std::vector<float> norm2_weight;
  std::vector<float> norm2_bias;
  ConvLayer conv2;
  bool has_shortcut{false};
  ConvLayer shortcut;
};

struct DownBlock {
  std::vector<ResBlock> blocks;
  bool has_downsample{false};
  ConvLayer downsample;
};

struct VaeDecoderBlock {
  ltx25::LinearWeights qkv;
  ltx25::LinearWeights out;
  ltx25::LinearWeights w1;
  ltx25::LinearWeights w2;
  std::vector<float> norm1;
  std::vector<float> norm2;
  std::vector<float> scale1;
  std::vector<float> scale2;
};

struct Ph3VideoVaeImpl final : Ph3VideoVae {
  explicit Ph3VideoVaeImpl(std::shared_ptr<const SafetensorsFile> file) : file_(std::move(file)) {}

  Result<void> init(const std::function<bool()>& cancel) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae load cancelled");
    auto hadamard = ltx25::regular_hadamard(256);
    if (!hadamard) return std::move(hadamard).take_error();
    hadamard_ = std::move(hadamard).value();
    auto mean = ltx25::read_vector(*file_, "latents_mean");
    auto stddev = ltx25::read_vector(*file_, "latents_std");
    if (!mean || !stddev) return make_error(Errc::NotFound, "latent normalization tensors missing");
    latent_mean_ = std::move(mean).value();
    latent_std_ = std::move(stddev).value();

    auto x_embedder = ltx25::read_linear(*file_, "decoder.x_embedder");
    auto proj_out = ltx25::read_linear(*file_, "decoder.proj_out");
    if (!x_embedder || !proj_out) return make_error(Errc::NotFound, "VAE decoder projections missing");
    x_embedder_ = std::move(x_embedder).value();
    proj_out_ = std::move(proj_out).value();
    auto post_weight = read_float_tensor(*file_, "post_quant_conv.weight");
    auto post_bias = read_float_tensor(*file_, "post_quant_conv.bias");
    if (!post_weight || !post_bias) return make_error(Errc::NotFound, "post_quant_conv tensors missing");
    post_quant_.weight = std::move(post_weight).value();
    post_quant_.bias = std::move(post_bias).value();
    auto registers = read_float_tensor(*file_, "decoder.register_tokens");
    if (!registers) return std::move(registers).take_error();
    registers_ = std::move(registers).value();
    for (const char* key : {"decoder.norm_out.weight", "decoder.norm_out.bias"}) {
      auto value = read_float_tensor(*file_, key);
      if (!value) return std::move(value).take_error();
      if (std::string(key).find("weight") != std::string::npos) norm_out_weight_ = std::move(value).value();
      else norm_out_bias_ = std::move(value).value();
    }

    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae load cancelled");
      const std::string prefix = "decoder.transformer_blocks." + std::to_string(layer);
      VaeDecoderBlock block;
      auto qkv = ltx25::read_linear(*file_, prefix + ".attn.to_qkv");
      auto out = ltx25::read_linear(*file_, prefix + ".attn.to_out");
      auto w1 = ltx25::read_linear(*file_, prefix + ".ff.w1");
      auto w2 = ltx25::read_linear(*file_, prefix + ".ff.w2");
      if (!qkv || !out || !w1 || !w2) return make_error(Errc::NotFound, "VAE decoder block weights missing");
      block.qkv = std::move(qkv).value();
      regroup_qkv(block.qkv);
      block.out = std::move(out).value();
      block.w1 = std::move(w1).value();
      block.w2 = std::move(w2).value();
      for (const char* suffix : {".norm1.weight", ".norm2.weight", ".scale1", ".scale2"}) {
        auto value = read_float_tensor(*file_, prefix + suffix);
        if (!value) return std::move(value).take_error();
        std::string s = suffix;
        if (s == ".norm1.weight") block.norm1 = std::move(value).value();
        else if (s == ".norm2.weight") block.norm2 = std::move(value).value();
        else if (s == ".scale1") block.scale1 = std::move(value).value();
        else block.scale2 = std::move(value).value();
      }
      decoder_.push_back(std::move(block));
    }
    return {};
  }

  void linear_rot(const ltx25::LinearWeights& w, std::span<const float> in, std::span<float> out) {
    if (w.rotation_group != 0) {
      if (rot_scratch_.size() != in.size()) rot_scratch_.resize(in.size());
      for (std::size_t base = 0; base < in.size(); base += w.rotation_group) {
        for (std::uint32_t r = 0; r < w.rotation_group; ++r) {
          double sum = 0.0;
          for (std::uint32_t c = 0; c < w.rotation_group; ++c) {
            sum += static_cast<double>(in[base + c]) *
                   static_cast<double>(hadamard_[static_cast<std::size_t>(c) * w.rotation_group + r]);
          }
          rot_scratch_[base + r] = static_cast<float>(sum);
        }
      }
      in = rot_scratch_;
    }
    linear(w, in, out);
  }

  Result<std::vector<std::uint8_t>> decode(std::span<const float> latent,
                                           std::uint32_t latent_frames,
                                           std::uint32_t latent_height,
                                           std::uint32_t latent_width,
                                           const std::function<bool()>& cancel) override {
    if (latent_frames == 0 || latent_height == 0 || latent_width == 0) {
      return make_error(Errc::InvalidArgument, "ph3 vae decode zero geometry");
    }
    const std::size_t latent_tokens = static_cast<std::size_t>(latent_frames) * latent_height * latent_width;
    if (latent.size() != latent_tokens * config_.latent_channels) {
      return make_error(Errc::InvalidArgument, "ph3 vae latent buffer has the wrong size");
    }
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae decode cancelled");

    const std::uint32_t out_t = latent_frames == 1 ? 17 : latent_frames;
    Volume encoded;
    encoded.c = config_.latent_channels;
    encoded.t = out_t;
    encoded.h = latent_height;
    encoded.w = latent_width;
    encoded.data.assign(static_cast<std::size_t>(out_t) * latent_tokens * config_.latent_channels, 0.0F);
    for (std::uint32_t repeat = 0; repeat < out_t; ++repeat) {
      for (std::uint32_t y = 0; y < latent_height; ++y) {
        for (std::uint32_t x = 0; x < latent_width; ++x) {
          const std::size_t i = static_cast<std::size_t>(y) * latent_width + x;
          for (std::uint32_t c = 0; c < config_.latent_channels; ++c) {
            const float value = latent[i * config_.latent_channels + c];
            encoded.at(c, repeat, y, x) = value * latent_std_[c] + latent_mean_[c];
          }
        }
      }
    }
    Volume conditioned = conv3d(encoded, post_quant_.weight, post_quant_.bias, config_.latent_channels, 1, 1, 1, 0, false, false);

    const std::uint32_t seq = out_t * latent_height * latent_width;
    const std::uint32_t total = seq + config_.register_tokens + 1;
    std::vector<float> hidden(static_cast<std::size_t>(total) * config_.dim, 0.0F);
    std::vector<float> token(config_.latent_channels);
    std::vector<float> projected(config_.dim);
    for (std::uint32_t token_index = 0; token_index < seq; ++token_index) {
      const std::uint32_t c = token_index % latent_width;
      const std::uint32_t y = (token_index / latent_width) % latent_height;
      const std::uint32_t t = token_index / (latent_width * latent_height);
      for (std::uint32_t ch = 0; ch < config_.latent_channels; ++ch) {
        token[ch] = conditioned.at(ch, t, y, c);
      }
      linear(x_embedder_, token, projected);
      std::memcpy(hidden.data() + static_cast<std::size_t>(token_index) * config_.dim, projected.data(),
                  config_.dim * sizeof(float));
    }
    std::memcpy(hidden.data() + static_cast<std::size_t>(seq) * config_.dim, registers_.data(),
                registers_.size() * sizeof(float));

    std::vector<float> cos;
    std::vector<float> sin;
    build_rotary(out_t, latent_height, latent_width, config_.register_tokens + 1, cos, sin);

    const std::uint32_t inner = config_.heads * config_.head_dim;
    std::vector<float> norm_buf(config_.dim);
    std::vector<float> qkv(3 * inner);
    std::vector<float> attn_out(inner);
    std::vector<float> branch(config_.dim);
    std::vector<float> branch2(config_.dim);
    std::vector<float> w1_out(decoder_[0].w1.out_features);
    std::vector<float> w2_out(config_.dim);

    for (std::uint32_t layer = 0; layer < decoder_.size(); ++layer) {
      const auto& block = decoder_[layer];
      if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae decode cancelled");
      std::vector<float> q(static_cast<std::size_t>(total) * inner);
      std::vector<float> k(static_cast<std::size_t>(total) * inner);
      std::vector<float> v(static_cast<std::size_t>(total) * inner);
      for (std::uint32_t s = 0; s < total; ++s) {
        float* row = hidden.data() + static_cast<std::size_t>(s) * config_.dim;
        rms_norm(std::span<const float>(row, config_.dim), block.norm1, config_.norm_eps, norm_buf);
        linear_rot(block.qkv, norm_buf, qkv);
        const std::uint32_t row_offset = s * inner;
        for (std::uint32_t head = 0; head < config_.heads; ++head) {
          const std::uint32_t base = head * config_.head_dim;
          for (std::uint32_t d = 0; d < config_.head_dim; ++d) {
            q[row_offset + base + d] = qkv[base + d];
            k[row_offset + base + d] = qkv[inner + base + d];
            v[row_offset + base + d] = qkv[2 * inner + base + d];
          }
          rms_norm(std::span<const float>(q.data() + row_offset + base, config_.head_dim), {}, config_.norm_eps,
                   std::span<float>(q.data() + row_offset + base, config_.head_dim));
          rms_norm(std::span<const float>(k.data() + row_offset + base, config_.head_dim), {}, config_.norm_eps,
                   std::span<float>(k.data() + row_offset + base, config_.head_dim));
          const std::uint32_t half = config_.rotary_dim / 2;
          const std::uint32_t rotary_offset = s * (config_.rotary_dim * 2);
          for (std::uint32_t d = 0; d < half; ++d) {
            const float a = q[row_offset + base + d];
            const float b = q[row_offset + base + d + half];
            q[row_offset + base + d] = a * cos[rotary_offset + d] - b * sin[rotary_offset + d];
            q[row_offset + base + d + half] =
                b * cos[rotary_offset + d + half] + a * sin[rotary_offset + d + half];
            const float ka = k[row_offset + base + d];
            const float kb = k[row_offset + base + d + half];
            k[row_offset + base + d] = ka * cos[rotary_offset + d] - kb * sin[rotary_offset + d];
            k[row_offset + base + d + half] =
                kb * cos[rotary_offset + d + half] + ka * sin[rotary_offset + d + half];
          }
        }
      }
      const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
      for (std::uint32_t s = 0; s < total; ++s) {
        std::fill(attn_out.begin(), attn_out.end(), 0.0F);
        for (std::uint32_t head = 0; head < config_.heads; ++head) {
          std::vector<float> scores(total);
          for (std::uint32_t j = 0; j < total; ++j) {
            const float* qh = q.data() + (static_cast<std::size_t>(s) * inner) + head * config_.head_dim;
            const float* kh = k.data() + (static_cast<std::size_t>(j) * inner) + head * config_.head_dim;
            double dot = 0.0;
            for (std::uint32_t d = 0; d < config_.head_dim; ++d) dot += static_cast<double>(qh[d]) * kh[d];
            scores[j] = static_cast<float>(dot * scale);
          }
          float max_score = scores[0];
          for (float value : scores) max_score = std::max(max_score, value);
          double total_weight = 0.0;
          for (float& value : scores) {
            value = std::exp(value - max_score);
            total_weight += value;
          }
          float* out_head = attn_out.data() + head * config_.head_dim;
          for (std::uint32_t j = 0; j < total; ++j) {
            const float* vh = v.data() + (static_cast<std::size_t>(j) * inner) + head * config_.head_dim;
            const float weight = scores[j] / static_cast<float>(total_weight);
            for (std::uint32_t d = 0; d < config_.head_dim; ++d) out_head[d] += weight * vh[d];
          }
        }
        linear_rot(block.out, attn_out, branch);
        float* hrow = hidden.data() + static_cast<std::size_t>(s) * config_.dim;
        for (std::uint32_t d = 0; d < config_.dim; ++d) hrow[d] += branch[d] * block.scale1[d];
        rms_norm(std::span<const float>(hrow, config_.dim), block.norm2, config_.norm_eps, norm_buf);
        linear_rot(block.w1, norm_buf, w1_out);
        for (std::uint32_t i = 0; i < config_.ffn_inner; ++i) w1_out[i] = silu(w1_out[i]) * w1_out[i + config_.ffn_inner];
        linear_rot(block.w2, std::span<const float>(w1_out.data(), config_.ffn_inner), w2_out);
        for (std::uint32_t d = 0; d < config_.dim; ++d) hrow[d] += w2_out[d] * block.scale2[d];
      }
    }

    std::vector<float> pixels(static_cast<std::size_t>(3) * out_t * (latent_height * config_.patch_size) *
                              (latent_width * config_.patch_size));
    const std::uint32_t out_h = latent_height * config_.patch_size;
    const std::uint32_t out_w = latent_width * config_.patch_size;
    std::vector<float> layer_norm_out(config_.dim);
    std::vector<float> proj(config_.patch_size * config_.patch_size * 3);
    for (std::uint32_t s = 0; s < seq; ++s) {
      float* row = hidden.data() + static_cast<std::size_t>(s) * config_.dim;
      double mean = 0.0;
      double sum_sq = 0.0;
      for (std::uint32_t d = 0; d < config_.dim; ++d) {
        mean += row[d];
        sum_sq += static_cast<double>(row[d]) * row[d];
      }
      mean /= config_.dim;
      const double var = sum_sq / config_.dim - mean * mean;
      const float inv = static_cast<float>(1.0 / std::sqrt(var + config_.norm_eps));
      for (std::uint32_t d = 0; d < config_.dim; ++d) {
        layer_norm_out[d] = (row[d] - static_cast<float>(mean)) * inv * norm_out_weight_[d] + norm_out_bias_[d];
      }
      linear(proj_out_, layer_norm_out, proj);
      const std::uint32_t t = s / (latent_height * latent_width);
      const std::uint32_t y = (s / latent_width) % latent_height;
      const std::uint32_t x = s % latent_width;
      for (std::uint32_t p = 0; p < config_.patch_size; ++p) {
        for (std::uint32_t q = 0; q < config_.patch_size; ++q) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            const std::size_t pi = (((static_cast<std::size_t>(c) * out_t + t) * out_h + y * config_.patch_size + p) *
                                        out_w +
                                    x * config_.patch_size + q);
            pixels[pi] = proj[(c * config_.patch_size + p) * config_.patch_size + q];
          }
        }
      }
    }

    std::vector<std::uint8_t> rgb(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      const std::uint32_t c = static_cast<std::uint32_t>(i / (static_cast<std::size_t>(out_t) * out_h * out_w));
      float value = pixels[i] * kImageStd[c] + kImageMean[c];
      value = std::min(1.0F, std::max(0.0F, value));
      rgb[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
    }
    if (latent_frames == 1) {
      std::vector<std::uint8_t> still(static_cast<std::size_t>(3) * out_h * out_w);
      for (std::uint32_t c = 0; c < 3; ++c) {
        for (std::uint32_t y = 0; y < out_h; ++y) {
          for (std::uint32_t x = 0; x < out_w; ++x) {
            still[(static_cast<std::size_t>(c) * out_h + y) * out_w + x] =
                rgb[(static_cast<std::size_t>(c) * out_t + 0) * out_h * out_w + y * out_w + x];
          }
        }
      }
      return still;
    }
    return rgb;
  }

  Result<std::vector<float>> encode(std::span<const float> rgb,
                                    std::uint32_t frames,
                                    std::uint32_t height,
                                    std::uint32_t width,
                                    const std::function<bool()>& cancel) override {
    if (frames == 0 || height == 0 || width == 0) return make_error(Errc::InvalidArgument, "ph3 vae encode zero geometry");
    if (rgb.size() != static_cast<std::size_t>(frames) * height * width * 3) {
      return make_error(Errc::InvalidArgument, "ph3 vae rgb buffer has the wrong size");
    }
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae encode cancelled");
    if (!encoder_ready_) {
      auto status = init_encoder();
      if (!status) return std::move(status).take_error();
    }
    Volume input;
    input.c = 3;
    input.t = frames;
    input.h = height;
    input.w = width;
    input.data.assign(rgb.size(), 0.0F);
    for (std::uint32_t t = 0; t < frames; ++t) {
      for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float pixel = (rgb[((static_cast<std::size_t>(t) * height + y) * width + x) * 3 + c] + 1.0F) * 0.5F;
            input.at(c, t, y, x) = (pixel - kImageMean[c]) / kImageStd[c];
          }
        }
      }
    }
    Volume volume = conv3d(input, conv_in_.weight, conv_in_.bias, 128, 3, 1, 1, 2, true, false);
    for (std::uint32_t level = 0; level < 6; ++level) {
      for (const auto& block : down_[level].blocks) {
        group_norm_silu(volume, block.norm1_weight, block.norm1_bias, 32, 1e-6F);
        Volume first = conv3d(volume, block.conv1.weight, block.conv1.bias, static_cast<std::uint32_t>(block.conv1.bias.size()), 3, 1, 1, 2, true, false);
        Volume residual = volume;
        if (block.has_shortcut) {
          residual = conv3d(residual, block.shortcut.weight, block.shortcut.bias, static_cast<std::uint32_t>(block.shortcut.bias.size()), 1, 1, 1, 0, false, false);
        }
        group_norm_silu(first, block.norm2_weight, block.norm2_bias, 32, 1e-6F);
        Volume second = conv3d(first, block.conv2.weight, block.conv2.bias, static_cast<std::uint32_t>(block.conv2.bias.size()), 3, 1, 1, 2, true, false);
        for (std::size_t i = 0; i < second.data.size(); ++i) second.data[i] += residual.data[i];
        volume = std::move(second);
      }
      if (down_[level].has_downsample && level < 4) {
        volume = conv3d(volume, down_[level].downsample.weight, down_[level].downsample.bias,
                        static_cast<std::uint32_t>(down_[level].downsample.bias.size()), 3, 1, 2, 2, true, true);
      }
    }
    group_norm_silu(volume, norm_out_weight_encoder_, norm_out_bias_encoder_, 32, 1e-6F);
    Volume moments = conv3d(volume, conv_out_.weight, conv_out_.bias, 48, 3, 1, 1, 2, true, false);
    moments = conv3d(moments, quant_conv_.weight, quant_conv_.bias, 48, 1, 1, 1, 0, false, false);
    const std::size_t count = static_cast<std::size_t>(24) * moments.t * moments.h * moments.w;
    std::vector<float> latent(count);
    for (std::uint32_t t = 0; t < moments.t; ++t) {
      for (std::uint32_t y = 0; y < moments.h; ++y) {
        for (std::uint32_t x = 0; x < moments.w; ++x) {
          for (std::uint32_t c = 0; c < 24; ++c) {
            const float mean = moments.at(c, t, y, x);
            const float logvar = std::clamp(moments.at(c + 24, t, y, x), -30.0F, 20.0F);
            const float value = mean;
            (void)logvar;
            latent[(static_cast<std::size_t>(t) * moments.h * moments.w + y * moments.w + x) * 24 + c] =
                (value - latent_mean_[c]) / latent_std_[c];
          }
        }
      }
    }
    return latent;
  }

  Result<void> init_encoder() {
    auto load_conv = [&](const std::string& stem, ConvLayer& target) -> Result<void> {
      auto weight = read_float_tensor(*file_, stem + ".weight");
      auto bias = read_float_tensor(*file_, stem + ".bias");
      if (!weight || !bias) return make_error(Errc::NotFound, "encoder tensor missing: " + stem);
      target.weight = std::move(weight).value();
      target.bias = std::move(bias).value();
      return {};
    };
    auto load_norm = [&](const std::string& stem, std::vector<float>& w, std::vector<float>& b) -> Result<void> {
      auto weight = read_float_tensor(*file_, stem + ".weight");
      auto bias = read_float_tensor(*file_, stem + ".bias");
      if (!weight || !bias) return make_error(Errc::NotFound, "encoder norm missing: " + stem);
      w = std::move(weight).value();
      b = std::move(bias).value();
      return {};
    };
    if (auto status = load_conv("encoder.conv_in", conv_in_); !status) return std::move(status).take_error();
    if (auto status = load_conv("encoder.conv_out", conv_out_); !status) return std::move(status).take_error();
    if (auto status = load_conv("quant_conv", quant_conv_); !status) return std::move(status).take_error();
    if (auto status = load_norm("encoder.norm_out", norm_out_weight_encoder_, norm_out_bias_encoder_); !status) {
      return std::move(status).take_error();
    }
    down_.resize(6);
    const std::uint32_t channels[6] = {128, 256, 256, 512, 512, 1024};
    for (std::uint32_t level = 0; level < 6; ++level) {
      const std::uint32_t in_channels = level == 0 ? 128 : channels[level - 1];
      down_[level].blocks.resize(2);
      for (std::uint32_t block_index = 0; block_index < 2; ++block_index) {
        const std::string prefix = "encoder.down." + std::to_string(level) + ".block." + std::to_string(block_index);
        auto& block = down_[level].blocks[block_index];
        if (auto status = load_norm(prefix + ".norm1", block.norm1_weight, block.norm1_bias); !status) return std::move(status).take_error();
        if (auto status = load_conv(prefix + ".conv1", block.conv1); !status) return std::move(status).take_error();
        if (auto status = load_norm(prefix + ".norm2", block.norm2_weight, block.norm2_bias); !status) return std::move(status).take_error();
        if (auto status = load_conv(prefix + ".conv2", block.conv2); !status) return std::move(status).take_error();
        if (in_channels != channels[level]) {
          block.has_shortcut = true;
          if (auto status = load_conv(prefix + ".nin_shortcut", block.shortcut); !status) return std::move(status).take_error();
        }
      }
      if (level < 4) {
        down_[level].has_downsample = true;
        if (auto status = load_conv("encoder.down." + std::to_string(level) + ".downsample.conv", down_[level].downsample);
            !status) {
          return std::move(status).take_error();
        }
      }
    }
    encoder_ready_ = true;
    return {};
  }

  void build_rotary(std::uint32_t frames, std::uint32_t height, std::uint32_t width, std::uint32_t suffix,
                    std::vector<float>& cos, std::vector<float>& sin) {
    const std::uint32_t seq = frames * height * width;
    const std::uint32_t total = seq + suffix;
    const std::uint32_t dim = config_.rotary_dim * 2;
    cos.assign(static_cast<std::size_t>(total) * dim, 0.0F);
    sin.assign(static_cast<std::size_t>(total) * dim, 0.0F);
    for (std::uint32_t s = 0; s < seq; ++s) {
      const double s_f = static_cast<double>(s);
      const double p[3] = {
          2.0 * ((s_f / static_cast<double>(height * width) + 0.5) / frames) - 1.0,
          2.0 * ((std::fmod(s_f / width, static_cast<double>(height)) + 0.5) / height) - 1.0,
          2.0 * ((std::fmod(s_f, static_cast<double>(width)) + 0.5) / width) - 1.0,
      };
      for (std::uint32_t i = 0; i < config_.rotary_dim; ++i) {
        const double inv = 1.0 / std::pow(config_.rope_theta, static_cast<double>(2 * i) / config_.rotary_dim);
        const double angle = 2.0 * 3.14159265358979323846 * p[i % 3] * inv;
        const std::size_t base = static_cast<std::size_t>(s) * dim + i;
        cos[base] = static_cast<float>(std::cos(angle));
        sin[base] = static_cast<float>(std::sin(angle));
        cos[base + config_.rotary_dim] = cos[base];
        sin[base + config_.rotary_dim] = sin[base];
      }
      for (std::uint32_t i = config_.rotary_dim * 2; i < dim; ++i) {
        cos[static_cast<std::size_t>(s) * dim + i] = 1.0F;
      }
    }
    for (std::uint32_t s = seq; s < total; ++s) {
      for (std::uint32_t i = 0; i < dim; ++i) cos[static_cast<std::size_t>(s) * dim + i] = 1.0F;
    }
  }

  Ph3VaeConfig config_;
  std::shared_ptr<const SafetensorsFile> file_;
  std::vector<float> latent_mean_;
  std::vector<float> latent_std_;
  std::vector<float> hadamard_;
  std::vector<float> rot_scratch_;
  ConvLayer post_quant_;
  ltx25::LinearWeights x_embedder_;
  ltx25::LinearWeights proj_out_;
  std::vector<float> registers_;
  std::vector<float> norm_out_weight_;
  std::vector<float> norm_out_bias_;
  std::vector<VaeDecoderBlock> decoder_;
  bool encoder_ready_{false};
  ConvLayer conv_in_;
  ConvLayer conv_out_;
  ConvLayer quant_conv_;
  std::vector<float> norm_out_weight_encoder_;
  std::vector<float> norm_out_bias_encoder_;
  std::vector<DownBlock> down_;
};

}  // namespace

Result<std::unique_ptr<Ph3VideoVae>> Ph3VideoVae::load(const std::filesystem::path& checkpoint_path,
                                                       const std::function<bool()>& cancel) {
  auto opened = SafetensorsFile::open(checkpoint_path);
  if (!opened) return make_error(Errc::NotFound, "cannot open " + checkpoint_path.string());
  auto file = std::make_shared<SafetensorsFile>(std::move(opened).value());
  auto impl = std::make_unique<Ph3VideoVaeImpl>(file);
  if (auto status = impl->init(cancel); !status) return std::move(status).take_error();
  return std::unique_ptr<Ph3VideoVae>(std::move(impl));
}

}  // namespace zethus::core::ph3
