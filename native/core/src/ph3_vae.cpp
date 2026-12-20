#include "zethus/core/ph3_vae.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <system_error>
#include <vector>

#include "ltx25_device.hpp"
#include "ltx25_parallel.hpp"
#include "ltx25_stage_ops.hpp"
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
  } else if (info->dtype == DType::F16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(bytes->data());
    for (std::size_t i = 0; i < count; ++i) out[i] = f16_to_f32(src[i]);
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

void regroup_qkv(ltx25::LinearWeights& w, std::uint32_t heads) {
  const std::uint32_t kHeads = heads;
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
  // One output channel per range: each accumulator's order is the single thread's, so the bytes do not depend on the workers.
  const unsigned workers = ltx25::detail::worker_count(static_cast<std::uint64_t>(out_channels) * out.t * out.h * out.w);
  const auto compute = [&](std::size_t begin, std::size_t end) {
    for (std::size_t oc = begin; oc < end; ++oc) {
      for (std::uint32_t t = 0; t < out.t; ++t) {
        for (std::uint32_t y = 0; y < out.h; ++y) {
          for (std::uint32_t x = 0; x < out.w; ++x) {
            double sum = bias.empty() ? 0.0 : static_cast<double>(bias[oc]);
            const std::size_t base = oc * input.c * kernel_t * kernel_t * kernel_t;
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
            out.at(static_cast<std::uint32_t>(oc), t, y, x) = static_cast<float>(sum);
          }
        }
      }
    }
  };
  ltx25::detail::parallel_ranges(out_channels, workers, compute);
  return out;
}

void group_norm_silu(Volume& volume, const std::vector<float>& weight, const std::vector<float>& bias,
                     std::uint32_t groups, float eps) {
  const std::uint32_t per_group = volume.c / groups;
  const std::size_t spatial = static_cast<std::size_t>(volume.h) * volume.w;
  // One (frame, group) pair per range: each pair reads and writes only its own channels.
  const std::size_t pairs = static_cast<std::size_t>(volume.t) * groups;
  const unsigned workers = ltx25::detail::worker_count(pairs * per_group * spatial);
  const auto compute = [&](std::size_t begin, std::size_t end) {
    for (std::size_t pair = begin; pair < end; ++pair) {
      const std::uint32_t t = static_cast<std::uint32_t>(pair / groups);
      const std::uint32_t g = static_cast<std::uint32_t>(pair % groups);
      double sum = 0.0;
      double sum_sq = 0.0;
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const std::uint32_t cc = g * per_group + c;
        for (std::size_t i = 0; i < spatial; ++i) {
          const float value = volume.at(cc, t, static_cast<std::uint32_t>(i / volume.w), static_cast<std::uint32_t>(i % volume.w));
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
        for (std::size_t i = 0; i < spatial; ++i) {
          const std::uint32_t y = static_cast<std::uint32_t>(i / volume.w);
          const std::uint32_t x = static_cast<std::uint32_t>(i % volume.w);
          float value = (volume.at(cc, t, y, x) - static_cast<float>(mean)) * inv;
          value = value * weight[cc] + bias[cc];
          volume.at(cc, t, y, x) = silu(value);
        }
      }
    }
  };
  ltx25::detail::parallel_ranges(pairs, workers, compute);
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
  explicit Ph3VideoVaeImpl(std::shared_ptr<const SafetensorsFile> file, host::Context* context) : file_(std::move(file)), ctx_(context) {}

  Result<void> init(const std::function<bool()>& cancel) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae load cancelled");
    auto hadamard = ltx25::regular_hadamard(256);
    if (!hadamard) return std::move(hadamard).take_error();
    hadamard_ = std::move(hadamard).value();
    auto x_embedder = ltx25::read_linear(*file_, "decoder.x_embedder");
    auto proj_out = ltx25::read_linear(*file_, "decoder.proj_out");
    if (!x_embedder || !proj_out) return make_error(Errc::NotFound, "VAE decoder projections missing");
    x_embedder_ = std::move(x_embedder).value();
    proj_out_ = std::move(proj_out).value();

    // Detect the decoder geometry from the weights: the P-H3 VAE is 2048-wide / 32 heads / 36 blocks / 3D rope,
    // the MiniMax-H3-Image VAE is 1024-wide / 16 heads / 24 blocks / 2D rope. head_dim is 64 for both.
    config_.dim = x_embedder_.out_features;
    config_.head_dim = 64;
    {
      auto qkv0 = ltx25::read_linear(*file_, "decoder.transformer_blocks.0.attn.to_qkv");
      auto w10 = ltx25::read_linear(*file_, "decoder.transformer_blocks.0.ff.w1");
      if (!qkv0 || !w10) return make_error(Errc::NotFound, "VAE decoder block 0 missing");
      config_.heads = qkv0.value().out_features / 3 / config_.head_dim;
      config_.ffn_inner = w10.value().out_features / 2;
      config_.rope_dims = (config_.dim == 1024) ? 2 : 3;
      config_.rotary_dim = config_.head_dim * 3 / 4;  // rope_dim_ratio 0.75: 48 for 64-wide heads (both VAEs)
      if (config_.rope_dims == 2) config_.rotary_dim = config_.head_dim / 2;  // 2D rope covers half the head (32)
      std::uint32_t count = 0;
      while (file_->index().find("decoder.transformer_blocks." + std::to_string(count) + ".attn.to_qkv.weight") != nullptr) ++count;
      config_.layers = count;
    }

    auto mean = ltx25::read_vector(*file_, "latents_mean");
    auto stddev = ltx25::read_vector(*file_, "latents_std");
    if (mean && stddev) {
      latent_mean_ = std::move(mean).value();
      latent_std_ = std::move(stddev).value();
    } else {
      // the image VAE file omits them; the H3 latent normalization is the same shared constant
      latent_mean_ = {0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
                      -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
                      -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
                      -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
                      -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
                      -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f};
      latent_std_ = {1.222377419471741f, 1.276726365089417f, 1.683177471160889f, 1.754945516586304f,
                     1.563621640205383f, 2.194143533706665f, 0.965313792228699f, 1.056988596916199f,
                     0.841948926448822f, 0.772995293140411f, 1.895593762397766f, 0.946841835975647f,
                     0.799680948257446f, 0.449889004230499f, 0.719739973545075f, 0.693629324436188f,
                     2.961095094680786f, 2.769419908523560f, 3.049618482589722f, 2.108805418014527f,
                     3.276226282119751f, 3.162735700607300f, 2.281681299209595f, 2.612784385681153f};
    }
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
      regroup_qkv(block.qkv, config_.heads);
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

  void linear_rot(const ltx25::LinearWeights& w, std::span<const float> in, std::span<float> out, std::span<float> rot_scratch) {
    if (w.rotation_group != 0) {
      for (std::size_t base = 0; base < in.size(); base += w.rotation_group) {
        for (std::uint32_t r = 0; r < w.rotation_group; ++r) {
          double sum = 0.0;
          for (std::uint32_t c = 0; c < w.rotation_group; ++c) {
            sum += static_cast<double>(in[base + c]) *
                   static_cast<double>(hadamard_[static_cast<std::size_t>(c) * w.rotation_group + r]);
          }
          rot_scratch[base + r] = static_cast<float>(sum);
        }
      }
      in = rot_scratch.first(in.size());
    }
    linear(w, in, out);
  }

  // ----------------------------------------------------------------------------------------------- the device decode
  //
  // The same arithmetic as the host path, run on the GPU through the LTX 2.5 stage operations. Every linear's
  // checkpoint weight carries the ConvRot rotation; rotate_into applies it to an activation once (the stage's own
  // group matrix, one batched product over the 256-wide groups), and the part products of the fused qkv and w1
  // weights read the rotated rows directly. q and k's per-head RMS norm and the VAE's per-channel split-half rope
  // follow the H3 block's exchange-matrix composition (h3_block.cpp's apply_rope): t = t * cos + (t . swap) * sin,
  // with the tables expanded to every head's channels. The attention is the dense definition: heads split, float32
  // scores, softmax (its probabilities emitted in bf16 through ZETHUS_SOFTMAX_OUTPUT_AUX, the H3 block's narrow
  // path), the values product, heads merge. The reference blocks' per-channel scales (scale1/scale2) fold into the
  // rows of the out-projection and second FFN weights at upload, so both residuals are plain adds; the final
  // LayerNorm is the centered rows' RMS norm (x - mean = x . (I - 1/dim)) with its bias folded into proj_out. The
  // still's seventeen repetitions of the latent decode in the reference's spatial tiles (16 latent cells, 4 of
  // overlap) with linear cross-fade, and temporal frame 0 is kept, exactly as the host path does.
  struct DeviceWeights {
    std::vector<ltx25::detail::LinearDevice> qkv, out, w1, w2;
    std::vector<host::Buffer> norm1, norm2;
    std::optional<ltx25::detail::LinearDevice> embedder;  // post_quant_conv composed into x_embedder
    std::optional<ltx25::detail::LinearDevice> proj_out;  // the final LayerNorm's bias folded in
    std::optional<host::Buffer> norm_out_weight;          // [dim], float32
    std::optional<host::Buffer> center;                   // [dim, dim] bf16: x - mean = x . (I - 1/dim)
    std::optional<host::Buffer> swap;                     // [head_dim, head_dim] bf16: the rope half-exchange
    std::optional<host::Buffer> suffix;                   // [register_tokens + 1, dim] bf16: registers and the zero row
  };
  struct DeviceScratch {
    std::optional<host::Buffer> hidden, normed, rot, q, k, v, qh, kh, vh, ctxh, ctx, branch, g, u, out, sw, cos_ext, sin_ext, probs, scores;
    std::optional<host::Buffer> cells, suffix_ones;  // [tokens, latent_channels]; [register_tokens + 1, dim] of ones
    std::uint64_t tokens{0};
  };
  host::Context* ctx_{nullptr};
  std::optional<DeviceWeights> device_;
  DeviceScratch scratch_;
  std::unique_ptr<ltx25::detail::StageOps> ops_;

  static constexpr DType kVaeAct = DType::BF16;
  static constexpr std::uint64_t kActBytes = 2;  // bf16

  Status init_device() {
    if (device_) return {};
    if (ctx_ == nullptr) return make_error(Errc::Internal, "the PH3 VAE device decode needs a context");
    const std::uint32_t D = config_.dim;
    ops_ = std::make_unique<ltx25::detail::StageOps>(*ctx_, kVaeAct, ltx25::BlockOptions{}, config_.heads, config_.head_dim,
                                                     config_.norm_eps, "PH3 VAE decoder");
    if (Status s = ops_->ensure_hadamard(256); !s.ok()) return s;
    if (ops_->hadamard.find(256) == ops_->hadamard.end()) {
      return make_error(Errc::Internal, "the stage holds no 256-wide Hadamard for the VAE's ConvRot groups");
    }
    DeviceWeights weights;

    // post_quant_conv (a 1x1x1 conv over the latent channels) composed with x_embedder: one [dim, channels] layer.
    {
      const std::uint32_t C = config_.latent_channels;
      ltx25::LinearWeights folded;
      folded.out_features = x_embedder_.out_features;
      folded.in_features = C;
      folded.rotation_group = 0;
      folded.weight.assign(static_cast<std::size_t>(folded.out_features) * C, 0.0F);
      folded.bias.assign(folded.out_features, 0.0F);
      for (std::uint32_t o = 0; o < folded.out_features; ++o) {
        double bias = x_embedder_.bias.empty() ? 0.0 : x_embedder_.bias[o];
        for (std::uint32_t c = 0; c < C; ++c) {
          bias += static_cast<double>(x_embedder_.weight[static_cast<std::size_t>(o) * C + c]) * post_quant_.bias[c];
        }
        folded.bias[o] = static_cast<float>(bias);
        for (std::uint32_t i = 0; i < C; ++i) {
          double acc = 0.0;
          for (std::uint32_t c = 0; c < C; ++c) {
            acc += static_cast<double>(x_embedder_.weight[static_cast<std::size_t>(o) * C + c]) *
                   post_quant_.weight[static_cast<std::size_t>(c) * C + i];
          }
          folded.weight[static_cast<std::size_t>(o) * C + i] = static_cast<float>(acc);
        }
      }
      Result<ltx25::detail::LinearDevice> made = ops_->upload_layer("PH3 VAE x_embedder", folded, folded.out_features, C);
      if (!made) return std::move(made).take_error();
      weights.embedder.emplace(std::move(made).value());
    }
    // the final LayerNorm's bias folds into proj_out's: W.(h + b) = W.h + W.b
    {
      ltx25::LinearWeights proj = proj_out_;
      for (std::uint32_t o = 0; o < proj.out_features; ++o) {
        double bias = proj.bias.empty() ? 0.0 : proj.bias[o];
        for (std::uint32_t d = 0; d < proj.in_features; ++d) {
          bias += static_cast<double>(proj.weight[static_cast<std::size_t>(o) * proj.in_features + d]) * norm_out_bias_[d];
        }
        proj.bias.assign(proj.out_features, 0.0F);
        proj.bias[o] = static_cast<float>(bias);
      }
      Result<ltx25::detail::LinearDevice> made = ops_->upload_layer("PH3 VAE proj_out", proj, proj.out_features, proj.in_features);
      if (!made) return std::move(made).take_error();
      weights.proj_out.emplace(std::move(made).value());
      Result<host::Buffer> weight = ops_->upload_new(ltx25::detail::kAux, norm_out_weight_);
      if (!weight) return std::move(weight).take_error();
      weights.norm_out_weight.emplace(std::move(weight).value());
    }
    {
      std::vector<float> center(static_cast<std::size_t>(D) * D);
      for (std::uint32_t i = 0; i < D; ++i) {
        for (std::uint32_t j = 0; j < D; ++j) center[static_cast<std::size_t>(i) * D + j] = (i == j ? 1.0F : 0.0F) - 1.0F / D;
      }
      Result<host::Buffer> made = ops_->upload_new(kVaeAct, center);
      if (!made) return std::move(made).take_error();
      weights.center.emplace(std::move(made).value());
    }
    {
      const std::uint32_t d = config_.head_dim, pairs = config_.rotary_dim / 2;
      std::vector<float> swap(static_cast<std::size_t>(d) * d, 0.0F);
      for (std::uint32_t i = 0; i < pairs; ++i) {
        // split-half exchange: ch(i) receives -ch(i+half), ch(i+half) receives ch(i)
        swap[static_cast<std::size_t>(i + pairs) * d + i] = -1.0F;
        swap[static_cast<std::size_t>(i) * d + (i + pairs)] = 1.0F;
      }
      Result<host::Buffer> made = ops_->upload_new(kVaeAct, swap);
      if (!made) return std::move(made).take_error();
      weights.swap.emplace(std::move(made).value());
    }
    {
      std::vector<float> suffix(registers_);
      suffix.resize(static_cast<std::size_t>(config_.register_tokens + 1) * D, 0.0F);
      Result<host::Buffer> made = ops_->upload_new(kVaeAct, suffix);
      if (!made) return std::move(made).take_error();
      weights.suffix.emplace(std::move(made).value());
    }

    weights.qkv.reserve(decoder_.size());
    weights.out.reserve(decoder_.size());
    weights.w1.reserve(decoder_.size());
    weights.w2.reserve(decoder_.size());
    weights.norm1.reserve(decoder_.size());
    weights.norm2.reserve(decoder_.size());
    for (std::size_t layer = 0; layer < decoder_.size(); ++layer) {
      const VaeDecoderBlock& block = decoder_[layer];
      const std::string what = "PH3 VAE block " + std::to_string(layer);
      const auto upload_scaled = [&](const ltx25::LinearWeights& base, const std::vector<float>& scale,
                                     const char* name) -> Result<ltx25::detail::LinearDevice> {
        ltx25::LinearWeights scaled = base;
        for (std::uint32_t r = 0; r < scaled.out_features; ++r) {
          const float factor = scale[r];
          if (!scaled.bias.empty()) scaled.bias[r] *= factor;
          for (std::uint32_t c = 0; c < scaled.in_features; ++c) {
            scaled.weight[static_cast<std::size_t>(r) * scaled.in_features + c] *= factor;
          }
        }
        return ops_->upload_layer(what + " " + name, scaled, scaled.out_features, scaled.in_features);
      };
      {
        Result<ltx25::detail::LinearDevice> made = ops_->upload_layer(what + " qkv", block.qkv, block.qkv.out_features, block.qkv.in_features);
        if (!made) return std::move(made).take_error();
        weights.qkv.push_back(std::move(made).value());
      }
      {
        Result<ltx25::detail::LinearDevice> made = upload_scaled(block.out, block.scale1, "out");
        if (!made) return std::move(made).take_error();
        weights.out.push_back(std::move(made).value());
      }
      {
        Result<ltx25::detail::LinearDevice> made = ops_->upload_layer(what + " w1", block.w1, block.w1.out_features, block.w1.in_features);
        if (!made) return std::move(made).take_error();
        weights.w1.push_back(std::move(made).value());
      }
      {
        Result<ltx25::detail::LinearDevice> made = upload_scaled(block.w2, block.scale2, "w2");
        if (!made) return std::move(made).take_error();
        weights.w2.push_back(std::move(made).value());
      }
      {
        Result<host::Buffer> n1 = ops_->upload_new(ltx25::detail::kAux, block.norm1);
        if (!n1) return std::move(n1).take_error();
        weights.norm1.push_back(std::move(n1).value());
        Result<host::Buffer> n2 = ops_->upload_new(ltx25::detail::kAux, block.norm2);
        if (!n2) return std::move(n2).take_error();
        weights.norm2.push_back(std::move(n2).value());
      }
    }
    if (Status s = ctx_->synchronize(); !s.ok()) return s;
    device_.emplace(std::move(weights));
    return {};
  }

  Status ensure_scratch(std::uint64_t tokens) {
    if (scratch_.tokens == tokens) return {};
    if (scratch_.tokens != 0) {
      if (Status s = ctx_->synchronize(); !s.ok()) return s;  // queued work may still read the buffers about to go
    }
    const std::uint32_t D = config_.dim;
    const std::uint32_t in = config_.heads * config_.head_dim;
    const std::uint32_t F = config_.ffn_inner;
    const std::uint64_t score_rows =
        std::min<std::uint64_t>(tokens == 0 ? 1 : tokens, std::max<std::uint64_t>(1, (std::uint64_t{32} << 20) / (tokens * sizeof(float))));
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {
        {&scratch_.hidden, tokens * D * kActBytes},   {&scratch_.normed, tokens * D * kActBytes},
        {&scratch_.rot, tokens * std::max<std::uint64_t>(std::max(D, in), F) * kActBytes}, {&scratch_.q, tokens * in * kActBytes},
        {&scratch_.k, tokens * in * kActBytes},       {&scratch_.v, tokens * in * kActBytes},
        {&scratch_.qh, static_cast<std::uint64_t>(config_.heads) * tokens * config_.head_dim * kActBytes},
        {&scratch_.kh, static_cast<std::uint64_t>(config_.heads) * tokens * config_.head_dim * kActBytes},
        {&scratch_.vh, static_cast<std::uint64_t>(config_.heads) * tokens * config_.head_dim * kActBytes},
        {&scratch_.ctxh, static_cast<std::uint64_t>(config_.heads) * tokens * config_.head_dim * kActBytes},
        {&scratch_.ctx, tokens * in * kActBytes},     {&scratch_.branch, tokens * D * kActBytes},
        {&scratch_.g, tokens * F * kActBytes},        {&scratch_.u, tokens * F * kActBytes},
        {&scratch_.out, tokens * std::max<std::uint64_t>(D * kActBytes, 3 * config_.patch_size * config_.patch_size * sizeof(float))},
        {&scratch_.sw, tokens * in * kActBytes},
        {&scratch_.cos_ext, tokens * in * kActBytes}, {&scratch_.sin_ext, tokens * in * kActBytes},
        {&scratch_.probs, static_cast<std::uint64_t>(config_.heads) * score_rows * tokens * kActBytes},
        {&scratch_.scores, static_cast<std::uint64_t>(config_.heads) * score_rows * tokens * sizeof(float)},
        {&scratch_.cells, tokens * config_.latent_channels * kActBytes},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx_->allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    if (scratch_.suffix_ones) {
      if (Status s = ctx_->synchronize(); !s.ok()) return s;
    }
    {
      std::vector<float> ones(static_cast<std::size_t>(config_.register_tokens + 1) * D, 1.0F);
      Result<host::Buffer> made = ops_->upload_new(kVaeAct, ones);
      if (!made) return std::move(made).take_error();
      scratch_.suffix_ones.emplace(std::move(made).value());
    }
    if (Status s = ops_->ensure_rot(tokens * D); !s.ok()) return s;
    scratch_.tokens = tokens;
    return {};
  }

  // dst = the ConvRot rotation of src: one product against the block-diagonal Hadamard of the width (the same
  // matrix the stage holds per 256-wide group, copied along the diagonal; a batch of column slices is not a shape
  // the GEMM runner takes).
  Status rotate_into(const host::Buffer& src, const host::Buffer& dst, std::uint64_t tokens, std::uint32_t cols) {
    const auto found = rotation_matrices_.find(cols);
    if (found == rotation_matrices_.end()) {
      const host::Buffer& group = ops_->hadamard.at(256);
      if (Status s = ctx_->synchronize(); !s.ok()) return s;  // the group's values are read back below
      std::vector<std::byte> raw(static_cast<std::size_t>(256) * 256 * kActBytes);
      if (Status s = ctx_->download(group, 0, std::span<std::byte>(raw.data(), raw.size())); !s.ok()) return s;
      const std::vector<float> block = ltx25::detail::decode(kVaeAct, raw);
      std::vector<float> full(static_cast<std::size_t>(cols) * cols, 0.0F);
      for (std::uint32_t g = 0; g < cols / 256; ++g) {
        for (std::uint32_t i = 0; i < 256; ++i) {
          for (std::uint32_t j = 0; j < 256; ++j) {
            full[static_cast<std::size_t>(g * 256 + i) * cols + g * 256 + j] = block[static_cast<std::size_t>(i) * 256 + j];
          }
        }
      }
      Result<host::Buffer> made = ops_->upload_new(kVaeAct, full);
      if (!made) return std::move(made).take_error();
      rotation_matrices_.emplace(cols, std::move(made).value());
    }
    ltx25::detail::GemmShape g;
    g.m = static_cast<std::int64_t>(tokens);
    g.n = cols;
    g.k = cols;
    g.trans_b = false;
    g.a = g.b = g.c = kVaeAct;
    g.lda = g.ldb = g.ldc = static_cast<std::int64_t>(cols);
    return ops_->gemm(g, {&src, 0}, {&rotation_matrices_.at(cols), 0}, {&dst, 0});
  }
  std::map<std::uint32_t, host::Buffer> rotation_matrices_;

  // One row block of a fused (qkv or gate+up) weight: out = input . weight[part * rows, :]^T.
  Status linear_part(const ltx25::detail::LinearDevice& layer, const host::Buffer& input, std::uint64_t tokens,
                     std::uint32_t part_rows, std::uint32_t part, const host::Buffer& dst) {
    ltx25::detail::GemmShape g;
    g.m = static_cast<std::int64_t>(tokens);
    g.n = static_cast<std::int64_t>(part_rows);
    g.k = static_cast<std::int64_t>(layer.in);
    g.trans_b = true;
    g.a = g.b = g.c = kVaeAct;
    g.lda = g.ldb = static_cast<std::int64_t>(layer.in);
    g.ldc = static_cast<std::int64_t>(part_rows);
    return ops_->gemm(g, {&input, 0}, {&layer.weight, static_cast<std::uint64_t>(part) * part_rows * layer.in * kActBytes}, {&dst, 0});
  }

  Status norm_into(const host::Buffer& src, const host::Buffer& dst, std::uint64_t rows, std::uint32_t cols,
                   const host::Buffer* weight) {
    zethus_op_desc d = ops_->op_desc(ZETHUS_OP_ROW_NORM, kVaeAct, rows, cols);
    d.flags = ZETHUS_ROWNORM_RMS | (weight == nullptr ? 0 : ZETHUS_ROWNORM_WEIGHT);
    if (weight != nullptr) d.aux_dtype = ltx25::detail::code(ltx25::detail::kAux);
    d.eps = static_cast<double>(config_.norm_eps);
    const std::initializer_list<ltx25::detail::BufferRef> refs = weight == nullptr
        ? std::initializer_list<ltx25::detail::BufferRef>{{&src, 0}, {&dst, 0}}
        : std::initializer_list<ltx25::detail::BufferRef>{{&src, 0}, {&dst, 0}, {weight, 0}};
    return ops_->run_op(d, refs);
  }

  // The VAE rope: per-channel tables (the two halves of a pair rotate with their own frequencies), applied as the H3
  // block's exchange-matrix composition: t = t * cos + (t . swap) * sin over every head's channels.
  Status apply_vae_rope(const host::Buffer& t, std::uint64_t tokens) {
    const std::uint64_t in = config_.heads * config_.head_dim;
    ltx25::detail::GemmShape g;
    g.m = static_cast<std::int64_t>(tokens * config_.heads);
    g.n = config_.head_dim;
    g.k = config_.head_dim;
    g.a = g.b = g.c = kVaeAct;
    g.lda = g.ldb = g.ldc = config_.head_dim;
    if (Status s = ops_->gemm(g, {&t, 0}, {&*device_->swap, 0}, {&*scratch_.sw, 0}); !s.ok()) return s;
    zethus_op_desc mul = ops_->op_desc(ZETHUS_OP_MUL, kVaeAct, tokens, in);
    if (Status s = ops_->run_op(mul, {{&t, 0}, {&*scratch_.cos_ext, 0}, {&t, 0}}); !s.ok()) return s;
    if (Status s = ops_->run_op(mul, {{&*scratch_.sw, 0}, {&*scratch_.sin_ext, 0}, {&*scratch_.sw, 0}}); !s.ok()) return s;
    zethus_op_desc add = ops_->op_desc(ZETHUS_OP_ADD, kVaeAct, tokens, in);
    return ops_->run_op(add, {{&t, 0}, {&*scratch_.sw, 0}, {&t, 0}});
  }

  // The dense attention of one block, the H3 block's own composition with the softmax's probabilities in bf16.
  Status attend(std::uint64_t tokens) {
    const std::uint64_t T = tokens, H = config_.heads, d = config_.head_dim;
    zethus_op_desc split = ops_->op_desc(ZETHUS_OP_HEADS_SPLIT, kVaeAct, T, 0);
    split.heads = config_.heads;
    split.head_dim = config_.head_dim;
    if (Status s = ops_->run_op(split, {{&*scratch_.q, 0}, {&*scratch_.qh, 0}}); !s.ok()) return s;
    if (Status s = ops_->run_op(split, {{&*scratch_.k, 0}, {&*scratch_.kh, 0}}); !s.ok()) return s;
    if (Status s = ops_->run_op(split, {{&*scratch_.v, 0}, {&*scratch_.vh, 0}}); !s.ok()) return s;

    const std::uint64_t score_rows = scratch_.probs->size_bytes() / (H * tokens * kActBytes);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    for (std::uint64_t q0 = 0; q0 < T; q0 += score_rows) {
      const std::uint64_t rows = std::min(score_rows, T - q0);
      ltx25::detail::GemmShape scores;
      scores.m = static_cast<std::int64_t>(rows);
      scores.n = static_cast<std::int64_t>(T);
      scores.k = static_cast<std::int64_t>(d);
      scores.batch = static_cast<std::int64_t>(H);
      scores.trans_b = true;
      scores.a = scores.b = kVaeAct;
      scores.c = DType::F32;
      scores.lda = scores.ldb = static_cast<std::int64_t>(d);
      scores.ldc = static_cast<std::int64_t>(T);
      scores.stride_a = static_cast<std::int64_t>(T * d);
      scores.stride_b = static_cast<std::int64_t>(T * d);
      scores.stride_c = static_cast<std::int64_t>(rows * T);
      scores.alpha = scale;
      if (Status s = ops_->gemm(scores, {&*scratch_.qh, q0 * d * kActBytes}, {&*scratch_.kh, 0}, {&*scratch_.scores, 0}); !s.ok()) {
        return s;
      }
      zethus_op_desc softmax = ops_->op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, T);
      softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
      softmax.aux_dtype = ltx25::detail::code(kVaeAct);
      if (Status s = ops_->run_op(softmax, {{&*scratch_.scores, 0}, {&*scratch_.probs, 0}}); !s.ok()) return s;
      ltx25::detail::GemmShape values;
      values.m = static_cast<std::int64_t>(rows);
      values.n = static_cast<std::int64_t>(d);
      values.k = static_cast<std::int64_t>(T);
      values.batch = static_cast<std::int64_t>(H);
      values.a = values.b = values.c = kVaeAct;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = static_cast<std::int64_t>(d);
      values.ldc = static_cast<std::int64_t>(d);
      values.stride_a = static_cast<std::int64_t>(rows * T);
      values.stride_b = static_cast<std::int64_t>(T * d);
      values.stride_c = static_cast<std::int64_t>(T * d);
      if (Status s = ops_->gemm(values, {&*scratch_.probs, 0}, {&*scratch_.vh, 0}, {&*scratch_.ctxh, q0 * d * kActBytes}); !s.ok()) {
        return s;
      }
    }
    zethus_op_desc merge = ops_->op_desc(ZETHUS_OP_HEADS_MERGE, kVaeAct, T, 0);
    merge.heads = config_.heads;
    merge.head_dim = config_.head_dim;
    return ops_->run_op(merge, {{&*scratch_.ctxh, 0}, {&*scratch_.ctx, 0}});
  }

  // One tile of seventeen repeated latent frames: cells [tokens, 24] on the host, the projected patch rows
  // [tokens, 768] land in `out` (float32 is proj_out's product type; the download is the caller's).
  Status decode_tile(std::uint64_t tokens, std::span<const float> rope_cos, std::span<const float> rope_sin,
                     std::span<const float> tile_cells) {
    const std::uint32_t D = config_.dim;
    const std::uint32_t in = config_.heads * config_.head_dim;
    const std::uint32_t F = config_.ffn_inner;
    const std::uint64_t suffix_rows = config_.register_tokens + 1;
    if (Status s = ensure_scratch(tokens); !s.ok()) return s;
    if (Status s = ops_->upload_into(*scratch_.cells, kVaeAct, tile_cells); !s.ok()) return s;
    if (Status s = ops_->linear(*device_->embedder, *scratch_.cells, tokens, *scratch_.hidden, kVaeAct); !s.ok()) return s;
    // the register tokens and the zero row: suffix * ones written over the hidden's tail
    zethus_op_desc place = ops_->op_desc(ZETHUS_OP_MUL, kVaeAct, suffix_rows, D);
    if (Status s = ops_->run_op(place, {{&*device_->suffix, 0}, {&*scratch_.suffix_ones, 0},
                                        {&*scratch_.hidden, (tokens - suffix_rows) * D * kActBytes}}); !s.ok()) return s;
    {
      const std::uint32_t half = config_.rotary_dim / 2;
      const std::uint64_t seq_rows = tokens - suffix_rows;
      std::vector<float> cos_e(static_cast<std::size_t>(tokens) * in, 1.0F), sin_e(static_cast<std::size_t>(tokens) * in, 0.0F);
      for (std::uint64_t t = 0; t < seq_rows; ++t) {
        for (std::uint32_t h = 0; h < config_.heads; ++h) {
          const std::uint64_t base = t * in + h * config_.head_dim;
          for (std::uint32_t d = 0; d < half; ++d) {
            const float cv = rope_cos[static_cast<std::size_t>(t) * half + d];
            const float sv = rope_sin[static_cast<std::size_t>(t) * half + d];
            cos_e[static_cast<std::size_t>(base + d)] = cv;
            cos_e[static_cast<std::size_t>(base + d + half)] = cv;
            sin_e[static_cast<std::size_t>(base + d)] = sv;
            sin_e[static_cast<std::size_t>(base + d + half)] = sv;
          }
        }
      }
      if (Status s = ops_->upload_into(*scratch_.cos_ext, kVaeAct, cos_e); !s.ok()) return s;
      if (Status s = ops_->upload_into(*scratch_.sin_ext, kVaeAct, sin_e); !s.ok()) return s;
    }

    // ConvRot rotation applies only to layers whose weight carries it (group != 0): the P-H3 VAE's int8 ConvRot
    // blocks rotate, the MiniMax-H3-Image VAE's plain fp16 blocks do not.
    auto rotated = [&](const host::Buffer& src, const ltx25::detail::LinearDevice& layer, std::uint32_t cols,
                       const host::Buffer*& out) -> Status {
      if (layer.group == 0) { out = &src; return {}; }
      if (Status s = rotate_into(src, *scratch_.rot, tokens, cols); !s.ok()) return s;
      out = &*scratch_.rot;
      return {};
    };
    for (std::size_t layer = 0; layer < decoder_.size(); ++layer) {
      if (Status s = norm_into(*scratch_.hidden, *scratch_.normed, tokens, D, &device_->norm1[layer]); !s.ok()) return s;
      const std::uint32_t inner = in;
      const host::Buffer* qkv_in = nullptr;
      if (Status s = rotated(*scratch_.normed, device_->qkv[layer], D, qkv_in); !s.ok()) return s;
      if (Status s = linear_part(device_->qkv[layer], *qkv_in, tokens, inner, 0, *scratch_.q); !s.ok()) return s;
      if (Status s = linear_part(device_->qkv[layer], *qkv_in, tokens, inner, 1, *scratch_.k); !s.ok()) return s;
      if (Status s = linear_part(device_->qkv[layer], *qkv_in, tokens, inner, 2, *scratch_.v); !s.ok()) return s;
      if (Status s = norm_into(*scratch_.q, *scratch_.q, tokens * config_.heads, config_.head_dim, nullptr); !s.ok()) return s;
      if (Status s = norm_into(*scratch_.k, *scratch_.k, tokens * config_.heads, config_.head_dim, nullptr); !s.ok()) return s;
      if (Status s = apply_vae_rope(*scratch_.q, tokens); !s.ok()) return s;
      if (Status s = apply_vae_rope(*scratch_.k, tokens); !s.ok()) return s;
      if (Status s = attend(tokens); !s.ok()) return s;
      const host::Buffer* out_in = nullptr;
      if (Status s = rotated(*scratch_.ctx, device_->out[layer], in, out_in); !s.ok()) return s;
      if (Status s = linear_part(device_->out[layer], *out_in, tokens, D, 0, *scratch_.branch); !s.ok()) return s;
      zethus_op_desc add = ops_->op_desc(ZETHUS_OP_ADD, kVaeAct, tokens, D);
      if (Status s = ops_->run_op(add, {{&*scratch_.hidden, 0}, {&*scratch_.branch, 0}, {&*scratch_.hidden, 0}}); !s.ok()) return s;
      if (Status s = norm_into(*scratch_.hidden, *scratch_.normed, tokens, D, &device_->norm2[layer]); !s.ok()) return s;
      const host::Buffer* w1_in = nullptr;
      if (Status s = rotated(*scratch_.normed, device_->w1[layer], D, w1_in); !s.ok()) return s;
      if (Status s = linear_part(device_->w1[layer], *w1_in, tokens, F, 0, *scratch_.g); !s.ok()) return s;
      if (Status s = linear_part(device_->w1[layer], *w1_in, tokens, F, 1, *scratch_.u); !s.ok()) return s;
      zethus_op_desc silu = ops_->op_desc(ZETHUS_OP_ROW_NORM, kVaeAct, tokens, F);
      silu.flags = ZETHUS_ROWNORM_SILU;
      if (Status s = ops_->run_op(silu, {{&*scratch_.g, 0}, {&*scratch_.g, 0}}); !s.ok()) return s;
      zethus_op_desc mul = ops_->op_desc(ZETHUS_OP_MUL, kVaeAct, tokens, F);
      if (Status s = ops_->run_op(mul, {{&*scratch_.g, 0}, {&*scratch_.u, 0}, {&*scratch_.g, 0}}); !s.ok()) return s;
      const host::Buffer* w2_in = nullptr;
      if (Status s = rotated(*scratch_.g, device_->w2[layer], F, w2_in); !s.ok()) return s;
      if (Status s = linear_part(device_->w2[layer], *w2_in, tokens, D, 0, *scratch_.out); !s.ok()) return s;
      if (Status s = ops_->run_op(add, {{&*scratch_.hidden, 0}, {&*scratch_.out, 0}, {&*scratch_.hidden, 0}}); !s.ok()) return s;
    }

    // the final LayerNorm: centred = hidden . (I - 1/dim), then the RMS norm with the weight, then proj_out
    {
      ltx25::detail::GemmShape g;
      g.m = static_cast<std::int64_t>(tokens);
      g.n = D;
      g.k = D;
      g.trans_b = false;
      g.a = g.b = g.c = kVaeAct;
      g.lda = g.ldb = g.ldc = D;
      if (Status s = ops_->gemm(g, {&*scratch_.hidden, 0}, {&*device_->center, 0}, {&*scratch_.normed, 0}); !s.ok()) return s;
      if (Status s = norm_into(*scratch_.normed, *scratch_.normed, tokens, D, &*device_->norm_out_weight); !s.ok()) return s;
      // proj_out is a plain (non-ConvRot) layer: its input is the normed rows, not a rotated copy
      if (Status s = ops_->linear(*device_->proj_out, *scratch_.normed, tokens, *scratch_.out, DType::F32); !s.ok()) return s;
    }
    return ctx_->synchronize();
  }

  Result<std::vector<std::uint8_t>> decode_device(std::span<const float> latent, std::uint32_t latent_height,
                                                  std::uint32_t latent_width, const std::function<bool()>& cancel) {
    if (Status s = init_device(); !s.ok()) return std::move(s).take_error();
    const std::uint32_t C = config_.latent_channels;
    const std::uint32_t patch = config_.patch_size;
    const std::uint32_t out_h = latent_height * patch;
    const std::uint32_t out_w = latent_width * patch;
    std::vector<float> canvas(static_cast<std::size_t>(3) * out_h * out_w, 0.0F);
    std::vector<float> weights(static_cast<std::size_t>(out_h) * out_w, 0.0F);

    // the reference's tiles: 16 latent cells with 4 of overlap (256 and 64 pixels)
    constexpr std::uint32_t kTile = 16, kOverlap = 4;
    const std::uint32_t step = kTile - kOverlap;
    std::vector<std::uint32_t> rows, cols;
    for (std::uint32_t at = 0; at + kOverlap < latent_height || at == 0; at += step) {
      std::uint32_t begin = at;
      if (begin + kTile > latent_height) begin = latent_height > kTile ? latent_height - kTile : 0;
      if (!rows.empty() && rows.back() >= begin) break;
      rows.push_back(begin);
      if (begin + kTile >= latent_height) break;
    }
    for (std::uint32_t at = 0; at + kOverlap < latent_width || at == 0; at += step) {
      std::uint32_t begin = at;
      if (begin + kTile > latent_width) begin = latent_width > kTile ? latent_width - kTile : 0;
      if (!cols.empty() && cols.back() >= begin) break;
      cols.push_back(begin);
      if (begin + kTile >= latent_width) break;
    }

    for (const std::uint32_t y0 : rows) {
      for (const std::uint32_t x0 : cols) {
        if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae decode cancelled");
        const std::uint32_t th = std::min(kTile, latent_height - y0);
        const std::uint32_t tw = std::min(kTile, latent_width - x0);
        const std::uint64_t tokens = static_cast<std::uint64_t>(th) * tw + config_.register_tokens + 1;
        std::vector<float> cells(static_cast<std::size_t>(tokens) * C);
        for (std::uint32_t y = 0; y < th; ++y) {
          for (std::uint32_t x = 0; x < tw; ++x) {
            const std::size_t cell = static_cast<std::size_t>(y) * tw + x;
            for (std::uint32_t c = 0; c < C; ++c) {
              const float value = latent[(static_cast<std::size_t>(c) * latent_height + y0 + y) * latent_width + x0 + x];
              cells[cell * C + c] = value * latent_std_[c] + latent_mean_[c];
            }
          }
        }
        std::vector<float> rope_cos, rope_sin;
        build_rotary_ph3(th, tw, rope_cos, rope_sin);
        if (Status s = decode_tile(tokens, rope_cos, rope_sin, cells); !s.ok()) return std::move(s).take_error();
        std::vector<float> projected(static_cast<std::size_t>(tokens) * 3 * patch * patch);
        if (Status s = ctx_->download(*scratch_.out, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(projected.data()),
                                                                              projected.size() * sizeof(float)));
            !s.ok()) return std::move(s).take_error();
        // the tile's pixels, cross-faded into the canvas
        const std::uint32_t pixel_rows = th * patch, pixel_cols = tw * patch;
        std::vector<float> tile(static_cast<std::size_t>(3) * pixel_rows * pixel_cols);
        for (std::uint32_t y = 0; y < th; ++y) {
          for (std::uint32_t x = 0; x < tw; ++x) {
            const std::size_t cell = static_cast<std::size_t>(y) * tw + x;
            for (std::uint32_t p = 0; p < patch; ++p) {
              for (std::uint32_t qq = 0; qq < patch; ++qq) {
                for (std::uint32_t c = 0; c < 3; ++c) {
                  const std::size_t pi = ((static_cast<std::size_t>(c) * pixel_rows + y * patch + p) * pixel_cols) + x * patch + qq;
                  tile[pi] = projected[cell * (3 * patch * patch) + (c * patch + p) * patch + qq];
                }
              }
            }
          }
        }
        for (std::uint32_t y = 0; y < pixel_rows; ++y) {
          const std::uint32_t global_y = y0 * patch + y;
          const float wy = [&] {
            const std::uint32_t from_top = y0 == 0 ? patch : y;
            const std::uint32_t from_bottom = (y0 + th >= latent_height) ? patch : pixel_rows - y;
            return std::min({1.0F, from_top / static_cast<float>(kOverlap * patch), from_bottom / static_cast<float>(kOverlap * patch)});
          }();
          for (std::uint32_t x = 0; x < pixel_cols; ++x) {
            const std::uint32_t global_x = x0 * patch + x;
            const float wx = [&] {
              const std::uint32_t from_left = x0 == 0 ? patch : x;
              const std::uint32_t from_right = (x0 + tw >= latent_width) ? patch : pixel_cols - x;
              return std::min({1.0F, from_left / static_cast<float>(kOverlap * patch), from_right / static_cast<float>(kOverlap * patch)});
            }();
            const float w = wy * wx;
            const std::size_t canvas_at = static_cast<std::size_t>(global_y) * out_w + global_x;
            weights[canvas_at] += w;
            for (std::uint32_t c = 0; c < 3; ++c) {
              canvas[(static_cast<std::size_t>(c) * out_h + global_y) * out_w + global_x] += w * tile[(static_cast<std::size_t>(c) * pixel_rows + y) * pixel_cols + x];
            }
          }
        }
      }
    }

    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(3) * out_h * out_w);
    const auto convert = [&](std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) {
        const std::uint32_t c = static_cast<std::uint32_t>(i / (static_cast<std::size_t>(out_h) * out_w));
        const std::size_t pixel = i % (static_cast<std::size_t>(out_h) * out_w);
        const float weight = weights[pixel] > 0.0F ? weights[pixel] : 1.0F;
        float value = canvas[i] / weight * kImageStd[c] + kImageMean[c];
        value = std::min(1.0F, std::max(0.0F, value));
        rgb[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
      }
    };
    ltx25::detail::parallel_ranges(rgb.size(), ltx25::detail::worker_count(rgb.size()), convert);
    return rgb;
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
    if (ctx_ != nullptr && latent_frames == 1 && std::getenv("ZETHUS_PH3_VAE_HOST") == nullptr) {
      // the still's decode on the device; the temporal path (and the parity harness, or ZETHUS_PH3_VAE_HOST) keeps
      // the host arithmetic
      return decode_device(latent, latent_height, latent_width, cancel);
    }

    // The still is one latent frame decoded to one image (the ComfyUI PH3ImageDecoder's geometry); the Zethus
    // seventeen-repeat recipe this file once ran is not this checkpoint's.
    const std::uint32_t out_t = latent_frames;
    Volume encoded;
    encoded.c = config_.latent_channels;
    encoded.t = out_t;
    encoded.h = latent_height;
    encoded.w = latent_width;
    encoded.data.assign(static_cast<std::size_t>(out_t) * latent_tokens * config_.latent_channels, 0.0F);
    for (std::uint32_t repeat = 0; repeat < out_t; ++repeat) {
      for (std::uint32_t y = 0; y < latent_height; ++y) {
        for (std::uint32_t x = 0; x < latent_width; ++x) {
          for (std::uint32_t c = 0; c < config_.latent_channels; ++c) {
            const float value = latent[(static_cast<std::size_t>(c) * latent_height + y) * latent_width + x];
            encoded.at(c, repeat, y, x) = value * latent_std_[c] + latent_mean_[c];
          }
        }
      }
    }
    Volume conditioned = conv3d(encoded, post_quant_.weight, post_quant_.bias, config_.latent_channels, 1, 1, 1, 0, false, false);

    const std::uint32_t seq = out_t * latent_height * latent_width;
    const std::uint32_t total = seq + config_.register_tokens + 1;
    std::vector<float> hidden(static_cast<std::size_t>(total) * config_.dim, 0.0F);
    {
      const auto embed = [&](std::size_t begin, std::size_t end) {
        std::vector<float> token(config_.latent_channels);
        std::vector<float> projected(config_.dim);
        for (std::size_t token_index = begin; token_index < end; ++token_index) {
          const std::uint32_t c = static_cast<std::uint32_t>(token_index) % latent_width;
          const std::uint32_t y = (static_cast<std::uint32_t>(token_index) / latent_width) % latent_height;
          const std::uint32_t t = static_cast<std::uint32_t>(token_index) / (latent_width * latent_height);
          for (std::uint32_t ch = 0; ch < config_.latent_channels; ++ch) {
            token[ch] = conditioned.at(ch, t, y, c);
          }
          linear(x_embedder_, token, projected);
          std::memcpy(hidden.data() + token_index * config_.dim, projected.data(), config_.dim * sizeof(float));
        }
      };
      ltx25::detail::parallel_ranges(seq, ltx25::detail::worker_count(static_cast<std::uint64_t>(seq) * config_.dim), embed);
    }
    std::memcpy(hidden.data() + static_cast<std::size_t>(seq) * config_.dim, registers_.data(),
                registers_.size() * sizeof(float));

    std::vector<float> cos;
    std::vector<float> sin;
    build_rotary_ph3(latent_height, latent_width, cos, sin);
    // the rope tables the block loop reads are per channel pair in the first rotary_dim/2 of every head's channels,
    // duplicated over the heads; the suffix rows (registers and the zero row) sit at position zero.
    {
      const std::uint32_t pairs = config_.rotary_dim / 2;
      const std::size_t seq_tables = static_cast<std::size_t>(seq) * pairs;
      cos.resize(seq_tables * 2, 1.0F);
      sin.resize(seq_tables * 2, 0.0F);
      for (std::uint32_t s = 0; s < seq; ++s) {
        for (std::uint32_t p = 0; p < pairs; ++p) {
          const float cv = cos[s * pairs + p];
          const float sv = sin[s * pairs + p];
          cos[seq_tables + static_cast<std::size_t>(s) * pairs + p] = cv;
          sin[seq_tables + static_cast<std::size_t>(s) * pairs + p] = sv;
        }
      }
    }

    const std::uint32_t inner = config_.heads * config_.head_dim;
    // The transformer decode is compute-bound, not the memory-bound decode the helper's one-thread-per-megabyte rule
    // sizes for: scale the element count so every configured worker is taken.
    const unsigned token_workers =
        ltx25::detail::worker_count(static_cast<std::uint64_t>(total) * config_.dim * (2 * inner + 4 * config_.ffn_inner));

    for (std::uint32_t layer = 0; layer < decoder_.size(); ++layer) {
      const auto& block = decoder_[layer];
      if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae decode cancelled");
      std::vector<float> q(static_cast<std::size_t>(total) * inner);
      std::vector<float> k(static_cast<std::size_t>(total) * inner);
      std::vector<float> v(static_cast<std::size_t>(total) * inner);
      // One token per range: every output below belongs to exactly one token's row, and each row's arithmetic is the
      // single thread's, so the decoded bytes do not depend on the worker count.
      const auto project = [&](std::size_t begin, std::size_t end) {
        std::vector<float> norm_buf(config_.dim);
        std::vector<float> rot_scratch(config_.dim);
        std::vector<float> qkv(3 * inner);
        for (std::size_t s = begin; s < end; ++s) {
        float* row = hidden.data() + s * config_.dim;
        rms_norm(std::span<const float>(row, config_.dim), block.norm1, config_.norm_eps, norm_buf);
        linear_rot(block.qkv, norm_buf, qkv, rot_scratch);
        const std::size_t row_offset = s * inner;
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
          const std::size_t rotary_offset = s * half;
          for (std::uint32_t d = 0; d < half; ++d) {
            // split-half rope (sdcpp rope_interleaved=false): pair (d, d+half), one angle per pair
            const float cv = cos[rotary_offset + d];
            const float sv = sin[rotary_offset + d];
            const float a = q[row_offset + base + d];
            const float b = q[row_offset + base + d + half];
            q[row_offset + base + d] = a * cv - b * sv;
            q[row_offset + base + d + half] = b * cv + a * sv;
            const float ka = k[row_offset + base + d];
            const float kb = k[row_offset + base + d + half];
            k[row_offset + base + d] = ka * cv - kb * sv;
            k[row_offset + base + d + half] = kb * cv + ka * sv;
          }
        }
        }
      };
      ltx25::detail::parallel_ranges(total, token_workers, project);
      const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
      const auto attend = [&](std::size_t begin, std::size_t end) {
        std::vector<float> attn_out(inner);
        std::vector<float> branch(config_.dim);
        std::vector<float> norm_buf(config_.dim);
        std::vector<float> rot_scratch(std::max<std::size_t>(config_.dim, config_.ffn_inner));
        std::vector<float> w1_out(decoder_[0].w1.out_features);
        std::vector<float> w2_out(config_.dim);
        std::vector<float> scores(total);
        for (std::size_t s = begin; s < end; ++s) {
        std::fill(attn_out.begin(), attn_out.end(), 0.0F);
        for (std::uint32_t head = 0; head < config_.heads; ++head) {
          for (std::uint32_t j = 0; j < total; ++j) {
            const float* qh = q.data() + (s * inner) + head * config_.head_dim;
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
        linear_rot(block.out, attn_out, branch, rot_scratch);
        float* hrow = hidden.data() + s * config_.dim;
        for (std::uint32_t d = 0; d < config_.dim; ++d) hrow[d] += branch[d] * block.scale1[d];
        rms_norm(std::span<const float>(hrow, config_.dim), block.norm2, config_.norm_eps, norm_buf);
        linear_rot(block.w1, norm_buf, w1_out, rot_scratch);
        for (std::uint32_t i = 0; i < config_.ffn_inner; ++i) w1_out[i] = silu(w1_out[i]) * w1_out[i + config_.ffn_inner];
        linear_rot(block.w2, std::span<const float>(w1_out.data(), config_.ffn_inner), w2_out, rot_scratch);
        for (std::uint32_t d = 0; d < config_.dim; ++d) hrow[d] += w2_out[d] * block.scale2[d];
        }
      };
      ltx25::detail::parallel_ranges(total, token_workers, attend);
    }

    std::vector<float> pixels(static_cast<std::size_t>(3) * out_t * (latent_height * config_.patch_size) *
                              (latent_width * config_.patch_size));
    const std::uint32_t out_h = latent_height * config_.patch_size;
    const std::uint32_t out_w = latent_width * config_.patch_size;
    {
      const auto finish = [&](std::size_t begin, std::size_t end) {
        std::vector<float> layer_norm_out(config_.dim);
        std::vector<float> proj(config_.patch_size * config_.patch_size * 3);
        for (std::size_t s = begin; s < end; ++s) {
          float* row = hidden.data() + s * config_.dim;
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
          const std::uint32_t t = static_cast<std::uint32_t>(s) / (latent_height * latent_width);
          const std::uint32_t y = (static_cast<std::uint32_t>(s) / latent_width) % latent_height;
          const std::uint32_t x = static_cast<std::uint32_t>(s) % latent_width;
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
      };
      ltx25::detail::parallel_ranges(seq, ltx25::detail::worker_count(static_cast<std::uint64_t>(seq) * config_.dim), finish);
    }

    std::vector<std::uint8_t> rgb(pixels.size());
    {
      const auto convert = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
          const std::uint32_t c = static_cast<std::uint32_t>(i / (static_cast<std::size_t>(out_t) * out_h * out_w));
          float value = pixels[i] * kImageStd[c] + kImageMean[c];
          value = std::min(1.0F, std::max(0.0F, value));
          rgb[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
        }
      };
      ltx25::detail::parallel_ranges(pixels.size(), ltx25::detail::worker_count(pixels.size()), convert);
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
        if (block_index == 0 && in_channels != channels[level]) {
          // the level's first block carries the channel change (128->256 and friends); the second one's channels match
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

  // The PH3 still's rope, the ComfyUI PH3ImageDecoder's geometry exactly: every latent cell is one token at a fixed
  // time coordinate (2*(0.5/7) - 1), the spatial axes run (cell + 0.5) / size * 2 - 1, and the 24 rotation pairs are
  // axis-major (pair p: axis p/8 over (t, h, w), frequency exponent (p mod 8)/8 at theta 100). One angle per pair.
  static constexpr float kPh3FramePosition = 2.0F * (0.5F / 7.0F) - 1.0F;

  void build_rotary_ph3(std::uint32_t height, std::uint32_t width, std::vector<float>& cos, std::vector<float>& sin) {
    const std::uint32_t seq = height * width;
    const std::uint32_t pairs = config_.rotary_dim / 2;  // 24
    cos.assign(static_cast<std::size_t>(seq) * pairs, 0.0F);
    sin.assign(static_cast<std::size_t>(seq) * pairs, 0.0F);
    const float h_coord = 2.0F * ((static_cast<float>(0) + 0.5F) / height) - 1.0F;  // placeholder, per-token below
    (void)h_coord;
    for (std::uint32_t s = 0; s < seq; ++s) {
      const float hh = 2.0F * ((static_cast<float>(s / width) + 0.5F) / height) - 1.0F;
      const float ww = 2.0F * ((static_cast<float>(s % width) + 0.5F) / width) - 1.0F;
      // 3D (P-H3): axes (t fixed, h, w); 2D (MiniMax-H3-Image): axes (h, w), no time
      const float position[3] = {config_.rope_dims == 2 ? hh : kPh3FramePosition,
                                 config_.rope_dims == 2 ? ww : hh,
                                 ww};
      for (std::uint32_t p = 0; p < pairs; ++p) {
        const std::uint32_t axis = p / 8;
        const double inv = 1.0 / std::pow(config_.rope_theta, static_cast<double>(p % 8) / 8.0);
        const double angle = 2.0 * 3.14159265358979323846 * static_cast<double>(position[axis]) * inv;
        cos[static_cast<std::size_t>(s) * pairs + p] = static_cast<float>(std::cos(angle));
        sin[static_cast<std::size_t>(s) * pairs + p] = static_cast<float>(std::sin(angle));
      }
    }
  }

  Ph3VaeConfig config_;
  std::shared_ptr<const SafetensorsFile> file_;
  std::vector<float> latent_mean_;
  std::vector<float> latent_std_;
  std::vector<float> hadamard_;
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

  // ----------------------------------------------------------------------------------------------- the device encoder
  //
  // The host encode's arithmetic on the GPU. Every convolution is the ABI CONV over channels-last rows with the
  // truncated temporal tap (kernel axis 0 is 1; the weight slice is the checkpoint's last frame tap), the 3x3
  // spatial ones carrying the REFLECT pad the reference asks for. A group norm becomes its statistics - two GEMMs
  // of a ones vector against the activation and its square, read back as one row - followed by the per-channel
  // offset through BIAS_ADD and the SiLU through ROW_NORM; the per-channel gain is linear, so it folds into the
  // following convolution's input channels (the weights are scaled per encode and uploaded then). The shortcut,
  // the downsamplers and the quant conv read un-normalized activations and stay raw.
  struct Ph3ImageVaeEncoderImpl final : Ph3ImageVaeEncoder {
    explicit Ph3ImageVaeEncoderImpl(std::shared_ptr<const SafetensorsFile> file, host::Context* context)
        : file_(std::move(file)), ctx_(context) {}

    struct Conv {
      std::vector<float> weight;  // ABI layout [cout, k0, k1, k2, cin], the truncated temporal tap
      std::vector<float> bias;
      std::uint32_t out{0};
      std::uint32_t in{0};
      std::uint32_t k1{3};
      std::uint32_t k2{3};
      bool point{false};  // 1x1x1: the nin shortcut and the quant conv
      bool scaled{false};  // the input passes a group norm: the gain folds into the input channels per encode
    };

    Result<void> load_conv_torch(const std::string& stem, Conv& target, bool point) {
      auto weight = read_float_tensor(*file_, stem + ".weight");
      auto bias = read_float_tensor(*file_, stem + ".bias");
      if (!weight || !bias) return make_error(Errc::NotFound, "encoder tensor missing: " + stem);
      const std::vector<float>& w = weight.value();
      target.bias = std::move(bias).value();
      target.out = static_cast<std::uint32_t>(target.bias.size());
      target.point = point;
      // torch [cout, cin, kt, kh, kw]; the one-frame tap is the last of three, the only one of a pointwise conv
      std::uint32_t cin = 0, kt = 0, kh = 0, kw = 0;
      if (point) {
        cin = static_cast<std::uint32_t>(w.size() / target.out);
        kt = 1;
        kh = 1;
        kw = 1;
      } else {
        const std::uint64_t per_out = w.size() / target.out;
        kt = 3;
        // per_out = cin * kt * kh * kw with kh = kw = kt = 3
        cin = static_cast<std::uint32_t>(per_out / (kt * 9));
        kh = 3;
        kw = 3;
      }
      target.in = cin;
      target.k1 = kh;
      target.k2 = kw;
      target.weight.assign(static_cast<std::size_t>(target.out) * kh * kw * cin, 0.0F);
      const std::size_t tap = point ? 0 : 2;
      for (std::uint32_t o = 0; o < target.out; ++o) {
        for (std::uint32_t i = 0; i < cin; ++i) {
          for (std::uint32_t y = 0; y < kh; ++y) {
            for (std::uint32_t x = 0; x < kw; ++x) {
              const std::size_t src = (((static_cast<std::size_t>(o) * cin + i) * kt + tap) * kh + y) * kw + x;
              const std::size_t dst = (((static_cast<std::size_t>(o) * kh + y) * kw + x) * cin) + i;
              target.weight[dst] = w[src];
            }
          }
        }
      }
      return {};
    }

    Result<void> load(const std::function<bool()>& cancel) {
      const std::uint32_t channels[6] = {128, 256, 256, 512, 512, 1024};
      if (auto status = load_conv_torch("encoder.conv_in", conv_in_, false); !status) return status;
      conv_in_.in = 3;
      if (auto status = load_conv_torch("encoder.conv_out", conv_out_, false); !status) return status;
      conv_out_.scaled = true;
      if (auto status = load_conv_torch("quant_conv", quant_conv_, true); !status) return status;
      auto load_norm = [&](const std::string& stem, std::vector<float>& w, std::vector<float>& b) -> Result<void> {
        auto weight = read_float_tensor(*file_, stem + ".weight");
        auto bias = read_float_tensor(*file_, stem + ".bias");
        if (!weight || !bias) return make_error(Errc::NotFound, "encoder norm missing: " + stem);
        w = std::move(weight).value();
        b = std::move(bias).value();
        return {};
      };
      if (auto status = load_norm("encoder.norm_out", norm_out_weight_, norm_out_bias_); !status) return status;
      for (std::uint32_t level = 0; level < 6; ++level) {
        if (cancel && cancel()) return make_error(Errc::Cancelled, "encoder load cancelled");
        const std::uint32_t in_channels = level == 0 ? 128 : channels[level - 1];
        for (std::uint32_t block_index = 0; block_index < 2; ++block_index) {
          const std::string prefix = "encoder.down." + std::to_string(level) + ".block." + std::to_string(block_index);
          auto& block = levels_[level].blocks[block_index];
          if (auto status = load_norm(prefix + ".norm1", block.norm1_weight, block.norm1_bias); !status) return status;
          if (auto status = load_conv_torch(prefix + ".conv1", block.conv1, false); !status) return status;
          block.conv1.scaled = true;
          if (auto status = load_norm(prefix + ".norm2", block.norm2_weight, block.norm2_bias); !status) return status;
          if (auto status = load_conv_torch(prefix + ".conv2", block.conv2, false); !status) return status;
          block.conv2.scaled = true;
          if (block_index == 0 && in_channels != channels[level]) {
            if (auto status = load_conv_torch(prefix + ".nin_shortcut", block.shortcut, true); !status) return status;
            block.has_shortcut = true;
          }
        }
        if (level < 4) {
          levels_[level].has_ds = true;
          if (auto status = load_conv_torch("encoder.down." + std::to_string(level) + ".downsample.conv", levels_[level].ds, false);
              !status) {
            return status;
          }
        }
      }
      auto mean = ltx25::read_vector(*file_, "latents_mean");
      auto stddev = ltx25::read_vector(*file_, "latents_std");
      if (mean && stddev) {
        latent_mean_ = std::move(mean).value();
        latent_std_ = std::move(stddev).value();
      } else {
        // the image VAE file omits them; the H3 latent normalization is the same shared constant
        latent_mean_ = {0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
                        -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
                        -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
                        -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
                        -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
                        -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f};
        latent_std_ = {1.222377419471741f, 1.276726365089417f, 1.683177471160889f, 1.754945516586304f,
                       1.563621640205383f, 2.194143533706665f, 0.965313792228699f, 1.056988596916199f,
                       0.841948926448822f, 0.772995293140411f, 1.895593762397766f, 0.946841835975647f,
                       0.799680948257446f, 0.449889004230499f, 0.719739973545075f, 0.693629324436188f,
                       2.961095094680786f, 2.769419908523560f, 3.049618482589722f, 2.108805418014527f,
                       3.276226282119751f, 3.162735700607300f, 2.281681299209595f, 2.612784385681153f};
      }
      return {};
    }

    zethus_op_desc conv_desc(std::uint32_t cin, std::uint32_t cout, std::uint32_t h, std::uint32_t w, std::uint32_t stride,
                             bool reflect, bool point, bool ds_pad) const {
      auto d = host::make_op_desc();
      d.kind = ZETHUS_OP_CONV;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.flags = ZETHUS_CONV_BIAS | (!point && reflect ? (ZETHUS_CONV_REFLECT_AXIS1 | ZETHUS_CONV_REFLECT_AXIS2) : 0u);
      d.extent[0] = 1;
      d.extent[1] = h;
      d.extent[2] = w;
      d.channels_in = cin;
      d.channels_out = cout;
      d.groups = 1;
      d.kernel[0] = 1;
      d.kernel[1] = point ? 1 : 3;
      d.kernel[2] = point ? 1 : 3;
      d.stride[0] = 1;
      d.stride[1] = stride;
      d.stride[2] = stride;
      d.dilation[0] = d.dilation[1] = d.dilation[2] = 1;
      d.pad_before[0] = 0;
      d.pad_after[0] = 0;
      // the downsample pads only right and bottom (one column/row, reflect); the other 3x3 convs pad both sides
      d.pad_before[1] = !point && reflect && !ds_pad ? 1 : 0;
      d.pad_after[1] = !point && reflect ? 1 : 0;
      d.pad_before[2] = !point && reflect && !ds_pad ? 1 : 0;
      d.pad_after[2] = !point && reflect ? 1 : 0;
      return d;
    }

    // The statistics of one 32-group norm over the activation's rows, answered as the per-channel gain and offset
    // the affine applies: x_norm[c, p] = a[c] * x[c, p] + b[c]. The sums run through two GEMMs of a ones vector;
    // the read-back is one row of 2C floats.
    struct Gain {
      std::vector<float> a;
      std::vector<float> b;
    };

    Result<Gain> group_gain(const host::Buffer& x, const host::Buffer& x2, std::uint64_t rows, std::uint32_t channels,
                            const std::vector<float>& gamma, const std::vector<float>& beta, const host::Buffer& ones) {
      auto mul = ops_->op_desc(ZETHUS_OP_MUL, kAct, rows, channels);
      if (Status s = ops_->run_op(mul, {{&x, 0}, {&x, 0}, {&x2, 0}}); !s.ok()) {
        return make_error(Errc::Internal, "encoder stats square: " + s.error().message);
      }
      ltx25::detail::GemmShape g;
      g.m = 1;
      g.n = channels;
      g.k = rows;
      g.a = g.b = g.c = DType::F32;
      g.compute = DType::F32;
      g.lda = rows;
      g.ldb = channels;
      g.ldc = channels;
      auto sums = ops_->upload_new(DType::F32, std::vector<float>(channels, 0.0F));
      auto sums_sq = ops_->upload_new(DType::F32, std::vector<float>(channels, 0.0F));
      if (Status s = ops_->gemm(g, {&ones, 0}, {&x, 0}, {&*sums, 0}); !s.ok()) {
        return make_error(Errc::Internal, "encoder stats sum: " + s.error().message);
      }
      if (Status s = ops_->gemm(g, {&ones, 0}, {&x2, 0}, {&*sums_sq, 0}); !s.ok()) {
        return make_error(Errc::Internal, "encoder stats square sum: " + s.error().message);
      }
      std::vector<float> host_sums(channels), host_sq(channels);
      if (Status s = ctx_->download(*sums, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(host_sums.data()),
                                                                 host_sums.size() * sizeof(float)));
          !s.ok()) {
        return make_error(Errc::Internal, "encoder stats read back: " + s.error().message);
      }
      if (Status s = ctx_->download(*sums_sq, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(host_sq.data()),
                                                                 host_sq.size() * sizeof(float)));
          !s.ok()) {
        return make_error(Errc::Internal, "encoder stats read back: " + s.error().message);
      }
      Gain out;
      out.a.resize(channels);
      out.b.resize(channels);
      const std::uint32_t per_group = channels / 32;
      const double n = static_cast<double>(per_group) * static_cast<double>(rows);
      for (std::uint32_t g_i = 0; g_i < 32; ++g_i) {
        double sum = 0.0, sum_sq = 0.0;
        for (std::uint32_t c = 0; c < per_group; ++c) {
          sum += host_sums[g_i * per_group + c];
          sum_sq += host_sq[g_i * per_group + c];
        }
        const double mean = sum / n;
        const double var = sum_sq / n - mean * mean;
        const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-6));
        for (std::uint32_t c = 0; c < per_group; ++c) {
          const std::uint32_t cc = g_i * per_group + c;
          out.a[cc] = gamma[cc] * inv;
          out.b[cc] = beta[cc] - out.a[cc] * static_cast<float>(mean);
        }
      }
      return out;
    }

    // One conv through the stage operations (the weights go up as they are; the norm's gain rides in the ROW_NORM).
    Result<host::Buffer> convolve(const host::Buffer& x, std::uint32_t h, std::uint32_t w, const Conv& conv, std::uint32_t stride,
                                  bool reflect, bool ds_pad, const std::function<bool()>& cancel) {
      const std::uint32_t out_h = stride == 1 ? h : (h + 1) / 2;
      const std::uint32_t out_w = stride == 1 ? w : (w + 1) / 2;
      const std::vector<float>& weight = conv.weight;
      auto weight_buffer = ops_->upload_new(DType::F32, weight);
      auto bias_buffer = ops_->upload_new(DType::F32, conv.bias);
      auto y = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(out_h) * out_w * conv.out, 0.0F));
      const zethus_op_desc d = conv_desc(conv.in, conv.out, h, w, stride, reflect, conv.point, ds_pad);
      if (Status s = ops_->run_op(d, {{&x, 0}, {&*y, 0}, {&*weight_buffer, 0}, {&*bias_buffer, 0}}); !s.ok()) {
        return make_error(Errc::Internal, "encoder conv: " + s.error().message);
      }
      (void)cancel;
      return y;
    }

    // norm -> silu, out of place: the block's input survives as the residual. The affine and the SiLU are one
    // ROW_NORM: its weight and shift are per-channel vectors and, without the RMS flag, it normalizes by nothing
    // - so weight = the group gain, shift = the group offset, and the op answers silu(x[c] * a[c] + b[c]) exactly
    // into `dst`. The gain must multiply BEFORE the nonlinearity, so folding it into the following convolution's
    // weights is not an option here.
    Result<Gain> norm_silu(const host::Buffer& src, host::Buffer& dst, std::uint64_t rows, std::uint32_t channels,
                           const std::vector<float>& gamma, const std::vector<float>& beta, const host::Buffer& ones,
                           const host::Buffer& x2) {
      auto gain = group_gain(src, x2, rows, channels, gamma, beta, ones);
      if (!gain) return std::move(gain).take_error();
      auto weight_buf = ops_->upload_new(DType::F32, gain.value().a);
      auto shift_buf = ops_->upload_new(DType::F32, gain.value().b);
      auto d = ops_->op_desc(ZETHUS_OP_ROW_NORM, kAct, rows, channels);
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.flags = ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT | ZETHUS_ROWNORM_SILU;
      if (Status s = ops_->run_op(d, {{&src, 0}, {&dst, 0}, {&*weight_buf, 0}, {&*shift_buf, 0}}); !s.ok()) {
        return make_error(Errc::Internal, "encoder norm affine: " + s.error().message);
      }
      (void)download_stage(dst, rows * channels, ("enc_act_" + std::to_string(norm_index_) + "_f32.bin").c_str());
      ++norm_index_;
      return gain;
    }
    std::uint32_t norm_index_{0};

    Result<std::vector<float>> encode(std::span<const float> rgb, std::uint32_t height, std::uint32_t width,
                                      const std::function<bool()>& cancel) override {
      try {
        return encode_inner(rgb, height, width, cancel);
      } catch (const std::exception& e) {
        return make_error(Errc::Internal, std::string("ph3 vae encoder exception: ") + e.what());
      }
    }

    static void dump_stage(const char* name, const std::vector<float>& values) {
      const char* dir = std::getenv("ZETHUS_PH3_DEBUG_DIR");
      if (dir == nullptr || *dir == 0) return;
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      std::ofstream out(std::filesystem::path(dir) / name, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    }

    Result<std::vector<float>> download_stage(const host::Buffer& buffer, std::uint64_t elements, const char* name) {
      const char* dir = std::getenv("ZETHUS_PH3_DEBUG_DIR");
      if (dir == nullptr || *dir == 0) return std::vector<float>{};
      std::vector<float> values(elements, 0.0F);
      if (Status s = ctx_->download(buffer, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(values.data()),
                                                               values.size() * sizeof(float)));
          !s.ok()) {
        return make_error(Errc::Internal, "encoder stage read back: " + s.error().message);
      }
      dump_stage(name, values);
      return values;
    }

    Result<std::vector<float>> encode_inner(std::span<const float> rgb, std::uint32_t height, std::uint32_t width,
                                            const std::function<bool()>& cancel) {
      if (height == 0 || width == 0 || height % 16 != 0 || width % 16 != 0) {
        return make_error(Errc::InvalidArgument, "ph3 vae encoder needs sides in multiples of 16");
      }
      if (rgb.size() != static_cast<std::size_t>(height) * width * 3) {
        return make_error(Errc::InvalidArgument, "ph3 vae encoder rgb buffer has the wrong size");
      }
      if (!ops_) {
        ops_ = std::make_unique<ltx25::detail::StageOps>(*ctx_, kAct, ltx25::BlockOptions{}, 1, 1, 1e-6F, "PH3 VAE encoder");
      }
      // the input rows: [H*W, 3], imagenet-normalized
      std::vector<float> input(static_cast<std::size_t>(height) * width * 3, 0.0F);
      for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float pixel = (rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c] + 1.0F) * 0.5F;
            input[(static_cast<std::size_t>(y) * width + x) * 3 + c] = (pixel - kImageMean[c]) / kImageStd[c];
          }
        }
      }
      dump_stage("enc_input_f32.bin", input);
      auto x = std::move(ops_->upload_new(kAct, input)).value();
      std::uint32_t h = height;
      std::uint32_t w = width;
      const std::uint32_t channels[6] = {128, 256, 256, 512, 512, 1024};
      auto ones_for = [&](std::uint64_t rows) {
        return ops_->upload_new(DType::F32, std::vector<float>(rows, 1.0F));
      };
      {
        auto conv = convolve(x, h, w, conv_in_, 1, true, false, cancel);
        if (!conv) return std::move(conv).take_error();
        x = std::move(conv).value();
        (void)download_stage(x, static_cast<std::uint64_t>(h) * w * 128, "enc_conv_in_f32.bin");
      }
      for (std::uint32_t level = 0; level < 6; ++level) {
        const std::uint64_t rows = static_cast<std::uint64_t>(h) * w;
        // the level's first norm reads the incoming channels (128 at level 0, the level before's channels after
        // that); its own blocks then run at the level's width
        const std::uint32_t in_channels = level == 0 ? 128 : channels[level - 1];
        auto ones = ones_for(rows);
        auto x2 = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(rows) * channels[level], 0.0F));
        for (std::uint32_t block_index = 0; block_index < 2; ++block_index) {
          if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 vae encode cancelled");
          auto& block = levels_[level].blocks[block_index];
          std::optional<host::Buffer> sc_storage;
          const std::uint32_t norm1_channels = block_index == 0 ? in_channels : channels[level];
          auto normed1 = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(rows) * norm1_channels, 0.0F));
          auto gain1 = norm_silu(x, *normed1, rows, norm1_channels, block.norm1_weight, block.norm1_bias, *ones, *x2);
          if (!gain1) return std::move(gain1).take_error();
          auto h1 = convolve(*normed1, h, w, block.conv1, 1, true, false, cancel);
          if (!h1) return std::move(h1).take_error();
          auto normed2 = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(rows) * channels[level], 0.0F));
          auto gain2 = norm_silu(*h1, *normed2, rows, channels[level], block.norm2_weight, block.norm2_bias, *ones, *x2);
          if (!gain2) return std::move(gain2).take_error();
          auto h2 = convolve(*normed2, h, w, block.conv2, 1, true, false, cancel);
          if (!h2) return std::move(h2).take_error();
          (void)download_stage(*h2, rows * channels[level], ("enc_conv2_" + std::to_string(norm_index_) + "_f32.bin").c_str());
          // the residual joins every block: the shortcut conv only projects it when the level changes channels
          const host::Buffer* residual = &x;
          if (block.has_shortcut) {
            auto sc = convolve(x, h, w, block.shortcut, 1, false, false, cancel);
            if (!sc) return std::move(sc).take_error();
            sc_storage.emplace(std::move(sc).value());
            residual = &sc_storage.value();
          }
          auto add = ops_->op_desc(ZETHUS_OP_ADD, kAct, rows, channels[level]);
          if (Status s = ops_->run_op(add, {{&*h2, 0}, {residual, 0}, {&*h2, 0}}); !s.ok()) {
            return make_error(Errc::Internal, "encoder residual: " + s.error().message);
          }
          (void)download_stage(*h2, rows * channels[level], ("enc_block_out_" + std::to_string(norm_index_) + "_f32.bin").c_str());
          x = std::move(h2).value();
        }
        (void)download_stage(x, static_cast<std::uint64_t>(h) * w * channels[level], ("enc_level_" + std::to_string(level) + "_f32.bin").c_str());
        if (levels_[level].has_ds) {
          auto ds = convolve(x, h, w, levels_[level].ds, 2, true, true, cancel);
          if (!ds) return std::move(ds).take_error();
          x = std::move(ds).value();
          h = (h + 1) / 2;
          w = (w + 1) / 2;
        }
      }
      {
        const std::uint64_t rows = static_cast<std::uint64_t>(h) * w;
        auto ones = ones_for(rows);
        auto x2 = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(rows) * 1024, 0.0F));
        auto normed_out = ops_->upload_new(kAct, std::vector<float>(static_cast<std::size_t>(rows) * 1024, 0.0F));
        auto gain = norm_silu(x, *normed_out, rows, 1024, norm_out_weight_, norm_out_bias_, *ones, *x2);
        if (!gain) return std::move(gain).take_error();
        auto out = convolve(*normed_out, h, w, conv_out_, 1, true, false, cancel);
        if (!out) return std::move(out).take_error();
        x = std::move(out).value();
      }
      {
        auto out = convolve(x, h, w, quant_conv_, 1, false, false, cancel);
        if (!out) return std::move(out).take_error();
        x = std::move(out).value();
      }
      const std::uint64_t rows = static_cast<std::uint64_t>(h) * w;
      std::vector<float> moments(static_cast<std::size_t>(rows) * 48, 0.0F);
      if (Status s = ctx_->download(x, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(moments.data()),
                                                           moments.size() * sizeof(float)));
          !s.ok()) {
        return make_error(Errc::Internal, "encoder moments read back: " + s.error().message);
      }
      dump_stage("enc_moments_f32.bin", moments);
      // the mean half of the moments, normalized: [1, H/16, W/16, 24], the host encode's layout
      std::vector<float> latent(static_cast<std::size_t>(rows) * 24, 0.0F);
      for (std::uint64_t p = 0; p < rows; ++p) {
        for (std::uint32_t c = 0; c < 24; ++c) {
          latent[p * 24 + c] = (moments[p * 48 + c] - latent_mean_[c]) / latent_std_[c];
        }
      }
      return latent;
    }

    host::Context* ctx_{nullptr};
    std::shared_ptr<const SafetensorsFile> file_;
    std::unique_ptr<ltx25::detail::StageOps> ops_;
    struct Block {
      std::vector<float> norm1_weight, norm1_bias, norm2_weight, norm2_bias;
      Conv conv1, conv2, shortcut;
      bool has_shortcut{false};
    };
    struct Level {
      std::array<Block, 2> blocks;
      bool has_ds{false};
      Conv ds;
    };
    std::array<Level, 6> levels_;
    Conv conv_in_, conv_out_, quant_conv_;
    std::vector<float> norm_out_weight_, norm_out_bias_;
    std::vector<float> latent_mean_, latent_std_;
    static constexpr DType kAct = DType::F32;
  };

}  // namespace

Result<std::unique_ptr<Ph3ImageVaeEncoder>> Ph3ImageVaeEncoder::load(const std::filesystem::path& checkpoint_path,
                                                                     host::Context& context,
                                                                     const std::function<bool()>& cancel) {
  auto opened = SafetensorsFile::open(checkpoint_path);
  if (!opened) return make_error(Errc::NotFound, "cannot open " + checkpoint_path.string());
  auto file = std::make_shared<SafetensorsFile>(std::move(opened).value());
  auto impl = std::make_unique<Ph3ImageVaeEncoderImpl>(file, &context);
  if (auto status = impl->load(cancel); !status) return std::move(status).take_error();
  return std::unique_ptr<Ph3ImageVaeEncoder>(std::move(impl));
}

Result<std::unique_ptr<Ph3VideoVae>> Ph3VideoVae::load(const std::filesystem::path& checkpoint_path,
                                                       const std::function<bool()>& cancel, host::Context* context) {
  auto opened = SafetensorsFile::open(checkpoint_path);
  if (!opened) return make_error(Errc::NotFound, "cannot open " + checkpoint_path.string());
  auto file = std::make_shared<SafetensorsFile>(std::move(opened).value());
  auto impl = std::make_unique<Ph3VideoVaeImpl>(file, context);
  if (auto status = impl->init(cancel); !status) return std::move(status).take_error();
  return std::unique_ptr<Ph3VideoVae>(std::move(impl));
}

}  // namespace zethus::core::ph3
