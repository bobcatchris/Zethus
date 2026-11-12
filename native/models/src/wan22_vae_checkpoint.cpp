#include "zethus/models/wan22_vae_checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

namespace zethus::models::wan22 {
namespace {

Status poll(const std::function<bool()>& cancel, std::string_view name) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "Wan VAE checkpoint: cancelled at '" + std::string(name) + "'");
  }
  return {};
}

Status bounded_config(const VaeConfig& c) {
  if (c.dim == 0 || c.dim > 96 || c.dim % 2 != 0 || c.z_dim == 0 || c.z_dim > 16 ||
      c.num_res_blocks == 0 || c.num_res_blocks > 2) {
    return make_error(Errc::InvalidArgument,
        "Wan VAE checkpoint: invalid VaeConfig (positive even dim<=96, positive z_dim<=16, positive num_res_blocks<=2)");
  }
  return {};
}

using Shape = std::initializer_list<std::uint64_t>;

struct Preflight {
  const SafetensorsIndex& index;
  const std::function<bool()>& cancel;

  Status tensor(const std::string& name, Shape shape, std::vector<float>&) const {
    if (auto status = poll(cancel, name); !status) return status;
    const auto* info = index.find(name);
    if (!info) return make_error(Errc::NotFound, "Wan VAE checkpoint: missing tensor '" + name + "'");
    if (info->dtype != DType::F32) {
      return make_error(Errc::Unsupported, "Wan VAE checkpoint: tensor '" + name + "' is " +
                                          dtype_name(info->dtype) + "; expected F32");
    }
    if (info->rank != shape.size() || !std::equal(shape.begin(), shape.end(), info->dims.begin())) {
      return make_error(Errc::InvalidArgument, "Wan VAE checkpoint: tensor '" + name + "' has an unexpected shape");
    }
    // Shapes come only from the bounded config, so these products cannot overflow.
    // A parser-produced index already proves this; check it also for caller-built indices.
    std::uint64_t count = 1;
    for (auto d : shape) count *= d;
    if (info->element_count != count || info->nbytes != count * sizeof(float)) {
      return make_error(Errc::Corrupt, "Wan VAE checkpoint: tensor '" + name + "' has inconsistent size metadata");
    }
    return {};
  }

  Status absent(const std::string& name) const {
    if (auto status = poll(cancel, name); !status) return status;
    if (index.find(name)) {
      return make_error(Errc::Unsupported, "Wan VAE checkpoint: unsupported layout tensor '" + name + "'");
    }
    return {};
  }
};

struct Payload {
  const SafetensorsFile& file;
  const std::function<bool()>& cancel;

  Status tensor(const std::string& name, Shape, std::vector<float>& target) const {
    if (auto status = poll(cancel, name); !status) return status;
    const auto* info = file.index().find(name);  // whole scope already preflighted
    auto bytes = file.tensor_bytes(*info);
    if (!bytes) {
      auto error = std::move(bytes).take_error();
      error.message = "Wan VAE checkpoint: tensor '" + name + "': " + error.message;
      return error;
    }
    if (auto status = poll(cancel, name); !status) return status;
    const auto count = static_cast<std::size_t>(info->element_count);
    target.resize(count);
    constexpr std::size_t chunk_elements = (1u << 20) / sizeof(float);
    for (std::size_t start = 0; start < count; start += chunk_elements) {
      // The first chunk was polled immediately before allocation; every later
      // chunk is polled before touching its mapped bytes. No aligned float casts.
      if (start != 0) {
        if (auto status = poll(cancel, name); !status) return status;
      }
      const auto end = start + std::min(chunk_elements, count - start);
      for (std::size_t i = start; i < end; ++i) {
        float value;
        std::memcpy(&value, bytes->data() + i * sizeof(float), sizeof(value));
        if (!std::isfinite(value)) {
          return make_error(Errc::Corrupt, "Wan VAE checkpoint: tensor '" + name + "' contains a non-finite value");
        }
        target[i] = value;
      }
    }
    return {};
  }

  Status absent(const std::string&) const { return {}; }
};

// One schema walker serves metadata preflight and materialization, so key/shape
// mappings cannot drift. Preflight builds only bounded small typed scaffolding
// (at most 12 decoder residuals); every scalar/weight vector stays empty.
template <class Visitor>
Status norm(Visitor& v, VaeNormWeights& w, const std::string& stem, std::size_t channels, bool spatial = false) {
  return spatial ? v.tensor(stem + ".gamma", {channels, 1, 1}, w.gamma)
                 : v.tensor(stem + ".gamma", {channels, 1, 1, 1}, w.gamma);
}

template <class Visitor>
Status conv(Visitor& v, VaeConvWeights& w, const std::string& stem, std::size_t out, std::size_t in,
            std::array<std::size_t, 3> kernel, bool spatial = false) {
  w.out_channels = out;
  w.in_channels = in;
  w.kernel = kernel;
  auto status = spatial ? v.tensor(stem + ".weight", {out, in, kernel[1], kernel[2]}, w.weight)
                        : v.tensor(stem + ".weight", {out, in, kernel[0], kernel[1], kernel[2]}, w.weight);
  if (!status) return status;
  return v.tensor(stem + ".bias", {out}, w.bias);
}

template <class Visitor>
Status absent_conv(Visitor& v, const std::string& stem) {
  if (auto status = v.absent(stem + ".weight"); !status) return status;
  return v.absent(stem + ".bias");
}

template <class Visitor>
Status residual(Visitor& v, VaeResidualWeights& w, const std::string& stem, std::size_t out, std::size_t in) {
  if (auto s = norm(v, w.norm1, stem + ".residual.0", in); !s) return s;
  if (auto s = conv(v, w.conv1, stem + ".residual.2", out, in, {3, 3, 3}); !s) return s;
  if (auto s = norm(v, w.norm2, stem + ".residual.3", out); !s) return s;
  if (auto s = conv(v, w.conv2, stem + ".residual.6", out, out, {3, 3, 3}); !s) return s;
  return in != out ? conv(v, w.shortcut, stem + ".shortcut", out, in, {1, 1, 1})
                   : absent_conv(v, stem + ".shortcut");
}

template <class Visitor>
Status middle(Visitor& v, VaeMiddleWeights& w, const std::string& stem, std::size_t channels) {
  if (auto s = residual(v, w.first, stem + ".0", channels, channels); !s) return s;
  if (auto s = norm(v, w.attention.norm, stem + ".1.norm", channels, true); !s) return s;
  if (auto s = conv(v, w.attention.qkv, stem + ".1.to_qkv", 3 * channels, channels, {1, 1, 1}, true); !s) return s;
  if (auto s = conv(v, w.attention.projection, stem + ".1.proj", channels, channels, {1, 1, 1}, true); !s) return s;
  return residual(v, w.second, stem + ".2", channels, channels);
}

template <class Visitor>
Status resample(Visitor& v, VaeResampleWeights& w, const std::string& stem, std::size_t channels,
                VaeResampleMode mode) {
  w.mode = mode;
  const bool up = mode == VaeResampleMode::Up2d || mode == VaeResampleMode::Up3d;
  if (auto s = conv(v, w.spatial, stem + ".resample.1", up ? channels / 2 : channels,
                    channels, {1, 3, 3}, true); !s) return s;
  if (mode == VaeResampleMode::Down2d || mode == VaeResampleMode::Up2d) {
    return absent_conv(v, stem + ".time_conv");
  }
  return conv(v, w.temporal, stem + ".time_conv", up ? 2 * channels : channels, channels, {3, 1, 1});
}

template <class Visitor>
Status encoder(Visitor& v, VaeEncoderWeights& w, const VaeConfig& c) {
  if (auto s = conv(v, w.input, "encoder.conv1", c.dim, 3, {3, 3, 3}); !s) return s;
  const std::array<std::size_t, 4> widths{c.dim, 2 * c.dim, 4 * c.dim, 4 * c.dim};
  std::size_t in = c.dim, index = 0;
  for (std::size_t stage = 0; stage < 4; ++stage) {
    auto& target = w.stages[stage];
    target.residuals.resize(c.num_res_blocks);
    for (auto& block : target.residuals) {
      if (auto s = residual(v, block, "encoder.downsamples." + std::to_string(index++), widths[stage], in); !s) return s;
      in = widths[stage];
    }
    const auto stem = "encoder.downsamples." + std::to_string(index++);
    if (stage != 3) {
      if (auto s = resample(v, target.resample, stem, in,
                           stage == 0 ? VaeResampleMode::Down2d : VaeResampleMode::Down3d); !s) return s;
    } else {
      if (auto s = absent_conv(v, stem + ".resample.1"); !s) return s;
      if (auto s = absent_conv(v, stem + ".time_conv"); !s) return s;
    }
  }
  if (auto s = middle(v, w.middle, "encoder.middle", 4 * c.dim); !s) return s;
  if (auto s = norm(v, w.head_norm, "encoder.head.0", 4 * c.dim); !s) return s;
  if (auto s = conv(v, w.head, "encoder.head.2", 2 * c.z_dim, 4 * c.dim, {3, 3, 3}); !s) return s;
  return conv(v, w.posterior, "conv1", 2 * c.z_dim, 2 * c.z_dim, {1, 1, 1});
}

template <class Visitor>
Status decoder(Visitor& v, VaeDecoderWeights& w, const VaeConfig& c) {
  if (auto s = conv(v, w.latent, "conv2", c.z_dim, c.z_dim, {1, 1, 1}); !s) return s;
  if (auto s = conv(v, w.input, "decoder.conv1", 4 * c.dim, c.z_dim, {3, 3, 3}); !s) return s;
  if (auto s = middle(v, w.middle, "decoder.middle", 4 * c.dim); !s) return s;
  const std::array<std::size_t, 4> widths{4 * c.dim, 4 * c.dim, 2 * c.dim, c.dim};
  std::size_t in = 4 * c.dim, index = 0;
  for (std::size_t stage = 0; stage < 4; ++stage) {
    auto& target = w.stages[stage];
    target.residuals.resize(c.num_res_blocks + 1);
    for (auto& block : target.residuals) {
      if (auto s = residual(v, block, "decoder.upsamples." + std::to_string(index++), widths[stage], in); !s) return s;
      in = widths[stage];
    }
    const auto stem = "decoder.upsamples." + std::to_string(index++);
    if (stage != 3) {
      if (auto s = resample(v, target.resample, stem, in,
                           stage == 2 ? VaeResampleMode::Up2d : VaeResampleMode::Up3d); !s) return s;
      in /= 2;
    } else {
      if (auto s = absent_conv(v, stem + ".resample.1"); !s) return s;
      if (auto s = absent_conv(v, stem + ".time_conv"); !s) return s;
    }
  }
  if (auto s = norm(v, w.head_norm, "decoder.head.0", c.dim); !s) return s;
  return conv(v, w.head, "decoder.head.2", 3, c.dim, {3, 3, 3});
}

}  // namespace

Status validate_vae_encoder_checkpoint(const SafetensorsIndex& index, const VaeConfig& config,
                                       const std::function<bool()>& cancel) {
  if (auto s = poll(cancel, "encoder"); !s) return s;
  if (auto s = bounded_config(config); !s) return s;
  Preflight visitor{index, cancel};
  VaeEncoderWeights scaffold;
  if (auto s = encoder(visitor, scaffold, config); !s) return s;
  return poll(cancel, "encoder");
}

Status validate_vae_decoder_checkpoint(const SafetensorsIndex& index, const VaeConfig& config,
                                       const std::function<bool()>& cancel) {
  if (auto s = poll(cancel, "decoder"); !s) return s;
  if (auto s = bounded_config(config); !s) return s;
  Preflight visitor{index, cancel};
  VaeDecoderWeights scaffold;
  if (auto s = decoder(visitor, scaffold, config); !s) return s;
  return poll(cancel, "decoder");
}

Result<VaeEncoderWeights> load_vae_encoder_weights(const SafetensorsFile& file, const VaeConfig& config,
                                                  const std::function<bool()>& cancel) {
  if (auto s = validate_vae_encoder_checkpoint(file.index(), config, cancel); !s) return std::move(s).take_error();
  Payload visitor{file, cancel};
  VaeEncoderWeights weights;
  if (auto s = encoder(visitor, weights, config); !s) return std::move(s).take_error();
  if (auto s = poll(cancel, "encoder"); !s) return std::move(s).take_error();
  return weights;
}

Result<VaeDecoderWeights> load_vae_decoder_weights(const SafetensorsFile& file, const VaeConfig& config,
                                                  const std::function<bool()>& cancel) {
  if (auto s = validate_vae_decoder_checkpoint(file.index(), config, cancel); !s) return std::move(s).take_error();
  Payload visitor{file, cancel};
  VaeDecoderWeights weights;
  if (auto s = decoder(visitor, weights, config); !s) return std::move(s).take_error();
  if (auto s = poll(cancel, "decoder"); !s) return std::move(s).take_error();
  return weights;
}

Result<VaeWeights> load_vae_weights(const SafetensorsFile& file, const VaeConfig& config,
                                   const std::function<bool()>& cancel) {
  if (auto s = validate_vae_encoder_checkpoint(file.index(), config, cancel); !s) return std::move(s).take_error();
  if (auto s = validate_vae_decoder_checkpoint(file.index(), config, cancel); !s) return std::move(s).take_error();
  Payload visitor{file, cancel};
  VaeWeights weights;
  if (auto s = encoder(visitor, weights.encoder, config); !s) return std::move(s).take_error();
  if (auto s = decoder(visitor, weights.decoder, config); !s) return std::move(s).take_error();
  if (auto s = poll(cancel, "VAE"); !s) return std::move(s).take_error();
  return weights;
}

}  // namespace zethus::models::wan22
