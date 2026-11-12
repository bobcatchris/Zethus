#include "zethus/models/wan22_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace zethus::models::wan22 {
namespace {

bool finite(std::span<const float> values) {
  return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}

Result<std::uint32_t> positions(const ModelGrid& grid) {
  constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) / kInputChannels;
  std::uint64_t count = grid.frames;
  if (count == 0 || grid.height == 0 || grid.width == 0 || grid.height % 2 != 0 || grid.width % 2 != 0 ||
      count > limit / grid.height || count * grid.height > limit / grid.width) {
    return make_error(Errc::InvalidArgument, "wan22 model: latent grid must be nonempty, spatially even and bounded");
  }
  count *= static_cast<std::uint64_t>(grid.height) * grid.width;
  return static_cast<std::uint32_t>(count);
}

bool linear_shape(const LinearWeights& weights, std::uint32_t output, std::uint32_t input) {
  return weights.out == output && weights.in == input &&
         weights.weight.size() == static_cast<std::size_t>(output) * input && weights.bias.size() == output &&
         finite(weights.weight) && finite(weights.bias);
}

std::vector<float> project(const LinearWeights& weights, std::span<const float> input, std::uint32_t rows) {
  std::vector<float> output(static_cast<std::size_t>(rows) * weights.out);
  linear(input.data(), weights.weight.data(), weights.bias.data(), rows, weights.in, weights.out, output.data());
  return output;
}

void silu(std::span<float> values) {
  for (float& value : values) value = value / (1.0f + std::exp(-value));
}

}  // namespace

Result<std::vector<float>> i2v_input(const ModelGrid& grid, std::span<const float> noisy,
                                   std::span<const float> mask, std::span<const float> image) {
  auto count = positions(grid);
  if (!count) return std::move(count).take_error();
  if (noisy.size() != static_cast<std::size_t>(*count) * kLatentChannels ||
      image.size() != noisy.size() || mask.size() != static_cast<std::size_t>(*count) * kMaskChannels ||
      !finite(noisy) || !finite(mask) || !finite(image)) {
    return make_error(Errc::InvalidArgument, "wan22 model: expected finite 16-channel noisy/image and 4-channel mask tensors");
  }
  std::vector<float> input;
  input.reserve(noisy.size() + mask.size() + image.size());
  input.insert(input.end(), noisy.begin(), noisy.end());
  input.insert(input.end(), mask.begin(), mask.end());
  input.insert(input.end(), image.begin(), image.end());
  return input;
}

Result<std::vector<float>> timestep_embedding(std::uint32_t dimension, std::int64_t timestep) {
  if (dimension == 0 || dimension > 256 || dimension % 2 != 0 || timestep < 0 || timestep > 1000) {
    return make_error(Errc::InvalidArgument, "wan22 model: invalid sinusoid width or integer timestep");
  }
  const auto half = dimension / 2;
  std::vector<float> output(dimension);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float frequency = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(half));
    const float angle = static_cast<float>(timestep) * frequency;
    output[i] = std::cos(angle);
    output[i + half] = std::sin(angle);
  }
  return output;
}

Result<std::vector<float>> patch_embedding(const ModelGrid& grid, const LinearWeights& weights,
                                         std::span<const float> input) {
  auto count = positions(grid);
  if (!count) return std::move(count).take_error();
  if (weights.out == 0 || weights.out > 5120 || !linear_shape(weights, weights.out, kInputChannels * 4) ||
      input.size() != static_cast<std::size_t>(*count) * kInputChannels || !finite(input)) {
    return make_error(Errc::InvalidArgument, "wan22 model: invalid (1,2,2) patch weights or 36-channel input");
  }
  const std::uint32_t rows = *count / 4;
  if (static_cast<std::uint64_t>(rows) * weights.out > std::numeric_limits<std::int32_t>::max()) {
    return make_error(Errc::LimitExceeded, "wan22 model: patch output exceeds the element limit");
  }
  std::vector<float> patches(static_cast<std::size_t>(rows) * kInputChannels * 4);
  for (std::uint32_t frame = 0; frame < grid.frames; ++frame) {
    for (std::uint32_t y = 0; y < grid.height / 2; ++y) {
      for (std::uint32_t x = 0; x < grid.width / 2; ++x) {
        const auto row = (static_cast<std::size_t>(frame) * (grid.height / 2) + y) * (grid.width / 2) + x;
        for (std::uint32_t channel = 0; channel < kInputChannels; ++channel) {
          for (std::uint32_t dy = 0; dy < 2; ++dy) {
            for (std::uint32_t dx = 0; dx < 2; ++dx) {
              const auto source = ((static_cast<std::size_t>(channel) * grid.frames + frame) * grid.height + y * 2 + dy) * grid.width + x * 2 + dx;
              patches[row * kInputChannels * 4 + channel * 4 + dy * 2 + dx] = input[source];
            }
          }
        }
      }
    }
  }
  return project(weights, patches, rows);
}

Result<std::vector<float>> unpatchify(const ModelGrid& grid, std::span<const float> patches) {
  auto count = positions(grid);
  if (!count) return std::move(count).take_error();
  if (patches.size() != static_cast<std::size_t>(*count) * kLatentChannels || !finite(patches)) {
    return make_error(Errc::InvalidArgument, "wan22 model: invalid 64-column output patches");
  }
  std::vector<float> output(patches.size());
  for (std::uint32_t frame = 0; frame < grid.frames; ++frame) {
    for (std::uint32_t y = 0; y < grid.height / 2; ++y) {
      for (std::uint32_t x = 0; x < grid.width / 2; ++x) {
        const auto row = (static_cast<std::size_t>(frame) * (grid.height / 2) + y) * (grid.width / 2) + x;
        for (std::uint32_t dy = 0; dy < 2; ++dy) {
          for (std::uint32_t dx = 0; dx < 2; ++dx) {
            for (std::uint32_t channel = 0; channel < kLatentChannels; ++channel) {
              const auto target = ((static_cast<std::size_t>(channel) * grid.frames + frame) * grid.height + y * 2 + dy) * grid.width + x * 2 + dx;
              output[target] = patches[row * 64 + (dy * 2 + dx) * kLatentChannels + channel];
            }
          }
        }
      }
    }
  }
  return output;
}

Result<std::vector<float>> model_forward(const ModelConfig& config, const ModelWeights& weights,
                                        const ModelGrid& grid, std::int64_t timestep,
                                        std::span<const float> input, std::span<const float> text,
                                        const ModelBlockFn& block, const std::function<bool()>& cancel) {
  auto count = positions(grid);
  if (!count) return std::move(count).take_error();
  const auto dim = config.block.dim;
  if (dim == 0 || dim > 5120 || config.block.num_heads == 0 || dim % config.block.num_heads != 0 ||
      config.block.head_dim() != 128 || config.block.ffn_dim == 0 || config.block.ffn_dim > 13824 ||
      !std::isfinite(config.block.eps) || config.block.eps <= 0 || config.blocks == 0 || config.blocks > 40 ||
      config.text_dim == 0 || config.text_dim > 4096 || config.text_tokens == 0 || config.text_tokens > 512 ||
      text.size() % config.text_dim != 0 || text.size() / config.text_dim > config.text_tokens || !finite(text) || !block ||
      static_cast<std::uint64_t>(*count / 4) * dim > std::numeric_limits<std::int32_t>::max() ||
      !linear_shape(weights.patch, dim, kInputChannels * 4) ||
      !linear_shape(weights.time_in, dim, config.frequency_dim) || !linear_shape(weights.time_out, dim, dim) ||
      !linear_shape(weights.time_projection, dim * 6, dim) ||
      !linear_shape(weights.text_in, dim, config.text_dim) || !linear_shape(weights.text_out, dim, dim) ||
      !linear_shape(weights.head, 64, dim) || weights.head_modulation.size() != static_cast<std::size_t>(dim) * 2 ||
      !finite(weights.head_modulation)) {
    return make_error(Errc::InvalidArgument, "wan22 model: invalid configuration, global weights, text or block callback");
  }
  const auto cancelled = [&]() { return cancel && cancel(); };
  if (cancelled()) return make_error(Errc::Cancelled, "wan22 model: cancelled before embeddings");
  auto sinusoid = timestep_embedding(config.frequency_dim, timestep);
  if (!sinusoid) return std::move(sinusoid).take_error();
  auto e = project(weights.time_in, *sinusoid, 1);
  silu(e);
  e = project(weights.time_out, e, 1);
  auto modulated = e;
  silu(modulated);
  modulated = project(weights.time_projection, modulated, 1);
  // Padding after projection would discard the learned response of each all-zero UMT5 row.
  std::vector<float> padded(static_cast<std::size_t>(config.text_tokens) * config.text_dim, 0.0f);
  std::copy(text.begin(), text.end(), padded.begin());
  auto context = project(weights.text_in, padded, config.text_tokens);
  for (float& value : context) value = gelu_tanh(value);
  context = project(weights.text_out, context, config.text_tokens);
  auto hidden = patch_embedding(grid, weights.patch, input);
  if (!hidden) return std::move(hidden).take_error();
  const ModelGrid patch_grid{grid.frames, grid.height / 2, grid.width / 2};
  std::vector<float> next(hidden->size());
  for (std::uint32_t index = 0; index < config.blocks; ++index) {
    if (cancelled()) return make_error(Errc::Cancelled, "wan22 model: cancelled before block");
    auto status = block(index, patch_grid, *hidden, modulated, context, next);
    if (!status) return std::move(status).take_error();
    if (!finite(next)) return make_error(Errc::Corrupt, "wan22 model: non-finite block output");
    hidden->swap(next);
  }
  if (cancelled()) return make_error(Errc::Cancelled, "wan22 model: cancelled before head");
  layer_norm(hidden->data(), nullptr, nullptr, config.block.eps, *count / 4, dim, next.data());
  for (std::size_t i = 0; i < next.size(); ++i) {
    const auto channel = i % dim;
    const float shift = weights.head_modulation[channel] + e[channel];
    const float scale = weights.head_modulation[dim + channel] + e[channel];
    next[i] = next[i] * (1.0f + scale) + shift;
  }
  auto patches = project(weights.head, next, *count / 4);
  if (!finite(patches)) return make_error(Errc::Corrupt, "wan22 model: non-finite output head");
  if (cancelled()) return make_error(Errc::Cancelled, "wan22 model: cancelled after head");
  return unpatchify(grid, patches);
}

}  // namespace zethus::models::wan22
