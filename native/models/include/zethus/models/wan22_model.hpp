#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/models/wan22_block.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models::wan22 {

inline constexpr std::uint32_t kLatentChannels = 16;
inline constexpr std::uint32_t kMaskChannels = 4;
inline constexpr std::uint32_t kInputChannels = 36;

struct ModelConfig {
  BlockConfig block;
  std::uint32_t frequency_dim{256};
  std::uint32_t text_dim{4096};
  std::uint32_t text_tokens{512};
  std::uint32_t blocks{40};
};

struct ModelGrid {
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};
};

struct ModelWeights {
  LinearWeights patch;
  LinearWeights time_in, time_out, time_projection;
  LinearWeights text_in, text_out;
  LinearWeights head;
  std::vector<float> head_modulation;
};

Result<std::vector<float>> i2v_input(const ModelGrid& grid, std::span<const float> noisy,
                                   std::span<const float> mask, std::span<const float> image);
Result<std::vector<float>> timestep_embedding(std::uint32_t dimension, std::int64_t timestep);
Result<std::vector<float>> patch_embedding(const ModelGrid& grid, const LinearWeights& weights,
                                         std::span<const float> input);
Result<std::vector<float>> unpatchify(const ModelGrid& grid, std::span<const float> patches);

// All video tensors are [channels, frames, height, width]; hidden/context rows are channel-last.
using ModelBlockFn = std::function<Status(std::uint32_t, const ModelGrid&, std::span<const float>,
                                         std::span<const float>, std::span<const float>, std::span<float>)>;

Result<std::vector<float>> model_forward(const ModelConfig& config, const ModelWeights& weights,
                                        const ModelGrid& grid, std::int64_t timestep,
                                        std::span<const float> input, std::span<const float> text,
                                        const ModelBlockFn& block, const std::function<bool()>& cancel = {});

}  // namespace zethus::models::wan22
