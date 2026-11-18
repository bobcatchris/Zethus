#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::ph3 {

struct Ph3VaeConfig {
  std::uint32_t latent_channels{24};
  std::uint32_t patch_size{16};
  std::uint32_t patch_size_t{1};
  std::uint32_t dim{2048};
  std::uint32_t heads{32};
  std::uint32_t head_dim{64};
  std::uint32_t rotary_dim{48};
  std::uint32_t rope_dims{3};  // 3 = P-H3 (t,h,w at a fixed time); 2 = MiniMax-H3-Image (h,w)
  std::uint32_t layers{36};
  std::uint32_t ffn_inner{8192};
  std::uint32_t register_tokens{4};
  float norm_eps{1e-5F};
  double rope_theta{100.0};
};

class Ph3VideoVae {
 public:
  // A context present selects the device decode: the transformer runs on the GPU in spatial tiles (the reference's
  // 256-pixel tiles with 64-pixel overlaps), the host path stays for the parity harness.
  static Result<std::unique_ptr<Ph3VideoVae>> load(const std::filesystem::path& checkpoint_path,
                                                   const std::function<bool()>& cancel = {},
                                                   host::Context* context = nullptr);

  virtual ~Ph3VideoVae() = default;

  virtual Result<std::vector<float>> encode(std::span<const float> rgb,
                                            std::uint32_t frames,
                                            std::uint32_t height,
                                            std::uint32_t width,
                                            const std::function<bool()>& cancel = {}) = 0;

  virtual Result<std::vector<std::uint8_t>> decode(std::span<const float> latent,
                                                   std::uint32_t latent_frames,
                                                   std::uint32_t latent_height,
                                                   std::uint32_t latent_width,
                                                   const std::function<bool()>& cancel = {}) = 0;
};

// The image VAE's encoder, run on the device: an img2img job loads it, encodes the start image once, and drops
// it before the transformer maps its weights. The arithmetic is the host encode's (the reference EncoderFCN3D:
// 3x3 spatial convs with a reflect pad, the truncated temporal tap of a one-frame clip, 32-group norms) with the
// group statistics made from the activation through two GEMMs against a ones vector and each norm's per-channel
// gain folded into the following convolution's input channels.
class Ph3ImageVaeEncoder {
 public:
  static Result<std::unique_ptr<Ph3ImageVaeEncoder>> load(const std::filesystem::path& checkpoint_path,
                                                          host::Context& context,
                                                          const std::function<bool()>& cancel = {});

  virtual ~Ph3ImageVaeEncoder() = default;

  // rgb interleaved [1, height, width, 3] in [-1, 1] (the host encode's convention); the answer is the same
  // layout the host encode returns: [1, height/16, width/16, 24] normalized latent values.
  virtual Result<std::vector<float>> encode(std::span<const float> rgb, std::uint32_t height, std::uint32_t width,
                                            const std::function<bool()>& cancel = {}) = 0;
};

}  // namespace zethus::core::ph3
