#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// ---------------------------------------------------------------------------------------------- video VAE

struct H3VideoVaeDims {
  std::uint32_t latent_channels{24};
  std::uint32_t rgb_channels{3};
  std::uint32_t temporal_scale{4};
  std::uint32_t spatial_scale{16};
};

struct H3VideoVaeOptions {
  DType activation{DType::BF16};
  std::uint32_t tile_size{256};
  std::uint32_t tile_overlap{32};
  bool enable_tiling{true};
};

class H3VideoVae {
 public:
  static Result<std::unique_ptr<H3VideoVae>> open(
      host::Context& ctx,
      const std::filesystem::path& checkpoint_path,
      const H3VideoVaeOptions& options = {});

  virtual ~H3VideoVae() = default;

  // Encode [frames, height, width, 3] RGB float32 [-1, 1] -> [1, 24, latent_t, latent_h, latent_w] float32
  virtual Result<std::vector<float>> encode(
      std::span<const float> rgb_data,
      std::uint32_t frames,
      std::uint32_t height,
      std::uint32_t width,
      const std::function<bool()>& cancel = {}) = 0;

  // Encode single keyframe [height, width, 3] -> [1, 24, 1, latent_h, latent_w] float32
  virtual Result<std::vector<float>> encode_keyframe(
      std::span<const float> rgb_data,
      std::uint32_t height,
      std::uint32_t width,
      const std::function<bool()>& cancel = {}) = 0;

  // Decode [1, 24, latent_t, latent_h, latent_w] float32 -> [frames, height, width, 3] uint8 RGB frames
  virtual Result<std::vector<std::uint8_t>> decode(
      std::span<const float> latent_data,
      std::uint32_t target_frames,
      std::uint32_t latent_height,
      std::uint32_t latent_width,
      const std::function<bool()>& cancel = {}) = 0;

  virtual const H3VideoVaeDims& dims() const noexcept = 0;
};

// ---------------------------------------------------------------------------------------------- audio VAE

class H3AudioVae {
 public:
  static Result<std::unique_ptr<H3AudioVae>> open(
      host::Context& ctx,
      const std::filesystem::path& checkpoint_path);

  virtual ~H3AudioVae() = default;

  // Decode [1, 32, 2, audio_latents] float32 -> [samples, 2] stereo float32 PCM (-1.0 to 1.0)
  // trimmed to target_samples + tail_samples (32 kHz)
  virtual Result<std::vector<float>> decode(
      std::span<const float> latent_data,
      std::uint32_t audio_latents,
      std::uint32_t target_samples,
      const std::function<bool()>& cancel = {}) = 0;
};

// --------------------------------------------------------------------------------------------------- mux

struct H3MuxJob {
  std::string ffmpeg{"ffmpeg"};
  std::filesystem::path output_file;
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t frames{0};
  double fps{24.0};
  std::uint32_t sample_rate{32000};
  std::string codec{"h264+aac"};
};

Status mux_h3_video(
    const H3MuxJob& job,
    std::span<const std::uint8_t> rgb_frames,
    std::span<const float> stereo_pcm,
    const std::function<bool()>& cancel = {});

}  // namespace zethus::h3
