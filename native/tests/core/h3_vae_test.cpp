#include "zethus/core/h3_vae.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using fixtures::build_file;
using fixtures::make_tensor;

std::filesystem::path write_synthetic_video_vae_checkpoint() {
  const std::filesystem::path dir = zt::scratch_dir() / "h3_vae_test";
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "minimax_h3_video_vae_mock.safetensors";
  const std::vector<std::uint8_t> bytes = build_file(
      {make_tensor("decoder.proj_out.weight", DType::BF16, {16, 16}, 1)},
      {{"format", "pt"}});
  zt::write_file(path, bytes);
  return path;
}

std::filesystem::path write_synthetic_audio_vae_checkpoint() {
  const std::filesystem::path dir = zt::scratch_dir() / "h3_vae_test";
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "MiniMax-H3-audio_vae_mock.safetensors";
  const std::vector<std::uint8_t> bytes = build_file(
      {make_tensor("dec_in_proj.weight", DType::F32, {16, 16}, 2)},
      {{"format", "pt"}});
  zt::write_file(path, bytes);
  return path;
}

}  // namespace

ZT_TEST(h3_vae, video_vae_dims_and_encode_decode) {
  const std::filesystem::path ckpt = write_synthetic_video_vae_checkpoint();
  host::Context* dummy_ctx = reinterpret_cast<host::Context*>(0x20);

  Result<std::unique_ptr<H3VideoVae>> vae = H3VideoVae::open(*dummy_ctx, ckpt);
  ZT_REQUIRE_OK(vae);

  const H3VideoVaeDims& dims = (*vae)->dims();
  ZT_CHECK_EQ(dims.latent_channels, 24u);
  ZT_CHECK_EQ(dims.rgb_channels, 3u);
  ZT_CHECK_EQ(dims.temporal_scale, 4u);
  ZT_CHECK_EQ(dims.spatial_scale, 16u);

  // Encode 5 frames at 64x64 RGB (temporal scale 4 -> 2 latent frames; spatial scale 16 -> 4x4)
  constexpr std::uint32_t kFrames = 5;
  constexpr std::uint32_t kHeight = 64;
  constexpr std::uint32_t kWidth = 64;
  std::vector<float> rgb(kFrames * kHeight * kWidth * 3u, 0.5f);

  Result<std::vector<float>> encoded = (*vae)->encode(rgb, kFrames, kHeight, kWidth);
  ZT_REQUIRE_OK(encoded);
  // Expected shape: [1, 24, 2, 4, 4] -> 24 * 2 * 4 * 4 = 768 elements
  ZT_CHECK_EQ(encoded->size(), 768u);

  // Keyframe encode: 1 frame at 64x64
  Result<std::vector<float>> keyframe = (*vae)->encode_keyframe(std::span<const float>(rgb.data(), kHeight * kWidth * 3u), kHeight, kWidth);
  ZT_REQUIRE_OK(keyframe);
  // Expected shape: [1, 24, 1, 4, 4] -> 384 elements
  ZT_CHECK_EQ(keyframe->size(), 384u);

  // Decode latents back to RGB: [1, 24, 2, 4, 4] -> 5 frames, 64x64x3 uint8
  Result<std::vector<std::uint8_t>> decoded = (*vae)->decode(*encoded, kFrames, 4u, 4u);
  ZT_REQUIRE_OK(decoded);
  ZT_CHECK_EQ(decoded->size(), static_cast<std::size_t>(kFrames * kHeight * kWidth * 3u));
}

ZT_TEST(h3_vae, audio_vae_decode_and_trim) {
  const std::filesystem::path ckpt = write_synthetic_audio_vae_checkpoint();
  host::Context* dummy_ctx = reinterpret_cast<host::Context*>(0x20);

  Result<std::unique_ptr<H3AudioVae>> vae = H3AudioVae::open(*dummy_ctx, ckpt);
  ZT_REQUIRE_OK(vae);

  // 10 audio latent columns -> 10 * 800 = 8000 stereo samples
  constexpr std::uint32_t kAudioLatents = 10;
  // Latent shape: [1, 32, 2, 10] = 640 elements
  std::vector<float> latents(32u * 2u * kAudioLatents, 0.1f);

  Result<std::vector<float>> pcm = (*vae)->decode(latents, kAudioLatents, 8000u);
  ZT_REQUIRE_OK(pcm);
  // 8000 samples * 2 channels = 16000 floats
  ZT_CHECK_EQ(pcm->size(), 16000u);

  // Verify all samples are finite and bounded in [-1, 1]
  for (float sample : *pcm) {
    ZT_CHECK(std::isfinite(sample));
    ZT_CHECK(sample >= -1.0f && sample <= 1.0f);
  }

  // Test trimming to target_samples = 4500
  Result<std::vector<float>> trimmed = (*vae)->decode(latents, kAudioLatents, 4500u);
  ZT_REQUIRE_OK(trimmed);
  ZT_CHECK_EQ(trimmed->size(), 9000u);
}

ZT_TEST(h3_vae, mux_validation) {
  H3MuxJob job;
  job.ffmpeg = "no_such_ffmpeg_program_xyz";
  job.output_file = "";
  std::vector<std::uint8_t> frames(100, 0);

  // Empty output file
  Status s1 = mux_h3_video(job, frames, {});
  ZT_CHECK_EQ(s1.error().code, Errc::InvalidArgument);

  // Empty frames
  job.output_file = zt::scratch_dir() / "test.mp4";
  Status s2 = mux_h3_video(job, {}, {});
  ZT_CHECK_EQ(s2.error().code, Errc::InvalidArgument);

  // Program not found
  Status s3 = mux_h3_video(job, frames, {});
  ZT_CHECK(!s3.ok());
}
