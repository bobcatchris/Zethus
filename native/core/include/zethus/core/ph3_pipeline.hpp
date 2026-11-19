// The 100% in-core P-H3 Image path. The gateway does not encode text, does not draw noise, does not decode a VAE and does not mux:
// the core loads the PH3 text encoder, hands its states and a seeded noise tape straight to the H3 transformer, runs the model's
// own manual sigma ladder, and decodes the final latent with the PH3 temporal-1 VAE into a PNG. No staged file exists on this path.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::ph3 {

struct Ph3ImageFiles {
  std::filesystem::path transformer;
  std::filesystem::path text_encoder;
  std::filesystem::path tokenizer;
  std::filesystem::path config;
  std::filesystem::path video_vae;
};

struct Ph3ImageJob {
  std::string prompt;
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t size_snap{32};
  // The manifest's pinned ladder, including both ends (nine values for the eight-step model).
  std::vector<double> sigmas;
  std::int64_t seed{0};
  h3::AttentionChoice attention{h3::AttentionChoice::Flash};
  DType activation{DType::BF16};
  bool engine_call_casts{true};
  std::filesystem::path output_file;
  // img2img: the start image's RGB planes [3, height, width] in [0, 1], channel-major (empty for text-to-image), and
  // the fraction of the ladder to run (1 = the full ladder from pure noise, as always; 0.5 = the last half of it,
  // from the start image's latent mixed with that much noise). The image is encoded with the in-core VAE encoder.
  std::vector<float> start_rgb;
  float denoise{1.0F};
  // The gateway's resident budget (SETTINGS resident_budget_mb): the H3 transformer's weight cache fills to exactly
  // this many MiB, instead of what was free less the job's computed reserve. 0: the computed budget, as always.
  std::uint32_t resident_budget_mb{0};
};

struct Ph3Callbacks {
  std::function<void(const char*)> phase;
  std::function<void(std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double step_seconds)> step;
  std::function<void(double dedicated_mb)> vram;
  std::function<bool()> cancelled;
};

struct Ph3ImageResult {
  std::filesystem::path output_file;
  std::uint64_t file_size_bytes{0};
  std::uint32_t width_out{0};
  std::uint32_t height_out{0};
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t text_tokens{0};
  std::uint32_t steps{0};
  std::uint32_t packed_tokens{0};
  h3::AttentionChoice attention{h3::AttentionChoice::Flash};
  std::string kernel;
  std::string attention_note;
  double text_encode_ms{0.0};
  double denoise_ms{0.0};
  double vae_decode_ms{0.0};
  double export_ms{0.0};
  double total_ms{0.0};
  double vram_dedicated_peak_mb{0.0};
};

Result<Ph3ImageResult> generate_image(host::Context& context, const Ph3ImageFiles& files, const Ph3ImageJob& job,
                                      const Ph3Callbacks& callbacks);

}  // namespace zethus::core::ph3
