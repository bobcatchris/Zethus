#include "zethus/core/ph3_pipeline.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "zethus/core/h3_transformer.hpp"
#include "zethus/core/ph3_text.hpp"
#include "zethus/core/ph3_vae.hpp"
#include "zethus/media/image.hpp"

namespace zethus::core::ph3 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

Error fail(const std::string& message) { return make_error(Errc::Internal, message); }

// The offline parity harness: ZETHUS_PH3_DEBUG_DIR has a native run leave the text states, the seeded noise and the final
// latent behind as raw float32, ZETHUS_PH3_SIGMAS replaces the pinned ladder (a two-point ladder makes a one-model-call run),
// and ZETHUS_PH3_SKIP_VAE stops after the transformer so a diagnostic run never pays the decode.
void dump_f32(const char* dir, const char* name, const float* values, std::size_t count) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  std::ofstream out(std::filesystem::path(dir) / name, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(values), static_cast<std::streamsize>(count * sizeof(float)));
}

std::vector<double> env_sigmas() {
  const char* text = std::getenv("ZETHUS_PH3_SIGMAS");
  if (text == nullptr || *text == '\0') return {};
  std::vector<double> parsed;
  std::string_view rest(text);
  while (!rest.empty()) {
    const std::size_t comma = rest.find(',');
    const std::string token(rest.substr(0, comma));
    rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    parsed.push_back(std::stod(token));
  }
  return parsed;
}

}  // namespace

Result<Ph3ImageResult> generate_image(host::Context& context, const Ph3ImageFiles& files, const Ph3ImageJob& job,
                                      const Ph3Callbacks& callbacks) {
  const auto begun = Clock::now();
  Ph3ImageResult result;
  const auto cancelled = [&callbacks] { return callbacks.cancelled && callbacks.cancelled(); };
  const auto phase = [&callbacks](const char* name) {
    if (callbacks.phase) callbacks.phase(name);
  };

  if (job.prompt.empty()) return make_error(Errc::InvalidArgument, "ph3_image needs a nonempty prompt");
  const std::vector<double> ladder_override = env_sigmas();
  const std::vector<double>& sigmas = ladder_override.empty() ? job.sigmas : ladder_override;
  const char* debug_dir = std::getenv("ZETHUS_PH3_DEBUG_DIR");
  const bool skip_vae = std::getenv("ZETHUS_PH3_SKIP_VAE") != nullptr;
  if (sigmas.size() < 2) return make_error(Errc::InvalidArgument, "ph3_image needs the model's pinned sigma ladder");
  if (job.size_snap == 0) return make_error(Errc::InvalidArgument, "ph3_image's size snap cannot be zero");
  // The request's sides are multiples of the snap (32) and the VAE's spatial compression is 16: one latent cell a 16x16 pixel
  // block, so an N-px side asks for an N/16 latent extent (even for the H3 transformer's 2x2 patch).
  if (job.height % job.size_snap != 0 || job.width % job.size_snap != 0) {
    return make_error(Errc::InvalidArgument,
                      strf("ph3_image needs width and height in multiples of %u (got %ux%u)", job.size_snap, job.width, job.height));
  }
  const std::uint32_t latent_h = job.height / 16;
  const std::uint32_t latent_w = job.width / 16;
  if (latent_h == 0 || latent_w == 0) return make_error(Errc::InvalidArgument, "ph3_image needs a nonzero width and height");
  if (latent_h % 2 != 0 || latent_w % 2 != 0) {
    return make_error(Errc::InvalidArgument, "ph3_image needs a latent grid with even extents (the H3 patch is 2x2)");
  }
  if (job.attention == h3::AttentionChoice::Veda || job.attention == h3::AttentionChoice::Vsa) {
    return make_error(Errc::Unsupported, "ph3_image declares only the dense 'sdpa' and 'flash' attention modes");
  }
  if (job.attention == h3::AttentionChoice::Flash && job.activation != DType::BF16) {
    return make_error(Errc::Unsupported, "ph3_image attention 'flash' runs on bfloat16 activations; ask for 'sdpa'");
  }

  // ---- text: the 4B Qwen3-VL encoder and its P-H3 connector, both in this process.
  // The reference workflow presents the request as "Aspect ratio: W:H\nRequest: <prompt>" (the PH3 image model's own conditioning
  // carries the ratio); ZETHUS_PH3_RAW_PROMPT=1 hands the prompt through untouched.
  std::string presentation = job.prompt;
  if (std::getenv("ZETHUS_PH3_RAW_PROMPT") == nullptr) {
    std::uint32_t a = job.width != 0 ? job.width : 1, b = job.height != 0 ? job.height : 1;
    while (b != 0) {
      const std::uint32_t remainder = a % b;
      a = b;
      b = remainder;
    }
    presentation = "Aspect ratio: " + std::to_string(job.width / a) + ":" + std::to_string(job.height / a) + "\nRequest: " + job.prompt;
  }
  phase("ph3_text_encode");
  const Clock::time_point text_begun = Clock::now();
  auto text_result = Ph3TextEncoder::load(files.text_encoder, files.tokenizer, files.config, cancelled);
  if (!text_result) return std::move(text_result).take_error();
  auto encoder = std::move(text_result).value();
  auto encoded = encoder->encode(presentation, cancelled);
  if (!encoded) return std::move(encoded).take_error();
  if (cancelled()) return make_error(Errc::Cancelled, "ph3_image text encode cancelled");
  result.text_tokens = encoded->num_tokens;
  result.text_encode_ms = ms_between(text_begun, Clock::now());
  if (debug_dir != nullptr) dump_f32(debug_dir, "ph3_text_f32.bin", encoded->hidden_states.data(), encoded->hidden_states.size());
  encoder.reset();  // the 5 GB encoder has no further part in this job

  // Two checkpoints share this path: P-H3-Image (Pruna, rank-16 curve grid 4097, plain head, two audio latents)
  // and MiniMax-H3-Image (Comfy-Org / PotatoForge W4A4, rank-8 curve grid 1025, six PDD heads, no audio). The
  // transformer's AdaLN curve rank tells them apart; the VAE detects its own geometry from its weights.
  bool is_w4a4 = false;
  {
    auto tf = SafetensorsFile::open(files.transformer);
    if (tf) {
      const TensorInfo* curve = tf.value().index().find("adaln_t_table");
      if (curve != nullptr && curve->rank == 2 && curve->dims[1] == 8) is_w4a4 = true;
    }
  }

  h3::StagedJob input;
  input.text_dim = 5120;
  input.text_tokens = encoded->num_tokens;
  input.text_states = std::move(encoded->hidden_states);
  input.text_tags = encoded->tags;
  input.latent_frames = 1;
  input.latent_height = latent_h;
  input.latent_width = latent_w;
  input.audio_latents = is_w4a4 ? 0 : 2;  // P-H3 still spans two audio latents; MiniMax-H3-Image has none
  h3::generate_h3_latent_noise(static_cast<std::uint64_t>(job.seed), input.latent_frames, input.latent_height, input.latent_width,
                               input.audio_latents, input.video_noise, input.audio_noise);
  if (cancelled()) return make_error(Errc::Cancelled, "ph3_image noise draw cancelled");
  if (debug_dir != nullptr) dump_f32(debug_dir, "ph3_noise_f32.bin", input.video_noise.data(), input.video_noise.size());

  // ---- img2img: the start image is encoded with the in-core VAE encoder (the host arithmetic, exact and once per
  // job; nothing of it is mapped on the device, so the transformer maps freely after this). The ladder is cut to
  // the denoise fraction and the initial latent mixes the image's own latent with that much noise:
  // x = sigma_k * noise + (1 - sigma_k) * latent_image, the flow interpolation this route's Euler update assumes
  // (x += (sigma - sigma_next) * v). The sampler then runs the ladder's tail.
  std::uint32_t start_step = 0;  // the ladder index the sampler begins at (0 = text-to-image, the full ladder)
  if (!job.start_rgb.empty()) {
    const std::size_t wanted = static_cast<std::size_t>(3) * job.width * job.height;
    if (job.start_rgb.size() != wanted) {
      return make_error(Errc::InvalidArgument,
                        strf("ph3_image's start image must be [3, %u, %u] float planes (got %zu values)", job.width, job.height,
                             job.start_rgb.size()));
    }
    if (!(job.denoise > 0.0F) || job.denoise > 1.0F) {
      return make_error(Errc::InvalidArgument, "ph3_image's denoise must be a number above 0 and at most 1");
    }
    const std::size_t steps_total = sigmas.size() - 1;
    start_step = static_cast<std::uint32_t>(std::lround((1.0F - job.denoise) * static_cast<double>(steps_total)));
    if (start_step >= steps_total) start_step = static_cast<std::uint32_t>(steps_total - 1u);  // a tiny strength still runs one step
    phase("ph3_vae_encode");
    std::vector<float> start_latent_values;
    {
      // the device encoder: the start image is on the GPU for the ~2 TFLOP of the 6-level conv stack; its buffers
      // die with this scope, before the transformer maps.
      auto image_encoder = Ph3ImageVaeEncoder::load(files.video_vae, context, cancelled);
      if (!image_encoder) return std::move(image_encoder).take_error();
      // the encoder takes rgb in [-1, 1], interleaved [height, width, 3]; the job's planes are [3, height, width]
      std::vector<float> rgb_pm1(job.start_rgb.size());
      const std::size_t plane_size = static_cast<std::size_t>(job.width) * job.height;
      for (std::uint32_t y = 0; y < job.height; ++y) {
        for (std::uint32_t x = 0; x < job.width; ++x) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            rgb_pm1[(static_cast<std::size_t>(y) * job.width + x) * 3 + c] =
                job.start_rgb[static_cast<std::size_t>(c) * plane_size + static_cast<std::size_t>(y) * job.width + x] * 2.0F - 1.0F;
          }
        }
      }
      auto start_encoded = (*image_encoder)->encode(rgb_pm1, job.height, job.width, cancelled);
      if (!start_encoded) return std::move(start_encoded).take_error();
      if (cancelled()) return make_error(Errc::Cancelled, "ph3_image start-image encode cancelled");
      start_latent_values = std::move(start_encoded).value();  // [1, latent_h, latent_w, 24], channels last
    }  // the encoder's device buffers go out of scope here
    // the noise tape is [24, frames, h, w]; the encoder's answer permutes into it
    std::vector<float> image_latent(input.video_noise.size(), 0.0F);
    for (std::uint32_t c = 0; c < 24; ++c) {
      for (std::uint32_t y = 0; y < latent_h; ++y) {
        for (std::uint32_t x = 0; x < latent_w; ++x) {
          image_latent[(static_cast<std::size_t>(c) * latent_h + y) * latent_w + x] =
              start_latent_values[(static_cast<std::size_t>(y) * latent_w + x) * 24 + c];
        }
      }
    }
    const float sigma_start = static_cast<float>(sigmas[start_step]);
    for (std::size_t i = 0; i < input.video_noise.size(); ++i) {
      input.video_noise[i] = sigma_start * input.video_noise[i] + (1.0F - sigma_start) * image_latent[i];
    }
    if (debug_dir != nullptr) dump_f32(debug_dir, "ph3_img2img_init_f32.bin", input.video_noise.data(), input.video_noise.size());
  }

  h3::Schedule schedule;
  schedule.video.reserve(sigmas.size() - start_step);
  for (std::size_t i = start_step; i < sigmas.size(); ++i) {
    if (!std::isfinite(sigmas[i])) return make_error(Errc::InvalidArgument, "ph3_image's sigma ladder holds a non-finite value");
    schedule.video.push_back(static_cast<float>(sigmas[i]));
  }
  schedule.audio = schedule.video;

  // ---- transformer: PH3 uses the Eros-shaped H3 transformer (50 blocks, 4097x16 AdaLN curve, dense heads), with
  // no sparse module. The checkpoint carries the token refiner's two blocks (token_refiner.blocks.0/.1, beside the
  // blocks.N.* tensors the header listings usually fold away), and the reference runs them over the text rows.
  h3::TransformerDims dims = h3::eros_transformer_dims();
  if (is_w4a4) {
    dims.block.time_dim = 8;
    dims.adaln_curve_grid = 1025;
    dims.pdd_steps = 6;
    dims.pdd_sampler_steps = 6;
    dims.has_audio = false;
  }
  Result<h3::H3PipelineRunner> runner = h3::H3PipelineRunner::from_checkpoint(context, dims, files.transformer, {}, {});
  if (!runner) return std::move(runner).take_error();

  h3::PipelineJob pjob;
  pjob.native_input = std::move(input);
  pjob.native_schedule = std::move(schedule);
  pjob.export_latents = false;
  if (is_w4a4) {
    // the ladder is the checkpoint's PDD grid, so step i fuses head i alone (a one-hot plan). An img2img run
    // starts part way along it: the plans the run carries are the tail's, still one-hot on their own heads.
    // (sigmas, not schedule: the schedule vector was moved into the job two lines up.) The tail's step count:
    // the ladder holds N+1 points, the run runs its last N - start_step of them.
    const std::size_t n_steps = sigmas.size() - 1 - start_step;
    std::vector<std::vector<double>> plans(n_steps, std::vector<double>(dims.pdd_steps, 0.0));
    for (std::size_t i = 0; i < n_steps && start_step + i < dims.pdd_steps; ++i) plans[i][start_step + i] = 1.0;
    pjob.native_pdd_plans = std::move(plans);
  }
  // The Zethus head's velocity and the Euler update already match ComfyUI's sampler: ComfyUI negates the head
  // output and steps x += (sigma_next - sigma) * v, which equals this route's x += (sigma - sigma_next) * v_ours
  // (measured against ComfyUI's own model calls: cos -0.99992, the negation). The default +1 sign is correct.
  pjob.steps = static_cast<std::uint32_t>(sigmas.size() - start_step) - 1u;
  pjob.shift = 1.0;
  pjob.audio_shift = 1.0;
  pjob.fps = 24.0;
  pjob.grid_max_t = 1.0;
  pjob.resident_budget_mb = job.resident_budget_mb;
  pjob.seed = job.seed;
  pjob.attention = job.attention;
  pjob.activation = job.activation;
  pjob.engine_call_casts = job.engine_call_casts;
  // The H3 video run's own diagnostics, honoured here as well: ZETHUS_H3_TAPS=<directory> writes the first model call's tensors, and
  // ZETHUS_H3_TAP_BLOCKS=0,1,49 names the blocks whose output is kept.
  if (const char* taps = std::getenv("ZETHUS_H3_TAPS"); taps != nullptr && *taps != '\0') {
    pjob.tap_dir = std::filesystem::path(taps);
    if (const char* listed = std::getenv("ZETHUS_H3_TAP_BLOCKS"); listed != nullptr && *listed != '\0') {
      std::string_view rest(listed);
      while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        std::uint32_t block = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), block);
        if (item.empty() || parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size()) {
          return make_error(Errc::InvalidArgument, "ZETHUS_H3_TAP_BLOCKS is not a comma list of block numbers");
        }
        pjob.tap_blocks.push_back(block);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
      }
    }
  }
  // No staged geometry checks: the in-memory input already carries the grid, and PH3 has no audio stream.

  h3::PipelineCallbacks runner_callbacks;
  runner_callbacks.phase = callbacks.phase;
  runner_callbacks.step = callbacks.step;
  runner_callbacks.vram = callbacks.vram;
  runner_callbacks.cancelled = callbacks.cancelled;
  Result<h3::PipelineResult> done = runner->run(pjob, runner_callbacks);
  if (!done) return std::move(done).take_error();
  const std::size_t wanted_latent = static_cast<std::size_t>(24) * latent_h * latent_w;
  if (done->video_latent.size() != wanted_latent) {
    return fail("the PH3 transformer returned " + std::to_string(done->video_latent.size()) + " latent values, expected " +
                std::to_string(wanted_latent));
  }
  result.steps = done->steps;
  result.packed_tokens = done->packed_tokens;
  result.latent_height = latent_h;
  result.latent_width = latent_w;
  result.attention = done->attention;
  result.kernel = done->kernel;
  result.attention_note = done->attention_note;
  result.denoise_ms = done->timings.denoise_ms;
  result.vram_dedicated_peak_mb = done->vram_dedicated_peak_mb;

  // ---- the temporal-1 PH3 VAE. It is loaded only after the transformer's mapped weights have been released by the runner.
  // ZETHUS_PH3_LATENT_FILE (a diagnostic): decode a float32 latent from disk instead of the one just denoised, so the
  // native VAE can be held against the offline reference's product.
  if (const char* latent_file = std::getenv("ZETHUS_PH3_LATENT_FILE"); latent_file != nullptr && *latent_file != '\0') {
    std::ifstream in(latent_file, std::ios::binary);
    if (!in) return make_error(Errc::Io, std::string("cannot open ZETHUS_PH3_LATENT_FILE '") + latent_file + "'");
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<float>& foreign = done->video_latent;
    foreign.resize(bytes.size() / sizeof(float));
    if (foreign.size() != wanted_latent) {
      return fail("the latent file holds " + std::to_string(foreign.size()) + " values, expected " + std::to_string(wanted_latent));
    }
    std::memcpy(foreign.data(), bytes.data(), bytes.size());
  }
  if (debug_dir != nullptr) dump_f32(debug_dir, "ph3_final_latent_f32.bin", done->video_latent.data(), done->video_latent.size());
  if (skip_vae) {
    result.total_ms = ms_between(begun, Clock::now());
    phase("end_to_end");
    return result;
  }
  phase("ph3_vae_decode");
  const Clock::time_point vae_begun = Clock::now();
  auto vae = Ph3VideoVae::load(files.video_vae, cancelled, &context);
  if (!vae) return std::move(vae).take_error();
  auto rgb = (*vae)->decode(done->video_latent, 1, latent_h, latent_w, cancelled);
  if (!rgb) return std::move(rgb).take_error();
  if (cancelled()) return make_error(Errc::Cancelled, "ph3_image VAE decode cancelled");
  const std::uint32_t out_w = latent_w * 16;
  const std::uint32_t out_h = latent_h * 16;
  if (rgb->size() != static_cast<std::size_t>(3) * out_w * out_h) {
    return fail("the PH3 VAE returned " + std::to_string(rgb->size()) + " bytes, expected " +
                std::to_string(static_cast<std::size_t>(3) * out_w * out_h));
  }
  result.vae_decode_ms = ms_between(vae_begun, Clock::now());

  media::RgbaImage image;
  image.width = static_cast<int>(out_w);
  image.height = static_cast<int>(out_h);
  image.pixels.resize(static_cast<std::size_t>(out_w) * out_h * 4);
  // the VAE returns channel-major planes [3, out_h, out_w]; the RGBA image is pixel-interleaved
  const std::size_t plane = static_cast<std::size_t>(out_w) * out_h;
  for (std::size_t pixel = 0; pixel < plane; ++pixel) {
    const std::size_t dst = pixel * 4;
    image.pixels[dst] = (*rgb)[pixel];
    image.pixels[dst + 1] = (*rgb)[plane + pixel];
    image.pixels[dst + 2] = (*rgb)[2 * plane + pixel];
    image.pixels[dst + 3] = 255;
  }

  // ---- the media file is written here, in C++, by the same native media library the other image families use.
  phase("image_export");
  const Clock::time_point export_begun = Clock::now();
  if (job.output_file.empty()) return make_error(Errc::InvalidArgument, "ph3_image needs an output file");
  std::error_code ec;
  std::filesystem::create_directories(job.output_file.parent_path(), ec);
  if (ec) return make_error(Errc::Io, "cannot create the PH3 output directory: " + ec.message());
  auto written = media::write_image_file(job.output_file, image, 95, false, false);
  if (!written) return std::move(written).take_error();
  const std::uint64_t bytes = std::filesystem::file_size(job.output_file, ec);
  if (ec) return make_error(Errc::Io, "the PH3 image file could not be measured: " + ec.message());
  result.export_ms = ms_between(export_begun, Clock::now());
  result.output_file = job.output_file;
  result.file_size_bytes = bytes;
  result.width_out = out_w;
  result.height_out = out_h;
  result.total_ms = ms_between(begun, Clock::now());
  phase("end_to_end");
  return result;
}

}  // namespace zethus::core::ph3
