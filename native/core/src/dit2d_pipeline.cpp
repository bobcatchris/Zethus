// Native 2D DiT pipeline. No worker, no torch, no fabricated image: a job that cannot be run
// (no staged text states, no backend plugin, an unported family) is refused by name. The whole
// image path - deterministic latent, flow-match ladder, DiT, VAE, PNG - is native code.
#include "zethus/core/dit2d_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/dit2d_k2_dit.hpp"
#include "zethus/core/dit2d_qwen21_dit.hpp"
#include "zethus/core/dit2d_qwen_vae.hpp"
#include "zethus/core/h3_text.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/media/geometry.hpp"
#include "zethus/media/image.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace zethus::core::dit2d {
namespace {

bool is_qwen21(std::string_view family) {
  return family == "qwen21_base" || family == "qwen21_turbo" || family == "qwen21_noctq";
}

Result<host::Plugin> load_plugin(const PipelineFiles& files) {
  if (files.plugin_dir.empty()) {
    return make_error(Errc::Unsupported, "dit2d: no backend plugin directory is configured; refusing to fake an image");
  }
  std::string backend = files.backend;
  if (backend.empty()) {
    const std::vector<std::string> found = host::discover_plugins(files.plugin_dir);
    backend = std::find(found.begin(), found.end(), "hip") != found.end() ? "hip" : "mock";
  }
  return host::Plugin::load(host::plugin_path(files.plugin_dir, backend));
}

std::vector<double> ladder_for(std::string_view family, std::uint32_t steps, std::uint64_t tokens) {
  if (family == "qwen21_turbo") {
    std::vector<double> s(models::dit2d::qwen21_turbo_sigmas().begin(), models::dit2d::qwen21_turbo_sigmas().end());
    return s;
  }
  if (is_qwen21(family)) return models::dit2d::flowmatch_ladder(steps);
  // Krea 2: x1/x2 are the worker's (256/8)^2 and (1280/8)^2 patch counts.
  return models::dit2d::krea2_ladder(static_cast<std::uint32_t>(tokens), steps, 1024u, 25600u);
}

Result<media::RgbaImage> to_image(const wan22::VaeTensor& rgb, std::uint32_t width, std::uint32_t height) {
  const std::size_t pixels = static_cast<std::size_t>(width) * height;
  if (rgb.shape.c < 3 || rgb.shape.t != 1 || rgb.shape.h != height || rgb.shape.w != width || rgb.values.size() < 3 * pixels) {
    return make_error(Errc::Corrupt, "dit2d: the VAE did not return one [3, H, W] frame");
  }
  media::RgbaImage img;
  img.width = static_cast<int>(width);
  img.height = static_cast<int>(height);
  img.pixels.resize(pixels * 4);
  for (std::size_t p = 0; p < pixels; ++p) {
    for (std::uint32_t c = 0; c < 3; ++c) {
      const float v = (rgb.values[c * pixels + p] + 1.0F) * 127.5F;
      img.pixels[p * 4 + c] = static_cast<std::uint8_t>(std::clamp(v, 0.0F, 255.0F));
    }
    img.pixels[p * 4 + 3] = 255u;
  }
  return img;
}

}  // namespace

Dit2dPipeline::Dit2dPipeline(PipelineFiles files, models::dit2d::FamilySpec spec)
    : files_(std::move(files)), spec_(std::move(spec)) {}

Dit2dPipeline::~Dit2dPipeline() = default;

Result<PipelineOutcome> Dit2dPipeline::run(const PipelineJob& job, const CancelFn& cancel,
                                           const PipelineCallbacks& callbacks) {
  const auto emit_phase = [&](const char* name) {
    if (callbacks.phase) callbacks.phase(name);
  };
  const auto emit_vram = [&](const host::Context& context) {
    if (!callbacks.vram) return;
    const double mb = static_cast<double>(context.allocation_stats().live_bytes) / (1024.0 * 1024.0);
    callbacks.vram(mb);
  };
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled before execution started");
  }
  const Result<models::dit2d::StillPlan> plan_res = models::dit2d::plan(spec_.id, {job.width, job.height, job.steps});
  if (!plan_res) return plan_res.error();
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during setup");

  if (files_.transformer.empty()) {
    return make_error(Errc::Unsupported, "dit2d: native 2D DiT execution is not implemented (no model loaded, no image written)");
  }
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled before the text stage");

  const auto begun = std::chrono::steady_clock::now();
  emit_phase("cold_load");
  Result<host::Plugin> plugin = load_plugin(files_);
  if (!plugin) return std::move(plugin).take_error();
  Result<host::Context> ctx = plugin.value().create_context(0);
  if (!ctx) return std::move(ctx).take_error();

  // ---- stage 1: the text states. Either staged states, or the job's token ids through the native Qwen3-VL
  // encoder. There is no third route: without one of them the job is refused, never fabricated. No checkpoint of the
  // denoise stage is opened until they exist (Z-819): one stage's pages in host RAM at a time.
  std::vector<float> text = job.text_hidden;
  std::uint32_t text_tokens = job.text_tokens;
  if (text.empty()) {
    if (job.token_ids.empty()) {
      return make_error(Errc::Unsupported, "dit2d: no staged text states and no token ids; refusing to fabricate an embedding");
    }
    if (files_.text_encoder.empty()) {
      return make_error(Errc::Unsupported, "dit2d: token ids present but no text encoder checkpoint is configured");
    }
    emit_phase("text_encode");
    const std::span<const std::int32_t> ids(job.token_ids.data(), job.token_ids.size());
    const bool krea_family = !is_qwen21(spec_.id);
    if (krea_family) {
      // Krea 2 consumes the Qwen3-VL 4B mid-layer stack [tokens, 12, 2560]: the gateway's conditioning
      // template (34-token system/user prefix, the prompt, a 5-token assistant suffix), the worker's
      // selected layers (2, 5, ..., 35 as hidden-state indices, i.e. 1, 4, ..., 34 zero-indexed) captured
      // after each block, the 34 template prefix rows dropped - backend/engine/models/krea2/krea2_main.py
      // (Qwen3VLConditioner.forward stacks torch.stack(mid_results, dim=2) and slices off the prefix).
      static constexpr std::uint32_t kSelect[12] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34};
      constexpr std::uint32_t kPrefix = 34, kLayers = 12, kHidden = 2560;
      const std::vector<std::uint32_t> capture(std::begin(kSelect), std::end(kSelect));
      Result<h3::EncodedPrompt> encoded = h3::encode_text_from_ids(ctx.value(), files_.text_encoder, ids, cancel, {}, capture);
      if (!encoded) return std::move(encoded).take_error();
      if (encoded.value().run.tokens <= kPrefix) {
        return make_error(Errc::InvalidArgument, "dit2d: the Krea conditioning is shorter than its 34-token template prefix");
      }
      text_tokens = encoded.value().run.tokens - kPrefix;
      text.assign(static_cast<std::size_t>(text_tokens) * kLayers * kHidden, 0.0F);
      for (std::uint32_t s = 0; s < kLayers; ++s) {
        const std::string want = "L" + std::to_string(kSelect[s]) + ".out";
        const auto found = std::find_if(encoded.value().run.stages.begin(), encoded.value().run.stages.end(),
                                        [&](const ltx25::BlockStage& stage) { return stage.name == want; });
        if (found == encoded.value().run.stages.end()) {
          return make_error(Errc::Corrupt, "dit2d: the encoder returned no '" + want + "' capture for the Krea mid-layer stack");
        }
        if (found->values.size() != static_cast<std::size_t>(encoded.value().run.tokens) * kHidden) {
          return make_error(Errc::Corrupt, "dit2d: the '" + want + "' capture is not [tokens, 2560]");
        }
        for (std::uint32_t t = 0; t < text_tokens; ++t) {
          const float* src = found->values.data() + static_cast<std::size_t>(t + kPrefix) * kHidden;
          float* dst = text.data() + (static_cast<std::size_t>(t) * kLayers + s) * kHidden;
          std::memcpy(dst, src, kHidden * sizeof(float));
        }
      }
    } else {
      // Qwen21 consumes the Qwen3-VL 8B final states [tokens, 4096]: the last layer's output with NO
      // final norm (the reference disables the model's norm with a forward hook and reads
      // hidden_states[-1], backend/engine/models/qwen21/prompt.py). The reference's t2i template starts
      // with a fixed 14-token system turn the gateway's prestage sends and the reference drops
      // (_drop_idx); the core drops exactly those rows - but only when they are really there, so a
      // caller that sends bare prompt tokens (an older gateway, a probe) keeps every row it sent.
      static constexpr std::int32_t kQwen21System[14] = {151644, 8948, 198, 1092, 30782, 408, 323, 23643,
                                                        279, 3897, 9934, 13, 151645, 198};
      constexpr std::uint32_t kPrefix = 14, kHidden = 4096;
      Result<h3::EncodedPrompt> encoded = h3::encode_text_from_ids(ctx.value(), files_.text_encoder, ids, cancel);
      if (!encoded) return std::move(encoded).take_error();
      const bool has_system_prefix = encoded.value().run.tokens >= kPrefix &&
          std::equal(kQwen21System, kQwen21System + kPrefix, job.token_ids.data());
      const std::uint32_t drop = has_system_prefix ? kPrefix : 0;
      if (encoded.value().run.tokens <= drop) {
        return make_error(Errc::InvalidArgument, "dit2d: the Qwen21 conditioning is empty once its template prefix is dropped");
      }
      text_tokens = encoded.value().run.tokens - drop;
      const std::vector<float>& states = encoded.value().run.states;
      if (states.size() != static_cast<std::size_t>(encoded.value().run.tokens) * kHidden) {
        return make_error(Errc::Corrupt, "dit2d: the 8B encoder's states are not [tokens, 4096]");
      }
      text.assign(states.begin() + static_cast<std::ptrdiff_t>(drop) * kHidden, states.end());
    }
  }
  const bool krea = !is_qwen21(spec_.id);
  // Qwen21 wants the final hidden states [tokens, 4096]; Krea wants the Qwen3-VL mid-layer stack
  // [tokens, 12, 2560]. Neither is invented from a prompt string.
  constexpr std::uint32_t kQwenHidden = 4096, kKreaLayers = 12, kKreaHidden = 2560;
  const std::uint32_t per_token = krea ? kKreaLayers * kKreaHidden : kQwenHidden;
  if (text_tokens == 0 || text.size() != static_cast<std::size_t>(text_tokens) * per_token) {
    return make_error(Errc::InvalidArgument,
                      krea ? "dit2d: Krea text must be the [tokens, 12, 2560] mid-layer stack"
                           : "dit2d: the text states are not [tokens, 4096]");
  }
  if (!job.negative_text_hidden.empty() &&
      job.negative_text_hidden.size() != text.size()) {
    return make_error(Errc::InvalidArgument, "dit2d: the negative text states have a different shape");
  }
  const bool cfg = !job.negative_text_hidden.empty() && job.guide_scale > 1.0F;

  const std::uint32_t gh = plan_res->height / 16, gw = plan_res->width / 16;
  if (gh == 0 || gw == 0) return make_error(Errc::InvalidArgument, "dit2d: the snapped image is smaller than one latent patch");
  const std::size_t tokens = static_cast<std::size_t>(gh) * gw;
  if (files_.vae.empty()) {
    return make_error(Errc::Unsupported, "dit2d: no VAE checkpoint configured; refusing to fabricate an image");
  }

  // The text stage is over: the encoder gave the card back on its way out and its checkpoint is unmapped. The pages
  // it read go back to the OS here, before the denoise stage opens its own mapping.
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif

  // ---- img2img pre-stage: the start image is encoded with the in-core Qwen VAE encoder (its buffers die with
  // this scope, before the transformer maps). The ladder is cut to the denoise fraction below and the initial
  // latent mixes the image's own latent with that much noise: x = sigma_k * noise + (1 - sigma_k) * latent
  // (the flow interpolation this route's Euler update assumes), exactly as the PH3 route does it.
  std::vector<float> start_latent;
  std::uint32_t img2img_start_step = 0;
  if (!job.start_rgb.empty()) {
    const std::size_t wanted = static_cast<std::size_t>(3) * plan_res->width * plan_res->height;
    if (job.start_rgb.size() != wanted) {
      return make_error(Errc::InvalidArgument,
                        strf("dit2d: the start image must be [3, %u, %u] float planes (got %zu values)",
                             plan_res->width, plan_res->height, job.start_rgb.size()));
    }
    if (!(job.denoise > 0.0F) || job.denoise > 1.0F) {
      return make_error(Errc::InvalidArgument, "dit2d: denoise must be a number above 0 and at most 1");
    }
    if (plan_res->width % 32 != 0 || plan_res->height % 32 != 0) {
      return make_error(Errc::InvalidArgument, "dit2d: img2img needs both sides to be multiples of 32 (the VAE patch grid)");
    }
    emit_phase("vae_encode");
    Result<SafetensorsFile> vae_enc_file = SafetensorsFile::open(files_.vae);
    if (!vae_enc_file) return std::move(vae_enc_file).take_error();
    // the encoder takes rgb in [-1, 1], interleaved [height, width, 3]; the job's planes are [3, height, width]
    std::vector<float> rgb_pm1(job.start_rgb.size());
    const std::size_t plane_size = static_cast<std::size_t>(plan_res->width) * plan_res->height;
    for (std::uint32_t y = 0; y < plan_res->height; ++y) {
      for (std::uint32_t x = 0; x < plan_res->width; ++x) {
        for (std::uint32_t c = 0; c < 3; ++c) {
          rgb_pm1[(static_cast<std::size_t>(y) * plan_res->width + x) * 3 + c] =
              job.start_rgb[static_cast<std::size_t>(c) * plane_size + static_cast<std::size_t>(y) * plan_res->width + x] * 2.0F - 1.0F;
        }
      }
    }
    // Each family encodes in its own latent space: qwen21_* through the 64-channel encoder,
    // the Krea families through the 16-channel Wan-shaped one (their decoder's space).
    Result<std::vector<float>> encoded = [&]() -> Result<std::vector<float>> {
      if (krea) {
        Result<QwenVaeEncoder16> enc16 = QwenVaeEncoder16::create(ctx.value(), vae_enc_file.value());
        if (!enc16) return std::move(enc16).take_error();
        return enc16.value().encode(rgb_pm1, plan_res->height, plan_res->width);
      }
      Result<QwenVaeEncoder> enc64 = QwenVaeEncoder::create(ctx.value(), vae_enc_file.value());
      if (!enc64) return std::move(enc64).take_error();
      return enc64.value().encode(rgb_pm1, plan_res->height, plan_res->width);
    }();
    if (!encoded) return std::move(encoded).take_error();
    if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during start-image encode");
    start_latent = std::move(encoded).value();
    if (start_latent.size() != tokens * 64) {
      return make_error(Errc::Corrupt, "dit2d: the start image encoded to the wrong latent size");
    }
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }

  // ---- stage 2: denoise. The transformer mapping, the adapters and the DiT live from here to the release after the
  // ladder. The DiT streams one block at a time and reads the mapping and the adapters through raw pointers, so it
  // is the first to go.
  Result<SafetensorsFile> file = SafetensorsFile::open(files_.transformer);
  if (!file) return std::move(file).take_error();
  std::optional<models::AdapterStack> stack;
  if (!job.adapters.empty()) {
    Result<models::AdapterStack> opened = models::AdapterStack::open(spec_.id, files_.checkpoint_root, job.adapters);
    if (!opened) return std::move(opened).take_error();
    stack.emplace(std::move(opened).value());
  }
  std::uint64_t resident_budget_bytes = 0;
  if (Result<host::BackendDescription> desc = plugin.value().describe(); desc && desc.value().device) {
    if (Result<host::DeviceInfo> info = ctx.value().info(); info && info.value().total_memory_bytes > 0) {
      const auto& dev = info.value();
      constexpr std::uint64_t kHeadroom = 9216ull * 1024ull * 1024ull;
      const std::uint64_t cap55 = (dev.total_memory_bytes / 100ull) * 55ull;
      const std::uint64_t avail = dev.free_memory_bytes > 0 ? std::min(dev.free_memory_bytes, dev.total_memory_bytes)
                                                            : dev.total_memory_bytes;
      const std::uint64_t after_headroom = avail > kHeadroom ? (avail - kHeadroom) : 0;
      resident_budget_bytes = std::min(cap55, after_headroom);
    }
  }
  const std::uint32_t blocks = job.block_count ? job.block_count : (krea ? 28u : 32u);
  std::optional<Qwen21DiT> qwen_dit;
  std::optional<K2DiT> krea_dit;
  if (krea) {
    Result<K2DiT> made = K2DiT::create(ctx.value(), file.value(), blocks, stack ? &stack.value() : nullptr,
                                       resident_budget_bytes);
    if (!made) return std::move(made).take_error();
    krea_dit.emplace(std::move(made).value());
  } else {
    Result<Qwen21DiT> made = Qwen21DiT::create(ctx.value(), file.value(), blocks, stack ? &stack.value() : nullptr,
                                              resident_budget_bytes);
    if (!made) return std::move(made).take_error();
    qwen_dit.emplace(std::move(made).value());
  }
  // When every block is resident in VRAM, the transformer mmap is no longer needed during denoise:
  // close it and trim the host working set before step 1.
  const std::uint32_t resident_blocks = krea ? krea_dit->resident_block_count() : qwen_dit->resident_block_count();
  const std::uint64_t resident_weight_bytes = krea ? krea_dit->resident_weight_bytes() : 0;
  const bool all_resident = resident_blocks == blocks;
  if (all_resident) {
    file->close();
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }

  emit_vram(ctx.value());
  Result<std::vector<float>> latent = h3::torch_randn_f32(static_cast<std::uint64_t>(job.seed), tokens * 64);
  if (!latent) return std::move(latent).take_error();
  const std::vector<double> sigmas = ladder_for(spec_.id, plan_res->steps, tokens);
  if (sigmas.size() < 2) return make_error(Errc::Corrupt, "dit2d: the family's sigma ladder is empty");
  const std::uint32_t total_steps = static_cast<std::uint32_t>(sigmas.size() - 1);
  if (!start_latent.empty()) {
    img2img_start_step = static_cast<std::uint32_t>(
        std::lround((1.0F - job.denoise) * static_cast<double>(total_steps)));
    if (img2img_start_step >= total_steps) img2img_start_step = total_steps - 1u;
    const float sigma_start = static_cast<float>(sigmas[img2img_start_step]);
    for (std::size_t i = 0; i < latent.value().size(); ++i) {
      latent.value()[i] = sigma_start * latent.value()[i] + (1.0F - sigma_start) * start_latent[i];
    }
  }
  emit_phase("denoise");
  for (std::size_t step = img2img_start_step; step + 1 < sigmas.size(); ++step) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during denoise");
    const auto step_begun = std::chrono::steady_clock::now();
    const double t = sigmas[step];
    auto predict = [&](const std::vector<float>& states) -> Result<std::vector<float>> {
      if (krea) return krea_dit.value().run(latent.value(), states, t, gh, gw);
      return qwen_dit.value().run(latent.value(), states, gh, gw, t);
    };
    Result<std::vector<float>> velocity = predict(text);
    if (!velocity) return std::move(velocity).take_error();
    if (cfg) {
      Result<std::vector<float>> negative = predict(job.negative_text_hidden);
      if (!negative) return std::move(negative).take_error();
      for (std::size_t i = 0; i < velocity->size(); ++i) {
        (*velocity)[i] = negative.value()[i] + job.guide_scale * ((*velocity)[i] - negative.value()[i]);
      }
    }
    models::dit2d::euler_update(*latent, *velocity, t, sigmas[step + 1]);
    const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_begun).count();
    if (callbacks.step) callbacks.step(static_cast<std::uint32_t>(step + 1), total_steps, step_s);
    emit_vram(ctx.value());
  }
  if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled before decode");

  // ---- stage 2 is over. The DiT's device buffers, the adapters' LoRA mappings and the transformer mapping (every
  // page the block streaming touched) are given back before the VAE stage loads anything; the working-set trim comes
  // after the frees, where it has something to hand back.
  std::vector<models::AdapterOutcome> adapter_outcomes;
  if (stack) {
    const auto outcomes = stack->outcomes();
    adapter_outcomes.assign(outcomes.begin(), outcomes.end());
  }
  krea_dit.reset();
  qwen_dit.reset();
  stack.reset();
  file.value().close();
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  emit_vram(ctx.value());

  // ---- stage 3: decode. The VAE mapping and its decoder live to the release below; nothing of the denoise stage
  // is left beside them.
  std::optional<SafetensorsFile> vae_file;
  {
    Result<SafetensorsFile> opened = SafetensorsFile::open(files_.vae);
    if (!opened) return std::move(opened).take_error();
    vae_file.emplace(std::move(opened).value());
  }
  std::optional<QwenVaeDecoder> vae;
  {
    Result<QwenVaeDecoder> made = QwenVaeDecoder::create(ctx.value(), vae_file.value(), gh, gw);
    if (!made) return std::move(made).take_error();
    vae.emplace(std::move(made).value());
  }
  emit_phase("vae_decode");
  emit_vram(ctx.value());
  Result<wan22::VaeTensor> rgb = vae.value().decode(latent.value());
  if (!rgb) return std::move(rgb).take_error();
  emit_vram(ctx.value());

  // The peak is read before the context goes: with the stages taking turns it is the larger stage alone, not the two
  // of them together. The VAE stage's release hands the card back before the export runs, which is host only; what
  // the plugin answers to the destruction has nobody left to tell (the image is already decoded).
  const std::size_t peak_bytes = ctx.value().allocation_stats().peak_live_bytes;
  vae.reset();
  vae_file.reset();
  emit_vram(ctx.value());
  (void)ctx.value().destroy();
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif

  // ---- export: host only, with the card given back.
  emit_phase("export");
  Result<media::RgbaImage> img = to_image(rgb.value(), plan_res->width, plan_res->height);
  if (!img) return std::move(img).take_error();
  Result<std::vector<std::uint8_t>> png = media::encode_png(img.value(), /*keep_alpha=*/false);
  if (!png) return std::move(png).take_error();
  if (!job.output_file.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(job.output_file.parent_path(), ec);
    std::ofstream out(job.output_file, std::ios::binary | std::ios::trunc);
    if (!out) return make_error(Errc::Io, "dit2d: cannot open '" + job.output_file.string() + "' for writing");
    out.write(reinterpret_cast<const char*>(png->data()), static_cast<std::streamsize>(png->size()));
    out.flush();
    if (!out) return make_error(Errc::Io, "dit2d: writing '" + job.output_file.string() + "' failed");
  }
  emit_phase("end_to_end");

  PipelineOutcome outcome;
  outcome.served_width = plan_res->width;
  outcome.served_height = plan_res->height;
  outcome.steps_executed = total_steps - img2img_start_step;
  outcome.blocks_resident = resident_blocks;
  outcome.resident_weight_bytes = resident_weight_bytes;
  outcome.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
  outcome.peak_memory_bytes = peak_bytes;
  outcome.format = "png";
  outcome.adapters = std::move(adapter_outcomes);
  return outcome;
}

}  // namespace zethus::core::dit2d
