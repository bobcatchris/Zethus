// Native 2D DiT pipeline. No worker, no torch, no fabricated image: a job that cannot be run
// (no staged text states, no backend plugin, an unported family) is refused by name. The whole
// image path - deterministic latent, flow-match ladder, DiT, VAE, PNG - is native code.
#include "zethus/core/dit2d_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
#include "zethus/core/h3_vision.hpp"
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

std::vector<double> ladder_for(std::string_view family, std::uint32_t steps, std::uint64_t tokens) {
  if (family == "qwen21_turbo") {
    std::vector<double> s(models::dit2d::qwen21_turbo_sigmas().begin(), models::dit2d::qwen21_turbo_sigmas().end());
    return s;
  }
  if (is_qwen21(family)) return models::dit2d::flowmatch_ladder(steps);
  // Krea 2: the reference bends at x1 = (256 // align)^2 and x2 = (1280 // align)^2 with
  // align = compression(8) * patch(2) = 16 (krea2_main.py) - the same align the pipeline's
  // grid (width / 16) divides by, so seq_len and the anchors live on one scale. The old
  // align-8 hardcode (1024 / 25600) bent every Krea job's ladder off the reference's.
  constexpr std::uint32_t align = 16;  // compression(8) * patch(2)
  return models::dit2d::krea2_ladder(static_cast<std::uint32_t>(tokens), steps,
                                     (256u / align) * (256u / align), (1280u / align) * (1280u / align));
}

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

  // Stage unload (the fleet's one-stage-at-a-time rule, enforced): freeing a stage's buffers
  // is not enough on WDDM - the driver keeps the freed segments committed to this process, so
  // the next stage's allocations stack on top of the last stage's cache until the card pages
  // into host RAM (the live Krea-conditioning guard-stop: 1.47 GB shared). Destroying the
  // context returns every segment at once; the next stage starts from a fresh context.
  std::size_t peak_live_bytes = 0;
  const auto unload_stage = [&]() -> Result<void> {
    if (Status s = ctx.value().synchronize(); !s.ok()) return std::move(s).take_error();
    peak_live_bytes = std::max(peak_live_bytes, ctx.value().allocation_stats().peak_live_bytes);
    (void)ctx.value().destroy();
    ctx = plugin.value().create_context(0);
    if (!ctx) return std::move(ctx).take_error();
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
    return {};
  };

  // ---- stage 1: the text states. Either staged states, or the job's token ids through the native Qwen3-VL
  // encoder. There is no third route: without one of them the job is refused, never fabricated. No checkpoint of the
  // denoise stage is opened until they exist (Z-819): one stage's pages in host RAM at a time.
  std::vector<float> text = job.text_hidden;
  std::vector<float> negative_text_hidden = job.negative_text_hidden;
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
      // Conditioning grounding (edit/style/pose): the gateway's ids carry one
      // <|vision_start|><|image_pad|>xN<|vision_end|> span per picture after the prefix; the
      // tower's merged rows replace the pad embeddings (the reference's masked_scatter), and
      // the mrope axes split over the picture rows. No picture, no tower, no span.
      std::vector<h3::TextVisual> visuals;
      std::vector<std::vector<float>> grounding_store;
      if (!job.cond_pictures.empty()) {
        if (job.vision_checkpoint.empty()) {
          return make_error(Errc::Unsupported,
                            "dit2d: conditioning pictures need the Qwen3-VL vision checkpoint, none is configured");
        }
        Result<SafetensorsFile> vision_file = SafetensorsFile::open(job.vision_checkpoint);
        if (!vision_file) return std::move(vision_file).take_error();
        const std::filesystem::path vision_config = job.vision_checkpoint.parent_path() / "config.json";
        Result<h3::vision::VisionDims> vdims = h3::vision::read_vision_dims(vision_config, vision_file.value());
        if (!vdims) return std::move(vdims).take_error();
        Result<h3::vision::VisionEncoder> tower_r =
            h3::vision::VisionEncoder::create(ctx.value(), vdims.value(), DType::BF16, vision_file.value());
        if (!tower_r) return std::move(tower_r).take_error();
        std::optional<h3::vision::VisionEncoder> tower;
        tower.emplace(std::move(tower_r).value());
        emit_phase("vision_encode");
        constexpr std::int32_t kVisionStart = 151652, kVisionEnd = 151653;
        std::uint32_t cursor = kPrefix;
        for (const PipelineJob::CondPicture& pic : job.cond_pictures) {
          const std::vector<float>& planes = pic.planes;
          // planes are [3, pic_h, pic_w] in [0, 1] at the picture's own size; the tower path
          // wants 8-bit RGB.
          const std::uint32_t ph = pic.height, pw = pic.width;
          std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(ph) * pw * 3);
          for (std::size_t p = 0; p < static_cast<std::size_t>(ph) * pw; ++p) {
            for (std::uint32_t c = 0; c < 3; ++c) {
              const float v = planes[static_cast<std::size_t>(c) * ph * pw + p];
              rgb8[p * 3 + c] = static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0F), 0L, 255L));
            }
          }
          // The reference caps grounding pictures at a 768 edge before the processor resize;
          // the gateway's pad counts use the same cap, and this path recomputes the grid from
          // the capped size so the two agree (a mismatch refuses by name below).
          std::uint32_t cap_h = ph, cap_w = pw;
          if (std::max(ph, pw) > 768) {
            const double s = 768.0 / static_cast<double>(std::max(ph, pw));
            // The reference (and the gateway's span mirror) size the cap with Python round()
            // (banker's rounding); nearbyint matches, lround would differ at exact .5 ties.
            cap_h = std::max(1u, static_cast<std::uint32_t>(std::nearbyint(static_cast<double>(ph) * s)));
            cap_w = std::max(1u, static_cast<std::uint32_t>(std::nearbyint(static_cast<double>(pw) * s)));
          }
          std::vector<std::uint8_t> capped;
          const std::uint8_t* rgb_ptr = rgb8.data();
          if (cap_h != ph || cap_w != pw) {
            // The reference caps with PIL Lanczos on uint8 (krea2_main.py:339) BEFORE the
            // processor's bicubic-AA smart resize. A float bicubic-AA cap here double-resizes
            // with the wrong kernel family; its pixel deltas amplify ~10x through tower+LM
            // into the stack (measured rel 0.17 vs the processor chain) and flip the chaotic
            // DiT into speckle. Match the reference order: Lanczos cap on uint8, then
            // picture_patches' bicubic-AA smart resize below.
            media::RgbaImage src_img;
            src_img.width = static_cast<int>(pw);
            src_img.height = static_cast<int>(ph);
            src_img.pixels.resize(static_cast<std::size_t>(ph) * pw * 4);
            for (std::size_t p = 0; p < static_cast<std::size_t>(ph) * pw; ++p) {
              src_img.pixels[p * 4 + 0] = rgb8[p * 3 + 0];
              src_img.pixels[p * 4 + 1] = rgb8[p * 3 + 1];
              src_img.pixels[p * 4 + 2] = rgb8[p * 3 + 2];
              src_img.pixels[p * 4 + 3] = 255;
            }
            auto resized = media::resize_rgba(src_img, static_cast<int>(cap_w), static_cast<int>(cap_h),
                                              media::ResizeFilter::Lanczos);
            if (!resized) return std::move(resized).take_error();
            const media::RgbaImage& dst_img = resized.value();
            capped.resize(static_cast<std::size_t>(cap_h) * cap_w * 3);
            for (std::size_t p = 0; p < static_cast<std::size_t>(cap_h) * cap_w; ++p) {
              capped[p * 3 + 0] = dst_img.pixels[p * 4 + 0];
              capped[p * 3 + 1] = dst_img.pixels[p * 4 + 1];
              capped[p * 3 + 2] = dst_img.pixels[p * 4 + 2];
            }
            rgb_ptr = capped.data();
          }
          h3::vision::PictureGrid grid;
          Result<std::vector<float>> patches =
              h3::vision::picture_patches(std::span<const std::uint8_t>(rgb_ptr, static_cast<std::size_t>(cap_h) * cap_w * 3),
                                          cap_h, cap_w, &grid);
          if (!patches) return std::move(patches).take_error();
          Result<h3::vision::VisionResult> feats =
              tower.value().run(patches.value(), grid.grid_h, grid.grid_w, cancel);
          if (!feats) return std::move(feats).take_error();
          if (feats.value().merged.size() != static_cast<std::size_t>(grid.tokens()) * kHidden) {
            return make_error(Errc::Corrupt, "dit2d: the vision tower returned the wrong merged width for Krea grounding");
          }
          // The gateway's ids put <|vision_start|> then the pads then <|vision_end|>: skip
          // the start marker row, which is where the first placeholder sits.
          if (cursor >= ids.size() || ids[cursor] != kVisionStart) {
            return make_error(Errc::Corrupt, "dit2d: the conditioning ids carry no vision span where the picture sits");
          }
          ++cursor;  // <|vision_start|>
          h3::TextVisual span;
          span.start = cursor;
          span.rows = grid.merged_rows();
          span.cols = grid.merged_cols();
          grounding_store.push_back(std::move(feats.value().merged));
          span.merged = grounding_store.back();
          for (std::vector<float>& deep : feats.value().deepstack) {
            grounding_store.push_back(std::move(deep));
            span.deepstack.push_back(grounding_store.back());
          }
          cursor += span.rows * span.cols;
          if (cursor >= ids.size() || ids[cursor] != kVisionEnd) {
            return make_error(Errc::Corrupt, "dit2d: the conditioning ids do not bracket the picture's placeholders");
          }
          ++cursor;  // <|vision_end|>
          visuals.push_back(std::move(span));
        }
        vision_file.value().close();
        // The tower's context goes before the text encoder allocates (stage unload): its
        // weights and scratch return to the driver instead of stacking under the LM.
        tower.reset();
        if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();
      }
      Result<h3::EncodedPrompt> encoded =
          h3::encode_text_from_ids(ctx.value(), files_.text_encoder, ids, cancel, {}, capture, visuals);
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
      // CFG leg (guide_scale > 1): the negative prompt's stack through the same encoder, with the
      // same grounding visuals (the reference encodes the negative with the grounding images too,
      // krea2_main.py _encode_prompts(negative_prompts, images=grounding_images)). The negative
      // ids carry the same vision spans at the same rows, so the spans apply verbatim.
      if (job.guide_scale > 1.0F && !job.negative_token_ids.empty()) {
        const std::span<const std::int32_t> neg_ids(job.negative_token_ids.data(),
                                                    job.negative_token_ids.size());
        Result<h3::EncodedPrompt> neg_encoded =
            h3::encode_text_from_ids(ctx.value(), files_.text_encoder, neg_ids, cancel, {}, capture, visuals);
        if (!neg_encoded) return std::move(neg_encoded).take_error();
        if (neg_encoded.value().run.tokens <= kPrefix) {
          return make_error(Errc::InvalidArgument,
                            "dit2d: the Krea negative conditioning is shorter than its 34-token template prefix");
        }
        const std::uint32_t neg_tokens = neg_encoded.value().run.tokens - kPrefix;
        negative_text_hidden.assign(static_cast<std::size_t>(neg_tokens) * kLayers * kHidden, 0.0F);
        for (std::uint32_t s = 0; s < kLayers; ++s) {
          const std::string want = "L" + std::to_string(kSelect[s]) + ".out";
          const auto found = std::find_if(neg_encoded.value().run.stages.begin(),
                                          neg_encoded.value().run.stages.end(),
                                          [&](const ltx25::BlockStage& stage) { return stage.name == want; });
          if (found == neg_encoded.value().run.stages.end()) {
            return make_error(Errc::Corrupt,
                              "dit2d: the encoder returned no '" + want + "' capture for the Krea negative stack");
          }
          if (found->values.size() != static_cast<std::size_t>(neg_encoded.value().run.tokens) * kHidden) {
            return make_error(Errc::Corrupt, "dit2d: the '" + want + "' capture is not [tokens, 2560]");
          }
          for (std::uint32_t t = 0; t < neg_tokens; ++t) {
            const float* src = found->values.data() + static_cast<std::size_t>(t + kPrefix) * kHidden;
            float* dst = negative_text_hidden.data() + (static_cast<std::size_t>(t) * kLayers + s) * kHidden;
            std::memcpy(dst, src, kHidden * sizeof(float));
          }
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
  if (!negative_text_hidden.empty() && negative_text_hidden.size() % per_token != 0) {
    return make_error(Errc::InvalidArgument, "dit2d: the negative text states are not whole token rows");
  }
  const bool cfg = !negative_text_hidden.empty() && job.guide_scale > 1.0F;

  const std::uint32_t gh = plan_res->height / 16, gw = plan_res->width / 16;
  if (gh == 0 || gw == 0) return make_error(Errc::InvalidArgument, "dit2d: the snapped image is smaller than one latent patch");
  const std::size_t tokens = static_cast<std::size_t>(gh) * gw;
  if (files_.vae.empty()) {
    return make_error(Errc::Unsupported, "dit2d: no VAE checkpoint configured; refusing to fabricate an image");
  }

  // The text stage is over: the encoder gave the card back on its way out and its checkpoint is unmapped. The pages
  // it read go back to the OS here, and the context goes too (stage unload), before the VAE
  // encode or the denoise stage opens its own mapping on a fresh context.
  if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();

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

  // ---- conditioning latents (Krea edit/style/pose): each picture encodes at the target size
  // (the reference's resize_to_target path) into packed DiT tokens the denoise stage prepends.
  std::vector<float> cond_tokens;
  std::vector<CondSpan> cond_spans;
  if (!job.cond_pictures.empty()) {
    if (!krea) {
      return make_error(Errc::InvalidArgument, "dit2d: conditioning pictures are a Krea-family input");
    }
    emit_phase("vae_encode");
    Result<SafetensorsFile> vae_enc_file = SafetensorsFile::open(files_.vae);
    if (!vae_enc_file) return std::move(vae_enc_file).take_error();
    Result<QwenVaeEncoder16> enc16 = QwenVaeEncoder16::create(ctx.value(), vae_enc_file.value());
    if (!enc16) return std::move(enc16).take_error();
    const std::size_t plane_size = static_cast<std::size_t>(plan_res->width) * plan_res->height;
    for (const PipelineJob::CondPicture& pic : job.cond_pictures) {
      const std::vector<float>& planes = pic.planes;
      if (planes.size() != static_cast<std::size_t>(pic.height) * pic.width * 3) {
        return make_error(Errc::InvalidArgument, "dit2d: a conditioning picture's planes do not match its size");
      }
      // Resize to the target size first (the reference's resize_to_target for frame 1; the
      // fit-proportional variant for later frames is a fidelity nuance left to the worker).
      std::vector<float> rgb_pm1(plane_size * 3);
      if (pic.height == plan_res->height && pic.width == plan_res->width) {
        for (std::size_t i = 0; i < plane_size; ++i) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            rgb_pm1[i * 3 + c] = planes[static_cast<std::size_t>(c) * plane_size + i] * 2.0F - 1.0F;
          }
        }
      } else {
        // Resize through the media path with Lanczos (the reference's resize_to_target filter,
        // krea2_main.py): the float-plane bicubic helper produced ringing latents at this
        // downscale (the speckled outputs).
        media::RgbaImage src_img;
        src_img.width = static_cast<int>(pic.width);
        src_img.height = static_cast<int>(pic.height);
        src_img.pixels.resize(static_cast<std::size_t>(pic.height) * pic.width * 4);
        for (std::size_t p = 0; p < static_cast<std::size_t>(pic.height) * pic.width; ++p) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float v = planes[static_cast<std::size_t>(c) * pic.height * pic.width + p];
            src_img.pixels[p * 4 + c] = static_cast<std::uint8_t>(std::clamp(std::lround(v * 255.0F), 0L, 255L));
          }
          src_img.pixels[p * 4 + 3] = 255;
        }
        auto resized = media::resize_rgba(src_img, static_cast<int>(plan_res->width),
                                          static_cast<int>(plan_res->height), media::ResizeFilter::Lanczos);
        if (!resized) return std::move(resized).take_error();
        const media::RgbaImage& dst_img = resized.value();
        for (std::size_t i = 0; i < plane_size; ++i) {
          for (std::uint32_t c = 0; c < 3; ++c) {
            rgb_pm1[i * 3 + c] = static_cast<float>(dst_img.pixels[i * 4 + c]) / 127.5F - 1.0F;
          }
        }
      }
      Result<std::vector<float>> encoded = enc16.value().encode(rgb_pm1, plan_res->height, plan_res->width);
      if (!encoded) return std::move(encoded).take_error();
      if (encoded.value().size() != tokens * 64) {
        return make_error(Errc::Corrupt, "dit2d: a conditioning picture encoded to the wrong latent size");
      }
      cond_tokens.insert(cond_tokens.end(), encoded.value().begin(), encoded.value().end());
      cond_spans.push_back(CondSpan{gh, gw});
      if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during conditioning encode");
    }
  }
  // The VAE encode stage is over: its encoder's context goes before the denoise stage
  // allocates (stage unload), so the DiT's resident bank never stacks on it.
  if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();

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
      // The budget has to leave room for the job's own working set: the activations scale with
      // the total token count (text + conditioning references + image), and the adapter factors
      // sit beside the bank. Measured on windows+gfx1100, the non-bank peak is ~1 GiB of
      // DiT-level buffers plus ~0.9 MiB/token. A fixed 2 GiB reserve let a 1024x1024 Krea
      // reference job (8288 tokens, rank-256 adapter) put all 28 blocks resident, and the guard
      // cancelled it at step 3.
      const std::uint64_t total_tokens =
          static_cast<std::uint64_t>(text_tokens) + cond_tokens.size() / 64 + static_cast<std::uint64_t>(tokens);
      std::uint64_t adapter_bytes = 0;
      if (stack) {
        for (const std::string& module : stack->modules()) {
          for (const models::AdapterFactors& f : stack->layers(module)) adapter_bytes += f.a.size() + f.b.size();
        }
      }
      const std::uint64_t activation_reserve = (1024ull * 1024ull * 1024ull) + total_tokens * 900ull * 1024ull;
      const std::uint64_t kHeadroom = 2048ull * 1024ull * 1024ull + activation_reserve + adapter_bytes;
      const std::uint64_t cap55 = (dev.total_memory_bytes / 100ull) * 55ull;
      const std::uint64_t avail = dev.free_memory_bytes > 0 ? std::min(dev.free_memory_bytes, dev.total_memory_bytes)
                                                            : dev.total_memory_bytes;
      const std::uint64_t after_headroom = avail > kHeadroom ? (avail - kHeadroom) : 0;
      const std::uint64_t internal = std::min(cap55, after_headroom);
      // The gateway's bank budget is a floor, never a ceiling below what fits: stills go fully
      // resident when the card has room (which also ends per-step adapter re-folds on the tail).
      const std::uint64_t applied = job.resident_budget_mb * 1024ull * 1024ull;
      resident_budget_bytes = std::min(std::max(applied, internal), after_headroom);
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
  host::op_profile_reset();  // a diagnostic (ZETHUS_OP_PROFILE): the table of this job's denoise loop alone
  for (std::size_t step = img2img_start_step; step + 1 < sigmas.size(); ++step) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "dit2d: canceled during denoise");
    const auto step_begun = std::chrono::steady_clock::now();
    const double t = sigmas[step];
    auto predict = [&](const std::vector<float>& states) -> Result<std::vector<float>> {
      if (krea) return krea_dit.value().run(latent.value(), states, t, gh, gw, cond_tokens, cond_spans);
      return qwen_dit.value().run(latent.value(), states, gh, gw, t);
    };
    Result<std::vector<float>> velocity = predict(text);
    if (!velocity) return std::move(velocity).take_error();
    if (cfg) {
      Result<std::vector<float>> negative = predict(negative_text_hidden);
      if (!negative) return std::move(negative).take_error();
      for (std::size_t i = 0; i < velocity->size(); ++i) {
        (*velocity)[i] = negative.value()[i] + job.guide_scale * ((*velocity)[i] - negative.value()[i]);
      }
    }
    models::dit2d::euler_update(*latent, *velocity, t, sigmas[step + 1]);
    const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_begun).count();
    if (callbacks.step) callbacks.step(static_cast<std::uint32_t>(step + 1), total_steps, step_s);
    emit_vram(ctx.value());
    host::op_profile_flush();  // the table so far, after every step: a cancelled job leaves its steps' profile behind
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
  // Stage unload again: the denoise context goes before the decoder allocates.
  if (Result<void> unloaded = unload_stage(); !unloaded) return std::move(unloaded).take_error();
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

  // The peak is the largest single stage's live footprint (each stage ran on its own context
  // and handed the card back - unload_stage accumulated their peaks). The VAE stage's release
  // hands the card back before the export runs, which is host only; what the plugin answers
  // to the destruction has nobody left to tell (the image is already decoded).
  const std::size_t peak_bytes =
      std::max(peak_live_bytes, ctx.value().allocation_stats().peak_live_bytes);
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
  host::trace_flush();  // ZETHUS_STEP_TRACE: this job's phase marks, after the work so writing them costs nothing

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
