// The MiniMax H3 picture stage in the core: what a job's first and last pictures turn into with no Python process. Until this stage the gateway's pre-stage did it
// in the worker (backend/app/engine/h3_hybrid.py `h3_prestage`: `encode_conditioning_latents` for each picture's latent, the Qwen3-VL encoder shown the pictures
// with the prompt, and the noise tape drawn with the job's seed) and staged the results as files for the core to read; the 9070 XT's worker cannot run it at all.
// With this stage the gateway sends the pictures as 8-bit pixels and the prompt's token ids, and the core makes everything the denoise reads:
//
//   1. the job's noise tape, drawn with the engine's own stream (h3_torch_rng.hpp): each picture's noise leads, then the video noise, then the audio noise;
//   2. each picture's latent: the video VAE's encoder over the picture (h3_video_vae_encoder.hpp) and the posterior sample drawn under seed 42, normalised;
//   3. each picture's tower output: the picture as the prompt encoder is shown it, through the Qwen3-VL vision tower (h3_vision.hpp);
//   4. the prompt's states: the language model over the expanded prompt, the pictures' placeholders carrying what the tower made (h3_text.hpp, TextVisual), and the
//      tags that say which rows are text.
//
// The prompt as the gateway sends it is the engine's own presentation with ONE `<|image_pad|>` placeholder for each picture (`<Picture N>: `, `<|vision_start|>`,
// the placeholder, `<|vision_end|>`, then the prompt's tokens); the core repeats each placeholder for the rows its picture takes at the job's size, as the engine's
// `encode` does once the tower has said how many. The first `pictures` placeholder ids of the prompt are the pictures' (a prompt that typed the pad token itself
// has it after them, where it is an ordinary token as in the engine).
//
// The three models are used one after the other and each gives the card back before the next is made (the encoder is about a quarter of a gigabyte, the tower about
// a gigabyte, the language model streams its layers), so that the transformer that follows finds the card as it was. The models are behind an interface
// (PictureModels) so that the order, the ids and the tape can be tested without a checkpoint; the production implementation reads the two checkpoint files.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_text.hpp"
#include "zethus/core/h3_vision.hpp"
#include "zethus/runtime/result.hpp"
#include "zethus/runtime/sha256.hpp"

namespace zethus::h3 {

// A clip has a first picture, a last picture, both or neither (neither is a job for the text and noise stages alone).
// FastH3 Omni adds up to nine reference pictures (Z-845 IPC 1.9): they follow the first/last in the
// prompt and the tape, and each carries its own latent grid.
inline constexpr std::size_t kMaxJobPictures = 2 + 9;
inline constexpr std::size_t kMaxReferencePictures = 9;

// One conditioning picture of a job as the gateway hands it over: 8-bit RGB, rows from the top, what the engine's
// `image.resize` leaves of the chosen picture (the resize and EXIF turn stay with the gateway). The first and last
// clip pictures are at the job's size; a reference picture carries its own size (already snapped to 32 pixels).
struct JobPicture {
  Anchor anchor{Anchor::First};     // First or Last for a clip picture; Frame with frame_index = i for reference i
  std::vector<std::uint8_t> rgb;    // [height][width][3]
  std::uint32_t height{0};          // 0 takes the job's size (the first/last pictures)
  std::uint32_t width{0};
  std::int32_t frame_index{0};      // the reference's index in prompt order (Anchor::Frame)
  bool reference{false};            // a FastH3 Omni reference, not a clip keyframe
};

struct PictureStageJob {
  std::span<const std::int32_t> ids;       // the prompt with one placeholder per picture (see above)
  std::span<const JobPicture> pictures;    // the first picture, then the last, then the reference pictures, in placeholder order
  std::uint32_t width{0};                  // the job's size and the pictures': the latent grid is size / 16 and must be even
  std::uint32_t height{0};
  std::uint64_t seed{0};                   // the job's seed: it draws the tape
  std::uint32_t latent_frames{0};          // the tape's video grid frames and audio latents (video_latent_frames, audio_latent_count of the job)
  std::uint32_t audio_latents{0};
  std::int32_t image_token{vision::kImagePadToken};  // the placeholder's id
};

struct PictureStageCallbacks {
  std::function<void(const char* phase)> phase;  // "picture_encode" before the tape, the latents and the tower; "text_encode" before the language model
  std::function<bool()> cancelled;               // asked between the models' layers and between pictures; true ends the stage with Errc::Cancelled
};

struct PictureStageFacts {
  std::uint32_t tokens{0};                       // the expanded prompt
  std::vector<std::uint32_t> picture_tokens;     // each picture's placeholders, in order
  double tape_seconds{0.0};
  double latent_seconds{0.0};
  std::uint32_t latent_cache_hits{0};            // pictures whose latent was kept from an earlier job (PictureLatentCache) and not made again
  double tower_seconds{0.0};
  double text_seconds{0.0};                      // the language model's run (its weights' loads included)
  double text_layer_load_seconds{0.0};
  double text_layer_run_seconds{0.0};
  double seconds{0.0};                           // the whole stage
};

struct PictureStage {
  NativeText text;                               // the states [tokens, text_dim] and the tags (0 for a picture's rows and the markers around them)
  NativeTape tape;                               // the noise and the pictures' latents and noise draws
  std::vector<std::int32_t> expanded_ids;        // the prompt as the language model read it
  PictureStageFacts facts;
};

// The ids the prompt has once each placeholder is repeated for its picture's rows. `ids` holds at least `grids.size()` of `image_token`; the first `grids.size()` of
// them are the placeholders, each directly between a vision start and a vision end marker, and they are replaced in order by `grids[i].tokens()` copies. `spans`, when
// given, receives where each picture's rows sit in the result (VisualSpan: the first row and the merged grid). Errc::InvalidArgument for a prompt with fewer
// placeholders than pictures, a placeholder that is not between the markers, or an expanded prompt that is longer than the language model takes (kTextMaxTokens).
Result<std::vector<std::int32_t>> expand_picture_ids(std::span<const std::int32_t> ids, std::span<const vision::PictureGrid> grids, std::int32_t image_token,
                                                     std::vector<vision::VisualSpan>* spans = nullptr);

// The size of the expanded prompt without making it: `ids` ids of which `pictures` are placeholders for pictures of the job's size, each as many rows as the picture
// takes there. Errc::InvalidArgument for a size that has no picture grid.
Result<std::uint64_t> expanded_prompt_size(std::size_t ids, std::size_t pictures, std::uint32_t height, std::uint32_t width);

// The latent of a picture is a function of its pixels, its size and the checkpoint alone: the posterior sample is drawn under the engine's fixed seed 42, not the job's
// (the job's seed draws the tape). So the encoder's answer is kept for the next job that shows the same picture, which is how a prompt is worked on with one first
// frame: that job skips the encoder (and its weights' read) altogether. A small, process-wide, least-recently-used store of float32 latents (about 150 KB each at
// 832 x 480); it is the production models' and not the interface's, so a test double sees no cache. ZETHUS_H3_PICTURE_LATENT_CACHE=0 turns it off.
class PictureLatentCache {
 public:
  using Key = Sha256::Digest;
  static constexpr std::size_t kCapacity = 16;

  // The one the production models share.
  static PictureLatentCache& shared();

  // The kept latent for `key` (it becomes the most recent), or nothing.
  bool find(const Key& key, std::vector<float>& latent);
  // Keeps `latent` for `key`, the oldest entry going when there are kCapacity.
  void put(const Key& key, const std::vector<float>& latent);
  std::size_t size();
  void clear();

 private:
  std::mutex mutex_;
  std::list<std::pair<Key, std::vector<float>>> entries_;  // most recent first
};

// What a picture's latent depends on, as a key: `identity` (the video VAE checkpoint: its path, size and modification time), the size and every pixel.
PictureLatentCache::Key picture_latent_key(std::string_view identity, std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width);

// The models the stage runs, each used for all the pictures and then ended (the card handed back) before the next is made.
class PictureModels {
 public:
  virtual ~PictureModels() = default;

  // How many of the latents asked for so far came from the cache (0 for models that keep none).
  virtual std::uint32_t latent_cache_hits() const { return 0; }

  // The latent of a picture, [24, 1, height / 16, width / 16] float32, the layout of a staged keyframe's `latent` (the encoder, the posterior sample under seed 42
  // and the checkpoint's statistics). `height` and `width` are multiples of 16.
  virtual Result<std::vector<float>> latent(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width, const std::function<bool()>& cancelled) = 0;
  virtual Status end_latents() = 0;

  // The tower's output for a picture as the prompt encoder is shown it.
  virtual Result<vision::VisionResult> tower(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width, const std::function<bool()>& cancelled) = 0;
  virtual Status end_tower() = 0;

  // The language model over the expanded prompt with its pictures; the states and the tags.
  virtual Result<TextResult> language_model(const TextInputs& inputs) = 0;
  // The width of the language model's states (its hidden size), which the tower's output is made to match.
  virtual Result<std::uint32_t> text_width() = 0;
  virtual Status end_language_model() = 0;
};

// The stage over given models. Everything is checked first (no picture work starts on a job that cannot finish): 1 or 2 pictures, the first before the last, each
// `height * width * 3` bytes at a size that is a multiple of 16 with an even latent grid, a tape that has frames, the prompt's placeholders. Then the tape is drawn,
// the latents and the tower outputs are made for every picture, and the language model runs. A cancel anywhere is Errc::Cancelled; the models are ended on every way out.
Result<PictureStage> run_picture_stage(PictureModels& models, const PictureStageJob& job, const PictureStageCallbacks& callbacks = {});

struct PictureFiles {
  std::filesystem::path text_encoder;  // the Qwen3-VL checkpoint: its language model and its vision tower, one file, with the config.json beside it
  std::filesystem::path video_vae;     // the video VAE checkpoint: the encoder half and the latent statistics
};

// The production models: read from the two checkpoint files on the job's context, in the activation type the engine uses (bfloat16 for the tower and the language
// model, float32 for the encoder). `options` is how the tower and the language model multiply (nvfp4_compute: the decoded weights by default).
std::unique_ptr<PictureModels> make_picture_models(host::Context& context, const PictureFiles& files, ltx25::BlockOptions options = {});

// The whole stage for a job (the IPC route's seam, as encode_text_from_ids is for the text alone).
Result<PictureStage> run_picture_stage(host::Context& context, const PictureFiles& files, const PictureStageJob& job, const PictureStageCallbacks& callbacks = {},
                                       ltx25::BlockOptions options = {});

}  // namespace zethus::h3
