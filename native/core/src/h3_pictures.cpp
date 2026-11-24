#include "zethus/core/h3_pictures.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/core/h3_video_vae_encoder.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

Error bad(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

Error cancelled_error() { return make_error(Errc::Cancelled, "the job was cancelled"); }

// A latent cell is 16 x 16 pixels. The encoder needs at least two cells at its last level, and the transformer's patch is 2 x 2 cells.
constexpr std::uint32_t kPixelsPerCell = 16;
constexpr std::uint32_t kMinEdge = 32;
// The seed of every picture's posterior sample (the engine's `encode_condition`); the job's own seed draws the tape.
constexpr std::uint64_t kPosteriorSeed = 42;

// [rows][cols][channels] cells to [channels][1][rows][cols]: the layout of a staged keyframe's latent.
std::vector<float> channels_first(const vae::Cells& cells) {
  const std::size_t plane = static_cast<std::size_t>(cells.rows) * cells.cols;
  std::vector<float> out(plane * cells.channels);
  for (std::size_t cell = 0; cell < plane; ++cell) {
    for (std::uint32_t c = 0; c < cells.channels; ++c) out[static_cast<std::size_t>(c) * plane + cell] = cells.data[cell * cells.channels + c];
  }
  return out;
}

// ------------------------------------------------------------------------------------------------------------ the latent cache

bool latent_cache_enabled() {
  const char* text = std::getenv("ZETHUS_H3_PICTURE_LATENT_CACHE");
  return text == nullptr || std::string_view(text) != "0";
}

// The video VAE checkpoint as the cache knows it: the file's path, size and modification time (a replaced file is another encoder).
std::string checkpoint_identity(const std::filesystem::path& file) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(file, ec);
  const std::int64_t size_value = ec ? -1 : static_cast<std::int64_t>(size);
  ec.clear();
  const auto written = std::filesystem::last_write_time(file, ec);
  const std::int64_t time_value = ec ? -1 : static_cast<std::int64_t>(written.time_since_epoch().count());
  return strf("%s|%lld|%lld", path_to_utf8(file).c_str(), static_cast<long long>(size_value), static_cast<long long>(time_value));
}

// ------------------------------------------------------------------------------------------------------------ the production models

class FilePictureModels final : public PictureModels {
 public:
  FilePictureModels(host::Context& context, PictureFiles files, ltx25::BlockOptions options)
      : context_(&context), files_(std::move(files)), options_(std::move(options)) {}

  std::uint32_t latent_cache_hits() const override { return cache_hits_; }

  ~FilePictureModels() override {
    // the card goes back whatever way the stage ended; these never throw and their statuses have nobody to tell
    (void)end_language_model();
    (void)end_tower();
    (void)end_latents();
  }

  Result<std::vector<float>> latent(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width, const std::function<bool()>& cancelled) override {
    const std::function<bool()>* asked = cancelled ? &cancelled : nullptr;
    const bool cached = latent_cache_enabled();
    PictureLatentCache::Key key{};
    if (cached) {
      key = picture_latent_key(checkpoint_identity(files_.video_vae), rgb, height, width);
      std::vector<float> kept;
      if (PictureLatentCache::shared().find(key, kept)) {
        ++cache_hits_;
        return kept;
      }
    }
    if (!encoder_) {
      Result<SafetensorsFile> file = SafetensorsFile::open(files_.video_vae);
      if (!file) return with_context(std::move(file).take_error(), strf("video VAE checkpoint '%s'", path_to_utf8(files_.video_vae).c_str()));
      Result<vae::VideoVaeEncoder> made = vae::VideoVaeEncoder::create(*context_, file.value(), asked);
      if (!made) return std::move(made).take_error();
      Result<vae::LatentStats> stats = vae::read_latent_stats(file.value());
      if (!stats) return with_context(std::move(stats).take_error(), strf("video VAE checkpoint '%s'", path_to_utf8(files_.video_vae).c_str()));
      encoder_.emplace(std::move(made).value());
      stats_ = std::move(stats).value();
    }
    Result<std::vector<float>> pixels = vae::encoder_pixels_from_rgb8(rgb, height, width);
    if (!pixels) return std::move(pixels).take_error();
    Result<vae::Cells> moments = encoder_->encode_picture(pixels.value(), height, width, asked);
    if (!moments) return std::move(moments).take_error();
    Result<vae::Cells> sample = vae::posterior_latents(moments.value(), *stats_, kPosteriorSeed);
    if (!sample) return std::move(sample).take_error();
    std::vector<float> made = channels_first(sample.value());
    if (cached) PictureLatentCache::shared().put(key, made);
    return made;
  }

  Status end_latents() override {
    encoder_.reset();
    stats_.reset();
    return {};
  }

  Result<vision::VisionResult> tower(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width, const std::function<bool()>& cancelled) override {
    if (!tower_) {
      if (Status opened = open_checkpoint(); !opened.ok()) return std::move(opened).take_error();
      const std::filesystem::path config = files_.text_encoder.parent_path() / "config.json";
      Result<vision::VisionDims> dims = vision::read_vision_dims(config, *checkpoint_);
      if (!dims) return with_context(std::move(dims).take_error(), strf("vision tower configuration '%s'", path_to_utf8(config).c_str()));
      Result<vision::VisionEncoder> made = vision::VisionEncoder::create(*context_, dims.value(), DType::BF16, *checkpoint_, options_);
      if (!made) return std::move(made).take_error();
      tower_.emplace(std::move(made).value());
    }
    vision::PictureGrid grid;
    Result<std::vector<float>> patches = vision::picture_patches(rgb, height, width, &grid);
    if (!patches) return std::move(patches).take_error();
    return tower_->run(patches.value(), grid.grid_h, grid.grid_w, cancelled);
  }

  Status end_tower() override {
    if (!tower_) return {};
    Status released = tower_->release();
    tower_.reset();
    return released;
  }

  Result<TextResult> language_model(const TextInputs& inputs) override {
    if (!text_) {
      if (Status opened = open_checkpoint(); !opened.ok()) return std::move(opened).take_error();
      source_.emplace(*checkpoint_);
      Result<H3TextEncoder> made = H3TextEncoder::create(*context_, *text_dims_, DType::BF16, *source_, options_);
      if (!made) return std::move(made).take_error();
      text_.emplace(std::move(made).value());
    }
    return text_->run(inputs);
  }

  Result<std::uint32_t> text_width() override {
    if (Status opened = open_checkpoint(); !opened.ok()) return std::move(opened).take_error();
    return text_dims_->hidden;
  }

  Status end_language_model() override {
    Status released;
    if (text_) {
      released = text_->release();
      text_.reset();
    }
    source_.reset();
    // the checkpoint's mapping is the tower's too: it goes with the last of the two
    if (!tower_) {
      text_dims_.reset();
      checkpoint_.reset();
    }
    return released;
  }

 private:
  // Opens the Qwen3-VL checkpoint (one file for the tower and the language model) and the language model's dimensions beside it, once.
  Status open_checkpoint() {
    if (checkpoint_) return {};
    Result<SafetensorsFile> file = SafetensorsFile::open(files_.text_encoder);
    if (!file) return with_context(std::move(file).take_error(), strf("Qwen3-VL checkpoint '%s'", path_to_utf8(files_.text_encoder).c_str()));
    const std::filesystem::path config = files_.text_encoder.parent_path() / "config.json";
    Result<TextDims> dims = read_text_dims(config, file.value());
    if (!dims) return with_context(std::move(dims).take_error(), strf("Qwen3-VL configuration '%s'", path_to_utf8(config).c_str()));
    checkpoint_.emplace(std::move(file).value());
    text_dims_ = std::move(dims).value();
    return {};
  }

  host::Context* context_;
  PictureFiles files_;
  ltx25::BlockOptions options_;
  // The order matters: what reads the checkpoint is destroyed before the checkpoint.
  std::optional<SafetensorsFile> checkpoint_;
  std::optional<TextDims> text_dims_;
  std::optional<vae::VideoVaeEncoder> encoder_;
  std::optional<vae::LatentStats> stats_;
  std::uint32_t cache_hits_{0};
  std::optional<CheckpointTextSource> source_;
  std::optional<vision::VisionEncoder> tower_;
  std::optional<H3TextEncoder> text_;
};

}  // namespace

// ------------------------------------------------------------------------------------------------------------------ the prompt

Result<std::vector<std::int32_t>> expand_picture_ids(std::span<const std::int32_t> ids, std::span<const vision::PictureGrid> grids, std::int32_t image_token,
                                                     std::vector<vision::VisualSpan>* spans) {
  std::uint64_t total = ids.size();
  for (const vision::PictureGrid& grid : grids) {
    if (grid.tokens() == 0) return bad("a picture takes no rows in the prompt");
    total += grid.tokens() - 1u;
  }
  if (total > kTextMaxTokens) {
    return bad(strf("the prompt is %llu tokens once its %zu picture(s) are shown to the encoder; the core's encoder takes %u", static_cast<unsigned long long>(total),
                    grids.size(), kTextMaxTokens));
  }
  std::vector<std::int32_t> out;
  out.reserve(static_cast<std::size_t>(total));
  std::vector<vision::VisualSpan> placed;
  std::size_t next = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] != image_token || next >= grids.size()) {
      out.push_back(ids[i]);
      continue;
    }
    const bool opened = i > 0 && ids[i - 1] == vision::kVisionStartToken;
    const bool closed = i + 1 < ids.size() && ids[i + 1] == vision::kVisionEndToken;
    if (!opened || !closed) {
      return bad(strf("placeholder %zu of the prompt (position %zu) is not between a vision start and a vision end marker", next + 1, i));
    }
    const vision::PictureGrid& grid = grids[next];
    vision::VisualSpan span;
    span.start = static_cast<std::uint32_t>(out.size());
    span.rows = grid.merged_rows();
    span.cols = grid.merged_cols();
    placed.push_back(span);
    out.insert(out.end(), grid.tokens(), image_token);
    ++next;
  }
  if (next != grids.size()) return bad(strf("the prompt holds %zu placeholder(s) for %zu picture(s)", next, grids.size()));
  if (spans != nullptr) *spans = std::move(placed);
  return out;
}

Result<std::uint64_t> expanded_prompt_size(std::size_t ids, std::size_t pictures, std::uint32_t height, std::uint32_t width) {
  Result<vision::PictureGrid> grid = vision::picture_grid(height, width);
  if (!grid) return std::move(grid).take_error();
  if (pictures > ids) return bad(strf("the prompt has %zu ids for %zu picture placeholders", ids, pictures));
  return static_cast<std::uint64_t>(ids - pictures) + static_cast<std::uint64_t>(pictures) * grid->tokens();
}

// ------------------------------------------------------------------------------------------------------------------- the stage

Result<PictureStage> run_picture_stage(PictureModels& models, const PictureStageJob& job, const PictureStageCallbacks& callbacks) {
  const Clock::time_point begun = Clock::now();
  const std::function<bool()> asked = callbacks.cancelled;
  const auto is_cancelled = [&] { return asked && asked(); };
  const auto phase = [&](const char* name) {
    if (callbacks.phase) callbacks.phase(name);
  };
  // every way out hands the card back (ending twice is harmless)
  struct Ending {
    PictureModels& held;
    ~Ending() {
      (void)held.end_latents();
      (void)held.end_tower();
      (void)held.end_language_model();
    }
  } ending{models};

  // ---- the job, before any picture work
  const std::span<const JobPicture> pictures = job.pictures;
  if (pictures.empty()) {
    return bad("the picture stage takes 1 or 2 pictures; this job has 0");
  }
  if (pictures.size() > kMaxJobPictures) {
    return bad(strf("the picture stage takes at most %zu pictures; this job has %zu", kMaxJobPictures, pictures.size()));
  }
  std::size_t clip_count = 0, ref_count = 0;
  for (std::size_t i = 0; i < pictures.size(); ++i) {
    const JobPicture& picture = pictures[i];
    if (picture.reference) {
      ++ref_count;
      if (picture.anchor != Anchor::Frame || picture.frame_index < 0 || static_cast<std::size_t>(picture.frame_index) != ref_count - 1) {
        return bad("a reference picture must carry the Frame anchor and its index in the reference order");
      }
    } else {
      if (clip_count >= 2) {
        return bad(strf("the picture stage takes 1 or 2 clip pictures; this job has %zu", clip_count + 1));
      }
      if (clip_count == 0 && picture.anchor != Anchor::First && pictures.size() > 1 && !pictures[1].reference) {
        return bad("the picture stage takes the first picture and then the last picture");
      }
      ++clip_count;
    }
  }
  if (ref_count == 0 && clip_count == 0) return bad("the picture stage takes 1 or 2 pictures; this job has 0");
  if (ref_count > kMaxReferencePictures) return bad(strf("a job has %zu references; FastH3 Omni takes at most %zu", ref_count, kMaxReferencePictures));
  // pictures are in prompt order: a reference may not precede a clip picture
  bool seen_reference = false;
  for (const JobPicture& picture : pictures) {
    if (picture.reference) seen_reference = true;
    else if (seen_reference) return bad("a clip picture may not follow a reference picture");
  }
  // A lone clip picture may be the first or the last; two, when present, must be first then last.
  if (clip_count == 2 && pictures[1].anchor != Anchor::Last) return bad("the picture stage takes the first picture and then the last picture");
  for (const JobPicture& picture : pictures) {
    if (!picture.reference && picture.anchor != Anchor::First && picture.anchor != Anchor::Last) {
      return bad("a picture is the clip's first or its last, nothing else");
    }
  }
  if (job.width < kMinEdge || job.height < kMinEdge || job.width % kPixelsPerCell != 0 || job.height % kPixelsPerCell != 0) {
    return bad(strf("%ux%u: a job with pictures is at least %u pixels on each side, a multiple of %u (one latent cell)", job.width, job.height, kMinEdge, kPixelsPerCell));
  }
  const std::uint32_t grid_h = job.height / kPixelsPerCell;
  const std::uint32_t grid_w = job.width / kPixelsPerCell;
  if (grid_h % kPatchHeight != 0 || grid_w % kPatchWidth != 0) {
    return bad(strf("%ux%u is a %ux%u latent grid; both extents must be even (the transformer's patch is 2x2)", job.width, job.height, grid_w, grid_h));
  }
  // each picture has two grids: the VAE's latent grid (pixels / 16) and the vision tower's
  // (picture_grid, which snaps and resamples). The first/last clip pictures use the job's size;
  // a reference carries its own, already 32-snapped, size.
  std::vector<vision::PictureGrid> grids;      // the vision tower's
  std::vector<std::pair<std::uint32_t, std::uint32_t>> latent_grids;  // the VAE's
  grids.reserve(pictures.size());
  for (const JobPicture& picture : pictures) {
    const std::uint32_t h = picture.reference ? picture.height : job.height;
    const std::uint32_t w = picture.reference ? picture.width : job.width;
    if (picture.reference && (h < 32 || w < 32 || h % 16 != 0 || w % 16 != 0)) {
      return bad(strf("a reference picture is %ux%u; the engine sends references snapped to a multiple of 32 pixels", h, w));
    }
    const std::size_t bytes = static_cast<std::size_t>(h) * w * 3;
    if (picture.rgb.size() != bytes) {
      return bad(strf("a picture holds %zu bytes; at %ux%u it is %zu (8-bit RGB)", picture.rgb.size(), h, w, bytes));
    }
    Result<vision::PictureGrid> grid = vision::picture_grid(h, w);
    if (!grid) return std::move(grid).take_error();
    grids.push_back(std::move(grid).value());
    latent_grids.emplace_back(h / kPixelsPerCell, w / kPixelsPerCell);
  }
  if (job.latent_frames == 0 || job.audio_latents == 0) return bad("the job's tape has no video frames or no audio latents");
  if (job.ids.empty()) return bad("the prompt has no ids");

  std::vector<vision::VisualSpan> spans;
  Result<std::vector<std::int32_t>> expanded = expand_picture_ids(job.ids, grids, job.image_token, &spans);
  if (!expanded) return std::move(expanded).take_error();

  PictureStage out;
  out.facts.tokens = static_cast<std::uint32_t>(expanded->size());
  for (const vision::PictureGrid& grid : grids) out.facts.picture_tokens.push_back(grid.tokens());

  // ---- the tape: the pictures' noises lead, then the video, then the audio, from one generator
  phase("picture_encode");
  if (is_cancelled()) return cancelled_error();
  {
    const Clock::time_point started = Clock::now();
    std::vector<std::pair<std::uint32_t, std::uint32_t>> condition_grids;
    for (const auto& [h, w] : latent_grids) condition_grids.emplace_back(h, w);
    Result<NoiseTape> drawn = draw_noise_tape_grids(job.seed, job.latent_frames, grid_h, grid_w, job.audio_latents, condition_grids);
    if (!drawn) return with_context(std::move(drawn).take_error(), "the noise tape");
    NoiseTape& tape = drawn.value();
    if (tape.conditions.size() != pictures.size()) return make_error(Errc::Internal, "the noise tape holds a different number of picture draws than the job");
    out.tape.latent_frames = job.latent_frames;
    out.tape.latent_height = grid_h;
    out.tape.latent_width = grid_w;
    out.tape.audio_latents = job.audio_latents;
    out.tape.video_noise = std::move(tape.video);
    out.tape.audio_noise = std::move(tape.audio);
    for (std::size_t i = 0; i < pictures.size(); ++i) {
      NativeTape::Keyframe frame;
      frame.anchor = pictures[i].anchor;
      frame.latent_height = latent_grids[i].first;
      frame.latent_width = latent_grids[i].second;
      frame.noise = std::move(tape.conditions[i]);
      if (pictures[i].reference) out.tape.image_refs.push_back(std::move(frame));
      else out.tape.keyframes.push_back(std::move(frame));
    }
    if (out.tape.keyframes.size() != clip_count || out.tape.image_refs.size() != ref_count) {
      return make_error(Errc::Internal, "the tape holds a different number of pictures than the job");
    }
    out.facts.tape_seconds = seconds_since(started);
  }

  // ---- each picture's latent (the encoder), then the encoder is given back
  {
    const Clock::time_point started = Clock::now();
    for (std::size_t i = 0; i < pictures.size(); ++i) {
      if (is_cancelled()) return cancelled_error();
      const std::size_t latent_values = static_cast<std::size_t>(kVideoLatentChannels) * latent_grids[i].first * latent_grids[i].second;
      const std::uint32_t h = pictures[i].reference ? pictures[i].height : job.height;
      const std::uint32_t w = pictures[i].reference ? pictures[i].width : job.width;
      Result<std::vector<float>> latent = models.latent(pictures[i].rgb, h, w, asked);
      if (!latent) return std::move(latent).take_error();
      if (latent->size() != latent_values) {
        return make_error(Errc::Internal, strf("a picture's latent holds %zu values; a [%u, 1, %u, %u] grid has %zu", latent->size(), kVideoLatentChannels, latent_grids[i].first, latent_grids[i].second,
                                               latent_values));
      }
      NativeTape::Keyframe& frame = pictures[i].reference
          ? out.tape.image_refs[static_cast<std::size_t>(pictures[i].frame_index)]
          : out.tape.keyframes[i];
      frame.latent = std::move(latent).value();
    }
    Status ended = models.end_latents();
    if (!ended.ok()) return std::move(ended).take_error();
    out.facts.latent_cache_hits = models.latent_cache_hits();
    out.facts.latent_seconds = seconds_since(started);
  }

  // ---- each picture through the tower, then the tower is given back
  std::vector<vision::VisionResult> towers;
  Result<std::uint32_t> width = models.text_width();
  if (!width) return std::move(width).take_error();
  {
    const Clock::time_point started = Clock::now();
    for (std::size_t i = 0; i < pictures.size(); ++i) {
      if (is_cancelled()) return cancelled_error();
      Result<vision::VisionResult> seen = models.tower(pictures[i].rgb,
                                                         pictures[i].reference ? pictures[i].height : job.height,
                                                         pictures[i].reference ? pictures[i].width : job.width, asked);
      if (!seen) return std::move(seen).take_error();
      const vision::VisionResult& tower = seen.value();
      if (tower.tokens != grids[i].tokens() || tower.merged.size() != static_cast<std::size_t>(tower.tokens) * width.value()) {
        return make_error(Errc::Internal, strf("the tower made %u rows (%zu values) for a picture that takes %u rows of width %u", tower.tokens, tower.merged.size(),
                                               grids[i].tokens(), width.value()));
      }
      if (!towers.empty() && tower.deepstack.size() != towers.front().deepstack.size()) {
        return make_error(Errc::Internal, "the tower made a different number of deep-stack maps for the second picture");
      }
      for (const std::vector<float>& map : tower.deepstack) {
        if (map.size() != tower.merged.size()) return make_error(Errc::Internal, "a deep-stack map is not as large as the picture's merged rows");
      }
      towers.push_back(std::move(seen).value());
    }
    Status ended = models.end_tower();
    if (!ended.ok()) return std::move(ended).take_error();
    out.facts.tower_seconds = seconds_since(started);
  }

  // ---- the language model over the expanded prompt, its pictures' rows being what the tower made
  phase("text_encode");
  if (is_cancelled()) return cancelled_error();
  {
    const Clock::time_point started = Clock::now();
    std::vector<TextVisual> visuals(pictures.size());
    for (std::size_t i = 0; i < pictures.size(); ++i) {
      visuals[i].start = spans[i].start;
      visuals[i].rows = spans[i].rows;
      visuals[i].cols = spans[i].cols;
      visuals[i].merged = towers[i].merged;
      for (const std::vector<float>& map : towers[i].deepstack) visuals[i].deepstack.emplace_back(map);
    }
    TextInputs inputs;
    inputs.ids = expanded.value();
    inputs.cancelled = asked;
    inputs.visuals = visuals;
    Result<TextResult> ran = models.language_model(inputs);
    if (!ran) return std::move(ran).take_error();
    TextResult& result = ran.value();
    if (result.states.size() != static_cast<std::size_t>(out.facts.tokens) * width.value()) {
      return make_error(Errc::Internal, strf("the language model made %zu values for %u tokens of width %u", result.states.size(), out.facts.tokens, width.value()));
    }
    out.text.tokens = out.facts.tokens;
    out.text.states = std::move(result.states);
    out.text.tags = vision::token_tags(spans, out.facts.tokens);
    out.facts.text_layer_load_seconds = result.layer_load_seconds;
    out.facts.text_layer_run_seconds = result.layer_run_seconds;
    Status ended = models.end_language_model();
    if (!ended.ok()) return std::move(ended).take_error();
    out.facts.text_seconds = seconds_since(started);
  }
  out.expanded_ids = std::move(expanded).value();
  out.facts.seconds = seconds_since(begun);
  return out;
}

PictureLatentCache& PictureLatentCache::shared() {
  static PictureLatentCache cache;
  return cache;
}

bool PictureLatentCache::find(const Key& key, std::vector<float>& latent) {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->first != key) continue;
    entries_.splice(entries_.begin(), entries_, it);  // the most recent now
    latent = entries_.front().second;
    return true;
  }
  return false;
}

void PictureLatentCache::put(const Key& key, const std::vector<float>& latent) {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->first != key) continue;
    it->second = latent;
    entries_.splice(entries_.begin(), entries_, it);
    return;
  }
  entries_.emplace_front(key, latent);
  while (entries_.size() > kCapacity) entries_.pop_back();
}

std::size_t PictureLatentCache::size() {
  const std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size();
}

void PictureLatentCache::clear() {
  const std::lock_guard<std::mutex> lock(mutex_);
  entries_.clear();
}

PictureLatentCache::Key picture_latent_key(std::string_view identity, std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width) {
  Sha256 hash;
  hash.update_u64_le(identity.size());
  hash.update(identity.data(), identity.size());
  hash.update_u32_le(height);
  hash.update_u32_le(width);
  hash.update_u64_le(rgb.size());
  hash.update(rgb);
  return hash.finish();
}

std::unique_ptr<PictureModels> make_picture_models(host::Context& context, const PictureFiles& files, ltx25::BlockOptions options) {
  return std::make_unique<FilePictureModels>(context, files, std::move(options));
}

Result<PictureStage> run_picture_stage(host::Context& context, const PictureFiles& files, const PictureStageJob& job, const PictureStageCallbacks& callbacks,
                                       ltx25::BlockOptions options) {
  const std::unique_ptr<PictureModels> models = make_picture_models(context, files, std::move(options));
  return run_picture_stage(*models, job, callbacks);
}

}  // namespace zethus::h3
