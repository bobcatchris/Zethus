// The MiniMax H3 picture stage (h3_pictures.hpp) on the mock backend plugin with stand-in models: what the orchestration does around the three real models, which
// each have their own tests (h3_video_vae_encoder_test, h3_vision_test, h3_text_test). No checkpoint, no GPU.
//
//   the prompt   one placeholder per picture is repeated for the rows its picture takes, between the vision markers, in order; a pad the prompt typed itself stays a
//                token; the tags are 0 over each picture's rows and the markers around them;
//   the tape     drawn from the job's seed in the engine's order (the pictures' noises lead), each picture's noise beside its latent, the first before the last;
//   the models   used one after the other, each ended before the next is made and on every way out, handed every picture, a cancel and a failure passed on as they are;
//   the job      every refusal, by name, before any model is touched.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../models/h3_reference.hpp"
#include "zethus/core/h3_pictures.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

constexpr std::int32_t kStart = vision::kVisionStartToken;
constexpr std::int32_t kEnd = vision::kVisionEndToken;
constexpr std::int32_t kPad = vision::kImagePadToken;
constexpr std::uint32_t kWidth = 8;  // the stand-in language model's hidden width

// The models as the stage uses them, made of arithmetic that can be checked by eye: a picture's latent is its first byte plus the channel and the cell, the tower's
// rows count themselves, the language model returns each token's id in every column. Every call is written down, and ending a model that is not open is no event.
struct Stand final : PictureModels {
  std::vector<std::string> events;
  std::vector<std::int32_t> ids_seen;
  std::vector<TextVisual> visuals_seen;
  std::vector<float> first_merged;                  // each visual's first merged value, as the language model saw it
  std::function<bool()> cancel_seen{};              // what the language model was handed to ask
  std::optional<std::size_t> fail_tower_at;         // the n-th tower call (from 0) fails
  bool open_latents{false}, open_tower{false}, open_text{false};
  std::size_t towers_made{0};
  std::size_t latents_made{0};

  Result<std::vector<float>> latent(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width, const std::function<bool()>&) override {
    events.emplace_back("latent");
    open_latents = true;
    const std::size_t plane = static_cast<std::size_t>(height / 16) * (width / 16);
    std::vector<float> out(plane * kVideoLatentChannels);
    for (std::size_t c = 0; c < kVideoLatentChannels; ++c) {
      for (std::size_t i = 0; i < plane; ++i) out[c * plane + i] = static_cast<float>(rgb[0]) + static_cast<float>(c) + 0.25F * static_cast<float>(i);
    }
    ++latents_made;
    return out;
  }
  Status end_latents() override {
    if (open_latents) events.emplace_back("end_latents");
    open_latents = false;
    return {};
  }

  Result<vision::VisionResult> tower(std::span<const std::uint8_t>, std::uint32_t height, std::uint32_t width, const std::function<bool()>&) override {
    events.emplace_back("tower");
    open_tower = true;
    const std::size_t index = towers_made++;
    if (fail_tower_at && *fail_tower_at == index) return make_error(Errc::Io, "the tower broke");
    Result<vision::PictureGrid> grid = vision::picture_grid(height, width);
    ZT_REQUIRE_OK(grid);
    vision::VisionResult out;
    out.tokens = grid.value().tokens();
    out.merged.resize(static_cast<std::size_t>(out.tokens) * kWidth);
    for (std::uint32_t row = 0; row < out.tokens; ++row) {
      for (std::uint32_t col = 0; col < kWidth; ++col) out.merged[static_cast<std::size_t>(row) * kWidth + col] = static_cast<float>(1000 * (index + 1) + row);
    }
    for (int k = 0; k < 3; ++k) {
      std::vector<float> map = out.merged;
      for (float& v : map) v += 0.5F * static_cast<float>(k + 1);
      out.deepstack.push_back(std::move(map));
    }
    return out;
  }
  Status end_tower() override {
    if (open_tower) events.emplace_back("end_tower");
    open_tower = false;
    return {};
  }

  Result<TextResult> language_model(const TextInputs& inputs) override {
    events.emplace_back("language_model");
    open_text = true;
    ids_seen.assign(inputs.ids.begin(), inputs.ids.end());
    cancel_seen = inputs.cancelled;
    for (const TextVisual& v : inputs.visuals) {
      visuals_seen.push_back(v);
      first_merged.push_back(v.merged.empty() ? -1.0F : v.merged[0]);
    }
    TextResult out;
    out.tokens = static_cast<std::uint32_t>(inputs.ids.size());
    out.states.resize(inputs.ids.size() * kWidth);
    for (std::size_t t = 0; t < inputs.ids.size(); ++t) {
      for (std::uint32_t col = 0; col < kWidth; ++col) out.states[t * kWidth + col] = static_cast<float>(inputs.ids[t]);
    }
    out.layer_load_seconds = 0.25;
    out.layer_run_seconds = 0.5;
    return out;
  }
  Result<std::uint32_t> text_width() override { return kWidth; }
  Status end_language_model() override {
    if (open_text) events.emplace_back("end_language_model");
    open_text = false;
    return {};
  }
};

// A job in storage that outlives the call: the pictures' bytes (a different first byte each), the prompt's ids and the sizes.
struct Case {
  std::vector<std::int32_t> ids;
  std::vector<JobPicture> pictures;
  std::uint32_t width{96}, height{64};
  std::uint64_t seed{77};
  std::uint32_t latent_frames{3}, audio_latents{5};

  PictureStageJob job() const {
    PictureStageJob j;
    j.ids = ids;
    j.pictures = pictures;
    j.width = width;
    j.height = height;
    j.seed = seed;
    j.latent_frames = latent_frames;
    j.audio_latents = audio_latents;
    return j;
  }
};

JobPicture picture(Anchor anchor, std::uint8_t first_byte, std::uint32_t width, std::uint32_t height) {
  JobPicture p;
  p.anchor = anchor;
  p.rgb.assign(static_cast<std::size_t>(width) * height * 3, 7);
  p.rgb[0] = first_byte;
  return p;
}

// `<Picture 1>: ` and the prompt's own tokens are stand-ins (101 ...); each picture is the start marker, ONE placeholder and the end marker.
Case two_pictures() {
  Case c;
  c.ids = {101, 102, kStart, kPad, kEnd, 103, 104, kStart, kPad, kEnd, 105, 106};
  c.pictures.push_back(picture(Anchor::First, 10, c.width, c.height));
  c.pictures.push_back(picture(Anchor::Last, 200, c.width, c.height));
  return c;
}

// ---------------------------------------------------------------------------------------------------------------------- the prompt

ZT_TEST(h3_pictures, a_placeholder_is_repeated_for_the_rows_of_its_picture_and_the_tags_are_the_engines) {
  const Case c = two_pictures();
  Stand stand;
  Result<PictureStage> got = run_picture_stage(stand, c.job());
  ZT_REQUIRE_OK(got);
  Result<vision::PictureGrid> grid = vision::picture_grid(c.height, c.width);
  ZT_REQUIRE_OK(grid);
  const std::uint32_t rows = grid.value().tokens();
  ZT_CHECK(rows >= 64u);  // a small picture is scaled up to at least 65536 samples: 16 x 16 patches, 8 x 8 merged

  std::vector<std::int32_t> want{101, 102, kStart};
  want.insert(want.end(), rows, kPad);
  want.insert(want.end(), {kEnd, 103, 104, kStart});
  want.insert(want.end(), rows, kPad);
  want.insert(want.end(), {kEnd, 105, 106});
  ZT_CHECK(got.value().expanded_ids == want);
  ZT_CHECK(stand.ids_seen == want);
  ZT_CHECK_EQ(got.value().text.tokens, static_cast<std::uint32_t>(want.size()));
  ZT_CHECK_EQ(got.value().facts.tokens, static_cast<std::uint32_t>(want.size()));
  ZT_CHECK(got.value().facts.picture_tokens == (std::vector<std::uint32_t>{rows, rows}));

  // the language model was shown where each picture's rows are and what the tower made of that picture (the first picture's rows count from 1000, the second's from 2000)
  ZT_REQUIRE_EQ(stand.visuals_seen.size(), std::size_t{2});
  ZT_CHECK_EQ(stand.visuals_seen[0].start, 3u);
  ZT_CHECK_EQ(stand.visuals_seen[1].start, 3u + rows + 1u + 2u + 1u);
  for (const TextVisual& v : stand.visuals_seen) {
    ZT_CHECK_EQ(v.rows, grid.value().merged_rows());
    ZT_CHECK_EQ(v.cols, grid.value().merged_cols());
    ZT_CHECK_EQ(v.deepstack.size(), std::size_t{3});
  }
  ZT_CHECK_EQ(stand.first_merged[0], 1000.0F);  // 1000 * (index + 1) + row 0
  ZT_CHECK_EQ(stand.first_merged[1], 2000.0F);

  // the states are the language model's, token for token, and the tags are 0 over each picture's rows and the markers around them
  ZT_REQUIRE_EQ(got.value().text.states.size(), want.size() * kWidth);
  for (std::size_t t = 0; t < want.size(); ++t) ZT_CHECK_EQ(got.value().text.states[t * kWidth], static_cast<float>(want[t]));
  std::vector<std::uint8_t> tags(want.size(), 1);
  for (const std::size_t start : {std::size_t{3}, std::size_t{3 + rows + 1 + 2 + 1}}) {
    for (std::size_t t = start - 1; t < start + rows + 1; ++t) tags[t] = 0;
  }
  ZT_CHECK(got.value().text.tags == tags);
  ZT_CHECK_EQ(got.value().facts.text_layer_load_seconds, 0.25);
  ZT_CHECK_EQ(got.value().facts.text_layer_run_seconds, 0.5);
}

ZT_TEST(h3_pictures, a_pad_the_prompt_typed_itself_after_the_pictures_stays_an_ordinary_token) {
  Case c;
  c.ids = {kStart, kPad, kEnd, 5, kPad, 6};
  c.pictures.push_back(picture(Anchor::First, 1, c.width, c.height));
  Stand stand;
  Result<PictureStage> got = run_picture_stage(stand, c.job());
  ZT_REQUIRE_OK(got);
  Result<vision::PictureGrid> grid = vision::picture_grid(c.height, c.width);
  ZT_REQUIRE_OK(grid);
  const std::uint32_t rows = grid.value().tokens();
  const std::vector<std::int32_t>& ids = got.value().expanded_ids;
  ZT_REQUIRE_EQ(ids.size(), std::size_t{6} - 1 + rows);
  ZT_CHECK_EQ(ids[ids.size() - 2], kPad);  // the typed one: one token, not a picture
  ZT_CHECK_EQ(got.value().text.tags[ids.size() - 2], std::uint8_t{1});
  ZT_CHECK_EQ(got.value().text.tags[0], std::uint8_t{0});                      // the start marker
  ZT_CHECK_EQ(got.value().text.tags[rows + 1], std::uint8_t{0});               // the end marker
  ZT_CHECK_EQ(got.value().text.tags[rows + 2], std::uint8_t{1});
  ZT_CHECK_EQ(stand.visuals_seen.size(), std::size_t{1});
}

ZT_TEST(h3_pictures, expanding_a_prompt_by_itself_and_its_size_without_making_it) {
  Result<vision::PictureGrid> grid = vision::picture_grid(480, 832);
  ZT_REQUIRE_OK(grid);
  ZT_CHECK_EQ(grid.value().tokens(), 390u);  // 30 x 52 patches, 15 x 26 merged: a 480 x 832 picture is the engine's 390 rows
  const std::vector<vision::PictureGrid> two(2, grid.value());
  const std::vector<std::int32_t> ids{9, kStart, kPad, kEnd, kStart, kPad, kEnd, 8};
  std::vector<vision::VisualSpan> spans;
  Result<std::vector<std::int32_t>> got = expand_picture_ids(ids, two, kPad, &spans);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().size(), std::size_t{8} - 2 + 780);
  ZT_REQUIRE_EQ(spans.size(), std::size_t{2});
  ZT_CHECK_EQ(spans[0].start, 2u);
  ZT_CHECK_EQ(spans[0].rows, 15u);
  ZT_CHECK_EQ(spans[0].cols, 26u);
  ZT_CHECK_EQ(spans[1].start, 2u + 390u + 2u);
  Result<std::uint64_t> size = expanded_prompt_size(ids.size(), 2, 480, 832);
  ZT_REQUIRE_OK(size);
  ZT_CHECK_EQ(size.value(), std::uint64_t{8 - 2 + 780});
  ZT_CHECK_ERR(expanded_prompt_size(ids.size(), 2, 0, 832), Errc::InvalidArgument);
  ZT_CHECK_ERR(expanded_prompt_size(1, 2, 480, 832), Errc::InvalidArgument);  // more placeholders than ids

  // a prompt for one picture and a second one's placeholder: the second is the prompt's own token
  const std::vector<vision::PictureGrid> one(1, grid.value());
  Result<std::vector<std::int32_t>> spare = expand_picture_ids(ids, one, kPad, nullptr);
  ZT_REQUIRE_OK(spare);
  ZT_CHECK_EQ(spare.value().size(), std::size_t{8} - 1 + 390);
  // a window that is too small once the pictures are shown
  const std::vector<std::int32_t> long_prompt = [&] {
    std::vector<std::int32_t> v{kStart, kPad, kEnd};
    v.insert(v.end(), kTextMaxTokens - 3, 4);
    return v;
  }();
  ZT_CHECK_ERR_MSG(expand_picture_ids(long_prompt, one, kPad, nullptr), Errc::InvalidArgument, "once its 1 picture(s) are shown");
}

// ------------------------------------------------------------------------------------------------------------------------ the tape

ZT_TEST(h3_pictures, the_tape_is_the_engines_draw_for_the_seed_and_each_picture_has_its_noise_and_its_latent) {
  const Case c = two_pictures();
  Stand stand;
  Result<PictureStage> got = run_picture_stage(stand, c.job());
  ZT_REQUIRE_OK(got);
  const NativeTape& tape = got.value().tape;
  Result<NoiseTape> want = draw_noise_tape(c.seed, c.latent_frames, c.height / 16, c.width / 16, c.audio_latents, 2);
  ZT_REQUIRE_OK(want);
  ZT_CHECK_EQ(tape.latent_frames, c.latent_frames);
  ZT_CHECK_EQ(tape.latent_height, c.height / 16);
  ZT_CHECK_EQ(tape.latent_width, c.width / 16);
  ZT_CHECK_EQ(tape.audio_latents, c.audio_latents);
  ZT_CHECK(tape.video_noise == want.value().video);
  ZT_CHECK(tape.audio_noise == want.value().audio);
  ZT_REQUIRE_EQ(tape.keyframes.size(), std::size_t{2});
  ZT_CHECK(tape.keyframes[0].anchor == Anchor::First);
  ZT_CHECK(tape.keyframes[1].anchor == Anchor::Last);
  ZT_CHECK(tape.keyframes[0].noise == want.value().conditions[0]);
  ZT_CHECK(tape.keyframes[1].noise == want.value().conditions[1]);
  // each picture's latent is its own (the stand-in encodes the first byte), in the layout of a staged keyframe: [24, 1, rows, cols]
  const std::size_t plane = static_cast<std::size_t>(c.height / 16) * (c.width / 16);
  for (std::size_t k = 0; k < 2; ++k) {
    ZT_REQUIRE_EQ(tape.keyframes[k].latent.size(), plane * kVideoLatentChannels);
    const float first = k == 0 ? 10.0F : 200.0F;
    ZT_CHECK_EQ(tape.keyframes[k].latent[0], first);
    ZT_CHECK_EQ(tape.keyframes[k].latent[5 * plane + 3], first + 5.0F + 0.75F);
  }
  ZT_CHECK(want.value().conditions[0] != want.value().conditions[1]);  // the two pictures do not share a draw

  // a job with only its last picture draws one picture's noise, which leads the tape: the video noise is a different draw than with two
  Case last;
  last.ids = {kStart, kPad, kEnd, 8};
  last.pictures.push_back(picture(Anchor::Last, 30, last.width, last.height));
  Stand other;
  Result<PictureStage> alone = run_picture_stage(other, last.job());
  ZT_REQUIRE_OK(alone);
  Result<NoiseTape> one = draw_noise_tape(last.seed, last.latent_frames, last.height / 16, last.width / 16, last.audio_latents, 1);
  ZT_REQUIRE_OK(one);
  ZT_REQUIRE_EQ(alone.value().tape.keyframes.size(), std::size_t{1});
  ZT_CHECK(alone.value().tape.keyframes[0].anchor == Anchor::Last);
  ZT_CHECK(alone.value().tape.keyframes[0].noise == one.value().conditions[0]);
  ZT_CHECK(alone.value().tape.video_noise == one.value().video);
  ZT_CHECK(alone.value().tape.video_noise != want.value().video);

  // another seed is another tape
  Case reseeded = two_pictures();
  reseeded.seed = 78;
  Stand third;
  Result<PictureStage> again = run_picture_stage(third, reseeded.job());
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().tape.video_noise != tape.video_noise);
  ZT_CHECK(again.value().tape.keyframes[0].noise != tape.keyframes[0].noise);
}

// A tape the stage made is a tape the pipeline's reader accepts, and the keyframes it holds are the keyframes the staged files would have given.
ZT_TEST(h3_pictures, the_tape_reads_back_as_the_staged_tape_would) {
  const Case c = two_pictures();
  Stand stand;
  Result<PictureStage> got = run_picture_stage(stand, c.job());
  ZT_REQUIRE_OK(got);
  const std::uint32_t text_dim = kWidth;
  const StagedFiles none;
  Result<StagedJob> read = read_staged_job(none, text_dim, &got.value().text, &got.value().tape);
  ZT_REQUIRE_OK(read);
  ZT_CHECK_EQ(read.value().latent_height, c.height / 16);
  ZT_CHECK_EQ(read.value().latent_width, c.width / 16);
  ZT_REQUIRE_EQ(read.value().keyframes.size(), std::size_t{2});
  ZT_CHECK(read.value().keyframes[0].anchor == Anchor::First);
  ZT_CHECK(read.value().keyframes[1].anchor == Anchor::Last);
  Result<std::vector<float>> rows = keyframe_rows(got.value().tape.keyframes[1].latent, got.value().tape.keyframes[1].noise, c.height / 16, c.width / 16);
  ZT_REQUIRE_OK(rows);
  ZT_CHECK(read.value().keyframes[1].rows == rows.value());
  ZT_CHECK_EQ(read.value().text_tokens, got.value().text.tokens);
}

// ----------------------------------------------------------------------------------------------------------------------- the models

ZT_TEST(h3_pictures, the_models_run_one_after_the_other_each_ended_before_the_next_and_the_phases_are_named) {
  const Case c = two_pictures();
  Stand stand;
  std::vector<std::string> phases;
  PictureStageCallbacks callbacks;
  callbacks.phase = [&](const char* name) { phases.emplace_back(name); };
  const bool never = false;
  callbacks.cancelled = [&] { return never; };
  Result<PictureStage> got = run_picture_stage(stand, c.job(), callbacks);
  ZT_REQUIRE_OK(got);
  ZT_CHECK(stand.events == (std::vector<std::string>{"latent", "latent", "end_latents", "tower", "tower", "end_tower", "language_model", "end_language_model"}));
  ZT_CHECK(phases == (std::vector<std::string>{"picture_encode", "text_encode"}));
  ZT_CHECK(static_cast<bool>(stand.cancel_seen));  // the language model was handed the cancel to ask between layers
  ZT_CHECK(got.value().facts.seconds >= 0.0);
}

ZT_TEST(h3_pictures, a_cancel_is_passed_on_before_the_next_model_and_every_model_is_ended) {
  const Case c = two_pictures();
  {
    // asked before anything runs
    Stand stand;
    PictureStageCallbacks callbacks;
    callbacks.cancelled = [] { return true; };
    ZT_CHECK_ERR(run_picture_stage(stand, c.job(), callbacks), Errc::Cancelled);
    ZT_CHECK(stand.events.empty());
  }
  {
    // after the latents: no picture goes through the tower, and what was open is ended
    Stand stand;
    PictureStageCallbacks callbacks;
    callbacks.cancelled = [&] { return stand.events.size() >= 3; };
    ZT_CHECK_ERR(run_picture_stage(stand, c.job(), callbacks), Errc::Cancelled);
    ZT_CHECK(stand.events == (std::vector<std::string>{"latent", "latent", "end_latents"}));
  }
  {
    // after the first of the two pictures' latents: the encoder is open and is ended on the way out
    Stand stand;
    PictureStageCallbacks callbacks;
    callbacks.cancelled = [&] { return stand.events.size() >= 1; };
    ZT_CHECK_ERR(run_picture_stage(stand, c.job(), callbacks), Errc::Cancelled);
    ZT_CHECK(stand.events == (std::vector<std::string>{"latent", "end_latents"}));
  }
}

ZT_TEST(h3_pictures, a_model_that_fails_stops_the_stage_with_its_own_error_and_what_is_open_is_ended) {
  const Case c = two_pictures();
  Stand stand;
  stand.fail_tower_at = 1;  // the second picture's tower
  ZT_CHECK_ERR_MSG(run_picture_stage(stand, c.job()), Errc::Io, "the tower broke");
  ZT_CHECK(stand.events == (std::vector<std::string>{"latent", "latent", "end_latents", "tower", "tower", "end_tower"}));
}

ZT_TEST(h3_pictures, a_tower_that_returns_the_wrong_rows_is_an_internal_error_not_a_prompt) {
  struct Short final : PictureModels {
    Stand inner;
    Result<std::vector<float>> latent(std::span<const std::uint8_t> r, std::uint32_t h, std::uint32_t w, const std::function<bool()>& x) override { return inner.latent(r, h, w, x); }
    Status end_latents() override { return inner.end_latents(); }
    Result<vision::VisionResult> tower(std::span<const std::uint8_t> r, std::uint32_t h, std::uint32_t w, const std::function<bool()>& x) override {
      Result<vision::VisionResult> got = inner.tower(r, h, w, x);
      if (got) {
        got.value().merged.pop_back();
      }
      return got;
    }
    Status end_tower() override { return inner.end_tower(); }
    Result<TextResult> language_model(const TextInputs& i) override { return inner.language_model(i); }
    Result<std::uint32_t> text_width() override { return inner.text_width(); }
    Status end_language_model() override { return inner.end_language_model(); }
  } broken;
  const Case c = two_pictures();
  ZT_CHECK_ERR_MSG(run_picture_stage(broken, c.job()), Errc::Internal, "the tower made");
  ZT_CHECK(broken.inner.events.back() == "end_tower");
}

// ----------------------------------------------------------------------------------------------------------------------- the refusals

ZT_TEST(h3_pictures, a_job_the_stage_cannot_finish_is_refused_by_name_before_any_model_is_touched) {
  const auto refuses = [](const char* what, const std::function<void(Case&)>& damage, const char* text) {
    Case c = two_pictures();
    damage(c);
    Stand stand;
    const Result<PictureStage> got = run_picture_stage(stand, c.job());
    if (got.ok() || got.error().code != Errc::InvalidArgument || got.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected an invalid-argument refusal containing \"" + text + "\"; got " + zt::error_text(got));
    }
    if (!stand.events.empty()) zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': a model was touched before the job was refused");
  };
  refuses("no picture", [](Case& c) { c.pictures.clear(); }, "takes 1 or 2 pictures; this job has 0");
  refuses("three pictures", [](Case& c) { c.pictures.push_back(c.pictures[0]); }, "this job has 3");
  refuses("the last picture before the first", [](Case& c) { std::swap(c.pictures[0], c.pictures[1]); }, "first picture and then the last picture");
  refuses("two first pictures", [](Case& c) { c.pictures[1].anchor = Anchor::First; }, "first picture and then the last picture");
  refuses("a picture that is neither", [](Case& c) { c.pictures.pop_back(); c.pictures[0].anchor = Anchor::Frame; c.ids = {kStart, kPad, kEnd, 3}; }, "first or its last");
  refuses("a picture of the wrong size in bytes", [](Case& c) { c.pictures[1].rgb.pop_back(); }, "holds");
  refuses("a width that is not a multiple of 16", [](Case& c) { c.width = 100; for (JobPicture& p : c.pictures) p.rgb.assign(100 * 64 * 3, 1); }, "multiple of 16");
  refuses("a side under 32", [](Case& c) { c.height = 16; for (JobPicture& p : c.pictures) p.rgb.assign(96 * 16 * 3, 1); }, "at least 32");
  refuses("an odd latent grid", [](Case& c) { c.width = 48; for (JobPicture& p : c.pictures) p.rgb.assign(48 * 64 * 3, 1); }, "must be even");
  refuses("a tape with no frames", [](Case& c) { c.latent_frames = 0; }, "no video frames");
  refuses("a tape with no audio", [](Case& c) { c.audio_latents = 0; }, "no audio latents");
  refuses("no ids", [](Case& c) { c.ids.clear(); }, "no ids");
  refuses("one placeholder for two pictures", [](Case& c) { c.ids = {kStart, kPad, kEnd, 4}; }, "1 placeholder(s) for 2 picture(s)");
  refuses("a placeholder outside the markers", [](Case& c) { c.ids = {kPad, 4, kStart, kPad, kEnd}; }, "not between a vision start and a vision end marker");
  refuses("a placeholder with no end marker", [](Case& c) { c.ids = {kStart, kPad, 4, kStart, kPad, kEnd}; }, "not between a vision start and a vision end marker");
  refuses("a prompt that is too long once the pictures are shown", [](Case& c) { c.ids.insert(c.ids.end(), 2100, 7); }, "the core's encoder takes");
}

ZT_TEST(h3_pictures, a_reference_picture_gets_its_own_grid_noise_and_latent_in_tape_order) {
  // Z-845 IPC 1.9: FastH3 Omni's references follow the clip pictures in the prompt and in the
  // tape. A reference is 64x64 (32-snapped), so its VAE latent is [24, 1, 4, 4] - NOT the job's grid.
  Case c;
  c.ids = {kStart, kPad, kEnd, 9};
  JobPicture ref;
  ref.reference = true;
  ref.anchor = Anchor::Frame;
  ref.frame_index = 0;
  ref.height = ref.width = 64;
  ref.rgb.assign(64 * 64 * 3, 11);
  c.pictures.push_back(ref);

  Stand stand;
  Result<PictureStage> got = run_picture_stage(stand, c.job());
  ZT_REQUIRE_OK(got);
  ZT_CHECK(got->tape.keyframes.empty());
  ZT_REQUIRE_EQ(got->tape.image_refs.size(), std::size_t{1});
  const NativeTape::Keyframe& made = got->tape.image_refs[0];
  ZT_CHECK_EQ(made.latent_height, std::uint32_t{4});
  ZT_CHECK_EQ(made.latent_width, std::uint32_t{4});
  ZT_REQUIRE_EQ(made.latent.size(), std::size_t{24 * 4 * 4});
  ZT_REQUIRE_EQ(made.noise.size(), made.latent.size());
  // the generator draws the reference first, then the video, then the audio
  std::vector<std::pair<std::uint32_t, std::uint32_t>> grids{{4, 4}};
  Result<NoiseTape> want = draw_noise_tape_grids(c.seed, c.latent_frames, c.height / 16, c.width / 16, c.audio_latents, grids);
  ZT_REQUIRE_OK(want);
  ZT_CHECK(made.noise == want->conditions[0]);
  ZT_CHECK(got->tape.video_noise == want->video);
  ZT_CHECK(got->tape.audio_noise == want->audio);
  ZT_REQUIRE_EQ(stand.events.size(), std::size_t{6});
  ZT_CHECK(stand.events[0] == "latent" && stand.events[3] == "end_tower");
  ZT_REQUIRE_EQ(stand.visuals_seen.size(), std::size_t{1});
}

ZT_TEST(h3_pictures, a_picture_latent_key_tells_every_input_apart) {
  const std::vector<std::uint8_t> rgb(32 * 64 * 3, 9);
  const PictureLatentCache::Key base = picture_latent_key("vae|100|7", rgb, 32, 64);
  ZT_CHECK(base == picture_latent_key("vae|100|7", rgb, 32, 64));  // the same picture, the same key
  ZT_CHECK(base != picture_latent_key("vae|100|8", rgb, 32, 64));  // another checkpoint (its time)
  ZT_CHECK(base != picture_latent_key("vae|101|7", rgb, 32, 64));  // another checkpoint (its size)
  ZT_CHECK(base != picture_latent_key("vae2|100|7", rgb, 32, 64));
  ZT_CHECK(base != picture_latent_key("vae|100|7", rgb, 64, 32));  // the same bytes at another shape
  std::vector<std::uint8_t> changed = rgb;
  changed.back() = 10;
  ZT_CHECK(base != picture_latent_key("vae|100|7", changed, 32, 64));  // one pixel
  changed = rgb;
  changed.front() = 8;
  ZT_CHECK(base != picture_latent_key("vae|100|7", changed, 32, 64));
}

ZT_TEST(h3_pictures, the_latent_cache_keeps_the_latest_sixteen_and_hands_back_what_it_was_given) {
  PictureLatentCache cache;
  const auto key = [](std::uint8_t pixel) { return picture_latent_key("vae", std::vector<std::uint8_t>(32 * 32 * 3, pixel), 32, 32); };
  const auto latent = [](float v) { return std::vector<float>(6, v); };
  std::vector<float> got;
  ZT_CHECK(!cache.find(key(0), got));
  for (int i = 0; i < 16; ++i) cache.put(key(static_cast<std::uint8_t>(i)), latent(static_cast<float>(i)));
  ZT_CHECK_EQ(cache.size(), 16u);
  ZT_REQUIRE(cache.find(key(0), got));  // the oldest, now the most recent
  ZT_CHECK(got == latent(0.0f));
  cache.put(key(16), latent(16.0f));    // the seventeenth: the oldest not read goes, which is picture 1
  ZT_CHECK_EQ(cache.size(), 16u);
  ZT_CHECK(!cache.find(key(1), got));
  ZT_CHECK(cache.find(key(0), got));
  ZT_CHECK(cache.find(key(2), got));
  ZT_CHECK(got == latent(2.0f));
  cache.put(key(2), latent(99.0f));     // the same picture again replaces its latent and does not grow the store
  ZT_CHECK_EQ(cache.size(), 16u);
  ZT_REQUIRE(cache.find(key(2), got));
  ZT_CHECK(got == latent(99.0f));
  cache.clear();
  ZT_CHECK_EQ(cache.size(), 0u);
  ZT_CHECK(!cache.find(key(2), got));
}

ZT_TEST(h3_pictures, the_production_models_name_the_checkpoint_they_cannot_open) {
  host::Context ctx = ref::mock_context();
  const Case c = two_pictures();
  const std::filesystem::path gone = std::filesystem::temp_directory_path() / "zethus_no_such_checkpoint_dir" / "x.safetensors";
  PictureFiles files;
  files.text_encoder = gone;
  files.video_vae = gone;
  const Result<PictureStage> got = run_picture_stage(ctx, files, c.job());
  ZT_REQUIRE(!got.ok());
  ZT_CHECK(got.error().message.find("video VAE checkpoint") != std::string::npos);
}

}  // namespace
