// The MiniMax H3 clip decode (h3_clip_decode.hpp): the two VAEs over the two latents a job leaves, to a frames file and a waveform file, on the mock backend and two small
// synthetic decoders (the video VAE's decoder is judged in h3_video_vae_decoder_test and against the engine's pixels on the card, the audio VAE in h3_audio_vae_test and
// cuda_h3_audio_test). What this holds is what the stage adds around them:
//
//   * the frames file is what the video decode gives for the same latent (the same bytes, frame after frame), and the waveform file is the audio decode's interleaved
//     stereo, float32, cut to the clip's span plus the tail (the pipeline's trim), nothing more;
//   * the files appear whole or not at all: a refusal, a cancel and a latent that cannot be read leave neither of them behind, and no `.part` file;
//   * the arithmetic of the trim, and the reading of the audio latent (its names, its shapes, a value that is not finite).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "h3_audio_vae_synthetic.hpp"
#include "h3_video_vae_synthetic.hpp"
#include "zethus/core/h3_clip_decode.hpp"
#include "zethus/core/h3_vae_cli.hpp"
#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
namespace fs = std::filesystem;
namespace vsynth = zethus::h3::vae::synth;
namespace asynth = zethus::h3::audio::synth;
namespace vt = zethus::ltx25::vae_test;

h3::vae::VaeDims video_dims() {
  h3::vae::VaeDims d;
  d.hidden = 128;
  d.heads = 2;
  d.head_dim = 64;
  d.ffn = 256;
  d.layers = 2;
  d.rope_pairs = 24;
  return d;
}

fs::path write_video_checkpoint(const std::string& name) {
  const h3::vae::VaeDims d = video_dims();
  std::vector<vsynth::TensorSpec> all = vsynth::edge_tensors(d, vsynth::Style::Gentle);
  for (std::uint32_t i = 0; i < d.layers; ++i) {
    std::vector<vsynth::TensorSpec> block = vsynth::block_tensors(d, i, 3U * d.heads * d.head_dim, vsynth::Style::Gentle);
    all.insert(all.end(), block.begin(), block.end());
  }
  return vsynth::write_safetensors(name, all);
}

constexpr std::uint32_t kVideoFrames = 8, kRows = 1, kCols = 2;  // the video latent: frames, rows, columns (the file's order is [24][frames][rows][cols])

std::vector<std::uint8_t> read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool present(const fs::path& p) {
  std::error_code ec;
  return fs::exists(p, ec);
}

// The files a job needs, in the scratch directory: both checkpoints, both latents, and a directory of its own for the outputs.
struct Rig {
  h3::audio::AudioVaeDims adims = asynth::tiny_dims();
  h3::vae::VaeDims vdims = video_dims();
  asynth::Synth synth = asynth::make_synth(adims);
  h3::ClipDecodeJob job;
  std::vector<float> audio_values;
  std::uint32_t audio_frames{0};
  std::string tag;

  explicit Rig(const std::string& tag_in, std::uint32_t audio_frames_in = 12) : audio_frames(audio_frames_in), tag(tag_in) {
    job.video_vae = write_video_checkpoint("clip_" + tag + "_video_vae.safetensors");
    job.audio_vae = asynth::write_checkpoint(synth, ("clip_" + tag + "_audio_vae.safetensors").c_str());
    job.out_dir = job.video_vae.parent_path() / ("clip_" + tag + "_out");
    std::error_code ignored;
    fs::remove_all(job.out_dir, ignored);
    fs::create_directories(job.out_dir);
    vt::Lcg video_rng(41);
    const std::vector<float> video = vt::random_floats(video_rng, std::size_t{h3::vae::kLatentChannels} * kVideoFrames * kRows * kCols, 0.8);
    job.video_latent = vt::write_safetensors("clip_" + tag + "_video_latent.safetensors",
                                             {vt::TensorSpec{"video_latent", "F32", {1, h3::vae::kLatentChannels, kVideoFrames, kRows, kCols}, vt::f32_bytes(video)}});
    audio_values = asynth::seeded_latent(adims, audio_frames, 77);
    job.audio_latent = write_audio_latent(audio_values, "audio_latent", {1, adims.latent_channels, adims.stereo, audio_frames}, "a");
    job.frames = 20;
    job.fps = 24.0;
    job.video_dims = &vdims;
    job.video_activation = DType::F32;
    job.video_attention = h3::vae::DecoderOptions::AttentionMode::Dense;
    job.audio_dims = &adims;
    job.audio_activation = DType::F32;
  }

  fs::path write_audio_latent(const std::vector<float>& values, const std::string& name, std::vector<std::uint64_t> shape, const std::string& suffix) const {
    return vt::write_safetensors("clip_" + tag + "_audio_latent_" + suffix + ".safetensors", {vt::TensorSpec{name, "F32", std::move(shape), vt::f32_bytes(values)}});
  }

  // What the video decode gives for this latent on its own: the library's reference, through the same command code the stage calls.
  std::vector<std::uint8_t> reference_frames(host::Context& ctx) const {
    h3::vae::cli::Options o;
    o.vae = job.video_vae;
    o.latent = job.video_latent;
    o.out = job.out_dir / "reference.rgb";
    o.frames = job.frames;
    o.activation = DType::F32;
    o.attention = h3::vae::DecoderOptions::AttentionMode::Dense;
    Result<h3::vae::cli::Report> report = h3::vae::cli::decode_with(ctx, o, vdims);
    ZT_REQUIRE_OK(report);
    std::vector<std::uint8_t> bytes = read_bytes(o.out);
    std::error_code ignored;
    fs::remove(o.out, ignored);
    return bytes;
  }
};

bool nothing_left(const h3::ClipDecodeJob& job) {
  for (const char* name : {"frames.rgb", "frames.rgb.part", "audio.f32", "audio.f32.part"}) {
    if (present(job.out_dir / name)) return false;
  }
  return true;
}

}  // namespace

ZT_TEST(h3_clip_decode, the_audio_trim_is_the_clips_span_plus_the_pipelines_tail_and_never_more_than_the_latent_holds) {
  // 22 frames at 24 fps is 29333 samples at 32 kHz; the tail is 5 latent frames of 800 samples
  ZT_CHECK_EQ(h3::audio_samples_to_keep(22, 24.0, 100000), 29333u + 4000u);
  ZT_CHECK_EQ(h3::audio_samples_to_keep(121, 24.0, 1000000), 161333u + 4000u);
  ZT_CHECK_EQ(h3::audio_samples_to_keep(22, 24.0, 20000), 20000u);  // a latent shorter than the span: all of it
  ZT_CHECK_EQ(h3::audio_samples_to_keep(22, 0.0, 100000), 4000u);   // no rate, no span: the tail alone (the stage refuses this before it gets here)
}

ZT_TEST(h3_clip_decode, the_frames_file_is_the_video_decode_and_the_waveform_file_is_the_audio_decode_cut_to_the_clip) {
  host::Context ctx = vt::mock_context();
  Rig rig("a");
  const std::vector<std::uint8_t> want_frames = rig.reference_frames(ctx);
  ZT_REQUIRE(!want_frames.empty());

  Result<h3::DecodedClip> clip = h3::decode_clip(ctx, rig.job);
  ZT_REQUIRE_OK(clip);
  ZT_CHECK_EQ(clip->frames, 20u);
  ZT_CHECK(clip->width > 0 && clip->height > 0);
  ZT_CHECK_EQ(clip->frames_bytes, static_cast<std::uint64_t>(20) * clip->width * clip->height * 3);
  ZT_CHECK(clip->frames_file == rig.job.out_dir / "frames.rgb");
  ZT_CHECK(clip->audio_file == rig.job.out_dir / "audio.f32");
  ZT_CHECK(read_bytes(clip->frames_file) == want_frames);  // the same bytes the video decode makes, frame after frame
  ZT_CHECK_EQ(clip->video_linear, std::string("w8a16"));
  ZT_CHECK_EQ(clip->video_attention, std::string("dense"));
  ZT_CHECK(clip->video_ms > 0.0 && clip->audio_ms > 0.0 && clip->total_ms >= clip->video_ms);

  // the waveform: what the audio decoder makes of the latent, cut to the span plus the tail (here the latent is shorter than that: all of it), interleaved stereo
  const std::uint32_t latent_samples = rig.audio_frames * rig.adims.hop;
  ZT_CHECK_EQ(clip->audio_samples, std::min(h3::audio_samples_to_keep(20, 24.0, latent_samples), latent_samples));
  ZT_CHECK_EQ(clip->audio_sample_rate, 32000u);
  Result<h3::audio::AudioResult> want = h3::audio::decode_audio_latent(ctx, rig.job.audio_vae, rig.audio_values, rig.audio_frames, clip->audio_samples, nullptr,
                                                                       DType::F32, &rig.adims);
  ZT_REQUIRE_OK(want);
  const std::vector<std::uint8_t> bytes = read_bytes(clip->audio_file);
  ZT_REQUIRE_EQ(bytes.size(), static_cast<std::size_t>(clip->audio_samples) * 2u * sizeof(float));
  ZT_REQUIRE_EQ(want->waveform.size(), static_cast<std::size_t>(clip->audio_samples) * 2u);
  ZT_CHECK(std::memcmp(bytes.data(), want->waveform.data(), bytes.size()) == 0);
  ZT_CHECK(!present(rig.job.out_dir / "frames.rgb.part") && !present(rig.job.out_dir / "audio.f32.part"));

  // a second job in the same directory replaces the files whole
  Result<h3::DecodedClip> again = h3::decode_clip(ctx, rig.job);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(read_bytes(again->frames_file) == want_frames);
}

ZT_TEST(h3_clip_decode, a_shorter_clip_than_the_latent_decodes_keeps_its_frames_and_a_longer_one_is_refused_by_name) {
  host::Context ctx = vt::mock_context();
  Rig rig("b");
  const std::vector<std::uint8_t> all = rig.reference_frames(ctx);
  rig.job.frames = 9;
  Result<h3::DecodedClip> shorter = h3::decode_clip(ctx, rig.job);
  ZT_REQUIRE_OK(shorter);
  ZT_CHECK_EQ(shorter->frames, 9u);
  const std::vector<std::uint8_t> bytes = read_bytes(shorter->frames_file);
  ZT_REQUIRE_EQ(bytes.size(), static_cast<std::size_t>(9) * shorter->width * shorter->height * 3);
  ZT_CHECK(std::equal(bytes.begin(), bytes.end(), all.begin()));  // the first nine frames of the full decode
  // more frames than the latent decodes to
  std::error_code ignored;
  fs::remove(rig.job.out_dir / "frames.rgb", ignored);
  fs::remove(rig.job.out_dir / "audio.f32", ignored);
  rig.job.frames = 5000;
  const Result<h3::DecodedClip> longer = h3::decode_clip(ctx, rig.job);
  ZT_CHECK(!longer.ok());
  ZT_CHECK(longer.error().message.find("frames") != std::string::npos);
  ZT_CHECK(nothing_left(rig.job));
}

ZT_TEST(h3_clip_decode, a_job_that_cannot_run_is_refused_by_what_is_wrong_and_leaves_no_file) {
  host::Context ctx = vt::mock_context();
  Rig rig("c");
  const auto refused = [&](const char* what, const std::function<void(h3::ClipDecodeJob&)>& edit, const char* part) {
    h3::ClipDecodeJob job = rig.job;
    edit(job);
    const Result<h3::DecodedClip> result = h3::decode_clip(ctx, job);
    if (result.ok() || result.error().message.find(part) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + part + "\"; got " +
                                                 (result.ok() ? std::string("a clip") : result.error().message));
    }
    if (!nothing_left(rig.job)) zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': a file was left behind");
  };
  refused("no frames", [](h3::ClipDecodeJob& j) { j.frames = 0; }, "frame count");
  refused("no rate", [](h3::ClipDecodeJob& j) { j.fps = 0.0; }, "frame rate");
  refused("no output directory", [&](h3::ClipDecodeJob& j) { j.out_dir = rig.job.out_dir / "missing"; }, "does not exist");
  refused("no video checkpoint", [&](h3::ClipDecodeJob& j) { j.video_vae = rig.job.out_dir / "none.safetensors"; }, "none.safetensors");
  refused("no video latent", [&](h3::ClipDecodeJob& j) { j.video_latent = rig.job.out_dir / "none_latent.safetensors"; }, "none_latent.safetensors");
  // the audio side fails after the pictures are made: those are taken back too
  refused("no audio checkpoint", [&](h3::ClipDecodeJob& j) { j.audio_vae = rig.job.out_dir / "none_audio.safetensors"; }, "none_audio.safetensors");
  refused("no audio latent", [&](h3::ClipDecodeJob& j) { j.audio_latent = rig.job.out_dir / "none_audio_latent.safetensors"; }, "none_audio_latent.safetensors");
  // an audio latent of the wrong shape, of a name it does not know among several, and with a value that is not finite
  std::vector<float> wider = rig.audio_values;
  wider.resize(wider.size() / rig.adims.latent_channels * (rig.adims.latent_channels + 1), 0.5F);
  const fs::path wrong = rig.write_audio_latent(wider, "audio_latent", {1, rig.adims.latent_channels + 1, rig.adims.stereo, rig.audio_frames}, "w");
  refused("an audio latent with the wrong channels", [&](h3::ClipDecodeJob& j) { j.audio_latent = wrong; }, "the decoder takes");
  std::vector<float> nan_values = rig.audio_values;
  nan_values[3] = std::nanf("");
  const fs::path nan_file = rig.write_audio_latent(nan_values, "audio_latent", {1, rig.adims.latent_channels, rig.adims.stereo, rig.audio_frames}, "n");
  refused("an audio latent with a value that is not finite", [&](h3::ClipDecodeJob& j) { j.audio_latent = nan_file; }, "not finite");
  const fs::path two = vt::write_safetensors("clip_c_two.safetensors",
                                             {vt::TensorSpec{"x", "F32", {1}, vt::f32_bytes({1.0F})}, vt::TensorSpec{"y", "F32", {1}, vt::f32_bytes({1.0F})}});
  refused("an audio latent file with two unknown tensors", [&](h3::ClipDecodeJob& j) { j.audio_latent = two; }, "expected audio_latent");
}

ZT_TEST(h3_clip_decode, the_audio_latent_is_found_by_any_of_its_names_or_as_the_only_tensor_and_may_drop_the_batch_axis) {
  host::Context ctx = vt::mock_context();
  Rig rig("d");
  Result<h3::DecodedClip> first = h3::decode_clip(ctx, rig.job);
  ZT_REQUIRE_OK(first);
  const std::vector<std::uint8_t> want = read_bytes(first->audio_file);
  const std::vector<std::uint64_t> three = {rig.adims.latent_channels, rig.adims.stereo, rig.audio_frames};
  const std::vector<std::uint64_t> four = {1, rig.adims.latent_channels, rig.adims.stereo, rig.audio_frames};
  int n = 0;
  for (const auto& [name, shape] : {std::pair<std::string, std::vector<std::uint64_t>>{"latent", four}, {"audio", four}, {"something_else", four}, {"audio_latent", three}}) {
    h3::ClipDecodeJob job = rig.job;
    job.audio_latent = rig.write_audio_latent(rig.audio_values, name, shape, "n" + std::to_string(++n));
    Result<h3::DecodedClip> clip = h3::decode_clip(ctx, job);
    ZT_REQUIRE_OK(clip);
    ZT_CHECK(read_bytes(clip->audio_file) == want);  // the same latent however it is named
  }
}

ZT_TEST(h3_clip_decode, a_cancel_ends_the_decode_and_no_file_is_kept) {
  host::Context ctx = vt::mock_context();
  Rig rig("e");
  // asked from the start: the video decode ends first
  {
    vt::Asker asker;
    asker.yes_at = 1;
    const std::function<bool()> cancel = asker.predicate();
    const Result<h3::DecodedClip> result = h3::decode_clip(ctx, rig.job, &cancel);
    ZT_REQUIRE(!result.ok());
    ZT_CHECK(result.error().code == Errc::Cancelled);
    ZT_CHECK(nothing_left(rig.job));
  }
  // let the pictures finish, cancel in the audio decode: the frames that were made are taken back too
  {
    vt::Asker counter;
    const std::function<bool()> count = counter.predicate();
    ZT_REQUIRE_OK(h3::decode_clip(ctx, rig.job, &count));
    ZT_REQUIRE(counter.asked > 2);
    std::error_code ignored;
    fs::remove(rig.job.out_dir / "frames.rgb", ignored);
    fs::remove(rig.job.out_dir / "audio.f32", ignored);
    vt::Asker late;
    late.yes_at = counter.asked - 1;  // the last ask of the whole stage: the audio decode's
    const std::function<bool()> cancel = late.predicate();
    const Result<h3::DecodedClip> result = h3::decode_clip(ctx, rig.job, &cancel);
    ZT_REQUIRE(!result.ok());
    ZT_CHECK(result.error().code == Errc::Cancelled);
    ZT_CHECK(nothing_left(rig.job));
  }
}
