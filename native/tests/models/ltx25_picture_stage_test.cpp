// The core's own picture stage (ltx25_picture_stage.hpp): the staged pixels file's reader and refusals, the encode of a picture into the token order the pipeline's
// conditions take, the conditions a job's pictures are made into, the stage from a checkpoint file, and what a cancel and a failure leave on the device. The encoder is the
// 22B model's topology with narrow channels (every block and stride of the real one, so the spatial scale is the real 32 and a job's grid is the job's), made from a synthetic
// checkpoint file through the mock backend plugin; the encoder itself is judged by ltx25_video_encoder_test (against a float64 reference) and by
// ltx25_video_encoder_golden_test (against the engine's own encoder with the real weights), so this file asks only what the stage does around it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_picture_stage.hpp"
#include "zethus/core/ltx25_video_encoder.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

constexpr std::uint32_t kLatentChannels = 4;

// The 22B model's blocks and strides with one residual layer each and narrow channels: patch 4, features 8, latent 4. The channels 8, 16, 32, 64, 64 divide into every
// unshuffle (the stride products are 4, 2, 8, 8), so the spatial scale is 4 * 1 * 2 * 2 * 2... as the real model's: 32 rows and columns per latent position.
VideoEncoderPlan narrow_plan() {
  using K = EncoderBlockSpec::Kind;
  const std::array<EncoderBlockSpec, 9> blocks{{
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {1, 2, 2}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 1, 1}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 1},
      {K::Res, 1, {1, 1, 1}, 1},
  }};
  Result<VideoEncoderPlan> plan = make_video_encoder_plan(kLatentChannels, 8, blocks, 3, 4);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

// The checkpoint's tensors for `plan` in its names and layout, bfloat16 as the real file is. `center_only` keeps one tap of every convolution, the one on the position
// itself (the current frame, the middle row and column): the network then mixes channels and never positions, so a latent position depends on its own block of pixels
// alone (every other part of the encoder, the patches and the unshuffles, moves values inside their own block) and a test can say exactly which positions a change moves.
std::vector<TensorSpec> checkpoint_tensors(const VideoEncoderPlan& plan, std::uint64_t seed, bool center_only = false) {
  Lcg rng(seed);
  std::vector<TensorSpec> tensors;
  const auto narrow = [](std::vector<float> v) {
    for (float& x : v) x = bf16_to_f32(f32_to_bf16(x));
    return v;
  };
  for (const VaeConvSpec& spec : plan.convs) {
    std::vector<float> weight = random_floats(rng, std::size_t{spec.out_channels} * spec.in_channels * 27, 1.5 / std::sqrt(27.0 * spec.in_channels));
    if (center_only) {
      for (std::size_t o = 0; o < spec.out_channels; ++o) {
        for (std::size_t i = 0; i < spec.in_channels; ++i) {
          float* taps = &weight[(o * spec.in_channels + i) * 27];
          const float kept = taps[(2 * 3 + 1) * 3 + 1] * 4.0F;
          std::fill(taps, taps + 27, 0.0F);
          taps[(2 * 3 + 1) * 3 + 1] = kept;
        }
      }
    }
    weight = narrow(std::move(weight));
    const std::vector<float> bias = narrow(random_floats(rng, spec.out_channels, 0.2));
    tensors.push_back({"encoder." + spec.stem + ".conv.weight", "BF16", {spec.out_channels, spec.in_channels, 3, 3, 3}, bf16_bytes(weight)});
    tensors.push_back({"encoder." + spec.stem + ".conv.bias", "BF16", {spec.out_channels}, bf16_bytes(bias)});
  }
  std::vector<float> stds(plan.latent_channels), means(plan.latent_channels);
  for (std::uint32_t c = 0; c < plan.latent_channels; ++c) {
    stds[c] = static_cast<float>(1.0 + 0.5 * rng.next());
    means[c] = static_cast<float>(0.5 * rng.next());
  }
  tensors.push_back({"per_channel_statistics.std-of-means", "BF16", {plan.latent_channels}, bf16_bytes(narrow(stds))});
  tensors.push_back({"per_channel_statistics.mean-of-means", "BF16", {plan.latent_channels}, bf16_bytes(narrow(means))});
  return tensors;
}

// A picture's pixels at one size: 8-bit values as the engine leaves them, v / 127.5 - 1, so each is in [-1, 1].
std::vector<float> picture_pixels(std::uint32_t height, std::uint32_t width, std::uint64_t seed) {
  Lcg rng(seed);
  std::vector<float> out(std::size_t{height} * width * 3);
  for (float& v : out) {
    const int level = static_cast<int>((rng.next() * 0.5 + 0.5) * 255.0 + 0.5);
    v = static_cast<float>(level) / 127.5F - 1.0F;
  }
  return out;
}

PicturePixels make_picture(std::uint32_t height, std::uint32_t width, std::uint64_t seed) {
  PicturePixels p;
  p.stage_1 = picture_pixels(height / 2, width / 2, seed);
  p.stage_2 = picture_pixels(height, width, seed + 1);
  return p;
}

// The job the tests run: 128 x 64 output pixels, 9 frames: a latent grid of 2 x 4 at stage 2 and 1 x 2 at stage 1.
constexpr std::uint32_t kWidth = 128;
constexpr std::uint32_t kHeight = 64;
constexpr std::uint32_t kFrames = 9;

// A rig: the checkpoint file, an encoder made from it, and what has to stay alive for it.
struct Rig {
  VideoEncoderPlan plan = narrow_plan();
  host::Context ctx = mock_context();
  std::filesystem::path file_path;
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointVideoVaeSource> source;
  std::optional<VideoEncoder> encoder;

  explicit Rig(const std::string& file_name, DType activation = DType::BF16, bool center_only = false) {
    file_path = write_safetensors(file_name, checkpoint_tensors(plan, 21, center_only));
    Result<SafetensorsFile> opened = SafetensorsFile::open(file_path);
    ZT_REQUIRE_OK(opened);
    file = std::make_unique<SafetensorsFile>(std::move(opened).value());
    source = std::make_unique<CheckpointVideoVaeSource>(*file, "encoder.");
    Result<VideoEncoder> made = VideoEncoder::create(ctx, plan, activation, *source);
    ZT_REQUIRE_OK(made);
    encoder.emplace(std::move(made).value());
  }
};

// tokens [h * w, channels] -> the checkpoint-side layout [1, channels, 1, h, w] a staged latent file holds
std::vector<float> channel_first(const std::vector<float>& tokens, std::uint32_t h, std::uint32_t w, std::uint32_t channels) {
  std::vector<float> out(tokens.size());
  const std::size_t grid = std::size_t{h} * w;
  for (std::size_t p = 0; p < grid; ++p) {
    for (std::uint32_t c = 0; c < channels; ++c) out[c * grid + p] = tokens[p * channels + c];
  }
  return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) { return identical(a, b); }

}  // namespace

// ------------------------------------------------------------------------------------------------------------------ the file

ZT_TEST(ltx25_picture_stage, staged_pixels_are_read_as_the_two_stages_of_a_job_with_the_frame_axis_optional) {
  const PicturePixels want = make_picture(kHeight, kWidth, 5);
  const std::filesystem::path framed =
      write_safetensors("picture_stage_framed.safetensors", {{"stage_1", "F32", {1, kHeight / 2, kWidth / 2, 3}, f32_bytes(want.stage_1)},
                                                              {"stage_2", "F32", {1, kHeight, kWidth, 3}, f32_bytes(want.stage_2)}});
  Result<PicturePixels> read = read_staged_pixels(framed, kHeight, kWidth);
  ZT_REQUIRE_OK(read);
  ZT_CHECK(same(read->stage_1, want.stage_1));  // the values arrive as they were written, in the order they were written (channels last)
  ZT_CHECK(same(read->stage_2, want.stage_2));
  // the frame axis is optional: the same values without it read the same
  const std::filesystem::path bare = write_safetensors("picture_stage_bare.safetensors", {{"stage_1", "F32", {kHeight / 2, kWidth / 2, 3}, f32_bytes(want.stage_1)},
                                                                                           {"stage_2", "F32", {kHeight, kWidth, 3}, f32_bytes(want.stage_2)}});
  Result<PicturePixels> read_bare = read_staged_pixels(bare, kHeight, kWidth);
  ZT_REQUIRE_OK(read_bare);
  ZT_CHECK(same(read_bare->stage_1, want.stage_1));
  ZT_CHECK(same(read_bare->stage_2, want.stage_2));
  // and what the file holds beyond the two pictures is not the core's business
  const std::filesystem::path extra = write_safetensors(
      "picture_stage_extra.safetensors", {{"note", "F32", {1}, f32_bytes({0.0F})},
                                          {"stage_1", "F32", {1, kHeight / 2, kWidth / 2, 3}, f32_bytes(want.stage_1)},
                                          {"stage_2", "F32", {1, kHeight, kWidth, 3}, f32_bytes(want.stage_2)}});
  Result<PicturePixels> read_extra = read_staged_pixels(extra, kHeight, kWidth);
  ZT_REQUIRE_OK(read_extra);
  ZT_CHECK(same(read_extra->stage_2, want.stage_2));
  // the end values of the range are pixels: 0 and 255 over 127.5 less 1
  std::vector<float> ends = want.stage_2;
  ends.front() = -1.0F;
  ends.back() = 1.0F;
  Result<PicturePixels> read_ends = read_staged_pixels(
      write_safetensors("picture_stage_ends.safetensors", {{"stage_1", "F32", {1, kHeight / 2, kWidth / 2, 3}, f32_bytes(want.stage_1)},
                                                            {"stage_2", "F32", {1, kHeight, kWidth, 3}, f32_bytes(ends)}}),
      kHeight, kWidth);
  ZT_REQUIRE_OK(read_ends);
  ZT_CHECK(same(read_ends->stage_2, ends));
}

// The file the gateway writes is the file the core reads. Every other case here writes its file with the core's own test helper, so this is the one that says the two agree
// on the bytes: native/tools/picture_pixels_golden.py made this 4 x 6 picture through the gateway's writer (backend/app/engine/picture_pixels.write_picture_pixels) from the
// formulas below, and the gateway's probe checks the writer still makes it byte for byte. (The writer's header is not padded to eight bytes, as some writers' are: the
// float32 values start at an odd offset, and the reader has to take them from there.)
ZT_TEST(ltx25_picture_stage, a_pixels_file_the_gateways_own_writer_made_is_read_as_the_formulas_that_made_it_say) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "picture_pixels_gateway.safetensors";
  ZT_REQUIRE(std::filesystem::is_regular_file(path));
  ZT_CHECK(std::filesystem::file_size(path) < 4096);  // a fixture, not a weights file
  const auto value = [](int level) { return static_cast<float>(level) / 127.5F - 1.0F; };
  std::vector<float> want_1;
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 3; ++x) {
      for (int c = 0; c < 3; ++c) want_1.push_back(value((53 * y + 29 * x + 101 * c + 7) % 256));
    }
  }
  std::vector<float> want_2;
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 6; ++x) {
      for (int c = 0; c < 3; ++c) want_2.push_back(value((37 * y + 11 * x + 83 * c) % 256));
    }
  }
  Result<PicturePixels> read = read_staged_pixels(path, 4, 6);
  ZT_REQUIRE_OK(read);
  ZT_REQUIRE_EQ(read->stage_1.size(), want_1.size());
  ZT_REQUIRE_EQ(read->stage_2.size(), want_2.size());
  ZT_CHECK(same(read->stage_1, want_1));  // every value, at the place its row, column and channel give it
  ZT_CHECK(same(read->stage_2, want_2));
  // a job of another size is refused by the shapes the file holds, and does not read the same values as another picture
  ZT_CHECK_ERR_MSG(read_staged_pixels(path, 8, 6), Errc::InvalidArgument, "'stage_1' is [2, 3, 3]");
  ZT_CHECK_ERR_MSG(read_staged_pixels(path, 4, 12), Errc::InvalidArgument, "'stage_1' is [2, 3, 3]");
}

ZT_TEST(ltx25_picture_stage, staged_pixels_that_are_not_the_jobs_to_encode_are_refused_by_what_is_wrong_with_them) {
  const PicturePixels good = make_picture(kHeight, kWidth, 6);
  const auto stage_1 = [&](std::vector<std::uint64_t> shape, const std::vector<float>& values, const char* dtype = "F32") {
    return TensorSpec{"stage_1", dtype, std::move(shape), f32_bytes(values)};
  };
  const auto stage_2 = [&](std::vector<std::uint64_t> shape, const std::vector<float>& values, const char* dtype = "F32") {
    return TensorSpec{"stage_2", dtype, std::move(shape), f32_bytes(values)};
  };
  const std::vector<std::uint64_t> good_1 = {1, kHeight / 2, kWidth / 2, 3};
  const std::vector<std::uint64_t> good_2 = {1, kHeight, kWidth, 3};
  int case_no = 0;
  const auto read = [&](std::vector<TensorSpec> tensors) {
    return read_staged_pixels(write_safetensors("picture_stage_refused_" + std::to_string(++case_no) + ".safetensors", tensors), kHeight, kWidth);
  };
  ZT_REQUIRE_OK(read({stage_1(good_1, good.stage_1), stage_2(good_2, good.stage_2)}));

  // a file that is not a file, and one that holds no such pictures
  ZT_CHECK_ERR_MSG(read_staged_pixels(zt::scratch_dir() / "picture_stage_nowhere.safetensors", kHeight, kWidth), Errc::NotFound, "");
  ZT_CHECK_ERR_MSG(read({stage_2(good_2, good.stage_2)}), Errc::NotFound, "hold no 'stage_1' tensor");
  ZT_CHECK_ERR_MSG(read({stage_1(good_1, good.stage_1)}), Errc::NotFound, "hold no 'stage_2' tensor");
  // not float32: pixels are the 8-bit values the engine divides, and a half-precision file would round them before the encoder does
  ZT_CHECK_ERR_MSG(read({TensorSpec{"stage_1", "BF16", good_1, bf16_bytes(good.stage_1)}, stage_2(good_2, good.stage_2)}), Errc::Unsupported, "'stage_1' must be float32, not");
  ZT_CHECK_ERR_MSG(read({stage_1(good_1, good.stage_1), TensorSpec{"stage_2", "F16", good_2, f16_bytes(good.stage_2)}}), Errc::Unsupported, "'stage_2' must be float32, not");
  // not this job's stages: the other way round, the stages swapped, channels first (the latent files' order), a clip of frames, four channels, the wrong rank
  ZT_CHECK_ERR_MSG(read({stage_1({1, kWidth / 2, kHeight / 2, 3}, good.stage_1), stage_2(good_2, good.stage_2)}), Errc::InvalidArgument, "this job's stage is [32, 64, 3]");
  ZT_CHECK_ERR_MSG(read({stage_1(good_2, good.stage_2), stage_2(good_1, good.stage_1)}), Errc::InvalidArgument, "this job's stage is [32, 64, 3]");
  ZT_CHECK_ERR_MSG(read({stage_1({1, 3, kHeight / 2, kWidth / 2}, good.stage_1), stage_2(good_2, good.stage_2)}), Errc::InvalidArgument, "(height, width, channels)");
  ZT_CHECK_ERR_MSG(read({stage_1({2, kHeight / 2, kWidth / 2, 3}, picture_pixels(kHeight, kWidth / 2, 1)), stage_2(good_2, good.stage_2)}), Errc::InvalidArgument,
                   "(the frame axis may be left out)");
  ZT_CHECK_ERR_MSG(read({stage_1({1, kHeight / 2, kWidth / 2, 4}, std::vector<float>(std::size_t{kHeight / 2} * (kWidth / 2) * 4, 0.0F)), stage_2(good_2, good.stage_2)}),
                   Errc::InvalidArgument, "(height, width, channels)");
  ZT_CHECK_ERR_MSG(read({stage_1(good_1, good.stage_1), stage_2({kHeight * kWidth, 3}, good.stage_2)}), Errc::InvalidArgument, "not a tensor of 2 axes");
  // values a pixel cannot be: not finite, or outside [-1, 1] (a preparation that went wrong; the encoder would carry it into the clip)
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
    std::vector<float> poisoned = good.stage_2;
    poisoned[poisoned.size() / 2] = bad;
    ZT_CHECK_ERR_MSG(read({stage_1(good_1, good.stage_1), stage_2(good_2, poisoned)}), Errc::InvalidArgument, "'stage_2' holds a value that is not finite");
    std::vector<float> poisoned_first = good.stage_1;
    poisoned_first.back() = bad;
    ZT_CHECK_ERR_MSG(read({stage_1(good_1, poisoned_first), stage_2(good_2, good.stage_2)}), Errc::InvalidArgument, "'stage_1' holds a value that is not finite");
  }
  for (const float bad : {1.0001F, -1.0001F, 255.0F}) {
    std::vector<float> loud = good.stage_1;
    loud[7] = bad;
    ZT_CHECK_ERR_MSG(read({stage_1(good_1, loud), stage_2(good_2, good.stage_2)}), Errc::InvalidArgument, "a pixel is a value in [-1, 1]");
  }
  // judged against the job's size, not their own: a job at the other size refuses a file that is fine for this one
  ZT_CHECK_ERR_MSG(read_staged_pixels(write_safetensors("picture_stage_other_job.safetensors", {stage_1(good_1, good.stage_1), stage_2(good_2, good.stage_2)}), kHeight * 2, kWidth * 2),
                   Errc::InvalidArgument, "this job's stage is [64, 128, 3]");
}

// ------------------------------------------------------------------------------------------------------------------ the encode

ZT_TEST(ltx25_picture_stage, a_picture_is_encoded_into_the_token_order_of_a_frame_condition) {
  Rig rig("picture_stage_order.safetensors");
  const std::vector<float> base = picture_pixels(kHeight, kWidth, 7);
  double seconds = 0.0;
  Result<std::vector<float>> latent = encode_picture_pixels(*rig.encoder, base, kHeight, kWidth, nullptr, &seconds);
  ZT_REQUIRE_OK(latent);
  // [height / 32 x width / 32, channels]: 2 x 4 positions of 4 channels, and the encoder's own latent for the same pixels, bit for bit
  ZT_CHECK_EQ(latent->size(), std::size_t{2} * 4 * kLatentChannels);
  ZT_CHECK(seconds > 0.0);
  Result<VideoEncodeResult> direct = rig.encoder->encode(base, VideoExtent{1, kHeight, kWidth});
  ZT_REQUIRE_OK(direct);
  ZT_CHECK(same(*latent, direct->latent));
  for (const float v : *latent) ZT_CHECK(std::isfinite(v));

  // Where a change of the picture shows. A network that mixes channels and never positions (the checkpoint with one tap per convolution) leaves a latent position
  // depending on its own 32 x 32 block of pixels alone, so brightening the block at (row, column) must move the latent at token row * 4 + column and at no other token,
  // every other token being bit for bit what it was; a latent in another order (channels first, columns first) moves other values.
  Rig pointwise("picture_stage_order_pointwise.safetensors", DType::BF16, true);
  Result<std::vector<float>> pointwise_base = encode_picture_pixels(*pointwise.encoder, base, kHeight, kWidth);
  ZT_REQUIRE_OK(pointwise_base);
  for (const std::pair<std::uint32_t, std::uint32_t>& block : {std::pair<std::uint32_t, std::uint32_t>{0, 0}, {1, 3}, {0, 2}, {1, 0}, {0, 3}, {1, 1}}) {
    std::vector<float> changed = base;
    for (std::uint32_t y = block.first * 32; y < block.first * 32 + 32; ++y) {
      for (std::uint32_t x = block.second * 32; x < block.second * 32 + 32; ++x) {
        for (std::uint32_t c = 0; c < 3; ++c) changed[(std::size_t{y} * kWidth + x) * 3 + c] = 1.0F;
      }
    }
    Result<std::vector<float>> moved = encode_picture_pixels(*pointwise.encoder, changed, kHeight, kWidth);
    ZT_REQUIRE_OK(moved);
    ZT_REQUIRE_EQ(moved->size(), pointwise_base->size());
    const std::size_t expected = std::size_t{block.first} * 4 + block.second;
    for (std::size_t token = 0; token < 8; ++token) {
      std::size_t differing = 0;
      for (std::uint32_t c = 0; c < kLatentChannels; ++c) {
        if ((*moved)[token * kLatentChannels + c] != (*pointwise_base)[token * kLatentChannels + c]) ++differing;
      }
      if (token == expected) {
        ZT_CHECK(differing > 0u);  // the block's own position moved
      } else {
        ZT_CHECK_EQ(differing, std::size_t{0});
      }
    }
  }

  // refusals: values that are not a picture of the size named
  ZT_CHECK_ERR_MSG(encode_picture_pixels(*rig.encoder, std::vector<float>(10, 0.0F), kHeight, kWidth), Errc::InvalidArgument, "holds 24576 values (3 channels) and 10 were given");
  ZT_CHECK_ERR_MSG(encode_picture_pixels(*rig.encoder, picture_pixels(kHeight, 100, 1), kHeight, 100), Errc::InvalidArgument, "");  // 100 is not a multiple of 32
  // a refusal touched nothing: the encoder gives the same latent again
  Result<std::vector<float>> again = encode_picture_pixels(*rig.encoder, base, kHeight, kWidth);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(same(*again, *latent));
}

ZT_TEST(ltx25_picture_stage, the_jobs_pictures_are_encoded_and_made_into_the_conditions_the_pipeline_takes_as_a_staged_latent_file_is) {
  Rig rig("picture_stage_conditions.safetensors");
  const PicturePixels first = make_picture(kHeight, kWidth, 11);
  const PicturePixels last = make_picture(kHeight, kWidth, 13);
  const std::uint32_t channels = kLatentChannels;

  for (const double strength : {0.0, 1.0, 0.6}) {
    const double held = strength == 0.0 ? 1.0 : strength;  // 0 is the spec's "not set": the engine's default of 1
    PictureStageFacts facts;
    Result<JobPictures> both = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, channels, strength, {}, &facts);
    ZT_REQUIRE_OK(both);
    ZT_REQUIRE(both->first.has_value());
    ZT_REQUIRE(both->last.has_value());
    ZT_REQUIRE_EQ(both->conditions.size(), std::size_t{1});
    ZT_REQUIRE_EQ(both->keyframes.size(), std::size_t{1});
    // the first frame is held at latent frame 0 and the last is a guide at the clip's last pixel frame, at the strength the job named; the spans are the pictures' own
    ZT_CHECK_EQ(both->conditions[0].latent_frame, 0u);
    ZT_CHECK_EQ(both->conditions[0].strength, held);
    ZT_CHECK_EQ(both->keyframes[0].pixel_frame, kFrames - 1);
    ZT_CHECK_EQ(both->keyframes[0].strength, held);
    ZT_CHECK(both->conditions[0].stage_1.data() == both->first->stage_1.data() && both->conditions[0].stage_2.data() == both->first->stage_2.data());
    ZT_CHECK(both->keyframes[0].stage_1.data() == both->last->stage_1.data() && both->keyframes[0].stage_2.data() == both->last->stage_2.data());
    // the stages' sizes are the job's grids: 1 x 2 positions at stage 1, 2 x 4 at stage 2, of 4 channels
    ZT_CHECK_EQ(both->first->stage_1.size(), std::size_t{1} * 2 * channels);
    ZT_CHECK_EQ(both->first->stage_2.size(), std::size_t{2} * 4 * channels);
    ZT_CHECK_EQ(both->last->stage_1.size(), std::size_t{1} * 2 * channels);
    ZT_CHECK_EQ(both->last->stage_2.size(), std::size_t{2} * 4 * channels);
    // what the encode made is what the encoder makes of each stage's pixels, and the two pictures are not each other's
    Result<std::vector<float>> want_first_1 = encode_picture_pixels(*rig.encoder, first.stage_1, kHeight / 2, kWidth / 2);
    Result<std::vector<float>> want_first_2 = encode_picture_pixels(*rig.encoder, first.stage_2, kHeight, kWidth);
    Result<std::vector<float>> want_last_2 = encode_picture_pixels(*rig.encoder, last.stage_2, kHeight, kWidth);
    ZT_REQUIRE_OK(want_first_1);
    ZT_REQUIRE_OK(want_first_2);
    ZT_REQUIRE_OK(want_last_2);
    ZT_CHECK(same(both->first->stage_1, *want_first_1));
    ZT_CHECK(same(both->first->stage_2, *want_first_2));
    ZT_CHECK(same(both->last->stage_2, *want_last_2));
    ZT_CHECK(!same(both->first->stage_2, both->last->stage_2));
    // the facts say what ran
    ZT_CHECK_EQ(facts.pictures, 2u);
    ZT_REQUIRE(facts.first.has_value() && facts.last.has_value());
    ZT_CHECK(facts.first->stage_1_seconds > 0.0 && facts.first->stage_2_seconds > 0.0);
    ZT_CHECK(facts.last->stage_1_seconds > 0.0 && facts.last->stage_2_seconds > 0.0);
    ZT_CHECK(facts.seconds >= facts.first->stage_1_seconds + facts.first->stage_2_seconds + facts.last->stage_1_seconds + facts.last->stage_2_seconds);
    ZT_CHECK(facts.activation == DType::BF16);
    ZT_CHECK_EQ(facts.weight_bytes, rig.encoder->weight_bytes());

    // the same job from a staged latent file: write the latents the encode made the way the gateway's encoder wrote its own ([1, channels, 1, h, w], channels first) and
    // read them back through read_job_pictures; the conditions are the same, so the stage is interchangeable with the file it replaces
    const auto staged = [&](const char* name, const StagedPicture& picture) {
      return write_safetensors(name, {{"stage_1", "F32", {1, channels, 1, 1, 2}, f32_bytes(channel_first(picture.stage_1, 1, 2, channels))},
                                      {"stage_2", "F32", {1, channels, 1, 2, 4}, f32_bytes(channel_first(picture.stage_2, 2, 4, channels))}});
    };
    Result<JobPictures> from_files =
        read_job_pictures(staged("picture_stage_first_latent.safetensors", *both->first), staged("picture_stage_last_latent.safetensors", *both->last), kWidth, kHeight,
                          kFrames, channels, strength);
    ZT_REQUIRE_OK(from_files);
    ZT_REQUIRE_EQ(from_files->conditions.size(), std::size_t{1});
    ZT_REQUIRE_EQ(from_files->keyframes.size(), std::size_t{1});
    ZT_CHECK(same(from_files->first->stage_1, both->first->stage_1));
    ZT_CHECK(same(from_files->first->stage_2, both->first->stage_2));
    ZT_CHECK(same(from_files->last->stage_1, both->last->stage_1));
    ZT_CHECK(same(from_files->last->stage_2, both->last->stage_2));
    ZT_CHECK_EQ(from_files->conditions[0].latent_frame, both->conditions[0].latent_frame);
    ZT_CHECK_EQ(from_files->conditions[0].strength, both->conditions[0].strength);
    ZT_CHECK_EQ(from_files->keyframes[0].pixel_frame, both->keyframes[0].pixel_frame);
    ZT_CHECK_EQ(from_files->keyframes[0].strength, both->keyframes[0].strength);
  }

  // one picture alone, either of them; no picture is an empty set and runs nothing
  PictureStageFacts only_first_facts;
  Result<JobPictures> only_first = encode_job_pictures(*rig.encoder, first, std::nullopt, kWidth, kHeight, kFrames, channels, 1.0, {}, &only_first_facts);
  ZT_REQUIRE_OK(only_first);
  ZT_CHECK(only_first->first.has_value() && !only_first->last.has_value());
  ZT_CHECK_EQ(only_first->conditions.size(), std::size_t{1});
  ZT_CHECK(only_first->keyframes.empty());
  ZT_CHECK_EQ(only_first_facts.pictures, 1u);
  ZT_CHECK(only_first_facts.first.has_value() && !only_first_facts.last.has_value());
  PictureStageFacts only_last_facts;
  Result<JobPictures> only_last = encode_job_pictures(*rig.encoder, std::nullopt, last, kWidth, kHeight, kFrames, channels, 1.0, {}, &only_last_facts);
  ZT_REQUIRE_OK(only_last);
  ZT_CHECK(!only_last->first.has_value() && only_last->last.has_value());
  ZT_CHECK(only_last->conditions.empty());
  ZT_CHECK_EQ(only_last->keyframes.size(), std::size_t{1});
  ZT_CHECK(!only_last_facts.first.has_value() && only_last_facts.last.has_value());
  // a picture's latents do not depend on which other picture the job carries (the encoder keeps nothing between pictures)
  Result<JobPictures> both = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, channels, 1.0);
  ZT_REQUIRE_OK(both);
  ZT_CHECK(same(only_first->first->stage_2, both->first->stage_2));
  ZT_CHECK(same(only_last->last->stage_1, both->last->stage_1));
  PictureStageFacts none_facts;
  Result<JobPictures> none = encode_job_pictures(*rig.encoder, std::nullopt, std::nullopt, kWidth, kHeight, kFrames, channels, 1.0, {}, &none_facts);
  ZT_REQUIRE_OK(none);
  ZT_CHECK(!none->first.has_value() && !none->last.has_value() && none->conditions.empty() && none->keyframes.empty());
}

ZT_TEST(ltx25_picture_stage, a_job_the_encoder_cannot_serve_is_refused_by_what_is_wrong_and_which_picture) {
  Rig rig("picture_stage_refusals.safetensors");
  const PicturePixels good = make_picture(kHeight, kWidth, 17);
  const auto run = [&](const std::optional<PicturePixels>& first, const std::optional<PicturePixels>& last, std::uint32_t width, std::uint32_t height,
                       std::uint32_t channels = kLatentChannels, double strength = 1.0) {
    return encode_job_pictures(*rig.encoder, first, last, width, height, kFrames, channels, strength);
  };
  ZT_REQUIRE_OK(run(good, good, kWidth, kHeight));

  // the encoder makes 4 channels; the video stream the job runs takes 128
  ZT_CHECK_ERR_MSG(run(good, std::nullopt, kWidth, kHeight, 128), Errc::InvalidArgument, "the picture encoder makes 4 latent channels and the video stream takes 128");
  // a job size with no half-size stage
  ZT_CHECK_ERR_MSG(run(good, std::nullopt, 127, kHeight), Errc::InvalidArgument, "has no half-size stage");
  // a size the encoder cannot take at one of its stages (width 96: its half is 48, which is not a multiple of 32), told for the right picture and stage
  const PicturePixels narrow_job = make_picture(kHeight, 96, 3);
  ZT_CHECK_ERR_MSG(run(narrow_job, std::nullopt, 96, kHeight), Errc::InvalidArgument, "the first frame's picture, stage 1");
  ZT_CHECK_ERR_MSG(run(std::nullopt, narrow_job, 96, kHeight), Errc::InvalidArgument, "the last frame's picture, stage 1");
  ZT_CHECK_ERR_MSG(run(good, narrow_job, kWidth, kHeight), Errc::InvalidArgument, "the last frame's picture, stage 1");  // not the shape of the job
  // pixels that are not the job's: stage 1 holding the full-size values, a picture short of values
  PicturePixels swapped = good;
  std::swap(swapped.stage_1, swapped.stage_2);
  ZT_CHECK_ERR_MSG(run(swapped, std::nullopt, kWidth, kHeight), Errc::InvalidArgument, "the first frame's picture, stage 1: a picture of 32 x 64 pixels holds 6144 values");
  PicturePixels short_picture = good;
  short_picture.stage_2.pop_back();
  ZT_CHECK_ERR_MSG(run(std::nullopt, short_picture, kWidth, kHeight), Errc::InvalidArgument, "the last frame's picture, stage 2: a picture of 64 x 128 pixels holds 24576 values");
  // a strength outside [0, 1] is the conditions' to refuse, naming the picture
  ZT_CHECK_ERR_MSG(run(good, std::nullopt, kWidth, kHeight, kLatentChannels, 1.5), Errc::InvalidArgument, "the first frame's picture: ");
  ZT_CHECK_ERR_MSG(run(std::nullopt, good, kWidth, kHeight, kLatentChannels, -0.1), Errc::InvalidArgument, "the last frame's picture: ");
  // pixels that slipped past the reader (this API takes them from any caller) and make the latent not finite are refused at the latent
  PicturePixels poisoned = good;
  poisoned.stage_2[poisoned.stage_2.size() / 3] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR_MSG(run(poisoned, std::nullopt, kWidth, kHeight), Errc::InvalidArgument, "the first frame's picture: ");
  // none of the refusals touched the encoder: the same job runs and gives the same latents
  Result<JobPictures> again = run(good, good, kWidth, kHeight);
  ZT_REQUIRE_OK(again);
  Result<JobPictures> first_run = run(good, good, kWidth, kHeight);
  ZT_REQUIRE_OK(first_run);
  ZT_CHECK(same(again->first->stage_2, first_run->first->stage_2));
}

ZT_TEST(ltx25_picture_stage, a_cancel_ends_the_stage_at_the_next_operation_and_leaves_the_encoder_usable) {
  Rig rig("picture_stage_cancel.safetensors");
  const PicturePixels first = make_picture(kHeight, kWidth, 19);
  const PicturePixels last = make_picture(kHeight, kWidth, 23);
  Result<JobPictures> reference = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0);
  ZT_REQUIRE_OK(reference);

  // how many times a whole stage asks, so that the cancels below land in the first picture, between the pictures and in the last
  Asker count;
  const std::function<bool()> counting = count.predicate();
  Result<JobPictures> counted = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0, counting);
  ZT_REQUIRE_OK(counted);
  ZT_CHECK(count.asked > 8u);
  ZT_CHECK(same(counted->first->stage_2, reference->first->stage_2));  // being asked changes nothing

  for (const std::uint32_t at : {1u, 2u, count.asked / 4, count.asked / 2, count.asked * 3 / 4, count.asked}) {
    Asker asker;
    asker.yes_at = at;
    const std::function<bool()> cancelled = asker.predicate();
    Result<JobPictures> stopped = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0, cancelled);
    ZT_CHECK(!stopped.ok());
    if (!stopped.ok()) ZT_CHECK(stopped.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(asker.asked, at);  // it stopped at the ask that said yes and asked no more
    // the encoder is as it was
    Result<JobPictures> after = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(same(after->first->stage_1, reference->first->stage_1));
    ZT_CHECK(same(after->last->stage_2, reference->last->stage_2));
  }
}

// ------------------------------------------------------------------------------------------------------- the stage from a checkpoint

ZT_TEST(ltx25_picture_stage, the_stage_from_a_checkpoint_gives_the_device_its_memory_back_on_every_way_out) {
  const VideoEncoderPlan plan = narrow_plan();
  const std::filesystem::path file_path = write_safetensors("picture_stage_checkpoint.safetensors", checkpoint_tensors(plan, 21));
  host::Context ctx = mock_context();
  const PicturePixels first = make_picture(kHeight, kWidth, 29);
  const PicturePixels last = make_picture(kHeight, kWidth, 31);
  const auto baseline = ctx.allocation_stats();
  ZT_CHECK_EQ(baseline.live_buffers, std::uint64_t{0});

  // the stage opens the file and makes the encoder itself; its result is what an encoder made from the same file gives, and the weights are gone when it returns
  PictureStageFacts facts;
  Result<JobPictures> made = encode_job_pictures(ctx, file_path, DType::BF16, first, last, kWidth, kHeight, kFrames, kLatentChannels, 0.8, {}, &facts, &plan);
  ZT_REQUIRE_OK(made);
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);
  Rig rig("picture_stage_checkpoint_rig.safetensors");  // the same weights (same seed) through the encoder overload
  Result<JobPictures> direct = encode_job_pictures(*rig.encoder, first, last, kWidth, kHeight, kFrames, kLatentChannels, 0.8);
  ZT_REQUIRE_OK(direct);
  ZT_CHECK(same(made->first->stage_1, direct->first->stage_1));
  ZT_CHECK(same(made->first->stage_2, direct->first->stage_2));
  ZT_CHECK(same(made->last->stage_1, direct->last->stage_1));
  ZT_CHECK(same(made->last->stage_2, direct->last->stage_2));
  ZT_CHECK_EQ(made->conditions[0].strength, 0.8);
  ZT_CHECK_EQ(facts.pictures, 2u);
  ZT_CHECK(facts.activation == DType::BF16);
  ZT_CHECK_EQ(facts.weight_bytes, rig.encoder->weight_bytes());
  ZT_CHECK(facts.made_seconds > 0.0);
  ZT_CHECK(facts.seconds > facts.made_seconds);

  // float32 activations are the same stage with another type
  PictureStageFacts facts_f32;
  Result<JobPictures> in_f32 = encode_job_pictures(ctx, file_path, DType::F32, first, std::nullopt, kWidth, kHeight, kFrames, kLatentChannels, 1.0, {}, &facts_f32, &plan);
  ZT_REQUIRE_OK(in_f32);
  ZT_CHECK(facts_f32.activation == DType::F32);
  ZT_CHECK(facts_f32.weight_bytes > facts.weight_bytes);  // float32 weights are twice the bytes
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);

  // no picture: nothing is opened and nothing is made (the file need not even exist)
  Result<JobPictures> empty = encode_job_pictures(ctx, zt::scratch_dir() / "picture_stage_not_opened.safetensors", DType::BF16, std::nullopt, std::nullopt, kWidth, kHeight,
                                                  kFrames, kLatentChannels, 1.0, {}, nullptr, &plan);
  ZT_REQUIRE_OK(empty);
  ZT_CHECK(empty->conditions.empty() && empty->keyframes.empty());

  // a cancel while the encoder is being made, and ones while the pictures are being encoded: Errc::Cancelled, and the device holds what it held before
  Asker count;
  const std::function<bool()> counting = count.predicate();
  Result<JobPictures> counted = encode_job_pictures(ctx, file_path, DType::BF16, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0, counting, nullptr, &plan);
  ZT_REQUIRE_OK(counted);
  ZT_CHECK(count.asked > 40u);
  ZT_CHECK(same(counted->last->stage_2, made->last->stage_2));  // being asked changes nothing
  for (const std::uint32_t at : {1u, 5u, 12u, 17u, count.asked / 2, count.asked * 3 / 4, count.asked}) {
    Asker asker;
    asker.yes_at = at;
    const std::function<bool()> cancelled = asker.predicate();
    const std::uint64_t allocations_before = ctx.allocation_stats().allocations;
    Result<JobPictures> stopped = encode_job_pictures(ctx, file_path, DType::BF16, first, last, kWidth, kHeight, kFrames, kLatentChannels, 1.0, cancelled, nullptr, &plan);
    ZT_CHECK(!stopped.ok());
    if (!stopped.ok()) ZT_CHECK(stopped.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);
    // the encoder's own creation is asked too (the stage hands its cancel on to it): the first ask lands before anything is on the device, and the fifth one is
    // reached with fewer than 16 buffers allocated, where a creation that was not asked would have put all of the encoder's weights there first
    if (at == 1u) ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations_before);
    if (at == 5u) ZT_CHECK(ctx.allocation_stats().allocations - allocations_before < 16u);
  }

  // a checkpoint that is not there, one without the encoder's layers, one with a layer of another shape: each refused by name, and the device holds what it held before
  ZT_CHECK_ERR_MSG(encode_job_pictures(ctx, zt::scratch_dir() / "picture_stage_nowhere_vae.safetensors", DType::BF16, first, std::nullopt, kWidth, kHeight, kFrames,
                                       kLatentChannels, 1.0, {}, nullptr, &plan),
                   Errc::NotFound, "the video VAE checkpoint");
  std::vector<TensorSpec> decoder_only = checkpoint_tensors(plan, 21);
  for (TensorSpec& t : decoder_only) {
    if (t.name.rfind("encoder.", 0) == 0) t.name = "decoder." + t.name.substr(8);
  }
  ZT_CHECK_ERR_MSG(encode_job_pictures(ctx, write_safetensors("picture_stage_decoder_only.safetensors", decoder_only), DType::BF16, first, std::nullopt, kWidth, kHeight,
                                       kFrames, kLatentChannels, 1.0, {}, nullptr, &plan),
                   Errc::NotFound, "convolution 'conv_in': the checkpoint has no tensor 'encoder.conv_in.conv.weight'");
  std::vector<TensorSpec> bent = checkpoint_tensors(plan, 21);
  for (TensorSpec& t : bent) {
    if (t.name == "encoder.conv_in.conv.weight") std::swap(t.shape[0], t.shape[1]);  // the same bytes as a [48, 8, 3, 3, 3] tensor
  }
  ZT_CHECK_ERR_MSG(encode_job_pictures(ctx, write_safetensors("picture_stage_bent.safetensors", bent), DType::BF16, first, std::nullopt, kWidth, kHeight, kFrames,
                                       kLatentChannels, 1.0, {}, nullptr, &plan),
                   Errc::InvalidArgument, "convolution 'conv_in': tensor 'encoder.conv_in.conv.bias' must be [48]");
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, baseline.live_buffers);
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, baseline.live_bytes);
}
