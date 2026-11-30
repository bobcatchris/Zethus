// The MiniMax H3 video VAE's ENCODE of a picture (native/core/h3_video_vae_encoder) on the REAL checkpoint, judged against the engine's own run, and the pieces
// around it against the engine's own arithmetic.
//
// native/tests/data/h3_video_vae_encode_golden.json is what native/tools/h3_video_vae_encode_golden.py recorded from the engine's own modules on the CPU:
//   - `tile`: one 32 x 48 pixel tile through conv_in, the six levels, norm_out, conv_out and quant_conv (`_encode_clip` on one frame): its moments, and a
//     summary of every stage;
//   - `picture`: a 48 x 64 picture through `_encode_clip` with 32-pixel tiles overlapping by 16, which is six tiles, stitched in latent space;
//   - `stitch`: `_stitch_tiles` over seeded latent tiles, six of them in a 2 x 3 layout with three different overlaps;
//   - `posterior`: `encode_condition`'s tail over given moments (the clamp of the log-variance, the sample under the seed-42 generator, the float16 rounding and the
//     checkpoint's statistics), twice, with moments that hit both clamps;
//   - `rng`: torch's `randn` stream for two seeds at lengths on both sides of its 16-value blocks (16, 17, 40, 360, 384, 1000), and consecutive draws from one
//     generator (a length that is not a multiple of 16 takes sixteen more values from the stream);
//   - `tape`: the engine's `draw_initial_noise` over small geometries (conditioning noises, then video, then audio);
//   - `pixels8`: a picture from 8-bit RGB as the worker's `_image_tensor` and the encoder's `_pixels` prepare it.
// The stitch, the posterior, the generator, the tape and the pixels need no checkpoint and no backend (they are host code); the encode itself runs on the mock backend (the host runs
// the device flow: the same kernels' arithmetic) and, as cuda_h3_video_vae_encoder_test (ZETHUS_VAE_ENCODER_CUDA), on the card.
//
// A case that needs the checkpoint is skipped without it and a binary whose every case skipped exits 77, so CTest reports it as skipped, never passed.
// The CUDA binary creates a CUDA context, so it needs the GPU lease (native/tools/run_gpu_check.py).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/core/h3_video_vae_encoder.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::vae;

// How far the core's moments may sit from the engine's, relative to the moments' own size (L2 of the difference over L2 of the engine's): the engine ran the same
// float32 network on the CPU through torch's convolutions and norms, the core runs it through its own kernels' summation order, so the gap is float32 rounding
// grown through 36 convolutions and 25 norms. On the mock plugin (the host runs the device flow) it measured 1e-6; on a card the kernels sum in another order and
// the limit has more room. The number is printed with every run.
// The device builds: cuda_h3_* defines ZETHUS_VAE_ENCODER_CUDA and hip_h3_video_vae_encoder_test defines ZETHUS_VAE_ENCODER_HIP, the same cases on the other plugin.
#if defined(ZETHUS_VAE_ENCODER_HIP)
#define ZETHUS_VAE_ENCODER_PLUGIN "hip"
#elif defined(ZETHUS_VAE_ENCODER_CUDA)
#define ZETHUS_VAE_ENCODER_PLUGIN "cuda"
#endif
#if defined(ZETHUS_VAE_ENCODER_PLUGIN)
#define ZETHUS_VAE_ENCODER_DEVICE 1
#endif
#if defined(ZETHUS_VAE_ENCODER_DEVICE)
constexpr double kMomentsRelL2 = 2e-3;
#else
constexpr double kMomentsRelL2 = 1e-4;
#endif
// The same for a picture of several tiles: the cross-fade averages tiles that each carry that gap.
constexpr double kPictureRelL2 = kMomentsRelL2;

json::Value read_json(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

const json::Value& need(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (v == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the golden has no '") + key + "'");
  return *v;
}

double number(const json::Value& v) {
  ZT_REQUIRE(v.is_number());
  return v.as_number().f64;
}

std::uint32_t u32(const json::Value& v) {
  ZT_REQUIRE(v.is_number() && v.as_number().fits_u64);
  return static_cast<std::uint32_t>(v.as_number().u64);
}

std::vector<std::uint32_t> u32s(const json::Value& v) {
  ZT_REQUIRE(v.is_array());
  std::vector<std::uint32_t> out;
  for (const json::Value& e : v.as_array()) out.push_back(u32(e));
  return out;
}

std::vector<float> floats_of(const json::Value& v) {
  ZT_REQUIRE(v.is_string());
  Result<std::vector<std::uint8_t>> bytes = base64_decode(v.as_string());
  ZT_REQUIRE_OK(bytes);
  ZT_REQUIRE_EQ(bytes.value().size() % sizeof(float), std::size_t{0});
  std::vector<float> out(bytes.value().size() / sizeof(float));
  std::memcpy(out.data(), bytes.value().data(), bytes.value().size());
  return out;
}

Cells cells_of(const json::Value& v, std::uint32_t rows, std::uint32_t cols, std::uint32_t channels) {
  Cells c;
  c.rows = rows;
  c.cols = cols;
  c.channels = channels;
  c.data = floats_of(v);
  ZT_REQUIRE_EQ(c.data.size(), std::size_t{rows} * cols * channels);
  return c;
}

std::filesystem::path golden_path() { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_video_vae_encode_golden.json"; }

const json::Value& golden() {
  static const json::Value root = [] {
    json::Value r = read_json(golden_path());
    ZT_REQUIRE_EQ(need(r, "schema").as_string(), std::string("zethus.native.h3_video_vae_encode_golden/1"));
    ZT_REQUIRE_EQ(need(r, "dtype").as_string(), std::string("float32"));
    return r;
  }();
  return root;
}

// The VAE checkpoint opened, or a skip of the calling case.
SafetensorsFile open_checkpoint() {
  const std::filesystem::path root = models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const models::h3::FileSpec& f : models::h3::fl2va_files()) {
    if (f.id != "video_vae") continue;
    const std::optional<std::filesystem::path> found = models::locate_checkpoint(root, f.path);
    if (!found) ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
    Result<SafetensorsFile> file = SafetensorsFile::open(*found);
    ZT_REQUIRE_OK(file);
    return std::move(file).value();
  }
  zt::fatal(__FILE__, __LINE__, "the family has no video_vae component");
}

#if defined(ZETHUS_VAE_ENCODER_DEVICE)
host::Context real_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_VAE_ENCODER_PLUGIN));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}
#else
host::Context real_context() {
  // The widest buffers of a 32 x 48 tile are a few megabytes each; the pretend device is host memory.
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "2048");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "2048", 1);
#endif
  return ref::mock_context();
}
#endif

struct Diff {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
};

Diff compare(const std::vector<float>& got, const std::vector<float>& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double num = 0.0, den = 0.0, max_abs = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double e = static_cast<double>(got[i]) - w;
    num += e * e;
    den += w * w;
    max_abs = std::max(max_abs, std::fabs(e));
    peak = std::max(peak, std::fabs(w));
  }
  return {std::sqrt(num / std::max(den, 1e-300)), max_abs, peak};
}

// A deterministic stream of values in (-1, 1): the timing and the cancel cases need inputs, not meaningful ones.
class Stream {
 public:
  float next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::uint32_t bits = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
    return static_cast<float>(bits) / 8388608.0F - 1.0F;
  }

 private:
  std::uint64_t state_ = 0x9E3779B97F4A7C15ULL;
};

}  // namespace

// ----------------------------------------------------------------------------------------------------------------------- no checkpoint, no backend

// The golden was made from the checkpoint the manifest names; if either changed, the golden is stale and says so.
ZT_TEST(h3_video_vae_encoder, the_golden_belongs_to_the_manifests_checkpoint) {
  const json::Value manifest = read_json(std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "manifests" / "h3_fl2va.json");
  const json::Value* found = nullptr;
  for (const json::Value& c : need(manifest, "components").as_array()) {
    if (need(c, "id").as_string() == "video_vae") found = &c;
  }
  ZT_REQUIRE(found != nullptr);
  const json::Value& recorded = need(golden(), "checkpoint");
  ZT_CHECK_EQ(need(recorded, "tensor_table_sha256").as_string(), need(*found, "tensor_table_sha256").as_string());
  ZT_CHECK_EQ(need(recorded, "path").as_string(), need(*found, "path").as_string());
  ZT_CHECK_EQ(number(need(recorded, "file_size")), number(need(*found, "file_size")));
}

// torch.randn((n,), generator=Generator().manual_seed(seed)) for the lengths on both sides of its 16-value blocks: below 16 torch fills a different way (and the
// engine never draws fewer than 24 values), at 16 and above it is the Box-Muller blocks, and a length that is not a multiple of 16 redraws the last block.
ZT_TEST(h3_video_vae_encoder, the_random_stream_is_torchs) {
  std::size_t checked = 0;
  double worst = 0.0;
  for (const json::Value& s : need(need(golden(), "rng"), "streams").as_array()) {
    const std::uint64_t seed = static_cast<std::uint64_t>(number(need(s, "seed")));
    const std::uint64_t count = static_cast<std::uint64_t>(number(need(s, "count")));
    const std::vector<float> want = floats_of(need(s, "values"));
    ZT_REQUIRE_EQ(want.size(), static_cast<std::size_t>(count));
    Result<std::vector<float>> got = torch_randn_f32(seed, count);
    ZT_REQUIRE_OK(got);
    const Diff d = compare(got.value(), want);
    if (d.max_abs >= 2e-5) std::printf("  seed %llu, %llu values: max |err| %.3e\n", static_cast<unsigned long long>(seed), static_cast<unsigned long long>(count), d.max_abs);
    ZT_CHECK(d.max_abs < 2e-5);
    worst = std::max(worst, d.max_abs);
    ++checked;
  }
  std::printf("  %zu torch streams, worst max |err| %.3e\n", checked, worst);
  ZT_CHECK_EQ(checked, std::size_t{12});
}

ZT_TEST(h3_video_vae_encoder, the_random_stream_refuses_what_torch_fills_another_way) {
  ZT_CHECK_ERR(torch_randn_f32(42, 15), Errc::Unsupported);
  ZT_CHECK_ERR(torch_randn_f32(42, 0), Errc::Unsupported);
  Result<std::vector<float>> same_a = torch_randn_f32(42, 100);
  Result<std::vector<float>> same_b = torch_randn_f32(42, 100);
  ZT_REQUIRE_OK(same_a);
  ZT_REQUIRE_OK(same_b);
  ZT_CHECK(same_a.value() == same_b.value());
  Result<std::vector<float>> other = torch_randn_f32(43, 100);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(other.value() != same_a.value());
}

// Consecutive draws from one generator: a length that is not a multiple of 16 takes sixteen more values from the stream (the tail is drawn again), so every draw
// after it moves.
ZT_TEST(h3_video_vae_encoder, one_generator_continues_where_the_last_draw_left_it) {
  double worst = 0.0;
  std::size_t draws = 0;
  for (const json::Value& s : need(need(golden(), "rng"), "sequences").as_array()) {
    TorchGenerator generator(static_cast<std::uint64_t>(number(need(s, "seed"))));
    const std::vector<json::Value>& counts = need(s, "counts").as_array();
    const std::vector<json::Value>& expected = need(s, "draws").as_array();
    ZT_REQUIRE_EQ(counts.size(), expected.size());
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const std::uint64_t count = u32(counts[i]);
      const std::vector<float> want = floats_of(expected[i]);
      ZT_REQUIRE_EQ(want.size(), static_cast<std::size_t>(count));
      Result<std::vector<float>> got = generator.randn(count);
      ZT_REQUIRE_OK(got);
      const Diff d = compare(got.value(), want);
      worst = std::max(worst, d.max_abs);
      ZT_CHECK(d.max_abs < 2e-5);
      ++draws;
    }
  }
  std::printf("  %zu consecutive draws, worst max |err| %.3e\n", draws, worst);
  ZT_CHECK_EQ(draws, std::size_t{11});
}

// The engine's `draw_initial_noise`: conditioning noises, then the video, then the audio drawn packed and unpacked, from one generator.
ZT_TEST(h3_video_vae_encoder, the_noise_tape_is_the_engines) {
  double worst = 0.0;
  std::size_t cases = 0;
  for (const json::Value& c : need(golden(), "tape").as_array()) {
    const std::uint64_t seed = static_cast<std::uint64_t>(number(need(c, "seed")));
    const std::uint32_t latent_t = u32(need(c, "latent_t")), latent_h = u32(need(c, "latent_h")), latent_w = u32(need(c, "latent_w")), audio_t = u32(need(c, "audio_t"));
    const std::uint32_t conditions = u32(need(c, "conditions"));
    Result<NoiseTape> got = draw_noise_tape(seed, latent_t, latent_h, latent_w, audio_t, conditions);
    ZT_REQUIRE_OK(got);
    ZT_REQUIRE_EQ(got.value().conditions.size(), std::size_t{conditions});
    const std::vector<json::Value>& want_conditions = need(c, "condition_noises").as_array();
    ZT_REQUIRE_EQ(want_conditions.size(), std::size_t{conditions});
    for (std::uint32_t i = 0; i < conditions; ++i) {
      const Diff d = compare(got.value().conditions[i], floats_of(want_conditions[i]));
      worst = std::max(worst, d.max_abs);
      ZT_CHECK(d.max_abs < 2e-5);
    }
    const Diff video = compare(got.value().video, floats_of(need(c, "video")));
    const Diff audio = compare(got.value().audio, floats_of(need(c, "audio")));
    worst = std::max({worst, video.max_abs, audio.max_abs});
    ZT_CHECK(video.max_abs < 2e-5);
    ZT_CHECK(audio.max_abs < 2e-5);
    ++cases;
  }
  std::printf("  %zu noise tapes, worst max |err| %.3e\n", cases, worst);
  ZT_CHECK_EQ(cases, std::size_t{3});
}

ZT_TEST(h3_video_vae_encoder, the_noise_tape_refuses_what_has_nothing_to_draw) {
  ZT_CHECK_ERR(draw_noise_tape(1, 0, 4, 4, 5, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR(draw_noise_tape(1, 2, 4, 4, 0, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR(draw_noise_tape(1, 2, 4, 4, 5, 12), Errc::InvalidArgument);  // max 11 (2 clip + 9 refs)
  Result<NoiseTape> a = draw_noise_tape(1, 2, 4, 4, 5, 2);
  Result<NoiseTape> b = draw_noise_tape(1, 2, 4, 4, 5, 2);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(a.value().video == b.value().video);
  ZT_CHECK(a.value().audio == b.value().audio);
  Result<NoiseTape> other = draw_noise_tape(2, 2, 4, 4, 5, 2);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(other.value().video != a.value().video);
}

// A picture from 8-bit RGB, as the worker's `_image_tensor` and the encoder's `_pixels` make it.
ZT_TEST(h3_video_vae_encoder, eight_bit_pixels_are_prepared_as_the_engine_does) {
  const json::Value& p = need(golden(), "pixels8");
  const std::vector<json::Value>& shape = need(p, "shape").as_array();
  const std::uint32_t height = u32(shape[0]), width = u32(shape[1]);
  Result<std::vector<std::uint8_t>> rgb = base64_decode(need(p, "rgb8").as_string());
  ZT_REQUIRE_OK(rgb);
  ZT_REQUIRE_EQ(rgb.value().size(), std::size_t{height} * width * 3);
  Result<std::vector<float>> got = encoder_pixels_from_rgb8(rgb.value(), height, width);
  ZT_REQUIRE_OK(got);
  const Diff d = compare(got.value(), floats_of(need(p, "pixels")));
  std::printf("  8-bit pixels: rel_l2 %.3e, max |err| %.3e of peak %.3e\n", d.rel_l2, d.max_abs, d.peak);
  ZT_CHECK(d.max_abs < 1e-6);
  ZT_CHECK_ERR(encoder_pixels_from_rgb8(rgb.value(), height, width + 1), Errc::InvalidArgument);
  ZT_CHECK_ERR(encoder_pixels_from_rgb8({}, 0, 0), Errc::InvalidArgument);
}

// `_stitch_tiles` of the engine: six latent tiles in a 2 x 3 layout, row overlap 2, column overlaps 3 and 2.
ZT_TEST(h3_video_vae_encoder, stitching_the_latent_tiles_is_the_engines) {
  const json::Value& s = need(golden(), "stitch");
  const std::uint32_t rows = u32(need(s, "rows")), cols = u32(need(s, "cols")), tile = u32(need(s, "tile_cells"));
  const std::vector<std::uint32_t> row_overlaps = u32s(need(s, "row_overlap_cells"));
  const std::vector<std::uint32_t> col_overlaps = u32s(need(s, "col_overlap_cells"));
  std::vector<Cells> tiles;
  const std::vector<json::Value>& grid = need(s, "tiles").as_array();
  ZT_REQUIRE_EQ(grid.size(), std::size_t{rows});
  for (const json::Value& row : grid) {
    ZT_REQUIRE_EQ(row.as_array().size(), std::size_t{cols});
    for (const json::Value& t : row.as_array()) tiles.push_back(cells_of(t, tile, tile, kMomentChannels));
  }
  const std::vector<json::Value>& shape = need(s, "stitched_shape").as_array();
  ZT_REQUIRE_EQ(shape.size(), std::size_t{3});
  Result<Cells> got = stitch_latent_tiles(tiles, rows, cols, row_overlaps, col_overlaps);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().rows, u32(shape[0]));
  ZT_CHECK_EQ(got.value().cols, u32(shape[1]));
  ZT_CHECK_EQ(got.value().channels, u32(shape[2]));
  const Diff d = compare(got.value().data, floats_of(need(s, "stitched")));
  std::printf("  stitch: rel_l2 %.3e, max |err| %.3e of peak %.3e\n", d.rel_l2, d.max_abs, d.peak);
  ZT_CHECK(d.max_abs < 1e-5);
}

ZT_TEST(h3_video_vae_encoder, a_single_tile_stitches_to_itself) {
  Stream stream;
  Cells t;
  t.rows = 3;
  t.cols = 5;
  t.channels = 4;
  for (std::size_t i = 0; i < std::size_t{3} * 5 * 4; ++i) t.data.push_back(stream.next());
  Result<Cells> got = stitch_latent_tiles(std::span<const Cells>(&t, 1), 1, 1, {}, {});
  ZT_REQUIRE_OK(got);
  ZT_CHECK(got.value().data == t.data);
  ZT_CHECK_EQ(got.value().rows, 3U);
  ZT_CHECK_EQ(got.value().cols, 5U);
}

ZT_TEST(h3_video_vae_encoder, stitching_refuses_a_layout_that_does_not_fit) {
  Cells t;
  t.rows = 4;
  t.cols = 4;
  t.channels = 2;
  t.data.assign(32, 0.5F);
  const std::vector<Cells> two{t, t};
  const std::vector<std::uint32_t> one{2};
  const std::vector<std::uint32_t> zero{0};
  const std::vector<std::uint32_t> wide{4};
  ZT_CHECK_ERR(stitch_latent_tiles(two, 1, 3, {}, one), Errc::InvalidArgument);       // two tiles do not make 1 x 3
  ZT_CHECK_ERR(stitch_latent_tiles(two, 1, 2, {}, {}), Errc::InvalidArgument);        // one column overlap is missing
  ZT_CHECK_ERR(stitch_latent_tiles(two, 1, 2, {}, zero), Errc::InvalidArgument);      // an overlap of nothing
  ZT_CHECK_ERR(stitch_latent_tiles(two, 1, 2, {}, wide), Errc::InvalidArgument);      // an overlap as wide as the tile
  Cells odd = t;
  odd.channels = 1;
  const std::vector<Cells> mixed{t, odd};
  ZT_CHECK_ERR(stitch_latent_tiles(mixed, 1, 2, {}, one), Errc::InvalidArgument);     // tiles of different channel counts
  ZT_CHECK_OK(stitch_latent_tiles(two, 1, 2, {}, one));
}

// `encode_condition`'s tail over moments that reach both clamps of the log-variance.
ZT_TEST(h3_video_vae_encoder, the_posterior_sample_is_the_engines) {
  const json::Value& p = need(golden(), "posterior");
  LatentStats stats;
  for (const json::Value& v : need(p, "latents_mean").as_array()) stats.mean.push_back(static_cast<float>(number(v)));
  for (const json::Value& v : need(p, "latents_std").as_array()) stats.std.push_back(static_cast<float>(number(v)));
  ZT_REQUIRE_EQ(stats.mean.size(), std::size_t{kLatentChannels});
  ZT_REQUIRE_EQ(stats.std.size(), std::size_t{kLatentChannels});
  for (const json::Value& c : need(p, "cases").as_array()) {
    const std::uint32_t rows = u32(need(c, "rows")), cols = u32(need(c, "cols"));
    const Cells moments = cells_of(need(c, "moments"), rows, cols, kMomentChannels);
    const std::vector<float> want = floats_of(need(c, "latents"));
    Result<Cells> got = posterior_latents(moments, stats, 42);
    ZT_REQUIRE_OK(got);
    ZT_CHECK_EQ(got.value().rows, rows);
    ZT_CHECK_EQ(got.value().cols, cols);
    ZT_CHECK_EQ(got.value().channels, kLatentChannels);
    const Diff d = compare(got.value().data, want);
    // A value whose float32 sum lands next to a float16 rounding boundary may round to the neighbour: one float16 step (1e-3 of the value) on that value.
    std::size_t exact = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (std::fabs(got.value().data[i] - want[i]) < 1e-4F) ++exact;
    }
    std::printf("  posterior %u x %u: rel_l2 %.3e, max |err| %.3e of peak %.3e, %zu of %zu within 1e-4\n", rows, cols, d.rel_l2, d.max_abs, d.peak, exact, want.size());
    ZT_CHECK(d.max_abs < 4e-3);
    ZT_CHECK(exact * 100 >= want.size() * 99);
  }
}

ZT_TEST(h3_video_vae_encoder, the_posterior_refuses_what_is_not_moments) {
  LatentStats stats;
  stats.mean.assign(kLatentChannels, 0.0F);
  stats.std.assign(kLatentChannels, 1.0F);
  Cells moments;
  moments.rows = 1;
  moments.cols = 1;
  moments.channels = 47;
  moments.data.assign(47, 0.0F);
  ZT_CHECK_ERR(posterior_latents(moments, stats), Errc::InvalidArgument);
  moments.channels = kMomentChannels;
  moments.data.assign(kMomentChannels, 0.0F);
  ZT_CHECK_OK(posterior_latents(moments, stats));  // one cell is 24 draws, more than torch's 16-value block
  LatentStats short_stats = stats;
  short_stats.std.pop_back();
  ZT_CHECK_ERR(posterior_latents(moments, short_stats), Errc::InvalidArgument);
  moments.data.pop_back();
  ZT_CHECK_ERR(posterior_latents(moments, stats), Errc::InvalidArgument);
}

// ------------------------------------------------------------------------------------------------------------------ the checkpoint, on a context

namespace {

// The core's moments of the golden's tile, against the engine's.
void run_tile_case() {
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  const json::Value& t = need(golden(), "tile");
  const std::vector<json::Value>& shape = need(t, "pixel_shape").as_array();
  const std::uint32_t height = u32(shape[0]), width = u32(shape[1]);
  const std::vector<float> pixels = floats_of(need(t, "pixels"));
  ZT_REQUIRE_EQ(pixels.size(), std::size_t{height} * width * 3);
  const std::vector<json::Value>& moment_shape = need(t, "moment_shape").as_array();
  const Cells want = cells_of(need(t, "moments"), u32(moment_shape[0]), u32(moment_shape[1]), u32(moment_shape[2]));

  Result<VideoVaeEncoder> encoder = VideoVaeEncoder::create(ctx, file);
  ZT_REQUIRE_OK(encoder);
  const auto t0 = std::chrono::steady_clock::now();
  Result<Cells> got = encoder.value().encode_tile(pixels, height, width);
  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().rows, want.rows);
  ZT_CHECK_EQ(got.value().cols, want.cols);
  ZT_CHECK_EQ(got.value().channels, want.channels);
  const Diff d = compare(got.value().data, want.data);
  std::printf("  %u x %u tile on the real checkpoint: rel_l2 %.3e (limit %.1e), max |err| %.3e of peak %.3e; weights %.0f ms, tile %.0f ms\n", height, width, d.rel_l2,
              kMomentsRelL2, d.max_abs, d.peak, encoder.value().timings().weights_ms, wall_ms);
  ZT_CHECK(d.rel_l2 < kMomentsRelL2);
  // the encode is deterministic: a second run reproduces the first bit for bit
  Result<Cells> again = encoder.value().encode_tile(pixels, height, width);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().data == got.value().data);
}

// The core's moments of the golden's picture (six overlapping tiles, stitched), against the engine's.
void run_picture_case() {
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  const json::Value& p = need(golden(), "picture");
  const std::vector<json::Value>& shape = need(p, "pixel_shape").as_array();
  const std::uint32_t height = u32(shape[0]), width = u32(shape[1]);
  const std::uint32_t tile = u32(need(p, "tile")), overlap = u32(need(p, "overlap"));
  const std::vector<float> pixels = floats_of(need(p, "pixels"));
  const std::vector<json::Value>& moment_shape = need(p, "moment_shape").as_array();
  const Cells want = cells_of(need(p, "moments"), u32(moment_shape[0]), u32(moment_shape[1]), u32(moment_shape[2]));

  Result<VideoVaeEncoder> encoder = VideoVaeEncoder::create(ctx, file);
  ZT_REQUIRE_OK(encoder);
  const auto t0 = std::chrono::steady_clock::now();
  Result<Cells> got = encoder.value().encode_picture(pixels, height, width, nullptr, tile, overlap);
  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().rows, want.rows);
  ZT_CHECK_EQ(got.value().cols, want.cols);
  ZT_CHECK_EQ(got.value().channels, want.channels);
  const Diff d = compare(got.value().data, want.data);
  const EncodeTimings& tm = encoder.value().timings();
  std::printf("  %u x %u picture in %llu tiles on the real checkpoint: rel_l2 %.3e (limit %.1e), max |err| %.3e of peak %.3e; %.0f ms (tiles %.0f, stitch %.1f)\n", height,
              width, static_cast<unsigned long long>(tm.tiles), d.rel_l2, kPictureRelL2, d.max_abs, d.peak, wall_ms, tm.tiles_ms, tm.stitch_ms);
  ZT_CHECK_EQ(tm.tiles, std::uint64_t{6});
  ZT_CHECK(d.rel_l2 < kPictureRelL2);
}

}  // namespace

ZT_TEST(h3_video_vae_encoder_golden, a_tile_is_the_engines_encode) { run_tile_case(); }

ZT_TEST(h3_video_vae_encoder_golden, a_picture_of_six_tiles_is_the_engines_encode) { run_picture_case(); }

// What the encoder refuses, and that a cancel ends it (these need the checkpoint: the weights are read at create).
ZT_TEST(h3_video_vae_encoder_golden, a_tile_that_does_not_fit_is_refused_and_a_cancel_ends_the_encode) {
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  Result<VideoVaeEncoder> encoder = VideoVaeEncoder::create(ctx, file);
  ZT_REQUIRE_OK(encoder);
  Stream stream;
  std::vector<float> pixels(std::size_t{32} * 32 * 3);
  for (float& v : pixels) v = stream.next();
  ZT_CHECK_ERR(encoder.value().encode_tile(pixels, 32, 33), Errc::InvalidArgument);            // not a multiple of 16
  ZT_CHECK_ERR(encoder.value().encode_tile(pixels, 16, 16), Errc::InvalidArgument);            // smaller than 32
  ZT_CHECK_ERR(encoder.value().encode_tile(pixels, 32, 48), Errc::InvalidArgument);            // the wrong number of values
  ZT_CHECK_ERR(encoder.value().encode_picture(pixels, 24, 32), Errc::InvalidArgument);         // not a multiple of 16
  std::atomic<int> asked{0};
  const std::function<bool()> cancel = [&] { return ++asked > 3; };
  ZT_CHECK_ERR(encoder.value().encode_tile(pixels, 32, 32, &cancel), Errc::Cancelled);
  ZT_CHECK(asked.load() > 3);
  // and the encoder is still good afterwards
  ZT_CHECK_OK(encoder.value().encode_tile(pixels, 32, 32));
}

#if defined(ZETHUS_VAE_ENCODER_DEVICE)
// One full 256 x 256 tile, then a whole 832 x 480 picture (the job's own size: 4 tiles of 256 across by 3 down with the engine's overlaps... see split_tiles), on
// the card. Not a comparison (no reference exists for these pixels beyond "finite and deterministic"): it reports what a picture costs. The first call carries
// the first-use cost; the later ones are the steady state. The memory the encode holds is read from outside by run_gpu_check.py.
ZT_TEST(h3_video_vae_encoder_golden, a_whole_832x480_picture_on_the_card) {
  constexpr std::uint32_t kHeight = 480, kWidth = 832;
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  const auto created = std::chrono::steady_clock::now();
  Result<VideoVaeEncoder> encoder = VideoVaeEncoder::create(ctx, file);
  ZT_REQUIRE_OK(encoder);
  std::printf("  encoder created in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - created).count());
  Stream stream;
  std::vector<float> pixels(static_cast<std::size_t>(kHeight) * kWidth * 3);
  // a smooth picture, so that the tiles carry the same content where they overlap
  for (std::uint32_t y = 0; y < kHeight; ++y) {
    for (std::uint32_t x = 0; x < kWidth; ++x) {
      for (std::uint32_t c = 0; c < 3; ++c) {
        pixels[(static_cast<std::size_t>(y) * kWidth + x) * 3 + c] = 1.2F * std::sin(0.013F * static_cast<float>(x) + 0.7F * static_cast<float>(c)) *
                                                                           std::cos(0.021F * static_cast<float>(y)) +
                                                                       0.05F * stream.next();
      }
    }
  }
  std::vector<float> first;
  for (int run = 0; run < 3; ++run) {
    encoder.value().reset_timings();
    const auto t0 = std::chrono::steady_clock::now();
    Result<Cells> got = encoder.value().encode_picture(pixels, kHeight, kWidth);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ZT_REQUIRE_OK(got);
    const EncodeTimings& tm = encoder.value().timings();
    std::size_t bad = 0;
    double peak = 0.0;
    for (const float v : got.value().data) {
      if (!std::isfinite(v)) ++bad;
      else peak = std::max(peak, static_cast<double>(std::fabs(v)));
    }
    std::printf("  run %d: %u x %u picture -> %u x %u cells in %.0f ms (%llu tiles, tiles %.0f ms, stitch %.1f ms); %zu non-finite, peak |moment| %.2f\n", run, kHeight,
                kWidth, got.value().rows, got.value().cols, wall_ms, static_cast<unsigned long long>(tm.tiles), tm.tiles_ms, tm.stitch_ms, bad, peak);
    ZT_CHECK_EQ(bad, std::size_t{0});
    ZT_CHECK_EQ(got.value().rows, kHeight / 16);
    ZT_CHECK_EQ(got.value().cols, kWidth / 16);
    ZT_CHECK_EQ(got.value().channels, kMomentChannels);
    if (run == 0) {
      first = got.value().data;
    } else {
      ZT_CHECK(got.value().data == first);
    }
  }
}
#endif
