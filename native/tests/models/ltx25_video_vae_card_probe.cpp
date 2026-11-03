// Z-319's halo on the card (Argon msg-158 section 4, msg-160 section 3): the LTX 2.5 video decoder with the REAL checkpoint on the HIP plugin, the tiled decode
// against the whole decode on the same latents, and the real clip size decoded in tiles only.
//
// Latents are seeded normal values at the right shape (a labelled test input, not a sampler result: the 2a jobs' latents are not on disk, only their hashes).
// What it reads, per pair of the four (832x512, 512x832, 640x640, 768x576):
//
//   f  float32 at 481 frames on a 256x256 picture (a latent 8 wide and 8 high, 61 frames long): the whole decode, the tiled decode with the plan's halo, and the
//      tiled decode with no halo (the control). The time axis, the one the product cuts, is the same at any picture size; the picture is small so that float32 fits
//      the card at the frame count the product uses. Rule: halo against whole, relative L2 <= 1.5e-4 (the golden's own float32 free-running chain rule); the control
//      reads at least ten times worse than the halo's figure, which is what shows the check can see a seam.
//   a  bfloat16 (the product's dtype) at 481 frames at the pair's size, the whole decode against the tiled decode forced by the probe on the same latents (the
//      tile rule the chooser gives 721 frames, applied to 61 latent frames: halved, overlap 2, so three tiles). Rule, named before the run from the committed
//      summary's own numbers (native/tests/data/ltx25_video_vae_golden.json, engine_bf16_vs_f32.final: the engine's bfloat16 pixels against its float32 pixels, relative L2
//      6.430e-3, largest absolute error 1.727e-2) and the stated multiple of 3: relative L2 <= 3 x 6.430e-3 = 1.929e-2 and largest absolute error <= 3 x 1.727e-2 = 5.18e-2.
//      Nothing in the rule is read from this run.
//   b  bfloat16 at 721 frames at the pair's size, tiled only (the whole decode is refused: a tensor over the operations' element index): the tile list, the elements of
//      every fed tile against the limit, the plugin's own peak of device memory against the decode phase's ceiling less the pin, the wall time, and that every pixel is finite.
//   c  (Argon msg-188 2d; asked for by name, ZETHUS_PROBE_LEGS=c) a field that is the same at every latent frame (one seeded normal pattern over rows, columns and channels,
//      repeated for every frame), bfloat16 at 481 frames at the pair's size: the whole decode against the tiled decode at the split the chooser picks for the 721-frame clip
//      of that size (the axis the clip runs) and at a columns split (two tiles, overlap 2). The first form of this leg fed every element 0.25 and the real decoder returned
//      exactly 0.0 for every pixel (step 0, 23:18, receipt 20261102-231834: whole decode range [0, 0], every arm 0 against 0, the control too), so a field that is constant in
//      space judges nothing; a texture keeps the pixels non-flat. Rule, named before the run: relative L2 <= 1e-6 on the two arms with the halo (the halo probe's random
//      latents read 4.6e-9 at 481 frames); the whole decode must be finite and not flat, or there is nothing to compare. A third arm, the columns split with no halo, is the
//      control and must read at least 1e-4: if it does not, the field cannot see a seam and the leg judged nothing.
//
// The OS's view of the card (dedicated and shared memory of this process, sampled at 100 ms, and the judged spill) is the session's, not this binary's: run it through
// Temp\legg\halo_probe_session.ps1, which holds the lease, exports ZETHUS_GPU_LEASE_HELD and samples. This binary exits 77 without the lease (CTest: skipped, never passed).
//
// Environment: ZETHUS_HIP_PLUGIN_DIR (a folder holding zethus_backend_hip.dll and its runtime; default the build's bin), ZETHUS_PROBE_PAIRS (comma list of 832x512,
// 512x832, 640x640, 768x576; default all), ZETHUS_PROBE_LEGS (the letters f, a, b, c, bare or separated by commas; default fab, c is asked for by name; anything else, or none, fails the test), ZETHUS_PROBE_CAP_MB (default 20876), ZETHUS_PROBE_OUT (a JSON file for the
// figures, optional). One context per decode, so the plugin's peak of device memory is that decode's own.
#include "ltx25_video_vae_golden.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>

namespace {

using zethus::DType;
using zethus::ltx25::DecodeChoice;
using zethus::ltx25::VideoDecoder;
using zethus::ltx25::VideoDecoderPlan;
using zethus::ltx25::VideoExtent;
using zethus::ltx25::VideoHalo;
using zethus::ltx25::VideoTiling;
namespace gv = golden::vae;

struct Pair {
  const char* name;
  std::uint32_t width;
  std::uint32_t height;
};
constexpr Pair kPairs[] = {{"832x512", 832, 512}, {"512x832", 512, 832}, {"640x640", 640, 640}, {"768x576", 768, 576}};

constexpr std::uint32_t kOverlap = 2;                       // the pipeline's kDecodeTileOverlap
constexpr double kPinMb = 1024.0;                           // the standing headroom line
constexpr std::uint64_t kElementLimit = 2147483648ull;      // the operations' index (kVaeMaxElements): the refusal's own number
constexpr double kF32RelL2 = gv::kChainRelL2;               // 1.5e-4
constexpr double kControlFactor = 10.0;
constexpr double kBf16NoiseMultiple = gv::kNoiseMultiple;   // 3
constexpr std::uint64_t kFieldSeed = 481003;                // leg c's field: a seeded normal pattern, the same at every latent frame
constexpr double kConstantRelL2 = 1e-6;                     // leg c's rule: tiled against whole on a field the same at every frame, to rounding
constexpr double kConstantControlRelL2 = 1e-4;              // leg c's control: the same split with no halo must read at least this, or the field cannot see a seam

std::string env_or(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0' ? std::string(value) : fallback;
}

bool listed(const std::string& csv, const std::string& item) {
  std::size_t at = 0;
  while (at <= csv.size()) {
    std::size_t comma = csv.find(',', at);
    if (comma == std::string::npos) comma = csv.size();
    if (csv.substr(at, comma - at) == item) return true;
    at = comma + 1;
  }
  return false;
}

// Every name in the list is one of the four pairs, and there is at least one.
bool pairs_known(const std::string& csv) {
  std::size_t at = 0;
  bool any = false;
  while (at <= csv.size()) {
    std::size_t comma = csv.find(',', at);
    if (comma == std::string::npos) comma = csv.size();
    const std::string item = csv.substr(at, comma - at);
    bool known = false;
    for (const Pair& pair : kPairs) known = known || item == pair.name;
    if (!known) return false;
    any = true;
    at = comma + 1;
  }
  return any;
}

// The legs a run asks for, written as letters ("fab") or as a comma list ("f,a,b"): a leg is asked for when its letter appears. The first call of window 2b-1 gave "fab"
// to a helper that split on commas, ran no leg and reported "1 test run, 0 failed"; a letter that is not f, a or b, or no letter at all, fails the test now, and so does
// a run whose count of legs is not the count asked for (the end of the test).
constexpr bool has_leg(std::string_view legs, char leg) { return legs.find(leg) != std::string_view::npos; }
constexpr bool legs_valid(std::string_view legs) {
  bool any = false;
  for (const char c : legs) {
    if (c == 'f' || c == 'a' || c == 'b' || c == 'c') {
      any = true;
    } else if (c != ',' && c != ' ') {
      return false;
    }
  }
  return any;
}
static_assert(has_leg("fab", 'f') && has_leg("fab", 'a') && has_leg("fab", 'b'), "bare letters ask for every leg they name");
static_assert(has_leg("f,a,b", 'f') && has_leg("f,a,b", 'a') && has_leg("f,a,b", 'b'), "a comma list asks for every leg it names");
static_assert(has_leg("a", 'a') && !has_leg("a", 'f') && !has_leg("a", 'b'), "a leg that is not named is not asked for");
static_assert(has_leg("fabc", 'c') && !has_leg("fab", 'c') && legs_valid("c") && legs_valid("f,c"), "leg c is asked for by name and is not part of the default");
static_assert(legs_valid("fab") && legs_valid("f,a,b") && legs_valid("b") && legs_valid("f, a"), "the forms a call is written in");
static_assert(!legs_valid("") && !legs_valid(",") && !legs_valid("fx") && !legs_valid("all"), "no letter, or a letter that is not a leg, is a mistake");

zethus::host::Context probe_context() {
  static const std::filesystem::path dir = std::filesystem::path(env_or("ZETHUS_HIP_PLUGIN_DIR", ZETHUS_BIN_DIR));
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(dir, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// A field of the committed summary's engine_bf16_vs_f32 group for the stage `final` (the decoder's pixels).
double summary_final(const char* group, const char* field) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / gv::kSummary;
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " is missing");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(gv::kName);
  ZT_REQUIRE(entry != nullptr);
  const zethus::json::Value* noise = entry->find(group);
  ZT_REQUIRE(noise != nullptr);
  const zethus::json::Value* stage = noise->find("final");
  ZT_REQUIRE(stage != nullptr);
  const zethus::json::Value* value = stage->find(field);
  ZT_REQUIRE(value != nullptr && value->is_number());
  return value->as_number().f64;
}

VideoExtent latent_extent_of(std::uint32_t pixel_frames, std::uint32_t width, std::uint32_t height) {
  return VideoExtent{(pixel_frames - 1) / 8 + 1, height / 32, width / 32};
}

std::vector<float> random_latent(const VideoExtent& e, const VideoDecoderPlan& plan, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> latent(static_cast<std::size_t>(e.positions()) * plan.latent_channels);
  for (float& x : latent) x = normal(rng);
  return latent;
}

double mb(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

struct Seconds {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double elapsed() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

struct Pixels {
  std::size_t count{0};
  std::size_t not_finite{0};
  double min{0.0};
  double max{0.0};
};
Pixels read_pixels(const std::vector<float>& v) {
  Pixels p;
  p.count = v.size();
  p.min = std::numeric_limits<double>::infinity();
  p.max = -std::numeric_limits<double>::infinity();
  for (const float x : v) {
    if (!std::isfinite(x)) { ++p.not_finite; continue; }
    p.min = std::min(p.min, static_cast<double>(x));
    p.max = std::max(p.max, static_cast<double>(x));
  }
  return p;
}

// The engine's split of the frames axis (split_temporal in ltx25_video_vae.cpp), recomputed here to print the tile list; the count is checked against the
// chooser's own, so a drift between this copy and the engine reads as a failure.
struct Tiles {
  std::vector<std::uint32_t> start, end;
};
Tiles temporal_tiles(std::uint32_t length, std::uint32_t size, std::uint32_t overlap) {
  Tiles out;
  if (length <= size) { out.start = {0}; out.end = {length}; return out; }
  const std::uint32_t amount = (length + size - 2 * overlap - 1) / (size - overlap);
  for (std::uint32_t i = 0; i < amount; ++i) {
    out.start.push_back(i * (size - overlap));
    out.end.push_back(out.start.back() + size);
  }
  out.end.back() = length;
  for (std::size_t i = 1; i < out.start.size(); ++i) out.start[i] -= 1;
  return out;
}

// What one decode of the probe measured.
struct Run {
  double seconds{0.0};
  double plugin_peak_mb{0.0};
  double plugin_live_mb{0.0};
  Pixels pixels;
  VideoExtent video;
};

std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) out += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  return out + "\"";
}

struct Report {
  std::string body;  // JSON members, comma-separated
  void add(const std::string& key, const std::string& json_value) { body += (body.empty() ? "" : ",\n  ") + json_string(key) + ": " + json_value; }
  void number(const std::string& key, double v) { add(key, zethus::strf("%.9g", v)); }
};

void write_report(const Report& report) {
  const std::string path = env_or("ZETHUS_PROBE_OUT", "");
  if (path.empty()) return;
  std::ofstream out(path, std::ios::binary);
  out << "{\n  " << report.body << "\n}\n";
}

}  // namespace

ZT_TEST(ltx25_video_vae_card, the_halo_is_exact_on_the_card_and_the_real_size_decodes_in_tiles) {
  (void)gv::need_checkpoint();
  const std::string pairs = env_or("ZETHUS_PROBE_PAIRS", "832x512,512x832,640x640,768x576");
  const std::string legs = env_or("ZETHUS_PROBE_LEGS", "fab");
  std::printf("[halo_probe] legs '%s', pairs '%s'\n", legs.c_str(), pairs.c_str());
  ZT_REQUIRE(legs_valid(legs));     // a letter other than f, a, b, or none at all, is a mistake in the call
  ZT_REQUIRE(pairs_known(pairs));   // so is a pair that is not one of the four
  std::uint32_t legs_run = 0;
  const double cap_mb = std::atof(env_or("ZETHUS_PROBE_CAP_MB", "20876").c_str());
  const double ceiling_mb = cap_mb - kPinMb;
  const VideoDecoderPlan plan = zethus::ltx25::ltx25_video_decoder_plan();
  const VideoHalo plan_halo = plan.halo();
  Report report;

  const double noise_rel = summary_final("engine_bf16_vs_f32", "rel_l2");
  const double noise_abs = summary_final("engine_bf16_vs_f32", "max_abs");
  const double bf16_rel_bound = kBf16NoiseMultiple * noise_rel;
  const double bf16_abs_bound = kBf16NoiseMultiple * noise_abs;
  std::printf("[halo_probe] rules, from numbers that predate the run: plan halo %u frames / %u rows / %u cols; float32 tiled vs whole rel_l2 <= %.3e (control >= %.0fx worse); "
              "bfloat16 tiled vs whole rel_l2 <= %.3e (3 x the engine's own %.3e) and max_abs <= %.3e (3 x %.3e); ceiling %.0f MB = cap %.0f less the pin %.0f\n",
              plan_halo.frames, plan_halo.rows, plan_halo.cols, kF32RelL2, kControlFactor, bf16_rel_bound, noise_rel, bf16_abs_bound, noise_abs, ceiling_mb, cap_mb, kPinMb);
  report.number("plan_halo_frames", plan_halo.frames);
  report.number("plan_halo_rows", plan_halo.rows);
  report.number("plan_halo_cols", plan_halo.cols);
  report.number("rule_f32_rel_l2", kF32RelL2);
  report.number("rule_bf16_rel_l2", bf16_rel_bound);
  report.number("rule_bf16_max_abs", bf16_abs_bound);
  report.number("ceiling_mb", ceiling_mb);

  // ---------------------------------------------------------------------------------------------------------------------------- f: float32, small picture
  if (has_leg(legs, 'f')) {
    const std::uint32_t side = 256;
    const VideoExtent latent = latent_extent_of(481, side, side);
    const std::vector<float> values = random_latent(latent, plan, 481001);
    zethus::host::Context ctx = probe_context();
    double load_seconds = 0.0;
    zethus::Result<VideoDecoder> decoder = gv::make_decoder(ctx, DType::F32, load_seconds);
    ZT_REQUIRE_OK(decoder);
    VideoTiling tiling;
    tiling.tile_frames = (latent.frames + 1) / 2;
    tiling.overlap_frames = kOverlap;
    VideoTiling bare = tiling;
    bare.halo = VideoHalo{};
    Seconds t_whole;
    zethus::Result<zethus::ltx25::VideoDecodeResult> whole = decoder.value().decode(values, latent);
    ZT_REQUIRE_OK(whole);
    const double s_whole = t_whole.elapsed();
    Seconds t_fed;
    zethus::Result<zethus::ltx25::VideoDecodeResult> fed = decoder.value().decode_tiled(values, latent, tiling);
    ZT_REQUIRE_OK(fed);
    const double s_fed = t_fed.elapsed();
    Seconds t_bare;
    zethus::Result<zethus::ltx25::VideoDecodeResult> unfed = decoder.value().decode_tiled(values, latent, bare);
    ZT_REQUIRE_OK(unfed);
    const double s_bare = t_bare.elapsed();
    const golden::Distance with_halo = golden::distance(fed.value().pixels, whole.value().pixels);
    const golden::Distance without = golden::distance(unfed.value().pixels, whole.value().pixels);
    const Tiles tiles = temporal_tiles(latent.frames, tiling.tile_frames, kOverlap);
    std::printf("[halo_probe] f32 %ux%u px, %u latent frames (481 px frames), %zu tiles of %u (+%u overlap), weights %.1f MB load %.2fs; whole %.2fs, tiled with halo %.2fs, tiled without %.2fs\n",
                side, side, latent.frames, tiles.start.size(), tiling.tile_frames, kOverlap, mb(decoder.value().weight_bytes()), load_seconds, s_whole, s_fed, s_bare);
    std::printf("[halo_probe] f32 halo vs whole: rel_l2 %.3e max_abs %.3e peak %.3e | no halo vs whole: rel_l2 %.3e max_abs %.3e | rule %.3e, control >= %.0fx\n", with_halo.rel_l2,
                with_halo.max_abs, with_halo.peak, without.rel_l2, without.max_abs, kF32RelL2, kControlFactor);
    ZT_CHECK(with_halo.rel_l2 <= kF32RelL2);
    ZT_CHECK(without.rel_l2 >= kControlFactor * std::max(with_halo.rel_l2, 1e-9));
    ZT_CHECK_EQ(tiles.start.size(), std::size_t{3});
    report.number("f32_halo_rel_l2", with_halo.rel_l2);
    report.number("f32_halo_max_abs", with_halo.max_abs);
    report.number("f32_bare_rel_l2", without.rel_l2);
    report.number("f32_bare_max_abs", without.max_abs);
    report.number("f32_whole_seconds", s_whole);
    ++legs_run;
  }

  for (const Pair& pair : kPairs) {
    if (!listed(pairs, pair.name)) continue;
    const std::string label = pair.name;

    // ------------------------------------------------------------------------------------------------------------- a: bfloat16, 481 frames, whole vs tiled
    if (has_leg(legs, 'a')) {
      const VideoExtent latent = latent_extent_of(481, pair.width, pair.height);
      const std::vector<float> values = random_latent(latent, plan, 481002 + pair.width);
      ZT_REQUIRE(zethus::ltx25::check_decode_geometry(plan, latent).ok());  // the premise: the whole decode is admitted at 481 frames
      Run whole_run;
      std::vector<float> whole_pixels;
      {
        zethus::host::Context ctx = probe_context();
        double load_seconds = 0.0;
        zethus::Result<VideoDecoder> decoder = gv::make_decoder(ctx, DType::BF16, load_seconds);
        ZT_REQUIRE_OK(decoder);
        Seconds t;
        zethus::Result<zethus::ltx25::VideoDecodeResult> run = decoder.value().decode(values, latent);
        ZT_REQUIRE_OK(run);
        whole_run.seconds = t.elapsed();
        whole_run.video = run.value().extent;
        whole_run.pixels = read_pixels(run.value().pixels);
        if (zethus::Result<zethus::host::DeviceMemory> held = ctx.device_memory()) {
          whole_run.plugin_peak_mb = mb(held->peak_bytes);
          whole_run.plugin_live_mb = mb(held->live_bytes);
        }
        whole_pixels = std::move(run.value().pixels);
      }
      VideoTiling tiling;
      tiling.tile_frames = (latent.frames + 1) / 2;
      tiling.overlap_frames = kOverlap;
      const Tiles tiles = temporal_tiles(latent.frames, tiling.tile_frames, kOverlap);
      Run tiled_run;
      golden::Distance diff;
      {
        zethus::host::Context ctx = probe_context();
        double load_seconds = 0.0;
        zethus::Result<VideoDecoder> decoder = gv::make_decoder(ctx, DType::BF16, load_seconds);
        ZT_REQUIRE_OK(decoder);
        Seconds t;
        zethus::Result<zethus::ltx25::VideoDecodeResult> run = decoder.value().decode_tiled(values, latent, tiling);
        ZT_REQUIRE_OK(run);
        tiled_run.seconds = t.elapsed();
        tiled_run.video = run.value().extent;
        tiled_run.pixels = read_pixels(run.value().pixels);
        if (zethus::Result<zethus::host::DeviceMemory> held = ctx.device_memory()) {
          tiled_run.plugin_peak_mb = mb(held->peak_bytes);
          tiled_run.plugin_live_mb = mb(held->live_bytes);
        }
        ZT_CHECK(run.value().pixels.size() == whole_pixels.size());
        if (run.value().pixels.size() == whole_pixels.size()) diff = golden::distance(run.value().pixels, whole_pixels);
      }
      std::printf("[halo_probe] a %s bf16 481 frames, latent %ux%ux%u, %zu tiles of %u (+%u): whole %.2fs peak(plugin) %.0f MB | tiled %.2fs peak(plugin) %.0f MB | pixels %zu, not finite %zu / %zu, "
                  "range [%.3f, %.3f] / [%.3f, %.3f]\n",
                  label.c_str(), latent.frames, latent.height, latent.width, tiles.start.size(), tiling.tile_frames, kOverlap, whole_run.seconds,
                  whole_run.plugin_peak_mb, tiled_run.seconds, tiled_run.plugin_peak_mb, whole_run.pixels.count, whole_run.pixels.not_finite, tiled_run.pixels.not_finite,
                  whole_run.pixels.min, whole_run.pixels.max, tiled_run.pixels.min, tiled_run.pixels.max);
      std::printf("[halo_probe] a %s tiled vs whole: rel_l2 %.3e (bound %.3e) max_abs %.3e (bound %.3e) peak %.3e, max_abs/peak %.3e\n", label.c_str(), diff.rel_l2, bf16_rel_bound,
                  diff.max_abs, bf16_abs_bound, diff.peak, diff.peak > 0.0 ? diff.max_abs / diff.peak : 0.0);
      ZT_CHECK(whole_run.pixels.not_finite == 0 && tiled_run.pixels.not_finite == 0);
      ZT_CHECK(diff.rel_l2 <= bf16_rel_bound);
      ZT_CHECK(diff.max_abs <= bf16_abs_bound);
      ZT_CHECK(whole_run.plugin_peak_mb <= ceiling_mb && tiled_run.plugin_peak_mb <= ceiling_mb);
      report.number("a_" + label + "_rel_l2", diff.rel_l2);
      report.number("a_" + label + "_max_abs", diff.max_abs);
      report.number("a_" + label + "_peak", diff.peak);
      report.number("a_" + label + "_whole_seconds", whole_run.seconds);
      report.number("a_" + label + "_tiled_seconds", tiled_run.seconds);
      report.number("a_" + label + "_whole_plugin_peak_mb", whole_run.plugin_peak_mb);
      report.number("a_" + label + "_tiled_plugin_peak_mb", tiled_run.plugin_peak_mb);
      ++legs_run;
    }

    // -------------------------------------------------------------------------------------------------------------- b: bfloat16, 721 frames, tiled only
    if (has_leg(legs, 'b')) {
      const VideoExtent latent = latent_extent_of(721, pair.width, pair.height);
      const std::vector<float> values = random_latent(latent, plan, 721003 + pair.width);
      const bool whole_refused = !zethus::ltx25::check_decode_geometry(plan, latent).ok();
      const DecodeChoice choice = zethus::ltx25::plan_tiled_decode(plan, latent, kOverlap, (20876ull - 1024ull) * 1024ull * 1024ull);
      ZT_CHECK(whole_refused);   // the premise: nothing decodes this whole
      ZT_REQUIRE(choice.fits && choice.tiling.has_value());
      const VideoTiling& tiling = *choice.tiling;
      const Tiles tiles = temporal_tiles(latent.frames, tiling.tile_frames, tiling.overlap_frames);
      ZT_CHECK_EQ(tiling.tile_rows, 0U);
      ZT_CHECK_EQ(tiling.tile_cols, 0U);
      ZT_CHECK_EQ(tiles.start.size(), static_cast<std::size_t>(choice.tiles));
      std::uint64_t worst = 0;
      std::string list;
      for (std::size_t i = 0; i < tiles.start.size(); ++i) {
        const std::uint32_t from = tiles.start[i] > plan_halo.frames ? tiles.start[i] - plan_halo.frames : 0;
        const std::uint32_t to = std::min(latent.frames, tiles.end[i] + (tiles.end[i] < latent.frames ? plan_halo.frames : 0));
        const std::uint64_t peak = plan.peak_elements(VideoExtent{to - from, latent.height, latent.width});
        worst = std::max(worst, peak);
        list += zethus::strf("%s[%u,%u) fed [%u,%u) %.3f G", i == 0 ? "" : "; ", tiles.start[i], tiles.end[i], from, to, static_cast<double>(peak) / 1e9);
      }
      ZT_CHECK_EQ(worst, choice.tile_peak);
      ZT_CHECK(worst < kElementLimit);
      Run run_b;
      {
        zethus::host::Context ctx = probe_context();
        double load_seconds = 0.0;
        zethus::Result<VideoDecoder> decoder = gv::make_decoder(ctx, DType::BF16, load_seconds);
        ZT_REQUIRE_OK(decoder);
        Seconds t;
        zethus::Result<zethus::ltx25::VideoDecodeResult> run = decoder.value().decode_tiled(values, latent, tiling);
        ZT_REQUIRE_OK(run);
        run_b.seconds = t.elapsed();
        run_b.video = run.value().extent;
        run_b.pixels = read_pixels(run.value().pixels);
        if (zethus::Result<zethus::host::DeviceMemory> held = ctx.device_memory()) {
          run_b.plugin_peak_mb = mb(held->peak_bytes);
          run_b.plugin_live_mb = mb(held->live_bytes);
        }
      }
      std::printf("[halo_probe] b %s bf16 721 frames, latent %ux%ux%u: whole refused %s (whole peak %.3f G elements vs limit %.3f G); %u tiles cut in frames (tile %u, overlap %u): %s\n",
                  label.c_str(), latent.frames, latent.height, latent.width, whole_refused ? "yes" : "NO", static_cast<double>(choice.whole_peak) / 1e9,
                  static_cast<double>(kElementLimit) / 1e9, choice.tiles, tiling.tile_frames, tiling.overlap_frames, list.c_str());
      std::printf("[halo_probe] b %s fed worst %.3f G elements (limit %.3f G); decoded %ux%ux%u px frames in %.2fs; plugin peak %.0f MB (ceiling %.0f), live after %.0f MB; pixels %zu, not finite %zu, "
                  "range [%.3f, %.3f]\n",
                  label.c_str(), static_cast<double>(worst) / 1e9, static_cast<double>(kElementLimit) / 1e9, run_b.video.frames, run_b.video.height, run_b.video.width, run_b.seconds,
                  run_b.plugin_peak_mb, ceiling_mb, run_b.plugin_live_mb, run_b.pixels.count, run_b.pixels.not_finite, run_b.pixels.min, run_b.pixels.max);
      ZT_CHECK_EQ(run_b.video.frames, 721U);
      ZT_CHECK(run_b.pixels.not_finite == 0);
      ZT_CHECK(run_b.plugin_peak_mb <= ceiling_mb);
      report.number("b_" + label + "_tiles", choice.tiles);
      report.number("b_" + label + "_tile_frames", tiling.tile_frames);
      report.number("b_" + label + "_fed_worst_elements", static_cast<double>(worst));
      report.number("b_" + label + "_seconds", run_b.seconds);
      report.number("b_" + label + "_plugin_peak_mb", run_b.plugin_peak_mb);
      ++legs_run;
    }

    // --------------------------------------------------------------------------------------------- c: bfloat16, a field the same at every latent frame, 481 frames, whole vs tiled
    if (has_leg(legs, 'c')) {
      const VideoExtent latent = latent_extent_of(481, pair.width, pair.height);
      const VideoExtent clip = latent_extent_of(721, pair.width, pair.height);
      // one frame of seeded normal values, repeated at every latent frame (frame-major, then row, then column, channels innermost: the decoder's own layout)
      VideoExtent one_frame = latent;
      one_frame.frames = 1;
      const std::vector<float> pattern = random_latent(one_frame, plan, kFieldSeed + pair.width);
      std::vector<float> values(static_cast<std::size_t>(latent.positions()) * plan.latent_channels);
      for (std::size_t f = 0; f < latent.frames; ++f) std::copy(pattern.begin(), pattern.end(), values.begin() + static_cast<std::ptrdiff_t>(f * pattern.size()));
      ZT_REQUIRE(zethus::ltx25::check_decode_geometry(plan, latent).ok());  // the premise: the whole decode is admitted at 481 frames
      // the split the 721-frame clip of this size runs: the chooser's own answer, applied to the shorter latent (tile sizes are in latent units, the same at any length)
      const DecodeChoice choice = zethus::ltx25::plan_tiled_decode(plan, clip, kOverlap, (20876ull - 1024ull) * 1024ull * 1024ull);
      ZT_REQUIRE(choice.fits && choice.tiling.has_value());
      VideoTiling by_columns;
      by_columns.tile_cols = (latent.width + 1) / 2;
      by_columns.overlap_cols = kOverlap;
      VideoTiling bare = by_columns;
      bare.halo = VideoHalo{};  // nothing fed beyond a tile: the control
      struct Arm {
        const char* name;
        VideoTiling tiling;
        bool control;
      };
      const Arm arms[] = {{"clip_split", *choice.tiling, false}, {"columns", by_columns, false}, {"columns_no_halo", bare, true}};
      zethus::host::Context ctx = probe_context();
      double load_seconds = 0.0;
      zethus::Result<VideoDecoder> decoder = gv::make_decoder(ctx, DType::BF16, load_seconds);
      ZT_REQUIRE_OK(decoder);
      Seconds t_whole;
      zethus::Result<zethus::ltx25::VideoDecodeResult> whole = decoder.value().decode(values, latent);
      ZT_REQUIRE_OK(whole);
      const double s_whole = t_whole.elapsed();
      const Pixels whole_px = read_pixels(whole.value().pixels);
      std::printf("[halo_probe] c %s bf16 field the same at every frame (seed %llu), 481 frames, latent %ux%ux%u: whole %.2fs, pixels %zu, not finite %zu, range [%.3f, %.3f]; the clip's own split at 721 frames: "
                  "tile frames %u rows %u cols %u (overlap %u/%u/%u), %u tiles\n",
                  label.c_str(), static_cast<unsigned long long>(kFieldSeed + pair.width), latent.frames, latent.height, latent.width, s_whole, whole_px.count, whole_px.not_finite, whole_px.min, whole_px.max,
                  choice.tiling->tile_frames, choice.tiling->tile_rows, choice.tiling->tile_cols, choice.tiling->overlap_frames, choice.tiling->overlap_rows, choice.tiling->overlap_cols,
                  choice.tiles);
      ZT_CHECK(whole_px.not_finite == 0 && whole_px.max > whole_px.min);  // a whole decode that is NaN or flat leaves nothing to compare
      for (const Arm& arm : arms) {
        Seconds t;
        zethus::Result<zethus::ltx25::VideoDecodeResult> run = decoder.value().decode_tiled(values, latent, arm.tiling);
        ZT_REQUIRE_OK(run);
        const double s_tiled = t.elapsed();
        ZT_CHECK(run.value().pixels.size() == whole.value().pixels.size());
        golden::Distance diff;
        if (run.value().pixels.size() == whole.value().pixels.size()) diff = golden::distance(run.value().pixels, whole.value().pixels);
        std::printf("[halo_probe] c %s %s: tile frames %u rows %u cols %u, tiled %.2fs; same-every-frame field, tiled vs whole: rel_l2 %.3e (%s %.1e) max_abs %.3e peak %.3e\n", label.c_str(), arm.name,
                    arm.tiling.tile_frames, arm.tiling.tile_rows, arm.tiling.tile_cols, s_tiled, diff.rel_l2, arm.control ? "control, must be >=" : "rule <=",
                    arm.control ? kConstantControlRelL2 : kConstantRelL2, diff.max_abs, diff.peak);
        if (arm.control) {
          ZT_CHECK(diff.rel_l2 >= kConstantControlRelL2);  // the control must see the seam it was given
        } else {
          ZT_CHECK(diff.rel_l2 <= kConstantRelL2);
        }
        report.number("c_" + label + "_" + arm.name + "_rel_l2", diff.rel_l2);
        report.number("c_" + label + "_" + arm.name + "_max_abs", diff.max_abs);
        report.number("c_" + label + "_" + arm.name + "_seconds", s_tiled);
      }
      report.number("c_" + label + "_whole_seconds", s_whole);
      ++legs_run;
    }
  }
  std::uint32_t pair_count = 0;
  for (const Pair& pair : kPairs) {
    if (listed(pairs, pair.name)) ++pair_count;
  }
  const std::uint32_t asked = (has_leg(legs, 'f') ? 1U : 0U) + pair_count * ((has_leg(legs, 'a') ? 1U : 0U) + (has_leg(legs, 'b') ? 1U : 0U) + (has_leg(legs, 'c') ? 1U : 0U));
  std::printf("[halo_probe] legs run: %u of %u asked for\n", legs_run, asked);
  report.number("legs_run", legs_run);
  report.number("legs_asked", asked);
  ZT_CHECK(legs_run > 0);          // a probe that ran no leg judged nothing
  ZT_CHECK_EQ(legs_run, asked);
  write_report(report);
}
