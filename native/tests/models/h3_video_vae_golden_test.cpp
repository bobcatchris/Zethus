// The MiniMax H3 video VAE's decode (native/core/h3_video_vae_decoder) on the REAL checkpoint, judged against the engine's own run.
//
// native/tests/data/h3_video_vae_decode_golden.json is what native/tools/h3_video_vae_decode_golden.py recorded: seeded latents through the
// engine's own embedder, register tokens, rotary table, 36 transformer blocks (its own attention, norms, RoPE, SwiGLU and gated residuals on the
// real int8 ConvRot weights, on the CPU), final LayerNorm, head and unpatchify. Here the core decodes the same latents with the same checkpoint on
// the mock backend (the host runs the device flow: the same kernels' arithmetic, the same roundings) and the pixels are compared.
//
// What the engine's number is not: the engine's attention casts q, k and v to float16 for float32 activations, so its float32 run sits about 1e-3
// from the exact float32 decode the core makes with float32 activations. The limits below say how far, measured, with room.
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR); a case without it is skipped and a binary whose every case skipped exits 77, so CTest
// reports it as skipped, never passed. The staleness check (the golden against the manifest's record of the checkpoint) needs no checkpoint.
//
// The same source is built a second time (cuda_h3_video_vae_golden_test, ZETHUS_VAE_GOLDEN_CUDA) with the CUDA plugin for the context: the same
// comparison on the card, plus a case that decodes a full 256 x 256 tile of a seven-latent window (1,797 tokens: what the 832 x 480 job feeds the
// decoder 108 times) and reports what it costs. That binary creates a CUDA context, so it needs the GPU lease (native/tools/run_gpu_check.py).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/core/h3_video_vae_weights.hpp"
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

// How far the core's pixels may sit from the engine's, relative to the pixels' own size (L2 of the difference over L2 of the engine's). The
// engine's own float16 attention is part of the gap; the bfloat16 limit is the device flow's rounding of every stage over 36 blocks.
constexpr double kF32RelL2 = 2e-3;
constexpr double kBf16RelL2 = 2.5e-2;
// W8A8 linears (the activations quantized to int8 as well): looser than the W8A16 decode by the activation quantization of 36 blocks; set from what the card
// measured (the number is printed with every run), not from a wish. Opt-in in the decoder, so the limit says how far the opt-in path is from the engine, not that it ships.
constexpr double kW8A8RelL2 = 6e-2;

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

std::vector<float> floats_of(const json::Value& v) {
  ZT_REQUIRE(v.is_string());
  Result<std::vector<std::uint8_t>> bytes = base64_decode(v.as_string());
  ZT_REQUIRE_OK(bytes);
  ZT_REQUIRE_EQ(bytes.value().size() % sizeof(float), std::size_t{0});
  std::vector<float> out(bytes.value().size() / sizeof(float));
  std::memcpy(out.data(), bytes.value().data(), bytes.value().size());
  return out;
}

struct Golden {
  std::uint32_t frames{0}, rows{0}, cols{0};
  std::uint32_t pixel_frames{0}, height{0}, width{0};
  std::vector<float> latents;  // [frames][rows][cols][24]
  std::vector<float> pixels;   // [pixel_frames][height][width][3]
};

std::filesystem::path golden_path() { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_video_vae_decode_golden.json"; }

Golden load_golden() {
  const json::Value root = read_json(golden_path());
  ZT_REQUIRE_EQ(need(root, "schema").as_string(), std::string("zethus.native.h3_video_vae_decode_golden/1"));
  ZT_REQUIRE_EQ(need(root, "dtype").as_string(), std::string("float32"));
  ZT_REQUIRE_EQ(u32(need(root, "layers")), 36U);
  Golden g;
  const std::vector<json::Value>& grid = need(root, "grid").as_array();
  ZT_REQUIRE_EQ(grid.size(), std::size_t{3});
  g.frames = u32(grid[0]);
  g.rows = u32(grid[1]);
  g.cols = u32(grid[2]);
  const std::vector<json::Value>& shape = need(root, "pixel_shape").as_array();
  ZT_REQUIRE_EQ(shape.size(), std::size_t{4});
  g.pixel_frames = u32(shape[0]);
  g.height = u32(shape[1]);
  g.width = u32(shape[2]);
  g.latents = floats_of(need(root, "latents"));
  g.pixels = floats_of(need(root, "pixels"));
  ZT_REQUIRE_EQ(g.latents.size(), std::size_t{g.frames} * g.rows * g.cols * 24);
  ZT_REQUIRE_EQ(g.pixels.size(), std::size_t{g.pixel_frames} * g.height * g.width * 3);
  ZT_REQUIRE_EQ(g.pixel_frames, g.frames * 4);
  ZT_REQUIRE_EQ(g.height, g.rows * 16);
  ZT_REQUIRE_EQ(g.width, g.cols * 16);
  return g;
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

// The device builds: cuda_h3_* defines ZETHUS_VAE_GOLDEN_CUDA and hip_h3_video_vae_golden_test defines ZETHUS_VAE_GOLDEN_HIP, the same cases on the other plugin.
#if defined(ZETHUS_VAE_GOLDEN_HIP)
#define ZETHUS_VAE_GOLDEN_PLUGIN "hip"
#elif defined(ZETHUS_VAE_GOLDEN_CUDA)
#define ZETHUS_VAE_GOLDEN_PLUGIN "cuda"
#endif
#if defined(ZETHUS_VAE_GOLDEN_PLUGIN)
#define ZETHUS_VAE_GOLDEN_DEVICE 1
#endif
#if defined(ZETHUS_VAE_GOLDEN_DEVICE)
host::Context real_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_VAE_GOLDEN_PLUGIN));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}
#else
host::Context real_context() {
  // One block's layers in float32 are 270 MB, the window's hidden buffers a few more; the pretend device is host memory, so it may be as large as that needs.
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "4096");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "4096", 1);
#endif
  return ref::mock_context();
}
#endif

struct Diff {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
};

Diff compare(const Pixels& got, const std::vector<float>& want) {
  ZT_REQUIRE_EQ(got.data.size(), want.size());
  double num = 0.0, den = 0.0, max_abs = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double e = static_cast<double>(got.data[i]) - w;
    num += e * e;
    den += w * w;
    max_abs = std::max(max_abs, std::fabs(e));
    peak = std::max(peak, std::fabs(w));
  }
  return {std::sqrt(num / std::max(den, 1e-300)), max_abs, peak};
}

void run_window(DType act, double limit, const char* label, DecoderOptions options = {}) {
  SafetensorsFile file = open_checkpoint();
  const Golden g = load_golden();
  host::Context ctx = real_context();
  VaeDims dims;  // the release's: 36 blocks of 32 heads x 64, a feed-forward of 8192
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(ctx, dims, act, file, options);
  ZT_REQUIRE_OK(decoder);
  Result<Pixels> got = decoder.value().decode_window(g.latents, g.frames, g.rows, g.cols);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got.value().frames, g.pixel_frames);
  ZT_CHECK_EQ(got.value().height, g.height);
  ZT_CHECK_EQ(got.value().width, g.width);
  const Diff d = compare(got.value(), g.pixels);
  const DecodeTimings& t = decoder.value().timings();
  std::printf("  %s window on the real checkpoint: rel_l2 %.3e (limit %.1e), max |err| %.3e of peak %.3e; embed %.0f ms, blocks %.0f ms, head %.0f ms, %llu passes\n",
              label, d.rel_l2, limit, d.max_abs, d.peak, t.embed_ms, t.blocks_ms, t.head_ms, static_cast<unsigned long long>(t.passes));
  ZT_CHECK(d.rel_l2 < limit);
  // the decode is deterministic: a second run reproduces the first bit for bit
  Result<Pixels> again = decoder.value().decode_window(g.latents, g.frames, g.rows, g.cols);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().data == got.value().data);
}

}  // namespace

// The golden was made from the checkpoint the manifest names; if either changed, the golden is stale and says so (no checkpoint needed).
ZT_TEST(h3_video_vae_golden, the_golden_belongs_to_the_manifests_checkpoint) {
  const json::Value golden = read_json(golden_path());
  const json::Value manifest = read_json(std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "manifests" / "h3_fl2va.json");
  const json::Value* found = nullptr;
  for (const json::Value& c : need(manifest, "components").as_array()) {
    if (need(c, "id").as_string() == "video_vae") found = &c;
  }
  ZT_REQUIRE(found != nullptr);
  const json::Value& recorded = need(golden, "checkpoint");
  ZT_CHECK_EQ(need(recorded, "tensor_table_sha256").as_string(), need(*found, "tensor_table_sha256").as_string());
  ZT_CHECK_EQ(need(recorded, "path").as_string(), need(*found, "path").as_string());
  ZT_CHECK_EQ(number(need(recorded, "file_size")), number(need(*found, "file_size")));
}

ZT_TEST(h3_video_vae_golden, a_window_in_float32_is_the_engines_decode) { run_window(DType::F32, kF32RelL2, "float32"); }

ZT_TEST(h3_video_vae_golden, a_window_in_bfloat16_is_the_engines_decode_within_the_device_roundings) { run_window(DType::BF16, kBf16RelL2, "bfloat16"); }

#if defined(ZETHUS_VAE_GOLDEN_DEVICE)
// The same window with the dense attention chain (what Auto did before the fused operation took heads of 64) and with W8A8 linears, so the card's numbers for
// every route the decoder can take sit next to each other in one log.
ZT_TEST(h3_video_vae_golden, a_window_in_bfloat16_with_the_dense_attention_chain_on_the_card) {
  DecoderOptions options;
  options.attention = DecoderOptions::AttentionMode::Dense;
  run_window(DType::BF16, kBf16RelL2, "bfloat16 dense attention", options);
}

ZT_TEST(h3_video_vae_golden, a_window_with_w8a8_linears_on_the_card_is_close_to_the_engines_decode) {
  DecoderOptions options;
  options.linear = DecoderOptions::Linear::W8A8;
  run_window(DType::BF16, kW8A8RelL2, "bfloat16 w8a8", options);
}

namespace {

// A deterministic stream of values in (-1, 1): the timing case needs inputs, not meaningful ones.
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

// One full tile of one full temporal window: 7 latent frames of 16 x 16 cells = 1,792 voxel tokens (+5), 36 blocks, bfloat16 on the card. Not a
// comparison (no reference exists for these latents beyond "finite"): it reports the wall time of the call, the decoder's own split of it, and the
// GPU memory is read from outside by run_gpu_check.py. The first call carries the first-use cost (the allocations of the window's buffers, the
// operation kernels' first launch); the next two are the steady state.
ZT_TEST(h3_video_vae_golden, a_full_tile_of_a_full_window_on_the_card) {
  constexpr std::uint32_t kFrames = 7, kRows = 16, kCols = 16;
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  VaeDims dims;
  const auto created = std::chrono::steady_clock::now();
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(ctx, dims, DType::BF16, file);
  ZT_REQUIRE_OK(decoder);
  std::printf("  decoder created in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - created).count());
  Stream stream;
  std::vector<float> cells(static_cast<std::size_t>(kFrames) * kRows * kCols * 24);
  for (float& v : cells) v = 1.5F * stream.next();
  for (int run = 0; run < 3; ++run) {
    decoder.value().reset_timings();
    const auto t0 = std::chrono::steady_clock::now();
    Result<Pixels> got = decoder.value().decode_window(cells, kFrames, kRows, kCols);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ZT_REQUIRE_OK(got);
    const DecodeTimings& t = decoder.value().timings();
    std::size_t bad = 0;
    double peak = 0.0;
    for (const float v : got.value().data) {
      if (!std::isfinite(v)) ++bad;
      else peak = std::max(peak, static_cast<double>(std::fabs(v)));
    }
    std::printf("  run %d: %u x %u x %u pixels in %.0f ms (embed %.0f, blocks %.0f, head %.0f, stitch %.0f ms; %llu pass(es)); %zu non-finite, peak |pixel| %.2f\n", run,
                got.value().frames, got.value().height, got.value().width, wall_ms, t.embed_ms, t.blocks_ms, t.head_ms, t.stitch_ms,
                static_cast<unsigned long long>(t.passes), bad, peak);
    ZT_CHECK_EQ(bad, std::size_t{0});
    ZT_CHECK_EQ(got.value().frames, kFrames * 4);
    ZT_CHECK_EQ(got.value().height, kRows * 16);
    ZT_CHECK_EQ(got.value().width, kCols * 16);
  }
}

// The whole clip of FastH3's 832 x 480, 175-frame job: 52 latent frames (the frame ladder's 2 + 5 * 10) of 30 x 52 cells, decoded as the product would (every tile of every window
// through the 36 blocks, windows sharing a sweep within the residency budget, cross-faded, each finished block of frames converted to 8-bit with
// the pipeline's truncating rounding). The latents are noise: no reference exists for them, so the case is a measurement and a sanity check
// (every frame arrives, in order, in the right shape). The worker's torch decode of the same clip took 15.2 s on this card.
ZT_TEST(h3_video_vae_golden, the_whole_832x480_clip_of_175_frames_on_the_card) {
  constexpr std::uint32_t kLatents = 52, kRows = 30, kCols = 52;
  Result<TemporalPlan> plan = make_temporal_plan(kLatents);
  ZT_REQUIRE_OK(plan);
  SafetensorsFile file = open_checkpoint();
  host::Context ctx = real_context();
  VaeDims dims;
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(ctx, dims, DType::BF16, file);
  ZT_REQUIRE_OK(decoder);
  Stream stream;
  std::vector<float> cells(static_cast<std::size_t>(kLatents) * kRows * kCols * 24);
  for (float& v : cells) v = 1.5F * stream.next();
  const char* runs_env = std::getenv("ZETHUS_VAE_RUNS");  // a profiler run asks for one
  const int runs = runs_env != nullptr && *runs_env != '\0' ? std::max(1, std::atoi(runs_env)) : 2;
  for (int run = 0; run < runs; ++run) {
    decoder.value().reset_timings();
    std::uint64_t frames = 0;
    double convert_ms = 0.0;
    std::uint64_t sum = 0;
    std::vector<std::uint8_t> rgb;
    const TemporalAssembler::Sink sink = [&](const Pixels& block) -> Status {
      const auto c0 = std::chrono::steady_clock::now();
      rgb.resize(block.data.size());
      Status converted = to_rgb8(block.data, rgb, Rounding::Truncate);
      if (!converted.ok()) return converted;
      for (std::size_t i = 0; i < rgb.size(); i += 4099) sum += rgb[i];
      convert_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
      if (block.height != kRows * 16 || block.width != kCols * 16) return make_error(Errc::Internal, "a block of frames in the wrong shape");
      frames += block.frames;
      return {};
    };
    const auto t0 = std::chrono::steady_clock::now();
    const Status status = decoder.value().decode(cells, kLatents, kRows, kCols, sink);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ZT_REQUIRE_OK(status);
    const DecodeTimings& t = decoder.value().timings();
    std::printf("  run %d: %llu frames of %u x %u in %.2f s (driving thread: embed %.0f, blocks %.0f, head %.0f ms, waited %.0f ms for the helper; helper busy %.0f ms with "
                "the unpatchify, stitch, cross-fade and the sink, whose 8-bit conversion is %.0f ms of it; %llu passes in %llu windows, %llu sweeps); checksum %llu\n",
                run, static_cast<unsigned long long>(frames), kCols * 16, kRows * 16, wall_ms / 1000.0, t.embed_ms, t.blocks_ms, t.head_ms, t.post_wait_ms, t.stitch_ms, convert_ms,
                static_cast<unsigned long long>(t.passes), static_cast<unsigned long long>(t.windows), static_cast<unsigned long long>(t.sweeps), static_cast<unsigned long long>(sum));
    ZT_CHECK_EQ(frames, std::uint64_t{plan.value().output_frames});
    ZT_CHECK_EQ(frames, std::uint64_t{175});  // the clip the job asked for: the frame ladder's 175 = 5 + 17 * 10
  }
}
#endif
