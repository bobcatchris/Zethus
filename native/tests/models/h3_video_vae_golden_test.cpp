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
#include <algorithm>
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

host::Context real_context() {
  // One block's layers in float32 are 270 MB, the window's hidden buffers a few more; the pretend device is host memory, so it may be as large as that needs.
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "4096");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "4096", 1);
#endif
  return ref::mock_context();
}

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

void run_window(DType act, double limit, const char* label) {
  SafetensorsFile file = open_checkpoint();
  const Golden g = load_golden();
  host::Context ctx = real_context();
  VaeDims dims;  // the release's: 36 blocks of 32 heads x 64, a feed-forward of 8192
  Result<VideoVaeDecoder> decoder = VideoVaeDecoder::create(ctx, dims, act, file);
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
