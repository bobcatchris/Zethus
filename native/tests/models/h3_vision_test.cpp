// The Qwen3-VL vision tower of the MiniMax H3 text encoder (native/core/h3_vision) against the engine's own run, and the pieces around it against the engine's own
// arithmetic.
//
// native/tests/data/h3_vision_golden.json is what native/tools/h3_vision_golden.py recorded from the engine's own modules on the CPU:
//   - `geometry`: the size `_visual_patches` resizes a picture to and its patch grid, for a table of sizes (the rounding of the sides, the floor and the ceiling on the
//     pixels);
//   - `resize`: torch's antialiased bicubic resize of small planes;
//   - `patchify`: the reshape and permute that turn two frames into the rows of the patch embedding;
//   - `pictures`: six pictures (a formula, built here the same way) through the engine's presentation and `_visual_patches`, as a sum, a sum of magnitudes and a stride of
//     samples (a picture is at least 65536 samples, too many for a repository);
//   - `pos`, `rope`: the engine's position-embedding interpolation and rotary angles over the tiny tower, for several grids;
//   - `model`: the TINY tower (the file h3_vision_tiny_weights.safetensors: 4 blocks of width 32, seeded bfloat16 weights) over seeded patches, in float32: the stream after the
//     patch and position embedding, after the first and the last block, the merged tokens and the three deep-stack maps;
//   - `mrope`: `_mrope_positions` and the token tags for prompts with no picture, one and two.
// None of the host cases needs a checkpoint or a backend. The tower runs on the mock backend (the host runs the device flow: the same kernels' arithmetic) and, as
// cuda_h3_vision_test (ZETHUS_VISION_CUDA), on the card, where the REAL tower is also held to a golden of the engine's float32 run on a real-size picture
// (native/tools/h3_vision_golden.py --real; the path is in ZETHUS_VISION_GOLDEN) and timed.
//
// A case that needs a file the machine does not have is skipped, and a binary whose every case skipped exits 77, so CTest reports it as skipped, never passed. The CUDA
// binary creates a CUDA context, so it needs the GPU lease (native/tools/run_gpu_check.py).
#include <algorithm>
#include <array>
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
#include "zethus/core/h3_vision.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::vision;

// How far the core's float32 tower may sit from the engine's, relative to the engine's own size (L2 of the difference over L2 of the engine's): the same network on the
// same weights through other kernels' summation order, over four blocks. On the mock plugin it measures under 1e-6; on a card the kernels sum in another order and the
// limit has more room. The number is printed with every run.
// The device builds: cuda_h3_* defines ZETHUS_VISION_CUDA and hip_h3_vision_test defines ZETHUS_VISION_HIP, the same cases on the other plugin.
#if defined(ZETHUS_VISION_HIP)
#define ZETHUS_VISION_PLUGIN "hip"
#elif defined(ZETHUS_VISION_CUDA)
#define ZETHUS_VISION_PLUGIN "cuda"
#endif
#if defined(ZETHUS_VISION_PLUGIN)
#define ZETHUS_VISION_DEVICE 1
#endif
#if defined(ZETHUS_VISION_DEVICE)
constexpr double kTinyRelL2 = 5e-3;
#else
constexpr double kTinyRelL2 = 1e-5;
#endif
// The same tower with bfloat16 activations against the engine's float32 numbers: the rounding of every operation of four blocks and the heads (it measures 7e-3 on the mock). Printed with every run.
constexpr double kTinyBf16RelL2 = 2e-2;
// The real tower in bfloat16 (the engine's own type) against the engine's float32 run: the rounding of 27 blocks (the last blocks carry a few huge activations, a peak of 1e4
// against a typical size of 1, and the engine's own bfloat16 run is 4.9e-2 from its float32 one at the merged tokens, 1.3e-2 to 3.3e-2 at the deep-stack maps). Printed with
// every run, and against the engine's bfloat16 run too when ZETHUS_VISION_GOLDEN_BF16 names it.
#if defined(ZETHUS_VISION_DEVICE)
constexpr double kRealBf16RelL2 = 8e-2;
#else
constexpr double kRealBf16RelL2 = 6e-2;  // measured 4.0e-2 at the merged tokens on a 480 x 832 picture
#endif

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

std::vector<std::int64_t> i64s(const json::Value& v) {
  ZT_REQUIRE(v.is_array());
  std::vector<std::int64_t> out;
  for (const json::Value& e : v.as_array()) out.push_back(static_cast<std::int64_t>(number(e)));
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

std::filesystem::path data_path(const char* name) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / name; }

const json::Value& golden() {
  static const json::Value root = [] {
    json::Value r = read_json(data_path("h3_vision_golden.json"));
    ZT_REQUIRE_EQ(need(r, "schema").as_string(), std::string("zethus.native.h3_vision_golden/1"));
    return r;
  }();
  return root;
}

SafetensorsFile open_tiny() {
  Result<SafetensorsFile> file = SafetensorsFile::open(data_path("h3_vision_tiny_weights.safetensors"));
  ZT_REQUIRE_OK(file);
  return std::move(file).value();
}

VisionDims tiny_dims() {
  Result<VisionDims> dims = parse_vision_config(need(golden(), "config_json").as_string());
  ZT_REQUIRE_OK(dims);
  return dims.value();
}

#if defined(ZETHUS_VISION_DEVICE)
host::Context real_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, ZETHUS_VISION_PLUGIN));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}
#else
host::Context real_context() {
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

// The picture of the golden's `pictures`: integer arithmetic alone (native/tools/h3_vision_golden.py, procedural_picture).
std::vector<std::uint8_t> procedural_picture(std::uint32_t height, std::uint32_t width) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(height) * width * 3);
  for (std::int64_t y = 0; y < height; ++y) {
    for (std::int64_t x = 0; x < width; ++x) {
      for (std::int64_t c = 0; c < 3; ++c) {
        const std::int64_t value = (y * 3 + x * 5 + c * 61 + ((y * x + c * 7) % 23) * 4 + ((y ^ x) & 15) * 5) & 255;
        out[static_cast<std::size_t>((y * width + x) * 3 + c)] = static_cast<std::uint8_t>(value);
      }
    }
  }
  return out;
}

// What the tiny tower makes of a golden case, held to the engine's numbers. Returns the largest relative L2 of the stages.
double check_model_case(const json::Value& entry, DType activation, double limit, const char* what) {
  const SafetensorsFile weights = open_tiny();
  host::Context ctx = real_context();
  const VisionDims dims = tiny_dims();
  Result<VisionEncoder> encoder = VisionEncoder::create(ctx, dims, activation, weights);
  ZT_REQUIRE_OK(encoder);
  const std::vector<std::uint32_t> grid = [&] {
    std::vector<std::uint32_t> g;
    for (const json::Value& e : need(entry, "grid").as_array()) g.push_back(u32(e));
    return g;
  }();
  const std::vector<float> patches = floats_of(need(entry, "patches"));
  Result<VisionResult> result = encoder.value().run(patches, grid[0], grid[1], {}, true);
  ZT_REQUIRE_OK(result);
  const VisionResult& r = result.value();
  ZT_CHECK_EQ(r.tokens, grid[0] * grid[1] / 4);
  ZT_REQUIRE_EQ(r.deepstack.size(), dims.deepstack.size());

  const auto stage = [&](const char* name) -> const std::vector<float>& {
    for (const ltx25::BlockStage& s : r.stages) {
      if (s.name == name) return s.values;
    }
    zt::fatal(__FILE__, __LINE__, std::string("the run captured no stage '") + name + "'");
  };
  const std::string last = "block" + std::to_string(dims.depth - 1);
  double worst = 0.0;
  const auto judge = [&](const char* name, const std::vector<float>& got, const json::Value& want) {
    const Diff d = compare(got, floats_of(want));
    std::printf("[%s grid %u x %u] %-10s rel L2 %.3e  max |diff| %.3e  (peak %.3g)\n", what, grid[0], grid[1], name, d.rel_l2, d.max_abs, d.peak);
    worst = std::max(worst, d.rel_l2);
    ZT_CHECK(d.rel_l2 <= limit);
  };
  judge("embed", stage("embed"), need(entry, "embed"));
  judge("block0", stage("block0"), need(entry, "block0"));
  judge(last.c_str(), stage(last.c_str()), need(entry, last.c_str()));
  judge("merged", r.merged, need(entry, "merged"));
  for (std::size_t k = 0; k < r.deepstack.size(); ++k) judge(("deepstack" + std::to_string(k)).c_str(), r.deepstack[k], need(entry, ("deepstack" + std::to_string(k)).c_str()));
  return worst;
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------------------- no checkpoint, no backend

ZT_TEST(h3_vision, the_configuration_of_the_released_tower) {
  const char* released =
      R"({"text_config": {"hidden_size": 5120}, "vision_config": {"deepstack_visual_indexes": [8, 16, 24], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
          "in_channels": 3, "intermediate_size": 4304, "model_type": "qwen3_vl", "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 3584,
          "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}})";
  Result<VisionDims> dims = parse_vision_config(released);
  ZT_REQUIRE_OK(dims);
  const VisionDims& d = dims.value();
  ZT_CHECK_EQ(d.depth, 27u);
  ZT_CHECK_EQ(d.hidden, 1152u);
  ZT_CHECK_EQ(d.heads, 16u);
  ZT_CHECK_EQ(d.head_dim(), 72u);
  ZT_CHECK_EQ(d.ffn, 4304u);
  ZT_CHECK_EQ(d.out_hidden, 5120u);  // the text model's width, not the vision config's 3584: the engine's load_h3_qwen_config
  ZT_CHECK_EQ(d.positions, 2304u);
  ZT_CHECK_EQ(d.grid_side(), 48u);
  ZT_CHECK_EQ(d.merged_width(), 4608u);
  ZT_REQUIRE_EQ(d.deepstack.size(), std::size_t{3});
  ZT_CHECK_EQ(d.deepstack[0], 8u);
  ZT_CHECK_EQ(d.deepstack[2], 24u);

  // the vision config alone: its own out_hidden_size is the width
  Result<VisionDims> alone = parse_vision_config(
      R"({"depth": 2, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 64, "num_position_embeddings": 16, "deepstack_visual_indexes": [0, 1]})");
  ZT_REQUIRE_OK(alone);
  ZT_CHECK_EQ(alone.value().out_hidden, 64u);
  ZT_CHECK_EQ(alone.value().grid_side(), 4u);
}

ZT_TEST(h3_vision, the_configuration_refuses_what_the_port_does_not_implement) {
  const auto with = [](const std::string& extra) {
    return std::string(R"({"vision_config": {"depth": 4, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 48, "num_position_embeddings": 144)") + extra +
           "}}";
  };
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "patch_size": 14)")), Errc::Unsupported);
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "temporal_patch_size": 1)")), Errc::Unsupported);
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "spatial_merge_size": 4)")), Errc::Unsupported);
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "in_channels": 4)")), Errc::Unsupported);
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "hidden_act": "gelu")")), Errc::Unsupported);
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "deepstack_visual_indexes": [0, 4])")), Errc::InvalidArgument);  // past the last block
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "deepstack_visual_indexes": [2, 1])")), Errc::InvalidArgument);  // not increasing
  ZT_CHECK_ERR(parse_vision_config(with(R"(, "deepstack_visual_indexes": 3)")), Errc::Corrupt);
  ZT_CHECK_ERR(parse_vision_config(R"({"vision_config": {"depth": 4}})"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_vision_config("[]"), Errc::Corrupt);
  ZT_CHECK_ERR(parse_vision_config("{"), Errc::Corrupt);
  // 100 positions are a square grid; 99 are not
  ZT_CHECK_ERR(parse_vision_config(R"({"vision_config": {"depth": 4, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 48,
      "num_position_embeddings": 99}})"),
               Errc::InvalidArgument);
  // 30 is not a multiple of 4 heads of 7.5; 36 / 4 = 9 is odd (the rotary pairs would not split into a row half and a column half)
  ZT_CHECK_ERR(parse_vision_config(R"({"vision_config": {"depth": 4, "hidden_size": 36, "intermediate_size": 48, "num_heads": 4, "out_hidden_size": 48,
      "num_position_embeddings": 144}})"),
               Errc::InvalidArgument);
}

ZT_TEST(h3_vision, the_size_of_a_picture_is_the_engines) {
  for (const json::Value& e : need(golden(), "geometry").as_array()) {
    const std::uint32_t height = u32(need(e, "height")), width = u32(need(e, "width"));
    Result<PictureGrid> g = picture_grid(height, width);
    ZT_REQUIRE_OK(g);
    ZT_CHECK_EQ(g.value().target_h, u32(need(e, "target_h")));
    ZT_CHECK_EQ(g.value().target_w, u32(need(e, "target_w")));
    ZT_CHECK_EQ(g.value().grid_h, u32(need(e, "grid_h")));
    ZT_CHECK_EQ(g.value().grid_w, u32(need(e, "grid_w")));
    ZT_CHECK_EQ(g.value().tokens(), (g.value().grid_h / 2) * (g.value().grid_w / 2));
  }
  // a few by hand: the job sizes the product uses
  Result<PictureGrid> a = picture_grid(480, 832);
  ZT_REQUIRE_OK(a);
  ZT_CHECK_EQ(a.value().tokens(), 390u);  // 15 x 26 blocks of 2 x 2 patches
  Result<PictureGrid> b = picture_grid(432, 768);
  ZT_REQUIRE_OK(b);
  ZT_CHECK_EQ(b.value().target_h, 448u);  // 432 / 32 = 13.5, which rounds to the even 14
  ZT_CHECK_ERR(picture_grid(0, 5), Errc::InvalidArgument);
  ZT_CHECK_ERR(picture_grid(5, 0), Errc::InvalidArgument);
}

ZT_TEST(h3_vision, the_resize_is_torchs_antialiased_bicubic) {
  for (const json::Value& e : need(golden(), "resize").as_array()) {
    const std::vector<std::int64_t> in = i64s(need(e, "in")), out = i64s(need(e, "out"));
    const std::vector<float> src = floats_of(need(e, "src")), want = floats_of(need(e, "dst"));
    const std::vector<float> got = resize_bicubic_aa(src, static_cast<std::uint32_t>(in[0]), static_cast<std::uint32_t>(in[1]), static_cast<std::uint32_t>(out[0]),
                                                     static_cast<std::uint32_t>(out[1]));
    const Diff d = compare(got, want);
    std::printf("[resize %lld x %lld -> %lld x %lld] max |diff| %.3e\n", static_cast<long long>(in[0]), static_cast<long long>(in[1]), static_cast<long long>(out[0]),
                static_cast<long long>(out[1]), d.max_abs);
    ZT_CHECK(d.max_abs <= 2e-6);
  }
  // the same size is the identity, bit for bit
  const std::vector<float> plane = {0.0F, 0.25F, 0.5F, 1.0F, 0.125F, 0.75F};
  const std::vector<float> same = resize_bicubic_aa(plane, 2, 3, 2, 3);
  ZT_CHECK(same == plane);
}

ZT_TEST(h3_vision, the_patches_are_cut_in_the_engines_order) {
  const json::Value& g = need(golden(), "patchify");
  const std::vector<json::Value>& grid = need(g, "grid").as_array();
  const std::uint32_t gh = u32(grid[0]), gw = u32(grid[1]);
  const std::vector<float> frame = floats_of(need(g, "frame")), want = floats_of(need(g, "patches"));
  const std::vector<float> got = patchify_planes(frame, gh, gw);
  ZT_REQUIRE_EQ(got.size(), want.size());
  const Diff d = compare(got, want);
  std::printf("[patchify %u x %u] max |diff| %.3e\n", gh, gw, d.max_abs);
  ZT_CHECK(d.max_abs <= 1e-7);
}

ZT_TEST(h3_vision, a_picture_from_8_bit_rgb_is_what_the_engine_shows_the_tower) {
  for (const json::Value& e : need(golden(), "pictures").as_array()) {
    const std::uint32_t height = u32(need(e, "height")), width = u32(need(e, "width"));
    const std::vector<std::uint8_t> rgb = procedural_picture(height, width);
    PictureGrid grid;
    Result<std::vector<float>> patches = picture_patches(rgb, height, width, &grid);
    ZT_REQUIRE_OK(patches);
    ZT_CHECK_EQ(grid.grid_h, u32(need(e, "grid_h")));
    ZT_CHECK_EQ(grid.grid_w, u32(need(e, "grid_w")));
    const std::vector<float>& v = patches.value();
    ZT_REQUIRE_EQ(v.size(), static_cast<std::size_t>(u32(need(e, "count"))));
    double sum = 0.0, abs_sum = 0.0;
    for (float x : v) {
      sum += static_cast<double>(x);
      abs_sum += std::fabs(static_cast<double>(x));
    }
    const double want_sum = number(need(e, "sum")), want_abs = number(need(e, "abs_sum"));
    const std::size_t step = u32(need(e, "sample_step"));
    const std::vector<json::Value>& samples = need(e, "samples").as_array();
    double worst = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(v[i * step]) - number(samples[i])));
    std::printf("[picture %u x %u -> %u x %u] sum diff %.3e (of %.4g), |sum| diff %.3e, worst sample %.3e\n", height, width, grid.target_h, grid.target_w,
                std::fabs(sum - want_sum), std::fabs(want_sum), std::fabs(abs_sum - want_abs), worst);
    ZT_CHECK(std::fabs(sum - want_sum) <= 1e-5 * std::max(1.0, std::fabs(want_sum)) + 1e-3);
    ZT_CHECK(std::fabs(abs_sum - want_abs) <= 1e-5 * want_abs);
    ZT_CHECK(worst <= 3e-6);
  }
  // refusals
  const std::vector<std::uint8_t> few(10, 0);
  ZT_CHECK_ERR(picture_patches(few, 4, 4), Errc::InvalidArgument);
  ZT_CHECK_ERR(picture_patches(few, 0, 4), Errc::InvalidArgument);
}

ZT_TEST(h3_vision, the_position_embedding_is_interpolated_as_the_engine_does) {
  const SafetensorsFile weights = open_tiny();
  Result<std::vector<float>> table = ltx25::read_vector(weights, "visual.pos_embed.weight");
  ZT_REQUIRE_OK(table);
  const VisionDims dims = tiny_dims();
  for (const json::Value& e : need(golden(), "pos").as_array()) {
    const std::vector<json::Value>& grid = need(e, "grid").as_array();
    const std::uint32_t gh = u32(grid[0]), gw = u32(grid[1]);
    const std::vector<float> want = floats_of(need(e, "embeds"));
    const std::vector<float> got = interpolate_position_embeddings(table.value(), dims.grid_side(), dims.hidden, gh, gw, DType::F32);
    const Diff d = compare(got, want);
    std::printf("[pos grid %u x %u] max |diff| %.3e\n", gh, gw, d.max_abs);
    ZT_CHECK(d.max_abs <= 2e-5);
  }
  // in bfloat16 the blend is rounded step by step: every value is a bfloat16 value, and it stays within a rounding of the float32 blend
  const std::vector<float> f32 = interpolate_position_embeddings(table.value(), dims.grid_side(), dims.hidden, 4, 6, DType::F32);
  const std::vector<float> bf16 = interpolate_position_embeddings(table.value(), dims.grid_side(), dims.hidden, 4, 6, DType::BF16);
  std::size_t not_bf16 = 0;
  for (float v : bf16) not_bf16 += bf16_to_f32(f32_to_bf16(v)) != v ? std::size_t{1} : std::size_t{0};
  ZT_CHECK_EQ(not_bf16, std::size_t{0});
  ZT_CHECK(compare(bf16, f32).rel_l2 <= 2e-2);
}

ZT_TEST(h3_vision, the_rotary_angles_are_the_engines) {
  const VisionDims dims = tiny_dims();
  for (const json::Value& e : need(golden(), "rope").as_array()) {
    const std::vector<json::Value>& grid = need(e, "grid").as_array();
    const std::uint32_t gh = u32(grid[0]), gw = u32(grid[1]);
    const std::vector<float> angles = floats_of(need(e, "angles"));
    const VisionRotary got = vision_rotary(gh, gw, dims.head_dim());
    ZT_REQUIRE_EQ(got.cos.size(), angles.size());
    std::vector<float> want_cos(angles.size()), want_sin(angles.size());
    for (std::size_t i = 0; i < angles.size(); ++i) {
      want_cos[i] = std::cos(angles[i]);
      want_sin[i] = std::sin(angles[i]);
    }
    const Diff c = compare(got.cos, want_cos), s = compare(got.sin, want_sin);
    std::printf("[rope grid %u x %u] cos max |diff| %.3e, sin max |diff| %.3e\n", gh, gw, c.max_abs, s.max_abs);
    ZT_CHECK(c.max_abs <= 5e-6);
    ZT_CHECK(s.max_abs <= 5e-6);
  }
}

ZT_TEST(h3_vision, the_three_position_axes_and_the_tags_are_the_engines) {
  for (const json::Value& e : need(golden(), "mrope").as_array()) {
    const std::uint32_t seq = u32(need(e, "seq"));
    std::vector<VisualSpan> spans;
    for (const json::Value& v : need(e, "visuals").as_array()) spans.push_back({u32(need(v, "index")), u32(need(v, "rows")), u32(need(v, "cols"))});
    const std::vector<json::Value>& axes = need(e, "positions").as_array();
    ZT_REQUIRE_EQ(axes.size(), std::size_t{3});
    const std::array<std::vector<std::int64_t>, 3> got = mrope_positions(spans, seq);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const std::vector<std::int64_t> want = i64s(axes[axis]);
      ZT_REQUIRE_EQ(got[axis].size(), want.size());
      ZT_CHECK(got[axis] == want);
    }
    const std::vector<std::int64_t> want_tags = i64s(need(e, "tags"));
    const std::vector<std::uint8_t> tags = token_tags(spans, seq);
    ZT_REQUIRE_EQ(tags.size(), want_tags.size());
    bool same = true;
    for (std::size_t i = 0; i < tags.size(); ++i) same = same && static_cast<std::int64_t>(tags[i]) == want_tags[i];
    ZT_CHECK(same);
  }
}

// ----------------------------------------------------------------------------------------------------------------------- the tower on the tiny weights

ZT_TEST(h3_vision_tower, the_tiny_tower_in_float32_is_the_engines) {
  double worst = 0.0;
  for (const json::Value& entry : need(golden(), "model").as_array()) worst = std::max(worst, check_model_case(entry, DType::F32, kTinyRelL2, "float32"));
  std::printf("[tiny tower, float32] worst stage rel L2 %.3e (limit %.1e)\n", worst, kTinyRelL2);
}

ZT_TEST(h3_vision_tower, the_tiny_tower_in_bfloat16_is_within_the_rounding_of_the_engines_numbers) {
  double worst = 0.0;
  for (const json::Value& entry : need(golden(), "model").as_array()) worst = std::max(worst, check_model_case(entry, DType::BF16, kTinyBf16RelL2, "bfloat16"));
  std::printf("[tiny tower, bfloat16] worst stage rel L2 %.3e (limit %.1e)\n", worst, kTinyBf16RelL2);
}

ZT_TEST(h3_vision_tower, a_run_repeats_and_a_second_grid_follows_the_first) {
  const SafetensorsFile weights = open_tiny();
  host::Context ctx = real_context();
  Result<VisionEncoder> encoder = VisionEncoder::create(ctx, tiny_dims(), DType::F32, weights);
  ZT_REQUIRE_OK(encoder);
  const std::vector<json::Value>& cases = need(golden(), "model").as_array();
  ZT_REQUIRE(cases.size() >= 2);
  const auto run = [&](const json::Value& e) {
    const std::vector<json::Value>& grid = need(e, "grid").as_array();
    Result<VisionResult> r = encoder.value().run(floats_of(need(e, "patches")), u32(grid[0]), u32(grid[1]));
    ZT_REQUIRE_OK(r);
    return std::move(r).value();
  };
  const VisionResult first = run(cases[0]);
  const VisionResult other = run(cases[1]);  // a different grid: the scratch is made again
  const VisionResult again = run(cases[0]);
  ZT_CHECK(first.merged == again.merged);
  for (std::size_t k = 0; k < first.deepstack.size(); ++k) ZT_CHECK(first.deepstack[k] == again.deepstack[k]);
  ZT_CHECK(other.tokens != first.tokens);
  ZT_CHECK(first.seconds > 0.0);
}

ZT_TEST(h3_vision_tower, a_run_that_is_not_asked_properly_is_refused) {
  const SafetensorsFile weights = open_tiny();
  host::Context ctx = real_context();
  Result<VisionEncoder> encoder = VisionEncoder::create(ctx, tiny_dims(), DType::F32, weights);
  ZT_REQUIRE_OK(encoder);
  const json::Value& entry = need(golden(), "model").as_array()[0];
  const std::vector<float> patches = floats_of(need(entry, "patches"));  // 2 x 4 patches
  ZT_CHECK_ERR(encoder.value().run(patches, 2, 3), Errc::InvalidArgument);       // not the patches' count
  ZT_CHECK_ERR(encoder.value().run(patches, 1, 8), Errc::InvalidArgument);       // a row of single patches is not a whole number of 2 x 2 blocks
  ZT_CHECK_ERR(encoder.value().run(patches, 0, 8), Errc::InvalidArgument);
  const std::vector<float> short_patches(patches.begin(), patches.end() - 1);
  ZT_CHECK_ERR(encoder.value().run(short_patches, 2, 4), Errc::InvalidArgument);

  // a stop between blocks
  std::atomic<int> asked{0};
  const auto stop_second = [&] { return ++asked >= 2; };
  ZT_CHECK_ERR(encoder.value().run(patches, 2, 4, stop_second), Errc::Cancelled);
  ZT_CHECK(asked.load() >= 2);
  // and the encoder runs again after it
  ZT_CHECK_OK(encoder.value().run(patches, 2, 4));

  // released, it cannot run
  ZT_CHECK_OK(encoder.value().release());
  ZT_CHECK_ERR(encoder.value().run(patches, 2, 4), Errc::InvalidHandle);
}

ZT_TEST(h3_vision_tower, an_activation_or_a_checkpoint_the_tower_does_not_take_is_refused) {
  const SafetensorsFile weights = open_tiny();
  host::Context ctx = real_context();
  ZT_CHECK_ERR(VisionEncoder::create(ctx, tiny_dims(), DType::F16, weights), Errc::Unsupported);
  // dimensions the file does not have: the first tensor that does not fit is named
  VisionDims wide = tiny_dims();
  wide.ffn = 64;
  ZT_CHECK_ERR(VisionEncoder::create(ctx, wide, DType::F32, weights), Errc::InvalidArgument);
  VisionDims deep = tiny_dims();
  deep.depth = 6;
  ZT_CHECK_ERR(VisionEncoder::create(ctx, deep, DType::F32, weights), Errc::NotFound);
  VisionDims bad = tiny_dims();
  bad.hidden = 33;  // not a multiple of the heads
  ZT_CHECK_ERR(VisionEncoder::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument);
}

// ----------------------------------------------------------------------------------------------------------------------- the real tower

namespace {

std::filesystem::path real_checkpoint() {
  const std::filesystem::path root = models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  const std::filesystem::path path = root / "encoders" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
  if (!std::filesystem::is_regular_file(path)) ZT_SKIP("'" + path_to_utf8(path) + "' is not there (set ZETHUS_CKPTS_DIR)");
  return path;
}

}  // namespace

// The real tower (27 blocks of width 1152) in bfloat16 (on the card, or on the mock for a small picture) over a picture, against the engine's float32 run of the same picture (the golden tool's --real
// output, named by ZETHUS_VISION_GOLDEN): each stage's relative error is printed, the run is timed, and the picture's own preparation (the 8-bit picture to the patches) is held to
// the golden's patches.
ZT_TEST(h3_vision_real, the_real_tower_on_a_picture_in_bfloat16_against_the_engines_float32_run) {
#if defined(ZETHUS_VISION_DEVICE)
  zt::require_gpu_lease();
#endif
  const char* golden_env = std::getenv("ZETHUS_VISION_GOLDEN");
  if (golden_env == nullptr || *golden_env == '\0') ZT_SKIP("ZETHUS_VISION_GOLDEN names no golden (native/tools/h3_vision_golden.py --real OUT)");
  const std::filesystem::path checkpoint = real_checkpoint();
  Result<SafetensorsFile> golden_file = SafetensorsFile::open(std::filesystem::path(golden_env));
  ZT_REQUIRE_OK(golden_file);
  Result<SafetensorsFile> file = SafetensorsFile::open(checkpoint);
  ZT_REQUIRE_OK(file);
  Result<VisionDims> dims = read_vision_dims(checkpoint.parent_path() / "config.json", file.value());
  ZT_REQUIRE_OK(dims);

  const auto tensor = [&](const char* name) {
    Result<std::vector<float>> v = ltx25::read_vector(golden_file.value(), name);
    ZT_REQUIRE_OK(v);
    return std::move(v).value();
  };
  const std::vector<float> patches = tensor("patches");
  const auto meta = [&](const char* key) {
    const std::string* value = golden_file.value().index().find_metadata(key);
    if (value == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the real golden has no metadata '") + key + "'");
    return static_cast<std::uint32_t>(std::stoul(*value));
  };
  const std::uint32_t gh = meta("grid_h"), gw = meta("grid_w");
  ZT_REQUIRE_EQ(patches.size(), static_cast<std::size_t>(gh) * gw * kPatchValues);

  // the 8-bit picture's own preparation against the engine's patches (the golden's picture is the formula's, at the sizes in its metadata)
  const std::uint32_t pic_h = meta("height"), pic_w = meta("width");
  {
    const std::vector<std::uint8_t> rgb = procedural_picture(pic_h, pic_w);
    Result<std::vector<float>> mine = picture_patches(rgb, pic_h, pic_w);
    ZT_REQUIRE_OK(mine);
    const Diff d = compare(mine.value(), patches);
    std::printf("[real picture %u x %u] the core's patches against the engine's: max |diff| %.3e\n", pic_h, pic_w, d.max_abs);
    ZT_CHECK(d.max_abs <= 3e-6);
  }

  host::Context ctx = real_context();
  const auto opened = std::chrono::steady_clock::now();
  Result<VisionEncoder> encoder = VisionEncoder::create(ctx, dims.value(), DType::BF16, file.value());
  ZT_REQUIRE_OK(encoder);
  std::printf("[real tower] loaded onto the card in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - opened).count());
  double best = 1e30;
  Result<VisionResult> result = encoder.value().run(patches, gh, gw, {}, true);
  ZT_REQUIRE_OK(result);
  for (int again = 0; again < 2; ++again) {
    Result<VisionResult> timed = encoder.value().run(patches, gh, gw);
    ZT_REQUIRE_OK(timed);
    best = std::min(best, timed.value().seconds);
  }
  std::printf("[real tower] %u patches, %u tokens: first run %.2f s (host share %.2f s), best of the next two %.2f s\n", gh * gw, result.value().tokens, result.value().seconds,
              result.value().host_seconds, best);

  double worst = 0.0;
  const auto judge = [&](const char* name, const std::vector<float>& got, const char* key) {
    const Diff d = compare(got, tensor(key));
    std::printf("[real tower, bfloat16] %-12s rel L2 %.3e  max |diff| %.3e  (peak %.3g)\n", name, d.rel_l2, d.max_abs, d.peak);
    worst = std::max(worst, d.rel_l2);
    ZT_CHECK(d.rel_l2 <= kRealBf16RelL2);
  };
  const auto stage = [&](const std::string& name) -> const std::vector<float>& {
    for (const ltx25::BlockStage& s : result.value().stages) {
      if (s.name == name) return s.values;
    }
    zt::fatal(__FILE__, __LINE__, "the run captured no stage '" + name + "'");
  };
  judge("embed", stage("embed"), "embed");
  judge("block0", stage("block0"), "block0");
  const std::string last = "block" + std::to_string(dims.value().depth - 1);
  judge(last.c_str(), stage(last), last.c_str());
  for (std::size_t k = 0; k < result.value().deepstack.size(); ++k) judge(("deepstack" + std::to_string(k)).c_str(), result.value().deepstack[k], ("deepstack" + std::to_string(k)).c_str());
  judge("merged", result.value().merged, "merged");
  std::printf("[real tower, bfloat16] worst stage rel L2 %.3e (limit %.1e)\n", worst, kRealBf16RelL2);

  // the engine's own bfloat16 run, when it is there: the same numbers the worker's encoder made in the type it runs in
  if (const char* bf16_env = std::getenv("ZETHUS_VISION_GOLDEN_BF16"); bf16_env != nullptr && *bf16_env != '\0') {
    Result<SafetensorsFile> bf16_file = SafetensorsFile::open(std::filesystem::path(bf16_env));
    ZT_REQUIRE_OK(bf16_file);
    const auto engine_bf16 = [&](const char* key) {
      Result<std::vector<float>> v = ltx25::read_vector(bf16_file.value(), key);
      ZT_REQUIRE_OK(v);
      return std::move(v).value();
    };
    const auto against = [&](const char* name, const std::vector<float>& got, const char* key) {
      const Diff d = compare(got, engine_bf16(key));
      std::printf("[real tower, core bfloat16 against the engine's bfloat16] %-12s rel L2 %.3e  max |diff| %.3e\n", name, d.rel_l2, d.max_abs);
      ZT_CHECK(d.rel_l2 <= kRealBf16RelL2);
    };
    against("block0", stage("block0"), "block0");
    against(last.c_str(), stage(last), last.c_str());
    for (std::size_t k = 0; k < result.value().deepstack.size(); ++k) against(("deepstack" + std::to_string(k)).c_str(), result.value().deepstack[k], ("deepstack" + std::to_string(k)).c_str());
    against("merged", result.value().merged, "merged");
  }
}
