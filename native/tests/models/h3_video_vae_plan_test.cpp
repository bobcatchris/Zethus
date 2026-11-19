// The geometry of the MiniMax H3 video VAE's decode (native/core/h3_video_vae_plan), judged against the engine's own run.
//
// native/tests/data/h3_video_vae_plan_golden.json is what native/tools/h3_video_vae_plan_golden.py recorded from the engine's real
// `_split_tiles`, `_decode` (driven by a decoder that paints each pixel with the latent frame it came from), `_decode_clip` (driven by a decoder
// that paints each tile with a known function), RoPE module and `group_qkv_rows`. Nothing here needs a checkpoint, a backend or torch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/json.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3::vae;

// A check with a sentence that says which case failed (the harness's own macros carry only the expression).
#define CHECK_THAT(cond, text)                                                                       \
  do {                                                                                              \
    if (!(cond)) ::zt::record_failure(__FILE__, __LINE__, std::string(#cond) + " -- " + (text));    \
  } while (0)
#define REQUIRE_THAT(cond, text)                                                                     \
  do {                                                                                              \
    if (!(cond)) ::zt::fatal(__FILE__, __LINE__, std::string(#cond) + " -- " + (text));             \
  } while (0)

json::Value load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_video_vae_plan_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* schema = parsed.value().find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_video_vae_plan_golden/1"));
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
  std::vector<std::uint32_t> out;
  for (const json::Value& item : v.as_array()) out.push_back(u32(item));
  return out;
}

std::vector<double> doubles(const json::Value& v) {
  std::vector<double> out;
  for (const json::Value& item : v.as_array()) out.push_back(number(item));
  return out;
}

bool near(double got, double want, double tolerance) { return std::fabs(got - want) <= tolerance * std::max(1.0, std::fabs(want)); }

// ------------------------------------------------------------------------------------------------------------------ tiles

ZT_TEST(h3_video_vae_plan, tile_layouts_are_the_engines) {
  const json::Value golden = load_golden();
  const auto& cases = need(golden, "tiles").as_array();
  ZT_REQUIRE(cases.size() >= 10);
  for (const json::Value& c : cases) {
    const std::string what = "length " + std::to_string(u32(need(c, "length"))) + " tile " + std::to_string(u32(need(c, "tile")));
    Result<TileSplit> split = split_tiles(u32(need(c, "length")), u32(need(c, "tile")), u32(need(c, "overlap")));
    ZT_REQUIRE_OK(split);
    CHECK_THAT(split.value().starts == u32s(need(c, "starts")), what + ": starts");
    CHECK_THAT(split.value().sizes == u32s(need(c, "sizes")), what + ": sizes");
    CHECK_THAT(split.value().overlaps == u32s(need(c, "overlaps")), what + ": overlaps");
    // whatever the engine says, a layout of whole latent cells covers the axis exactly and every boundary stays on the latent grid (the decode only
    // ever asks for whole cells; a length that is not one gets tiles that run past it, in the engine as here)
    const TileSplit& s = split.value();
    if (u32(need(c, "length")) % kSpatialRatio == 0U) ZT_CHECK_EQ(s.starts.back() + s.sizes.back(), u32(need(c, "length")));
    for (const std::uint32_t start : s.starts) ZT_CHECK_EQ(start % kSpatialRatio, 0U);
  }
}

ZT_TEST(h3_video_vae_plan, tile_layouts_refuse_what_the_engine_would_never_finish) {
  ZT_CHECK_ERR(split_tiles(0, 256, 64), Errc::InvalidArgument);
  ZT_CHECK_ERR(split_tiles(512, 0, 64), Errc::InvalidArgument);
  ZT_CHECK_ERR(split_tiles(512, 256, 64, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR_MSG(split_tiles(512, 256, 256), Errc::InvalidArgument, "below the tile");
  ZT_CHECK_ERR(split_tiles(512, 256, 300), Errc::InvalidArgument);
  // a tile as long as the axis is one tile, whatever the overlap says
  Result<TileSplit> single = split_tiles(200, 256, 512);
  ZT_REQUIRE_OK(single);
  ZT_CHECK_EQ(single.value().starts.size(), 1U);
  ZT_CHECK(single.value().overlaps.empty());
}

// ------------------------------------------------------------------------------------------------------------------ windows

ClipConfig config_of(const json::Value& c) {
  ClipConfig config;
  config.clip_length = u32(need(c, "clip_length"));
  config.token_drop = u32(need(c, "token_drop"));
  return config;
}

std::string describe(const json::Value& c) {
  return "clip " + std::to_string(u32(need(c, "clip_length"))) + " drop " + std::to_string(u32(need(c, "token_drop"))) + " latents " +
         std::to_string(u32(need(c, "latents")));
}

ZT_TEST(h3_video_vae_plan, the_windows_and_frame_counts_are_the_ones_the_engine_asked_for) {
  const json::Value golden = load_golden();
  const auto& cases = need(golden, "temporal").as_array();
  ZT_REQUIRE(cases.size() >= 50);
  for (const json::Value& c : cases) {
    const std::string what = describe(c);
    const std::uint32_t latents = u32(need(c, "latents"));
    Result<TemporalPlan> plan = make_temporal_plan(latents, config_of(c));
    ZT_REQUIRE_OK(plan);
    const TemporalPlan& p = plan.value();
    CHECK_THAT(p.frame_pre_padding == u32(need(c, "frame_pre_padding")), what + ": frame_pre_padding");
    CHECK_THAT(p.tokens_chunk_size == u32(need(c, "tokens_chunk_size")), what + ": tokens_chunk_size");
    CHECK_THAT(p.token_overlap == u32(need(c, "token_overlap")), what + ": token_overlap");
    CHECK_THAT(p.frame_overlap == u32(need(c, "frame_overlap")), what + ": frame_overlap");
    CHECK_THAT(p.output_frames == u32(need(c, "output_frames")), what + ": output_frames");
    const auto& windows = need(c, "windows").as_array();
    REQUIRE_THAT(p.windows.size() == windows.size(), what + ": window count");
    for (std::size_t i = 0; i < windows.size(); ++i) {
      const std::vector<double> want = doubles(windows[i]);
      REQUIRE_THAT(p.windows[i].count == want.size(), what + ": window length");
      ZT_REQUIRE(p.windows[i].first + p.windows[i].count <= p.padded_latents());
      for (std::uint32_t k = 0; k < p.windows[i].count; ++k) {
        // the engine's padding repeats the last latent frame, so padded frame j holds latent min(j, latents - 1)
        const std::uint32_t source = std::min(p.windows[i].first + k, latents - 1U);
        CHECK_THAT(static_cast<double>(source) == want[k], what + ": window " + std::to_string(i) + " latent " + std::to_string(k));
      }
    }
  }
}

// A window as the engine's stand-in decoder paints it: pixel frame p holds (the latent frame p / 4) + (p % 4) / 8, in 1 x 1 pixels.
Pixels paint_window(const TemporalPlan& plan, std::size_t window) {
  Pixels out;
  out.frames = plan.windows[window].count * kTemporalRatio;
  out.height = 1;
  out.width = 1;
  for (std::uint32_t p = 0; p < out.frames; ++p) {
    const std::uint32_t latent = std::min(plan.windows[window].first + p / kTemporalRatio, plan.latents - 1U);
    const float v = static_cast<float>(latent) + static_cast<float>(p % kTemporalRatio) / 8.0F;
    for (std::uint32_t c = 0; c < kPixelChannels; ++c) out.data.push_back(v);
  }
  return out;
}

ZT_TEST(h3_video_vae_plan, the_assembled_clip_is_the_engines_frame_for_frame) {
  const json::Value golden = load_golden();
  for (const json::Value& c : need(golden, "temporal").as_array()) {
    const std::string what = describe(c);
    Result<TemporalPlan> plan = make_temporal_plan(u32(need(c, "latents")), config_of(c));
    ZT_REQUIRE_OK(plan);
    std::vector<float> got;
    std::size_t blocks = 0;
    TemporalAssembler assembler(plan.value(), kTemporalRatio, [&](const Pixels& block) -> Status {
      ++blocks;
      for (std::uint32_t f = 0; f < block.frames; ++f) got.push_back(block.data[block.index(f, 0, 0)]);
      for (std::size_t i = 0; i < block.data.size(); i += 3) {
        if (block.data[i] != block.data[i + 1] || block.data[i] != block.data[i + 2]) return make_error(Errc::Internal, "the channels of a pixel differ");
      }
      return Status{};
    });
    for (std::size_t w = 0; w < plan.value().windows.size(); ++w) ZT_REQUIRE_OK(assembler.push(static_cast<std::uint32_t>(w), paint_window(plan.value(), w)));
    ZT_REQUIRE_OK(assembler.finish());
    const std::vector<double> want = doubles(need(c, "frames"));
    REQUIRE_THAT(got.size() == want.size(), what + ": frames written " + std::to_string(got.size()) + " of " + std::to_string(want.size()));
    for (std::size_t i = 0; i < want.size(); ++i) {
      CHECK_THAT(near(got[i], want[i], 1e-6), what + ": frame " + std::to_string(i) + " is " + std::to_string(got[i]) + ", the engine wrote " + std::to_string(want[i]));
    }
    ZT_CHECK(blocks >= 1);
  }
}

ZT_TEST(h3_video_vae_plan, the_assembler_refuses_a_window_out_of_order_or_the_wrong_size) {
  Result<TemporalPlan> plan = make_temporal_plan(13);  // 3 windows
  ZT_REQUIRE_OK(plan);
  ZT_REQUIRE_EQ(plan.value().windows.size(), 3U);
  TemporalAssembler assembler(plan.value(), kTemporalRatio, [](const Pixels&) -> Status { return Status{}; });
  ZT_CHECK_ERR_MSG(assembler.push(1, paint_window(plan.value(), 1)), Errc::InvalidArgument, "was due");
  ZT_CHECK_ERR_MSG(assembler.push(0, Pixels{}), Errc::InvalidArgument, "frames");
  Pixels short_window = paint_window(plan.value(), 0);
  short_window.frames -= 1;
  short_window.data.resize(static_cast<std::size_t>(short_window.frames) * kPixelChannels);
  ZT_CHECK_ERR_MSG(assembler.push(0, short_window), Errc::InvalidArgument, "were due");
  ZT_REQUIRE_OK(assembler.push(0, paint_window(plan.value(), 0)));
  ZT_CHECK_ERR_MSG(assembler.finish(), Errc::InvalidArgument, "windows pushed");
  // a sink that fails stops the clip with its own error
  TemporalAssembler failing(plan.value(), kTemporalRatio, [](const Pixels&) -> Status { return make_error(Errc::Io, "disk full"); });
  ZT_CHECK_ERR_MSG(failing.push(0, paint_window(plan.value(), 0)), Errc::Io, "disk full");
}

ZT_TEST(h3_video_vae_plan, a_plan_refuses_what_it_does_not_model) {
  ZT_CHECK_ERR(make_temporal_plan(0), Errc::InvalidArgument);
  ClipConfig zero_ratio;
  zero_ratio.temporal_ratio = 0;
  ZT_CHECK_ERR(make_temporal_plan(5, zero_ratio), Errc::InvalidArgument);
  ClipConfig whole_chunk_dropped;
  whole_chunk_dropped.token_drop = 5;  // the chunk of a 17-frame clip is 5 latent frames
  ZT_CHECK_ERR_MSG(make_temporal_plan(5, whole_chunk_dropped), Errc::Unsupported, "not below the chunk");
  // the release: 52 latent frames are 175 pixel frames in 10 windows of 7 latent frames at a stride of 5
  Result<TemporalPlan> release = make_temporal_plan(52);
  ZT_REQUIRE_OK(release);
  ZT_CHECK_EQ(release.value().output_frames, 175U);
  ZT_CHECK_EQ(release.value().windows.size(), 10U);
  ZT_CHECK_EQ(release.value().windows[9].first, 45U);
  ZT_CHECK_EQ(release.value().windows[9].count, 7U);
}

// ------------------------------------------------------------------------------------------------------------------ tiles stitched

// Tile k of the golden's stand-in decoder: k * 100 + c * 10 + f * 0.5 + y * 0.01 + x * 0.0001, each operation in float32 as the engine's is.
Pixels paint_tile(std::size_t k, std::uint32_t frames, std::uint32_t height, std::uint32_t width) {
  Pixels out;
  out.frames = frames;
  out.height = height;
  out.width = width;
  out.data.resize(static_cast<std::size_t>(frames) * height * width * kPixelChannels);
  const float f_step = 0.5F, y_step = static_cast<float>(0.01), x_step = static_cast<float>(0.0001);
  for (std::uint32_t f = 0; f < frames; ++f) {
    for (std::uint32_t y = 0; y < height; ++y) {
      for (std::uint32_t x = 0; x < width; ++x) {
        for (std::uint32_t c = 0; c < kPixelChannels; ++c) {
          const float base = static_cast<float>(static_cast<double>(k) * 100.0 + static_cast<double>(c) * 10.0);
          float v = base + static_cast<float>(f) * f_step;
          v = v + static_cast<float>(y) * y_step;
          v = v + static_cast<float>(x) * x_step;
          out.data[out.index(f, y, x) + c] = v;
        }
      }
    }
  }
  return out;
}

ZT_TEST(h3_video_vae_plan, stitched_tiles_are_the_engines_canvas) {
  const json::Value golden = load_golden();
  const auto& cases = need(golden, "stitch").as_array();
  ZT_REQUIRE(cases.size() >= 5);
  for (const json::Value& c : cases) {
    const std::uint32_t height = u32(need(c, "height")), width = u32(need(c, "width")), frames = u32(need(c, "frames"));
    const std::string what = std::to_string(height) + "x" + std::to_string(width);
    Result<TileSplit> rows = split_tiles(height, kTileEdge, kTileMinOverlap);
    Result<TileSplit> cols = split_tiles(width, kTileEdge, kTileMinOverlap);
    ZT_REQUIRE_OK(rows);
    ZT_REQUIRE_OK(cols);
    std::vector<Pixels> tiles;
    for (std::size_t i = 0; i < rows.value().starts.size(); ++i) {
      for (std::size_t j = 0; j < cols.value().starts.size(); ++j) tiles.push_back(paint_tile(tiles.size(), frames, rows.value().sizes[i], cols.value().sizes[j]));
    }
    Result<Pixels> canvas = stitch_tiles(tiles, rows.value(), cols.value());
    ZT_REQUIRE_OK(canvas);
    const Pixels& px = canvas.value();
    REQUIRE_THAT(px.height == height && px.width == width && px.frames == frames, what + ": canvas shape");
    double sum = 0.0;
    for (const float v : px.data) sum += static_cast<double>(v);
    CHECK_THAT(near(sum, number(need(c, "sum")), 2e-6), what + ": sum " + std::to_string(sum) + " vs " + std::to_string(number(need(c, "sum"))));
    for (const json::Value& s : need(c, "samples").as_array()) {
      const auto& item = s.as_array();
      const std::uint32_t f = u32(item[0]), y = u32(item[1]), x = u32(item[2]), channel = u32(item[3]);
      const double want = number(item[4]);
      const double got = static_cast<double>(px.data[px.index(f, y, x) + channel]);
      CHECK_THAT(near(got, want, 3e-6), what + ": pixel f" + std::to_string(f) + " y" + std::to_string(y) + " x" + std::to_string(x) + " c" + std::to_string(channel) +
                                              " is " + std::to_string(got) + ", the engine made " + std::to_string(want));
    }
  }
}

ZT_TEST(h3_video_vae_plan, stitching_refuses_a_layout_the_tiles_do_not_fit) {
  Result<TileSplit> rows = split_tiles(480, kTileEdge, kTileMinOverlap);
  Result<TileSplit> cols = split_tiles(832, kTileEdge, kTileMinOverlap);
  ZT_REQUIRE_OK(rows);
  ZT_REQUIRE_OK(cols);
  std::vector<Pixels> too_few;
  ZT_CHECK_ERR_MSG(stitch_tiles(too_few, rows.value(), cols.value()), Errc::InvalidArgument, "tiles for");
  std::vector<Pixels> wrong;
  for (std::size_t k = 0; k < 12; ++k) wrong.push_back(paint_tile(k, 1, 256, k == 5 ? 128 : 256));
  ZT_CHECK_ERR_MSG(stitch_tiles(wrong, rows.value(), cols.value()), Errc::InvalidArgument, "tile 1,1");
  TileSplit broken = rows.value();
  broken.overlaps.pop_back();
  ZT_CHECK_ERR_MSG(stitch_tiles(wrong, broken, cols.value()), Errc::InvalidArgument, "malformed");
}

// ------------------------------------------------------------------------------------------------------------------ ViT inputs

ZT_TEST(h3_video_vae_plan, rope_angles_are_the_decoders_own) {
  const json::Value golden = load_golden();
  for (const json::Value& c : need(golden, "rope").as_array()) {
    const std::uint32_t frames = u32(need(c, "frames")), rows = u32(need(c, "rows")), cols = u32(need(c, "cols"));
    const std::string what = std::to_string(frames) + "x" + std::to_string(rows) + "x" + std::to_string(cols);
    Result<RopeAngles> angles = rope_angles(frames, rows, cols);
    ZT_REQUIRE_OK(angles);
    const RopeAngles& a = angles.value();
    ZT_REQUIRE_EQ(a.tokens, u32(need(c, "tokens")));
    ZT_REQUIRE_EQ(a.pairs, 24U);
    const std::vector<std::uint32_t> pick = u32s(need(c, "picked"));
    const std::vector<double> cos_want = doubles(need(c, "cos")), sin_want = doubles(need(c, "sin"));
    ZT_REQUIRE_EQ(cos_want.size(), pick.size() * 24U);
    for (std::size_t n = 0; n < pick.size(); ++n) {
      for (std::uint32_t k = 0; k < 24; ++k) {
        const std::size_t at = static_cast<std::size_t>(pick[n]) * 24U + k;
        CHECK_THAT(near(static_cast<double>(a.cos[at]), cos_want[n * 24U + k], 2e-6),
                     what + ": cos of token " + std::to_string(pick[n]) + " angle " + std::to_string(k));
        CHECK_THAT(near(static_cast<double>(a.sin[at]), sin_want[n * 24U + k], 2e-6),
                     what + ": sin of token " + std::to_string(pick[n]) + " angle " + std::to_string(k));
      }
    }
  }
  ZT_CHECK_ERR(rope_angles(0, 4, 4), Errc::InvalidArgument);
  ZT_CHECK_ERR(rope_angles(1, 4, 4, 1.0F), Errc::InvalidArgument);
}

ZT_TEST(h3_video_vae_plan, the_qkv_rows_are_regrouped_as_the_engine_does) {
  const json::Value golden = load_golden();
  const auto& cases = need(golden, "qkv").as_array();
  ZT_REQUIRE(cases.size() >= 3);
  for (const json::Value& c : cases) {
    const std::uint32_t heads = u32(need(c, "heads")), head_dim = u32(need(c, "head_dim"));
    CHECK_THAT(qkv_row_source(heads, head_dim) == u32s(need(c, "source")), std::to_string(heads) + " heads of " + std::to_string(head_dim));
  }
}

}  // namespace
