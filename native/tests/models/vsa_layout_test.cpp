// The VSA tile layout of FastH3 (Z-148), the native port of the engine's vsa/tiling.py, judged against the engine's own output.
//
// native/tests/data/vsa_layout_golden.json is what native/tools/vsa_layout_golden.py recorded from the engine: the permutation of the
// packed rows into tiles as a SHA-256 of its int32 slots (and as the arrays themselves for the small cases), the real rows of every tile
// and block, the regions and their budgets, a table of keep counts, the refusals, and the layouts of the first/last-frame jobs of
// h3_layout_golden built from the dense spans and the target grid the engine's packed sequence gives. Nothing here needs a checkpoint,
// a backend or torch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/core/h3_layout.hpp"
#include "zethus/core/vsa_layout.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::vsa;

json::Value load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "vsa_layout_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* schema = parsed.value().find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.vsa_layout_golden/1"));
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

std::int32_t i32(const json::Value& v) {
  ZT_REQUIRE(v.is_number());
  return static_cast<std::int32_t>(v.as_number().f64);
}

std::string digest_of(const std::vector<std::int32_t>& values) {
  Sha256 hash;
  hash.update(values.data(), values.size() * sizeof(std::int32_t));
  return digest_hex(hash.finish());
}

struct Inputs {
  std::uint32_t seq_len{0};
  std::vector<RowSpan> dense;
  std::vector<VideoRegion> regions;
  std::uint32_t tile{0};
  double sparsity{0.0};
  double ref_keep{0.0};
};

Inputs inputs_of(const json::Value& entry) {
  Inputs in;
  in.seq_len = u32(need(entry, "seq_len"));
  for (const json::Value& span : need(entry, "dense_spans").as_array()) {
    in.dense.push_back({u32(span.as_array()[0]), u32(span.as_array()[1])});
  }
  for (const json::Value& region : need(entry, "regions").as_array()) {
    const std::vector<json::Value>& grid = need(region, "grid").as_array();
    ZT_REQUIRE_EQ(grid.size(), static_cast<std::size_t>(3));
    in.regions.push_back({u32(need(region, "start")), u32(grid[0]), u32(grid[1]), u32(grid[2])});
  }
  in.tile = u32(need(entry, "tile"));
  in.sparsity = number(need(entry, "sparsity"));
  in.ref_keep = number(need(entry, "ref_keep_rate"));
  return in;
}

Result<TileLayout> build(const Inputs& in) {
  return build_tile_layout(in.seq_len, in.dense, in.regions, in.tile, in.sparsity, in.ref_keep);
}

std::vector<std::int32_t> ints_of(const json::Value& array) {
  std::vector<std::int32_t> out;
  for (const json::Value& v : array.as_array()) out.push_back(i32(v));
  return out;
}

// What holds of every layout whatever the engine says: the real slots are the rows 0..seq_len-1 each once, a tile's real rows come before
// its padding, and the counts add up.
void check_invariants(const TileLayout& l, const std::string& what) {
  ZT_CHECK_EQ(l.perm.size(), l.num_slots());
  ZT_CHECK_EQ(l.valid_count.size(), static_cast<std::size_t>(l.n_tiles()));
  ZT_CHECK_EQ(l.block_valid.size(), static_cast<std::size_t>(l.n_blocks()));
  std::vector<std::uint8_t> seen(l.seq_len, 0);
  std::uint64_t real = 0;
  for (std::size_t tile = 0; tile < l.valid_count.size(); ++tile) {
    bool padding = false;
    for (std::uint32_t slot = 0; slot < l.tile; ++slot) {
      const std::int32_t row = l.perm[tile * l.tile + slot];
      if (row < 0) {
        padding = true;
        continue;
      }
      if (padding || static_cast<std::uint32_t>(row) >= l.seq_len || seen[static_cast<std::size_t>(row)]++ != 0) {
        zt::record_failure(__FILE__, __LINE__, strf("%s: tile %zu slot %u holds row %d (a real row after padding, out of range or twice)", what.c_str(),
                                                    tile, slot, row));
        return;
      }
      ++real;
    }
  }
  ZT_CHECK_EQ(real, static_cast<std::uint64_t>(l.seq_len));
  std::uint64_t from_tiles = 0, from_blocks = 0;
  for (std::int32_t v : l.valid_count) from_tiles += static_cast<std::uint64_t>(v);
  for (std::int32_t v : l.block_valid) from_blocks += static_cast<std::uint64_t>(v);
  ZT_CHECK_EQ(from_tiles, static_cast<std::uint64_t>(l.seq_len));
  ZT_CHECK_EQ(from_blocks, static_cast<std::uint64_t>(l.seq_len));
  // the regions follow the prefix, contiguously
  std::uint32_t cursor = l.n_prefix_tiles;
  for (const Region& r : l.regions) {
    ZT_CHECK_EQ(r.start, cursor);
    ZT_CHECK(r.stop > r.start);
    ZT_CHECK(r.keep >= 1 && r.keep <= r.stop - r.start);
    cursor = r.stop;
  }
  ZT_CHECK_EQ(cursor, l.n_tiles());
}

void compare(const TileLayout& l, const json::Value& want, const std::string& what) {
  check_invariants(l, what);
  ZT_CHECK_EQ(l.n_prefix_tiles, u32(need(want, "n_prefix_tiles")));
  ZT_CHECK_EQ(l.n_tiles(), u32(need(want, "n_tiles")));
  ZT_CHECK_EQ(l.n_blocks(), u32(need(want, "n_blocks")));
  ZT_CHECK_EQ(l.num_slots(), static_cast<std::uint64_t>(need(want, "num_slots").as_number().u64));
  ZT_CHECK_EQ(l.keep_total(), u32(need(want, "keep_total")));
  const std::vector<json::Value>& regions = need(want, "regions").as_array();
  ZT_REQUIRE_EQ(l.regions.size(), regions.size());
  for (std::size_t i = 0; i < regions.size(); ++i) {
    if (l.regions[i].start != u32(need(regions[i], "start")) || l.regions[i].stop != u32(need(regions[i], "stop")) ||
        l.regions[i].keep != u32(need(regions[i], "keep"))) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: region %zu is tiles [%u, %u) keeping %u, the engine's is [%u, %u) keeping %u", what.c_str(), i,
                                                  l.regions[i].start, l.regions[i].stop, l.regions[i].keep, u32(need(regions[i], "start")),
                                                  u32(need(regions[i], "stop")), u32(need(regions[i], "keep"))));
    }
  }

  const bool perm_ok = digest_of(l.perm) == need(want, "perm_sha256").as_string();
  ZT_CHECK_EQ(digest_of(l.valid_count), need(want, "valid_count_sha256").as_string());
  ZT_CHECK_EQ(digest_of(l.block_valid), need(want, "block_valid_sha256").as_string());
  if (!perm_ok) {
    std::string report = "the digests differ";
    if (const json::Value* arrays = want.find("perm")) {
      const std::vector<std::int32_t> theirs = ints_of(*arrays);
      for (std::size_t slot = 0; slot < std::min(theirs.size(), l.perm.size()); ++slot) {
        if (theirs[slot] != l.perm[slot]) {
          report = strf("first difference at slot %zu (tile %zu): ours %d, the engine's %d", slot, slot / l.tile, l.perm[slot], theirs[slot]);
          break;
        }
      }
    }
    zt::record_failure(__FILE__, __LINE__, what + ": the permutation is not the engine's: " + report);
  }
  if (const json::Value* arrays = want.find("perm")) {
    ZT_CHECK(ints_of(*arrays) == l.perm);
    ZT_CHECK(ints_of(need(want, "valid_count")) == l.valid_count);
    ZT_CHECK(ints_of(need(want, "block_valid")) == l.block_valid);
  }
}

h3::LayoutSpec spec_of(const json::Value& params) {
  h3::LayoutSpec spec;
  const json::Value& grid = need(params, "grid_frames_height_width");
  ZT_REQUIRE(grid.is_array() && grid.as_array().size() == 3);
  spec.latent_frames = u32(grid.as_array()[0]);
  spec.latent_height = u32(grid.as_array()[1]);
  spec.latent_width = u32(grid.as_array()[2]);
  for (const json::Value& run : need(params, "text_tag_runs").as_array()) {
    const std::uint32_t tag = u32(run.as_array()[0]), count = u32(run.as_array()[1]);
    spec.text_tags.insert(spec.text_tags.end(), count, static_cast<std::uint8_t>(tag));
  }
  spec.audio_latents = u32(need(params, "audio_latents"));
  spec.video_time_scale = 24.0 / number(need(params, "fps"));
  spec.audio_time_offset = number(need(params, "audio_time_offset"));
  for (const json::Value& entry : need(params, "keyframes").as_array()) {
    h3::Keyframe k;
    const std::string& anchor = need(entry, "anchor").as_string();
    ZT_REQUIRE(anchor == "first" || anchor == "last" || anchor == "frame");
    k.anchor = anchor == "first" ? h3::Anchor::First : anchor == "last" ? h3::Anchor::Last : h3::Anchor::Frame;
    k.latent_frames = u32(need(entry, "latent_frames"));
    const json::Value& index = need(entry, "frame_index");
    if (index.is_number()) k.frame_index = static_cast<std::int32_t>(index.as_number().u64);
    const json::Value& timestep = need(entry, "timestep");
    if (timestep.is_number()) k.timestep = number(timestep);
    spec.keyframes.push_back(k);
  }
  return spec;
}

}  // namespace

ZT_TEST(vsa_layout, keep_counts_follow_the_float64_ceil) {
  const json::Value golden = load_golden();
  std::size_t checked = 0;
  for (const json::Value& row : need(golden, "keep_counts").as_array()) {
    const double sparsity = number(need(row, "sparsity"));
    const std::vector<json::Value>& counts = need(row, "counts").as_array();
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const std::uint32_t tiles = static_cast<std::uint32_t>(i + 1);
      if (keep_count(sparsity, tiles) != u32(counts[i])) {
        zt::record_failure(__FILE__, __LINE__, strf("keep_count(%g, %u) is %u, the engine's is %u", sparsity, tiles, keep_count(sparsity, tiles),
                                                    u32(counts[i])));
      }
      ++checked;
    }
  }
  ZT_CHECK(checked >= 500);
  // the shape of FastH3's budget: a tenth of the tiles rounded up, never fewer than one
  ZT_CHECK_EQ(keep_count(0.9, 144), 15U);
  ZT_CHECK_EQ(keep_count(0.9, 40), 4U);
  ZT_CHECK_EQ(keep_count(0.9, 1), 1U);
}

ZT_TEST(vsa_layout, the_permutation_is_the_engines_to_the_last_slot) {
  const json::Value golden = load_golden();
  std::size_t with_arrays = 0;
  for (const json::Value& entry : need(golden, "cases").as_array()) {
    const std::string what = need(entry, "name").as_string();
    const Inputs in = inputs_of(entry);
    Result<TileLayout> layout = build(in);
    ZT_REQUIRE_OK(layout);
    compare(layout.value(), need(entry, "expect"), what);
    if (need(entry, "expect").find("perm") != nullptr) ++with_arrays;
  }
  ZT_CHECK(with_arrays >= 5);
}

ZT_TEST(vsa_layout, what_the_engine_refuses_is_refused) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& errors = need(golden, "errors").as_array();
  ZT_CHECK(errors.size() >= 3);
  for (const json::Value& entry : errors) {
    const std::string what = need(entry, "name").as_string();
    Result<TileLayout> layout = build(inputs_of(entry));
    ZT_CHECK(!layout.ok());
    if (!layout.ok()) {
      ZT_CHECK(layout.error().code == Errc::InvalidArgument);
      ZT_CHECK(!layout.error().message.empty());
    }
  }
}

// The layout of a first/last-frame job: the dense spans and the target grid of the native packed sequence, via job_spans, are the ones
// the engine's packed sequence gives VsaPolicy.begin_forward, and the layout built from them is the engine's.
ZT_TEST(vsa_layout, a_jobs_spans_are_what_begin_forward_reads_and_its_layout_follows) {
  const json::Value golden = load_golden();
  const std::vector<json::Value>& jobs = need(golden, "jobs").as_array();
  ZT_CHECK(jobs.size() >= 10);
  for (const json::Value& job : jobs) {
    const std::string what = strf("%s (tile %u)", need(job, "name").as_string().c_str(), u32(need(job, "tile")));
    const h3::LayoutSpec spec = spec_of(need(job, "params"));
    Result<h3::PackedLayout> packed = h3::build_packed_layout(spec);
    ZT_REQUIRE_OK(packed);
    const h3::VedaLayout veda = h3::build_veda_layout(spec, packed.value());
    const JobSpans spans = job_spans(packed.value(), veda);

    const json::Value& engine = need(job, "engine");
    ZT_CHECK_EQ(packed.value().tokens, u32(need(engine, "sequence_length")));
    const std::vector<json::Value>& dense = need(engine, "dense_spans").as_array();
    ZT_REQUIRE_EQ(spans.dense.size(), dense.size());
    for (std::size_t i = 0; i < dense.size(); ++i) {
      if (spans.dense[i].start != u32(dense[i].as_array()[0]) || spans.dense[i].stop != u32(dense[i].as_array()[1])) {
        zt::record_failure(__FILE__, __LINE__, strf("%s: dense span %zu is [%u, %u), the engine's is [%u, %u)", what.c_str(), i, spans.dense[i].start,
                                                    spans.dense[i].stop, u32(dense[i].as_array()[0]), u32(dense[i].as_array()[1])));
      }
    }
    const std::vector<json::Value>& target = need(engine, "target").as_array();
    ZT_REQUIRE_EQ(spans.regions.size(), static_cast<std::size_t>(1));
    ZT_CHECK_EQ(spans.regions[0].start, u32(target[0]));
    ZT_CHECK_EQ(spans.regions[0].frames, u32(target[1]));
    ZT_CHECK_EQ(spans.regions[0].height, u32(target[2]));
    ZT_CHECK_EQ(spans.regions[0].width, u32(target[3]));

    Result<TileLayout> layout = build_tile_layout(packed.value().tokens, spans.dense, spans.regions, u32(need(job, "tile")),
                                                  number(need(job, "sparsity")), number(need(job, "ref_keep_rate")));
    ZT_REQUIRE_OK(layout);
    compare(layout.value(), need(job, "expect"), what);
  }
}

// A layout small enough to write down: three text rows, then a 2 x 3 x 5 grid in 64-row tiles (boxes of 4 x 4 x 4: two of them, the second
// holding only the last column of the grid), half the tiles kept.
ZT_TEST(vsa_layout, a_small_layout_by_hand) {
  const std::vector<RowSpan> dense = {{0, 3}};
  const std::vector<VideoRegion> regions = {{3, 2, 3, 5}};
  Result<TileLayout> built = build_tile_layout(33, dense, regions, 64, 0.5, 0.1);
  ZT_REQUIRE_OK(built);
  const TileLayout& l = built.value();
  check_invariants(l, "by hand");
  ZT_CHECK_EQ(l.n_prefix_tiles, 1U);
  ZT_CHECK_EQ(l.n_tiles(), 3U);
  ZT_CHECK_EQ(l.blocks_per_tile(), 1U);
  ZT_CHECK_EQ(l.valid_count[0], 3);
  ZT_CHECK_EQ(l.valid_count[1], 24);
  ZT_CHECK_EQ(l.valid_count[2], 6);
  ZT_CHECK(l.block_valid == l.valid_count);  // one block per 64-row tile
  ZT_REQUIRE_EQ(l.regions.size(), static_cast<std::size_t>(1));
  ZT_CHECK_EQ(l.regions[0].start, 1U);
  ZT_CHECK_EQ(l.regions[0].stop, 3U);
  ZT_CHECK_EQ(l.regions[0].keep, 1U);  // ceil(0.5 * 2)

  const std::vector<std::int32_t> text = {0, 1, 2, -1};
  for (std::size_t i = 0; i < text.size(); ++i) ZT_CHECK_EQ(l.perm[i], text[i]);
  // the first box: frames 0 and 1, rows 0..2, columns 0..3 of the grid, in that order (row = 3 + frame * 15 + row * 5 + column)
  const std::vector<std::int32_t> box0 = {3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31, -1};
  for (std::size_t i = 0; i < box0.size(); ++i) ZT_CHECK_EQ(l.perm[64 + i], box0[i]);
  // the second box: the last column only
  const std::vector<std::int32_t> box1 = {7, 12, 17, 22, 27, 32, -1};
  for (std::size_t i = 0; i < box1.size(); ++i) ZT_CHECK_EQ(l.perm[128 + i], box1[i]);

  // a second layout with 128-row tiles: boxes of 4 x 4 x 8 take the whole 2 x 3 x 5 grid in one tile
  Result<TileLayout> wide = build_tile_layout(33, dense, regions, 128, 0.5, 0.1);
  ZT_REQUIRE_OK(wide);
  check_invariants(wide.value(), "by hand, 128");
  ZT_CHECK_EQ(wide.value().n_tiles(), 2U);
  ZT_CHECK_EQ(wide.value().blocks_per_tile(), 2U);
  ZT_CHECK_EQ(wide.value().valid_count[1], 30);
  ZT_CHECK_EQ(wide.value().block_valid[2], 30);  // the first block of the video tile holds all of it,
  ZT_CHECK_EQ(wide.value().block_valid[3], 0);   // the second none
}

ZT_TEST(vsa_layout, a_reference_region_keeps_what_the_reference_rate_says) {
  // a reference video of 3 x 4 x 8 rows (one 128-row tile ... two boxes along the frames) and a target: the target takes the sparsity, the
  // reference 1 - ref_keep_rate
  const std::vector<RowSpan> dense = {{0, 10}};
  const std::vector<VideoRegion> regions = {{10, 5, 4, 8}, {10 + 5 * 4 * 8, 9, 8, 8}};
  const std::uint32_t seq = 10 + 5 * 4 * 8 + 9 * 8 * 8;
  Result<TileLayout> built = build_tile_layout(seq, dense, regions, 128, 0.9, 0.5);
  ZT_REQUIRE_OK(built);
  const TileLayout& l = built.value();
  check_invariants(l, "reference");
  ZT_REQUIRE_EQ(l.regions.size(), static_cast<std::size_t>(2));
  ZT_CHECK_EQ(l.regions[0].stop - l.regions[0].start, 2U);  // 5 frames in boxes of 4: two
  ZT_CHECK_EQ(l.regions[0].keep, keep_count(1.0 - 0.5, 2));
  ZT_CHECK_EQ(l.regions[1].stop - l.regions[1].start, 3U * 2U * 1U);  // 9 frames: three boxes, 8 x 8 tokens: two boxes of 4 rows, one of 8 columns
  ZT_CHECK_EQ(l.regions[1].keep, keep_count(0.9, 6));
  ZT_CHECK_EQ(l.keep_total(), l.regions[0].keep + l.regions[1].keep);
}

ZT_TEST(vsa_layout, refusals_by_name) {
  const std::vector<RowSpan> dense = {{0, 4}};
  const std::vector<VideoRegion> region = {{4, 1, 2, 2}};
  ZT_CHECK(build_tile_layout(8, dense, region, 128, 0.9, 0.1).ok());
  ZT_CHECK(!build_tile_layout(8, dense, region, 100, 0.9, 0.1).ok());              // no box for 100 rows
  ZT_CHECK(!build_tile_layout(9, dense, region, 128, 0.9, 0.1).ok());              // a row nothing covers
  ZT_CHECK(!build_tile_layout(7, dense, region, 128, 0.9, 0.1).ok());              // a region past the end
  const std::vector<VideoRegion> empty_grid = {{4, 0, 2, 2}};
  ZT_CHECK(!build_tile_layout(4, dense, empty_grid, 128, 0.9, 0.1).ok());          // an empty grid
  const std::vector<RowSpan> outside = {{0, 40}};
  ZT_CHECK(!build_tile_layout(8, outside, region, 128, 0.9, 0.1).ok());            // a dense span past the end
  ZT_CHECK(!build_tile_layout(8, dense, region, 128, std::nan(""), 0.1).ok());     // a sparsity that is not a number
}
