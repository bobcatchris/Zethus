// The VSA attention of FastH3 Omni (Z-148) on the mock backend plugin. No checkpoint, no GPU.
//
//   the selection  the host half on its own: the tables of the sparse kernel from tile scores, against an ordering written again in the test
//                  (the best tiles of each region, ascending after the prefix, equal scores to the lower tile, a score that is not a number
//                  last), every thread count giving the same tables, and every way the arguments can be wrong refused;
//   the layer      one layer of the attention against a float64 oracle that shares no code with the provider (the tile means, the scores, the
//                  selection, attention over the kept tiles in double, the coarse branch and the gate): with every tile kept the result is
//                  dense attention plus the gated coarse branch; with a budget it attends to the kept tiles only; chunks of one head, a
//                  layer called twice and a second job give the same bits as the plain run; the statistics and the report agree with the
//                  layout;
//   the selection's place  the same layers with the selection on the host and on the device (VSA_SELECT, ABI 1.13), to the bit; a backend
//                  that does not have the operation (the mock is told so) leaves the job on the host's selection and says why; the diagnostic
//                  environment variable; the tap's layers selected on the host inside a job that selects on the device;
//   the refusals   a sequence of more tiles than the kernel runs, a tile of other than 128 rows, activations that are not bfloat16, heads of
//                  other than 128 channels, a call without the gate, a layer of another head count, an output buffer without its spare
//                  row, a call outside a job.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/core/vsa_layout.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

constexpr std::uint32_t kDim = 128;

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 2654435761ULL + 88172645463325252ULL) {}
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 16);
  }
  // [-1, 1)
  float symmetric() { return static_cast<float>(static_cast<std::int32_t>(next() % 20001U) - 10000) / 10000.0F; }
};

// ------------------------------------------------------------------------------------------------------------------ the selection

// A layout of a small sequence: four prefix tiles (two dense segments), a reference video of four tiles and the generated video of eight.
vsa::TileLayout two_region_layout(double sparsity, double ref_keep_rate) {
  const std::vector<vsa::RowSpan> dense = {{0, 200}, {200, 330}};
  const std::vector<vsa::VideoRegion> regions = {{330, 2, 8, 16}, {586, 8, 8, 16}};
  Result<vsa::TileLayout> layout = vsa::build_tile_layout(1610, dense, regions, 128, sparsity, ref_keep_rate);
  ZT_REQUIRE_OK(layout);
  return std::move(layout).value();
}

std::vector<float> random_scores(std::size_t n, std::uint64_t seed, float scale = 3.0F) {
  Rng rng(seed);
  std::vector<float> scores(n);
  for (float& s : scores) s = rng.symmetric() * scale;
  return scores;
}

// What a row of the table has to be, written again: the prefix tiles, then each region's best `keep` tiles by (score descending, tile
// ascending) listed in ascending order. A score that is not a number is the lowest of all.
std::vector<std::int32_t> expected_video_row(const vsa::TileLayout& layout, const float* row_scores) {
  std::vector<std::int32_t> row(layout.n_prefix_tiles);
  std::iota(row.begin(), row.end(), 0);
  const auto value = [&](std::uint32_t tile) { return std::isnan(row_scores[tile]) ? -std::numeric_limits<float>::infinity() : row_scores[tile]; };
  for (const vsa::Region& region : layout.regions) {
    std::vector<std::uint32_t> order(region.stop - region.start);
    std::iota(order.begin(), order.end(), region.start);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return value(a) > value(b); });
    order.resize(std::min<std::size_t>(region.keep, order.size()));
    std::sort(order.begin(), order.end());
    for (const std::uint32_t tile : order) row.push_back(static_cast<std::int32_t>(tile));
  }
  return row;
}

void check_tables(const vsa::TileLayout& layout, const std::vector<float>& scores, std::uint32_t heads, const VsaTables& tables) {
  const std::uint32_t tiles = layout.n_tiles(), prefix = layout.n_prefix_tiles;
  for (std::uint32_t h = 0; h < heads; ++h) {
    for (std::uint32_t q = 0; q < tiles; ++q) {
      const std::int32_t* row = tables.index.data() + (static_cast<std::size_t>(h) * tiles + q) * tiles;
      const std::int32_t count = tables.count[static_cast<std::size_t>(h) * tiles + q];
      std::vector<std::int32_t> want;
      if (q < prefix) {
        want.resize(tiles);
        std::iota(want.begin(), want.end(), 0);
      } else {
        want = expected_video_row(layout, scores.data() + (static_cast<std::size_t>(h) * tiles + q) * tiles);
      }
      ZT_REQUIRE_EQ(static_cast<std::size_t>(count), want.size());
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (row[i] != want[i]) {
          ZT_CHECK_EQ(row[i], want[i]);
          return;
        }
      }
    }
  }
}

ZT_TEST(h3_vsa, the_selection_keeps_each_regions_best_tiles_ascending_after_the_prefix) {
  const vsa::TileLayout layout = two_region_layout(0.5, 0.5);
  ZT_REQUIRE_EQ(layout.n_prefix_tiles, 4U);
  ZT_REQUIRE_EQ(layout.n_tiles(), 16U);
  ZT_REQUIRE_EQ(layout.regions.size(), std::size_t{2});
  ZT_CHECK_EQ(layout.regions[0].keep, 2U);  // of 4 tiles
  ZT_CHECK_EQ(layout.regions[1].keep, 4U);  // of 8
  const std::uint32_t heads = 3, tiles = layout.n_tiles();

  VsaTables tables;
  prepare_vsa_tables(layout, heads, tables);
  ZT_CHECK_EQ(tables.heads, heads);
  ZT_CHECK_EQ(tables.tiles, tiles);
  const std::vector<float> scores = random_scores(static_cast<std::size_t>(heads) * tiles * tiles, 5);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, tables));
  check_tables(layout, scores, heads, tables);
  // a video row lists P + keep_total entries and nothing after them
  const std::size_t video_row = (static_cast<std::size_t>(0) * tiles + layout.n_prefix_tiles) * tiles;
  ZT_CHECK_EQ(tables.count[layout.n_prefix_tiles], static_cast<std::int32_t>(layout.n_prefix_tiles + layout.keep_total()));
  for (std::size_t i = layout.n_prefix_tiles + layout.keep_total(); i < tiles; ++i) ZT_CHECK_EQ(tables.index[video_row + i], 0);

  // a second selection over other scores rewrites the kept entries and leaves the rest of the tables as it was
  const std::vector<float> other = random_scores(scores.size(), 6);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, other, heads, tables));
  check_tables(layout, other, heads, tables);

  // fewer heads than the tables hold: the first heads only
  const std::vector<float> one_head = random_scores(static_cast<std::size_t>(tiles) * tiles, 7);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, one_head, 1, tables));
  VsaTables first_only;
  prepare_vsa_tables(layout, 1, first_only);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, one_head, 1, first_only));
  ZT_CHECK(std::equal(first_only.index.begin(), first_only.index.end(), tables.index.begin()));
}

ZT_TEST(h3_vsa, equal_scores_go_to_the_lower_tile_and_a_score_that_is_not_a_number_comes_last) {
  const vsa::TileLayout layout = two_region_layout(0.5, 0.5);
  const std::uint32_t heads = 2, tiles = layout.n_tiles();
  VsaTables tables;
  prepare_vsa_tables(layout, heads, tables);

  std::vector<float> scores(static_cast<std::size_t>(heads) * tiles * tiles, 1.0F);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, tables));
  check_tables(layout, scores, heads, tables);
  const vsa::Region& target = layout.regions.back();
  const std::int32_t* row = tables.index.data() + static_cast<std::size_t>(layout.n_prefix_tiles) * tiles;
  const std::size_t at = layout.n_prefix_tiles + layout.regions[0].keep;  // the target's first kept entry
  for (std::uint32_t i = 0; i < target.keep; ++i) ZT_CHECK_EQ(row[at + i], static_cast<std::int32_t>(target.start + i));

  // the second tile of the target is not a number in every row: it is kept by nothing while three others score the same
  for (std::size_t r = 0; r < static_cast<std::size_t>(heads) * tiles; ++r) scores[r * tiles + target.start + 1] = std::numeric_limits<float>::quiet_NaN();
  ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, tables));
  check_tables(layout, scores, heads, tables);
  for (std::uint32_t h = 0; h < heads; ++h) {
    for (std::uint32_t q = layout.n_prefix_tiles; q < tiles; ++q) {
      const std::int32_t* r = tables.index.data() + (static_cast<std::size_t>(h) * tiles + q) * tiles;
      const std::int32_t count = tables.count[static_cast<std::size_t>(h) * tiles + q];
      ZT_CHECK(std::find(r, r + count, static_cast<std::int32_t>(target.start + 1)) == r + count);
    }
  }
}

ZT_TEST(h3_vsa, every_thread_count_selects_the_same_tables) {
  // 144 video tiles: enough rows and scores for the selection to spread over threads
  const std::vector<vsa::RowSpan> dense = {{0, 300}};
  const std::vector<vsa::VideoRegion> regions = {{300, 16, 24, 48}};
  Result<vsa::TileLayout> built = vsa::build_tile_layout(300 + 16 * 24 * 48, dense, regions, 128, 0.9, 0.1);
  ZT_REQUIRE_OK(built);
  const vsa::TileLayout& layout = built.value();
  ZT_REQUIRE_EQ(layout.n_video_tiles(), 144U);
  const std::uint32_t heads = 12, tiles = layout.n_tiles();
  const std::vector<float> scores = random_scores(static_cast<std::size_t>(heads) * tiles * tiles, 11);

  VsaTables serial;
  prepare_vsa_tables(layout, heads, serial);
  ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, serial, 1));
  check_tables(layout, scores, heads, serial);
  for (const std::uint32_t threads : {2U, 6U, 0U}) {
    VsaTables parallel;
    prepare_vsa_tables(layout, heads, parallel);
    ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, parallel, threads));
    ZT_CHECK(parallel.index == serial.index);
    ZT_CHECK(parallel.count == serial.count);
  }
}

// The host half at the size of a product clip: one chunk of 30 heads over 288 video tiles, which is a layer's selection on one thread and on
// the machine's. A measurement, printed; the tables have to be the same whichever it ran on.
ZT_TEST(h3_vsa, the_selection_at_the_size_of_a_clip_is_timed_and_the_same_on_every_thread_count) {
  const std::vector<vsa::RowSpan> dense = {{0, 700}};
  const std::vector<vsa::VideoRegion> regions = {{700, 16, 36, 64}};
  Result<vsa::TileLayout> built = vsa::build_tile_layout(700 + 16 * 36 * 64, dense, regions, 128, 0.9, 0.1);
  ZT_REQUIRE_OK(built);
  const vsa::TileLayout& layout = built.value();
  const std::uint32_t heads = 30, tiles = layout.n_tiles();
  const std::vector<float> scores = random_scores(static_cast<std::size_t>(heads) * tiles * tiles, 17);
  std::printf("  %u heads, %u tiles (%u video, keep %u per query tile)\n", heads, tiles, layout.n_video_tiles(), layout.keep_total());

  VsaTables serial;
  prepare_vsa_tables(layout, heads, serial);
  VsaTables spread;
  prepare_vsa_tables(layout, heads, spread);
  for (const auto& [threads, tables] : {std::pair<std::uint32_t, VsaTables*>{1U, &serial}, {0U, &spread}}) {
    double best = 1e30;
    for (int run = 0; run < 3; ++run) {
      const auto started = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(select_vsa_tiles(layout, scores, heads, *tables, threads));
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    }
    std::printf("  selection on %s: %.2f ms\n", threads == 1U ? "one thread" : "the machine's threads", best);
  }
  ZT_CHECK(serial.index == spread.index);
  ZT_CHECK(serial.count == spread.count);
}

ZT_TEST(h3_vsa, a_selection_with_wrong_arguments_is_refused_by_name) {
  const vsa::TileLayout layout = two_region_layout(0.5, 0.5);
  const std::uint32_t heads = 2, tiles = layout.n_tiles();
  VsaTables tables;
  prepare_vsa_tables(layout, heads, tables);
  const std::vector<float> scores = random_scores(static_cast<std::size_t>(heads) * tiles * tiles, 3);

  const std::vector<float> short_scores(scores.begin(), scores.end() - 1);
  ZT_CHECK_ERR_MSG(select_vsa_tiles(layout, short_scores, heads, tables), Errc::InvalidArgument, "scores");
  ZT_CHECK_ERR_MSG(select_vsa_tiles(layout, scores, heads + 1, tables), Errc::InvalidArgument, "tables");
  VsaTables not_prepared;
  not_prepared.heads = heads;
  not_prepared.tiles = tiles;
  not_prepared.index.assign(static_cast<std::size_t>(heads) * tiles * tiles, 0);
  not_prepared.count.assign(static_cast<std::size_t>(heads) * tiles, 0);
  ZT_CHECK_ERR_MSG(select_vsa_tiles(layout, scores, heads, not_prepared), Errc::InvalidArgument, "prepare_vsa_tables");
  const vsa::TileLayout other = two_region_layout(0.9, 0.1);
  ZT_CHECK_ERR_MSG(select_vsa_tiles(other, scores, heads, tables), Errc::InvalidArgument, "prepare_vsa_tables");

  // a layout with a region that keeps nothing
  vsa::TileLayout broken = layout;
  broken.regions[1].keep = 0;
  ZT_CHECK_ERR_MSG(select_vsa_tiles(broken, scores, heads, tables), Errc::InvalidArgument, "region");
}

// ------------------------------------------------------------------------------------------------------------------------ the job

// One job: a packed sequence of text, two keyframes, audio and the target video, and the query, key, value and gate of a layer in it.
struct Case {
  LayoutSpec spec;
  PackedLayout packed;
  VedaLayout veda;
  std::uint32_t heads{0};
  std::vector<std::uint16_t> q, k, v, gate;  // [tokens * heads * 128] bf16
};

vsa::TileLayout layout_of(const Case& c, double sparsity, double ref_keep_rate = 0.1) {
  const vsa::JobSpans spans = vsa::job_spans(c.packed, c.veda);
  Result<vsa::TileLayout> layout = vsa::build_tile_layout(c.packed.tokens, spans.dense, spans.regions, 128, sparsity, ref_keep_rate);
  ZT_REQUIRE_OK(layout);
  return std::move(layout).value();
}

std::uint16_t bf16_of(float x) { return f32_to_bf16(x); }

// The target is frames x height x width tokens (the latent grid halved by the patches): the default is 8 x 8 x 16, 1024 rows in 8 tiles of
// 4 x 4 x 8; each keyframe is one frame of 8 x 16 tokens, a tile. Rows of one tile share a random offset in the query and in the key, so that
// the tile scores differ widely and the selection has something to choose between.
Case make_case(std::uint32_t heads, std::uint64_t seed, std::uint32_t frames = 8, std::uint32_t height = 16, std::uint32_t width = 32, bool with_data = true) {
  Case c;
  c.heads = heads;
  c.spec.text_tags.assign(20, static_cast<std::uint8_t>(kModalityText));
  c.spec.latent_frames = frames;
  c.spec.latent_height = height;
  c.spec.latent_width = width;
  c.spec.audio_latents = 6;
  Keyframe first;
  first.anchor = Anchor::First;
  Keyframe last;
  last.anchor = Anchor::Last;
  c.spec.keyframes = {first, last};
  Result<PackedLayout> packed = build_packed_layout(c.spec);
  ZT_REQUIRE_OK(packed);
  c.packed = std::move(packed).value();
  c.veda = build_veda_layout(c.spec, c.packed);
  if (!with_data) return c;

  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::size_t tokens = c.packed.tokens, row = static_cast<std::size_t>(heads) * kDim;
  std::vector<std::uint32_t> tile_of(tokens, 0);
  for (std::size_t slot = 0; slot < layout.perm.size(); ++slot) {
    if (layout.perm[slot] >= 0) tile_of[static_cast<std::size_t>(layout.perm[slot])] = static_cast<std::uint32_t>(slot / kVsaTile);
  }
  Rng rng(seed);
  std::vector<float> a(static_cast<std::size_t>(layout.n_tiles()) * row), b(a.size());
  for (float& x : a) x = rng.symmetric() * 1.2F;
  for (float& x : b) x = rng.symmetric() * 1.2F;
  c.q.resize(tokens * row);
  c.k.resize(tokens * row);
  c.v.resize(tokens * row);
  c.gate.resize(tokens * row);
  for (std::size_t r = 0; r < tokens; ++r) {
    for (std::size_t i = 0; i < row; ++i) {
      const std::size_t at = r * row + i;
      c.q[at] = bf16_of(rng.symmetric() * 0.6F + a[tile_of[r] * row + i]);
      c.k[at] = bf16_of(rng.symmetric() * 0.6F + b[tile_of[r] * row + i]);
      c.v[at] = bf16_of(rng.symmetric() * 1.5F);
      c.gate[at] = bf16_of(rng.symmetric());
    }
  }
  return c;
}

host::Buffer buffer_of(host::Context& ctx, std::span<const std::byte> bytes, std::uint64_t reserve = 0) {
  Result<host::Buffer> b = ctx.allocate(std::max<std::uint64_t>({bytes.size(), reserve, 16}));
  ZT_REQUIRE_OK(b);
  if (!bytes.empty()) ZT_REQUIRE_OK(ctx.upload(b.value(), 0, bytes));
  return std::move(b).value();
}

template <class T>
std::span<const std::byte> as_bytes(const std::vector<T>& v) {
  return {reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(T)};
}

struct CallOptions {
  DType activation{DType::BF16};
  bool spare_row{true};
  bool with_gate{true};
  std::uint32_t head_dim{kDim};
  std::uint32_t tokens_delta{0};
  const std::function<bool()>* cancel{nullptr};  // AttentionCall::cancel
};

struct Outcome {
  std::vector<float> out;  // [tokens, heads * 128]
  Status status;
};

// One layer through the module's attend: query, key, value and gate uploaded, an output buffer one row longer than the sequence and full of
// NaN, so that a row nothing wrote cannot pass for a result.
Outcome attend_layer(host::Context& ctx, H3VsaAttention& module, const Case& c, const CallOptions& options = {}) {
  host::Buffer q = buffer_of(ctx, as_bytes(c.q));
  host::Buffer k = buffer_of(ctx, as_bytes(c.k));
  host::Buffer v = buffer_of(ctx, as_bytes(c.v));
  host::Buffer gate = buffer_of(ctx, as_bytes(c.gate));
  const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
  const std::size_t rows = c.packed.tokens + (options.spare_row ? 1 : 0);
  const std::vector<std::uint16_t> nan(rows * row, 0x7FC0);
  host::Buffer out = buffer_of(ctx, as_bytes(nan));

  AttentionCall call;
  call.context = &ctx;
  call.layer = 3;
  call.tokens = c.packed.tokens + options.tokens_delta;
  call.heads = c.heads;
  call.head_dim = options.head_dim;
  call.activation = options.activation;
  call.q = &q;
  call.k = &k;
  call.v = &v;
  call.out = &out;
  call.gate = options.with_gate ? &gate : nullptr;
  call.cancel = options.cancel;
  Outcome o;
  o.status = module.attend(call);
  if (!o.status.ok()) return o;
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> bits(rows * row);
  ZT_REQUIRE_OK(ctx.download(out, 0, std::span<std::byte>(reinterpret_cast<std::byte*>(bits.data()), bits.size() * 2)));
  o.out.resize(static_cast<std::size_t>(c.packed.tokens) * row);
  for (std::size_t i = 0; i < o.out.size(); ++i) o.out[i] = bf16_to_f32(bits[i]);
  return o;
}

bool all_finite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

// ---------------------------------------------------------------------------------------------------------------------- the oracle

// The attention of one layer written again in double over what the layer was given: every head's tile means, scores and coarse branch, the
// selection (the best tiles of each region by score, nothing forced), attention over the rows of the tiles a query tile attends, and the
// gate. The provider's own glue (the chunks, the tables, the scatter and the spare row) is not in here.
struct Oracle {
  std::vector<double> out;  // [tokens, heads * 128]
};

Oracle oracle_layer(const Case& c, const vsa::TileLayout& layout) {
  const std::size_t tokens = c.packed.tokens, heads = c.heads, row = heads * kDim;
  const std::uint32_t tiles = layout.n_tiles(), prefix = layout.n_prefix_tiles;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  std::vector<std::vector<std::size_t>> rows_of(tiles);
  for (std::size_t slot = 0; slot < layout.perm.size(); ++slot) {
    if (layout.perm[slot] >= 0) rows_of[slot / kVsaTile].push_back(static_cast<std::size_t>(layout.perm[slot]));
  }
  const auto q_at = [&](std::size_t r, std::size_t h, std::size_t d) { return static_cast<double>(bf16_to_f32(c.q[r * row + h * kDim + d])); };
  const auto k_at = [&](std::size_t r, std::size_t h, std::size_t d) { return static_cast<double>(bf16_to_f32(c.k[r * row + h * kDim + d])); };
  const auto v_at = [&](std::size_t r, std::size_t h, std::size_t d) { return static_cast<double>(bf16_to_f32(c.v[r * row + h * kDim + d])); };

  Oracle result;
  result.out.assign(tokens * row, 0.0);
  for (std::size_t h = 0; h < heads; ++h) {
    // the tile means
    std::vector<double> qm(static_cast<std::size_t>(tiles) * kDim, 0.0), km(qm.size(), 0.0), vm(qm.size(), 0.0);
    for (std::uint32_t t = 0; t < tiles; ++t) {
      for (const std::size_t r : rows_of[t]) {
        for (std::size_t d = 0; d < kDim; ++d) {
          qm[t * kDim + d] += q_at(r, h, d);
          km[t * kDim + d] += k_at(r, h, d);
          vm[t * kDim + d] += v_at(r, h, d);
        }
      }
      const double n = static_cast<double>(rows_of[t].size());
      for (std::size_t d = 0; d < kDim; ++d) {
        qm[t * kDim + d] /= n;
        km[t * kDim + d] /= n;
        vm[t * kDim + d] /= n;
      }
    }
    // the scores, the coarse branch
    std::vector<double> scores(static_cast<std::size_t>(tiles) * tiles);
    for (std::uint32_t t = 0; t < tiles; ++t) {
      for (std::uint32_t u = 0; u < tiles; ++u) {
        double dot = 0.0;
        for (std::size_t d = 0; d < kDim; ++d) dot += qm[t * kDim + d] * km[u * kDim + d];
        scores[static_cast<std::size_t>(t) * tiles + u] = dot * scale;
      }
    }
    std::vector<double> coarse(static_cast<std::size_t>(tiles) * kDim, 0.0);
    for (std::uint32_t t = 0; t < tiles; ++t) {
      double peak = -std::numeric_limits<double>::infinity();
      for (std::uint32_t u = 0; u < tiles; ++u) peak = std::max(peak, scores[static_cast<std::size_t>(t) * tiles + u]);
      double total = 0.0;
      std::vector<double> p(tiles);
      for (std::uint32_t u = 0; u < tiles; ++u) total += p[u] = std::exp(scores[static_cast<std::size_t>(t) * tiles + u] - peak);
      for (std::uint32_t u = 0; u < tiles; ++u) {
        for (std::size_t d = 0; d < kDim; ++d) coarse[t * kDim + d] += p[u] / total * vm[u * kDim + d];
      }
    }
    // the tiles every query tile attends
    std::vector<std::vector<std::uint32_t>> attended(tiles);
    for (std::uint32_t t = 0; t < tiles; ++t) {
      if (t < prefix) {
        attended[t].resize(tiles);
        std::iota(attended[t].begin(), attended[t].end(), 0U);
        continue;
      }
      attended[t].resize(prefix);
      std::iota(attended[t].begin(), attended[t].end(), 0U);
      for (const vsa::Region& region : layout.regions) {
        std::vector<std::uint32_t> order(region.stop - region.start);
        std::iota(order.begin(), order.end(), region.start);
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
          return scores[static_cast<std::size_t>(t) * tiles + a] > scores[static_cast<std::size_t>(t) * tiles + b];
        });
        order.resize(std::min<std::size_t>(region.keep, order.size()));
        std::sort(order.begin(), order.end());
        attended[t].insert(attended[t].end(), order.begin(), order.end());
      }
    }
    // the rows
    for (std::uint32_t t = 0; t < tiles; ++t) {
      std::vector<std::size_t> keys;
      for (const std::uint32_t u : attended[t]) keys.insert(keys.end(), rows_of[u].begin(), rows_of[u].end());
      std::vector<double> logits(keys.size());
      for (const std::size_t r : rows_of[t]) {
        double peak = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < keys.size(); ++j) {
          double dot = 0.0;
          for (std::size_t d = 0; d < kDim; ++d) dot += q_at(r, h, d) * k_at(keys[j], h, d);
          logits[j] = dot * scale;
          peak = std::max(peak, logits[j]);
        }
        double total = 0.0;
        for (double& x : logits) total += x = std::exp(x - peak);
        for (std::size_t d = 0; d < kDim; ++d) {
          double fine = 0.0;
          for (std::size_t j = 0; j < keys.size(); ++j) fine += logits[j] / total * v_at(keys[j], h, d);
          result.out[r * row + h * kDim + d] = fine + coarse[t * kDim + d] * static_cast<double>(bf16_to_f32(c.gate[r * row + h * kDim + d]));
        }
      }
    }
  }
  return result;
}

// ------------------------------------------------------------------------------------------------------------------------ the layer

using Where = VsaOptions::DeviceSelect;

// A module that selects where it is told to: never `Auto`, which the environment can change under a test (the one test of `Auto` sets it).
std::unique_ptr<H3VsaAttention> make_module(host::Context& ctx, double sparsity, std::uint64_t tiled_bytes = 256ULL << 20, bool auto_serves = false,
                                            Where where = Where::Off) {
  VsaOptions options;
  options.sparsity = sparsity;
  options.tiled_bytes = tiled_bytes;
  options.auto_serves = auto_serves;
  options.device_select = where;
  Result<std::unique_ptr<H3VsaAttention>> made = H3VsaAttention::create(ctx, options);
  ZT_REQUIRE_OK(made);
  return std::move(made).value();
}

std::unique_ptr<H3VsaAttention> make_module_at(host::Context& ctx, double sparsity, Where where, std::uint64_t tiled_bytes = 256ULL << 20) {
  return make_module(ctx, sparsity, tiled_bytes, false, where);
}

const char* where_name(Where where) { return where == Where::On ? "on the device" : "on the host"; }

ZT_TEST(h3_vsa, a_layer_that_keeps_every_tile_is_dense_attention_plus_the_gated_coarse_branch) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 31);
  const vsa::TileLayout layout = layout_of(c, 0.0);
  ZT_REQUIRE_EQ(layout.keep_total(), layout.n_video_tiles());  // every video tile
  const Oracle want = oracle_layer(c, layout);
  for (const Where where : {Where::Off, Where::On}) {
    std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, 0.0, where);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    ZT_CHECK(module->wants_gate());
    ZT_CHECK_EQ(module->kernel(), std::string("vsa"));

    const Outcome o = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(o.status);
    ZT_REQUIRE(all_finite(o.out));
    const double rel = rel_l2(o.out, want.out);
    std::printf("  keep-all rel_l2 %.3e (selected %s)\n", rel, where_name(where));
    ZT_CHECK(rel <= 2e-2);

    const VsaStats& stats = module->stats();
    ZT_CHECK_EQ(stats.kept_tiles, stats.dense_tiles);  // every query tile lists every tile
    ZT_CHECK_EQ(stats.density(), 1.0);
    module->end_job();
  }
}

ZT_TEST(h3_vsa, a_layer_with_a_budget_attends_the_kept_tiles_only) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 32);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  ZT_REQUIRE_EQ(layout.keep_total(), layout.n_video_tiles() / 2);
  const Oracle want = oracle_layer(c, layout);
  const Oracle dense = oracle_layer(c, layout_of(c, 0.0));
  std::vector<float> on_the_host;
  for (const Where where : {Where::Off, Where::On}) {
    const bool on_device = where == Where::On;
    std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, 0.5, where);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    const Outcome o = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(o.status);
    ZT_REQUIRE(all_finite(o.out));

    const double rel = rel_l2(o.out, want.out);
    std::printf("  budget rel_l2 %.3e (selected %s)\n", rel, where_name(where));
    ZT_CHECK(rel <= 2e-2);
    // the selection matters: attending to every tile is not this answer
    const double apart = rel_l2(o.out, dense.out);
    std::printf("  budget against keep-all rel_l2 %.3e\n", apart);
    ZT_CHECK(apart > 5.0 * rel);

    // where the selection runs is not a difference in the answer: the host's layer and the device's are the same bits
    if (!on_device) {
      on_the_host = o.out;
    } else {
      ZT_CHECK(o.out == on_the_host);
    }

    // what the job did, in the layout's numbers: every head's prefix queries list every tile, its video queries the prefix and their budget
    const VsaStats& stats = module->stats();
    const std::uint64_t tiles = layout.n_tiles(), prefix = layout.n_prefix_tiles, video = layout.n_video_tiles();
    ZT_CHECK_EQ(stats.tile, 128U);
    ZT_CHECK_EQ(stats.tiles, layout.n_tiles());
    ZT_CHECK_EQ(stats.prefix_tiles, layout.n_prefix_tiles);
    ZT_CHECK_EQ(stats.video_tiles, layout.n_video_tiles());
    ZT_CHECK_EQ(stats.keep_per_query_tile, layout.keep_total());
    ZT_CHECK_EQ(stats.layers, std::uint64_t{1});
    ZT_CHECK_EQ(stats.chunks, std::uint64_t{1});
    ZT_CHECK_EQ(stats.heads, 2U);
    ZT_CHECK_EQ(stats.chunk_heads, 2U);
    ZT_CHECK_EQ(stats.kept_tiles, 2 * (prefix * tiles + video * (prefix + layout.keep_total())));
    ZT_CHECK_EQ(stats.dense_tiles, 2 * tiles * tiles);
    // eleven operations are queued for a chunk selected on the host: three gathers, three poolings, the scores, the softmax, the coarse
    // product, the sparse attention and the scatter (the scores' download and the two tables' uploads are not queued operations); on the
    // device the selection is a twelfth, and nothing is downloaded or uploaded for it
    ZT_CHECK_EQ(stats.ops, std::uint64_t{on_device ? 12U : 11U} * stats.chunks);
    ZT_CHECK(stats.issue_ms >= 0.0);
    ZT_CHECK_EQ(stats.device_selected_chunks, on_device ? stats.chunks : std::uint64_t{0});
    ZT_CHECK_EQ(stats.host_selected_chunks, on_device ? std::uint64_t{0} : stats.chunks);
    ZT_CHECK(stats.select_refused.empty());
    if (on_device) {  // the host selection's three times: nothing was waited for, selected or uploaded
      ZT_CHECK_EQ(stats.wait_ms, 0.0);
      ZT_CHECK_EQ(stats.select_ms, 0.0);
      ZT_CHECK_EQ(stats.upload_ms, 0.0);
    }

    // the receipt's account of it
    Result<json::Value> report = json::parse(module->report());
    ZT_REQUIRE_OK(report);
    ZT_REQUIRE(report->is_object());
    const json::Value* kept = report->find("keep_per_query_tile");
    ZT_REQUIRE(kept != nullptr && kept->is_number());
    ZT_CHECK_EQ(kept->as_number().u64, static_cast<std::uint64_t>(layout.keep_total()));
    const json::Value* regions = report->find("regions");
    ZT_REQUIRE(regions != nullptr && regions->is_array());
    ZT_CHECK_EQ(regions->as_array().size(), std::size_t{1});
    for (const char* key : {"tile", "tiles", "prefix_tiles", "video_tiles", "heads", "chunk_heads", "layers", "chunks", "kept_tiles", "dense_tiles", "density",
                            "selected_chunks", "host_ms", "queued_ops"}) {
      ZT_CHECK(report->find(key) != nullptr);
    }
    ZT_CHECK(report->find("device_select_refused") == nullptr);
    const json::Value* selected = report->find("selected_chunks");
    ZT_REQUIRE(selected != nullptr && selected->is_object());
    ZT_CHECK_EQ(selected->find("device")->as_number().u64, stats.device_selected_chunks);
    ZT_CHECK_EQ(selected->find("host")->as_number().u64, stats.host_selected_chunks);
    const json::Value* host_ms = report->find("host_ms");
    ZT_REQUIRE(host_ms != nullptr && host_ms->is_object());
    for (const char* key : {"scores_wait", "selection", "tables_upload", "queueing"}) ZT_CHECK(host_ms->find(key) != nullptr);
    ZT_CHECK_EQ(report->find("queued_ops")->as_number().u64, stats.ops);
    module->end_job();
  }
}

ZT_TEST(h3_vsa, chunks_of_one_head_a_repeated_layer_and_a_second_job_give_the_same_bits) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 33);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::uint64_t one_head = layout.num_slots() * kDim * 2;

  // selected on the host and on the device: the same bits in every one of these, across both
  std::vector<float> reference;
  for (const Where where : {Where::Off, Where::On}) {
    std::unique_ptr<H3VsaAttention> whole = make_module_at(ctx, 0.5, where);
    ZT_REQUIRE_OK(whole->begin_job(c.packed, c.veda));
    const Outcome plain = attend_layer(ctx, *whole, c);
    ZT_REQUIRE_OK(plain.status);
    ZT_CHECK_EQ(whole->stats().chunk_heads, 2U);
    if (reference.empty()) reference = plain.out;
    ZT_CHECK(plain.out == reference);

    // a layer called again in the same job
    const Outcome again = attend_layer(ctx, *whole, c);
    ZT_REQUIRE_OK(again.status);
    ZT_CHECK(again.out == plain.out);
    ZT_CHECK_EQ(whole->stats().layers, std::uint64_t{2});
    ZT_CHECK_EQ(whole->stats().chunks, std::uint64_t{2});

    // a second job on the same module
    whole->end_job();
    ZT_REQUIRE_OK(whole->begin_job(c.packed, c.veda));
    ZT_CHECK_EQ(whole->stats().layers, std::uint64_t{0});  // the job's numbers start over
    const Outcome second = attend_layer(ctx, *whole, c);
    ZT_REQUIRE_OK(second.status);
    ZT_CHECK(second.out == plain.out);

    // one head per launch: two launches, the same bits
    std::unique_ptr<H3VsaAttention> chunked = make_module_at(ctx, 0.5, where, one_head);
    ZT_REQUIRE_OK(chunked->begin_job(c.packed, c.veda));
    const Outcome pieces = attend_layer(ctx, *chunked, c);
    ZT_REQUIRE_OK(pieces.status);
    ZT_CHECK_EQ(chunked->stats().chunk_heads, 1U);
    ZT_CHECK_EQ(chunked->stats().chunks, std::uint64_t{2});
    ZT_CHECK(pieces.out == plain.out);
    // the second chunk of a layer reuses the first's tables: it is selected as the first is
    ZT_CHECK_EQ(chunked->stats().device_selected_chunks, where == Where::On ? std::uint64_t{2} : std::uint64_t{0});
    ZT_CHECK_EQ(chunked->stats().host_selected_chunks, where == Where::On ? std::uint64_t{0} : std::uint64_t{2});
  }
}

ZT_TEST(h3_vsa, a_cancel_is_answered_once_a_chunks_scores_are_on_the_host_and_the_job_goes_on) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 34);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::uint64_t one_head = layout.num_slots() * kDim * 2;
  std::unique_ptr<H3VsaAttention> module = make_module(ctx, 0.5, one_head);  // one head a launch: two chunks a layer
  ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
  const Outcome plain = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(plain.status);
  ZT_REQUIRE_EQ(module->stats().chunks, std::uint64_t{2});

  int polls = 0, cancel_at = 0;
  const std::function<bool()> cancel = [&] { return ++polls == cancel_at; };
  CallOptions o;
  o.cancel = &cancel;

  // at the first chunk's scores: nothing of the chunk is selected or attended
  std::uint64_t chunks = module->stats().chunks;
  polls = 0;
  cancel_at = 1;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::Cancelled, "cancelled with the scores on the host");
  ZT_CHECK_EQ(polls, 1);
  ZT_CHECK_EQ(module->stats().chunks, chunks);

  // at the second chunk's: the first chunk was attended and the second was not, and the message says which heads
  polls = 0;
  cancel_at = 2;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::Cancelled, "heads 1..1");
  ZT_CHECK_EQ(polls, 2);
  ZT_CHECK_EQ(module->stats().chunks, chunks + 1);

  // a cancel that is not set is asked once a chunk and the layer is the plain layer's, bit for bit; the cancelled calls left the job usable
  polls = 0;
  cancel_at = 0;
  const Outcome through = attend_layer(ctx, *module, c, o);
  ZT_REQUIRE_OK(through.status);
  ZT_CHECK_EQ(polls, 2);
  ZT_CHECK(through.out == plain.out);
  module->end_job();

  // and with no cancel handed over nothing is asked
  ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
  const Outcome unasked = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(unasked.status);
  ZT_CHECK(unasked.out == plain.out);
  module->end_job();
}

// A layer whose selection runs on the device never has the scores on the host, so it never waits for the device inside the layer and has no
// place of its own to ask a cancel: the block asks where it has the device catch up, which is the cost of the layer's whole queue either way.
ZT_TEST(h3_vsa, a_layer_selected_on_the_device_waits_for_nothing_and_asks_no_cancel_inside_the_layer) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 37);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::uint64_t one_head = layout.num_slots() * kDim * 2;
  std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, 0.5, Where::On, one_head);  // one head a launch: two chunks a layer
  ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
  const Outcome plain = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(plain.status);
  ZT_REQUIRE_EQ(module->stats().chunks, std::uint64_t{2});

  int polls = 0;
  const std::function<bool()> cancel = [&] {
    ++polls;
    return true;  // a cancel that is set: nothing in the layer sees it
  };
  CallOptions o;
  o.cancel = &cancel;
  const Outcome through = attend_layer(ctx, *module, c, o);
  ZT_REQUIRE_OK(through.status);
  ZT_CHECK_EQ(polls, 0);
  ZT_CHECK(through.out == plain.out);
  ZT_CHECK_EQ(module->stats().device_selected_chunks, std::uint64_t{4});
  module->end_job();
}

// The layer with the selection on the device is the layer with the selection on the host, to the bit: the same tables go to the sparse
// attention. Over head counts, video lengths and budgets (every tile kept, to one of sixteen), in chunks of every head and of one head, and
// over a second layer of other data in the same job, which must not find the first one's kept tiles in its tables.
ZT_TEST(h3_vsa, a_layer_selected_on_the_device_is_the_layer_selected_on_the_host_to_the_bit) {
  host::Context ctx = mock_context();
  struct Config {
    std::uint32_t heads;
    std::uint64_t seed;
    std::uint32_t frames, height, width;
    double sparsity;
    bool one_head_chunks;
  };
  const Config configs[] = {{1, 51, 8, 16, 32, 0.5, false}, {3, 52, 8, 16, 32, 0.9, false}, {2, 53, 12, 16, 32, 0.75, true},
                            {2, 54, 8, 16, 32, 0.0, false},  {2, 55, 16, 16, 32, 0.99, true}};
  for (const Config& cfg : configs) {
    const Case first = make_case(cfg.heads, cfg.seed, cfg.frames, cfg.height, cfg.width);
    const Case second = make_case(cfg.heads, cfg.seed + 100, cfg.frames, cfg.height, cfg.width);
    const vsa::TileLayout layout = layout_of(first, cfg.sparsity);
    const std::uint64_t tiled = cfg.one_head_chunks ? layout.num_slots() * kDim * 2 : 256ULL << 20;
    std::printf("  %u heads, %u video tiles, keep %u%s\n", cfg.heads, layout.n_video_tiles(), layout.keep_total(), cfg.one_head_chunks ? ", a head a launch" : "");
    Outcome results[2][2];
    for (const Where where : {Where::Off, Where::On}) {
      std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, cfg.sparsity, where, tiled);
      ZT_REQUIRE_OK(module->begin_job(first.packed, first.veda));
      Outcome& a = results[where == Where::On][0];
      Outcome& b = results[where == Where::On][1];
      a = attend_layer(ctx, *module, first);
      ZT_REQUIRE_OK(a.status);
      b = attend_layer(ctx, *module, second);
      ZT_REQUIRE_OK(b.status);
      ZT_CHECK_EQ(module->stats().host_selected_chunks == 0, where == Where::On);
      module->end_job();
    }
    ZT_CHECK(results[1][0].out == results[0][0].out);
    ZT_CHECK(results[1][1].out == results[0][1].out);
    ZT_CHECK(results[0][0].out != results[0][1].out);  // the two layers are not one layer
  }
}

// An environment variable for the length of a scope (an empty value removes it).
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) { set(value); }
  ~ScopedEnv() { set(""); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

std::vector<char> file_bytes(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

ZT_TEST(h3_vsa, the_selection_tap_writes_the_first_calls_tables_of_the_layers_asked_for_and_nothing_without_its_variable) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 35);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::uint64_t one_head = layout.num_slots() * kDim * 2;
  const std::size_t tiles = layout.n_tiles();
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "zethus_vsa_tap_test";
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);

  // without the variable: nothing is written, and the layer is the plain layer's
  Outcome plain;
  {
    std::unique_ptr<H3VsaAttention> module = make_module(ctx, 0.5, one_head);  // one head a launch: two chunks a layer
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    ZT_REQUIRE_OK(module->begin_step(0, 8, 0.0));
    plain = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(plain.status);
    module->end_job();
    ZT_CHECK(!std::filesystem::exists(dir));
  }

  // with it, for layer 3 (the layer the helper calls) and layer 7 (never called): step 0's two chunks are written, step 1's are not
  const ScopedEnv where("ZETHUS_VSA_TAP_DIR", dir.string());
  const ScopedEnv which("ZETHUS_VSA_TAP_LAYERS", "7, 3");
  // (a job that selects on the device: the tapped layer, which needs the scores on the host, is selected there, and the layers the tap does not
  // read are selected on the device, in the same job and on the same tables)
  std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, 0.5, Where::On, one_head);
  ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
  ZT_REQUIRE_OK(module->begin_step(0, 8, 0.0));
  const Outcome tapped = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(tapped.status);
  ZT_CHECK(tapped.out == plain.out);  // looking changes nothing
  ZT_CHECK_EQ(module->stats().host_selected_chunks, std::uint64_t{2});
  ZT_CHECK_EQ(module->stats().device_selected_chunks, std::uint64_t{0});

  for (std::uint32_t first : {0U, 1U}) {
    const std::string stem = strf("vsa.3.%u", first);
    const std::vector<char> scores = file_bytes(dir / (stem + ".scores.f32"));
    const std::vector<char> index = file_bytes(dir / (stem + ".index.i32"));
    const std::vector<char> count = file_bytes(dir / (stem + ".count.i32"));
    ZT_CHECK_EQ(scores.size(), tiles * tiles * sizeof(float));
    ZT_CHECK_EQ(index.size(), tiles * tiles * sizeof(std::int32_t));
    ZT_CHECK_EQ(count.size(), tiles * sizeof(std::int32_t));
    const std::vector<char> text = file_bytes(dir / (stem + ".json"));
    Result<json::Value> meta = json::parse(std::string(text.data(), text.size()));
    ZT_REQUIRE_OK(meta);
    ZT_CHECK_EQ(meta->find("layer")->as_number().u64, std::uint64_t{3});
    ZT_CHECK_EQ(meta->find("first_head")->as_number().u64, static_cast<std::uint64_t>(first));
    ZT_CHECK_EQ(meta->find("heads")->as_number().u64, std::uint64_t{1});
    ZT_CHECK_EQ(meta->find("tiles")->as_number().u64, static_cast<std::uint64_t>(tiles));
    ZT_CHECK_EQ(meta->find("keep_total")->as_number().u64, static_cast<std::uint64_t>(layout.keep_total()));
    if (index.size() == tiles * tiles * sizeof(std::int32_t)) {
      // the first video query tile's row holds, after the prefix columns, the tiles its regions kept: inside the video tiles and ascending
      const auto* rows = reinterpret_cast<const std::int32_t*>(index.data());
      const std::size_t query = layout.n_prefix_tiles;
      const std::int32_t* row = rows + query * tiles + layout.n_prefix_tiles;
      for (std::uint32_t i = 0; i < layout.keep_total(); ++i) {
        ZT_CHECK(row[i] >= static_cast<std::int32_t>(layout.n_prefix_tiles) && row[i] < static_cast<std::int32_t>(tiles));
        if (i != 0) ZT_CHECK(row[i] > row[i - 1]);
      }
    }
  }
  ZT_CHECK(!std::filesystem::exists(dir / "vsa.7.0.json"));  // a layer that was not called

  // the next model call is not tapped
  std::filesystem::remove_all(dir, ignored);
  ZT_REQUIRE_OK(module->begin_step(1, 8, 0.0));
  const Outcome later = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(later.status);
  ZT_CHECK(later.out == plain.out);  // selected on the device now, the same bits as the host's
  ZT_CHECK_EQ(module->stats().device_selected_chunks, std::uint64_t{2});
  ZT_CHECK(!std::filesystem::exists(dir));
  module->end_job();
  std::filesystem::remove_all(dir, ignored);
}

// A backend that does not have VSA_SELECT (the mock is told so) leaves a job that took the device selection by `Auto` on the host's, for every
// chunk and with the layer's bits, and the receipt says why; a job that insisted on the device fails by name.
ZT_TEST(h3_vsa, a_backend_without_the_device_selection_leaves_the_job_on_the_host_unless_the_device_was_insisted_on) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 38);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const std::uint64_t one_head = layout.num_slots() * kDim * 2;
  const auto make = [&](Where where) {
    VsaOptions options;
    options.sparsity = 0.5;
    options.tiled_bytes = one_head;  // two chunks a layer
    options.device_select = where;
    Result<std::unique_ptr<H3VsaAttention>> made = H3VsaAttention::create(ctx, options);
    ZT_REQUIRE_OK(made);
    return std::move(made).value();
  };

  Outcome plain;
  {
    std::unique_ptr<H3VsaAttention> module = make(Where::Off);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    plain = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(plain.status);
    module->end_job();
  }

  const ScopedEnv refuse("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_VSA_SELECT)));
  {
    std::unique_ptr<H3VsaAttention> module = make(Where::Auto);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    const Outcome through = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(through.status);
    ZT_CHECK(through.out == plain.out);
    const Outcome again = attend_layer(ctx, *module, c);  // a later layer does not ask again
    ZT_REQUIRE_OK(again.status);
    ZT_CHECK(again.out == plain.out);
    const VsaStats& stats = module->stats();
    ZT_CHECK_EQ(stats.chunks, std::uint64_t{4});
    ZT_CHECK_EQ(stats.device_selected_chunks, std::uint64_t{0});
    ZT_CHECK_EQ(stats.host_selected_chunks, std::uint64_t{4});
    ZT_CHECK_EQ(stats.ops, std::uint64_t{11} * stats.chunks);  // the refused operation was not queued, and was asked once
    ZT_CHECK(stats.select_refused.find("ZETHUS_MOCK_REFUSE_OPS") != std::string::npos);
    Result<json::Value> report = json::parse(module->report());
    ZT_REQUIRE_OK(report);
    const json::Value* said = report->find("device_select_refused");
    ZT_REQUIRE(said != nullptr && said->is_string());
    ZT_CHECK(said->as_string().find("ZETHUS_MOCK_REFUSE_OPS") != std::string::npos);
    module->end_job();
    // the next job asks again (a module is the job's, and the backend is the job's backend)
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    ZT_CHECK(module->stats().select_refused.empty());
    module->end_job();
  }
  {
    std::unique_ptr<H3VsaAttention> module = make(Where::On);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    const Outcome refused = attend_layer(ctx, *module, c);
    ZT_CHECK_ERR_MSG(refused.status, Errc::Unsupported, "device selection");
    ZT_CHECK_ERR_MSG(refused.status, Errc::Unsupported, "ZETHUS_MOCK_REFUSE_OPS");
    module->end_job();
  }
}

// `Auto` takes the device where the backend has the operation, and the diagnostic environment variable can ask for either place; an option that
// names a place is not changed by it.
ZT_TEST(h3_vsa, the_environment_variable_decides_only_where_the_option_is_auto) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 39);
  const auto chunks_on_device = [&](Where where) {
    VsaOptions options;
    options.sparsity = 0.5;
    options.device_select = where;
    Result<std::unique_ptr<H3VsaAttention>> made = H3VsaAttention::create(ctx, options);
    ZT_REQUIRE_OK(made);
    std::unique_ptr<H3VsaAttention> module = std::move(made).value();
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    const Outcome o = attend_layer(ctx, *module, c);
    ZT_REQUIRE_OK(o.status);
    const std::uint64_t device = module->stats().device_selected_chunks;
    ZT_CHECK_EQ(device + module->stats().host_selected_chunks, module->stats().chunks);
    module->end_job();
    return device;
  };
  ZT_CHECK_EQ(chunks_on_device(Where::Auto), std::uint64_t{1});  // the mock has the operation
  ZT_CHECK_EQ(chunks_on_device(Where::Off), std::uint64_t{0});
  ZT_CHECK_EQ(chunks_on_device(Where::On), std::uint64_t{1});
  {
    const ScopedEnv off("ZETHUS_H3_VSA_SELECT", "off");
    ZT_CHECK_EQ(chunks_on_device(Where::Auto), std::uint64_t{0});
    ZT_CHECK_EQ(chunks_on_device(Where::On), std::uint64_t{1});
  }
  {
    const ScopedEnv on("ZETHUS_H3_VSA_SELECT", "on");
    ZT_CHECK_EQ(chunks_on_device(Where::Auto), std::uint64_t{1});
    ZT_CHECK_EQ(chunks_on_device(Where::Off), std::uint64_t{0});
  }
  {
    const ScopedEnv other("ZETHUS_H3_VSA_SELECT", "sideways");  // a word it does not know leaves Auto as it is
    ZT_CHECK_EQ(chunks_on_device(Where::Auto), std::uint64_t{1});
  }
}

// A warm layer's cost at a size where the kernels do nothing: the call as a block makes it (the buffers already on the device), timed per
// call after a first one that makes the scratch. Printed with the module's own split of the host's time. A measurement; what it bounds is
// that a call is not dominated by something that is not the layer.
ZT_TEST(h3_vsa, a_warm_layers_call_cost_at_a_small_size_is_printed_by_phase) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 61);
  host::Buffer q = buffer_of(ctx, as_bytes(c.q));
  host::Buffer k = buffer_of(ctx, as_bytes(c.k));
  host::Buffer v = buffer_of(ctx, as_bytes(c.v));
  host::Buffer gate = buffer_of(ctx, as_bytes(c.gate));
  const std::size_t row = static_cast<std::size_t>(c.heads) * kDim;
  const std::vector<std::uint16_t> zeros((static_cast<std::size_t>(c.packed.tokens) + 1) * row, 0);
  host::Buffer out = buffer_of(ctx, as_bytes(zeros));
  AttentionCall call;
  call.context = &ctx;
  call.tokens = c.packed.tokens;
  call.heads = c.heads;
  call.head_dim = kDim;
  call.activation = DType::BF16;
  call.q = &q;
  call.k = &k;
  call.v = &v;
  call.out = &out;
  call.gate = &gate;

  for (const Where where : {Where::Off, Where::On}) {
    std::unique_ptr<H3VsaAttention> module = make_module_at(ctx, 0.5, where);
    ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
    ZT_REQUIRE_OK(module->attend(call));
    ZT_REQUIRE_OK(ctx.synchronize());
    constexpr int kCalls = 8;
    double best = 1e30, total = 0.0;
    for (int i = 0; i < kCalls; ++i) {
      const auto started = std::chrono::steady_clock::now();
      ZT_REQUIRE_OK(module->attend(call));
      ZT_REQUIRE_OK(ctx.synchronize());
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      best = std::min(best, ms);
      total += ms;
    }
    std::printf("  selected %s: %u tokens x %u heads, %u tiles: warm call best %.2f ms, mean %.2f ms over %d calls\n", where_name(where), c.packed.tokens,
                c.heads, module->stats().tiles, best, total / kCalls, kCalls);
    std::printf("  module's host split: %s\n", module->report().c_str());
    module->end_job();
  }
}

ZT_TEST(h3_vsa, the_advice_serves_a_job_the_kernel_can_run_and_says_why_it_cannot_serve_another) {
  host::Context ctx = mock_context();
  std::unique_ptr<H3VsaAttention> module = make_module(ctx, 0.5, 256ULL << 20, true);

  const Case c = make_case(2, 1, 8, 16, 32, false);
  const vsa::TileLayout layout = layout_of(c, 0.5);
  const SparseAdvice advice = module->advise(c.packed, c.veda);
  ZT_CHECK(advice.serves);
  ZT_CHECK(advice.reason.empty());
  ZT_CHECK_EQ(advice.budget_tiles, static_cast<double>(layout.keep_total()));

  // by default `auto` is dense flash at every length (the Lead's ruling), with the budget still reported and the reason on the receipt
  std::unique_ptr<H3VsaAttention> ruled = make_module(ctx, 0.5);
  const SparseAdvice by_ruling = ruled->advise(c.packed, c.veda);
  ZT_CHECK(!by_ruling.serves);
  ZT_CHECK_EQ(by_ruling.budget_tiles, static_cast<double>(layout.keep_total()));
  ZT_CHECK(by_ruling.reason.find("dense flash") != std::string::npos);
  ZT_CHECK(by_ruling.reason.find("'vsa' by name") != std::string::npos);

  // 64 latent frames of 32 x 32 tokens: 512 video tiles and the prefix on top of them, more than the kernel runs
  const Case big = make_case(2, 1, 64, 64, 64, false);
  const SparseAdvice refused = module->advise(big.packed, big.veda);
  ZT_CHECK(!ruled->advise(big.packed, big.veda).serves);
  ZT_CHECK(!refused.serves);
  ZT_CHECK(refused.reason.find("at most 512") != std::string::npos);
  ZT_CHECK_ERR_MSG(module->begin_job(big.packed, big.veda), Errc::Unsupported, "at most 512");
  // a refused job leaves the module outside a job
  AttentionCall call;
  call.context = &ctx;
  ZT_CHECK_ERR_MSG(module->attend(call), Errc::Internal, "outside a job");
}

ZT_TEST(h3_vsa, a_call_the_module_cannot_run_is_refused_by_name) {
  host::Context ctx = mock_context();
  const Case c = make_case(2, 41);
  std::unique_ptr<H3VsaAttention> module = make_module(ctx, 0.5);

  // outside a job
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c).status, Errc::Internal, "outside a job");

  ZT_REQUIRE_OK(module->begin_job(c.packed, c.veda));
  CallOptions o;
  o.activation = DType::F32;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::Unsupported, "bfloat16");
  o = {};
  o.head_dim = 64;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::Unsupported, "heads of 128");
  o = {};
  o.with_gate = false;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::InvalidArgument, "no gate");
  o = {};
  o.spare_row = false;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::InvalidArgument, "spare row");
  o = {};
  o.tokens_delta = 1;
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, c, o).status, Errc::InvalidArgument, "tokens");

  // a layer that has another head count than the layers before it
  const Outcome good = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(good.status);
  Case three = make_case(3, 42);
  ZT_CHECK_ERR_MSG(attend_layer(ctx, *module, three).status, Errc::InvalidArgument, "earlier layers");
  // and a refused call leaves the job usable
  const Outcome after = attend_layer(ctx, *module, c);
  ZT_REQUIRE_OK(after.status);
  ZT_CHECK(after.out == good.out);

  // the options that cannot be run
  VsaOptions tile64;
  tile64.tile = 64;
  ZT_CHECK_ERR_MSG(H3VsaAttention::create(ctx, tile64), Errc::Unsupported, "tiles of 64");
  VsaOptions bad_sparsity;
  bad_sparsity.sparsity = 1.5;
  ZT_CHECK_ERR_MSG(H3VsaAttention::create(ctx, bad_sparsity), Errc::InvalidArgument, "sparsity");
  VsaOptions bad_rate;
  bad_rate.ref_keep_rate = 0.0;
  ZT_CHECK_ERR_MSG(H3VsaAttention::create(ctx, bad_rate), Errc::InvalidArgument, "keep rate");
}

}  // namespace
