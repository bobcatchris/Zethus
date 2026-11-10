// Z-319: the tiling choice a decode too large for one pass takes, and the submit-time predicate that admits it. Pure arithmetic on the
// decoder plan (ltx25_video_vae.hpp: plan_tiled_decode), so the same numbers the decode call acts on are the ones a request is judged by -
// no device, no weights, no card. The numeric seam comparison needs a backend and is authored as the seam probe instead (item 3f).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "zethus/core/ltx25_video_vae.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr std::uint64_t kLimit = (std::uint64_t{1} << 31) - 1;  // detail::kVaeMaxElements

// The four pairs Z-318 refuses: a 30 s chip (721 frames) at 16:9, 9:16, 1:1 and 4:3, as the latent extent the pipeline derives.
VideoExtent latent_of(std::uint32_t width, std::uint32_t height, std::uint32_t frames) {
  VideoExtent latent;
  latent.frames = frames == 0 ? 0 : (frames - 1) / 8 + 1;
  latent.height = ((height + 63) / 64) * 64 / 32;
  latent.width = ((width + 63) / 64) * 64 / 32;
  return latent;
}

// The engine's split of one axis (video_vae/tiling.py), typed again here so the chooser's arithmetic is checked against a second copy:
// tiles of `size`, each starting `overlap` before the one before it ended, the last clipped to the axis, and a temporal tile but the
// first starting one latent frame earlier.
struct Span {
  std::uint32_t begin, end;
};

std::vector<Span> split_axis(std::uint32_t length, std::uint32_t size, std::uint32_t overlap, bool temporal) {
  if (size == 0 || length <= size) return {{0, length}};
  const std::uint32_t amount = (length + size - 2 * overlap - 1) / (size - overlap);
  std::vector<Span> out;
  for (std::uint32_t i = 0; i < amount; ++i) {
    const std::uint32_t begin = i * (size - overlap);
    out.push_back({begin, i + 1 == amount ? length : begin + size});
  }
  if (temporal) {
    for (std::size_t i = 1; i < out.size(); ++i) out[i].begin -= 1;
  }
  return out;
}

// What a tile is fed along one axis: its span and the halo on each side that has a neighbour.
std::uint32_t fed_length(const Span& span, std::uint32_t length, std::uint32_t halo) {
  return (span.end - span.begin) + std::min(halo, span.begin) + std::min(halo, length - span.end);
}

// The largest tensor any tile of `tiling` holds, with the tiles fed their halo (fed) or cut bare (the tiling before Z-319's halo).
std::uint64_t worst_peak(const VideoDecoderPlan& plan, VideoExtent latent, const VideoTiling& tiling, bool fed) {
  const VideoHalo halo = fed ? plan.halo() : VideoHalo{};
  std::uint64_t worst = 0;
  for (const Span& f : split_axis(latent.frames, tiling.tile_frames, tiling.overlap_frames, true)) {
    for (const Span& r : split_axis(latent.height, tiling.tile_rows, tiling.overlap_rows, false)) {
      for (const Span& c : split_axis(latent.width, tiling.tile_cols, tiling.overlap_cols, false)) {
        const VideoExtent tile{fed_length(f, latent.frames, halo.frames), fed_length(r, latent.height, halo.rows),
                               fed_length(c, latent.width, halo.cols)};
        worst = std::max(worst, plan.peak_elements(tile));
      }
    }
  }
  return worst;
}

// The halo derived the other way round from VideoDecoderPlan::halo(): walk the steps from the pixels back to the latent, asking at each
// how many of its input positions the positions the next step reads. A convolution reads one more either side; undoing a pixel shuffle
// of block b leaves the quotient rounded up (b output positions sit on every input position), the dropped frame not counted.
std::array<std::uint64_t, 3> halo_by_cone(const VideoDecoderPlan& plan) {
  std::array<std::uint64_t, 3> need{0, 0, 0};
  for (std::size_t i = plan.steps.size(); i-- > 0;) {
    const VaeStep& s = plan.steps[i];
    for (std::size_t axis = 0; axis < 3; ++axis) {
      switch (s.kind) {
        case VaeStepKind::ConvIn:
        case VaeStepKind::ConvOut: need[axis] += 1; break;
        case VaeStepKind::ResBlocks: need[axis] += 2ULL * s.layers; break;
        case VaeStepKind::Upsample: need[axis] = (need[axis] + s.block[axis] - 1) / s.block[axis] + 1; break;
        case VaeStepKind::Unpatchify: need[axis] = (need[axis] + s.block[axis] - 1) / s.block[axis]; break;
        case VaeStepKind::NormAct: break;
      }
    }
  }
  return need;
}

}  // namespace

ZT_TEST(ltx25_tiled_decode, the_four_refused_pairs_are_tiled_in_time_and_every_fed_tile_passes_the_limit) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoHalo halo = plan.halo();
  struct Pair {
    const char* name;
    std::uint32_t width, height;
  } pairs[] = {{"16:9", 832, 512}, {"9:16", 512, 832}, {"1:1", 640, 640}, {"4:3", 576, 768}};
  for (const Pair& pair : pairs) {
    const VideoExtent latent = latent_of(pair.width, pair.height, 721);
    const DecodeChoice choice = plan_tiled_decode(plan, latent, 2);
    ZT_CHECK(choice.fits);                                       // admitted
    ZT_CHECK(choice.tiling.has_value());                         // and by the tiled path
    ZT_CHECK(choice.whole_peak > kLimit);                        // the whole decode is exactly what cannot run
    ZT_CHECK(choice.tile_peak <= kLimit);                        // every tile, as it is fed, is inside the operations' index
    ZT_CHECK(choice.tile_peak < choice.whole_peak);              // and the tiling is what bought that
    ZT_CHECK_EQ(choice.tiles, 3u);                               // with the halo: 3 tiles, so 2 seams
    // Without the halo (VideoHalo{}: the chooser as it was before Z-319's halo) the smallest tiling that fits halves the columns, and the engine's own
    // split of a halved axis at an overlap of 2 is three tiles, not two (a tile of ceil(L/2) units advances by tile - overlap, so two do not reach L):
    // 3 tiles, 2 seams, the same count as with the halo. ZCode-2's table (17:40) counted the halving as 2 tiles and 1 seam; the engine's split is the
    // count that counts. What the halo changes is the axis (the columns before, the frames now) and the work, not the number of seams.
    const DecodeChoice bare = plan_tiled_decode(plan, latent, 2, 0, VideoHalo{});
    ZT_CHECK(bare.fits);
    ZT_CHECK(bare.tiling.has_value());
    ZT_CHECK_EQ(bare.tiles, 3u);
    if (bare.tiling) {
      std::printf("[ltx25_tiled_decode] %s without the halo: %u tiles cut in columns (tile %u), worst %.3f G elements\n", pair.name, bare.tiles,
                  bare.tiling->tile_cols, static_cast<double>(bare.tile_peak) / 1e9);
      ZT_CHECK(bare.tiling->tile_cols != 0);
      ZT_CHECK(bare.tiling->tile_rows == 0);
      ZT_CHECK(bare.tiling->tile_frames == 0);
      ZT_CHECK(bare.tiling->halo.has_value());                   // the tiling carries the halo it was planned with, so a decode of it agrees
    }
    if (choice.tiling) {
      ZT_CHECK(!choice.tiling->halo.has_value());                // the product's own leaves it unset: the plan's halo is read at the decode
      // A tile fed sixteen latent units beyond itself on each side is as wide as the whole axis when the axis has 26 columns or 26 rows
      // (the widest these pairs make is 26), so no spatial cut changes what is held: it is the frames, the long axis, that are cut.
      ZT_CHECK(choice.tiling->tile_frames != 0);
      ZT_CHECK(choice.tiling->tile_rows == 0);
      ZT_CHECK(choice.tiling->tile_cols == 0);
      // The chooser's peak is the largest fed tile's, against a second copy of the engine's split and of the halo's arithmetic; and the
      // halo is what makes it larger than the same tiles cut bare (which is what the chooser admitted before Z-319's halo).
      ZT_CHECK_EQ(choice.tile_peak, worst_peak(plan, latent, *choice.tiling, true));
      ZT_CHECK(choice.tile_peak > worst_peak(plan, latent, *choice.tiling, false));
      // No fed tile is longer than its frames, the extra frame the engine's split gives it, and the halo on each side.
      const std::uint32_t longest = std::min(latent.frames, choice.tiling->tile_frames + 1 + 2 * halo.frames);
      ZT_CHECK(choice.tile_peak <= plan.peak_elements(VideoExtent{longest, latent.height, latent.width}));
      std::printf("[ltx25_tiled_decode] %s at 721 frames: latent %ux%ux%u, whole %.3f G elements, tile %u+%u frames x %u tiles, fed worst %.3f G (limit %.3f G), bare worst %.3f G\n",
                  pair.name, latent.frames, latent.height, latent.width, static_cast<double>(choice.whole_peak) / 1e9, choice.tiling->tile_frames,
                  choice.tiling->overlap_frames, choice.tiles, static_cast<double>(choice.tile_peak) / 1e9, static_cast<double>(kLimit) / 1e9,
                  static_cast<double>(worst_peak(plan, latent, *choice.tiling, false)) / 1e9);
    }
  }
}

// The halo is the plan's own reach: the 22B decoder's 3x3x3 convolutions (conv_in, res blocks, one in every upsample, conv_out) and its
// pixel shuffles put the contaminated edge of a tile 484 output pixels deep and 108 output frames deep, which is sixteen latent rows
// or columns (32 pixels each) and fourteen latent frames (8 frames each). Walked the other way, from the pixels back to the latent, the
// same plan gives the same numbers.
ZT_TEST(ltx25_tiled_decode, the_halo_is_the_plans_own_reach) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoHalo halo = plan.halo();
  const std::array<std::uint64_t, 3> cone = halo_by_cone(plan);
  ZT_CHECK_EQ(std::uint64_t{halo.frames}, cone[0]);
  ZT_CHECK_EQ(std::uint64_t{halo.rows}, cone[1]);
  ZT_CHECK_EQ(std::uint64_t{halo.cols}, cone[2]);
  ZT_CHECK_EQ(halo.rows, 16u);
  ZT_CHECK_EQ(halo.cols, 16u);
  ZT_CHECK_EQ(halo.frames, 14u);
  std::printf("[ltx25_tiled_decode] the 22B decoder's halo: %u latent frames, %u rows, %u columns (by the cone %llu, %llu, %llu)\n", halo.frames,
              halo.rows, halo.cols, static_cast<unsigned long long>(cone[0]), static_cast<unsigned long long>(cone[1]),
              static_cast<unsigned long long>(cone[2]));
}

ZT_TEST(ltx25_tiled_decode, the_pairs_that_run_whole_today_stay_whole) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  struct Pair {
    const char* name;
    std::uint32_t width, height, frames;
  } pairs[] = {{"768x576 at 601", 768, 576, 601}, {"832x384 at 721", 832, 384, 721}};
  for (const Pair& pair : pairs) {
    const VideoExtent latent = latent_of(pair.width, pair.height, pair.frames);
    const DecodeChoice choice = plan_tiled_decode(plan, latent, 2);
    ZT_CHECK(check_decode_geometry(plan, latent).ok());          // the whole decode is accepted, as before this change
    ZT_CHECK(choice.fits);
    ZT_CHECK(!choice.tiling.has_value());                        // and nothing is tiled: the path, and its bits, are unchanged
    ZT_CHECK_EQ(choice.whole_peak, plan.peak_elements(latent));
  }
}

ZT_TEST(ltx25_tiled_decode, the_predicate_reads_both_sides_of_the_limit) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  // one element under the limit is the whole decode; the four pairs are over it and are tiled
  ZT_CHECK(check_decode_geometry(plan, latent_of(832, 384, 721)).ok());
  ZT_CHECK(!check_decode_geometry(plan, latent_of(832, 512, 721)).ok());
  ZT_CHECK(!plan_tiled_decode(plan, latent_of(832, 512, 721), 2).tiling.has_value() == false);
}

ZT_TEST(ltx25_tiled_decode, the_peak_limit_is_the_second_predicate) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent small = latent_of(832, 384, 721);            // fits the element limit whole
  const std::uint64_t whole = plan.peak_elements(small);
  // a peak bound under the whole decode's own peak must tile it, although the element limit says it fits
  const DecodeChoice bounded = plan_tiled_decode(plan, small, 2, whole * 4 - 4);
  ZT_CHECK(bounded.fits);
  ZT_CHECK(bounded.tiling.has_value());
  ZT_CHECK(bounded.tile_peak * 4 <= whole * 4 - 4);
  // and a bound nothing can meet refuses it rather than admitting a decode that would spill
  const DecodeChoice impossible = plan_tiled_decode(plan, small, 2, 4096);
  ZT_CHECK(!impossible.fits);
}

// M1-044: the best effort. A bound nothing meets still gets the tiling with the smallest worst tile when the caller asks for it, and nothing changes when the
// whole decode fits or a tiling passes.
ZT_TEST(ltx25_tiled_decode, a_best_effort_choice_names_the_finest_cut_when_nothing_passes) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent latent = latent_of(832, 512, 481);
  const std::uint64_t whole = plan.peak_elements(latent);
  const DecodeChoice refused = plan_tiled_decode(plan, latent, 2, 4096);
  ZT_CHECK(!refused.fits);
  ZT_CHECK(!refused.tiling.has_value());
  const DecodeChoice best = plan_tiled_decode(plan, latent, 2, 4096, std::nullopt, true);
  ZT_CHECK(!best.fits);                  // the bound is still not met
  ZT_REQUIRE(best.tiling.has_value());   // but the finest cut is named
  ZT_CHECK(best.tile_peak < whole);
  ZT_CHECK(best.tile_peak * 4 > 4096);
  ZT_CHECK(best.tiles >= 2);
  // no bound that a tiling meets is met by a smaller worst tile than the one named: with the bound at the named tile's own peak, the plain chooser takes a cut of its size
  const DecodeChoice at_best = plan_tiled_decode(plan, latent, 2, best.tile_peak * 4);
  ZT_CHECK(at_best.fits);
  ZT_CHECK(at_best.tile_peak <= best.tile_peak);
  // when the whole decode fits, or a tiling passes, the answer is the same with the flag as without it
  const std::uint64_t roomy = whole * 4 - 4;
  const DecodeChoice a = plan_tiled_decode(plan, latent, 2, roomy);
  const DecodeChoice b = plan_tiled_decode(plan, latent, 2, roomy, std::nullopt, true);
  ZT_CHECK_EQ(a.fits, b.fits);
  ZT_CHECK_EQ(a.tiles, b.tiles);
  ZT_CHECK_EQ(a.tile_peak, b.tile_peak);
  ZT_CHECK(a.tiling.has_value() == b.tiling.has_value());
  const VideoExtent tiny = latent_of(256, 256, 17);
  ZT_CHECK(!plan_tiled_decode(plan, tiny, 2, 0, std::nullopt, true).tiling.has_value());  // fits whole: no tiling, flag or not
  // a clip whose every cut leaves a tile as large as the whole decode (832x512 at 121 frames: the halo is as long as the axis) is not cut at all, with the flag or without
  const VideoExtent short_clip = latent_of(832, 512, 121);
  const DecodeChoice nothing_to_gain = plan_tiled_decode(plan, short_clip, 2, 4096, std::nullopt, true);
  ZT_CHECK(!nothing_to_gain.fits);
  ZT_CHECK(!nothing_to_gain.tiling.has_value());
}

ZT_TEST(ltx25_tiled_decode, an_extent_no_tiling_can_finish_is_refused) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  VideoExtent absurd{1, 1, 1};
  absurd.frames = 1;
  absurd.height = 1;
  absurd.width = 1u << 20;                                        // a width no 8-way split brings under the limit
  const DecodeChoice choice = plan_tiled_decode(plan, absurd, 2);
  ZT_CHECK(!choice.fits);
  ZT_CHECK(!choice.tiling.has_value());
}

ZT_TEST(ltx25_tiled_decode, the_seam_is_never_as_large_as_its_tile) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent latent = latent_of(832, 512, 721);
  const DecodeChoice choice = plan_tiled_decode(plan, latent, 2);
  ZT_REQUIRE(choice.tiling.has_value());
  ZT_CHECK(choice.tiling->overlap_frames < choice.tiling->tile_frames);
  ZT_CHECK(choice.tiling->overlap_frames == 2);                   // the seam the pipeline passes
  ZT_CHECK(choice.tile_peak <= kLimit);
}

// Where the axis is long enough for a tile to be narrower than the axis with its halo on, a spatial cut still buys something, and what
// it costs is the halo: no fed tile is wider than its own columns and sixteen more on each side. (10 latent frames make 73 output
// frames, and 300 columns of 16 rows of that is over the limit whole.)
ZT_TEST(ltx25_tiled_decode, a_latent_wide_enough_is_cut_in_width_and_each_tile_pays_the_halo) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoHalo halo = plan.halo();
  const VideoExtent latent{10, 16, 300};
  const DecodeChoice choice = plan_tiled_decode(plan, latent, 2);
  ZT_REQUIRE(choice.whole_peak > kLimit);
  ZT_REQUIRE(choice.fits);
  ZT_REQUIRE(choice.tiling.has_value());
  ZT_CHECK(choice.tiling->tile_cols != 0);                        // the width first
  ZT_CHECK(choice.tiling->tile_rows == 0);
  ZT_CHECK(choice.tiling->tile_frames == 0);
  ZT_CHECK_EQ(choice.tile_peak, worst_peak(plan, latent, *choice.tiling, true));
  ZT_CHECK(choice.tile_peak <= plan.peak_elements(VideoExtent{10, 16, std::min(latent.width, choice.tiling->tile_cols + 2 * halo.cols)}));
  ZT_CHECK(choice.tile_peak > worst_peak(plan, latent, *choice.tiling, false));
  ZT_CHECK(choice.tile_peak <= kLimit);
}

// The chooser admits a cut by what its tiles hold as they are fed. A bound that the bare tiles of the first cut meet and the fed tiles do
// not must send it to a finer cut (before the halo it would have taken the first), and what it returns must hold the bound as fed.
ZT_TEST(ltx25_tiled_decode, a_cut_whose_bare_tiles_fit_but_whose_fed_tiles_do_not_is_not_taken) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  const VideoExtent latent{10, 16, 300};
  const DecodeChoice first = plan_tiled_decode(plan, latent, 2);
  ZT_REQUIRE(first.tiling.has_value());
  const std::uint64_t bare = worst_peak(plan, latent, *first.tiling, false);
  ZT_REQUIRE(bare < first.tile_peak);
  const DecodeChoice squeezed = plan_tiled_decode(plan, latent, 2, bare * 4);  // the bare tiles of the first cut meet it, the fed ones do not
  ZT_REQUIRE(squeezed.fits);
  ZT_REQUIRE(squeezed.tiling.has_value());
  ZT_CHECK(squeezed.tiling->tile_cols < first.tiling->tile_cols);               // a finer cut than the first
  ZT_CHECK(squeezed.tile_peak <= bare);                                         // holds the bound as it is fed
  ZT_CHECK_EQ(squeezed.tile_peak, worst_peak(plan, latent, *squeezed.tiling, true));
}