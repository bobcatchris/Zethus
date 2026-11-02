// Z-319: the tiling choice a decode too large for one pass takes, and the submit-time predicate that admits it. Pure arithmetic on the
// decoder plan (ltx25_video_vae.hpp: plan_tiled_decode), so the same numbers the decode call acts on are the ones a request is judged by -
// no device, no weights, no card. The numeric seam comparison needs a backend and is authored as the seam probe instead (item 3f).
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

std::uint64_t tile_worst(const VideoDecoderPlan& plan, VideoExtent latent, const VideoTiling& tiling) {
  std::uint64_t worst = 0;
  const std::uint32_t cols = tiling.tile_cols ? (latent.width + tiling.tile_cols - 1) / tiling.tile_cols : 1;
  const std::uint32_t rows = tiling.tile_rows ? (latent.height + tiling.tile_rows - 1) / tiling.tile_rows : 1;
  const std::uint32_t frames = tiling.tile_frames ? (latent.frames + tiling.tile_frames - 1) / tiling.tile_frames : 1;
  for (std::uint32_t f = 0; f < frames; ++f) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t c = 0; c < cols; ++c) {
        VideoExtent tile = latent;
        if (tiling.tile_frames) tile.frames = std::min(tiling.tile_frames + tiling.overlap_frames, latent.frames);
        if (tiling.tile_rows) tile.height = std::min(tiling.tile_rows + tiling.overlap_rows, latent.height);
        if (tiling.tile_cols) tile.width = std::min(tiling.tile_cols + tiling.overlap_cols, latent.width);
        worst = std::max(worst, plan.peak_elements(tile));
      }
    }
  }
  return worst;
}

}  // namespace

ZT_TEST(ltx25_tiled_decode, the_four_refused_pairs_are_tiled_and_every_tile_passes_the_limit) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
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
    ZT_CHECK(choice.tile_peak <= kLimit);                        // every tile is inside the operations' index
    ZT_CHECK(choice.tile_peak < choice.whole_peak);              // and the tiling is what bought that
    ZT_CHECK(choice.tiles >= 2);
    if (choice.tiling) {
      // split_spatial makes tiles of size (the last one clipped), each starting overlap before the previous ended: no tile is wider than
      // size + overlap, so the chooser's peak must sit under that independent bound, and the width is the axis it split.
      const std::uint64_t bound = plan.peak_elements(VideoExtent{latent.frames, latent.height, choice.tiling->tile_cols + choice.tiling->overlap_cols});
      ZT_CHECK(choice.tile_peak <= bound);
      ZT_CHECK(choice.tile_peak > 0);
      ZT_CHECK(choice.tiling->tile_cols != 0);                   // the width first, as the row's arithmetic says
    }
  }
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
  ZT_CHECK(choice.tiling->overlap_cols < choice.tiling->tile_cols);
  ZT_CHECK(choice.tiling->overlap_cols == 2);                     // the seam the pipeline passes
  ZT_CHECK(choice.tile_peak <= kLimit);
}
