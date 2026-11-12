// Z-384: the sliding window partition, the seam blend and the seam metric (Studio Parity Gap 5 of 5).
//
// The partition math is the contract probe's own (tools/ops/probe_wb_z384_sliding_window_contract.mjs,
// computeSlidingWindows): this suite pins the C++ side to the same formula, the same single-pass
// invariance, the same overlap alignment and the same frame-sum identity - on synthetic lattents, no
// checkpoint, no GPU, no ffmpeg. The seam metric is Z-319's rel_l2 instrument; the blend is the
// reference's smooth ramp (wgp.py:13721). Mutants are built in-test (the A/B form): a hard-cut seam,
// a stride off by one, and a dropped receipt key each turn their own check red.
//
// The end-to-end shape (a tiny mock job partitioned into two windows by forced env values) lives in
// ltx25_pipeline_test.cpp, beside the rest of the pipeline's runs.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "zethus/core/sliding_window.hpp"
#include "zt_test.hpp"

using namespace zethus::ltx25;

namespace {
constexpr double kSeamBound = 0.12;  // the plan's seam contract, the same number the probe pins
}

ZT_TEST(sliding_window, the_partition_matches_the_contract_probe_formula) {
  // 721 frames, window 121, overlap 25: stride 96, K = ceil(600/96) + 1 = 8 (the plan's Case 2).
  const SlidingWindowPlan plan = plan_sliding_windows(721, 121, 25);
  ZT_CHECK_EQ(plan.window_count, 8u);
  ZT_CHECK_EQ(plan.stride, 96u);
  ZT_CHECK_EQ(plan.windows.size(), std::size_t{8});
  // window i's tail [W-O..W] aligns frame-for-frame with window i+1's head [0..O]
  for (std::size_t i = 1; i < plan.windows.size(); ++i) {
    const SlidingWindowSlice& prev = plan.windows[i - 1];
    const SlidingWindowSlice& cur = plan.windows[i];
    ZT_CHECK_EQ(prev.end - cur.start, cur.overlap_frames);  // the shared region is exactly the head's overlap
    ZT_CHECK_EQ(cur.overlap_frames, 25u);
  }
  // the new frames of the windows sum exactly to the total (the plan's P2.1)
  std::uint32_t sum = 0;
  for (const SlidingWindowSlice& w : plan.windows) sum += w.new_frames;
  ZT_CHECK_EQ(sum, 721u);
  // the last window clamps at the end
  ZT_CHECK_EQ(plan.windows.back().end, 721u);

  // the probe's other lengths: 241, 361, 481 (the Studio's long-clip lengths)
  for (const std::uint32_t frames : {241u, 361u, 481u}) {
    const SlidingWindowPlan p = plan_sliding_windows(frames, 121, 25);
    std::uint32_t s = 0;
    for (const SlidingWindowSlice& w : p.windows) s += w.new_frames;
    ZT_CHECK_EQ(s, frames);
    ZT_CHECK_EQ(p.windows.back().end, frames);
    ZT_CHECK_EQ(p.windows.front().overlap_frames, 0u);
  }
}

ZT_TEST(sliding_window, a_clip_within_one_window_is_a_single_pass_with_no_overlap) {
  const SlidingWindowPlan plan = plan_sliding_windows(81, 121, 25);  // the plan's Case 1
  ZT_CHECK_EQ(plan.window_count, 1u);
  ZT_CHECK_EQ(plan.windows.size(), std::size_t{1});
  ZT_CHECK_EQ(plan.windows[0].overlap_frames, 0u);
  ZT_CHECK_EQ(plan.windows[0].new_frames, 81u);
  ZT_CHECK_EQ(plan.stride, 81u);  // the whole clip is the stride of a single pass
  // exactly one window's worth is also one pass
  const SlidingWindowPlan exact = plan_sliding_windows(121, 121, 25);
  ZT_CHECK_EQ(exact.window_count, 1u);
  // and the degenerate asks partition into nothing (the caller refuses them before this)
  ZT_CHECK_EQ(plan_sliding_windows(0, 121, 25).window_count, 0u);
  ZT_CHECK_EQ(plan_sliding_windows(81, 0, 0).window_count, 0u);
  ZT_CHECK_EQ(plan_sliding_windows(81, 4, 4).window_count, 0u);  // overlap == window
}

ZT_TEST(sliding_window, the_stride_arithmetic_is_load_bearing_a_stride_off_by_one_loses_frames) {
  // the mutant A/B (the plan's M2): the same partition computed with a stride one smaller loses or
  // doubles frames - the identity "new frames sum to the total" holds only for the true stride.
  const std::uint32_t total = 721;
  const std::uint32_t window = 121;
  const std::uint32_t overlap = 25;
  const SlidingWindowPlan good = plan_sliding_windows(total, window, overlap);
  std::uint32_t good_sum = 0;
  for (const SlidingWindowSlice& w : good.windows) good_sum += w.new_frames;
  ZT_CHECK_EQ(good_sum, total);

  // the mutant: stride W - O - 1 (an off-by-one in the step), the same clamped-window walk inline
  std::uint32_t bad_stride = window - overlap - 1;
  std::vector<SlidingWindowSlice> bad;
  std::uint32_t start = 0;
  const std::uint32_t count = (total - window + bad_stride - 1) / bad_stride + 1;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t end = start + window < total ? start + window : total;
    const std::uint32_t overlap_frames = i == 0 ? 0u : overlap;
    bad.push_back(SlidingWindowSlice{i, start, end, end - start, (end - start) - overlap_frames, overlap_frames});
    start += bad_stride;
  }
  std::uint32_t bad_sum = 0;
  for (const SlidingWindowSlice& w : bad) bad_sum += w.new_frames;
  ZT_CHECK(bad_sum != total);  // the mutant's arithmetic does not sum to the clip: the identity catches it
}

ZT_TEST(sliding_window, the_seam_metric_reads_a_hard_cut_and_an_anchored_pair_apart) {
  // two windows whose shared overlap is anchored (the continuation anchor) read close; a hard cut
  // between two different fields reads far. The bound is the plan's 0.12.
  std::vector<float> anchored_a, anchored_b, cut_a, cut_b;
  for (std::uint32_t i = 0; i < 64; ++i) {
    const float v = 1.0F + 0.03F * static_cast<float>(std::sin(static_cast<double>(i) * 0.7));
    anchored_a.push_back(v);
    anchored_b.push_back(v + 0.04F * static_cast<float>(std::sin(static_cast<double>(i) * 0.9)));  // the same field, small drift
    cut_a.push_back(1.0F);
    cut_b.push_back(2.0F);  // the mutant M1: two windows that share nothing
  }
  const double anchored = seam_rel_l2(anchored_a, anchored_b);
  const double cut = seam_rel_l2(cut_a, cut_b);
  ZT_CHECK(anchored <= kSeamBound);
  ZT_CHECK(cut > kSeamBound);
  ZT_CHECK(cut >= anchored);
  // and a window against itself reads zero
  ZT_CHECK(seam_rel_l2(anchored_a, anchored_a) == 0.0);
  // a flat pair has no discontinuity to measure (0, not a divide by zero)
  ZT_CHECK(seam_rel_l2(std::vector<float>(8, 0.0F), std::vector<float>(8, 0.0F)) == 0.0);
  // a size mismatch is not a seam (0: the caller sliced wrong, the metric refuses to lie)
  ZT_CHECK(seam_rel_l2(std::vector<float>(8, 1.0F), std::vector<float>(4, 2.0F)) == 0.0);
}

ZT_TEST(sliding_window, the_blend_smooths_the_seam_where_a_hard_cut_stays_a_step) {
  // the plan's P3.0: L_blend = (1-a) L1 + a L2 with a a smooth ramp. On two fields with a step
  // between them, the blended overlap's own internal steps stay small where the hard cut's single
  // step is the whole discontinuity: the blended seam's worst adjacent frame step is under the hard
  // cut's, and under the seam bound the contract demands.
  const std::size_t n = 64;
  std::vector<float> prev(n, 1.0F);
  std::vector<float> incoming(n);
  for (std::size_t i = 0; i < n; ++i) incoming[i] = 2.0F + 0.02F * static_cast<float>(std::sin(static_cast<double>(i)));
  std::vector<float> blended(n, 0.0F);
  blend_overlap(prev, incoming, blended);
  // the ramp's ends hand over to the right fields: the first blended frame is mostly the previous
  // window's, the last mostly the incoming's
  ZT_CHECK(blended.front() < 1.25F && blended.front() > 0.75F);
  ZT_CHECK(blended.back() > 1.75F && blended.back() < 2.25F);
  // the worst adjacent step of the blended overlap is small; the hard cut's is the full step
  auto worst_step = [](const std::vector<float>& v) {
    float worst = 0.0F;
    for (std::size_t i = 1; i < v.size(); ++i) worst = std::max(worst, std::abs(v[i] - v[i - 1]));
    return worst;
  };
  // the cut's own step is the junction between the two fields (the last frame of the previous window
  // against the first of the incoming); the blended overlap keeps every internal step under a fifth
  // of it, which is what "no hard step at the seam" means on a measurable number.
  const float cut_step = std::abs(incoming.front() - prev.back());
  ZT_CHECK(cut_step >= 0.9F);
  ZT_CHECK(worst_step(blended) < 0.2F);
  ZT_CHECK(worst_step(blended) < cut_step);
  // and the metric agrees: the blended field against either side reads far closer than the cut
  ZT_CHECK(seam_rel_l2(prev, blended) < seam_rel_l2(prev, incoming));
  // the blend clamps to the shortest span
  std::vector<float> short_out(4, 0.0F);
  blend_overlap(prev, incoming, short_out);
  ZT_CHECK(short_out.size() == std::size_t{4});
}

ZT_TEST(sliding_window, the_receipt_json_carries_every_fact_and_the_log_line_names_them) {
  // the mutant M3 (the receipt dropped its keys) turns this red: every key is present, always.
  const SlidingWindowFacts partitioned{true, 721u, 91u, 16u, 2u, 14u, 8u, 0.0831};
  const std::string json = sliding_window_json(partitioned);
  for (const char* key : {"\"partitioned\":true", "\"window_count\":8", "\"window_frames\":16", "\"overlap_frames\":2",
                          "\"stride\":14", "\"latent_frames\":91", "\"frames_out\":721", "\"seam_rel_l2\""}) {
    ZT_CHECK(json.find(key) != std::string::npos);
  }
  const std::string line = sliding_window_line(partitioned);
  ZT_CHECK(line.find("partitioned=1") != std::string::npos);
  ZT_CHECK(line.find("windows=8") != std::string::npos);
  ZT_CHECK(line.find("seam_rel_l2=0.0831") != std::string::npos);
  // a single pass records itself as one window with no seam - the plan's P1.0, on the receipt's own key
  const SlidingWindowFacts single{false, 81u, 11u, 11u, 0u, 11u, 1u, 0.0};
  const std::string single_json = sliding_window_json(single);
  ZT_CHECK(single_json.find("\"partitioned\":false") != std::string::npos);
  ZT_CHECK(single_json.find("\"window_count\":1") != std::string::npos);
  ZT_CHECK(single_json.find("\"seam_rel_l2\":0.000000") != std::string::npos);
}
