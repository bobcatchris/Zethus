// Z-384 (Studio Parity Gap 5 of 5): the sliding temporal window partition for long clips, the seam
// blend between adjacent windows, and the seam metric. The reference renders long video in a sliding
// window (wgp.py:13721): overlapping sub-windows of W frames with an overlap O and stride W - O,
// the seam between windows blended with a smooth ramp. Until this module the Studio's native core
// ran the whole latent as one piece (Z-319 tiled the decode, the denoise stayed monolithic).
//
// The partition math is the contract probe's own (tools/ops/probe_wb_z384_sliding_window_contract.mjs,
// computeSlidingWindows): K = ceil((F - W) / (W - O)) + 1 for F > W, a single window with no overlap
// for F <= W, the last window clamped at the end, and the new frames of the windows summing to F.
// The units are the caller's (the pipeline partitions the stage-2 latent's frames; the probe pins
// output frames - the formula is unit-agnostic). Pure arithmetic: no device, no checkpoint.
#ifndef ZETHUS_CORE_SLIDING_WINDOW_HPP
#define ZETHUS_CORE_SLIDING_WINDOW_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace zethus::ltx25 {

// One window of the partition: the frame range it covers, how many frames of it are new (its first
// window contributes everything; every later window contributes its length minus the overlap it
// shares with the window before it).
struct SlidingWindowSlice {
  std::uint32_t index{0};
  std::uint32_t start{0};         // the window's first frame, in the caller's units
  std::uint32_t end{0};           // one past the last frame (clamped at the total)
  std::uint32_t length{0};        // end - start
  std::uint32_t new_frames{0};    // length - overlap (the window's own contribution)
  std::uint32_t overlap_frames{0};// 0 for the first window, O for the rest
};

// The partition of `total` frames into windows of `window` frames with `overlap` shared frames.
// The overlap must be smaller than the window; a total within one window is a single pass.
struct SlidingWindowPlan {
  std::uint32_t total{0};
  std::uint32_t window{0};
  std::uint32_t overlap{0};
  std::uint32_t stride{0};      // window - overlap
  std::uint32_t window_count{0};// K (1 for a single pass)
  std::vector<SlidingWindowSlice> windows;
};

SlidingWindowPlan plan_sliding_windows(std::uint32_t total, std::uint32_t window, std::uint32_t overlap);

// The relative L2 norm Z-319's instrument uses: ||reference - candidate|| / ||reference||. The seam
// metric between two windows' latents over their shared overlap. 0.0 when the reference is all
// zeros (both flat: no discontinuity to measure).
double seam_rel_l2(std::span<const float> reference, std::span<const float> candidate);

// Blends `incoming`'s frames over `previous`'s with a raised-cosine alpha ramp (the reference's
// linear/cosine seam blend): out[i] = (1 - a(i)) * previous[i] + a(i) * incoming[i], a(i) running
// 0 -> 1 smoothly across the overlap, so the seam carries no hard step. The three spans are one
// overlap's worth of frames (already sliced by the caller, any token layout).
void blend_overlap(std::span<const float> previous, std::span<const float> incoming, std::span<float> out);

// The facts a finished job records (the receipt's "sliding_window", the Z-371 decode_tiling pattern):
// whether the run partitioned, the partition's numbers in the units the run partitioned (the
// pipeline: latent frames; the job's output frames echoed beside them), and the worst seam metric
// across the seams (0.0 for a single pass, which has no seam).
struct SlidingWindowFacts {
  bool partitioned{false};
  std::uint32_t frames_out{0};       // the job's output frames
  std::uint32_t latent_frames{0};    // the latent extent the run partitioned
  std::uint32_t window_frames{0};    // W, latent units
  std::uint32_t overlap_frames{0};   // O, latent units
  std::uint32_t stride{0};           // W - O, latent units
  std::uint32_t window_count{0};     // K
  double seam_rel_l2{0.0};           // the worst seam's metric (0.0 for a single pass)
};

// The object the finished event carries as "sliding_window" (JSON text): partitioned, window_count,
// window_frames, overlap_frames, stride, latent_frames, frames_out, seam_rel_l2. One key for each
// fact, and always all of them.
std::string sliding_window_json(const SlidingWindowFacts& facts);

// The one log line for the session log: "sliding_window partitioned=1 windows=4 window=12 overlap=2
// stride=10 latent=43 frames=337 seam_rel_l2=0.0831" (partitioned=0: windows=1, no seam).
std::string sliding_window_line(const SlidingWindowFacts& facts);

// -------------------------------------------------------------------------------------------- implementation
// Inline: the module is pure arithmetic over small vectors, and the pipeline and the tests include
// one header for all of it.

inline SlidingWindowPlan plan_sliding_windows(std::uint32_t total, std::uint32_t window, std::uint32_t overlap) {
  SlidingWindowPlan plan;
  plan.total = total;
  plan.window = window;
  plan.overlap = overlap;
  if (total == 0 || window == 0 || overlap >= window) {
    return plan;  // a degenerate ask partitions into nothing; the caller refuses it before this
  }
  if (total <= window) {
    // Single-pass invariance: one window, no overlap, everything new.
    plan.stride = total;
    plan.window_count = 1;
    plan.windows.push_back(SlidingWindowSlice{0, 0, total, total, total, 0});
    return plan;
  }
  plan.stride = window - overlap;
  plan.window_count = (total - window + plan.stride - 1) / plan.stride + 1;  // ceil((F - W) / (W - O)) + 1
  std::uint32_t start = 0;
  for (std::uint32_t i = 0; i < plan.window_count; ++i) {
    const bool first = i == 0;
    const bool last = i == plan.window_count - 1;
    const std::uint32_t end = start + window < total ? start + window : total;
    const std::uint32_t length = end - start;
    const std::uint32_t overlap_frames = first ? 0 : overlap;
    plan.windows.push_back(SlidingWindowSlice{i, start, end, length, length - overlap_frames, overlap_frames});
    if (last) break;
    start += plan.stride;
  }
  return plan;
}

inline double seam_rel_l2(std::span<const float> reference, std::span<const float> candidate) {
  if (reference.size() != candidate.size() || reference.empty()) return 0.0;
  double diff = 0.0;
  double base = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double d = static_cast<double>(reference[i]) - static_cast<double>(candidate[i]);
    diff += d * d;
    base += static_cast<double>(reference[i]) * static_cast<double>(reference[i]);
  }
  if (base == 0.0) return 0.0;  // both flat: no discontinuity to measure
  const double norm = diff / base;
  return norm < 0.0 ? 0.0 : norm;
}

inline void blend_overlap(std::span<const float> previous, std::span<const float> incoming, std::span<float> out) {
  const std::size_t bounded = previous.size() < incoming.size() ? previous.size() : incoming.size();
  const std::size_t count = out.size() < bounded ? out.size() : bounded;
  // Raised-cosine alpha: a(t) = 0.5 - 0.5*cos(pi * (t + 0.5) / count), smooth 0 -> 1 with no end slope
  // (the ramp's ends carry no step into the frames the seam hands over to).
  for (std::size_t i = 0; i < count; ++i) {
    const double a = 0.5 - 0.5 * std::cos(3.14159265358979323846 * (static_cast<double>(i) + 0.5) / static_cast<double>(count));
    out[i] = static_cast<float>((1.0 - a) * static_cast<double>(previous[i]) + a * static_cast<double>(incoming[i]));
  }
}

inline std::string sliding_window_json(const SlidingWindowFacts& facts) {
  std::string out = "{";
  out += "\"partitioned\":" + std::string(facts.partitioned ? "true" : "false");
  out += ",\"window_count\":" + std::to_string(facts.window_count);
  out += ",\"window_frames\":" + std::to_string(facts.window_frames);
  out += ",\"overlap_frames\":" + std::to_string(facts.overlap_frames);
  out += ",\"stride\":" + std::to_string(facts.stride);
  out += ",\"latent_frames\":" + std::to_string(facts.latent_frames);
  out += ",\"frames_out\":" + std::to_string(facts.frames_out);
  out += ",\"seam_rel_l2\":" + std::to_string(facts.seam_rel_l2);
  out += "}";
  return out;
}

inline std::string sliding_window_line(const SlidingWindowFacts& facts) {
  std::string out = "sliding_window partitioned=";
  out += facts.partitioned ? "1" : "0";
  out += " windows=" + std::to_string(facts.window_count);
  out += " window=" + std::to_string(facts.window_frames);
  out += " overlap=" + std::to_string(facts.overlap_frames);
  out += " stride=" + std::to_string(facts.stride);
  out += " latent=" + std::to_string(facts.latent_frames);
  out += " frames=" + std::to_string(facts.frames_out);
  char seam[32];
  std::snprintf(seam, sizeof(seam), "%.4f", facts.seam_rel_l2);
  out += " seam_rel_l2=" + std::string(seam);
  return out;
}

}  // namespace zethus::ltx25

#endif  // ZETHUS_CORE_SLIDING_WINDOW_HPP
