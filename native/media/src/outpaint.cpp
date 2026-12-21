// The exact port of native/tools/media_reference.py's _outpaint_placement (Z-841 Step 1c.1; it was the gateway's
// engine_bridge._outpaint_placement until 2026-12-20). Each helper below mirrors
// one function of the reference chain operation-for-operation; the comments name the Python source.
// Two details carry the parity: Python's int() truncates toward zero (C++ static_cast does too), and
// Python's round() is round-half-to-even, which std::round (half-away-from-zero) is not — py_round
// reproduces it. Float expressions keep the reference's left-to-right order; the build is /fp:precise
// (no fused multiply-add contraction), so the doubles come out bit-identical.

#include "zethus/media/outpaint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace zethus::media {
namespace {

// Python round(float) -> int: round-half-to-even. std::round agrees everywhere except an exact .5
// tie, where it rounds away from zero; those ties are redirected to the even neighbour.
std::int64_t py_round(double x) {
  const double frac = x - std::trunc(x);
  if (frac == 0.5 || frac == -0.5) {
    const std::int64_t f = static_cast<std::int64_t>(std::floor(x));
    return (f % 2 == 0) ? f : f + 1;
  }
  return static_cast<std::int64_t>(std::round(x));
}

// shared.utils.utils.parse_outpainting_ratio on the "w:h" strings the reference builds from ints:
// w/h as a double when both are positive, else None.
std::optional<double> parse_ratio(int w, int h) {
  if (w <= 0 || h <= 0) return std::nullopt;
  return static_cast<double>(w) / static_cast<double>(h);
}

bool any_nonzero(const OutpaintDims& d) {
  for (double v : d)
    if (v != 0.0) return true;
  return false;
}

bool any_positive(const OutpaintDims& d) {
  for (double v : d)
    if (v > 0.0) return true;
  return false;
}

// shared.utils.utils._split_outpainting_padding -> (before, after).
std::pair<int, int> split_padding(int total, double before_weight, double after_weight) {
  total = std::max(0, total);
  if (total == 0) return {0, 0};
  before_weight = std::max(0.0, before_weight);
  after_weight = std::max(0.0, after_weight);
  int before;
  if (before_weight == after_weight) {
    before = total / 2;
  } else if (before_weight == 0.0) {
    before = 0;
  } else if (after_weight == 0.0) {
    before = total;
  } else {
    before = static_cast<int>(py_round(static_cast<double>(total) * before_weight / (before_weight + after_weight)));
  }
  before = std::max(0, std::min(total, before));
  return {before, total - before};
}

// shared.utils.utils.resolve_outpainting_dims. target_ratio is parse_ratio of the reference's ratio
// string; the dims are clamped at zero exactly as the reference does.
OutpaintDims resolve_dims(int frame_height, int frame_width, const OutpaintDims& in, std::optional<double> target_ratio) {
  OutpaintDims d{};
  for (std::size_t i = 0; i < 4; ++i) d[i] = std::max(0.0, in[i]);
  if (!target_ratio.has_value() || frame_height <= 0 || frame_width <= 0) return d;
  const double tr = *target_ratio;
  const double source_ratio = static_cast<double>(frame_width) / static_cast<double>(frame_height);
  if (source_ratio < tr) {
    const int total = static_cast<int>(std::max<std::int64_t>(0, py_round(static_cast<double>(frame_height) * tr - static_cast<double>(frame_width))));
    const auto [left, right] = split_padding(total, d[2], d[3]);
    return {0.0, 0.0, 100.0 * left / frame_width, 100.0 * right / frame_width};
  }
  if (source_ratio > tr) {
    const int total = static_cast<int>(std::max<std::int64_t>(0, py_round(static_cast<double>(frame_width) / tr - static_cast<double>(frame_height))));
    const auto [top, bottom] = split_padding(total, d[0], d[1]);
    return {100.0 * top / frame_height, 100.0 * bottom / frame_height, 0.0, 0.0};
  }
  return {0.0, 0.0, 0.0, 0.0};
}

// shared.utils.utils._quantize_outpainting_axis -> (inner, before).
std::pair<int, int> quantize_axis(int before, int inner, int total, int quantum) {
  if (quantum <= 1) return {inner, before};
  int after = total - before - inner;
  before = std::max(0, static_cast<int>(py_round(static_cast<double>(before) / quantum) * quantum));
  after = std::max(0, static_cast<int>(py_round(static_cast<double>(after) / quantum) * quantum));
  const int min_inner = (total >= quantum) ? quantum : 1;
  const int overflow = before + after + min_inner - total;
  if (overflow > 0) {
    const int sub = static_cast<int>(std::ceil(static_cast<double>(overflow) / quantum) * quantum);
    if (after >= before) {
      after = std::max(0, after - sub);
    } else {
      before = std::max(0, before - sub);
    }
  }
  inner = total - before - after;
  return {inner, before};
}

struct FrameLocation {
  int height;
  int width;
  int margin_top;
  int margin_left;
};

// shared.utils.utils.get_outpainting_frame_location. The reference always calls this with
// block_size=1 and no source re-resolve, so extra_height/extra_width are zero on that path; the
// general block_size adjustment is kept faithful anyway.
FrameLocation frame_location(int final_height, int final_width, const OutpaintDims& dims, int block_size, int quantize_margins) {
  const double top = dims[0], bottom = dims[1], left = dims[2], right = dims[3];
  const int raw_height = static_cast<int>(static_cast<double>(final_height) / ((100.0 + top + bottom) / 100.0));
  const int height = static_cast<int>(static_cast<double>(raw_height) / block_size) * block_size;
  const int extra_height = raw_height - height;
  const int raw_width = static_cast<int>(static_cast<double>(final_width) / ((100.0 + left + right) / 100.0));
  const int width = static_cast<int>(static_cast<double>(raw_width) / block_size) * block_size;
  const int extra_width = raw_width - width;

  int margin_top = static_cast<int>(top / (100.0 + top + bottom) * final_height);
  if (extra_height != 0 && (top + bottom) != 0.0) margin_top += static_cast<int>(top / (top + bottom) * extra_height);
  if ((margin_top + height) > final_height || bottom == 0.0) margin_top = final_height - height;

  int margin_left = static_cast<int>(left / (100.0 + left + right) * final_width);
  if (extra_width != 0 && (left + right) != 0.0) margin_left += static_cast<int>(left / (left + right) * extra_width);
  if ((margin_left + width) > final_width || right == 0.0) margin_left = final_width - width;

  int out_height = height, out_width = width;
  if (quantize_margins != 0) {
    const auto [h, mt] = quantize_axis(margin_top, height, final_height, quantize_margins);
    out_height = h;
    margin_top = mt;
    const auto [w, ml] = quantize_axis(margin_left, width, final_width, quantize_margins);
    out_width = w;
    margin_left = ml;
  }
  return {out_height, out_width, margin_top, margin_left};
}

// media_reference._round_half_up_grid: floor(value/grid + 0.5)*grid, floored at minimum.
int round_half_up_grid(double value, int grid, int minimum) {
  const int snapped = static_cast<int>(std::floor(value / grid + 0.5)) * grid;
  return std::max(minimum, snapped);
}

constexpr double kAspectTolerance = 0.03;  // OUTPAINT_ASPECT_TOLERANCE

}  // namespace

std::optional<OutpaintPlacement> outpaint_placement(const OutpaintRequest& r) {
  if (r.outpaint_enabled.has_value() && !*r.outpaint_enabled) return std::nullopt;
  if (r.guide_mode != "V" && r.guide_mode != "VG") return std::nullopt;
  const int sw = r.source_width, sh = r.source_height;
  if (sw <= 0 || sh <= 0) return std::nullopt;

  OutpaintDims raw_margins{0.0, 0.0, 0.0, 0.0};
  if (r.outpaint_margins.has_value()) {
    raw_margins = *r.outpaint_margins;
    for (double& v : raw_margins) v = std::min(200.0, std::max(0.0, v));
  }

  const bool use_outward = r.expand_outward || r.outpaint_enabled.has_value() || r.outpaint_fit_aspect.has_value() || r.outpaint_margins.has_value();
  if (!use_outward) {
    if (r.selected.has_value()) {
      const auto& sel = *r.selected;
      const OutpaintDims probe = resolve_dims(sh, sw, {0.0, 0.0, 0.0, 0.0}, parse_ratio(sel[0], sel[1]));
      if (!any_nonzero(probe)) return std::nullopt;
    }
    const OutpaintDims dims = resolve_dims(sh, sw, {0.0, 0.0, 0.0, 0.0}, parse_ratio(r.width, r.height));
    if (!any_nonzero(dims)) return std::nullopt;
    const FrameLocation loc = frame_location(r.height, r.width, dims, 1, r.quantize_margins);
    return OutpaintPlacement{dims, loc.height, loc.width, loc.margin_top, loc.margin_left, r.width, r.height};
  }

  const bool fit_aspect = r.outpaint_fit_aspect.has_value() ? *r.outpaint_fit_aspect : true;
  OutpaintDims dims{};
  if (fit_aspect) {
    const std::array<int, 2> aspect_ref = r.selected.has_value() ? *r.selected : std::array<int, 2>{r.width, r.height};
    if (!any_nonzero(raw_margins) && aspect_ref[0] > 0 && aspect_ref[1] > 0) {
      const double src_ratio = static_cast<double>(sw) / static_cast<double>(sh);
      const double tgt_ratio = static_cast<double>(aspect_ref[0]) / static_cast<double>(aspect_ref[1]);
      if (std::fabs(src_ratio - tgt_ratio) / tgt_ratio <= kAspectTolerance) return std::nullopt;
    }
    dims = resolve_dims(sh, sw, raw_margins, parse_ratio(aspect_ref[0], aspect_ref[1]));
  } else {
    dims = raw_margins;
  }
  if (!any_positive(dims)) return std::nullopt;

  const double raw_h = sh * (100.0 + dims[0] + dims[1]) / 100.0;
  const double raw_w = sw * (100.0 + dims[2] + dims[3]) / 100.0;
  const double raw_area = raw_w * raw_h;
  if (raw_area <= 0.0) return std::nullopt;
  const int target_area = std::max(1, r.width * r.height);
  const int edge_limit = std::max({r.max_edge, r.width, r.height});
  const int area_limit = std::max(target_area, r.max_area);
  double scale = 1.0;
  if (raw_area < target_area) scale = std::sqrt(static_cast<double>(target_area) / raw_area);
  if (std::max(raw_w * scale, raw_h * scale) > edge_limit || (raw_area * scale * scale) > area_limit) {
    scale = std::min({(raw_area < target_area) ? scale : 1.0,
                      static_cast<double>(edge_limit) / std::max(raw_w, raw_h),
                      std::sqrt(static_cast<double>(area_limit) / raw_area)});
  }
  const int snap = std::max(16, r.grid_snap);
  const int min_side = std::max(64, snap);
  int out_w = std::min(edge_limit, round_half_up_grid(raw_w * scale, snap, min_side));
  int out_h = std::min(edge_limit, round_half_up_grid(raw_h * scale, snap, min_side));
  while (out_w * out_h > area_limit && (out_w > min_side || out_h > min_side)) {
    if (out_w >= out_h && out_w > min_side) {
      out_w -= snap;
    } else {
      out_h -= snap;
    }
  }

  const FrameLocation loc = frame_location(out_h, out_w, dims, 1, r.quantize_margins);
  if (loc.height >= out_h && loc.width >= out_w) return std::nullopt;
  return OutpaintPlacement{dims, loc.height, loc.width, loc.margin_top, loc.margin_left, out_w, out_h};
}

}  // namespace zethus::media