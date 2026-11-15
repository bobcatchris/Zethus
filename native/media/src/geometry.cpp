// The exact port of the gateway's bit-exact media geometry (Z-841 Step 1c.2 increment 1). orient_rgba
// mirrors PIL ImageOps.exif_transpose's eight transforms (the coordinate formulas were verified
// against PIL on an asymmetric grid before porting); qwen21_grid_dims mirrors
// engine_bridge._qwen21_ref_image's dimension arithmetic. Python's round() is round-half-to-even,
// which std::round (half-away-from-zero) is not — py_round reproduces it (the same helper as
// outpaint.cpp). Float expressions keep the reference's left-to-right order; the build is /fp:precise
// (no fused multiply-add contraction), so the doubles come out bit-identical.

#include "zethus/media/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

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

}  // namespace

RgbaImage orient_rgba(const RgbaImage& src, int orientation) {
  if (orientation < 2 || orientation > 8 || src.width <= 0 || src.height <= 0) return src;

  const int w = src.width, h = src.height;
  const bool swap = orientation >= 5;  // TRANSPOSE/ROTATE_270/TRANSVERSE/ROTATE_90 exchange the axes
  RgbaImage out;
  out.width = swap ? h : w;
  out.height = swap ? w : h;
  out.pixels.resize(static_cast<std::size_t>(out.width) * out.height * 4);

  for (int y = 0; y < out.height; ++y) {
    for (int x = 0; x < out.width; ++x) {
      int sx, sy;
      switch (orientation) {
        case 2: sx = w - 1 - x; sy = y; break;          // FLIP_LEFT_RIGHT
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;  // ROTATE_180
        case 4: sx = x; sy = h - 1 - y; break;          // FLIP_TOP_BOTTOM
        case 5: sx = y; sy = x; break;                  // TRANSPOSE
        case 6: sx = y; sy = h - 1 - x; break;          // ROTATE_270
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;  // TRANSVERSE
        default: sx = w - 1 - y; sy = x; break;         // 8: ROTATE_90
      }
      const std::size_t from = (static_cast<std::size_t>(sy) * w + sx) * 4;
      const std::size_t to = (static_cast<std::size_t>(y) * out.width + x) * 4;
      out.pixels[to + 0] = src.pixels[from + 0];
      out.pixels[to + 1] = src.pixels[from + 1];
      out.pixels[to + 2] = src.pixels[from + 2];
      out.pixels[to + 3] = src.pixels[from + 3];
    }
  }
  return out;
}

GridDims qwen21_grid_dims(int src_w, int src_h, int target_w, int target_h) {
  if (src_w <= 0 || src_h <= 0) return {src_w, src_h};
  const int target_area = std::max(32, target_w) * std::max(32, target_h);
  const double scale = std::sqrt(static_cast<double>(target_area) / (static_cast<double>(src_w) * src_h));
  const int new_w = std::max(32, static_cast<int>(py_round(src_w * scale / 32)) * 32);
  const int new_h = std::max(32, static_cast<int>(py_round(src_h * scale / 32)) * 32);
  return {new_w, new_h};
}

}  // namespace zethus::media