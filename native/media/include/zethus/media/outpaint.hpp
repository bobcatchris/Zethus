// Outward spatial-outpainting placement (Z-841 Step 1c.1): the exact C++ port of the Python reference
// native/tools/media_reference.py (_outpaint_placement and its helper chain; until 2026-12-20 these were the gateway's
// engine_bridge functions). Given a source
// frame, a target canvas and the Studio's outpaint options, it returns the expanded canvas size, the
// inner box the control image occupies, and the top/left margins — or nothing when no expansion is
// warranted (the Python None). Pure host arithmetic: no GPU, no image decode, no allocation beyond
// the result. Every float operation and Python's round-half-to-even are reproduced bit-for-bit; the
// committed golden (native/tests/data/outpaint_parity.json) pins them.
#ifndef ZETHUS_MEDIA_OUTPAINT_HPP
#define ZETHUS_MEDIA_OUTPAINT_HPP

#include <array>
#include <optional>
#include <string>

namespace zethus::media {

// The four outpainting percentages in the reference's order: top, bottom, left, right.
using OutpaintDims = std::array<double, 4>;

struct OutpaintRequest {
  int source_width = 0;
  int source_height = 0;
  std::string guide_mode;                 // only "V" and "VG" expand; anything else is a no-op
  int width = 0;                          // requested target canvas
  int height = 0;
  int quantize_margins = 0;               // 0 leaves margins unquantised; H3/Qwen21 use 32
  std::optional<std::array<int, 2>> selected;          // (width, height) aspect reference, if any
  int grid_snap = 16;
  int max_edge = 1920;                    // OUTPAINT_MAX_EDGE
  int max_area = 1920 * 1088;             // OUTPAINT_MAX_AREA
  std::optional<bool> outpaint_enabled;   // false is a hard no-op; unset is the legacy path
  std::optional<bool> outpaint_fit_aspect;
  std::optional<OutpaintDims> outpaint_margins;
  bool expand_outward = false;
};

struct OutpaintPlacement {
  OutpaintDims dims;                      // top, bottom, left, right percentages
  int inner_height = 0;
  int inner_width = 0;
  int top = 0;
  int left = 0;
  int width = 0;                          // expanded canvas
  int height = 0;
};

// Returns std::nullopt when nothing is expanded (the reference's None).
std::optional<OutpaintPlacement> outpaint_placement(const OutpaintRequest& request);

}  // namespace zethus::media

#endif  // ZETHUS_MEDIA_OUTPAINT_HPP