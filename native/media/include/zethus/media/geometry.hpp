// Bit-exact media geometry (Z-841 Step 1c.2 increment 1): the pure, portable parts of the gateway's
// image preprocessing. Two operations, both reproduced bit-for-bit against the Python reference and
// pinned by the committed golden (native/tests/data/media_geometry_parity.json):
//
//   * orient_rgba — PIL ImageOps.exif_transpose's eight EXIF orientation transforms on a decoded
//     RGBA buffer. The orientation integer (1-8) selects the permutation; 1 or an unknown tag is a
//     plain copy. Alpha is carried through unchanged.
//   * qwen21_grid_dims — engine_bridge._qwen21_ref_image's 32-pixel patch/VAE grid dimension
//     arithmetic (target-area scaling, Python's round-half-to-even to multiples of 32, minimum 32).
//
// No decode, no resize, no allocation beyond the returned buffer. The stb decode/resize/write path
// (which cannot be bit-identical to PIL for lossy formats) is increment 2 with a tolerance gate.
#ifndef ZETHUS_MEDIA_GEOMETRY_HPP
#define ZETHUS_MEDIA_GEOMETRY_HPP

#include <cstdint>
#include <vector>

namespace zethus::media {

// A decoded RGBA8 image, row-major (4 bytes per pixel: R, G, B, A).
struct RgbaImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

// Apply EXIF orientation 1-8 (PIL ImageOps.exif_transpose semantics). Orientation 1, or any value
// outside 2-8, returns a copy of src. The result's dimensions swap for the diagonal/rotate tags
// (5-8); the pixel permutation matches PIL bit-for-bit, alpha included.
RgbaImage orient_rgba(const RgbaImage& src, int orientation);

struct GridDims {
  int width = 0;
  int height = 0;
};

// The (new_w, new_h) engine_bridge._qwen21_ref_image aligns a source image to: preserve aspect at
// roughly the target canvas pixel area, snapped to multiples of 32 (minimum 32). A non-positive
// source dimension is returned unchanged (the reference returns the image untouched).
GridDims qwen21_grid_dims(int src_w, int src_h, int target_w, int target_h);

}  // namespace zethus::media

#endif  // ZETHUS_MEDIA_GEOMETRY_HPP