// Native image codecs, EXIF tag extraction, resizing, grid alignment, and outpaint canvas composition
// (Z-841 Step 1c.2 increment 2).
//
// Decodes PNG/JPEG (stb_image) and WebP (libwebp) from bytes, files, or data-URL / base64 strings
// into upright RGBA8 buffers (applying EXIF orientation tags automatically via orient_rgba). Supports
// resizing (Bilinear/Bicubic/Mitchell/Lanczos-3 via stb_image_resize2), 16px/32px/64px grid alignment,
// Qwen2.1 32px ref-image alignment, outpaint canvas composition, CHW float32 tensor normalization, and
// PNG/JPEG/WebP encoding. No third-party headers leak through this public interface.
#ifndef ZETHUS_MEDIA_IMAGE_HPP
#define ZETHUS_MEDIA_IMAGE_HPP

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/media/geometry.hpp"
#include "zethus/media/outpaint.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::media {

enum class ImageFormat { Unknown, Png, Jpeg, Webp };

struct DecodedImage {
  RgbaImage image;
  ImageFormat format = ImageFormat::Unknown;
  bool has_alpha = false;
  int exif_orientation = 1;
};

enum class ResizeFilter { Bilinear, Bicubic, Mitchell, Lanczos };

// Magic-byte format detection.
ImageFormat sniff_image_format(std::span<const std::uint8_t> bytes) noexcept;

// Extract EXIF Orientation tag (0x0112) from JPEG APP1, PNG eXIf, or WebP EXIF chunks.
// Returns 1..8 (defaults to 1 when absent, malformed, or out of range).
int extract_exif_orientation(std::span<const std::uint8_t> bytes) noexcept;

// Decode PNG, JPEG, or WebP bytes into an upright RGBA8 image (EXIF orientation applied).
// When keep_alpha is false, alpha is normalized to 255 and has_alpha is false (matching
// engine_bridge._load_image_bytes's RGB conversion). When keep_alpha is true, source alpha
// (RGBA, Gray+Alpha, PNG tRNS, or WebP alpha) is preserved and has_alpha reports true.
Result<DecodedImage> decode_image_bytes(std::span<const std::uint8_t> bytes, bool keep_alpha = false);
Result<DecodedImage> decode_image_file(const std::filesystem::path& path, bool keep_alpha = false);

// Decode plain base64 or a `data:<mime>;base64,<payload>` URL (whitespace trimmed).
Result<DecodedImage> decode_data_url_or_base64(std::string_view input, bool keep_alpha = false);

// Snap (width, height) down to multiples of `grid`, clamped to >= `min_side` (engine_bridge._snap).
// When both `grid` and `min_side` are positive, returns snapped dims; invalid dims (<= 0) clamp to `min_side`.
GridDims snap_grid_dims(int width, int height, int grid = 16, int min_side = 16) noexcept;

// Resize RGBA8 image to (dst_w, dst_h). Returns src untouched if dimensions already match.
Result<RgbaImage> resize_rgba(const RgbaImage& src, int dst_w, int dst_h,
                              ResizeFilter filter = ResizeFilter::Bicubic);

// Exact C++ counterpart of engine_bridge._qwen21_ref_image: aligns to 32px target-area grid
// via qwen21_grid_dims and resizes with Lanczos-3 when dimensions change.
Result<RgbaImage> align_qwen21_ref_rgba(const RgbaImage& src, int target_w, int target_h);

// Compose src onto the expanded outpaint canvas (grey {127,127,127,255} for H3/LTX or
// black {0,0,0,255} for Qwen2.1) by resizing src to (placement.inner_width, placement.inner_height)
// and pasting at (placement.left, placement.top).
Result<RgbaImage> compose_outpaint_canvas_rgba(
    const RgbaImage& src, const OutpaintPlacement& placement,
    std::array<std::uint8_t, 4> fill = {127, 127, 127, 255},
    ResizeFilter filter = ResizeFilter::Lanczos);

// Convert RGBA8 [0, 255] to CHW planar float32 normalized to [-1.0, 1.0] (`v / 127.5f - 1.0f`).
// Produces 3*H*W (RGB) or 4*H*W (RGBA when include_alpha is true), matching engine_bridge._image_tensor.
Result<std::vector<float>> rgba_to_chw_f32(const RgbaImage& img, bool include_alpha = false);

// Encode RGBA8 image to PNG, JPEG (RGB only, quality 1..100), or WebP (quality 1..100 or lossless).
Result<std::vector<std::uint8_t>> encode_png(const RgbaImage& img, bool keep_alpha = true);
Result<std::vector<std::uint8_t>> encode_jpeg(const RgbaImage& img, int quality = 95);
Result<std::vector<std::uint8_t>> encode_webp(const RgbaImage& img, int quality = 80,
                                              bool lossless = false, bool keep_alpha = true);

// Encode and write image to `path` (extension .png / .jpg / .jpeg / .webp, case-insensitive).
Status write_image_file(const std::filesystem::path& path, const RgbaImage& img,
                        int quality = 95, bool keep_alpha = true, bool lossless_webp = false);

}  // namespace zethus::media

#endif  // ZETHUS_MEDIA_IMAGE_HPP
