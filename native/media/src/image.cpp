// Native image codecs, EXIF tag extraction, resizing, grid alignment, and outpaint canvas composition
// (Z-841 Step 1c.2 increment 2).

#include "zethus/media/image.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include "webp/decode.h"
#include "webp/encode.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace zethus::media {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::uint16_t read_u16_be(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
}

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}

std::uint32_t read_u32_be(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

bool fourcc_eq(const std::uint8_t* p, const char (&tag)[5]) noexcept {
  return std::memcmp(p, tag, 4) == 0;
}

// Parse a raw TIFF IFD0 structure (beginning with "II*\0" or "MM\0*") and extract tag 0x0112.
// Accepts optional "Exif\0\0" prefix so callers passing JPEG/WebP/PNG payloads directly work cleanly.
int parse_tiff_orientation(std::span<const std::uint8_t> data) noexcept {
  if (data.size() >= 6 && std::memcmp(data.data(), "Exif\0\0", 6) == 0) {
    data = data.subspan(6);
  }
  if (data.size() < 8) return 1;
  bool little_endian = false;
  if (data[0] == 'I' && data[1] == 'I' && data[2] == 0x2A && data[3] == 0x00) {
    little_endian = true;
  } else if (data[0] == 'M' && data[1] == 'M' && data[2] == 0x00 && data[3] == 0x2A) {
    little_endian = false;
  } else {
    return 1;
  }
  auto r16 = [&](std::size_t off) noexcept -> std::uint16_t {
    return little_endian ? read_u16_le(data.data() + off) : read_u16_be(data.data() + off);
  };
  auto r32 = [&](std::size_t off) noexcept -> std::uint32_t {
    return little_endian ? read_u32_le(data.data() + off) : read_u32_be(data.data() + off);
  };

  const std::uint32_t ifd0 = r32(4);
  if (ifd0 < 8 || static_cast<std::size_t>(ifd0) + 2 > data.size()) return 1;
  const std::uint16_t count = r16(ifd0);
  const std::size_t entries_start = static_cast<std::size_t>(ifd0) + 2;
  const std::size_t max_entries = (data.size() - entries_start) / 12;
  const std::size_t n = std::min<std::size_t>(count, max_entries);

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t e = entries_start + i * 12;
    const std::uint16_t tag = r16(e);
    if (tag != 0x0112) continue;
    const std::uint16_t type = r16(e + 2);
    const std::uint32_t val_count = r32(e + 4);
    if (val_count < 1) return 1;
    std::uint32_t val = 1;
    if (type == 3) {  // SHORT (fits in inline 4-byte field when val_count <= 2)
      val = r16(e + 8);
    } else if (type == 4 && val_count == 1) {  // LONG
      val = r32(e + 8);
    } else {
      return 1;
    }
    return (val >= 1 && val <= 8) ? static_cast<int>(val) : 1;
  }
  return 1;
}

int extract_jpeg_orientation(std::span<const std::uint8_t> bytes) noexcept {
  if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) return 1;
  std::size_t pos = 2;
  while (pos < bytes.size()) {
    // Skip any 0xFF fill bytes before a marker.
    while (pos < bytes.size() && bytes[pos] != 0xFF) ++pos;
    while (pos < bytes.size() && bytes[pos] == 0xFF) ++pos;
    if (pos >= bytes.size()) break;
    const std::uint8_t marker = bytes[pos++];
    if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD9)) {
      if (marker == 0xD9) break;  // EOI
      continue;
    }
    if (marker == 0xDA) break;  // SOS: scan data follows, headers are finished
    if (pos + 2 > bytes.size()) break;
    const std::uint16_t seg_len = read_u16_be(bytes.data() + pos);
    if (seg_len < 2 || pos + seg_len > bytes.size()) break;
    const std::span<const std::uint8_t> payload = bytes.subspan(pos + 2, seg_len - 2);
    if (marker == 0xE1 && payload.size() >= 6 && std::memcmp(payload.data(), "Exif\0\0", 6) == 0) {
      const int ori = parse_tiff_orientation(payload);
      if (ori != 1) return ori;
    }
    pos += seg_len;
  }
  return 1;
}

int extract_png_orientation(std::span<const std::uint8_t> bytes) noexcept {
  static constexpr std::uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() < 8 || std::memcmp(bytes.data(), kSig, 8) != 0) return 1;
  std::size_t pos = 8;
  while (pos + 12 <= bytes.size()) {
    const std::uint32_t len = read_u32_be(bytes.data() + pos);
    const std::uint8_t* type = bytes.data() + pos + 4;
    const std::size_t data_off = pos + 8;
    if (len > bytes.size() - data_off || data_off + len + 4 > bytes.size()) break;
    if (fourcc_eq(type, "eXIf")) {
      return parse_tiff_orientation(bytes.subspan(data_off, len));
    }
    if (fourcc_eq(type, "IEND")) break;
    pos = data_off + len + 4;
  }
  return 1;
}

int extract_webp_orientation(std::span<const std::uint8_t> bytes) noexcept {
  if (bytes.size() < 12 || !fourcc_eq(bytes.data(), "RIFF") || !fourcc_eq(bytes.data() + 8, "WEBP")) {
    return 1;
  }
  std::size_t pos = 12;
  while (pos + 8 <= bytes.size()) {
    const std::uint8_t* type = bytes.data() + pos;
    const std::uint32_t len = read_u32_le(bytes.data() + pos + 4);
    const std::size_t data_off = pos + 8;
    if (len > bytes.size() - data_off) break;
    if (fourcc_eq(type, "EXIF")) {
      return parse_tiff_orientation(bytes.subspan(data_off, len));
    }
    const std::size_t padded = static_cast<std::size_t>(len) + (len & 1u);
    if (padded > bytes.size() - data_off) break;
    pos = data_off + padded;
  }
  return 1;
}

// Mirror PIL's transparency detection: IHDR color types 4 (Gray+Alpha) / 6 (RGBA), or any tRNS chunk.
bool png_has_alpha_or_trns(std::span<const std::uint8_t> bytes) noexcept {
  static constexpr std::uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() < 8 || std::memcmp(bytes.data(), kSig, 8) != 0) return false;
  std::size_t pos = 8;
  while (pos + 12 <= bytes.size()) {
    const std::uint32_t len = read_u32_be(bytes.data() + pos);
    const std::uint8_t* type = bytes.data() + pos + 4;
    const std::size_t data_off = pos + 8;
    if (len > bytes.size() - data_off || data_off + len + 4 > bytes.size()) break;
    if (fourcc_eq(type, "IHDR") && len >= 10) {
      const std::uint8_t color_type = bytes[data_off + 9];
      if (color_type == 4 || color_type == 6) return true;
    } else if (fourcc_eq(type, "tRNS")) {
      return true;
    } else if (fourcc_eq(type, "IDAT") || fourcc_eq(type, "IEND")) {
      break;
    }
    pos = data_off + len + 4;
  }
  return false;
}

Status validate_rgba(const RgbaImage& img, const char* caller) {
  if (img.width <= 0 || img.height <= 0) {
    return make_error(Errc::InvalidArgument,
                      strf("%s: image dimensions must be positive (got %dx%d)", caller, img.width, img.height));
  }
  const std::size_t w = static_cast<std::size_t>(img.width);
  const std::size_t h = static_cast<std::size_t>(img.height);
  if (w > std::numeric_limits<std::size_t>::max() / 4 || h > (std::numeric_limits<std::size_t>::max() / 4) / w) {
    return make_error(Errc::InvalidArgument, strf("%s: image dimensions overflow buffer size", caller));
  }
  const std::size_t expected = w * h * 4;
  if (img.pixels.size() != expected) {
    return make_error(Errc::InvalidArgument,
                      strf("%s: expected %zu RGBA bytes for %dx%d, got %zu", caller, expected, img.width, img.height,
                           img.pixels.size()));
  }
  return {};
}

float lanczos3_kernel(float x, float /*scale*/, void* /*user_data*/) noexcept {
  x = std::fabs(x);
  if (x >= 3.0f) return 0.0f;
  if (x < 1e-6f) return 1.0f;
  const double px = kPi * static_cast<double>(x);
  const double px3 = px / 3.0;
  return static_cast<float>((std::sin(px) / px) * (std::sin(px3) / px3));
}

float lanczos3_support(float /*scale*/, void* /*user_data*/) noexcept { return 3.0f; }

void stbi_vec_write(void* context, void* data, int size) {
  auto* out = static_cast<std::vector<std::uint8_t>*>(context);
  const auto* src = static_cast<const std::uint8_t*>(data);
  if (size > 0) out->insert(out->end(), src, src + size);
}

std::vector<std::uint8_t> extract_rgb(const RgbaImage& img) {
  const std::size_t count = static_cast<std::size_t>(img.width) * img.height;
  std::vector<std::uint8_t> rgb(count * 3);
  for (std::size_t i = 0; i < count; ++i) {
    rgb[i * 3 + 0] = img.pixels[i * 4 + 0];
    rgb[i * 3 + 1] = img.pixels[i * 4 + 1];
    rgb[i * 3 + 2] = img.pixels[i * 4 + 2];
  }
  return rgb;
}

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

}  // namespace

ImageFormat sniff_image_format(std::span<const std::uint8_t> bytes) noexcept {
  static constexpr std::uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() >= 8 && std::memcmp(bytes.data(), kPngSig, 8) == 0) return ImageFormat::Png;
  if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) return ImageFormat::Jpeg;
  if (bytes.size() >= 12 && fourcc_eq(bytes.data(), "RIFF") && fourcc_eq(bytes.data() + 8, "WEBP")) {
    return ImageFormat::Webp;
  }
  return ImageFormat::Unknown;
}

int extract_exif_orientation(std::span<const std::uint8_t> bytes) noexcept {
  switch (sniff_image_format(bytes)) {
    case ImageFormat::Jpeg: return extract_jpeg_orientation(bytes);
    case ImageFormat::Png: return extract_png_orientation(bytes);
    case ImageFormat::Webp: return extract_webp_orientation(bytes);
    default: return 1;
  }
}

Result<DecodedImage> decode_image_bytes(std::span<const std::uint8_t> bytes, bool keep_alpha) {
  if (bytes.empty()) return make_error(Errc::Corrupt, "decode_image_bytes: input is empty");
  if (bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    return make_error(Errc::InvalidArgument, "decode_image_bytes: input exceeds 2 GB limit");
  }

  const ImageFormat fmt = sniff_image_format(bytes);
  if (fmt == ImageFormat::Unknown) {
    return make_error(Errc::Unsupported, "decode_image_bytes: unsupported or unrecognized image format (expected PNG, JPEG, or WebP)");
  }

  const int orientation = extract_exif_orientation(bytes);
  RgbaImage raw;
  bool src_alpha = false;

  if (fmt == ImageFormat::Webp) {
    WebPBitstreamFeatures feat{};
    if (WebPGetFeatures(bytes.data(), bytes.size(), &feat) != VP8_STATUS_OK || feat.width <= 0 || feat.height <= 0) {
      return make_error(Errc::Corrupt, "decode_image_bytes: invalid WebP header");
    }
    src_alpha = feat.has_alpha != 0;
    int w = 0, h = 0;
    std::uint8_t* decoded = WebPDecodeRGBA(bytes.data(), bytes.size(), &w, &h);
    if (decoded == nullptr || w <= 0 || h <= 0) {
      if (decoded != nullptr) WebPFree(decoded);
      return make_error(Errc::Corrupt, "decode_image_bytes: WebPDecodeRGBA failed");
    }
    raw.width = w;
    raw.height = h;
    raw.pixels.assign(decoded, decoded + static_cast<std::size_t>(w) * h * 4);
    WebPFree(decoded);
  } else {
    int info_w = 0, info_h = 0, info_comp = 0;
    if (stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &info_w, &info_h, &info_comp) != 0) {
      src_alpha = (info_comp == 2 || info_comp == 4) || (fmt == ImageFormat::Png && png_has_alpha_or_trns(bytes));
    }
    int w = 0, h = 0, comp = 0;
    stbi_uc* decoded = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 4);
    if (decoded == nullptr || w <= 0 || h <= 0) {
      if (decoded != nullptr) stbi_image_free(decoded);
      const char* reason = stbi_failure_reason();
      return make_error(Errc::Corrupt, strf("decode_image_bytes: stb_image failed (%s)", reason ? reason : "unknown"));
    }
    raw.width = w;
    raw.height = h;
    raw.pixels.assign(decoded, decoded + static_cast<std::size_t>(w) * h * 4);
    stbi_image_free(decoded);
  }

  RgbaImage upright = orient_rgba(raw, orientation);
  const bool preserved_alpha = keep_alpha && src_alpha;
  if (!preserved_alpha) {
    for (std::size_t i = 3; i < upright.pixels.size(); i += 4) upright.pixels[i] = 255;
  }

  DecodedImage out;
  out.image = std::move(upright);
  out.format = fmt;
  out.has_alpha = preserved_alpha;
  out.exif_orientation = orientation;
  return out;
}

Result<DecodedImage> decode_image_file(const std::filesystem::path& path, bool keep_alpha) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    return make_error(Errc::NotFound, strf("decode_image_file: cannot open '%s'", path.string().c_str()));
  }
  const auto sz = in.tellg();
  if (sz < 0) {
    return make_error(Errc::Io, strf("decode_image_file: failed to stat '%s'", path.string().c_str()));
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  if (!bytes.empty() && !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
    return make_error(Errc::Io, strf("decode_image_file: read failed on '%s'", path.string().c_str()));
  }
  return decode_image_bytes(bytes, keep_alpha);
}

Result<DecodedImage> decode_data_url_or_base64(std::string_view input, bool keep_alpha) {
  while (!input.empty() && std::isspace(static_cast<unsigned char>(input.front()))) input.remove_prefix(1);
  while (!input.empty() && std::isspace(static_cast<unsigned char>(input.back()))) input.remove_suffix(1);
  if (input.empty()) return make_error(Errc::InvalidArgument, "decode_data_url_or_base64: input is empty");

  std::string_view payload = input;
  if (input.starts_with("data:")) {
    const std::size_t comma = input.find(',');
    if (comma == std::string_view::npos) {
      return make_error(Errc::Corrupt, "decode_data_url_or_base64: data URL missing ',' separator");
    }
    const std::string_view header = input.substr(0, comma);
    if (header.find(";base64") == std::string_view::npos) {
      return make_error(Errc::Unsupported, "decode_data_url_or_base64: only base64 data URLs are supported");
    }
    payload = input.substr(comma + 1);
  }

  std::string compact;
  compact.reserve(payload.size());
  for (char c : payload) {
    if (!std::isspace(static_cast<unsigned char>(c))) compact.push_back(c);
  }
  Result<std::vector<std::uint8_t>> raw = base64_decode(compact);
  if (!raw) return std::move(raw).take_error();
  return decode_image_bytes(*raw, keep_alpha);
}

GridDims snap_grid_dims(int width, int height, int grid, int min_side) noexcept {
  const int g = std::max(1, grid);
  const int m = std::max(1, min_side);
  auto snap = [g, m](int v) noexcept -> int {
    if (v <= 0) return m;
    return std::max(m, (v / g) * g);
  };
  return {snap(width), snap(height)};
}

Result<RgbaImage> resize_rgba(const RgbaImage& src, int dst_w, int dst_h, ResizeFilter filter) {
  if (Status st = validate_rgba(src, "resize_rgba"); !st.ok()) return std::move(st).take_error();
  if (dst_w <= 0 || dst_h <= 0) {
    return make_error(Errc::InvalidArgument, strf("resize_rgba: target dimensions must be positive (got %dx%d)", dst_w, dst_h));
  }
  if (src.width == dst_w && src.height == dst_h) return src;

  const std::size_t dw = static_cast<std::size_t>(dst_w);
  const std::size_t dh = static_cast<std::size_t>(dst_h);
  if (dw > std::numeric_limits<std::size_t>::max() / 4 || dh > (std::numeric_limits<std::size_t>::max() / 4) / dw) {
    return make_error(Errc::InvalidArgument, "resize_rgba: output dimensions overflow buffer size");
  }

  RgbaImage dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.pixels.resize(dw * dh * 4);

  STBIR_RESIZE resize;
  stbir_resize_init(&resize, src.pixels.data(), src.width, src.height, src.width * 4,
                    dst.pixels.data(), dst_w, dst_h, dst_w * 4,
                    STBIR_4CHANNEL, STBIR_TYPE_UINT8);
  stbir_set_edgemodes(&resize, STBIR_EDGE_CLAMP, STBIR_EDGE_CLAMP);

  switch (filter) {
    case ResizeFilter::Bilinear:
      stbir_set_filters(&resize, STBIR_FILTER_TRIANGLE, STBIR_FILTER_TRIANGLE);
      break;
    case ResizeFilter::Bicubic:
      stbir_set_filters(&resize, STBIR_FILTER_CATMULLROM, STBIR_FILTER_CATMULLROM);
      break;
    case ResizeFilter::Mitchell:
      stbir_set_filters(&resize, STBIR_FILTER_MITCHELL, STBIR_FILTER_MITCHELL);
      break;
    case ResizeFilter::Lanczos:
      stbir_set_filter_callbacks(&resize, lanczos3_kernel, lanczos3_support, lanczos3_kernel, lanczos3_support);
      break;
  }

  if (stbir_resize_extended(&resize) == 0) {
    return make_error(Errc::Internal, "resize_rgba: stbir_resize_extended failed");
  }
  return dst;
}

Result<RgbaImage> align_qwen21_ref_rgba(const RgbaImage& src, int target_w, int target_h) {
  if (Status st = validate_rgba(src, "align_qwen21_ref_rgba"); !st.ok()) return std::move(st).take_error();
  const GridDims dims = qwen21_grid_dims(src.width, src.height, target_w, target_h);
  return resize_rgba(src, dims.width, dims.height, ResizeFilter::Lanczos);
}

PngHeaderInfo png_header_info(std::span<const std::uint8_t> bytes) noexcept {
  PngHeaderInfo info;
  if (bytes.size() < 24 || std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) != 0 ||
      !fourcc_eq(bytes.data() + 12, "IHDR")) {
    return info;
  }
  info.valid = true;
  info.bit_depth = bytes[24];
  info.color_type = bytes[25];
  return info;
}

bool jpeg_is_cmyk(std::span<const std::uint8_t> bytes) noexcept {
  const std::size_t n = bytes.size();
  if (n < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) return false;
  std::size_t i = 2;
  while (i + 4 <= n) {
    if (bytes[i] != 0xFF) return false;
    const std::uint8_t marker = bytes[i + 1];
    if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) {
      i += 2;
      continue;
    }
    if (marker == 0xFF) {
      i += 1;
      continue;
    }
    const std::size_t seg_len = (static_cast<std::size_t>(bytes[i + 2]) << 8) | bytes[i + 3];
    if (seg_len < 2 || i + seg_len > n) return false;
    // APP14 ("Adobe") marks Adobe CMYK transforms; SOS (0xDA) ends the header scan.
    if (marker == 0xEE && seg_len >= 14 && std::memcmp(bytes.data() + i + 4, "Adobe", 5) == 0) {
      return true;
    }
    // SOF0-SOF15 minus DHT/JPG/DAC: component count (Nf) at offset 9 from marker start.
    if ((marker >= 0xC0 && marker <= 0xCF) && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
      if (seg_len >= 8) return bytes[i + 9] == 4;
      return false;
    }
    if (marker == 0xDA) return false;
    i += 2 + seg_len;
  }
  return false;
}

Result<PilResample> pil_staging_resample(std::span<const std::uint8_t> bytes) {
  const PngHeaderInfo png = png_header_info(bytes);
  if (png.valid) {
    if (png.bit_depth == 16) {
      return make_error(Errc::Unsupported,
          "the input picture is a 16-bit PNG (PIL mode I;16), which the exact Wan staging port does not support; "
          "save the picture as an 8-bit RGB image");
    }
    if (png.color_type == 3 || (png.color_type == 0 && png.bit_depth == 1)) {
      return PilResample::Nearest;  // PIL "P"/"1" modes resize nearest in index space
    }
    return PilResample::Bicubic;
  }
  if (jpeg_is_cmyk(bytes)) {
    return make_error(Errc::Unsupported,
        "the input picture is a CMYK JPEG, which the exact Wan staging port does not support; "
        "save the picture as an RGB image");
  }
  return PilResample::Bicubic;
}

namespace {

// Pillow 11.3.0 Resample.c: PRECISION_BITS = 32 - 8 - 2; each pass rounds with 1 << (bits - 1)
// and closes through the clip8 lookup (arithmetic shift, clamped to [0, 255]).
constexpr int kPilPrecisionBits = 32 - 8 - 2;
constexpr double kBicubicA = -0.5;

double pil_bicubic_filter(double x) noexcept {
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((kBicubicA + 2.0) * x - (kBicubicA + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * kBicubicA;
  return 0.0;
}

// precompute_coeffs + normalize_coeffs_8bpc in one: bounds pairs and INT32 fixed-point weights.
struct PilAxis {
  int ksize = 0;
  std::vector<int32_t> kk;      // out * ksize
  std::vector<int32_t> bounds;  // out * 2 (xmin, count)
};

PilAxis pil_precompute(int in_size, int out_size) {
  // The C receives (float)in0=0.0 and (float)in1=in_size and computes the scale in double; the
  // float subtraction is exact for any image dimension, so (double)(in1 - in0) == (double)in_size.
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = 2.0 * filterscale;
  const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

  PilAxis axis;
  axis.ksize = ksize;
  axis.kk.assign(static_cast<std::size_t>(out_size) * ksize, 0);
  axis.bounds.assign(static_cast<std::size_t>(out_size) * 2, 0);

  std::vector<double> weights(static_cast<std::size_t>(ksize));
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;

    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double w = pil_bicubic_filter((x + xmin - center + 0.5) * ss);
      weights[static_cast<std::size_t>(x)] = w;
      ww += w;
    }
    for (int x = 0; x < xmax; ++x) {
      if (ww != 0.0) weights[static_cast<std::size_t>(x)] /= ww;
    }
    for (int x = xmax; x < ksize; ++x) weights[static_cast<std::size_t>(x)] = 0.0;

    const std::size_t base = static_cast<std::size_t>(xx) * ksize;
    for (int x = 0; x < ksize; ++x) {
      const double pre = weights[static_cast<std::size_t>(x)] * (1 << kPilPrecisionBits);
      axis.kk[base + static_cast<std::size_t>(x)] =
          pre < 0 ? static_cast<int32_t>(-0.5 + pre) : static_cast<int32_t>(0.5 + pre);
    }
    axis.bounds[static_cast<std::size_t>(xx) * 2 + 0] = xmin;
    axis.bounds[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
  }
  return axis;
}

inline int pil_clip8(int32_t ss) noexcept {
  const int v = ss >> kPilPrecisionBits;
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}

// One pass. src_byte(line, tap) yields the source pixel byte pointer for the tap at source index
// `tap` along the pass axis (contiguous x for horizontal, a row stride for vertical);
// dst_pixel(line, dst_index) yields the destination pixel byte pointer. The RGB channels filter;
// the alpha byte is written as 255.
template <typename SrcByte, typename DstPixel>
void pil_pass(const PilAxis& axis, int out_size, int count, const SrcByte& src_byte,
              const DstPixel& dst_pixel) {
  for (int o = 0; o < out_size; ++o) {
    const int32_t* k = axis.kk.data() + static_cast<std::size_t>(o) * axis.ksize;
    const int xmin = axis.bounds[static_cast<std::size_t>(o) * 2 + 0];
    const int xmax = axis.bounds[static_cast<std::size_t>(o) * 2 + 1];
    for (int line = 0; line < count; ++line) {
      std::uint8_t* out = dst_pixel(line, o);
      int32_t ss0 = 1 << (kPilPrecisionBits - 1);
      int32_t ss1 = ss0;
      int32_t ss2 = ss0;
      for (int x = 0; x < xmax; ++x) {
        const std::uint8_t* in = src_byte(line, xmin + x);
        ss0 += in[0] * k[x];
        ss1 += in[1] * k[x];
        ss2 += in[2] * k[x];
      }
      out[0] = static_cast<std::uint8_t>(pil_clip8(ss0));
      out[1] = static_cast<std::uint8_t>(pil_clip8(ss1));
      out[2] = static_cast<std::uint8_t>(pil_clip8(ss2));
      out[3] = 255;
    }
  }
}

RgbaImage pil_copy_rgb(const RgbaImage& src) {
  RgbaImage dst;
  dst.width = src.width;
  dst.height = src.height;
  dst.pixels.resize(src.pixels.size());
  for (std::size_t p = 0; p < src.pixels.size(); p += 4) {
    dst.pixels[p + 0] = src.pixels[p + 0];
    dst.pixels[p + 1] = src.pixels[p + 1];
    dst.pixels[p + 2] = src.pixels[p + 2];
    dst.pixels[p + 3] = 255;
  }
  return dst;
}

}  // namespace

Result<RgbaImage> resize_rgba_pil_bicubic(const RgbaImage& src, int dst_w, int dst_h) {
  if (Status st = validate_rgba(src, "resize_rgba_pil_bicubic"); !st.ok()) return std::move(st).take_error();
  if (dst_w <= 0 || dst_h <= 0) {
    return make_error(Errc::InvalidArgument,
        strf("resize_rgba_pil_bicubic: target dimensions must be positive (got %dx%d)", dst_w, dst_h));
  }
  // PIL returns self.copy() when the requested size matches: a byte copy, no filtering.
  if (src.width == dst_w && src.height == dst_h) return pil_copy_rgb(src);

  const bool need_horizontal = src.width != dst_w;
  const bool need_vertical = src.height != dst_h;

  RgbaImage temp = src;  // the unfiltered axis keeps the source pixels (PIL: no pass runs)
  if (need_horizontal) {
    const PilAxis horiz = pil_precompute(src.width, dst_w);
    RgbaImage htemp;
    htemp.width = dst_w;
    htemp.height = src.height;
    htemp.pixels.resize(static_cast<std::size_t>(dst_w) * src.height * 4);
    pil_pass(horiz, dst_w, src.height,
             [&](int line, int tap) {
               return src.pixels.data() + (static_cast<std::size_t>(line) * src.width + tap) * 4;
             },
             [&](int line, int o) { return htemp.pixels.data() + (static_cast<std::size_t>(line) * dst_w + o) * 4; });
    temp = std::move(htemp);
  }

  if (!need_vertical) return temp;
  const PilAxis vert = pil_precompute(src.height, dst_h);
  RgbaImage dst;
  dst.width = temp.width;
  dst.height = dst_h;
  dst.pixels.resize(static_cast<std::size_t>(temp.width) * dst_h * 4);
  pil_pass(vert, dst_h, temp.width,
           [&](int line, int tap) {
             return temp.pixels.data() + (static_cast<std::size_t>(tap) * temp.width + line) * 4;
           },
           [&](int line, int o) { return dst.pixels.data() + (static_cast<std::size_t>(o) * temp.width + line) * 4; });
  return dst;
}

Result<RgbaImage> resize_rgba_pil_nearest(const RgbaImage& src, int dst_w, int dst_h) {
  if (Status st = validate_rgba(src, "resize_rgba_pil_nearest"); !st.ok()) return std::move(st).take_error();
  if (dst_w <= 0 || dst_h <= 0) {
    return make_error(Errc::InvalidArgument,
        strf("resize_rgba_pil_nearest: target dimensions must be positive (got %dx%d)", dst_w, dst_h));
  }
  if (src.width == dst_w && src.height == dst_h) return pil_copy_rgb(src);

  const auto pick = [](int in_size, int out_size, int dst) -> int {
    // Verified against Pillow 11.3.0: floor((dst + 0.5) * in/out); the floor of a non-negative
    // product in range, so no clamping is observable (kept defensively).
    const int index = static_cast<int>((dst + 0.5) * (static_cast<double>(in_size) / static_cast<double>(out_size)));
    return index < 0 ? 0 : (index >= in_size ? in_size - 1 : index);
  };

  RgbaImage dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.pixels.resize(static_cast<std::size_t>(dst_w) * dst_h * 4);
  for (int y = 0; y < dst_h; ++y) {
    const int src_y = pick(src.height, dst_h, y);
    for (int x = 0; x < dst_w; ++x) {
      const int src_x = pick(src.width, dst_w, x);
      const std::uint8_t* in = src.pixels.data() + (static_cast<std::size_t>(src_y) * src.width + src_x) * 4;
      std::uint8_t* out = dst.pixels.data() + (static_cast<std::size_t>(y) * dst_w + x) * 4;
      out[0] = in[0];
      out[1] = in[1];
      out[2] = in[2];
      out[3] = 255;
    }
  }
  return dst;
}

Result<RgbaImage> compose_outpaint_canvas_rgba(const RgbaImage& src, const OutpaintPlacement& placement,
                                               std::array<std::uint8_t, 4> fill, ResizeFilter filter) {
  if (Status st = validate_rgba(src, "compose_outpaint_canvas_rgba"); !st.ok()) return std::move(st).take_error();
  if (placement.width <= 0 || placement.height <= 0 || placement.inner_width <= 0 || placement.inner_height <= 0) {
    return make_error(Errc::InvalidArgument, "compose_outpaint_canvas_rgba: placement dimensions must be positive");
  }
  if (placement.left < 0 || placement.top < 0 ||
      placement.left + placement.inner_width > placement.width ||
      placement.top + placement.inner_height > placement.height) {
    return make_error(Errc::InvalidArgument, "compose_outpaint_canvas_rgba: inner box exceeds canvas bounds");
  }

  Result<RgbaImage> inner = resize_rgba(src, placement.inner_width, placement.inner_height, filter);
  if (!inner) return std::move(inner).take_error();

  RgbaImage canvas;
  canvas.width = placement.width;
  canvas.height = placement.height;
  const std::size_t n_pixels = static_cast<std::size_t>(placement.width) * placement.height;
  canvas.pixels.resize(n_pixels * 4);
  for (std::size_t i = 0; i < n_pixels; ++i) {
    canvas.pixels[i * 4 + 0] = fill[0];
    canvas.pixels[i * 4 + 1] = fill[1];
    canvas.pixels[i * 4 + 2] = fill[2];
    canvas.pixels[i * 4 + 3] = fill[3];
  }

  const std::size_t row_bytes = static_cast<std::size_t>(placement.inner_width) * 4;
  for (int y = 0; y < placement.inner_height; ++y) {
    const std::size_t src_off = static_cast<std::size_t>(y) * placement.inner_width * 4;
    const std::size_t dst_off =
        (static_cast<std::size_t>(placement.top + y) * placement.width + placement.left) * 4;
    std::memcpy(canvas.pixels.data() + dst_off, inner->pixels.data() + src_off, row_bytes);
  }
  return canvas;
}

Result<std::vector<float>> rgba_to_chw_f32(const RgbaImage& img, bool include_alpha) {
  if (Status st = validate_rgba(img, "rgba_to_chw_f32"); !st.ok()) return std::move(st).take_error();
  const std::size_t plane = static_cast<std::size_t>(img.width) * img.height;
  const std::size_t channels = include_alpha ? 4 : 3;
  std::vector<float> out(channels * plane);
  constexpr float kInvHalf = 1.0f / 127.5f;
  for (std::size_t i = 0; i < plane; ++i) {
    out[0 * plane + i] = static_cast<float>(img.pixels[i * 4 + 0]) * kInvHalf - 1.0f;
    out[1 * plane + i] = static_cast<float>(img.pixels[i * 4 + 1]) * kInvHalf - 1.0f;
    out[2 * plane + i] = static_cast<float>(img.pixels[i * 4 + 2]) * kInvHalf - 1.0f;
    if (include_alpha) {
      out[3 * plane + i] = static_cast<float>(img.pixels[i * 4 + 3]) * kInvHalf - 1.0f;
    }
  }
  return out;
}

Result<std::vector<std::uint8_t>> encode_png(const RgbaImage& img, bool keep_alpha) {
  if (Status st = validate_rgba(img, "encode_png"); !st.ok()) return std::move(st).take_error();
  std::vector<std::uint8_t> out;
  int ok = 0;
  if (keep_alpha) {
    ok = stbi_write_png_to_func(stbi_vec_write, &out, img.width, img.height, 4, img.pixels.data(), img.width * 4);
  } else {
    const std::vector<std::uint8_t> rgb = extract_rgb(img);
    ok = stbi_write_png_to_func(stbi_vec_write, &out, img.width, img.height, 3, rgb.data(), img.width * 3);
  }
  if (ok == 0 || out.empty()) return make_error(Errc::Internal, "encode_png: stbi_write_png_to_func failed");
  return out;
}

Result<std::vector<std::uint8_t>> encode_jpeg(const RgbaImage& img, int quality) {
  if (Status st = validate_rgba(img, "encode_jpeg"); !st.ok()) return std::move(st).take_error();
  const int q = std::clamp(quality, 1, 100);
  const std::vector<std::uint8_t> rgb = extract_rgb(img);
  std::vector<std::uint8_t> out;
  if (stbi_write_jpg_to_func(stbi_vec_write, &out, img.width, img.height, 3, rgb.data(), q) == 0 || out.empty()) {
    return make_error(Errc::Internal, "encode_jpeg: stbi_write_jpg_to_func failed");
  }
  return out;
}

Result<std::vector<std::uint8_t>> encode_webp(const RgbaImage& img, int quality, bool lossless, bool keep_alpha) {
  if (Status st = validate_rgba(img, "encode_webp"); !st.ok()) return std::move(st).take_error();
  const float q = static_cast<float>(std::clamp(quality, 1, 100));
  std::uint8_t* webp_data = nullptr;
  std::size_t webp_size = 0;
  if (keep_alpha) {
    if (lossless) {
      webp_size = WebPEncodeLosslessRGBA(img.pixels.data(), img.width, img.height, img.width * 4, &webp_data);
    } else {
      webp_size = WebPEncodeRGBA(img.pixels.data(), img.width, img.height, img.width * 4, q, &webp_data);
    }
  } else {
    const std::vector<std::uint8_t> rgb = extract_rgb(img);
    if (lossless) {
      webp_size = WebPEncodeLosslessRGB(rgb.data(), img.width, img.height, img.width * 3, &webp_data);
    } else {
      webp_size = WebPEncodeRGB(rgb.data(), img.width, img.height, img.width * 3, q, &webp_data);
    }
  }
  if (webp_size == 0 || webp_data == nullptr) {
    if (webp_data != nullptr) WebPFree(webp_data);
    return make_error(Errc::Internal, "encode_webp: WebPEncode failed");
  }
  std::vector<std::uint8_t> out(webp_data, webp_data + webp_size);
  WebPFree(webp_data);
  return out;
}

Status write_image_file(const std::filesystem::path& path, const RgbaImage& img,
                        int quality, bool keep_alpha, bool lossless_webp) {
  const std::string ext = to_lower_ascii(path.extension().string());
  Result<std::vector<std::uint8_t>> encoded = make_error(Errc::Unsupported, "unknown format");
  if (ext == ".png") {
    encoded = encode_png(img, keep_alpha);
  } else if (ext == ".jpg" || ext == ".jpeg") {
    encoded = encode_jpeg(img, quality);
  } else if (ext == ".webp") {
    encoded = encode_webp(img, quality, lossless_webp, keep_alpha);
  } else {
    return make_error(Errc::Unsupported, strf("write_image_file: unsupported extension '%s'", ext.c_str()));
  }
  if (!encoded) return std::move(encoded).take_error();

  std::error_code ec;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return make_error(Errc::Io, strf("write_image_file: cannot open '%s' for write", path.string().c_str()));
  }
  out.write(reinterpret_cast<const char*>(encoded->data()), static_cast<std::streamsize>(encoded->size()));
  out.flush();
  if (!out) return make_error(Errc::Io, strf("write_image_file: write failed on '%s'", path.string().c_str()));
  return {};
}

}  // namespace zethus::media
