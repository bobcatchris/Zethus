// Native image codecs, EXIF tag extraction, resizing, grid alignment, and outpaint composition
// (Z-841 Step 1c.2 increment 2). Two layers:
//   * pure-host unit cases that always run (format sniffing, error refusals, data-URL/base64 decoding,
//     16/32/64px grid snapping, CHW float32 normalization, lossless PNG/WebP + JPEG file roundtrips);
//   * parity against native/tests/data/media_image_parity.json (from tools/ops/gen_media_image_parity.py):
//     lossless PNG/WebP decode + EXIF 1-8 transforms hold bit-for-bit; lossy JPEG/WebP decode and
//     resize filters (Bilinear, Bicubic, Lanczos, Qwen2.1 ref) hold tight MAE/max bounds; outpaint
//     canvas borders hold bit-for-bit and inner box holds MAE <= 2.0. Host code only, no GPU.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/media/image.hpp"
#include "zt_test.hpp"

namespace fs = std::filesystem;
namespace j = zethus::json;
namespace media = zethus::media;

namespace {

fs::path repo_file(const char* relative) { return fs::path(ZETHUS_REPO_ROOT_DIR) / relative; }
fs::path scratch_dir() { return fs::path(ZETHUS_TEST_SCRATCH_DIR); }

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int as_int(const j::Value& v) {
  const j::Number& n = v.as_number();
  return n.fits_u64 ? static_cast<int>(n.u64) : static_cast<int>(n.f64);
}

std::vector<std::uint8_t> decode_b64_req(const std::string& s) {
  auto res = zethus::base64_decode(s);
  ZT_REQUIRE_OK(res);
  return std::move(*res);
}

struct DiffStats {
  double mae = 0.0;
  int max_abs = 0;
};

DiffStats compare_rgba(const media::RgbaImage& a, const std::vector<std::uint8_t>& b_pixels) {
  ZT_REQUIRE_EQ(a.pixels.size(), b_pixels.size());
  double sum = 0.0;
  int max_d = 0;
  for (std::size_t i = 0; i < b_pixels.size(); ++i) {
    const int d = std::abs(static_cast<int>(a.pixels[i]) - static_cast<int>(b_pixels[i]));
    sum += static_cast<double>(d);
    if (d > max_d) max_d = d;
  }
  return {b_pixels.empty() ? 0.0 : sum / static_cast<double>(b_pixels.size()), max_d};
}

media::RgbaImage make_pattern_rgba(int w, int h) {
  media::RgbaImage im;
  im.width = w;
  im.height = h;
  im.pixels.resize(static_cast<std::size_t>(w) * h * 4);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4;
      im.pixels[off + 0] = static_cast<std::uint8_t>((x * 255) / std::max(1, w - 1));
      im.pixels[off + 1] = static_cast<std::uint8_t>((y * 255) / std::max(1, h - 1));
      im.pixels[off + 2] = static_cast<std::uint8_t>(((x + y) * 127) / std::max(1, w + h - 2));
      im.pixels[off + 3] = static_cast<std::uint8_t>(200 + ((x + y) % 56));
    }
  }
  return im;
}

}  // namespace

ZT_TEST(media_image, basics_and_roundtrips) {
  // Format sniffing & refusals on invalid input.
  const std::vector<std::uint8_t> junk{1, 2, 3, 4, 5};
  ZT_CHECK(media::sniff_image_format(junk) == media::ImageFormat::Unknown);
  ZT_CHECK_ERR(media::decode_image_bytes(std::span<const std::uint8_t>{}), zethus::Errc::Corrupt);
  ZT_CHECK_ERR(media::decode_image_bytes(junk), zethus::Errc::Unsupported);
  ZT_CHECK_ERR(media::decode_data_url_or_base64("data:text/plain,hello"), zethus::Errc::Unsupported);

  // Grid snapping (16px / 32px / 64px).
  auto s1 = media::snap_grid_dims(837, 489, 16, 16);
  ZT_CHECK_EQ(s1.width, 832);
  ZT_CHECK_EQ(s1.height, 480);
  auto s2 = media::snap_grid_dims(10, 0, 32, 32);
  ZT_CHECK_EQ(s2.width, 32);
  ZT_CHECK_EQ(s2.height, 32);

  // CHW float32 conversion matching [-1, 1] normalization.
  media::RgbaImage tiny;
  tiny.width = 2;
  tiny.height = 1;
  tiny.pixels = {0, 255, 127, 255, 255, 0, 128, 64};
  auto chw3 = media::rgba_to_chw_f32(tiny, false);
  ZT_REQUIRE_OK(chw3);
  ZT_CHECK_EQ(chw3->size(), std::size_t{6});
  ZT_CHECK(std::fabs((*chw3)[0] - (-1.0f)) < 1e-6f);
  ZT_CHECK(std::fabs((*chw3)[1] - 1.0f) < 1e-6f);
  ZT_CHECK(std::fabs((*chw3)[2] - 1.0f) < 1e-6f);
  ZT_CHECK(std::fabs((*chw3)[3] - (-1.0f)) < 1e-6f);
  auto chw4 = media::rgba_to_chw_f32(tiny, true);
  ZT_REQUIRE_OK(chw4);
  ZT_CHECK_EQ(chw4->size(), std::size_t{8});

  // Lossless PNG and WebP encode -> data-URL / file roundtrip bit-for-bit.
  const media::RgbaImage pat = make_pattern_rgba(24, 16);
  auto png_bytes = media::encode_png(pat, true);
  ZT_REQUIRE_OK(png_bytes);
  ZT_CHECK(media::sniff_image_format(*png_bytes) == media::ImageFormat::Png);
  const std::string data_url = "  data:image/png;base64," + zethus::base64_encode(*png_bytes) + "\n";
  auto dec_png = media::decode_data_url_or_base64(data_url, true);
  ZT_REQUIRE_OK(dec_png);
  ZT_CHECK(dec_png->has_alpha);
  ZT_CHECK_EQ(dec_png->image.width, pat.width);
  ZT_CHECK_EQ(dec_png->image.height, pat.height);
  ZT_CHECK(dec_png->image.pixels == pat.pixels);

  auto webp_lossless = media::encode_webp(pat, 100, true, true);
  ZT_REQUIRE_OK(webp_lossless);
  ZT_CHECK(media::sniff_image_format(*webp_lossless) == media::ImageFormat::Webp);
  auto dec_webp = media::decode_image_bytes(*webp_lossless, true);
  ZT_REQUIRE_OK(dec_webp);
  ZT_CHECK(dec_webp->has_alpha);
  ZT_CHECK(dec_webp->image.pixels == pat.pixels);

  // File write & decode roundtrip for PNG, JPEG, WebP under scratch dir.
  const fs::path root = scratch_dir() / "media_image_roundtrip";
  ZT_REQUIRE_OK(media::write_image_file(root / "out.png", pat, 95, true));
  ZT_REQUIRE_OK(media::write_image_file(root / "out.jpg", pat, 98, false));
  ZT_REQUIRE_OK(media::write_image_file(root / "out.webp", pat, 90, false, false));
  ZT_CHECK_ERR(media::write_image_file(root / "out.bmp", pat), zethus::Errc::Unsupported);

  auto file_png = media::decode_image_file(root / "out.png", true);
  ZT_REQUIRE_OK(file_png);
  ZT_CHECK(file_png->image.pixels == pat.pixels);

  auto file_jpg = media::decode_image_file(root / "out.jpg", false);
  ZT_REQUIRE_OK(file_jpg);
  ZT_CHECK(!file_jpg->has_alpha);
  ZT_CHECK_EQ(file_jpg->image.width, pat.width);
  ZT_CHECK_EQ(file_jpg->image.height, pat.height);

  auto file_webp = media::decode_image_file(root / "out.webp", false);
  ZT_REQUIRE_OK(file_webp);
  ZT_CHECK(!file_webp->has_alpha);
  ZT_CHECK_EQ(file_webp->image.width, pat.width);
  ZT_CHECK_EQ(file_webp->image.height, pat.height);
}

ZT_TEST(media_image, parity) {
  const fs::path fixture_path = repo_file("native/tests/data/media_image_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("media image parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);

  const j::Value* decode_arr = parsed->find("decode_cases");
  const j::Value* resize_arr = parsed->find("resize_cases");
  const j::Value* outpaint_obj = parsed->find("outpaint_canvas_case");
  ZT_REQUIRE(decode_arr != nullptr && decode_arr->is_array());
  ZT_REQUIRE(resize_arr != nullptr && resize_arr->is_array());
  ZT_REQUIRE(outpaint_obj != nullptr && outpaint_obj->is_object());

  int exact_decodes = 0;
  int lossy_decodes = 0;
  for (const auto& c : decode_arr->as_array()) {
    const std::string name = c.find("name")->as_string();
    const bool lossless = c.find("lossless")->as_bool();
    const bool keep_alpha = c.find("keep_alpha")->as_bool();
    const std::vector<std::uint8_t> raw = decode_b64_req(c.find("data_b64")->as_string());
    const std::vector<std::uint8_t> exp_rgba = decode_b64_req(c.find("expected_rgba_b64")->as_string());
    const int exp_w = as_int(*c.find("expected_w"));
    const int exp_h = as_int(*c.find("expected_h"));
    const int exp_ori = as_int(*c.find("expected_ori"));
    const bool exp_alpha = c.find("expected_has_alpha")->as_bool();

    auto got = media::decode_image_bytes(raw, keep_alpha);
    ZT_REQUIRE_OK(got);
    ZT_CHECK_EQ(got->image.width, exp_w);
    ZT_CHECK_EQ(got->image.height, exp_h);
    ZT_CHECK_EQ(got->exif_orientation, exp_ori);
    ZT_CHECK_EQ(got->has_alpha, exp_alpha);

    const DiffStats st = compare_rgba(got->image, exp_rgba);
    if (lossless) {
      ++exact_decodes;
      if (st.max_abs != 0) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "lossless decode '%s': expected bit-exact, got max_abs=%d mae=%.4f",
                      name.c_str(), st.max_abs, st.mae);
        ::zt::record_failure(__FILE__, __LINE__, buf);
      }
    } else {
      ++lossy_decodes;
      if (st.mae > 2.0 || st.max_abs > 16) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "lossy decode '%s': mae=%.4f max_abs=%d exceeded tolerance",
                      name.c_str(), st.mae, st.max_abs);
        ::zt::record_failure(__FILE__, __LINE__, buf);
      }
    }
  }

  int resize_count = 0;
  for (const auto& c : resize_arr->as_array()) {
    const std::string name = c.find("name")->as_string();
    const std::string filter_name = c.find("filter")->as_string();
    media::RgbaImage src;
    src.width = as_int(*c.find("src_w"));
    src.height = as_int(*c.find("src_h"));
    src.pixels = decode_b64_req(c.find("src_rgba_b64")->as_string());
    const int tw = as_int(*c.find("target_w"));
    const int th = as_int(*c.find("target_h"));
    const int exp_w = as_int(*c.find("expected_w"));
    const int exp_h = as_int(*c.find("expected_h"));
    const std::vector<std::uint8_t> exp_rgba = decode_b64_req(c.find("expected_rgba_b64")->as_string());

    zethus::Result<media::RgbaImage> got =
        zethus::make_error(zethus::Errc::InvalidArgument, "unhandled");
    if (filter_name == "qwen21_ref") {
      got = media::align_qwen21_ref_rgba(src, tw, th);
    } else if (filter_name == "bilinear") {
      got = media::resize_rgba(src, tw, th, media::ResizeFilter::Bilinear);
    } else if (filter_name == "bicubic") {
      got = media::resize_rgba(src, tw, th, media::ResizeFilter::Bicubic);
    } else {
      got = media::resize_rgba(src, tw, th, media::ResizeFilter::Lanczos);
    }
    ZT_REQUIRE_OK(got);
    ZT_CHECK_EQ(got->width, exp_w);
    ZT_CHECK_EQ(got->height, exp_h);
    const DiffStats st = compare_rgba(*got, exp_rgba);
    ++resize_count;
    if (st.mae > 1.5 || st.max_abs > 12) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "resize '%s': mae=%.4f max_abs=%d exceeded tolerance",
                    name.c_str(), st.mae, st.max_abs);
      ::zt::record_failure(__FILE__, __LINE__, buf);
    }
  }

  // Outpaint canvas composition: exact fill borders + tight inner resize parity.
  media::RgbaImage op_src;
  op_src.width = as_int(*outpaint_obj->find("src_w"));
  op_src.height = as_int(*outpaint_obj->find("src_h"));
  op_src.pixels = decode_b64_req(outpaint_obj->find("src_rgba_b64")->as_string());
  const j::Value* pl_v = outpaint_obj->find("placement");
  media::OutpaintPlacement pl;
  pl.width = as_int(*pl_v->find("width"));
  pl.height = as_int(*pl_v->find("height"));
  pl.inner_width = as_int(*pl_v->find("inner_width"));
  pl.inner_height = as_int(*pl_v->find("inner_height"));
  pl.left = as_int(*pl_v->find("left"));
  pl.top = as_int(*pl_v->find("top"));
  const std::vector<std::uint8_t> exp_canvas = decode_b64_req(outpaint_obj->find("expected_rgba_b64")->as_string());

  auto canvas = media::compose_outpaint_canvas_rgba(op_src, pl, {127, 127, 127, 255});
  ZT_REQUIRE_OK(canvas);
  ZT_CHECK_EQ(canvas->width, pl.width);
  ZT_CHECK_EQ(canvas->height, pl.height);
  for (int y = 0; y < pl.height; ++y) {
    for (int x = 0; x < pl.width; ++x) {
      const bool inside = x >= pl.left && x < pl.left + pl.inner_width && y >= pl.top && y < pl.top + pl.inner_height;
      const std::size_t off = (static_cast<std::size_t>(y) * pl.width + x) * 4;
      if (!inside) {
        if (canvas->pixels[off + 0] != 127 || canvas->pixels[off + 1] != 127 ||
            canvas->pixels[off + 2] != 127 || canvas->pixels[off + 3] != 255) {
          ::zt::record_failure(__FILE__, __LINE__, "outpaint border pixel mismatch");
          break;
        }
      }
    }
  }
  const DiffStats op_st = compare_rgba(*canvas, exp_canvas);
  ZT_CHECK(op_st.mae <= 1.5 && op_st.max_abs <= 12);

  std::printf("[media_image_parity] %d exact lossless decodes + %d lossy decodes + %d resize + outpaint canvas ok\n",
              exact_decodes, lossy_decodes, resize_count);
}
