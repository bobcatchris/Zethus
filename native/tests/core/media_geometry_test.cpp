// The native bit-exact media geometry (Z-839 Step 1c.2 increment 1). Two layers:
//   * pure-host unit cases that always run (orientation 1 is a copy, a rotate swaps the axes, the
//     Qwen2.1 grid dims, a non-positive source is returned untouched) — no fixture needed;
//   * parity, which reads the committed golden (native/tests/data/media_geometry_parity.json, written
//     by tools/ops/gen_media_geometry_parity.py from PIL ImageOps.exif_transpose and
//     engine_bridge._qwen21_ref_image) and holds every orientation pixel byte and every grid
//     dimension bit-for-bit. The golden is committed, so this always runs. Nothing here touches a GPU.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "zethus/formats/json.hpp"
#include "zethus/media/geometry.hpp"
#include "zt_test.hpp"

namespace fs = std::filesystem;
namespace j = zethus::json;
namespace media = zethus::media;

namespace {

fs::path repo_file(const char* relative) { return fs::path(ZETHUS_REPO_ROOT_DIR) / relative; }

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int as_int(const j::Value& v) {
  const j::Number& n = v.as_number();
  return n.fits_u64 ? static_cast<int>(n.u64) : static_cast<int>(n.f64);
}

media::RgbaImage image_from(const j::Value& arr, int w, int h) {
  media::RgbaImage im;
  im.width = w;
  im.height = h;
  for (const auto& v : arr.as_array()) im.pixels.push_back(static_cast<std::uint8_t>(as_int(v)));
  return im;
}

}  // namespace

ZT_TEST(media_geometry, basics) {
  media::RgbaImage src;
  src.width = 3;
  src.height = 2;
  src.pixels.resize(3 * 2 * 4);
  for (int i = 0; i < 3 * 2; ++i) {
    src.pixels[i * 4 + 0] = static_cast<std::uint8_t>(i + 1);
    src.pixels[i * 4 + 3] = static_cast<std::uint8_t>(200 + i);
  }

  // Orientation 1 (and an unknown tag) is a plain copy, alpha included.
  auto copy = media::orient_rgba(src, 1);
  ZT_CHECK_EQ(copy.width, 3);
  ZT_CHECK_EQ(copy.height, 2);
  ZT_CHECK(copy.pixels == src.pixels);
  ZT_CHECK(media::orient_rgba(src, 9).pixels == src.pixels);

  // A rotate tag swaps the axes; a flip tag does not.
  auto rot = media::orient_rgba(src, 6);
  ZT_CHECK_EQ(rot.width, 2);
  ZT_CHECK_EQ(rot.height, 3);
  ZT_CHECK_EQ(static_cast<int>(rot.pixels.size()), 2 * 3 * 4);
  auto flip = media::orient_rgba(src, 2);
  ZT_CHECK_EQ(flip.width, 3);
  ZT_CHECK_EQ(flip.height, 2);

  // Qwen2.1 grid alignment: a square source to a square target stays square; the 832x480 target
  // area gives 640x640 for a 64x64 source (matches the reference).
  auto g1 = media::qwen21_grid_dims(64, 64, 512, 512);
  ZT_CHECK_EQ(g1.width, 512);
  ZT_CHECK_EQ(g1.height, 512);
  auto g2 = media::qwen21_grid_dims(64, 64, 832, 480);
  ZT_CHECK_EQ(g2.width, 640);
  ZT_CHECK_EQ(g2.height, 640);
  // A non-positive source dimension is returned untouched.
  auto g3 = media::qwen21_grid_dims(0, 100, 512, 512);
  ZT_CHECK_EQ(g3.width, 0);
  ZT_CHECK_EQ(g3.height, 100);
}

ZT_TEST(media_geometry, parity) {
  const fs::path fixture_path = repo_file("native/tests/data/media_geometry_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("media geometry parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);

  const j::Value* orient = parsed->find("orient_cases");
  const j::Value* grid = parsed->find("grid_cases");
  ZT_REQUIRE(orient != nullptr && orient->is_array());
  ZT_REQUIRE(grid != nullptr && grid->is_array());

  int orient_total = 0, grid_total = 0;
  int oi = 0;
  for (const auto& c : orient->as_array()) {
    const int w = as_int(*c.find("w"));
    const int h = as_int(*c.find("h"));
    const int orientation = as_int(*c.find("orientation"));
    const media::RgbaImage src = image_from(*c.find("src"), w, h);
    const auto got = media::orient_rgba(src, orientation);
    const int exp_w = as_int(*c.find("out_w"));
    const int exp_h = as_int(*c.find("out_h"));
    const auto& exp = c.find("out")->as_array();
    ++orient_total;
    const std::string tag = "orient case " + std::to_string(oi);
    bool ok = got.width == exp_w && got.height == exp_h && got.pixels.size() == exp.size();
    if (ok) {
      for (std::size_t k = 0; k < exp.size(); ++k) {
        if (got.pixels[k] != static_cast<std::uint8_t>(as_int(exp[k]))) { ok = false; break; }
      }
    }
    if (!ok) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "%s (ori=%d): exp %dx%zu bytes, got %dx%zu bytes",
                    tag.c_str(), orientation, exp_w, exp.size(), got.width, got.pixels.size());
      ::zt::record_failure(__FILE__, __LINE__, buf);
    }
    ++oi;
  }

  int gi = 0;
  for (const auto& c : grid->as_array()) {
    const auto got = media::qwen21_grid_dims(as_int(*c.find("src_w")), as_int(*c.find("src_h")),
                                             as_int(*c.find("width")), as_int(*c.find("height")));
    const int exp_w = as_int(*c.find("new_w"));
    const int exp_h = as_int(*c.find("new_h"));
    ++grid_total;
    if (got.width != exp_w || got.height != exp_h) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "grid case %d: exp %dx%d, got %dx%d", gi, exp_w, exp_h, got.width, got.height);
      ::zt::record_failure(__FILE__, __LINE__, buf);
    }
    ++gi;
  }
  std::printf("[media_geometry_parity] %d orientation cases + %d grid cases matched bit-for-bit\n", orient_total, grid_total);
}