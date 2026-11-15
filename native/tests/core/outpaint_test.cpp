// The native outward-outpainting placement (Z-839 Step 1c.1). Two layers:
//   * pure-host unit cases that always run (the no-op rules, the legacy shrink path vs the outward
//     expand path, and the probe's A1 geometry) — no fixture needed;
//   * parity, which reads the committed golden (native/tests/data/outpaint_parity.json, written by
//     tools/ops/gen_outpaint_parity.py from engine_bridge._outpaint_placement) and holds every field
//     of every case bit-for-bit: the four dims doubles and the six integer geometry values, or the
//     same no-op. The golden is committed, so this always runs. Nothing here touches a GPU.

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "zethus/formats/json.hpp"
#include "zethus/media/outpaint.hpp"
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

double as_double(const j::Value& v) { return v.as_number().f64; }

std::optional<bool> opt_bool(const j::Value* v) {
  if (v == nullptr || v->is_null()) return std::nullopt;
  return v->as_bool();
}

std::optional<std::array<int, 2>> opt_pair(const j::Value* v) {
  if (v == nullptr || v->is_null()) return std::nullopt;
  const auto& a = v->as_array();
  return std::array<int, 2>{as_int(a[0]), as_int(a[1])};
}

std::optional<media::OutpaintDims> opt_dims(const j::Value* v) {
  if (v == nullptr || v->is_null()) return std::nullopt;
  const auto& a = v->as_array();
  return media::OutpaintDims{as_double(a[0]), as_double(a[1]), as_double(a[2]), as_double(a[3])};
}

media::OutpaintRequest request_from(const j::Value& in) {
  media::OutpaintRequest r;
  r.source_width = as_int(*in.find("source_width"));
  r.source_height = as_int(*in.find("source_height"));
  r.guide_mode = in.find("guide_mode")->as_string();
  r.width = as_int(*in.find("width"));
  r.height = as_int(*in.find("height"));
  r.quantize_margins = as_int(*in.find("quantize_margins"));
  r.selected = opt_pair(in.find("selected"));
  r.grid_snap = as_int(*in.find("grid_snap"));
  r.max_edge = as_int(*in.find("max_edge"));
  r.max_area = as_int(*in.find("max_area"));
  r.outpaint_enabled = opt_bool(in.find("outpaint_enabled"));
  r.outpaint_fit_aspect = opt_bool(in.find("outpaint_fit_aspect"));
  r.outpaint_margins = opt_dims(in.find("outpaint_margins"));
  r.expand_outward = in.find("expand_outward")->as_bool();
  return r;
}

std::string dims_str(const media::OutpaintDims& d) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "[%.17g, %.17g, %.17g, %.17g]", d[0], d[1], d[2], d[3]);
  return buf;
}

}  // namespace

ZT_TEST(outpaint, basics) {
  // A1 (the probe's portrait outward case): 768x1024 into 832x480 expands the canvas to 1776x1024
  // with the control image at inner (1024, 752), top 0, left 512.
  media::OutpaintRequest a1;
  a1.source_width = 768;
  a1.source_height = 1024;
  a1.guide_mode = "V";
  a1.width = 832;
  a1.height = 480;
  a1.quantize_margins = 32;
  a1.outpaint_enabled = true;
  a1.outpaint_fit_aspect = true;
  a1.outpaint_margins = media::OutpaintDims{0.0, 0.0, 0.0, 0.0};
  a1.expand_outward = true;
  auto p = media::outpaint_placement(a1);
  ZT_REQUIRE(p.has_value());
  ZT_CHECK_EQ(p->width, 1776);
  ZT_CHECK_EQ(p->height, 1024);
  ZT_CHECK_EQ(p->inner_height, 1024);
  ZT_CHECK_EQ(p->inner_width, 752);
  ZT_CHECK_EQ(p->top, 0);
  ZT_CHECK_EQ(p->left, 512);
  ZT_CHECK_NEAR(p->dims[2], 65.49479166666667, 1e-9);
  ZT_CHECK_NEAR(p->dims[3], 65.625, 1e-9);

  // The no-op rules: disabled, an unknown guide letter, and a zero source.
  auto disabled = a1;
  disabled.outpaint_enabled = false;
  ZT_CHECK(!media::outpaint_placement(disabled).has_value());
  auto bad_mode = a1;
  bad_mode.guide_mode = "X";
  ZT_CHECK(!media::outpaint_placement(bad_mode).has_value());
  auto zero_src = a1;
  zero_src.source_width = 0;
  ZT_CHECK(!media::outpaint_placement(zero_src).has_value());

  // The aspect-tolerance no-op (probe C): 1920x1080 vs 832x480 is within 3%, so nothing expands.
  media::OutpaintRequest c;
  c.source_width = 1920;
  c.source_height = 1080;
  c.guide_mode = "V";
  c.width = 832;
  c.height = 480;
  c.quantize_margins = 32;
  c.outpaint_enabled = true;
  c.expand_outward = true;
  ZT_CHECK(!media::outpaint_placement(c).has_value());

  // The legacy shrink path (no outward option set) keeps the requested canvas instead of expanding.
  media::OutpaintRequest legacy;
  legacy.source_width = 768;
  legacy.source_height = 1024;
  legacy.guide_mode = "V";
  legacy.width = 832;
  legacy.height = 480;
  legacy.quantize_margins = 32;
  auto lp = media::outpaint_placement(legacy);
  ZT_REQUIRE(lp.has_value());
  ZT_CHECK_EQ(lp->width, 832);
  ZT_CHECK_EQ(lp->height, 480);
}

ZT_TEST(outpaint, parity) {
  const fs::path fixture_path = repo_file("native/tests/data/outpaint_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("outpaint parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);
  const j::Value* cases = parsed->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());

  int total = 0, placements = 0, noops = 0;
  int ci = 0;
  for (const auto& c : cases->as_array()) {
    const j::Value* in = c.find("input");
    const j::Value* res = c.find("result");
    ZT_REQUIRE(in != nullptr && in->is_object() && res != nullptr);
    const media::OutpaintRequest r = request_from(*in);
    const auto got = media::outpaint_placement(r);
    ++total;
    const std::string tag = "case " + std::to_string(ci);
    if (res->is_null()) {
      ++noops;
      if (got.has_value()) {
        ::zt::record_failure(__FILE__, __LINE__,
                             tag + ": expected no-op, got canvas " + std::to_string(got->width) + "x" + std::to_string(got->height));
      }
      ++ci;
      continue;
    }
    ++placements;
    if (!got.has_value()) {
      ::zt::record_failure(__FILE__, __LINE__, tag + ": expected a placement, got no-op");
      ++ci;
      continue;
    }
    const j::Value* dims = res->find("dims");
    const j::Value* inner = res->find("inner");
    ZT_REQUIRE(dims && dims->is_array() && inner && inner->is_array());
    const auto& da = dims->as_array();
    const auto& ia = inner->as_array();
    bool ok = true;
    for (std::size_t k = 0; k < 4; ++k) {
      if (got->dims[k] != as_double(da[k])) ok = false;
    }
    if (got->inner_height != as_int(ia[0]) || got->inner_width != as_int(ia[1]) ||
        got->top != as_int(*res->find("top")) || got->left != as_int(*res->find("left")) ||
        got->width != as_int(*res->find("width")) || got->height != as_int(*res->find("height"))) {
      ok = false;
    }
    if (!ok) {
      char buf[320];
      std::snprintf(buf, sizeof(buf),
                    "%s: exp dims=%s inner=(%d,%d) top=%d left=%d canvas=%dx%d | got dims=%s inner=(%d,%d) top=%d left=%d canvas=%dx%d",
                    tag.c_str(), dims_str(media::OutpaintDims{as_double(da[0]), as_double(da[1]), as_double(da[2]), as_double(da[3])}).c_str(),
                    as_int(ia[0]), as_int(ia[1]), as_int(*res->find("top")), as_int(*res->find("left")),
                    as_int(*res->find("width")), as_int(*res->find("height")),
                    dims_str(got->dims).c_str(), got->inner_height, got->inner_width, got->top, got->left, got->width, got->height);
      ::zt::record_failure(__FILE__, __LINE__, buf);
    }
    ++ci;
  }
  std::printf("[outpaint_parity] %d cases (%d placements, %d no-ops) matched bit-for-bit\n", total, placements, noops);
}