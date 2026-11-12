// Z-833: the still-image families the native 2D lane names (models/dit2d.hpp), pinned twice - against the six
// engine_bridge.py entries the gateway routes on, and against the plan arithmetic a request goes through before
// any weight is read. No checkpoint, no card, no plugin: a family table and a rounding rule.
#include "zt_test.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "zethus/models/dit2d.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

std::filesystem::path repo_file(const char* relative) {
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

}  // namespace

ZT_TEST(dit2d, the_six_families_are_the_ones_the_engine_lists) {
  const std::span<const dit2d::FamilySpec> table = dit2d::families();
  ZT_REQUIRE_EQ(table.size(), std::size_t{6});

  // The engine's own entry for each family, and not a later family that mentions the same words: the entry's
  // text runs from its key to the next family key, and it must carry the same steps, grid and kind.
  const std::string engine = read_text(repo_file("backend/app/engine/engine_bridge.py"));
  ZT_REQUIRE(!engine.empty());

  for (const dit2d::FamilySpec& spec : table) {
    const std::string key = "\"" + std::string(spec.id) + "\": {";
    const std::size_t begin = engine.find(key);
    if (begin == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, "engine_bridge.py has no FAMILY_SPECS entry " + key + " (family table drift)");
      continue;
    }
    const std::size_t end = engine.find("\n    },", begin);
    ZT_REQUIRE(end != std::string::npos);
    const std::string entry = engine.substr(begin, end - begin);

    const std::string steps = "\"steps\": " + std::to_string(spec.steps);
    if (entry.find(steps) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, key + " no longer carries " + steps + " (family table drift)");
    }
    const std::string snap = "\"size_snap\": " + std::to_string(spec.size_snap);
    if (entry.find(snap) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, key + " no longer carries " + snap + " (family table drift)");
    }
    if (entry.find("\"kind\": \"image\"") == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, key + " is no longer kind \"image\" (family table drift)");
    }
  }

  ZT_CHECK(dit2d::find_family("krea2_raw") != nullptr);
  ZT_CHECK_EQ(dit2d::find_family("krea2_raw")->steps, std::uint32_t{52});
  ZT_CHECK(dit2d::find_family("krea2_raw")->family == dit2d::Family::Krea2Raw);
  ZT_CHECK(dit2d::find_family("ltx25_distilled") == nullptr);  // a video family is not a still-image family
}

ZT_TEST(dit2d, a_side_snaps_down_to_the_grid_with_the_grid_as_the_floor) {
  const dit2d::StillRequest request{1000, 1000, 0};
  const Result<dit2d::StillPlan> planned = dit2d::plan("krea2_turbo", request);
  ZT_REQUIRE_OK(planned);
  ZT_CHECK_EQ(planned.value().width, std::uint32_t{992});   // 1000 // 32 = 31 cells, not 1024
  ZT_CHECK_EQ(planned.value().height, std::uint32_t{992});
  ZT_CHECK_EQ(planned.value().steps, std::uint32_t{8});     // the family's own schedule, since the request named none

  const Result<dit2d::StillPlan> grid = dit2d::plan("qwen21_base", dit2d::StillRequest{1024, 768, 0});
  ZT_REQUIRE_OK(grid);
  ZT_CHECK_EQ(grid.value().width, std::uint32_t{1024});     // a side already on the grid is left alone
  ZT_CHECK_EQ(grid.value().height, std::uint32_t{768});

  const Result<dit2d::StillPlan> small = dit2d::plan("krea_noct", dit2d::StillRequest{20, 40, 0});
  ZT_REQUIRE_OK(small);
  ZT_CHECK_EQ(small.value().width, std::uint32_t{32});      // smaller than one cell takes the cell
  ZT_CHECK_EQ(small.value().height, std::uint32_t{32});
}

ZT_TEST(dit2d, a_named_step_count_is_taken_and_zero_means_the_familys_own) {
  const Result<dit2d::StillPlan> raw = dit2d::plan("krea2_raw", dit2d::StillRequest{512, 512, 0});
  ZT_REQUIRE_OK(raw);
  ZT_CHECK_EQ(raw.value().steps, std::uint32_t{52});

  const Result<dit2d::StillPlan> override = dit2d::plan("qwen21_turbo", dit2d::StillRequest{512, 512, 3});
  ZT_REQUIRE_OK(override);
  ZT_CHECK_EQ(override.value().steps, std::uint32_t{3});
  ZT_CHECK_EQ(override.value().width, std::uint32_t{512});
}

ZT_TEST(dit2d, a_family_the_lane_does_not_carry_and_a_zero_side_are_refused) {
  ZT_CHECK_ERR(dit2d::plan("qwen21_unknown", dit2d::StillRequest{512, 512, 0}), Errc::Unsupported);
  ZT_CHECK_ERR(dit2d::plan("", dit2d::StillRequest{512, 512, 0}), Errc::Unsupported);
  ZT_CHECK_ERR(dit2d::plan("krea2_turbo", dit2d::StillRequest{0, 512, 0}), Errc::InvalidArgument);
  ZT_CHECK_ERR(dit2d::plan("krea2_turbo", dit2d::StillRequest{512, 0, 0}), Errc::InvalidArgument);
}
