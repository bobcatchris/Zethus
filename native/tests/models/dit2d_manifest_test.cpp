// The strict manifest parser the core uses must accept every shipped DiT manifest.
// RED-LIGHT for the 2026-11-21 launcher defect: an `adapters` documentation field had been added
// to the six manifests, which the core's strict `Fields` check rejected with "unknown field",
// so zethus-core exited immediately and the owner's Studio would not start. No gate caught it;
// this one does. Host code only: no GPU, no checkpoint payloads.
#include <array>
#include <filesystem>
#include <string_view>

#include "zethus/models/manifest.hpp"
#include "zt_test.hpp"

using namespace zethus;

ZT_TEST(dit2d_manifest, every_dit_manifest_parses_with_the_strict_core_reader) {
  constexpr std::array<std::string_view, 6> kFamilies = {"qwen21_base", "qwen21_turbo", "qwen21_noctq",
                                                         "krea_noct", "krea2_turbo", "krea2_raw"};
  const std::filesystem::path root = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "manifests";
  for (const std::string_view family : kFamilies) {
    const Result<models::Manifest> m = models::load_manifest(root / (std::string(family) + ".json"));
    ZT_REQUIRE_OK(m);
    ZT_CHECK_EQ(m.value().family, std::string(family));
    ZT_REQUIRE(m.value().find("transformer") != nullptr);
  }
}
