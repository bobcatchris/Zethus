// The pipeline plan (native/core/ltx25_pipeline_plan.json) against its two sources of truth: the
// family's manifest (native/manifests/ltx2_5_distilled.json), whose section 7.3 fields the runner
// executes, and the sampler's compiled schedules (ltx25_sampler.hpp). The plan is a review artifact;
// this test is the refusal of any drift between the three statements.
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "zethus/core/ltx25_sampler.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/manifest.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

const json::Value& member(const json::Value& object, const char* key) {
  const json::Value* value = object.find(key);
  ZT_REQUIRE(value != nullptr);
  return *value;
}

std::vector<double> number_array(const json::Value& value) {
  ZT_REQUIRE(value.is_array());
  std::vector<double> out;
  for (const json::Value& item : value.as_array()) {
    ZT_REQUIRE(item.is_number());
    out.push_back(item.as_number().f64);
  }
  return out;
}

void check_sigmas(const std::vector<double>& plan, const std::vector<double>& manifest,
                  const float* compiled, std::size_t compiled_count) {
  ZT_CHECK_EQ(plan.size(), manifest.size());
  ZT_REQUIRE_EQ(plan.size(), compiled_count);
  for (std::size_t i = 0; i < plan.size(); ++i) {
    ZT_CHECK_EQ(plan[i], manifest[i]);
    ZT_CHECK_EQ(static_cast<float>(plan[i]), compiled[i]);
  }
}

}  // namespace

ZT_TEST(ltx25_pipeline_plan, the_plan_the_manifest_and_the_sampler_agree) {
  const std::filesystem::path root = ZETHUS_REPO_ROOT_DIR;
  Result<models::Manifest> manifest = models::load_manifest(root / "native" / "manifests" / "ltx2_5_distilled.json");
  ZT_REQUIRE_OK(manifest);
  ZT_REQUIRE(manifest->family_fields.has_value());
  const models::ManifestFamilyFields& fields = *manifest->family_fields;

  Result<json::Value> parsed = json::parse(read_text(root / "native" / "core" / "ltx25_pipeline_plan.json"));
  ZT_REQUIRE_OK(parsed);
  const json::Value& plan = *parsed;

  ZT_CHECK_EQ(member(plan, "family").as_string(), std::string(models::canonical_family(manifest->family)));
  ZT_CHECK_EQ(member(plan, "scheduler").as_string(), fields.scheduler);

  const json::Value& rates = member(plan, "rates");
  ZT_CHECK_EQ(member(rates, "fps").as_number().f64, fields.fps);
  ZT_CHECK_EQ(member(rates, "audio_sample_rate").as_number().u64,
              static_cast<std::uint64_t>(fields.audio_sample_rate));
  ZT_CHECK_EQ(member(rates, "audio_latent_frames_per_second").as_number().f64, 25.0);

  const json::Value& stages = member(plan, "stages");
  ZT_REQUIRE(stages.is_array());
  ZT_REQUIRE_EQ(stages.as_array().size(), std::size_t{3});
  const json::Value& stage_1 = stages.as_array()[0];
  const json::Value& stage_2 = stages.as_array()[2];
  ZT_CHECK_EQ(member(stage_1, "steps").as_number().u64, fields.stage_1_sigmas.size() - 1);
  ZT_CHECK_EQ(member(stage_2, "steps").as_number().u64, fields.stage_2_sigmas.size() - 1);
  check_sigmas(number_array(member(stage_1, "sigma_values")), fields.stage_1_sigmas,
               ltx25::kStage1Sigmas.data(), ltx25::kStage1Sigmas.size());
  check_sigmas(number_array(member(stage_2, "sigma_values")), fields.stage_2_sigmas,
               ltx25::kStage2Sigmas.data(), ltx25::kStage2Sigmas.size());

  // Every component the route names as native is a component the manifest carries; the manifest's
  // two remaining components are accounted for (the gateway's text encoder, the unused temporal
  // upscaler).
  const json::Value& events = member(plan, "events");
  const std::string completed = member(events, "job_completed").as_string();
  for (const char* id : {"transformer", "text_embedding_projection", "video_connector", "audio_connector",
                         "spatial_upscaler", "video_vae", "audio_vae", "vocoder"}) {
    ZT_CHECK(completed.find(id) != std::string::npos);
    ZT_CHECK(manifest->find(id) != nullptr);
  }
  ZT_CHECK(manifest->find("text_encoder") != nullptr);
  ZT_CHECK(manifest->find("temporal_upscaler") != nullptr);
  ZT_CHECK(fields.frame_formula[0] == 8 && fields.frame_formula[1] == 1);
}
