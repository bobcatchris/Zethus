// The job engine: what a GENERATE does today (a protocol-conformance workload on the backend, and nothing it
// does not do), the events it publishes in order, and how it refuses, cancels and shuts down. It runs on the
// mock backend plugin beside this program, so it needs no GPU and runs on every machine. The MiniMax H3 route is
// run for real at the end: its staged inputs, its refusals and the two latents it answers with, over the small
// synthetic model of ../models/h3_synthetic.hpp that the engine's h3_runner seam stands in for the checkpoint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>

#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "../models/h3_synthetic.hpp"
#include "adapter_fixture.hpp"
#include "ipc_rig.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/core/ipc/dit2d_receipt.hpp"
#include "zethus/core/qwen9b_text.hpp"
#include "zethus/media/image.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;
using zt::rig::Collector;

namespace {

constexpr auto kLong = 20000ms;  // a wait that only a defect would run out

struct Fixture {
  Collector sink;
  JobEngine engine;
  explicit Fixture(EngineConfig config) : engine(std::move(config), sink) { ZT_REQUIRE_OK(engine.prepare()); }
};

// Runs one job to its release and returns the names of its events.
std::vector<std::string> run_to_release(Fixture& f, const std::string& job_id, GenerateSpec spec, std::uint64_t owner = 1) {
  f.engine.submit(owner, job_id, std::move(spec));
  ZT_REQUIRE(f.sink.wait_for("job_released", job_id, kLong));
  return f.sink.names(job_id);
}

json::Value outcome_of(const Collector& sink, std::string_view name, std::string_view job_id) {
  const std::optional<Event> event = sink.find(name, job_id);
  if (!event) return {};
  return zt::rig::event_json(*event);
}

const JobOutcome* outcome_body(const Event& event) { return std::get_if<JobOutcome>(&event.body); }

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

void set_environment(const char* name, const std::string& value) {
#if defined(_WIN32)
  (void)_putenv_s(name, value.c_str());  // an empty value removes the variable
#else
  if (value.empty()) {
    (void)unsetenv(name);
  } else {
    (void)setenv(name, value.c_str(), 1);
  }
#endif
}

}  // namespace

// ------------------------------------------------------------------------------------------- the helpers

ZT_TEST(ipc_engine, job_ids_are_32_hex_digits_and_do_not_repeat) {
  const std::string a = new_job_id();
  const std::string b = new_job_id();
  ZT_CHECK_EQ(a.size(), 32u);
  ZT_CHECK(a != b);
  for (const char c : a) ZT_CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
}

ZT_TEST(ipc_engine, numbers_are_written_as_the_shortest_json_that_reads_back_the_same) {
  ZT_CHECK_EQ(json_number(0.5), std::string("0.5"));
  ZT_CHECK_EQ(json_number(3.0), std::string("3"));
  ZT_CHECK_EQ(json_number(0.1), std::string("0.1"));
  ZT_CHECK_EQ(json_number(std::nan("")), std::string("null"));
  ZT_CHECK_EQ(json_number(HUGE_VAL), std::string("null"));
  const double awkward = 1.0 / 3.0;
  ZT_CHECK(std::strtod(json_number(awkward).c_str(), nullptr) == awkward);
}

ZT_TEST(ipc_engine, an_outcome_event_keeps_its_typed_copies_beside_its_json) {
  const Event e = make_outcome_event("job_cancelled", "j1", R"({"a":1})", "why", 12.5, 0.25, 3.5);
  ZT_CHECK_EQ(e.name, std::string("job_cancelled"));
  ZT_CHECK_EQ(e.job_id, std::string("j1"));
  ZT_CHECK_EQ(e.mode, std::string("native"));
  ZT_CHECK(e.ts_unix_ns != 0);
  const JobOutcome* o = outcome_body(e);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK_EQ(o->status, std::string("job_cancelled"));
  ZT_CHECK_EQ(o->result_json, std::string(R"({"a":1})"));
  ZT_CHECK_EQ(o->error, std::string("why"));
  ZT_CHECK_NEAR(o->cancel_latency_ms, 12.5, 1e-12);
  ZT_CHECK_NEAR(o->flag_set_ms, 0.25, 1e-12);
  ZT_CHECK_NEAR(o->wall_s, 3.5, 1e-12);

  const Event g = make_generic_event("pong", "", R"({"nonce":7})");
  const auto* generic = std::get_if<GenericEvent>(&g.body);
  ZT_REQUIRE(generic != nullptr);
  ZT_CHECK_EQ(generic->json, std::string(R"({"nonce":7})"));
}

// ------------------------------------------------------------------------------------------ preparation

ZT_TEST(ipc_engine, it_says_what_it_is_and_which_families_it_carries) {
  Fixture f(zt::rig::engine_config());
  const Capabilities caps = f.engine.capabilities();
  const auto value = [&](std::string_view key) { return find_capability(caps, key); };
  ZT_REQUIRE(value("backend").has_value());
  ZT_CHECK_EQ(std::string(*value("backend")), std::string("mock"));
  ZT_CHECK_EQ(std::string(*value("backend.device")), std::string("false"));
  ZT_CHECK_EQ(std::string(*value("workload")), std::string("protocol_conformance"));
  ZT_CHECK_EQ(std::string(*value("produces_media")), std::string("false"));
  // enhance_prompt is deliberately not advertised: the native qwen9b enhancer is a stub that
  // cannot load the GGUF checkpoint and would emit random tokens, so Prompt+ stays on the worker.
  ZT_CHECK_EQ(std::string(*value("commands")), std::string("generate,cancel,settings,ping,shutdown"));
  ZT_CHECK_EQ(std::string(*value("unsupported_commands")), std::string("upscale,benchmark"));
  ZT_CHECK_EQ(std::string(*value("conformance_model_ids")), std::string("mock,conformance"));
  ZT_REQUIRE(value("model.ltx25_distilled").has_value());
  ZT_CHECK_EQ(std::string(*value("model.ltx25_distilled")), std::string("build_verified"));
  // IPC 1.4: a core that carries an LTX family says it can encode the prompt itself, which is what lets a gateway send token ids to it.
  ZT_REQUIRE(value("text.gemma4").has_value());
  ZT_CHECK_EQ(std::string(*value("text.gemma4")), std::string("build_verified"));
  // And that it holds the first frame of a clip at a staged picture, which is what lets a gateway send image_start to it; and guides the last frame with
  // one, which is what lets it send image_end.
  ZT_REQUIRE(value("ltx.first_frame").has_value());
  ZT_CHECK_EQ(std::string(*value("ltx.first_frame")), std::string("build_verified"));
  ZT_REQUIRE(value("ltx.last_frame").has_value());
  ZT_CHECK_EQ(std::string(*value("ltx.last_frame")), std::string("build_verified"));
  // The settled key only: the older spelling of the same family is accepted in a request, never advertised.
  ZT_CHECK(!value("model.ltx2_5_distilled").has_value());
  // Nothing is advertised above what was verified.
  for (const Capability& c : caps) ZT_CHECK(c.value != "e2e_verified" && c.value != "production_enabled");
}

ZT_TEST(ipc_engine, a_family_is_advertised_at_the_state_its_claim_names_on_the_backend_the_claim_names) {
  EngineConfig config = zt::rig::engine_config();
  models::Qualification claim;
  claim.family = "ltx2_5_distilled";  // the older spelling is the same family
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "model.ltx25_distilled").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("e2e_verified"));
    ZT_CHECK_EQ(f.engine.qualification_for("ltx25_distilled"), std::string("e2e_verified"));
    ZT_CHECK_EQ(f.engine.qualification_for("ltx2_5_distilled"), std::string("e2e_verified"));
    ZT_CHECK_EQ(f.engine.qualification_for("some_other_family"), std::string("build_verified"));
  }
  // The same claim, earned on another backend, does not hold on this one: a core never advertises more
  // than the backend it runs has been shown to do.
  config.qualifications[0].backend = "hip";
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("build_verified"));
    ZT_CHECK_EQ(f.engine.qualification_for("ltx25_distilled"), std::string("build_verified"));
  }
  // The conformance workload is not a family and is never claimed at more than build_verified.
  config.qualifications[0].backend = "mock";
  {
    Fixture f(config);
    const std::vector<std::string> events = run_to_release(f, "claim-conformance", zt::rig::generate_spec("mock", 1, 7));
    ZT_CHECK(!events.empty());
    const json::Value done = outcome_of(f.sink, "job_completed", "claim-conformance");
    const json::Value* result = done.find("result");
    ZT_REQUIRE(result != nullptr);
    ZT_CHECK_EQ(zt::rig::string_at(*result, {"qualification"}), std::string("build_verified"));
  }
}

ZT_TEST(ipc_engine, the_text_stage_is_advertised_at_the_state_its_own_claim_names_on_the_backend_the_claim_names) {
  // IPC 1.4: the capability text.gemma4 is the core's own Gemma 4 stage, claimed under that name the way a family is. Without a claim it is build_verified
  // (a gateway uses it only when asked to), with one for this backend it is the claim's state (which is what lets a gateway use it by default), and a claim
  // earned on another backend does not hold here. The family keeps its own claim: the stage's does not lift it.
  EngineConfig config = zt::rig::engine_config();
  {
    Fixture f(config);
    ZT_REQUIRE(find_capability(f.engine.capabilities(), "text.gemma4").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.gemma4")), std::string("build_verified"));
    ZT_CHECK_EQ(f.engine.qualification_for("text.gemma4"), std::string("build_verified"));
  }
  models::Qualification claim;
  claim.family = "text.gemma4";
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "text.gemma4").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "text.gemma4")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("build_verified"));
  }
  config.qualifications[0].backend = "hip";
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.gemma4")), std::string("build_verified"));
  }
  // Which families have the stage: the LTX ones, under either spelling of the key; not the H3 families (their text is the gateway's), not the conformance workload.
  ZT_CHECK(has_core_text_stage("ltx25_distilled"));
  ZT_CHECK(has_core_text_stage("ltx2_5_distilled"));
  ZT_CHECK(has_core_text_stage("ltx25_uncensored"));
  ZT_CHECK(!has_core_text_stage("h3_fasth3_omni"));
  ZT_CHECK(!has_core_text_stage("h3_fl2va"));
  ZT_CHECK(!has_core_text_stage("conformance"));
  ZT_CHECK(!has_core_text_stage(""));
}

ZT_TEST(ipc_engine, a_model_id_resolves_by_family_by_file_or_by_a_reserved_name) {
  Fixture f(zt::rig::engine_config());
  ZT_CHECK_EQ(f.engine.resolve_family("ltx25_distilled"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx-2.5-22b-distilled_diffusion_model_int8_convrot"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx_video/ltx_2_5/ltx-2.5-22b_video_vae_bf16.safetensors"), std::string("ltx25_distilled"));
  // The spelling used before the key was settled still names the family, and the answer is the settled key.
  ZT_CHECK_EQ(f.engine.resolve_family("ltx2_5_distilled"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("mock"), std::string("conformance"));
  ZT_CHECK_EQ(f.engine.resolve_family("conformance"), std::string("conformance"));
  ZT_CHECK_EQ(f.engine.resolve_family("wan-2.2"), std::string());
  ZT_CHECK_EQ(f.engine.resolve_family(""), std::string());
}

ZT_TEST(ipc_engine, a_checkpoint_resolves_under_the_stem_the_catalogue_lists_it_by_whatever_the_suffix) {
  // The gateway lists a checkpoint under its file's stem and sends that as the job's model id; its catalogue lists .safetensors and .gguf files, in
  // either case. The uncensored family's main checkpoint is a .gguf ("ltx25_uncensored_v1.1-Q6_K"), and its stem was not a name the core knew (Z-217).
  EngineConfig config = zt::rig::engine_config();
  ZT_REQUIRE(config.manifests.front().components.size() == 2);
  config.manifests.front().components[0].path = "ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf";
  config.manifests.front().components[1].path = "ltx_video/ltx_2_5/Shouting_Vae.SafeTensors";
  Fixture f(std::move(config));
  for (const char* id : {"ltx25_uncensored_v1.1-Q6_K", "ltx25_uncensored_v1.1-Q6_K.gguf", "ltx_video/ltx_2_5/ltx25_uncensored_v1.1-Q6_K.gguf", "Shouting_Vae",
                         "Shouting_Vae.SafeTensors"}) {
    ZT_CHECK_EQ(f.engine.resolve_family(id), std::string("ltx25_distilled"));
  }
  // what is not the file's name or its stem is still not a name for it: another suffix, a different case of the stem, a part of the suffix
  for (const char* id : {"ltx25_uncensored_v1.1-Q6_K.safetensors", "LTX25_UNCENSORED_V1.1-Q6_K", "ltx25_uncensored_v1.1-Q6_K.ggu", "Shouting_Vae.gguf"}) {
    ZT_CHECK_EQ(f.engine.resolve_family(id), std::string());
  }
}

ZT_TEST(ipc_engine, a_manifest_with_the_older_family_spelling_is_the_same_family) {
  // A manifest written before the key was settled still loads; the core carries it under the settled key.
  EngineConfig config = zt::rig::engine_config();
  config.manifests.front().family = "ltx2_5_distilled";
  Fixture f(std::move(config));
  const Capabilities caps = f.engine.capabilities();
  ZT_CHECK(find_capability(caps, "model.ltx25_distilled").has_value());
  ZT_CHECK(!find_capability(caps, "model.ltx2_5_distilled").has_value());
  ZT_CHECK_EQ(f.engine.resolve_family("ltx25_distilled"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx2_5_distilled"), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx-2.5-22b-distilled_diffusion_model_int8_convrot"), std::string("ltx25_distilled"));
  // A job under the older spelling resolves to the same family: it is refused as a family job (the
  // native pipeline needs staged text), not as an unknown model.
  const std::vector<std::string> names = run_to_release(f, "job-legacy", zt::rig::generate_spec("ltx2_5_distilled", 1, 5));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-legacy");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "staged text"));
}

ZT_TEST(ipc_engine, a_backend_that_is_not_there_is_named_in_the_failure) {
  Collector sink;
  EngineConfig config = zt::rig::engine_config();
  config.backend = "nonesuch";
  JobEngine engine(std::move(config), sink);
  Status s = engine.prepare();
  ZT_REQUIRE(!s.ok());
  ZT_CHECK(contains(s.error().message, "nonesuch"));
}

ZT_TEST(ipc_engine, a_gemm_implementation_the_backend_does_not_list_fails_the_preparation) {
  Collector sink;
  EngineConfig config = zt::rig::engine_config();
  config.gemm_implementation = "no_such_implementation";
  JobEngine engine(std::move(config), sink);
  Status s = engine.prepare();
  ZT_REQUIRE(!s.ok());
  ZT_CHECK(contains(s.error().message, "cannot run the conformance GEMM"));
}

ZT_TEST(ipc_engine, a_job_before_prepare_is_refused_not_started) {
  Collector sink;
  JobEngine engine(zt::rig::engine_config(), sink);
  engine.submit(1, "early", zt::rig::generate_spec());
  ZT_CHECK_EQ(sink.names("early"), (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_CHECK(!engine.busy());
}

ZT_TEST(ipc_engine, a_device_backend_is_refused_without_the_gpu_lease_and_nothing_is_created) {
  const std::filesystem::path plugin = host::plugin_path(executable_dir(), "hip");
  std::error_code ec;
  if (!std::filesystem::exists(plugin, ec)) ZT_SKIP("no device plugin was built beside this program");

  // The description is a static query. The vendor search path is pinned at an empty directory so that even a
  // slip could not reach a GPU, and the lease variable is cleared for the length of the check.
  const char* held = std::getenv("ZETHUS_GPU_LEASE_HELD");
  const std::string held_before = held == nullptr ? std::string() : std::string(held);
  const char* dirs = std::getenv("ZETHUS_BACKEND_DLL_DIRS");
  const std::string dirs_before = dirs == nullptr ? std::string() : std::string(dirs);
  const std::filesystem::path empty_dir = zt::scratch_dir() / "no_vendor_libs";
  std::filesystem::create_directories(empty_dir, ec);
  set_environment("ZETHUS_BACKEND_DLL_DIRS", path_to_utf8(empty_dir));
  set_environment("ZETHUS_GPU_LEASE_HELD", "");

  Collector sink;
  EngineConfig config = zt::rig::engine_config();
  config.backend = "hip";
  JobEngine engine(std::move(config), sink);
  Status s = engine.prepare();

  set_environment("ZETHUS_GPU_LEASE_HELD", held_before);
  set_environment("ZETHUS_BACKEND_DLL_DIRS", dirs_before);
  ZT_REQUIRE(!s.ok());
  ZT_CHECK(contains(s.error().message, "lease"));
}

// ------------------------------------------------------------------------------------- a job, start to end

ZT_TEST(ipc_engine, a_job_runs_its_steps_and_ends_with_a_receipt_then_a_release) {
  Fixture f(zt::rig::engine_config());
  const std::vector<std::string> names = run_to_release(f, "job-a", zt::rig::generate_spec("mock", 3, 7));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "step_progress", "vram", "step_progress", "step_progress", "job_completed",
                                               "job_released"}));
  ZT_CHECK(!f.engine.busy());

  std::uint32_t expected_step = 1;
  for (const Collector::Item& item : f.sink.snapshot()) {
    ZT_CHECK_EQ(item.owner, 1u);
    ZT_CHECK_EQ(item.event.mode, std::string("native"));
    ZT_CHECK(item.event.ts_unix_ns != 0);
    if (item.event.name != "step_progress") continue;
    const auto* progress = std::get_if<StepProgress>(&item.event.body);
    ZT_REQUIRE(progress != nullptr);
    ZT_CHECK_EQ(progress->step, expected_step);
    ZT_CHECK_EQ(progress->total_steps, 3u);
    ZT_CHECK_EQ(progress->status, "conformance:" + std::to_string(expected_step));
    ZT_CHECK_EQ(progress->phase, std::string("conformance"));
    ZT_REQUIRE(progress->vram_shared_mb.has_value());
    ZT_CHECK_NEAR(*progress->vram_shared_mb, 0.0, 0.0);  // the host has no GPU memory to spill from
    ZT_REQUIRE(progress->tflops_sustained.has_value());
    ZT_CHECK(*progress->tflops_sustained > 0.0);
    ZT_REQUIRE(progress->step_time_s.has_value());
    ++expected_step;
  }
  ZT_CHECK_EQ(expected_step, 4u);

  const auto vram = f.sink.find("vram", "job-a");
  ZT_REQUIRE(vram.has_value());
  const auto* sample = std::get_if<VramSample>(&vram->body);
  ZT_REQUIRE(sample != nullptr);
  ZT_REQUIRE(sample->vram_shared_mb.has_value());
  ZT_CHECK_NEAR(*sample->vram_shared_mb, 0.0, 0.0);
}

ZT_TEST(ipc_engine, the_receipt_says_what_ran_and_claims_nothing_more) {
  Fixture f(zt::rig::engine_config());
  (void)run_to_release(f, "job-r", zt::rig::generate_spec("mock", 2, 7));
  const json::Value done = outcome_of(f.sink, "job_completed", "job-r");
  const json::Value* result = done.find("result");
  ZT_REQUIRE(result != nullptr);
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"workload"}), std::string("protocol_conformance"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"qualification"}), std::string("build_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"execution_mode"}), std::string("native"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"engine"}), std::string("zethus-core"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"family"}), std::string("conformance"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"output_file"}), std::string(""));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"component_routes", "text_encode"}), std::string("not_implemented"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"component_routes", "denoise"}), std::string("conformance_gemm"));
  ZT_CHECK_EQ(zt::rig::string_at(*result, {"component_routes", "vae"}), std::string("not_implemented"));

  const json::Value* media = result->find("produced_media");
  ZT_REQUIRE(media != nullptr && media->is_bool());
  ZT_CHECK(!media->as_bool());
  const json::Value* video = result->find("video_url");
  ZT_REQUIRE(video != nullptr);
  ZT_CHECK(video->is_null());
  const json::Value* image = result->find("image_url");
  ZT_REQUIRE(image != nullptr);
  ZT_CHECK(image->is_null());

  const json::Value* matched = zt::rig::at_path(*result, {"verification", "host_reference_match"});
  ZT_REQUIRE(matched != nullptr && matched->is_bool());
  ZT_CHECK(matched->as_bool());
  const json::Value* gemm_steps = zt::rig::at_path(*result, {"verification", "gemm_steps"});
  ZT_REQUIRE(gemm_steps != nullptr && gemm_steps->is_number());
  ZT_CHECK_EQ(gemm_steps->as_number().u64, 2u);
  const json::Value* notes = zt::rig::at_path(*result, {"features", "notes"});
  ZT_REQUIRE(notes != nullptr && notes->is_array());
  ZT_CHECK(!notes->as_array().empty());
  ZT_CHECK(contains(notes->as_array().front().as_string(), "no media was produced"));

  const json::Value released = outcome_of(f.sink, "job_released", "job-r");
  const json::Value* lock = released.find("lock_released");
  ZT_REQUIRE(lock != nullptr && lock->is_bool());
  ZT_CHECK(lock->as_bool());
}

// ---------------------------------------------------------------------------------- adapters (IPC 1.3, Z-175)

namespace {

LoraSpec adapter_of(std::string name, double strength, std::string path = {}, std::uint32_t rank = 0, double alpha = 0.0) {
  LoraSpec adapter;
  adapter.name = std::move(name);
  adapter.strength = strength;
  adapter.path = std::move(path);
  adapter.rank = rank;
  adapter.alpha = alpha;
  return adapter;
}

// The job_rejected reason of a conformance job that names these adapters; the job must be refused, whole, at the door.
std::string adapter_refusal(Fixture& f, const std::string& id, std::vector<LoraSpec> adapters) {
  GenerateSpec spec = zt::rig::generate_spec("mock", 2, 7);
  spec.loras = std::move(adapters);
  const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", id);
  ZT_REQUIRE(rejected.has_value());
  // the refusal reaches the gateway as JSON: it must stay valid whatever the request carried
  const json::Value body = outcome_of(f.sink, "job_rejected", id);
  ZT_CHECK_EQ(zt::rig::string_at(body, {"reason"}), rejected->reason);
  return rejected->reason;
}

}  // namespace

ZT_TEST(ipc_engine, the_conformance_workload_acknowledges_every_adapter_field_and_applies_none) {
  Fixture f(zt::rig::engine_config());
  GenerateSpec spec = zt::rig::generate_spec("mock", 2, 7);
  spec.loras = {adapter_of("style.safetensors", 0.8, "S:/Zethus/ckpts/loras/ltx2/style.safetensors", 32, 16.0),
                adapter_of("plain.safetensors", -0.25),  // what a 1.2 gateway sends: no path, rank or alpha
                adapter_of("", 2.0, "S:/Zethus/ckpts/loras/ltx2/by_path.safetensors", 64, 0.5)};  // named by its path only, at the range's top
  const std::vector<std::string> names = run_to_release(f, "job-ad", std::move(spec));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "step_progress", "vram", "step_progress", "job_completed", "job_released"}));

  const json::Value done = outcome_of(f.sink, "job_completed", "job-ad");
  const json::Value* result = done.find("result");
  ZT_REQUIRE(result != nullptr);
  const json::Value* adapters = result->find("adapters");
  ZT_REQUIRE(adapters != nullptr && adapters->is_array());
  ZT_REQUIRE_EQ(adapters->as_array().size(), 3u);  // all of them, in the order they came
  const auto field = [&](std::size_t i, std::string_view key) { return adapters->as_array()[i].find(key); };
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[0], {"name"}), std::string("style.safetensors"));
  ZT_CHECK(field(0, "strength") != nullptr && field(0, "strength")->as_number().f64 == 0.8);
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[0], {"path"}), std::string("S:/Zethus/ckpts/loras/ltx2/style.safetensors"));
  ZT_CHECK(field(0, "rank") != nullptr && field(0, "rank")->as_number().u64 == 32u);
  ZT_CHECK(field(0, "alpha") != nullptr && field(0, "alpha")->as_number().f64 == 16.0);
  ZT_CHECK(field(0, "applied") != nullptr && field(0, "applied")->is_bool() && !field(0, "applied")->as_bool());
  // a descriptor without the 1.3 fields is echoed as it arrived: nothing is invented for what it did not carry
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[1], {"name"}), std::string("plain.safetensors"));
  ZT_CHECK(field(1, "strength") != nullptr && field(1, "strength")->as_number().f64 == -0.25);
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[1], {"path"}), std::string());
  ZT_CHECK(field(1, "rank") != nullptr && field(1, "rank")->as_number().u64 == 0u);
  ZT_CHECK(field(1, "alpha") != nullptr && field(1, "alpha")->as_number().f64 == 0.0);
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[2], {"name"}), std::string());
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[2], {"path"}), std::string("S:/Zethus/ckpts/loras/ltx2/by_path.safetensors"));
  ZT_CHECK(field(2, "strength") != nullptr && field(2, "strength")->as_number().f64 == 2.0);
  for (std::size_t i = 0; i < 3; ++i) ZT_CHECK(field(i, "applied") != nullptr && !field(i, "applied")->as_bool());

  // and the receipt says plainly that none of them was merged into anything: loras_applied is the gateway receipt's own type (Z-114,
  // the list of what a profile attached), and empty
  const json::Value* applied = zt::rig::at_path(*result, {"features", "loras_applied"});
  ZT_REQUIRE(applied != nullptr && applied->is_array());
  ZT_CHECK(applied->as_array().empty());
  const json::Value* notes = zt::rig::at_path(*result, {"features", "notes"});
  ZT_REQUIRE(notes != nullptr && notes->is_array());
  bool noted = false;
  for (const json::Value& note : notes->as_array()) noted = noted || contains(note.as_string(), "3 adapter descriptors received and not applied");
  ZT_CHECK(noted);
}

ZT_TEST(ipc_engine, an_adapter_name_with_quotes_slashes_and_unicode_comes_back_as_it_went_in) {
  Fixture f(zt::rig::engine_config());
  const std::string name = "st\"yle\\one \xC3\xA9\xE2\x82\xAC.safetensors";  // a quote, a backslash, e-acute and the euro sign
  const std::string path = "C:\\loras\\st\"yle\\one \xC3\xA9\xE2\x82\xAC.safetensors";
  GenerateSpec spec = zt::rig::generate_spec("mock", 1, 7);
  spec.loras = {adapter_of(name, 1.0, path, 16, 16.0)};
  (void)run_to_release(f, "job-ad-text", std::move(spec));
  const json::Value done = outcome_of(f.sink, "job_completed", "job-ad-text");
  const json::Value* adapters = zt::rig::at_path(done, {"result", "adapters"});
  ZT_REQUIRE(adapters != nullptr && adapters->is_array() && adapters->as_array().size() == 1u);
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[0], {"name"}), name);
  ZT_CHECK_EQ(zt::rig::string_at(adapters->as_array()[0], {"path"}), path);
}

ZT_TEST(ipc_engine, a_job_without_adapters_says_so_and_adds_no_note) {
  Fixture f(zt::rig::engine_config());
  (void)run_to_release(f, "job-no-ad", zt::rig::generate_spec("mock", 1, 7));
  const json::Value done = outcome_of(f.sink, "job_completed", "job-no-ad");
  const json::Value* adapters = zt::rig::at_path(done, {"result", "adapters"});
  ZT_REQUIRE(adapters != nullptr && adapters->is_array());  // present, so a reader takes result.adapters unconditionally
  ZT_CHECK(adapters->as_array().empty());
  const json::Value* applied = zt::rig::at_path(done, {"result", "features", "loras_applied"});
  ZT_REQUIRE(applied != nullptr && applied->is_array());
  ZT_CHECK(applied->as_array().empty());
  const json::Value* notes = zt::rig::at_path(done, {"result", "features", "notes"});
  ZT_REQUIRE(notes != nullptr && notes->is_array());
  for (const json::Value& note : notes->as_array()) ZT_CHECK(!contains(note.as_string(), "adapter"));
}

ZT_TEST(ipc_engine, adapters_the_declaration_does_not_allow_are_refused_at_the_door_naming_the_first_fault) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  const auto reason = [&](std::vector<LoraSpec> adapters) {
    return adapter_refusal(f, "job-ad-bad" + std::to_string(++case_no), std::move(adapters));
  };

  // the gateway's own limits: three adapters at most, strength from -1 to 2
  const std::string deep = reason({adapter_of("a", 1.0), adapter_of("b", 1.0), adapter_of("c", 1.0), adapter_of("d", 1.0)});
  ZT_CHECK(contains(deep, "4 adapters are stacked") && contains(deep, "at most 3"));
  const std::string loud = reason({adapter_of("a", 1.0), adapter_of("b.safetensors", 2.5)});
  ZT_CHECK(contains(loud, "adapter 2 (b.safetensors)") && contains(loud, "strength 2.5 is outside -1 to 2"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", -1.5)}), "strength -1.5 is outside"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", std::nan(""))}), "not a finite number"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", HUGE_VAL)}), "not a finite number"));

  // a rank that is declared must be one of the family's; alpha is a finite number from 0 up
  const std::string odd = reason({adapter_of("a.safetensors", 1.0, {}, 7, 0.0)});
  ZT_CHECK(contains(odd, "adapter 1 (a.safetensors)") && contains(odd, "rank 7 is not one that") && contains(odd, "8, 16, 32, 64"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", 1.0, {}, 16, -1.0)}), "alpha must be a finite number"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", 1.0, {}, 16, std::nan(""))}), "alpha must be a finite number"));

  // the limits a descriptor carries whatever the family says: rank to 512, alpha to 1024 (the adapter fixture's schema block)
  const std::string huge_alpha = reason({adapter_of("a.safetensors", 1.0, {}, 16, 1100.0)});
  ZT_CHECK(contains(huge_alpha, "adapter 1 (a.safetensors)") && contains(huge_alpha, "alpha must be a finite number from 0 (not declared) to 1024"));
  ZT_CHECK(contains(reason({adapter_of("a.safetensors", 1.0, {}, 1024, 0.0)}), "rank 1024 is above the 512 an adapter descriptor may carry"));

  // an adapter has to name a file: by its name in the store, or by the path the gateway resolved
  const std::string anonymous = reason({adapter_of("a.safetensors", 1.0), adapter_of("", 1.0)});
  ZT_CHECK(contains(anonymous, "adapter 2 names no file"));

  // the bounds themselves are inside: -1 and 2, every declared rank and an alpha of 1024, three of them stacked
  Fixture g(zt::rig::engine_config());
  GenerateSpec edge = zt::rig::generate_spec("mock", 1, 7);
  edge.loras = {adapter_of("lo", -1.0, {}, 8, 8.0), adapter_of("hi", 2.0, {}, 64, 1024.0), adapter_of("mid", 0.0, {}, 32, 0.0)};
  const std::vector<std::string> names = run_to_release(g, "job-ad-edge", std::move(edge));
  ZT_CHECK(std::find(names.begin(), names.end(), "job_completed") != names.end());
}

ZT_TEST(ipc_engine, a_long_adapter_name_is_cut_at_a_character_boundary_in_the_refusal) {
  Fixture f(zt::rig::engine_config());
  // 63 ASCII bytes and then a two-byte character straddling the 64-byte cut, followed by more text
  const std::string name = std::string(63, 'a') + "\xC3\xA9" + std::string(40, 'b');
  const std::string reason = adapter_refusal(f, "job-ad-long", {adapter_of(name, 9.0)});
  ZT_CHECK(contains(reason, std::string(63, 'a') + "..."));  // the character was dropped whole, not split
  ZT_CHECK(!contains(reason, "bbbb"));
  ZT_CHECK(reason.size() < 200);
}

namespace {

// An engine whose LTX route can judge adapters: the family's declaration (any rank, strength -1 to 2, three at most, as native/manifests/adapters
// states it) and a checkpoint root that holds the miniature transformer the adapter fixture writes where the manifest says the real one is.
EngineConfig adapter_config() {
  EngineConfig config = zt::rig::engine_config();
  models::AdapterDeclaration declared;
  declared.family = "ltx25_distilled";
  declared.lora_compatible = true;
  config.adapters.push_back(declared);
  config.checkpoint_root = zt::adapter_fixture::family_root();
  return config;
}

GenerateSpec family_job_with(std::vector<LoraSpec> adapters) {
  GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
  spec.text_hidden_states = PayloadRef{};
  spec.text_hidden_states->path = "nowhere/text.safetensors";
  spec.loras = std::move(adapters);
  return spec;
}

// The job_rejected reason of a family job that names these adapters; the job must be refused, whole, at the door.
std::string family_adapter_refusal(Fixture& f, const std::string& id, std::vector<LoraSpec> adapters) {
  const std::vector<std::string> names = run_to_release(f, id, family_job_with(std::move(adapters)));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", id);
  ZT_REQUIRE(rejected.has_value());
  return rejected->reason;
}

std::string text_of(const std::filesystem::path& path) { return path_to_utf8(path); }

// A file made for another model: its one module is block 7, which the transformer (and the miniature) does not have.
std::filesystem::path stranger_adapter() {
  using namespace zt::adapter_fixture;
  return write_safetensors(zt::scratch_dir() / "engine_adapters" / "stranger.safetensors",
                           {f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_A.weight", {2, 4}, 1),
                            f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_B.weight", {8, 2}, 2)});
}

}  // namespace

ZT_TEST(ipc_engine, a_family_that_declares_no_adapter_support_refuses_a_job_that_names_adapters) {
  Fixture f(zt::rig::engine_config());  // this config carries no declaration for any family
  const std::string reason =
      family_adapter_refusal(f, "job-fa-none", {adapter_of("style.safetensors", 0.8, text_of(zt::adapter_fixture::adapter_one()), 3, 0.0)});
  ZT_CHECK(contains(reason, "ltx25_distilled") && contains(reason, "declares no adapter support"));
}

ZT_TEST(ipc_engine, a_family_jobs_adapters_are_judged_and_bound_to_the_transformer_at_the_door) {
  Fixture f(adapter_config());
  int case_no = 0;
  const auto reason = [&](std::vector<LoraSpec> adapters) {
    return family_adapter_refusal(f, "job-fa" + std::to_string(++case_no), std::move(adapters));
  };
  const std::string one = text_of(zt::adapter_fixture::adapter_one());
  const std::string two = text_of(zt::adapter_fixture::adapter_two());

  // the declaration's limits, judged as they are for the conformance workload
  const std::string deep = reason({adapter_of("a", 1.0, one), adapter_of("b", 1.0, one), adapter_of("c", 1.0, one), adapter_of("d", 1.0, one)});
  ZT_CHECK(contains(deep, "4 adapters are stacked") && contains(deep, "at most 3"));
  const std::string loud = reason({adapter_of("one.safetensors", 2.5, one)});
  ZT_CHECK(contains(loud, "adapter 1 (one.safetensors)") && contains(loud, "strength 2.5 is outside -1 to 2"));

  // the rank a descriptor declares is the file's: this file's largest is 3
  const std::string wrong_rank = reason({adapter_of("one.safetensors", 1.0, one, 8)});
  ZT_CHECK(contains(wrong_rank, "adapter 1 (one.safetensors)") && contains(wrong_rank, "the descriptor says rank 8") &&
           contains(wrong_rank, "largest rank is 3"));

  // the core applies an adapter from the file the gateway resolved it to: a name alone is not a file
  const std::string named = reason({adapter_of("style.safetensors", 0.8)});
  ZT_CHECK(contains(named, "adapter 1 (style.safetensors)") && contains(named, "only a name arrived"));

  // a file that is not there: the second of two, named as the second
  const std::string gone =
      reason({adapter_of("one.safetensors", 1.0, one), adapter_of("gone.safetensors", 1.0, text_of(zt::scratch_dir() / "engine_adapters" / "gone.safetensors"))});
  ZT_CHECK(contains(gone, "adapter 2 (gone.safetensors)"));

  // a file made for another model: a module the transformer does not have
  const std::string stranger = reason({adapter_of("stranger.safetensors", 1.0, text_of(stranger_adapter()))});
  ZT_CHECK(contains(stranger, "adapter 1 (stranger.safetensors)") && contains(stranger, "is not one of the model's modules") &&
           contains(stranger, "another model"));

  // a layer the checkpoint has and the model does not apply adapters to: it binds, and is refused for the model
  const std::string beyond = reason({adapter_of("block_48.safetensors", 1.0, text_of(zt::adapter_fixture::adapter_block_48()))});
  ZT_CHECK(contains(beyond, "adapter 1 (block_48.safetensors)") && contains(beyond, "transformer_blocks.48.attn1.to_q") &&
           contains(beyond, "does not apply adapters to"));

  // the conditioning the route still does not define (a mask) is refused by its own words, which no longer name LoRAs
  GenerateSpec conditioned = family_job_with({adapter_of("one.safetensors", 1.0, one)});
  conditioned.mask = PayloadRef{};
  const std::vector<std::string> names = run_to_release(f, "job-fa-cond", std::move(conditioned));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> refused = f.sink.find("job_rejected", "job-fa-cond");
  ZT_REQUIRE(refused.has_value());
  ZT_CHECK(contains(refused->reason, "conditioning inputs (images, guides, mask) are not defined by this route") && !contains(refused->reason, "LoRAs"));
}

ZT_TEST(ipc_engine, a_family_jobs_adapters_that_fit_pass_the_door_and_the_job_runs) {
  Fixture f(adapter_config());
  // two adapters in the two spellings of the factors, one declared at its rank: judged, bound and let through. The test manifest carries no
  // family fields, so the run stops at the first thing it lacks, which is not the adapters'
  const std::vector<std::string> names =
      run_to_release(f, "job-fa-ok",
                     family_job_with({adapter_of("one.safetensors", 0.5, text_of(zt::adapter_fixture::adapter_one()), 3),
                                      adapter_of("two.safetensors", -1.0, text_of(zt::adapter_fixture::adapter_two()))}));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  const json::Value failed = outcome_of(f.sink, "job_failed", "job-fa-ok");
  ZT_CHECK(contains(zt::rig::string_at(failed, {"error"}), "declares no family fields"));
}

ZT_TEST(ipc_engine, a_named_component_resolves_to_its_family_and_is_refused_as_a_family_job) {
  Fixture f(zt::rig::engine_config());
  // The id names one component of the family: the job is the family's, so it takes the family route
  // (and is refused there for want of staged text), never the conformance workload.
  const std::vector<std::string> names =
      run_to_release(f, "job-n", zt::rig::generate_spec("ltx-2.5-22b-distilled_diffusion_model_int8_convrot", 1, 5));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-n");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "ltx25_distilled"));
  ZT_CHECK(contains(rejected->reason, "staged text"));
}

ZT_TEST(ipc_engine, a_family_job_is_refused_for_what_the_route_does_not_define) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  const auto refused = [&](GenerateSpec spec, const char* reason_part) {
    const std::string id = "job-f" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, reason_part));
  };
  const auto family_spec = [] {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    return spec;
  };
  // Without staged text the family job cannot start at all.
  refused(zt::rig::generate_spec("ltx25_distilled", 0, 5), "staged text");
  GenerateSpec bad_size = family_spec();
  bad_size.width = 100;
  refused(bad_size, "multiples of 64");
  GenerateSpec bad_frames = family_spec();
  bad_frames.frames = 18;
  refused(bad_frames, "frame count");
  GenerateSpec bad_cfg = family_spec();
  bad_cfg.cfg = 4.0;
  refused(bad_cfg, "cfg must be 1.0");
  GenerateSpec bad_strength = family_spec();
  bad_strength.denoising_strength = 0.5;
  refused(bad_strength, "denoising_strength");
  GenerateSpec conditioned = family_spec();
  conditioned.mask = PayloadRef{};
  refused(conditioned, "not defined by this route");
  // a last frame is conditioned through its staged latent, like a first frame: the picture alone is refused by what it lacks, not as undefined
  GenerateSpec last_alone = family_spec();
  last_alone.image_end = PayloadRef{};
  refused(last_alone, "image_end is conditioned through its staged latent (end_frame_latent)");
  GenerateSpec bad_format = family_spec();
  bad_format.format = "webm";
  refused(bad_format, "mp4 (h264) only");
}

// The first frame of a clip is held at a picture the gateway's video encoder staged. The picture alone (the core encodes no pictures) is refused by name,
// so is a staged latent of no picture, the last frame alone (without its latent) is refused by name too, and a first frame passes the door at any strength
// from 0 to 1 (the strength it is held at; 0 is unset, which holds it through the whole denoise), where a job with no picture takes 1 or 0 only.
ZT_TEST(ipc_engine, a_first_frame_is_conditioned_through_its_staged_latent_and_judged_at_the_door) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  const auto family_spec = [] {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    return spec;
  };
  const auto with_picture = [&] {
    GenerateSpec spec = family_spec();
    spec.image_start = PayloadRef{};
    spec.first_frame_latent = PayloadRef{};
    spec.first_frame_latent->path = "nowhere/first_frame.safetensors";
    return spec;
  };
  const auto refusal = [&](GenerateSpec spec) {
    const std::string id = "job-ff" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    return rejected->reason;
  };
  // passes the door: the job starts, and stops at the first thing this rig's manifest lacks (its family fields), which is not the picture's
  const auto passes = [&](GenerateSpec spec) {
    const std::string id = "job-ff" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
    ZT_CHECK(contains(zt::rig::string_at(outcome_of(f.sink, "job_failed", id), {"error"}), "declares no family fields"));
  };

  // the picture alone, and a latent of no picture
  GenerateSpec alone = family_spec();
  alone.image_start = PayloadRef{};
  ZT_CHECK(contains(refusal(alone), "image_start is conditioned through its staged latent (first_frame_latent), which this job does not carry"));
  GenerateSpec inline_only = family_spec();
  inline_only.image_start = PayloadRef{};
  inline_only.first_frame_latent = PayloadRef{};  // neither a path nor bytes the core could read as a file
  ZT_CHECK(contains(refusal(inline_only), "image_start is conditioned through its staged latent"));
  GenerateSpec latent_only = family_spec();
  latent_only.first_frame_latent = PayloadRef{};
  latent_only.first_frame_latent->path = "nowhere/first_frame.safetensors";
  ZT_CHECK(contains(refusal(latent_only), "first_frame_latent is the staged latent of image_start, which this job does not carry"));

  // a first frame passes the door, at the strengths it may be held at
  passes(with_picture());
  for (const double strength : {0.0, 1.0, 0.8, 0.25, 1e-3}) {
    GenerateSpec spec = with_picture();
    spec.denoising_strength = strength;
    passes(spec);
  }
  // and not outside 0 to 1, or with the last frame's picture but not its latent, or with a mask, a guide or a base image (still not defined), or with no
  // picture at a partial strength
  GenerateSpec loud = with_picture();
  loud.denoising_strength = 1.5;
  ZT_CHECK(contains(refusal(loud), "denoising_strength must be a number from 0 to 1"));
  GenerateSpec last = with_picture();
  last.image_end = PayloadRef{};
  ZT_CHECK(contains(refusal(last), "image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry"));
  GenerateSpec masked = with_picture();
  masked.mask = PayloadRef{};
  ZT_CHECK(contains(refusal(masked), "conditioning inputs (images, guides, mask) are not defined by this route"));
  GenerateSpec plain_partial = family_spec();
  plain_partial.denoising_strength = 0.5;
  ZT_CHECK(contains(refusal(plain_partial), "denoising_strength is not defined by the text-to-video route"));
}

ZT_TEST(ipc_engine, the_first_frame_stage_is_advertised_at_the_state_its_own_claim_names_on_the_backend_the_claim_names) {
  // The capability ltx.first_frame is claimed under that name the way the text stage is: build_verified without a claim (a gateway uses the stage only
  // when asked to), the claim's state with one for this backend, and a claim earned on another backend does not hold here. The text stage's claim and the family's
  // are not it.
  EngineConfig config = zt::rig::engine_config();
  {
    Fixture f(config);
    ZT_CHECK_EQ(f.engine.qualification_for("ltx.first_frame"), std::string("build_verified"));
  }
  models::Qualification claim;
  claim.family = "ltx.first_frame";
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "ltx.first_frame").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.first_frame")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "text.gemma4")), std::string("build_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("build_verified"));
  }
  config.qualifications[0].backend = "hip";
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "ltx.first_frame")), std::string("build_verified"));
  }
  // the families that have it: the LTX ones under either spelling, not the H3 families (their keyframes are the staged latents of their own route)
  ZT_CHECK(has_core_first_frame_stage("ltx25_distilled"));
  ZT_CHECK(has_core_first_frame_stage("ltx2_5_distilled"));
  ZT_CHECK(has_core_first_frame_stage("ltx25_uncensored"));
  ZT_CHECK(!has_core_first_frame_stage("h3_fasth3_omni"));
  ZT_CHECK(!has_core_first_frame_stage("h3_fl2va"));
  ZT_CHECK(!has_core_first_frame_stage("conformance"));
}

// The last frame of a clip is guided by a picture the gateway's video encoder staged, by the same rules as the first frame's: the picture alone is refused by
// name, so is a staged latent of no picture, it passes the door at any strength from 0 to 1 (a partial strength is the strength the pictures are held at),
// alone or beside the first frame, and what the route does not define (a mask, a guide, a base image) is refused beside it.
ZT_TEST(ipc_engine, a_last_frame_is_conditioned_through_its_staged_latent_and_judged_at_the_door) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  const auto family_spec = [] {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    return spec;
  };
  const auto with_last = [&] {
    GenerateSpec spec = family_spec();
    spec.image_end = PayloadRef{};
    spec.end_frame_latent = PayloadRef{};
    spec.end_frame_latent->path = "nowhere/last_frame.safetensors";
    return spec;
  };
  const auto refusal = [&](GenerateSpec spec) {
    const std::string id = "job-lf" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    return rejected->reason;
  };
  // passes the door: the job starts, and stops at the first thing this rig's manifest lacks (its family fields), which is not the picture's
  const auto passes = [&](GenerateSpec spec) {
    const std::string id = "job-lf" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
    ZT_CHECK(contains(zt::rig::string_at(outcome_of(f.sink, "job_failed", id), {"error"}), "declares no family fields"));
  };

  // the picture alone, and a latent of no picture
  GenerateSpec alone = family_spec();
  alone.image_end = PayloadRef{};
  ZT_CHECK(contains(refusal(alone), "image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry"));
  GenerateSpec inline_only = family_spec();
  inline_only.image_end = PayloadRef{};
  inline_only.end_frame_latent = PayloadRef{};  // neither a path nor bytes the core could read as a file
  ZT_CHECK(contains(refusal(inline_only), "image_end is conditioned through its staged latent"));
  GenerateSpec latent_only = family_spec();
  latent_only.end_frame_latent = PayloadRef{};
  latent_only.end_frame_latent->path = "nowhere/last_frame.safetensors";
  ZT_CHECK(contains(refusal(latent_only), "end_frame_latent is the staged latent of image_end, which this job does not carry"));
  // the first frame's latent is not the last frame's, and neither stands for the other
  GenerateSpec first_latent_for_last = family_spec();
  first_latent_for_last.image_end = PayloadRef{};
  first_latent_for_last.first_frame_latent = PayloadRef{};
  first_latent_for_last.first_frame_latent->path = "nowhere/first_frame.safetensors";
  ZT_CHECK(contains(refusal(first_latent_for_last), "first_frame_latent is the staged latent of image_start, which this job does not carry"));

  // a last frame passes the door, alone and with the first frame, at the strengths it may be held at
  passes(with_last());
  for (const double strength : {0.0, 1.0, 0.8, 0.25, 1e-3}) {
    GenerateSpec spec = with_last();
    spec.denoising_strength = strength;
    passes(spec);
  }
  GenerateSpec both = with_last();
  both.image_start = PayloadRef{};
  both.first_frame_latent = PayloadRef{};
  both.first_frame_latent->path = "nowhere/first_frame.safetensors";
  passes(both);
  both.denoising_strength = 0.6;
  passes(both);
  // and not outside 0 to 1, or with a mask, a guide or a base image (still not defined), or with no picture at a partial strength
  GenerateSpec loud = with_last();
  loud.denoising_strength = 1.5;
  ZT_CHECK(contains(refusal(loud), "denoising_strength must be a number from 0 to 1"));
  GenerateSpec masked = with_last();
  masked.mask = PayloadRef{};
  ZT_CHECK(contains(refusal(masked), "conditioning inputs (images, guides, mask) are not defined by this route"));
  GenerateSpec based = with_last();
  based.base_image = PayloadRef{};
  ZT_CHECK(contains(refusal(based), "conditioning inputs (images, guides, mask) are not defined by this route"));
  GenerateSpec plain_partial = family_spec();
  plain_partial.denoising_strength = 0.5;
  ZT_CHECK(contains(refusal(plain_partial), "denoising_strength is not defined by the text-to-video route"));
}

ZT_TEST(ipc_engine, the_last_frame_stage_is_advertised_at_the_state_its_own_claim_names_and_no_other_claim_lifts_it) {
  // The capability ltx.last_frame is claimed under that name the way the first frame's is: build_verified without a claim, the claim's state with one for this
  // backend, and a claim earned on another backend does not hold here. The first frame's claim, the text stage's and the family's are not it, and it is none of
  // theirs.
  EngineConfig config = zt::rig::engine_config();
  {
    Fixture f(config);
    ZT_CHECK_EQ(f.engine.qualification_for("ltx.last_frame"), std::string("build_verified"));
  }
  models::Qualification first_claim;
  first_claim.family = "ltx.first_frame";
  first_claim.state = "e2e_verified";
  first_claim.backend = "mock";
  first_claim.cell = "test+cell";
  first_claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(first_claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.first_frame")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.last_frame")), std::string("build_verified"));  // the first frame's claim does not lift the last frame's
  }
  models::Qualification claim = first_claim;
  claim.family = "ltx.last_frame";
  claim.state = "operator_verified";
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "ltx.last_frame").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.last_frame")), std::string("operator_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.first_frame")), std::string("e2e_verified"));  // and the last frame's does not lift the first's
    ZT_CHECK_EQ(std::string(*find_capability(caps, "text.gemma4")), std::string("build_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("build_verified"));
  }
  config.qualifications[1].backend = "hip";
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "ltx.last_frame")), std::string("build_verified"));
  }
  // the families that have it: the LTX ones under either spelling, not the H3 families (their keyframes are the staged latents of their own route)
  ZT_CHECK(has_core_last_frame_stage("ltx25_distilled"));
  ZT_CHECK(has_core_last_frame_stage("ltx2_5_distilled"));
  ZT_CHECK(has_core_last_frame_stage("ltx25_uncensored"));
  ZT_CHECK(!has_core_last_frame_stage("h3_fasth3_omni"));
  ZT_CHECK(!has_core_last_frame_stage("h3_fl2va"));
  ZT_CHECK(!has_core_last_frame_stage("conformance"));
}

// IPC 1.7: a picture may come as prepared pixels (first_frame_pixels, end_frame_pixels), which the core encodes itself, in place of the latents the gateway's
// encoder staged. The door judges them as it judges the staged latents: the picture's own ref must be there, the pixels must be a file named by a path, a picture
// is pixels or a staged latent and never both, and the core encodes every picture of a job or none (one picture by pixels beside another's latent is two routes).
ZT_TEST(ipc_engine, prepared_pixels_in_place_of_a_staged_latent_are_judged_at_the_door) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  const auto family_spec = [] {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    return spec;
  };
  const auto pixels_file = [](const char* name) {
    PayloadRef ref;
    ref.path = std::string("nowhere/") + name + ".safetensors";
    return ref;
  };
  const auto with_start = [&] {
    GenerateSpec spec = family_spec();
    spec.image_start = PayloadRef{};
    spec.first_frame_pixels = pixels_file("first_frame_pixels");
    return spec;
  };
  const auto with_end = [&] {
    GenerateSpec spec = family_spec();
    spec.image_end = PayloadRef{};
    spec.end_frame_pixels = pixels_file("end_frame_pixels");
    return spec;
  };
  const auto with_both = [&] {
    GenerateSpec spec = with_start();
    spec.image_end = PayloadRef{};
    spec.end_frame_pixels = pixels_file("end_frame_pixels");
    return spec;
  };
  const auto refusal = [&](GenerateSpec spec) {
    const std::string id = "job-px" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    return rejected->reason;
  };
  // passes the door: the job starts, and stops at the first thing this rig's manifest lacks (its family fields), which is not the picture's
  const auto passes = [&](GenerateSpec spec) {
    const std::string id = "job-px" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
    ZT_CHECK(contains(zt::rig::string_at(outcome_of(f.sink, "job_failed", id), {"error"}), "declares no family fields"));
  };

  // each picture passes the door by its pixels: the start alone, the end alone, both, at the strengths a picture may be held at
  passes(with_start());
  passes(with_end());
  passes(with_both());
  for (const double strength : {0.0, 1.0, 0.8, 0.25, 1e-3}) {
    GenerateSpec spec = with_both();
    spec.denoising_strength = strength;
    passes(spec);
  }

  // pixels of no picture: each says which picture is missing
  GenerateSpec start_pixels_alone = family_spec();
  start_pixels_alone.first_frame_pixels = pixels_file("first_frame_pixels");
  ZT_CHECK(contains(refusal(start_pixels_alone), "first_frame_pixels is the prepared pixels of image_start, which this job does not carry"));
  GenerateSpec end_pixels_alone = family_spec();
  end_pixels_alone.end_frame_pixels = pixels_file("end_frame_pixels");
  ZT_CHECK(contains(refusal(end_pixels_alone), "end_frame_pixels is the prepared pixels of image_end, which this job does not carry"));
  // the other picture's ref does not stand for it
  GenerateSpec end_image_for_start_pixels = family_spec();
  end_image_for_start_pixels.image_end = PayloadRef{};
  end_image_for_start_pixels.first_frame_pixels = pixels_file("first_frame_pixels");
  ZT_CHECK(contains(refusal(end_image_for_start_pixels), "first_frame_pixels is the prepared pixels of image_start, which this job does not carry"));

  // a picture is pixels or a staged latent: both for one picture is a job that says two things, whichever order the fields were set in
  GenerateSpec start_twice = with_start();
  start_twice.first_frame_latent = PayloadRef{};
  start_twice.first_frame_latent->path = "nowhere/first_frame.safetensors";
  ZT_CHECK(contains(refusal(start_twice), "a job conditions image_start once: first_frame_pixels (the core encodes it) and first_frame_latent (the gateway staged it) were both sent"));
  GenerateSpec end_twice = with_end();
  end_twice.end_frame_latent = PayloadRef{};
  end_twice.end_frame_latent->path = "nowhere/last_frame.safetensors";
  ZT_CHECK(contains(refusal(end_twice), "a job conditions image_end once: end_frame_pixels (the core encodes it) and end_frame_latent (the gateway staged it) were both sent"));
  GenerateSpec start_twice_empty_latent = with_start();
  start_twice_empty_latent.first_frame_latent = PayloadRef{};  // a latent ref that names nothing is still a second source
  ZT_CHECK(contains(refusal(start_twice_empty_latent), "were both sent"));

  // the pixels are a file named by a path, not bytes or a window
  GenerateSpec inline_pixels = with_start();
  inline_pixels.first_frame_pixels = PayloadRef{std::vector<std::uint8_t>{1, 2, 3, 4}, std::nullopt, {}};
  ZT_CHECK(contains(refusal(inline_pixels), "first_frame_pixels must name its pixel file (a path)"));
  GenerateSpec no_path = with_end();
  no_path.end_frame_pixels = PayloadRef{};
  ZT_CHECK(contains(refusal(no_path), "end_frame_pixels must name its pixel file (a path)"));
  GenerateSpec path_and_bytes = with_start();
  path_and_bytes.first_frame_pixels->inline_bytes = std::vector<std::uint8_t>{1};
  ZT_CHECK(contains(refusal(path_and_bytes), "first_frame_pixels must name its pixel file (a path)"));

  // the core encodes every picture of a job or none: one picture's pixels beside the other's staged latent is refused, naming the picture that lacks them
  GenerateSpec pixels_then_latent = with_start();
  pixels_then_latent.image_end = PayloadRef{};
  pixels_then_latent.end_frame_latent = PayloadRef{};
  pixels_then_latent.end_frame_latent->path = "nowhere/last_frame.safetensors";
  ZT_CHECK(contains(refusal(pixels_then_latent), "a job's pictures are encoded together by one route: image_start carries prepared pixels, so image_end must carry end_frame_pixels as well"));
  GenerateSpec latent_then_pixels = with_end();
  latent_then_pixels.image_start = PayloadRef{};
  latent_then_pixels.first_frame_latent = PayloadRef{};
  latent_then_pixels.first_frame_latent->path = "nowhere/first_frame.safetensors";
  ZT_CHECK(contains(refusal(latent_then_pixels), "a job's pictures are encoded together by one route: image_end carries prepared pixels, so image_start must carry first_frame_pixels as well"));
  GenerateSpec pixels_and_bare_end = with_start();
  pixels_and_bare_end.image_end = PayloadRef{};  // an end picture with neither pixels nor latent
  ZT_CHECK(contains(refusal(pixels_and_bare_end), "a job's pictures are encoded together by one route"));

  // the picture alone, with neither pixels nor latent, is refused by what it lacks, and the refusal says where the pixels would go
  GenerateSpec alone = family_spec();
  alone.image_start = PayloadRef{};
  const std::string alone_reason = refusal(alone);
  ZT_CHECK(contains(alone_reason, "image_start is conditioned through its staged latent (first_frame_latent), which this job does not carry"));
  ZT_CHECK(contains(alone_reason, "takes the prepared pixels instead (first_frame_pixels)"));
  GenerateSpec end_alone = family_spec();
  end_alone.image_end = PayloadRef{};
  const std::string end_alone_reason = refusal(end_alone);
  ZT_CHECK(contains(end_alone_reason, "image_end is conditioned through its staged latent (end_frame_latent), which this job does not carry"));
  ZT_CHECK(contains(end_alone_reason, "takes the prepared pixels instead (end_frame_pixels)"));

  // what the route does not define is refused beside pixels as beside latents, and a partial strength with no picture still is
  GenerateSpec masked = with_start();
  masked.mask = PayloadRef{};
  ZT_CHECK(contains(refusal(masked), "conditioning inputs (images, guides, mask) are not defined by this route"));
  GenerateSpec loud = with_start();
  loud.denoising_strength = 1.5;
  ZT_CHECK(contains(refusal(loud), "denoising_strength must be a number from 0 to 1"));
  GenerateSpec partial_without_picture = family_spec();
  partial_without_picture.denoising_strength = 0.5;
  ZT_CHECK(contains(refusal(partial_without_picture), "denoising_strength is not defined by the text-to-video route"));
}

ZT_TEST(ipc_engine, the_picture_stage_is_advertised_at_the_state_its_own_claim_names_and_no_other_claim_lifts_it) {
  // The capability ltx.picture_encode is claimed under that name the way the frame stages' are: build_verified without a claim (a gateway sends pixels only when
  // asked to), the claim's state with one for this backend, and a claim earned on another backend does not hold here. The first frame's, the last frame's and the
  // text stage's claims and the family's are not it, and it is none of theirs.
  EngineConfig config = zt::rig::engine_config();
  {
    Fixture f(config);
    ZT_CHECK_EQ(f.engine.qualification_for("ltx.picture_encode"), std::string("build_verified"));
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "ltx.picture_encode").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.picture_encode")), std::string("build_verified"));
  }
  models::Qualification frames_claim;
  frames_claim.family = "ltx.first_frame";
  frames_claim.state = "e2e_verified";
  frames_claim.backend = "mock";
  frames_claim.cell = "test+cell";
  frames_claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(frames_claim);
  frames_claim.family = "ltx.last_frame";
  config.qualifications.push_back(frames_claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.first_frame")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.last_frame")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.picture_encode")), std::string("build_verified"));  // the frame stages' claims do not lift the encoder's
  }
  models::Qualification claim = frames_claim;
  claim.family = "ltx.picture_encode";
  claim.state = "operator_verified";
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "ltx.picture_encode").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.picture_encode")), std::string("operator_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.first_frame")), std::string("e2e_verified"));  // and the encoder's does not lift theirs
    ZT_CHECK_EQ(std::string(*find_capability(caps, "ltx.last_frame")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "text.gemma4")), std::string("build_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.ltx25_distilled")), std::string("build_verified"));
  }
  config.qualifications[2].backend = "hip";
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "ltx.picture_encode")), std::string("build_verified"));
  }
  // the families that have it: the LTX ones under either spelling, not the H3 families (their keyframes are the staged latents of their own route)
  ZT_CHECK(has_core_picture_stage("ltx25_distilled"));
  ZT_CHECK(has_core_picture_stage("ltx2_5_distilled"));
  ZT_CHECK(has_core_picture_stage("ltx25_uncensored"));
  ZT_CHECK(!has_core_picture_stage("h3_fasth3_omni"));
  ZT_CHECK(!has_core_picture_stage("h3_fl2va"));
  ZT_CHECK(!has_core_picture_stage("conformance"));
  ZT_CHECK(!has_core_picture_stage(""));
}

// IPC 1.4: a job may send the prompt's token ids in place of the states the gateway's encoder staged; the core then runs the text encoder itself.
// The door judges the ids as it judges the staged file: they must be there, inline, whole int32 values, at most one window of them, none negative,
// and the only text the job names.
ZT_TEST(ipc_engine, token_ids_in_place_of_staged_text_are_judged_at_the_door) {
  // The rig's manifest has no text_encoder component; the same family's manifest with one is what a job with ids needs.
  EngineConfig config = zt::rig::engine_config();
  models::ManifestComponent encoder;
  encoder.id = "text_encoder";
  encoder.path = "encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors";
  encoder.rule = "test";
  encoder.tensor_table_sha256 = std::string(64, 'e');
  encoder.binding_table_sha256 = std::string(64, 'f');
  config.manifests.front().components.push_back(encoder);
  Fixture f(config);
  int case_no = 0;
  const auto ids_spec = [](const std::vector<std::int32_t>& ids) {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    PayloadRef ref;
    ref.inline_bytes = std::vector<std::uint8_t>(ids.size() * 4);
    if (!ids.empty()) std::memcpy(ref.inline_bytes->data(), ids.data(), ids.size() * 4);
    spec.text_token_ids = ref;
    return spec;
  };
  const auto refused = [&](GenerateSpec spec, const char* reason_part) {
    const std::string id = "job-ids" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    if (!contains(rejected->reason, reason_part)) {
      zt::record_failure(__FILE__, __LINE__, std::string("expected a refusal containing \"") + reason_part + "\"; got \"" + rejected->reason + "\"");
    }
  };
  refused(ids_spec({}), "a prompt has at least one");
  refused(ids_spec(std::vector<std::int32_t>(1025, 7)), "window is 1024");
  refused(ids_spec({2, -1}), "negative id (-1) at position 1");
  GenerateSpec odd = ids_spec({2, 5});
  odd.text_token_ids->inline_bytes->push_back(0);
  refused(odd, "whole int32 ids");
  GenerateSpec as_file = ids_spec({2, 5});
  as_file.text_token_ids->inline_bytes.reset();
  as_file.text_token_ids->path = "ids.bin";
  refused(as_file, "carry its ids inline");
  GenerateSpec both = ids_spec({2, 5});
  both.text_hidden_states = PayloadRef{};
  both.text_hidden_states->path = "nowhere/text.safetensors";
  refused(both, "names its text once");
  GenerateSpec bad_size = ids_spec({2, 5});
  bad_size.width = 100;
  refused(bad_size, "multiples of 64");  // the rest of the route's rules still apply

  // A manifest that names no text encoder has nothing for the core to run: refused by name, whatever the ids are.
  {
    Fixture bare(zt::rig::engine_config());
    const std::vector<std::string> bare_names = run_to_release(bare, "job-ids-bare", ids_spec({2, 5}));
    ZT_CHECK_EQ(bare_names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> bare_rejected = bare.sink.find("job_rejected", "job-ids-bare");
    ZT_REQUIRE(bare_rejected.has_value());
    ZT_CHECK(contains(bare_rejected->reason, "names no text_encoder component"));
  }

  // Ids that fit are let in: the rig's manifest carries no family fields, so the run stops at the first thing it lacks, which is not the ids'.
  const std::vector<std::string> names = run_to_release(f, "job-ids-ok", ids_spec({2, 1000, 258884}));
  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  const json::Value failed = outcome_of(f.sink, "job_failed", "job-ids-ok");
  ZT_CHECK(contains(zt::rig::string_at(failed, {"error"}), "declares no family fields"));
  // A whole window of ids is the most there is and is let in too.
  const std::vector<std::string> window = run_to_release(f, "job-ids-window", ids_spec(std::vector<std::int32_t>(1024, 7)));
  ZT_CHECK_EQ(window, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
}

ZT_TEST(ipc_engine, a_family_job_the_decoder_cannot_hold_is_refused_at_the_door_not_after_its_denoise) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  // A family job of this size and frame count, run to its release: the id it ran under and the names of its events. This rig carries no
  // checkpoints, so a job that passes the door fails later, reading what it needs: the outcome that proves the door let it in.
  const auto run = [&](std::uint32_t width, std::uint32_t height, std::uint32_t frames) {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    spec.width = width;
    spec.height = height;
    spec.frames = frames;
    const std::string id = "job-decode-" + std::to_string(++case_no);
    return std::make_pair(id, run_to_release(f, id, std::move(spec)));
  };
  const std::vector<std::string> refused{"job_rejected", "job_released"};
  const auto let_in = [](const std::vector<std::string>& names) {
    return std::find(names.begin(), names.end(), "job_rejected") == names.end() &&
           std::find(names.begin(), names.end(), "job_failed") != names.end();
  };

  // Z-454 (stale since Z-319, 8b8c7c72): the door admits a pair the whole decode cannot hold when a tiling of it can (check_decode_fits, the answer the decode call
  // acts on), so the pairs Z-318 refused here (1024x576 at 481 frames, 512x512 at 1025) now go through, and what this test keeps refusing is a pair no tiling holds.
  // ZETHUS_DECODE_TILED=0 turns the gate the other way, which is Z-318's refusal at those pairs again; the pipeline reads the gate once per process and so does this.
  const char* const gate = std::getenv("ZETHUS_DECODE_TILED");
  const bool tiled_on = gate == nullptr || *gate == '\0' || std::strcmp(gate, "0") != 0;

  // 1024x576 at 481 frames: a decoder tensor of 2,269,642,752 elements against the 2,147,483,647 the operations index. With the gate on, a tiling holds it and the
  // door lets it in. With the gate off it is Z-318's case: refused whole, at the door, with the figures that say why, and not after a denoise that would have taken
  // most of an hour.
  if (tiled_on) {
    ZT_CHECK(let_in(run(1024, 576, 481).second));
  } else {
    const auto [id, names] = run(1024, 576, 481);
    ZT_CHECK_EQ(names, refused);
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "a 1024x576 video of 481 frames does not fit one decode"));
    ZT_CHECK(contains(rejected->reason, "2269642752") && contains(rejected->reason, "2147483647"));
  }
  // 1024x1024 at 481 frames: 4,034,920,448 elements, and no tiling the chooser makes holds it either, so it is refused whole at the door with the gate on or off.
  {
    const auto [id, names] = run(1024, 1024, 481);
    ZT_CHECK_EQ(names, refused);
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "a 1024x1024 video of 481 frames does not fit one decode"));
    ZT_CHECK(contains(rejected->reason, "4034920448") && contains(rejected->reason, "2147483647"));
  }
  // A job that names no frame count runs with the family's minimum, 17; at the largest side a request may take, that is still too much.
  {
    const auto [id, names] = run(16384, 16384, 0);
    ZT_CHECK_EQ(names, refused);
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "a 16384x16384 video of 17 frames does not fit one decode"));
  }
  // What the decoder holds goes through: 832x512 at 481 frames (76.3% of the limit) and the longest 512x512 job (1017 frames); one length more (1025) is Z-318's
  // refusal with the gate off, and with it on a tiling holds it and the door lets it in.
  ZT_CHECK(let_in(run(832, 512, 481).second));
  ZT_CHECK(let_in(run(512, 512, 1017).second));
  if (tiled_on) {
    ZT_CHECK(let_in(run(512, 512, 1025).second));
  } else {
    ZT_CHECK_EQ(run(512, 512, 1025).second, refused);
  }
  // The size of every job the rig runs elsewhere (640x384 at 17 frames) is a small fraction of it.
  ZT_CHECK(let_in(run(640, 384, 17).second));
}

ZT_TEST(ipc_engine, what_the_gateway_puts_on_every_job_is_not_refused_at_the_door) {
  Fixture f(zt::rig::engine_config());
  int case_no = 0;
  // The gateway's request model fills denoising_strength 1.0 (a full denoise from noise: what this route does) and
  // camera_motion "static" (no move) on every job, and its spec builder forwards both. The first two gateway
  // rehearsals were refused here for them, one after the other. This rig carries no checkpoints, so a job that
  // passes the door fails later, reading what it needs: the outcome that proves the door let it in.
  const auto door = [&](double strength, const std::string& move) {
    GenerateSpec spec = zt::rig::generate_spec("ltx25_distilled", 0, 5);
    spec.text_hidden_states = PayloadRef{};
    spec.text_hidden_states->path = "nowhere/text.safetensors";
    spec.denoising_strength = strength;
    spec.camera_motion = move;
    return run_to_release(f, "job-door-" + std::to_string(++case_no), std::move(spec));
  };
  const auto let_in = [](const std::vector<std::string>& names) {
    return std::find(names.begin(), names.end(), "job_rejected") == names.end() &&
           std::find(names.begin(), names.end(), "job_failed") != names.end();
  };
  ZT_CHECK(let_in(door(1.0, "static")));   // the gateway's own defaults
  ZT_CHECK(let_in(door(0.0, "")));         // both fields unset
  ZT_CHECK(let_in(door(1.0, "  Static ")));  // the id is read trimmed and case-folded, as the gateway reads it
  // What the route does not define stays refused, with the reason named: a partial strength starts from an input
  // clip, and a real camera move would have to be in the staged text, which the core cannot see.
  ZT_CHECK_EQ(door(0.5, "static"), (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_CHECK_EQ(door(1.0, "zoom_in"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> move = f.sink.find("job_rejected", "job-door-5");
  ZT_REQUIRE(move.has_value());
  ZT_CHECK(contains(move->reason, "camera move 'zoom_in'"));
}

ZT_TEST(ipc_engine, the_seed_is_reported_and_a_negative_one_is_replaced_by_a_chosen_one) {
  Fixture f(zt::rig::engine_config());
  (void)run_to_release(f, "job-s1", zt::rig::generate_spec("mock", 1, 4242));
  (void)run_to_release(f, "job-s2", zt::rig::generate_spec("mock", 1, -1));
  const json::Value first = outcome_of(f.sink, "job_completed", "job-s1");
  const json::Value* a = zt::rig::at_path(first, {"result", "seed"});
  ZT_REQUIRE(a != nullptr && a->is_number());
  ZT_CHECK_EQ(a->as_number().u64, 4242u);
  const json::Value second = outcome_of(f.sink, "job_completed", "job-s2");
  const json::Value* b = zt::rig::at_path(second, {"result", "seed"});
  ZT_REQUIRE(b != nullptr && b->is_number());
  ZT_CHECK(!b->as_number().negative);
}

ZT_TEST(ipc_engine, the_same_seed_gives_the_same_verified_work) {
  Fixture f(zt::rig::engine_config());
  (void)run_to_release(f, "job-1", zt::rig::generate_spec("mock", 4, 99));
  (void)run_to_release(f, "job-2", zt::rig::generate_spec("mock", 4, 99));
  const json::Value a = outcome_of(f.sink, "job_completed", "job-1");
  const json::Value b = outcome_of(f.sink, "job_completed", "job-2");
  const json::Value* ea = zt::rig::at_path(a, {"result", "verification", "max_abs_error"});
  const json::Value* eb = zt::rig::at_path(b, {"result", "verification", "max_abs_error"});
  ZT_REQUIRE(ea != nullptr && eb != nullptr);
  ZT_CHECK_EQ(ea->as_number().text, eb->as_number().text);
}

ZT_TEST(ipc_engine, conditioning_inputs_are_noted_as_received_and_not_used) {
  Fixture f(zt::rig::engine_config());
  GenerateSpec spec = zt::rig::generate_spec("mock", 1, 3);
  PayloadRef still;
  still.path = "start.png";
  spec.image_start = still;
  (void)run_to_release(f, "job-i", std::move(spec));
  const json::Value done = outcome_of(f.sink, "job_completed", "job-i");
  const json::Value* notes = zt::rig::at_path(done, {"result", "features", "notes"});
  ZT_REQUIRE(notes != nullptr && notes->is_array());
  bool said_so = false;
  for (const json::Value& note : notes->as_array()) said_so = said_so || contains(note.as_string(), "not used");
  ZT_CHECK(said_so);
}

ZT_TEST(ipc_engine, a_job_without_an_id_is_given_one) {
  Fixture f(zt::rig::engine_config());
  f.engine.submit(1, "", zt::rig::generate_spec("mock", 1, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "", kLong));
  const std::vector<Collector::Item> items = f.sink.snapshot();
  ZT_REQUIRE(!items.empty());
  ZT_CHECK_EQ(items.front().event.job_id.size(), 32u);
  for (const Collector::Item& item : items) ZT_CHECK_EQ(item.event.job_id, items.front().event.job_id);
}

ZT_TEST(ipc_engine, a_step_delay_is_real_time_and_the_steps_wait_for_it) {
  Fixture f(zt::rig::engine_config(40ms));
  const auto begun = std::chrono::steady_clock::now();
  (void)run_to_release(f, "job-d", zt::rig::generate_spec("mock", 3, 1));
  const auto took = std::chrono::steady_clock::now() - begun;
  ZT_CHECK(took >= 100ms);  // three pauses of 40 ms, less scheduling slack
}

// --------------------------------------------------------------------------------------------- refusals

ZT_TEST(ipc_engine, an_unknown_model_is_refused_by_name_and_released) {
  Fixture f(zt::rig::engine_config());
  f.engine.submit(1, "job-x", zt::rig::generate_spec("wan-2.2", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-x", kLong));
  ZT_CHECK_EQ(f.sink.names("job-x"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-x");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "wan-2.2"));
  ZT_CHECK(contains(rejected->reason, "ltx25_distilled"));
  const JobOutcome* o = outcome_body(*rejected);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(contains(o->error, "unknown model"));

  const json::Value released = outcome_of(f.sink, "job_released", "job-x");
  const json::Value* rej = released.find("rejected");
  ZT_REQUIRE(rej != nullptr && rej->is_bool());
  ZT_CHECK(rej->as_bool());
  const json::Value* lock = released.find("lock_released");
  ZT_REQUIRE(lock != nullptr && lock->is_bool());
  ZT_CHECK(!lock->as_bool());  // no lock was taken for a job that never started
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, a_manifest_for_a_family_with_no_native_pipeline_is_catalogue_knowledge_not_a_capability) {
  // A family that a manifest describes and this core has no native pipeline for (a made-up one here) is catalogue knowledge: the core
  // loads the manifest, resolves the family's ids, and says so when asked to run it; it never advertises the family as a model (the
  // gateway routes on that key) and never runs it through another family's pipeline.
  EngineConfig config = zt::rig::engine_config();
  models::Manifest future;
  future.family = "wan2_2";
  models::ManifestComponent transformer;
  transformer.id = "transformer";
  transformer.path = "wan/wan22_t2v_14b_int8.safetensors";
  future.components.push_back(transformer);
  config.manifests.push_back(future);
  Fixture f(std::move(config));

  const Capabilities caps = f.engine.capabilities();
  ZT_CHECK(find_capability(caps, "model.ltx25_distilled").has_value());
  ZT_CHECK(!find_capability(caps, "model.wan2_2").has_value());

  // the family and its files still resolve, so a request for them is answered for what it is
  ZT_CHECK_EQ(f.engine.resolve_family("wan2_2"), std::string("wan2_2"));
  ZT_CHECK_EQ(f.engine.resolve_family("wan22_t2v_14b_int8"), std::string("wan2_2"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx25_distilled"), std::string("ltx25_distilled"));

  f.engine.submit(1, "job-future", zt::rig::generate_spec("wan2_2", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-future", kLong));
  ZT_CHECK_EQ(f.sink.names("job-future"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-future");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "wan2_2"));
  ZT_CHECK(contains(rejected->reason, "no native pipeline"));
  ZT_CHECK(!contains(rejected->reason, "unknown model"));

  // an unknown id lists only the families the core can run
  f.engine.submit(1, "job-unknown", zt::rig::generate_spec("wan-2.2", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-unknown", kLong));
  const std::optional<Event> unknown = f.sink.find("job_rejected", "job-unknown");
  ZT_REQUIRE(unknown.has_value());
  ZT_CHECK(contains(unknown->reason, "ltx25_distilled"));
  ZT_CHECK(!contains(unknown->reason, "wan2_2"));
  ZT_CHECK(!f.engine.busy());
}

namespace {

EngineConfig wan22_config() {
  EngineConfig config = zt::rig::engine_config();
  models::Manifest manifest;
  manifest.family = "wan22";
  manifest.family_fields = models::wan22_family_fields();
  config.manifests.push_back(std::move(manifest));
  return config;
}

GenerateSpec wan22_spec() {
  GenerateSpec spec = zt::rig::generate_spec("wan22", 16, 7);
  spec.width = 16;
  spec.height = 16;
  spec.frames = 5;
  spec.cfg = 3.5;
  spec.denoising_strength = 1.0;
  spec.camera_motion = "static";
  spec.format = "h264";
  spec.attention_mode = "sdpa";
  PayloadRef image;
  image.path = "staged-image.safetensors";
  spec.image_start = image;
  PayloadRef text;
  text.path = "staged-token-ids.safetensors";
  spec.text_hidden_states = text;
  text.path = "staged-negative-ids.safetensors";
  spec.negative_text_hidden_states = text;
  return spec;
}

}  // namespace

ZT_TEST(ipc_engine, a_wan22_i2v_job_reaches_the_native_route_and_verifies_checkpoints) {
  Fixture f(wan22_config());
  const auto names = run_to_release(f, "wan22-open", wan22_spec());

  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  const auto failed = f.sink.find("job_failed", "wan22-open");
  ZT_REQUIRE(failed.has_value());
  const JobOutcome* body = outcome_body(*failed);
  ZT_REQUIRE(body != nullptr);
  ZT_CHECK(contains(body->error, "checkpoint files (high, low, text_encoder) were not all found"));
  ZT_CHECK(!f.sink.find("job_completed", "wan22-open"));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_accepts_t2v_mode_when_image_start_is_omitted) {
  Fixture f(wan22_config());
  auto spec = wan22_spec();
  spec.image_start.reset();  // T2V mode
  const auto names = run_to_release(f, "wan22-t2v", spec);

  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  const auto failed = f.sink.find("job_failed", "wan22-t2v");
  ZT_REQUIRE(failed.has_value());
  const JobOutcome* body = outcome_body(*failed);
  ZT_REQUIRE(body != nullptr);
  ZT_CHECK(contains(body->error, "checkpoint files (high, low, text_encoder) were not all found"));
  ZT_CHECK(!f.sink.find("job_completed", "wan22-t2v"));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_accepts_image_end_conditioning) {
  Fixture f(wan22_config());
  auto spec = wan22_spec();
  PayloadRef end_img;
  end_img.path = "staged-image-end.safetensors";
  spec.image_end = end_img;
  const auto names = run_to_release(f, "wan22-with-end", spec);

  ZT_CHECK_EQ(names, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  const auto failed = f.sink.find("job_failed", "wan22-with-end");
  ZT_REQUIRE(failed.has_value());
  const JobOutcome* body = outcome_body(*failed);
  ZT_REQUIRE(body != nullptr);
  ZT_CHECK(contains(body->error, "checkpoint files (high, low, text_encoder) were not all found"));
  ZT_CHECK(!f.sink.find("job_completed", "wan22-with-end"));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_defaults_and_guidance_do_not_use_the_distilled_two_stage_rules) {
  Fixture f(wan22_config());
  auto spec = wan22_spec();
  spec.steps = 0;
  spec.frames = 0;
  spec.cfg = 0.0;
  spec.denoising_strength = 0.0;
  spec.attention_mode = "auto";
  spec.camera_motion.clear();
  spec.format.clear();
  const auto names = run_to_release(f, "wan22-defaults", spec);
  spec.width = 80;
  spec.height = 48;
  spec.cfg = 7.0;
  spec.frames = 9;
  spec.negative_prompt = "blur";
  spec.attention_mode.clear();
  const auto guided = run_to_release(f, "wan22-guided", spec);
  const std::vector<std::string> expected{"job_started", "job_failed", "job_released"};
  ZT_CHECK_EQ(names, expected);
  ZT_CHECK_EQ(guided, expected);
  for (const char* id : {"wan22-defaults", "wan22-guided"}) {
    const auto failed = f.sink.find("job_failed", id);
    ZT_REQUIRE(failed.has_value());
    const JobOutcome* body = outcome_body(*failed);
    ZT_REQUIRE(body != nullptr);
    ZT_CHECK(contains(body->error, "checkpoint files (high, low, text_encoder) were not all found"));
  }
}

// A profile this route does not run is refused, never ignored. A resident block-bank budget is not: the gateway sends one before
// every native job (its flat figure for a family with no demand curve), and refusing it failed every WAN job that came through the
// Studio (2026-12-02, live). The route has no bank - its transformer streams its blocks - so the budget is received and not applied,
// the receipt says so (features.resident_budget_mb, bank_kept false) and the job runs.
ZT_TEST(ipc_engine, wan22_refuses_a_profile_it_does_not_run_and_streams_under_a_bank_budget) {
  Fixture f(wan22_config());
  ZT_REQUIRE_OK(f.engine.queue_settings(SettingsRequest{1, {}, 0}));
  const auto wrong_profile = run_to_release(f, "wan22-profile", wan22_spec());
  ZT_REQUIRE_OK(f.engine.queue_settings(SettingsRequest{4, {}, 1024}));
  const auto with_budget = run_to_release(f, "wan22-bank", wan22_spec());

  const std::vector<std::string> expected{"job_started", "job_failed", "job_released"};
  ZT_CHECK_EQ(wrong_profile, expected);
  ZT_CHECK_EQ(with_budget, expected);
  const auto refused = f.sink.find("job_failed", "wan22-profile");
  ZT_REQUIRE(refused.has_value());
  const JobOutcome* body = outcome_body(*refused);
  ZT_REQUIRE(body != nullptr);
  ZT_CHECK(contains(body->error, "Profile 4"));

  // The budgeted job was not refused for its budget: it got as far as the checkpoint check, the same as a job with none, and the
  // budget it was sent rides in its job_started.
  const auto reached = f.sink.find("job_failed", "wan22-bank");
  ZT_REQUIRE(reached.has_value());
  const JobOutcome* budgeted = outcome_body(*reached);
  ZT_REQUIRE(budgeted != nullptr);
  ZT_CHECK(contains(budgeted->error, "checkpoint files (high, low, text_encoder) were not all found"));
  const json::Value started = outcome_of(f.sink, "job_started", "wan22-bank");
  const json::Value* budget = zt::rig::at_path(started, {"settings_applied", "resident_budget_mb"});
  ZT_REQUIRE(budget != nullptr && budget->is_number());
  ZT_CHECK_EQ(budget->as_number().u64, 1024u);
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_refuses_missing_inputs_invalid_geometry_and_unimplemented_controls_before_start) {
  Fixture f(wan22_config());
  using Change = std::function<void(GenerateSpec&)>;
  const std::vector<std::pair<Change, std::string>> cases{
      {[](GenerateSpec& s) { s.text_hidden_states.reset(); }, "text_hidden_states"},
      {[](GenerateSpec& s) { s.text_hidden_states->path.clear(); }, "text_hidden_states"},
      {[](GenerateSpec& s) { s.image_start = PayloadRef{}; }, "image_start"},
      {[](GenerateSpec& s) { s.image_start->path.clear(); }, "image_start"},
      {[](GenerateSpec& s) { s.width = 0; }, "multiples of 16"},
      {[](GenerateSpec& s) { s.height = 17; }, "multiples of 16"},
      {[](GenerateSpec& s) { s.frames = 1; }, "frame count"},
      {[](GenerateSpec& s) { s.frames = 6; }, "frame count"},
      {[](GenerateSpec& s) { s.steps = 8; }, "locked schedule"},
      {[](GenerateSpec& s) { s.cfg = std::nan(""); }, "cfg"},
      {[](GenerateSpec& s) { s.cfg = 101.0; }, "cfg"},
      {[](GenerateSpec& s) { s.denoising_strength = 0.5; }, "denoising_strength"},
      {[](GenerateSpec& s) { s.negative_text_hidden_states.reset(); }, "negative_text_hidden_states"},
      {[](GenerateSpec& s) { s.negative_text_hidden_states->path.clear(); }, "negative_text_hidden_states"},
      {[](GenerateSpec& s) { s.image_end = PayloadRef{}; }, "image_end"},
      {[](GenerateSpec& s) { s.mask = s.image_start; }, "conditioning inputs"},
      {[](GenerateSpec& s) { s.base_image = s.image_start; }, "conditioning inputs"},
      {[](GenerateSpec& s) { s.guide_frames.push_back(*s.image_start); }, "conditioning inputs"},
      {[](GenerateSpec& s) { s.loras.emplace_back(); }, "adapter"},
      {[](GenerateSpec& s) { s.initial_video_noise = s.image_start; }, "conditioning inputs"},
      {[](GenerateSpec& s) { s.camera_motion = "pan"; }, "camera move"},
      {[](GenerateSpec& s) { s.format = "gif"; }, "mp4"},
      {[](GenerateSpec& s) { s.attention_mode = "sage"; }, "attention"},
      {[](GenerateSpec& s) { s.attention_sparsity = 0.5F; }, "attention_sparsity"},
      {[](GenerateSpec& s) { s.attention_sparsity = std::nanf(""); }, "attention_sparsity"},
      {[](GenerateSpec& s) { s.teacache = true; }, "teacache"},
      {[](GenerateSpec& s) { s.rgba = true; }, "RGB"}};
  for (std::size_t i = 0; i < cases.size(); ++i) {
    auto spec = wan22_spec();
    cases[i].first(spec);
    const std::string id = "wan22-reject-" + std::to_string(i);
    ZT_CHECK_EQ(run_to_release(f, id, spec), (std::vector<std::string>{"job_rejected", "job_released"}));
    const auto rejected = f.sink.find("job_rejected", id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, cases[i].second));
  }
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_reads_both_staged_token_payloads_before_checkpoint_construction) {
  const auto root = zt::scratch_dir() / "wan22_ipc_inputs";
  auto config = wan22_config();
  config.checkpoint_root = root;
  auto& manifest = config.manifests.back();
  for (const char* id : {"high", "low", "text_encoder"}) {
    const auto name = std::string(id) + ".safetensors";
    zt::adapter_fixture::write_safetensors(root / name, {});
    manifest.components.push_back(models::ManifestComponent{id, name});
  }
  zt::adapter_fixture::write_safetensors(root / "Wan2.1_VAE.safetensors", {});
  const auto image = zt::adapter_fixture::write_safetensors(root / "image.safetensors",
      {{"pixel_values", "F32", {1, 3, 16, 16}, {}}});
  const auto tokens = [&](const std::string& name, const std::string& dtype, std::int64_t mask) {
    const std::uint64_t mask_bytes = dtype == "I64" ? 8 : 1;
    std::string header = "{\"input_ids\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[0,8]},"
        "\"attention_mask\":{\"dtype\":\"" + dtype + "\",\"shape\":[1],\"data_offsets\":[8," +
        std::to_string(8 + mask_bytes) + "]}}";
    const std::uint64_t length = header.size();
    std::vector<std::uint8_t> blob(8 + length + 8 + mask_bytes, 0);
    std::memcpy(blob.data(), &length, 8);
    std::memcpy(blob.data() + 8, header.data(), header.size());
    const std::int64_t id = 1;
    std::memcpy(blob.data() + 8 + length, &id, 8);
    std::memcpy(blob.data() + 16 + length, &mask, static_cast<std::size_t>(mask_bytes));
    zt::write_file(root / name, std::span<const std::uint8_t>(blob));
    return text_of(root / name);
  };
  const auto positive = tokens("positive.safetensors", "I64", 1);
  const std::vector<std::pair<std::string, std::string>> cases{
      {tokens("negative_u8.safetensors", "U8", 1), "native pipeline could not be built"},
      {tokens("negative_i64.safetensors", "I64", 1), "native pipeline could not be built"},
      {tokens("negative_bad_u8.safetensors", "U8", 2), "attention_mask must contain only 0 or 1"},
      {tokens("negative_bad_i64.safetensors", "I64", 2), "attention_mask must contain only 0 or 1"},
      {tokens("negative_bad_type.safetensors", "I8", 1), "attention_mask' U8 or I64"},
      {text_of(root / "missing.safetensors"), "staged token IDs could not be opened"}};
  Fixture f(std::move(config));
  std::vector<std::string> errors;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    auto spec = wan22_spec();
    spec.image_start->path = text_of(image);
    spec.text_hidden_states->path = positive;
    spec.negative_text_hidden_states->path = cases[i].first;
    const auto id = "wan22-input-file-" + std::to_string(i);
    run_to_release(f, id, spec);
    const auto failed = f.sink.find("job_failed", id);
    const JobOutcome* body = failed ? outcome_body(*failed) : nullptr;
    errors.push_back(body ? body->error : "no failure was published");
  }
  for (std::size_t i = 0; i < cases.size(); ++i) ZT_CHECK(contains(errors[i], cases[i].second));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_runs_raw_prompts_through_the_native_tokenizer_or_refuses_honestly) {
  // Z-842 increment 2a: with no staged token IDs the engine preprocesses both raw prompts itself (the
  // Wan staging preprocessing and the UMT5 encode) and refuses mojibake it would have to approximate.
  const auto root = zt::scratch_dir() / "wan22_ipc_raw_prompts";
  {
    // A rerun over a previous run's scratch would find the copied tokenizer and change what the
    // first block observes; the case owns a fresh root every time.
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root);
  }
  auto config = wan22_config();
  config.checkpoint_root = root;
  auto& manifest = config.manifests.back();
  for (const char* id : {"high", "low", "text_encoder"}) {
    const auto name = std::string(id) + ".safetensors";
    zt::adapter_fixture::write_safetensors(root / name, {});
    manifest.components.push_back(models::ManifestComponent{id, name});
  }
  zt::adapter_fixture::write_safetensors(root / "Wan2.1_VAE.safetensors", {});
  const auto image = zt::adapter_fixture::write_safetensors(root / "image.safetensors",
      {{"pixel_values", "F32", {1, 3, 16, 16}, {}}});

  Fixture f(std::move(config));

  // Raw prompts with no tokenizer on disk: the encode cannot run, and the engine says so before
  // building the pipeline.
  {
    auto spec = wan22_spec();
    spec.image_start->path = text_of(image);
    spec.text_hidden_states.reset();
    spec.negative_text_hidden_states.reset();
    run_to_release(f, "wan22-raw-no-tokenizer", spec);
    const auto failed = f.sink.find("job_failed", "wan22-raw-no-tokenizer");
    ZT_REQUIRE(failed.has_value());
    const JobOutcome* body = outcome_body(*failed);
    ZT_REQUIRE(body != nullptr);
    ZT_CHECK(contains(body->error, "umt5-xxl/tokenizer.json"));
  }

  // With the real UMT5 tokenizer under the checkpoint root: a clean raw prompt passes validation and
  // reaches the pipeline construction (which fails on the mock backend); mojibake refuses first.
  const std::filesystem::path repo_tokenizer =
      std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "umt5-xxl" / "tokenizer.json";
  if (!std::filesystem::is_regular_file(repo_tokenizer)) {
    ZT_SKIP("umt5-xxl/tokenizer.json absent under the repo's ckpts/");
  }
  std::filesystem::create_directories(root / "umt5-xxl");
  std::filesystem::copy_file(repo_tokenizer, root / "umt5-xxl" / "tokenizer.json",
                             std::filesystem::copy_options::overwrite_existing);
  const auto raw_run = [&](const char* id, const char* prompt, const char* negative) {
    auto spec = wan22_spec();
    spec.image_start->path = text_of(image);
    spec.text_hidden_states.reset();
    spec.negative_text_hidden_states.reset();
    spec.prompt = prompt;
    spec.negative_prompt = negative;
    run_to_release(f, id, spec);
    const auto failed = f.sink.find("job_failed", id);
    ZT_REQUIRE(failed.has_value());
    const JobOutcome* body = outcome_body(*failed);
    ZT_REQUIRE(body != nullptr);
    return body->error;
  };
  const std::string clean = raw_run("wan22-raw-clean", "a cinematic drone shot over a foggy pine forest", "");
  ZT_CHECK(contains(clean, "native pipeline could not be built"));
  const std::string moji = raw_run("wan22-raw-mojibake", "\u00c3\u00a9", "");
  ZT_CHECK(contains(moji, "the prompt could not be preprocessed"));
  const std::string neg_moji = raw_run("wan22-raw-mojibake-negative", "a cinematic shot", "\u00c3\u00b3");
  ZT_CHECK(contains(neg_moji, "the negative prompt could not be preprocessed"));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, wan22_runs_raw_images_through_native_media_or_refuses_honestly) {
  // Z-840 Step 2b: raw input pictures (PNG, JPEG, WebP) are decoded, resized and normalized via
  // native/media directly inside the engine, refusing unsupported modes (16-bit PNG, CMYK JPEG).
  const auto root = zt::scratch_dir() / "wan22_ipc_raw_images";
  {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root);
  }
  auto config = wan22_config();
  config.checkpoint_root = root;
  auto& manifest = config.manifests.back();
  for (const char* id : {"high", "low", "text_encoder"}) {
    const auto name = std::string(id) + ".safetensors";
    zt::adapter_fixture::write_safetensors(root / name, {});
    manifest.components.push_back(models::ManifestComponent{id, name});
  }
  zt::adapter_fixture::write_safetensors(root / "Wan2.1_VAE.safetensors", {});
  const auto tokens = [&](const std::string& name) {
    std::string header = "{\"input_ids\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[0,8]},"
        "\"attention_mask\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[8,16]}}";
    const std::uint64_t length = header.size();
    std::vector<std::uint8_t> blob(8 + length + 16, 0);
    std::memcpy(blob.data(), &length, 8);
    std::memcpy(blob.data() + 8, header.data(), header.size());
    const std::int64_t id = 1, mask = 1;
    std::memcpy(blob.data() + 8 + length, &id, 8);
    std::memcpy(blob.data() + 16 + length, &mask, 8);
    zt::write_file(root / name, std::span<const std::uint8_t>(blob));
    return text_of(root / name);
  };
  const auto positive = tokens("prompt_ids.safetensors");
  const auto negative = tokens("negative_ids.safetensors");

  // Valid 8-bit RGBA image encoded to PNG.
  media::RgbaImage sample_rgba;
  sample_rgba.width = 32;
  sample_rgba.height = 32;
  sample_rgba.pixels.assign(32 * 32 * 4, 128);
  auto valid_png = media::encode_png(sample_rgba, false);
  ZT_REQUIRE_OK(valid_png);
  const auto valid_png_path = root / "valid.png";
  {
    std::ofstream out(valid_png_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(valid_png->data()), static_cast<std::streamsize>(valid_png->size()));
  }

  // 16-bit PNG header fixture (PIL mode I;16 refusal).
  std::vector<std::uint8_t> png16 = {
      0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
      0, 0, 0, 13, 'I', 'H', 'D', 'R',
      0, 0, 0, 16, 0, 0, 0, 16, 16, 2, 0, 0, 0, 0, 0, 0, 0};

  // CMYK JPEG fixture (SOF0 with 4 components, segment length 20).
  std::vector<std::uint8_t> cmyk_jpeg = {
      0xFF, 0xD8,
      0xFF, 0xC0, 0, 20, 8, 0, 16, 0, 16, 4, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 4, 0x11, 0,
      0xFF, 0xD9};

  Fixture f(std::move(config));

  const auto run_with_image = [&](const char* id, PayloadRef img_ref) {
    auto spec = wan22_spec();
    spec.text_hidden_states->path = text_of(positive);
    spec.negative_text_hidden_states->path = text_of(negative);
    spec.image_start = std::move(img_ref);
    run_to_release(f, id, spec);
    const auto failed = f.sink.find("job_failed", id);
    ZT_REQUIRE(failed.has_value());
    const JobOutcome* body = outcome_body(*failed);
    ZT_REQUIRE(body != nullptr);
    return body->error;
  };

  // 1. Raw PNG by file path: decodes and reaches pipeline builder.
  const std::string valid_file_err = run_with_image("wan22-img-file-valid",
      PayloadRef{std::nullopt, std::nullopt, text_of(valid_png_path)});
  ZT_CHECK(contains(valid_file_err, "native pipeline could not be built"));

  // 2. Raw PNG by inline bytes: decodes and reaches pipeline builder.
  const std::string valid_inline_err = run_with_image("wan22-img-inline-valid",
      PayloadRef{*valid_png, std::nullopt, ""});
  ZT_CHECK(contains(valid_inline_err, "native pipeline could not be built"));

  // 3. 16-bit PNG: refused honestly.
  const std::string png16_err = run_with_image("wan22-img-16bit-png",
      PayloadRef{std::move(png16), std::nullopt, ""});
  ZT_CHECK(contains(png16_err, "could not be preprocessed"));
  ZT_CHECK(contains(png16_err, "16-bit PNG"));

  // 4. CMYK JPEG: refused honestly.
  const std::string cmyk_err = run_with_image("wan22-img-cmyk-jpeg",
      PayloadRef{std::move(cmyk_jpeg), std::nullopt, ""});
  ZT_CHECK(contains(cmyk_err, "could not be preprocessed"));
  ZT_CHECK(contains(cmyk_err, "CMYK JPEG"));

  // 5. Corrupt image bytes: decode failure reported.
  const std::string corrupt_err = run_with_image("wan22-img-corrupt",
      PayloadRef{std::vector<std::uint8_t>{0x89, 'P', 'N', 'G', 0, 1, 2, 3}, std::nullopt, ""});
  ZT_CHECK(contains(corrupt_err, "could not be decoded"));

  // 6. Missing file: cannot open reported.
  const std::string missing_err = run_with_image("wan22-img-missing",
      PayloadRef{std::nullopt, std::nullopt, text_of(root / "nonexistent.png")});
  ZT_CHECK(contains(missing_err, "could not be opened"));

  ZT_CHECK(!f.engine.busy());
}

// ------------------------------------------------------------------------------------------------------- the H3 route

namespace {

// The family as the engine carries it: the real manifest's family fields and file name, a transformer file that is only a placeholder (the
// runner seam below never opens it) under a scratch checkpoint root, and a runner built over the small synthetic model on the mock backend.
struct H3Rig {
  EngineConfig config;
  std::shared_ptr<h3::ref::SyntheticModel> model;
  std::filesystem::path root;  // the case's scratch directory: the checkpoint root and the staging directory sit under it
};

H3Rig h3_rig(const std::string& name) {
  H3Rig rig;
  rig.root = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(rig.root, ignored);
  std::filesystem::create_directories(rig.root / "checkpoints");

  rig.config = zt::rig::engine_config();
  models::Manifest manifest;
  manifest.family = "h3_fl2va";
  manifest.family_fields = models::h3_fl2va_family_fields();
  models::ManifestComponent transformer;
  transformer.id = "transformer";
  transformer.path = "MiniMax-H3-FL2VA_int8_convrot.safetensors";
  manifest.components.push_back(transformer);
  // the text encoder's checkpoint (a placeholder: EngineConfig::h3_text never opens it, and a job that sends token ids finds it where the manifest says)
  models::ManifestComponent encoder;
  encoder.id = "text_encoder";
  encoder.path = "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
  manifest.components.push_back(encoder);
  rig.config.manifests.push_back(manifest);
  zt::write_file(rig.root / "checkpoints" / transformer.path, std::vector<std::uint8_t>(16, 0));
  std::filesystem::create_directories((rig.root / "checkpoints" / encoder.path).parent_path());
  zt::write_file(rig.root / "checkpoints" / encoder.path, std::vector<std::uint8_t>(16, 0));
  // the clip's two decoders (placeholders: EngineConfig::h3_decode never opens them, and a job that asks for the decode finds them where the manifest says)
  for (const auto& [vae_id, vae_file] : {std::pair<const char*, const char*>{"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
                                         std::pair<const char*, const char*>{"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"}}) {
    models::ManifestComponent vae;
    vae.id = vae_id;
    vae.path = vae_file;
    rig.config.manifests.back().components.push_back(vae);
    std::filesystem::create_directories((rig.root / "checkpoints" / vae_file).parent_path());
    zt::write_file(rig.root / "checkpoints" / vae_file, std::vector<std::uint8_t>(16, 0));
  }
  rig.config.checkpoint_root = rig.root / "checkpoints";

  rig.model = std::make_shared<h3::ref::SyntheticModel>(h3::ref::small_model());
  rig.config.h3_runner = [model = rig.model](host::Context& context, const std::filesystem::path&) -> Result<h3::H3PipelineRunner> {
    return h3::H3PipelineRunner(context, model->dims, *model);
  };
  return rig;
}

// FastH3 Omni as the engine carries it: the family's own manifest fields (one stage on the 8 step PDD grid whose first sigma is its
// grid_max_t, 0.999; VSA the one attention mode), a placeholder transformer file, and a runner over a small gated synthetic model whose
// heads are 128 channels wide, behind the real VSA module on the mock backend. The seam stands in for the checkpoint and the model's
// dimensions, never for the attention. `with_vsa` false is a core built without the module.
h3::TransformerDims gated_small_model() {
  h3::TransformerDims t = h3::ref::small_model();
  t.block = h3::ref::flash_dims();
  t.blocks = 2;
  t.attention_gate = true;
  return t;
}

H3Rig fasth3_rig(const std::string& name, bool with_vsa = true) {
  H3Rig rig;
  rig.root = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(rig.root, ignored);
  std::filesystem::create_directories(rig.root / "checkpoints");

  rig.config = zt::rig::engine_config();
  models::Manifest manifest;
  manifest.family = "h3_fasth3_omni";
  manifest.family_fields = models::h3_fasth3_omni_family_fields();
  models::ManifestComponent transformer;
  transformer.id = "transformer";
  transformer.path = "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors";
  manifest.components.push_back(transformer);
  rig.config.manifests.push_back(manifest);
  zt::write_file(rig.root / "checkpoints" / transformer.path, std::vector<std::uint8_t>(16, 0));

  models::Manifest w4a8_manifest;
  w4a8_manifest.family = "h3_fasth3_omni_w4a8";
  w4a8_manifest.family_fields = models::h3_fasth3_omni_w4a8_family_fields();
  models::ManifestComponent w4a8_transformer;
  w4a8_transformer.id = "transformer";
  w4a8_transformer.path = "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors";
  w4a8_manifest.components.push_back(w4a8_transformer);
  rig.config.manifests.push_back(w4a8_manifest);
  zt::write_file(rig.root / "checkpoints" / w4a8_transformer.path, std::vector<std::uint8_t>(16, 0));

  rig.config.checkpoint_root = rig.root / "checkpoints";

  rig.model = std::make_shared<h3::ref::SyntheticModel>(gated_small_model());
  if (with_vsa) rig.config.h3_vsa_attention = h3::make_vsa_factory(h3::VsaOptions{});
  rig.config.h3_runner = [model = rig.model, with_vsa](host::Context& context, const std::filesystem::path&) -> Result<h3::H3PipelineRunner> {
    return h3::H3PipelineRunner(context, model->dims, *model, with_vsa ? h3::make_vsa_factory(h3::VsaOptions{}) : h3::SparseAttentionFactory{});
  };
  return rig;
}

// A scene on the 22 frame rung of a 32 x 32 job (7 latent frames, a 2 x 2 grid, 42 audio latents) staged under the case's directory.
h3::StagedFiles h3_stage(const H3Rig& rig, std::uint64_t seed, bool first = true, bool last = true) {
  const h3::ref::Scene scene = h3::ref::make_scene(h3::ref::small_model(), seed, first, last, 7, 2, 2, 42);
  return h3::ref::stage_scene(rig.root / "staging", scene);
}

// The GENERATE the gateway sends for them (protocol 1.2).
GenerateSpec h3_spec(const h3::StagedFiles& files, std::uint32_t steps, const std::string& attention = "sdpa",
                     const std::string& family = "h3_fl2va") {
  const auto named = [](const std::filesystem::path& path) {
    PayloadRef ref;
    ref.path = path.string();
    return std::optional<PayloadRef>(std::move(ref));
  };
  GenerateSpec spec = zt::rig::generate_spec(family, steps, 1234);
  spec.width = 32;
  spec.height = 32;
  spec.frames = 22;
  spec.text_hidden_states = named(files.text_hidden_states);
  spec.text_token_tags = named(files.text_token_tags);
  spec.initial_video_noise = named(files.video_noise);
  spec.initial_audio_noise = named(files.audio_noise);
  if (!files.first_frame_latent.empty()) spec.first_frame_latent = named(files.first_frame_latent);
  if (!files.end_frame_latent.empty()) spec.end_frame_latent = named(files.end_frame_latent);
  spec.attention_mode = attention;
  return spec;
}

std::uint64_t whole_number(const json::Value& root, std::initializer_list<std::string_view> keys) {
  const json::Value* v = zt::rig::at_path(root, keys);
  if (v == nullptr || !v->is_number() || !v->as_number().fits_u64) return ~std::uint64_t{0};
  return v->as_number().u64;
}

}  // namespace

ZT_TEST(ipc_engine, an_h3_family_is_advertised_with_the_attention_modes_this_core_runs) {
  {
    Fixture f(h3_rig("h3_caps_dense").config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "model.h3_fl2va").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.h3_fl2va")), std::string("build_verified"));
    ZT_REQUIRE(find_capability(caps, "attention.h3_fl2va").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "attention.h3_fl2va")), std::string("auto,flash,sdpa"));  // no sparse module in this build
    ZT_CHECK_EQ(f.engine.resolve_family("h3_fl2va"), std::string("h3_fl2va"));
    ZT_CHECK_EQ(f.engine.resolve_family("MiniMax-H3-FL2VA_int8_convrot"), std::string("h3_fl2va"));
    // the older family stays what it was, and an unknown id lists both families the core can run
    ZT_CHECK(find_capability(caps, "model.ltx25_distilled").has_value());
    f.engine.submit(1, "job-unknown", zt::rig::generate_spec("wan-2.2", 2, 1));
    ZT_REQUIRE(f.sink.wait_for("job_released", "job-unknown", kLong));
    const std::optional<Event> unknown = f.sink.find("job_rejected", "job-unknown");
    ZT_REQUIRE(unknown.has_value());
    ZT_CHECK(contains(unknown->reason, "ltx25_distilled"));
    ZT_CHECK(contains(unknown->reason, "h3_fl2va"));
  }
  {
    H3Rig rig = h3_rig("h3_caps_sparse");
    rig.config.h3_sparse_attention = [](host::Context&) -> Result<std::unique_ptr<h3::SparseAttention>> {
      return make_error(Errc::Unsupported, "not built in this test");
    };
    Fixture f(rig.config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "attention.h3_fl2va").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "attention.h3_fl2va")), std::string("auto,flash,sdpa,veda"));
  }
}

ZT_TEST(ipc_engine, an_h3_job_runs_the_native_pipeline_and_answers_with_both_latents) {
  H3Rig rig = h3_rig("h3_run");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 5);
  const std::vector<std::string> names = run_to_release(f, "job-h3", h3_spec(files, 3));
  ZT_REQUIRE(names.size() >= 6);
  ZT_CHECK_EQ(names.front(), std::string("job_started"));
  ZT_CHECK_EQ(names.back(), std::string("job_released"));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-h3"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-h3"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_rejected", "job-h3"), 0u);

  // the phases and the steps the gateway shows, in order
  std::vector<std::string> phases;
  std::vector<std::uint32_t> steps_done;
  for (const Collector::Item& item : f.sink.snapshot()) {
    if (item.event.job_id != "job-h3") continue;
    if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) {
      if (phases.empty() || phases.back() != progress->phase) phases.push_back(progress->phase);
      if (progress->step_time_s) {
        steps_done.push_back(progress->step);
        ZT_CHECK(*progress->step_time_s > 0.0);
        ZT_CHECK_EQ(progress->total_steps, 3u);
      }
    }
    if (const auto* sample = std::get_if<VramSample>(&item.event.body)) {
      ZT_REQUIRE(sample->vram_dedicated_mb.has_value());
      ZT_CHECK(*sample->vram_dedicated_mb >= 0.0);
      ZT_REQUIRE(sample->vram_shared_mb.has_value());
      ZT_CHECK_EQ(*sample->vram_shared_mb, 0.0);  // a host backend has no GPU memory to spill from
    }
  }
  ZT_CHECK_EQ(phases, (std::vector<std::string>{"cold_load", "text_encode", "denoise", "export", "end_to_end"}));
  ZT_CHECK_EQ(steps_done, (std::vector<std::uint32_t>{1, 2, 3}));
  ZT_CHECK(f.sink.count("vram", "job-h3") >= 3u);

  // the receipt the gateway's post-stage and the exit gate read
  const json::Value done = outcome_of(f.sink, "job_completed", "job-h3");
  const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
  ZT_CHECK_EQ(text({"result", "family"}), std::string("h3_fl2va"));
  ZT_CHECK_EQ(text({"result", "engine"}), std::string("zethus-core"));
  ZT_CHECK_EQ(text({"result", "execution_mode"}), std::string("hybrid"));
  ZT_CHECK_EQ(text({"result", "qualification"}), std::string("build_verified"));
  ZT_CHECK_EQ(whole_number(done, {"result", "steps"}), 3u);
  ZT_CHECK_EQ(whole_number(done, {"result", "frames"}), 22u);
  ZT_CHECK_EQ(whole_number(done, {"result", "seed"}), 1234u);
  const json::Value* produced = zt::rig::at_path(done, {"result", "produced_media"});
  ZT_REQUIRE(produced != nullptr && produced->is_bool());
  ZT_CHECK(!produced->as_bool());  // the gateway's post-stage makes the media
  ZT_CHECK_EQ(text({"result", "component_routes", "transformer"}), std::string("native"));
  ZT_CHECK_EQ(text({"result", "component_routes", "veda_predictor"}), std::string("not_used"));  // dense attention ran
  ZT_CHECK_EQ(text({"result", "attention", "requested"}), std::string("sdpa"));
  ZT_CHECK_EQ(text({"result", "attention", "ran"}), std::string("sdpa"));
  ZT_CHECK_EQ(text({"result", "attention", "kernel"}), std::string("sdpa"));
  const json::Value* kernels = zt::rig::at_path(done, {"result", "kernel_ids"});
  ZT_REQUIRE(kernels != nullptr && kernels->is_array());
  std::vector<std::string> kernel_ids;
  for (const json::Value& id : kernels->as_array()) kernel_ids.push_back(id.as_string());
  ZT_CHECK(std::find(kernel_ids.begin(), kernel_ids.end(), "mock.sdpa") != kernel_ids.end());
  const json::Value* shared = zt::rig::at_path(done, {"result", "vram_shared_mb"});
  ZT_REQUIRE(shared != nullptr && shared->is_number());
  ZT_CHECK_EQ(shared->as_number().f64, 0.0);

  const json::Value* step_times = zt::rig::at_path(done, {"result", "timing", "step_times_s"});
  ZT_REQUIRE(step_times != nullptr && step_times->is_array());
  ZT_CHECK_EQ(step_times->as_array().size(), 3u);
  for (const char* key : {"prestage_ms", "denoise_ms", "total_ms", "cold_load_ms", "setup_ms", "latent_export_ms", "embed_s", "decode_s", "compute_s", "head_s"}) {
    const json::Value* v = zt::rig::at_path(done, {"result", "timing", key});
    ZT_CHECK(v != nullptr && v->is_number());
  }
  // Where the streamed layers were decoded: the synthetic model supplies decoded values only, so every layer of the reloads is the host's
  // (the device's share is counted by the HIP tests and the real runs).
  const json::Value* decode_where = zt::rig::at_path(done, {"result", "timing", "weight_decode"});
  ZT_REQUIRE(decode_where != nullptr && decode_where->is_string());
  ZT_CHECK_EQ(decode_where->as_string(), std::string("host"));
  const json::Value* device_layers = zt::rig::at_path(done, {"result", "timing", "device_decoded_layers"});
  const json::Value* host_layers = zt::rig::at_path(done, {"result", "timing", "host_decoded_layers"});
  ZT_REQUIRE(device_layers != nullptr && device_layers->is_number() && host_layers != nullptr && host_layers->is_number());
  ZT_CHECK_EQ(device_layers->as_number().f64, 0.0);
  ZT_CHECK(host_layers->as_number().f64 > 0.0);
  const json::Value* phase_names = zt::rig::at_path(done, {"result", "phases"});
  ZT_REQUIRE(phase_names != nullptr && phase_names->is_array());
  ZT_CHECK_EQ(phase_names->as_array().size(), 5u);

  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "text_tokens"}), 6u);
  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "keyframes"}), 2u);
  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "latent_frames"}), 7u);
  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "latent_height"}), 2u);
  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "latent_width"}), 2u);
  ZT_CHECK_EQ(whole_number(done, {"result", "staged", "audio_latents"}), 42u);

  // the two latents: beside the staged inputs (where the gateway's post-stage looks and cleans up), named in the JSON the gateway reads
  // and on the event's typed fields, with what a receipt records about them
  const std::filesystem::path staging = rig.root / "staging";
  const std::optional<Event> completed = f.sink.find("job_completed", "job-h3");
  ZT_REQUIRE(completed.has_value());
  const JobOutcome* outcome = outcome_body(*completed);
  ZT_REQUIRE(outcome != nullptr);
  ZT_REQUIRE(outcome->output_video_latent.has_value() && outcome->output_audio_latent.has_value());
  struct Latent {
    const char* key;
    const PayloadRef* typed;
    const char* tensor;
    const char* file;
    std::vector<std::uint64_t> shape;
  };
  for (const Latent& want : {Latent{"output_video_latent", &*outcome->output_video_latent, "video_latent", "video_latent.safetensors", {1, 24, 7, 2, 2}},
                             Latent{"output_audio_latent", &*outcome->output_audio_latent, "audio_latent", "audio_latent.safetensors", {1, 32, 2, 42}}}) {
    const std::string path = text({"result", want.key, "path"});
    ZT_CHECK_EQ(path, want.typed->path);
    ZT_CHECK(std::filesystem::path(path) == staging / want.file);
    ZT_CHECK(std::filesystem::is_regular_file(path));
    ZT_CHECK_EQ(text({"result", want.key, "tensor"}), std::string(want.tensor));
    ZT_CHECK_EQ(text({"result", want.key, "dtype"}), std::string("F32"));
    ZT_CHECK_EQ(text({"result", want.key, "sha256"}).size(), 64u);
    const json::Value* shape = zt::rig::at_path(done, {"result", want.key, "shape"});
    ZT_REQUIRE(shape != nullptr && shape->is_array());
    std::vector<std::uint64_t> got;
    for (const json::Value& extent : shape->as_array()) got.push_back(extent.as_number().u64);
    ZT_CHECK(got == want.shape);
    std::uint64_t elements = 1;
    for (const std::uint64_t extent : want.shape) elements *= extent;
    ZT_CHECK_EQ(whole_number(done, {"result", want.key, "bytes"}), elements * 4);
    const json::Value* finite = zt::rig::at_path(done, {"result", want.key, "finite"});
    ZT_REQUIRE(finite != nullptr && finite->is_bool());
    ZT_CHECK(finite->as_bool());
    // the same facts sit under result.latents, the block the gateway's post-stage replaces with its own digests
    ZT_CHECK_EQ(text({"result", "latents", want.key[7] == 'v' ? "video" : "audio", "sha256"}), text({"result", want.key, "sha256"}));
  }
  ZT_CHECK_EQ(text({"result", "output_video_latent", "sha256"}).size(), 64u);
  ZT_CHECK(text({"result", "output_video_latent", "sha256"}) != text({"result", "output_audio_latent", "sha256"}));

  // What the job's copies cost by the plugin's own count (zethus/abi/copy_stats.h): this family's context is made for the job, so its
  // counters are the job's whole. On the mock one call is one submission, synchronous and asynchronous alike; the staged inputs go up
  // synchronously and the latents come down. And the record says whether the host's op profile was on, which drains every copy.
  const std::uint64_t submissions = whole_number(done, {"result", "copy", "submits"});
  ZT_CHECK(submissions != ~std::uint64_t{0});
  ZT_CHECK_EQ(submissions, whole_number(done, {"result", "copy", "calls"}) + whole_number(done, {"result", "copy", "sync_uploads"}));
  ZT_CHECK(whole_number(done, {"result", "copy", "sync_uploads"}) > 0);
  ZT_CHECK(whole_number(done, {"result", "copy", "downloads"}) > 0);
  ZT_CHECK_EQ(whole_number(done, {"result", "copy", "submit_bytes"}) > 0, true);
  const json::Value* op_profile = zt::rig::at_path(done, {"result", "op_profile"});
  ZT_REQUIRE(op_profile != nullptr && op_profile->is_bool());
  ZT_CHECK_EQ(op_profile->as_bool(), host::op_profile_enabled());
  ZT_CHECK(!f.engine.busy());
}

// What the gateway stages is what the job is conditioned on: a first frame, a last frame, both (the first test) or neither, a job from
// the prompt alone (the reference's own h3-short anchor is one: no picture, 22 frames, seed 1234).
ZT_TEST(ipc_engine, an_h3_job_runs_with_a_first_frame_a_last_frame_or_none) {
  struct Case {
    const char* name;
    bool first, last;
    std::uint64_t keyframes;
  };
  for (const Case c : {Case{"h3_first_only", true, false, 1}, Case{"h3_last_only", false, true, 1}, Case{"h3_prompt_only", false, false, 0}}) {
    H3Rig rig = h3_rig(c.name);
    Fixture f(rig.config);
    const h3::StagedFiles files = h3_stage(rig, 6, c.first, c.last);
    const GenerateSpec spec = h3_spec(files, 2);
    ZT_CHECK_EQ(spec.first_frame_latent.has_value(), c.first);
    ZT_CHECK_EQ(spec.end_frame_latent.has_value(), c.last);
    (void)run_to_release(f, "job-one", spec);
    ZT_CHECK_EQ(f.sink.count("job_rejected", "job-one"), 0u);
    ZT_CHECK_EQ(f.sink.count("job_completed", "job-one"), 1u);
    const json::Value done = outcome_of(f.sink, "job_completed", "job-one");
    ZT_CHECK_EQ(whole_number(done, {"result", "staged", "keyframes"}), c.keyframes);
    ZT_CHECK_EQ(whole_number(done, {"result", "staged", "latent_frames"}), 7u);
    ZT_CHECK(std::filesystem::is_regular_file(rig.root / "staging" / "video_latent.safetensors"));
    ZT_CHECK(std::filesystem::is_regular_file(rig.root / "staging" / "audio_latent.safetensors"));
  }
}

ZT_TEST(ipc_engine, an_h3_job_is_refused_for_what_the_route_does_not_define) {
  H3Rig rig = h3_rig("h3_refusals");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 7);
  int case_no = 0;
  const auto refused = [&](const char* what, const std::function<void(GenerateSpec&)>& edit, const char* reason_part) {
    GenerateSpec spec = h3_spec(files, 2);
    edit(spec);
    const std::string id = "job-r" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !rejected || !contains(rejected->reason, reason_part)) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + reason_part + "\"; got events " + std::to_string(names.size()) +
                                                 " and reason \"" + (rejected ? rejected->reason : std::string("<none>")) + "\"");
    }
  };
  refused("no staged text", [](GenerateSpec& s) { s.text_hidden_states.reset(); }, "text_hidden_states must name the staged file");
  refused("no staged tags", [](GenerateSpec& s) { s.text_token_tags.reset(); }, "text_token_tags must name the staged file");
  // IPC 1.8 (Z-845): one of the two noise files is now the envelope's own refusal - both files or
  // neither (a text-only job that sends neither draws its tape in the core)
  refused("no video noise", [](GenerateSpec& s) { s.initial_video_noise.reset(); },
          "the noise tape is both files or neither");
  refused("no audio noise", [](GenerateSpec& s) { s.initial_audio_noise.reset(); },
          "the noise tape is both files or neither");
  refused("a staged input that is not a path", [](GenerateSpec& s) { s.text_hidden_states = PayloadRef{std::vector<std::uint8_t>{1, 2, 3}, std::nullopt, {}}; },
          "text_hidden_states must name the staged file");
  refused("a start image without its latent", [](GenerateSpec& s) { s.first_frame_latent.reset(); s.image_start = PayloadRef{std::nullopt, std::nullopt, "start.png"}; },
          "image_start is conditioned through its staged latent");
  refused("an end image without its latent", [](GenerateSpec& s) { s.end_frame_latent.reset(); s.image_end = PayloadRef{std::nullopt, std::nullopt, "end.png"}; },
          "image_end is conditioned through its staged latent");
  refused("negative conditioning", [](GenerateSpec& s) { s.negative_text_hidden_states = PayloadRef{std::nullopt, std::nullopt, "negative.safetensors"}; },
          "negative conditioning is not defined");
  refused("token ids next to the staged text", [](GenerateSpec& s) { s.text_token_ids = PayloadRef{std::vector<std::uint8_t>{2, 0, 0, 0}, std::nullopt, {}}; },
          "a job names its text once");
  refused("prepared pixels for the start picture (the H3 keyframes are the gateway's latents)",
          [](GenerateSpec& s) { s.first_frame_pixels = PayloadRef{std::nullopt, std::nullopt, "first_frame_pixels.safetensors"}; },
          "first_frame_pixels and end_frame_pixels are not defined by this route");
  refused("prepared pixels for the end picture", [](GenerateSpec& s) { s.end_frame_pixels = PayloadRef{std::nullopt, std::nullopt, "end_frame_pixels.safetensors"}; },
          "first_frame_pixels and end_frame_pixels are not defined by this route");
  refused("a mask", [](GenerateSpec& s) { s.mask = PayloadRef{std::nullopt, std::nullopt, "mask.png"}; }, "conditioning inputs");
  refused("a LoRA", [](GenerateSpec& s) { s.loras.push_back(LoraSpec{"style", 0.8}); }, "conditioning inputs");
  refused("no width", [](GenerateSpec& s) { s.width = 0; }, "width and height are required");
  refused("an odd latent grid", [](GenerateSpec& s) { s.width = 48; }, "must be even");
  refused("a clip shorter than the family's", [](GenerateSpec& s) { s.frames = 5; }, "shortest clip");
  refused("a guide scale", [](GenerateSpec& s) { s.cfg = 4.0; }, "cfg must be 1.0");
  refused("a partial strength", [](GenerateSpec& s) { s.denoising_strength = 0.5; }, "denoising_strength");
  refused("a camera move", [](GenerateSpec& s) { s.camera_motion = "zoom_in"; }, "camera move 'zoom_in'");
  refused("another container", [](GenerateSpec& s) { s.format = "webm"; }, "mp4 (h264) only");
  refused("an attention mode of the gateway's that this core does not run", [](GenerateSpec& s) { s.attention_mode = "sage"; }, "'sage'");
  refused("veda without the module", [](GenerateSpec& s) { s.attention_mode = "veda"; }, "no sparse attention module");
  refused("vsa, which is FastH3 Omni's attention and not this family's", [](GenerateSpec& s) { s.attention_mode = "vsa"; },
          "not one of this family's modes (sdpa, flash, veda)");
  refused("a sparsity above 1", [](GenerateSpec& s) { s.attention_sparsity = 2.0F; }, "attention_sparsity");
  refused("a sparsity below 0", [](GenerateSpec& s) { s.attention_sparsity = -0.5F; }, "attention_sparsity");
  ZT_CHECK(!f.engine.busy());

  // what the gateway puts on every job is let in: a full denoise, no camera move, an mp4 by its codec's name, no attention named
  GenerateSpec gateway = h3_spec(files, 2, "");
  gateway.denoising_strength = 1.0;
  gateway.camera_motion = "  Static ";
  gateway.format = "h264";
  gateway.cfg = 1.0;
  const std::vector<std::string> names = run_to_release(f, "job-gateway", std::move(gateway));
  ZT_CHECK_EQ(f.sink.count("job_rejected", "job-gateway"), 0u);
  // "auto" with no sparse module is flash, which the mock does not run on float32 activations... here it is bfloat16: it must either
  // complete or fail by name, never be refused at the door
  ZT_CHECK(f.sink.count("job_completed", "job-gateway") + f.sink.count("job_failed", "job-gateway") == 1u);
  ZT_CHECK_EQ(names.back(), std::string("job_released"));
}

// ------------------------------------------------------------------------------------------ the H3 text stage in the core (IPC 1.4)

namespace {

// The ids as the IPC carries them: int32 little endian, inline.
PayloadRef ids_ref(const std::vector<std::int32_t>& ids) {
  PayloadRef ref;
  std::vector<std::uint8_t> bytes(ids.size() * 4);
  if (!ids.empty()) std::memcpy(bytes.data(), ids.data(), bytes.size());
  ref.inline_bytes = std::move(bytes);
  return ref;
}

// The seam of EngineConfig::h3_text over a scene's own text: what a real encoder makes of the ids is, here, the states the scene staged (bfloat16 values), so that a
// job that sends ids and one that stages those states are one job and must come out bit for bit alike. It records what it was asked.
struct H3TextSeam {
  std::vector<float> states;  // [tokens, text_dim]
  std::mutex mutex;
  std::vector<std::int32_t> ids_seen;
  std::filesystem::path checkpoint_seen;
  int calls{0};
  bool fail{false};
  bool wait_for_cancel{false};  // stand for a long run: spin on the cancel hook, as the layers' loop asks it
};

void use_text_seam(H3Rig& rig, const std::shared_ptr<H3TextSeam>& seam) {
  rig.config.h3_text = [seam](host::Context&, const std::filesystem::path& checkpoint, std::span<const std::int32_t> ids,
                              const std::function<bool()>& cancelled) -> Result<h3::EncodedPrompt> {
    {
      std::lock_guard<std::mutex> lock(seam->mutex);
      ++seam->calls;
      seam->ids_seen.assign(ids.begin(), ids.end());
      seam->checkpoint_seen = checkpoint;
    }
    if (seam->fail) return make_error(Errc::Corrupt, "layer 3 'mlp.gate_proj' is not what the model needs");
    if (seam->wait_for_cancel) {
      const auto limit = std::chrono::steady_clock::now() + kLong;
      while (cancelled && !cancelled() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
      if (cancelled && cancelled()) return make_error(Errc::Cancelled, "cancelled before layer 4 of 50");
    }
    h3::EncodedPrompt out;
    out.run.states = seam->states;
    out.run.tokens = static_cast<std::uint32_t>(ids.size());
    out.run.seconds = 0.004;
    out.run.layer_load_seconds = 0.003;
    out.run.layer_run_seconds = 0.001;
    out.seconds = 0.005;
    return out;
  };
}

// A scene whose tokens are all text (a prompt with no picture), staged under `dir`, and the seam that makes the same states from `ids`.
struct TextOnlyScene {
  h3::StagedFiles files;
  std::shared_ptr<H3TextSeam> seam;
  std::vector<std::int32_t> ids;
};

TextOnlyScene text_only_scene(H3Rig& rig, std::uint64_t seed) {
  const h3::ref::Scene scene = h3::ref::make_scene(h3::ref::small_model(), seed, false, false, 7, 2, 2, 42, std::vector<std::uint8_t>(6, 1));
  TextOnlyScene out;
  out.files = h3::ref::stage_scene(rig.root / "staging", scene);
  out.seam = std::make_shared<H3TextSeam>();
  out.seam->states = scene.text;
  out.ids = {32, 19300, 11321, 518, 63819, 11};
  use_text_seam(rig, out.seam);
  return out;
}

// The job that sends the ids: the staged inputs without the text pair.
GenerateSpec h3_ids_spec(const TextOnlyScene& scene, std::uint32_t steps, const std::string& family = "h3_fl2va") {
  GenerateSpec spec = h3_spec(scene.files, steps, "sdpa", family);
  spec.text_hidden_states.reset();
  spec.text_token_tags.reset();
  spec.text_token_ids = ids_ref(scene.ids);
  return spec;
}

std::vector<std::uint8_t> read_all(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

ZT_TEST(ipc_engine, the_h3_text_stage_is_advertised_by_a_core_that_carries_an_h3_family_at_the_state_its_claim_gives) {
  H3Rig rig = h3_rig("h3_text_caps");
  EngineConfig config = rig.config;
  {
    Fixture f(config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "text.qwen3vl").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "text.qwen3vl")), std::string("build_verified"));  // no claim: unjudged, opt in
    ZT_CHECK(find_capability(caps, "text.gemma4").has_value());                                       // the LTX stage is another stage, for its own families
    ZT_CHECK_EQ(f.engine.qualification_for("text.qwen3vl"), std::string("build_verified"));
  }
  models::Qualification claim;
  claim.family = "text.qwen3vl";
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.qwen3vl")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "model.h3_fl2va")), std::string("build_verified"));
  }
  config.qualifications[0].backend = "hip";  // a claim for another backend is not this core's
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.qwen3vl")), std::string("build_verified"));
  }
  // a core that carries no H3 family does not advertise it
  {
    Fixture f(zt::rig::engine_config());
    ZT_CHECK(!find_capability(f.engine.capabilities(), "text.qwen3vl").has_value());
  }
  // which families have it: the three H3 families, not the LTX ones or the conformance workload
  ZT_CHECK(has_core_h3_text_stage("h3_fl2va"));
  ZT_CHECK(has_core_h3_text_stage("h3_eros"));
  ZT_CHECK(has_core_h3_text_stage("h3_fasth3_omni"));
  ZT_CHECK(has_core_h3_text_stage("h3_fl2va_w4a8"));  // and the W4A8 exports of FL2VA and FastH3 Omni
  ZT_CHECK(has_core_h3_text_stage("h3_fasth3_omni_w4a8"));
  ZT_CHECK(has_core_h3_text_stage("h3_ref2va_w4a8"));  // the Ref2VA W4A8 export too (the int8 Ref2VA file has no native pipeline)
  ZT_CHECK(!has_core_h3_text_stage("h3_ref2va"));
  ZT_CHECK(!has_core_h3_text_stage("ltx25_distilled"));
  ZT_CHECK(!has_core_h3_text_stage("conformance"));
  ZT_CHECK(!has_core_h3_text_stage(""));
  ZT_CHECK(!has_core_text_stage("h3_fl2va"));  // the LTX stage's own predicate is unchanged
}

ZT_TEST(ipc_engine, an_h3_job_from_token_ids_is_the_job_whose_text_was_staged) {
  // the same scene run twice: once with its text staged, once with the ids the core encodes (the seam makes the staged states from them)
  std::vector<std::vector<std::uint8_t>> latents[2];
  for (const bool core : {false, true}) {
    H3Rig rig = h3_rig(core ? "h3_text_core" : "h3_text_staged");
    TextOnlyScene scene = text_only_scene(rig, 21);
    Fixture f(rig.config);
    const GenerateSpec spec = core ? h3_ids_spec(scene, 3) : h3_spec(scene.files, 3);
    ZT_CHECK_EQ(spec.text_token_ids.has_value(), core);
    ZT_CHECK_EQ(spec.text_hidden_states.has_value(), !core);
    const std::vector<std::string> names = run_to_release(f, "job-t", spec);
    ZT_CHECK_EQ(f.sink.count("job_rejected", "job-t"), 0u);
    ZT_CHECK_EQ(f.sink.count("job_failed", "job-t"), 0u);
    ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-t"), 1u);
    ZT_CHECK_EQ(names.back(), std::string("job_released"));
    latents[core ? 1 : 0] = {read_all(rig.root / "staging" / "video_latent.safetensors"), read_all(rig.root / "staging" / "audio_latent.safetensors")};

    const json::Value done = outcome_of(f.sink, "job_completed", "job-t");
    const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
    ZT_CHECK_EQ(whole_number(done, {"result", "staged", "text_tokens"}), 6u);
    if (!core) {
      ZT_CHECK(zt::rig::at_path(done, {"result", "staged_text"}) == nullptr);  // a staged job has no such entry
      ZT_CHECK(zt::rig::at_path(done, {"result", "component_routes", "text_encoder"}) == nullptr);
      ZT_CHECK_EQ(scene.seam->calls, 0);
      continue;
    }
    // what the seam was asked, and what the receipt says the core did
    ZT_CHECK_EQ(scene.seam->calls, 1);
    ZT_CHECK(scene.seam->ids_seen == scene.ids);
    ZT_CHECK(scene.seam->checkpoint_seen == rig.root / "checkpoints" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors");
    ZT_CHECK_EQ(text({"result", "component_routes", "text_encoder"}), std::string("native"));
    ZT_CHECK_EQ(text({"result", "component_routes", "transformer"}), std::string("native"));
    ZT_CHECK_EQ(text({"result", "staged_text", "source"}), std::string("core_qwen3vl"));
    ZT_CHECK_EQ(whole_number(done, {"result", "staged_text", "encoder_tokens"}), 6u);
    ZT_CHECK_EQ(text({"result", "staged_text", "token_ids_sha256"}).size(), 64u);
    for (const char* key : {"encoder_ms", "encoder_made_ms", "encoder_load_ms", "encoder_run_ms"}) {
      const json::Value* v = zt::rig::at_path(done, {"result", "staged_text", key});
      ZT_CHECK(v != nullptr && v->is_number());
    }
    // the core's text is part of the job's set-up time and of its end to end
    const json::Value* setup = zt::rig::at_path(done, {"result", "timing", "prestage_ms"});
    ZT_REQUIRE(setup != nullptr && setup->is_number());
    ZT_CHECK(setup->as_number().f64 >= 5.0);
    // the phases the gateway shows: the core's text first, then the pipeline's own
    std::vector<std::string> phases;
    for (const Collector::Item& item : f.sink.snapshot()) {
      if (item.event.job_id != "job-t") continue;
      if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) {
        if (phases.empty() || phases.back() != progress->phase) phases.push_back(progress->phase);
      }
    }
    ZT_REQUIRE(!phases.empty());
    ZT_CHECK_EQ(phases.front(), std::string("text_encode"));
    ZT_CHECK(std::find(phases.begin(), phases.end(), "denoise") != phases.end());
  }
  ZT_REQUIRE(latents[0].size() == 2 && latents[1].size() == 2);
  ZT_CHECK(!latents[0][0].empty() && !latents[0][1].empty());
  ZT_CHECK(latents[0][0] == latents[1][0]);  // the video latent, bit for bit
  ZT_CHECK(latents[0][1] == latents[1][1]);  // the audio latent
}

ZT_TEST(ipc_engine, an_h3_job_from_token_ids_runs_for_each_h3_family_and_the_ids_digest_names_the_prompt) {
  H3Rig rig = h3_rig("h3_text_digest");
  TextOnlyScene scene = text_only_scene(rig, 22);
  Fixture f(rig.config);
  (void)run_to_release(f, "job-a", h3_ids_spec(scene, 2));
  ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-a"), 1u);
  const std::string first = zt::rig::string_at(outcome_of(f.sink, "job_completed", "job-a"), {"result", "staged_text", "token_ids_sha256"});
  // the same ids give the same digest, other ids another
  (void)run_to_release(f, "job-b", h3_ids_spec(scene, 2));
  const std::string again = zt::rig::string_at(outcome_of(f.sink, "job_completed", "job-b"), {"result", "staged_text", "token_ids_sha256"});
  ZT_CHECK_EQ(first, again);
  TextOnlyScene other = scene;
  other.ids = {32, 19300, 11321, 518, 63819, 12};
  (void)run_to_release(f, "job-c", h3_ids_spec(other, 2));
  const std::string different = zt::rig::string_at(outcome_of(f.sink, "job_completed", "job-c"), {"result", "staged_text", "token_ids_sha256"});
  ZT_CHECK(first != different);
  ZT_CHECK_EQ(first.size(), 64u);
}

ZT_TEST(ipc_engine, an_h3_job_from_token_ids_is_refused_for_what_the_core_text_does_not_define) {
  H3Rig rig = h3_rig("h3_text_refusals");
  TextOnlyScene scene = text_only_scene(rig, 23);
  Fixture f(rig.config);
  int case_no = 0;
  const auto refused = [&](const char* what, const std::function<void(GenerateSpec&)>& edit, const char* reason_part) {
    GenerateSpec spec = h3_ids_spec(scene, 2);
    edit(spec);
    const std::string id = "job-r" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !rejected || !contains(rejected->reason, reason_part)) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + reason_part + "\"; got events " + std::to_string(names.size()) +
                                                 " and reason \"" + (rejected ? rejected->reason : std::string("<none>")) + "\"");
    }
  };
  refused("the staged states beside the ids", [&](GenerateSpec& s) { s.text_hidden_states = PayloadRef{std::nullopt, std::nullopt, scene.files.text_hidden_states.string()}; },
          "a job names its text once");
  refused("the staged tags beside the ids", [&](GenerateSpec& s) { s.text_token_tags = PayloadRef{std::nullopt, std::nullopt, scene.files.text_token_tags.string()}; },
          "a job names its text once");
  refused("no ids at all (an empty reference)", [](GenerateSpec& s) { s.text_token_ids = ids_ref({}); }, "whole int32 ids");
  refused("a byte count that is not whole ids", [](GenerateSpec& s) { s.text_token_ids = PayloadRef{std::vector<std::uint8_t>{1, 0, 0, 0, 2, 0}, std::nullopt, {}}; },
          "whole int32 ids");
  refused("ids as a file", [&](GenerateSpec& s) { s.text_token_ids = PayloadRef{std::nullopt, std::nullopt, scene.files.text_hidden_states.string()}; }, "must carry its ids inline");
  refused("a negative id", [](GenerateSpec& s) { s.text_token_ids = ids_ref({5, -1, 7}); }, "negative id (-1) at position 1");
  refused("more ids than the encoder's window", [](GenerateSpec& s) { s.text_token_ids = ids_ref(std::vector<std::int32_t>(h3::kTextMaxTokens + 1, 7)); },
          "the encoder's window is 2048 tokens");
  refused("a first frame (its picture is shown to the encoder)",
          [&](GenerateSpec& s) { s.first_frame_latent = PayloadRef{std::nullopt, std::nullopt, "first.safetensors"}; s.image_start = PayloadRef{std::nullopt, std::nullopt, "start.png"}; },
          "needs the vision tower");
  refused("a last frame (likewise)",
          [&](GenerateSpec& s) { s.end_frame_latent = PayloadRef{std::nullopt, std::nullopt, "end.safetensors"}; s.image_end = PayloadRef{std::nullopt, std::nullopt, "end.png"}; },
          "needs the vision tower");
  // IPC 1.8 (Z-845): dropping ONE noise file from a text-only job makes it the envelope's own
  // refusal (both files or neither; neither is now a valid job - the core draws the tape)
  refused("half a noise tape", [](GenerateSpec& s) { s.initial_video_noise.reset(); },
          "the noise tape is both files or neither");
  ZT_CHECK_EQ(scene.seam->calls, 0);  // every refusal was at the door: the encoder was never asked
  ZT_CHECK(!f.engine.busy());

  // other ids of the same count are let in
  TextOnlyScene exact = scene;
  exact.ids = std::vector<std::int32_t>(6, 9);
  (void)run_to_release(f, "job-ok", h3_ids_spec(exact, 2));
  ZT_CHECK_EQ(f.sink.count("job_rejected", "job-ok"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-ok"), 1u);

  // IPC 1.8 (Z-845): a text-only job that sends NEITHER noise file is valid - the core draws the tape
  // itself (draw_noise_tape, zero conditioning draws) and the pipeline consumes it as staged material
  {
    GenerateSpec spec = h3_ids_spec(scene, 2);
    spec.initial_video_noise.reset();
    spec.initial_audio_noise.reset();
    (void)run_to_release(f, "job-tape", std::move(spec));
    ZT_CHECK_EQ(f.sink.count("job_rejected", "job-tape"), 0u);
    ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-tape"), 1u);
  }
}

ZT_TEST(ipc_engine, an_h3_job_from_token_ids_fails_by_name_when_the_encoder_does_and_the_engine_carries_on) {
  H3Rig rig = h3_rig("h3_text_fail");
  TextOnlyScene scene = text_only_scene(rig, 24);
  Fixture f(rig.config);
  scene.seam->fail = true;
  (void)run_to_release(f, "job-f", h3_ids_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-f"), 0u);
  ZT_REQUIRE_EQ(f.sink.count("job_failed", "job-f"), 1u);
  const std::optional<Event> failed = f.sink.find("job_failed", "job-f");
  ZT_REQUIRE(failed.has_value());
  ZT_REQUIRE(outcome_body(*failed) != nullptr);
  const std::string& why = outcome_body(*failed)->error;
  ZT_CHECK(contains(why, "the text encoder (the core's own) failed"));
  ZT_CHECK(contains(why, "layer 3 'mlp.gate_proj'"));  // the layer is named, as the encoder names it
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  // the engine is as good as new, and a missing checkpoint of the encoder is refused by name before the encoder is asked
  scene.seam->fail = false;
  (void)run_to_release(f, "job-after", h3_ids_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-after"), 1u);
  std::error_code ignored;
  std::filesystem::remove(rig.root / "checkpoints" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", ignored);
  const int calls_before = scene.seam->calls;
  (void)run_to_release(f, "job-missing", h3_ids_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-missing"), 0u);
  const std::optional<Event> missing = f.sink.find("job_failed", "job-missing");
  ZT_REQUIRE(missing.has_value());
  ZT_CHECK(contains(outcome_body(*missing)->error, "text_encoder"));
  ZT_CHECK_EQ(scene.seam->calls, calls_before);
}

ZT_TEST(ipc_engine, an_h3_job_is_cancelled_while_the_core_encodes_its_text_and_leaves_no_latent_behind) {
  H3Rig rig = h3_rig("h3_text_cancel");
  TextOnlyScene scene = text_only_scene(rig, 25);
  scene.seam->wait_for_cancel = true;
  Fixture f(rig.config);
  f.engine.submit(1, "job-c", h3_ids_spec(scene, 400));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-c", kLong));  // the phase "text_encode" is out: the encoder is running
  const auto limit = std::chrono::steady_clock::now() + kLong;
  while (true) {
    {
      std::lock_guard<std::mutex> lock(scene.seam->mutex);
      if (scene.seam->calls > 0) break;
    }
    if (std::chrono::steady_clock::now() > limit) break;
    std::this_thread::sleep_for(2ms);
  }
  f.engine.cancel(1, "job-c", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-c"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-c"), 0u);
  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-c");
  ZT_REQUIRE(cancelled.has_value());
  ZT_REQUIRE(outcome_body(*cancelled) != nullptr);
  ZT_CHECK(!outcome_body(*cancelled)->output_video_latent.has_value());
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  // not one denoise step ran: the cancel was seen inside the text stage
  bool denoised = false;
  for (const Collector::Item& item : f.sink.snapshot()) {
    if (item.event.job_id != "job-c") continue;
    if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) denoised = denoised || progress->step_time_s.has_value();
  }
  ZT_CHECK(!denoised);
}

// ------------------------------------------------------------------------------------------ the core's own clip decode (IPC 1.5)

namespace {

// The seam of EngineConfig::h3_decode: stands for the two VAEs by writing a frames file and a waveform file of the shapes the job's geometry gives, and records
// what it was asked.
struct H3DecodeSeam {
  std::mutex mutex;
  h3::ClipDecodeJob seen;
  int calls{0};
  bool fail{false};
  bool wait_for_cancel{false};
  std::uint32_t width{32};
  std::uint32_t height{32};
  std::uint32_t samples{1000};
};

void use_decode_seam(H3Rig& rig, const std::shared_ptr<H3DecodeSeam>& seam) {
  rig.config.h3_decode = [seam](host::Context&, const h3::ClipDecodeJob& job, const std::function<bool()>& cancelled) -> Result<h3::DecodedClip> {
    {
      std::lock_guard<std::mutex> lock(seam->mutex);
      ++seam->calls;
      seam->seen = job;
    }
    if (seam->fail) return make_error(Errc::Corrupt, "the video VAE's block 7 is not what the decoder needs");
    if (seam->wait_for_cancel) {
      const auto limit = std::chrono::steady_clock::now() + kLong;
      while (cancelled && !cancelled() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
      if (cancelled && cancelled()) return make_error(Errc::Cancelled, "cancelled in window 1 of 3");
    }
    h3::DecodedClip clip;
    clip.frames_file = job.out_dir / "frames.rgb";
    clip.audio_file = job.out_dir / "audio.f32";
    clip.frames = job.frames;
    clip.width = seam->width;
    clip.height = seam->height;
    clip.frames_bytes = static_cast<std::uint64_t>(job.frames) * seam->width * seam->height * 3u;
    clip.audio_samples = seam->samples;
    zt::write_file(clip.frames_file, std::vector<std::uint8_t>(static_cast<std::size_t>(clip.frames_bytes), 7));
    zt::write_file(clip.audio_file, std::vector<std::uint8_t>(static_cast<std::size_t>(seam->samples) * 8u, 1));
    clip.video_ms = 12.0;
    clip.audio_ms = 3.0;
    clip.total_ms = 15.0;
    clip.video_linear = "w8a16";
    clip.video_attention = "flash";
    clip.video_report.latent_frames = 6;
    return clip;
  };
}

}  // namespace

ZT_TEST(ipc_engine, the_h3_decode_stage_is_advertised_by_a_core_that_carries_an_h3_family_at_the_state_its_claim_gives) {
  H3Rig rig = h3_rig("h3_decode_caps");
  EngineConfig config = rig.config;
  {
    Fixture f(config);
    ZT_REQUIRE(find_capability(f.engine.capabilities(), "decode.h3").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "decode.h3")), std::string("build_verified"));  // no claim: unjudged, opt in
  }
  models::Qualification claim;
  claim.family = "decode.h3";
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "decode.h3")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.qwen3vl")), std::string("build_verified"));  // another stage, its own claim
  }
  {
    Fixture f(zt::rig::engine_config());  // a core with no H3 family has no such stage
    ZT_CHECK(!find_capability(f.engine.capabilities(), "decode.h3").has_value());
  }
  ZT_CHECK(has_core_h3_decode_stage("h3_fl2va"));
  ZT_CHECK(has_core_h3_decode_stage("h3_eros"));
  ZT_CHECK(has_core_h3_decode_stage("h3_fasth3_omni"));
  ZT_CHECK(has_core_h3_decode_stage("h3_fl2va_w4a8"));
  ZT_CHECK(has_core_h3_decode_stage("h3_fasth3_omni_w4a8"));
  ZT_CHECK(has_core_h3_decode_stage("h3_ref2va_w4a8"));
  ZT_CHECK(!has_core_h3_decode_stage("h3_ref2va"));
  ZT_CHECK(!has_core_h3_decode_stage("ltx25_distilled"));
  ZT_CHECK(!has_core_h3_decode_stage("conformance"));
  ZT_CHECK(!has_core_h3_decode_stage(""));
}

ZT_TEST(ipc_engine, an_h3_job_that_asks_for_the_decode_is_answered_with_the_clip_and_the_job_that_does_not_is_not) {
  H3Rig rig = h3_rig("h3_decode_run");
  const h3::StagedFiles files = h3_stage(rig, 31);
  auto seam = std::make_shared<H3DecodeSeam>();
  use_decode_seam(rig, seam);
  Fixture f(rig.config);

  // without the flag the product is the latents alone, and the seam is never asked
  (void)run_to_release(f, "job-plain", h3_spec(files, 3));
  ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-plain"), 1u);
  const json::Value plain = outcome_of(f.sink, "job_completed", "job-plain");
  ZT_CHECK(zt::rig::at_path(plain, {"result", "output_video_frames"}) == nullptr);
  ZT_CHECK(zt::rig::at_path(plain, {"result", "output_audio_wave"}) == nullptr);
  ZT_CHECK(zt::rig::at_path(plain, {"result", "component_routes", "video_vae"}) == nullptr);
  ZT_CHECK_EQ(seam->calls, 0);

  GenerateSpec spec = h3_spec(files, 3);
  spec.decode_outputs = true;
  const std::vector<std::string> names = run_to_release(f, "job-d", spec);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-d"), 0u);
  ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-d"), 1u);
  ZT_CHECK_EQ(names.back(), std::string("job_released"));
  ZT_REQUIRE_EQ(seam->calls, 1);

  const json::Value done = outcome_of(f.sink, "job_completed", "job-d");
  const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
  // what the seam was asked: the two latents this very job left, the two checkpoints the manifest names, the clip's own frame count and rate
  ZT_CHECK(seam->seen.video_latent == rig.root / "staging" / "video_latent.safetensors");
  ZT_CHECK(seam->seen.audio_latent == rig.root / "staging" / "audio_latent.safetensors");
  ZT_CHECK(seam->seen.video_vae == rig.root / "checkpoints" / "minimax_h3" / "minimax_h3_video_vae_int8_convrot.safetensors");
  ZT_CHECK(seam->seen.audio_vae == rig.root / "checkpoints" / "MiniMax-H3-audio_vae_fp32.safetensors");
  ZT_CHECK(seam->seen.out_dir == rig.root / "staging");
  ZT_CHECK_EQ(seam->seen.frames, 22u);
  ZT_CHECK(seam->seen.fps > 0.0);
  // what the receipt says: the two files, their shapes, the routes, the time
  ZT_CHECK_EQ(whole_number(done, {"result", "output_video_frames", "frames"}), 22u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_video_frames", "width"}), 32u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_video_frames", "height"}), 32u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_video_frames", "bytes"}), 22u * 32u * 32u * 3u);
  ZT_CHECK_EQ(text({"result", "output_video_frames", "format"}), std::string("rgb24"));
  ZT_CHECK_EQ(text({"result", "output_video_frames", "path"}), (rig.root / "staging" / "frames.rgb").string());
  ZT_CHECK_EQ(whole_number(done, {"result", "output_audio_wave", "samples"}), 1000u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_audio_wave", "sample_rate"}), 32000u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_audio_wave", "channels"}), 2u);
  ZT_CHECK_EQ(whole_number(done, {"result", "output_audio_wave", "bytes"}), 8000u);
  ZT_CHECK_EQ(text({"result", "output_audio_wave", "format"}), std::string("f32le"));
  ZT_CHECK_EQ(text({"result", "component_routes", "video_vae"}), std::string("native"));
  ZT_CHECK_EQ(text({"result", "component_routes", "audio_vae"}), std::string("native"));
  ZT_CHECK_EQ(text({"result", "core_decode", "video_linear"}), std::string("w8a16"));
  ZT_CHECK_EQ(whole_number(done, {"result", "core_decode", "latent_frames"}), 6u);
  ZT_CHECK(zt::rig::at_path(done, {"result", "timing", "decode_ms"}) != nullptr);
  ZT_CHECK(zt::rig::at_path(done, {"result", "phase_ms", "decode"}) != nullptr);
  // the latents are still where they were (the receipt's digests are made from them), and the decode is part of the job's clock
  ZT_CHECK(std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  ZT_CHECK(std::filesystem::exists(rig.root / "staging" / "audio_latent.safetensors"));
  ZT_CHECK(zt::rig::at_path(done, {"result", "output_video_latent", "path"}) != nullptr);
  ZT_CHECK(zt::rig::at_path(done, {"result", "output_audio_latent", "path"}) != nullptr);
  const json::Value* end_to_end = zt::rig::at_path(done, {"result", "phase_ms", "end_to_end"});
  ZT_REQUIRE(end_to_end != nullptr && end_to_end->is_number());
  ZT_CHECK(end_to_end->as_number().f64 >= 15.0);
  // the phase the gateway shows comes after the last denoise step
  std::vector<std::string> phases;
  for (const Collector::Item& item : f.sink.snapshot()) {
    if (item.event.job_id != "job-d") continue;
    if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) {
      if (phases.empty() || phases.back() != progress->phase) phases.push_back(progress->phase);
    }
  }
  ZT_REQUIRE(!phases.empty());
  ZT_CHECK_EQ(phases.back(), std::string("decode"));
  ZT_CHECK(std::find(phases.begin(), phases.end(), "denoise") != phases.end());
  // the latents are the same either way: asking for the decode changes nothing the denoise made
  ZT_CHECK(read_all(rig.root / "staging" / "video_latent.safetensors").size() > 0);
}

ZT_TEST(ipc_engine, an_h3_job_that_asks_for_the_decode_is_refused_for_what_the_core_does_not_have) {
  H3Rig rig = h3_rig("h3_decode_refusals");
  const h3::StagedFiles files = h3_stage(rig, 32);
  auto seam = std::make_shared<H3DecodeSeam>();
  use_decode_seam(rig, seam);
  {
    // a manifest that names no decoders: refused at the door, by name
    EngineConfig config = rig.config;
    auto& components = config.manifests.back().components;
    components.erase(std::remove_if(components.begin(), components.end(), [](const models::ManifestComponent& c) { return c.id == "audio_vae"; }), components.end());
    Fixture f(config);
    GenerateSpec spec = h3_spec(files, 2);
    spec.decode_outputs = true;
    const std::vector<std::string> names = run_to_release(f, "job-nm", std::move(spec));
    ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", "job-nm");
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "names no video_vae and audio_vae components"));
  }
  {
    // a decoder's file that is not there fails the job at its start (before the card is touched), and the seam is never asked
    Fixture f(rig.config);
    std::error_code ignored;
    std::filesystem::remove(rig.root / "checkpoints" / "MiniMax-H3-audio_vae_fp32.safetensors", ignored);
    GenerateSpec spec = h3_spec(files, 2);
    spec.decode_outputs = true;
    (void)run_to_release(f, "job-nf", std::move(spec));
    ZT_CHECK_EQ(f.sink.count("job_completed", "job-nf"), 0u);
    const std::optional<Event> failed = f.sink.find("job_failed", "job-nf");
    ZT_REQUIRE(failed.has_value());
    ZT_CHECK(contains(outcome_body(*failed)->error, "audio_vae"));
    ZT_CHECK_EQ(seam->calls, 0);
    bool denoised = false;
    for (const Collector::Item& item : f.sink.snapshot()) {
      if (item.event.job_id != "job-nf") continue;
      if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) denoised = denoised || progress->step_time_s.has_value();
    }
    ZT_CHECK(!denoised);
  }
}

ZT_TEST(ipc_engine, an_h3_job_fails_by_name_when_the_decode_does_and_is_cancelled_while_it_runs) {
  H3Rig rig = h3_rig("h3_decode_fail");
  const h3::StagedFiles files = h3_stage(rig, 33);
  auto seam = std::make_shared<H3DecodeSeam>();
  use_decode_seam(rig, seam);
  Fixture f(rig.config);
  seam->fail = true;
  GenerateSpec failing = h3_spec(files, 2);
  failing.decode_outputs = true;
  (void)run_to_release(f, "job-f", failing);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-f"), 0u);
  const std::optional<Event> failed = f.sink.find("job_failed", "job-f");
  ZT_REQUIRE(failed.has_value());
  ZT_CHECK(contains(outcome_body(*failed)->error, "the clip decode (the core's own) failed"));
  ZT_CHECK(contains(outcome_body(*failed)->error, "block 7"));  // the layer is named, as the decoder names it
  // the engine is as good as new
  seam->fail = false;
  GenerateSpec again = h3_spec(files, 2);
  again.decode_outputs = true;
  (void)run_to_release(f, "job-after", again);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-after"), 1u);
  // a cancel raised while the decoders run ends the job as cancelled: no outcome latents, nothing completed
  seam->wait_for_cancel = true;
  const int calls_before = seam->calls;
  GenerateSpec cancelled = h3_spec(files, 2);
  cancelled.decode_outputs = true;
  f.engine.submit(1, "job-c", cancelled);
  const auto limit = std::chrono::steady_clock::now() + kLong;
  while (std::chrono::steady_clock::now() < limit) {
    {
      std::lock_guard<std::mutex> lock(seam->mutex);
      if (seam->calls > calls_before) break;
    }
    std::this_thread::sleep_for(2ms);
  }
  f.engine.cancel(1, "job-c", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-c"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-c"), 0u);
  ZT_CHECK(f.engine.wait_idle(kLong));
}

// ------------------------------------------------------------------------------------------ FastH3 Omni on the H3 route

// ------------------------------------------------------------------------------------------ the core's own picture stage (IPC 1.6)

namespace {

// The tape and keyframes of a scene as the picture stage hands them back: what the staged noise and keyframe files held, in memory.
h3::NativeTape native_tape_of(const h3::ref::Scene& scene) {
  h3::NativeTape tape;
  tape.latent_frames = scene.frames;
  tape.latent_height = scene.height;
  tape.latent_width = scene.width;
  tape.audio_latents = scene.audio_latents;
  tape.video_noise = scene.video_noise;
  tape.audio_noise = scene.audio_noise;
  const std::pair<const h3::ref::Scene::Frame*, h3::Anchor> frames[] = {{&scene.first, h3::Anchor::First}, {&scene.last, h3::Anchor::Last}};
  for (const auto& [frame, anchor] : frames) {
    if (!frame->present) continue;
    h3::NativeTape::Keyframe keyframe;
    keyframe.anchor = anchor;
    keyframe.latent = frame->latent;
    keyframe.noise = frame->noise;
    tape.keyframes.push_back(std::move(keyframe));
  }
  return tape;
}

// The seam of EngineConfig::h3_pictures: stands for the picture stage by handing back a scene's own text, tape and keyframes (what the gateway's pre-stage staged for
// it), and records what it was asked: the ids, each picture's pixels, the size, the seed, the tape's grid and the two checkpoint files.
struct H3PictureSeam {
  h3::ref::Scene scene;
  std::mutex mutex;
  int calls{0};
  bool fail{false};
  bool wait_for_cancel{false};  // stand for a long run: spin on the cancel hook, as the models' layer loops ask it
  std::vector<std::int32_t> ids_seen;
  std::vector<h3::Anchor> anchors_seen;
  std::vector<std::vector<std::uint8_t>> rgb_seen;
  std::vector<bool> reference_seen;
  std::vector<std::int32_t> index_seen;                               // a reference's index in the reference order
  std::vector<std::pair<std::uint32_t, std::uint32_t>> size_seen;     // (width, height): a reference's own; (0, 0) = the job's size
  std::uint32_t width_seen{0}, height_seen{0}, latent_frames_seen{0}, audio_latents_seen{0};
  std::uint64_t seed_seen{0};
  std::filesystem::path text_encoder_seen, video_vae_seen;
};

void use_picture_seam(H3Rig& rig, const std::shared_ptr<H3PictureSeam>& seam) {
  rig.config.h3_pictures = [seam](host::Context&, const h3::PictureFiles& files, const h3::PictureStageJob& job,
                                  const h3::PictureStageCallbacks& callbacks) -> Result<h3::PictureStage> {
    {
      std::lock_guard<std::mutex> lock(seam->mutex);
      ++seam->calls;
      seam->ids_seen.assign(job.ids.begin(), job.ids.end());
      seam->anchors_seen.clear();
      seam->rgb_seen.clear();
      seam->reference_seen.clear();
      seam->index_seen.clear();
      seam->size_seen.clear();
      for (const h3::JobPicture& picture : job.pictures) {
        seam->anchors_seen.push_back(picture.anchor);
        seam->rgb_seen.push_back(picture.rgb);
        seam->reference_seen.push_back(picture.reference);
        seam->index_seen.push_back(picture.frame_index);
        seam->size_seen.emplace_back(picture.width, picture.height);
      }
      seam->width_seen = job.width;
      seam->height_seen = job.height;
      seam->seed_seen = job.seed;
      seam->latent_frames_seen = job.latent_frames;
      seam->audio_latents_seen = job.audio_latents;
      seam->text_encoder_seen = files.text_encoder;
      seam->video_vae_seen = files.video_vae;
    }
    if (callbacks.phase) callbacks.phase("picture_encode");
    if (seam->fail) return make_error(Errc::Corrupt, "the vision tower's layer 5 'attn.qkv' is not what the model needs");
    if (seam->wait_for_cancel) {
      const auto limit = std::chrono::steady_clock::now() + kLong;
      while (callbacks.cancelled && !callbacks.cancelled() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
      if (callbacks.cancelled && callbacks.cancelled()) return make_error(Errc::Cancelled, "cancelled before layer 4 of 27 of the vision tower");
    }
    if (callbacks.phase) callbacks.phase("text_encode");
    h3::PictureStage out;
    out.text.tokens = static_cast<std::uint32_t>(seam->scene.tags.size());
    out.text.states = seam->scene.text;
    out.text.tags = seam->scene.tags;
    out.tape = native_tape_of(seam->scene);
    out.expanded_ids.assign(out.text.tokens, 7);
    out.facts.tokens = out.text.tokens;
    out.facts.picture_tokens.assign(job.pictures.size(), 64);
    out.facts.tape_seconds = 0.001;
    out.facts.latent_seconds = 0.002;
    out.facts.tower_seconds = 0.003;
    out.facts.text_seconds = 0.005;
    out.facts.text_layer_load_seconds = 0.003;
    out.facts.text_layer_run_seconds = 0.001;
    out.facts.seconds = 0.012;
    return out;
  };
}

constexpr std::int32_t kPictureStart = 151652;
constexpr std::int32_t kPicturePad = 151655;
constexpr std::int32_t kPictureEnd = 151653;

// A job whose pictures are raw pixel files beside the case's staging directory, its prompt's ids with one placeholder per picture, and the seam that stands for the
// stage over the same scene the staged route would have read.
struct PictureScene {
  std::shared_ptr<H3PictureSeam> seam;
  std::vector<std::int32_t> ids;
  std::filesystem::path first, last;  // the pixel files; empty = the job has no such picture
};

PictureScene picture_scene(H3Rig& rig, std::uint64_t seed, bool with_first, bool with_last) {
  PictureScene out;
  out.seam = std::make_shared<H3PictureSeam>();
  out.seam->scene = h3::ref::make_scene(h3::ref::small_model(), seed, with_first, with_last, 7, 2, 2, 42);
  std::filesystem::create_directories(rig.root / "staging");
  const std::size_t bytes = 32u * 32u * 3u;
  const auto write_picture = [&](const char* name, std::uint8_t salt) {
    std::vector<std::uint8_t> rgb(bytes);
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 7 + salt) % 251);
    const std::filesystem::path file = rig.root / "staging" / name;
    zt::write_file(file, rgb);
    return file;
  };
  std::int32_t picture_no = 0;
  for (const bool present : {with_first, with_last}) {
    if (!present) continue;
    ++picture_no;
    out.ids.insert(out.ids.end(), {27, 28 + picture_no, kPictureStart, kPicturePad, kPictureEnd});  // "<Picture N>: ", then the picture's markers and placeholder
  }
  out.ids.insert(out.ids.end(), {32, 19300, 11321});
  if (with_first) out.first = write_picture("first_picture.rgb", 11);
  if (with_last) out.last = write_picture("last_picture.rgb", 29);
  use_picture_seam(rig, out.seam);
  return out;
}

// The GENERATE the gateway sends for them (protocol 1.6): pixel files, the pictures' records, the ids, nothing staged.
GenerateSpec h3_pictures_spec(const PictureScene& scene, std::uint32_t steps, const std::string& family = "h3_fl2va") {
  const auto named = [](const std::filesystem::path& path) {
    PayloadRef ref;
    ref.path = path.string();
    return std::optional<PayloadRef>(std::move(ref));
  };
  GenerateSpec spec = zt::rig::generate_spec(family, steps, 1234);
  spec.width = 32;
  spec.height = 32;
  spec.frames = 22;
  spec.attention_mode = "sdpa";
  spec.text_token_ids = ids_ref(scene.ids);
  if (!scene.first.empty()) {
    spec.first_picture_rgb = named(scene.first);
    spec.image_start = named(scene.first);
  }
  if (!scene.last.empty()) {
    spec.last_picture_rgb = named(scene.last);
    spec.image_end = named(scene.last);
  }
  return spec;
}

// Z-845 IPC 1.9: FastH3 Omni's reference pictures as raw pixel files, named as the gateway names them (`reference_<i>_<w>x<h>.rgb`: the index in
// the reference order and the pixel size), one placeholder each after the clip pictures'. `sizes` are (width, height); `indices` overrides the
// index each file's name counts (the default counts from 0). The files, in order.
std::vector<std::filesystem::path> add_reference_pictures(H3Rig& rig, PictureScene& scene, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes,
                                                          const std::vector<std::int32_t>& indices = {}) {
  std::filesystem::create_directories(rig.root / "staging");
  scene.ids.resize(scene.ids.size() - 3);  // the trailing rows follow the references' placeholders
  std::vector<std::filesystem::path> files;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const auto& [width, height] = sizes[i];
    const std::int32_t index = i < indices.size() ? indices[i] : static_cast<std::int32_t>(i);
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t pixel = 0; pixel < rgb.size(); ++pixel) rgb[pixel] = static_cast<std::uint8_t>((pixel * 13 + 5 + i) % 251);
    const std::filesystem::path file =
        rig.root / "staging" / ("reference_" + std::to_string(index) + "_" + std::to_string(width) + "x" + std::to_string(height) + ".rgb");
    zt::write_file(file, rgb);
    files.push_back(file);
    scene.ids.insert(scene.ids.end(), {27, 60 + static_cast<std::int32_t>(i), kPictureStart, kPicturePad, kPictureEnd});
  }
  scene.ids.insert(scene.ids.end(), {32, 19300, 11321});
  return files;
}

// FastH3 Omni as the engine carries it, with the two checkpoints its picture stage reads where the manifest says (placeholders: EngineConfig::h3_pictures never opens them).
H3Rig fasth3_picture_rig(const std::string& name) {
  H3Rig rig = fasth3_rig(name);
  models::Manifest& manifest = *std::find_if(rig.config.manifests.begin(), rig.config.manifests.end(),
                                             [](const models::Manifest& m) { return m.family == "h3_fasth3_omni"; });
  for (const auto& [id, file] : {std::pair<const char*, const char*>{"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
                                 std::pair<const char*, const char*>{"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"}}) {
    models::ManifestComponent component;
    component.id = id;
    component.path = file;
    manifest.components.push_back(component);
    std::filesystem::create_directories((rig.root / "checkpoints" / file).parent_path());
    zt::write_file(rig.root / "checkpoints" / file, std::vector<std::uint8_t>(16, 0));
  }
  return rig;
}

// The GENERATE the gateway sends: the clip pictures' pixels, then the references' files in order, and the ids with a placeholder for each.
GenerateSpec fasth3_pictures_spec(const PictureScene& scene, const std::vector<std::filesystem::path>& references) {
  GenerateSpec spec = h3_pictures_spec(scene, 8, "h3_fasth3_omni");
  spec.attention_mode = "vsa";
  for (const std::filesystem::path& file : references) {
    PayloadRef ref;
    ref.path = file.string();
    spec.image_refs.push_back(std::move(ref));
  }
  return spec;
}

// A scene whose prompt is `filler` rows and then its pictures' placeholders (the references added by the caller): nothing else is staged for it.
PictureScene plain_prompt(H3Rig& rig, std::uint64_t seed, bool first, std::size_t filler) {
  PictureScene scene = picture_scene(rig, seed, first, false);
  scene.ids.assign(filler, 900);
  scene.ids.insert(scene.ids.end(), {32, 19300, 11321});
  return scene;
}

}  // namespace

ZT_TEST(ipc_engine, the_h3_picture_stage_is_advertised_by_a_core_that_carries_an_h3_family_at_the_state_its_claim_gives) {
  H3Rig rig = h3_rig("h3_pictures_caps");
  EngineConfig config = rig.config;
  {
    Fixture f(config);
    ZT_REQUIRE(find_capability(f.engine.capabilities(), "pictures.h3").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "pictures.h3")), std::string("build_verified"));  // no claim: unjudged, opt in
    ZT_CHECK_EQ(f.engine.qualification_for("pictures.h3"), std::string("build_verified"));
  }
  models::Qualification claim;
  claim.family = "pictures.h3";
  claim.state = "e2e_verified";
  claim.backend = "mock";
  claim.cell = "test+cell";
  claim.receipts = {"outputs/receipts/example.json"};
  config.qualifications.push_back(claim);
  {
    Fixture f(config);
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "pictures.h3")), std::string("e2e_verified"));
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "text.qwen3vl")), std::string("build_verified"));  // another stage, its own claim
    ZT_CHECK_EQ(std::string(*find_capability(f.engine.capabilities(), "decode.h3")), std::string("build_verified"));
  }
  {
    Fixture f(zt::rig::engine_config());  // a core with no H3 family has no such stage
    ZT_CHECK(!find_capability(f.engine.capabilities(), "pictures.h3").has_value());
  }
  ZT_CHECK(has_core_h3_pictures_stage("h3_fl2va"));
  ZT_CHECK(has_core_h3_pictures_stage("h3_eros"));
  ZT_CHECK(has_core_h3_pictures_stage("h3_fasth3_omni"));
  ZT_CHECK(has_core_h3_pictures_stage("h3_fl2va_w4a8"));
  ZT_CHECK(has_core_h3_pictures_stage("h3_fasth3_omni_w4a8"));
  ZT_CHECK(has_core_h3_pictures_stage("h3_ref2va_w4a8"));
  ZT_CHECK(!has_core_h3_pictures_stage("h3_ref2va"));
  ZT_CHECK(!has_core_h3_pictures_stage("ltx25_distilled"));
  ZT_CHECK(!has_core_h3_pictures_stage("conformance"));
  ZT_CHECK(!has_core_h3_pictures_stage(""));
}

ZT_TEST(ipc_engine, an_h3_job_from_pictures_is_the_job_whose_keyframes_were_staged) {
  // the same scene run twice: once with its text, tape and keyframes staged, once with the pictures as pixels (the seam makes the staged inputs from them)
  struct Case {
    const char* name;
    bool first;
    bool last;
  };
  for (const Case& c : {Case{"both", true, true}, Case{"first_only", true, false}, Case{"last_only", false, true}}) {
    std::vector<std::vector<std::uint8_t>> latents[2];
    for (const bool core : {false, true}) {
      H3Rig rig = h3_rig(std::string("h3_pictures_") + c.name + (core ? "_core" : "_staged"));
      std::optional<PictureScene> scene;
      GenerateSpec spec;
      if (core) {
        scene = picture_scene(rig, 61, c.first, c.last);
        spec = h3_pictures_spec(*scene, 3);
      } else {
        spec = h3_spec(h3_stage(rig, 61, c.first, c.last), 3);
      }
      Fixture f(rig.config);
      const std::vector<std::string> names = run_to_release(f, "job-p", spec);
      ZT_CHECK_EQ(f.sink.count("job_rejected", "job-p"), 0u);
      ZT_CHECK_EQ(f.sink.count("job_failed", "job-p"), 0u);
      ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-p"), 1u);
      ZT_CHECK_EQ(names.back(), std::string("job_released"));
      latents[core ? 1 : 0] = {read_all(rig.root / "staging" / "video_latent.safetensors"), read_all(rig.root / "staging" / "audio_latent.safetensors")};
      if (!core) continue;

      // what the seam was asked: the ids as sent, the pictures in order with their pixels, the job's size and seed, the tape's grid, the two checkpoint files
      const H3PictureSeam& seam = *scene->seam;
      ZT_CHECK_EQ(seam.calls, 1);
      ZT_CHECK(seam.ids_seen == scene->ids);
      std::vector<h3::Anchor> anchors;
      if (c.first) anchors.push_back(h3::Anchor::First);
      if (c.last) anchors.push_back(h3::Anchor::Last);
      ZT_CHECK(seam.anchors_seen == anchors);
      ZT_REQUIRE_EQ(seam.rgb_seen.size(), anchors.size());
      for (const std::vector<std::uint8_t>& rgb : seam.rgb_seen) ZT_CHECK_EQ(rgb.size(), std::size_t{32 * 32 * 3});
      if (c.first) ZT_CHECK(seam.rgb_seen.front() == read_all(scene->first));
      if (c.last) ZT_CHECK(seam.rgb_seen.back() == read_all(scene->last));
      ZT_CHECK_EQ(seam.width_seen, 32u);
      ZT_CHECK_EQ(seam.height_seen, 32u);
      ZT_CHECK_EQ(seam.seed_seen, std::uint64_t{1234});
      ZT_CHECK_EQ(seam.latent_frames_seen, 7u);
      ZT_CHECK_EQ(seam.audio_latents_seen, 42u);
      ZT_CHECK(seam.text_encoder_seen == rig.root / "checkpoints" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors");
      ZT_CHECK(seam.video_vae_seen == rig.root / "checkpoints" / "minimax_h3" / "minimax_h3_video_vae_int8_convrot.safetensors");

      // what the receipt says the core did
      const json::Value done = outcome_of(f.sink, "job_completed", "job-p");
      const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
      ZT_CHECK_EQ(text({"result", "component_routes", "picture_encode"}), std::string("native"));
      ZT_CHECK_EQ(text({"result", "component_routes", "text_encoder"}), std::string("native"));
      ZT_CHECK_EQ(text({"result", "component_routes", "transformer"}), std::string("native"));
      ZT_CHECK_EQ(text({"result", "staged_text", "source"}), std::string("core_qwen3vl"));
      ZT_CHECK_EQ(text({"result", "staged_text", "token_ids_sha256"}).size(), 64u);
      ZT_CHECK_EQ(whole_number(done, {"result", "core_pictures", "pictures"}), static_cast<std::uint64_t>(anchors.size()));
      ZT_CHECK_EQ(whole_number(done, {"result", "core_pictures", "expanded_tokens"}), 6u);
      ZT_CHECK_EQ(text({"result", "core_pictures", "expanded_ids_sha256"}).size(), 64u);
      const json::Value* rows = zt::rig::at_path(done, {"result", "core_pictures", "picture_tokens"});
      ZT_REQUIRE(rows != nullptr && rows->is_array());
      ZT_CHECK_EQ(rows->as_array().size(), anchors.size());
      for (const char* key : {"tape_ms", "latent_ms", "tower_ms", "text_ms", "total_ms"}) {
        const json::Value* v = zt::rig::at_path(done, {"result", "core_pictures", key});
        ZT_CHECK(v != nullptr && v->is_number());
      }
      // the stage's whole wall is part of the job's set-up time
      const json::Value* setup = zt::rig::at_path(done, {"result", "timing", "prestage_ms"});
      ZT_REQUIRE(setup != nullptr && setup->is_number());
      ZT_CHECK(setup->as_number().f64 >= 12.0);
      // the phases the gateway shows: the stage's own, then the pipeline's
      std::vector<std::string> phases;
      for (const Collector::Item& item : f.sink.snapshot()) {
        if (item.event.job_id != "job-p") continue;
        if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) {
          if (phases.empty() || phases.back() != progress->phase) phases.push_back(progress->phase);
        }
      }
      ZT_REQUIRE(phases.size() >= 3u);
      ZT_CHECK_EQ(phases[0], std::string("picture_encode"));
      ZT_CHECK_EQ(phases[1], std::string("text_encode"));
      ZT_CHECK(std::find(phases.begin(), phases.end(), "denoise") != phases.end());
    }
    ZT_REQUIRE(latents[0].size() == 2 && latents[1].size() == 2);
    ZT_CHECK(!latents[0][0].empty() && !latents[0][1].empty());
    ZT_CHECK(latents[0][0] == latents[1][0]);  // the video latent, bit for bit
    ZT_CHECK(latents[0][1] == latents[1][1]);  // the audio latent
  }
}

ZT_TEST(ipc_engine, a_fasth3_job_from_pictures_runs_vsa_and_says_the_core_made_its_pictures) {
  H3Rig rig = fasth3_rig("h3_pictures_fasth3");
  // the rig also carries the W4A8 export's manifest, so the fasth3 one is found by family, not as the last pushed
  models::Manifest& fasth3_manifest = *std::find_if(rig.config.manifests.begin(), rig.config.manifests.end(),
                                                    [](const models::Manifest& m) { return m.family == "h3_fasth3_omni"; });
  // the checkpoints the picture stage reads, found where the manifest says (placeholders: EngineConfig::h3_pictures never opens them)
  for (const auto& [id, file] : {std::pair<const char*, const char*>{"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
                                 std::pair<const char*, const char*>{"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"}}) {
    models::ManifestComponent component;
    component.id = id;
    component.path = file;
    fasth3_manifest.components.push_back(component);
    std::filesystem::create_directories((rig.root / "checkpoints" / file).parent_path());
    zt::write_file(rig.root / "checkpoints" / file, std::vector<std::uint8_t>(16, 0));
  }
  PictureScene scene = picture_scene(rig, 67, true, true);
  Fixture f(rig.config);
  GenerateSpec spec = h3_pictures_spec(scene, 8, "h3_fasth3_omni");
  spec.attention_mode = "vsa";
  (void)run_to_release(f, "job-fh3", spec);
  if (const std::optional<Event> rejected = f.sink.find("job_rejected", "job-fh3")) zt::record_failure(__FILE__, __LINE__, "FastH3 was refused: " + rejected->reason);
  if (const std::optional<Event> failed = f.sink.find("job_failed", "job-fh3"); failed && outcome_body(*failed) != nullptr) {
    zt::record_failure(__FILE__, __LINE__, "FastH3 failed: " + outcome_body(*failed)->error);
  }
  ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-fh3"), 1u);
  ZT_CHECK_EQ(scene.seam->calls, 1);
  const json::Value done = outcome_of(f.sink, "job_completed", "job-fh3");
  const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
  ZT_CHECK_EQ(text({"result", "family"}), std::string("h3_fasth3_omni"));
  ZT_CHECK_EQ(text({"result", "attention", "ran"}), std::string("vsa"));
  ZT_CHECK_EQ(text({"result", "component_routes", "picture_encode"}), std::string("native"));
  ZT_CHECK_EQ(whole_number(done, {"result", "core_pictures", "pictures"}), 2u);
}

ZT_TEST(ipc_engine, a_fasth3_job_with_reference_pictures_as_pixels_runs_the_picture_stage_with_every_one_of_them) {
  // references alone, with a first picture, with a last picture, with both: the clip's pictures first, then every reference, whatever the mix.
  // A job whose only pictures are references is a picture job (validate_h3_job says so); run_h3 must say the same: it once did not, and ran it
  // as a staged one, handing the raw pixel file to the pipeline for a latent.
  struct Case {
    const char* name;
    bool first;
    bool last;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> references;  // (width, height)
  };
  const std::vector<Case> cases = {Case{"refs_only", false, false, {{64, 32}, {32, 32}}}, Case{"first_refs", true, false, {{48, 32}}},
                                   Case{"last_refs", false, true, {{32, 48}, {64, 64}, {96, 32}}}, Case{"first_last_refs", true, true, {{32, 32}}}};
  for (const Case& c : cases) {
    H3Rig rig = fasth3_picture_rig(std::string("h3_raw_refs_") + c.name);
    PictureScene scene = picture_scene(rig, 71, c.first, c.last);
    const std::vector<std::filesystem::path> references = add_reference_pictures(rig, scene, c.references);
    Fixture f(rig.config);
    const std::string id = "job-refs";
    (void)run_to_release(f, id, fasth3_pictures_spec(scene, references));
    if (const std::optional<Event> rejected = f.sink.find("job_rejected", id)) {
      zt::record_failure(__FILE__, __LINE__, std::string(c.name) + ": refused: " + rejected->reason);
    }
    if (const std::optional<Event> failed = f.sink.find("job_failed", id); failed && outcome_body(*failed) != nullptr) {
      zt::record_failure(__FILE__, __LINE__, std::string(c.name) + ": failed: " + outcome_body(*failed)->error);
    }
    ZT_REQUIRE_EQ(f.sink.count("job_completed", id), 1u);
    const H3PictureSeam& seam = *scene.seam;
    ZT_REQUIRE_EQ(seam.calls, 1);

    // what the stage was asked: the clip's pictures, then every reference with its index and its own size, each with the pixels of its file
    std::vector<h3::Anchor> anchors;
    std::vector<bool> is_reference;
    std::vector<std::int32_t> indices;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> sizes;
    std::vector<std::vector<std::uint8_t>> pixels;
    const auto clip = [&](const h3::Anchor anchor, const std::filesystem::path& file) {
      anchors.push_back(anchor);
      is_reference.push_back(false);
      indices.push_back(0);
      sizes.emplace_back(0u, 0u);  // a clip picture takes the job's size
      pixels.push_back(read_all(file));
    };
    if (c.first) clip(h3::Anchor::First, scene.first);
    if (c.last) clip(h3::Anchor::Last, scene.last);
    for (std::size_t i = 0; i < c.references.size(); ++i) {
      anchors.push_back(h3::Anchor::Frame);
      is_reference.push_back(true);
      indices.push_back(static_cast<std::int32_t>(i));
      sizes.push_back(c.references[i]);
      pixels.push_back(read_all(references[i]));
    }
    ZT_CHECK(seam.anchors_seen == anchors);
    ZT_CHECK(seam.reference_seen == is_reference);
    ZT_CHECK(seam.index_seen == indices);
    ZT_CHECK(seam.size_seen == sizes);
    ZT_REQUIRE_EQ(seam.rgb_seen.size(), pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) ZT_CHECK(seam.rgb_seen[i] == pixels[i]);

    // the receipt says the core made every one of them
    const json::Value done = outcome_of(f.sink, "job_completed", id);
    ZT_CHECK_EQ(whole_number(done, {"result", "core_pictures", "pictures"}), static_cast<std::uint64_t>(pixels.size()));
    ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "component_routes", "picture_encode"}), std::string("native"));
    const json::Value* rows = zt::rig::at_path(done, {"result", "core_pictures", "picture_tokens"});
    ZT_CHECK(rows != nullptr && rows->is_array() && rows->as_array().size() == pixels.size());
  }
}

ZT_TEST(ipc_engine, a_job_with_raw_reference_pictures_is_refused_at_the_door_for_what_the_picture_stage_would_not_take) {
  H3Rig rig = fasth3_picture_rig("h3_raw_refs_refusals");
  PictureScene scene = picture_scene(rig, 73, true, true);
  const std::vector<std::filesystem::path> references = add_reference_pictures(rig, scene, {{64, 32}, {32, 32}});
  const std::filesystem::path staged_latent = rig.root / "staging" / "reference_image_0_latent.safetensors";  // a staged reference latent, as the older route names it
  zt::write_file(staged_latent, std::vector<std::uint8_t>(16, 0));
  const auto named = [](const std::filesystem::path& path) {
    PayloadRef ref;
    ref.path = path.string();
    return std::optional<PayloadRef>(std::move(ref));
  };
  // a pixel file under whatever name, with whatever bytes
  const auto pixel_file = [&](const char* name, std::size_t bytes) {
    const std::filesystem::path file = rig.root / "staging" / name;
    zt::write_file(file, std::vector<std::uint8_t>(bytes, 7));
    PayloadRef ref;
    ref.path = file.string();
    return ref;
  };
  // a prompt for references alone: no clip picture, then the references' placeholders
  const auto refs_only = [&](const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes, const std::vector<std::int32_t>& indices = {}) {
    PictureScene alone;
    alone.seam = scene.seam;
    alone.ids = {32, 19300, 11321};
    const std::vector<std::filesystem::path> files = add_reference_pictures(rig, alone, sizes, indices);
    return fasth3_pictures_spec(alone, files);
  };
  Fixture f(rig.config);
  int case_no = 0;
  const auto refused = [&](const char* what, GenerateSpec spec, const char* reason_part) {
    const std::string id = "job-r" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !rejected || !contains(rejected->reason, reason_part)) {
      const std::optional<Event> failed = f.sink.find("job_failed", id);
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + reason_part + "\"; got events " + std::to_string(names.size()) +
                                                 " and reason \"" + (rejected ? rejected->reason : std::string("<none>")) + "\"" +
                                                 (failed && outcome_body(*failed) ? ", failure \"" + outcome_body(*failed)->error + "\"" : std::string()));
    }
  };
  const auto with_ids = [&](std::vector<std::int32_t> ids) {
    GenerateSpec spec = fasth3_pictures_spec(scene, references);
    spec.text_token_ids = ids_ref(ids);
    return spec;
  };

  // the two representations of a reference never ride one job
  refused("a raw reference beside a staged reference latent", [&] {
            GenerateSpec spec = fasth3_pictures_spec(scene, references);
            spec.image_refs.push_back(*named(staged_latent));
            return spec;
          }(),
          "sends every reference as pixels, not as a staged latent");
  refused("a raw reference with the staged text instead of the ids", [&] {
            GenerateSpec spec = fasth3_pictures_spec(scene, references);
            spec.text_token_ids.reset();
            spec.text_hidden_states = named(rig.root / "staging" / "text_hidden_states.safetensors");
            return spec;
          }(),
          "need text_token_ids");
  refused("a raw reference with a staged keyframe latent", [&] {
            GenerateSpec spec = fasth3_pictures_spec(scene, references);
            spec.first_frame_latent = named(staged_latent);
            return spec;
          }(),
          "stages no noise or keyframe latents");
  refused("ten references", refs_only(std::vector<std::pair<std::uint32_t, std::uint32_t>>(10, {32, 32})), "at most 9");

  // the prompt holds one placeholder, between its markers, for every picture: a reference's too
  const std::size_t last_reference_pad = scene.ids.size() - 3 - 2;  // ... start, pad, end, then the trailing three rows
  ZT_CHECK_EQ(scene.ids[last_reference_pad], kPicturePad);
  {
    std::vector<std::int32_t> ids = scene.ids;
    ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(last_reference_pad));
    refused("a reference with no placeholder in the prompt", with_ids(ids), "the prompt does not fit its pictures");
  }
  {
    std::vector<std::int32_t> ids = scene.ids;
    ZT_CHECK_EQ(ids[last_reference_pad - 1], kPictureStart);
    ids[last_reference_pad - 1] = 5;
    refused("a reference's placeholder outside its markers", with_ids(ids), "the prompt does not fit its pictures");
  }

  // a raw reference's name says its index and its size, as the picture stage reads them
  {
    GenerateSpec spec = refs_only({{32, 32}});
    spec.image_refs = {pixel_file("ref0_32x32.rgb", 32 * 32 * 3)};
    refused("a pixel file whose name is not a reference picture's", spec, "must be named reference_<index>_<width>x<height>.rgb");
  }
  {
    GenerateSpec spec = refs_only({{32, 32}});
    spec.image_refs = {pixel_file("reference_0_33x32.rgb", 33 * 32 * 3)};
    refused("a reference whose size is not on the picture cell", spec, "must carry a positive 16-aligned size");
  }
  {
    GenerateSpec spec = refs_only({{16, 16}});
    spec.image_refs = {pixel_file("reference_0_16x16.rgb", 16 * 16 * 3)};
    refused("a reference smaller than the engine's snap", spec, "snapped to a multiple of 32 pixels");
  }
  refused("references whose indices do not count from 0 in the order sent", refs_only({{32, 32}, {48, 32}}, {1, 0}), "counts its index from 0 in the order sent");
  ZT_CHECK_EQ(scene.seam->calls, 0);  // every refusal was at the door: the stage was never asked
  ZT_CHECK(!f.engine.busy());

  // a reference file of the wrong size fails by name, with the size it should have, before the stage is asked
  {
    GenerateSpec spec = refs_only({{96, 48}});  // a file no other job here names
    const std::filesystem::path file(spec.image_refs.front().path);
    zt::write_file(file, std::vector<std::uint8_t>(100, 3));
    (void)run_to_release(f, "job-size", std::move(spec));
    ZT_CHECK_EQ(f.sink.count("job_completed", "job-size"), 0u);
    const std::optional<Event> failed = f.sink.find("job_failed", "job-size");
    ZT_REQUIRE(failed.has_value());
    ZT_REQUIRE(outcome_body(*failed) != nullptr);
    ZT_CHECK(contains(outcome_body(*failed)->error, "reference picture 'reference_0_96x48.rgb'"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "has the wrong size"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "13824 bytes"));
  }
  ZT_CHECK_EQ(scene.seam->calls, 0);
  ZT_CHECK(!f.engine.busy());

  // the job itself, unedited, is let in
  (void)run_to_release(f, "job-ok", fasth3_pictures_spec(scene, references));
  ZT_CHECK_EQ(f.sink.count("job_rejected", "job-ok"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-ok"), 1u);
  ZT_CHECK_EQ(scene.seam->calls, 1);
}

ZT_TEST(ipc_engine, a_job_whose_prompt_does_not_fit_the_encoder_once_its_reference_pictures_are_shown_is_refused_at_the_door) {
  H3Rig rig = fasth3_picture_rig("h3_raw_refs_window");
  // A prompt of 1900 ids in all, one of them a placeholder for each picture. A 32 x 64 reference is shown as 72 rows (the engine's resize takes a
  // small picture up to its floor), so that prompt fits the encoder's 2048 with it; a 512 x 512 reference is 256 rows, and does not.
  struct Prompt {
    PictureScene scene;
    std::vector<std::filesystem::path> references;
  };
  const auto prompt_of = [&](std::uint64_t seed, bool first, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& sizes, std::size_t filler) {
    Prompt out;
    out.scene = plain_prompt(rig, seed, first, filler);
    out.references = add_reference_pictures(rig, out.scene, sizes);
    return out;
  };
  const Prompt fits = prompt_of(74, false, {{32, 64}}, 1892);
  Fixture f(rig.config);  // built over the first scene's seam: the one job let in below is asked of it, the refused ones never are
  std::shared_ptr<H3PictureSeam> seam = fits.scene.seam;
  (void)run_to_release(f, "job-fits", fasth3_pictures_spec(fits.scene, fits.references));
  if (const std::optional<Event> rejected = f.sink.find("job_rejected", "job-fits")) zt::record_failure(__FILE__, __LINE__, "under the window, refused: " + rejected->reason);
  if (const std::optional<Event> failed = f.sink.find("job_failed", "job-fits"); failed && outcome_body(*failed) != nullptr) {
    zt::record_failure(__FILE__, __LINE__, "under the window, failed: " + outcome_body(*failed)->error);
  }
  ZT_REQUIRE_EQ(f.sink.count("job_completed", "job-fits"), 1u);
  ZT_CHECK_EQ(seam->calls, 1);
  ZT_REQUIRE_EQ(fits.scene.ids.size(), 1900u);

  int case_no = 0;
  const auto refused = [&](const Prompt& over, const char* tokens) {
    const std::string id = "job-over" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, fasth3_pictures_spec(over.scene, over.references));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    const std::optional<Event> failed = f.sink.find("job_failed", id);
    const std::string reason = rejected ? rejected->reason : std::string("<none>");
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !contains(reason, "the prompt does not fit its pictures") ||
        !contains(reason, std::string("the prompt is ") + tokens + " tokens") || !contains(reason, "the core's encoder takes 2048")) {
      zt::record_failure(__FILE__, __LINE__, "expected a refusal naming " + std::string(tokens) + " tokens over the encoder's window; got events " + std::to_string(names.size()) +
                                                 " and reason \"" + reason + "\"" +
                                                 (failed && outcome_body(*failed) ? ", failure \"" + outcome_body(*failed)->error + "\"" : std::string()));
    }
  };
  refused(prompt_of(75, false, {{512, 512}}, 1892), "2155");  // references alone
  refused(prompt_of(76, true, {{512, 512}}, 1887), "2213");   // a first picture beside the reference: 1895 ids, 63 and 255 rows for the two pictures
  ZT_CHECK_EQ(seam->calls, 1);                                // neither reached a stage
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, an_h3_job_from_pictures_is_refused_for_what_the_picture_stage_does_not_define) {
  H3Rig rig = h3_rig("h3_pictures_refusals");
  PictureScene scene = picture_scene(rig, 63, true, true);
  const h3::StagedFiles staged = h3_stage(rig, 63);
  Fixture f(rig.config);
  int case_no = 0;
  const auto refused = [&](const char* what, const std::function<void(GenerateSpec&)>& edit, const char* reason_part) {
    GenerateSpec spec = h3_pictures_spec(scene, 2);
    edit(spec);
    const std::string id = "job-r" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !rejected || !contains(rejected->reason, reason_part)) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + reason_part + "\"; got events " + std::to_string(names.size()) +
                                                 " and reason \"" + (rejected ? rejected->reason : std::string("<none>")) + "\"");
    }
  };
  refused("pictures with no ids", [](GenerateSpec& s) { s.text_token_ids.reset(); }, "need text_token_ids");
  refused("a picture as inline bytes", [](GenerateSpec& s) { s.first_picture_rgb = PayloadRef{std::vector<std::uint8_t>(32 * 32 * 3, 1), std::nullopt, {}}; },
          "must name the raw pixel file by path");
  refused("a picture as a path and bytes", [&](GenerateSpec& s) {
            s.last_picture_rgb = PayloadRef{std::vector<std::uint8_t>(4, 1), std::nullopt, scene.last.string()};
          },
          "must name the raw pixel file by path");
  refused("the staged noise tape beside the pixels", [&](GenerateSpec& s) { s.initial_video_noise = PayloadRef{std::nullopt, std::nullopt, staged.video_noise.string()}; },
          "stages no noise or keyframe latents");
  refused("the staged audio noise beside the pixels", [&](GenerateSpec& s) { s.initial_audio_noise = PayloadRef{std::nullopt, std::nullopt, staged.audio_noise.string()}; },
          "stages no noise or keyframe latents");
  refused("a staged keyframe latent beside the pixels", [&](GenerateSpec& s) { s.first_frame_latent = PayloadRef{std::nullopt, std::nullopt, staged.first_frame_latent.string()}; },
          "stages no noise or keyframe latents");
  refused("the staged text beside the ids", [&](GenerateSpec& s) { s.text_hidden_states = PayloadRef{std::nullopt, std::nullopt, staged.text_hidden_states.string()}; },
          "a job names its text once");
  refused("a last picture record without its pixels", [](GenerateSpec& s) { s.last_picture_rgb.reset(); }, "image_end has no last_picture_rgb");
  refused("a first picture record without its pixels", [](GenerateSpec& s) { s.first_picture_rgb.reset(); }, "image_start has no first_picture_rgb");
  refused("a size that is not a multiple of 16", [](GenerateSpec& s) { s.width = 56; }, "multiple of 16");
  refused("a prompt that has a placeholder fewer than its pictures", [&](GenerateSpec& s) {
            std::vector<std::int32_t> ids = scene.ids;
            ids.erase(std::find(ids.begin(), ids.end(), kPicturePad));
            s.text_token_ids = ids_ref(ids);
          },
          "does not fit its pictures");
  refused("a placeholder outside its markers", [&](GenerateSpec& s) {
            std::vector<std::int32_t> ids = scene.ids;
            std::replace(ids.begin(), ids.end(), kPictureStart, std::int32_t{5});
            s.text_token_ids = ids_ref(ids);
          },
          "does not fit its pictures");
  ZT_CHECK_EQ(scene.seam->calls, 0);  // every refusal was at the door: the stage was never asked
  ZT_CHECK(!f.engine.busy());

  // the job itself, unedited, is let in
  (void)run_to_release(f, "job-ok", h3_pictures_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_rejected", "job-ok"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-ok"), 1u);
  ZT_CHECK_EQ(scene.seam->calls, 1);
}

ZT_TEST(ipc_engine, an_h3_job_from_pictures_fails_by_name_when_a_file_or_the_stage_does_and_the_engine_carries_on) {
  H3Rig rig = h3_rig("h3_pictures_fail");
  PictureScene scene = picture_scene(rig, 65, true, true);
  Fixture f(rig.config);
  const std::vector<std::uint8_t> good_picture(32 * 32 * 3, 5);
  const auto put_right = [&] {
    zt::write_file(scene.first, good_picture);
    zt::write_file(scene.last, good_picture);
  };
  // a pixel file of the wrong size is named, with the size it should have, before the stage is asked
  zt::write_file(scene.first, std::vector<std::uint8_t>(100, 3));
  (void)run_to_release(f, "job-size", h3_pictures_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-size"), 0u);
  {
    const std::optional<Event> failed = f.sink.find("job_failed", "job-size");
    ZT_REQUIRE(failed.has_value());
    ZT_REQUIRE(outcome_body(*failed) != nullptr);
    ZT_CHECK(contains(outcome_body(*failed)->error, "first_picture_rgb"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "has the wrong size"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "3072 bytes"));
  }
  ZT_CHECK_EQ(scene.seam->calls, 0);
  // a missing one likewise
  put_right();
  std::error_code ignored;
  std::filesystem::remove(scene.last, ignored);
  (void)run_to_release(f, "job-missing", h3_pictures_spec(scene, 2));
  {
    const std::optional<Event> failed = f.sink.find("job_failed", "job-missing");
    ZT_REQUIRE(failed.has_value());
    ZT_CHECK(contains(outcome_body(*failed)->error, "last_picture_rgb"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "cannot be read"));
  }
  ZT_CHECK_EQ(scene.seam->calls, 0);

  // the stage failing is named as the stage's own, whatever model it was in, and leaves no latent behind
  put_right();
  scene.seam->fail = true;
  (void)run_to_release(f, "job-f", h3_pictures_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-f"), 0u);
  {
    const std::optional<Event> failed = f.sink.find("job_failed", "job-f");
    ZT_REQUIRE(failed.has_value());
    ZT_CHECK(contains(outcome_body(*failed)->error, "the picture stage (the core's own) failed"));
    ZT_CHECK(contains(outcome_body(*failed)->error, "layer 5 'attn.qkv'"));
  }
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  // the engine is as good as new
  scene.seam->fail = false;
  (void)run_to_release(f, "job-after", h3_pictures_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-after"), 1u);
  // and a video VAE the manifest names but the store lacks is refused by name before the stage is asked
  std::filesystem::remove(rig.root / "checkpoints" / "minimax_h3" / "minimax_h3_video_vae_int8_convrot.safetensors", ignored);
  const int calls_before = scene.seam->calls;
  (void)run_to_release(f, "job-novae", h3_pictures_spec(scene, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-novae"), 0u);
  {
    const std::optional<Event> failed = f.sink.find("job_failed", "job-novae");
    ZT_REQUIRE(failed.has_value());
    ZT_CHECK(contains(outcome_body(*failed)->error, "video_vae"));
  }
  ZT_CHECK_EQ(scene.seam->calls, calls_before);
}

ZT_TEST(ipc_engine, an_h3_job_is_cancelled_while_the_core_makes_its_pictures_and_leaves_no_latent_behind) {
  H3Rig rig = h3_rig("h3_pictures_cancel");
  PictureScene scene = picture_scene(rig, 66, true, true);
  scene.seam->wait_for_cancel = true;
  Fixture f(rig.config);
  f.engine.submit(1, "job-c", h3_pictures_spec(scene, 400));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-c", kLong));  // the phase "picture_encode" is out: the stage is running
  const auto limit = std::chrono::steady_clock::now() + kLong;
  while (true) {
    {
      std::lock_guard<std::mutex> lock(scene.seam->mutex);
      if (scene.seam->calls > 0) break;
    }
    if (std::chrono::steady_clock::now() > limit) break;
    std::this_thread::sleep_for(2ms);
  }
  f.engine.cancel(1, "job-c", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-c"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-c"), 0u);
  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-c");
  ZT_REQUIRE(cancelled.has_value());
  ZT_REQUIRE(outcome_body(*cancelled) != nullptr);
  ZT_CHECK(!outcome_body(*cancelled)->output_video_latent.has_value());
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  // not one denoise step ran: the cancel was seen inside the stage
  bool denoised = false;
  for (const Collector::Item& item : f.sink.snapshot()) {
    if (item.event.job_id != "job-c") continue;
    if (const auto* progress = std::get_if<StepProgress>(&item.event.body)) denoised = denoised || progress->step_time_s.has_value();
  }
  ZT_CHECK(!denoised);
}

ZT_TEST(ipc_engine, fasth3_is_advertised_with_its_vsa_attention_and_only_with_it) {
  {
    Fixture f(fasth3_rig("fh3_caps").config);
    const Capabilities caps = f.engine.capabilities();
    ZT_REQUIRE(find_capability(caps, "model.h3_fasth3_omni").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.h3_fasth3_omni")), std::string("build_verified"));
    ZT_REQUIRE(find_capability(caps, "attention.h3_fasth3_omni").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "attention.h3_fasth3_omni")), std::string("auto,vsa"));  // the family's one mode
    ZT_CHECK_EQ(f.engine.resolve_family("h3_fasth3_omni"), std::string("h3_fasth3_omni"));
    ZT_CHECK_EQ(f.engine.resolve_family("FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot"), std::string("h3_fasth3_omni"));
    ZT_REQUIRE(find_capability(caps, "model.h3_fasth3_omni_w4a8").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "model.h3_fasth3_omni_w4a8")), std::string("build_verified"));
    ZT_REQUIRE(find_capability(caps, "attention.h3_fasth3_omni_w4a8").has_value());
    ZT_CHECK_EQ(std::string(*find_capability(caps, "attention.h3_fasth3_omni_w4a8")), std::string("auto,vsa"));
    ZT_CHECK_EQ(f.engine.resolve_family("h3_fasth3_omni_w4a8"), std::string("h3_fasth3_omni_w4a8"));
    ZT_CHECK_EQ(f.engine.resolve_family("FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed"), std::string("h3_fasth3_omni_w4a8"));
  }
  {
    // a core without the module does not carry the family (its one attention is VSA): no model, no attention, and a job for it is refused
    // by what the core lacks, never run on another attention
    H3Rig rig = fasth3_rig("fh3_caps_bare", false);
    Fixture f(rig.config);
    const Capabilities caps = f.engine.capabilities();
    ZT_CHECK(!find_capability(caps, "model.h3_fasth3_omni").has_value());
    ZT_CHECK(!find_capability(caps, "attention.h3_fasth3_omni").has_value());
    const h3::StagedFiles files = h3_stage(rig, 3);
    for (const char* mode : {"vsa", "auto", ""}) {
      const std::string id = std::string("job-bare-") + (*mode == '\0' ? "unset" : mode);
      const std::vector<std::string> names = run_to_release(f, id, h3_spec(files, 8, mode, "h3_fasth3_omni"));
      ZT_CHECK_EQ(names, (std::vector<std::string>{"job_rejected", "job_released"}));
      const std::optional<Event> rejected = f.sink.find("job_rejected", id);
      ZT_REQUIRE(rejected.has_value());
      ZT_CHECK(contains(rejected->reason, "no VSA attention module"));
    }
  }
}

ZT_TEST(ipc_engine, a_fasth3_job_runs_vsa_on_the_manifests_grid_max_t_and_the_receipt_says_so) {
  H3Rig rig = fasth3_rig("fh3_run");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 11);
  const std::uint32_t blocks = rig.model->dims.blocks;

  // 'vsa' by name, `auto` (the family declares no dense mode, so it is VSA) and nothing named at all (the gateway's default) run the same
  for (const char* mode : {"vsa", "auto", ""}) {
    const std::string id = std::string("job-fh3-") + (*mode == '\0' ? "unset" : mode);
    (void)run_to_release(f, id, h3_spec(files, 8, mode, "h3_fasth3_omni"));
    ZT_CHECK_EQ(f.sink.count("job_rejected", id), 0u);
    ZT_CHECK_EQ(f.sink.count("job_failed", id), 0u);
    ZT_REQUIRE_EQ(f.sink.count("job_completed", id), 1u);
    const json::Value done = outcome_of(f.sink, "job_completed", id);
    const auto text = [&](std::initializer_list<std::string_view> keys) { return zt::rig::string_at(done, keys); };
    ZT_CHECK_EQ(text({"result", "family"}), std::string("h3_fasth3_omni"));
    ZT_CHECK_EQ(text({"result", "workload"}), std::string("pdd_shifted_flow_8_steps_euler"));
    ZT_CHECK_EQ(whole_number(done, {"result", "steps"}), 8u);
    ZT_CHECK_EQ(text({"result", "attention", "requested"}), std::string(*mode == '\0' ? "auto" : mode));
    ZT_CHECK_EQ(text({"result", "attention", "ran"}), std::string("vsa"));
    ZT_CHECK_EQ(text({"result", "attention", "kernel"}), std::string("vsa"));
    ZT_CHECK_EQ(text({"result", "component_routes", "transformer"}), std::string("native"));
    ZT_CHECK_EQ(text({"result", "component_routes", "veda_predictor"}), std::string("not_used"));  // the family has no predictor
    // the kernel ids the exit gate reads name the family's attention path
    const json::Value* kernels = zt::rig::at_path(done, {"result", "kernel_ids"});
    ZT_REQUIRE(kernels != nullptr && kernels->is_array());
    std::vector<std::string> kernel_ids;
    for (const json::Value& kernel : kernels->as_array()) kernel_ids.push_back(kernel.as_string());
    ZT_CHECK(std::find(kernel_ids.begin(), kernel_ids.end(), "mock.vsa") != kernel_ids.end());
    // the schedule's first sigma is the grid_max_t the run scaled by; the synthetic model has no PDD heads, so no plans
    const json::Value* grid = zt::rig::at_path(done, {"result", "grid_max_t"});
    ZT_REQUIRE(grid != nullptr && grid->is_number());
    ZT_CHECK_EQ(grid->as_number().f64, 0.999);
    ZT_CHECK(zt::rig::at_path(done, {"result", "pdd_plans"}) == nullptr);
    // VSA has no tau schedule; its own account of the job is the report: a layer of it for every block of every step
    ZT_CHECK(zt::rig::at_path(done, {"result", "attention", "tau_start"}) == nullptr);
    ZT_CHECK_EQ(whole_number(done, {"result", "attention", "sparse", "layers"}), static_cast<std::uint64_t>(8u * blocks));
    ZT_CHECK_EQ(whole_number(done, {"result", "attention", "sparse", "tile"}), 128u);
    // `auto` says that it is VSA because the family declares nothing else; a name says nothing of the kind
    const json::Value* reason = zt::rig::at_path(done, {"result", "attention", "auto_reason"});
    if (std::string(mode) == "vsa") {
      ZT_CHECK(reason == nullptr);
    } else {
      ZT_REQUIRE(reason != nullptr && reason->is_string());
      ZT_CHECK(contains(reason->as_string(), "declares only the sparse attention mode 'vsa'"));
    }
    ZT_CHECK(std::filesystem::is_regular_file(rig.root / "staging" / "video_latent.safetensors"));
  }
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, a_fasth3_job_is_refused_for_what_its_family_does_not_define) {
  H3Rig rig = fasth3_rig("fh3_refusals");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 12);
  int case_no = 0;
  const auto refused = [&](const char* what, const std::function<void(GenerateSpec&)>& edit, const char* reason_part) {
    GenerateSpec spec = h3_spec(files, 8, "vsa", "h3_fasth3_omni");
    edit(spec);
    const std::string id = "job-f" + std::to_string(++case_no);
    const std::vector<std::string> names = run_to_release(f, id, std::move(spec));
    const std::optional<Event> rejected = f.sink.find("job_rejected", id);
    if (names != std::vector<std::string>{"job_rejected", "job_released"} || !rejected || !contains(rejected->reason, reason_part)) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + reason_part +
                                                 "\"; got events " + std::to_string(names.size()) + " and reason \"" +
                                                 (rejected ? rejected->reason : std::string("<none>")) + "\"");
    }
  };
  // the family's modes are the manifest's: its dense routes and the other family's sparse one are not among them
  refused("flash", [](GenerateSpec& s) { s.attention_mode = "flash"; }, "not one of this family's modes (vsa)");
  refused("sdpa", [](GenerateSpec& s) { s.attention_mode = "sdpa"; }, "not one of this family's modes (vsa)");
  refused("veda", [](GenerateSpec& s) { s.attention_mode = "veda"; }, "not one of this family's modes (vsa)");
  refused("a sparsity setting", [](GenerateSpec& s) { s.attention_sparsity = 0.5F; }, "takes no sparsity setting");
  // the PDD heads were distilled for eight steps and no other count
  for (const std::uint32_t steps : {1u, 4u, 5u, 9u, 16u}) {
    const std::string label = "steps " + std::to_string(steps);
    refused(label.c_str(), [steps](GenerateSpec& s) { s.steps = steps; }, "distilled for exactly 8 steps");
  }
  refused("a guide scale", [](GenerateSpec& s) { s.cfg = 4.0; }, "cfg must be 1.0");
  refused("no staged text", [](GenerateSpec& s) { s.text_hidden_states.reset(); }, "an h3_fasth3_omni job runs the native pipeline");
  ZT_CHECK(!f.engine.busy());

  // the schedule's own count, spelled out or left at 0, runs
  for (const std::uint32_t steps : {0u, 8u}) {
    const std::string id = "job-ok" + std::to_string(steps);
    (void)run_to_release(f, id, h3_spec(files, steps, "vsa", "h3_fasth3_omni"));
    ZT_CHECK_EQ(f.sink.count("job_rejected", id), 0u);
    ZT_CHECK_EQ(f.sink.count("job_completed", id), 1u);
    ZT_CHECK_EQ(whole_number(outcome_of(f.sink, "job_completed", id), {"result", "steps"}), 8u);
  }
}

ZT_TEST(ipc_engine, an_h3_job_whose_staged_file_is_missing_or_wrong_fails_by_name_and_the_next_job_runs) {
  H3Rig rig = h3_rig("h3_failures");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 8);

  // a staged file that is not there
  GenerateSpec gone = h3_spec(files, 2);
  gone.initial_audio_noise = PayloadRef{std::nullopt, std::nullopt, (rig.root / "staging" / "gone.safetensors").string()};
  const std::vector<std::string> a = run_to_release(f, "job-gone", std::move(gone));
  ZT_CHECK_EQ(a.front(), std::string("job_started"));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-gone"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-gone"), 0u);
  const std::optional<Event> failed = f.sink.find("job_failed", "job-gone");
  ZT_REQUIRE(failed.has_value());
  const JobOutcome* o = outcome_body(*failed);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(contains(o->error, "audio noise"));
  ZT_CHECK(!f.engine.busy());

  // a staged tape that belongs to another request: the job says 22 frames, the tape was drawn for 39
  const h3::ref::Scene longer = h3::ref::make_scene(h3::ref::small_model(), 9, true, true, 12, 2, 2, 70);
  const h3::StagedFiles other = h3::ref::stage_scene(rig.root / "staging_39", longer);
  const std::vector<std::string> b = run_to_release(f, "job-other", h3_spec(other, 2));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-other"), 1u);
  const std::optional<Event> mismatch = f.sink.find("job_failed", "job-other");
  ZT_REQUIRE(mismatch.has_value());
  ZT_CHECK(contains(outcome_body(*mismatch)->error, "12 latent frames; a 22 frame job has 7"));
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging_39" / "video_latent.safetensors"));

  // a transformer file that is not under the checkpoint root
  {
    H3Rig bare = h3_rig("h3_no_checkpoint");
    std::filesystem::remove(bare.config.checkpoint_root / "MiniMax-H3-FL2VA_int8_convrot.safetensors");
    Fixture g(bare.config);
    const h3::StagedFiles staged = h3_stage(bare, 10);
    (void)run_to_release(g, "job-nockpt", h3_spec(staged, 2));
    ZT_CHECK_EQ(g.sink.count("job_failed", "job-nockpt"), 1u);
    const std::optional<Event> missing = g.sink.find("job_failed", "job-nockpt");
    ZT_REQUIRE(missing.has_value());
    ZT_CHECK(contains(outcome_body(*missing)->error, "transformer"));
  }

  // the engine is as good as new
  (void)run_to_release(f, "job-after", h3_spec(files, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-after"), 1u);
}

ZT_TEST(ipc_engine, an_h3_job_is_cancelled_between_steps_and_leaves_no_latent_behind) {
  H3Rig rig = h3_rig("h3_cancel");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 11);
  f.engine.submit(1, "job-c", h3_spec(files, 400));  // seconds of work on the mock, far longer than the cancel takes
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-c", kLong));
  f.engine.cancel(1, "job-c", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-c"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-c"), 0u);
  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-c");
  ZT_REQUIRE(cancelled.has_value());
  const JobOutcome* o = outcome_body(*cancelled);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(o->cancel_latency_ms >= 0.0);
  ZT_CHECK(o->cancel_latency_ms < 5000.0);  // seen within about one block, never after the whole run
  ZT_CHECK(!o->output_video_latent.has_value() && !o->output_audio_latent.has_value());
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "video_latent.safetensors"));
  ZT_CHECK(!std::filesystem::exists(rig.root / "staging" / "audio_latent.safetensors"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK(f.sink.count("step_progress", "job-c") < 400u);
}

ZT_TEST(ipc_engine, a_value_out_of_range_is_refused_with_the_reason) {
  EngineConfig config = zt::rig::engine_config();
  config.max_steps = 10;
  config.max_frames = 20;
  config.max_dimension = 1024;
  config.max_text_bytes = 16;
  Fixture f(std::move(config));

  struct Case {
    std::string id;
    GenerateSpec spec;
    std::string expect;
  };
  std::vector<Case> cases;
  const auto add = [&](std::string id, auto&& edit, std::string expect) {
    GenerateSpec spec = zt::rig::generate_spec("mock", 2, 1);
    spec.width = 512;
    spec.height = 512;
    spec.frames = 9;
    spec.prompt = "short";
    edit(spec);
    cases.push_back(Case{std::move(id), std::move(spec), std::move(expect)});
  };
  add("c-steps", [](GenerateSpec& s) { s.steps = 11; }, "steps 11 is above the limit of 10");
  add("c-frames", [](GenerateSpec& s) { s.frames = 21; }, "frames 21 is above the limit of 20");
  add("c-width", [](GenerateSpec& s) { s.width = 2000; }, "is above the limit of 1024");
  add("c-height", [](GenerateSpec& s) { s.height = 2000; }, "is above the limit of 1024");
  add("c-prompt", [](GenerateSpec& s) { s.prompt = std::string(17, 'x'); }, "longer than 16 bytes");
  add("c-negative", [](GenerateSpec& s) { s.negative_prompt = std::string(17, 'x'); }, "longer than 16 bytes");
  add("c-cfg", [](GenerateSpec& s) { s.cfg = 101.0; }, "cfg must be");
  add("c-cfg-nan", [](GenerateSpec& s) { s.cfg = std::nan(""); }, "cfg must be");
  add("c-denoise", [](GenerateSpec& s) { s.denoising_strength = 1.5; }, "denoising_strength must be");
  add("c-model", [](GenerateSpec& s) { s.model_id.clear(); }, "model_id is required");

  for (Case& c : cases) {
    f.engine.submit(1, c.id, std::move(c.spec));
    ZT_REQUIRE(f.sink.wait_for("job_released", c.id, kLong));
    const std::optional<Event> rejected = f.sink.find("job_rejected", c.id);
    ZT_REQUIRE(rejected.has_value());
    const JobOutcome* o = outcome_body(*rejected);
    ZT_REQUIRE(o != nullptr);
    if (!contains(o->error, c.expect)) {
      zt::record_failure(__FILE__, __LINE__, "case " + c.id + ": expected '" + c.expect + "' in '" + o->error + "'");
    }
    ZT_CHECK_EQ(f.sink.names(c.id), (std::vector<std::string>{"job_rejected", "job_released"}));
  }
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, one_job_runs_at_a_time_and_the_second_is_refused_naming_the_first) {
  Fixture f(zt::rig::engine_config(30ms));
  f.engine.submit(1, "job-a", zt::rig::generate_spec("mock", 1000, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  ZT_CHECK(f.engine.busy());
  ZT_CHECK_EQ(f.engine.active_job(), std::string("job-a"));

  f.engine.submit(2, "job-b", zt::rig::generate_spec("mock", 1, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-b", kLong));
  ZT_CHECK_EQ(f.sink.names("job-b"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-b");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "job-a"));
  // The refusal went to the session that asked, and the running job is untouched.
  for (const Collector::Item& item : f.sink.snapshot()) {
    if (item.event.job_id == "job-b") ZT_CHECK_EQ(item.owner, 2u);
    if (item.event.job_id == "job-a") ZT_CHECK_EQ(item.owner, 1u);
  }
  ZT_CHECK(f.engine.busy());

  f.engine.cancel(1, "job-a", "make room");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-a", kLong));
  ZT_CHECK(f.engine.wait_idle(kLong));
  const std::vector<std::string> after = run_to_release(f, "job-c", zt::rig::generate_spec("mock", 1, 1), 2);
  ZT_CHECK_EQ(after.back(), std::string("job_released"));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 1u);
}

// ---------------------------------------------------------------------------------------------- cancel

ZT_TEST(ipc_engine, a_cancel_is_acknowledged_and_ends_the_job_between_steps) {
  Fixture f(zt::rig::engine_config(40ms));
  f.engine.submit(1, "job-c", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-c", kLong));
  f.engine.cancel(1, "job-c", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));

  const std::vector<std::string> names = f.sink.names("job-c");
  const auto position = [&](const std::string& name) {
    return std::find(names.begin(), names.end(), name) - names.begin();
  };
  ZT_CHECK(position("cancel_ack") < position("job_cancelled"));
  ZT_CHECK(position("job_cancelled") < position("job_released"));
  ZT_CHECK_EQ(names.back(), std::string("job_released"));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-c"), 0u);
  ZT_CHECK(f.sink.count("step_progress", "job-c") < 500u);

  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-c");
  ZT_REQUIRE(cancelled.has_value());
  const JobOutcome* o = outcome_body(*cancelled);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(o->cancel_latency_ms >= 0.0);
  ZT_CHECK(o->cancel_latency_ms < 1000.0);  // the pause after a step is interrupted, not waited out
  const json::Value body = zt::rig::event_json(*cancelled);
  ZT_CHECK_EQ(zt::rig::string_at(body, {"reason"}), std::string("operator"));

  const json::Value ack = outcome_of(f.sink, "cancel_ack", "job-c");
  const json::Value* active = ack.find("active");
  ZT_REQUIRE(active != nullptr && active->is_bool());
  ZT_CHECK(active->as_bool());
  ZT_CHECK(f.engine.wait_idle(kLong));
}

ZT_TEST(ipc_engine, a_cancel_delay_holds_the_answer_back_and_is_counted_in_the_latency) {
  EngineConfig config = zt::rig::engine_config(40ms);
  config.cancel_delay = 150ms;
  Fixture f(std::move(config));
  f.engine.submit(1, "job-d", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-d", kLong));
  const auto asked = std::chrono::steady_clock::now();
  f.engine.cancel(1, "job-d", "operator");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-d", kLong));
  ZT_CHECK(std::chrono::steady_clock::now() - asked >= 150ms);  // not interruptible: the answer comes after the whole pause

  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-d");
  ZT_REQUIRE(cancelled.has_value());
  const JobOutcome* o = outcome_body(*cancelled);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(o->cancel_latency_ms >= 149.0);
  ZT_CHECK(f.engine.wait_idle(kLong));
}

ZT_TEST(ipc_engine, a_closed_engine_refuses_every_job_and_leaves_a_running_one_alone) {
  Fixture f(zt::rig::engine_config(30ms));
  f.engine.submit(1, "job-a", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  ZT_CHECK(!f.engine.closed());
  f.engine.close();
  ZT_CHECK(f.engine.closed());
  ZT_CHECK(f.engine.busy());  // closing does not touch the job that is running

  f.engine.submit(2, "job-b", zt::rig::generate_spec("mock", 1, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-b", kLong));
  ZT_CHECK_EQ(f.sink.names("job-b"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-b");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "stopping"));
  ZT_CHECK_EQ(f.engine.active_job(), std::string("job-a"));

  f.engine.cancel_all("test over");
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 1u);

  // Idle and closed: still refused, and nothing starts.
  f.engine.submit(2, "job-c", zt::rig::generate_spec("mock", 1, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-c", kLong));
  ZT_CHECK_EQ(f.sink.names("job-c"), (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, a_cancel_for_another_job_leaves_the_running_one_alone) {
  Fixture f(zt::rig::engine_config(20ms));
  f.engine.submit(1, "job-a", zt::rig::generate_spec("mock", 6, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  f.engine.cancel(1, "someone-else", "wrong id");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-a", kLong));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-a"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 0u);
  const json::Value ack = outcome_of(f.sink, "cancel_ack", "someone-else");
  const json::Value* active = ack.find("active");
  ZT_REQUIRE(active != nullptr && active->is_bool());
  ZT_CHECK(!active->as_bool());
}

ZT_TEST(ipc_engine, a_cancel_with_nothing_running_is_still_acknowledged) {
  Fixture f(zt::rig::engine_config());
  f.engine.cancel(3, "", "nothing to stop");
  ZT_CHECK_EQ(f.sink.count("cancel_ack"), 1u);
  const std::vector<Collector::Item> items = f.sink.snapshot();
  ZT_REQUIRE(items.size() == 1);
  ZT_CHECK_EQ(items.front().owner, 3u);
  ZT_CHECK(!f.engine.busy());
}

ZT_TEST(ipc_engine, a_cancel_without_a_job_id_stops_whatever_runs) {
  Fixture f(zt::rig::engine_config(30ms));
  f.engine.submit(1, "job-a", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  f.engine.cancel(1, "", "");
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-a", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 1u);
  const std::optional<Event> ack = f.sink.find("cancel_ack");
  ZT_REQUIRE(ack.has_value());
  ZT_CHECK_EQ(ack->job_id, std::string("job-a"));  // the ack names the job it stopped
}

ZT_TEST(ipc_engine, only_the_session_that_sent_a_job_loses_it_when_it_goes) {
  Fixture f(zt::rig::engine_config(30ms));
  f.engine.submit(5, "job-a", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  f.engine.owner_gone(6);  // somebody else's session
  std::this_thread::sleep_for(150ms);
  ZT_CHECK(f.engine.busy());
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 0u);
  f.engine.owner_gone(5);
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-a", kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 1u);
  const std::optional<Event> cancelled = f.sink.find("job_cancelled", "job-a");
  ZT_REQUIRE(cancelled.has_value());
  ZT_CHECK(contains(zt::rig::string_at(zt::rig::event_json(*cancelled), {"reason"}), "disconnected"));
}

ZT_TEST(ipc_engine, cancel_all_ends_a_running_job_and_wait_idle_sees_it_end) {
  Fixture f(zt::rig::engine_config(30ms));
  f.engine.submit(1, "job-a", zt::rig::generate_spec("mock", 500, 1));
  ZT_REQUIRE(f.sink.wait_for("step_progress", "job-a", kLong));
  ZT_CHECK(!f.engine.wait_idle(20ms));  // still running: the wait runs out
  f.engine.cancel_all("test over");
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK_EQ(f.sink.count("job_cancelled", "job-a"), 1u);
  ZT_CHECK_EQ(f.sink.names("job-a").back(), std::string("job_released"));
}

ZT_TEST(ipc_engine, destroying_the_engine_cancels_its_job_and_returns) {
  Collector sink;
  {
    JobEngine engine(zt::rig::engine_config(50ms), sink);
    ZT_REQUIRE_OK(engine.prepare());
    engine.submit(1, "job-a", zt::rig::generate_spec("mock", 1000, 1));
    ZT_REQUIRE(sink.wait_for("step_progress", "job-a", kLong));
  }
  ZT_CHECK_EQ(sink.count("job_cancelled", "job-a"), 1u);
  ZT_CHECK_EQ(sink.names("job-a").back(), std::string("job_released"));
}

// -------------------------------------------------------------------------------------------- settings

ZT_TEST(ipc_engine, settings_take_the_profile_set_this_core_runs) {
  Fixture f(zt::rig::engine_config());
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{4, ""}));
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{1, ""}));  // Z-820 O4: the image profile is a profile this core runs
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{2, ""}));
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{0, ""}));  // nothing asked for
  ZT_CHECK_ERR_MSG(f.engine.queue_settings(SettingsRequest{5, ""}), Errc::Unsupported, "not a profile this core runs");
  ZT_CHECK_ERR_MSG(f.engine.queue_settings(SettingsRequest{0, "sage"}), Errc::Unsupported, "attention");
}

ZT_TEST(ipc_engine, queued_settings_apply_to_the_next_job_only) {
  Fixture f(zt::rig::engine_config());
  ZT_REQUIRE_OK(f.engine.queue_settings(SettingsRequest{4, ""}));
  (void)run_to_release(f, "job-1", zt::rig::generate_spec("mock", 1, 1));
  (void)run_to_release(f, "job-2", zt::rig::generate_spec("mock", 1, 1));

  const json::Value started_1 = outcome_of(f.sink, "job_started", "job-1");
  const json::Value* applied = zt::rig::at_path(started_1, {"settings_applied", "memory_profile"});
  ZT_REQUIRE(applied != nullptr && applied->is_number());
  ZT_CHECK_EQ(applied->as_number().u64, 4u);
  const json::Value done_1 = outcome_of(f.sink, "job_completed", "job-1");
  ZT_CHECK(zt::rig::at_path(done_1, {"result", "settings_applied", "memory_profile"}) != nullptr);

  const json::Value started_2 = outcome_of(f.sink, "job_started", "job-2");
  ZT_CHECK(started_2.find("settings_applied") == nullptr);
  const json::Value done_2 = outcome_of(f.sink, "job_completed", "job-2");
  ZT_CHECK(zt::rig::at_path(done_2, {"result", "settings_applied"}) == nullptr);
}

// The resident bank's budget (SettingsCmd field 3) is a setting of its own: queued, it waits for the next job and rides in what that job reports; a
// budget of 0 asks for nothing and leaves a queued one alone.
ZT_TEST(ipc_engine, a_queued_resident_budget_applies_to_the_next_job_only_and_is_reported_with_the_profile) {
  Fixture f(zt::rig::engine_config());
  const Result<SettingsRequest> first = f.engine.queue_settings(SettingsRequest{0, "", 10500});
  ZT_REQUIRE_OK(first);
  ZT_CHECK_EQ(first->resident_budget_mb, 10500u);
  ZT_CHECK_EQ(first->memory_profile, 0u);
  // the profile asked for after it joins it; neither undoes the other, and an empty request changes nothing
  const Result<SettingsRequest> both = f.engine.queue_settings(SettingsRequest{4, "", 0});
  ZT_REQUIRE_OK(both);
  ZT_CHECK_EQ(both->memory_profile, 4u);
  ZT_CHECK_EQ(both->resident_budget_mb, 10500u);
  // a request this core refuses leaves what was queued as it was
  ZT_CHECK_ERR_MSG(f.engine.queue_settings(SettingsRequest{5, "", 2048}), Errc::Unsupported, "not a profile this core runs");
  (void)run_to_release(f, "job-1", zt::rig::generate_spec("mock", 1, 1));
  (void)run_to_release(f, "job-2", zt::rig::generate_spec("mock", 1, 1));

  const json::Value started_1 = outcome_of(f.sink, "job_started", "job-1");
  const json::Value* profile = zt::rig::at_path(started_1, {"settings_applied", "memory_profile"});
  ZT_REQUIRE(profile != nullptr && profile->is_number());
  ZT_CHECK_EQ(profile->as_number().u64, 4u);
  const json::Value* budget = zt::rig::at_path(started_1, {"settings_applied", "resident_budget_mb"});
  ZT_REQUIRE(budget != nullptr && budget->is_number());
  ZT_CHECK_EQ(budget->as_number().u64, 10500u);
  const json::Value done_1 = outcome_of(f.sink, "job_completed", "job-1");
  const json::Value* reported = zt::rig::at_path(done_1, {"result", "settings_applied", "resident_budget_mb"});
  ZT_REQUIRE(reported != nullptr && reported->is_number());
  ZT_CHECK_EQ(reported->as_number().u64, 10500u);

  // one job: the next starts with nothing queued
  const json::Value started_2 = outcome_of(f.sink, "job_started", "job-2");
  ZT_CHECK(started_2.find("settings_applied") == nullptr);
  const json::Value done_2 = outcome_of(f.sink, "job_completed", "job-2");
  ZT_CHECK(zt::rig::at_path(done_2, {"result", "settings_applied"}) == nullptr);

  // the budget alone: no profile is reported that was never asked for
  ZT_REQUIRE_OK(f.engine.queue_settings(SettingsRequest{0, "", 4096}));
  (void)run_to_release(f, "job-3", zt::rig::generate_spec("mock", 1, 1));
  const json::Value started_3 = outcome_of(f.sink, "job_started", "job-3");
  ZT_CHECK(zt::rig::at_path(started_3, {"settings_applied", "memory_profile"}) == nullptr);
  const json::Value* alone = zt::rig::at_path(started_3, {"settings_applied", "resident_budget_mb"});
  ZT_REQUIRE(alone != nullptr && alone->is_number());
  ZT_CHECK_EQ(alone->as_number().u64, 4096u);
}

// Z-465 clause (Argon msg-278 item 4a), the other half of the row: the FIELDS a card reads were covered by my
// `the_result_fields_a_card_reads_are_the_ones_the_run_measured` case on the pipeline result, and this covers the WIRE:
// the 79 keys the native route's `job_completed` writer emits (`native/core/src/ipc_engine.cpp` lines 1646 to 1781). Until
// this case, ten of those keys were read by no test in the suite at all, so a renamed or dropped key would have gone
// unnoticed - which is exactly the Z-464 class one layer up.
//
// The design is not "all 81 required", and the reason is measured rather than cautious: SEVEN of the keys are written only
// under a guard, so requiring them would fail on a valid job. This very test's neighbour above asserts three of them are
// ABSENT for a `vsa` job (`pdd_plans`, `tau_start`, `auto_reason` at lines 1313 and 1315 and 1321), which is what a
// literal 81-key assert would have contradicted:
//   pdd_plans          only when the job planned a PDD sequence            (line 1663)
//   tau_start          only when the attention is not VSA (`if (!vsa)`)     (line 1687)
//   auto_reason        only when the request was `auto` AND a note was left (line 1692)
//   auto_budget_tiles  only when the sparse budget chose tiles (> 0)        (line 1697)
//   sparse             only when the sparse module produced a report        (line 1699)
//   vram_shared_mb     only when the backend reports no device              (line 1734)
//   copy               only when the backend counts its copies: never a row of zeros for one that does not
// So: the 74 unconditional keys are REQUIRED BY NAME, and the seven are required to be absent-or-well-typed. Both halves are
// load-bearing - dropping a required key fails, and a conditional key that appears with the wrong type fails.
ZT_TEST(ipc_engine, the_native_routes_job_completed_carries_every_key_a_card_reads) {
  H3Rig rig = fasth3_rig("fh3_keyset");
  Fixture f(rig.config);
  const h3::StagedFiles files = h3_stage(rig, 13);
  const std::string id = "job-keyset";
  (void)run_to_release(f, id, h3_spec(files, 8, "vsa", "h3_fasth3_omni"));
  ZT_REQUIRE_EQ(f.sink.count("job_completed", id), 1u);
  const json::Value done = outcome_of(f.sink, "job_completed", id);

  // Every dotted path the writer emits unconditionally. Kept flat and literal on purpose: a reader can hold this list
  // against `ipc_engine.cpp` line by line, and a key that moves in the writer shows up here as a failure rather than as
  // a silently missing assertion.
  const char* const required[] = {
      "wall_s",
      "result", "result.family", "result.model_id", "result.seed", "result.steps", "result.steps_requested",
      "result.frames", "result.width", "result.height", "result.execution_mode", "result.engine", "result.workload",
      "result.grid_max_t", "result.qualification", "result.produced_media",
      "result.backend", "result.backend.name", "result.backend.vendor", "result.backend.version", "result.backend.device",
      "result.kernel_ids", "result.component_routes", "result.component_routes.transformer",
      "result.component_routes.veda_predictor", "result.activation", "result.engine_call_casts",
      "result.attention", "result.attention.requested", "result.attention.ran", "result.attention.kernel",
      "result.timing", "result.timing.prestage_ms", "result.timing.denoise_ms", "result.timing.total_ms",
      "result.timing.cold_load_ms", "result.timing.setup_ms", "result.timing.latent_export_ms",
      "result.timing.step_times_s", "result.timing.embed_s", "result.timing.decode_s", "result.timing.compute_s",
      "result.timing.head_s", "result.timing.weight_decode", "result.timing.device_decoded_layers",
      "result.timing.host_decoded_layers",
      "result.phases", "result.phase_ms", "result.phase_ms.cold_load", "result.phase_ms.text_encode",
      "result.phase_ms.denoise", "result.phase_ms.export", "result.phase_ms.end_to_end",
      "result.vram_dedicated_peak_mb",
      // whether the host's op profile was on for the record (it drains every copy: overlap is not scored from such a record)
      "result.op_profile",
      "result.output_video_latent", "result.output_audio_latent", "result.latents", "result.latents.video", "result.latents.audio",
      "result.staged", "result.staged.text_tokens", "result.staged.packed_tokens", "result.staged.keyframes",
      "result.staged.latent_frames", "result.staged.latent_height", "result.staged.latent_width",
      "result.staged.audio_latents",
      "result.features", "result.features.prompt_enhancer_applied", "result.features.rgba_applied",
      "result.features.inpaint_applied", "result.features.notes",
  };
  int missing = 0;
  for (const char* const path : required) {
    // split on '.' and walk, so a path names a nested key and not just a top-level one
    std::vector<std::string> parts;
    std::string current;
    for (const char* c = path; *c != '\0'; ++c) {
      if (*c == '.') {
        parts.push_back(current);
        current.clear();
      } else {
        current.push_back(*c);
      }
    }
    parts.push_back(current);
    const json::Value* at = &done;
    for (const std::string& part : parts) {
      at = at->find(part);
      if (at == nullptr) break;
    }
    if (at == nullptr) {
      ++missing;
      std::cerr << "job_completed is missing the key '" << path << "'\n";
    }
  }
  ZT_CHECK_EQ(missing, 0);

  // The six conditional keys: present with the right type, or absent. `vsa` takes the road where three of them must be
  // absent, which this case therefore pins rather than tolerates; the sparse report is present because VSA writes one.
  const json::Value* pdd = zt::rig::at_path(done, {"result", "pdd_plans"});
  ZT_CHECK(pdd == nullptr || pdd->is_number());
  const json::Value* tau = zt::rig::at_path(done, {"result", "attention", "tau_start"});
  ZT_CHECK(tau == nullptr);   // a `vsa` job has no Sol-Attn schedule, so this key must not appear
  const json::Value* tau_end = zt::rig::at_path(done, {"result", "attention", "tau_end"});
  ZT_CHECK(tau_end == nullptr);   // same guard as tau_start: both live inside `if (!vsa)` in the writer
  const json::Value* reason = zt::rig::at_path(done, {"result", "attention", "auto_reason"});
  ZT_CHECK(reason == nullptr);   // the request named `vsa`, not `auto`
  const json::Value* tiles = zt::rig::at_path(done, {"result", "attention", "auto_budget_tiles"});
  ZT_CHECK(tiles == nullptr || tiles->is_number());
  const json::Value* report = zt::rig::at_path(done, {"result", "attention", "sparse"});
  ZT_CHECK(report == nullptr || report->is_object());
  const json::Value* shared = zt::rig::at_path(done, {"result", "vram_shared_mb"});
  ZT_CHECK(shared == nullptr || shared->is_number());
  // the copy record is present on the mock, which counts, and is an object when present
  const json::Value* copy = zt::rig::at_path(done, {"result", "copy"});
  ZT_CHECK(copy == nullptr || copy->is_object());
  ZT_CHECK_EQ(copy != nullptr, true);

  // and the result object carries no key this list does not name: a new field added to the writer without being added
  // here is a change to the card's contract, and it should be a deliberate edit to this list, not a silent extra.
  // The seven conditional keys are named too, because they are part of the contract even on a job that does not emit them.
  const std::set<std::string> conditional{"pdd_plans", "tau_start", "tau_end", "auto_reason",
                                          "auto_budget_tiles", "sparse", "vram_shared_mb", "copy"};
  const json::Value* result = done.find("result");
  ZT_REQUIRE(result != nullptr && result->is_object());
  for (const json::Member& member : result->as_object()) {
    const bool named = conditional.count(member.key) != 0 ||
                       std::any_of(std::begin(required), std::end(required), [&member](const char* path) {
                         return std::string(path) == std::string("result.") + member.key;
                       });
    if (!named) std::cerr << "job_completed.result carries the unnamed key '" << member.key << "'\n";
    ZT_CHECK(named);
  }
}

// A throw inside a job ends the JOB, not the process (Z-810). Before the guard in JobEngine::run an exception that left the job's thread was std::terminate, so a case below that fails ends the whole
// process: they are meant to be run ONE PER PROCESS (the zt binary takes a substring of "suite.name" as its filter). The faults go in through what the engine already calls on the job's thread: the runner seam of
// the H3 route (a runner that throws), and a sink whose publish throws, or blocks and then throws, on a named event of a named job. CPU only, the mock backend.
namespace {
// A sink that calls the test's hook first, which may block or throw, and then records the event. An event the hook threw on is not recorded: the throw came before the sink took it.
class HookSink final : public zethus::ipc::EventSink {
 public:
  HookSink(Collector& inner, std::function<void(const Event&)> hook) : inner_(inner), hook_(std::move(hook)) {}
  void publish(std::uint64_t owner, Event event) override {
    if (hook_) hook_(event);
    inner_.publish(owner, std::move(event));
  }

 private:
  Collector& inner_;
  std::function<void(const Event&)> hook_;
};

// The H3 route with a runner that calls `fault` (which throws) on its first call only, and the rig's own runner after that; `calls` counts the calls.
template <class Fault>
void throw_in_the_runner(H3Rig& rig, std::atomic<int>& calls, Fault fault) {
  const auto sane = rig.config.h3_runner;
  rig.config.h3_runner = [sane, &calls, fault](host::Context& context, const std::filesystem::path& file) -> Result<h3::H3PipelineRunner> {
    if (calls.fetch_add(1) == 0) fault();
    return sane(context, file);
  };
}

// The error text of the job_failed event of `job_id`; empty when there is none.
std::string failure_text(const Collector& sink, std::string_view job_id) {
  const std::optional<Event> failed = sink.find("job_failed", job_id);
  if (!failed) return {};
  const JobOutcome* o = outcome_body(*failed);
  return o != nullptr ? o->error : std::string{};
}
}  // namespace

// 1. An allocation fails inside the job (std::bad_alloc from the runner): the job is failed by name, the slot is free, and the next job on the same engine completes.
ZT_TEST(ipc_engine, a_job_that_throws_bad_alloc_is_failed_by_name_and_the_next_job_runs) {
  H3Rig rig = h3_rig("job_throw_alloc");
  std::atomic<int> calls{0};
  throw_in_the_runner(rig, calls, [] { throw std::bad_alloc(); });
  const h3::StagedFiles files = h3_stage(rig, 31);
  Fixture f(rig.config);
  (void)run_to_release(f, "job-alloc", h3_spec(files, 2));
  ZT_CHECK_EQ(f.sink.count("job_started", "job-alloc"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-alloc"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-alloc"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_released", "job-alloc"), 1u);
  const std::string text = failure_text(f.sink, "job-alloc");
  ZT_CHECK(contains(text, "std::bad_alloc"));
  ZT_CHECK(contains(text, "out of memory"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK(!f.engine.busy());
  // the engine is as good as new: the next job runs on the rig's own runner and completes
  (void)run_to_release(f, "job-after", h3_spec(files, 2));
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-after"), 1u);
  ZT_CHECK(calls.load() >= 2);  // the runner seam was asked by both jobs
}

// 2. A std::exception inside the job: the job_failed text names what().
ZT_TEST(ipc_engine, a_job_that_throws_a_std_exception_names_its_what_text) {
  H3Rig rig = h3_rig("job_throw_std");
  std::atomic<int> calls{0};
  throw_in_the_runner(rig, calls, [] { throw std::runtime_error("boom in the runner"); });
  const h3::StagedFiles files = h3_stage(rig, 33);
  Fixture f(rig.config);
  (void)run_to_release(f, "job-std", h3_spec(files, 2));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-std"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_released", "job-std"), 1u);
  ZT_CHECK(contains(failure_text(f.sink, "job-std"), "boom in the runner"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK(!f.engine.busy());
}

// 3. Something that is no std::exception at all (an int): the job is failed by name all the same.
ZT_TEST(ipc_engine, a_job_that_throws_something_that_is_no_exception_is_failed_by_name) {
  H3Rig rig = h3_rig("job_throw_int");
  std::atomic<int> calls{0};
  throw_in_the_runner(rig, calls, [] { throw 42; });
  const h3::StagedFiles files = h3_stage(rig, 34);
  Fixture f(rig.config);
  (void)run_to_release(f, "job-int", h3_spec(files, 2));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-int"), 1u);
  ZT_CHECK_EQ(f.sink.count("job_released", "job-int"), 1u);
  ZT_CHECK(contains(failure_text(f.sink, "job-int"), "not a std::exception"));
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK(!f.engine.busy());
}

// 4. The publish of the terminal event throws (the sink, the hub's queue): job_completed is not recorded, the job is ended with ONE job_failed and ONE job_released, and the slot is free.
ZT_TEST(ipc_engine, a_sink_that_throws_on_the_terminal_event_still_ends_the_job_once) {
  std::atomic<bool> thrown{false};
  Collector inner;
  HookSink sink(inner, [&thrown](const Event& event) {
    if (event.job_id == "job-t" && event.name == "job_completed" && !thrown.exchange(true)) throw std::runtime_error("the sink failed on the terminal event");
  });
  JobEngine engine(zt::rig::engine_config(0ms), sink);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-t", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(inner.wait_for("job_released", "job-t", kLong));
  ZT_CHECK(thrown.load());
  ZT_CHECK_EQ(inner.count("job_completed", "job-t"), 0u);  // the publish that threw recorded nothing
  ZT_CHECK_EQ(inner.count("job_failed", "job-t"), 1u);
  ZT_CHECK_EQ(inner.count("job_released", "job-t"), 1u);
  ZT_CHECK(contains(failure_text(inner, "job-t"), "the sink failed on the terminal event"));
  ZT_CHECK(engine.wait_idle(kLong));
  ZT_CHECK(!engine.busy());
}

// 5. The publish of job_released throws, after the terminal event went out: the slot is freed, job_released is sent again, and NO second terminal event follows job_completed.
ZT_TEST(ipc_engine, a_sink_that_throws_on_job_released_frees_the_slot_and_sends_no_second_terminal_event) {
  std::atomic<bool> thrown{false};
  Collector inner;
  HookSink sink(inner, [&thrown](const Event& event) {
    if (event.job_id == "job-r" && event.name == "job_released" && !thrown.exchange(true)) throw std::runtime_error("the sink failed on job_released");
  });
  JobEngine engine(zt::rig::engine_config(0ms), sink);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-r", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(inner.wait_for("job_released", "job-r", kLong));
  ZT_CHECK(thrown.load());
  ZT_CHECK_EQ(inner.count("job_completed", "job-r"), 1u);
  ZT_CHECK_EQ(inner.count("job_failed", "job-r"), 0u);  // the terminal event was out: no second one
  ZT_CHECK_EQ(inner.count("job_released", "job-r"), 1u);
  ZT_CHECK(engine.wait_idle(kLong));
  ZT_CHECK(!engine.busy());
}

// 6. The sink throws on everything the job publishes after job_started, so the handler cannot say anything: the job ends without a word, but the engine is not left busy, and the next job runs.
ZT_TEST(ipc_engine, a_sink_that_throws_on_everything_after_job_started_still_frees_the_slot_and_the_next_job_runs) {
  std::atomic<bool> started{false};
  std::atomic<bool> armed{true};
  Collector inner;
  HookSink sink(inner, [&](const Event& event) {
    if (event.job_id != "job-s" || !armed.load()) return;
    if (started.load()) throw std::runtime_error("the sink failed after job_started");
    if (event.name == "job_started") started = true;
  });
  JobEngine engine(zt::rig::engine_config(0ms), sink);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-s", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(engine.wait_idle(kLong));
  ZT_CHECK(!engine.busy());
  ZT_CHECK_EQ(inner.count("job_started", "job-s"), 1u);
  ZT_CHECK_EQ(inner.count("job_failed", "job-s"), 0u);  // nothing could be said
  ZT_CHECK_EQ(inner.count("job_released", "job-s"), 0u);
  armed = false;
  engine.submit(1, "job-next", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(inner.wait_for("job_released", "job-next", kLong));
  ZT_CHECK_EQ(inner.count("job_completed", "job-next"), 1u);
  ZT_CHECK(engine.wait_idle(kLong));
}

// 7. The Z-808 guarantee through the abort path: a cancel that has found its job (the lookup seam parks the caller there) while the job throws and ends is answered active:false, raises no flag, and
// no job_cancelled follows. The sink holds the job's first step_progress until the caller is parked, then throws, so the order is not left to the scheduler.
ZT_TEST(ipc_engine, a_cancel_that_races_a_throwing_job_is_answered_active_false_and_raises_no_flag) {
  std::atomic<bool> parked{false};
  std::atomic<bool> release{false};
  std::atomic<bool> thrown{false};
  Collector inner;
  HookSink sink(inner, [&](const Event& event) {
    if (event.job_id != "job-x" || event.name != "step_progress" || thrown.exchange(true)) return;
    const auto give_up = std::chrono::steady_clock::now() + kLong;
    while (!parked.load() && std::chrono::steady_clock::now() < give_up) std::this_thread::sleep_for(1ms);  // the caller is inside the lookup seam: the job is still the engine's
    throw std::runtime_error("the sink failed on the first step_progress");
  });
  EngineConfig config = zt::rig::engine_config(0ms);
  config.cancel_lookup_seam = [&parked, &release] {
    parked = true;
    const auto give_up = std::chrono::steady_clock::now() + kLong;
    while (!release.load() && std::chrono::steady_clock::now() < give_up) std::this_thread::sleep_for(1ms);
  };
  JobEngine engine(std::move(config), sink);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-x", zt::rig::generate_spec("mock", 10, 1));
  std::thread caller([&engine] { engine.cancel(1, "job-x", "operator"); });
  const bool ended = inner.wait_for("job_released", "job-x", kLong);  // the job threw and ended while the caller is parked
  release = true;                                                     // always let the caller go: a failed check must not leave a thread behind
  caller.join();
  ZT_REQUIRE(ended);
  ZT_CHECK_EQ(inner.count("job_failed", "job-x"), 1u);
  ZT_CHECK_EQ(inner.count("job_cancelled", "job-x"), 0u);  // the flag was not raised for a job that had ended
  ZT_CHECK_EQ(inner.count("cancel_ack", "job-x"), 1u);
  const json::Value ack = outcome_of(inner, "cancel_ack", "job-x");
  const json::Value* active = ack.find("active");
  ZT_REQUIRE(active != nullptr && active->is_bool());
  ZT_CHECK(!active->as_bool());
  ZT_CHECK(engine.wait_idle(kLong));
}

// 8. The job's thread cannot be started (the seam throws once, where the std::thread constructor would): the slot taken for the job is given back, the job is refused by name with job_rejected and job_released,
// the engine is not busy, and the next job starts its thread and completes. Without the give-back the engine would stay busy for ever behind a job that has no thread.
ZT_TEST(ipc_engine, a_job_whose_thread_cannot_be_started_is_refused_by_name_and_the_slot_is_given_back) {
  std::atomic<int> calls{0};
  EngineConfig config = zt::rig::engine_config(0ms);
  config.job_thread_seam = [&calls] {
    if (calls.fetch_add(1) == 0) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "cannot start a thread");
  };
  Collector inner;
  JobEngine engine(std::move(config), inner);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-nt", zt::rig::generate_spec("mock", 3, 1));  // the refusal is answered on the caller's thread: nothing is left to wait for
  ZT_CHECK_EQ(inner.names("job-nt"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = inner.find("job_rejected", "job-nt");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "the core could not start a thread for this job"));
  ZT_REQUIRE(!engine.busy());
  // the engine is as good as new: the next job starts its thread and completes
  engine.submit(1, "job-next", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(inner.wait_for("job_released", "job-next", kLong));
  ZT_CHECK_EQ(inner.count("job_completed", "job-next"), 1u);
  ZT_CHECK_EQ(calls.load(), 2);  // the seam was asked once per job
  ZT_CHECK(engine.wait_idle(kLong));
}

ZT_TEST(ipc_engine, dit2d_accepts_optional_raw_payload_refs_and_refuses_empty_ones) {
  models::Manifest dit2d_manifest;
  dit2d_manifest.family = "krea2_turbo";
  EngineConfig config = zt::rig::engine_config();
  config.manifests = {dit2d_manifest};
  Fixture f(std::move(config));

  const auto base_spec = []() {
    GenerateSpec spec;
    spec.model_id = "krea2_turbo";
    spec.prompt = "a red apple on a wooden table";
    spec.width = 512;
    spec.height = 512;
    spec.steps = 4;
    spec.seed = 11;
    return spec;
  };

  // Optional raw PayloadRefs (inline_bytes form) pass validation and reach Dit2dPipeline::run.
  // The img2img contract (2026-12-12): a start image takes a strength in (0, 1]; mask/base_image
  // are refused by the dit2d validator, and image_refs beyond the first require the Krea prestage
  // mapping (first ref rides image_start), so only the start image is carried here.
  {
    GenerateSpec spec = base_spec();
    spec.image_start = PayloadRef{std::vector<std::uint8_t>{1, 2, 3, 4}, std::nullopt, ""};
    spec.denoising_strength = 0.5;
    const std::vector<std::string> events = run_to_release(f, "dit2d-raw-ok", std::move(spec));
    ZT_CHECK_EQ(events, (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
    ZT_CHECK(!failure_text(f.sink, "dit2d-raw-ok").empty());
  }

  // mask / base_image with valid payloads are refused by name (not defined by this route).
  {
    GenerateSpec spec = base_spec();
    spec.mask = PayloadRef{std::nullopt, std::nullopt, "mask.png"};
    const std::vector<std::string> events = run_to_release(f, "dit2d-mask-refused", std::move(spec));
    ZT_CHECK_EQ(events, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", "dit2d-mask-refused");
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "not defined by this route"));
  }

  // A partial strength with no start image is refused at the door (nothing to hold).
  {
    GenerateSpec spec = base_spec();
    spec.denoising_strength = 0.5;
    const std::vector<std::string> events = run_to_release(f, "dit2d-partial-nostart", std::move(spec));
    ZT_CHECK_EQ(events, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", "dit2d-partial-nostart");
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, "needs a start image"));
  }

  // Empty PayloadRef structs on image_start, image_end, mask, base_image, image_refs[0] are rejected.
  const struct {
    const char* id;
    std::function<void(GenerateSpec&)> mutate;
    const char* expected;
  } bad_cases[] = {
      {"dit2d-empty-start", [](GenerateSpec& s) { s.image_start = PayloadRef{}; }, "image_start was provided"},
      {"dit2d-empty-end", [](GenerateSpec& s) { s.image_end = PayloadRef{}; }, "image_end was provided"},
      {"dit2d-empty-mask", [](GenerateSpec& s) { s.mask = PayloadRef{}; }, "mask was provided"},
      {"dit2d-empty-base", [](GenerateSpec& s) { s.base_image = PayloadRef{}; }, "base_image was provided"},
      {"dit2d-empty-ref0", [](GenerateSpec& s) { s.image_refs.push_back(PayloadRef{}); }, "reference image 0 was provided"},
      {"dit2d-too-many-refs",
       [](GenerateSpec& s) {
         for (int i = 0; i < 10; ++i) {
           s.image_refs.push_back(PayloadRef{std::nullopt, std::nullopt, "ref_" + std::to_string(i) + ".png"});
         }
       },
       "at most 9 reference images"},
  };
  for (const auto& c : bad_cases) {
    GenerateSpec spec = base_spec();
    c.mutate(spec);
    const std::vector<std::string> events = run_to_release(f, c.id, std::move(spec));
    ZT_CHECK_EQ(events, (std::vector<std::string>{"job_rejected", "job_released"}));
    const std::optional<Event> rejected = f.sink.find("job_rejected", c.id);
    ZT_REQUIRE(rejected.has_value());
    ZT_CHECK(contains(rejected->reason, c.expected));
  }
  ZT_CHECK(f.engine.wait_idle(kLong));
}

ZT_TEST(ipc_engine, ltx25_core_text_receipt_selects_encoded_text_and_tolerates_null) {
  std::optional<ltx25::StagedText> core_encoded;
  ltx25::StagedText sample;
  sample.tokens = 128;
  sample.real_tokens = 6;
  sample.abs_max = 3.5F;
  sample.mask.assign(128, 0);
  std::fill(sample.mask.end() - 6, sample.mask.end(), std::uint8_t{1});
  core_encoded = sample;

  const ltx25::StagedText* chosen = select_ltx25_text_summary(core_encoded, nullptr);
  ZT_REQUIRE(chosen == &*core_encoded);

  Ltx25CoreTextReceipt facts;
  facts.tokens = 6;
  facts.token_ids_sha256 = std::string(64, 'a');
  facts.seconds = 1.25;
  facts.made_seconds = 0.5;
  facts.layer_load_seconds = 0.4;
  facts.layer_run_seconds = 0.35;

  const std::string json_text = format_ltx25_staged_text_receipt(chosen, facts);
  const Result<json::Value> parsed = json::parse(json_text);
  ZT_REQUIRE_OK(parsed);
  ZT_CHECK_EQ(zt::rig::string_at(*parsed, {"source"}), std::string("core_gemma4"));
  ZT_CHECK_EQ(whole_number(*parsed, {"encoder_tokens"}), 6u);
  ZT_CHECK_EQ(whole_number(*parsed, {"hidden_states", "staged_rows"}), 6u);
  ZT_CHECK_EQ(whole_number(*parsed, {"attention_mask", "tokens"}), 128u);
  ZT_CHECK_EQ(whole_number(*parsed, {"attention_mask", "prompt_tokens"}), 6u);

  // Guard: passing nullptr must still emit valid JSON without crashing.
  const std::string null_safe = format_ltx25_staged_text_receipt(nullptr, facts);
  const Result<json::Value> parsed_null = json::parse(null_safe);
  ZT_REQUIRE_OK(parsed_null);
  ZT_CHECK_EQ(zt::rig::string_at(*parsed_null, {"source"}), std::string("core_gemma4"));
  ZT_CHECK(zt::rig::at_path(*parsed_null, {"hidden_states"}) == nullptr);
}

// The dit2d result's provenance comes from the pipeline's own stage record: a stage that ran says where, a stage the job
// did not need says "unused", and only a stage that ran in the core publishes kernels. The controls run both ways - text
// states the gateway supplied are never stamped native, and a record with nothing that ran publishes no route at all,
// so an audit that requires the provenance fails by name instead of passing on a stamp.
ZT_TEST(ipc_engine, dit2d_receipt_names_each_stage_from_the_pipeline_record) {
  using StageRoute = core::dit2d::PipelineOutcome::StageRoute;
  const auto stage = [](const char* component, const char* phase, const char* route, std::vector<std::string> kernels) {
    StageRoute entry;
    entry.component = component;
    entry.phase = phase;
    entry.route = route;
    entry.kernels = std::move(kernels);
    entry.seconds = 0.25;
    entry.uploads = 3;
    entry.upload_bytes = 4096;
    entry.downloads = 1;
    entry.download_bytes = 64;
    entry.gemms = 7;
    entry.ops = 11;
    return entry;
  };
  const auto write = [](const core::dit2d::PipelineOutcome& outcome) {
    json::Writer w(false);
    w.begin_object();
    w.key("result").begin_object();
    const std::string_view mode = write_dit2d_stage_receipt(w, outcome);
    w.end_object();
    w.end_object();
    return std::pair<std::string, std::string_view>{w.str(), mode};
  };

  // Positive control: every kind of entry in one record.
  core::dit2d::PipelineOutcome outcome;
  outcome.duration_ms = 1500.0;
  outcome.stages = {stage("vision_encoder", "vision_encode", "unused", {}),
                    stage("text_encoder", "text_encode", "native", {"mock.op.row_norm", "mock.gemm"}),
                    // an unused stage that was handed kernels anyway: they must not reach the receipt
                    stage("vae_encoder", "vae_encode", "unused", {"must.not.publish"}),
                    stage("transformer", "denoise", "native", {"mock.gemm", "mock.op.flash_attn"}),
                    stage("vae_decoder", "vae_decode", "native", {"mock.op.conv"}),
                    stage("export", "export", "host", {})};
  // The plugin's own copy counters, for a backend that counts: inside the stage's work under "copy". The denoise stage's, here, over a
  // context the stage lost on the way (a model evicted to make room); the other stages' backends did not count, and a reader never
  // mistakes a row of zeros for a measurement, because there is no row.
  outcome.stages[3].copy_counted = true;
  outcome.stages[3].copy.calls = 2;
  outcome.stages[3].copy.bytes = 200;
  outcome.stages[3].copy.submits = 5;
  outcome.stages[3].copy.submit_bytes = 1100;
  outcome.stages[3].copy.pad_bytes = 436;
  outcome.stages[3].copy.ring_waits = 1;
  outcome.stages[3].copy.mark_stalls = 2;
  outcome.stages[3].copy_contexts_lost = 1;
  // The Krea DiT's own count of its blocks' norm vectors' uploads in the stage, under "vector_uploads": for a stage that counted them and
  // uploaded some. One that counted and uploaded none (the text stage here) writes no key, like one that did not count.
  outcome.stages[3].vector_counted = true;
  outcome.stages[3].vector_uploads.uploads = 2;
  outcome.stages[3].vector_uploads.payload_bytes = 100352;
  outcome.stages[3].vector_uploads.pack_buffer_bytes = 50176;
  outcome.stages[1].vector_counted = true;
  const auto [text, mode] = write(outcome);
  ZT_CHECK_EQ(mode, std::string_view("native"));
  ZT_CHECK(text.find(R"("execution_mode":"native")") != std::string::npos);
  ZT_CHECK(text.find(R"("component_routes":{"vision_encoder":"unused","text_encoder":"native","vae_encoder":"unused","transformer":"native","vae_decoder":"native","export":"host"})")
           != std::string::npos);
  ZT_CHECK(text.find(R"("kernel_ids":["mock.op.row_norm","mock.gemm","mock.op.flash_attn","mock.op.conv"])") != std::string::npos);
  ZT_CHECK(text.find(R"("stage_kernels":{"vision_encoder":[],"text_encoder":["mock.op.row_norm","mock.gemm"],"vae_encoder":[],)" R"("transformer":["mock.gemm","mock.op.flash_attn"],"vae_decoder":["mock.op.conv"],"export":[]})")
           != std::string::npos);
  ZT_CHECK(text.find("must.not.publish") == std::string::npos);
  ZT_CHECK(text.find(R"("phases":["text_encode","denoise","vae_decode","export"])") != std::string::npos);
  ZT_CHECK(text.find(R"("phase_ms":{"text_encode":250,"denoise":250,"vae_decode":250,"export":250,"end_to_end":1500})") != std::string::npos);
  ZT_CHECK(text.find(R"("stage_work":{"text_encoder":{"ms":250,"uploads":3,"upload_bytes":4096,"downloads":1,"download_bytes":64,"gemms":7,"ops":11},)") != std::string::npos);
  ZT_CHECK(text.find(R"("vae_encoder":{"ms")") == std::string::npos);  // an unused stage has no work to report
  ZT_CHECK(text.find(R"("transformer":{"ms":250,"uploads":3,"upload_bytes":4096,"downloads":1,"download_bytes":64,"gemms":7,"ops":11,"copy":{)"
                     R"("calls":2,"bytes":200,"submits":5,"submit_bytes":1100,"sync_uploads":0,"sync_upload_bytes":0,"pad_bytes":436,)"
                     R"("graph_copies":0,"graph_plays":0,"downloads":0,"download_bytes":0,"memcpy_ns":0,"ring_wait_ns":0,"ring_waits":1,)"
                     R"("sync_ns":0,"syncs":0,"download_ns":0,"sync_upload_ns":0,"mark_enqueue_ns":0,"mark_stall_ns":0,"mark_stalls":2,)"
                     R"("dma_ns":0,"dma_slots":0,"dma_dropped":0,"stall_dropped":0,"slot_opens":0,"slots_in_flight_peak":0,"contexts_lost":1},)"
                     R"("vector_uploads":{"uploads":2,"payload_bytes":100352,"pad_bytes":0,"source_ns":0,"pack_ns":0,"upload_ns":0,)"
                     R"("staging_allocations":0,"pack_buffer_bytes":50176,"packed":true}})")
           != std::string::npos);
  {  // and the only "vector_uploads" in the record is that one
    const std::size_t first_vectors = text.find("vector_uploads");
    if (first_vectors != text.find(R"(vector_uploads":{"uploads":2)")) {  // the same offset, not one byte later (the quote)
      zt::record_failure(__FILE__, __LINE__, "an earlier 'vector_uploads' in the record at " + std::to_string(first_vectors));
    }
  }
  // A stage whose backend did not count has no copy key at all: zeros are never how it says so.
  ZT_CHECK(text.find(R"("export":{"ms":250,"uploads":3,"upload_bytes":4096,"downloads":1,"download_bytes":64,"gemms":7,"ops":11})") != std::string::npos);
  {  // the only "copy" in the record is the counted one
    const std::size_t first_copy = text.find("copy");
    if (first_copy != text.find(R"(copy":{"calls":2)")) {
      const std::size_t from = first_copy > 24 ? first_copy - 24 : 0;
      zt::record_failure(__FILE__, __LINE__, "an earlier 'copy' in the record at " + std::to_string(first_copy) + ": ..." + text.substr(from, 64) + "...");
    }
  }
  // And whether the host's op profile was on, which drains every copy: overlap is not scored from such a record.
  ZT_CHECK(text.find(std::string(R"("op_profile":)") + (host::op_profile_enabled() ? "true" : "false")) != std::string::npos);

  // Negative control: text states the gateway supplied make the job "staged", and the text stage is never stamped native.
  core::dit2d::PipelineOutcome staged;
  staged.stages = {stage("text_encoder", "text_encode", "staged", {"must.not.publish"}),
                   stage("transformer", "denoise", "native", {"mock.gemm"})};
  const auto [staged_text, staged_mode] = write(staged);
  ZT_CHECK_EQ(staged_mode, std::string_view("staged"));
  ZT_CHECK(staged_text.find(R"("execution_mode":"staged")") != std::string::npos);
  ZT_CHECK(staged_text.find(R"("text_encoder":"staged")") != std::string::npos);
  ZT_CHECK(staged_text.find("must.not.publish") == std::string::npos);

  // Negative controls: a record with nothing that ran is "unrecorded" and carries no route and no kernel id.
  core::dit2d::PipelineOutcome empty;
  const auto [empty_text, empty_mode] = write(empty);
  ZT_CHECK_EQ(empty_mode, std::string_view("unrecorded"));
  ZT_CHECK(empty_text.find(R"("execution_mode":"unrecorded")") != std::string::npos);
  ZT_CHECK(empty_text.find("component_routes") == std::string::npos);
  ZT_CHECK(empty_text.find("kernel_ids") == std::string::npos);
  core::dit2d::PipelineOutcome only_unused;
  only_unused.stages = {stage("vision_encoder", "vision_encode", "unused", {}), stage("vae_encoder", "vae_encode", "unused", {})};
  ZT_CHECK_EQ(write(only_unused).second, std::string_view("unrecorded"));
  ZT_CHECK(write(only_unused).first.find("component_routes") == std::string::npos);
}

// A still's result names its engine and its family, as the video lanes' results do. The native receipt judge reads both before it rules
// on a receipt (C2: result.engine; --expect-family: result.family), and a still's result named neither, so every still receipt read
// NOT NATIVE by construction.
ZT_TEST(ipc_engine, dit2d_result_names_its_engine_and_family) {
  json::Writer w(false);
  w.begin_object();
  w.key("result").begin_object();
  write_dit2d_result_identity(w, "krea2_turbo");
  w.end_object();
  w.end_object();
  const std::string text = std::string(w.str());
  ZT_CHECK(text.find(R"("engine":"zethus-core")") != std::string::npos);
  ZT_CHECK(text.find(R"("family":"krea2_turbo")") != std::string::npos);
}

// The still route's rule for a start picture and references, kept apart from any change to the work it causes
// (core::dit2d::start_and_conditioning, the rule the dit2d job follows): an explicit start picture is the start; without one the
// first reference stands in for it, so the job is an img2img from that reference by the denoising strength; and every reference
// conditions, the first included. So a job with references and no start picture has its first reference on both sides, and a job
// with both starts from its start picture and is conditioned by every reference.
ZT_TEST(ipc_engine, dit2d_starts_from_the_explicit_start_or_the_first_reference_and_conditions_on_every_reference) {
  using core::dit2d::start_and_conditioning;
  const core::dit2d::StartAndConditioning neither = start_and_conditioning(false, 0);
  ZT_CHECK(!neither.starts);
  ZT_CHECK(!neither.start_is_a_reference);
  ZT_CHECK_EQ(neither.conditioning, std::size_t{0});

  const core::dit2d::StartAndConditioning explicit_only = start_and_conditioning(true, 0);
  ZT_CHECK(explicit_only.starts);
  ZT_CHECK(!explicit_only.start_is_a_reference);
  ZT_CHECK_EQ(explicit_only.conditioning, std::size_t{0});

  const core::dit2d::StartAndConditioning reference_only = start_and_conditioning(false, 2);
  ZT_CHECK(reference_only.starts);
  ZT_CHECK(reference_only.start_is_a_reference);  // an img2img from the first reference, by the denoising strength
  ZT_CHECK_EQ(reference_only.conditioning, std::size_t{2});  // and the first reference conditions as well

  const core::dit2d::StartAndConditioning both = start_and_conditioning(true, 2);
  ZT_CHECK(both.starts);
  ZT_CHECK(!both.start_is_a_reference);  // the start picture, not the first reference
  ZT_CHECK_EQ(both.conditioning, std::size_t{2});
}


// An enhance job reports what its rewrite did, in counts and never a thought: whether the model rewrote anything (false: the text
// is the prompt as it came), what the reasoning block took and how it ended, the answer's tokens, and which decode ran. The
// rewrite is the engine's seam here (a scripted one on no model), and it is given the request as it came, seed 0 included. A job
// cancelled while its rewrite runs ends in one job_cancelled and one job_released, and the next job runs.
ZT_TEST(ipc_engine, an_enhance_job_says_what_the_rewrite_did_and_a_cancelled_one_goes_once) {
  using core::qwen9b::EnhanceOutcome;
  using core::qwen9b::RewriteJob;
  using core::qwen9b::ThinkingEnd;
  std::atomic<bool> in_rewrite{false};
  std::atomic<bool> hold{false};  // while set, a rewrite waits inside itself until its job is cancelled
  RewriteJob seen;
  const auto scripted = [&](const RewriteJob& job) -> Result<EnhanceOutcome> {
    in_rewrite = true;
    if (hold && job.cancel) {
      const auto give_up = std::chrono::steady_clock::now() + kLong;
      while (!job.cancel() && std::chrono::steady_clock::now() < give_up) std::this_thread::sleep_for(1ms);
      if (job.cancel()) return make_error(Errc::Cancelled, "qwen9b: prompt enhancement cancelled");
    }
    seen = job;  // the copy carries the callbacks; only the request's fields are read below
    EnhanceOutcome out;
    out.text = "A fox bounds through fresh snow.";
    out.rewritten = true;
    out.thinking_tokens = 17;
    out.thinking_end = ThinkingEnd::Capped;
    out.tokens_generated = 9;
    out.duration_seconds = 0.5;
    out.on_device = true;
    return out;
  };
  EngineConfig config = zt::rig::engine_config();
  config.prompt_rewrite = scripted;
  Collector sink;
  JobEngine engine(std::move(config), sink);
  ZT_REQUIRE_OK(engine.prepare());
  EnhancePromptSpec spec;
  spec.prompt = "a fox in the snow";
  spec.mode = "text";
  spec.family = "krea2_turbo";
  spec.generation_kind = "image";
  spec.seed = 0;

  engine.submit_enhance_prompt(1, "enh-1", spec);
  ZT_REQUIRE(sink.wait_for("job_released", "enh-1", kLong));
  const json::Value done = outcome_of(sink, "job_completed", "enh-1");
  // a count is read as a JSON number and a flag as a JSON boolean (neither is a string on the wire)
  const auto count_at = [](const json::Value& root, std::string_view key) -> std::uint64_t {
    const json::Value* v = zt::rig::at_path(root, {"result", key});
    return v != nullptr && v->is_number() ? v->as_number().u64 : std::numeric_limits<std::uint64_t>::max();
  };
  const auto flag_at = [](const json::Value& root) -> const json::Value* {
    const json::Value* v = zt::rig::at_path(root, {"result", "rewritten"});
    return v != nullptr && v->is_bool() ? v : nullptr;
  };
  ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "text"}), std::string("A fox bounds through fresh snow."));
  ZT_REQUIRE(flag_at(done) != nullptr);
  ZT_CHECK(flag_at(done)->as_bool());
  ZT_CHECK_EQ(count_at(done, "thinking_tokens"), std::uint64_t{17});
  ZT_CHECK_EQ(count_at(done, "answer_tokens"), std::uint64_t{9});
  ZT_CHECK_EQ(count_at(done, "tokens_generated"), std::uint64_t{9});
  ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "thinking_end"}), std::string("capped"));
  ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "decoder"}), std::string("device"));
  ZT_REQUIRE(in_rewrite.load());
  ZT_CHECK_EQ(seen.prompt, std::string("a fox in the snow"));
  ZT_CHECK_EQ(seen.seed, std::int64_t{0});
  ZT_CHECK_EQ(seen.family, std::string("krea2_turbo"));
  ZT_CHECK(seen.image_bytes.empty());
  ZT_CHECK(!seen.thinking.has_value());  // the request named no allowance: the family's own is used

  // a rewrite that gave nothing back says so, and the text is the prompt as it came
  EngineConfig plain_config = zt::rig::engine_config();
  plain_config.prompt_rewrite = [](const RewriteJob& job) -> Result<EnhanceOutcome> {
    EnhanceOutcome out;
    out.text = job.prompt;
    out.rewritten = false;
    return out;
  };
  JobEngine plain(std::move(plain_config), sink);
  ZT_REQUIRE_OK(plain.prepare());
  plain.submit_enhance_prompt(1, "enh-plain", spec);
  ZT_REQUIRE(sink.wait_for("job_released", "enh-plain", kLong));
  const json::Value unchanged = outcome_of(sink, "job_completed", "enh-plain");
  ZT_REQUIRE(flag_at(unchanged) != nullptr);
  ZT_CHECK(!flag_at(unchanged)->as_bool());
  ZT_CHECK_EQ(count_at(unchanged, "thinking_tokens"), std::uint64_t{0});
  ZT_CHECK_EQ(count_at(unchanged, "answer_tokens"), std::uint64_t{0});
  ZT_CHECK_EQ(zt::rig::string_at(unchanged, {"result", "text"}), std::string("a fox in the snow"));
  ZT_CHECK_EQ(zt::rig::string_at(unchanged, {"result", "thinking_end"}), std::string("none"));
  ZT_CHECK_EQ(zt::rig::string_at(unchanged, {"result", "decoder"}), std::string("scalar"));

  // cancelled while the rewrite runs
  in_rewrite = false;
  EngineConfig blocking = zt::rig::engine_config();
  blocking.prompt_rewrite = scripted;
  JobEngine cancelled(std::move(blocking), sink);
  ZT_REQUIRE_OK(cancelled.prepare());
  hold = true;
  cancelled.submit_enhance_prompt(1, "enh-2", spec);
  const auto give_up = std::chrono::steady_clock::now() + kLong;
  while (!in_rewrite.load() && std::chrono::steady_clock::now() < give_up) std::this_thread::sleep_for(1ms);
  ZT_REQUIRE(in_rewrite.load());
  cancelled.cancel(1, "enh-2", "operator");
  ZT_REQUIRE(sink.wait_for("job_released", "enh-2", kLong));
  ZT_CHECK_EQ(sink.count("job_cancelled", "enh-2"), std::size_t{1});
  ZT_CHECK_EQ(sink.count("job_released", "enh-2"), std::size_t{1});
  ZT_CHECK_EQ(sink.count("job_completed", "enh-2"), std::size_t{0});
  ZT_CHECK_EQ(sink.count("job_failed", "enh-2"), std::size_t{0});
  ZT_CHECK(cancelled.wait_idle(kLong));
  hold = false;
  cancelled.submit_enhance_prompt(1, "enh-3", spec);  // the slot is free again
  ZT_REQUIRE(sink.wait_for("job_released", "enh-3", kLong));
  ZT_CHECK_EQ(sink.count("job_completed", "enh-3"), std::size_t{1});
  ZT_CHECK(cancelled.wait_idle(kLong));
}


// The control's other end: a core that carries the enhancer says how much thinking it takes (the capability a gateway reads before it
// sends an allowance), a named allowance reaches the rewrite as it came - 0 included, which means none - and one the core does not
// take is refused by name at the door, never cut down.
ZT_TEST(ipc_engine, an_enhance_request_names_its_thinking_allowance_and_the_core_says_how_much_it_takes) {
  using core::qwen9b::RewriteJob;
  const std::filesystem::path root = zt::scratch_dir() / "ipc_enhance_caps";
  const std::filesystem::path enhancer = root / "encoders" / "Qwen3_5_9B_Abliterated";
  std::error_code ec;
  std::filesystem::create_directories(enhancer, ec);  // the directory is what the core looks for; the rewrite below is the seam's
  ZT_REQUIRE(std::filesystem::is_directory(enhancer));
  std::vector<RewriteJob> seen;
  EngineConfig config = zt::rig::engine_config();
  config.checkpoint_root = root;
  config.prompt_rewrite = [&seen](const RewriteJob& job) -> Result<core::qwen9b::EnhanceOutcome> {
    seen.push_back(RewriteJob{job.prompt, job.mode, job.family, job.generation_kind, {}, job.seed, job.thinking, {}, {}});
    core::qwen9b::EnhanceOutcome out;
    out.text = "A fox bounds through fresh snow.";
    out.rewritten = true;
    return out;
  };
  Collector sink;
  JobEngine engine(std::move(config), sink);
  ZT_REQUIRE_OK(engine.prepare());
  const Capabilities caps = engine.capabilities();
  const auto value = [&](std::string_view key) { return find_capability(caps, key); };
  ZT_REQUIRE(value("prompt.enhancer.thinking").has_value());
  ZT_CHECK_EQ(std::string(*value("prompt.enhancer.thinking")), std::to_string(core::qwen9b::kMaxThinkingTokens));
  ZT_CHECK(contains(std::string(*value("commands")), "enhance_prompt"));

  EnhancePromptSpec spec;
  spec.prompt = "a fox in the snow";
  spec.mode = "text";
  spec.family = "krea2_turbo";
  spec.generation_kind = "image";
  spec.seed = 1;
  const auto run = [&](const char* job_id, std::optional<std::int64_t> thinking) {
    EnhancePromptSpec s = spec;
    s.thinking_tokens = thinking;
    engine.submit_enhance_prompt(1, job_id, s);
    ZT_REQUIRE(sink.wait_for("job_released", job_id, kLong));
    return sink.names(job_id);
  };
  ZT_CHECK(run("enh-none", std::int64_t{0}) == (std::vector<std::string>{"job_started", "job_completed", "job_released"}));
  ZT_CHECK(run("enh-brief", std::int64_t{64}) == (std::vector<std::string>{"job_started", "job_completed", "job_released"}));
  ZT_CHECK(run("enh-own", std::nullopt) == (std::vector<std::string>{"job_started", "job_completed", "job_released"}));
  ZT_REQUIRE_EQ(seen.size(), std::size_t{3});
  ZT_REQUIRE(seen[0].thinking.has_value());
  ZT_CHECK_EQ(*seen[0].thinking, std::uint32_t{0});  // explicit zero survives the door and the route
  ZT_REQUIRE(seen[1].thinking.has_value());
  ZT_CHECK_EQ(*seen[1].thinking, std::uint32_t{64});
  ZT_CHECK(!seen[2].thinking.has_value());  // not named: the family's own
  // what this core does not take is refused by name, and nothing runs
  const std::vector<std::string> over = run("enh-over", std::int64_t{513});
  ZT_CHECK(over == (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_CHECK(contains(zt::rig::string_at(outcome_of(sink, "job_rejected", "enh-over"), {"reason"}), "outside what this core takes"));
  const std::vector<std::string> negative = run("enh-negative", std::int64_t{-1});
  ZT_CHECK(negative == (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_REQUIRE_EQ(seen.size(), std::size_t{3});
  ZT_CHECK(engine.wait_idle(kLong));
  std::filesystem::remove_all(root, ec);
}
