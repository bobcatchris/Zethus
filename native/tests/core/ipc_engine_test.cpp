// The job engine: what a GENERATE does today (a protocol-conformance workload on the backend, and nothing it
// does not do), the events it publishes in order, and how it refuses, cancels and shuts down. It runs on the
// mock backend plugin beside this program, so it needs no GPU and runs on every machine.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "ipc_rig.hpp"
#include "zethus/core/backend_host.hpp"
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
  ZT_CHECK_EQ(std::string(*value("commands")), std::string("generate,cancel,settings,ping,shutdown"));
  ZT_CHECK_EQ(std::string(*value("unsupported_commands")), std::string("upscale,enhance_prompt,benchmark"));
  ZT_CHECK_EQ(std::string(*value("conformance_model_ids")), std::string("mock,conformance"));
  ZT_REQUIRE(value("model.ltx25_distilled").has_value());
  ZT_CHECK_EQ(std::string(*value("model.ltx25_distilled")), std::string("build_verified"));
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
  conditioned.image_start = PayloadRef{};
  refused(conditioned, "not defined by this route");
  GenerateSpec bad_format = family_spec();
  bad_format.format = "webm";
  refused(bad_format, "mp4 (h264) only");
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
  // MiniMax H3 FL2VA has a manifest (its files and rules are pinned) and no native pipeline yet. The core loads the
  // manifest, resolves the family's ids, and says so when asked to run it; it never advertises the family as a model
  // (the gateway routes on that key) and never runs it through another family's pipeline.
  EngineConfig config = zt::rig::engine_config();
  models::Manifest h3;
  h3.family = "h3_fl2va";
  h3.family_fields = models::h3_fl2va_family_fields();
  models::ManifestComponent transformer;
  transformer.id = "transformer";
  transformer.path = "MiniMax-H3-FL2VA_int8_convrot.safetensors";
  h3.components.push_back(transformer);
  config.manifests.push_back(h3);
  Fixture f(std::move(config));

  const Capabilities caps = f.engine.capabilities();
  ZT_CHECK(find_capability(caps, "model.ltx25_distilled").has_value());
  ZT_CHECK(!find_capability(caps, "model.h3_fl2va").has_value());

  // the family and its files still resolve, so a request for them is answered for what it is
  ZT_CHECK_EQ(f.engine.resolve_family("h3_fl2va"), std::string("h3_fl2va"));
  ZT_CHECK_EQ(f.engine.resolve_family("MiniMax-H3-FL2VA_int8_convrot"), std::string("h3_fl2va"));
  ZT_CHECK_EQ(f.engine.resolve_family("ltx25_distilled"), std::string("ltx25_distilled"));

  f.engine.submit(1, "job-h3", zt::rig::generate_spec("h3_fl2va", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-h3", kLong));
  ZT_CHECK_EQ(f.sink.names("job-h3"), (std::vector<std::string>{"job_rejected", "job_released"}));
  const std::optional<Event> rejected = f.sink.find("job_rejected", "job-h3");
  ZT_REQUIRE(rejected.has_value());
  ZT_CHECK(contains(rejected->reason, "h3_fl2va"));
  ZT_CHECK(contains(rejected->reason, "no native pipeline"));
  ZT_CHECK(!contains(rejected->reason, "unknown model"));

  // an unknown id lists only the families the core can run
  f.engine.submit(1, "job-unknown", zt::rig::generate_spec("wan-2.2", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-unknown", kLong));
  const std::optional<Event> unknown = f.sink.find("job_rejected", "job-unknown");
  ZT_REQUIRE(unknown.has_value());
  ZT_CHECK(contains(unknown->reason, "ltx25_distilled"));
  ZT_CHECK(!contains(unknown->reason, "h3_fl2va"));
  ZT_CHECK(!f.engine.busy());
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

ZT_TEST(ipc_engine, settings_are_checked_against_the_one_profile_this_core_runs) {
  Fixture f(zt::rig::engine_config());
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{4, ""}));
  ZT_CHECK_OK(f.engine.queue_settings(SettingsRequest{0, ""}));  // nothing asked for
  ZT_CHECK_ERR_MSG(f.engine.queue_settings(SettingsRequest{1, ""}), Errc::Unsupported, "Profile 4");
  ZT_CHECK_ERR_MSG(f.engine.queue_settings(SettingsRequest{2, ""}), Errc::Unsupported, "Profile 4");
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
