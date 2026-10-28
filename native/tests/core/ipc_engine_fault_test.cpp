// The engine on a backend that fails. The mock plugin lists three failing GEMM implementations when the process
// asks for them before the plugin is loaded (hence a program of its own): a device error, a C++ exception and an
// allocation failure. Each must come out of the plugin as a status, end the job as job_failed with the reason,
// and release the engine, never take the core down.
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

#include "ipc_rig.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;
using zt::rig::Collector;

namespace {

constexpr auto kLong = 20000ms;

// Before any plugin is loaded: static initialisation runs before the first test.
[[maybe_unused]] const bool kFaultsListed = [] {
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_FAULTS", "1");
#else
  (void)setenv("ZETHUS_MOCK_FAULTS", "1", 1);
#endif
  return true;
}();

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

struct Failing {
  Collector sink;
  JobEngine engine;
  explicit Failing(const std::string& implementation) : engine(config_for(implementation), sink) { ZT_REQUIRE_OK(engine.prepare()); }

  static EngineConfig config_for(const std::string& implementation) {
    EngineConfig config = zt::rig::engine_config();
    config.gemm_implementation = implementation;
    return config;
  }
};

void expect_failed_job(const std::string& implementation, std::string_view expected_text) {
  Failing f(implementation);
  f.engine.submit(1, "job-f", zt::rig::generate_spec("mock", 3, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-f", kLong));
  ZT_CHECK_EQ(f.sink.names("job-f"), (std::vector<std::string>{"job_started", "job_failed", "job_released"}));
  ZT_CHECK_EQ(f.sink.count("step_progress", "job-f"), 0u);
  ZT_CHECK_EQ(f.sink.count("job_completed", "job-f"), 0u);

  const std::optional<Event> failed = f.sink.find("job_failed", "job-f");
  ZT_REQUIRE(failed.has_value());
  const auto* outcome = std::get_if<JobOutcome>(&failed->body);
  ZT_REQUIRE(outcome != nullptr);
  ZT_CHECK(contains(outcome->error, "step 1"));
  if (!contains(outcome->error, expected_text)) {
    zt::record_failure(__FILE__, __LINE__, implementation + ": expected '" + std::string(expected_text) + "' in '" + outcome->error + "'");
  }
  const json::Value body = zt::rig::event_json(*failed);
  ZT_CHECK_EQ(zt::rig::string_at(body, {"error"}), outcome->error);
  ZT_CHECK(body.find("wall_s") != nullptr);

  const json::Value released = zt::rig::event_json(*f.sink.find("job_released", "job-f"));
  const json::Value* lock = released.find("lock_released");
  ZT_REQUIRE(lock != nullptr && lock->is_bool());
  ZT_CHECK(lock->as_bool());  // the job had started, so its slot was held and is let go
  ZT_CHECK(f.engine.wait_idle(kLong));
  ZT_CHECK(!f.engine.busy());
}

}  // namespace

ZT_TEST(ipc_engine_faults, a_device_error_in_a_step_ends_the_job_as_failed) { expect_failed_job("mock_fault_device", "injected device failure"); }

ZT_TEST(ipc_engine_faults, a_cpp_exception_in_the_backend_ends_the_job_as_failed) { expect_failed_job("mock_fault_throw", "step 1"); }

ZT_TEST(ipc_engine_faults, an_allocation_failure_in_the_backend_ends_the_job_as_failed) { expect_failed_job("mock_fault_oom", "step 1"); }

ZT_TEST(ipc_engine_faults, the_engine_runs_the_next_job_after_a_failure) {
  Failing f("mock_fault_device");
  f.engine.submit(1, "job-1", zt::rig::generate_spec("mock", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-1", kLong));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-1"), 1u);
  // Same engine, same failing implementation: the second job fails the same way instead of hanging or crashing.
  f.engine.submit(1, "job-2", zt::rig::generate_spec("mock", 2, 1));
  ZT_REQUIRE(f.sink.wait_for("job_released", "job-2", kLong));
  ZT_CHECK_EQ(f.sink.count("job_failed", "job-2"), 1u);
  ZT_CHECK(f.engine.wait_idle(kLong));
}

ZT_TEST(ipc_engine_faults, the_normal_implementation_is_unaffected_by_the_listed_faults) {
  Collector sink;
  JobEngine engine(zt::rig::engine_config(), sink);
  ZT_REQUIRE_OK(engine.prepare());
  engine.submit(1, "job-ok", zt::rig::generate_spec("mock", 2, 1));
  ZT_REQUIRE(sink.wait_for("job_released", "job-ok", kLong));
  ZT_CHECK_EQ(sink.count("job_completed", "job-ok"), 1u);
  ZT_CHECK_EQ(sink.count("job_failed", "job-ok"), 0u);
}
