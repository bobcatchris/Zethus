// The mock plugin with its fault injectors listed. These runners accept an F32 problem and then fail in
// a chosen way, so the tests can watch the failure cross the C boundary:
//
//   mock_fault_device  a device error with the vendor API name and code filled in
//   mock_fault_throw   a C++ exception thrown inside the plugin
//   mock_fault_oom     std::bad_alloc thrown inside the plugin
//
// The plugin reads ZETHUS_MOCK_FAULTS once, when it first builds its backend, so this binary sets the
// variable before any test loads it and lives apart from mock_backend_test.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#include "gemm_conformance_cases.hpp"
#include "memory_counter_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

[[maybe_unused]] const bool kFaultsRequested = [] {
#if defined(_WIN32)
  _putenv_s("ZETHUS_MOCK_FAULTS", "1");
#else
  setenv("ZETHUS_MOCK_FAULTS", "1", 1);
#endif
  return true;
}();

host::Plugin mock_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

// A raw gemm_run naming one implementation, on three fresh 64-byte buffers (F32, 4 x 4 x 4).
RawResult run_named(Fixture& f, const char* implementation) {
  host::Context& ctx = f.ctx();
  Spec s;
  finalize(s);
  zethus_gemm_desc desc = to_desc(s);
  desc.implementation = implementation;
  auto a = ctx.allocate(64);
  auto b = ctx.allocate(64);
  auto c = ctx.allocate(64);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(c);
  const zethus_buffer_ref ra{a.value().raw(), 0}, rb{b.value().raw(), 0}, rc{c.value().raw(), 0};
  const zethus_backend_api& api = ctx.api();
  return ZC_CALL(api.gemm_run(ctx.raw(), &desc, &ra, &rb, &rc, nullptr, err_));
}

// The context still does honest work after a failure.
void expect_still_usable(Fixture& f) {
  Spec s;
  s.seed = 4242;
  check_spec(f, s);
}

}  // namespace

ZT_TEST(mock_faults, injectors_are_listed_after_the_honest_implementations) {
  const auto impls = mock_plugin().gemm_implementations();
  ZT_REQUIRE_OK(impls);
  ZT_REQUIRE_EQ(impls.value().size(), 5u);
  const char* expected[] = {"reference_gemm", "reference_gemm_f32", "mock_fault_device", "mock_fault_throw", "mock_fault_oom"};
  for (std::size_t i = 0; i < 5; ++i) ZT_CHECK_EQ(impls.value()[i].name, std::string(expected[i]));
}

ZT_TEST(mock_faults, an_unnamed_request_never_reaches_an_injector) {
  Fixture f = Fixture::make(mock_plugin(), true);
  Spec s;
  s.seed = 7;
  const RunOutcome r = run_spec(f, s);
  record_problems(s, problems(f.profile, s, r, "reference_gemm"));
}

ZT_TEST(mock_faults, a_device_failure_keeps_the_vendor_fields) {
  Fixture f = Fixture::make(mock_plugin(), true);
  const RawResult raw = run_named(f, "mock_fault_device");
  expect_status(raw, ZETHUS_ERROR_DEVICE, "mock_fault_device");
  ZT_CHECK_EQ(std::string(raw.error.vendor_api), std::string("mock_fault_injection"));
  ZT_CHECK_EQ(raw.error.vendor_code, 4242);
  ZT_CHECK(std::string(raw.error.message).find("injected device failure") != std::string::npos);

  // The same failure through the host wrapper: code, vendor API and vendor code all arrive.
  Spec s;
  finalize(s);
  zethus_gemm_desc desc = to_desc(s);
  desc.implementation = "mock_fault_device";
  auto a = f.ctx().allocate(64), b = f.ctx().allocate(64), c = f.ctx().allocate(64);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(c);
  const auto r = f.ctx().gemm(desc, {&a.value(), 0}, {&b.value(), 0}, {&c.value(), 0});
  ZT_REQUIRE(!r.ok());
  ZT_CHECK(r.error().code == Errc::Device);
  ZT_CHECK_EQ(r.error().vendor_api, std::string("mock_fault_injection"));
  ZT_CHECK_EQ(r.error().vendor_code, 4242ll);

  expect_still_usable(f);
}

ZT_TEST(mock_faults, a_cpp_exception_becomes_internal_and_does_not_unwind_into_the_host) {
  Fixture f = Fixture::make(mock_plugin(), true);
  const RawResult raw = run_named(f, "mock_fault_throw");
  expect_status(raw, ZETHUS_ERROR_INTERNAL, "mock_fault_throw");
  const std::string message = raw.error.message;
  ZT_CHECK(message.find("C++ exception caught at the plugin boundary") != std::string::npos);
  ZT_CHECK(message.find("injected C++ exception") != std::string::npos);
  ZT_CHECK_EQ(std::string(raw.error.vendor_api), std::string());
  expect_still_usable(f);
}

ZT_TEST(mock_faults, bad_alloc_becomes_out_of_memory) {
  Fixture f = Fixture::make(mock_plugin(), true);
  const RawResult raw = run_named(f, "mock_fault_oom");
  expect_status(raw, ZETHUS_ERROR_OUT_OF_MEMORY, "mock_fault_oom");
  ZT_CHECK(std::string(raw.error.message).find("allocation failed") != std::string::npos);
  expect_still_usable(f);
}

ZT_TEST(mock_faults, failures_repeat_without_damaging_the_plugin) {
  Fixture f = Fixture::make(mock_plugin(), true);
  const char* names[] = {"mock_fault_device", "mock_fault_throw", "mock_fault_oom"};
  const zethus_status want[] = {ZETHUS_ERROR_DEVICE, ZETHUS_ERROR_INTERNAL, ZETHUS_ERROR_OUT_OF_MEMORY};
  bool all_right = true;
  for (int round = 0; round < 60; ++round) {
    for (int i = 0; i < 3; ++i) all_right = all_right && run_named(f, names[i]).status == want[i];
  }
  ZT_CHECK(all_right);
  expect_still_usable(f);
}

ZT_TEST(mock_faults, failures_on_many_threads_stay_on_their_thread) {
  const host::Plugin plugin = mock_plugin();
  constexpr int kThreads = 4;
  std::vector<Fixture> fixtures;
  fixtures.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) fixtures.push_back(Fixture::make(plugin, true));

  std::atomic<int> wrong{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      host::Context& ctx = fixtures[static_cast<std::size_t>(t)].ctx();
      Spec s;
      finalize(s);
      const char* names[] = {"mock_fault_device", "mock_fault_throw", "mock_fault_oom"};
      const Errc want[] = {Errc::Device, Errc::Internal, Errc::OutOfMemory};
      for (int round = 0; round < 40; ++round) {
        const int which = (round + t) % 3;
        zethus_gemm_desc desc = to_desc(s);
        desc.implementation = names[which];
        auto a = ctx.allocate(64);
        auto b = ctx.allocate(64);
        auto c = ctx.allocate(64);
        if (!a.ok() || !b.ok() || !c.ok()) {
          ++wrong;
          continue;
        }
        const auto r = ctx.gemm(desc, {&a.value(), 0}, {&b.value(), 0}, {&c.value(), 0});
        if (r.ok() || r.error().code != want[which]) ++wrong;
      }
    });
  }
  for (std::thread& w : workers) w.join();
  ZT_CHECK_EQ(wrong.load(), 0);
}

// ABI 1.16, the device-memory counter. With the injectors on, the mock can set the flag and then break a rule of the counter (the modes are in
// mock_backend.cpp: ZETHUS_MOCK_MEMORY_COUNTERS). Each lie is a way a counter can pretend to count; the kit's adapter holds a counting plugin to what
// it can see (the buffers the host's calls put on the context, and the arithmetic of the four numbers) and refuses it as INTERNAL, with the caller's
// own bytes left as they were, so a counter that counts nothing cannot pass for one that counts.
ZT_TEST(mock_faults_memory, each_lie_is_refused_as_internal_and_the_callers_bytes_survive) {
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;
  struct Lie {
    const char* mode;
    const char* says;       // a part of the message that names the broken rule
    bool needs_a_buffer;    // the lie is only a lie when the host holds something the counter should show
    bool frees_one_first;   // ... or has released something the counter should have counted
  };
  const Lie lies[] = {
      {"flag_only", "context declines", false, false},
      {"silent_zero", "reports 0 live bytes", true, false},
      {"peak_below_live", "below the", true, false},
      {"frees_over_allocations", "releases for", false, false},
      {"live_below_buffers", "reports 1048575 live bytes", true, false},
      {"allocations_not_counted", "reports 0 allocations", true, false},
      {"frees_not_counted", "and 0 releases", true, true},
  };
  for (const Lie& lie : lies) {
    ScopedMockMemoryCounters mode(lie.mode);
    Fixture f = Fixture::make(mock_plugin(), true);
    if (lie.frees_one_first) {
      auto passing = f.ctx().allocate(4096);
      ZT_REQUIRE_OK(passing);
      ZT_REQUIRE_OK(passing.value().free());
    }
    auto held = f.ctx().allocate(lie.needs_a_buffer ? 1 * mib : 64);
    ZT_REQUIRE_OK(held);

    zethus_context_memory m = memory_detail::sentinel();
    const zethus_context_memory before = m;
    const RawResult raw = memory_detail::ask(f, &m);
    expect_status(raw, ZETHUS_ERROR_INTERNAL, lie.mode);
    ZT_CHECK(memory_detail::same_bytes(m, before));
    const std::string message = raw.error.message;
    if (message.find(lie.says) == std::string::npos) {
      ::zt::record_failure(__FILE__, __LINE__, std::string(lie.mode) + ": the message does not name the broken rule ('" + lie.says + "'): " + message);
    }
    ZT_CHECK_ERR(f.ctx().device_memory(), Errc::Internal);  // the host wrapper reports it the same way

    // The refusal is about the plugin's answer, not the context: with the lie gone the same context answers.
    {
      ScopedMockMemoryCounters honest("1");
      const auto now = f.ctx().device_memory();
      ZT_CHECK_OK(now);
      if (now.ok()) ZT_CHECK_EQ(now.value().live_bytes, lie.needs_a_buffer ? 1 * mib : std::uint64_t{64});
    }
  }
}

ZT_TEST(mock_faults_memory, a_context_that_could_answer_is_not_heard_while_the_flag_is_clear) {
  // The other direction of the rule: flag clear is UNSUPPORTED and nothing written, whatever the context could say. A plugin that counts but
  // forgot to say so is not believed into existence; the flag is what a host reads before it asks, and the two must not disagree.
  ScopedMockMemoryCounters mode("unflagged");
  const auto d = mock_plugin().describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK(!d.value().memory_counters);
  Fixture f = Fixture::make(mock_plugin(), true);
  auto held = f.ctx().allocate(std::uint64_t{1} << 20);
  ZT_REQUIRE_OK(held);
  zethus_context_memory m = memory_detail::sentinel();
  const zethus_context_memory before = m;
  expect_status(memory_detail::ask(f, &m), kUnsupportedStatus, "context_memory with the flag clear and a context that could answer");
  ZT_CHECK(memory_detail::same_bytes(m, before));
  ZT_CHECK_ERR(f.ctx().device_memory(), Errc::Unsupported);
}

ZT_TEST(mock_faults_memory, a_context_with_nothing_in_it_may_say_zero) {
  // The boundary of the rule above: zeros contradict nothing when the host holds nothing, so "silent zero" is believed on an empty context.
  // The kit cannot tell a counter that counts nothing from one that has nothing to count until something is allocated, and it does not guess.
  ScopedMockMemoryCounters mode("silent_zero");
  Fixture f = Fixture::make(mock_plugin(), true);
  const auto m = f.ctx().device_memory();
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m.value().live_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(m.value().allocations, std::uint64_t{0});
  auto held = f.ctx().allocate(64);
  ZT_REQUIRE_OK(held);
  ZT_CHECK_ERR(f.ctx().device_memory(), Errc::Internal);  // and the first allocation exposes it
}

// An environment variable of the process for the length of a scope (an empty value removes it), in the process's own block, which is
// where the plugin reads.
class ScopedProcessVariable {
 public:
  ScopedProcessVariable(const char* name, const char* value) : name_(name) { set(value); }
  ~ScopedProcessVariable() { set(""); }
  ScopedProcessVariable(const ScopedProcessVariable&) = delete;
  ScopedProcessVariable& operator=(const ScopedProcessVariable&) = delete;

 private:
  void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value);
#else
    if (*value == '\0') {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value, 1);
    }
#endif
  }
  const char* name_;
};

// ------------------------------------------------------------------------------- the copy counters (the side-channel export)

const std::vector<std::byte> sixtyfour_bytes(64, std::byte{0x5A});

// One upload_async on a fresh context: a counter has to have something to lie about.
void one_async_upload(Fixture& f) {
  auto b = f.ctx().allocate(256);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(f.ctx().upload_async(b.value(), 0, std::span<const std::byte>(sixtyfour_bytes)));
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
}

ZT_TEST(mock_faults_copy_stats, each_lie_is_refused_as_internal) {
  struct Lie {
    const char* mode;
    const char* says;  // a part of the message that names the broken rule
  };
  const Lie lies[] = {
      {"submits_missing", "at least one copy"},
      {"calls_missing", "upload_async calls"},
  };
  for (const Lie& lie : lies) {
    Fixture f = Fixture::make(mock_plugin(), true);
    one_async_upload(f);
    ScopedProcessVariable mode("ZETHUS_MOCK_COPY_STATS", lie.mode);
    const auto s = f.ctx().copy_stats();
    ZT_CHECK_ERR_MSG(s, Errc::Internal, lie.says);
  }
}

ZT_TEST(mock_faults_copy_stats, with_the_injectors_on_and_no_lie_named_the_counters_are_true) {
  Fixture f = Fixture::make(mock_plugin(), true);
  one_async_upload(f);
  ScopedProcessVariable quiet("ZETHUS_MOCK_COPY_STATS", "no such mode");
  const auto s = f.ctx().copy_stats();
  ZT_REQUIRE_OK(s);
  ZT_CHECK_EQ(s.value().calls, std::uint64_t{1});
  ZT_CHECK_EQ(s.value().submits, std::uint64_t{1});
  ZT_CHECK_EQ(s.value().submit_bytes, std::uint64_t{64});
}

ZT_TEST(mock_faults_copy_stats, a_backend_that_declines_is_unsupported) {
  Fixture f = Fixture::make(mock_plugin(), true);
  one_async_upload(f);
  ScopedProcessVariable mode("ZETHUS_MOCK_COPY_STATS", "declines");
  ZT_CHECK_ERR(f.ctx().copy_stats(), Errc::Unsupported);
}

ZT_TEST(mock_faults_memory, an_unmodified_mock_still_declines_with_the_injectors_on) {
  if (std::getenv("ZETHUS_MOCK_MEMORY_COUNTERS") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_COUNTERS is set in this environment");
  Fixture f = Fixture::make(mock_plugin(), true);
  zethus_context_memory m = memory_detail::sentinel();
  const zethus_context_memory before = m;
  expect_status(memory_detail::ask(f, &m), kUnsupportedStatus, "context_memory with the injectors listed and no memory mode");
  ZT_CHECK(memory_detail::same_bytes(m, before));
}

// The static contract holds with the injectors present: they are listed, checked and selectable by name
// like any other implementation, and gemm_check never runs them.
#define ZT_FAULT_STATIC_CASE(name)                                                                 \
  ZT_TEST(mock_faults_static, name) {                                                              \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(mock_plugin(), false); \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_STATIC_CASES(ZT_FAULT_STATIC_CASE)
