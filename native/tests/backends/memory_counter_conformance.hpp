// The conformance cases of ABI 1.16, the device-memory counters: context_memory, the description flag that says whether a backend counts, and
// the rules around them (the block above the function table in backend.h). They run against every plugin through the C ABI and the host
// wrapper: the host-only mock on every build (it declines by default, and counts when the test asks it to with ZETHUS_MOCK_MEMORY_COUNTERS=1),
// and the HIP plugin on the card (where the counters sit in the one place the plugin obtains and gives back device memory).
//
// The cases are honest in both directions, and one function serves both: each reads what the plugin says about itself (the flag) and holds it
// to that. A plugin that says it counts must answer with numbers that move under known allocations; a plugin that says it does not must answer
// Unsupported and leave the caller's bytes alone. What a plugin is *supposed* to say is the test that loads it: the mock's test pins "does not
// count" and the HIP test pins "counts", so a plugin cannot pass by claiming whichever side its numbers happen to fit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "gemm_conformance_cases.hpp"

namespace zethus::conformance {

// ZETHUS_MOCK_MEMORY_COUNTERS for the length of a scope: how a test makes the mock count (the value "1") or lie (the faulty modes, which the mock
// honours only when the process has ZETHUS_MOCK_FAULTS=1). The mock reads it at every question, so it can be set after the plugin is loaded. Only
// the mock reads it; a vendor plugin ignores it. Not nestable: the destructor clears the variable.
class ScopedMockMemoryCounters {
 public:
  explicit ScopedMockMemoryCounters(const char* value) { set(value); }
  ~ScopedMockMemoryCounters() { set(""); }
  ScopedMockMemoryCounters(const ScopedMockMemoryCounters&) = delete;
  ScopedMockMemoryCounters& operator=(const ScopedMockMemoryCounters&) = delete;

 private:
  static void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_COUNTERS", value);  // an empty value removes the variable
#else
    if (*value == '\0') {
      unsetenv("ZETHUS_MOCK_MEMORY_COUNTERS");
    } else {
      setenv("ZETHUS_MOCK_MEMORY_COUNTERS", value, 1);
    }
#endif
  }
};

namespace memory_detail {

inline constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

// What a caller's own bytes look like: every field a value no honest answer fills in all of them with, struct_size valid.
inline zethus_context_memory sentinel() {
  zethus_context_memory m;
  std::memset(&m, 0xA7, sizeof m);
  m.struct_size = static_cast<std::uint32_t>(sizeof m);
  return m;
}

inline bool same_bytes(const zethus_context_memory& a, const zethus_context_memory& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Whether the backend says it counts: the flag through the raw describe entry and through the host wrapper, which must agree, and the device bit
// beside it, which must not have moved.
inline bool says_it_counts(Fixture& f) {
  zethus_backend_description raw;
  std::memset(&raw, 0, sizeof raw);
  raw.struct_size = static_cast<std::uint32_t>(sizeof raw);
  expect_status(ZC_CALL(f.plugin.api().describe(&raw, err_)), kOk, "describe");
  const bool by_flag = (raw.flags & ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS) != 0;
  const auto d = f.plugin.describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d.value().memory_counters, by_flag);
  ZT_CHECK_EQ(d.value().device, (raw.flags & ZETHUS_BACKEND_FLAG_DEVICE) != 0);
  return by_flag;
}

inline RawResult ask(Fixture& f, zethus_context_memory* out) {
  return ZC_CALL(f.plugin.api().context_memory(f.ctx().raw(), out, err_));
}

// One successful reading; the call must have answered OK (a failure is recorded and the numbers are the sentinel's).
inline zethus_context_memory read_counters(Fixture& f) {
  zethus_context_memory m = sentinel();
  expect_status(ask(f, &m), kOk, "context_memory");
  return m;
}

inline host::Buffer take(Fixture& f, std::uint64_t bytes) {
  auto b = f.ctx().allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

}  // namespace memory_detail

// =================================================================================================== static

inline void memory_entry_and_flag_are_in_the_table(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();
  ZT_CHECK(api.struct_size >= sizeof(zethus_backend_api));
  ZT_CHECK(at_least(api.abi_minor, 16u));
  ZT_CHECK(api.context_memory != nullptr);
  ZT_CHECK_EQ(ZETHUS_CONTEXT_MEMORY_SIZE_1_16, 40u);
  ZT_CHECK_EQ(sizeof(zethus_context_memory), std::size_t{ZETHUS_CONTEXT_MEMORY_SIZE_1_16});
  // describe is static and needs no context, so a host learns whether a backend counts without making one.
  (void)memory_detail::says_it_counts(f);
}

// ==================================================================================================== device

// The rules that hold whatever the backend does: the caller's mistakes are the caller's, before the plugin looks at what it counts.
inline void memory_counter_argument_rules(Fixture& f) {
  using namespace memory_detail;
  const zethus_backend_api& api = f.plugin.api();
  zethus_context* ctx = f.ctx().raw();

  expect_status(ZC_CALL(api.context_memory(ctx, nullptr, err_)), kInvalidArg, "context_memory(null output)");

  // A struct that ends before the 1.16 layout: refused, and nothing of it is written.
  for (const std::uint32_t size : {0u, 4u, 8u, ZETHUS_CONTEXT_MEMORY_SIZE_1_16 - 1u}) {
    zethus_context_memory m = sentinel();
    m.struct_size = size;
    const zethus_context_memory before = m;
    expect_status(ZC_CALL(api.context_memory(ctx, &m, err_)), kInvalidArg, "context_memory(a struct below the 1.16 layout)");
    ZT_CHECK(same_bytes(m, before));
  }

  // No context, and a context that was destroyed: the handle's fault, whatever the backend counts, and the output stays.
  zethus_context_memory m = sentinel();
  const zethus_context_memory before = m;
  expect_status(ZC_CALL(api.context_memory(nullptr, &m, err_)), kInvalidHandle, "context_memory(null context)");
  ZT_CHECK(same_bytes(m, before));

  auto second = f.plugin.create_context(0);
  ZT_REQUIRE_OK(second);
  zethus_context* stale = second.value().raw();
  ZT_REQUIRE_OK(second.value().destroy());
  expect_status(ZC_CALL(api.context_memory(stale, &m, err_)), kInvalidHandle, "context_memory(a destroyed context)");
  ZT_CHECK(same_bytes(m, before));
}

// The answer, in both directions. A backend that does not count says Unsupported and writes nothing; one that does says OK with every field
// written, and its numbers do not contradict each other.
inline void memory_counters_answer_honestly(Fixture& f) {
  using namespace memory_detail;
  const zethus_backend_api& api = f.plugin.api();
  zethus_context* ctx = f.ctx().raw();
  const bool counts = says_it_counts(f);

  if (!counts) {
    zethus_context_memory m = sentinel();
    const zethus_context_memory before = m;
    expect_status(ask(f, &m), kUnsupportedStatus, "context_memory on a backend that does not count");
    ZT_CHECK(same_bytes(m, before));  // a zero is never how it says so: the caller's own bytes survive
    ZT_CHECK_ERR(f.ctx().device_memory(), Errc::Unsupported);
    // A caller built against a later revision, with a struct that is larger: the refusal leaves all of it alone.
    Oversized<zethus_context_memory> big(24, before);
    zethus_context_memory unchanged = before;
    unchanged.struct_size = big.get()->struct_size;  // the caller's size is the caller's: the one field a plugin never writes
    expect_status(ZC_CALL(api.context_memory(ctx, big.get(), err_)), kUnsupportedStatus,
                  "context_memory(a larger struct) on a backend that does not count");
    ZT_CHECK(big.tail_intact());
    ZT_CHECK(same_bytes(*big.get(), unchanged));
    return;
  }

  zethus_context_memory m = sentinel();
  expect_status(ask(f, &m), kOk, "context_memory on a backend that counts");
  ZT_CHECK_EQ(m.struct_size, static_cast<std::uint32_t>(sizeof m));  // struct_size is the caller's
  ZT_CHECK_EQ(m.reserved, 0u);
  ZT_CHECK(m.peak_bytes >= m.live_bytes);
  ZT_CHECK(m.frees <= m.allocations);

  // A larger struct is accepted, the same numbers come back (nothing happened in between) and the bytes past the 1.16 layout are left alone.
  Oversized<zethus_context_memory> big(24);
  expect_status(ZC_CALL(api.context_memory(ctx, big.get(), err_)), kOk, "context_memory(a larger struct)");
  ZT_CHECK(big.tail_intact());
  ZT_CHECK_EQ(big.get()->live_bytes, m.live_bytes);
  ZT_CHECK_EQ(big.get()->peak_bytes, m.peak_bytes);
  ZT_CHECK_EQ(big.get()->allocations, m.allocations);
  ZT_CHECK_EQ(big.get()->frees, m.frees);

  // The host wrapper reads the same numbers.
  const auto device = f.ctx().device_memory();
  ZT_REQUIRE_OK(device);
  ZT_CHECK_EQ(device.value().live_bytes, m.live_bytes);
  ZT_CHECK_EQ(device.value().peak_bytes, m.peak_bytes);
  ZT_CHECK_EQ(device.value().allocations, m.allocations);
  ZT_CHECK_EQ(device.value().frees, m.frees);
}

// A backend that counts moves its numbers under allocations the test knows, and gives them back.
inline void memory_counters_follow_allocations(Fixture& f) {
  using namespace memory_detail;
  if (!says_it_counts(f)) return;  // the decline is the other case's subject

  const zethus_context_memory start = read_counters(f);
  host::Buffer a = take(f, 1 * kMiB);
  host::Buffer b = take(f, 2 * kMiB);
  const zethus_context_memory mid = read_counters(f);
  // At least: a plugin may hold more than it was asked for (rounding, an allocation of its own), never less.
  ZT_CHECK(mid.live_bytes >= start.live_bytes + 3 * kMiB);
  ZT_CHECK(mid.allocations >= start.allocations + 2);
  ZT_CHECK(mid.peak_bytes >= mid.live_bytes);
  ZT_CHECK(mid.peak_bytes >= start.peak_bytes);

  ZT_REQUIRE_OK(a.free());
  const zethus_context_memory after_a = read_counters(f);
  ZT_CHECK(after_a.live_bytes < mid.live_bytes);
  ZT_CHECK(after_a.live_bytes >= start.live_bytes + 2 * kMiB);
  ZT_CHECK(after_a.frees >= mid.frees + 1);
  ZT_CHECK_EQ(after_a.allocations, mid.allocations);  // releasing allocates nothing
  ZT_CHECK(after_a.peak_bytes >= mid.peak_bytes);     // the peak never comes down

  ZT_REQUIRE_OK(b.free());
  const zethus_context_memory end = read_counters(f);
  ZT_CHECK_EQ(end.live_bytes, start.live_bytes);  // everything the test took is given back, to the byte
  ZT_CHECK(end.frees >= start.frees + 2);
  ZT_CHECK_EQ(end.allocations, mid.allocations);
  ZT_CHECK(end.peak_bytes >= start.live_bytes + 3 * kMiB);
  ZT_CHECK(end.peak_bytes >= after_a.peak_bytes);

  // A failed allocation counts nothing: the request is a petabyte, which no device holds.
  const auto huge = f.ctx().allocate(std::uint64_t{1} << 50);
  ZT_CHECK(!huge.ok());
  const zethus_context_memory after_failure = read_counters(f);
  ZT_CHECK_EQ(after_failure.live_bytes, end.live_bytes);
  ZT_CHECK_EQ(after_failure.allocations, end.allocations);
  ZT_CHECK_EQ(after_failure.frees, end.frees);
  ZT_CHECK_EQ(after_failure.peak_bytes, end.peak_bytes);

  // What the host wrapper counted and what the plugin counted agree to the bound the contract gives: the plugin holds at least the buffers.
  const host::AllocationStats mine = f.ctx().allocation_stats();
  ZT_CHECK(after_failure.live_bytes >= mine.live_bytes);
  ZT_CHECK(after_failure.allocations >= mine.allocations);
}

// The cases, for the test binaries to register.
#define ZT_CONFORMANCE_MEMORY_STATIC_CASES(X) X(memory_entry_and_flag_are_in_the_table)

#define ZT_CONFORMANCE_MEMORY_DEVICE_CASES(X) \
  X(memory_counter_argument_rules)            \
  X(memory_counters_answer_honestly)          \
  X(memory_counters_follow_allocations)

}  // namespace zethus::conformance
