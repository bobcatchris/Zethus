// The backend conformance suite against the host-only mock plugin, then what only the mock can show:
// its device accounting, how the handle tables behave under long use and many contexts, and the host
// wrapper's behaviour around a plugin. Every one of these runs on every build, on any machine.
//
// The mock lists only honest implementations here; the fault injectors live behind ZETHUS_MOCK_FAULTS
// and are exercised by mock_fault_test.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "async_upload_conformance.hpp"
#include "gemm_conformance_cases.hpp"
#include "memory_counter_conformance.hpp"
#include "ops_conformance.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/dynlib.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin mock_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

// An environment variable of the process for the length of a scope (an empty value removes it), in the process's own block, which is where the plugin reads.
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

// Whether a module with this file name is mapped into the process.
bool module_mapped(const std::string& file_name) {
#if defined(_WIN32)
  return GetModuleHandleA(file_name.c_str()) != nullptr;
#else
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find(file_name) != std::string::npos) return true;
  }
  return false;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------------------- the shared suite

#define ZT_MOCK_STATIC_CASE(name)                                                                  \
  ZT_TEST(mock_static, name) {                                                                     \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(mock_plugin(), false); \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_STATIC_CASES(ZT_MOCK_STATIC_CASE)

#define ZT_MOCK_DEVICE_CASE(name)                                                                  \
  ZT_TEST(mock_device, name) {                                                                     \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(mock_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_DEVICE_CASES(ZT_MOCK_DEVICE_CASE)

// The operations of ABI 1.1, through the same two doors.
ZT_CONFORMANCE_OP_STATIC_CASES(ZT_MOCK_STATIC_CASE)
ZT_CONFORMANCE_OP_DEVICE_CASES(ZT_MOCK_DEVICE_CASE)

// ABI 1.10: uploads that overlap the compute. The mock copies at once, so these prove the rules; the data movement is the HIP plugin's.
ZT_CONFORMANCE_ASYNC_STATIC_CASES(ZT_MOCK_STATIC_CASE)
ZT_CONFORMANCE_ASYNC_DEVICE_CASES(ZT_MOCK_DEVICE_CASE)

// ABI 1.16: the device-memory counter, both ways. The mock holds no device memory, so by default it declines (the flag clear, context_memory
// Unsupported, the caller's bytes untouched: the cases read the flag and hold the mock to what it says). Then the same cases run with the mock
// asked to count (ZETHUS_MOCK_MEMORY_COUNTERS=1), which is the whole path - the flag, the kit's checks, the host wrapper - without a card.
ZT_CONFORMANCE_MEMORY_STATIC_CASES(ZT_MOCK_STATIC_CASE)
ZT_CONFORMANCE_MEMORY_DEVICE_CASES(ZT_MOCK_DEVICE_CASE)

#define ZT_MOCK_COUNTING_STATIC_CASE(name)                                                         \
  ZT_TEST(mock_memory_counting_static, name) {                                                     \
    ::zethus::conformance::ScopedMockMemoryCounters counting("1");                                 \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(mock_plugin(), false); \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_MEMORY_STATIC_CASES(ZT_MOCK_COUNTING_STATIC_CASE)

#define ZT_MOCK_COUNTING_DEVICE_CASE(name)                                                        \
  ZT_TEST(mock_memory_counting, name) {                                                           \
    ::zethus::conformance::ScopedMockMemoryCounters counting("1");                                \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(mock_plugin(), true); \
    ::zethus::conformance::name(f);                                                               \
  }
ZT_CONFORMANCE_MEMORY_DEVICE_CASES(ZT_MOCK_COUNTING_DEVICE_CASE)

// ------------------------------------------------------------------------------------------ the mock itself

ZT_TEST(mock_backend, describes_itself_as_a_reference_not_a_device) {
  const auto d = mock_plugin().describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d.value().name, std::string("mock"));
  ZT_CHECK_EQ(d.value().vendor, std::string("reference"));
  ZT_CHECK(!d.value().device);
  ZT_CHECK(d.value().build_libraries.find("none") != std::string::npos);
}

ZT_TEST(mock_backend, lists_only_honest_implementations_by_default) {
  if (std::getenv("ZETHUS_MOCK_FAULTS") != nullptr) ZT_SKIP("ZETHUS_MOCK_FAULTS is set in this environment");
  const auto impls = mock_plugin().gemm_implementations();
  ZT_REQUIRE_OK(impls);
  ZT_REQUIRE_EQ(impls.value().size(), 2u);
  ZT_CHECK_EQ(impls.value()[0].name, std::string("reference_gemm"));
  ZT_CHECK_EQ(impls.value()[0].combos.size(), 7u);
  ZT_CHECK_EQ(impls.value()[1].name, std::string("reference_gemm_f32"));
  ZT_CHECK_EQ(impls.value()[1].combos.size(), 1u);
  for (const host::GemmImplementation& impl : impls.value()) ZT_CHECK(impl.strided_batch);
}

ZT_TEST(mock_backend, device_accounting_follows_allocations) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();
  const auto before = ctx.info();
  ZT_REQUIRE_OK(before);
  const std::uint64_t mib = std::uint64_t{1} << 20;

  auto buffer = ctx.allocate(mib);
  ZT_REQUIRE_OK(buffer);
  const auto during = ctx.info();
  ZT_REQUIRE_OK(during);
  ZT_CHECK_EQ(during.value().free_memory_bytes, before.value().free_memory_bytes - mib);
  ZT_CHECK_OK(buffer.value().free());
  const auto after = ctx.info();
  ZT_REQUIRE_OK(after);
  ZT_CHECK_EQ(after.value().free_memory_bytes, before.value().free_memory_bytes);

  // The pretend device is 4 GiB: more than that is OUT_OF_MEMORY, and the books stay as they were.
  ZT_CHECK_ERR(ctx.allocate(std::uint64_t{5} << 30), Errc::OutOfMemory);
  const auto last = ctx.info();
  ZT_REQUIRE_OK(last);
  ZT_CHECK_EQ(last.value().free_memory_bytes, before.value().free_memory_bytes);
}

// The pretend device has the size ZETHUS_MOCK_MEMORY_MB names when a context is made, whatever the variable said when the plugin was loaded: the tests of what a
// create does when the device is full make small ones, one after another, in a process that has made big ones. A value that is no number of mebibytes, or no
// positive one, or more than the mock will pretend to have, is no size, and the device is the default.
ZT_TEST(mock_backend, the_pretend_device_has_the_size_the_process_names_when_the_context_is_made) {
  if (std::getenv("ZETHUS_MOCK_MEMORY_MB") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_MB is set in this environment");
  const std::uint64_t mib = std::uint64_t{1} << 20;
  const std::uint64_t standard = std::uint64_t{4} << 30;
  const auto size_with = [&](const char* value) -> std::uint64_t {
    const ScopedProcessVariable named("ZETHUS_MOCK_MEMORY_MB", value);
    auto ctx = mock_plugin().create_context(0);
    ZT_REQUIRE_OK(ctx);
    const auto info = ctx.value().info();
    ZT_REQUIRE_OK(info);
    return info.value().total_memory_bytes;
  };
  ZT_CHECK_EQ(size_with(""), standard);  // unset (an empty value removes the variable)
  ZT_CHECK_EQ(size_with("1"), mib);
  ZT_CHECK_EQ(size_with("3"), 3 * mib);
  ZT_CHECK_EQ(size_with("16777216"), (std::uint64_t{1} << 24) * mib);  // the most it will pretend to have
  ZT_CHECK_EQ(size_with("16777217"), standard);
  for (const char* no_size : {"0", "-4", "banana", "12MB", "99999999999"}) ZT_CHECK_EQ(size_with(no_size), standard);
  ZT_CHECK_EQ(size_with(""), standard);  // and the scope of the variable ended with each of them

  // a full device says so in the words the tests that walk a create over one read
  const ScopedProcessVariable one("ZETHUS_MOCK_MEMORY_MB", "1");
  auto ctx = mock_plugin().create_context(0);
  ZT_REQUIRE_OK(ctx);
  auto all = ctx.value().allocate(mib);
  ZT_REQUIRE_OK(all);
  auto refused = ctx.value().allocate(1);
  ZT_CHECK_ERR_MSG(refused, Errc::OutOfMemory, "the mock device has 0 bytes free; 1 were requested");
}

// ZETHUS_MOCK_MEMORY_BYTES names the size to the byte (a test that refuses one allocation of a known size among smaller ones needs that
// fineness): read as each context is made like the mebibytes, and it beats them. No number of bytes is no size.
ZT_TEST(mock_backend, the_pretend_device_can_be_sized_to_the_byte) {
  if (std::getenv("ZETHUS_MOCK_MEMORY_BYTES") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_BYTES is set in this environment");
  const std::uint64_t mib = std::uint64_t{1} << 20;
  const ScopedProcessVariable coarse("ZETHUS_MOCK_MEMORY_MB", "3");
  {
    const ScopedProcessVariable bytes("ZETHUS_MOCK_MEMORY_BYTES", "5000");
    auto ctx = mock_plugin().create_context(0);
    ZT_REQUIRE_OK(ctx);
    const auto info = ctx.value().info();
    ZT_REQUIRE_OK(info);
    ZT_CHECK_EQ(info.value().total_memory_bytes, std::uint64_t{5000});
    auto most = ctx.value().allocate(4000);
    ZT_REQUIRE_OK(most);
    ZT_CHECK_ERR(ctx.value().allocate(1001), Errc::OutOfMemory);
    auto rest = ctx.value().allocate(1000);
    ZT_REQUIRE_OK(rest);
    ZT_CHECK_ERR(ctx.value().allocate(1), Errc::OutOfMemory);
  }
  for (const char* no_size : {"0", "-4", "banana"}) {
    const ScopedProcessVariable named("ZETHUS_MOCK_MEMORY_BYTES", no_size);
    auto ctx = mock_plugin().create_context(0);
    ZT_REQUIRE_OK(ctx);
    const auto info = ctx.value().info();
    ZT_REQUIRE_OK(info);
    ZT_CHECK_EQ(info.value().total_memory_bytes, 3 * mib);  // the mebibytes stand
  }
}

ZT_TEST(mock_backend, fresh_buffers_are_not_zeroed) {
  // Device memory has no defined contents; the mock poisons it so a test that assumed zeros fails.
  Fixture f = Fixture::make(mock_plugin(), true);
  auto buffer = f.ctx().allocate(32);
  ZT_REQUIRE_OK(buffer);
  std::vector<std::byte> bytes(32);
  ZT_REQUIRE_OK(f.ctx().download(buffer.value(), 0, bytes));
  for (std::byte b : bytes) ZT_CHECK(b == std::byte{0xCD});
}

ZT_TEST(mock_backend, buffer_handles_survive_seventy_thousand_reuse_cycles) {
  // One slot is allocated and freed over and over, enough to exhaust a 16-bit generation counter. The
  // very first handle has to stay dead the whole time, and the context has to keep working.
  Fixture f = Fixture::make(mock_plugin(), true);
  const zethus_backend_api& api = f.ctx().api();
  zethus_context* ctx = f.ctx().raw();

  zethus_buffer first = 0;
  ZT_REQUIRE_EQ(api.buffer_alloc(ctx, 16, &first, nullptr), ZETHUS_OK);
  ZT_REQUIRE_EQ(api.buffer_free(ctx, first, nullptr), ZETHUS_OK);

  bool broken = false;
  for (int i = 0; i < 70000 && !broken; ++i) {
    zethus_buffer h = 0;
    broken = api.buffer_alloc(ctx, 16, &h, nullptr) != ZETHUS_OK || h == 0 || h == first;
    broken = broken || api.buffer_free(ctx, h, nullptr) != ZETHUS_OK;
    broken = broken || api.buffer_free(ctx, h, nullptr) != ZETHUS_ERROR_INVALID_HANDLE;
    if (i % 2048 == 0) broken = broken || api.buffer_free(ctx, first, nullptr) != ZETHUS_ERROR_INVALID_HANDLE;
  }
  ZT_CHECK(!broken);
  ZT_CHECK_EQ(api.buffer_free(ctx, first, nullptr), ZETHUS_ERROR_INVALID_HANDLE);
  zethus_buffer fresh = 0;
  ZT_CHECK_EQ(api.buffer_alloc(ctx, 16, &fresh, nullptr), ZETHUS_OK);
  ZT_CHECK(fresh != 0 && fresh != first);
}

ZT_TEST(mock_backend, many_live_contexts_keep_their_buffers_apart) {
  const host::Plugin plugin = mock_plugin();
  constexpr int kContexts = 300;
  std::vector<host::Context> contexts;
  std::vector<host::Buffer> buffers;
  contexts.reserve(kContexts);
  buffers.reserve(kContexts);
  for (int i = 0; i < kContexts; ++i) {
    auto ctx = plugin.create_context(0);
    ZT_REQUIRE_OK(ctx);
    contexts.push_back(std::move(ctx).value());
    auto buffer = contexts.back().allocate(16);
    ZT_REQUIRE_OK(buffer);
    buffers.push_back(std::move(buffer).value());
  }

  // Every context handle and every buffer handle is different, even though each context's first buffer
  // sits in the same slot of its own table.
  std::set<std::uintptr_t> context_ids;
  std::set<zethus_buffer> buffer_ids;
  for (int i = 0; i < kContexts; ++i) {
    context_ids.insert(reinterpret_cast<std::uintptr_t>(contexts[static_cast<std::size_t>(i)].raw()));
    buffer_ids.insert(buffers[static_cast<std::size_t>(i)].raw());
  }
  ZT_CHECK_EQ(context_ids.size(), static_cast<std::size_t>(kContexts));
  ZT_CHECK_EQ(buffer_ids.size(), static_cast<std::size_t>(kContexts));

  // A handle from context j is refused by context i, and refusing it changes nothing in j.
  const zethus_backend_api& api = plugin.api();
  const std::vector<std::byte> bytes(8, std::byte{0x5A});
  bool crossed = false;
  for (int i = 0; i < kContexts && !crossed; ++i) {
    const int j = (i * 7 + 1) % kContexts;
    if (i == j) continue;
    const auto ui = static_cast<std::size_t>(i);
    const auto uj = static_cast<std::size_t>(j);
    crossed = api.buffer_upload(contexts[ui].raw(), buffers[uj].raw(), 0, bytes.data(), 8, nullptr) != ZETHUS_ERROR_INVALID_HANDLE ||
              api.buffer_free(contexts[ui].raw(), buffers[uj].raw(), nullptr) != ZETHUS_ERROR_INVALID_HANDLE;
  }
  ZT_CHECK(!crossed);

  // Destroy every other context out of order; the rest keep working.
  for (std::size_t i = 0; i < contexts.size(); i += 2) ZT_CHECK_OK(contexts[i].destroy());
  bool survivors_ok = true;
  for (std::size_t i = 1; i < contexts.size(); i += 2) {
    survivors_ok = survivors_ok && contexts[i].upload(buffers[i], 0, bytes).ok();
    std::vector<std::byte> back(8);
    survivors_ok = survivors_ok && contexts[i].download(buffers[i], 0, back).ok() && back == bytes;
  }
  ZT_CHECK(survivors_ok);
}

ZT_TEST(mock_backend, static_queries_are_thread_safe) {
  const host::Plugin plugin = mock_plugin();
  Spec s;
  finalize(s);
  const zethus_gemm_desc desc = to_desc(s);
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&] {
      for (int i = 0; i < 300; ++i) {
        const auto d = plugin.describe();
        if (!d.ok() || d.value().name != "mock") ++failures;
        const auto impls = plugin.gemm_implementations();
        if (!impls.ok() || impls.value().empty()) ++failures;
        if (!plugin.gemm_check(desc).ok()) ++failures;
      }
    });
  }
  for (std::thread& w : workers) w.join();
  ZT_CHECK_EQ(failures.load(), 0);
}

ZT_TEST(mock_backend, contexts_come_and_go_on_many_threads) {
  const host::Plugin plugin = mock_plugin();
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t] {
      for (int i = 0; i < 100; ++i) {
        auto ctx = plugin.create_context(0);
        if (!ctx.ok()) {
          ++failures;
          continue;
        }
        auto buffer = ctx.value().allocate(64);
        if (!buffer.ok()) {
          ++failures;
          continue;
        }
        const std::vector<std::byte> bytes(64, static_cast<std::byte>(t * 16 + (i & 15)));
        std::vector<std::byte> back(64);
        if (!ctx.value().upload(buffer.value(), 0, bytes).ok() || !ctx.value().download(buffer.value(), 0, back).ok() ||
            back != bytes) {
          ++failures;
        }
        if (!ctx.value().destroy().ok()) ++failures;
      }
    });
  }
  for (std::thread& w : workers) w.join();
  ZT_CHECK_EQ(failures.load(), 0);
}

// ---------------------------------------------------------------------------------------- the host wrapper

ZT_TEST(host_wrapper, finds_plugins_by_file_name) {
  const std::vector<std::string> names = host::discover_plugins(ZETHUS_BIN_DIR);
  ZT_CHECK(std::find(names.begin(), names.end(), "mock") != names.end());
#if defined(_WIN32)
  ZT_CHECK_EQ(host::plugin_file_name("mock"), std::string("zethus_backend_mock.dll"));
#else
  ZT_CHECK_EQ(host::plugin_file_name("mock"), std::string("libzethus_backend_mock.so"));
#endif
  ZT_CHECK(host::plugin_path("/some/dir", "mock").filename() == std::filesystem::path(host::plugin_file_name("mock")));
  ZT_CHECK(host::discover_plugins(std::filesystem::path(ZETHUS_BIN_DIR) / "no_such_directory").empty());
}

ZT_TEST(host_wrapper, refuses_what_is_not_a_plugin) {
  ZT_CHECK(!host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "does_not_exist")).ok());
#if defined(_WIN32)
  const char* root = std::getenv("SystemRoot");
  if (root == nullptr) ZT_SKIP("SystemRoot is not set");
  const auto loaded = host::Plugin::load(std::filesystem::path(root) / "System32" / "kernel32.dll");
  ZT_CHECK_ERR_MSG(loaded, Errc::NotFound, "not a backend plugin");
#endif
}

ZT_TEST(host_wrapper, a_plugin_library_stays_loaded_and_a_second_load_reuses_it) {
  // A copy under a name no other test in this binary has used, so this is its first load.
  const std::filesystem::path copy_dir = zt::scratch_dir() / "pinned_plugin";
  std::filesystem::create_directories(copy_dir);
  const std::string module_name = host::plugin_file_name("pinprobe");
  const std::filesystem::path copy = copy_dir / module_name;
  std::filesystem::copy_file(host::plugin_path(ZETHUS_BIN_DIR, "mock"), copy,
                             std::filesystem::copy_options::overwrite_existing);
  ZT_CHECK(!module_mapped(module_name));

  const zethus_backend_api* first_table = nullptr;
  {
    auto first = host::Plugin::load(copy);
    ZT_REQUIRE_OK(first);
    ZT_CHECK(module_mapped(module_name));
    first_table = &first.value().api();
  }  // the Plugin is gone; the library is not: its code has run and it keeps state of its own
  ZT_CHECK(module_mapped(module_name));

  auto second = host::Plugin::load(copy);
  ZT_REQUIRE_OK(second);
  ZT_CHECK(&second.value().api() == first_table);  // one table in the library's static storage, reused
  ZT_CHECK_OK(second.value().describe());
}

ZT_TEST(host_wrapper, moved_from_and_destroyed_objects_report_errors) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context moved = std::move(*f.context);
  f.context.reset();
  ZT_CHECK_OK(moved.synchronize());

  auto buffer = moved.allocate(16);
  ZT_REQUIRE_OK(buffer);
  host::Buffer other = std::move(buffer).value();
  ZT_CHECK_OK(other.free());
  ZT_CHECK_ERR(other.free(), Errc::InvalidHandle);  // already freed

  auto kept = moved.allocate(16);
  ZT_REQUIRE_OK(kept);
  host::Buffer outlives = std::move(kept).value();
  ZT_CHECK_OK(moved.destroy());
  ZT_CHECK_ERR(moved.destroy(), Errc::InvalidHandle);   // destroyed twice
  ZT_CHECK_ERR(moved.synchronize(), Errc::InvalidHandle);
  ZT_CHECK_ERR(moved.allocate(16), Errc::InvalidHandle);
  ZT_CHECK_OK(outlives.free());  // the context already released it; freeing is a quiet no-op
}

ZT_TEST(host_wrapper, a_context_counts_the_waits_for_the_device_it_made) {
  Fixture f = Fixture::make(mock_plugin(), true);
  ZT_CHECK_EQ(f.context->synchronize_count(), std::uint64_t{0});
  ZT_CHECK_OK(f.context->synchronize());
  ZT_CHECK_OK(f.context->synchronize());
  ZT_CHECK_EQ(f.context->synchronize_count(), std::uint64_t{2});
  Fixture other = Fixture::make(mock_plugin(), true);  // each context counts its own
  ZT_CHECK_EQ(other.context->synchronize_count(), std::uint64_t{0});
  ZT_CHECK_OK(other.context->synchronize());
  ZT_CHECK_EQ(other.context->synchronize_count(), std::uint64_t{1});
  ZT_CHECK_EQ(f.context->synchronize_count(), std::uint64_t{2});

  host::Context moved = std::move(*f.context);  // the count goes with the context; the one moved from has none, and a wait it refuses is not counted
  ZT_CHECK_EQ(moved.synchronize_count(), std::uint64_t{2});
  ZT_CHECK_EQ(f.context->synchronize_count(), std::uint64_t{0});  // NOLINT: moved from
  ZT_CHECK_ERR(f.context->synchronize(), Errc::InvalidHandle);
  ZT_CHECK_EQ(f.context->synchronize_count(), std::uint64_t{0});

  ZT_CHECK_OK(moved.destroy());  // a destroyed context refuses the wait, and keeps what it counted
  ZT_CHECK_ERR(moved.synchronize(), Errc::InvalidHandle);
  ZT_CHECK_EQ(moved.synchronize_count(), std::uint64_t{2});
}

ZT_TEST(host_wrapper, abi_errors_carry_text_and_vendor_fields_and_never_read_past_the_record) {
  zethus_error record;
  zethus_error_init(&record);
  record.status = ZETHUS_ERROR_DEVICE;
  record.vendor_code = 700;
  std::memcpy(record.vendor_api, "hipMemcpy", sizeof "hipMemcpy");
  std::memcpy(record.message, "the copy failed", sizeof "the copy failed");
  const Error e = host::abi_error("buffer_upload", ZETHUS_ERROR_DEVICE, record);
  ZT_CHECK(e.code == Errc::Device);
  ZT_CHECK_EQ(e.message, std::string("buffer_upload: the copy failed"));
  ZT_CHECK_EQ(e.vendor_api, std::string("hipMemcpy"));
  ZT_CHECK_EQ(e.vendor_code, 700ll);

  // A record too small to hold text yields the status alone.
  zethus_error tiny = record;
  tiny.struct_size = 8;
  const Error t = host::abi_error("buffer_upload", ZETHUS_ERROR_DEVICE, tiny);
  ZT_CHECK_EQ(t.message, std::string("buffer_upload: status 4"));
  ZT_CHECK(t.vendor_api.empty());

  // A plugin that forgot the terminator cannot make the host read past the field.
  zethus_error unterminated;
  zethus_error_init(&unterminated);
  std::memset(unterminated.message, 'x', sizeof unterminated.message);
  const Error u = host::abi_error("call", ZETHUS_ERROR_INTERNAL, unterminated);
  ZT_CHECK_EQ(u.message.size(), std::string("call: ").size() + sizeof(unterminated.message));

  // A status no table defines is a plugin defect.
  ZT_CHECK(host::abi_error("call", 424242, record).code == Errc::Internal);
}

// What the host holds a plugin's function table to (host::check_api_table, the check Plugin::load makes). The table only grows at the end, so
// a plugin that was not rebuilt after ABI 1.16 appended context_memory hands a 1.15 table, and the host must refuse it by name rather than
// call through a pointer the table does not have.
ZT_TEST(host_wrapper, a_table_older_than_the_host_is_refused_and_the_message_names_both_revisions) {
  const zethus_backend_api good = mock_plugin().api();  // a copy of a table of this host's own revision
  ZT_CHECK_OK(host::check_api_table(good));
  ZT_CHECK_EQ(good.abi_minor, static_cast<std::uint32_t>(ZETHUS_ABI_VERSION_MINOR));
  const std::string host_revision = std::to_string(ZETHUS_ABI_VERSION_MAJOR) + "." + std::to_string(ZETHUS_ABI_VERSION_MINOR);
  const std::string older_minor = std::to_string(ZETHUS_ABI_VERSION_MINOR - 1);
  auto names = [](const Status& refused, std::initializer_list<std::string> parts) {
    if (refused.ok()) return false;
    for (const std::string& part : parts) {
      if (refused.error().message.find(part) == std::string::npos) return false;
    }
    return true;
  };

  // (1) What a plugin built before the last append hands over: a table of the older length, claiming the older minor, without the new entry.
  zethus_backend_api stale = good;
  stale.abi_minor = ZETHUS_ABI_VERSION_MINOR - 1;
  stale.struct_size = static_cast<std::uint32_t>(offsetof(zethus_backend_api, context_memory));
  stale.context_memory = nullptr;
  const Status short_table = host::check_api_table(stale);
  ZT_CHECK_ERR(short_table, Errc::Version);
  ZT_CHECK(names(short_table, {std::to_string(stale.struct_size) + " bytes", "ABI " + host_revision,
                               "at least " + std::to_string(sizeof(zethus_backend_api))}));

  // (2) A full-length table that claims the older minor (a plugin that grew the table and forgot to say so): both revisions in the message.
  zethus_backend_api claims_older = good;
  claims_older.abi_minor = ZETHUS_ABI_VERSION_MINOR - 1;
  const Status older = host::check_api_table(claims_older);
  ZT_CHECK_ERR(older, Errc::Version);
  ZT_CHECK(names(older, {"ABI " + std::to_string(ZETHUS_ABI_VERSION_MAJOR) + "." + older_minor, "host speaks " + host_revision}));

  // (3) Another major revision is refused the same way.
  zethus_backend_api other_major = good;
  other_major.abi_major = ZETHUS_ABI_VERSION_MAJOR + 1;
  ZT_CHECK_ERR(host::check_api_table(other_major), Errc::Version);

  // (4) A newer minor is accepted: the host only reads entries it knows, and the table only ever grows at the end.
  zethus_backend_api newer = good;
  newer.abi_minor = ZETHUS_ABI_VERSION_MINOR + 1;
  ZT_CHECK_OK(host::check_api_table(newer));

  // (5) A null entry anywhere is a plugin defect, the newest entry included.
  zethus_backend_api no_memory = good;
  no_memory.context_memory = nullptr;
  ZT_CHECK_ERR(host::check_api_table(no_memory), Errc::Internal);
  zethus_backend_api no_describe = good;
  no_describe.describe = nullptr;
  ZT_CHECK_ERR(host::check_api_table(no_describe), Errc::Internal);
}

// ------------------------------------------------------------------------------- the device-memory counter (ABI 1.16)

ZT_TEST(mock_memory, declines_unless_asked_and_says_so_without_a_context) {
  if (std::getenv("ZETHUS_MOCK_MEMORY_COUNTERS") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_COUNTERS is set in this environment");
  const auto d = mock_plugin().describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK(!d.value().memory_counters);  // the answer a host reads before it makes a context
  Fixture f = Fixture::make(mock_plugin(), true);
  ZT_CHECK_ERR(f.ctx().device_memory(), Errc::Unsupported);
}

ZT_TEST(mock_memory, the_flag_follows_the_knob_at_every_question) {
  // The plugin reads the variable when it is asked, not when it was loaded, so a test can turn counting on for a scope and off again.
  if (std::getenv("ZETHUS_MOCK_MEMORY_COUNTERS") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_COUNTERS is set in this environment");
  const host::Plugin plugin = mock_plugin();
  const auto before = plugin.describe();
  ZT_REQUIRE_OK(before);
  ZT_CHECK(!before.value().memory_counters);
  {
    ScopedMockMemoryCounters counting("1");
    const auto during = plugin.describe();
    ZT_REQUIRE_OK(during);
    ZT_CHECK(during.value().memory_counters);
    ZT_CHECK(!during.value().device);  // the other bit did not move
  }
  const auto after = plugin.describe();
  ZT_REQUIRE_OK(after);
  ZT_CHECK(!after.value().memory_counters);
}

ZT_TEST(mock_memory, a_lying_mode_is_a_word_it_does_not_know_without_the_fault_injectors) {
  // The faulty modes ride on ZETHUS_MOCK_FAULTS=1 like the faulting GEMMs; in a process without it they read as the default, which declines.
  if (std::getenv("ZETHUS_MOCK_FAULTS") != nullptr) ZT_SKIP("ZETHUS_MOCK_FAULTS is set in this environment");
  if (std::getenv("ZETHUS_MOCK_MEMORY_COUNTERS") != nullptr) ZT_SKIP("ZETHUS_MOCK_MEMORY_COUNTERS is set in this environment");
  for (const char* mode : {"flag_only", "silent_zero", "peak_below_live", "frees_over_allocations", "live_below_buffers",
                           "allocations_not_counted", "frees_not_counted", "unflagged", "no such mode"}) {
    ScopedMockMemoryCounters lie(mode);
    const auto d = mock_plugin().describe();
    ZT_REQUIRE_OK(d);
    ZT_CHECK(!d.value().memory_counters);
  }
}

ZT_TEST(mock_memory_counting, counts_exactly_the_bytes_it_was_asked_for) {
  ScopedMockMemoryCounters counting("1");
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;

  const auto empty = ctx.device_memory();
  ZT_REQUIRE_OK(empty);
  ZT_CHECK_EQ(empty.value().live_bytes, std::uint64_t{0});  // a context with nothing in it says zero, and that is a measurement
  ZT_CHECK_EQ(empty.value().peak_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(empty.value().allocations, std::uint64_t{0});
  ZT_CHECK_EQ(empty.value().frees, std::uint64_t{0});

  auto a = ctx.allocate(1 * mib);
  auto b = ctx.allocate(3 * mib);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  const auto both = ctx.device_memory();
  ZT_REQUIRE_OK(both);
  ZT_CHECK_EQ(both.value().live_bytes, 4 * mib);
  ZT_CHECK_EQ(both.value().peak_bytes, 4 * mib);
  ZT_CHECK_EQ(both.value().allocations, std::uint64_t{2});
  ZT_CHECK_EQ(both.value().frees, std::uint64_t{0});

  // Its own accounting of the pretend device says the same: the total less what is free is what the counter holds.
  const auto info = ctx.info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK_EQ(info.value().total_memory_bytes - info.value().free_memory_bytes, both.value().live_bytes);

  ZT_REQUIRE_OK(b.value().free());
  const auto one = ctx.device_memory();
  ZT_REQUIRE_OK(one);
  ZT_CHECK_EQ(one.value().live_bytes, 1 * mib);
  ZT_CHECK_EQ(one.value().peak_bytes, 4 * mib);  // the high-water mark stays
  ZT_CHECK_EQ(one.value().allocations, std::uint64_t{2});
  ZT_CHECK_EQ(one.value().frees, std::uint64_t{1});

  // An allocation the device refuses is not counted.
  ZT_CHECK_ERR(ctx.allocate(std::uint64_t{5} << 30), Errc::OutOfMemory);
  const auto refused = ctx.device_memory();
  ZT_REQUIRE_OK(refused);
  ZT_CHECK_EQ(refused.value().allocations, std::uint64_t{2});
  ZT_CHECK_EQ(refused.value().live_bytes, 1 * mib);

  // The wrapper's own books and the plugin's agree here, where nothing is allocated but through the wrapper.
  const host::AllocationStats mine = ctx.allocation_stats();
  ZT_CHECK_EQ(mine.live_bytes, refused.value().live_bytes);
  ZT_CHECK_EQ(mine.peak_live_bytes, refused.value().peak_bytes);
  ZT_CHECK_EQ(mine.allocations, refused.value().allocations);
  ZT_CHECK_EQ(mine.frees, refused.value().frees);
}

ZT_TEST(mock_memory_counting, contexts_count_separately) {
  ScopedMockMemoryCounters counting("1");
  Fixture first = Fixture::make(mock_plugin(), true);
  Fixture second = Fixture::make(mock_plugin(), true);
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;
  auto held = first.ctx().allocate(2 * mib);
  ZT_REQUIRE_OK(held);
  const auto in_first = first.ctx().device_memory();
  const auto in_second = second.ctx().device_memory();
  ZT_REQUIRE_OK(in_first);
  ZT_REQUIRE_OK(in_second);
  ZT_CHECK_EQ(in_first.value().live_bytes, 2 * mib);
  ZT_CHECK_EQ(in_second.value().live_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(in_second.value().allocations, std::uint64_t{0});
}

ZT_TEST(mock_memory_counting, destroying_a_context_ends_its_counters_and_a_new_one_starts_at_zero) {
  ScopedMockMemoryCounters counting("1");
  constexpr std::uint64_t mib = std::uint64_t{1} << 20;
  {
    Fixture used = Fixture::make(mock_plugin(), true);
    auto held = used.ctx().allocate(2 * mib);
    ZT_REQUIRE_OK(held);
    ZT_REQUIRE_OK(used.ctx().device_memory());
  }  // the context and its buffer are gone
  Fixture fresh = Fixture::make(mock_plugin(), true);
  const auto m = fresh.ctx().device_memory();
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m.value().live_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(m.value().peak_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(m.value().allocations, std::uint64_t{0});
}

// ------------------------------------------------------------------ the copy counters (the side-channel export)

using CopyStatsFn = zethus_status (*)(zethus_context*, zethus_context_copy_stats*, zethus_error*);

// The counters a copy moves. A reading in which none of them changed says that no copy was made.
bool no_copy_moved(const host::CopyStats& d) {
  return d.calls == 0 && d.bytes == 0 && d.submits == 0 && d.submit_bytes == 0 && d.sync_uploads == 0 && d.sync_upload_bytes == 0 &&
         d.downloads == 0 && d.download_bytes == 0;
}

const std::vector<std::byte> hundred_bytes(100, std::byte{0x5A});

ZT_TEST(mock_copy_stats, a_new_context_has_made_no_copies) {
  Fixture f = Fixture::make(mock_plugin(), true);
  const auto s = f.ctx().copy_stats();
  ZT_REQUIRE_OK(s);
  const host::CopyStats& c = s.value();
  ZT_CHECK_EQ(c.struct_size, static_cast<std::uint32_t>(sizeof(host::CopyStats)));
  ZT_CHECK_EQ(ZETHUS_CONTEXT_COPY_STATS_SIZE_1, static_cast<std::uint32_t>(sizeof(host::CopyStats)));
  ZT_CHECK_EQ(c.reserved, 0u);
  ZT_CHECK_EQ(c.reserved2, 0u);
  ZT_CHECK(no_copy_moved(c));
  ZT_CHECK_EQ(c.syncs, std::uint64_t{0});
  ZT_CHECK_EQ(c.slot_opens, std::uint64_t{0});
  ZT_CHECK_EQ(c.slots_in_flight_peak, 0u);
}

ZT_TEST(mock_copy_stats, every_copy_is_one_call_and_one_submission_and_the_delta_is_the_jobs_own) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();
  auto dst = ctx.allocate(4096);
  ZT_REQUIRE_OK(dst);
  const auto before = ctx.copy_stats();
  ZT_REQUIRE_OK(before);

  ZT_REQUIRE_OK(ctx.upload(dst.value(), 0, std::span<const std::byte>(hundred_bytes)));
  // The buffer was used since the last synchronization, so the asynchronous copies name the mark taken after that use (ABI 1.10).
  const auto mark = ctx.mark();
  ZT_REQUIRE_OK(mark);
  ZT_REQUIRE_OK(ctx.upload_async(dst.value(), 256, std::span<const std::byte>(hundred_bytes), mark.value()));
  ZT_REQUIRE_OK(ctx.upload_async(dst.value(), 512, std::span<const std::byte>(hundred_bytes), mark.value()));
  ZT_REQUIRE_OK(ctx.fence_uploads());
  std::vector<std::byte> back(100);
  ZT_REQUIRE_OK(ctx.download(dst.value(), 0, std::span<std::byte>(back)));
  ZT_REQUIRE_OK(ctx.synchronize());

  const auto after = ctx.copy_stats();
  ZT_REQUIRE_OK(after);
  // The mock has one stream: a request is one submission. A device backend that splits a request over pieces reports more submissions
  // than calls, which is the number the host's own calls cannot give.
  ZT_CHECK_EQ(after.value().sync_uploads, std::uint64_t{1});
  ZT_CHECK_EQ(after.value().sync_upload_bytes, std::uint64_t{100});
  ZT_CHECK_EQ(after.value().calls, std::uint64_t{2});
  ZT_CHECK_EQ(after.value().bytes, std::uint64_t{200});
  ZT_CHECK_EQ(after.value().submits, std::uint64_t{3});
  ZT_CHECK_EQ(after.value().submit_bytes, std::uint64_t{300});
  ZT_CHECK_EQ(after.value().downloads, std::uint64_t{1});
  ZT_CHECK_EQ(after.value().download_bytes, std::uint64_t{100});
  ZT_CHECK_EQ(after.value().syncs, std::uint64_t{1});

  // Two readings of a context that lives across jobs: the difference is the job's own...
  const host::CopyStats job = host::copy_stats_delta(before.value(), after.value());
  ZT_CHECK_EQ(job.sync_uploads, std::uint64_t{1});
  ZT_CHECK_EQ(job.calls, std::uint64_t{2});
  ZT_CHECK_EQ(job.submits, std::uint64_t{3});
  ZT_CHECK_EQ(job.submit_bytes, std::uint64_t{300});
  ZT_CHECK_EQ(job.downloads, std::uint64_t{1});
  ZT_CHECK_EQ(job.syncs, std::uint64_t{1});
  ZT_CHECK_EQ(job.struct_size, static_cast<std::uint32_t>(sizeof(host::CopyStats)));
  // ...a reading that follows no copy is zero, and a high-water mark is carried as it is (it has no delta)...
  const host::CopyStats idle = host::copy_stats_delta(after.value(), after.value());
  ZT_CHECK(no_copy_moved(idle));
  ZT_CHECK_EQ(idle.syncs, std::uint64_t{0});
  ZT_CHECK_EQ(idle.slots_in_flight_peak, after.value().slots_in_flight_peak);
  // ...and counters that went backwards (a replaced context) read as zero, never as a huge number.
  const host::CopyStats backwards = host::copy_stats_delta(after.value(), before.value());
  ZT_CHECK(no_copy_moved(backwards));
  ZT_CHECK_EQ(backwards.syncs, std::uint64_t{0});
}

ZT_TEST(mock_copy_stats, a_call_that_copies_nothing_or_is_refused_moves_no_counter) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();
  auto dst = ctx.allocate(4096);
  ZT_REQUIRE_OK(dst);
  const auto before = ctx.copy_stats();
  ZT_REQUIRE_OK(before);

  ZT_REQUIRE_OK(ctx.upload(dst.value(), 0, std::span<const std::byte>()));  // zero bytes: the device is not asked
  // Past the end of the buffer: refused before the plugin is asked.
  ZT_CHECK_ERR(ctx.upload(dst.value(), 4096 - 50, std::span<const std::byte>(hundred_bytes)), Errc::InvalidArgument);
  std::vector<std::byte> back(100);
  ZT_CHECK_ERR(ctx.download(dst.value(), 4096 - 50, std::span<std::byte>(back)), Errc::InvalidArgument);
  const auto after = ctx.copy_stats();
  ZT_REQUIRE_OK(after);
  ZT_CHECK(no_copy_moved(host::copy_stats_delta(before.value(), after.value())));
}

ZT_TEST(mock_copy_stats, contexts_count_separately) {
  Fixture first = Fixture::make(mock_plugin(), true);
  Fixture second = Fixture::make(mock_plugin(), true);
  auto a = first.ctx().allocate(4096);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(first.ctx().upload(a.value(), 0, std::span<const std::byte>(hundred_bytes)));
  const auto in_first = first.ctx().copy_stats();
  const auto in_second = second.ctx().copy_stats();
  ZT_REQUIRE_OK(in_first);
  ZT_REQUIRE_OK(in_second);
  ZT_CHECK_EQ(in_first.value().submits, std::uint64_t{1});
  ZT_CHECK_EQ(in_second.value().submits, std::uint64_t{0});
}

ZT_TEST(mock_copy_stats, the_export_takes_the_rules_of_every_entry_point) {
  // Resolved by name, as the host resolves it.
  auto lib = DynLib::open(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(lib);
  const auto export_fn = lib.value().symbol_as<CopyStatsFn>("zethus_backend_copy_stats");
  ZT_REQUIRE_OK(export_fn);
  const CopyStatsFn read = export_fn.value();
  Fixture f = Fixture::make(mock_plugin(), true);
  zethus_context* ctx = f.ctx().raw();
  zethus_error record;
  zethus_error_init(&record);
  const auto status_of = [&](zethus_status s) { return static_cast<int>(s); };

  // A caller's sentinel: no honest answer fills every field with it.
  zethus_context_copy_stats sentinel;
  std::memset(&sentinel, 0xA7, sizeof sentinel);
  sentinel.struct_size = static_cast<std::uint32_t>(sizeof sentinel);
  const auto same = [](const zethus_context_copy_stats& a, const zethus_context_copy_stats& b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };

  ZT_CHECK_EQ(status_of(read(ctx, nullptr, &record)), static_cast<int>(ZETHUS_ERROR_INVALID_ARGUMENT));
  for (const std::uint32_t size : {0u, 4u, 8u, ZETHUS_CONTEXT_COPY_STATS_SIZE_1 - 1u}) {
    zethus_context_copy_stats s = sentinel;
    s.struct_size = size;
    const zethus_context_copy_stats was = s;
    ZT_CHECK_EQ(status_of(read(ctx, &s, &record)), static_cast<int>(ZETHUS_ERROR_INVALID_ARGUMENT));
    ZT_CHECK(same(s, was));  // a refusal leaves the caller's bytes as they were
  }
  zethus_context_copy_stats s = sentinel;
  zethus_context_copy_stats was = s;
  ZT_CHECK_EQ(status_of(read(nullptr, &s, &record)), static_cast<int>(ZETHUS_ERROR_INVALID_HANDLE));
  ZT_CHECK(same(s, was));
  auto second = f.plugin.create_context(0);
  ZT_REQUIRE_OK(second);
  zethus_context* stale = second.value().raw();
  ZT_REQUIRE_OK(second.value().destroy());
  ZT_CHECK_EQ(status_of(read(stale, &s, &record)), static_cast<int>(ZETHUS_ERROR_INVALID_HANDLE));
  ZT_CHECK(same(s, was));

  // A good reading: every field written (not one sentinel byte is left), the reserved words 0, struct_size the caller's, and the host
  // wrapper reads the same bytes.
  ZT_CHECK_EQ(status_of(read(ctx, &s, &record)), static_cast<int>(ZETHUS_OK));
  ZT_CHECK_EQ(s.struct_size, static_cast<std::uint32_t>(sizeof s));
  ZT_CHECK(s.reserved == 0 && s.reserved2 == 0);
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(&s);
  bool sentinel_left = false;
  for (std::size_t i = sizeof(std::uint32_t); i < sizeof s; ++i) sentinel_left = sentinel_left || bytes[i] == 0xA7;
  ZT_CHECK(!sentinel_left);
  const auto by_wrapper = f.ctx().copy_stats();
  ZT_REQUIRE_OK(by_wrapper);
  ZT_CHECK(same(s, by_wrapper.value()));
}

ZT_TEST(mock_copy_stats, a_plugin_without_the_export_is_unsupported_and_never_a_row_of_zeros) {
  // Built for this test (native/tests/CMakeLists.txt): the host reference arithmetic behind the same kit, from before the export existed.
  const std::filesystem::path file = std::filesystem::path(ZETHUS_BIN_DIR) / "test-only" / host::plugin_file_name("copyless");
  auto plugin = host::Plugin::load(file);
  ZT_REQUIRE_OK(plugin);
  const auto description = plugin.value().describe();
  ZT_REQUIRE_OK(description);
  ZT_CHECK_EQ(description.value().name, std::string("copyless"));
  auto ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  auto dst = ctx.value().allocate(4096);
  ZT_REQUIRE_OK(dst);
  std::vector<std::byte> back(100);
  ZT_REQUIRE_OK(ctx.value().upload(dst.value(), 0, std::span<const std::byte>(hundred_bytes)));  // the plugin works...
  ZT_REQUIRE_OK(ctx.value().download(dst.value(), 0, std::span<std::byte>(back)));
  ZT_CHECK(back == hundred_bytes);
  // ...and has no copy counters to read: the host says so, and never a row of zeros in their place.
  ZT_CHECK_ERR(ctx.value().copy_stats(), Errc::Unsupported);
  ZT_REQUIRE_OK(ctx.value().destroy());
  ZT_CHECK_ERR(ctx.value().copy_stats(), Errc::InvalidHandle);  // and nothing to read from a destroyed context either
}

ZT_TEST(mock_nvfp4, nvfp4_decode_through_context_matches_host_reference) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();

  // Create test layer: 2 rows x 16 cols
  // packed: 2 * 8 = 16 bytes
  std::vector<std::uint8_t> packed(16, 0x12);  // code 1 (0.5), code 2 (1.0)
  // scales: 512 bytes (1 tile: 128 rows x 4 groups)
  std::vector<std::uint8_t> scales(512, 0);
  scales[0] = 0x38;  // E4M3 scale 1.0 (sign 0, exp 7, mant 0 -> 1.0 * 2^0 = 1.0)
  scales[nvfp4::scale_offset(1, 0, 1)] = 0x38;

  auto b_packed = ctx.allocate(packed.size());
  ZT_REQUIRE_OK(b_packed);
  auto b_scales = ctx.allocate(scales.size());
  ZT_REQUIRE_OK(b_scales);
  // out: 2 rows * 16 cols * 2 bytes (BF16) = 64 bytes
  auto b_out = ctx.allocate(64);
  ZT_REQUIRE_OK(b_out);

  ZT_REQUIRE_OK(ctx.upload(b_packed.value(), 0, std::as_bytes(std::span(packed))));
  ZT_REQUIRE_OK(ctx.upload(b_scales.value(), 0, std::as_bytes(std::span(scales))));

  ZT_REQUIRE_OK(ctx.nvfp4_decode(b_packed.value(), b_scales.value(), 1.0F, b_out.value(), 2, 16, ZETHUS_DTYPE_BF16));


  std::vector<std::uint16_t> out(32, 0);
  ZT_REQUIRE_OK(ctx.download(b_out.value(), 0, std::as_writable_bytes(std::span(out))));

  // Code 1 is 0.5 -> BF16 0x3F00
  // Code 2 is 1.0 -> BF16 0x3F80
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 16; c += 2) {
      ZT_CHECK_EQ(out[r * 16 + c], 0x3F00u);
      ZT_CHECK_EQ(out[r * 16 + c + 1], 0x3F80u);
    }
  }
}


// ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT=k counts the asynchronous uploads alone: the synchronous uploads around them are not counted, so
// a run whose only asynchronous copies are one class of its own (a streamed block's) can have one of those refused. Like
// ZETHUS_MOCK_UPLOAD_FAIL_AT, it fails once, after half the bytes, as a device error.
ZT_TEST(mock_upload_faults, the_asynchronous_uploads_are_refused_on_their_own_count) {
  Fixture f = Fixture::make(mock_plugin(), true);
  host::Context& ctx = f.ctx();
  auto dst = ctx.allocate(4096);
  ZT_REQUIRE_OK(dst);
  ScopedProcessVariable fault("ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT", "3");
  // an asynchronous copy names the mark taken after the buffer's last use, and the next waits for the one before it
  const auto asynchronous = [&]() {
    const auto mark = ctx.mark();
    ZT_REQUIRE_OK(mark);
    return ctx.upload_async(dst.value(), 256, std::span<const std::byte>(hundred_bytes), mark.value());
  };
  const auto settled = [&]() {
    ZT_REQUIRE_OK(ctx.fence_uploads());
    ZT_REQUIRE_OK(ctx.synchronize());
  };
  for (int i = 0; i < 6; ++i) ZT_REQUIRE_OK(ctx.upload(dst.value(), 0, std::span<const std::byte>(hundred_bytes)));
  settled();
  ZT_REQUIRE_OK(asynchronous());
  settled();
  ZT_REQUIRE_OK(asynchronous());
  settled();
  Result<void> refused = asynchronous();  // the third asynchronous upload: the synchronous six were not counted
  ZT_REQUIRE(!refused);
  ZT_CHECK(refused.error().message.find("injected upload failure") != std::string::npos);
  settled();
  ZT_REQUIRE_OK(asynchronous());  // once
  settled();
  std::vector<std::byte> back(100);
  ZT_REQUIRE_OK(ctx.download(dst.value(), 256, std::span<std::byte>(back)));
  ZT_CHECK(back == hundred_bytes);
}
