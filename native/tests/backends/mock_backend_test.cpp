// The backend conformance suite against the host-only mock plugin, then what only the mock can show:
// its device accounting, how the handle tables behave under long use and many contexts, and the host
// wrapper's behaviour around a plugin. Every one of these runs on every build, on any machine.
//
// The mock lists only honest implementations here; the fault injectors live behind ZETHUS_MOCK_FAULTS
// and are exercised by mock_fault_test.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "async_upload_conformance.hpp"
#include "gemm_conformance_cases.hpp"
#include "ops_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin mock_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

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
