// zethus_backend_mock: a host-only backend plugin that implements the whole ABI with plain C++ and no
// vendor library. It exists for three reasons:
//
//   1. It is the golden for the conformance suite. The suite runs against this plugin on every build,
//      on any machine, and later against the real device plugins; a conformance failure on a device
//      plugin that the mock passes is a bug in the device plugin (or a deliberate, documented limit).
//   2. It exercises the shared adapter (handle tables, range checks, exception barrier, selection)
//      without a GPU, so those parts are verified before any device is involved.
//   3. It carries fault injection (the mock_fault_* implementations, listed only when the process sets
//      ZETHUS_MOCK_FAULTS=1) so the tests can prove that device failures, C++ exceptions and allocation
//      failures surface as the right status with the vendor fields filled, and never unwind into the
//      host. It can also be told not to have an operation (ZETHUS_MOCK_REFUSE_OPS=<kind numbers>), the
//      way a backend that predates one would, so a caller's fallback is tested without such a plugin.
//
// It does not count the device memory it holds (ABI 1.16) unless asked: its pretend device is host memory, so the honest answer is the
// flag clear and context_memory Unsupported. ZETHUS_MOCK_MEMORY_COUNTERS=1 makes it count the bytes it was asked for, per context, the way a
// device plugin does, so the host layers' use of the counter and the shared adapter's checks of it run on a machine with no card; with
// ZETHUS_MOCK_FAULTS=1 as well it can set the flag and then break the rules (see MemoryCounters below).
//
// It is not a fallback: nothing selects it unless the host loads it by name, it reports itself as a
// non-device backend, and its arithmetic is a triple loop.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "zethus/backend/adapter.hpp"
#include "zethus/backend/host_gemm.hpp"
#include "zethus/backend/host_ops.hpp"
#include "zethus/build_info.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/w4a8.hpp"
#include "zethus/runtime/strutil.hpp"

namespace {

using namespace zethus;
using namespace zethus::backend;

// The synchronize fault the host tests arm (zethus_mock_arm_sync_fault, exported below): how many synchronizes are left on the mock
// contexts of this process before one fails. Zero is disarmed.
std::atomic<int> g_sync_fault_left{0};

// The pretend device size. Allocations beyond it fail like a full device would.
constexpr std::uint64_t kDefaultMockMemoryBytes = 4ull << 30;

// A variable of the process's environment as it is now. The plugin has its own C runtime (every Zethus binary links the static one), whose copy
// of the environment is the one the process had when the plugin was loaded; a variable a test sets afterwards is in the process's block, which
// is what Windows is asked.
std::string process_env(const char* name) {
#if defined(_WIN32)
  char buffer[256];
  const DWORD length = GetEnvironmentVariableA(name, buffer, static_cast<DWORD>(sizeof buffer));
  if (length == 0 || length >= sizeof buffer) return {};
  return std::string(buffer, length);
#else
  const char* text = std::getenv(name);
  return text == nullptr ? std::string() : std::string(text);
#endif
}

// The architecture the mock reports in its device info: "host", unless the process sets ZETHUS_MOCK_ARCHITECTURE (read at each info(), so a test can have the
// code under test meet a device of another family for the length of a scope: an NVIDIA architecture such as sm_120 for the choices an Auto makes by architecture).
std::string mock_architecture() {
  const std::string text = process_env("ZETHUS_MOCK_ARCHITECTURE");
  return text.empty() ? std::string("host") : text;
}

// 4 GiB, unless the process sets ZETHUS_MOCK_MEMORY_MB, which is read as each context is made (so that a test can give the contexts it makes a size of
// their own for the length of a scope): the whole-model tests of the families whose blocks hold a gigabyte or more each (MiniMax H3 in float32 keeps the
// streaming block, the token refiner's block and the resident layers at once, about 4.2 GB) need a larger pretend device, and the host that runs them has
// the memory to back it; the tests of what a create does when the device is full need a small one. A value that does not parse as a positive number of MiB
// leaves the default.
std::uint64_t mock_memory_bytes() {
  const std::string text = process_env("ZETHUS_MOCK_MEMORY_MB");
  if (!text.empty()) {
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(text.c_str(), &end, 10);
    if (end != text.c_str() && *end == '\0' && mib > 0 && mib <= (1ull << 24)) return static_cast<std::uint64_t>(mib) << 20;
  }
  return kDefaultMockMemoryBytes;
}

// The operation kinds the process asks the mock not to have (ZETHUS_MOCK_REFUSE_OPS: kind numbers separated by commas or spaces, read at every
// question so that a test can set it for the length of a scope): how a test stands in for a backend that lacks an operation, to watch the
// caller fall back to what it does without. Nothing else changes: an operation not listed is served as ever.
std::string refused_ops_text() { return process_env("ZETHUS_MOCK_REFUSE_OPS"); }

// How the mock answers the device-memory counter of ABI 1.16, from ZETHUS_MOCK_MEMORY_COUNTERS (read at every question, like
// ZETHUS_MOCK_REFUSE_OPS, so a test can set it for the length of a scope). Unset, empty or a word it does not know: Declines, the honest
// answer of a backend whose "device" is host memory (the flag clear, context_memory Unsupported). "1": Counts, the bytes it was asked for.
// The rest set the flag and then break a rule of the counter, each one a way a counter can pretend; they are honoured only when the process
// has the fault injectors on (ZETHUS_MOCK_FAULTS=1, as for the faulting GEMMs) and otherwise read as Declines:
//   flag_only             the context declines although the flag is set;
//   silent_zero           every number is 0, whatever the context holds;
//   peak_below_live       the peak is one byte below the live bytes (when there are any);
//   frees_over_allocations  one more release than allocations;
//   live_below_buffers    one byte fewer live than the buffers the host holds (when there are any);
//   allocations_not_counted  no allocation or release is counted, the live bytes are;
//   frees_not_counted     the allocations are counted and the releases are not;
//   unflagged             the other direction: the context could answer and the flag is clear (the kit must still say Unsupported).
enum class MemoryCounters {
  Declines,
  Counts,
  FlagOnly,
  SilentZero,
  PeakBelowLive,
  FreesOverAllocations,
  LiveBelowBuffers,
  AllocationsNotCounted,
  FreesNotCounted,
  Unflagged
};

MemoryCounters memory_counter_mode(bool faults_enabled) {
  const std::string text = process_env("ZETHUS_MOCK_MEMORY_COUNTERS");
  if (text == "1") return MemoryCounters::Counts;
  if (!faults_enabled) return MemoryCounters::Declines;
  if (text == "flag_only") return MemoryCounters::FlagOnly;
  if (text == "silent_zero") return MemoryCounters::SilentZero;
  if (text == "peak_below_live") return MemoryCounters::PeakBelowLive;
  if (text == "frees_over_allocations") return MemoryCounters::FreesOverAllocations;
  if (text == "live_below_buffers") return MemoryCounters::LiveBelowBuffers;
  if (text == "allocations_not_counted") return MemoryCounters::AllocationsNotCounted;
  if (text == "frees_not_counted") return MemoryCounters::FreesNotCounted;
  if (text == "unflagged") return MemoryCounters::Unflagged;
  return MemoryCounters::Declines;
}

bool mock_refuses_op(int kind) {
  const std::string list = refused_ops_text();
  const char* text = list.c_str();
  while (*text != '\0') {
    if (*text < '0' || *text > '9') {
      ++text;
      continue;
    }
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (value == kind) return true;
    text = end;
  }
  return false;
}

class MockContext final : public DeviceContext {
 public:
  explicit MockContext(bool faults_enabled) : faults_enabled_(faults_enabled) {}

  Result<ContextInfo> info() override {
    ContextInfo out;
    out.device_name = "Zethus host reference (no device)";
    out.architecture = mock_architecture();
    out.total_memory_bytes = capacity_;
    out.free_memory_bytes = capacity_ - used_;
    out.runtime_version = "none";
    out.library_versions = "none";
    return out;
  }

  // Fault injection for the host tests, in the family of the faulting GEMMs: once zethus_mock_arm_sync_fault(k) has been called, the
  // k-th synchronize on a mock context of this process fails, with the record the faulting GEMMs give (a device error), and the counter
  // is spent. h3_block_test (a refused drain after a resident upload) is what it exists for.
  Status synchronize() override {
    int left = g_sync_fault_left.load();
    while (left > 0 && !g_sync_fault_left.compare_exchange_weak(left, left - 1)) {
    }
    if (left == 1) {
      Error e = make_error(Errc::Device, "injected synchronize failure");
      e.vendor_api = "mock_fault_injection";
      e.vendor_code = 4243;
      return e;
    }
    return {};
  }

  Result<void*> allocate(std::uint64_t bytes) override {
    if (bytes > capacity_ - used_) {
      return make_error(Errc::OutOfMemory, strf("the mock device has %llu bytes free; %llu were requested",
                                                static_cast<unsigned long long>(capacity_ - used_),
                                                static_cast<unsigned long long>(bytes)));
    }
    void* ptr = ::operator new(static_cast<std::size_t>(bytes), std::align_val_t{64}, std::nothrow);
    if (ptr == nullptr) return make_error(Errc::OutOfMemory, "the host could not back the mock device allocation");
    // Fresh device memory has no defined contents; make that visible rather than lucky.
    std::memset(ptr, 0xCD, static_cast<std::size_t>(bytes));
    live_.emplace(ptr, bytes);
    used_ += bytes;
    if (used_ > peak_) peak_ = used_;
    ++allocations_;
    return ptr;
  }

  Status release(void* device_ptr) override {
    const auto it = live_.find(device_ptr);
    if (it == live_.end()) return make_error(Errc::Internal, "the mock device was asked to free a pointer it does not own");
    used_ -= it->second;
    ::operator delete(device_ptr, std::align_val_t{64});
    live_.erase(it);
    ++frees_;
    return {};
  }

  // ABI 1.16, by the mode ZETHUS_MOCK_MEMORY_COUNTERS asks for (MemoryCounters above). The books are the bytes the host asked this context for.
  Result<DeviceMemoryStats> memory_stats() override {
    DeviceMemoryStats stats;
    stats.live_bytes = used_;
    stats.peak_bytes = peak_;
    stats.allocations = allocations_;
    stats.frees = frees_;
    switch (memory_counter_mode(faults_enabled_)) {
      case MemoryCounters::Counts: return stats;
      case MemoryCounters::FlagOnly:
        return make_error(Errc::Unsupported, "mock fault: the memory counter flag is set and the context declines");
      case MemoryCounters::SilentZero: return DeviceMemoryStats{};
      case MemoryCounters::PeakBelowLive:
        if (stats.live_bytes > 0) stats.peak_bytes = stats.live_bytes - 1;
        return stats;
      case MemoryCounters::FreesOverAllocations:
        stats.frees = stats.allocations + 1;
        return stats;
      case MemoryCounters::LiveBelowBuffers:
        if (stats.live_bytes > 0) stats.live_bytes -= 1;
        return stats;
      case MemoryCounters::AllocationsNotCounted:
        stats.allocations = 0;
        stats.frees = 0;
        return stats;
      case MemoryCounters::FreesNotCounted:
        stats.frees = 0;
        return stats;
      case MemoryCounters::Unflagged: return stats;  // the context answers; whether anyone hears it is the flag's business
      case MemoryCounters::Declines: break;
    }
    return make_error(Errc::Unsupported, "the mock does not count the device memory it holds (ZETHUS_MOCK_MEMORY_COUNTERS=1 makes it)");
  }

  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override {
    std::memcpy(device_dst, host_src, static_cast<std::size_t>(bytes));
    return {};
  }

  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override {
    std::memcpy(host_dst, device_src, static_cast<std::size_t>(bytes));
    return {};
  }

  ~MockContext() override {
    for (auto& entry : live_) ::operator delete(entry.first, std::align_val_t{64});
  }

 private:
  std::unordered_map<void*, std::uint64_t> live_;
  std::uint64_t used_{0};
  std::uint64_t peak_{0};
  std::uint64_t allocations_{0};
  std::uint64_t frees_{0};
  const std::uint64_t capacity_{mock_memory_bytes()};
  const bool faults_enabled_;
};

GemmImplInfo make_info(const char* name, std::vector<GemmCombo> combos) {
  GemmImplInfo info;
  info.name = name;
  info.library = "host";
  info.strided_batch = true;
  info.combos = std::move(combos);
  return info;
}

// The reference implementation: the column-major triple loop, reached through the same operand swap
// the vendor runners use.
class ReferenceGemm final : public GemmRunner {
 public:
  ReferenceGemm(const char* name, std::vector<GemmCombo> combos) : info_(make_info(name, std::move(combos))) {}
  const GemmImplInfo& info() const noexcept override { return info_; }
  Status supports(const GemmProblem& p) const override { return check_combo(info_, p); }
  Status run(DeviceContext&, const GemmProblem& p, const GemmOperands& operands) override {
    return host_gemm_colmajor(to_column_major(p), to_column_major(operands));
  }

 private:
  GemmImplInfo info_;
};

// The operations of ABI 1.1, served by the host reference code.
class ReferenceOps final : public OpRunner {
 public:
  Status supports(const OpProblem& problem) const override {
    if (mock_refuses_op(static_cast<int>(problem.kind))) {
      return make_error(Errc::Unsupported, strf("the mock backend was told not to have operation kind %d (ZETHUS_MOCK_REFUSE_OPS)",
                                                static_cast<int>(problem.kind)));
    }
    return host_ops_supports(problem);
  }
  Status run(DeviceContext&, const OpProblem& problem, const OpOperands& operands) override {
    return host_op_run(problem, operands);
  }
};

enum class Fault { Device, Throw, OutOfMemory };

// Accepts F32 problems and then fails in a chosen way, so the tests can watch the failure travel.
class FaultingGemm final : public GemmRunner {
 public:
  FaultingGemm(const char* name, Fault fault)
      : info_(make_info(name, {{DType::F32, DType::F32, DType::F32, DType::F32}})), fault_(fault) {}
  const GemmImplInfo& info() const noexcept override { return info_; }
  Status supports(const GemmProblem& p) const override { return check_combo(info_, p); }
  Status run(DeviceContext&, const GemmProblem&, const GemmOperands&) override {
    if (fault_ == Fault::Throw) throw std::runtime_error("injected C++ exception");
    if (fault_ == Fault::OutOfMemory) throw std::bad_alloc();
    Error e = make_error(Errc::Device, "injected device failure");
    e.vendor_api = "mock_fault_injection";
    e.vendor_code = 4242;
    return e;
  }

 private:
  GemmImplInfo info_;
  Fault fault_;
};

class MockBackend final : public Backend {
 public:
  MockBackend() {
    const std::vector<GemmCombo> all(host_gemm_combos().begin(), host_gemm_combos().end());
    runners_.push_back(std::make_unique<ReferenceGemm>("reference_gemm", all));
    // A second, narrower implementation: lets the tests tell "named and unsupported" from "not found",
    // and check that a named implementation is never swapped for the first one.
    runners_.push_back(std::make_unique<ReferenceGemm>(
        "reference_gemm_f32", std::vector<GemmCombo>{{DType::F32, DType::F32, DType::F32, DType::F32}}));
    // The fault injectors are listed only when the process asks for them (the fault test sets
    // ZETHUS_MOCK_FAULTS=1 before loading the plugin), so the implementation list the conformance suite
    // walks contains nothing but honest implementations. They come last: an unnamed request never
    // reaches them.
    if (const char* faults = std::getenv("ZETHUS_MOCK_FAULTS"); faults != nullptr && std::strcmp(faults, "1") == 0) {
      faults_enabled_ = true;
      runners_.push_back(std::make_unique<FaultingGemm>("mock_fault_device", Fault::Device));
      runners_.push_back(std::make_unique<FaultingGemm>("mock_fault_throw", Fault::Throw));
      runners_.push_back(std::make_unique<FaultingGemm>("mock_fault_oom", Fault::OutOfMemory));
    }
    for (const auto& r : runners_) ptrs_.push_back(r.get());
  }

  BackendInfo describe() const override {
    BackendInfo info;
    info.name = "mock";
    info.vendor = "reference";
    info.version = zethus::build_info::version;
    info.build_libraries = "none (host reference arithmetic)";
    info.device = false;
    return info;
  }

  std::span<GemmRunner* const> gemm_runners() const noexcept override { return std::span<GemmRunner* const>(ptrs_); }

  OpRunner* op_runner() noexcept override { return &ops_; }

  // ABI 1.16: the flag is set exactly when the mode says the mock counts (ZETHUS_MOCK_MEMORY_COUNTERS); the default is that it does not.
  bool counts_device_memory() const noexcept override {
    try {
      const MemoryCounters mode = memory_counter_mode(faults_enabled_);
      return mode != MemoryCounters::Declines && mode != MemoryCounters::Unflagged;
    } catch (...) {  // the environment text could not be copied: the honest answer is the default one
      return false;
    }
  }

  Result<std::unique_ptr<DeviceContext>> create_context(const ContextOptions& options) override {
    if (options.device_ordinal != 0) {
      return make_error(Errc::InvalidArgument,
                        strf("the mock backend has one device (ordinal 0); ordinal %d was requested",
                             static_cast<int>(options.device_ordinal)));
    }
    return std::unique_ptr<DeviceContext>(new MockContext(faults_enabled_));
  }

  Status w4a8_decode(DeviceContext&, const W4a8DecodeOperands& operands) override {
    if (mock_refuses_op(35)) {
      return make_error(Errc::Unsupported, "the mock backend was told not to have DEQUANT_W4A8 (ZETHUS_MOCK_REFUSE_OPS)");
    }
    w4a8::Layer layer;
    layer.out_features = operands.out_features;
    layer.in_features = operands.in_features;
    layer.packed = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(operands.packed),
                                                 static_cast<std::size_t>(operands.out_features) * (operands.in_features / 2));
    layer.scales = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(operands.scales),
                                                 static_cast<std::size_t>(operands.out_features) * (operands.in_features / 16));
    layer.codebook = std::span<const float>(static_cast<const float*>(operands.codebook), w4a8::kCodebookSize);
    return w4a8::decode_rows(layer, 0, operands.out_features, static_cast<std::int8_t*>(operands.out));
  }

  Status nvfp4_decode(DeviceContext&, const Nvfp4DecodeOperands& operands) override {
    if (mock_refuses_op(36)) {
      return make_error(Errc::Unsupported, "the mock backend was told not to have DEQUANT_NVFP4 (ZETHUS_MOCK_REFUSE_OPS)");
    }
    nvfp4::Layer layer;
    layer.out_features = operands.out_features;
    layer.in_features = operands.in_features;
    layer.packed = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(operands.packed),
                                                 static_cast<std::size_t>(operands.out_features) * (operands.in_features / 2));
    layer.scales = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(operands.scales),
                                                 nvfp4::scale_storage_bytes(operands.out_features, operands.in_features));
    layer.tensor_scale = operands.tensor_scale;
    nvfp4::Output out_type = nvfp4::Output::BF16;
    if (operands.output_dtype == DType::F32) out_type = nvfp4::Output::F32;
    else if (operands.output_dtype == DType::F16) out_type = nvfp4::Output::F16;
    return nvfp4::decode_rows(layer, 0, operands.out_features, out_type, static_cast<std::byte*>(operands.out));
  }

 private:
  std::vector<std::unique_ptr<GemmRunner>> runners_;
  std::vector<GemmRunner*> ptrs_;
  ReferenceOps ops_;
  bool faults_enabled_{false};  // ZETHUS_MOCK_FAULTS=1 when the plugin was loaded
};

}  // namespace

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                              const zethus_backend_api** out, zethus_error* err) {
  return zethus::backend::serve_get_api<MockBackend>(abi_major, abi_minor, out, err);
}

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_w4a8_decode(
    zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
    const zethus_buffer_ref* codebook, const zethus_buffer_ref* out, std::uint32_t out_features,
    std::uint32_t in_features, zethus_error* err) {
  return zethus::backend::dispatch_w4a8_decode(ctx, packed, scales, codebook, out, out_features, in_features, err);
}

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_nvfp4_decode(
    zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
    float tensor_scale, const zethus_buffer_ref* out, std::uint32_t out_features,
    std::uint32_t in_features, zethus_dtype output_dtype, zethus_error* err) {
  return zethus::backend::dispatch_nvfp4_decode(ctx, packed, scales, tensor_scale, out, out_features, in_features, output_dtype, err);
}

// Test hook, a side-channel export like the decodes; nothing in the engine calls it. A host test arms the mock's synchronize fault
// through it: the k-th synchronize on a mock context after this call fails once, and zero or less disarms. It is an export and not an
// environment variable because every binary here is on its own static C runtime: a variable the test sets after the plugin loaded never
// reaches the plugin's getenv.
extern "C" ZETHUS_EXPORT void zethus_mock_arm_sync_fault(int fail_at) { g_sync_fault_left.store(fail_at > 0 ? fail_at : 0); }

