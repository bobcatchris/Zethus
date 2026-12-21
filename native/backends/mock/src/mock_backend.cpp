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
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "zethus/abi/copy_stats.h"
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

// 4 GiB, unless the process sets ZETHUS_MOCK_MEMORY_BYTES or ZETHUS_MOCK_MEMORY_MB, each read as each context is made. The bytes name the size to
// the byte (what a test needs to refuse one allocation of a known size among smaller ones) and beat the mebibytes; a value that is no positive
// number of bytes is no size. The mebibytes are read as each context is made (so that a test can give the contexts it makes a size of
// their own for the length of a scope): the whole-model tests of the families whose blocks hold a gigabyte or more each (MiniMax H3 in float32 keeps the
// streaming block, the token refiner's block and the resident layers at once, about 4.2 GB) need a larger pretend device, and the host that runs them has
// the memory to back it; the tests of what a create does when the device is full need a small one. A value that does not parse as a positive number of MiB
// leaves the default.
std::uint64_t mock_memory_bytes() {
  const std::string exact = process_env("ZETHUS_MOCK_MEMORY_BYTES");
  if (!exact.empty() && exact[0] >= '0' && exact[0] <= '9') {  // a count of bytes: a sign is no count (strtoull would take "-4")
    char* end = nullptr;
    const unsigned long long bytes = std::strtoull(exact.c_str(), &end, 10);
    if (end != exact.c_str() && *end == '\0' && bytes > 0) return static_cast<std::uint64_t>(bytes);
  }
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

  // Fault injection for the host tests, in the family of the faulting GEMMs. ZETHUS_MOCK_SYNC_FAIL_AT=k, read at every synchronize like the
  // mock's other test switches: the k-th synchronize on every mock context of the process after the value is new fails once, with the record
  // the faulting GEMMs give (a device error); unset, empty or a value that is not a positive number above zero disarms. h3_block_test (a
  // refused drain after a resident upload) is what it exists for.
  Status synchronize() override {
    const std::string gate = process_env("ZETHUS_MOCK_SYNC_FAIL_AT");
    if (!gate.empty()) {
      if (sync_fault_arm_ != gate) {
        sync_fault_arm_ = gate;
        sync_fault_left_ = std::atoi(gate.c_str());
      }
      if (sync_fault_left_ > 0 && --sync_fault_left_ == 0) {
        Error e = make_error(Errc::Device, "injected synchronize failure");
        e.vendor_api = "mock_fault_injection";
        e.vendor_code = 4243;
        return e;
      }
    } else {
      sync_fault_arm_.clear();
      sync_fault_left_ = 0;
    }
    ++copies_.syncs;  // the waits for the device this context made; one that was refused is not among them
    return {};
  }

  // ZETHUS_MOCK_FENCE_FAIL_AT=k: the k-th fence_uploads on every mock context after the value is new fails once, the record the faulting
  // GEMMs give (a device error). The fence is what switches a block staged ahead in (H3Block::activate_prefetched), and a refused one is
  // what leaves a staged block behind a failed step; dit2d_k2_dit_test asks it.
  Status fence_uploads() override {
    const std::string gate = process_env("ZETHUS_MOCK_FENCE_FAIL_AT");
    if (!gate.empty()) {
      if (fence_fault_arm_ != gate) {
        fence_fault_arm_ = gate;
        fence_fault_left_ = std::atoi(gate.c_str());
      }
      if (fence_fault_left_ > 0 && --fence_fault_left_ == 0) {
        Error e = make_error(Errc::Device, "injected fence failure: the compute stream was not ordered after the copies");
        e.vendor_api = "mock_fault_injection";
        e.vendor_code = 4245;
        return e;
      }
    } else {
      fence_fault_arm_.clear();
      fence_fault_left_ = 0;
    }
    return {};
  }

  // Fault injection for the host tests, in the family of the refused synchronize. ZETHUS_MOCK_UPLOAD_FAIL_AT=k, read at every upload like the
  // mock's other test switches: the k-th upload (synchronous or not) on every mock context of the process after the value is new fails once,
  // as a copy the driver took in pieces and refused the second: its first half is written, the rest is not, and the record is the faulting
  // GEMMs' (a device error). Unset, empty or a value that is not a positive number above zero disarms. h3_block_test (a packed vector range
  // refused half way) and h3_w8a8_block_test (a standby refill refused) are what it exists for.
  // ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT=k is the same fault counted over the asynchronous uploads alone (upload_async), so a run whose
  // only asynchronous copies are one class of its own (a streamed block's) can have one of them refused; the synchronous ones around them
  // are not counted. An asynchronous upload answers to both.
  std::optional<Error> refused_upload(void* device_dst, const void* host_src, std::uint64_t bytes, bool asynchronous) {
    if (std::optional<Error> e = armed_fault("ZETHUS_MOCK_UPLOAD_FAIL_AT", upload_fault_arm_, upload_fault_left_, device_dst, host_src, bytes)) {
      return e;
    }
    if (!asynchronous) return std::nullopt;
    return armed_fault("ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT", async_fault_arm_, async_fault_left_, device_dst, host_src, bytes);
  }
  std::optional<Error> armed_fault(const char* knob, std::string& arm, int& left, void* device_dst, const void* host_src,
                                   std::uint64_t bytes) {
    const std::string gate = process_env(knob);
    if (gate.empty()) {
      arm.clear();
      left = 0;
      return std::nullopt;
    }
    if (arm != gate) {
      arm = gate;
      left = std::atoi(gate.c_str());
    }
    if (left > 0 && --left == 0) {
      std::memcpy(device_dst, host_src, static_cast<std::size_t>(bytes / 2));
      Error e = make_error(Errc::Device, "injected upload failure: the copy was refused after half its bytes");
      e.vendor_api = "mock_fault_injection";
      e.vendor_code = 4244;
      return e;
    }
    return std::nullopt;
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

  // The mock has one stream and no staging ring: a copy is a memcpy made at once, so a call is a submission, and the ring's fields of CopyStats
  // stay at zero. Counted where the copy is made, as a device backend counts where it hands the copy to the driver.
  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override {
    if (std::optional<Error> refused = refused_upload(device_dst, host_src, bytes, false)) return std::move(refused).value();
    std::memcpy(device_dst, host_src, static_cast<std::size_t>(bytes));
    ++copies_.sync_uploads;
    copies_.sync_upload_bytes += bytes;
    ++copies_.submits;
    copies_.submit_bytes += bytes;
    return {};
  }

  // The default would route this through upload() and count a synchronous upload. The mock counts it as what it was asked to be, a logical
  // upload_async request (`calls`) that it makes at once, which satisfies every rule of ABI 1.10.
  Status upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) override {
    (void)after_mark;
    if (std::optional<Error> refused = refused_upload(device_dst, host_src, bytes, true)) return std::move(refused).value();
    std::memcpy(device_dst, host_src, static_cast<std::size_t>(bytes));
    ++copies_.calls;
    copies_.bytes += bytes;
    ++copies_.submits;
    copies_.submit_bytes += bytes;
    return {};
  }

  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override {
    std::memcpy(host_dst, device_src, static_cast<std::size_t>(bytes));
    ++copies_.downloads;
    copies_.download_bytes += bytes;
    return {};
  }

  // The context's copy bookkeeping (the side-channel export zethus_backend_copy_stats). ZETHUS_MOCK_COPY_STATS, read at every question like
  // the mock's other test switches, makes it lie in one way, each a way a counter can pretend, and only when the process has the fault
  // injectors on (ZETHUS_MOCK_FAULTS=1); with any other value, or without them, the answer is the truth:
  //   submits_missing   the uploads are all reported and no submission for any of them;
  //   calls_missing     the upload_async calls the host made are not reported.
  // ("declines" is the backend's, in MockBackend::copy_stats.)
  Result<CopyStats> copy_stats() override {
    CopyStats s = copies_;
    if (!faults_enabled_) return s;
    const std::string lie = process_env("ZETHUS_MOCK_COPY_STATS");
    if (lie == "submits_missing") {
      s.submits = 0;
      s.submit_bytes = 0;
    } else if (lie == "calls_missing") {
      s.calls = 0;
      s.bytes = 0;
    }
    return s;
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
  std::string sync_fault_arm_;   // ZETHUS_MOCK_SYNC_FAIL_AT as last read (synchronize, above)
  int sync_fault_left_{0};       // synchronizes left until the armed one fails
  std::string upload_fault_arm_;  // ZETHUS_MOCK_UPLOAD_FAIL_AT as last read (refused_upload, above)
  int upload_fault_left_{0};      // uploads left until the armed one fails
  std::string async_fault_arm_;   // ZETHUS_MOCK_UPLOAD_FAIL_ASYNC_AT as last read
  int async_fault_left_{0};
  std::string fence_fault_arm_;   // ZETHUS_MOCK_FENCE_FAIL_AT as last read (fence_uploads, above)
  int fence_fault_left_{0};
  CopyStats copies_;             // what this context's copies cost (copy_stats, above)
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

  // The mock counts its copies in every mode. With the fault injectors on, ZETHUS_MOCK_COPY_STATS=declines has the backend say it does not:
  // the kit's answer is then Unsupported, exactly what it gives for a plugin that has the export and nothing to say.
  Result<CopyStats> copy_stats(DeviceContext& context) override {
    if (faults_enabled_ && process_env("ZETHUS_MOCK_COPY_STATS") == "declines") {
      return make_error(Errc::Unsupported, "mock fault: the backend declines its copy counters");
    }
    return static_cast<MockContext&>(context).copy_stats();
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

// The copy counters (a side-channel export like the two above): what this context's copies cost by the mock's own count.
extern "C" ZETHUS_EXPORT zethus_status zethus_backend_copy_stats(zethus_context* ctx, zethus_context_copy_stats* out, zethus_error* err) {
  return zethus::backend::dispatch_copy_stats(ctx, out, err);
}

