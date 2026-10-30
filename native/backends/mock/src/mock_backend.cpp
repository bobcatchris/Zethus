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
// It is not a fallback: nothing selects it unless the host loads it by name, it reports itself as a
// non-device backend, and its arithmetic is a triple loop.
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
#include "zethus/runtime/strutil.hpp"

namespace {

using namespace zethus;
using namespace zethus::backend;

// The pretend device size. Allocations beyond it fail like a full device would.
constexpr std::uint64_t kDefaultMockMemoryBytes = 4ull << 30;

// 4 GiB, unless the process sets ZETHUS_MOCK_MEMORY_MB before it creates a context: the whole-model tests of the families whose blocks
// hold a gigabyte or more each (MiniMax H3 in float32 keeps the streaming block, the token refiner's block and the resident layers at
// once, about 4.2 GB) need a larger pretend device, and the host that runs them has the memory to back it. A value that does not
// parse as a positive number of MiB leaves the default.
std::uint64_t mock_memory_bytes() {
  if (const char* text = std::getenv("ZETHUS_MOCK_MEMORY_MB"); text != nullptr && *text != '\0') {
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(text, &end, 10);
    if (end != text && *end == '\0' && mib > 0 && mib <= (1ull << 24)) return static_cast<std::uint64_t>(mib) << 20;
  }
  return kDefaultMockMemoryBytes;
}

// The operation kinds the process asks the mock not to have (ZETHUS_MOCK_REFUSE_OPS: kind numbers separated by commas or spaces, read at every
// question so that a test can set it for the length of a scope): how a test stands in for a backend that lacks an operation, to watch the
// caller fall back to what it does without. Nothing else changes: an operation not listed is served as ever.
//
// The plugin has its own C runtime (every Zethus binary links the static one), whose copy of the environment is the one the process had when
// the plugin was loaded; a variable a test sets afterwards is in the process's block, which is what Windows is asked.
std::string refused_ops_text() {
#if defined(_WIN32)
  char buffer[256];
  const DWORD length = GetEnvironmentVariableA("ZETHUS_MOCK_REFUSE_OPS", buffer, static_cast<DWORD>(sizeof buffer));
  if (length == 0 || length >= sizeof buffer) return {};
  return std::string(buffer, length);
#else
  const char* text = std::getenv("ZETHUS_MOCK_REFUSE_OPS");
  return text == nullptr ? std::string() : std::string(text);
#endif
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
  Result<ContextInfo> info() override {
    ContextInfo out;
    out.device_name = "Zethus host reference (no device)";
    out.architecture = "host";
    out.total_memory_bytes = capacity_;
    out.free_memory_bytes = capacity_ - used_;
    out.runtime_version = "none";
    out.library_versions = "none";
    return out;
  }

  Status synchronize() override { return {}; }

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
    return ptr;
  }

  Status release(void* device_ptr) override {
    const auto it = live_.find(device_ptr);
    if (it == live_.end()) return make_error(Errc::Internal, "the mock device was asked to free a pointer it does not own");
    used_ -= it->second;
    ::operator delete(device_ptr, std::align_val_t{64});
    live_.erase(it);
    return {};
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
  const std::uint64_t capacity_{mock_memory_bytes()};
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

  Result<std::unique_ptr<DeviceContext>> create_context(const ContextOptions& options) override {
    if (options.device_ordinal != 0) {
      return make_error(Errc::InvalidArgument,
                        strf("the mock backend has one device (ordinal 0); ordinal %d was requested",
                             static_cast<int>(options.device_ordinal)));
    }
    return std::unique_ptr<DeviceContext>(new MockContext());
  }

 private:
  std::vector<std::unique_ptr<GemmRunner>> runners_;
  std::vector<GemmRunner*> ptrs_;
  ReferenceOps ops_;
};

}  // namespace

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                              const zethus_backend_api** out, zethus_error* err) {
  return zethus::backend::serve_get_api<MockBackend>(abi_major, abi_minor, out, err);
}
