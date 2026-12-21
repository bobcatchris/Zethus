// A plugin from before the copy counters existed: the host reference arithmetic behind the same kit every plugin uses, and no
// zethus_backend_copy_stats to resolve. It is built for the tests of what the host says about a plugin that lacks the export
// (mock_backend_test), into bin/test-only/, which plugin discovery does not walk: nothing loads it but that test.
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <vector>

#include "zethus/backend/adapter.hpp"
#include "zethus/backend/host_gemm.hpp"
#include "zethus/build_info.hpp"
#include "zethus/runtime/strutil.hpp"

namespace {

using namespace zethus;
using namespace zethus::backend;

// The reference implementation: the column-major triple loop, reached through the same operand swap the vendor runners use.
class ReferenceGemm final : public GemmRunner {
 public:
  ReferenceGemm() {
    info_.name = "reference_gemm";
    info_.library = "host";
    info_.strided_batch = true;
    info_.combos.assign(host_gemm_combos().begin(), host_gemm_combos().end());
  }
  const GemmImplInfo& info() const noexcept override { return info_; }
  Status supports(const GemmProblem& p) const override { return check_combo(info_, p); }
  Status run(DeviceContext&, const GemmProblem& p, const GemmOperands& operands) override {
    return host_gemm_colmajor(to_column_major(p), to_column_major(operands));
  }

 private:
  GemmImplInfo info_;
};

// Host memory standing in for a device, and copies that are memcpys.
class CopylessContext final : public DeviceContext {
 public:
  Result<ContextInfo> info() override {
    ContextInfo out;
    out.device_name = "copyless (the host's memory)";
    out.architecture = "host";
    return out;
  }
  Status synchronize() override { return {}; }
  Result<void*> allocate(std::uint64_t bytes) override {
    void* ptr = ::operator new(static_cast<std::size_t>(bytes), std::align_val_t{64}, std::nothrow);
    if (ptr == nullptr) return make_error(Errc::OutOfMemory, "the host could not back the allocation");
    return ptr;
  }
  Status release(void* device_ptr) override {
    ::operator delete(device_ptr, std::align_val_t{64});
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
};

class CopylessBackend final : public Backend {
 public:
  BackendInfo describe() const override {
    BackendInfo info;
    info.name = "copyless";
    info.vendor = "reference";
    info.version = zethus::build_info::version;
    info.build_libraries = "none (host reference arithmetic)";
    info.device = false;
    return info;
  }

  std::span<GemmRunner* const> gemm_runners() const noexcept override { return std::span<GemmRunner* const>(&runner_ptr_, 1); }

  Result<std::unique_ptr<DeviceContext>> create_context(const ContextOptions& options) override {
    if (options.device_ordinal != 0) {
      return make_error(Errc::InvalidArgument,
                        strf("the copyless backend has one device (ordinal 0); ordinal %d was requested", static_cast<int>(options.device_ordinal)));
    }
    return std::unique_ptr<DeviceContext>(new CopylessContext);
  }

 private:
  ReferenceGemm runner_;
  GemmRunner* const runner_ptr_{&runner_};
};

}  // namespace

extern "C" ZETHUS_EXPORT zethus_status zethus_backend_get_api(uint32_t abi_major, uint32_t abi_minor,
                                                              const zethus_backend_api** out, zethus_error* err) {
  return zethus::backend::serve_get_api<CopylessBackend>(abi_major, abi_minor, out, err);
}
