#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/models/wan22_sampler.hpp"

namespace zethus::wan22 {

using models::wan22::SamplerConfig;
using models::wan22::SamplerStep;

struct SamplerDeviceOptions {
  std::uint64_t max_elements{0x7fffffff};
  std::uint64_t budget_bytes{1ull << 30};
};

struct DeviceCallbacks {
  std::function<Status(const SamplerStep&, bool negative, host::BufferRef latent,
                       host::BufferRef velocity, const std::function<bool()>& cancel)> denoise;
  std::function<void(const SamplerStep&, host::BufferRef latent)> progress;
};

// Flat F32 state, fixed allocations, serial calls. The context must outlive this object.
class Wan22DeviceSampler {
 public:
  static Result<Wan22DeviceSampler> create(host::Context& context, SamplerConfig config,
                                           std::uint64_t fixed_elements, SamplerDeviceOptions options = {},
                                           const std::function<bool()>& cancel = {});
  Wan22DeviceSampler(Wan22DeviceSampler&&) noexcept;
  Wan22DeviceSampler& operator=(Wan22DeviceSampler&&) noexcept;
  Wan22DeviceSampler(const Wan22DeviceSampler&) = delete;
  Wan22DeviceSampler& operator=(const Wan22DeviceSampler&) = delete;
  ~Wan22DeviceSampler();

  // Initial must belong to the context and may not alias any owned storage. It is never modified.
  // Only row-finite I32 metadata is downloaded. Progress receives a borrowed device reference.
  Status run_device(host::BufferRef initial, const DeviceCallbacks& callbacks,
                    const std::function<bool()>& cancel = {});
  // The only activation transfers are initial upload and final download, before publication.
  Result<std::vector<float>> run(std::span<const float> initial, const DeviceCallbacks& callbacks,
                                  const std::function<bool()>& cancel = {});

  // Null until success. Failure/cancellation preserves both the reference and its contents.
  // Borrowed until the next success or destruction; stable across moves of the sampler.
  host::BufferRef last_output() const noexcept;
  std::uint64_t fixed_elements() const noexcept;
  std::uint64_t allocated_bytes() const noexcept;

 private:
  struct Impl;
  explicit Wan22DeviceSampler(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22
