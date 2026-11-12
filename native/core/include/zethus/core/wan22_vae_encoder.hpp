// Complete F32 Wan2.1 conditioning encoder. No checkpoint loading or host activation execution.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/models/wan22_vae.hpp"

namespace zethus::wan22 {

struct Wan22VaeEncoderOptions {
  DType activation{DType::F32};
  std::uint64_t max_tensor_elements{268435456};
  std::uint64_t max_device_bytes{8ull << 30};
  std::size_t attention_query_chunk{32};
};

// Single driver thread. Context must outlive this object at a stable address.
// Every encode starts fresh private histories. Device storage is allocated only at create.
class Wan22VaeEncoder {
 public:
  static Result<Wan22VaeEncoder> create(
      host::Context&, const models::wan22::VaeEncoderWeights&,
      const models::wan22::VaeConfig&, models::wan22::VaeShape fixed_rgb_shape,
      const models::wan22::VaeScale& = models::wan22::vae_default_scale(),
      const Wan22VaeEncoderOptions& = {});
  Wan22VaeEncoder(Wan22VaeEncoder&&) noexcept;
  Wan22VaeEncoder& operator=(Wan22VaeEncoder&&) noexcept;
  Wan22VaeEncoder(const Wan22VaeEncoder&) = delete;
  Wan22VaeEncoder& operator=(const Wan22VaeEncoder&) = delete;
  ~Wan22VaeEncoder();

  // F32 channels-last [T,H,W,3], finite input is the caller's contract (no readback).
  // Extent, offset, liveness and context ownership are checked before execution.
  // The returned borrowed bank is [1+(T-1)/4,H/8,W/8,z], mean only, unclamped.
  // A success invalidates prior borrowed views; an error/cancel preserves the last success.
  Result<host::BufferRef> encode_device(host::BufferRef, const std::function<bool()>& cancel = {});
  // Only these boundaries convert layout, [C,T,H,W] <-> [T,H,W,C].
  Result<models::wan22::VaeTensor> encode(const models::wan22::VaeTensor&,
                                        const std::function<bool()>& cancel = {});
  host::BufferRef last_published() const noexcept;  // null before first success / after move
  models::wan22::VaeShape input_shape() const noexcept;
  models::wan22::VaeShape output_shape() const noexcept;
  std::uint64_t device_bytes() const noexcept;  // exact owned payload allocations, not vendor workspaces

 private:
  struct Impl;
  explicit Wan22VaeEncoder(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22
