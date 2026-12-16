#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "zethus/core/backend_host.hpp"
#include "zethus/models/wan22_vae.hpp"

namespace zethus::wan22 {

using VaeConfig = models::wan22::VaeConfig;
using VaeDecoderWeights = models::wan22::VaeDecoderWeights;
using VaeScale = models::wan22::VaeScale;
using VaeShape = models::wan22::VaeShape;
using VaeTensor = models::wan22::VaeTensor;

struct VaeDeviceOptions {
  std::size_t attention_query_chunk{32}; // All spatial keys, independently per frame.
  std::uint64_t max_tensor_elements{0x7fffffff}; // Includes physical arenas.
  std::uint64_t max_device_bytes{16ull << 30}; // Owned buffers, not vendor workspace.
  std::uint32_t conv_slices{32}; // Exact leading-axis halo slabs; a gate may request more.
  std::string gemm_implementation;
};

struct VaeDeviceMemory {
  std::uint64_t weights_bytes{0};
  std::uint64_t history_bytes{0}; // One private bank, including two temporal upsamplers.
  std::uint64_t scratch_bytes{0}; // Liveness-packed arena, including alignment gaps.
  std::uint64_t boundary_bytes{0}; // Fixed host upload buffer and two RGB banks.
  std::uint64_t total_bytes{0}; // Actual allocation sizes; excludes plugin/vendor workspaces.
};

// Complete F32 Wan2.1 decoder used by Wan2.2 I2V. The context must outlive this
// object and must not be driven concurrently. Weights/scale are copied at create.
class Wan22VaeDecoder {
 public:
  // `initialize_now=false` runs the host side only (weight copy, memory plan, descriptor
  // preflight); the device buffers are allocated and uploaded by initialize_device() later.
  static Result<Wan22VaeDecoder> create(host::Context&, const VaeDecoderWeights&,
      VaeConfig, VaeShape fixed_latent_shape,
      const VaeScale& = models::wan22::vae_default_scale(), VaeDeviceOptions = {},
      bool initialize_now = true);
  // Allocates and uploads the decoder's device buffers after a deferred create; a no-op once ready.
  Status initialize_device();
  Wan22VaeDecoder(Wan22VaeDecoder&&) noexcept;
  Wan22VaeDecoder& operator=(Wan22VaeDecoder&&) noexcept;
  Wan22VaeDecoder(const Wan22VaeDecoder&) = delete;
  Wan22VaeDecoder& operator=(const Wan22VaeDecoder&) = delete;
  ~Wan22VaeDecoder();

  // Input is contiguous F32 [T,H,W,C]. No activation downloads. Success is
  // synchronized, unclamped RGB [1+4*(T-1),8H,8W,3], owned by this object.
  // Input must not alias owned storage. Only finite-check flags leave the device.
  Status decode_device(host::BufferRef, const std::function<bool()>& cancel = {});
  // Host boundary is [C,T,H,W], finite-checked; returns an independent owned RGB
  // tensor. Only the final RGB is downloaded. No device allocation in either call.
  Result<VaeTensor> decode(const VaeTensor&, const std::function<bool()>& cancel = {});

  // Invalid until success. Failure/cancellation never changes publication.
  // A reference is valid until the next successful decode, move or destruction.
  host::BufferRef last_output() const noexcept;
  VaeShape output_shape() const noexcept;
  VaeDeviceMemory device_memory() const noexcept;

 private:
  struct Impl;
  explicit Wan22VaeDecoder(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

} // namespace zethus::wan22
