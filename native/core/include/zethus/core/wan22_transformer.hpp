#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/wan22_model.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/models/wan22.hpp"

namespace zethus::wan22 {

using Component = models::wan22::Component;

// Two expert-global models, one streamed quantized block. Keeps both file mappings alive;
// raw I8 weights are borrowed, never expanded on the host. All required headers of BOTH
// experts are checked before any payload read or device allocation. F32 activations only.
// Context must remain at a fixed address and outlive this object. Calls are serial on its
// driving thread. This runtime does not choose the expert or implement a sampler/VAE.
class Wan22Transformer {
 public:
  // What the resident cache did (Z-832): device-resident quantized payloads for the active
  // expert when the card's free memory holds them, the streamed standby otherwise.
  struct ResidentStats {
    std::uint64_t resident_activations{0};
    std::uint64_t streamed_activations{0};
    std::uint64_t resident_bytes{0};  // the payload the cache would hold, whether or not active
    bool resident_active{false};
  };

  // `adapters` (optional): the job's opened LoRA stack, applied unmerged beside each
  // block's linears (the reachable "blocks.N.*" modules) on every activation - streamed
  // and resident alike - so the branch survives weight streaming. The stack must outlive
  // this transformer; its factor bytes are borrowed at application time.
  static Result<Wan22Transformer> create(host::Context& context, const SafetensorsFile& high,
                                         const SafetensorsFile& low, ModelConfig config,
                                         ModelGrid grid, BlockOptions options = {},
                                         const std::function<bool()>& cancel = {},
                                         const models::AdapterStack* adapters = nullptr);
  Wan22Transformer(Wan22Transformer&&) noexcept;
  Wan22Transformer& operator=(Wan22Transformer&&) noexcept;
  Wan22Transformer(const Wan22Transformer&) = delete;
  Wan22Transformer& operator=(const Wan22Transformer&) = delete;
  ~Wan22Transformer();

  ResidentStats resident_stats() const;

  // Same layouts/publication contract as Wan22Model: [patch_tokens,144] packed input,
  // [text_tokens,text_dim] padded RAW text, [patch_tokens,64] output patches (all F32).
  // Explicit High/Low is respected even across the sampler's timestep boundary. Cancel
  // leaves output unchanged and drains work; success must be synchronized before reading.
  Status forward_device(Component expert, host::BufferRef packed_input,
                        host::BufferRef padded_raw_text, std::int64_t timestep,
                        host::BufferRef output, const std::function<bool()>& cancel = {});

  // Channel-major [36,frames,height,width] input; text may be shorter than text_tokens.
  // Returns channel-major [16,frames,height,width]. Padding is before text projection.
  Result<std::vector<float>> forward(Component expert, std::span<const float> input,
                                     std::span<const float> raw_text, std::int64_t timestep,
                                     const std::function<bool()>& cancel = {});

 private:
  struct Impl;
  explicit Wan22Transformer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22
