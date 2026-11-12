// Wan 2.2 14B transformer block composed entirely from existing backend ABI operations.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/models/wan22_block.hpp"

namespace zethus::wan22 {

struct BlockGeometry {
  std::uint32_t frames{1}, height{1}, width{1};  // patch grid, not latent pixels
  std::uint32_t context_tokens{1};             // model text-projection output
};

struct BlockOptions {
  DType activation{DType::F32};
  std::uint64_t score_budget_elements{8ull << 20};  // hard bound, across heads; at least one query row
  std::string gemm_implementation;                 // empty: backend selection, including F32 LayerNorm GEMMs
};

// Owns weights and fixed-geometry scratch. Context must outlive the block; calls are serial on its driving thread.
// No host compute fallback. BF16 is a numerical path, not a device/performance qualification.
class Wan22Block {
 public:
  static Result<Wan22Block> create(host::Context& context, const models::wan22::BlockWeights& weights,
                                    models::wan22::BlockConfig config = {}, BlockGeometry geometry = {},
                                    BlockOptions options = {});
  Wan22Block(Wan22Block&&) noexcept;
  Wan22Block& operator=(Wan22Block&&) noexcept;
  Wan22Block(const Wan22Block&) = delete;
  Wan22Block& operator=(const Wan22Block&) = delete;
  ~Wan22Block();

  // Same geometry, shapes and bias presence, into existing allocations. All weights are validated before any write.
  // A transfer failure disables forward until a complete successful refill (never execute a partially refilled block).
  Status refill(const models::wan22::BlockWeights& weights);

  // x/output [tokens,dim] and context [context_tokens,dim] in activation type; shared_time [6,dim] F32.
  // Offsets are bytes. Inputs are never changed except if output deliberately aliases them on success.
  // Cancellation is checked before/between stage groups, attention chunks and before publication. A cancelled call
  // leaves output untouched, drains queued scratch work, and can be retried. Success queues publication on the context;
  // the caller synchronizes before reading/freeing external buffers. No atomicity promise on a device execution fault.
  Status forward_device(host::BufferRef x, host::BufferRef shared_time, host::BufferRef context,
                        host::BufferRef output, const std::function<bool()>& cancel = {});

  // Upload/execute/download convenience; validates exact extents before allocation. Output is returned only on success.
  Result<std::vector<float>> forward(std::span<const float> x, std::span<const float> shared_time,
                                     std::span<const float> context, const std::function<bool()>& cancel = {});

 private:
  struct Impl;
  explicit Wan22Block(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22
