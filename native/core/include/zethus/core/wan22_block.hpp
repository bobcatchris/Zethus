// Wan 2.2 14B transformer block composed entirely from existing backend ABI operations.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"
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
  // ABI 1.4's FLASH_ATTN in the block's attention, in place of the score GEMMs, softmax and merge (ltx25::BlockOptions::flash_attn
  // carries the same rule). The chain here is already token-major, so the kernel reads the rope'd q and k where they stand; false, the
  // default, is the qualified composition, and true insists on bf16 heads of 128 that the backend probed able.
  bool flash_attn{false};
};

struct QuantoLinearView {
  std::uint32_t out{0}, in{0};
  std::span<const std::int8_t> data;
  std::span<const float> scale;
  std::span<const float> bias;
};

struct QuantoBlockView {
  std::array<QuantoLinearView, 10> linears;  // self q/k/v/o, cross q/k/v/o, FFN up/down
  std::array<std::span<const float>, 7> parameters;  // self q/k norm, norm3 weight/bias, cross q/k norm, modulation
};

// The exact device bytes one block's quantized payload occupies (data + scales + biases + parameter rows).
std::uint64_t resident_quanto_bytes(const QuantoBlockView& weights);

// A device-resident copy of one block's quantized payload (Z-832): the active expert's blocks
// stage once and every later activation - both CFG legs, every step - decodes from device
// memory instead of restreaming ~373 MB per block from the host. Owned by the caller (the
// transformer packs all blocks into one arena so cancellation teardown frees one buffer); staged
// and activated through the block below. The slots line up with QuantoBlockView's linears (10)
// and parameters (7); a linear without a bias leaves its bias slot empty.
struct ResidentQuanto {
  std::optional<host::Buffer> arena;
  std::vector<host::BufferRef> data, scale, bias, params;
  bool populated{false};
  bool needs_fence{false};
};

// Binds every slice of `into` inside `arena` starting at `offset_bytes` (aligned to 256 bytes)
// and returns the next aligned byte offset. `arena` must outlive all activations reading `into`.
Result<std::uint64_t> bind_resident_quanto(const QuantoBlockView& weights, const host::Buffer& arena,
                                           std::uint64_t offset_bytes, ResidentQuanto& into);

// Owns weights and fixed-geometry scratch. Context must outlive the block; calls are serial on its driving thread.
// No host compute fallback.
class Wan22Block {
 public:
  static Result<Wan22Block> create(host::Context& context, const models::wan22::BlockWeights& weights,
                                    models::wan22::BlockConfig config = {}, BlockGeometry geometry = {},
                                    BlockOptions options = {});
  static Result<Wan22Block> create_quantized(host::Context& context, const QuantoBlockView& weights,
                                            models::wan22::BlockConfig config = {}, BlockGeometry geometry = {},
                                            BlockOptions options = {}, const std::function<bool()>& cancel = {});
  // after_mark covers the previous activation; standby reuse waits for its decode and the older block's readers.
  Status prefetch_quantized(const QuantoBlockView& weights, std::uint64_t after_mark = 0,
                            const std::function<bool()>& cancel = {});
  Status activate_prefetched();
  // The resident twins: stage uploads the payload once (allocating `into.arena` if empty);
  // activate decodes from the staged device copy into the block's weight buffers.
  Status stage_resident(const QuantoBlockView& weights, ResidentQuanto& into, std::uint64_t after_mark = 0,
                        const std::function<bool()>& cancel = {});
  Status activate_resident(ResidentQuanto& from);
  // The low-rank adapters beside one of this block's ten linears (0=self q, 1=self k, 2=self v,
  // 3=self o, 4=cross q, 5=cross k, 6=cross v, 7=cross o, 8=ffn.0, 9=ffn.2), applied unmerged
  // beside the layer's product (factor * B(A x)) exactly as StageOps::linear does for every
  // other family: the quantized weight is untouched. Written into BOTH the active set and the
  // standby set, and swapped with them on activation, so a branch survives quanto
  // prefetch/resident activation and the next block's factors never leak into this one.
  // An empty span clears the layer. Checked against the layer's shape before anything writes.
  Status set_adapters(std::uint32_t linear_index, std::span<const ltx25::LowRankFactors> factors);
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
