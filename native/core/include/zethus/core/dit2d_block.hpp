// The native still-image DiT block for the int8 ConvRot image models (docs/NATIVE_DIT2D_PLAN.md).
// Qwen21-style arithmetic lives in the shared H3Block (per-head QK norm, dense attention, output
// projection, SwiGLU img MLP, both residuals, Attention::Dense); this class is the adapter that
// maps the Qwen21 checkpoint tensors onto H3Block's slots (Qwen21 has separate to_q/to_k/to_v,
// fuses into qkv_proj and into fc1's gate+value halves, and has no AdaLN or attention gate).
// Krea 2 is the same skeleton plus GQA + an attention gate + pre/post norms (stage B2).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "zethus/core/h3_block.hpp"
#include "zethus/core/dit2d_weights.hpp"

namespace zethus::core::dit2d {

struct DitBlockIO {
  const std::vector<float>* src{nullptr};  // the residual stream in, [tokens * hidden]
  std::uint64_t tokens{0};
};

struct DitBlockResult {
  std::vector<float> x;  // the residual stream out, [tokens * hidden]
  std::uint32_t tokens{0}, hidden{0};
};

class DitBlock {
 public:
  static Result<DitBlock> create(host::Context& context, const SafetensorsFile& file,
                                 const BlockDims& dims, std::uint32_t block_index, DType activation);
  ~DitBlock();
  DitBlock(DitBlock&&) noexcept;
  DitBlock& operator=(DitBlock&&) noexcept;

  const BlockDims& dims() const noexcept;
  Result<DitBlockResult> run(const DitBlockIO& io) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit DitBlock(std::unique_ptr<Impl> impl);
};

}  // namespace zethus::core::dit2d
