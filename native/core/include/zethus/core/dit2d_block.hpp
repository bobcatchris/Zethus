// The native still-image DiT block for the int8 ConvRot image models (docs/NATIVE_DIT2D_PLAN.md).
// The shared H3Block supplies the per-head QK norm, output projection, SwiGLU img MLP and both
// residuals; this class maps the Qwen21 checkpoint tensors onto H3Block's slots (separate
// to_q/to_k/to_v fused into qkv_proj, gate_layer + proj fused into fc1's gate/value halves, no
// AdaLN or attention gate). Without a provider it runs Attention::Dense; stage B3-C installs
// the Qwen21 LayerNorm + rope/mask providers (native/core/dit2d_qwen21_block.cpp). Krea 2 is
// the same skeleton plus GQA + an attention gate + pre/post norms (stage B2,
// native/core/dit2d_krea_block.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "zethus/core/h3_block.hpp"
#include "zethus/core/dit2d_weights.hpp"
#include "zethus/models/adapter_stack.hpp"

namespace zethus::core::dit2d {

struct DitBlockIO {
  const std::vector<float>* src{nullptr};  // the residual stream in, [tokens * hidden]; unused when `hidden` is set
  // On-device residual stream [tokens, hidden] in the block's activation dtype. When set, the block
  // reads from and writes to `hidden` in place without host<->device round-trips.
  const host::Buffer* hidden{nullptr};
  std::uint64_t tokens{0};
  // The native Krea block's DoubleSharedModulation row ([6 * hidden]); broadcast over the
  // sequence. When null, the run uses the no-AdaLN shift-0/scale-0/gate-1 pattern.
  const std::vector<float>* modulation_row{nullptr};
  // A Qwen21 run brings the whole table [rows, 6 * hidden] and the segments that index its rows
  // (the prefix tokens use the appended t=0 row, the target tokens the step's row). When set,
  // `modulation_row` is ignored and the segments must cover [0, tokens) exactly.
  std::span<const float> modulation;
  std::span<const zethus::h3::Segment> segments;
  // A caller-built rope table (Qwen21's real interleaved 3-axis frequencies). Null builds the
  // zero-angle table the Krea blocks use.
  const zethus::h3::RopeTables* rope{nullptr};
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

  // Adopts an already-created H3Block as the block (the Krea factory uses this; `dims` must
  // match the H3Block's).
  static Result<DitBlock> adopt(host::Context& context, zethus::h3::H3Block block, const BlockDims& dims);
  // Installs the attention provider: a block with one runs Attention::Provided; without one
  // runs Attention::Dense.
  void set_attention_provider(std::unique_ptr<zethus::h3::AttentionProvider> provider) noexcept;
  // Installs a mean-centred LayerNorm provider for the block's two modulated norms (Qwen21);
  // without one the block runs H3Block's RMS norm.
  void set_norm_provider(std::unique_ptr<zethus::h3::NormProvider> provider) noexcept;
  // Attaches the unmerged low-rank branches of one checkpoint module to the H3Block slot that
  // module maps to. Only slots that are a one-to-one map are accepted; a fused slot (Qwen21's
  // qkv/fc1, Krea's qkv/fc1) is refused by name rather than half-applied.
  Status set_adapters(std::string_view module, std::span<const zethus::h3::LowRankFactors> factors);

  // Binds every module of one block's adapter stack to its native slot, including the fused
  // qkv/fc1 slots (the per-module factors are stacked into their block-diagonal form) and Krea's
  // GQA-expanded K/V. Anything that cannot be represented is refused by name.
  Status set_adapters(const zethus::models::AdapterStack& stack, std::uint32_t block_index);

  // Streams another checkpoint block's weights into this block in place (one block resident at a
  // time). The sources hold spans valid only for the call. Refuses a block outside the family.
  Status reload_with(zethus::h3::BlockWeightSource& source);
  Status reload(const SafetensorsFile& file, std::uint32_t block_index);

  // Weight streaming that overlaps the compute, as H3Block gives it (ABI 1.10): whether the block's layers can stream ahead, a
  // source's layers and vectors queued on the copy stream into the second set behind `after_mark`, the fence that makes the next run
  // read that set, what is staged and not activated, forgetting it (the caller waits for the context first), and what the second set
  // takes.
  bool can_prefetch() const noexcept;
  Status prefetch_with(zethus::h3::BlockWeightSource& source, std::uint64_t after_mark);
  Status activate_prefetched();
  bool has_prefetched() const noexcept;
  void discard_prefetched() noexcept;
  std::uint64_t standby_bytes() const noexcept;

  // What the block's norm vectors' uploads have cost the host since it was made (H3Block::VectorStats), and the buffer the run reads the
  // vector `slot` from: as H3Block gives them.
  zethus::h3::H3Block::VectorStats vector_stats() const noexcept;
  const host::Buffer& vector_buffer(zethus::h3::VectorSlot slot) const;

  // Resident weight sets on the shared scratch pool (H3Block::make_resident / use_resident): keeps
  // every block's weights in VRAM without duplicating the per-block scratch buffers.
  Status make_resident(std::uint32_t blocks,
                       const std::function<std::unique_ptr<zethus::h3::BlockWeightSource>(std::uint32_t)>& source_for,
                       const std::function<bool()>& cancel = {});
  Status use_resident(std::uint32_t index);
  bool resident_ready() const noexcept;
  // Frees the H3 block's run scratch; the weight sets stay (see H3Block::release_scratch).
  Status release_scratch();


 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit DitBlock(std::unique_ptr<Impl> impl);
};

// The source row of a fused slot's adapter that output row `row` takes: identity, or the GQA
// head-major expansion the Krea block's expand_kv applies (each KV head's head_dim rows repeated
// `repeat` times). dit2d_krea_block.cpp's expand_kv and this must stay one formula: the adapter's
// delta has to land on the same fused rows the block's K/V weights were expanded onto.
inline std::uint32_t fused_adapter_source_row(std::uint32_t row, std::uint32_t repeat, std::uint32_t head_dim) {
  if (repeat <= 1 || head_dim == 0) return row;
  return (row / head_dim / repeat) * head_dim + (row % head_dim);
}

// Opens the Qwen21 checkpoint weight source for `block_index` (shared by block creation and tests).
std::unique_ptr<zethus::h3::BlockWeightSource> qwen21_block_source(const SafetensorsFile& file, const BlockDims& dims,
                                                                   std::uint32_t block_index);

// The native Krea 2 block (GQA + attention gate + pre/post norms): an H3Block whose runs are
// Attention::Provided through a KreaAttentionProvider.
Result<DitBlock> krea2_turbo_block(host::Context& context, const SafetensorsFile& file, std::uint32_t block_index, DType activation,
                                   zethus::h3::BlockOptions::VectorUpload vector_upload = zethus::h3::BlockOptions::VectorUpload::Separate);

}  // namespace zethus::core::dit2d
