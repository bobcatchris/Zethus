// The implementation of Ltx25Block, in a header of its own so that the joint block (ltx25_joint.cpp) can run the two streams' blocks
// phase by phase with their states staying on the device. Internal to zethus_ltx25; it is not installed and not part of the
// library's interface.
//
// A block runs in four steps, which Ltx25Block::run() does one after the other and the joint block interleaves with the
// audio/video cross attention:
//
//   prepare()             checks the inputs, cuts the sequence into runs, sizes the scratch buffers
//   begin()               uploads the stream, the context, the modulation vectors and the RoPE tables
//   attention_phase()     self-attention, then the cross-attention on the text context (the stream stays on the device)
//   feed_forward_phase()  the feed-forward
//   finish()              downloads the stream
//
// The steps run the same operations in the same order whether they are called by run() or by the joint block.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ltx25_stage_ops.hpp"
#include "zethus/core/ltx25_block.hpp"

namespace zethus::ltx25 {

struct Ltx25Block::Impl : detail::StageOps {
  BlockDims dims;

  std::vector<detail::LinearDevice> linears;     // by LinearSlot
  std::vector<host::Buffer> norm_weights;        // Attn1QNorm, Attn1KNorm, Attn2QNorm, Attn2KNorm, float32
  std::vector<float> scale_shift_table;          // [9, dim]
  std::vector<float> prompt_scale_shift_table;   // [2, dim]

  struct Scratch {
    std::uint32_t tokens{0};
    std::uint32_t context_tokens{0};
    std::uint32_t runs{0};
    std::optional<host::Buffer> x, ctx_in, ctx_mod, ada, pada, cos, sin, n, attn, h, f;
    AttentionScratch att;
  } scratch;

  // The consecutive tokens that share one timestep, in order, as the current call has them (see BlockInputs::run_rows).
  struct Run {
    std::uint64_t first{0};
    std::uint64_t rows{0};
  };
  std::vector<Run> runs;

  Impl(host::Context& context, const BlockDims& block_dims, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), block_dims.heads, block_dims.head_dim, block_dims.norm_eps, "LTX 2.5 block"),
        dims(block_dims) {}

  // Where the layers of the reloads so far were decoded (Ltx25Block::weight_decode_counts).
  WeightDecodeCounts decoded;
  // The weights of another block written into this block's buffers (Ltx25Block::reload).
  Status reload(BlockWeightSource& weights);

  // Streaming the next block in while this one computes (ABI 1.10; Ltx25JointBlock::prefetch): the layers go into their standby buffers (see
  // StageOps::prefetch_layer), the four norm weights into a standby set of their own, and the two modulation tables, which live on the host, are
  // read and kept. activate() is the moment between two blocks: the layers are formed from the standby buffers, the norm weights are swapped
  // in, the tables replaced. Both leave the block as reload leaves it, when it comes to the weights.
  struct Standby {
    bool ready{false};
    std::vector<std::optional<host::Buffer>> norms;  // by VectorSlot, swapped with norm_weights
    std::vector<float> scale_shift_table;
    std::vector<float> prompt_scale_shift_table;
  } standby;
  Status prefetch(BlockWeightSource& weights, std::uint64_t after_mark);
  // `keep`: the activation of a set the resident bank holds (Z-188): the set stays complete and can be activated again (StageOps::activate_layer's
  // keep; the norm weights are swapped, the tables copied), and deactivate() hands back what the activation took. Without it the set is consumed.
  Status activate(bool keep = false);
  void deactivate();

  // A whole standby set, apart from the block's own (the resident bank keeps one for each block it holds): every layer's standby, the norm weights'
  // and the tables'. exchange_standby swaps the block's set with the bundle's, which is how a set is filled (the block prefetches into the set it
  // has, and the set is exchanged in for the purpose) and how it is activated, without the block's own copy of the code knowing of either.
  struct StandbyBundle {
    std::vector<detail::LinearDevice::Standby> linear;  // by LinearSlot
    Standby block;
  };
  void exchange_standby(StandbyBundle& bundle);

  // Set by ensure_scratch when it made new buffers: what a run is told to find on the device (BlockInputs::x_on_device and the like) is not there.
  bool scratch_fresh{false};
  Status ensure_scratch(std::uint32_t tokens, std::uint32_t context_tokens, std::uint32_t run_count);
  Status prepare(const BlockInputs& in);
  Status begin(const BlockInputs& in);
  Status attention_phase(const BlockInputs& in, bool capture, BlockResult& result);
  Status feed_forward_phase(const BlockInputs& in, bool capture, BlockResult& result);
  // Waits for the stream's work and downloads the stream into `result.x`; `download` false returns at once, the stream stays on the device (the
  // block that follows takes it from there: BlockInputs::x_on_device).
  Status finish(bool capture, BlockResult& result, bool download = true);
  Status execute(const BlockInputs& in, bool capture, BlockResult& result);
  Result<BlockResult> run(const BlockInputs& in, bool capture);

  // The stream's modulated norm, run by run: each run of tokens takes its own scale and shift from the AdaLN vectors.
  Status modulate_runs(const host::Buffer& src, const host::Buffer& dst, std::uint32_t scale_slot, std::uint32_t shift_slot);
  // x = x + a * gate, run by run, each run with its own gate.
  Status gated_residual_runs(const host::Buffer& x, const host::Buffer& a, std::uint32_t gate_slot);
};

namespace detail {

struct BlockAccess {
  using Impl = Ltx25Block::Impl;
  static Impl& impl(Ltx25Block& block) noexcept { return *block.impl_; }
};

}  // namespace detail
}  // namespace zethus::ltx25
