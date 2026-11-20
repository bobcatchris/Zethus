// Stage B3-C: the two pieces H3Block cannot express for Qwen-Image-2.1 (docs/NATIVE_DIT2D_PLAN.md).
//
// Qwen21's img_norm1/img_norm2 are mean-centred LayerNorm without a learned affine (the plugin
// ABI's row norm is RMS or none), and its attention is a joint text+image sequence whose prefix
// is causal while the target attends everything, with an interleaved 3-axis complex RoPE. The
// first is a NormProvider, the second an AttentionProvider; the seven linears, per-head QK RMS,
// SwiGLU and gated residuals stay on H3Block's device path (the B1 weight map).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/dit2d_block.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

// State shared by the providers of one forward: the rope frequencies of the joint sequence and
// the index where the image (target) tokens start. The DiT fills it before running the blocks.
struct Qwen21AttentionState {
  const std::vector<float>* rope{nullptr};  // [tokens, pairs, 2] interleaved (cos, sin) float32
  std::uint32_t prefix{0};                  // the number of prefix (text) tokens
  std::uint32_t tokens{0};                  // the joint sequence's token count
};

// Interleaved complex rope of the worker's QwenImage21Rope: axes (16, 56, 56), theta 1e4,
// 8192 positive indices and 1024 negative ones at table slot 9216 + p. Text tokens use their
// position on all three axes; image tokens use frame = text_len and centred height/width.
// Returns [tokens, 64, 2] float32 (cos, sin of each pair's angle).
Result<std::vector<float>> qwen21_rope_table(std::uint32_t text_tokens, std::uint32_t height, std::uint32_t width, double theta = 1e4);

// img_norm1/img_norm2 as a NormProvider: mean-centred LayerNorm without a learned affine, then
// the run's per-segment (1 + scale) + shift, computed in float32. Exposed so a host test can pin
// the norm arithmetic without loading a checkpoint.
class Qwen21NormProvider final : public zethus::h3::NormProvider {
 public:
  Status modulate(const zethus::h3::NormCall& call) override;
};

// The joint attention as a provider: causal prefix on the host (a few hundred tokens), target rows
// on the card through the same GEMM/softmax composition as the block's Dense attention. Exposed so
// a host test can pin the target path against a small float64 reference.
std::unique_ptr<zethus::h3::AttentionProvider> make_qwen21_attention_provider(const Qwen21AttentionState& state);

// The native Qwen21 block: B1's H3Block with the Qwen21 providers installed.
Result<DitBlock> qwen21_turbo_block(host::Context& context, const SafetensorsFile& file, std::uint32_t block_index, DType activation,
                                    const Qwen21AttentionState& attention);

}  // namespace zethus::core::dit2d
