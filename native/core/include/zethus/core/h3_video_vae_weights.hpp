// The weights of the MiniMax H3 video VAE's ViT decoder, read the way the core's H3 block takes them (checkpoint minimax_h3_video_vae_int8_convrot).
//
// The decoder is 36 transformer blocks of 2048 wide (32 heads of 64, a feed-forward of 8192) between an embedder and a head. A block is the H3
// DiT's block with the AdaLN taken out: `x = x + scale1 * attn(rmsnorm(x) * norm1)` and `x = x + scale2 * ff(rmsnorm(x) * norm2)`, with scale1 and
// scale2 learned per channel, the q and k per-head RMS norms without a weight, dense attention over every token and a RoPE over the first 48 of a
// head's 64 channels. So it runs on H3Block unchanged, made without AdaLN: the block's modulation (BlockInputs::modulation) is one row whose shift and
// scale chunks are 0 and whose two gate chunks are scale1 and scale2, `norm1` and `norm2` are the block's own norm weights, and the q and k norm
// weights are ones. Four layers a block are int8 ConvRot (group 256) with a bias.
//
// What differs from the DiT's checkpoint and is handled here:
//   * the fused to_qkv layer stores its rows interleaved head by head (head, q/k/v, channel) where the block reads (q/k/v, head, channel); the rows
//     (the int8 values, their scales and the bias) are regrouped when the layer is read (the engine's `group_qkv_rows`, which regroups them at load);
//   * the layers are called attn.to_qkv, attn.to_out, ff.w1 and ff.w2, the norms norm1.weight and norm2.weight, and every layer has a bias.
//
// Outside the blocks: the embedder (24 latent channels to 2048) with the 1 x 1 x 1 post_quant_conv and the latents' denormalization folded into it,
// the four register tokens, the final LayerNorm and the head (2048 to 3072 = 3 channels x 4 frames x 16 x 16 pixels of a latent voxel).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3::vae {

struct VaeDims {
  std::uint32_t hidden{2048};
  std::uint32_t heads{32};
  std::uint32_t head_dim{64};
  std::uint32_t ffn{8192};
  std::uint32_t layers{36};
  std::uint32_t rope_pairs{24};  // channels [0, 24) of every head rotate against [24, 48)
  float norm_eps{1e-5F};
  // Pixels one latent voxel decodes to: kPixelChannels x kTemporalRatio x kSpatialRatio x kSpatialRatio.
  std::uint32_t patch_values() const noexcept { return kPixelChannels * kTemporalRatio * kSpatialRatio * kSpatialRatio; }

  // The block's dimensions. The block is made without AdaLN, so the width of the time embedding is never read; the block asks for it to be non-zero.
  BlockDims block_dims() const noexcept {
    BlockDims d;
    d.hidden = hidden;
    d.heads = heads;
    d.head_dim = head_dim;
    d.ffn = ffn;
    d.time_dim = 1;
    d.rope_pairs = rope_pairs;
    d.norm_eps = norm_eps;
    return d;
  }
};

// Reads one block ("decoder.transformer_blocks.<n>."). `file` must outlive the source and the views it hands out.
class VaeBlockSource final : public BlockWeightSource {
 public:
  VaeBlockSource(const SafetensorsFile& file, std::uint32_t block_index, const VaeDims& dims = {});

  Result<ltx25::LinearWeights> linear(LinearSlot slot) override;
  Result<ltx25::EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override;
  // The fused qkv layer is regrouped into owned buffers, so its int8 rows are valid until the next call for that slot or the source's end;
  // the other layers are views into the file, as the DiT's.
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;

  // The block's modulation as BlockInputs::modulation wants it, one row [6, hidden] float32: shift and scale of both norms are 0, the attention's
  // gate is scale1 and the feed-forward's is scale2 (the chunk order of kAdaChunks).
  Result<std::vector<float>> modulation();

  const std::string& key_prefix() const noexcept { return prefix_; }

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
  VaeDims dims_;
  std::vector<std::uint32_t> qkv_source_;  // new row r of the fused qkv layer is row qkv_source_[r] of the checkpoint's
  std::vector<std::int8_t> qkv_q_;
};

// The tensors outside the blocks, as the decoder's forward uses them (decoder.* and the two latent tensors).
struct VaeEdgeWeights {
  std::uint32_t hidden{0};
  // latent channel c of a voxel (the denoiser's normalized latent) to the hidden stream:  h = embed_weight * z + embed_bias, [hidden, 24] row-major.
  // The engine denormalizes (z * std + mean), then runs post_quant_conv (a 1 x 1 x 1 convolution) and the embedder; the three affine maps are one here.
  std::vector<float> embed_weight;
  std::vector<float> embed_bias;
  std::vector<float> registers;   // [4, hidden]
  std::vector<float> norm_weight; // the final LayerNorm, [hidden]
  std::vector<float> norm_bias;
  std::vector<float> proj_weight; // [3072, hidden] row-major, float32 as the checkpoint stores it
  std::vector<float> proj_bias;   // [3072]
  std::vector<float> latents_mean;
  std::vector<float> latents_std;
};

Result<VaeEdgeWeights> read_edge_weights(const SafetensorsFile& file, const VaeDims& dims = {});

}  // namespace zethus::h3::vae
