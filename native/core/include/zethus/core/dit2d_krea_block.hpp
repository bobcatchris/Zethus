// Stage B2: the native DiT block for Krea 2 (docs/NATIVE_DIT2D_PLAN.md).
//
// Krea 2 is the Qwen21 block's skeleton plus GQA (wk/wv at 12 KV heads for 48 query
// heads), the "attn.gate" attention gate (applied by a KreaAttentionProvider as
// sigmoid of the gate, krea2_mmdit.py Attention.forward -> ops.sigmoid_gate_) and
// pre/post norms ("prenorm.scale"/"postnorm.scale"); "mod.lin" is the per-token
// modulation row the no-AdaLN path brings. See
// native/core/src/dit2d_krea_block.cpp for the tensor map this consumes and the
// KreaAttentionProvider that applies the gate.
#pragma once

#include "zethus/core/dit2d_block.hpp"
#include <vector>
#include "zethus/core/dit2d_weights.hpp"

namespace zethus::core::dit2d {

// The Krea 2 spec, mirroring kKrea in dit2d_weights.cpp: 28 blocks, hidden 6144, 48
// heads, 12 KV heads of 128, ffn 16384.
inline const BlockDims kKrea2{ "krea", "blocks", 28, 6144, 48, 12, 128, 16384 };

// The interleaved 3-axis rope of krea2_mmdit.py: axes (116, 6, 6) at head_dim 128, theta from
// the checkpoint config (1e3). Text positions are all zero; image tokens use (frame 0, row, col)
// on the target grid. Returns [tokens, 64, 2] interleaved (cos, sin) float32.
Result<std::vector<float>> krea2_rope_table(std::uint32_t text_tokens, std::uint32_t grid_h, std::uint32_t grid_w,
                                            double theta = 1e3);

// One conditioning picture's span in the packed stream: its patch grid. The reference assigns
// frame numbers 1..N in order and centers each frame on the target grid.
struct CondSpan {
  std::uint32_t grid_h{0}, grid_w{0};
};

// The same table with conditioning frames inserted between the text rows and the image rows:
// text (0,0,0), reference k's tokens (k+1, row+off_h, col+off_w) with the frame centered on
// the target grid, then the target image (0, row, col) - the reference's reference_positions
// (krea2_main.py). With no spans this is exactly krea2_rope_table above.
Result<std::vector<float>> krea2_rope_table(std::uint32_t text_tokens, std::uint32_t grid_h, std::uint32_t grid_w,
                                            const std::vector<CondSpan>& spans, double theta = 1e3);

// The Krea 2 attention provider: full dense attention on the card, with the per-channel sigmoid
// gate applied on the host to the merged output. Exposed so a host test can pin it.
std::unique_ptr<zethus::h3::AttentionProvider> make_krea_attention_provider();

// Opens the Krea 2 checkpoint weight source for `block_index` (shared by block creation and tests).
std::unique_ptr<zethus::h3::BlockWeightSource> krea_block_source(const SafetensorsFile& file, const BlockDims& dims,
                                                                   std::uint32_t block_index);

// The native Krea 2 block: an H3Block (AdaLN off, gate on) whose runs are
// Attention::Provided through a KreaAttentionProvider. `vector_upload` is how
// its four norm vectors go up (BlockOptions::vector_upload): the verified
// separate path unless asked otherwise.
// Streams another Krea block's weights into a resident block, in place.
Status krea2_reload_block(DitBlock& block, const SafetensorsFile& file, std::uint32_t block_index);

Result<DitBlock> krea2_turbo_block(host::Context& context, const SafetensorsFile& file, std::uint32_t block_index, DType activation,
                                   zethus::h3::BlockOptions::VectorUpload vector_upload);

// The attention gate multiplier the provider applies to each channel of the attention
// output: sigmoid(gate) (krea2_mmdit.py Attention.forward: ops.sigmoid_gate_(out, [gate])
// is `out *= sigmoid(gate)`; there is no factor of two in the worker). Exposed so the
// host test pins the product the provider applies.
float krea_gate_multiplier(float logit) noexcept;

// The activation before the time projection: the checkpoint's tproj is
// Sequential(GELU(approximate="tanh"), Linear) (krea2_mmdit.py SingleStreamDiT.__init__;
// prepare_timestep: tvec = tproj(t) with t = tmlp(temb(t))). Exposed so the host test pins it.
float krea2_tproj_activation(float x) noexcept;

}  // namespace zethus::core::dit2d
