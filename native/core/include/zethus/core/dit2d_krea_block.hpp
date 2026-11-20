// Stage B2: the native DiT block for Krea 2 (docs/NATIVE_DIT2D_PLAN.md).
//
// Krea 2 is the Qwen21 block's skeleton plus GQA (wk/wv at 12 KV heads for 48 query
// heads), the "attn.gate" attention gate (applied by a KreaAttentionProvider as 2 *
// sigmoid of the gate) and pre/post norms ("prenorm.scale"/"postnorm.scale"); "mod.lin"
// is the per-token modulation row the no-AdaLN path brings. See
// native/core/src/dit2d_krea_block.cpp for the tensor map this consumes and the
// KreaAttentionProvider that applies the gate.
#pragma once

#include "zethus/core/dit2d_block.hpp"
#include "zethus/core/dit2d_weights.hpp"

namespace zethus::core::dit2d {

// The Krea 2 spec, mirroring kKrea in dit2d_weights.cpp: 28 blocks, hidden 6144, 48
// heads, 12 KV heads of 128, ffn 16384.
inline const BlockDims kKrea2{ "krea", "blocks", 28, 6144, 48, 12, 128, 16384 };

// The native Krea 2 block: an H3Block (AdaLN off, gate on) whose runs are
// Attention::Provided through a KreaAttentionProvider.
Result<DitBlock> krea2_turbo_block(host::Context& context, const SafetensorsFile& file,
                                   std::uint32_t block_index, DType activation);

}  // namespace zethus::core::dit2d
