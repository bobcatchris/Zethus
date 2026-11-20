// Native still-image DiT weight map (Stage B0 of docs/NATIVE_DIT2D_PLAN.md).
//
// The real int8 ConvRot checkpoints were read header-only in docs/native_dit2d_tensor_map.md:
// Qwen-Image-2.1 has 32 blocks of hidden 4096 with an QK norm and a three-linear img MLP;
// Krea 2 has 28 blocks of hidden 6144 with GQA (12 KV heads), an attention gate and pre/post
// norms. Both store every linear as I8 rows plus an F32 row-scale vector. This file is the
// single place that names those tensors and checks their shapes before any device memory is
// asked for. It is pure host code: no torch, no GPU, no worker.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

struct BlockDims {
  std::string family;
  std::string prefix;        // the checkpoint's block prefix
  std::uint32_t blocks{0};   // how many blocks the checkpoint holds
  std::uint32_t hidden{0};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};  // == heads except in Krea's GQA
  std::uint32_t head_dim{128};
  std::uint32_t ffn{0};
  float norm_eps{1e-5F};  // the block's QK RMSNorm and (where it has them) its pre/post norms
};

// The dimension table for the six still-image families dit2d.cpp plans for. Unknown family -> nullptr.
const BlockDims* block_dims(std::string_view family) noexcept;

// "transformer_blocks.7.attn.to_q.weight" / "blocks.7.attn.wq.weight" etc.
std::string block_tensor(std::string_view family, std::uint32_t block, std::string_view module);

// Every linear the block needs, with the shape its rows and row scales must have. A missing or
// misshapen tensor names the exact module that failed; no device allocation happens before this.
Result<void> validate_block_weights(const SafetensorsIndex& index, std::string_view family, std::uint32_t block);

// The same check with explicit dims: the shape rules are driven by the table, so a host test can
// exercise them with a miniature file instead of writing hundreds of megabytes of zero rows.
Result<void> validate_block_weights(const SafetensorsIndex& index, const BlockDims& dims, std::uint32_t block);

}  // namespace zethus::core::dit2d
