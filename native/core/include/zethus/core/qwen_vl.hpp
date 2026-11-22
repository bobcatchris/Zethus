// Qwen3-VL helpers shared by the native pipelines.
//
// The scalar host-side Qwen3VLRunner that used to live here was removed (Z-843): it ran the whole
// encoder on host loops (hours per gateway prompt) and its attention stage did not compute
// softmax(QK^T)V at all, so its states were wrong by construction. Every native Qwen3-VL text
// encode now runs on the device through the H3 text encoder (zethus/core/h3_text.hpp:
// CheckpointTextSource reads the plain bf16 / quanto int8 exports beside the NVFP4 one, and
// h3::encode_text_from_ids exposes the per-layer captures Krea 2's mid-layer stack needs).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace zethus::core::qwen_vl {

// MRoPE 3D positional rotary embedding computation helper
void compute_mrope_cos_sin(
    std::uint32_t pos_t,
    std::uint32_t pos_h,
    std::uint32_t pos_w,
    const std::vector<std::uint32_t>& mrope_sections,
    std::uint32_t head_dim,
    double rope_theta,
    std::span<float> out_cos,
    std::span<float> out_sin);

}  // namespace zethus::core::qwen_vl
