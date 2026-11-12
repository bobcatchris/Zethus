// Typed host bindings for the Wan 2.2 I2V quanto checkpoint (Z-832).
#pragma once

#include <cstdint>
#include <functional>

#include "zethus/formats/safetensors.hpp"
#include "zethus/models/wan22_model.hpp"

namespace zethus::models::wan22 {

// Metadata-only preflight, also usable with parse_safetensors_header on a header-only read.
// Checks every required tensor's exact shape/dtype before any weight buffer is allocated.
// Globals are plain F32, except the BF16 text embeddings. Block linears are I8 with BF16
// row scales/biases; scalar BF16 input_scale/output_scale are metadata, NOT activation scales.
// Only the requested scope is inspected: unrelated blocks and tensors are never inventoried.
Status validate_model_checkpoint(const SafetensorsIndex& index, const ModelConfig& config = {},
                                 const std::function<bool()>& cancel = {});
Status validate_block_checkpoint(const SafetensorsIndex& index, std::uint32_t block_index,
                                 const BlockConfig& config = {}, const std::function<bool()>& cancel = {});

// Globals retain their original precision, widened to float. Conv3D [dim,36,1,2,2] is
// flattened without permutation: input column = channel*4 + dy*2 + dx. Head rows remain
// patch-major, channel-fastest: (dy*2 + dx)*16 + channel.
Result<ModelWeights> load_model_weights(const SafetensorsFile& file, const ModelConfig& config = {},
                                       const std::function<bool()>& cancel = {});

// Loads exactly one block, independent of total block count. Quanto products go through
// load_quanto_linear(storage=BF16), then widen to float: one BF16 rounding, not F32 decode.
// All returned weights/scales/biases must be finite. Cancellation is checked before reads,
// at each tensor and between <=16 MiB (float output) conversion chunks. On failure/cancel,
// no partial weights escape. The synchronous callback is never retained.
Result<BlockWeights> load_block_weights(const SafetensorsFile& file, std::uint32_t block_index,
                                       const BlockConfig& config = {}, const std::function<bool()>& cancel = {});

}  // namespace zethus::models::wan22
