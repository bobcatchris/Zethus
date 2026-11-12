// Z-832: exact Wan2.1 VAE safetensors -> owning typed host weights.
#pragma once

#include <functional>

#include "zethus/formats/safetensors.hpp"
#include "zethus/models/wan22_vae.hpp"

namespace zethus::models::wan22 {

// Metadata-only: accepts a parsed bounded header without a payload mapping.
// Validates the ENTIRE requested half before payload access or weight allocation.
// Exact unprefixed Wan2.1 keys, F32 only, no alternate layout/precision fallback.
// Config bounds: positive even dim <= 96, positive z_dim <= 16, res blocks <= 2.
// Unrelated tensors (including the other half) are not inspected. Known absent
// shortcuts/temporal resamplers are rejected if present in the requested half.
Status validate_vae_encoder_checkpoint(const SafetensorsIndex&, const VaeConfig& = {},
                                       const std::function<bool()>& cancel = {});
Status validate_vae_decoder_checkpoint(const SafetensorsIndex&, const VaeConfig& = {},
                                       const std::function<bool()>& cancel = {});

// Owns every scalar; no mapping aliases. Convolutions retain [out,in,kt,kh,kw]
// without permutation (2d gets kt=1); gamma is flattened in channel order.
// All values must be finite. Polls cancellation before every tensor read and
// before each <=1 MiB conversion chunk (also before allocation and return).
// No partial weights escape on failure; the synchronous callback is not retained.
Result<VaeEncoderWeights> load_vae_encoder_weights(const SafetensorsFile&, const VaeConfig& = {},
                                                  const std::function<bool()>& cancel = {});
Result<VaeDecoderWeights> load_vae_decoder_weights(const SafetensorsFile&, const VaeConfig& = {},
                                                  const std::function<bool()>& cancel = {});
// Both halves are preflighted before ANY payload is accessed.
Result<VaeWeights> load_vae_weights(const SafetensorsFile&, const VaeConfig& = {},
                                   const std::function<bool()>& cancel = {});

}  // namespace zethus::models::wan22
