// Stage B3-D: the Qwen-Image-2.1 image VAE decoder (qwen_vae.safetensors).
//
// Qwen's AutoencoderKLQwenImage21 is the Wan 2.1 causal 3D VAE with 16 latent channels and a
// 2x2 latent patch: the DiT emits [tokens, 64] = [16 channels x 4 pixels] over a grid of
// width/16 x height/16. This class maps the diffusers-named, BF16 checkpoint onto the native
// Wan VAE decoder weights and drives the existing Wan22VaeDecoder; no worker, no torch.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/wan22_vae.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

// Reads every `decoder.*` tensor and `post_quant_conv` from the real Qwen VAE checkpoint into
// the Wan decoder weight layout. Refuses a missing, misshapen or non-finite tensor by name.
Result<wan22::VaeDecoderWeights> load_qwen_vae_decoder(const SafetensorsFile& file);

class QwenVaeDecoder {
 public:
  // `grid_h`, `grid_w` are the DiT's latent grid (pixels / 16); the VAE sees twice that per axis.
  static Result<QwenVaeDecoder> create(host::Context& context, const SafetensorsFile& file, std::uint32_t grid_h, std::uint32_t grid_w);
  ~QwenVaeDecoder();
  QwenVaeDecoder(QwenVaeDecoder&&) noexcept;
  QwenVaeDecoder& operator=(QwenVaeDecoder&&) noexcept;

  // The DiT's output, [grid_h * grid_w, 64]. Returns unclamped RGB in the Wan tensor layout.
  Result<wan22::VaeTensor> decode(const std::vector<float>& latent_tokens) const;

 private:
  struct Impl;
  explicit QwenVaeDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::core::dit2d
