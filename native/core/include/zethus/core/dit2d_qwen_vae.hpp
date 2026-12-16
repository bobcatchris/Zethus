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

// The encoder half of the same 16-channel checkpoint (`encoder.*` + `quant_conv` first half as
// the posterior), for the Krea families whose DiT latent lives in this space.
Result<models::wan22::VaeEncoderWeights> load_qwen_vae_encoder(const SafetensorsFile& file);

class QwenVaeDecoder {
 public:
  // `grid_h`, `grid_w` are the DiT's latent grid (pixels / 16); the VAE sees twice that per axis.
  // With `defer_device` the 16-channel decoder's host side (weights, plan, preflight) is built
  // now and its device buffers are allocated later by initialize_device().
  static Result<QwenVaeDecoder> create(host::Context& context, const SafetensorsFile& file, std::uint32_t grid_h,
                                       std::uint32_t grid_w, bool defer_device = false);
  // Allocates the deferred device buffers; a no-op when the decoder was created initialized.
  Status initialize_device();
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

// The 16-channel encoder (qwen_vae.safetensors): the Krea families' latent space. Encodes a
// start/ref image to the DiT's [tokens, 64] layout (16ch latent, 2x2 patchify, qwen_scale
// normalization) - the exact inverse of the 16-channel decoder path above.
class QwenVaeEncoder16 {
 public:
  static Result<QwenVaeEncoder16> create(host::Context& context, const SafetensorsFile& file);
  ~QwenVaeEncoder16();
  QwenVaeEncoder16(QwenVaeEncoder16&&) noexcept;
  QwenVaeEncoder16& operator=(QwenVaeEncoder16&&) noexcept;

  // rgb interleaved [height, width, 3] in [-1, 1]. Returns [grid_h * grid_w, 64] with
  // grid = pixels / 16, ready to mix with noise at the start sigma.
  Result<std::vector<float>> encode(const std::vector<float>& rgb, std::uint32_t height, std::uint32_t width) const;

 private:
  struct Impl;
  explicit QwenVaeEncoder16(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The matching encoder for the 64-channel checkpoint (`encoder.*` + `quant_conv`): a start/ref
// image in [-1, 1] interleaved RGB at the job's pixel size goes in, the DiT's [tokens, 64]
// patchified latent comes out - the exact inverse layout of the 64-channel decoder above
// (2x2 patchify, mean-only quant_conv first half, latents_mean/std normalization).
// Device-resident like the decoder.
class QwenVaeEncoder {
 public:
  static Result<QwenVaeEncoder> create(host::Context& context, const SafetensorsFile& file);
  ~QwenVaeEncoder();
  QwenVaeEncoder(QwenVaeEncoder&&) noexcept;
  QwenVaeEncoder& operator=(QwenVaeEncoder&&) noexcept;

  // rgb interleaved [height, width, 3] in [-1, 1]. Returns [grid_h * grid_w, 64] with
  // grid = pixels / 16, ready to mix with noise at the start sigma.
  Result<std::vector<float>> encode(const std::vector<float>& rgb, std::uint32_t height, std::uint32_t width) const;

 private:
  struct Impl;
  explicit QwenVaeEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::core::dit2d
