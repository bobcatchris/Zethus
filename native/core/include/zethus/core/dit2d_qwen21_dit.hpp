// Stage B3-C: the native Qwen-Image-2.1 DiT forward (qwen21/transformer.py).
//
// Host side: img_in, txt_in (zero-centre RMSNorm + two linears + GELU), the timestep embedder and
// modulation head, norm_out and proj_out. The 32 blocks are the native B1 H3Block with B3-C's
// LayerNorm and rope/mask providers. No worker, no torch: a refusal is an error, never a fallback.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

class Qwen21DiT {
 public:
  // `block_count` lets a host test load a prefix of the 32 blocks (a whole model is far too large
  // for the mock's host memory); the pipeline asks for all of them.
  static Result<Qwen21DiT> create(host::Context& context, const SafetensorsFile& file, std::uint32_t block_count = 32,
                                  const models::AdapterStack* adapters = nullptr, std::uint64_t resident_budget_bytes = 0);
  ~Qwen21DiT();
  Qwen21DiT(Qwen21DiT&&) noexcept;
  Qwen21DiT& operator=(Qwen21DiT&&) noexcept;

  std::uint32_t block_count() const noexcept;
  std::uint32_t resident_block_count() const noexcept;
  // How many times the run loop has applied the adapter stack to a block (diagnostic): a resident
  // block must be adapted once for the object's lifetime, not once per denoise step.
  std::uint64_t adapter_application_count() const noexcept;

  // Frees the device buffers a later run rebuilds (the stitch weights, the text projection
  // cache, the block's run scratch); the resident block weights stay. Used before a VAE decode
  // so the cached model does not sit beside the decoder's working set in VRAM.
  void release_transient();

  // latent: [tokens, 64] patchified latent; text: [text_tokens, 4096] Qwen3-VL hidden states;
  // height/width: the target image's patch grid (so the rope's height/width axes are centered).
  // t is the worker's timestep/1000; returns the velocity [tokens, 64].
  Result<std::vector<float>> run(const std::vector<float>& latent, const std::vector<float>& text, std::uint32_t height,
                                 std::uint32_t width, double t) const;

 private:
  struct Impl;
  explicit Qwen21DiT(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::core::dit2d
