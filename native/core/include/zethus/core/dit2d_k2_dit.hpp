// Stage B3-B: the native Krea 2 DiT forward (the SingleStreamDiT port, krea2_mmdit.py).
// See native/core/src/dit2d_k2_dit.cpp for the piece-by-piece map (first, txtfusion, txtmlp,
// tmlp/tproj, the 28 native K2 blocks, last) and for what is not ported yet (the K2 rope, the
// attention mask).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "zethus/core/dit2d_block.hpp"
#include "zethus/core/dit2d_krea_block.hpp"
#include "zethus/core/dit2d_weights.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/models/adapter_stack.hpp"

namespace zethus::core::dit2d {

// The K2 DiT: `first`, `txtfusion`, `txtmlp`, `tmlp`/`tproj`, the native K2 blocks and `last`.
class K2DiT {
 public:
  // Builds the DiT-level pieces from the checkpoint and `block_count` of the K2 blocks
  // (1..28). The production pipeline asks for all 28; a host smoke test may ask for fewer,
  // since one K2 block holds its layers as float32 on the mock backend (about 2 GB each).
  static Result<K2DiT> create(host::Context& context, const SafetensorsFile& file, std::uint32_t block_count = 28,
                              const models::AdapterStack* adapters = nullptr, std::uint64_t resident_budget_bytes = 0);
  ~K2DiT();
  K2DiT(K2DiT&&) noexcept;
  K2DiT& operator=(K2DiT&&) noexcept;

  std::uint32_t block_count() const noexcept;
  std::uint32_t resident_block_count() const noexcept;
  std::uint64_t resident_weight_bytes() const noexcept;
  // How many times the run loop has applied the adapter stack to a block (diagnostic): a resident
  // block must be adapted once for the object's lifetime, not once per denoise step.
  std::uint64_t adapter_application_count() const noexcept;
  // What its block's norm vectors' uploads have cost the host since the block was made (H3Block::VectorStats): a job reads it before and
  // after and reports the difference.
  h3::H3Block::VectorStats vector_stats() const noexcept;

  // Frees the device buffers a later run rebuilds (the text-fusion/projection weights, the
  // text/final/step scratch and the block's run scratch); the host weight copies and the
  // resident block bank stay. Used before a VAE decode so the cached model does not sit beside
  // the decoder's working set in VRAM.
  void release_transient();
  // When enabled, the prompt-only device weights (the text-fusion blocks and txtmlp) are freed
  // right after the text stack is encoded, before the block loop allocates its scratch. Only for
  // a single-context job (no CFG): with two alternating legs the next call re-uploads them.
  void free_prompt_weights_after_encode(bool enable) noexcept;

  // The K2 DiT forward (krea2_mmdit.py SingleStreamDiT.forward + encode_prompt):
  // img_tokens [T, 64] (the patchified latent) and context [L, 12, 2560] (the text encoder's
  // layer stack) -> the velocity of the image tokens [T, 64].
  // grid_h/grid_w: the target image's patch grid, for the real interleaved rope. Passing zero
  // keeps the old identity-rope path (used by the one-block host smoke test).
  // cond_tokens: the packed conditioning latents ([sum(grid_h*grid_w) of the spans, 64]) the
  // reference prepends to the image tokens with frame-numbered rope - empty for a plain run.
  Result<std::vector<float>> run(const std::vector<float>& img_tokens, const std::vector<float>& context, double t,
                                std::uint32_t grid_h = 0, std::uint32_t grid_w = 0,
                                const std::vector<float>& cond_tokens = {},
                                const std::vector<CondSpan>& cond_spans = {}) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit K2DiT(std::unique_ptr<Impl> impl);
};

// How the Krea 2 blocks' four norm vectors go up (BlockOptions::vector_upload) for a job with these adapters. Without any, the block takes
// the diagnostic's choice (Auto: the environment variable ZETHUS_VECTOR_PACK decides, a knob and not a setting, and the verified separate
// path is the default - no new default before a device receipt has shown the packed range is the four buffers bit for bit and one physical
// copy). With adapters, the separate path.
h3::BlockOptions::VectorUpload krea_vector_upload(const models::AdapterStack* adapters) noexcept;

}  // namespace zethus::core::dit2d
