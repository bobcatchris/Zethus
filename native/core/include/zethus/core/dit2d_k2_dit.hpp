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

// How a DiT's blocks sat on the card for a run, said three ways because they cost three ways: all of them resident between the steps
// (full); some resident with a tail streamed through the last set on every step (partial); or the born set alone, streaming every
// block after the first on every step (streaming).
enum class Residency { Full, Partial, Streaming };
inline const char* residency_name(Residency r) noexcept {
  switch (r) {
    case Residency::Full: return "full";
    case Residency::Partial: return "partial";
    case Residency::Streaming: return "streaming";
  }
  return "streaming";
}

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
  // How the blocks sit (Residency), and how many of them go through the streaming set on every step: none when all are resident, and
  // with a bank every block after its last pinned set.
  Residency residency() const noexcept;
  std::uint32_t streamed_block_count() const noexcept;
  // The tail's ledger, since the DiT was made: how many streamed blocks were staged ahead of their run (H3Block::prefetch, on the copy
  // stream while the block before ran) and how many were reloaded in place (the device waiting for the upload).
  std::uint64_t tail_prefetch_count() const noexcept;
  std::uint64_t tail_reload_count() const noexcept;
  // Whether a streamed block is staged and not activated yet (between the steps of a run that ended early: never after a step that
  // returned, which waits for such a copy and forgets it).
  bool has_tail_prefetch() const noexcept;
  // What the second weight set takes when the first prefetch makes it, measured on the first set (standby_bytes, 0 for a block that
  // cannot stream ahead).
  std::uint64_t standby_bytes() const noexcept;
  // How many times the run loop has applied the adapter stack to a block (diagnostic): a resident
  // block must be adapted once for the object's lifetime, not once per denoise step.
  std::uint64_t adapter_application_count() const noexcept;
  // How many times the text fusion has prepared a context since the DiT was made (diagnostic): once per context, so one
  // prepare for a job without CFG and two for one with static CFG, however many steps either runs.
  std::uint64_t text_encode_count() const noexcept;
  // Bytes of projected image and reference rows the run wrote straight into the stream on the device since the DiT was made: each is
  // a byte that used to come down to the host, be packed, and go up again (two copies a byte). A job reports the difference.
  std::uint64_t projected_row_bytes() const noexcept;
  // Whether this DiT runs a CFG step's two legs block-major (krea_cfg_block_major, read when the DiT was made), and how many CFG steps
  // have run that way since (diagnostic): a job reports the difference, so its record says which traversal made its picture.
  bool cfg_block_major() const noexcept;
  std::uint64_t block_major_step_count() const noexcept;
  // What its block's norm vectors' uploads have cost the host since the block was made (H3Block::VectorStats): a job reads it before and
  // after and reports the difference.
  h3::H3Block::VectorStats vector_stats() const noexcept;

  // Frees the device buffers a later run rebuilds (the text-fusion/projection weights, the
  // text/final/step scratch and the block's run scratch); the host weight copies and the
  // resident block bank stay. Used before a VAE decode so the cached model does not sit beside
  // the decoder's working set in VRAM.
  void release_transient();
  // When enabled, the prompt-only device weights (the text-fusion blocks and txtmlp) are freed
  // once the job's contexts are prepared, before the block loop goes on: after the first for a
  // job of one context (`contexts` 1), after the second for CFG's two legs (`contexts` 2), where
  // the second leg still needs them. A context beyond those uploads them again and lets them go
  // again after its preparation.
  void free_prompt_weights_after_encode(bool enable, std::uint32_t contexts = 1) noexcept;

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

  // One CFG step, both legs of the same denoise time, run block-major (handoff Section 4, item 5): every block is loaded (and
  // adapted) once and then runs each leg on its own stream, length and rope. Leg-major - `run`, then `run` again - loads every
  // streamed block once a leg, and with CFG the pipeline pins at most 26 blocks, so Raw streams the rest on both legs of every step.
  // Each leg is the arithmetic of its own `run`, bit for bit; what changes is only that the second leg's stream is alive beside the
  // first's (its rows in F32 and in the blocks' storage, for as long as the DiT lives). A DiT with every block resident has no
  // transfer to save, and the pipeline does not ask it to.
  struct CfgStep {
    std::vector<float> positive;
    std::vector<float> negative;
  };
  Result<CfgStep> run_pair(const std::vector<float>& img_tokens, const std::vector<float>& positive_context,
                           const std::vector<float>& negative_context, double t, std::uint32_t grid_h = 0,
                           std::uint32_t grid_w = 0, const std::vector<float>& cond_tokens = {},
                           const std::vector<CondSpan>& cond_spans = {}) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit K2DiT(std::unique_ptr<Impl> impl);
};

// Whether the Krea 2 DiT's streamed tail is staged ahead of its run (K2DiT::create reads it once): the environment variable
// ZETHUS_TAIL_PREFETCH, "1" and nothing else. A diagnostic, not a setting: off is the verified path, and no Krea job streams its tail
// ahead before a device receipt has shown the gain (the mock shows only that it is the same bits). Never with adapters: a streamed
// block's adapters are folded after a reload in place.
bool krea_tail_prefetch(const models::AdapterStack* adapters) noexcept;

// Whether a Krea 2 DiT runs a CFG step's two legs block-major (K2DiT::run_pair): the environment variable ZETHUS_CFG_BLOCK_MAJOR, "1"
// and nothing else, read when the DiT is made. A diagnostic, not a setting: off is the verified path, and no Krea job runs its legs
// block-major before a device receipt has shown the gain (the mock shows the same bits and the streamed reloads halved, never a time).
// The pipeline asks for it only when a tail streams: with every block resident there is no transfer to save, and the second leg's
// stream would be paid for nothing.
bool krea_cfg_block_major() noexcept;

// How the Krea 2 blocks' four norm vectors go up (BlockOptions::vector_upload) for a job with these adapters. Without any, the block takes
// the diagnostic's choice (Auto: the environment variable ZETHUS_VECTOR_PACK decides, a knob and not a setting, and the verified separate
// path is the default - no new default before a device receipt has shown the packed range is the four buffers bit for bit and one physical
// copy). With adapters, the separate path.
h3::BlockOptions::VectorUpload krea_vector_upload(const models::AdapterStack* adapters) noexcept;

}  // namespace zethus::core::dit2d
