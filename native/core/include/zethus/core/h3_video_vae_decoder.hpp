// The MiniMax H3 video VAE's decode on the core: latent windows in, pixels out (h3_video_vae_plan.hpp says where every pixel comes from,
// h3_video_vae_weights.hpp where the weights come from). The ViT of one window pass runs on H3Block, made without AdaLN, one layer at a time
// across ALL the passes of a window (layer-major: a window of 480 x 832 pixels is 12 tiles of 1,797 tokens; the 36 blocks are loaded 36 times and
// run 12 times each, not loaded 432 times), then each pass's tokens go through the final LayerNorm and the head and are unpatchified on the host.
//
// The embedder and the head are device GEMMs in the activation type, the final LayerNorm and the unpatchify are host code, and the blocks reload per sweep
// (W8A16 by default, the engine's own linear; W8A8 with the bias added after the int8 product is opt-in: DecoderOptions::linear). The attention is the
// fused operation on heads of 64 where the backend has it (ABI 1.17) and the dense chain elsewhere.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/core/h3_video_vae_weights.hpp"

namespace zethus::h3::vae {

struct DecoderOptions {
  BlockOptions block;  // the block's own knobs (the GEMM implementation, the score budget)
  // The attention of a block. The fused operation (ABI FLASH_ATTN) is a bfloat16 operation, on heads of 128 channels and, from ABI 1.17, on a backend that
  // has them, heads of 64 (this decoder's). Dense is any activation type: scores, softmax and values as separate operations, the scores of a pass cut into
  // pieces by BlockOptions::score_budget_elements. Auto is Flash for bfloat16 activations on a backend that takes the operation at this head width
  // (H3Block::flash_supported, asked once at create) and Dense otherwise; asking for Flash where the backend does not have it is refused by that backend.
  // ZETHUS_VAE_ATTENTION ("dense", "flash" or "auto") overrides the option: a diagnostic, to time the two on the card.
  enum class AttentionMode : std::uint8_t { Auto, Dense, Flash };
  AttentionMode attention{AttentionMode::Auto};
  // What the residual streams of the passes of one sweep may take on the device together. A clip's windows are decoded together while they fit (every
  // window in the sweep spares the 36 reloads of the blocks), and in more sweeps when they do not.
  std::uint64_t resident_budget_bytes{std::uint64_t{1536} << 20};
  // The most passes (tiles of windows) one sweep holds. A shorter sweep costs one more reload of the 36 blocks (0.2 to 0.3 s), and it lets the helper thread's
  // post-processing of a sweep's windows run beside the card's blocks of the next one instead of after the last of them.
  std::uint32_t max_passes_per_sweep{36};
  // How the blocks' int8 layers (all of the decoder's) are applied. W8A16, the default, is what the engine's own linear does: the weight is formed in the
  // activation type and the product is that type's GEMM. W8A8 rotates each activation row and quantizes it to int8, runs an int8 GEMM with exact int32
  // sums and scales the result back (the layer's bias is added after that, a second rounding): the GEMMs are about three times faster, and the pixels differ
  // from the W8A16 decode by the activation quantization. It needs bfloat16 activations and a backend with the int8 operations, and stays off until that
  // difference has been judged on real clips. ZETHUS_VAE_LINEAR ("w8a8" or "w8a16") decides when `block.int8_linear` is left at Auto: a diagnostic knob.
  enum class Linear : std::uint8_t { W8A16, W8A8 };
  Linear linear{Linear::W8A16};
};

struct DecodeTimings {
  double embed_ms{0.0};
  double blocks_ms{0.0};   // loading and running the blocks
  double head_ms{0.0};     // the part of the head that runs on the thread that drives the card: the stream down, the final norm, the float32 head, the tokens back
  double stitch_ms{0.0};   // the helper thread's busy time: the unpatchify, the stitching, the cross-fade and the sink (beside the blocks, not added to the wall time)
  double post_wait_ms{0.0};  // the time the driving thread waited for that helper (a full queue, the end of the clip)
  std::uint64_t passes{0};
  std::uint64_t windows{0};
  std::uint64_t sweeps{0};  // runs of the 36 blocks over a set of windows (each one reads every block's weights once)
};

class VideoVaeDecoder {
 public:
  // Opens the checkpoint's decoder: reads the edge tensors and uploads the embedder and the head. The blocks are made on the first window.
  // `file` must outlive the decoder.
  static Result<VideoVaeDecoder> create(host::Context& context, const VaeDims& dims, DType activation, const SafetensorsFile& file, DecoderOptions options = {});

  VideoVaeDecoder(VideoVaeDecoder&&) noexcept;
  VideoVaeDecoder& operator=(VideoVaeDecoder&&) noexcept;
  VideoVaeDecoder(const VideoVaeDecoder&) = delete;
  VideoVaeDecoder& operator=(const VideoVaeDecoder&) = delete;
  ~VideoVaeDecoder();

  // One window of latents, [frames][rows][cols][24] float32 as the denoiser leaves them (normalized), to its pixels: 4 frames of 16 x 16 pixels
  // per latent voxel, the tiles stitched, [4 * frames][16 * rows][16 * cols][3] float32 in the decoder's own units (the ImageNet-normalized values;
  // see to_rgb8). `cancel` is asked between the units of work and ends the decode with Errc::Cancelled.
  Result<Pixels> decode_window(std::span<const float> latents, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols,
                               const std::function<bool()>* cancel = nullptr);

  // A whole latent video, [frames][rows][cols][24]: the windows of the temporal plan, cross-faded; `sink` gets the finished frames in order. The sink is
  // called from a helper thread, one call at a time, while the next windows are on the card; every call has returned when decode() does (and no call is
  // made after it returns, an error or a cancel included). An error from the sink ends the decode with that error.
  Status decode(std::span<const float> latents, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, const TemporalAssembler::Sink& sink,
                const std::function<bool()>* cancel = nullptr, const ClipConfig& config = {});

  const DecodeTimings& timings() const noexcept;
  void reset_timings() noexcept;

  // What the decoder runs with once the options and the diagnostics in the environment (ZETHUS_VAE_LINEAR, ZETHUS_VAE_ATTENTION) have been applied and
  // the backend has been asked about the fused attention: never Auto. A tool that reports a decode reports this, not what it asked for.
  struct Effective {
    DType activation{DType::Invalid};
    DecoderOptions::Linear linear{DecoderOptions::Linear::W8A16};
    DecoderOptions::AttentionMode attention{DecoderOptions::AttentionMode::Dense};  // Dense or Flash
  };
  Effective effective() const noexcept;

 private:
  struct Impl;
  explicit VideoVaeDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// How a decoded value becomes an 8-bit one. The H3 pipeline asks for Truncate for a video (the way Zethus converts float videos: the value goes to
// float16, then (v + 1) * 127.5 is computed in float16 and cut), Round for the second phase of a tiled run (rounded to nearest, ties to even).
enum class Rounding : std::uint8_t { Round, Truncate };

// The decoder's pixel values to 8-bit RGB the way the engine's `_prepare_decoded_chunk` does it: x * std + mean per channel (the ImageNet statistics
// the encoder normalized with), clamped to [0, 1], then * 2 - 1, then the rounding above. `pixels` are interleaved RGB (a multiple of three values)
// and `out` is as long.
Status to_rgb8(std::span<const float> pixels, std::span<std::uint8_t> out, Rounding rounding);

}  // namespace zethus::h3::vae
