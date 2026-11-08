// The MiniMax H3 video VAE's ENCODE of one picture on the core: the twin of the decoder (h3_video_vae_decoder.hpp), for the first and last pictures of a clip.
// The engine does it in the worker (models/minimax_h3/video_vae.py `encode_condition` for a single frame: `_encode_clip`, which tiles the picture, runs the
// causal 3D encoder and the 1 x 1 x 1 `quant_conv` over each tile and blends the tiles in latent space, then draws the posterior sample under a fixed
// generator and normalizes it with the checkpoint's latent statistics). This is that, on the plugin ABI, so that a picture's latent needs no Python process.
//
// A picture is one frame, and for one frame the encoder is a 2D network. Every 3x3x3 convolution of the encoder is causal in time with two zero frames before
// the first (`temporal_padding = 2`), so a single frame meets only the LAST of a convolution's three temporal taps; the strided ones (the downsamples, whose
// temporal stride is 2 at two levels) leave one frame of three; the 1x1x1 convolutions have one tap. The weights are therefore read as [out, 3, 3, in] (the
// third tap of the file's [out, in, 3, 3, 3]), and the whole encode is 2D convolutions over [rows][cols][channels] cells.
//
// What it is made of, in the engine's own order:
//   conv_in (3 -> 128), then six levels of two residual blocks (128, 256, 256, 512, 512, 1024 channels), each block
//     norm1 -> SiLU -> conv1 -> norm2 -> SiLU -> conv2, plus the block's input (through a 1x1 convolution when the channel count changes),
//   a strided 3x3 downsample after each of the first four levels (the picture's height and width halve: 16 times in all), norm_out -> SiLU -> conv_out
//   (1024 -> 48) and `quant_conv` (48 -> 48): the "moments", the mean (the first 24 channels) and the log-variance (the last 24) of each cell.
// Every norm is a GroupNorm of 32 groups with eps 1e-6 over the cell grid of one frame; every 3x3 convolution takes its input reflect-padded by one cell
// (the engine pads after the norm and the SiLU), and the downsample takes a pad of one on the bottom and the right only, also reflecting.
//
// The device runs the convolutions, the SiLU, the residual sums and the GroupNorm statistics (a grouped convolution whose kernel covers the grid, as the
// latent upscaler does it); the reflect padding is host code between them (the plugin ABI has no reflecting pad): each padded input comes down to the host
// and goes up again, about 0.6 GB of PCIe traffic (both ways) per 256 x 256 tile. The run is float32 throughout (the engine's worker runs the same network in
// float16 on the card, so its latents and these differ by float16's rounding).
//
// The picture is encoded in tiles of 256 x 256 pixels that overlap by at least 64 (h3_video_vae_plan.hpp: split_tiles), each tile's moments are cut and
// cross-faded with its neighbours' in latent space exactly as the engine's `_stitch_tiles` does, and the sample is drawn with the engine's own generator
// (h3_torch_rng.hpp), so the result is the engine's latent up to the arithmetic of a float32 convolution against a float16 one.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3::vae {

// The moments' channels: a mean and a log-variance for each of the latent's 24.
inline constexpr std::uint32_t kMomentChannels = 2 * kLatentChannels;

// A grid of cells with `channels` values each, [rows][cols][channels] float32: the pixels of a picture (3 channels), the moments of a tile or a picture (48),
// the latent of a picture (24).
struct Cells {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::uint32_t channels{0};
  std::vector<float> data;
  std::size_t index(std::uint32_t r, std::uint32_t c) const noexcept { return (static_cast<std::size_t>(r) * cols + c) * channels; }
};

struct EncodeTimings {
  double weights_ms{0.0};  // reading the checkpoint's encoder and putting it on the device (create)
  double tiles_ms{0.0};    // the tiles' encodes (device work, the padding round trips and the norms' statistics)
  double stitch_ms{0.0};   // cutting and blending the tiles' moments
  std::uint64_t tiles{0};
};

class VideoVaeEncoder {
 public:
  // Reads the checkpoint's encoder (`encoder.*`, `quant_conv.*`) and puts it on the device in float32 (about 250 MB). `file` need not outlive the encoder:
  // every weight is read at create. `cancel` is asked between the convolutions that are read.
  static Result<VideoVaeEncoder> create(host::Context& context, const SafetensorsFile& file, const std::function<bool()>* cancel = nullptr);

  VideoVaeEncoder(VideoVaeEncoder&&) noexcept;
  VideoVaeEncoder& operator=(VideoVaeEncoder&&) noexcept;
  VideoVaeEncoder(const VideoVaeEncoder&) = delete;
  VideoVaeEncoder& operator=(const VideoVaeEncoder&) = delete;
  ~VideoVaeEncoder();

  // One tile: `pixels` is [height][width][3] float32 in the encoder's own units (the ImageNet-normalized values the engine's `_pixels` makes of a picture in
  // [-1, 1]), height and width each a multiple of 16 and at least 32 (a reflect pad of one needs two cells at the last level). The moments of its
  // [height / 16][width / 16] cells. `cancel` is asked between layers and ends the encode with Errc::Cancelled.
  Result<Cells> encode_tile(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel = nullptr);

  // A whole picture, [height][width][3] float32 (the same units), height and width multiples of 16: tiled by `split_tiles(length, tile, min_overlap)` on
  // each axis, every tile through encode_tile, the moments blended in latent space (stitch_latent_tiles). The moments of the picture's
  // [height / 16][width / 16] cells.
  Result<Cells> encode_picture(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel = nullptr,
                               std::uint32_t tile = kTileEdge, std::uint32_t min_overlap = kTileMinOverlap);

  const EncodeTimings& timings() const noexcept;
  void reset_timings() noexcept;

 private:
  struct Impl;
  explicit VideoVaeEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The engine's `_stitch_tiles` over latent tiles: `tiles` is row-major, rows x cols of them, all with the same channels; `row_overlaps` has rows - 1 entries
// and `col_overlaps` cols - 1, in cells (the pixel overlaps `split_tiles` gives, divided by 16). Each tile is cross-faded with the previous tile of its
// column (rows) and then of its row (columns) over the overlap (weight i / n for the new tile, 1 - i / n for the old, i the position in the n cells), the
// neighbours being the tiles as they came, not as they were blended; then the cells a later tile covers are cut off the tile's bottom and right, and the
// rest is laid down side by side. Every overlap must be at least 1.
Result<Cells> stitch_latent_tiles(std::span<const Cells> tiles, std::uint32_t rows, std::uint32_t cols, std::span<const std::uint32_t> row_overlaps,
                                  std::span<const std::uint32_t> col_overlaps);

// A picture as the worker hands it to the encoder, from 8-bit RGB (`rgb` is [height][width][3] bytes, rows top to bottom, what an image library gives): the engine's
// `_image_tensor` makes v / 127.5 - 1 of each value, and the encoder's `_pixels` makes ((that + 1) / 2 - mean) / std with the ImageNet mean and std per channel,
// all in float32 here (the worker rounds to its model type before the normalization). The resize and the crop to the job's size are image work and stay with the
// caller (the engine's `image.resize((width, height))`).
Result<std::vector<float>> encoder_pixels_from_rgb8(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width);

// The checkpoint's per-channel statistics of the 24 latent channels (its `latents_mean` and `latents_std` tensors).
struct LatentStats {
  std::vector<float> mean;
  std::vector<float> std;
};
Result<LatentStats> read_latent_stats(const SafetensorsFile& file);

// The engine's `encode_condition` tail over a picture's moments ([rows][cols][48]): split into mean and log-variance, std = exp(0.5 * clamp(logvar, -30, 20)),
// the sample mean + std * noise where the noise is `torch.randn((1, 24, 1, rows, cols), generator=Generator().manual_seed(seed), dtype=float32)` (the draw is
// laid out [channel][row][col], as torch's tensor is), rounded to float16 and back, then (sample - latents_mean) / latents_std. The latent of the picture,
// [rows][cols][24], as the denoiser's clean tokens hold it. `seed` is 42 for the engine.
Result<Cells> posterior_latents(const Cells& moments, const LatentStats& stats, std::uint64_t seed = 42);

}  // namespace zethus::h3::vae
