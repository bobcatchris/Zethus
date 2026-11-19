// The LTX 2.5 video VAE decoder: what the engine runs between the sampler's video latent and the pixels (video_vae/video_vae.py
// VideoDecoder, with sampling.py, resnet.py, convolution.py, ops.py, normalization.py; the checkpoint's own config says which variant).
// The decoder of the 22B model is a non-causal 3D convolutional network without timestep conditioning or noise injection:
//
//   x = latent * std-of-means + mean-of-means                 per channel (the latent is stored normalised)
//   x = conv_in(x)                                            128 -> 1024 channels, 3x3x3 convolution with a bias
//   nine up blocks, in the order they run:
//     res_x(2) at 1024 channels, then an upsample 1024 -> 4096 -> 512 (pixel shuffle (2, 2, 2), first frame dropped),
//     res_x(2) at 512, an upsample 512 -> 4096 -> 512 (shuffle (2, 2, 2), first frame dropped), res_x(4) at 512,
//     an upsample 512 -> 512 -> 256 (shuffle (2, 1, 1), first frame dropped), res_x(6) at 256,
//     an upsample 256 -> 512 -> 128 (shuffle (1, 2, 2)), res_x(4) at 128
//   x = silu(pixel_norm(x));  x = conv_out(x)                 128 -> 48 channels
//   x = unpatchify(x)                                         48 = 3 x 4 x 4 channels back into a 4 x 4 pixel patch
//
// a res_x block is n residual blocks, each  x + conv2(silu(pixel_norm(conv1(silu(pixel_norm(x))))))  with 3x3x3 convolutions.
// PixelNorm is x / sqrt(mean over the channels of x^2 + 1e-8). Every convolution pads the temporal axis by repeating the first and the
// last frame (the decoder is not causal) and the two spatial axes with zeros. A latent of F' x H' x W' decodes to
// (8 (F' - 1) + 1) x 32 H' x 32 W' pixels of three channels.
//
// The graph is made of four ABI 1.2 operations (CONV, ROW_NORM with the SILU flag, ADD, DEPTH_TO_SPACE), so it runs on the host
// reference backend and on a device alike. Tensors are channels last, one sample: [frames, height, width, channels], row-major, which
// is also the layout of the sampler's latent ([tokens, 128] with the tokens in (frame, row, column) order). Convolution weights are
// uploaded as [out, k0, k1, k2, in] (the checkpoint stores [out, in, k0, k1, k2]; the checkpoint source permutes).
//
// The plan (VideoDecoderPlan) is data: a list of steps with the channel counts and the layers each needs, so the same class runs a
// smaller decoder in a test and checks every weight's shape against what the plan needs; a checkpoint whose layers differ is refused
// by name. Weights are uploaded once by create() (about 0.8 GB in bfloat16 for the 22B decoder) and stay on the device, so decode()
// can be called for every tile or clip. Not thread safe. The context and the weight source must outlive what is made from them.
//
// A latent too large for one decode (a step's tensor would pass the operations' element index) is decoded by decode_tiled(), which
// cuts the latent into overlapping tiles, decodes each on its own and blends the pixels with the engine's trapezoidal masks
// (video_vae/tiling.py: the same split of each axis, the same output slices, the same ramps, in latent units here). decode() itself
// never tiles silently; it refuses and says so.
//
// Z-319: every tile is fed with a halo. The convolutions of the decoder reach sixteen latent rows or columns and fourteen latent frames on each
// side of a position at the 22B model's depth (VideoDecoderPlan::halo says exactly how many, from the plan's own layers), so a tile cut from the latent with nothing
// around it pads its own edges with zeros where the whole decode has neighbours, and the error runs inward through every layer, farther
// than a narrow tile is wide. decode_tiled() therefore feeds each tile its own slice of the latent plus the halo on every side that has a
// neighbour, decodes that, and keeps only the tile's own region of the pixels (the engine's slice and ramp, as before); inside that region the
// pixels are the whole decode's. What the halo costs is the peak: the largest tensor is the fed tile's, which plan_tiled_decode admits, so a
// latent whose axis is shorter than twice the halo gains nothing from being cut along it.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_vae_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The extents of a tensor along the three axes of the operations: frames (axis 0), rows (axis 1), columns (axis 2).
struct VideoExtent {
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};

  std::uint64_t positions() const noexcept {
    return std::uint64_t{frames} * std::uint64_t{height} * std::uint64_t{width};
  }
  friend bool operator==(const VideoExtent&, const VideoExtent&) = default;
};

// ------------------------------------------------------------------------------------------------------------------------- plan

enum class VaeStepKind : std::uint8_t {
  ConvIn,      // the first convolution, on the un-normalised latent
  ResBlocks,   // `layers` residual blocks at one channel count
  Upsample,    // a convolution followed by the pixel shuffle
  NormAct,     // PixelNorm followed by SiLU
  ConvOut,     // the last convolution
  Unpatchify,  // the final pixel shuffle, channels into a pixel patch
};

// "conv_in", "res_blocks", ... for messages.
const char* vae_step_kind_name(VaeStepKind kind) noexcept;

// A VaeConvSpec of this decoder has the key stem inside the file without the decoder prefix and the trailing ".conv" ("conv_in",
// "up_blocks.0.res_blocks.1.conv2", "up_blocks.1.conv", "conv_out"), and every convolution is 3x3x3.

struct VaeStep {
  VaeStepKind kind{VaeStepKind::ConvIn};
  std::string name;                       // what a capture calls the step's output: "conv_in", "u0", ..., "act", "conv_out", "final"
  std::uint32_t in_channels{0};           // channels of the step's input tensor
  std::uint32_t out_channels{0};          // channels of the step's output tensor
  std::uint32_t first_conv{0};            // index into VideoDecoderPlan::convs of the step's first convolution
  std::uint32_t layers{0};                // ResBlocks: residual blocks (two convolutions each, conv1 then conv2)
  std::uint32_t conv_out_channels{0};     // Upsample: the convolution's output channels, before the shuffle
  std::array<std::uint32_t, 3> block{1, 1, 1};  // Upsample, Unpatchify: the pixel shuffle's block along frames, rows, columns
  bool drop_first{false};                 // Upsample: the first frame of the shuffled result is dropped
  bool width_first{false};                // Unpatchify: the channel order puts the width offset before the height offset
};

// How many latent units beyond a tile its decode must be fed, on each side, for the tile's own region of the pixels to be what the whole decode makes there
// (VideoDecoderPlan::halo), the same on both sides of an axis.
struct VideoHalo {
  std::uint32_t frames{0};          // latent frames before the tile's first and after its last
  std::uint32_t rows{0};            // latent rows above and below
  std::uint32_t cols{0};            // latent columns left and right
  friend bool operator==(const VideoHalo&, const VideoHalo&) = default;
};

struct VideoDecoderPlan {
  std::uint32_t latent_channels{128};
  std::uint32_t pixel_channels{3};
  std::uint32_t patch{4};   // the final unpatchify: patch x patch pixels per output position
  float norm_eps{1e-8F};    // PixelNorm
  std::vector<VaeConvSpec> convs;
  std::vector<VaeStep> steps;

  // Extent of the tensor a step produces from one of extent `in`.
  VideoExtent step_output_extent(std::size_t step, VideoExtent in) const noexcept;
  // Extent of the decoded video for a latent of extent `latent`.
  VideoExtent output_extent(VideoExtent latent) const noexcept;
  // The largest tensor, in elements, any step (the convolutions' outputs included) holds for a latent of extent `latent`.
  std::uint64_t peak_elements(VideoExtent latent) const noexcept;
  // The halo a tile needs (Z-319), from the plan's own layers and nothing else. Walked from the latent to the pixels, `edge` is how many output positions at the edge of a
  // tile may differ from the whole decode's because a convolution read past the tile: every convolution reads one position either side of the one it computes (3 wide) at
  // the resolution it runs at, so each one adds 1 to `edge`; a pixel shuffle of block b turns every position into b, so it multiplies `edge` by b (the dropped first frame
  // is not subtracted: a bound, not a fit); the norms and the activation read one position only. The halo is `edge` over the output positions one latent unit makes,
  // rounded up. A tile fed that many latent units beyond itself decodes, in its own region, what the whole decode does there; fed fewer, it does not (a test measures
  // both, by moving one latent value and watching where the pixels change).
  VideoHalo halo() const noexcept;
};

// One block of a decoder, in the order it runs.
struct VaeBlockSpec {
  enum class Kind : std::uint8_t { Res, Upsample };
  Kind kind{Kind::Res};
  std::uint32_t layers{1};                  // Res: residual blocks
  std::array<std::uint32_t, 3> stride{1, 1, 1};  // Upsample: the pixel shuffle's block
  std::uint32_t multiplier{1};              // Upsample: the channel count is divided by this on top of the shuffle (the engine's
                                            // out_channels_reduction_factor); the convolution has prod(stride) * channels / multiplier outputs
};

// A decoder from its blocks, as the engine builds one from the checkpoint's `decoder_blocks`: conv_in to `feature_channels`, the blocks
// (the channel count changes at every upsample; an upsample whose first stride is 2 drops the first frame of its result, as the
// engine's does), PixelNorm + SiLU, conv_out to pixel_channels * patch^2 channels, unpatchify. The refusals are the shapes that cannot
// be built (a channel count that does not divide, a zero extent).
Result<VideoDecoderPlan> make_video_decoder_plan(std::uint32_t latent_channels, std::uint32_t feature_channels,
                                                 std::span<const VaeBlockSpec> blocks, std::uint32_t pixel_channels, std::uint32_t patch,
                                                 float norm_eps = 1e-8F);

// The 22B model's decoder (see the top of this file): feature channels 1024, patch 4, three pixel channels.
VideoDecoderPlan ltx25_video_decoder_plan();

// The check a decode makes of a latent's extent before it looks at the latent's data: no axis above the decoder's limit, and no tensor of
// the plan (peak_elements) beyond the element count the operations index. LimitExceeded names the extent, the tensor and the limit. It needs
// no weights and no device, so a request can be judged by the very rule its decode will apply (ltx25_pipeline.hpp: check_decode_fits).
Status check_decode_geometry(const VideoDecoderPlan& plan, VideoExtent latent);


// --------------------------------------------------------------------------------------------------------------------- weights

// The weight source of the decoder: a VaeWeightSource (ltx25_vae_weights.hpp) whose conv() answers the plan's stems and whose statistics
// are [latent_channels] each.
using VideoVaeWeightSource = VaeWeightSource;

// Reads the decoder from its checkpoint file: "<decoder_prefix><stem>.conv.weight" ([out, in, k0, k1, k2], permuted to the native layout
// here) and "<decoder_prefix><stem>.conv.bias", "<statistics_prefix>std-of-means" and "<statistics_prefix>mean-of-means". Float
// tensors of any float type are read as they are; anything else is refused by name. `file` must outlive the source.
class CheckpointVideoVaeSource final : public VideoVaeWeightSource {
 public:
  explicit CheckpointVideoVaeSource(const SafetensorsFile& file, std::string decoder_prefix = "decoder.",
                                    std::string statistics_prefix = "per_channel_statistics.");

  Result<ConvWeights> conv(const std::string& stem) override;
  // The same read, in blocks of output channels with an ask of `cancel` between them (a convolution of the 22B decoder is up to 113 million weights).
  Result<ConvWeights> conv_polled(const std::string& stem, const std::function<bool()>* cancel, const char* site) override;
  // The convolution as the file stores it (the mapping's bytes): a decoder made from this source uploads from them, block by block.
  Result<std::optional<StoredConv>> stored_conv(const std::string& stem) override;
  Result<std::vector<float>> statistic(VaeStatistic which) override;

 private:
  const SafetensorsFile& file_;
  std::string decoder_prefix_;
  std::string statistics_prefix_;
};

// ------------------------------------------------------------------------------------------------------------------------ decoder

struct VideoDecodeOptions {
  bool capture_stages{false};  // return every step's output (the un-normalised latent first) in VideoDecodeResult::stages
  bool time_steps{false};      // synchronise after every step and report its wall time (a profile, at some cost)
  bool export_u8{false};       // Z-820 O5: fused GPU float/bf16 -> uint8 RGB conversion + atomic non-finite check
  // The job's cancel predicate (null: nothing to ask), asked before every operation of the decode (host::PacedOps, paced_ops.hpp). A yes ends the decode
  // with Errc::Cancelled, nothing queued after it, and the decoder stays usable. Long convolutions are cut into pieces along their frames (bit for bit the
  // same result) so that none of them holds a cancel up; the device is held to about run_ahead_ms of queued work, so the one that is queued is short.
  const std::function<bool()>* cancel{nullptr};
  // Milliseconds of the device's work the decode may queue ahead of the host, as BlockOptions::run_ahead_ms: negative reads ZETHUS_LTX_RUN_AHEAD_MS and
  // else 30, 0 turns the bound off, and a decode with no cancel to ask is not paced (nothing is read, so nothing is bounded).
  double run_ahead_ms{-1.0};
};

// A tiling of a decode, in latent units: the size of one tile and the overlap with the next along each axis. A zero tile size
// leaves that axis whole (its overlap must then be zero). The engine's default (512-pixel tiles with 64 of overlap, 64-frame
// chunks with 24) is 16 x 2 latent units spatially and, at eight frames per latent frame, 8 x 3 in time; what fits is a memory
// question, so the sizes are the caller's.
struct VideoTiling {
  std::uint32_t tile_frames{0};
  std::uint32_t overlap_frames{0};
  std::uint32_t tile_rows{0};
  std::uint32_t overlap_rows{0};
  std::uint32_t tile_cols{0};
  std::uint32_t overlap_cols{0};
  // The halo each tile is fed (Z-319). Unset, which is what every caller in the product leaves it and what plan_tiled_decode returns: the plan's own
  // (VideoDecoderPlan::halo). A probe sets another to measure what a missing halo costs (the wide fixture's control arm) or what a smaller one buys; the
  // gateway never does, and a tiling that sets less than the plan's halo decodes tile regions that differ from the whole decode's at their edges.
  std::optional<VideoHalo> halo{};
};

// ---------------------------------------------------------------------------------------------------------------- the tiling choice (Z-319)

// What a latent of this extent needs: one decode (it fits), a tiled one (`tiling` engaged), or nothing (no tiling brings every tile's
// plan under the limit). `whole_peak` is the whole decode's largest tensor; `tile_peak` the largest tile's, as it is fed (its halo
// included), when a tiling is engaged.
// Pure arithmetic on the plan: no weights, no device, so submit-time admission and the decode call read the same answer.
struct DecodeChoice {
  bool fits{true};                     // false: not even a tiling passes, and the refusal stands
  std::optional<VideoTiling> tiling;   // engaged: decode in tiles with this
  std::uint64_t whole_peak{0};         // VideoDecoderPlan::peak_elements of the whole extent
  std::uint64_t tile_peak{0};          // the largest tile's peak_elements, 0 when the whole decode is used
  std::uint32_t tiles{0};              // how many tiles the tiling makes (0 when the whole decode is used)
};

// The smallest tiling whose every tile, as it is fed (its slice plus the plan's halo on every side that has a neighbour), passes
// `check_decode_geometry`, found by halving one axis at a time - the columns first, then the rows, then the frames - and `overlap` latent
// units at each seam. An axis shorter than twice the halo is not helped by a cut (a tile's fed slice is the whole axis, and fails alike), so
// at the sizes the chooser is asked about the frames, the long axis, are what it ends up cutting. The bytes a tile's peak costs are judged
// against `peak_limit_bytes` as well (0: no bound), 4 bytes to an element as the decoder's activations are f32. `halo` is for a probe that asks what
// the chooser said before the halo existed (VideoHalo{} feeds nothing beyond a tile): unset, the plan's own halo is used and the tiling returned
// leaves VideoTiling::halo unset; given, the search and the tiling it returns both use it.
//
// `best_effort` (M1-044): when nothing passes the bound (the card has less room than even the finest tiling is judged to need), the choice still names the tiling with
// the smallest worst tile (`tiling` engaged, `fits` false) instead of none, for the caller that would rather try the finest cut than the whole decode, which
// cannot do better. The whole decode that fits, and every tiling that passes, are chosen exactly as without it.
DecodeChoice plan_tiled_decode(const VideoDecoderPlan& plan, VideoExtent latent, std::uint32_t overlap = 2,
                               std::uint64_t peak_limit_bytes = 0, std::optional<VideoHalo> halo = std::nullopt, bool best_effort = false);

struct VideoDecodeResult {
  VideoExtent extent;                // the video: frames, height, width
  std::vector<float> pixels;         // [frames, height, width, pixel_channels], float32
  std::vector<std::uint8_t> pixels_u8;  // Z-820 O5: GPU fused clamp + u8 RGB (4x smaller PCIe transfer)
  std::size_t non_finite_pixels{0};     // Z-820 O5: atomic non-finite count reduced on GPU
  // With capture: "unnorm", then every step's name in the plan ("conv_in", "u0", ..., "act", "conv_out", "final"), each [frames, height,
  // width, channels] of that step, float32.
  std::vector<BlockStage> stages;
  std::vector<double> step_seconds;  // with time_steps: the wall time of each step of the plan
  double seconds{0.0};               // wall time of the decode: the statistics, the upload, every step and the download
  // What the run-ahead bound did (VideoDecodeOptions::run_ahead_ms): the times the device was drained, the host's time inside those drains, and the longest
  // stretch the device was left to run between two instants the host knew it idle (which is the longest a cancel could have waited for the device).
  // All 0 for a decode that was not paced; a tiled decode adds its tiles'.
  std::uint32_t run_ahead_drains{0};
  double run_ahead_wait_seconds{0.0};
  double run_ahead_longest_window_ms{0.0};
};

struct VideoStepResult {
  VideoExtent extent;           // of the step's output
  std::vector<float> values;    // [frames, height, width, channels]
  double seconds{0.0};
};

class VideoDecoder {
 public:
  // Checks the plan, reads every convolution from `weights` (each checked against the plan's channel counts), uploads them in the
  // activation type (F32 or BF16) and reads the statistics. Returns an error naming the layer when one does not fit.
  //
  // `cancel` (null: nothing to ask) is asked before every convolution and between the blocks of a big one's read and copy to the device (ltx25_weight_load.hpp:
  // blocks of a few million weights, so a few milliseconds of host work between two asks): a yes ends the create with Errc::Cancelled and nothing is kept.
  static Result<VideoDecoder> create(host::Context& context, const VideoDecoderPlan& plan, DType activation, VideoVaeWeightSource& weights,
                                     const std::function<bool()>* cancel = nullptr);

  VideoDecoder(VideoDecoder&&) noexcept;
  VideoDecoder& operator=(VideoDecoder&&) noexcept;
  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;
  ~VideoDecoder();

  const VideoDecoderPlan& plan() const noexcept;
  DType activation() const noexcept;
  // Bytes of weights on the device.
  std::uint64_t weight_bytes() const noexcept;

  // The first step's input from a latent [frames, height, width, latent_channels]: x * std + mean per channel, each operation rounded
  // in the activation type (bfloat16 rounds the input, the product and the sum, as the engine's tensors do).
  Result<std::vector<float>> un_normalise(std::span<const float> latent, VideoExtent extent) const;

  // The whole decode: un_normalise, every step, download. `latent` is [frames, height, width, latent_channels] float32.
  Result<VideoDecodeResult> decode(std::span<const float> latent, VideoExtent latent_extent, const VideoDecodeOptions& options = {});

  // The decode in overlapping tiles, blended with trapezoidal masks (see the top of this file): the only way to decode a latent
  // whose largest tensor passes the operations' element index, and the way a long or large clip keeps its working set at one
  // tile's. Each tile is a plain decode() of its slice of the latent plus its halo (VideoDecoderPlan::halo, on every side that has
  // a neighbour), of which only the tile's own region is kept. A tile that still does not fit, as it is fed, is refused before anything
  // runs. Stage captures and step timings are refused here (they are per tile, not per decode); the result's seconds covers all
  // of it. A tiling that cuts nothing gives decode()'s result bit for bit.
  Result<VideoDecodeResult> decode_tiled(std::span<const float> latent, VideoExtent latent_extent, const VideoTiling& tiling,
                                         const VideoDecodeOptions& options = {});

  // One step of the plan on its own, from a given input ([frames, height, width, in_channels] float32): a test judges every step
  // from the engine's own input this way. Step 0 takes the un-normalised latent.
  Result<VideoStepResult> run_step(std::size_t step, VideoExtent input_extent, std::span<const float> input);

 private:
  struct Impl;
  explicit VideoDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
