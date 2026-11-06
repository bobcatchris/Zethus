// The LTX 2.5 video VAE encoder: what the engine runs between a picture (or a clip) and the latent the sampler is conditioned with (video_vae/video_vae.py
// VideoEncoder, with sampling.py SpaceToDepthDownsample, resnet.py, convolution.py CausalConv3d, ops.py patchify and PerChannelStatistics; the checkpoint's own
// config says which variant). The encoder of the 22B model is a causal 3D convolutional network without timestep conditioning or noise injection:
//
//   x = patchify(pixels)                                     3 -> 48 channels: every 4 x 4 patch of pixels becomes one position, channel (c, width offset, height offset)
//   x = conv_in(x)                                           48 -> 128 channels, 3x3x3 convolution with a bias
//   nine down blocks, in the order they run:
//     res_x(4) at 128 channels, then a downsample 128 -> 256 (shuffle (1, 2, 2)),
//     res_x(6) at 256, a downsample 256 -> 512 (shuffle (2, 1, 1)), res_x(4) at 512,
//     a downsample 512 -> 1024 (shuffle (2, 2, 2)), res_x(2) at 1024, a downsample 1024 -> 1024 (shuffle (2, 2, 2)), res_x(2) at 1024
//   x = silu(pixel_norm(x));  x = conv_out(x)                1024 -> 129 channels: the 128 means of the latent and one log-variance (uniform), which is dropped
//   latent = (means - mean-of-means) / std-of-means          per channel (the statistics are the checkpoint's)
//
// a res_x block is n residual blocks, each  x + conv2(silu(pixel_norm(conv1(silu(pixel_norm(x))))))  with 3x3x3 convolutions.
// PixelNorm is x / sqrt(mean over the channels of x^2 + 1e-8).
// a downsample block (SpaceToDepthDownsample, with stride S and P = S0 S1 S2) is
//     x' = x with its first frame repeated once, when S0 is 2                           (the engine's "duplicate first frames for padding")
//     skip = mean over groups of G consecutive channels of space_to_depth(x')            channel (c, a, b, g) of the shuffle is c * P + (a * S1 + b) * S2 + g
//     main = space_to_depth(conv(x'))                                                    the convolution has out / P channels and runs at the input's resolution
//     out  = main + skip                                                                 out = in * multiplier channels, G = P / multiplier
// Every convolution is causal along the frames (the first frame is repeated twice before the first one: a clip of F frames takes F frames out of a
// 3-tap convolution) and pads the two spatial axes with zeros: the checkpoint's own config says `spatial_padding_mode: zeros`. (The engine's worker route forces
// `reflect` on its encoder and on its decoder, and the picture path this encoder replaces encoded with reflect, in a torch child, and decoded with this core's
// zeros. On the two test pictures the round trip through the picture's own latent is 37.6 and 37.2 dB with zeros both ways, 35.9 and 35.2 dB with reflect both
// ways and 34.1 and 33.7 dB with reflect then zeros; docs/AMD_LINUX_CELL.md has the measurement. The encoder here follows the checkpoint.)
// A clip of F x H x W pixels (F = 1 + 8k, H and W multiples of 32) gives a latent of (1 + (F - 1) / 8) x H / 32 x W / 32 positions of 128 channels; a single
// picture is F = 1 and gives one latent frame.
//
// The graph is made of the operations the decoder uses (CONV, ROW_NORM with the SILU flag, ADD), so it runs on the host reference backend and on a device
// alike; the pixel unshuffle and the skip connection are depthwise strided convolutions (CONV with `groups` and `stride`) whose weights are one-hot or 1 / G,
// exact in the activation type, so no operation had to be added to the ABI. Tensors are channels last, one sample: [frames, height, width, channels],
// row-major, which is also the layout of the latent the sampler takes ([tokens, 128] with the tokens in (frame, row, column) order). Convolution weights
// are uploaded as [out, k0, k1, k2, in] (the checkpoint stores [out, in, k0, k1, k2]; the checkpoint source permutes).
//
// The plan (VideoEncoderPlan) is data, as the decoder's is: a list of steps with the channel counts and the layers each needs, so the same class runs a smaller
// encoder in a test and checks every weight's shape against what the plan needs; a checkpoint whose layers differ is refused by name. Weights are uploaded once
// by create() (about 0.64 GB, 608 MiB, in bfloat16 for the 22B encoder) and stay on the device, so encode() can be called for every picture. Not thread safe. The
// context and the weight source must outlive what is made from them.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_video_vae.hpp"
#include "zethus/core/ltx25_vae_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// ------------------------------------------------------------------------------------------------------------------------- plan

enum class EncoderStepKind : std::uint8_t {
  Patchify,    // host: the pixels' 4 x 4 patches into channels (the first step's input is the patched pixels)
  ConvIn,      // the first convolution
  ResBlocks,   // `layers` residual blocks at one channel count
  Downsample,  // a convolution, the pixel unshuffle of its result and the skip connection
  NormAct,     // PixelNorm followed by SiLU
  ConvOut,     // the last convolution: the latent's means and the log-variance
  Normalise,   // host: the first latent_channels of conv_out, per-channel statistics applied
};

// "conv_in", "res_blocks", ... for messages.
const char* encoder_step_kind_name(EncoderStepKind kind) noexcept;

// A VaeConvSpec of this encoder has the key stem inside the file without the encoder prefix and the trailing ".conv" ("conv_in",
// "down_blocks.0.res_blocks.1.conv2", "down_blocks.1.conv", "conv_out"), and every convolution is 3x3x3.

struct EncoderStep {
  EncoderStepKind kind{EncoderStepKind::ConvIn};
  std::string name;                       // what a capture calls the step's output: "patchify", "conv_in", "d0", ..., "act", "conv_out", "latent"
  std::uint32_t in_channels{0};           // channels of the step's input tensor
  std::uint32_t out_channels{0};          // channels of the step's output tensor
  std::uint32_t first_conv{0};            // index into VideoEncoderPlan::convs of the step's first convolution
  std::uint32_t layers{0};                // ResBlocks: residual blocks (two convolutions each, conv1 then conv2)
  std::uint32_t conv_out_channels{0};     // Downsample: the convolution's output channels, before the unshuffle (out_channels / prod(stride))
  std::array<std::uint32_t, 3> stride{1, 1, 1};  // Downsample: the unshuffle's block along frames, rows, columns; Patchify: {1, patch, patch}
  std::uint32_t group_size{1};            // Downsample: consecutive channels of the unshuffled input the skip connection averages into one (prod(stride) / multiplier)
};

struct VideoEncoderPlan {
  std::uint32_t pixel_channels{3};
  std::uint32_t patch{4};          // the first step's patch: patch x patch pixels per position
  std::uint32_t latent_channels{128};
  std::uint32_t extra_channels{1};  // conv_out's channels beyond the latent's: the log-variance, dropped
  float norm_eps{1e-8F};            // PixelNorm
  std::vector<VaeConvSpec> convs;
  std::vector<EncoderStep> steps;

  // Extent of the tensor a step produces from one of extent `in`. A Downsample whose first stride is 2 repeats the first frame, so F frames give (F - 1) / 2 + 1
  // (F odd; the geometry check refuses the rest).
  VideoExtent step_output_extent(std::size_t step, VideoExtent in) const noexcept;
  // Extent of the latent for pixels of extent `pixels`.
  VideoExtent output_extent(VideoExtent pixels) const noexcept;
  // The largest tensor, in elements, any step (the convolutions' outputs included) holds for pixels of extent `pixels`.
  std::uint64_t peak_elements(VideoExtent pixels) const noexcept;
  // How many frames of pixels one latent frame beyond the first takes (the product of the Downsample blocks' first strides): 8 for the 22B model.
  std::uint32_t temporal_scale() const noexcept;
  // The pixels per latent position along rows and columns (patch times the product of the Downsample blocks' strides): 32 for the 22B model.
  std::array<std::uint32_t, 2> spatial_scale() const noexcept;
};

// One block of an encoder, in the order it runs.
struct EncoderBlockSpec {
  enum class Kind : std::uint8_t { Res, Downsample };
  Kind kind{Kind::Res};
  std::uint32_t layers{1};                       // Res: residual blocks
  std::array<std::uint32_t, 3> stride{1, 1, 1};  // Downsample: the unshuffle's block
  std::uint32_t multiplier{1};                   // Downsample: out = in * multiplier channels; the convolution has in * multiplier / prod(stride) outputs
};

// An encoder from its blocks, as the engine builds one from the checkpoint's `encoder_blocks`: patchify, conv_in to `feature_channels`, the blocks (the channel
// count changes at every downsample), PixelNorm + SiLU, conv_out to latent_channels + 1, the statistics. The refusals are the shapes that cannot be built (a channel
// count that does not divide into the unshuffle's block, a multiplier that does not divide the block, a zero extent).
Result<VideoEncoderPlan> make_video_encoder_plan(std::uint32_t latent_channels, std::uint32_t feature_channels, std::span<const EncoderBlockSpec> blocks,
                                                 std::uint32_t pixel_channels, std::uint32_t patch, float norm_eps = 1e-8F);

// The 22B model's encoder (see the top of this file): feature channels 128, patch 4, three pixel channels.
VideoEncoderPlan ltx25_video_encoder_plan();

// The check an encode makes of its pixels' extent before it looks at the data: every axis a multiple of what the plan reduces it by (rows and columns by the
// spatial scale, the frames of a plan with a temporal reduction 1 + k * scale), no axis above the encoder's limit, and no tensor of the plan (peak_elements)
// beyond the element count the operations index. InvalidArgument or LimitExceeded names the extent and the rule.
Status check_encode_geometry(const VideoEncoderPlan& plan, VideoExtent pixels);

// --------------------------------------------------------------------------------------------------------------------- weights

// The encoder's weights come from the same checkpoint as the decoder's: CheckpointVideoVaeSource(file, "encoder.") reads "<encoder.><stem>.conv.weight",
// "<encoder.><stem>.conv.bias", "per_channel_statistics.std-of-means" and "per_channel_statistics.mean-of-means".

// ------------------------------------------------------------------------------------------------------------------------ encoder

struct VideoEncodeOptions {
  bool capture_stages{false};  // return every step's output (the patched pixels first) in VideoEncodeResult::stages
  bool time_steps{false};      // synchronise after every step and report its wall time (a profile, at some cost)
  // The job's cancel predicate (null: nothing to ask), asked before every operation of the encode (host::PacedOps, paced_ops.hpp). A yes ends the encode with
  // Errc::Cancelled and the encoder stays usable. Long convolutions are cut into pieces along their frames (bit for bit the same result) so that none of them
  // holds a cancel up; the device is held to about run_ahead_ms of queued work.
  const std::function<bool()>* cancel{nullptr};
  // Milliseconds of the device's work the encode may queue ahead of the host, as VideoDecodeOptions::run_ahead_ms.
  double run_ahead_ms{-1.0};
};

struct VideoEncodeResult {
  VideoExtent extent;              // the latent: frames, height, width
  std::vector<float> latent;       // [frames, height, width, latent_channels], float32 (the values the activation type holds)
  // With capture: every step's name in the plan ("patchify", "conv_in", "d0", ..., "act", "conv_out", "latent"), each [frames, height, width, channels] of
  // that step's output, float32. The last is the latent, and `latent` is a copy of it.
  std::vector<BlockStage> stages;
  std::vector<double> step_seconds;  // with time_steps: the wall time of each step of the plan
  double seconds{0.0};               // wall time of the encode: the upload, every step and the download
  std::uint32_t run_ahead_drains{0};
  double run_ahead_wait_seconds{0.0};
  double run_ahead_longest_window_ms{0.0};
};

class VideoEncoder {
 public:
  // Checks the plan, reads every convolution from `weights` (each checked against the plan's channel counts), uploads them in the activation type (F32 or
  // BF16), builds the one-hot and averaging weights of the downsample blocks and reads the statistics. Returns an error naming the layer when one does not fit.
  // `cancel` (null: nothing to ask) is asked before every convolution and between the blocks of a big one's read and copy to the device: a yes ends the
  // create with Errc::Cancelled and nothing is kept.
  static Result<VideoEncoder> create(host::Context& context, const VideoEncoderPlan& plan, DType activation, VideoVaeWeightSource& weights,
                                     const std::function<bool()>* cancel = nullptr);

  VideoEncoder(VideoEncoder&&) noexcept;
  VideoEncoder& operator=(VideoEncoder&&) noexcept;
  VideoEncoder(const VideoEncoder&) = delete;
  VideoEncoder& operator=(const VideoEncoder&) = delete;
  ~VideoEncoder();

  const VideoEncoderPlan& plan() const noexcept;
  DType activation() const noexcept;
  // Bytes of weights on the device (the checkpoint's convolutions and the downsample blocks' one-hot and averaging weights).
  std::uint64_t weight_bytes() const noexcept;

  // The first step's input from pixels [frames, height, width, pixel_channels] float32 (values in [-1, 1]): rounded to the activation type, each patch x patch
  // block of pixels into the channels of one position as the engine's patchify does, [frames, height / patch, width / patch, pixel_channels * patch^2].
  Result<std::vector<float>> patchify(std::span<const float> pixels, VideoExtent extent) const;

  // The whole encode: patchify, every step, download, and the per-channel statistics. `pixels` is [frames, height, width, pixel_channels] float32.
  Result<VideoEncodeResult> encode(std::span<const float> pixels, VideoExtent pixel_extent, const VideoEncodeOptions& options = {});

  // One step of the plan on its own, from a given input ([frames, height, width, in_channels] float32): a test judges every step from the engine's own input this
  // way. Step 0 (Patchify) takes the pixels and the last (Normalise) the 129-channel conv_out.
  Result<VideoStepResult> run_step(std::size_t step, VideoExtent input_extent, std::span<const float> input);

 private:
  struct Impl;
  explicit VideoEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
