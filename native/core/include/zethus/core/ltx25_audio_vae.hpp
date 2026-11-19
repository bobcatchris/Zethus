// The LTX 2.5 audio VAE decoder: what the engine runs between the sampler's audio latent and the mel spectrogram the vocoder turns into a
// waveform (audio_vae/audio_vae.py AudioDecoder, with causal_conv_2d.py, resnet.py, upsample.py, ops.py, normalization.py and the audio
// patchifier; the checkpoint's own config says which variant). The decoder of the 22B model is a causal 2D convolutional network over
// (time, mel bins) with PixelNorm, no attention and no timestep conditioning:
//
//   x = latent * std-of-means + mean-of-means             per token channel (the latent is stored normalised); the latent is
//                                                         [frames, 128] tokens of 8 channels x 16 mel positions, token index c * 16 + f
//   x = conv_in(x)                                        8 -> 512 channels, 3x3
//   the middle: two residual blocks at 512 channels
//   three levels, widest first (512, 256, 128 channels): three residual blocks each, the first with a 1x1 shortcut when the channel
//     count changes, and an upsample after the first two levels: nearest-neighbour doubling of time and mel, a 3x3 convolution, the
//     first time row dropped
//   x = silu(pixel_norm(x));  x = conv_out(x)              128 -> 2 channels (stereo)
//   crop or zero pad to the target: max(4 F' - 3, 1) time rows, 64 mel bins
//
// a residual block is  shortcut(x) + conv2(silu(pixel_norm(conv1(silu(pixel_norm(x))))))  with 3x3 convolutions. PixelNorm is
// x / sqrt(mean over the channels of x^2 + 1e-6). Every convolution is causal along time: it pads the time axis with two rows of zeros on
// the past side (none on the other) and the mel axis with one zero on each side; a 1x1 convolution pads nothing. A latent of F' frames
// decodes to 4 F' - 3 spectrogram rows of 64 mel bins and 2 channels, so the vocoder's input is [4 F' - 3, 64, 2].
//
// The graph is made of the ABI 1.2 operations of the video decoder: CONV, ROW_NORM with the SILU flag, ADD and DEPTH_TO_SPACE. A
// spectrogram is the tensor [time, mel, 1, channels] to them. Nearest-neighbour doubling is a 1x1 convolution that copies every channel
// to four (a one-hot weight the decoder makes itself) followed by the shuffle (2, 2, 1); the engine then convolves and drops the first
// time row, which is the same as a convolution that pads one row on the past side and none on the other, so the drop costs nothing.
//
// Tensors are channels last, one sample: [time, mel, channels], row-major. Convolution weights are uploaded as [out, k0, k1, 1, in] (the
// checkpoint stores [out, in, k0, k1]; the checkpoint source permutes). The plan (AudioDecoderPlan) is data, so the same class runs a
// smaller decoder in a test and checks every weight's shape against what the plan needs; a checkpoint whose layers differ is refused by
// name. Weights are uploaded once by create() and stay on the device, so decode() can be called for every clip. Not thread safe. The
// context and the weight source must outlive what is made from them.
#pragma once

#include <array>
#include <cstdint>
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

// The extents of a spectrogram along the two axes of the operations: time (axis 0) and mel bins (axis 1).
struct AudioExtent {
  std::uint32_t frames{0};
  std::uint32_t bins{0};

  std::uint64_t positions() const noexcept { return std::uint64_t{frames} * std::uint64_t{bins}; }
  friend bool operator==(const AudioExtent&, const AudioExtent&) = default;
};

// ------------------------------------------------------------------------------------------------------------------------- plan

enum class AudioStepKind : std::uint8_t {
  ConvIn,    // the first convolution, on the un-normalised latent
  ResBlock,  // one residual block: conv1, conv2 and, when the channel count changes, the 1x1 shortcut
  Upsample,  // nearest-neighbour doubling of both axes, a convolution, the first time row dropped
  NormAct,   // PixelNorm followed by SiLU
  ConvOut,   // the last convolution
};

// "conv_in", "res_block", ... for messages.
const char* audio_step_kind_name(AudioStepKind kind) noexcept;

// A VaeConvSpec of this decoder has the key stem inside the file without the decoder prefix and the trailing ".conv" ("conv_in",
// "mid.block_1.conv1", "up.2.block.0.nin_shortcut", "up.1.upsample.conv", "conv_out"); a kernel is 3x3x1 or 1x1x1.

struct AudioStep {
  AudioStepKind kind{AudioStepKind::ConvIn};
  std::string name;                // what a capture calls the step's output: "conv_in", "mid_1", "up2_0", "up2_up", ..., "act", "conv_out"
  std::uint32_t in_channels{0};    // channels of the step's input tensor
  std::uint32_t out_channels{0};   // channels of the step's output tensor
  std::uint32_t first_conv{0};     // index into AudioDecoderPlan::convs of the step's first convolution (a ResBlock's conv1: conv2 follows it,
                                   // then the shortcut when there is one)
  bool shortcut{false};            // ResBlock: a 1x1 convolution carries the input to the new channel count
};

struct AudioDecoderPlan {
  std::uint32_t latent_channels{8};   // the latent's channels per mel position
  std::uint32_t latent_bins{16};      // the latent's mel positions
  std::uint32_t out_channels{2};      // spectrogram channels (stereo)
  std::uint32_t mel_bins{64};         // the spectrogram's width: the decode is cropped or zero padded to it
  std::uint32_t time_factor{4};       // spectrogram rows per latent frame, less time_factor - 1 for the causal start
  float norm_eps{1e-6F};              // PixelNorm
  std::vector<VaeConvSpec> convs;
  std::vector<AudioStep> steps;

  // Values per latent token: latent_channels * latent_bins (the length of the per-channel statistics).
  std::uint32_t token_width() const noexcept { return latent_channels * latent_bins; }
  // Extent of the tensor a step produces from one of extent `in`.
  AudioExtent step_output_extent(std::size_t step, AudioExtent in) const noexcept;
  // The extent of the network's own result for a latent of `latent_frames` frames (before the crop or pad to the target).
  AudioExtent decoded_extent(std::uint32_t latent_frames) const noexcept;
  // The spectrogram's extent: max(time_factor * latent_frames - (time_factor - 1), 1) rows, mel_bins bins.
  AudioExtent output_extent(std::uint32_t latent_frames) const noexcept;
  // The largest tensor, in elements, any step (the upsample's four-channel copy included) holds for a latent of `latent_frames` frames.
  std::uint64_t peak_elements(std::uint32_t latent_frames) const noexcept;
};

// The shape of a decoder, as the checkpoint's own config states it (ddconfig).
struct AudioDecoderConfig {
  std::uint32_t z_channels{8};                              // the latent's channels per mel position
  std::uint32_t latent_bins{16};                            // the latent's mel positions
  std::uint32_t out_channels{2};
  std::uint32_t base_channels{128};                         // ch
  std::vector<std::uint32_t> channel_multipliers{1, 2, 4};  // ch_mult: level i has base_channels * channel_multipliers[i] channels
  std::uint32_t res_blocks{2};                              // num_res_blocks: every level runs res_blocks + 1 residual blocks
  std::uint32_t mel_bins{64};
  std::uint32_t time_factor{4};
  float norm_eps{1e-6F};
};

// A decoder from its config, as the engine builds one: conv_in to the widest level, two middle blocks, the levels from the widest to the
// narrowest (res_blocks + 1 residual blocks each; an upsample after every level but the narrowest), PixelNorm + SiLU, conv_out. The
// refusals are the shapes that cannot be built (a zero count, an empty list of levels).
Result<AudioDecoderPlan> make_audio_decoder_plan(const AudioDecoderConfig& config);

// The 22B model's decoder (see the top of this file).
AudioDecoderPlan ltx25_audio_decoder_plan();

// --------------------------------------------------------------------------------------------------------------------- weights

// The weight source of the decoder: a VaeWeightSource (ltx25_vae_weights.hpp) whose conv() answers the plan's stems and whose statistics
// are [token_width] each (token index = channel * latent_bins + mel position).
using AudioVaeWeightSource = VaeWeightSource;

// Reads the decoder from its checkpoint file: "<decoder_prefix><stem>.conv.weight" ([out, in, k0, k1], permuted to the native layout
// here) and "<decoder_prefix><stem>.conv.bias", "<statistics_prefix>std-of-means" and "<statistics_prefix>mean-of-means". Float tensors
// of any float type are read as they are; anything else is refused by name. `file` must outlive the source.
class CheckpointAudioVaeSource final : public AudioVaeWeightSource {
 public:
  explicit CheckpointAudioVaeSource(const SafetensorsFile& file, std::string decoder_prefix = "audio_vae.decoder.",
                                    std::string statistics_prefix = "audio_vae.per_channel_statistics.");

  Result<ConvWeights> conv(const std::string& stem) override;
  // The same read, in blocks of output channels with an ask of `cancel` between them.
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

struct AudioDecodeOptions {
  bool capture_stages{false};  // return every step's output (the un-normalised latent first, the cropped result last) in AudioDecodeResult::stages
  bool time_steps{false};      // synchronise after every step and report its wall time (a profile, at some cost)
  // The job's cancel predicate (null: nothing to ask), asked before every operation of the decode (host::PacedOps, paced_ops.hpp). A yes ends the decode
  // with Errc::Cancelled, nothing queued after it, and the decoder stays usable.
  const std::function<bool()>* cancel{nullptr};
  // Milliseconds of the device's work the decode may queue ahead of the host, as VideoDecodeOptions::run_ahead_ms.
  double run_ahead_ms{-1.0};
};

struct AudioDecodeResult {
  AudioExtent extent;                // the spectrogram: time rows, mel bins
  std::uint32_t channels{0};         // spectrogram channels
  std::vector<float> spectrogram;    // [frames, bins, channels], float32, after the crop or pad to the target
  // With capture: "unnorm", then every step's name in the plan ("conv_in", "mid_1", ..., "act", "conv_out"), each [frames, bins, channels] of
  // that step, float32, then "final": the spectrogram.
  std::vector<BlockStage> stages;
  std::vector<double> step_seconds;  // with time_steps: the wall time of each step of the plan
  double seconds{0.0};               // wall time of the decode: the statistics, the upload, every step and the download
  // What the run-ahead bound did (AudioDecodeOptions::run_ahead_ms), as in VideoDecodeResult; all 0 for a decode that was not paced.
  std::uint32_t run_ahead_drains{0};
  double run_ahead_wait_seconds{0.0};
  double run_ahead_longest_window_ms{0.0};
};

struct AudioStepResult {
  AudioExtent extent;           // of the step's output
  std::vector<float> values;    // [frames, bins, channels]
  double seconds{0.0};
};

class AudioDecoder {
 public:
  // Checks the plan, reads every convolution from `weights` (each checked against the plan's channel counts and kernel), uploads them in
  // the activation type (F32 or BF16), makes the copy convolutions of the upsamples and reads the statistics. Returns an error naming the
  // layer when one does not fit.
  //
  // `cancel` (null: nothing to ask) is asked before every convolution and between the blocks of a big one's read and copy to the device, as the video
  // decoder's create does (VideoDecoder::create): a yes ends the create with Errc::Cancelled and nothing is kept.
  static Result<AudioDecoder> create(host::Context& context, const AudioDecoderPlan& plan, DType activation, AudioVaeWeightSource& weights,
                                     const std::function<bool()>* cancel = nullptr);

  AudioDecoder(AudioDecoder&&) noexcept;
  AudioDecoder& operator=(AudioDecoder&&) noexcept;
  AudioDecoder(const AudioDecoder&) = delete;
  AudioDecoder& operator=(const AudioDecoder&) = delete;
  ~AudioDecoder();

  const AudioDecoderPlan& plan() const noexcept;
  DType activation() const noexcept;
  // Bytes of weights on the device.
  std::uint64_t weight_bytes() const noexcept;

  // The first step's input from a latent of `frames` tokens ([frames, token_width], token index = channel * latent_bins + mel position):
  // x * std + mean per token channel, each operation rounded in the activation type, laid out [frames, latent_bins, latent_channels].
  Result<std::vector<float>> un_normalise(std::span<const float> tokens, std::uint32_t frames) const;

  // The whole decode: un_normalise, every step, the crop or pad, download. `tokens` is [frames, token_width] float32.
  Result<AudioDecodeResult> decode(std::span<const float> tokens, std::uint32_t frames, const AudioDecodeOptions& options = {});

  // One step of the plan on its own, from a given input ([frames, bins, in_channels] float32): a test judges every step from the engine's
  // own input this way. Step 0 takes the un-normalised latent.
  Result<AudioStepResult> run_step(std::size_t step, AudioExtent input_extent, std::span<const float> input);

 private:
  struct Impl;
  explicit AudioDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
