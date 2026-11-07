// The LTX 2.5 audio vocoder: what the engine runs after the audio VAE decoder to turn a mel spectrogram into the
// 48 kHz stereo waveform of a clip (audio_vae/vocoder.py: VocoderWithBWE over two BigVGAN generators, a causal
// mel STFT between them). The mel of the audio decoder ([frames, 64 bins, 2 channels], the layout of
// ltx25_audio_vae.hpp) goes in; interleaved float32 samples come out.
//
//   base = BigVGAN(mel)                       128 -> 1536 channels, six transposed-conv stages (x160), at 16 kHz
//   mel2 = log_mel(base)                      a causal STFT (512 taps, hop 80) and the checkpoint's mel basis
//   wave = clamp(bwe(mel2) + resample3(base)) the second BigVGAN (512 channels, x240) predicts the residual over
//                                             a sinc-resampled copy of the base waveform; 48 kHz out
//
// A BigVGAN stage is a transposed convolution that halves the channels, then three residual blocks in parallel
// (kernels 3, 7 and 11; each block is three snake-activated dilated convolution pairs) whose outputs are
// averaged; the stack ends with one more snake activation block and a 7-tap convolution to the two output
// channels. Every snake is the anti-aliased kind: the activation is evaluated at twice the rate between a
// depthwise sinc upsample and a depthwise low-pass downsample, both with the filters the checkpoint stores.
// The stage mean sums the block outputs (each carries its own residual) and scales by 1/blocks with a
// depthwise 1x1 convolution; folding the scale into the blocks instead would change what the later
// convolution pairs of a block see, so the scale stays a separate exact step.
//
// Everything runs through the backend plugin: the convolutions and the pointwise steps are ABI 1.3 operations
// (CONV, CONV_TRANSPOSE, SNAKE, CLAMP, ADD), in the activation type (F32 or BF16). Two small things run on the
// host in float32 between device calls, as elsewhere in this library: the magnitude, mel projection and
// logarithm of the STFT (a few hundred values per frame), and the hann filter of the 3x resampler, which the
// engine also computes at construction rather than storing. Weights are uploaded once by create(). Not thread
// safe. The context and the weight source must outlive the vocoder.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// One BigVGAN generator stack (the base vocoder, or the bandwidth-extension generator).
struct BigVganDims {
  std::uint32_t in_channels{128};         // stereo mel bins flattened (2 x 64)
  std::uint32_t out_channels{2};          // the waveform channels the last convolution makes: 2 for this family's stereo vocoder, 1 for the H3 audio VAE's mono decoder
  std::uint32_t initial_channel{1536};    // channels after the first convolution
  std::vector<std::uint32_t> upsample_rates{5, 2, 2, 2, 2, 2};
  std::vector<std::uint32_t> upsample_kernels{11, 4, 4, 4, 4, 4};
  std::vector<std::uint32_t> resblock_kernels{3, 7, 11};
  // The dilations of the three convolution pairs of the block with the same index in resblock_kernels.
  std::vector<std::array<std::uint32_t, 3>> resblock_dilations{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
  bool apply_final_activation{true};   // clamp to [-1, 1] (or tanh) after the last convolution
  bool tanh_at_final{false};
  bool bias_at_final{false};

  std::uint32_t stages() const noexcept { return static_cast<std::uint32_t>(upsample_rates.size()); }
  std::uint32_t final_channel() const noexcept {
    return initial_channel >> stages();  // every stage halves the channels; create() checks the division is exact
  }
  std::uint64_t upsample_factor() const noexcept {
    std::uint64_t f = 1;
    for (std::uint32_t r : upsample_rates) f *= r;
    return f;
  }
};

// The whole vocoder the family ships: two generators and the mel STFT between them.
struct VocoderDims {
  BigVganDims base;  // mel -> 16 kHz waveform
  BigVganDims bwe;   // log-mel of that waveform -> the 48 kHz residual
  std::uint32_t stft_filter{512};
  std::uint32_t stft_hop{80};
  std::uint32_t mel_bins{64};
  std::uint32_t input_sample_rate{16000};
  std::uint32_t output_sample_rate{48000};
};

// The shipped architecture of the family's vocoder checkpoint (read from its embedded config; the loader checks
// every tensor against these numbers and refuses a checkpoint that differs).
VocoderDims ltx25_vocoder_dims();

// A tensor of the vocoder checkpoint by its name inside the component ("vocoder.conv_pre.weight",
// "bwe_generator.ups.0.weight", "mel_stft.mel_basis"), with the shape it must have. Float32 values.
class VocoderWeightSource {
 public:
  virtual ~VocoderWeightSource() = default;
  virtual Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) = 0;
};

// Reads the vocoder from its checkpoint. The file's keys carry the component prefix "vocoder." (the manifest's
// VOCODER_COMFY_KEYS_FILTER strips it for the engine); this source strips it the same way. `file` must outlive
// the source and everything made from it.
class CheckpointVocoderSource final : public VocoderWeightSource {
 public:
  explicit CheckpointVocoderSource(const SafetensorsFile& file) : file_(file) {}

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override;

 private:
  const SafetensorsFile& file_;
};

struct VocoderResult {
  std::vector<float> waveform;       // interleaved stereo [samples, 2] at the output sample rate
  std::uint32_t samples{0};          // per channel
  std::uint32_t sample_rate{48000};
  std::vector<float> base_waveform;  // the 16 kHz base generator's output, interleaved; only when asked
  double seconds{0.0};
  // What the run-ahead bound did (the run's `run_ahead_ms`): the times the device was drained, the host's time inside those drains, and the longest stretch
  // the device was left to run between two instants the host knew it idle. All 0 for a run that was not paced.
  std::uint32_t run_ahead_drains{0};
  double run_ahead_wait_seconds{0.0};
  double run_ahead_longest_window_ms{0.0};
};

class Ltx25Vocoder {
 public:
  // Reads and uploads every weight. `activation` is F32 or BF16.
  //
  // `cancel` (null: nothing to ask) is asked before every tensor and between the blocks of a big one's permute and copy to the device (ltx25_weight_load.hpp:
  // blocks of a few million weights, so a few milliseconds of host work between two asks): a yes ends the create with Errc::Cancelled and nothing is kept.
  static Result<Ltx25Vocoder> create(host::Context& context, const VocoderDims& dims, DType activation, VocoderWeightSource& weights,
                                     const std::function<bool()>* cancel = nullptr);

  Ltx25Vocoder(Ltx25Vocoder&&) noexcept;
  Ltx25Vocoder& operator=(Ltx25Vocoder&&) noexcept;
  Ltx25Vocoder(const Ltx25Vocoder&) = delete;
  Ltx25Vocoder& operator=(const Ltx25Vocoder&) = delete;
  ~Ltx25Vocoder();

  const VocoderDims& dims() const noexcept;
  DType activation() const noexcept;

  // One clip: `mel` is [frames, mel_bins, 2] (time, bins, stereo channels), the audio decoder's output layout.
  //
  // `cancel` (null: nothing to ask) is asked before every operation of the run (host::PacedOps, paced_ops.hpp): a yes ends the run with Errc::Cancelled,
  // nothing queued after it, and the vocoder stays usable. `run_ahead_ms` is the milliseconds of the device's work the run may queue ahead of the host
  // (negative: ZETHUS_LTX_RUN_AHEAD_MS, else 30; 0: no bound; a run with no cancel to ask is not paced: nothing is read, so nothing is bounded).
  Result<VocoderResult> run(std::span<const float> mel, std::uint32_t frames, bool capture_base = false,
                            const std::function<bool()>* cancel = nullptr, double run_ahead_ms = -1.0);

 private:
  struct Impl;
  explicit Ltx25Vocoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// One BigVGAN generator stack run on its own: the network the two generators of the LTX vocoder are, and the decoder of the H3 audio VAE (h3_audio_vae.hpp)
// is too, up to the names of its tensors. `weights` is asked for the tensors by the names the LTX checkpoint gives them under `prefix` ("<prefix>.conv_pre.weight",
// "<prefix>.ups.0.weight", "<prefix>.resblocks.3.convs1.1.bias", "<prefix>.resblocks.3.acts2.0.upsample.filter", "<prefix>.act_post.act.alpha", ...) and
// returns plain (weight-norm already applied) float32 values; a checkpoint that names them otherwise puts an adapter in front of its own file. `site` is where a
// cancel says it was noticed ("inside the audio decoder").
class BigVganGenerator {
 public:
  static Result<BigVganGenerator> create(host::Context& context, const BigVganDims& dims, DType activation, VocoderWeightSource& weights, const std::string& prefix,
                                         std::string label, std::string site, const std::function<bool()>* cancel = nullptr);

  BigVganGenerator(BigVganGenerator&&) noexcept;
  BigVganGenerator& operator=(BigVganGenerator&&) noexcept;
  BigVganGenerator(const BigVganGenerator&) = delete;
  BigVganGenerator& operator=(const BigVganGenerator&) = delete;
  ~BigVganGenerator();

  const BigVganDims& dims() const noexcept;

  // `input` is [length, in_channels] float32 (time, channels); the waveform comes back as [length * upsample_factor, out_channels] float32, already clamped to
  // [-1, 1] when the dims say so. `cancel` is asked before every operation (host::PacedOps): a yes ends the run with Errc::Cancelled and the generator stays usable.
  // `run_ahead_ms` as for Ltx25Vocoder::run.
  Result<std::vector<float>> run(std::span<const float> input, std::uint32_t length, const std::function<bool()>* cancel = nullptr, double run_ahead_ms = -1.0);

 private:
  struct Impl;
  explicit BigVganGenerator(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
