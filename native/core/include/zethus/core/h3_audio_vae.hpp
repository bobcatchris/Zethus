// The MiniMax H3 audio VAE's decoder in the core: the clip's audio latent in, the clip's 32 kHz stereo waveform out. Until this module the waveform came from the
// worker's Python decode (backend/engine/models/minimax_h3/audio_vae.py, MiniMaxH3AudioVAE.decode) after the core had left the latent on disk; with it the core
// makes the waveform itself.
//
// The network. The audio latent is [1, 32, 2, T]: 32 channels, the two stereo channels as a batch of two, T frames of 800 samples (40 per second at 32 kHz). Each
// stereo channel is decoded on its own as a mono signal:
//
//   z  = latent * std + mean                      per latent channel (the pipeline's normalization, 32 numbers each, kept in this file)
//   x  = dec_in_proj(z)                           a 1x1 convolution 32 -> 2048 with a bias
//   y  = BigVGAN(x)                               conv_pre (k7, 2048 -> 1024), seven transposed-convolution stages (rates 5 5 2 2 2 2 2, kernels 9 9 4 4 4 4 4)
//                                                 each halving the channels and followed by three anti-aliased multi-periodicity residual blocks (kernels 3, 7, 11,
//                                                 dilations 1, 3, 5) whose outputs are averaged, then the final anti-aliased SnakeBeta, a k7 convolution to one channel
//                                                 without a bias, and a clamp to [-1, 1]
//
// That is the generator the LTX 2.5 vocoder is made of (ltx25_vocoder.hpp: BigVganGenerator), so the device side is shared: a convolution, a transposed convolution
// and the snake are the plugin's own operations in float32 (the family documents that bfloat16 decodes about 20 dB quieter). What differs is the checkpoint: its
// convolutions are weight-normalized (`weight_g` and `weight_v` per layer: w = g * v / ||v||, the norm over every axis but the first), its anti-aliased
// activations are numbered 0..5 in one list per residual block (the even ones precede the first convolution of a pair, the odd ones the second), and the final
// activation is `activation_post`. CheckpointAudioVaeSource reads the file under those names and hands the generator the plain tensors it asks for.
//
// The stereo channels are two runs of the generator. The 1x1 projection and the latent's scaling are a few million operations and run on the host. Not thread safe.
// The context and the source must outlive the decoder.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_vocoder.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3::audio {

struct AudioVaeDims {
  std::uint32_t latent_channels{32};
  std::uint32_t latent_dim{2048};  // dec_in_proj's output: the generator's input width
  std::uint32_t stereo{2};         // the batch the latent carries
  std::uint32_t hop{800};          // waveform samples per latent frame
  std::uint32_t sample_rate{32000};
  ltx25::BigVganDims decoder;      // the shipped generator (the default constructed AudioVaeDims is the checkpoint's)
  std::array<double, 32> latents_mean{};
  std::array<double, 32> latents_std{};
};

// The shipped architecture and the pipeline's latent statistics.
AudioVaeDims h3_audio_vae_dims();

// Reads the decoder's tensors from the audio VAE checkpoint (MiniMax-H3-audio_vae_fp32.safetensors) under the names the generator asks for, applying the weight norm
// of every convolution. A shape that differs from the one asked for is refused by name. `file` must outlive the source.
class CheckpointAudioVaeSource final : public ltx25::VocoderWeightSource {
 public:
  explicit CheckpointAudioVaeSource(const SafetensorsFile& file) : file_(file) {}

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override;

 private:
  const SafetensorsFile& file_;
};

struct AudioResult {
  std::vector<float> waveform;  // interleaved stereo [samples, 2] float32, clamped to [-1, 1]
  std::uint32_t samples{0};     // per channel
  std::uint32_t sample_rate{32000};
  double seconds{0.0};          // the decode's wall time
};

class H3AudioDecoder {
 public:
  // Reads and uploads every weight of the decoder. `activation` is F32 or BF16 (F32 is the family's: bfloat16 is audibly worse).
  //
  // `cancel` (null: nothing to ask) is asked before every tensor: a yes ends the create with Errc::Cancelled and nothing is kept.
  static Result<H3AudioDecoder> create(host::Context& context, const AudioVaeDims& dims, DType activation, ltx25::VocoderWeightSource& weights,
                                       const std::function<bool()>* cancel = nullptr);

  H3AudioDecoder(H3AudioDecoder&&) noexcept;
  H3AudioDecoder& operator=(H3AudioDecoder&&) noexcept;
  H3AudioDecoder(const H3AudioDecoder&) = delete;
  H3AudioDecoder& operator=(const H3AudioDecoder&) = delete;
  ~H3AudioDecoder();

  const AudioVaeDims& dims() const noexcept;

  // `latent` is the denoiser's audio latent [latent_channels][stereo][frames] float32 (the staged file's order, channel-major), normalized. `keep_samples` (0: all)
  // cuts each channel to its first samples, the pipeline's trim to the clip's length and the AAC tail. `cancel` is asked before every operation of the run.
  Result<AudioResult> decode(std::span<const float> latent, std::uint32_t frames, std::uint32_t keep_samples = 0, const std::function<bool()>* cancel = nullptr);

 private:
  struct Impl;
  explicit H3AudioDecoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The whole stage on a context that already exists: opens the checkpoint, makes the decoder, decodes, gives the device memory back on every way out. `dims` (null: the
// shipped decoder's, h3_audio_vae_dims) is for a test's small decoder.
Result<AudioResult> decode_audio_latent(host::Context& context, const std::filesystem::path& checkpoint, std::span<const float> latent, std::uint32_t frames,
                                        std::uint32_t keep_samples = 0, const std::function<bool()>* cancel = nullptr, DType activation = DType::F32,
                                        const AudioVaeDims* dims = nullptr);

}  // namespace zethus::h3::audio
