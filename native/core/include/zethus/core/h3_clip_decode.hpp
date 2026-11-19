// The MiniMax H3 clip's pictures and sound made by the core: the two latents the denoise leaves in, the clip's raw frames and its 32 kHz stereo waveform out. This is
// the post-stage that used to be the worker's (h3_poststage in backend/app/engine/h3_hybrid.py: the engine's video VAE and audio VAE under the memory manager, a
// second process that loads 3.4 GB of decoders and gives them back); with it the job's own context decodes, on the card the transformer has just handed back, and the
// gateway only muxes the two files into the mp4.
//
//   video   h3::vae::VideoVaeDecoder over the staged video latent [1, 24, T, H, W], cross-faded in windows, converted to 8 bits the engine's way (truncation of the
//           float16 value) and written as raw RGB24, every frame height x width x 3 bytes one after the other (h3_vae_cli.hpp: decode_with)
//   audio   h3::audio::H3AudioDecoder over the staged audio latent [1, 32, 2, T] (h3_audio_vae.hpp), in float32, cut to the clip's length plus the tail the AAC end
//           needs (the pipeline's trim: round(frames / fps * 32000) + 5 latent frames of 800 samples), written as raw float32, interleaved stereo [samples, 2]
//
// Both files are written under a `.part` name and renamed when whole, so a failed or cancelled decode leaves no file that could be read as a clip. The stage owns
// nothing between jobs: every decoder is made, run and destroyed inside the call, so the caller's context is as it found it. Not thread safe.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_audio_vae.hpp"
#include "zethus/core/h3_pipeline.hpp"  // kAudioTailLatents: the latent frames kept past the clip so that the encoder's end is not clipped
#include "zethus/core/h3_vae_cli.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

struct ClipDecodeJob {
  std::filesystem::path video_latent;  // the staged files the denoise left
  std::filesystem::path audio_latent;
  std::filesystem::path video_vae;     // the two decoders' checkpoints
  std::filesystem::path audio_vae;
  std::filesystem::path out_dir;       // frames.rgb and audio.f32 are made here (it must exist)
  std::uint32_t frames{0};             // the clip's frame count (the decode yields four per latent frame; the tail beyond this is cut)
  double fps{24.0};
  // What a test changes to run the stage on small synthetic decoders and the mock backend; production leaves every one of them as it is.
  const vae::VaeDims* video_dims{nullptr};  // null: the shipped video decoder's
  DType video_activation{DType::BF16};
  std::optional<vae::DecoderOptions::AttentionMode> video_attention;  // empty: the decoder's own choice (auto)
  const audio::AudioVaeDims* audio_dims{nullptr};                     // null: the shipped audio decoder's
  DType audio_activation{DType::F32};
};

struct DecodedClip {
  std::filesystem::path frames_file;   // raw RGB24
  std::filesystem::path audio_file;    // raw float32, interleaved stereo
  std::uint32_t frames{0};
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint64_t frames_bytes{0};
  std::uint32_t audio_samples{0};      // per channel
  std::uint32_t audio_sample_rate{32000};
  double video_ms{0.0};                // the video decode, its checkpoint opened and its file written included
  double audio_ms{0.0};                // the audio decoder made, run and given back
  double total_ms{0.0};
  std::string video_linear;            // what the video decode ran with: "w8a16" or "w8a8"
  std::string video_attention;         // "dense", "flash"
  vae::cli::Report video_report;       // what the video decode did (the windows, the time in the blocks, the effective linear and attention)
};

// How many samples a channel keeps for `frames` frames at `fps`, out of `available` (the latent's own: 800 a frame): the clip's span plus the tail, never more
// than there are.
std::uint32_t audio_samples_to_keep(std::uint32_t frames, double fps, std::uint32_t available) noexcept;

// The whole stage. `cancel` (null: nothing to ask) is asked between the units of both decodes: a yes is Errc::Cancelled and no file is left behind.
Result<DecodedClip> decode_clip(host::Context& context, const ClipDecodeJob& job, const std::function<bool()>* cancel = nullptr);

}  // namespace zethus::h3
