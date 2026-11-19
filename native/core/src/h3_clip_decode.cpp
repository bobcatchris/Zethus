// The H3 clip's decode on the core: see h3_clip_decode.hpp.
#include "zethus/core/h3_clip_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "zethus/core/h3_audio_vae.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

Error annotate(Error error, const std::string& what) {
  error.message = what + error.message;
  return error;
}

struct AudioLatent {
  std::uint32_t frames{0};
  std::vector<float> values;  // [32][2][frames]
};

// The audio latent of a staged file: [1, 32, 2, T] or [32, 2, T], float32, bfloat16 or float16, every value finite. The tensor is named audio_latent, latent or
// audio, or it is the file's only one (what the gateway's post-stage reads, h3_hybrid._read_latent).
Result<AudioLatent> read_audio_latent(const SafetensorsFile& file, const audio::AudioVaeDims& dims) {
  const SafetensorsIndex& index = file.index();
  const TensorInfo* info = nullptr;
  for (const std::string_view name : {std::string_view("audio_latent"), std::string_view("latent"), std::string_view("audio")}) {
    if ((info = index.find(name)) != nullptr) break;
  }
  if (info == nullptr) {
    if (index.tensors.size() != 1) return make_error(Errc::NotFound, "the audio latent file carries " + std::to_string(index.tensors.size()) + " tensors; expected audio_latent, latent or audio");
    info = &index.tensors.front();
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16 && info->dtype != DType::F16) {
    return make_error(Errc::Unsupported, "the audio latent '" + info->name + "' is " + std::string(dtype_name(info->dtype)) + "; it is read as float32, bfloat16 or float16");
  }
  const std::span<const std::uint64_t> shape = info->shape();
  std::uint64_t channels = 0, stereo = 0, frames = 0;
  if (shape.size() == 4 && shape[0] == 1) {
    channels = shape[1], stereo = shape[2], frames = shape[3];
  } else if (shape.size() == 3) {
    channels = shape[0], stereo = shape[1], frames = shape[2];
  } else {
    return make_error(Errc::InvalidArgument, "the audio latent '" + info->name + "' is not [1, 32, 2, T] or [32, 2, T]");
  }
  if (channels != dims.latent_channels || stereo != dims.stereo || frames == 0 || frames > (std::uint64_t{1} << 20)) {
    return make_error(Errc::InvalidArgument, strf("the audio latent '%s' is %llu channels x %llu stereo x %llu frames; the decoder takes %u x %u x at least one", info->name.c_str(),
                                                  static_cast<unsigned long long>(channels), static_cast<unsigned long long>(stereo),
                                                  static_cast<unsigned long long>(frames), dims.latent_channels, dims.stereo));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  const std::size_t element_bytes = dtype_size(info->dtype);
  if (bytes.value().size() != static_cast<std::size_t>(info->element_count) * element_bytes) {
    return make_error(Errc::Corrupt, "the audio latent '" + info->name + "' holds " + std::to_string(bytes.value().size()) + " bytes, not " +
                                         std::to_string(info->element_count * element_bytes));
  }
  AudioLatent out;
  out.frames = static_cast<std::uint32_t>(frames);
  out.values.resize(static_cast<std::size_t>(info->element_count));
  for (std::size_t i = 0; i < out.values.size(); ++i) {
    const std::byte* at = bytes.value().data() + i * element_bytes;
    float v = 0.0F;
    if (info->dtype == DType::F32) {
      std::memcpy(&v, at, sizeof v);
    } else {
      std::uint16_t half = 0;
      std::memcpy(&half, at, sizeof half);
      v = info->dtype == DType::BF16 ? bf16_to_f32(half) : f16_to_f32(half);
    }
    if (!std::isfinite(v)) return make_error(Errc::InvalidArgument, "the audio latent '" + info->name + "' holds a value that is not finite");
    out.values[i] = v;
  }
  return out;
}

// `bytes` to `target` through a `.part` file renamed when whole; a failure leaves nothing.
Status write_whole(const fs::path& target, std::span<const char> bytes) {
  fs::path part = target;
  part += ".part";
  {
    std::ofstream stream(part, std::ios::binary | std::ios::trunc);
    if (!stream) return make_error(Errc::Io, "cannot open '" + path_to_utf8(part) + "' for writing");
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    stream.flush();
    if (!stream) {
      stream.close();
      std::error_code ignored;
      fs::remove(part, ignored);
      return make_error(Errc::Io, "cannot write to '" + path_to_utf8(part) + "' (the disk may be full)");
    }
  }
  std::error_code renamed;
  fs::rename(part, target, renamed);
  if (renamed) {
    std::error_code ignored;
    fs::remove(part, ignored);
    return make_error(Errc::Io, "cannot rename '" + path_to_utf8(part) + "' to '" + path_to_utf8(target) + "': " + renamed.message());
  }
  return {};
}

}  // namespace

std::uint32_t audio_samples_to_keep(std::uint32_t frames, double fps, std::uint32_t available) noexcept {
  const audio::AudioVaeDims dims = audio::h3_audio_vae_dims();
  const double rate = static_cast<double>(dims.sample_rate);
  const double latent_fps = rate / static_cast<double>(dims.hop);  // 40 latent frames a second
  const std::uint64_t tail = static_cast<std::uint64_t>(std::llround(static_cast<double>(kAudioTailLatents) * rate / latent_fps));
  const std::uint64_t span = fps > 0.0 ? static_cast<std::uint64_t>(std::llround(static_cast<double>(frames) / fps * rate)) : 0;
  const std::uint64_t want = span + tail;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(want, available));
}

Result<DecodedClip> decode_clip(host::Context& context, const ClipDecodeJob& job, const std::function<bool()>* cancel) {
  const Clock::time_point started = Clock::now();
  if (job.frames == 0) return make_error(Errc::InvalidArgument, "decode_clip needs the clip's frame count");
  if (!(job.fps > 0.0)) return make_error(Errc::InvalidArgument, "decode_clip needs the clip's frame rate");
  std::error_code ec;
  if (!fs::is_directory(job.out_dir, ec)) return make_error(Errc::NotFound, "the decode's output directory '" + path_to_utf8(job.out_dir) + "' does not exist");

  DecodedClip clip;
  clip.frames_file = job.out_dir / "frames.rgb";
  clip.audio_file = job.out_dir / "audio.f32";
  const auto discard = [&] {
    std::error_code ignored;
    fs::remove(clip.frames_file, ignored);
    fs::remove(clip.audio_file, ignored);
  };

  // the pictures
  const Clock::time_point video_at = Clock::now();
  vae::cli::Options options;
  options.vae = job.video_vae;
  options.latent = job.video_latent;
  options.out = clip.frames_file;
  options.frames = job.frames;
  options.activation = job.video_activation;
  options.attention = job.video_attention;
  Result<vae::cli::Report> video = vae::cli::decode_with(context, options, job.video_dims != nullptr ? *job.video_dims : vae::VaeDims{}, cancel);
  if (!video) return video.error();
  clip.video_ms = ms_since(video_at);
  clip.video_report = video.value();
  clip.video_linear = video->effective.linear == vae::DecoderOptions::Linear::W8A8 ? "w8a8" : "w8a16";
  clip.video_attention = video->effective.attention == vae::DecoderOptions::AttentionMode::Flash ? "flash" : "dense";
  clip.frames = video->frames_written;
  clip.width = video->width;
  clip.height = video->height;
  clip.frames_bytes = video->bytes_written;
  if (clip.frames != job.frames) {
    discard();
    return make_error(Errc::Internal, strf("the video decode wrote %u frames; the clip has %u", clip.frames, job.frames));
  }

  // the sound
  const Clock::time_point audio_at = Clock::now();
  Result<SafetensorsFile> latent_file = SafetensorsFile::open(job.audio_latent);
  if (!latent_file) {
    discard();
    return annotate(std::move(latent_file).take_error(), "the audio latent file '" + path_to_utf8(job.audio_latent) + "': ");
  }
  const audio::AudioVaeDims dims = job.audio_dims != nullptr ? *job.audio_dims : audio::h3_audio_vae_dims();
  Result<AudioLatent> latent = read_audio_latent(latent_file.value(), dims);
  if (!latent) {
    discard();
    return annotate(std::move(latent).take_error(), "'" + path_to_utf8(job.audio_latent) + "': ");
  }
  const std::uint32_t keep = audio_samples_to_keep(job.frames, job.fps, latent->frames * dims.hop);
  Result<audio::AudioResult> wave = audio::decode_audio_latent(context, job.audio_vae, latent->values, latent->frames, keep, cancel, job.audio_activation, &dims);
  if (!wave) {
    discard();
    return wave.error();
  }
  clip.audio_samples = wave->samples;
  clip.audio_sample_rate = wave->sample_rate;
  if (Status written = write_whole(clip.audio_file, std::span<const char>(reinterpret_cast<const char*>(wave->waveform.data()), wave->waveform.size() * sizeof(float)));
      !written.ok()) {
    discard();
    return written.error();
  }
  clip.audio_ms = ms_since(audio_at);
  clip.total_ms = ms_since(started);
  return clip;
}

}  // namespace zethus::h3
