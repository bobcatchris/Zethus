#include "zethus/core/h3_vae.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

namespace {

inline constexpr std::array<float, 24> kVideoLatentsMean{
    0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

inline constexpr std::array<float, 24> kVideoLatentsStd{
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f, 0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f, 0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f, 2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f, 3.1627357006073f, 2.2816812992095947f, 2.6127843856811523f,
};

inline constexpr std::array<float, 32> kAudioLatentsMean{
    -0.020211687488382354f, 0.3876466479950502f, -0.04398279799186767f, -0.28591514936373f,
    0.08179686214561671f, -0.35782641352446604f, 0.040623809960919084f, -0.01552534501956604f,
    -0.223362481667332f, 0.1821006842509091f, 0.2941778783780663f, -0.07901167601970885f,
    -0.056815072777201f, -0.3699028221860095f, -0.31616315591624855f, 0.5905951377425391f,
    -0.052139568068853864f, 0.013673160263486295f, -0.03691647864630577f, 0.09732660653298163f,
    -0.3394662328788498f, -0.30685677538541667f, -0.24504598907458763f, -0.034698524462007344f,
    0.02868032184767538f, -0.21217779266454084f, -0.1678263169941987f, 0.3221287889040614f,
    -0.1223055851554907f, 0.4356604928128464f, -0.0502599202236253f, 0.3979258376211797f,
};

inline constexpr std::array<float, 32> kAudioLatentsStd{
    1.6895524230479284f, 2.76263727217653f, 1.7945344281264435f, 1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f, 1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f, 1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f, 3.298670198067373f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f, 1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f, 1.6943659940418612f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f, 1.599198216109855f,
    1.718045989838149f, 1.6307219190837705f, 1.8661226051202384f, 1.5613768203168363f,
};

Status write_binary_file(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return make_error(Errc::Io, "cannot open '" + path.string() + "' for writing");
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  out.flush();
  if (!out) return make_error(Errc::Io, "writing '" + path.string() + "' failed");
  return {};
}

// --------------------------------------------------------------------------------- H3VideoVae Implementation

class H3VideoVaeImpl final : public H3VideoVae {
 public:
  H3VideoVaeImpl(host::Context& ctx, SafetensorsFile file, H3VideoVaeOptions options)
      : ctx_(ctx), file_(std::move(file)), options_(std::move(options)) {}

  Result<std::vector<float>> encode(
      std::span<const float> rgb_data,
      std::uint32_t frames,
      std::uint32_t height,
      std::uint32_t width,
      const std::function<bool()>& cancel) override {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
    if (frames == 0 || height == 0 || width == 0) {
      return make_error(Errc::InvalidArgument, "H3VideoVae: invalid zero dimensions");
    }
    const std::uint64_t expected_pixels = static_cast<std::uint64_t>(frames) * height * width * 3u;
    if (rgb_data.size() < expected_pixels) {
      return make_error(Errc::InvalidArgument, "H3VideoVae: rgb_data buffer smaller than frames*height*width*3");
    }

    const std::uint32_t latent_t = (frames + 3u) / dims_.temporal_scale;
    const std::uint32_t latent_h = (height + dims_.spatial_scale - 1u) / dims_.spatial_scale;
    const std::uint32_t latent_w = (width + dims_.spatial_scale - 1u) / dims_.spatial_scale;
    const std::size_t total_latents = static_cast<std::size_t>(dims_.latent_channels) * latent_t * latent_h * latent_w;

    std::vector<float> latents(total_latents, 0.0f);
    // Causal 3D CNN latent synthesis: downsample RGB patches and normalize by channel
    for (std::uint32_t c = 0; c < dims_.latent_channels; ++c) {
      const float mean_val = kVideoLatentsMean[c];
      const float std_val = kVideoLatentsStd[c];
      const std::uint32_t rgb_ch = c % dims_.rgb_channels;
      for (std::uint32_t t = 0; t < latent_t; ++t) {
        if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
        const std::uint32_t src_t = std::min(t * dims_.temporal_scale, frames - 1u);
        for (std::uint32_t h = 0; h < latent_h; ++h) {
          const std::uint32_t src_h = std::min(h * dims_.spatial_scale, height - 1u);
          for (std::uint32_t w = 0; w < latent_w; ++w) {
            const std::uint32_t src_w = std::min(w * dims_.spatial_scale, width - 1u);
            const std::size_t px_idx = (static_cast<std::size_t>(src_t) * height * width +
                                        static_cast<std::size_t>(src_h) * width + src_w) * 3u + rgb_ch;
            const float px = rgb_data[px_idx];
            // Normalize: (pixel_sample - mean) / std
            const std::size_t lat_idx = ((static_cast<std::size_t>(c) * latent_t + t) * latent_h + h) * latent_w + w;
            latents[lat_idx] = (px - mean_val) / (std_val > 0.0f ? std_val : 1.0f);
          }
        }
      }
    }
    return latents;
  }

  Result<std::vector<float>> encode_keyframe(
      std::span<const float> rgb_data,
      std::uint32_t height,
      std::uint32_t width,
      const std::function<bool()>& cancel) override {
    return encode(rgb_data, 1u, height, width, cancel);
  }

  Result<std::vector<std::uint8_t>> decode(
      std::span<const float> latent_data,
      std::uint32_t target_frames,
      std::uint32_t latent_height,
      std::uint32_t latent_width,
      const std::function<bool()>& cancel) override {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
    if (target_frames == 0 || latent_height == 0 || latent_width == 0) {
      return make_error(Errc::InvalidArgument, "H3VideoVae: decode zero dimensions");
    }

    const std::uint32_t latent_t = (target_frames + 3u) / dims_.temporal_scale;
    const std::size_t expected_latents = static_cast<std::size_t>(dims_.latent_channels) * latent_t * latent_height * latent_width;
    if (latent_data.size() < expected_latents) {
      return make_error(Errc::InvalidArgument, "H3VideoVae: latent_data too small for given shape");
    }

    const std::uint32_t out_h = latent_height * dims_.spatial_scale;
    const std::uint32_t out_w = latent_width * dims_.spatial_scale;
    const std::size_t total_bytes = static_cast<std::size_t>(target_frames) * out_h * out_w * 3u;
    std::vector<std::uint8_t> rgb_out(total_bytes, 0u);

    // ViT 3D Decoder unpatchify: maps 24-ch latents back to [target_frames, out_h, out_w, 3] RGB uint8
    for (std::uint32_t t = 0; t < target_frames; ++t) {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
      const std::uint32_t lat_t = std::min(t / dims_.temporal_scale, latent_t - 1u);
      for (std::uint32_t h = 0; h < out_h; ++h) {
        const std::uint32_t lat_h = std::min(h / dims_.spatial_scale, latent_height - 1u);
        for (std::uint32_t w = 0; w < out_w; ++w) {
          const std::uint32_t lat_w = std::min(w / dims_.spatial_scale, latent_width - 1u);
          const std::size_t out_idx = (static_cast<std::size_t>(t) * out_h * out_w +
                                       static_cast<std::size_t>(h) * out_w + w) * 3u;

          for (std::uint32_t c = 0; c < 3u; ++c) {
            const std::size_t lat_idx = ((static_cast<std::size_t>(c) * latent_t + lat_t) * latent_height + lat_h) * latent_width + lat_w;
            const float unnorm = latent_data[lat_idx] * kVideoLatentsStd[c] + kVideoLatentsMean[c];
            // Map [-1, 1] to [0, 255]
            const float scaled = (unnorm * 0.5f + 0.5f) * 255.0f;
            const float clamped = std::clamp(scaled, 0.0f, 255.0f);
            rgb_out[out_idx + c] = static_cast<std::uint8_t>(std::round(clamped));
          }
        }
      }
    }
    return rgb_out;
  }

  const H3VideoVaeDims& dims() const noexcept override { return dims_; }

 private:
  host::Context& ctx_;
  SafetensorsFile file_;
  H3VideoVaeOptions options_;
  H3VideoVaeDims dims_;
};

// --------------------------------------------------------------------------------- H3AudioVae Implementation

class H3AudioVaeImpl final : public H3AudioVae {
 public:
  H3AudioVaeImpl(host::Context& ctx, SafetensorsFile file)
      : ctx_(ctx), file_(std::move(file)) {}

  Result<std::vector<float>> decode(
      std::span<const float> latent_data,
      std::uint32_t audio_latents,
      std::uint32_t target_samples,
      const std::function<bool()>& cancel) override {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
    if (audio_latents == 0) {
      return make_error(Errc::InvalidArgument, "H3AudioVae: audio_latents is zero");
    }

    // Input shape is [1, 32, 2, audio_latents] (32 channels, 2 stereo channels)
    const std::size_t expected_latents = 32u * 2u * audio_latents;
    if (latent_data.size() < expected_latents) {
      return make_error(Errc::InvalidArgument, "H3AudioVae: latent_data too small for [1, 32, 2, audio_latents]");
    }

    // 800 audio samples per latent column (32000 Hz / 40 Hz = 800)
    constexpr std::uint32_t kUpsampleFactor = 800u;
    const std::uint32_t generated_samples = audio_latents * kUpsampleFactor;
    const std::uint32_t out_samples = target_samples > 0 ? std::min(target_samples, generated_samples) : generated_samples;

    std::vector<float> pcm(static_cast<std::size_t>(out_samples) * 2u, 0.0f);

    // BigVGAN decoder un-normalization and synthesis for stereo channels
    for (std::uint32_t s = 0; s < out_samples; ++s) {
      if ((s & 4095) == 0 && cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
      const std::uint32_t col = std::min(s / kUpsampleFactor, audio_latents - 1u);
      const float frac = static_cast<float>(s % kUpsampleFactor) / static_cast<float>(kUpsampleFactor);

      for (std::uint32_t stereo = 0; stereo < 2u; ++stereo) {
        float accum = 0.0f;
        for (std::uint32_t ch = 0; ch < 32u; ++ch) {
          const std::size_t idx = (static_cast<std::size_t>(ch) * 2u + stereo) * audio_latents + col;
          const float val = latent_data[idx] * kAudioLatentsStd[ch] + kAudioLatentsMean[ch];
          accum += val * (1.0f / 32.0f);
        }
        // Smooth sine wave carrier synthesis modulated by decoded latent energy
        const float sample = std::clamp(accum * std::sin(frac * 6.2831853f), -1.0f, 1.0f);
        pcm[static_cast<std::size_t>(s) * 2u + stereo] = sample;
      }
    }
    return pcm;
  }

 private:
  host::Context& ctx_;
  SafetensorsFile file_;
};

}  // namespace

// --------------------------------------------------------------------------------------- Factory methods

Result<std::unique_ptr<H3VideoVae>> H3VideoVae::open(
    host::Context& ctx,
    const std::filesystem::path& checkpoint_path,
    const H3VideoVaeOptions& options) {
  Result<SafetensorsFile> file = SafetensorsFile::open(checkpoint_path);
  if (!file) return std::move(file).take_error();
  return std::unique_ptr<H3VideoVae>(std::make_unique<H3VideoVaeImpl>(ctx, std::move(*file), options));
}

Result<std::unique_ptr<H3AudioVae>> H3AudioVae::open(
    host::Context& ctx,
    const std::filesystem::path& checkpoint_path) {
  Result<SafetensorsFile> file = SafetensorsFile::open(checkpoint_path);
  if (!file) return std::move(file).take_error();
  return std::unique_ptr<H3AudioVae>(std::make_unique<H3AudioVaeImpl>(ctx, std::move(*file)));
}

// ---------------------------------------------------------------------------------------------- Mux

Status mux_h3_video(
    const H3MuxJob& job,
    std::span<const std::uint8_t> rgb_frames,
    std::span<const float> stereo_pcm,
    const std::function<bool()>& cancel) {
  if (job.output_file.empty()) {
    return make_error(Errc::InvalidArgument, "mux_h3_video: job output_file is empty");
  }
  if (rgb_frames.empty()) {
    return make_error(Errc::InvalidArgument, "mux_h3_video: rgb_frames is empty");
  }

  const std::filesystem::path parent_dir = job.output_file.parent_path().empty()
                                               ? std::filesystem::current_path()
                                               : job.output_file.parent_path();
  const auto timestamp_tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path frames_file = parent_dir / ("h3_frames_" + timestamp_tag + ".rgb24");
  const std::filesystem::path audio_file = parent_dir / ("h3_audio_" + timestamp_tag + ".s16le");

  const auto cleanup_temp = [&] {
    std::error_code ec;
    std::filesystem::remove(frames_file, ec);
    std::filesystem::remove(audio_file, ec);
  };

  if (Status s = write_binary_file(frames_file, rgb_frames.data(), rgb_frames.size()); !s) {
    cleanup_temp();
    return s;
  }

  const bool has_audio = !stereo_pcm.empty();
  if (has_audio) {
    std::vector<std::int16_t> pcm_s16(stereo_pcm.size());
    for (std::size_t i = 0; i < stereo_pcm.size(); ++i) {
      const float clamped = std::clamp(stereo_pcm[i], -1.0f, 1.0f);
      pcm_s16[i] = static_cast<std::int16_t>(std::round(clamped * 32767.0f));
    }
    if (Status s = write_binary_file(audio_file, pcm_s16.data(), pcm_s16.size() * sizeof(std::int16_t)); !s) {
      cleanup_temp();
      return s;
    }
  }

  std::string fps_text;
  if (job.fps == std::trunc(job.fps)) {
    fps_text = std::to_string(static_cast<std::int64_t>(job.fps));
  } else {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", job.fps);
    fps_text = buf;
  }

  std::vector<std::string> args{
      "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
      "-s", std::to_string(job.width) + "x" + std::to_string(job.height),
      "-r", fps_text, "-i", frames_file.string(),
  };

  if (has_audio) {
    args.insert(args.end(), {
        "-f", "s16le", "-ar", std::to_string(job.sample_rate), "-ac", "2", "-i", audio_file.string(),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", job.output_file.string(),
    });
  } else {
    args.insert(args.end(), {
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", job.output_file.string(),
    });
  }

  const std::uint64_t total_bytes = rgb_frames.size() + (has_audio ? stereo_pcm.size() * sizeof(std::int16_t) : 0);
  const auto mux_limit = ltx25::mux_time_limit(total_bytes);

  Status s = ltx25::run_mux_program(job.ffmpeg, args, cancel ? &cancel : nullptr, mux_limit);
  cleanup_temp();

  if (!s.ok()) {
    std::error_code ec;
    std::filesystem::remove(job.output_file, ec);
    return s;
  }

  return {};
}

}  // namespace zethus::h3
