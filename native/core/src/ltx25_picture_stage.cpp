#include "zethus/core/ltx25_picture_stage.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

#include "zethus/core/ltx25_video_vae.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(const Clock::time_point& from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

constexpr std::uint32_t kPixelChannels = 3;

}  // namespace

Result<PicturePixels> read_staged_pixels(const std::filesystem::path& path, std::uint32_t height, std::uint32_t width) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsFile& file = *opened;
  const auto read_stage = [&](const char* name, std::uint32_t h, std::uint32_t w) -> Result<std::vector<float>> {
    const TensorInfo* tensor = file.index().find(name);
    if (tensor == nullptr) return make_error(Errc::NotFound, strf("the staged pixels '%s' hold no '%s' tensor", path.string().c_str(), name));
    if (tensor->dtype != DType::F32) {
      return make_error(Errc::Unsupported, strf("the staged pixels' '%s' must be float32, not %s", name, std::string(dtype_name(tensor->dtype)).c_str()));
    }
    // [1, h, w, 3], or the same without the frame axis
    const bool framed = tensor->rank == 4 && tensor->dims[0] == 1;
    if (tensor->rank != 3 && !framed) {
      return make_error(Errc::InvalidArgument, strf("the staged pixels' '%s' must be [1, %u, %u, %u] (the frame axis may be left out), not a tensor of %u axes", name, h, w,
                                                    kPixelChannels, static_cast<unsigned>(tensor->rank)));
    }
    const std::size_t first = framed ? 1 : 0;
    if (tensor->dims[first] != h || tensor->dims[first + 1] != w || tensor->dims[first + 2] != kPixelChannels) {
      return make_error(Errc::InvalidArgument,
                        strf("the staged pixels' '%s' is [%llu, %llu, %llu] (height, width, channels) and this job's stage is [%u, %u, %u]", name,
                             static_cast<unsigned long long>(tensor->dims[first]), static_cast<unsigned long long>(tensor->dims[first + 1]),
                             static_cast<unsigned long long>(tensor->dims[first + 2]), h, w, kPixelChannels));
    }
    Result<std::span<const std::byte>> raw = file.tensor_bytes(*tensor);
    if (!raw) return std::move(raw).take_error();
    const std::size_t values = static_cast<std::size_t>(h) * w * kPixelChannels;
    if (raw->size() != values * sizeof(float)) return make_error(Errc::InvalidArgument, strf("the staged pixels' '%s' is not the size its shape says", name));
    std::vector<float> pixels(values);
    std::memcpy(pixels.data(), raw->data(), raw->size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      const float v = pixels[i];
      if (!std::isfinite(v)) return make_error(Errc::InvalidArgument, strf("the staged pixels' '%s' holds a value that is not finite (element %zu)", name, i));
      if (v < -1.0F || v > 1.0F) {
        return make_error(Errc::InvalidArgument, strf("the staged pixels' '%s' holds %.6g at element %zu, and a pixel is a value in [-1, 1]", name, static_cast<double>(v), i));
      }
    }
    return pixels;
  };
  PicturePixels out;
  Result<std::vector<float>> first = read_stage("stage_1", height / 2, width / 2);
  if (!first) return std::move(first).take_error();
  out.stage_1 = std::move(first).value();
  Result<std::vector<float>> second = read_stage("stage_2", height, width);
  if (!second) return std::move(second).take_error();
  out.stage_2 = std::move(second).value();
  return out;
}

Result<std::vector<float>> encode_picture_pixels(VideoEncoder& encoder, std::span<const float> pixels, std::uint32_t height, std::uint32_t width,
                                                 const std::function<bool()>* cancel, double* seconds) {
  const std::uint32_t channels = encoder.plan().pixel_channels;
  const std::uint64_t want = static_cast<std::uint64_t>(height) * width * channels;
  if (pixels.size() != want) {
    return make_error(Errc::InvalidArgument, strf("a picture of %u x %u pixels holds %llu values (%u channels) and %zu were given", height, width,
                                                  static_cast<unsigned long long>(want), channels, pixels.size()));
  }
  VideoEncodeOptions options;
  options.cancel = cancel;
  Result<VideoEncodeResult> run = encoder.encode(pixels, VideoExtent{1, height, width}, options);
  if (!run) return std::move(run).take_error();
  if (seconds != nullptr) *seconds = run->seconds;
  // One frame in, one latent frame out: [1, height / S, width / S, channels] is the token order a FrameCondition takes, with nothing to move.
  return std::move(run->latent);
}

Result<JobPictures> encode_job_pictures(VideoEncoder& encoder, const std::optional<PicturePixels>& first, const std::optional<PicturePixels>& last, std::uint32_t width,
                                        std::uint32_t height, std::uint32_t frames, std::uint32_t channels, double denoising_strength,
                                        const std::function<bool()>& cancelled, PictureStageFacts* facts) {
  JobPictures none;
  if (!first && !last) return none;
  const VideoEncoderPlan& plan = encoder.plan();
  if (plan.latent_channels != channels) {
    return make_error(Errc::InvalidArgument, strf("the picture encoder makes %u latent channels and the video stream takes %u", plan.latent_channels, channels));
  }
  if (height % 2 != 0 || width % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("a job of %u x %u pixels has no half-size stage", width, height));
  }
  const std::function<bool()>* cancel = cancelled ? &cancelled : nullptr;
  const auto started = Clock::now();
  const auto encode_one = [&](const PicturePixels& pixels, const char* label, PictureStageFacts::Encoded& timing) -> Result<StagedPicture> {
    StagedPicture staged;
    Result<std::vector<float>> low = encode_picture_pixels(encoder, pixels.stage_1, height / 2, width / 2, cancel, &timing.stage_1_seconds);
    if (!low) return make_error(low.error().code, strf("%s, stage 1: %s", label, low.error().message.c_str()));
    staged.stage_1 = std::move(low).value();
    Result<std::vector<float>> full = encode_picture_pixels(encoder, pixels.stage_2, height, width, cancel, &timing.stage_2_seconds);
    if (!full) return make_error(full.error().code, strf("%s, stage 2: %s", label, full.error().message.c_str()));
    staged.stage_2 = std::move(full).value();
    return staged;
  };
  PictureStageFacts local;
  PictureStageFacts& report = facts != nullptr ? *facts : local;
  report.activation = encoder.activation();
  report.weight_bytes = encoder.weight_bytes();
  report.pictures = 0;
  report.first.reset();
  report.last.reset();

  std::optional<StagedPicture> first_latents;
  std::optional<StagedPicture> last_latents;
  if (first) {
    PictureStageFacts::Encoded timing;
    Result<StagedPicture> made = encode_one(*first, "the first frame's picture", timing);
    if (!made) return std::move(made).take_error();
    first_latents = std::move(made).value();
    report.first = timing;
    ++report.pictures;
  }
  if (last) {
    PictureStageFacts::Encoded timing;
    Result<StagedPicture> made = encode_one(*last, "the last frame's picture", timing);
    if (!made) return std::move(made).take_error();
    last_latents = std::move(made).value();
    report.last = timing;
    ++report.pictures;
  }
  report.seconds = seconds_since(started);
  return make_job_pictures(std::move(first_latents), std::move(last_latents), width, height, frames, channels, denoising_strength);
}

Result<JobPictures> encode_job_pictures(host::Context& context, const std::filesystem::path& video_vae_file, DType activation, const std::optional<PicturePixels>& first,
                                        const std::optional<PicturePixels>& last, std::uint32_t width, std::uint32_t height, std::uint32_t frames, std::uint32_t channels,
                                        double denoising_strength, const std::function<bool()>& cancelled, PictureStageFacts* facts, const VideoEncoderPlan* plan) {
  JobPictures none;
  if (!first && !last) return none;
  const auto started = Clock::now();
  Result<SafetensorsFile> opened = SafetensorsFile::open(video_vae_file);
  if (!opened) return make_error(opened.error().code, "the video VAE checkpoint '" + video_vae_file.string() + "': " + opened.error().message);
  CheckpointVideoVaeSource source(*opened, "encoder.");
  const std::function<bool()>* cancel = cancelled ? &cancelled : nullptr;
  // The encoder is made here and goes out of scope on every way out of this function, so its weights are back on the device's free list before the transformer is read.
  const VideoEncoderPlan model_plan = plan != nullptr ? *plan : ltx25_video_encoder_plan();
  Result<VideoEncoder> made = VideoEncoder::create(context, model_plan, activation, source, cancel);
  if (!made) return std::move(made).take_error();
  const double made_seconds = seconds_since(started);
  PictureStageFacts local;
  PictureStageFacts& report = facts != nullptr ? *facts : local;
  Result<JobPictures> pictures = encode_job_pictures(*made, first, last, width, height, frames, channels, denoising_strength, cancelled, &report);
  report.made_seconds = made_seconds;
  report.seconds = seconds_since(started);
  return pictures;
}

}  // namespace zethus::ltx25
