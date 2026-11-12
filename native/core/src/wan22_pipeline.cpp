#include "zethus/core/wan22_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <utility>

#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/models/wan22_vae_checkpoint.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::wan22 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

std::uint64_t splitmix(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void fill_gaussian(std::uint64_t& state, std::span<float> out) {
  std::size_t i = 0;
  for (; i + 1 < out.size(); i += 2) {
    const double u1 = 1.0 - static_cast<double>(splitmix(state) >> 11) * 0x1.0p-53;
    const double u2 = static_cast<double>(splitmix(state) >> 11) * 0x1.0p-53;
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double a = 2.0 * 3.14159265358979323846 * u2;
    out[i] = static_cast<float>(r * std::cos(a));
    out[i + 1] = static_cast<float>(r * std::sin(a));
  }
  if (i < out.size()) {
    const double u1 = 1.0 - static_cast<double>(splitmix(state) >> 11) * 0x1.0p-53;
    const double u2 = static_cast<double>(splitmix(state) >> 11) * 0x1.0p-53;
    out[i] = static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2));
  }
}

Status write_file(const std::filesystem::path& path, const void* data, std::size_t bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return make_error(Errc::Io, "cannot open '" + path.string() + "' for writing");
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  out.flush();
  if (!out) return make_error(Errc::Io, "writing '" + path.string() + "' failed");
  return {};
}

// [C,T,H,W] -> [T,H,W,C]
std::vector<float> to_channels_last(std::span<const float> src, std::size_t c, std::size_t t,
                                    std::size_t h, std::size_t w) {
  std::vector<float> out(c * t * h * w);
  const std::size_t spatial = h * w;
  for (std::size_t ti = 0; ti < t; ++ti)
    for (std::size_t hi = 0; hi < h; ++hi)
      for (std::size_t wi = 0; wi < w; ++wi)
        for (std::size_t ci = 0; ci < c; ++ci)
          out[((ti * h + hi) * w + wi) * c + ci] = src[(ci * t + ti) * spatial + hi * w + wi];
  return out;
}

}  // namespace

struct Wan22PipelineRunner::Impl {
  host::Context* ctx;
  SafetensorsFile high, low, text_file, vae_file;
  models::wan22::VaeEncoderWeights vae_enc_weights;
  models::wan22::VaeDecoderWeights vae_dec_weights;
  models::wan22::VaeScale vae_scale;
  PipelineConfig config;

  Impl(host::Context& context, SafetensorsFile h, SafetensorsFile l, SafetensorsFile t, SafetensorsFile v,
       models::wan22::VaeEncoderWeights ew, models::wan22::VaeDecoderWeights dw, models::wan22::VaeScale s,
       PipelineConfig c)
      : ctx(&context), high(std::move(h)), low(std::move(l)), text_file(std::move(t)), vae_file(std::move(v)),
        vae_enc_weights(std::move(ew)), vae_dec_weights(std::move(dw)), vae_scale(std::move(s)),
        config(std::move(c)) {}
};

Wan22PipelineRunner::Wan22PipelineRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22PipelineRunner::Wan22PipelineRunner(Wan22PipelineRunner&&) noexcept = default;
Wan22PipelineRunner::~Wan22PipelineRunner() = default;

Result<Wan22PipelineRunner> Wan22PipelineRunner::from_checkpoints(host::Context& context,
                                                                  const PipelineFiles& files,
                                                                  const std::function<bool()>& cancel,
                                                                  const PipelineConfig& config) {
  auto open = [](const std::filesystem::path& p) { return SafetensorsFile::open(p); };
  auto high = open(files.high_expert);
  if (!high) return std::move(high).take_error();
  auto low = open(files.low_expert);
  if (!low) return std::move(low).take_error();
  auto text = open(files.text_encoder);
  if (!text) return std::move(text).take_error();
  auto vae = open(files.vae);
  if (!vae) return std::move(vae).take_error();

  auto enc_weights = models::wan22::load_vae_encoder_weights(*vae, config.vae, cancel);
  if (!enc_weights) return std::move(enc_weights).take_error();
  auto dec_weights = models::wan22::load_vae_decoder_weights(*vae, config.vae, cancel);
  if (!dec_weights) return std::move(dec_weights).take_error();

  auto impl = std::make_unique<Impl>(context, std::move(high).value(), std::move(low).value(),
                                     std::move(text).value(), std::move(vae).value(),
                                     std::move(enc_weights).value(), std::move(dec_weights).value(),
                                     models::wan22::vae_default_scale(), config);
  return Wan22PipelineRunner(std::move(impl));
}

Result<PipelineResult> Wan22PipelineRunner::run(const PipelineJob& job, const PipelineCallbacks& caller) {
  const Clock::time_point begun = Clock::now();
  PipelineResult result;
  result.output_file = job.output_file;

  const auto is_cancelled = [&caller] { return caller.cancelled && caller.cancelled(); };
  const auto cancel_error = [] { return make_error(Errc::Cancelled, "the job was cancelled"); };
  const auto phase = [&](const char* name) { if (caller.phase) caller.phase(name); };

  double vram_peak_mb = 0.0;
  const auto sample_vram = [&] {
    Result<host::DeviceInfo> info = impl_->ctx->info();
    if (info && info->total_memory_bytes > 0) {
      const std::uint64_t used = info->total_memory_bytes - std::min(info->free_memory_bytes, info->total_memory_bytes);
      const double mb = static_cast<double>(used) / (1024.0 * 1024.0);
      vram_peak_mb = std::max(vram_peak_mb, mb);
      if (caller.vram) caller.vram(mb);
    }
  };

  // ---- validate job
  if (job.width == 0 || job.height == 0 || job.frames == 0)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: job names no output size or frame count");
  if (job.frames < 5 || (job.frames - 1) % 4 != 0)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: frames must be 4k+1, at least 5");
  if (job.width % 16 != 0 || job.height % 16 != 0)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: width and height must be multiples of 16");
  if (job.prompt_ids.empty())
    return make_error(Errc::InvalidArgument, "wan22 pipeline: no prompt tokens");
  if (job.image.shape.c != 3 || job.image.shape.t != 1)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: input image must be [3,1,H,W]");
  if (job.image.shape.h != job.height || job.image.shape.w != job.width)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: input image size does not match the job");
  if (!std::isfinite(job.fps) || job.fps <= 0.0 || job.fps > 1000.0)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: fps must be finite and in (0,1000]");
  const std::uint64_t image_pixels = std::uint64_t{job.width} * job.height;
  if (image_pixels > Wan22VaeEncoderOptions{}.max_tensor_elements / 3 / job.frames)
    return make_error(Errc::LimitExceeded, "wan22 pipeline: conditioning RGB exceeds the VAE tensor limit");
  if (job.image.values.size() != 3 * image_pixels)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: input image storage does not match its shape");
  for (float value : job.image.values)
    if (!std::isfinite(value) || value < -1.0f || value > 1.0f)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: input image must be finite in [-1,1]");

  const std::uint32_t lat_t = (job.frames - 1) / 4 + 1;
  const std::uint32_t lat_h = job.height / 8;
  const std::uint32_t lat_w = job.width / 8;
  const std::uint64_t latent_elements = 16ull * lat_t * lat_h * lat_w;
  const ModelGrid grid{lat_t, lat_h, lat_w};

  std::error_code fs_ec;
  std::filesystem::create_directories(job.work_dir, fs_ec);
  if (fs_ec) return make_error(Errc::Io, "cannot create work directory '" + job.work_dir.string() + "'");
  std::filesystem::create_directories(job.output_file.parent_path(), fs_ec);
  if (fs_ec) return make_error(Errc::Io, "cannot create output directory");

  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- text encode
  phase("text_encode");
  const Clock::time_point text_begun = Clock::now();
  std::vector<float> positive_text, negative_text;
  {
    auto text_checkpoint = std::make_shared<const SafetensorsFile>(impl_->text_file);
    TextOptions text_opts;
    text_opts.tokens = impl_->config.model.text_tokens;
    auto encoder = Wan22TextEncoder::create(*impl_->ctx, std::move(text_checkpoint), impl_->config.text, text_opts,
                                            caller.cancelled);
    if (!encoder) return std::move(encoder).take_error();

    // The mask form needs the full fixed sequence; pad a shorter staged prompt with masked zero IDs.
    const std::uint32_t text_tokens = impl_->config.model.text_tokens;
    const auto normalize = [text_tokens](std::vector<std::int64_t>& ids, std::vector<std::uint8_t>& mask) -> Status {
      if (ids.size() != mask.size())
        return make_error(Errc::InvalidArgument, "wan22 pipeline: prompt IDs and mask differ in length");
      if (ids.size() > text_tokens)
        return make_error(Errc::InvalidArgument, "wan22 pipeline: prompt exceeds the fixed token count");
      ids.resize(text_tokens, 0);
      mask.resize(text_tokens, 0);
      return {};
    };

    auto prompt_ids = job.prompt_ids;
    auto prompt_mask = job.prompt_mask;
    if (Status s = normalize(prompt_ids, prompt_mask); !s) return std::move(s).take_error();
    auto pos = encoder->encode(prompt_ids, prompt_mask, caller.cancelled);
    if (!pos) return std::move(pos).take_error();
    positive_text = std::move(pos).value();

    if (!job.negative_ids.empty()) {
      auto negative_ids = job.negative_ids;
      auto negative_mask = job.negative_mask;
      if (Status s = normalize(negative_ids, negative_mask); !s) return std::move(s).take_error();
      auto neg = encoder->encode(negative_ids, negative_mask, caller.cancelled);
      if (!neg) return std::move(neg).take_error();
      negative_text = std::move(neg).value();
    } else {
      negative_text.assign(static_cast<std::size_t>(impl_->config.model.text_tokens) * impl_->config.model.text_dim, 0.0f);
    }
  }
  result.timings.text_encode_ms = ms_between(text_begun, Clock::now());
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- image encode
  phase("image_encode");
  const Clock::time_point image_begun = Clock::now();
  std::vector<float> image_latent;
  {
    models::wan22::VaeTensor conditioning;
    conditioning.shape = {3, job.frames, job.height, job.width};
    conditioning.values.resize(static_cast<std::size_t>(3 * image_pixels * job.frames), 0.0f);
    const std::size_t pixels_per_frame = static_cast<std::size_t>(image_pixels);
    // Causal encoding of padded RGB is not equivalent to padding a one-frame latent.
    for (std::size_t channel = 0; channel < 3; ++channel)
      std::copy_n(job.image.values.begin() + static_cast<std::ptrdiff_t>(channel * pixels_per_frame), pixels_per_frame,
                  conditioning.values.begin() + static_cast<std::ptrdiff_t>(channel * job.frames * pixels_per_frame));
    auto encoder = Wan22VaeEncoder::create(*impl_->ctx, impl_->vae_enc_weights, impl_->config.vae, conditioning.shape,
                                           impl_->vae_scale);
    if (!encoder) return std::move(encoder).take_error();
    sample_vram();
    auto encoded = encoder->encode(conditioning, caller.cancelled);
    if (!encoded) return std::move(encoded).take_error();
    image_latent = std::move(encoded->values);
    sample_vram();
  }
  result.timings.image_encode_ms = ms_between(image_begun, Clock::now());
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- prepare I2V conditioning: mask [4,T,H,W] and image [16,T,H,W]
  const std::size_t spatial = static_cast<std::size_t>(lat_h) * lat_w;
  std::vector<float> mask(4ull * lat_t * spatial, 0.0f);
  for (std::size_t channel = 0; channel < 4; ++channel)
    std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(channel * lat_t * spatial), spatial, 1.0f);
  if (image_latent.size() != latent_elements)
    return make_error(Errc::Internal, "wan22 pipeline: VAE encoder output size mismatch");
  const std::vector<float> image_cond = std::move(image_latent);

  // ---- initial noise
  std::vector<float> initial(latent_elements);
  {
    std::uint64_t rng_state = static_cast<std::uint64_t>(job.seed);
    fill_gaussian(rng_state, initial);
  }

  // ---- denoise
  phase("denoise");
  const Clock::time_point denoise_begun = Clock::now();
  std::vector<float> final_latent;
  {
    ModelConfig model_config = impl_->config.model;
    BlockOptions block_opts;
    block_opts.activation = DType::F32;

    auto transformer = Wan22Transformer::create(*impl_->ctx, impl_->high, impl_->low,
                                                model_config, grid, block_opts, caller.cancelled);
    if (!transformer) return std::move(transformer).take_error();

    auto sampler = Wan22DeviceSampler::create(*impl_->ctx, job.sampler, latent_elements, {},
                                              caller.cancelled);
    if (!sampler) return std::move(sampler).take_error();

    // Upload initial noise
    auto initial_buf = impl_->ctx->allocate(latent_elements * sizeof(float));
    if (!initial_buf) return std::move(initial_buf).take_error();
    if (Status s = impl_->ctx->upload(*initial_buf, 0, std::as_bytes(std::span<const float>(initial))); !s)
      return std::move(s).take_error();
    if (Status s = impl_->ctx->synchronize(); !s) return std::move(s).take_error();

    const std::uint32_t total_steps = job.sampler.steps;
    std::vector<float> host_latent(latent_elements);
    std::vector<float> packed_input(36ull * lat_t * spatial);
    auto step_begun = Clock::now();

    DeviceCallbacks callbacks;
    callbacks.denoise = [&](const SamplerStep& step, bool negative, host::BufferRef latent,
                            host::BufferRef velocity, const std::function<bool()>& cancel) -> Status {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "wan22 pipeline: cancelled in denoise");
      // Download current latent
      if (Status s = impl_->ctx->download(*latent.buffer, latent.offset_bytes,
                                          std::as_writable_bytes(std::span<float>(host_latent))); !s)
        return std::move(s).take_error();
      if (Status s = impl_->ctx->synchronize(); !s) return std::move(s).take_error();
      // Prepare I2V input: [noisy(16) | mask(4) | image(16)] channel-major
      std::copy(host_latent.begin(), host_latent.end(), packed_input.begin());
      std::copy(mask.begin(), mask.end(), packed_input.begin() + static_cast<std::ptrdiff_t>(latent_elements));
      std::copy(image_cond.begin(), image_cond.end(),
                packed_input.begin() + static_cast<std::ptrdiff_t>(latent_elements + mask.size()));
      // Transformer forward
      const auto& text = negative ? negative_text : positive_text;
      auto vel = transformer->forward(step.expert, packed_input, text, step.timestep, cancel);
      if (!vel) return std::move(vel).take_error();
      if (vel->size() != latent_elements)
        return make_error(Errc::Internal, "wan22 pipeline: transformer output size mismatch");
      // Upload velocity
      if (Status s = impl_->ctx->upload(*velocity.buffer, velocity.offset_bytes,
                                        std::as_bytes(std::span<const float>(*vel))); !s)
        return std::move(s).take_error();
      if (Status s = impl_->ctx->synchronize(); !s) return std::move(s).take_error();
      return {};
    };
    callbacks.progress = [&](const SamplerStep& step, host::BufferRef) {
      const auto now = Clock::now();
      if (caller.step) caller.step(step.index + 1, total_steps, ms_between(step_begun, now) / 1000.0);
      step_begun = now;
      sample_vram();
    };

    if (Status s = sampler->run_device(host::BufferRef{&*initial_buf, 0}, callbacks, caller.cancelled); !s)
      return std::move(s).take_error();

    // Download final latent
    host::BufferRef published = sampler->last_output();
    if (!published.buffer)
      return make_error(Errc::Internal, "wan22 pipeline: sampler produced no output");
    final_latent.resize(latent_elements);
    if (Status s = impl_->ctx->download(*published.buffer, published.offset_bytes,
                                        std::as_writable_bytes(std::span<float>(final_latent))); !s)
      return std::move(s).take_error();
    if (Status s = impl_->ctx->synchronize(); !s) return std::move(s).take_error();
  }
  result.timings.denoise_ms = ms_between(denoise_begun, Clock::now());
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- VAE decode
  phase("vae_decode");
  const Clock::time_point decode_begun = Clock::now();
  std::vector<float> rgb;
  std::uint32_t out_frames = 0, out_h = 0, out_w = 0;
  {
    models::wan22::VaeShape latent_shape{16, lat_t, lat_h, lat_w};
    auto decoder = Wan22VaeDecoder::create(*impl_->ctx, impl_->vae_dec_weights, impl_->config.vae, latent_shape,
                                           impl_->vae_scale);
    if (!decoder) return std::move(decoder).take_error();

    models::wan22::VaeTensor latent_tensor;
    latent_tensor.shape = latent_shape;
    latent_tensor.values = std::move(final_latent);
    auto decoded = decoder->decode(latent_tensor, caller.cancelled);
    if (!decoded) return std::move(decoded).take_error();

    out_frames = static_cast<std::uint32_t>(decoded->shape.t);
    out_h = static_cast<std::uint32_t>(decoded->shape.h);
    out_w = static_cast<std::uint32_t>(decoded->shape.w);
    // [C,T,H,W] -> [T,H,W,C] for export
    rgb = to_channels_last(decoded->values, 3, out_frames, out_h, out_w);
  }
  result.timings.vae_decode_ms = ms_between(decode_begun, Clock::now());
  result.frames_out = out_frames;
  result.width_out = out_w;
  result.height_out = out_h;
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- export
  phase("export");
  const Clock::time_point export_begun = Clock::now();
  {
    std::vector<std::uint8_t> pixels(rgb.size());
    std::size_t non_finite = 0;
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      const float v = rgb[i];
      if (!std::isfinite(v)) { ++non_finite; pixels[i] = 0; continue; }
      pixels[i] = static_cast<std::uint8_t>(std::clamp((v + 1.0f) * 127.5f, 0.0f, 255.0f));
    }
    if (non_finite != 0)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: decoded video holds " +
                          std::to_string(non_finite) + " non-finite pixels");

    const std::filesystem::path frames_file = job.work_dir / "frames.rgb24";
    if (Status s = write_file(frames_file, pixels.data(), pixels.size()); !s)
      return std::move(s).take_error();

    std::string fps_text;
    if (job.fps == std::trunc(job.fps))
      fps_text = std::to_string(static_cast<std::int64_t>(job.fps));
    else
      fps_text = strf("%.3f", job.fps);

    const std::vector<std::string> args{
        "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", std::to_string(out_w) + "x" + std::to_string(out_h),
        "-r", fps_text, "-i", frames_file.string(),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        job.output_file.string()};

    const std::function<bool()> mux_cancel = [&is_cancelled] { return is_cancelled(); };
    const auto mux_limit = job.mux_limit.count() > 0
        ? job.mux_limit
        : ltx25::mux_time_limit(pixels.size());
    if (Status s = ltx25::run_mux_program(job.ffmpeg, args,
                                          caller.cancelled ? &mux_cancel : nullptr, mux_limit); !s) {
      std::error_code ignored;
      if (s.error().code == Errc::Cancelled || s.error().code == Errc::LimitExceeded)
        std::filesystem::remove(job.output_file, ignored);
      return std::move(s).take_error();
    }
    std::error_code size_ec;
    result.file_size_bytes = std::filesystem::file_size(job.output_file, size_ec);
    if (size_ec) return make_error(Errc::Io, "the mux wrote no output file");
    std::filesystem::remove(frames_file, fs_ec);
  }
  result.timings.export_ms = ms_between(export_begun, Clock::now());
  result.timings.total_ms = ms_between(begun, Clock::now());
  result.vram_dedicated_peak_mb = vram_peak_mb;
  phase("done");
  return result;
}

}  // namespace zethus::wan22