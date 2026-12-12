#include "zethus/core/wan22_noise.hpp"
#include "zethus/core/wan22_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <utility>

#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/models/wan22_vae_checkpoint.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace zethus::wan22 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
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

// The runner keeps paths, never an opened checkpoint: every stage in run() opens what it reads and closes it before
// the next stage is announced, so the UMT5 mapping, the two expert mappings and the VAE weights are never two of them
// in host RAM at once (Z-819). They are the stages' own locals, so a cancelled or failed run leaves none behind.
struct Wan22PipelineRunner::Impl {
  host::Context* ctx;
  PipelineFiles files;
  PipelineConfig config;
  models::wan22::VaeScale vae_scale;
};

Wan22PipelineRunner::Wan22PipelineRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22PipelineRunner::Wan22PipelineRunner(Wan22PipelineRunner&&) noexcept = default;
Wan22PipelineRunner::~Wan22PipelineRunner() = default;

Result<Wan22PipelineRunner> Wan22PipelineRunner::from_checkpoints(host::Context& context,
                                                                  const PipelineFiles& files,
                                                                  const std::function<bool()>& cancel,
                                                                  const PipelineConfig& config) {
  // Every checkpoint is read here, and only its header: one that is missing or unreadable, or a VAE that is not the
  // one the config names, is refused now, before the job spends a minute on anything - as it always was. Nothing
  // stays mapped; the weights are read by the stages that run them.
  for (const std::filesystem::path& path : {files.high_expert, files.low_expert, files.text_encoder}) {
    Result<SafetensorsFile> opened = SafetensorsFile::open(path);
    if (!opened) return std::move(opened).take_error();
  }
  Result<SafetensorsFile> vae = SafetensorsFile::open(files.vae);
  if (!vae) return std::move(vae).take_error();
  if (Status checked = models::wan22::validate_vae_encoder_checkpoint(vae->index(), config.vae, cancel); !checked) {
    return std::move(checked).take_error();
  }
  if (Status checked = models::wan22::validate_vae_decoder_checkpoint(vae->index(), config.vae, cancel); !checked) {
    return std::move(checked).take_error();
  }
  return Wan22PipelineRunner(
      std::make_unique<Impl>(Impl{&context, files, config, models::wan22::vae_default_scale()}));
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
  if (!std::isfinite(job.fps) || job.fps <= 0.0 || job.fps > 1000.0)
    return make_error(Errc::InvalidArgument, "wan22 pipeline: fps must be finite and in (0,1000]");
  const std::uint64_t image_pixels = std::uint64_t{job.width} * job.height;
  if (image_pixels > Wan22VaeEncoderOptions{}.max_tensor_elements / 3 / job.frames)
    return make_error(Errc::LimitExceeded, "wan22 pipeline: conditioning RGB exceeds the VAE tensor limit");

  const bool has_start = job.has_image_start || !job.image.values.empty();
  const bool has_end = job.has_image_end && !job.image_end.values.empty();

  if (has_start) {
    if (job.image.shape.c != 3 || job.image.shape.t != 1)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: input image must be [3,1,H,W]");
    if (job.image.shape.h != job.height || job.image.shape.w != job.width)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: input image size does not match the job");
    if (job.image.values.size() != 3 * image_pixels)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: input image storage does not match its shape");
    for (float value : job.image.values)
      if (!std::isfinite(value) || value < -1.0f || value > 1.0f)
        return make_error(Errc::InvalidArgument, "wan22 pipeline: input image must be finite in [-1,1]");
  }
  if (has_end) {
    if (job.image_end.shape.c != 3 || job.image_end.shape.t != 1)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: end image must be [3,1,H,W]");
    if (job.image_end.shape.h != job.height || job.image_end.shape.w != job.width)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: end image size does not match the job");
    if (job.image_end.values.size() != 3 * image_pixels)
      return make_error(Errc::InvalidArgument, "wan22 pipeline: end image storage does not match its shape");
    for (float value : job.image_end.values)
      if (!std::isfinite(value) || value < -1.0f || value > 1.0f)
        return make_error(Errc::InvalidArgument, "wan22 pipeline: end image must be finite in [-1,1]");
  }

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

  // ---- text encode. The UMT5 mapping is this stage's alone: opened here, gone when the block ends.
  phase("text_encode");
  const Clock::time_point text_begun = Clock::now();
  std::vector<float> positive_text, negative_text;
  {
    Result<SafetensorsFile> text_file = SafetensorsFile::open(impl_->files.text_encoder);
    if (!text_file) return std::move(text_file).take_error();
    auto text_checkpoint = std::make_shared<const SafetensorsFile>(std::move(text_file).value());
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
  // The stage is over and its mapping with it: the pages the encoder read go back to the OS before the next stage
  // opens anything. The same follows every stage here (Z-819).
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- image encode
  phase("image_encode");
  const Clock::time_point image_begun = Clock::now();
  std::vector<float> image_latent;
  if (has_start || has_end) {
    models::wan22::VaeTensor conditioning;
    conditioning.shape = {3, job.frames, job.height, job.width};
    conditioning.values.resize(static_cast<std::size_t>(3 * image_pixels * job.frames), 0.0f);
    const std::size_t pixels_per_frame = static_cast<std::size_t>(image_pixels);
    // Causal encoding of padded RGB is not equivalent to padding a one-frame latent.
    if (has_start) {
      for (std::size_t channel = 0; channel < 3; ++channel) {
        std::copy_n(job.image.values.begin() + static_cast<std::ptrdiff_t>(channel * pixels_per_frame), pixels_per_frame,
                    conditioning.values.begin() + static_cast<std::ptrdiff_t>(channel * job.frames * pixels_per_frame));
      }
    }
    if (has_end) {
      const std::size_t last_frame_idx = job.frames - 1;
      for (std::size_t channel = 0; channel < 3; ++channel) {
        std::copy_n(job.image_end.values.begin() + static_cast<std::ptrdiff_t>(channel * pixels_per_frame), pixels_per_frame,
                    conditioning.values.begin() + static_cast<std::ptrdiff_t>((channel * job.frames + last_frame_idx) * pixels_per_frame));
      }
    }
    // The encoder's weights are read for this stage alone, and only by a job that has an image to encode; the VAE
    // mapping is not needed once they are read, as they own every scalar.
    Result<SafetensorsFile> vae_file = SafetensorsFile::open(impl_->files.vae);
    if (!vae_file) return std::move(vae_file).take_error();
    Result<models::wan22::VaeEncoderWeights> enc_weights =
        models::wan22::load_vae_encoder_weights(*vae_file, impl_->config.vae, caller.cancelled);
    if (!enc_weights) return std::move(enc_weights).take_error();
    vae_file.value().close();
    auto encoder = Wan22VaeEncoder::create(*impl_->ctx, *enc_weights, impl_->config.vae, conditioning.shape,
                                           impl_->vae_scale);
    if (!encoder) return std::move(encoder).take_error();
    sample_vram();
    auto encoded = encoder->encode(conditioning, caller.cancelled);
    if (!encoded) return std::move(encoded).take_error();
    image_latent = std::move(encoded->values);
    sample_vram();
  } else {
    image_latent.assign(latent_elements, 0.0f);
  }
  result.timings.image_encode_ms = ms_between(image_begun, Clock::now());
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- prepare I2V conditioning: mask [4,T,H,W] and image [16,T,H,W]
  const std::size_t spatial = static_cast<std::size_t>(lat_h) * lat_w;
  std::vector<float> mask(4ull * lat_t * spatial, 0.0f);
  if (has_start) {
    for (std::size_t channel = 0; channel < 4; ++channel)
      std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>(channel * lat_t * spatial), spatial, 1.0f);
  }
  if (has_end) {
    const std::size_t last_lat_t = lat_t - 1;
    for (std::size_t channel = 0; channel < 4; ++channel)
      std::fill_n(mask.begin() + static_cast<std::ptrdiff_t>((channel * lat_t + last_lat_t) * spatial), spatial, 1.0f);
  }
  if (image_latent.size() != latent_elements)
    return make_error(Errc::Internal, "wan22 pipeline: VAE encoder output size mismatch");
  const std::vector<float> image_cond = std::move(image_latent);

  // ---- initial noise: the legacy engine's torch stream (wan22_noise.hpp), not merely a seeded Gaussian
  std::vector<float> initial(latent_elements);
  fill_initial_noise(static_cast<std::uint64_t>(job.seed), initial);

  // ---- denoise
  phase("denoise");
  const Clock::time_point denoise_begun = Clock::now();
  std::vector<float> final_latent;
  {
    ModelConfig model_config = impl_->config.model;
    BlockOptions block_opts;
    block_opts.activation = DType::BF16;
    // The attention the job asked for: "auto" is the qualified FLASH_ATTN (a backend that cannot run it makes the block, and so the
    // job, an error), "sdpa" the composition. An unknown name is refused here, where the job is checked.
    if (job.attention != "auto" && job.attention != "sdpa" && job.attention != "flash")
      return make_error(Errc::InvalidArgument, strf("wan22 pipeline: unknown attention '%s' (auto, sdpa or flash)", job.attention.c_str()));
    block_opts.flash_attn = job.attention != "sdpa";

    // The two expert mappings are the denoise's alone (the transformer streams its blocks from them): opened here,
    // and both outlive the transformer, which reads them.
    Result<SafetensorsFile> high = SafetensorsFile::open(impl_->files.high_expert);
    if (!high) return std::move(high).take_error();
    Result<SafetensorsFile> low = SafetensorsFile::open(impl_->files.low_expert);
    if (!low) return std::move(low).take_error();
    auto transformer = Wan22Transformer::create(*impl_->ctx, high.value(), low.value(),
                                                model_config, grid, block_opts, caller.cancelled,
                                                job.adapters);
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

    const std::uint64_t positions = std::uint64_t{lat_t} * spatial;
    const std::uint64_t patch_rows = std::uint64_t{lat_t} * (lat_h / 2);
    const std::uint64_t patch_columns = lat_w / 2;
    auto joined = impl_->ctx->allocate(36 * positions * sizeof(float));
    if (!joined) return std::move(joined).take_error();
    auto layout_scratch = impl_->ctx->allocate(36 * positions * sizeof(float));
    if (!layout_scratch) return std::move(layout_scratch).take_error();
    auto packed = impl_->ctx->allocate(36 * positions * sizeof(float));
    if (!packed) return std::move(packed).take_error();
    auto patches = impl_->ctx->allocate(latent_elements * sizeof(float));
    if (!patches) return std::move(patches).take_error();
    if (Status s = impl_->ctx->upload(*joined, latent_elements * sizeof(float),
                                     std::as_bytes(std::span<const float>(mask))); !s)
      return std::move(s).take_error();
    if (Status s = impl_->ctx->upload(*joined, (latent_elements + mask.size()) * sizeof(float),
                                     std::as_bytes(std::span<const float>(image_cond))); !s)
      return std::move(s).take_error();
    positive_text.resize(static_cast<std::size_t>(model_config.text_tokens) * model_config.text_dim, 0.0f);
    negative_text.resize(positive_text.size(), 0.0f);
    auto positive_buf = impl_->ctx->allocate(positive_text.size() * sizeof(float));
    if (!positive_buf) return std::move(positive_buf).take_error();
    auto negative_buf = impl_->ctx->allocate(negative_text.size() * sizeof(float));
    if (!negative_buf) return std::move(negative_buf).take_error();
    if (Status s = impl_->ctx->upload(*positive_buf, 0, std::as_bytes(std::span<const float>(positive_text))); !s)
      return std::move(s).take_error();
    if (Status s = impl_->ctx->upload(*negative_buf, 0, std::as_bytes(std::span<const float>(negative_text))); !s)
      return std::move(s).take_error();

    const auto transpose = [&](zethus_op_kind kind, std::uint64_t rows, std::uint64_t heads,
                               std::uint64_t width, host::BufferRef src, host::BufferRef dst,
                               const std::function<bool()>& cancel) -> Status {
      if (cancel && cancel()) return cancel_error();
      auto desc = host::make_op_desc();
      desc.kind = kind;
      desc.dtype = ZETHUS_DTYPE_F32;
      desc.rows = static_cast<std::int64_t>(rows);
      desc.heads = static_cast<std::int64_t>(heads);
      desc.head_dim = static_cast<std::int64_t>(width);
      const std::array refs{src, dst};
      return impl_->ctx->op(desc, refs);
    };
    const host::BufferRef joined_ref{&*joined, 0}, scratch_ref{&*layout_scratch, 0}, packed_ref{&*packed, 0};
    const std::uint32_t total_steps = job.sampler.steps;
    auto step_begun = Clock::now();

    DeviceCallbacks callbacks;
    callbacks.denoise = [&](const SamplerStep& step, bool negative, host::BufferRef latent,
                            host::BufferRef velocity, const std::function<bool()>& cancel) -> Status {
      if (cancel && cancel()) return cancel_error();
      auto copy = host::make_op_desc();
      copy.kind = ZETHUS_OP_CONVERT_ROWS;
      copy.dtype = copy.aux_dtype = ZETHUS_DTYPE_F32;
      copy.rows = 16;
      copy.cols = static_cast<std::int64_t>(positions);
      const std::array refs{latent, joined_ref};
      if (Status s = impl_->ctx->op(copy, refs); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_MERGE, positions / 2, 36, 2,
                               joined_ref, scratch_ref, cancel); !s) return s;
      // Three whole-tensor transposes swap the middle axes [A,B,C,D] -> [A,C,B,D].
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, patch_rows, 2 * patch_columns * 36, 2,
                               scratch_ref, packed_ref, cancel); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, 2, patch_columns * 36 * patch_rows, 2,
                               packed_ref, scratch_ref, cancel); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, patch_columns * 36, patch_rows, 4,
                               scratch_ref, packed_ref, cancel); !s) return s;
      const host::BufferRef text{negative ? &*negative_buf : &*positive_buf, 0};
      if (Status s = transformer->forward_device(step.expert, packed_ref, text, step.timestep,
                                                  {&*patches, 0}, cancel); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, patch_rows, patch_columns * 2, 32,
                               {&*patches, 0}, scratch_ref, cancel); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, patch_columns, 2 * patch_rows, 32,
                               scratch_ref, packed_ref, cancel); !s) return s;
      if (Status s = transpose(ZETHUS_OP_HEADS_SPLIT, 2, patch_rows, patch_columns * 32,
                               packed_ref, scratch_ref, cancel); !s) return s;
      return transpose(ZETHUS_OP_HEADS_SPLIT, positions, 16, 1, scratch_ref, velocity, cancel);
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
    result.resident = transformer->resident_stats();
    // What the denoise ran (the transformer is the only consumer of the block options): "flash" when the blocks were made for
    // FLASH_ATTN, "sdpa" for the composition. A flash job that reached this line ran flash: the blocks refuse to exist otherwise.
    result.attention_ran = block_opts.flash_attn ? "flash" : "sdpa";
  }
  result.timings.denoise_ms = ms_between(denoise_begun, Clock::now());
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- VAE decode. The decoder's weights are read for this stage alone; with the transformer, its buffers and both
  // expert mappings gone above, the decode has the card and the host RAM to itself.
  phase("vae_decode");
  const Clock::time_point decode_begun = Clock::now();
  std::vector<float> rgb;
  std::uint32_t out_frames = 0, out_h = 0, out_w = 0;
  {
    Result<SafetensorsFile> vae_file = SafetensorsFile::open(impl_->files.vae);
    if (!vae_file) return std::move(vae_file).take_error();
    Result<models::wan22::VaeDecoderWeights> dec_weights =
        models::wan22::load_vae_decoder_weights(*vae_file, impl_->config.vae, caller.cancelled);
    if (!dec_weights) return std::move(dec_weights).take_error();
    vae_file.value().close();

    models::wan22::VaeShape latent_shape{16, lat_t, lat_h, lat_w};
    auto decoder = Wan22VaeDecoder::create(*impl_->ctx, *dec_weights, impl_->config.vae, latent_shape,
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
#if defined(_WIN32)
  ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  sample_vram();
  if (is_cancelled()) return cancel_error();

  // ---- export: the mux, with no checkpoint mapped.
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