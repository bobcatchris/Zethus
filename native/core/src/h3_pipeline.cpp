#include "zethus/core/h3_pipeline.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_pdd.hpp"
#include "zethus/core/poll_gauge.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

// Float32 arithmetic written in the order the engine's tensor operations do it, one rounding per operation. None of it may be contracted
// into fused multiply-adds (x86-64's baseline has none, and the default MSVC, GCC and Clang builds emit none); the sampler golden
// (native/tests/data/h3_sampler_golden.json) holds the results to a few ulps, which is torch's own spread between its scalar and
// vectorised kernels.

namespace zethus::h3 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

Error bad(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

std::string text_of(std::string_view view) { return std::string(view); }

// The poll gauge (ZETHUS_POLL_GAUGE) is the core's, shared with the LTX runner: poll_gauge.hpp.
using host::PollGauge;

constexpr float kFloatMax = std::numeric_limits<float>::max();

// A sanity bound on the staged text, far above any prompt the encoder's tokenizer lets through.
constexpr std::uint64_t kMaxTextTokens = std::uint64_t{1} << 20;

// The video latent's time axis: a clip of offset + step * k frames has two latent frames and five more for each rung (pipeline.py).
constexpr std::uint64_t kBaseLatentFrames = 2;
constexpr std::uint64_t kLatentFramesPerRung = 5;

// ------------------------------------------------------------------------------------------------------------- the schedule

// torch.linspace(1.0, 0.0, count, dtype=float32) (count >= 2): step = (end - start) / (count - 1) in float32, the first half of the
// points counted up from `start` and the second half down from `end`, so that the two ends are exact.
std::vector<float> linspace_one_to_zero(std::uint32_t count) {
  std::vector<float> out(count);
  const float step = (0.0F - 1.0F) / static_cast<float>(count - 1);
  const std::uint32_t halfway = count / 2;
  for (std::uint32_t i = 0; i < count; ++i) {
    out[i] = i < halfway ? 1.0F + step * static_cast<float>(i) : 0.0F - step * static_cast<float>(count - i - 1);
  }
  return out;
}

// float(shift) * base / (1.0 + (float(shift) - 1.0) * base) on a float32 tensor: the python scalars become float32 operands, the
// (shift - 1) is formed in double first, and every operation rounds once.
std::vector<float> shifted(const std::vector<float>& base, double shift) {
  const float scale = static_cast<float>(shift);
  const float slope = static_cast<float>(shift - 1.0);
  std::vector<float> out(base.size());
  for (std::size_t i = 0; i < base.size(); ++i) {
    const float numerator = scale * base[i];
    const float denominator = 1.0F + slope * base[i];
    out[i] = numerator / denominator;
  }
  return out;
}

std::vector<float> unique_consecutive(std::vector<float> values) {
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

// ------------------------------------------------------------------------------------------------------------ staged tensors

struct FloatTensor {
  std::vector<std::uint64_t> shape;
  std::vector<float> values;
};

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

// The tensor `name` of a staged file, as float32. A float32 or bfloat16 tensor is read; every value must be finite (a refused file
// says how many are not), because nothing downstream would notice a NaN in a noise tape until the latent came out all NaN.
Result<FloatTensor> read_float_tensor(const std::filesystem::path& path, std::string_view name, const char* role) {
  if (path.empty()) return bad(strf("the staged %s file is not named", role));
  const std::string where = strf("staged %s '%s'", role, path.string().c_str());
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return with_context(std::move(opened).take_error(), where);
  const TensorInfo* info = opened->index().find(name);
  if (info == nullptr) {
    return make_error(Errc::NotFound, strf("%s holds no '%s' tensor", where.c_str(), text_of(name).c_str()));
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16) {
    return make_error(Errc::Unsupported, strf("%s: tensor '%s' must be float32 or bfloat16, not %s", where.c_str(),
                                              text_of(name).c_str(), dtype_name(info->dtype)));
  }
  Result<std::span<const std::byte>> raw = opened->tensor_bytes(*info);
  if (!raw) return with_context(std::move(raw).take_error(), where);

  FloatTensor out;
  out.shape.assign(info->dims.begin(), info->dims.begin() + info->rank);
  out.values.resize(static_cast<std::size_t>(info->element_count));
  if (info->dtype == DType::F32) {
    if (!out.values.empty()) std::memcpy(out.values.data(), raw->data(), out.values.size() * sizeof(float));
  } else {
    for (std::size_t i = 0; i < out.values.size(); ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw->data() + 2 * i, sizeof(bits));
      out.values[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
  }
  std::uint64_t non_finite = 0;
  for (const float v : out.values) {
    if (!(std::fabs(v) <= kFloatMax)) ++non_finite;
  }
  if (non_finite != 0) {
    return bad(strf("%s: tensor '%s' holds %llu value(s) that are not finite (NaN or an infinity); a stager must not stage them",
                    where.c_str(), text_of(name).c_str(), static_cast<unsigned long long>(non_finite)));
  }
  return out;
}

std::string shape_text(const std::vector<std::uint64_t>& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

// The dimensions of `tensor` once an optional leading batch axis of extent 1 is dropped, which must leave exactly `rank` axes.
Result<std::vector<std::uint64_t>> unbatched(const FloatTensor& tensor, std::size_t rank, const char* what) {
  std::vector<std::uint64_t> dims = tensor.shape;
  if (dims.size() == rank + 1 && dims[0] == 1) dims.erase(dims.begin());
  if (dims.size() != rank) {
    return bad(strf("the staged %s has shape %s, not %zu axes (optionally with a leading batch axis of 1)", what,
                    shape_text(tensor.shape).c_str(), rank));
  }
  return dims;
}

// The text token tags: 0 video, 1 text, 2 audio, one per token, as int32, int64 or uint8.
Result<std::vector<std::uint8_t>> read_tags(const std::filesystem::path& path, std::uint32_t tokens) {
  if (path.empty()) return bad("the staged token tags file is not named");
  const std::string where = strf("staged token tags '%s'", path.string().c_str());
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return with_context(std::move(opened).take_error(), where);
  const TensorInfo* info = opened->index().find(kTagsTensor);
  if (info == nullptr) {
    return make_error(Errc::NotFound, strf("%s holds no '%s' tensor", where.c_str(), text_of(kTagsTensor).c_str()));
  }
  if (info->dtype != DType::I32 && info->dtype != DType::I64 && info->dtype != DType::U8) {
    return make_error(Errc::Unsupported, strf("%s: the tags must be int32, int64 or uint8, not %s", where.c_str(), dtype_name(info->dtype)));
  }
  const bool flat = info->rank == 1 && info->dims[0] == tokens;
  const bool batched = info->rank == 2 && info->dims[0] == 1 && info->dims[1] == tokens;
  if (!flat && !batched) {
    return bad(strf("%s: the shape is not [%u] or [1, %u], one tag per text token", where.c_str(), tokens, tokens));
  }
  Result<std::span<const std::byte>> raw = opened->tensor_bytes(*info);
  if (!raw) return with_context(std::move(raw).take_error(), where);
  std::vector<std::uint8_t> tags(tokens);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    std::int64_t value = 0;
    switch (info->dtype) {
      case DType::I32: {
        std::int32_t v = 0;
        std::memcpy(&v, raw->data() + 4ull * i, sizeof(v));
        value = v;
        break;
      }
      case DType::I64: {
        std::memcpy(&value, raw->data() + 8ull * i, sizeof(value));
        break;
      }
      default:
        value = std::to_integer<unsigned char>(raw->data()[i]);
        break;
    }
    if (value < 0 || value > 2) {
      return bad(strf("%s: token %u carries tag %lld; the tags are 0 (video), 1 (text) or 2 (audio)", where.c_str(), i,
                      static_cast<long long>(value)));
    }
    tags[i] = static_cast<std::uint8_t>(value);
  }
  return tags;
}

// ------------------------------------------------------------------------------------------------------------ latent output

struct Moments {
  bool finite{true};
  double abs_max{0.0};
  double mean{0.0};
  double std{0.0};
};

// numpy's population mean and standard deviation of the float32 values, from double sums.
Moments moments_of(std::span<const float> values) {
  Moments m;
  if (values.empty()) return m;
  double sum = 0.0;
  for (const float v : values) {
    if (!(std::fabs(v) <= kFloatMax)) {
      m.finite = false;
      return m;
    }
    sum += static_cast<double>(v);
    m.abs_max = std::max(m.abs_max, static_cast<double>(std::fabs(v)));
  }
  m.mean = sum / static_cast<double>(values.size());
  double squares = 0.0;
  for (const float v : values) {
    const double d = static_cast<double>(v) - m.mean;
    squares += d * d;
  }
  m.std = std::sqrt(squares / static_cast<double>(values.size()));
  return m;
}

// A one-tensor float32 safetensors file, written whole beside its destination and renamed into place: the gateway's post-stage never
// sees a half-written latent, and a cancelled job leaves nothing behind.
Result<LatentFacts> write_latent(const std::filesystem::path& path, std::string_view tensor, const std::vector<std::uint64_t>& shape,
                                 std::span<const float> values) {
  std::uint64_t count = 1;
  for (const std::uint64_t extent : shape) count *= extent;
  if (count != values.size()) return make_error(Errc::Internal, "a latent's values do not fill its shape");
  const std::uint64_t nbytes = count * sizeof(float);

  std::string dims;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) dims += ",";
    dims += std::to_string(shape[i]);
  }
  const std::string header = strf("{\"%s\":{\"dtype\":\"F32\",\"shape\":[%s],\"data_offsets\":[0,%llu]}}", text_of(tensor).c_str(),
                                  dims.c_str(), static_cast<unsigned long long>(nbytes));
  const std::uint64_t padded = (header.size() + 7) / 8 * 8;  // the format asks for a header that ends on an 8-byte boundary

  std::filesystem::path part = path;
  part += ".part";
  {
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    if (!out) return make_error(Errc::Io, strf("cannot open '%s' for writing", part.string().c_str()));
    std::array<std::uint8_t, 8> length{};
    for (std::size_t i = 0; i < 8; ++i) length[i] = static_cast<std::uint8_t>(padded >> (8 * i));
    out.write(reinterpret_cast<const char*>(length.data()), static_cast<std::streamsize>(length.size()));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::string fill(static_cast<std::size_t>(padded - header.size()), ' ');
    out.write(fill.data(), static_cast<std::streamsize>(fill.size()));
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(nbytes));
    out.flush();
    if (!out) {
      out.close();
      std::error_code ignored;
      std::filesystem::remove(part, ignored);
      return make_error(Errc::Io, strf("writing '%s' failed", part.string().c_str()));
    }
  }
  std::error_code ec;
  std::filesystem::rename(part, path, ec);
  if (ec) {
    std::error_code ignored;
    std::filesystem::remove(part, ignored);
    return make_error(Errc::Io, strf("cannot move '%s' into place: %s", path.string().c_str(), ec.message().c_str()));
  }

  LatentFacts facts;
  facts.path = path;
  facts.tensor = text_of(tensor);
  facts.shape = shape;
  facts.bytes = nbytes;
  Sha256 hash;
  hash.update(values.data(), static_cast<std::size_t>(nbytes));
  facts.sha256 = digest_hex(hash.finish());
  const Moments m = moments_of(values);
  facts.finite = m.finite;
  facts.abs_max = m.abs_max;
  facts.mean = m.mean;
  facts.std = m.std;
  return facts;
}

// One flat tensor of a diagnostic tap as a safetensors file: BF16 (the values are exact bfloat16 numbers, so the high half of each float
// is the whole value) or float32. Written whole beside its destination and renamed, as a latent is.
Status write_tap_file(const std::filesystem::path& path, std::string_view tensor, bool bf16, std::span<const float> values) {
  const std::uint64_t nbytes = static_cast<std::uint64_t>(values.size()) * (bf16 ? 2u : 4u);
  const std::string header = strf("{\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu],\"data_offsets\":[0,%llu]}}", text_of(tensor).c_str(),
                                  bf16 ? "BF16" : "F32", values.size(), static_cast<unsigned long long>(nbytes));
  const std::uint64_t padded = (header.size() + 7) / 8 * 8;
  std::filesystem::path part = path;
  part += ".part";
  {
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    if (!out) return make_error(Errc::Io, strf("cannot open '%s' for writing", part.string().c_str()));
    std::array<std::uint8_t, 8> length{};
    for (std::size_t i = 0; i < 8; ++i) length[i] = static_cast<std::uint8_t>(padded >> (8 * i));
    out.write(reinterpret_cast<const char*>(length.data()), static_cast<std::streamsize>(length.size()));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    const std::string fill(static_cast<std::size_t>(padded - header.size()), ' ');
    out.write(fill.data(), static_cast<std::streamsize>(fill.size()));
    if (bf16) {
      std::vector<std::uint16_t> halves(std::min<std::size_t>(values.size(), std::size_t{1} << 20));
      for (std::size_t begin = 0; begin < values.size(); begin += halves.size()) {
        const std::size_t count = std::min(halves.size(), values.size() - begin);
        for (std::size_t i = 0; i < count; ++i) halves[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[begin + i]) >> 16);
        out.write(reinterpret_cast<const char*>(halves.data()), static_cast<std::streamsize>(count * 2));
      }
    } else {
      out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(nbytes));
    }
    out.flush();
    if (!out) {
      out.close();
      std::error_code ignored;
      std::filesystem::remove(part, ignored);
      return make_error(Errc::Io, strf("writing '%s' failed", part.string().c_str()));
    }
  }
  std::error_code ec;
  std::filesystem::rename(part, path, ec);
  if (ec) {
    std::error_code ignored;
    std::filesystem::remove(part, ignored);
    return make_error(Errc::Io, strf("cannot move '%s' into place: %s", path.string().c_str(), ec.message().c_str()));
  }
  return {};
}

// Scoped end of a Veda job: the module's per-job state goes however the run ends.
struct SparseJobGuard {
  SparseAttention* sparse{nullptr};
  bool begun{false};
  SparseJobGuard() = default;
  SparseJobGuard(const SparseJobGuard&) = delete;
  SparseJobGuard& operator=(const SparseJobGuard&) = delete;
  ~SparseJobGuard() {
    if (sparse != nullptr && begun) sparse->end_job();
  }
};

// The layout spec of a staged job: what the transformer builds its packed sequence from, and what the sparse module is asked about.
LayoutSpec layout_spec_of(const StagedJob& input, double fps) {
  LayoutSpec spec;
  spec.text_tags = input.text_tags;
  spec.latent_frames = input.latent_frames;
  spec.latent_height = input.latent_height;
  spec.latent_width = input.latent_width;
  spec.audio_latents = input.audio_latents;
  spec.video_time_scale = 24.0 / fps;
  spec.audio_time_offset = 0.0;
  for (const StagedJob::Keyframe& keyframe : input.keyframes) {
    Keyframe entry;
    entry.anchor = keyframe.anchor;
    entry.latent_frames = 1;
    spec.keyframes.push_back(entry);
  }
  for (const StagedJob::ImageRef& ref : input.image_refs) {
    ImageRef entry;
    entry.latent_height = ref.height;
    entry.latent_width = ref.width;
    spec.image_refs.push_back(entry);
  }
  return spec;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------- the attention

Result<AttentionChoice> parse_attention_choice(std::string_view text) {
  if (text.empty() || text == "auto") return AttentionChoice::Auto;
  if (text == "flash") return AttentionChoice::Flash;
  if (text == "veda") return AttentionChoice::Veda;
  if (text == "vsa") return AttentionChoice::Vsa;
  if (text == "sdpa") return AttentionChoice::Dense;
  return make_error(Errc::Unsupported, strf("attention mode '%s' is not one this core runs (auto, flash, veda, vsa or sdpa)", text_of(text).c_str()));
}

const char* attention_choice_name(AttentionChoice choice) noexcept {
  switch (choice) {
    case AttentionChoice::Auto: return "auto";
    case AttentionChoice::Flash: return "flash";
    case AttentionChoice::Veda: return "veda";
    case AttentionChoice::Vsa: return "vsa";
    case AttentionChoice::Dense: return "sdpa";
  }
  return "auto";
}

// -------------------------------------------------------------------------------------------------------------- the sampler

Result<Schedule> make_schedule(std::uint32_t steps, double shift, double audio_shift, double grid_max_t) {
  if (steps == 0) return bad("a sampling schedule needs at least one step");
  if (!std::isfinite(shift) || shift <= 0.0 || !std::isfinite(audio_shift) || audio_shift <= 0.0) {
    return bad(strf("the flow shifts must be finite and positive (video %g, audio %g)", shift, audio_shift));
  }
  if (!std::isfinite(grid_max_t) || grid_max_t <= 0.0 || grid_max_t > 1.0) {
    return bad(strf("the grid's last noise level must be in (0, 1] (got %g)", grid_max_t));
  }
  const std::vector<float> base = linspace_one_to_zero(steps + 1);
  Schedule schedule;
  schedule.video = unique_consecutive(shifted(base, shift));
  schedule.audio = unique_consecutive(shifted(base, audio_shift));
  if (schedule.video.size() != schedule.audio.size()) {
    return bad("The selected H3 flow shift collapses a different number of video and audio schedule points");
  }
  if (grid_max_t != 1.0) {
    // `sigmas * grid_max_t` on a float32 tensor: the python scalar becomes a float32 operand, one rounding per value.
    const float scale = static_cast<float>(grid_max_t);
    for (float& sigma : schedule.video) sigma = sigma * scale;
    for (float& sigma : schedule.audio) sigma = sigma * scale;
  }
  // Every model call divides by its own sigma: a schedule whose interior reaches 0 (a shift small enough to underflow) is no schedule.
  for (std::size_t i = 0; i + 1 < schedule.video.size(); ++i) {
    if (!(schedule.video[i] > 0.0F) || !(schedule.audio[i] > 0.0F) || !(std::fabs(schedule.video[i]) <= kFloatMax) ||
        !(std::fabs(schedule.audio[i]) <= kFloatMax)) {
      return bad(strf("the flow schedule has a point that is not a positive finite number before its end (step %zu)", i));
    }
  }
  return schedule;
}

void scale_initial_noise(std::span<float> noise, double grid_max_t) noexcept {
  if (grid_max_t == 1.0) return;
  const float scale = static_cast<float>(grid_max_t);
  for (float& value : noise) value = value * scale;
}

double attention_tau(double tau_start, std::uint32_t step, std::uint32_t steps) noexcept {
  const std::uint32_t denominator = steps > 1 ? steps - 1 : 1;
  return tau_start + (kAttentionTauEnd - tau_start) * static_cast<double>(step) / static_cast<double>(denominator);
}

double resolve_tau_start(float attention_sparsity) noexcept {
  return attention_sparsity == 0.0F ? kAttentionTauStart : static_cast<double>(attention_sparsity);
}

void euler_update(std::span<float> x, std::span<const float> velocity, float sigma, float sigma_next) {
  const float ratio = sigma_next / sigma;
  const float alpha = 1.0F - ratio;
  const std::size_t n = std::min(x.size(), velocity.size());
  for (std::size_t i = 0; i < n; ++i) {
    const float denoised = velocity[i] * sigma + x[i];
    const float kept = x[i] * ratio;
    x[i] = kept + denoised * alpha;
  }
}

std::uint32_t video_latent_frames(std::uint32_t frames, std::uint32_t frame_step, std::uint32_t frame_offset) noexcept {
  if (frames == 1) return 1;
  if (frame_step == 0) return 0;
  // normalize_frame_count(max(offset, frames), offset, step): up to the next offset + step * k.
  const std::uint64_t wanted = std::max<std::uint64_t>(frames, frame_offset);
  const std::uint64_t rungs = (wanted - frame_offset + frame_step - 1) / frame_step;
  return static_cast<std::uint32_t>(kBaseLatentFrames + rungs * kLatentFramesPerRung);
}

std::uint32_t video_frames_aligned(std::uint32_t frames, std::uint32_t frame_step, std::uint32_t frame_offset) noexcept {
  if (frames == 1) return 1;
  if (frame_step == 0) return frames;
  const std::uint64_t wanted = std::max<std::uint64_t>(frames, frame_offset);
  const std::uint64_t rungs = (wanted - frame_offset + frame_step - 1) / frame_step;
  return static_cast<std::uint32_t>(frame_offset + rungs * frame_step);
}

std::uint32_t audio_latent_count(std::uint32_t aligned_frames, double fps) noexcept {
  // round(frames / fps * 40) in python (half to even), plus the five-latent tail a video job keeps.
  const double exact = static_cast<double>(aligned_frames) / fps * kAudioLatentRate;
  return static_cast<std::uint32_t>(std::nearbyint(exact)) + kAudioTailLatents;
}

// ---------------------------------------------------------------------------------------------------------------- the staged job

Result<std::vector<float>> keyframe_rows(std::span<const float> latent, std::span<const float> noise, std::uint32_t height,
                                         std::uint32_t width) {
  Result<std::vector<float>> rows = patchify_video(latent, 1, height, width);
  if (!rows) return std::move(rows).take_error();
  Result<std::vector<float>> noise_rows = patchify_video(noise, 1, height, width);
  if (!noise_rows) return std::move(noise_rows).take_error();
  // rows.mul(timestep).add_(noise, alpha = 1.0 - timestep): the python float scalars take the tensor's float32.
  const float timestep = static_cast<float>(kKeyframeTimestep);
  const float alpha = static_cast<float>(1.0 - kKeyframeTimestep);
  std::vector<float>& mixed = *rows;
  const std::vector<float>& draw = *noise_rows;
  for (std::size_t i = 0; i < mixed.size(); ++i) {
    const float scaled = mixed[i] * timestep;
    mixed[i] = scaled + draw[i] * alpha;
  }
  return rows;
}

void generate_h3_latent_noise(std::uint64_t seed,
                              std::uint32_t latent_frames,
                              std::uint32_t latent_height,
                              std::uint32_t latent_width,
                              std::uint32_t audio_latents,
                              std::vector<float>& video_noise,
                              std::vector<float>& audio_noise) {
  const std::size_t video_size = static_cast<std::size_t>(kVideoLatentChannels) * latent_frames * latent_height * latent_width;
  const std::size_t audio_size = static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * audio_latents;
  video_noise.resize(video_size);
  audio_noise.resize(audio_size);

  std::uint64_t rng_state = seed != 0 ? seed : 0x123456789ABCDEF0ULL;
  auto next_u64 = [&rng_state]() -> std::uint64_t {
    rng_state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };

  auto fill_gaussian = [&next_u64](std::span<float> out) {
    bool has_spare = false;
    float spare = 0.0F;
    std::size_t i = 0;
    for (; i < out.size(); i += 2) {
      const double u1 = 1.0 - static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
      const double u2 = static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
      const double radius = std::sqrt(-2.0 * std::log(u1));
      const double angle = 2.0 * 3.14159265358979323846 * u2;
      out[i] = static_cast<float>(radius * std::cos(angle));
      if (i + 1 < out.size()) {
        out[i + 1] = static_cast<float>(radius * std::sin(angle));
      } else {
        spare = static_cast<float>(radius * std::sin(angle));
        has_spare = true;
      }
    }
  };

  fill_gaussian(video_noise);
  fill_gaussian(audio_noise);
}



std::uint64_t count_not_finite(std::span<const float> values) {
  std::uint64_t count = 0;
  for (const float v : values) {
    if (!(std::fabs(v) <= kFloatMax)) ++count;
  }
  return count;
}

// The tape the core made, held to the rules of the staged one (read_staged_job's noise and keyframe section, said of what it made): the grid is a whole number of
// patches, every tensor is as long as the grid says and is finite, and the keyframes are the first picture's and then the last's, each at most once.
Status take_native_tape(const NativeTape& made, StagedJob& job) {
  if (made.latent_frames == 0 || made.latent_frames > 4096 || made.latent_height < kPatchHeight || made.latent_width < kPatchWidth || made.latent_height > 65536 ||
      made.latent_width > 65536) {
    return bad(strf("the core's noise tape grid [%u, %u, %u] is outside what a job can carry", made.latent_frames, made.latent_height, made.latent_width));
  }
  if (made.latent_height % kPatchHeight != 0 || made.latent_width % kPatchWidth != 0) {
    return bad(strf("the core's noise tape is %u x %u latent cells; both extents must be multiples of the patch (%u x %u)", made.latent_height, made.latent_width,
                    kPatchHeight, kPatchWidth));
  }
  const std::uint64_t video_values = std::uint64_t{kVideoLatentChannels} * made.latent_frames * made.latent_height * made.latent_width;
  if (made.video_noise.size() != video_values) {
    return bad(strf("the core's video noise holds %zu values; a [%u, %u, %u, %u] grid has %llu", made.video_noise.size(), kVideoLatentChannels, made.latent_frames,
                    made.latent_height, made.latent_width, static_cast<unsigned long long>(video_values)));
  }
  if (made.audio_latents == 0 || made.audio_latents > (std::uint32_t{1} << 24)) {
    return bad(strf("the core's audio noise names %u latents", made.audio_latents));
  }
  const std::uint64_t audio_values = std::uint64_t{kAudioLatentChannels} * kAudioChannels * made.audio_latents;
  if (made.audio_noise.size() != audio_values) {
    return bad(strf("the core's audio noise holds %zu values; [%u, %u, %u] has %llu", made.audio_noise.size(), kAudioLatentChannels, kAudioChannels, made.audio_latents,
                    static_cast<unsigned long long>(audio_values)));
  }
  if (const std::uint64_t broken = count_not_finite(made.video_noise); broken != 0) {
    return bad(strf("the core's video noise holds %llu value(s) that are not finite (NaN or an infinity)", static_cast<unsigned long long>(broken)));
  }
  if (const std::uint64_t broken = count_not_finite(made.audio_noise); broken != 0) {
    return bad(strf("the core's audio noise holds %llu value(s) that are not finite (NaN or an infinity)", static_cast<unsigned long long>(broken)));
  }
  job.latent_frames = made.latent_frames;
  job.latent_height = made.latent_height;
  job.latent_width = made.latent_width;
  job.audio_latents = made.audio_latents;
  job.video_noise = made.video_noise;
  job.audio_noise = made.audio_noise;

  if (made.keyframes.size() > 2) return bad(strf("the core's tape has %zu keyframes; a job has a first and a last at most", made.keyframes.size()));
  const std::uint64_t frame_values = std::uint64_t{kVideoLatentChannels} * made.latent_height * made.latent_width;
  for (std::size_t i = 0; i < made.keyframes.size(); ++i) {
    const NativeTape::Keyframe& frame = made.keyframes[i];
    const char* role = frame.anchor == Anchor::First ? "first frame" : "end frame";
    if (frame.anchor != Anchor::First && frame.anchor != Anchor::Last) {
      return bad("the core's tape has a keyframe that is neither the first nor the last (this route holds those two)");
    }
    if (i > 0 && !(made.keyframes[0].anchor == Anchor::First && frame.anchor == Anchor::Last)) {
      return bad("the core's tape lists its keyframes first and then last, each at most once");
    }
    if (frame.latent.size() != frame_values || frame.noise.size() != frame_values) {
      return bad(strf("the core's %s holds %zu latent and %zu noise values; the target's grid is [%u, 1, %u, %u], %llu each", role, frame.latent.size(), frame.noise.size(),
                      kVideoLatentChannels, made.latent_height, made.latent_width, static_cast<unsigned long long>(frame_values)));
    }
    if (const std::uint64_t broken = count_not_finite(frame.latent) + count_not_finite(frame.noise); broken != 0) {
      return bad(strf("the core's %s holds %llu value(s) that are not finite (NaN or an infinity)", role, static_cast<unsigned long long>(broken)));
    }
    Result<std::vector<float>> rows = keyframe_rows(frame.latent, frame.noise, made.latent_height, made.latent_width);
    if (!rows) return std::move(rows).take_error();
    StagedJob::Keyframe keyframe;
    keyframe.anchor = frame.anchor;
    keyframe.rows = std::move(rows).value();
    job.keyframes.push_back(std::move(keyframe));
  }
  return {};
}


Result<StagedJob> read_staged_job(const StagedFiles& files, std::uint32_t text_dim, const NativeText* native_text, const NativeTape* native_tape) {
  StagedJob job;
  job.text_dim = text_dim;

  // ---- text
  if (native_text != nullptr) {
    // the core's own encoder made it: the same rules as the staged pair, said of what it made
    const NativeText& made = *native_text;
    if (made.tokens == 0 || made.tokens > kMaxTextTokens) {
      return bad(strf("the core's text names %u tokens (a job has 1 to %llu)", made.tokens, static_cast<unsigned long long>(kMaxTextTokens)));
    }
    if (made.states.size() != static_cast<std::size_t>(made.tokens) * text_dim) {
      return bad(strf("the core's text holds %zu values for %u tokens; the model's condition projection takes %u per token", made.states.size(),
                      made.tokens, text_dim));
    }
    std::uint64_t non_finite = 0;
    for (const float v : made.states) {
      if (!(std::fabs(v) <= kFloatMax)) ++non_finite;
    }
    if (non_finite != 0) {
      return bad(strf("the core's text holds %llu value(s) that are not finite (NaN or an infinity)", static_cast<unsigned long long>(non_finite)));
    }
    if (!made.tags.empty() && made.tags.size() != made.tokens) {
      return bad(strf("the core's text has %zu tags for %u tokens", made.tags.size(), made.tokens));
    }
    for (const std::uint8_t tag : made.tags) {
      if (tag > 2) return bad(strf("the core's text has a tag %u; the tags are 0 (video), 1 (text) or 2 (audio)", static_cast<unsigned>(tag)));
    }
    job.text_tokens = made.tokens;
    job.text_states = made.states;
    job.text_tags = made.tags.empty() ? std::vector<std::uint8_t>(made.tokens, 1) : made.tags;
  } else {
    Result<FloatTensor> text = read_float_tensor(files.text_hidden_states, kTextTensor, "text hidden states");
    if (!text) return std::move(text).take_error();
    Result<std::vector<std::uint64_t>> text_dims = unbatched(*text, 2, "text hidden states");
    if (!text_dims) return std::move(text_dims).take_error();
    if ((*text_dims)[1] != text_dim) {
      return bad(strf("the staged text hidden states are %llu wide; the model's condition projection takes %u",
                      static_cast<unsigned long long>((*text_dims)[1]), text_dim));
    }
    if ((*text_dims)[0] == 0 || (*text_dims)[0] > kMaxTextTokens) {
      return bad(strf("the staged text names %llu tokens", static_cast<unsigned long long>((*text_dims)[0])));
    }
    job.text_tokens = static_cast<std::uint32_t>((*text_dims)[0]);
    job.text_states = std::move(text->values);

    Result<std::vector<std::uint8_t>> tags = read_tags(files.text_token_tags, job.text_tokens);
    if (!tags) return std::move(tags).take_error();
    job.text_tags = std::move(tags).value();
  }

  // ---- the noise tape and the keyframes, when the core made them (the picture stage): the same rules, said of what it made, and no file is read
  if (native_tape != nullptr) {
    Status taken = take_native_tape(*native_tape, job);
    if (!taken.ok()) return std::move(taken).take_error();
    return job;
  }

  // ---- the noise tape (staged files if provided, otherwise left for native core generator)
  if (!files.video_noise.empty()) {
    Result<FloatTensor> video = read_float_tensor(files.video_noise, kVideoNoiseTensor, "video noise");
    if (!video) return std::move(video).take_error();
    Result<std::vector<std::uint64_t>> video_dims = unbatched(*video, 4, "video noise");
    if (!video_dims) return std::move(video_dims).take_error();
    const std::vector<std::uint64_t>& vd = *video_dims;
    if (vd[0] != kVideoLatentChannels) {
      return bad(strf("the staged video noise has %llu channels; the video latent has %u", static_cast<unsigned long long>(vd[0]),
                      kVideoLatentChannels));
    }
    if (vd[1] == 0 || vd[1] > 4096 || vd[2] < kPatchHeight || vd[3] < kPatchWidth || vd[2] > 65536 || vd[3] > 65536) {
      return bad(strf("the staged video noise grid %s is outside what a job can carry", shape_text(vd).c_str()));
    }
    if (vd[2] % kPatchHeight != 0 || vd[3] % kPatchWidth != 0) {
      return bad(strf("the staged video noise is %llu x %llu latent cells; both extents must be multiples of the patch (%u x %u)",
                      static_cast<unsigned long long>(vd[2]), static_cast<unsigned long long>(vd[3]), kPatchHeight, kPatchWidth));
    }
    job.latent_frames = static_cast<std::uint32_t>(vd[1]);
    job.latent_height = static_cast<std::uint32_t>(vd[2]);
    job.latent_width = static_cast<std::uint32_t>(vd[3]);
    job.video_noise = std::move(video->values);
  }

  if (!files.audio_noise.empty()) {
    Result<FloatTensor> audio = read_float_tensor(files.audio_noise, kAudioNoiseTensor, "audio noise");
    if (!audio) return std::move(audio).take_error();
    Result<std::vector<std::uint64_t>> audio_dims = unbatched(*audio, 3, "audio noise");
    if (!audio_dims) return std::move(audio_dims).take_error();
    const std::vector<std::uint64_t>& ad = *audio_dims;
    if (ad[0] != kAudioLatentChannels || ad[1] != kAudioChannels) {
      return bad(strf("the staged audio noise has shape %s; the audio latent is [%u, %u, latents]", shape_text(ad).c_str(),
                      kAudioLatentChannels, kAudioChannels));
    }
    if (ad[2] == 0 || ad[2] > (std::uint64_t{1} << 24)) {
      return bad(strf("the staged audio noise names %llu latents", static_cast<unsigned long long>(ad[2])));
    }
    job.audio_latents = static_cast<std::uint32_t>(ad[2]);
    job.audio_noise = std::move(audio->values);
  }

  // ---- the keyframes: a latent and the noise draw that blends into it
  struct Source {
    const std::filesystem::path* path;
    Anchor anchor;
    const char* role;
  };
  const std::array<Source, 2> sources{Source{&files.first_frame_latent, Anchor::First, "first frame"},
                                      Source{&files.end_frame_latent, Anchor::Last, "end frame"}};
  for (const Source& source : sources) {
    if (source.path->empty()) continue;
    const std::string latent_role = strf("%s latent", source.role);
    const std::string noise_role = strf("%s noise draw", source.role);
    Result<FloatTensor> latent = read_float_tensor(*source.path, kKeyframeLatentTensor, latent_role.c_str());
    if (!latent) return std::move(latent).take_error();
    Result<FloatTensor> noise = read_float_tensor(*source.path, kKeyframeNoiseTensor, noise_role.c_str());
    if (!noise) {
      Error error = std::move(noise).take_error();
      if (error.code == Errc::NotFound) {
        error.message += "; this route has no random generator of its own, so the keyframe's noise draw must be staged";
      }
      return error;
    }
    for (const FloatTensor* tensor : {&*latent, &*noise}) {
      Result<std::vector<std::uint64_t>> dims = unbatched(*tensor, 4, "keyframe tensor");
      if (!dims) return std::move(dims).take_error();
      const std::vector<std::uint64_t>& d = *dims;
      if (d[0] != kVideoLatentChannels || d[1] != 1 || d[2] != job.latent_height || d[3] != job.latent_width) {
        return bad(strf("the staged %s has shape %s; the target's grid is [%u, 1, %u, %u]", source.role, shape_text(tensor->shape).c_str(),
                        kVideoLatentChannels, job.latent_height, job.latent_width));
      }
    }
    Result<std::vector<float>> rows = keyframe_rows(latent->values, noise->values, job.latent_height, job.latent_width);
    if (!rows) return std::move(rows).take_error();
    StagedJob::Keyframe keyframe;
    keyframe.anchor = source.anchor;
    keyframe.rows = std::move(rows).value();
    job.keyframes.push_back(std::move(keyframe));
  }

  // ---- reference images: up to 9 reference images in FastH3 Omni (Z-831). With the core's own picture
  // stage (Z-845 IPC 1.9) the latents and their noise draws are in the in-memory tape instead of files.
  for (std::size_t i = 0; i < files.image_refs.size(); ++i) {
    const std::filesystem::path& ref_path = files.image_refs[i];
    if (ref_path.empty()) continue;
    const std::string latent_role = strf("reference image %zu latent", i);
    Result<FloatTensor> latent = read_float_tensor(ref_path, kKeyframeLatentTensor, latent_role.c_str());
    if (!latent) return std::move(latent).take_error();
    Result<std::vector<std::uint64_t>> dims = unbatched(*latent, 4, latent_role.c_str());
    if (!dims) return std::move(dims).take_error();
    const std::vector<std::uint64_t>& d = *dims;
    if (d[0] != kVideoLatentChannels || d[1] != 1 || d[2] < kPatchHeight || d[3] < kPatchWidth ||
        d[2] % kPatchHeight != 0 || d[3] % kPatchWidth != 0) {
      return bad(strf("the staged %s has shape %s; extents must be multiples of %u x %u", latent_role.c_str(),
                      shape_text(latent->shape).c_str(), kPatchHeight, kPatchWidth));
    }
    const std::uint32_t ref_h = static_cast<std::uint32_t>(d[2]);
    const std::uint32_t ref_w = static_cast<std::uint32_t>(d[3]);

    Result<FloatTensor> noise = read_float_tensor(ref_path, kKeyframeNoiseTensor, "reference noise draw");
    std::vector<float> noise_values;
    if (noise) {
      noise_values = std::move(noise->values);
    } else {
      const std::size_t noise_count = static_cast<std::size_t>(kVideoLatentChannels) * ref_h * ref_w;
      noise_values.resize(noise_count);
      std::uint64_t rng = 0x517cc1b727220a95ULL + 0x6a09e667f3bcc908ULL * i;
      auto next_u64 = [&rng]() -> std::uint64_t {
        rng += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
      };
      for (std::size_t j = 0; j < noise_count; j += 2) {
        const double u1 = 1.0 - static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
        const double u2 = static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * 3.14159265358979323846 * u2;
        noise_values[j] = static_cast<float>(radius * std::cos(angle));
        if (j + 1 < noise_count) noise_values[j + 1] = static_cast<float>(radius * std::sin(angle));
      }
    }
    Result<std::vector<float>> rows = keyframe_rows(latent->values, noise_values, ref_h, ref_w);
    if (!rows) return std::move(rows).take_error();
    StagedJob::ImageRef ref_entry;
    ref_entry.height = ref_h;
    ref_entry.width = ref_w;
    ref_entry.rows = std::move(rows).value();
    job.image_refs.push_back(std::move(ref_entry));
  }
  if (native_tape != nullptr) {
    for (const NativeTape::Keyframe& ref : native_tape->image_refs) {
      const std::size_t ref_values = static_cast<std::size_t>(kVideoLatentChannels) * ref.latent_height * ref.latent_width;
      if (ref.latent.size() != ref_values || ref.noise.size() != ref_values) {
        return bad("a core-drawn reference picture does not fill its latent grid");
      }
      Result<std::vector<float>> rows = keyframe_rows(ref.latent, ref.noise, ref.latent_height, ref.latent_width);
      if (!rows) return std::move(rows).take_error();
      StagedJob::ImageRef entry;
      entry.height = ref.latent_height;
      entry.width = ref.latent_width;
      entry.rows = std::move(rows).value();
      job.image_refs.push_back(std::move(entry));
    }
  }
  return job;
}

// A native-only caller has already encoded the text and drawn its own noise. Check the in-memory job just as thoroughly as the staged
// one before any device work: no file I/O, but the same dimensions, token tags and finite values are still a contract of the runner.
Result<StagedJob> check_native_job(const StagedJob& supplied, std::uint32_t text_dim) {
  StagedJob in = supplied;
  in.text_dim = text_dim;
  if (in.text_tokens == 0 || in.text_tokens > kMaxTextTokens) return bad("the native text names no tokens, or too many");
  if (in.text_states.size() != static_cast<std::size_t>(in.text_tokens) * text_dim) {
    return bad("the native text states do not fill [tokens, text_dim]");
  }
  if (in.text_tags.size() != in.text_tokens) return bad("the native text tags are not one per token");
  for (const std::uint8_t tag : in.text_tags) {
    if (tag > 2) return bad("a native text tag is not 0 (video), 1 (text) or 2 (audio)");
  }
  for (const float value : in.text_states) {
    if (!(std::fabs(value) <= kFloatMax)) return bad("the native text states contain a value that is not finite");
  }
  if (in.latent_frames == 0 || in.latent_height == 0 || in.latent_width == 0) {
    return bad("the native noise tape needs latent frames and a latent grid");
  }
  if (in.latent_height % kPatchHeight != 0 || in.latent_width % kPatchWidth != 0) {
    return bad("the native latent grid is not a multiple of the H3 patch");
  }
  const std::size_t video_count = static_cast<std::size_t>(kVideoLatentChannels) * in.latent_frames * in.latent_height * in.latent_width;
  if (in.video_noise.size() != video_count) return bad("the native video noise does not fill [24, frames, height, width]");
  for (const float value : in.video_noise) {
    if (!(std::fabs(value) <= kFloatMax)) return bad("the native video noise contains a value that is not finite");
  }
  const std::size_t audio_count = static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * in.audio_latents;
  if (in.audio_noise.size() != audio_count) return bad("the native audio noise does not fill [32, 2, latents]");
  for (const float value : in.audio_noise) {
    if (!(std::fabs(value) <= kFloatMax)) return bad("the native audio noise contains a value that is not finite");
  }
  return in;
}

// A pinned ladder (P-H3 Image) is already exact float32; only the sampler's preconditions are checked here.
Result<Schedule> check_explicit_schedule(const Schedule& supplied) {
  if (supplied.video.size() < 2 || supplied.video.size() != supplied.audio.size()) {
    return bad("an explicit H3 schedule needs equal video and audio ladders of at least two points");
  }
  if (supplied.video.back() != 0.0F || supplied.audio.back() != 0.0F) return bad("an explicit H3 schedule must end at zero");
  for (std::size_t i = 0; i + 1 < supplied.video.size(); ++i) {
    if (!(supplied.video[i] > supplied.video[i + 1]) || !(supplied.audio[i] > supplied.audio[i + 1]) ||
        !(supplied.video[i] > 0.0F) || !(supplied.audio[i] > 0.0F) ||
        !(std::fabs(supplied.video[i]) <= kFloatMax) || !(std::fabs(supplied.audio[i]) <= kFloatMax)) {
      return bad(strf("an explicit H3 schedule is not descending and positive at point %zu", i));
    }
  }
  return supplied;
}

// -------------------------------------------------------------------------------------------------------------------- the runner

struct H3PipelineRunner::Owned {
  SafetensorsFile file;
  CheckpointTransformerWeights weights;
  explicit Owned(SafetensorsFile opened) : file(std::move(opened)), weights(file) {}
};

H3PipelineRunner::H3PipelineRunner(host::Context& context, const TransformerDims& dims, TransformerWeights& weights,
                                   SparseAttentionFactory sparse, BlockOptions block)
    : H3PipelineRunner(context, dims, &weights, nullptr, std::move(sparse), std::move(block)) {}

H3PipelineRunner::H3PipelineRunner(host::Context& context, const TransformerDims& dims, TransformerWeights* weights,
                                   std::unique_ptr<Owned> owned, SparseAttentionFactory sparse, BlockOptions block)
    : context_(&context),
      dims_(dims),
      weights_(weights),
      owned_(std::move(owned)),
      sparse_(std::move(sparse)),
      block_(std::move(block)) {}

H3PipelineRunner::H3PipelineRunner(H3PipelineRunner&&) noexcept = default;
H3PipelineRunner::~H3PipelineRunner() = default;

Result<H3PipelineRunner> H3PipelineRunner::from_checkpoint(host::Context& context, const TransformerDims& dims,
                                                           const std::filesystem::path& transformer, SparseAttentionFactory sparse,
                                                           BlockOptions block) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(transformer);
  if (!opened) return with_context(std::move(opened).take_error(), strf("transformer checkpoint '%s'", transformer.string().c_str()));
  auto owned = std::make_unique<Owned>(std::move(opened).value());
  TransformerWeights* weights = &owned->weights;
  H3PipelineRunner runner(context, dims, weights, std::move(owned), std::move(sparse), std::move(block));
  runner.transformer_path_ = transformer;  // Z-819 O1: the next run re-opens the mapping from here
  return runner;
}

bool H3PipelineRunner::has_sparse_attention() const noexcept { return static_cast<bool>(sparse_); }

Result<PipelineResult> H3PipelineRunner::run(const PipelineJob& job, const PipelineCallbacks& caller) {
  const Clock::time_point begun = Clock::now();
  PollGauge gauge;
  PipelineCallbacks callbacks = caller;
  if (gauge.active()) gauge.watch(callbacks);
  PipelineResult result;
  const auto phase = [&callbacks](const char* name) {
    if (callbacks.phase) callbacks.phase(name);
  };
  const auto is_cancelled = [&callbacks](const char* site) {
    current_poll_site = site;
    return callbacks.cancelled && callbacks.cancelled();
  };
  const auto cancel_error = [] { return make_error(Errc::Cancelled, "the job was cancelled"); };
  double vram_peak_mb = 0.0;
  const auto sample_vram = [&] {
    Result<host::DeviceInfo> info = context_->info();
    if (info && info->total_memory_bytes > 0) {
      const std::uint64_t used = info->total_memory_bytes - std::min(info->free_memory_bytes, info->total_memory_bytes);
      const double mb = static_cast<double>(used) / (1024.0 * 1024.0);
      vram_peak_mb = std::max(vram_peak_mb, mb);
      if (callbacks.vram) callbacks.vram(mb);
    }
  };

  // Z-819 O1 (Ruling 921): the previous run dropped the transformer's mapped view at its denoise -> export boundary; this run
  // re-opens it from the same checkpoint (a run pays the mapping, not the model load, and the staged text cache holds the text side).
  if (!owned_ && transformer_path_ && !transformer_path_->empty()) {
    Result<SafetensorsFile> reopened = SafetensorsFile::open(*transformer_path_);
    if (!reopened)
      return with_context(std::move(reopened).take_error(), strf("transformer checkpoint '%s'", transformer_path_->string().c_str()));
    owned_ = std::make_unique<Owned>(std::move(reopened).value());
    weights_ = &owned_->weights;
  }

  // ---- the job against this runner, before anything is read or created
  if (weights_ == nullptr) return make_error(Errc::Internal, "the pipeline runner has no weight source");
  if (job.steps == 0 && !job.native_schedule) return bad("the job asks for no sampling steps");
  if (!std::isfinite(job.fps) || job.fps <= 0.0) return bad("the job's frame rate must be finite and positive");
  if (!std::isfinite(job.grid_max_t) || !(job.grid_max_t > 0.0 && job.grid_max_t <= 1.0)) {
    return bad(strf("grid_max_t must be a number above 0 and at most 1, not %g", job.grid_max_t));
  }
  // A model with PDD heads (FastH3) runs the trained contract: its heads were distilled for one number of sampler steps, and the engine
  // refuses every other count rather than run the heads on a grid they were not trained on. An explicit plan table the caller brings
  // owns the contract instead: it names the head every one of ITS steps fuses (an img2img run of the ladder's tail), so the count
  // check applies only to a job without one.
  if (dims_.pdd_steps > 0) {
    if (dims_.pdd_sampler_steps == 0) {
      return make_error(Errc::Internal, "the model has PDD heads but its dimensions do not say how many sampler steps they were distilled for");
    }
    const bool caller_plans = job.native_pdd_plans.has_value() && job.native_pdd_plans->size() == job.steps;
    if (job.steps != dims_.pdd_sampler_steps && !caller_plans) {
      return bad(strf("this model's PDD heads were distilled for exactly %u sampler steps with the Euler solver; the job asks for %u",
                      dims_.pdd_sampler_steps, job.steps));
    }
  }
  if (job.activation != DType::F32 && job.activation != DType::BF16) {
    return bad(strf("the activation type must be float32 or bfloat16, not %s", dtype_name(job.activation)));
  }
  if (!std::isfinite(job.attention_sparsity) || job.attention_sparsity < 0.0F || job.attention_sparsity > 1.0F) {
    return bad(strf("attention_sparsity must be 0 (the trained schedule) or a fraction up to 1, not %g",
                    static_cast<double>(job.attention_sparsity)));
  }

  // The attention that will run. Auto is the sparse module when this runner has one and the clip's grid gives its budget enough tiles
  // (decided below, once the staged job says what the grid is), flash otherwise; the others are what they say, and one this build cannot
  // run ends the job by name rather than answering with another's output.
  // The sparse module a model has is decided by the model: blocks that carry the trained VSA gate layer (FastH3 Omni) are the VSA's, every
  // other model's is Veda's, and the factory the caller gave is the one for that family. The other name is refused for the model.
  const AttentionChoice sparse_choice = dims_.attention_gate ? AttentionChoice::Vsa : AttentionChoice::Veda;
  AttentionChoice choice = job.attention;
  const bool automatic = choice == AttentionChoice::Auto;
  if (automatic) {
    choice = has_sparse_attention() ? sparse_choice : AttentionChoice::Flash;
    if (choice == AttentionChoice::Flash) result.attention_note = "this build has no sparse attention module";
  }
  const bool sparse_asked = choice == AttentionChoice::Veda || choice == AttentionChoice::Vsa;
  if (sparse_asked && !has_sparse_attention()) {
    return make_error(Errc::Unsupported,
                      strf("attention '%s' was asked for and this build has no sparse attention module; ask for 'flash' or 'sdpa' or "
                           "install the module (there is no silent fallback)",
                           attention_choice_name(choice)));
  }
  if (sparse_asked && choice != sparse_choice) {
    return make_error(Errc::Unsupported,
                      choice == AttentionChoice::Vsa
                          ? "attention 'vsa' is FastH3 Omni's: this model has no VSA gate layer (attn.gate_proj); ask for 'veda', 'flash' or 'sdpa'"
                          : "attention 'veda' is the FL2VA family's predictor-selected attention: this model's sparse attention is VSA (it carries "
                            "the attn.gate_proj layer); ask for 'vsa', 'flash' or 'sdpa'");
  }
  if (choice == AttentionChoice::Flash && job.activation != DType::BF16) {
    return make_error(Errc::Unsupported, "attention 'flash' runs on bfloat16 activations; this job asked for float32 (use 'sdpa')");
  }

  // ---- the staged inputs, all of them, before the first byte reaches a device
  const Clock::time_point staged_begun = Clock::now();
  Result<StagedJob> staged = job.native_input ? check_native_job(*job.native_input, dims_.text_dim)
                                               : read_staged_job(job.staged, dims_.text_dim, job.text ? &*job.text : nullptr,
                                                                 job.tape ? &*job.tape : nullptr);
  if (!staged) return std::move(staged).take_error();
  StagedJob& input = *staged;
  if (job.height != 0 || job.width != 0) {
    const std::uint32_t snap = job.size_snap == 0 ? 1 : job.size_snap;
    const std::uint32_t want_h = (job.height + snap - 1) / snap;
    const std::uint32_t want_w = (job.width + snap - 1) / snap;
    if (input.latent_height == 0 && job.height != 0) input.latent_height = want_h;
    if (input.latent_width == 0 && job.width != 0) input.latent_width = want_w;
    if ((job.height != 0 && input.latent_height != want_h) || (job.width != 0 && input.latent_width != want_w)) {
      return bad(strf("the staged noise tape is a %u x %u latent grid; a %u x %u job on a %u pixel grid has %u x %u", input.latent_height,
                      input.latent_width, job.height, job.width, snap, want_h, want_w));
    }
  }
  if (job.frames != 0) {
    const std::uint32_t want_t = video_latent_frames(job.frames, job.frame_step, job.frame_offset);
    if (input.latent_frames == 0) input.latent_frames = want_t;
    if (input.latent_frames != want_t) {
      return bad(strf("the staged noise tape has %u latent frames; a %u frame job has %u", input.latent_frames, job.frames, want_t));
    }
    const std::uint32_t want_audio = audio_latent_count(video_frames_aligned(job.frames, job.frame_step, job.frame_offset), job.fps);
    if (input.audio_latents == 0) input.audio_latents = want_audio;
    if (input.audio_latents != want_audio) {
      return bad(strf("the staged audio noise has %u latents; a %u frame job at %g fps has %u", input.audio_latents, job.frames, job.fps,
                      want_audio));
    }
  }

  // Synthesize native latent noise if tape was not staged (Z-690)
  if (input.video_noise.empty() || (input.audio_latents != 0 && input.audio_noise.empty())) {
    if (input.latent_frames == 0 || input.latent_height == 0 || input.latent_width == 0 ||
        (input.audio_latents != 0 && input.audio_noise.empty() && job.frames == 0)) {
      return bad("native noise tape requires job geometry (frames, height, width, fps) when noise is not staged");
    }
    std::vector<float> v_noise, a_noise;
    generate_h3_latent_noise(static_cast<std::uint64_t>(job.seed),
                             input.latent_frames, input.latent_height, input.latent_width,
                             input.audio_latents, v_noise, a_noise);
    if (input.video_noise.empty()) input.video_noise = std::move(v_noise);
    if (input.audio_noise.empty()) input.audio_noise = std::move(a_noise);
  }
  Result<Schedule> schedule = job.native_schedule ? check_explicit_schedule(*job.native_schedule)
                                                  : make_schedule(job.steps, job.shift, job.audio_shift, job.grid_max_t);
  if (!schedule) return std::move(schedule).take_error();
  const std::uint32_t steps = schedule->steps();
  // The PDD plan of each step and stream: the share of the step's sigma interval that each fine interval of the heads' grid covers, made
  // from the schedule the sampler holds (scaled to grid_max_t), as the engine's pipeline makes them for the model's set_plan.
  std::vector<std::vector<double>> plans_video, plans_audio;
  if (dims_.pdd_steps > 0) {
    if (job.native_pdd_plans) {
      // the caller's plan table owns the PDD contract for the steps it runs (an img2img run of the ladder's tail)
      if (job.native_pdd_plans->size() != steps) return bad(strf("the explicit PDD plans do not match the schedule's step count (%zu plans, %u steps)", job.native_pdd_plans->size(), steps));
      plans_video = *job.native_pdd_plans;
      if (dims_.has_audio) plans_audio = *job.native_pdd_plans;
    } else {
      if (steps != dims_.pdd_sampler_steps) {
        return bad(strf("the shift pair collapses the schedule to %u steps; this model's PDD heads were distilled for exactly %u", steps,
                        dims_.pdd_sampler_steps));
      }
      Result<std::vector<std::vector<double>>> video_plans =
          pdd_sampling_plans_for_sigmas(schedule->video, job.shift, dims_.pdd_steps, job.grid_max_t);
      if (!video_plans) return with_context(std::move(video_plans).take_error(), "the video PDD plans");
      plans_video = std::move(video_plans).value();
      if (dims_.has_audio) {
        Result<std::vector<std::vector<double>>> audio_plans =
            pdd_sampling_plans_for_sigmas(schedule->audio, job.audio_shift, dims_.pdd_steps, job.grid_max_t);
        if (!audio_plans) return with_context(std::move(audio_plans).take_error(), "the audio PDD plans");
        plans_audio = std::move(audio_plans).value();
      }
    }
    result.pdd_plans = steps;
  }
  result.grid_max_t = job.grid_max_t;

  // Auto and a sparse module: the grid decides. A module's budget is a share of the clip's own tiles, so a short clip leaves it too few
  // to keep what the dense attention would have looked at (a 1 s clip keeps under two key tiles per query tile); the module says so
  // from the layouts the transformer will build, and Auto then runs flash. The question is asked of a module that has not begun a job,
  // and the one that is asked is the job's own when it serves.
  std::unique_ptr<SparseAttention> sparse;
  if (automatic && sparse_asked) {
    const LayoutSpec spec = layout_spec_of(input, job.fps);
    Result<PackedLayout> packed = build_packed_layout(spec);
    if (packed) {  // a layout the transformer refuses is its error to report, not the advice's
      Result<std::unique_ptr<SparseAttention>> asked = sparse_(*context_);
      if (!asked) return std::move(asked).take_error();
      sparse = std::move(asked).value();
      if (!sparse) return make_error(Errc::Internal, "the sparse attention factory returned no module");
      const SparseAdvice advice = sparse->advise(*packed, build_veda_layout(spec, *packed));
      result.attention_budget_tiles = advice.budget_tiles;
      if (!advice.serves) {
        sparse.reset();
        choice = job.activation == DType::BF16 ? AttentionChoice::Flash : AttentionChoice::Dense;
        result.attention_note = advice.reason;
      }
    }
  }
  if (choice == AttentionChoice::Flash && job.activation != DType::BF16) {
    return make_error(Errc::Unsupported, "attention 'flash' runs on bfloat16 activations; this job asked for float32 (use 'sdpa')");
  }
  const double staged_read_ms = ms_between(staged_begun, Clock::now());

  std::filesystem::path out_dir = job.output_dir;
  if (out_dir.empty() && job.tape) return bad("a job whose noise tape the core made has no staged file to name a place for its latents: name the output directory");
  if (out_dir.empty()) out_dir = job.text ? job.staged.video_noise.parent_path() : job.staged.text_hidden_states.parent_path();
  if (out_dir.empty()) out_dir = ".";
  if (job.export_latents) {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) return make_error(Errc::Io, strf("cannot create the output directory '%s': %s", out_dir.string().c_str(), ec.message().c_str()));
  }

  result.attention = choice;
  result.steps = steps;
  result.text_tokens = input.text_tokens;
  result.latent_frames = input.latent_frames;
  result.latent_height = input.latent_height;
  result.latent_width = input.latent_width;
  result.audio_latents = input.audio_latents;
  result.keyframes = static_cast<std::uint32_t>(input.keyframes.size());
  sample_vram();

  // ---- cold load: the attention module, then the transformer's resident layers and its streaming block
  phase("cold_load");
  const Clock::time_point cold_begun = Clock::now();
  SparseJobGuard sparse_job;
  TransformerOptions options;
  options.block = block_;
  if (options.block.q6k_cache_reserve_bytes == 0) {
    std::uint64_t desktop_bytes = options.block.desktop_bytes;
    if (desktop_bytes == 0) {
      if (const char* dt = std::getenv("ZETHUS_DESKTOP_MB"); dt != nullptr && *dt != '\0') {
        desktop_bytes = std::strtoull(dt, nullptr, 10) << 20;
      }
    }
    const std::uint64_t nv = static_cast<std::uint64_t>(input.latent_frames) *
                             (input.latent_height / kPatchHeight) *
                             (input.latent_width / kPatchWidth);
    const std::uint64_t na = static_cast<std::uint64_t>(input.audio_latents) * kAudioChannels;
    const Result<PackedLayout> packed = build_packed_layout(layout_spec_of(input, job.fps));
    const std::uint64_t T = packed ? static_cast<std::uint64_t>(packed->tokens) : (nv + na + input.text_tokens);
    const std::uint64_t D = dims_.block.hidden;
    const std::uint64_t in = dims_.block.inner();
    const std::uint64_t F = dims_.block.ffn;
    const std::uint64_t act_b = dtype_size(job.activation);
    const std::uint64_t widen_b = job.activation != DType::F32 ? sizeof(float) : 0ULL;
    // Block 0 reload() locks q6k_cache_budget_bytes() inside Qkv before the remaining linears,
    // standby buffers, j.hidden, H3Block::scratch, attention scratch, and embed/final_layer slots are allocated.
    const std::uint64_t hidden_bytes = T * D * act_b;
    const std::uint64_t block_weights_and_standby =
        D * in + 2 * F * D + D * F + (dims_.attention_gate ? in * D : 0) + (std::uint64_t{256} << 20);
    const std::uint64_t block_scratch_bytes =
        (2 * D + 5 * in + F) * T * act_b +
        std::max(T * F * act_b, T * F + std::min<std::uint64_t>(T, 4096) * F * sizeof(float) * 2);
    std::uint64_t attn_scratch_bytes = 0;
    if (choice == AttentionChoice::Flash) {
      attn_scratch_bytes = 3 * T * in * act_b;
    } else if (choice == AttentionChoice::Dense) {
      attn_scratch_bytes = 2 * T * in * act_b + (std::uint64_t{256} << 20);
    } else {
      const std::uint64_t padded_rows = ((T + 127) / 128) * 128;
      const std::uint64_t tiled_max =
          std::min<std::uint64_t>(std::uint64_t{256} << 20, dims_.block.heads * padded_rows * dims_.block.head_dim * act_b);
      attn_scratch_bytes = 5 * tiled_max + std::min<std::uint64_t>(std::uint64_t{128} << 20, T * 4096);
    }
    constexpr std::uint64_t kHeadChunkRows = 4096;
    const std::uint64_t nv_chunk = std::min(nv, kHeadChunkRows);
    const std::uint64_t na_chunk = std::min(na, kHeadChunkRows);
    const std::uint64_t final_layer_bytes =
        (nv_chunk + na_chunk) * D * (act_b + widen_b) +
        nv_chunk * D * sizeof(float) +
        nv_chunk * kVideoTokenWidth * sizeof(float);
    const std::uint64_t runtime_reserve =
        hidden_bytes + block_weights_and_standby + block_scratch_bytes + attn_scratch_bytes +
        final_layer_bytes + (std::uint64_t{1536} << 20);
    options.block.q6k_cache_reserve_bytes =
        std::max(ltx25::BlockOptions::kBaseReserveBytes, runtime_reserve) + desktop_bytes;
  }
  // The gateway's resident budget (PipelineJob::resident_budget_mb): the weight cache fills to exactly this, whatever
  // the reserve computed. A video job sends none (0), and its own reserve keeps the cache at its computed size.
  if (job.resident_budget_mb != 0) {
    options.block.q6k_cache_budget_bytes = static_cast<std::uint64_t>(job.resident_budget_mb) << 20;
    // The budgeted weight cache above is what keeps the image families' weights resident: it fills to exactly the
    // gateway's resident_budget_mb and streams what does not fit. The per-block weight sets are a SECOND copy of the
    // checkpoint: make_resident() gives all fifty blocks their own device rows beside the cache, which put the card
    // at 21.9 GB dedicated and pushed 6.3 GB into shared memory at 1024x1024, and the rule-4 guard cancelled the job.
    // A single streaming block reading the budgeted cache is the layout that qualified these families end to end.
    // The sets stay available behind a diagnostic env for a measured attempt to size them; they are never a default.
    const char* sets = std::getenv("ZETHUS_H3_RESIDENT_SETS");
    options.resident_blocks = sets != nullptr && sets[0] == '1';
  }
  options.cancel = callbacks.cancelled;
  options.engine_call_casts = job.engine_call_casts;
  if (!job.tap_dir.empty()) {
    // the diagnostic tap: the first model call's tensors, one file each (with the job's refined text rows, which the job setup reports
    // before the first call). The call counter is moved by the first tensor of a call ("time_embedding"), which comes before any block,
    // so the blocks of the later calls are never downloaded.
    std::error_code made;
    std::filesystem::create_directories(job.tap_dir, made);
    if (made) return make_error(Errc::Io, strf("cannot create the tap directory '%s': %s", job.tap_dir.string().c_str(), made.message().c_str()));
    const auto calls = std::make_shared<std::uint32_t>(0);
    const bool exact_bf16 = job.activation == DType::BF16;
    options.observe = [calls, exact_bf16, dir = job.tap_dir](std::string_view name, std::span<const float> values) -> Status {
      if (name == "time_embedding") ++*calls;
      if (*calls > 1) return {};
      const bool half = exact_bf16 && (name == "hidden" || name.starts_with("block."));
      return write_tap_file(dir / (std::string(name) + ".safetensors"), name, half, values);
    };
    options.observe_block = [calls, blocks = job.tap_blocks](std::uint32_t block) {
      return *calls == 1 && (blocks.empty() || std::find(blocks.begin(), blocks.end(), block) != blocks.end());
    };
  }
  switch (choice) {
    case AttentionChoice::Flash:
      options.attention = Attention::Flash;
      result.kernel = "flash";
      break;
    case AttentionChoice::Dense:
      options.attention = Attention::Dense;
      result.kernel = "sdpa";
      break;
    default: {
      if (!sparse) {  // an explicit 'veda' or 'vsa', or an `auto` whose layout the advice could not build
        Result<std::unique_ptr<SparseAttention>> made = sparse_(*context_);
        if (!made) return std::move(made).take_error();
        sparse = std::move(made).value();
        if (!sparse) return make_error(Errc::Internal, "the sparse attention factory returned no module");
      }
      sparse_job.sparse = sparse.get();
      options.attention = Attention::Provided;
      options.provider = sparse.get();
      result.kernel = sparse->kernel();
      break;
    }
  }
  Result<H3Transformer> created = H3Transformer::create(*context_, dims_, job.activation, *weights_, std::move(options));
  if (!created) return std::move(created).take_error();
  H3Transformer& transformer = *created;
  result.timings.cold_load_ms = ms_between(cold_begun, Clock::now());
  sample_vram();
  if (is_cancelled("pipeline: after the cold load")) return cancel_error();

  // ---- job setup: the packed layout, the keyframe and text embeddings, the token refiner
  phase("text_encode");
  const Clock::time_point setup_begun = Clock::now();
  JobInputs inputs;
  inputs.layout = layout_spec_of(input, job.fps);
  std::vector<float> condition_rows;
  for (const StagedJob::Keyframe& keyframe : input.keyframes) {
    condition_rows.insert(condition_rows.end(), keyframe.rows.begin(), keyframe.rows.end());
  }
  for (const StagedJob::ImageRef& ref : input.image_refs) {
    condition_rows.insert(condition_rows.end(), ref.rows.begin(), ref.rows.end());
  }
  inputs.text_states = input.text_states;
  inputs.condition_rows = condition_rows;
  if (Status s = transformer.begin_job(inputs); !s.ok()) return std::move(s).take_error();
  {
    // The steps are known before the first begins: what depends on them alone (the blocks' AdaLN products, for a model that has the layer) the
    // transformer makes once, in the first step, instead of reading the layer again in every one (TransformerOptions::adaln_ahead).
    std::vector<PlannedStep> planned(steps);
    for (std::uint32_t s = 0; s < steps; ++s) planned[s] = PlannedStep{schedule->video[s], schedule->audio[s]};
    if (Status s = transformer.plan_steps(planned); !s.ok()) return std::move(s).take_error();
  }
  result.packed_tokens = transformer.layout().tokens;
  double tau_start = 0.0;
  if (sparse) {
    sparse_job.begun = true;
    if (Status s = sparse->begin_job(transformer.layout(), transformer.veda_layout()); !s.ok()) return std::move(s).take_error();
    tau_start = resolve_tau_start(job.attention_sparsity);
    result.tau_start = tau_start;
  }
  result.timings.text_encode_ms = staged_read_ms + ms_between(setup_begun, Clock::now());
  sample_vram();
  if (is_cancelled("pipeline: after the job setup")) return cancel_error();

  // ---- denoise: one model call per step, then the Euler update of both streams
  phase("denoise");
  const Clock::time_point denoise_begun = Clock::now();
  std::vector<float> video = std::move(input.video_noise);
  std::vector<float> audio = std::move(input.audio_noise);
  // The staged noise is the unscaled draw. The keyframe rows were mixed from their own noise above, before this scaling, which is the
  // engine's order (_prepare_condition_rows, then video.mul_(grid_max_t) and audio.mul_(grid_max_t)); a grid_max_t of 1 leaves both alone.
  scale_initial_noise(video, job.grid_max_t);
  scale_initial_noise(audio, job.grid_max_t);
  result.step_seconds.reserve(steps);
  host::op_profile_reset();  // a diagnostic (ZETHUS_OP_PROFILE): the table of this job's denoise loop alone
  for (std::uint32_t step = 0; step < steps; ++step) {
    if (is_cancelled("pipeline: before a step")) return cancel_error();
    host::trace_mark("pipe_step", step);
    if (sparse) {
      if (Status s = sparse->begin_step(step, steps, attention_tau(tau_start, step, steps)); !s.ok()) return std::move(s).take_error();
    }
    const Clock::time_point step_begun = Clock::now();
    StepInputs step_inputs;
    step_inputs.video = video;
    step_inputs.audio = audio;
    step_inputs.sigma_video = schedule->video[step];
    step_inputs.sigma_audio = schedule->audio[step];
    if (!plans_video.empty()) {
      step_inputs.plan_video = plans_video[step];
      if (!plans_audio.empty()) step_inputs.plan_audio = plans_audio[step];  // an image-only model has no audio plan
    }
    Result<StepOutputs> out = transformer.forward(step_inputs);
    host::trace_mark("pipe_forward", step);
    if (!out) return std::move(out).take_error();
    if (out->video.size() != video.size() || out->audio.size() != audio.size()) {
      return make_error(Errc::Internal, strf("step %u: the model returned %zu video and %zu audio values for a %zu and %zu value latent",
                                             step + 1, out->video.size(), out->audio.size(), video.size(), audio.size()));
    }
    std::uint64_t non_finite = 0;
    for (const float v : out->video) {
      if (!(std::fabs(v) <= kFloatMax)) ++non_finite;
    }
    for (const float v : out->audio) {
      if (!(std::fabs(v) <= kFloatMax)) ++non_finite;
    }
    if (non_finite != 0) {
      return make_error(Errc::Internal, strf("step %u of %u: the model returned %llu value(s) that are not finite", step + 1, steps,
                                             static_cast<unsigned long long>(non_finite)));
    }
    if (job.velocity_sign < 0.0F) {
      for (float& value : out->video) value = -value;
      for (float& value : out->audio) value = -value;
    }
    euler_update(video, out->video, schedule->video[step], schedule->video[step + 1]);
    euler_update(audio, out->audio, schedule->audio[step], schedule->audio[step + 1]);
    host::trace_mark("pipe_euler", step);
    const double seconds = std::chrono::duration<double>(Clock::now() - step_begun).count();
    result.step_seconds.push_back(seconds);
    result.timings.embed_s += out->timings.embed_s;
    result.timings.decode_s += out->timings.decode_s;
    result.timings.compute_s += out->timings.compute_s;
    result.timings.head_s += out->timings.head_s;
    result.timings.device_decoded_layers += out->timings.device_decoded_layers;
    result.timings.host_decoded_layers += out->timings.host_decoded_layers;
    if (callbacks.step) callbacks.step(step + 1, steps, 1, seconds);
    host::op_profile_flush();  // the table so far, after every step: a cancelled job leaves its steps' profile behind
    host::trace_mark("pipe_step_end", step);
    sample_vram();
    host::trace_mark("pipe_vram", step);
    host::trace_flush();  // ZETHUS_STEP_TRACE: this step's marks, after the step so that writing them is nothing the step waits for
  }
  result.timings.denoise_ms = ms_between(denoise_begun, Clock::now());
  if (sparse) result.attention_report = sparse->report();
  if (is_cancelled("pipeline: after the denoise")) return cancel_error();

  // Z-819 O1 (Ruling 921): the transformer checkpoint's mapped view is not read past the denoise, so the Owned (file and weights)
  // is dropped here, before the export, instead of at the runner's destruction: the decode stages' host allocations never stack with
  // the mapping. The runner is one job's (from_checkpoint per job), so no run follows this one on the same object; a cancel above
  // has already returned with the mapping held and the destructor frees it. A runner over weights the caller owns (the synthetic
  // models, a checkpoint the caller opened) has nothing mapped here and keeps its weight source.
  if (owned_) {
    owned_.reset();
    weights_ = nullptr;  // re-opened from transformer_path_ at the next run
#if defined(_WIN32)
    ::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#endif
  }

  // ---- export: the two latents, where the gateway's post-stage reads them
  phase("export");
  const Clock::time_point export_begun = Clock::now();
  const std::vector<std::uint64_t> video_shape{1, kVideoLatentChannels, input.latent_frames, input.latent_height, input.latent_width};
  const std::vector<std::uint64_t> audio_shape{1, kAudioLatentChannels, kAudioChannels, input.audio_latents};
  if (job.export_latents) {
    Result<LatentFacts> video_facts = write_latent(out_dir / std::string(kVideoLatentFile), kVideoLatentTensor, video_shape, video);
    if (!video_facts) return std::move(video_facts).take_error();
    Result<LatentFacts> audio_facts = write_latent(out_dir / std::string(kAudioLatentFile), kAudioLatentTensor, audio_shape, audio);
    if (!audio_facts) return std::move(audio_facts).take_error();
    result.video = std::move(video_facts).value();
    result.audio = std::move(audio_facts).value();
  } else {
    result.video_latent = std::move(video);
    result.audio_latent = std::move(audio);
  }
  result.timings.export_ms = ms_between(export_begun, Clock::now());
  sample_vram();

  result.timings.total_ms = ms_between(begun, Clock::now());
  result.vram_dedicated_peak_mb = vram_peak_mb;
  phase("end_to_end");
  return result;
}

}  // namespace zethus::h3
