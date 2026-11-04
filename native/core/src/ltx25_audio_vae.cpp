#include "zethus/core/ltx25_audio_vae.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <utility>

#include "ltx25_vae_kit.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::kVaeMaxElements;
using detail::sat_mul;
using detail::seconds_since;

constexpr std::size_t kSlots = detail::VaeKit::kSlots;
constexpr const char* kPollSite = "inside the audio VAE decode";  // where the decode asks whether the job was cancelled (poll_site.hpp)
// Extents above this are not a clip any pipeline makes; the bound keeps every product below in 64 bits.
constexpr std::uint32_t kMaxExtent = 1u << 24;
// The copy convolution of an upsample turns one channel into four (a 2 x 2 block of the shuffle).
constexpr std::uint32_t kBlock = 4;

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported,
                      strf("LTX 2.5 audio decoder: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  return {};
}

VaeConvSpec conv_spec(std::string stem, std::uint32_t in_channels, std::uint32_t out_channels, std::uint32_t kernel) {
  return VaeConvSpec{std::move(stem), in_channels, out_channels, {kernel, kernel, 1}};
}

// The decoder's own error message prefix: which step failed.
Error step_error(const AudioDecoderPlan& plan, std::size_t step, Error e) {
  const AudioStep& s = plan.steps[step];
  e.message = strf("LTX 2.5 audio decoder, step %zu '%s' (%s): ", step, s.name.c_str(), audio_step_kind_name(s.kind)) + e.message;
  return e;
}

std::uint64_t step_peak(const AudioStep& s, AudioExtent in, AudioExtent out) {
  std::uint64_t peak = std::max(sat_mul(in.positions(), s.in_channels), sat_mul(out.positions(), s.out_channels));
  if (s.kind == AudioStepKind::Upsample) peak = std::max(peak, sat_mul(sat_mul(in.positions(), kBlock), s.in_channels));
  return peak;
}

Status check_extent(const char* what, AudioExtent e) {
  if (e.frames < 1 || e.bins < 1) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: the %s extent %u x %u has a zero axis", what, e.frames, e.bins));
  }
  if (e.frames > kMaxExtent || e.bins > kMaxExtent) {
    return make_error(Errc::LimitExceeded, strf("LTX 2.5 audio decoder: the %s extent %u x %u has an axis above %u", what, e.frames, e.bins, kMaxExtent));
  }
  return {};
}

// The padding of the engine's causal convolution along (time, mel): time is padded on the past side only, the mel axis on both.
void causal_pads(const std::array<std::uint32_t, 3>& kernel, std::array<std::uint32_t, 3>& before, std::array<std::uint32_t, 3>& after) {
  before = {kernel[0] - 1, (kernel[1] - 1) / 2, 0};
  after = {0, (kernel[1] - 1) - (kernel[1] - 1) / 2, 0};
}

}  // namespace

// ============================================================================================================================ plan

const char* audio_step_kind_name(AudioStepKind kind) noexcept {
  switch (kind) {
    case AudioStepKind::ConvIn: return "conv_in";
    case AudioStepKind::ResBlock: return "res_block";
    case AudioStepKind::Upsample: return "upsample";
    case AudioStepKind::NormAct: return "norm_act";
    case AudioStepKind::ConvOut: return "conv_out";
  }
  return "?";
}

AudioExtent AudioDecoderPlan::step_output_extent(std::size_t step, AudioExtent in) const noexcept {
  if (steps[step].kind != AudioStepKind::Upsample) return in;
  // nearest-neighbour doubling, then the first time row dropped
  return AudioExtent{static_cast<std::uint32_t>(std::uint64_t{in.frames} * 2 - 1), static_cast<std::uint32_t>(std::uint64_t{in.bins} * 2)};
}

AudioExtent AudioDecoderPlan::decoded_extent(std::uint32_t latent_frames) const noexcept {
  AudioExtent e{latent_frames, latent_bins};
  for (std::size_t i = 0; i < steps.size(); ++i) e = step_output_extent(i, e);
  return e;
}

AudioExtent AudioDecoderPlan::output_extent(std::uint32_t latent_frames) const noexcept {
  const std::uint64_t rows = std::uint64_t{latent_frames} * time_factor;
  const std::uint64_t causal_start = time_factor > 0 ? time_factor - 1 : 0;
  const std::uint64_t target = rows > causal_start ? rows - causal_start : 1;
  return AudioExtent{static_cast<std::uint32_t>(std::max<std::uint64_t>(target, 1)), mel_bins};
}

std::uint64_t AudioDecoderPlan::peak_elements(std::uint32_t latent_frames) const noexcept {
  AudioExtent e{latent_frames, latent_bins};
  std::uint64_t peak = sat_mul(e.positions(), latent_channels);
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const AudioExtent out = step_output_extent(i, e);
    peak = std::max(peak, step_peak(steps[i], e, out));
    e = out;
  }
  return peak;
}

Result<AudioDecoderPlan> make_audio_decoder_plan(const AudioDecoderConfig& config) {
  if (config.z_channels == 0 || config.latent_bins == 0 || config.out_channels == 0 || config.base_channels == 0 || config.mel_bins == 0 ||
      config.time_factor == 0) {
    return make_error(Errc::InvalidArgument, "audio decoder plan: the channel counts, the mel bins and the time factor must not be zero");
  }
  if (!(config.norm_eps >= 0.0F) || !std::isfinite(config.norm_eps)) {
    return make_error(Errc::InvalidArgument, "audio decoder plan: the PixelNorm epsilon must be finite and not negative");
  }
  if (config.channel_multipliers.empty()) {
    return make_error(Errc::InvalidArgument, "audio decoder plan: a decoder needs at least one level");
  }
  std::vector<std::uint32_t> widths;
  for (const std::uint32_t m : config.channel_multipliers) {
    const std::uint64_t w = std::uint64_t{config.base_channels} * m;
    if (m == 0 || w > (std::uint64_t{1} << 20)) {
      return make_error(Errc::InvalidArgument, strf("audio decoder plan: the channel multiplier %u gives %llu channels", m,
                                                    static_cast<unsigned long long>(w)));
    }
    widths.push_back(static_cast<std::uint32_t>(w));
  }
  if (config.res_blocks > 64 || config.channel_multipliers.size() > 16) {
    return make_error(Errc::InvalidArgument, "audio decoder plan: more levels or residual blocks than a decoder has");
  }

  AudioDecoderPlan plan;
  plan.latent_channels = config.z_channels;
  plan.latent_bins = config.latent_bins;
  plan.out_channels = config.out_channels;
  plan.mel_bins = config.mel_bins;
  plan.time_factor = config.time_factor;
  plan.norm_eps = config.norm_eps;

  const std::uint32_t widest = widths.back();
  std::uint32_t channels = widest;
  {
    AudioStep s;
    s.kind = AudioStepKind::ConvIn;
    s.name = "conv_in";
    s.in_channels = config.z_channels;
    s.out_channels = widest;
    s.first_conv = 0;
    plan.convs.push_back(conv_spec("conv_in", config.z_channels, widest, 3));
    plan.steps.push_back(std::move(s));
  }

  const auto res_block = [&](const std::string& name, const std::string& stem, std::uint32_t in_channels, std::uint32_t out_channels) {
    AudioStep s;
    s.kind = AudioStepKind::ResBlock;
    s.name = name;
    s.in_channels = in_channels;
    s.out_channels = out_channels;
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    s.shortcut = in_channels != out_channels;
    plan.convs.push_back(conv_spec(stem + ".conv1", in_channels, out_channels, 3));
    plan.convs.push_back(conv_spec(stem + ".conv2", out_channels, out_channels, 3));
    if (s.shortcut) plan.convs.push_back(conv_spec(stem + ".nin_shortcut", in_channels, out_channels, 1));
    plan.steps.push_back(std::move(s));
  };

  res_block("mid_1", "mid.block_1", channels, channels);
  res_block("mid_2", "mid.block_2", channels, channels);

  for (std::size_t k = config.channel_multipliers.size(); k-- > 0;) {
    const std::uint32_t out_channels = widths[k];
    for (std::uint32_t i = 0; i <= config.res_blocks; ++i) {
      res_block("up" + std::to_string(k) + "_" + std::to_string(i), "up." + std::to_string(k) + ".block." + std::to_string(i), channels, out_channels);
      channels = out_channels;
    }
    if (k != 0) {
      AudioStep s;
      s.kind = AudioStepKind::Upsample;
      s.name = "up" + std::to_string(k) + "_up";
      s.in_channels = s.out_channels = channels;
      s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
      plan.convs.push_back(conv_spec("up." + std::to_string(k) + ".upsample.conv", channels, channels, 3));
      plan.steps.push_back(std::move(s));
    }
  }

  {
    AudioStep s;
    s.kind = AudioStepKind::NormAct;
    s.name = "act";
    s.in_channels = s.out_channels = channels;
    plan.steps.push_back(std::move(s));
  }
  {
    AudioStep s;
    s.kind = AudioStepKind::ConvOut;
    s.name = "conv_out";
    s.in_channels = channels;
    s.out_channels = config.out_channels;
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    plan.convs.push_back(conv_spec("conv_out", channels, config.out_channels, 3));
    plan.steps.push_back(std::move(s));
  }
  return plan;
}

AudioDecoderPlan ltx25_audio_decoder_plan() {
  Result<AudioDecoderPlan> plan = make_audio_decoder_plan(AudioDecoderConfig{});  // the defaults are the 22B model's
  return std::move(plan).value();
}

// ======================================================================================================================== weights

CheckpointAudioVaeSource::CheckpointAudioVaeSource(const SafetensorsFile& file, std::string decoder_prefix, std::string statistics_prefix)
    : file_(file), decoder_prefix_(std::move(decoder_prefix)), statistics_prefix_(std::move(statistics_prefix)) {}

Result<ConvWeights> CheckpointAudioVaeSource::conv(const std::string& stem) {
  return detail::read_conv_tensors(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 2, "audio decoder");
}

Result<ConvWeights> CheckpointAudioVaeSource::conv_polled(const std::string& stem, const std::function<bool()>* cancel, const char* site) {
  return detail::read_conv_tensors(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 2, "audio decoder", cancel, site);
}

Result<std::optional<StoredConv>> CheckpointAudioVaeSource::stored_conv(const std::string& stem) {
  Result<StoredConv> located =
      detail::locate_conv(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 2, "audio decoder");
  if (!located) return std::move(located).take_error();
  return std::optional<StoredConv>{std::move(located).value()};
}

Result<std::vector<float>> CheckpointAudioVaeSource::statistic(VaeStatistic which) {
  const char* name = which == VaeStatistic::StdOfMeans ? "std-of-means" : "mean-of-means";
  return read_vector(file_, statistics_prefix_ + name);
}

// ======================================================================================================================= decoder

struct AudioDecoder::Impl {
  detail::VaeKit kit;
  AudioDecoderPlan plan;
  std::vector<detail::ConvDevice> convs;
  // The copy convolutions of the upsamples, one per channel count: [4C, 1, 1, 1, C] with a one in (4c + j, c), no bias.
  std::map<std::uint32_t, detail::ConvDevice> copies;
  std::vector<float> std_of_means;
  std::vector<float> mean_of_means;

  const host::Buffer& slot(std::size_t i) const { return kit.slot(i); }

  // --------------------------------------------------------------------------------------------------------- operations
  // Causal along time (two rows of zeros on the past side for a 3 x 3 kernel), one zero on each side of the mel axis, with a bias.
  Status conv(const VaeConvSpec& spec, const detail::ConvDevice& w, AudioExtent e, const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.bins, 1};
    call.in_channels = spec.in_channels;
    call.out_channels = spec.out_channels;
    call.kernel = spec.kernel;
    causal_pads(spec.kernel, call.pad_before, call.pad_after);
    call.flags = ZETHUS_CONV_BIAS;
    return kit.conv(call, w, x, y);
  }

  // The upsample's own convolution: the engine's causal convolution on the doubled map followed by dropping its first time row, which is
  // the same convolution with one row less of padding on the past side. `e` is the extent of the doubled map; the result has one row less.
  Status conv_after_upsample(const VaeConvSpec& spec, const detail::ConvDevice& w, AudioExtent e, const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.bins, 1};
    call.in_channels = spec.in_channels;
    call.out_channels = spec.out_channels;
    call.kernel = spec.kernel;
    causal_pads(spec.kernel, call.pad_before, call.pad_after);
    call.pad_before[0] -= 1;
    call.flags = ZETHUS_CONV_BIAS;
    return kit.conv(call, w, x, y);
  }

  Status copy_to_four(std::uint32_t channels, AudioExtent e, const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.bins, 1};
    call.in_channels = channels;
    call.out_channels = channels * kBlock;
    call.kernel = {1, 1, 1};
    call.flags = 0;
    return kit.conv(call, copies.at(channels), x, y);
  }

  // The shuffle (2, 2, 1) of the four copies: a map of extent `e` and 4C channels becomes (2 e.frames, 2 e.bins) with C.
  Status double_map(std::uint32_t channels, AudioExtent e, const host::Buffer& x, const host::Buffer& y) {
    return kit.shuffle({e.frames, e.bins, 1}, channels, {2, 2, 1}, false, false, x, y);
  }

  Status norm_act(AudioExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& y) {
    return kit.norm_act(e.positions(), channels, plan.norm_eps, x, y);
  }

  Status add(AudioExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) {
    return kit.add(e.positions(), channels, x, a, y);
  }

  // Runs one step on the tensor held by slot `cur` (extent `in`); the result is in slot `cur` on return, which may be another slot.
  Status execute_step(std::size_t index, AudioExtent in, std::size_t& cur) {
    const AudioStep& s = plan.steps[index];
    const std::size_t next = (cur + 1) % kSlots;
    const std::size_t other = (cur + 2) % kSlots;
    switch (s.kind) {
      case AudioStepKind::ConvIn:
      case AudioStepKind::ConvOut:
        if (Status st = conv(plan.convs[s.first_conv], convs[s.first_conv], in, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
      case AudioStepKind::ResBlock: {
        const std::uint32_t c1 = s.first_conv;
        const std::uint32_t c2 = c1 + 1;
        // n = norm(x); c = conv1(n); c = norm(c); h = conv2(c)
        if (Status st = norm_act(in, s.in_channels, slot(cur), slot(next)); !st.ok()) return st;
        if (Status st = conv(plan.convs[c1], convs[c1], in, slot(next), slot(other)); !st.ok()) return st;
        if (Status st = norm_act(in, s.out_channels, slot(other), slot(other)); !st.ok()) return st;
        if (Status st = conv(plan.convs[c2], convs[c2], in, slot(other), slot(next)); !st.ok()) return st;
        if (!s.shortcut) {
          // x = x + h: three buffers, no copies
          return add(in, s.out_channels, slot(cur), slot(next), slot(cur));
        }
        // x = shortcut(x) + h, with the input kept alive until the shortcut has read it
        const std::uint32_t cs = c1 + 2;
        if (Status st = conv(plan.convs[cs], convs[cs], in, slot(cur), slot(other)); !st.ok()) return st;
        if (Status st = add(in, s.out_channels, slot(other), slot(next), slot(other)); !st.ok()) return st;
        cur = other;
        return {};
      }
      case AudioStepKind::Upsample: {
        const AudioExtent doubled{in.frames * 2, in.bins * 2};
        if (Status st = copy_to_four(s.in_channels, in, slot(cur), slot(next)); !st.ok()) return st;
        if (Status st = double_map(s.in_channels, in, slot(next), slot(other)); !st.ok()) return st;
        return conv_after_upsample(plan.convs[s.first_conv], convs[s.first_conv], doubled, slot(other), slot(cur));
      }
      case AudioStepKind::NormAct:
        if (Status st = norm_act(in, s.in_channels, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
    }
    return make_error(Errc::Internal, "LTX 2.5 audio decoder: a step of an unknown kind");
  }

  // ------------------------------------------------------------------------------------------------------------ the model
  Status check_tokens(std::span<const float> tokens, std::uint32_t frames) const {
    if (Status s = check_extent("latent", AudioExtent{frames, plan.latent_bins}); !s.ok()) return s;
    // The geometry first: a clip no decode can hold is refused before the data is looked at.
    const std::uint64_t peak = plan.peak_elements(frames);
    if (peak > kVaeMaxElements) {
      return make_error(Errc::LimitExceeded,
                        strf("LTX 2.5 audio decoder: a latent of %u frames needs a tensor of %llu elements, more than the operations index "
                             "(%llu); decode it in segments",
                             frames, static_cast<unsigned long long>(peak), static_cast<unsigned long long>(kVaeMaxElements)));
    }
    const std::uint64_t want = std::uint64_t{frames} * plan.token_width();
    if (tokens.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: %zu latent values for %u frames of %u (%u channels x %u mel positions), expected %llu",
                                                    tokens.size(), frames, plan.token_width(), plan.latent_channels, plan.latent_bins,
                                                    static_cast<unsigned long long>(want)));
    }
    return {};
  }

  // x * std + mean per token channel (token index = channel * latent_bins + mel position), into [frames, latent_bins, latent_channels].
  std::vector<float> un_normalise(std::span<const float> tokens, std::uint32_t frames) const {
    const std::size_t channels = plan.latent_channels;
    const std::size_t bins = plan.latent_bins;
    const std::size_t width = plan.token_width();
    std::vector<float> out(tokens.size());
    const bool narrow = kit.act() == DType::BF16;
    const auto round = [narrow](float v) { return narrow ? bf16_to_f32(f32_to_bf16(v)) : v; };
    for (std::size_t t = 0; t < frames; ++t) {
      for (std::size_t f = 0; f < bins; ++f) {
        for (std::size_t c = 0; c < channels; ++c) {
          const std::size_t token_channel = c * bins + f;
          const float x = round(tokens[t * width + token_channel]);
          const float scaled = round(x * std_of_means[token_channel]);
          out[(t * bins + f) * channels + c] = round(scaled + mean_of_means[token_channel]);
        }
      }
    }
    return out;
  }

  // The result of the network cropped, then zero padded, to the spectrogram's extent: [rows, bins, channels].
  std::vector<float> fit_to_target(const std::vector<float>& decoded, AudioExtent have, AudioExtent want) const {
    const std::size_t channels = plan.out_channels;
    std::vector<float> out(static_cast<std::size_t>(want.positions()) * channels, 0.0F);
    const std::size_t rows = std::min(have.frames, want.frames);
    const std::size_t cols = std::min(have.bins, want.bins);
    for (std::size_t t = 0; t < rows; ++t) {
      for (std::size_t f = 0; f < cols; ++f) {
        const float* from = decoded.data() + (t * have.bins + f) * channels;
        std::copy(from, from + channels, out.data() + (t * want.bins + f) * channels);
      }
    }
    return out;
  }

  Result<AudioDecodeResult> decode(std::span<const float> tokens, std::uint32_t frames, const AudioDecodeOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    if (Status s = check_tokens(tokens, frames); !s.ok()) return std::move(s).take_error();
    if (Status s = kit.ensure_slots(plan.peak_elements(frames)); !s.ok()) return std::move(s).take_error();

    AudioDecodeResult result;
    const std::vector<float> input = un_normalise(tokens, frames);
    if (Status s = kit.upload(slot(0), input); !s.ok()) return step_error(plan, 0, std::move(s).take_error());
    if (options.capture_stages) result.stages.push_back({"unnorm", input});

    std::size_t cur = 0;
    AudioExtent extent{frames, plan.latent_bins};
    std::vector<float> decoded;
    // The cancel is asked before every operation and the device is held to a window of queued work; a convolution longer than a window is cut by the kit.
    host::PacedOps paced(kit.context(), options.cancel, options.run_ahead_ms, kPollSite);
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
      const auto step_started = std::chrono::steady_clock::now();
      if (Status s = execute_step(i, extent, cur); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      extent = plan.step_output_extent(i, extent);
      const bool last = i + 1 == plan.steps.size();
      if (options.time_steps || options.capture_stages || last) {
        if (Status s = kit.context().synchronize(); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      }
      if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
      if (options.capture_stages || last) {
        Result<std::vector<float>> values = kit.fetch(slot(cur), extent.positions() * plan.steps[i].out_channels);
        if (!values) return step_error(plan, i, std::move(values).take_error());
        if (last) decoded = values.value();
        if (options.capture_stages) result.stages.push_back({plan.steps[i].name, std::move(values).value()});
      }
    }
    const host::RunAheadPacer::Stats& pass = paced.finish();  // with the last window in it
    result.run_ahead_drains = pass.drains;
    result.run_ahead_wait_seconds = pass.wait_seconds;
    result.run_ahead_longest_window_ms = pass.longest_window_ms;
    const AudioExtent target = plan.output_extent(frames);
    result.extent = target;
    result.channels = plan.out_channels;
    result.spectrogram = fit_to_target(decoded, extent, target);
    if (options.capture_stages) result.stages.push_back({"final", result.spectrogram});
    result.seconds = seconds_since(started);
    return result;
  }

  Result<AudioStepResult> run_step(std::size_t index, AudioExtent in, std::span<const float> input) {
    const auto started = std::chrono::steady_clock::now();
    if (index >= plan.steps.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step %zu does not exist, the plan has %zu", index, plan.steps.size()));
    }
    const AudioStep& s = plan.steps[index];
    if (Status st = check_extent("step input", in); !st.ok()) return std::move(st).take_error();
    const std::uint64_t want = in.positions() * s.in_channels;
    if (input.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step %zu '%s' takes %llu values (%u x %u x %u), got %zu", index,
                                                    s.name.c_str(), static_cast<unsigned long long>(want), in.frames, in.bins, s.in_channels,
                                                    input.size()));
    }
    const AudioExtent out = plan.step_output_extent(index, in);
    const std::uint64_t peak = step_peak(s, in, out);
    if (peak > kVaeMaxElements) {
      return make_error(Errc::LimitExceeded, strf("LTX 2.5 audio decoder: step %zu '%s' needs a tensor of %llu elements, more than the operations "
                                                  "index; run it in segments", index, s.name.c_str(), static_cast<unsigned long long>(peak)));
    }
    if (Status st = kit.ensure_slots(peak); !st.ok()) return std::move(st).take_error();
    if (Status st = kit.upload(slot(0), input); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    std::size_t cur = 0;
    if (Status st = execute_step(index, in, cur); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    if (Status st = kit.context().synchronize(); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    Result<std::vector<float>> values = kit.fetch(slot(cur), out.positions() * s.out_channels);
    if (!values) return step_error(plan, index, std::move(values).take_error());
    AudioStepResult result;
    result.extent = out;
    result.values = std::move(values).value();
    result.seconds = seconds_since(started);
    return result;
  }
};

AudioDecoder::AudioDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
AudioDecoder::AudioDecoder(AudioDecoder&&) noexcept = default;
AudioDecoder& AudioDecoder::operator=(AudioDecoder&&) noexcept = default;
AudioDecoder::~AudioDecoder() = default;

const AudioDecoderPlan& AudioDecoder::plan() const noexcept { return impl_->plan; }
DType AudioDecoder::activation() const noexcept { return impl_->kit.act(); }
std::uint64_t AudioDecoder::weight_bytes() const noexcept { return impl_->kit.weight_bytes(); }

Result<AudioDecoder> AudioDecoder::create(host::Context& context, const AudioDecoderPlan& plan, DType activation, AudioVaeWeightSource& weights,
                                          const std::function<bool()>* cancel) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (plan.steps.empty() || plan.convs.empty()) return make_error(Errc::InvalidArgument, "LTX 2.5 audio decoder: the plan has no steps");
  if (plan.latent_channels == 0 || plan.latent_bins == 0 || plan.out_channels == 0 || plan.mel_bins == 0 || plan.time_factor == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 audio decoder: the plan has a zero channel count, mel bin count or time factor");
  }
  if (std::uint64_t{plan.latent_channels} * plan.latent_bins > std::numeric_limits<std::uint32_t>::max()) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 audio decoder: the latent token is too wide");
  }
  // Every step names the convolutions it needs, and they carry the step's channel counts.
  const auto expect = [&](const AudioStep& s, std::uint64_t conv, std::uint32_t in_channels, std::uint32_t out_channels, std::uint32_t min_kernel0,
                          bool pointwise) -> Status {
    if (conv >= plan.convs.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s' names convolutions the plan does not have", s.name.c_str()));
    }
    const VaeConvSpec& spec = plan.convs[conv];
    if (spec.in_channels != in_channels || spec.out_channels != out_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s': the convolution '%s' is %u -> %u channels, the step needs %u -> %u",
                                                    s.name.c_str(), spec.stem.c_str(), spec.in_channels, spec.out_channels, in_channels, out_channels));
    }
    const bool ok_kernel = spec.kernel[2] == 1 && spec.kernel[0] >= std::max<std::uint32_t>(min_kernel0, 1) && spec.kernel[1] >= 1 &&
                           (!pointwise || (spec.kernel[0] == 1 && spec.kernel[1] == 1));
    if (!ok_kernel) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s': the convolution '%s' has the kernel %u x %u x %u, which the "
                                                    "step cannot run", s.name.c_str(), spec.stem.c_str(), spec.kernel[0], spec.kernel[1], spec.kernel[2]));
    }
    return {};
  };
  for (const AudioStep& s : plan.steps) {
    switch (s.kind) {
      case AudioStepKind::ConvIn:
      case AudioStepKind::ConvOut:
        if (Status st = expect(s, s.first_conv, s.in_channels, s.out_channels, 1, false); !st.ok()) return std::move(st).take_error();
        break;
      case AudioStepKind::ResBlock:
        if (Status st = expect(s, std::uint64_t{s.first_conv}, s.in_channels, s.out_channels, 1, false); !st.ok()) return std::move(st).take_error();
        if (Status st = expect(s, std::uint64_t{s.first_conv} + 1, s.out_channels, s.out_channels, 1, false); !st.ok()) {
          return std::move(st).take_error();
        }
        if (s.shortcut) {
          if (Status st = expect(s, std::uint64_t{s.first_conv} + 2, s.in_channels, s.out_channels, 1, true); !st.ok()) {
            return std::move(st).take_error();
          }
        } else if (s.in_channels != s.out_channels) {
          return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s' changes the channel count and has no shortcut", s.name.c_str()));
        }
        break;
      case AudioStepKind::Upsample:
        if (s.in_channels != s.out_channels) {
          return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s': an upsample keeps its channel count", s.name.c_str()));
        }
        // the first time row is dropped by padding one row less, so the kernel needs at least two time taps
        if (Status st = expect(s, s.first_conv, s.in_channels, s.out_channels, 2, false); !st.ok()) return std::move(st).take_error();
        break;
      case AudioStepKind::NormAct:
        if (s.in_channels != s.out_channels) {
          return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s': a normalisation keeps its channel count", s.name.c_str()));
        }
        break;
    }
  }
  // The steps chain: each takes what the one before gives; the first takes the latent's channels.
  std::uint32_t channels = plan.latent_channels;
  for (const AudioStep& s : plan.steps) {
    if (s.in_channels != channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: step '%s' takes %u channels, the step before it gives %u", s.name.c_str(),
                                                    s.in_channels, channels));
    }
    channels = s.out_channels;
  }
  if (channels != plan.out_channels) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: the last step gives %u channels, the plan's spectrogram has %u", channels,
                                                  plan.out_channels));
  }

  auto impl = std::make_unique<Impl>();
  impl->kit = detail::VaeKit(context, activation, "LTX 2.5 audio decoder");
  impl->plan = plan;

  constexpr const char* kLoadSite = "while the audio VAE's weights load";
  impl->convs.resize(plan.convs.size());
  for (std::size_t i = 0; i < plan.convs.size(); ++i) {
    const VaeConvSpec& spec = plan.convs[i];
    if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();
    // A source that holds the convolution as a mapped file does (CheckpointAudioVaeSource): the device's weights are made from the stored bytes a block
    // of output channels at a time, with no float32 copy of the tensor in between. The same checks, the same bytes on the device.
    Result<std::optional<StoredConv>> held = weights.stored_conv(spec.stem);
    if (!held) return detail::with_context(std::move(held).take_error(), strf("LTX 2.5 audio decoder, convolution '%s': ", spec.stem.c_str()));
    if (held.value().has_value()) {
      const StoredConv& c = *held.value();
      if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
        return make_error(Errc::InvalidArgument,
                          strf("LTX 2.5 audio decoder, convolution '%s': the weight is [%u out, %u in, %u x %u], the plan needs [%u, %u, %u x %u]",
                               spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], spec.out_channels, spec.in_channels,
                               spec.kernel[0], spec.kernel[1]));
      }
      if (Status s = impl->kit.upload_stored_conv(c, impl->convs[i], cancel, kLoadSite); !s.ok()) {
        return detail::with_context(std::move(s).take_error(), strf("LTX 2.5 audio decoder, convolution '%s': upload: ", spec.stem.c_str()));
      }
      continue;
    }
    Result<ConvWeights> w = weights.conv_polled(spec.stem, cancel, kLoadSite);
    if (!w) return detail::with_context(std::move(w).take_error(), strf("LTX 2.5 audio decoder, convolution '%s': ", spec.stem.c_str()));
    const ConvWeights& c = w.value();
    if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
      return make_error(Errc::InvalidArgument,
                        strf("LTX 2.5 audio decoder, convolution '%s': the weight is [%u out, %u in, %u x %u], the plan needs [%u, %u, %u x %u]",
                             spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], spec.out_channels, spec.in_channels,
                             spec.kernel[0], spec.kernel[1]));
    }
    const std::uint64_t weight_elements = std::uint64_t{spec.out_channels} * spec.kernel[0] * spec.kernel[1] * spec.kernel[2] * spec.in_channels;
    if (c.weight.size() != weight_elements || c.bias.size() != spec.out_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder, convolution '%s': %zu weight values and %zu biases, expected %llu and %u",
                                                    spec.stem.c_str(), c.weight.size(), c.bias.size(), static_cast<unsigned long long>(weight_elements),
                                                    spec.out_channels));
    }
    detail::ConvDevice& d = impl->convs[i];
    Result<host::Buffer> weight = impl->kit.upload_weights(c.weight, cancel, kLoadSite);
    if (!weight) return detail::with_context(std::move(weight).take_error(), strf("LTX 2.5 audio decoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.weight.emplace(std::move(weight).value());
    Result<host::Buffer> bias = impl->kit.upload_weights(c.bias, cancel, kLoadSite);
    if (!bias) return detail::with_context(std::move(bias).take_error(), strf("LTX 2.5 audio decoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.bias.emplace(std::move(bias).value());
  }

  // The copy convolutions of the upsamples: one per distinct channel count.
  for (const AudioStep& s : plan.steps) {
    if (s.kind != AudioStepKind::Upsample || impl->copies.count(s.in_channels) != 0) continue;
    const std::uint32_t c = s.in_channels;
    std::vector<float> one_hot(std::size_t{c} * kBlock * c, 0.0F);
    for (std::uint32_t co = 0; co < c * kBlock; ++co) one_hot[std::size_t{co} * c + co / kBlock] = 1.0F;
    Result<host::Buffer> weight = impl->kit.upload_weights(one_hot, cancel, kLoadSite);
    if (!weight) {
      return detail::with_context(std::move(weight).take_error(), strf("LTX 2.5 audio decoder, upsample '%s': copy convolution upload: ", s.name.c_str()));
    }
    impl->copies[c].weight.emplace(std::move(weight).value());
  }

  for (const VaeStatistic which : {VaeStatistic::StdOfMeans, VaeStatistic::MeanOfMeans}) {
    Result<std::vector<float>> values = weights.statistic(which);
    if (!values) return std::move(values).take_error();
    if (values.value().size() != plan.token_width()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 audio decoder: the per-channel statistics have %zu values, the latent token has %u",
                                                    values.value().size(), plan.token_width()));
    }
    (which == VaeStatistic::StdOfMeans ? impl->std_of_means : impl->mean_of_means) = std::move(values).value();
  }
  return AudioDecoder(std::move(impl));
}

Result<std::vector<float>> AudioDecoder::un_normalise(std::span<const float> tokens, std::uint32_t frames) const {
  if (Status s = impl_->check_tokens(tokens, frames); !s.ok()) return std::move(s).take_error();
  return impl_->un_normalise(tokens, frames);
}

Result<AudioDecodeResult> AudioDecoder::decode(std::span<const float> tokens, std::uint32_t frames, const AudioDecodeOptions& options) {
  return impl_->decode(tokens, frames, options);
}

Result<AudioStepResult> AudioDecoder::run_step(std::size_t step, AudioExtent input_extent, std::span<const float> input) {
  return impl_->run_step(step, input_extent, input);
}

}  // namespace zethus::ltx25
