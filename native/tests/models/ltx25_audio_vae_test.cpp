// The LTX 2.5 audio decoder, its plan, its weight reader and its refusals, with no checkpoint: a small decoder with synthetic weights
// through the mock backend plugin, checked against a float64 implementation written in this file that shares no code with the one
// under test (it follows the engine's definitions of the causal convolution, PixelNorm + SiLU, the residual block with its shortcut, the
// nearest-neighbour upsample and the crop or pad to the target, not the operations the decoder is made of: the copy convolution, the
// shuffle and the padding trick that drops the first row are exactly what this test has to catch). The same graph against the real
// checkpoint and the engine's golden tensors is ltx25_audio_vae_golden_test.
//
// What is checked, in the order of the file: the plan of the 22B model and of the small one (channels, convolutions, extents, the
// largest tensor); the checkpoint reader (the weight permutation of a 2D convolution, every float type, how a bad file is refused by
// name); the token layout of the un-normalise step; the decoder in float32 and in bfloat16 stage by stage; the crop and the pad to the
// target; one step on its own against the chain; the decoder reused over lengths; the refusals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_audio_vae.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

// ------------------------------------------------------------------------------------------- the reference, float64

// [frames, bins, channels], channels last.
struct Grid {
  std::uint32_t frames{0}, bins{0}, channels{0};
  Vec v;

  Grid() = default;
  Grid(std::uint32_t t, std::uint32_t f, std::uint32_t c) : frames(t), bins(f), channels(c), v(std::size_t{t} * f * c, 0.0) {}

  std::size_t at(std::uint32_t t, std::uint32_t f, std::uint32_t c) const { return (std::size_t{t} * bins + f) * channels + c; }
};

// A convolution as the checkpoint stores it: weight [out][in][k0][k1], bias [out].
struct ConvRef {
  std::uint32_t out{0}, in{0}, k0{0}, k1{0};
  Vec weight;
  Vec bias;
};

// The engine's causal convolution over (time, mel): the time axis is padded with k0 - 1 zero rows before and none after, the mel axis with
// (k1 - 1) / 2 zeros before and the rest after.
Grid conv_ref(const Grid& x, const ConvRef& c) {
  ZT_REQUIRE_EQ(x.channels, c.in);
  Grid y(x.frames, x.bins, c.out);
  const int pad_f = static_cast<int>((c.k1 - 1) / 2);
  for (std::uint32_t t = 0; t < x.frames; ++t) {
    for (std::uint32_t f = 0; f < x.bins; ++f) {
      for (std::uint32_t co = 0; co < c.out; ++co) {
        double acc = c.bias[co];
        for (std::uint32_t kt = 0; kt < c.k0; ++kt) {
          const int tt = static_cast<int>(t + kt) - static_cast<int>(c.k0 - 1);
          if (tt < 0) continue;
          for (std::uint32_t kf = 0; kf < c.k1; ++kf) {
            const int ff = static_cast<int>(f + kf) - pad_f;
            if (ff < 0 || ff >= static_cast<int>(x.bins)) continue;
            for (std::uint32_t ci = 0; ci < c.in; ++ci) {
              const std::size_t wi = ((std::size_t{co} * c.in + ci) * c.k0 + kt) * c.k1 + kf;
              acc += c.weight[wi] * x.v[x.at(static_cast<std::uint32_t>(tt), static_cast<std::uint32_t>(ff), ci)];
            }
          }
        }
        y.v[y.at(t, f, co)] = acc;
      }
    }
  }
  return y;
}

// silu(x / sqrt(mean over the channels of x^2 + eps)) at every position.
Grid norm_silu_ref(const Grid& x, double eps) {
  Grid y = x;
  const std::size_t positions = std::size_t{x.frames} * x.bins;
  for (std::size_t p = 0; p < positions; ++p) {
    double ms = 0.0;
    for (std::uint32_t c = 0; c < x.channels; ++c) ms += x.v[p * x.channels + c] * x.v[p * x.channels + c];
    ms /= static_cast<double>(x.channels);
    const double scale = 1.0 / std::sqrt(ms + eps);
    for (std::uint32_t c = 0; c < x.channels; ++c) {
      const double n = x.v[p * x.channels + c] * scale;
      y.v[p * x.channels + c] = n / (1.0 + std::exp(-n));
    }
  }
  return y;
}

// shortcut(x) + conv2(silu(norm(conv1(silu(norm(x)))))), the shortcut being the identity or a 1x1 convolution.
Grid residual_ref(const Grid& x, const ConvRef& conv1, const ConvRef& conv2, const ConvRef* shortcut, double eps) {
  Grid h = conv_ref(norm_silu_ref(x, eps), conv1);
  h = conv_ref(norm_silu_ref(h, eps), conv2);
  Grid y = shortcut != nullptr ? conv_ref(x, *shortcut) : x;
  ZT_REQUIRE_EQ(y.v.size(), h.v.size());
  for (std::size_t i = 0; i < y.v.size(); ++i) y.v[i] += h.v[i];
  return y;
}

// nearest-neighbour doubling of both axes, the causal convolution, the first time row dropped.
Grid upsample_ref(const Grid& x, const ConvRef& c) {
  Grid up(x.frames * 2, x.bins * 2, x.channels);
  for (std::uint32_t t = 0; t < up.frames; ++t) {
    for (std::uint32_t f = 0; f < up.bins; ++f) {
      for (std::uint32_t ch = 0; ch < up.channels; ++ch) up.v[up.at(t, f, ch)] = x.v[x.at(t / 2, f / 2, ch)];
    }
  }
  const Grid y = conv_ref(up, c);
  Grid out(y.frames - 1, y.bins, y.channels);
  for (std::uint32_t t = 0; t < out.frames; ++t) {
    for (std::uint32_t f = 0; f < out.bins; ++f) {
      for (std::uint32_t ch = 0; ch < out.channels; ++ch) out.v[out.at(t, f, ch)] = y.v[y.at(t + 1, f, ch)];
    }
  }
  return out;
}

// Crop to min(have, want) on both axes, then zero pad to want.
Grid fit_ref(const Grid& x, std::uint32_t rows, std::uint32_t bins) {
  Grid y(rows, bins, x.channels);
  for (std::uint32_t t = 0; t < std::min(rows, x.frames); ++t) {
    for (std::uint32_t f = 0; f < std::min(bins, x.bins); ++f) {
      for (std::uint32_t c = 0; c < x.channels; ++c) y.v[y.at(t, f, c)] = x.v[x.at(t, f, c)];
    }
  }
  return y;
}

// ---------------------------------------------------------------------------------------------------- a small decoder

// 3 latent channels over 4 mel positions, levels of 4, 8 and 12 channels with two residual blocks each (two shortcuts: 12 -> 8 and
// 8 -> 4), two upsamples, stereo output: every kind of step, the shortcut and not, the upsample's drop of the first row.
AudioDecoderConfig small_config() {
  AudioDecoderConfig c;
  c.z_channels = 3;
  c.latent_bins = 4;
  c.out_channels = 2;
  c.base_channels = 4;
  c.channel_multipliers = {1, 2, 3};
  c.res_blocks = 1;
  c.mel_bins = 16;  // 4 bins doubled twice
  c.time_factor = 4;
  return c;
}

AudioDecoderPlan make_plan(const AudioDecoderConfig& config) {
  Result<AudioDecoderPlan> plan = make_audio_decoder_plan(config);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

AudioDecoderPlan small_plan() { return make_plan(small_config()); }

struct Synthetic {
  AudioDecoderPlan plan;
  std::map<std::string, ConvRef> convs;  // by stem
  Vec std_of_means, mean_of_means;
  std::vector<TensorSpec> tensors;       // the file's contents, in the checkpoint's names and layout
};

// Weights that keep the activations of order one; with BF16 storage every value is rounded to bfloat16 first, so the file and the
// reference hold the same numbers.
Synthetic make_synthetic(const AudioDecoderPlan& plan, DType storage, std::uint64_t seed) {
  Lcg rng(seed);
  Synthetic m;
  m.plan = plan;
  const bool narrow = storage == DType::BF16;
  const char* type = narrow ? "BF16" : "F32";
  const auto keep = [narrow](std::vector<float> v) {
    if (narrow) {
      for (float& x : v) x = bf16_to_f32(f32_to_bf16(x));
    }
    return v;
  };
  const auto bytes = [narrow](const std::vector<float>& v) { return narrow ? bf16_bytes(v) : f32_bytes(v); };
  for (const VaeConvSpec& spec : plan.convs) {
    const std::size_t taps = std::size_t{spec.kernel[0]} * spec.kernel[1];
    const std::vector<float> weight =
        keep(random_floats(rng, std::size_t{spec.out_channels} * spec.in_channels * taps, 1.5 / std::sqrt(static_cast<double>(taps * spec.in_channels))));
    const std::vector<float> bias = keep(random_floats(rng, spec.out_channels, 0.2));
    ConvRef ref;
    ref.out = spec.out_channels;
    ref.in = spec.in_channels;
    ref.k0 = spec.kernel[0];
    ref.k1 = spec.kernel[1];
    ref.weight = widen(weight);
    ref.bias = widen(bias);
    m.convs[spec.stem] = std::move(ref);
    m.tensors.push_back({"audio_vae.decoder." + spec.stem + ".conv.weight", type, {spec.out_channels, spec.in_channels, spec.kernel[0], spec.kernel[1]},
                         bytes(weight)});
    m.tensors.push_back({"audio_vae.decoder." + spec.stem + ".conv.bias", type, {spec.out_channels}, bytes(bias)});
  }
  std::vector<float> std_values(plan.token_width()), mean_values(plan.token_width());
  for (std::uint32_t i = 0; i < plan.token_width(); ++i) {
    std_values[i] = static_cast<float>(1.0 + 0.5 * rng.next());
    mean_values[i] = static_cast<float>(0.5 * rng.next());
  }
  std_values = keep(std_values);
  mean_values = keep(mean_values);
  m.std_of_means = widen(std_values);
  m.mean_of_means = widen(mean_values);
  m.tensors.push_back({"audio_vae.per_channel_statistics.std-of-means", type, {plan.token_width()}, bytes(std_values)});
  m.tensors.push_back({"audio_vae.per_channel_statistics.mean-of-means", type, {plan.token_width()}, bytes(mean_values)});
  return m;
}

struct Stage {
  std::string name;
  Vec values;
};

// The whole decode in float64, with the stages a capture returns.
std::vector<Stage> reference_decode(const Synthetic& m, const std::vector<float>& tokens, std::uint32_t frames) {
  const AudioDecoderPlan& plan = m.plan;
  const double eps = static_cast<double>(plan.norm_eps);
  std::vector<Stage> stages;
  const std::uint32_t width = plan.token_width();
  Grid x(frames, plan.latent_bins, plan.latent_channels);
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t f = 0; f < plan.latent_bins; ++f) {
      for (std::uint32_t c = 0; c < plan.latent_channels; ++c) {
        const std::uint32_t token_channel = c * plan.latent_bins + f;  // the engine's "b c t f -> b t (c f)"
        x.v[x.at(t, f, c)] = static_cast<double>(tokens[std::size_t{t} * width + token_channel]) * m.std_of_means[token_channel] +
                             m.mean_of_means[token_channel];
      }
    }
  }
  stages.push_back({"unnorm", x.v});
  for (const AudioStep& s : plan.steps) {
    const auto conv = [&](std::uint32_t index) -> const ConvRef& { return m.convs.at(plan.convs[index].stem); };
    switch (s.kind) {
      case AudioStepKind::ConvIn:
      case AudioStepKind::ConvOut: x = conv_ref(x, conv(s.first_conv)); break;
      case AudioStepKind::ResBlock:
        x = residual_ref(x, conv(s.first_conv), conv(s.first_conv + 1), s.shortcut ? &conv(s.first_conv + 2) : nullptr, eps);
        break;
      case AudioStepKind::Upsample: x = upsample_ref(x, conv(s.first_conv)); break;
      case AudioStepKind::NormAct: x = norm_silu_ref(x, eps); break;
    }
    stages.push_back({s.name, x.v});
  }
  const AudioExtent target = plan.output_extent(frames);
  stages.push_back({"final", fit_ref(x, target.frames, target.bins).v});
  return stages;
}

constexpr std::uint32_t kSmallFrames = 3;  // decodes to (2 * (2 * 3 - 1) - 1) = 9 rows of 16 mel bins

// ---------------------------------------------------------------------------------------------------------- bounds
// Both bounds are what this small decoder measures, with a margin (the stage goldens against the real checkpoint have their own
// bounds, from the engine's own noise). Float32: the operations round once per element; the worst stage over every shape in this file
// measures 4.3e-7 of relative L2 error, the bound is 3e-6. Bfloat16 rounds every operation's result to 8 bits of mantissa, a noise of
// about 2e-3 per operation that adds up along the chain: the worst stage measures 2.1e-2, the bound is 5e-2.
constexpr double kF32Bound = 3e-6;
constexpr double kBf16Bound = 5e-2;

std::vector<float> random_tokens(const AudioDecoderPlan& plan, std::uint32_t frames, std::uint64_t seed) {
  Lcg rng(seed);
  return random_floats(rng, std::size_t{frames} * plan.token_width(), 1.0);
}

AudioDecoder make_decoder(host::Context& ctx, const Synthetic& model, DType activation, const std::string& file_name,
                          std::unique_ptr<SafetensorsFile>& keep_file, std::unique_ptr<CheckpointAudioVaeSource>& keep_source) {
  const std::filesystem::path path = write_safetensors(file_name, model.tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  keep_file = std::make_unique<SafetensorsFile>(std::move(file).value());
  keep_source = std::make_unique<CheckpointAudioVaeSource>(*keep_file);
  Result<AudioDecoder> decoder = AudioDecoder::create(ctx, model.plan, activation, *keep_source);
  ZT_REQUIRE_OK(decoder);
  return std::move(decoder).value();
}

void decode_and_compare(DType activation, double bound, std::uint32_t frames, std::uint64_t seed, const std::string& file_name,
                        const AudioDecoderConfig& config = small_config()) {
  const AudioDecoderPlan plan = make_plan(config);
  const Synthetic model = make_synthetic(plan, activation, seed);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, activation, file_name, file, source);

  const std::vector<float> tokens = random_tokens(plan, frames, seed + 1);
  AudioDecodeOptions options;
  options.capture_stages = true;
  Result<AudioDecodeResult> run = decoder.decode(tokens, frames, options);
  ZT_REQUIRE_OK(run);
  const std::vector<Stage> want = reference_decode(model, tokens, frames);
  ZT_REQUIRE_EQ(run.value().stages.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_CHECK_EQ(run.value().stages[i].name, want[i].name);
    const double e = rel_l2(run.value().stages[i].values, want[i].values);
    worst = std::max(worst, e);
    if (!(e <= bound)) {
      zt::record_failure(__FILE__, __LINE__,
                         strf("%s, %u latent frames: stage '%s' has a relative L2 error of %.3e, the bound is %.3e", dtype_name(activation), frames,
                              want[i].name.c_str(), e, bound));
    }
  }
  std::printf("[ltx25_audio_vae] %s %u latent frames: worst stage error %.3e (bound %.1e)\n", dtype_name(activation), frames, worst, bound);
  const AudioExtent spectrogram = plan.output_extent(frames);
  ZT_CHECK(run.value().extent == spectrogram);
  ZT_CHECK_EQ(run.value().channels, plan.out_channels);
  ZT_CHECK_EQ(run.value().spectrogram.size(), spectrogram.positions() * plan.out_channels);
  ZT_CHECK(identical(run.value().spectrogram, run.value().stages.back().values));
}

}  // namespace

// ================================================================================================================== plan

ZT_TEST(ltx25_audio_vae, the_plan_of_the_22b_model_is_its_decoder) {
  const AudioDecoderPlan plan = ltx25_audio_decoder_plan();
  ZT_CHECK_EQ(plan.latent_channels, 8U);
  ZT_CHECK_EQ(plan.latent_bins, 16U);
  ZT_CHECK_EQ(plan.token_width(), 128U);
  ZT_CHECK_EQ(plan.out_channels, 2U);
  ZT_CHECK_EQ(plan.mel_bins, 64U);
  ZT_CHECK_EQ(plan.time_factor, 4U);
  ZT_CHECK(plan.norm_eps == 1e-6F);
  ZT_REQUIRE_EQ(plan.steps.size(), 16U);
  ZT_REQUIRE_EQ(plan.convs.size(), 28U);  // 56 tensors of the checkpoint: a weight and a bias each

  struct Row {
    const char* name;
    AudioStepKind kind;
    std::uint32_t in, out;
    bool shortcut;
  };
  const Row rows[16] = {
      {"conv_in", AudioStepKind::ConvIn, 8, 512, false},     {"mid_1", AudioStepKind::ResBlock, 512, 512, false},
      {"mid_2", AudioStepKind::ResBlock, 512, 512, false},   {"up2_0", AudioStepKind::ResBlock, 512, 512, false},
      {"up2_1", AudioStepKind::ResBlock, 512, 512, false},   {"up2_2", AudioStepKind::ResBlock, 512, 512, false},
      {"up2_up", AudioStepKind::Upsample, 512, 512, false},  {"up1_0", AudioStepKind::ResBlock, 512, 256, true},
      {"up1_1", AudioStepKind::ResBlock, 256, 256, false},   {"up1_2", AudioStepKind::ResBlock, 256, 256, false},
      {"up1_up", AudioStepKind::Upsample, 256, 256, false},  {"up0_0", AudioStepKind::ResBlock, 256, 128, true},
      {"up0_1", AudioStepKind::ResBlock, 128, 128, false},   {"up0_2", AudioStepKind::ResBlock, 128, 128, false},
      {"act", AudioStepKind::NormAct, 128, 128, false},      {"conv_out", AudioStepKind::ConvOut, 128, 2, false},
  };
  for (std::size_t i = 0; i < 16; ++i) {
    ZT_CHECK_EQ(plan.steps[i].name, std::string(rows[i].name));
    ZT_CHECK(plan.steps[i].kind == rows[i].kind);
    ZT_CHECK_EQ(plan.steps[i].in_channels, rows[i].in);
    ZT_CHECK_EQ(plan.steps[i].out_channels, rows[i].out);
    ZT_CHECK_EQ(plan.steps[i].shortcut, rows[i].shortcut);
  }

  // the key stems and the shapes of the checkpoint's tensors (the listing of the file: [out, in, k0, k1])
  const auto conv = [&](const std::string& stem) -> const VaeConvSpec& {
    for (const VaeConvSpec& c : plan.convs) {
      if (c.stem == stem) return c;
    }
    zt::fatal(__FILE__, __LINE__, "no convolution " + stem);
  };
  ZT_CHECK_EQ(conv("conv_in").out_channels, 512U);
  ZT_CHECK_EQ(conv("conv_in").in_channels, 8U);
  ZT_CHECK_EQ(conv("conv_out").out_channels, 2U);
  ZT_CHECK_EQ(conv("conv_out").in_channels, 128U);
  ZT_CHECK_EQ(conv("mid.block_2.conv1").in_channels, 512U);
  ZT_CHECK_EQ(conv("up.1.block.0.conv1").in_channels, 512U);
  ZT_CHECK_EQ(conv("up.1.block.0.conv1").out_channels, 256U);
  ZT_CHECK_EQ(conv("up.0.block.0.conv1").in_channels, 256U);
  ZT_CHECK_EQ(conv("up.0.block.0.conv1").out_channels, 128U);
  ZT_CHECK_EQ(conv("up.0.block.0.nin_shortcut").in_channels, 256U);
  ZT_CHECK_EQ(conv("up.0.block.0.nin_shortcut").out_channels, 128U);
  ZT_CHECK((conv("up.0.block.0.nin_shortcut").kernel == std::array<std::uint32_t, 3>{1, 1, 1}));
  ZT_CHECK((conv("up.2.upsample.conv").kernel == std::array<std::uint32_t, 3>{3, 3, 1}));
  ZT_CHECK_EQ(conv("up.1.upsample.conv").out_channels, 256U);
  for (const VaeConvSpec& c : plan.convs) {
    ZT_CHECK(c.stem.find("up.0.upsample") == std::string::npos);  // the narrowest level has no upsample
    ZT_CHECK(c.stem.find("up.2.block.0.nin_shortcut") == std::string::npos);  // the widest level starts at its own width
  }
}

ZT_TEST(ltx25_audio_vae, the_plan_knows_what_a_latent_decodes_to) {
  const AudioDecoderPlan plan = ltx25_audio_decoder_plan();
  // F' latent frames give 4 F' - 3 rows of 64 mel bins: the doubling and the dropped row twice over
  ZT_CHECK(plan.decoded_extent(1) == (AudioExtent{1, 64}));
  ZT_CHECK(plan.decoded_extent(2) == (AudioExtent{5, 64}));
  ZT_CHECK(plan.decoded_extent(126) == (AudioExtent{501, 64}));
  ZT_CHECK(plan.output_extent(1) == (AudioExtent{1, 64}));
  ZT_CHECK(plan.output_extent(2) == (AudioExtent{5, 64}));
  ZT_CHECK(plan.output_extent(126) == (AudioExtent{501, 64}));
  ZT_CHECK(plan.step_output_extent(0, {7, 16}) == (AudioExtent{7, 16}));
  ZT_CHECK(plan.step_output_extent(6, {7, 16}) == (AudioExtent{13, 32}));  // up2_up
  ZT_CHECK(plan.step_output_extent(10, {13, 32}) == (AudioExtent{25, 64}));  // up1_up
  // The largest tensor is the second upsample's four copies of the level in front of it: (2 F' - 1) rows of 32 mel positions, 4 * 256
  // channels, which is (2 F' - 1) * 32768 elements; the first upsample's copies (F' rows of 16 positions, 4 * 512 channels) are F' * 32768.
  ZT_CHECK_EQ(plan.peak_elements(1), 32768ULL);
  ZT_CHECK_EQ(plan.peak_elements(2), 3ULL * 32768);
  ZT_CHECK_EQ(plan.peak_elements(126), 251ULL * 32768);
  // 8.2 million elements for a clip of about five seconds, nowhere near the operations' index limit; that is reached at 32768 frames
  ZT_CHECK(plan.peak_elements(126) < (1ULL << 31));
  ZT_CHECK(plan.peak_elements(32768) < (1ULL << 31));
  ZT_CHECK(plan.peak_elements(32769) > ((1ULL << 31) - 1));
}

ZT_TEST(ltx25_audio_vae, the_small_plan_is_what_the_reference_assumes) {
  const AudioDecoderPlan plan = small_plan();
  ZT_CHECK_EQ(plan.token_width(), 12U);
  ZT_REQUIRE_EQ(plan.steps.size(), 13U);
  ZT_CHECK_EQ(plan.convs.size(), 22U);
  ZT_CHECK(plan.decoded_extent(kSmallFrames) == (AudioExtent{9, 16}));
  ZT_CHECK(plan.output_extent(kSmallFrames) == (AudioExtent{9, 16}));
  // conv_in, mid_1, mid_2, up2_0, up2_1, up2_up, up1_0, up1_1, up1_up, up0_0, up0_1, act, conv_out
  ZT_CHECK_EQ(plan.steps[5].name, std::string("up2_up"));
  ZT_CHECK(plan.steps[5].kind == AudioStepKind::Upsample);
  ZT_CHECK_EQ(plan.steps[6].name, std::string("up1_0"));
  ZT_CHECK(plan.steps[6].shortcut);  // 12 -> 8
  ZT_CHECK(!plan.steps[7].shortcut);
  ZT_CHECK(plan.steps[8].kind == AudioStepKind::Upsample);
  ZT_CHECK_EQ(plan.steps[9].name, std::string("up0_0"));
  ZT_CHECK(plan.steps[9].shortcut);  // 8 -> 4
  ZT_CHECK_EQ(plan.steps[12].out_channels, 2U);
}

ZT_TEST(ltx25_audio_vae, the_target_is_cropped_or_padded_the_way_the_engine_does) {
  AudioDecoderConfig c = small_config();
  c.mel_bins = 12;  // narrower than the 16 the decoder makes
  ZT_CHECK(make_plan(c).output_extent(kSmallFrames) == (AudioExtent{9, 12}));
  c.mel_bins = 20;  // wider
  ZT_CHECK(make_plan(c).output_extent(kSmallFrames) == (AudioExtent{9, 20}));
  c = small_config();
  c.time_factor = 5;  // 5 * 3 - 4 = 11 rows against the 9 decoded
  ZT_CHECK(make_plan(c).output_extent(kSmallFrames) == (AudioExtent{11, 16}));
  c.time_factor = 3;  // 3 * 3 - 2 = 7 rows
  ZT_CHECK(make_plan(c).output_extent(kSmallFrames) == (AudioExtent{7, 16}));
  c.time_factor = 1;  // no causal start to remove
  ZT_CHECK(make_plan(c).output_extent(kSmallFrames) == (AudioExtent{3, 16}));
}

ZT_TEST(ltx25_audio_vae, a_plan_that_cannot_be_built_is_refused) {
  const AudioDecoderConfig good = small_config();
  ZT_CHECK_OK(make_audio_decoder_plan(good));
  const auto refused = [&](const std::function<void(AudioDecoderConfig&)>& edit, const char* message) {
    AudioDecoderConfig c = good;
    edit(c);
    ZT_CHECK_ERR_MSG(make_audio_decoder_plan(c), Errc::InvalidArgument, message);
  };
  refused([](AudioDecoderConfig& c) { c.z_channels = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.latent_bins = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.out_channels = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.base_channels = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.mel_bins = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.time_factor = 0; }, "must not be zero");
  refused([](AudioDecoderConfig& c) { c.norm_eps = -1.0F; }, "epsilon");
  refused([](AudioDecoderConfig& c) { c.norm_eps = std::nanf(""); }, "epsilon");
  refused([](AudioDecoderConfig& c) { c.channel_multipliers.clear(); }, "at least one level");
  refused([](AudioDecoderConfig& c) { c.channel_multipliers = {1, 0, 2}; }, "multiplier");
  refused([](AudioDecoderConfig& c) { c.channel_multipliers = {1 << 30}; }, "multiplier");
  refused([](AudioDecoderConfig& c) { c.res_blocks = 65; }, "more levels or residual blocks");
  refused([](AudioDecoderConfig& c) { c.channel_multipliers.assign(17, 1); }, "more levels or residual blocks");
  // a single level has no upsample at all
  AudioDecoderConfig one = good;
  one.channel_multipliers = {2};
  one.mel_bins = 4;
  const AudioDecoderPlan plan = make_plan(one);
  for (const AudioStep& s : plan.steps) ZT_CHECK(s.kind != AudioStepKind::Upsample);
  ZT_CHECK(plan.decoded_extent(5) == (AudioExtent{5, 4}));
}

// ================================================================================================================ the reader

namespace {

// A convolution [2 out, 3 in, 2, 3] of counting values 0, 1, 2, ... in the checkpoint's order [out, in, k0, k1].
void reads_the_counting_conv(const char* type) {
  const std::uint32_t out = 2, in = 3, k0 = 2, k1 = 3;
  std::vector<float> weight(std::size_t{out} * in * k0 * k1);
  for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = static_cast<float>(i);
  const std::vector<float> bias = {0.5F, -1.5F};
  const std::string t = type;
  const auto bytes = [&](const std::vector<float>& v) { return t == "F32" ? f32_bytes(v) : t == "BF16" ? bf16_bytes(v) : f16_bytes(v); };
  const std::filesystem::path path = write_safetensors(
      "audio_vae_reader_" + t + ".safetensors",
      {{"audio_vae.decoder.c.conv.weight", t, {out, in, k0, k1}, bytes(weight)}, {"audio_vae.decoder.c.conv.bias", t, {out}, bytes(bias)}});
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());
  Result<ConvWeights> w = source.conv("c");
  ZT_REQUIRE_OK(w);
  ZT_CHECK_EQ(w.value().out_channels, out);
  ZT_CHECK_EQ(w.value().in_channels, in);
  ZT_CHECK((w.value().kernel == std::array<std::uint32_t, 3>{k0, k1, 1}));
  ZT_REQUIRE_EQ(w.value().weight.size(), weight.size());
  // native [out][k0][k1][in] from the checkpoint's [out][in][k0][k1]
  for (std::uint32_t co = 0; co < out; ++co) {
    for (std::uint32_t a = 0; a < k0; ++a) {
      for (std::uint32_t b = 0; b < k1; ++b) {
        for (std::uint32_t ci = 0; ci < in; ++ci) {
          const float want = weight[((std::size_t{co} * in + ci) * k0 + a) * k1 + b];
          const float got = w.value().weight[((std::size_t{co} * k0 + a) * k1 + b) * in + ci];
          ZT_CHECK_EQ(got, want);
        }
      }
    }
  }
  ZT_REQUIRE_EQ(w.value().bias.size(), 2U);
  ZT_CHECK_EQ(w.value().bias[0], 0.5F);
  ZT_CHECK_EQ(w.value().bias[1], -1.5F);
}

}  // namespace

ZT_TEST(ltx25_audio_vae, the_reader_permutes_a_float32_convolution_to_the_native_layout) { reads_the_counting_conv("F32"); }
ZT_TEST(ltx25_audio_vae, the_reader_permutes_a_bfloat16_convolution_to_the_native_layout) { reads_the_counting_conv("BF16"); }
ZT_TEST(ltx25_audio_vae, the_reader_permutes_a_float16_convolution_to_the_native_layout) { reads_the_counting_conv("F16"); }

ZT_TEST(ltx25_audio_vae, the_reader_refuses_what_is_not_a_2d_convolution_by_name) {
  {
    const std::filesystem::path path = write_safetensors("audio_vae_reader_empty.safetensors", {{"x", "F32", {1}, f32_bytes({0.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("conv_in"), Errc::NotFound, "audio_vae.decoder.conv_in.conv.weight");
    ZT_CHECK_ERR_MSG(source.statistic(VaeStatistic::StdOfMeans), Errc::NotFound, "audio_vae.per_channel_statistics.std-of-means");
  }
  {  // a weight without its bias
    const std::filesystem::path path = write_safetensors("audio_vae_reader_nobias.safetensors", {{"audio_vae.decoder.c.conv.weight", "F32", {1, 1, 1, 1}, f32_bytes({1.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::NotFound, "audio_vae.decoder.c.conv.bias");
  }
  {  // the 3D weight of the video decoder is not this decoder's
    const std::filesystem::path path = write_safetensors(
        "audio_vae_reader_rank5.safetensors",
        {{"audio_vae.decoder.c.conv.weight", "F32", {1, 1, 1, 1, 1}, f32_bytes({1.0F})}, {"audio_vae.decoder.c.conv.bias", "F32", {1}, f32_bytes({0.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::InvalidArgument, "rank 5");
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::InvalidArgument, "[out, in, k0, k1]");
  }
  {  // an integer weight
    const std::filesystem::path path = write_safetensors(
        "audio_vae_reader_i8.safetensors",
        {{"audio_vae.decoder.c.conv.weight", "I8", {1, 1, 1, 1}, {1}}, {"audio_vae.decoder.c.conv.bias", "F32", {1}, f32_bytes({0.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::Unsupported, "I8");
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::Unsupported, "the audio decoder reads");
  }
  {  // a bias that does not match
    const std::filesystem::path path = write_safetensors(
        "audio_vae_reader_bias.safetensors",
        {{"audio_vae.decoder.c.conv.weight", "F32", {2, 1, 1, 1}, f32_bytes({1.0F, 2.0F})}, {"audio_vae.decoder.c.conv.bias", "F32", {3}, f32_bytes({0.0F, 0.0F, 0.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::InvalidArgument, "one bias per output channel");
  }
  {  // other prefixes
    const std::filesystem::path path = write_safetensors(
        "audio_vae_reader_prefix.safetensors",
        {{"model.c.conv.weight", "F32", {1, 1, 1, 1}, f32_bytes({1.0F})}, {"model.c.conv.bias", "F32", {1}, f32_bytes({0.0F})}});
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointAudioVaeSource other(file.value(), "model.", "stats.");
    ZT_CHECK_OK(other.conv("c"));
    ZT_CHECK_ERR_MSG(other.statistic(VaeStatistic::MeanOfMeans), Errc::NotFound, "stats.mean-of-means");
  }
}

// ======================================================================================================== the decoder

ZT_TEST(ltx25_audio_vae, the_decoder_matches_a_float64_reference_in_float32) {
  decode_and_compare(DType::F32, kF32Bound, kSmallFrames, 41, "audio_vae_f32.safetensors");
}

ZT_TEST(ltx25_audio_vae, the_decoder_in_bfloat16_stays_close_to_the_reference) {
  decode_and_compare(DType::BF16, kBf16Bound, kSmallFrames, 42, "audio_vae_bf16.safetensors");
}

ZT_TEST(ltx25_audio_vae, clips_of_other_lengths_decode_against_the_reference_too) {
  std::uint64_t seed = 50;
  // one frame: the causal start alone; two: the first row of every doubling is dropped; longer ones over the whole of the network
  for (const std::uint32_t frames : {1U, 2U, 5U, 7U}) decode_and_compare(DType::F32, kF32Bound, frames, seed++, "audio_vae_lengths.safetensors");
}

ZT_TEST(ltx25_audio_vae, the_result_is_cropped_and_zero_padded_to_the_target_like_the_engines) {
  std::uint64_t seed = 60;
  const std::array<std::array<std::uint32_t, 2>, 5> variants{{{16, 4}, {12, 4}, {20, 4}, {16, 5}, {16, 3}}};  // {mel bins, time factor}
  for (const auto& v : variants) {
    AudioDecoderConfig c = small_config();
    c.mel_bins = v[0];
    c.time_factor = v[1];
    decode_and_compare(DType::F32, kF32Bound, kSmallFrames, seed++, "audio_vae_fit.safetensors", c);
  }
  // the padded region is exactly zero
  AudioDecoderConfig c = small_config();
  c.mel_bins = 20;
  c.time_factor = 5;
  const AudioDecoderPlan plan = make_plan(c);
  const Synthetic model = make_synthetic(plan, DType::F32, seed);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, DType::F32, "audio_vae_zero_pad.safetensors", file, source);
  const std::vector<float> tokens = random_tokens(plan, kSmallFrames, seed + 1);
  Result<AudioDecodeResult> run = decoder.decode(tokens, kSmallFrames);
  ZT_REQUIRE_OK(run);
  ZT_CHECK(run.value().extent == (AudioExtent{11, 20}));
  const AudioDecodeResult& r = run.value();
  for (std::uint32_t t = 0; t < r.extent.frames; ++t) {
    for (std::uint32_t f = 0; f < r.extent.bins; ++f) {
      const bool padded = t >= 9 || f >= 16;
      for (std::uint32_t ch = 0; ch < r.channels; ++ch) {
        const float v = r.spectrogram[(std::size_t{t} * r.extent.bins + f) * r.channels + ch];
        if (padded) ZT_CHECK_EQ(v, 0.0F);
      }
    }
  }
}

namespace {

// The un-normalise step on its own: tokens laid out [frames][channel * bins + mel position] come out as [frames][mel position][channel].
void checks_the_token_layout(DType activation) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, activation, 70);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, activation, "audio_vae_layout.safetensors", file, source);
  const std::uint32_t frames = 2;
  std::vector<float> tokens(std::size_t{frames} * plan.token_width());
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<float>(i) * 0.25F - 3.0F;
  Result<std::vector<float>> got = decoder.un_normalise(tokens, frames);
  ZT_REQUIRE_OK(got);
  ZT_REQUIRE_EQ(got.value().size(), tokens.size());
  const bool narrow = activation == DType::BF16;
  const auto round = [narrow](double v) { return narrow ? static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(v)))) : static_cast<double>(static_cast<float>(v)); };
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t f = 0; f < plan.latent_bins; ++f) {
      for (std::uint32_t c = 0; c < plan.latent_channels; ++c) {
        const std::uint32_t tc = c * plan.latent_bins + f;
        const double x = round(tokens[std::size_t{t} * plan.token_width() + tc]);
        const double want = round(round(x * model.std_of_means[tc]) + model.mean_of_means[tc]);
        const float have = got.value()[(std::size_t{t} * plan.latent_bins + f) * plan.latent_channels + c];
        // float32 products and sums of float32 values: the same single roundings, so equal up to the product being formed in double here
        if (std::fabs(static_cast<double>(have) - want) > (narrow ? 0.0 : 1e-6 * (1.0 + std::fabs(want)))) {
          zt::record_failure(__FILE__, __LINE__,
                             strf("un_normalise (%s): frame %u, mel %u, channel %u is %.9g, expected %.9g", dtype_name(activation), t, f, c,
                                  static_cast<double>(have), want));
        }
      }
    }
  }
}

}  // namespace

ZT_TEST(ltx25_audio_vae, un_normalise_lays_the_tokens_out_by_mel_position_in_float32) { checks_the_token_layout(DType::F32); }
ZT_TEST(ltx25_audio_vae, un_normalise_lays_the_tokens_out_by_mel_position_in_bfloat16) { checks_the_token_layout(DType::BF16); }

namespace {

// Each step of the plan, run on its own from the capture's input to it, gives the chain's own output bit for bit.
void steps_match_the_chain(DType activation) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, activation, 80);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, activation, "audio_vae_steps.safetensors", file, source);
  const std::vector<float> tokens = random_tokens(plan, kSmallFrames, 81);
  AudioDecodeOptions options;
  options.capture_stages = true;
  Result<AudioDecodeResult> chain = decoder.decode(tokens, kSmallFrames, options);
  ZT_REQUIRE_OK(chain);
  const std::vector<BlockStage>& stages = chain.value().stages;
  ZT_REQUIRE_EQ(stages.size(), plan.steps.size() + 2);
  AudioExtent extent{kSmallFrames, plan.latent_bins};
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    Result<AudioStepResult> step = decoder.run_step(i, extent, stages[i].values);
    ZT_REQUIRE_OK(step);
    extent = plan.step_output_extent(i, extent);
    ZT_CHECK(step.value().extent == extent);
    if (!identical(step.value().values, stages[i + 1].values)) {
      zt::record_failure(__FILE__, __LINE__, strf("step %zu '%s' on its own differs from the chain's output (%s)", i, plan.steps[i].name.c_str(),
                                                  dtype_name(activation)));
    }
  }
}

}  // namespace

ZT_TEST(ltx25_audio_vae, one_step_from_the_chains_own_input_equals_the_chains_output_in_float32) { steps_match_the_chain(DType::F32); }
ZT_TEST(ltx25_audio_vae, one_step_from_the_chains_own_input_equals_the_chains_output_in_bfloat16) { steps_match_the_chain(DType::BF16); }

ZT_TEST(ltx25_audio_vae, a_decoder_is_reused_over_clips_of_different_lengths) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 90);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, DType::F32, "audio_vae_reuse.safetensors", file, source);
  AudioDecodeOptions options;
  options.capture_stages = true;
  // long, short, long again: the buffers grow once and are reused, and a clip decodes the same whatever ran before it
  std::vector<std::vector<float>> first;
  for (const std::uint32_t frames : {6U, 2U, 6U, 1U, 3U}) {
    const std::vector<float> tokens = random_tokens(plan, frames, 91 + frames);
    Result<AudioDecodeResult> run = decoder.decode(tokens, frames, options);
    ZT_REQUIRE_OK(run);
    const std::vector<Stage> want = reference_decode(model, tokens, frames);
    ZT_REQUIRE_EQ(run.value().stages.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) ZT_CHECK(rel_l2(run.value().stages[i].values, want[i].values) <= kF32Bound);
    first.push_back(run.value().spectrogram);
  }
  // the same latent twice gives bit-identical output
  const std::vector<float> tokens = random_tokens(plan, 4, 99);
  Result<AudioDecodeResult> a = decoder.decode(tokens, 4);
  Result<AudioDecodeResult> b = decoder.decode(tokens, 4);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(identical(a.value().spectrogram, b.value().spectrogram));
  ZT_CHECK(decoder.weight_bytes() > 0);
}

ZT_TEST(ltx25_audio_vae, a_profile_reports_a_time_per_step) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 95);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder decoder = make_decoder(ctx, model, DType::F32, "audio_vae_profile.safetensors", file, source);
  AudioDecodeOptions options;
  options.time_steps = true;
  Result<AudioDecodeResult> run = decoder.decode(random_tokens(plan, 3, 96), 3, options);
  ZT_REQUIRE_OK(run);
  ZT_CHECK_EQ(run.value().step_seconds.size(), plan.steps.size());
  ZT_CHECK(run.value().stages.empty());
  ZT_CHECK(run.value().seconds > 0.0);
}

// ============================================================================================================= refusals

namespace {

// Writes the synthetic checkpoint with `edit` applied to its tensors and makes a decoder from it.
Result<AudioDecoder> create_from_edited(host::Context& ctx, const std::string& file_name, DType activation,
                                        const std::function<void(std::vector<TensorSpec>&)>& edit, AudioDecoderPlan plan = small_plan()) {
  Synthetic model = make_synthetic(plan, DType::F32, 100);
  edit(model.tensors);
  static std::vector<std::unique_ptr<SafetensorsFile>> files;  // the decoders made here keep reading their source's file
  static std::vector<std::unique_ptr<CheckpointAudioVaeSource>> sources;
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(file_name, model.tensors));
  ZT_REQUIRE_OK(file);
  files.push_back(std::make_unique<SafetensorsFile>(std::move(file).value()));
  sources.push_back(std::make_unique<CheckpointAudioVaeSource>(*files.back()));
  return AudioDecoder::create(ctx, plan, activation, *sources.back());
}

TensorSpec& find_tensor(std::vector<TensorSpec>& tensors, const std::string& name) {
  for (TensorSpec& t : tensors) {
    if (t.name == name) return t;
  }
  zt::fatal(__FILE__, __LINE__, "no tensor " + name);
}

}  // namespace

ZT_TEST(ltx25_audio_vae, a_decoder_that_does_not_fit_its_checkpoint_is_refused_by_layer) {
  host::Context ctx = mock_context();
  const auto none = [](std::vector<TensorSpec>&) {};
  ZT_CHECK_OK(create_from_edited(ctx, "audio_vae_ok.safetensors", DType::F32, none));
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_f16.safetensors", DType::F16, none), Errc::Unsupported, "F32 or BF16");

  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_missing.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        const std::string name = "audio_vae.decoder.up.1.upsample.conv.conv.bias";
                                        t.erase(std::remove_if(t.begin(), t.end(), [&](const TensorSpec& s) { return s.name == name; }), t.end());
                                      }),
                   Errc::NotFound, "convolution 'up.1.upsample.conv'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_missing_shortcut.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        const std::string name = "audio_vae.decoder.up.1.block.0.nin_shortcut.conv.weight";
                                        t.erase(std::remove_if(t.begin(), t.end(), [&](const TensorSpec& s) { return s.name == name; }), t.end());
                                      }),
                   Errc::NotFound, "convolution 'up.1.block.0.nin_shortcut'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_channels.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "audio_vae.decoder.conv_in.conv.weight");
                                        w.shape = {5, 3, 3, 3};  // five outputs where the plan has twelve
                                        w.bytes.resize(5 * 3 * 9 * 4);
                                        TensorSpec& b = find_tensor(t, "audio_vae.decoder.conv_in.conv.bias");  // a consistent file
                                        b.shape = {5};
                                        b.bytes.resize(5 * 4);
                                      }),
                   Errc::InvalidArgument, "the plan needs [12, 3, 3 x 3]");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_kernel.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "audio_vae.decoder.conv_in.conv.weight");
                                        w.shape = {12, 3, 1, 3};  // a kernel one row long where the plan has three
                                        w.bytes.resize(12 * 3 * 3 * 4);
                                      }),
                   Errc::InvalidArgument, "convolution 'conv_in'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_shortcut_kernel.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "audio_vae.decoder.up.1.block.0.nin_shortcut.conv.weight");
                                        w.shape = {8, 12, 3, 3};  // a 3 x 3 shortcut where the plan has the 1 x 1
                                        w.bytes.resize(8 * 12 * 9 * 4);
                                      }),
                   Errc::InvalidArgument, "convolution 'up.1.block.0.nin_shortcut'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_i8.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "audio_vae.decoder.conv_out.conv.weight");
                                        w.dtype = "I8";
                                        w.bytes.resize(w.bytes.size() / 4);
                                      }),
                   Errc::Unsupported, "convolution 'conv_out'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "audio_vae_stats.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& s = find_tensor(t, "audio_vae.per_channel_statistics.mean-of-means");
                                        s.shape = {5};
                                        s.bytes.resize(5 * 4);
                                      }),
                   Errc::InvalidArgument, "per-channel statistics");
  ZT_CHECK_ERR(create_from_edited(ctx, "audio_vae_no_stats.safetensors", DType::F32,
                                  [](std::vector<TensorSpec>& t) {
                                    t.erase(std::remove_if(t.begin(), t.end(), [](const TensorSpec& s) { return s.name.find("per_channel") != std::string::npos; }),
                                            t.end());
                                  }),
               Errc::NotFound);
}

ZT_TEST(ltx25_audio_vae, a_plan_that_does_not_hold_together_is_refused) {
  host::Context ctx = mock_context();
  const auto bad_plan = [&](const std::function<void(AudioDecoderPlan&)>& edit, Errc code, const char* message) {
    AudioDecoderPlan plan = small_plan();
    edit(plan);
    // the weights come from the unedited plan: the refusal must come from the plan itself
    Synthetic model = make_synthetic(small_plan(), DType::F32, 101);
    static std::vector<std::unique_ptr<SafetensorsFile>> files;
    static std::vector<std::unique_ptr<CheckpointAudioVaeSource>> sources;
    // one file per case: the earlier ones stay mapped, and a mapped file cannot be written over on Windows
    static int serial = 0;
    Result<SafetensorsFile> file =
        SafetensorsFile::open(write_safetensors("audio_vae_plan_edit_" + std::to_string(serial++) + ".safetensors", model.tensors));
    ZT_REQUIRE_OK(file);
    files.push_back(std::make_unique<SafetensorsFile>(std::move(file).value()));
    sources.push_back(std::make_unique<CheckpointAudioVaeSource>(*files.back()));
    ZT_CHECK_ERR_MSG(AudioDecoder::create(ctx, plan, DType::F32, *sources.back()), code, message);
  };
  // the steps of the small plan: conv_in 0, mid_1 1, mid_2 2, up2_0 3, up2_1 4, up2_up 5, up1_0 6 (shortcut), up1_1 7, up1_up 8, up0_0 9
  // (shortcut), up0_1 10, act 11, conv_out 12
  bad_plan([](AudioDecoderPlan& p) { p.steps.clear(); }, Errc::InvalidArgument, "no steps");
  bad_plan([](AudioDecoderPlan& p) { p.latent_bins = 0; }, Errc::InvalidArgument, "zero channel count");
  bad_plan([](AudioDecoderPlan& p) { p.steps[1].first_conv = 999; }, Errc::InvalidArgument, "convolutions the plan does not have");
  bad_plan([](AudioDecoderPlan& p) { p.steps[1].out_channels += 1; }, Errc::InvalidArgument, "the step needs");
  bad_plan([](AudioDecoderPlan& p) { p.steps[6].shortcut = false; }, Errc::InvalidArgument, "has no shortcut");
  bad_plan([](AudioDecoderPlan& p) { p.steps[0].in_channels = 5; }, Errc::InvalidArgument, "the step needs");
  bad_plan([](AudioDecoderPlan& p) { p.steps[2].in_channels = 7; p.steps[2].out_channels = 7; }, Errc::InvalidArgument, "the step needs");
  // an upsample drops the first row by padding one row less, which needs at least two time taps
  bad_plan([](AudioDecoderPlan& p) { p.convs[p.steps[5].first_conv].kernel = {1, 1, 1}; }, Errc::InvalidArgument, "cannot run");
  bad_plan([](AudioDecoderPlan& p) { p.convs[p.steps[1].first_conv].kernel = {3, 3, 3}; }, Errc::InvalidArgument, "cannot run");
  bad_plan([](AudioDecoderPlan& p) { p.steps[11].out_channels = 99; }, Errc::InvalidArgument, "keeps its channel count");
  bad_plan([](AudioDecoderPlan& p) { p.steps[5].out_channels = 9; }, Errc::InvalidArgument, "keeps its channel count");
  bad_plan([](AudioDecoderPlan& p) { p.steps[3].in_channels = 11; }, Errc::InvalidArgument, "the step needs");
  bad_plan([](AudioDecoderPlan& p) { p.out_channels = 3; }, Errc::InvalidArgument, "the plan's spectrogram");
  // a chain that skips a layer: up1_1 takes 8 channels, the upsample in front of it gives 12
  bad_plan([](AudioDecoderPlan& p) { p.steps.erase(p.steps.begin() + 6); }, Errc::InvalidArgument, "the step before it gives");
}

ZT_TEST(ltx25_audio_vae, a_decode_that_cannot_run_is_refused_and_the_decoder_stays_usable) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 110);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder d = make_decoder(ctx, model, DType::F32, "audio_vae_decode_refusals.safetensors", file, source);
  const std::vector<float> tokens = random_tokens(plan, kSmallFrames, 111);
  ZT_CHECK_OK(d.decode(tokens, kSmallFrames));

  ZT_CHECK_ERR_MSG(d.decode(std::span<const float>(tokens).first(tokens.size() - 1), kSmallFrames), Errc::InvalidArgument, "latent values");
  ZT_CHECK_ERR_MSG(d.decode(tokens, 0), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.decode({}, (1U << 24) + 1), Errc::LimitExceeded, "above 16777216");
  ZT_CHECK_ERR_MSG(d.un_normalise(std::span<const float>(tokens).first(3), kSmallFrames), Errc::InvalidArgument, "latent values");

  const std::vector<float> step_input(std::size_t{kSmallFrames} * plan.latent_bins * plan.latent_channels, 0.5F);
  ZT_CHECK_ERR_MSG(d.run_step(plan.steps.size(), {kSmallFrames, plan.latent_bins}, step_input), Errc::InvalidArgument, "does not exist");
  ZT_CHECK_ERR_MSG(d.run_step(0, {kSmallFrames, plan.latent_bins}, std::span<const float>(step_input).first(step_input.size() - 1)),
                   Errc::InvalidArgument, "values");
  ZT_CHECK_ERR_MSG(d.run_step(0, {0, plan.latent_bins}, step_input), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.run_step(0, {kSmallFrames, 0}, step_input), Errc::InvalidArgument, "zero axis");

  // after every refusal the decoder still decodes, and gives what it gave before
  Result<AudioDecodeResult> again = d.decode(tokens, kSmallFrames);
  ZT_REQUIRE_OK(again);
  Result<AudioDecodeResult> once_more = d.decode(tokens, kSmallFrames);
  ZT_REQUIRE_OK(once_more);
  ZT_CHECK(identical(again.value().spectrogram, once_more.value().spectrogram));
}

ZT_TEST(ltx25_audio_vae, a_clip_too_long_for_the_operations_index_is_refused_before_anything_runs) {
  const AudioDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 120);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointAudioVaeSource> source;
  AudioDecoder d = make_decoder(ctx, model, DType::F32, "audio_vae_too_long.safetensors", file, source);
  // the second upsample's four copies are (2 F' - 1) * 8 * 32 elements here: 4.3 billion at 2^23 frames, past the operations' 2^31 - 1.
  // The geometry is judged before the data, so no latent of that size is needed (and none is made).
  const std::uint32_t frames = 1U << 23;
  ZT_CHECK(plan.peak_elements(frames) > ((1ULL << 31) - 1));
  ZT_CHECK_ERR_MSG(d.decode({}, frames), Errc::LimitExceeded, "decode it in segments");
  ZT_CHECK_ERR_MSG(d.un_normalise({}, frames), Errc::LimitExceeded, "decode it in segments");
  // the largest decode that fits is accepted by the plan's own arithmetic
  ZT_CHECK(plan.peak_elements(1U << 22) <= ((1ULL << 31) - 1));
  // the 22B decoder's limit is the 32768 frames the plan test checks, about 22 minutes of audio
  ZT_CHECK(ltx25_audio_decoder_plan().peak_elements(32768) <= ((1ULL << 31) - 1));
  ZT_CHECK(ltx25_audio_decoder_plan().peak_elements(32769) > ((1ULL << 31) - 1));
}

// ================================================================================================= the op gate (Z-267, B3)
// The audio decode asks whether the job was cancelled before every operation it queues when it is given a cancel, and its convolutions are cut along their
// time rows (their mel rows for a clip of one frame) when a gate on the context asks for it, to the same bits as the whole (the video decoder's tests hold
// the same two things: ltx25_video_vae_test).

namespace {

struct GateRig {
  AudioDecoderPlan plan = small_plan();
  Synthetic model;
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> keep_file;
  std::unique_ptr<CheckpointAudioVaeSource> keep_source;
  std::optional<AudioDecoder> decoder;

  GateRig(DType act, std::uint64_t seed, const std::string& file_name) : model(make_synthetic(plan, act, seed)) {
    decoder.emplace(make_decoder(ctx, model, act, file_name, keep_file, keep_source));
  }
};

}  // namespace

ZT_TEST(ltx25_audio_vae, a_decode_with_its_convolutions_cut_into_pieces_is_the_decode_whole_bit_for_bit) {
  for (const DType act : {DType::F32, DType::BF16}) {
    GateRig rig(act, 200, std::string("audio_slices_") + dtype_name(act) + ".safetensors");
    // time rows first, mel rows when there is one frame (and so one row of output in time)
    for (const std::uint32_t frames : {1U, 2U, 3U, 5U}) {
      const std::vector<float> tokens = random_tokens(rig.plan, frames, 201 + frames);
      SliceGate whole(1);
      rig.ctx.set_op_gate(&whole);
      Result<AudioDecodeResult> want = rig.decoder->decode(tokens, frames);
      rig.ctx.set_op_gate(nullptr);
      ZT_REQUIRE_OK(want);
      ZT_REQUIRE(!whole.convs.empty());
      for (const std::uint32_t slices : {2U, 3U, 5U, 64U}) {
        SliceGate cut(slices);
        rig.ctx.set_op_gate(&cut);
        Result<AudioDecodeResult> got = rig.decoder->decode(tokens, frames);
        rig.ctx.set_op_gate(nullptr);
        ZT_REQUIRE_OK(got);
        ZT_CHECK(got.value().extent == want.value().extent);
        ZT_CHECK(identical(got.value().spectrogram, want.value().spectrogram));  // bit for bit
        check_pieces(whole.convs, cut.convs, slices);
        ZT_CHECK_EQ(cut.asked, cut.told);
        ZT_CHECK_EQ(cut.told - cut.convs.size(), whole.told - whole.convs.size());  // the operations that are not convolutions ran once, as before
        ZT_CHECK_EQ(cut.conv_weight, whole.conv_weight);                             // the output positions of the pieces are the whole's
        ZT_CHECK(cut.convs.size() > whole.convs.size());
      }
    }
  }
}

ZT_TEST(ltx25_audio_vae, a_cancel_asked_before_every_operation_ends_the_decode_and_the_decoder_goes_on_working) {
  GateRig rig(DType::F32, 210, "audio_cancel.safetensors");
  const std::uint32_t frames = kSmallFrames;
  const std::vector<float> tokens = random_tokens(rig.plan, frames, 211);

  // how many operations a decode makes
  SliceGate census(1);
  rig.ctx.set_op_gate(&census);
  Result<AudioDecodeResult> clean = rig.decoder->decode(tokens, frames);
  rig.ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(clean);
  const std::uint32_t total = census.told;
  ZT_REQUIRE(total > 8U);

  // never cancelled: one ask per operation from the place the decode names, the spectrogram what it was, and the gate that was on the context put back
  SliceGate outer(1);
  rig.ctx.set_op_gate(&outer);
  std::uint32_t asks = 0;
  std::string site;
  const std::function<bool()> never = [&] {
    ++asks;
    site = host::current_poll_site;
    return false;
  };
  AudioDecodeOptions options;
  options.cancel = &never;
  options.run_ahead_ms = 0.0;
  Result<AudioDecodeResult> run = rig.decoder->decode(tokens, frames, options);
  ZT_REQUIRE_OK(run);
  ZT_CHECK_EQ(asks, total);
  ZT_CHECK_EQ(site, "inside the audio VAE decode");
  ZT_CHECK(identical(run.value().spectrogram, clean.value().spectrogram));
  ZT_CHECK(rig.ctx.op_gate() == &outer);
  ZT_CHECK_EQ(outer.told, 0U);
  ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);

  // a yes at the k-th ask: Cancelled from the step it landed in, no ask after it, and the decoder decodes as before
  std::size_t last_step = 0;
  for (const std::uint32_t k : {1U, 2U, 3U, total / 2, total - 1, total}) {
    std::uint32_t asked = 0;
    const std::function<bool()> yes_at_k = [&asked, k] { return ++asked == k; };
    options.cancel = &yes_at_k;
    Result<AudioDecodeResult> cancelled = rig.decoder->decode(tokens, frames, options);
    ZT_CHECK_ERR_MSG(cancelled, Errc::Cancelled, "the job was cancelled inside the audio VAE decode");
    ZT_CHECK_EQ(asked, k);
    ZT_CHECK(rig.ctx.op_gate() == &outer);
    ZT_CHECK_EQ(std::string(host::current_poll_site), "inside the audio VAE decode");
    if (!cancelled.ok()) {
      const std::size_t step = step_of(cancelled.error().message);
      ZT_CHECK(step < rig.plan.steps.size());
      ZT_CHECK(step >= last_step);
      if (k == 1U) ZT_CHECK_EQ(step, 0U);
      if (k == total) ZT_CHECK_EQ(step, rig.plan.steps.size() - 1);
      last_step = step;
    }
    rig.ctx.set_op_gate(nullptr);
    Result<AudioDecodeResult> after = rig.decoder->decode(tokens, frames);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(identical(after.value().spectrogram, clean.value().spectrogram));
    rig.ctx.set_op_gate(&outer);
  }
  rig.ctx.set_op_gate(nullptr);
}

ZT_TEST(ltx25_audio_vae, a_run_ahead_bound_of_next_to_nothing_drains_the_device_through_the_decode_and_changes_no_sample) {
  GateRig rig(DType::F32, 220, "audio_run_ahead.safetensors");
  const std::uint32_t frames = kSmallFrames;
  const std::vector<float> tokens = random_tokens(rig.plan, frames, 221);
  Result<AudioDecodeResult> clean = rig.decoder->decode(tokens, frames);
  ZT_REQUIRE_OK(clean);
  std::uint32_t asks = 0;
  const std::function<bool()> never = [&asks] {
    ++asks;
    return false;
  };
  AudioDecodeOptions options;
  options.cancel = &never;
  options.run_ahead_ms = 1e-6;  // a window of one operation, however fast the mock runs it
  Result<AudioDecodeResult> run = rig.decoder->decode(tokens, frames, options);
  ZT_REQUIRE_OK(run);
  ZT_CHECK(identical(run.value().spectrogram, clean.value().spectrogram));
  ZT_CHECK(run.value().run_ahead_drains >= 1U);
  ZT_CHECK(run.value().run_ahead_drains <= asks);
  ZT_CHECK(run.value().run_ahead_wait_seconds > 0.0);  // hundreds of drains, each a few clock ticks at least: a decode that reports none is not reporting
  ZT_CHECK(run.value().run_ahead_longest_window_ms > 0.0);
  ZT_CHECK(rig.ctx.op_gate() == nullptr);
}

ZT_TEST(ltx25_audio_vae, a_decode_with_no_cancel_is_not_paced_and_leaves_the_gate_on_the_context_alone) {
  GateRig rig(DType::F32, 230, "audio_unpaced.safetensors");
  const std::uint32_t frames = kSmallFrames;
  const std::vector<float> tokens = random_tokens(rig.plan, frames, 231);
  const std::function<bool()> empty;  // a predicate with nothing in it is no cancel either
  for (const std::function<bool()>* cancel : {static_cast<const std::function<bool()>*>(nullptr), &empty}) {
    AudioDecodeOptions options;
    options.cancel = cancel;
    options.run_ahead_ms = 5.0;  // with nothing to ask there is no bound, whatever this says
    SliceGate mine(1);
    rig.ctx.set_op_gate(&mine);
    Result<AudioDecodeResult> run = rig.decoder->decode(tokens, frames, options);
    rig.ctx.set_op_gate(nullptr);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(mine.told > 8U);  // the gate that was there saw every operation, so the decode installed none of its own
    ZT_CHECK_EQ(mine.asked, mine.told);
    ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);
    ZT_CHECK_EQ(run.value().run_ahead_wait_seconds, 0.0);
    ZT_CHECK_EQ(run.value().run_ahead_longest_window_ms, 0.0);
  }
}

// ================================================================================================= the create path (Z-267, B3)
// The audio decoder's create asks its cancel as the video decoder's does: before each convolution and between the blocks of rows it reads and copies
// (ltx25_weight_load.hpp), from "while the audio VAE's weights load". What every create owes its cancel is checked in check_create_cancel
// (ltx25_vae_test_util.hpp); the video decoder's tests hold the one ask a convolution.

ZT_TEST(ltx25_audio_vae, a_create_given_a_cancel_asks_before_every_convolution_and_a_yes_ends_it_with_nothing_kept) {
  for (const bool from_stored : {true, false}) {  // the weights made from the stored bytes (the checkpoint's own way), and from the float32 reads
    for (const DType act : {DType::F32, DType::BF16}) {
      const AudioDecoderPlan plan = small_plan();
      const Synthetic model = make_synthetic(plan, act, 230);
      Result<SafetensorsFile> file =
          SafetensorsFile::open(write_safetensors(std::string("audio_create_") + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointAudioVaeSource checkpoint(file.value());
      ReadsToFloat to_float(checkpoint);
      AudioVaeWeightSource& source = from_stored ? static_cast<AudioVaeWeightSource&>(checkpoint) : to_float;
      host::Context ctx = mock_context();
      const std::uint32_t frames = kSmallFrames;
      const std::vector<float> tokens = random_tokens(plan, frames, 231);
      // as the video decoder's (from the stored bytes: one pass over blocks of rows for a weight), and the one-hot copy convolution of each distinct upsample
      // ([4c, c] for c channels: the 2 x 2 shuffle) copied in blocks too, which no checkpoint holds and both ways make alike
      const std::function<std::uint32_t(std::uint64_t)> expected = [&plan, from_stored](std::uint64_t block) {
        std::uint32_t asks = 0;
        for (const VaeConvSpec& c : plan.convs) {
          const std::uint64_t taps = std::uint64_t{c.kernel[0]} * c.kernel[1] * c.kernel[2];
          asks += from_stored ? stored_conv_load_asks(c.out_channels, c.in_channels, taps, block)
                              : conv_load_asks(c.out_channels, c.in_channels, taps, block);
        }
        std::set<std::uint32_t> copies;
        for (const AudioStep& s : plan.steps) {
          if (s.kind == AudioStepKind::Upsample) copies.insert(s.in_channels);
        }
        for (const std::uint32_t c : copies) asks += copy_load_asks(std::uint64_t{c} * 4 * c, block);
        return asks;
      };
      check_create_cancel(
          ctx, "while the audio VAE's weights load", expected,
          [&](const std::function<bool()>* cancel) { return AudioDecoder::create(ctx, plan, act, source, cancel); },
          [&](AudioDecoder& decoder) {
            Result<AudioDecodeResult> run = decoder.decode(tokens, frames);
            ZT_CHECK_OK(run);
            return run.ok() ? run.value().spectrogram : std::vector<float>{};
          });
    }
  }
}

// A device that runs out of memory while the weights go up fails the create at the weight, the bias or the copy convolution that did not fit, and the message says
// which convolution or upsample it was, in the decoder's words in front of the device's. The walk fails each of the decoder's allocations once, in order.
ZT_TEST(ltx25_audio_vae, a_create_that_runs_out_of_device_memory_names_what_it_was_uploading) {
  for (const bool from_stored : {true, false}) {  // from the stored bytes and from the float32 reads: the same allocations in the same order
    for (const DType act : {DType::F32, DType::BF16}) {
      const AudioDecoderPlan plan = small_plan();
      const Synthetic model = make_synthetic(plan, act, 234);
      Result<SafetensorsFile> file =
          SafetensorsFile::open(write_safetensors(std::string("audio_create_full_") + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointAudioVaeSource checkpoint(file.value());
      ReadsToFloat to_float(checkpoint);
      AudioVaeWeightSource& source = from_stored ? static_cast<AudioVaeWeightSource&>(checkpoint) : to_float;
      const std::vector<std::string> failures =
          vae_test::walk_create_out_of_memory([&](host::Context& ctx) { return AudioDecoder::create(ctx, plan, act, source, nullptr); });
      // a weight and then a bias for each convolution, in the plan's order, then the copy convolution of each distinct upsample (by its channels, in the plan's order)
      std::vector<std::string> expected;
      for (const VaeConvSpec& c : plan.convs) {
        for (int twice = 0; twice < 2; ++twice) expected.push_back(strf("LTX 2.5 audio decoder, convolution '%s': upload: ", c.stem.c_str()));
      }
      std::set<std::uint32_t> copies;
      for (const AudioStep& s : plan.steps) {
        if (s.kind == AudioStepKind::Upsample && copies.insert(s.in_channels).second) {
          expected.push_back(strf("LTX 2.5 audio decoder, upsample '%s': copy convolution upload: ", s.name.c_str()));
        }
      }
      ZT_REQUIRE(!copies.empty());
      ZT_REQUIRE_EQ(failures.size(), expected.size());
      for (std::size_t i = 0; i < failures.size(); ++i) {
        ZT_CHECK(failures[i].starts_with(expected[i]));                           // the decoder's words come first ...
        ZT_CHECK(failures[i].find("the mock device has ") != std::string::npos);  // ... and the device's follow
      }
    }
  }
}

// The weights a decoder makes from the stored bytes are the weights it makes from the float32 reads, bit for bit, in each pairing of a stored type and an
// activation type: the same bytes on the device and the same spectrogram, stage by stage.
ZT_TEST(ltx25_audio_vae, a_decoder_made_from_the_stored_bytes_is_the_decoder_made_from_the_float32_reads_to_the_bit) {
  for (const DType storage : {DType::F32, DType::BF16}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const AudioDecoderPlan plan = small_plan();
      const Synthetic model = make_synthetic(plan, storage, 330);
      Result<SafetensorsFile> file = SafetensorsFile::open(
          write_safetensors(std::string("audio_stored_") + dtype_name(storage) + "_" + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointAudioVaeSource checkpoint(file.value());
      ReadsToFloat to_float(checkpoint);
      host::Context ctx = mock_context();
      Result<AudioDecoder> from_stored = AudioDecoder::create(ctx, plan, act, checkpoint);
      Result<AudioDecoder> from_floats = AudioDecoder::create(ctx, plan, act, to_float);
      ZT_REQUIRE_OK(from_stored);
      ZT_REQUIRE_OK(from_floats);
      ZT_CHECK_EQ(from_stored.value().weight_bytes(), from_floats.value().weight_bytes());
      const std::uint32_t frames = kSmallFrames;
      const std::vector<float> tokens = random_tokens(plan, frames, 331);
      AudioDecodeOptions options;
      options.capture_stages = true;
      Result<AudioDecodeResult> a = from_stored.value().decode(tokens, frames, options);
      Result<AudioDecodeResult> b = from_floats.value().decode(tokens, frames, options);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      ZT_CHECK(identical(a.value().spectrogram, b.value().spectrogram));
      ZT_REQUIRE_EQ(a.value().stages.size(), b.value().stages.size());
      ZT_CHECK(a.value().stages.size() >= plan.steps.size());  // the whole chain was kept, not its last stage
      for (std::size_t i = 0; i < a.value().stages.size(); ++i) {
        ZT_CHECK_EQ(a.value().stages[i].name, b.value().stages[i].name);
        ZT_CHECK(identical(a.value().stages[i].values, b.value().stages[i].values));
      }
    }
  }
}
