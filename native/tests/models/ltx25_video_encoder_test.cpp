// The LTX 2.5 video encoder, its plan, its weight reader's contract and its refusals, with no checkpoint: a small encoder with synthetic weights through the mock
// backend plugin, checked against a float64 implementation written in this file that shares no code with the one under test. The reference follows the engine's
// definitions of the encoder (patchify, the causal convolution, PixelNorm + SiLU, the residual block, the space-to-depth downsample with its skip connection of
// averaged channel groups and its repeated first frame, the per-channel statistics), not the operations the encoder is made of: the encoder's unshuffle and skip are
// depthwise strided convolutions with one-hot and averaging weights, and the reference does them as the index arithmetic of the rearrange they stand for. The same
// graph against the real checkpoint and the engine's own golden tensors is ltx25_video_encoder_golden_test.
//
// What is checked, in the order of the file: the plan of the 22B model and of the small one; the geometry rules; the encoder in float32 and in bfloat16 stage by
// stage; the host's steps on their own (patchify, the statistics); one step on its own against the chain; the encoder reused over extents; the refusals; the
// convolutions cut into pieces and a cancel asked before every operation; the create path (a cancel, a device out of memory, stored bytes against float32 reads).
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
#include <span>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_video_encoder.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

// ------------------------------------------------------------------------------------------------------- the reference, float64

// [frames, height, width, channels], channels last.
struct Grid {
  std::uint32_t frames{0}, height{0}, width{0}, channels{0};
  Vec v;

  Grid() = default;
  Grid(std::uint32_t f, std::uint32_t h, std::uint32_t w, std::uint32_t c)
      : frames(f), height(h), width(w), channels(c), v(std::size_t{f} * h * w * c, 0.0) {}

  std::size_t at(std::uint32_t f, std::uint32_t h, std::uint32_t w, std::uint32_t c) const {
    return ((std::size_t{f} * height + h) * width + w) * channels + c;
  }
};

// A convolution as the checkpoint stores it: weight [out][in][3][3][3], bias [out].
struct ConvRef {
  std::uint32_t out{0}, in{0};
  Vec weight;
  Vec bias;
};

// 3x3x3, stride 1, causal: the frames before the first are the first frame repeated (an output frame reads the two before it and itself), the two spatial
// axes are padded with zeros.
Grid causal_conv_ref(const Grid& x, const ConvRef& c) {
  ZT_REQUIRE_EQ(x.channels, c.in);
  Grid y(x.frames, x.height, x.width, c.out);
  for (std::uint32_t f = 0; f < x.frames; ++f) {
    for (std::uint32_t h = 0; h < x.height; ++h) {
      for (std::uint32_t w = 0; w < x.width; ++w) {
        for (std::uint32_t co = 0; co < c.out; ++co) {
          double acc = c.bias[co];
          for (std::uint32_t kf = 0; kf < 3; ++kf) {
            const std::uint32_t ff = f + kf >= 2 ? f + kf - 2 : 0;
            for (std::uint32_t kh = 0; kh < 3; ++kh) {
              if (h + kh < 1 || h + kh > x.height) continue;
              const std::uint32_t hh = h + kh - 1;
              for (std::uint32_t kw = 0; kw < 3; ++kw) {
                if (w + kw < 1 || w + kw > x.width) continue;
                const std::uint32_t ww = w + kw - 1;
                for (std::uint32_t ci = 0; ci < c.in; ++ci) {
                  const std::size_t wi = (((std::size_t{co} * c.in + ci) * 3 + kf) * 3 + kh) * 3 + kw;
                  acc += c.weight[wi] * x.v[x.at(ff, hh, ww, ci)];
                }
              }
            }
          }
          y.v[y.at(f, h, w, co)] = acc;
        }
      }
    }
  }
  return y;
}

// silu(x / sqrt(mean over the channels of x^2 + eps)) at every position.
Grid norm_silu_ref(const Grid& x, double eps) {
  Grid y = x;
  const std::size_t positions = std::size_t{x.frames} * x.height * x.width;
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

// x + conv2(silu(norm(conv1(silu(norm(x))))))
Grid residual_ref(const Grid& x, const ConvRef& conv1, const ConvRef& conv2, double eps) {
  Grid h = causal_conv_ref(norm_silu_ref(x, eps), conv1);
  h = causal_conv_ref(norm_silu_ref(h, eps), conv2);
  Grid y = x;
  for (std::size_t i = 0; i < y.v.size(); ++i) y.v[i] += h.v[i];
  return y;
}

// "b c (f p) (h q) (w r) -> b (c p r q) f h w" with p = 1 and q = r = patch: the width offset (r) comes before the height offset (q).
Grid patchify_ref(const Grid& x, std::uint32_t patch) {
  ZT_REQUIRE_EQ(x.height % patch, 0U);
  ZT_REQUIRE_EQ(x.width % patch, 0U);
  Grid y(x.frames, x.height / patch, x.width / patch, x.channels * patch * patch);
  for (std::uint32_t f = 0; f < x.frames; ++f) {
    for (std::uint32_t h = 0; h < x.height; ++h) {
      for (std::uint32_t w = 0; w < x.width; ++w) {
        for (std::uint32_t c = 0; c < x.channels; ++c) {
          const std::uint32_t channel = (c * patch + w % patch) * patch + h % patch;
          y.v[y.at(f, h / patch, w / patch, channel)] = x.v[x.at(f, h, w, c)];
        }
      }
    }
  }
  return y;
}

// "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w"
Grid space_to_depth_ref(const Grid& x, const std::array<std::uint32_t, 3>& s) {
  ZT_REQUIRE_EQ(x.frames % s[0], 0U);
  ZT_REQUIRE_EQ(x.height % s[1], 0U);
  ZT_REQUIRE_EQ(x.width % s[2], 0U);
  Grid y(x.frames / s[0], x.height / s[1], x.width / s[2], x.channels * s[0] * s[1] * s[2]);
  for (std::uint32_t f = 0; f < x.frames; ++f) {
    for (std::uint32_t h = 0; h < x.height; ++h) {
      for (std::uint32_t w = 0; w < x.width; ++w) {
        for (std::uint32_t c = 0; c < x.channels; ++c) {
          const std::uint32_t channel = ((c * s[0] + f % s[0]) * s[1] + h % s[1]) * s[2] + w % s[2];
          y.v[y.at(f / s[0], h / s[1], w / s[2], channel)] = x.v[x.at(f, h, w, c)];
        }
      }
    }
  }
  return y;
}

// SpaceToDepthDownsample: the first frame is repeated once when the block halves the frames; the skip is the space-to-depth of that with the mean taken over every
// `group` consecutive channels, and the main path is the space-to-depth of the causal convolution of it; their sum is the result.
Grid downsample_ref(const Grid& x, const ConvRef& conv, const std::array<std::uint32_t, 3>& stride, std::uint32_t group) {
  Grid repeated = x;
  if (stride[0] == 2) {
    repeated = Grid(x.frames + 1, x.height, x.width, x.channels);
    const std::size_t frame = std::size_t{x.height} * x.width * x.channels;
    std::copy(x.v.begin(), x.v.begin() + static_cast<std::ptrdiff_t>(frame), repeated.v.begin());
    std::copy(x.v.begin(), x.v.end(), repeated.v.begin() + static_cast<std::ptrdiff_t>(frame));
  }
  const Grid shuffled = space_to_depth_ref(repeated, stride);
  ZT_REQUIRE_EQ(shuffled.channels % group, 0U);
  Grid skip(shuffled.frames, shuffled.height, shuffled.width, shuffled.channels / group);
  const std::size_t positions = std::size_t{shuffled.frames} * shuffled.height * shuffled.width;
  for (std::size_t p = 0; p < positions; ++p) {
    for (std::uint32_t c = 0; c < skip.channels; ++c) {
      double sum = 0.0;
      for (std::uint32_t k = 0; k < group; ++k) sum += shuffled.v[p * shuffled.channels + std::size_t{c} * group + k];
      skip.v[p * skip.channels + c] = sum / static_cast<double>(group);
    }
  }
  Grid y = space_to_depth_ref(causal_conv_ref(repeated, conv), stride);
  ZT_REQUIRE_EQ(y.channels, skip.channels);
  ZT_REQUIRE_EQ(y.v.size(), skip.v.size());
  for (std::size_t i = 0; i < y.v.size(); ++i) y.v[i] += skip.v[i];
  return y;
}

// ------------------------------------------------------------------------------------------------------------ a small encoder

// 4 latent channels, 8 features, patch 2: conv_in (12 -> 8), res(1), a downsample (1, 2, 2) 8 -> 16 whose skip averages groups of 2, res(2), a downsample (2, 1, 1)
// 16 -> 32 (groups of 1: the skip is the shuffle itself), res(1), a downsample (2, 2, 2) 32 -> 64 with groups of 4, res(1), a downsample (2, 2, 2) 64 -> 64 with groups of 8,
// res(1), PixelNorm + SiLU, conv_out (64 -> 5), the statistics. Every kind of step, every shuffle and group size the real encoder has, the frames halved three times.
VideoEncoderPlan small_plan() {
  using K = EncoderBlockSpec::Kind;
  const std::array<EncoderBlockSpec, 9> blocks{{
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {1, 2, 2}, 2},
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 1, 1}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 1},
      {K::Res, 1, {1, 1, 1}, 1},
  }};
  Result<VideoEncoderPlan> plan = make_video_encoder_plan(4, 8, blocks, 3, 2);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

// An encoder small enough for the walk of a device that runs out of memory (its weights fit a mebibyte, the pretend device of ltx25_vae_test_util.hpp): 2 latent
// channels, 4 features, patch 2, res(1), a downsample (1, 2, 2) 4 -> 8, res(1), a downsample (2, 2, 2) 8 -> 8 with groups of 8 (one convolution output, whose
// shuffle is all eight channels), res(1).
VideoEncoderPlan tiny_plan() {
  using K = EncoderBlockSpec::Kind;
  const std::array<EncoderBlockSpec, 5> blocks{{
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {1, 2, 2}, 2},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 1},
      {K::Res, 1, {1, 1, 1}, 1},
  }};
  Result<VideoEncoderPlan> plan = make_video_encoder_plan(2, 4, blocks, 3, 2);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

struct Synthetic {
  VideoEncoderPlan plan;
  std::map<std::string, ConvRef> convs;  // by stem
  Vec std_of_means, mean_of_means;
  std::vector<TensorSpec> tensors;       // the file's contents, in the checkpoint's names and layout
};

// Weights that keep the activations of order one; with BF16 storage every value is rounded to bfloat16 first, so the file and the reference hold the same numbers.
Synthetic make_synthetic(const VideoEncoderPlan& plan, DType storage, std::uint64_t seed) {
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
    const std::vector<float> weight =
        keep(random_floats(rng, std::size_t{spec.out_channels} * spec.in_channels * 27, 1.5 / std::sqrt(27.0 * spec.in_channels)));
    const std::vector<float> bias = keep(random_floats(rng, spec.out_channels, 0.2));
    ConvRef ref;
    ref.out = spec.out_channels;
    ref.in = spec.in_channels;
    ref.weight = widen(weight);
    ref.bias = widen(bias);
    m.convs[spec.stem] = std::move(ref);
    m.tensors.push_back({"encoder." + spec.stem + ".conv.weight", type, {spec.out_channels, spec.in_channels, 3, 3, 3}, bytes(weight)});
    m.tensors.push_back({"encoder." + spec.stem + ".conv.bias", type, {spec.out_channels}, bytes(bias)});
  }
  std::vector<float> std_values(plan.latent_channels), mean_values(plan.latent_channels);
  for (std::uint32_t c = 0; c < plan.latent_channels; ++c) {
    std_values[c] = static_cast<float>(1.0 + 0.5 * rng.next());
    mean_values[c] = static_cast<float>(0.5 * rng.next());
  }
  std_values = keep(std_values);
  mean_values = keep(mean_values);
  m.std_of_means = widen(std_values);
  m.mean_of_means = widen(mean_values);
  m.tensors.push_back({"per_channel_statistics.std-of-means", type, {plan.latent_channels}, bytes(std_values)});
  m.tensors.push_back({"per_channel_statistics.mean-of-means", type, {plan.latent_channels}, bytes(mean_values)});
  return m;
}

struct Stage {
  std::string name;
  Vec values;
};

// The whole encode in float64, with the stages a capture returns.
std::vector<Stage> reference_encode(const Synthetic& m, const std::vector<float>& pixels, VideoExtent extent) {
  const VideoEncoderPlan& plan = m.plan;
  const double eps = static_cast<double>(plan.norm_eps);
  std::vector<Stage> stages;
  Grid x(extent.frames, extent.height, extent.width, plan.pixel_channels);
  for (std::size_t i = 0; i < x.v.size(); ++i) x.v[i] = static_cast<double>(pixels[i]);
  for (const EncoderStep& s : plan.steps) {
    const auto conv = [&](std::uint32_t index) -> const ConvRef& { return m.convs.at(plan.convs[index].stem); };
    switch (s.kind) {
      case EncoderStepKind::Patchify: x = patchify_ref(x, plan.patch); break;
      case EncoderStepKind::ConvIn:
      case EncoderStepKind::ConvOut: x = causal_conv_ref(x, conv(s.first_conv)); break;
      case EncoderStepKind::ResBlocks:
        for (std::uint32_t l = 0; l < s.layers; ++l) x = residual_ref(x, conv(s.first_conv + 2 * l), conv(s.first_conv + 2 * l + 1), eps);
        break;
      case EncoderStepKind::Downsample: x = downsample_ref(x, conv(s.first_conv), s.stride, s.group_size); break;
      case EncoderStepKind::NormAct: x = norm_silu_ref(x, eps); break;
      case EncoderStepKind::Normalise: {
        Grid latent(x.frames, x.height, x.width, plan.latent_channels);
        const std::size_t positions = std::size_t{x.frames} * x.height * x.width;
        for (std::size_t p = 0; p < positions; ++p) {
          for (std::uint32_t c = 0; c < plan.latent_channels; ++c) {
            latent.v[p * plan.latent_channels + c] = (x.v[p * x.channels + c] - m.mean_of_means[c]) / m.std_of_means[c];
          }
        }
        x = std::move(latent);
        break;
      }
    }
    stages.push_back({s.name, x.v});
  }
  return stages;
}

constexpr VideoExtent kSmallPixels{9, 32, 48};  // 9 -> 5 -> 3 -> 2 frames, 32 / 16 rows, 48 / 16 columns
constexpr VideoExtent kSmallLatent{2, 2, 3};
constexpr VideoExtent kSmallPicture{1, 32, 32};

// Pixels as the engine feeds them: in [-1, 1], and exactly what the activation type holds.
std::vector<float> make_pixels(VideoExtent extent, std::uint32_t channels, DType activation, std::uint64_t seed) {
  Lcg rng(seed);
  std::vector<float> pixels = random_floats(rng, extent.positions() * channels, 1.0);
  if (activation == DType::BF16) {
    for (float& v : pixels) v = bf16_to_f32(f32_to_bf16(v));
  }
  return pixels;
}

// ------------------------------------------------------------------------------------------------------------------- bounds
// Both bounds are what this small encoder measures, with a margin of about three (the stage goldens against the real checkpoint have their own bounds, from the
// engine's own noise). Float32: the operations round once per element. Bfloat16 rounds every operation's result to 8 bits of mantissa, a noise of about 2e-3 per
// operation that adds up along the chain.
constexpr double kF32Bound = 3e-6;
constexpr double kBf16Bound = 5e-2;

// An encoder over the synthetic checkpoint `model`, with everything it needs to stay alive.
struct Rig {
  VideoEncoderPlan plan;
  Synthetic model;
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> file;
  std::unique_ptr<CheckpointVideoVaeSource> source;
  std::optional<VideoEncoder> encoder;

  Rig(DType act, std::uint64_t seed, const std::string& file_name, DType storage) : plan(small_plan()), model(make_synthetic(plan, storage, seed)) {
    Result<SafetensorsFile> opened = SafetensorsFile::open(write_safetensors(file_name, model.tensors));
    ZT_REQUIRE_OK(opened);
    file = std::make_unique<SafetensorsFile>(std::move(opened).value());
    source = std::make_unique<CheckpointVideoVaeSource>(*file, "encoder.");
    Result<VideoEncoder> made = VideoEncoder::create(ctx, plan, act, *source);
    ZT_REQUIRE_OK(made);
    encoder.emplace(std::move(made).value());
  }
  Rig(DType act, std::uint64_t seed, const std::string& file_name) : Rig(act, seed, file_name, act) {}
  std::vector<float> pixels(VideoExtent extent, std::uint64_t seed) const { return make_pixels(extent, plan.pixel_channels, encoder->activation(), seed); }
};

void encode_and_compare(DType activation, double bound, VideoExtent extent, std::uint64_t seed, const std::string& file_name) {
  Rig rig(activation, seed, file_name);
  const std::vector<float> pixels = rig.pixels(extent, seed + 1);
  VideoEncodeOptions options;
  options.capture_stages = true;
  Result<VideoEncodeResult> run = rig.encoder->encode(pixels, extent, options);
  ZT_REQUIRE_OK(run);
  const std::vector<Stage> want = reference_encode(rig.model, pixels, extent);
  ZT_REQUIRE_EQ(run.value().stages.size(), want.size());
  ZT_REQUIRE_EQ(run.value().stages.size(), rig.plan.steps.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_CHECK_EQ(run.value().stages[i].name, want[i].name);
    const double e = rel_l2(run.value().stages[i].values, want[i].values);
    worst = std::max(worst, e);
    if (!(e <= bound)) {
      zt::record_failure(__FILE__, __LINE__,
                         strf("%s, pixels %u x %u x %u: stage '%s' has a relative L2 error of %.3e, the bound is %.3e", dtype_name(activation),
                              extent.frames, extent.height, extent.width, want[i].name.c_str(), e, bound));
    }
  }
  std::printf("[ltx25_video_encoder] %s pixels %ux%ux%u: worst stage error %.3e (bound %.1e)\n", dtype_name(activation), extent.frames, extent.height,
              extent.width, worst, bound);
  const VideoExtent latent = rig.plan.output_extent(extent);
  ZT_CHECK(run.value().extent == latent);
  ZT_CHECK_EQ(run.value().latent.size(), latent.positions() * rig.plan.latent_channels);
  ZT_CHECK(identical(run.value().latent, run.value().stages.back().values));
}

}  // namespace

// ======================================================================================================================= the plan

ZT_TEST(ltx25_video_encoder, the_plan_of_the_22b_model_is_its_encoder) {
  const VideoEncoderPlan plan = ltx25_video_encoder_plan();
  ZT_CHECK_EQ(plan.latent_channels, 128U);
  ZT_CHECK_EQ(plan.pixel_channels, 3U);
  ZT_CHECK_EQ(plan.patch, 4U);
  ZT_CHECK_EQ(plan.extra_channels, 1U);
  ZT_CHECK(plan.norm_eps == 1e-8F);
  ZT_REQUIRE_EQ(plan.steps.size(), std::size_t{14});  // patchify, conv_in, nine blocks, act, conv_out, the statistics

  struct Want {
    EncoderStepKind kind;
    const char* name;
    std::uint32_t in, out, layers, conv_out;
    std::array<std::uint32_t, 3> stride;
    std::uint32_t group;
  };
  using K = EncoderStepKind;
  const std::array<Want, 14> want{{
      {K::Patchify, "patchify", 3, 48, 0, 0, {1, 4, 4}, 1},
      {K::ConvIn, "conv_in", 48, 128, 0, 0, {1, 1, 1}, 1},
      {K::ResBlocks, "d0", 128, 128, 4, 0, {1, 1, 1}, 1},
      {K::Downsample, "d1", 128, 256, 0, 64, {1, 2, 2}, 2},
      {K::ResBlocks, "d2", 256, 256, 6, 0, {1, 1, 1}, 1},
      {K::Downsample, "d3", 256, 512, 0, 256, {2, 1, 1}, 1},
      {K::ResBlocks, "d4", 512, 512, 4, 0, {1, 1, 1}, 1},
      {K::Downsample, "d5", 512, 1024, 0, 128, {2, 2, 2}, 4},
      {K::ResBlocks, "d6", 1024, 1024, 2, 0, {1, 1, 1}, 1},
      {K::Downsample, "d7", 1024, 1024, 0, 128, {2, 2, 2}, 8},
      {K::ResBlocks, "d8", 1024, 1024, 2, 0, {1, 1, 1}, 1},
      {K::NormAct, "act", 1024, 1024, 0, 0, {1, 1, 1}, 1},
      {K::ConvOut, "conv_out", 1024, 129, 0, 0, {1, 1, 1}, 1},
      {K::Normalise, "latent", 129, 128, 0, 0, {1, 1, 1}, 1},
  }};
  for (std::size_t i = 0; i < want.size(); ++i) {
    const EncoderStep& s = plan.steps[i];
    ZT_CHECK(s.kind == want[i].kind);
    ZT_CHECK_EQ(s.name, std::string(want[i].name));
    ZT_CHECK_EQ(s.in_channels, want[i].in);
    ZT_CHECK_EQ(s.out_channels, want[i].out);
    ZT_CHECK_EQ(s.layers, want[i].layers);
    ZT_CHECK_EQ(s.conv_out_channels, want[i].conv_out);
    ZT_CHECK((s.stride == want[i].stride));
    ZT_CHECK_EQ(s.group_size, want[i].group);
  }

  // every convolution has its key stem in the checkpoint and the shape the checkpoint has (read off the file's header: 84 tensors, 318,936,897 weights and biases)
  ZT_REQUIRE_EQ(plan.convs.size(), std::size_t{42});
  std::uint64_t elements = 0;
  for (const VaeConvSpec& c : plan.convs) {
    ZT_CHECK((c.kernel == std::array<std::uint32_t, 3>{3, 3, 3}));
    elements += std::uint64_t{c.out_channels} * c.in_channels * 27 + c.out_channels;
  }
  ZT_CHECK_EQ(elements, std::uint64_t{318936897});
  const auto stem = [&](std::uint32_t index) -> const VaeConvSpec& { return plan.convs[index]; };
  ZT_CHECK_EQ(stem(0).stem, std::string("conv_in"));
  ZT_CHECK(stem(0).in_channels == 48 && stem(0).out_channels == 128);
  ZT_CHECK_EQ(stem(plan.steps[2].first_conv).stem, std::string("down_blocks.0.res_blocks.0.conv1"));
  ZT_CHECK_EQ(stem(plan.steps[2].first_conv + 7).stem, std::string("down_blocks.0.res_blocks.3.conv2"));
  const std::array<std::pair<std::size_t, std::pair<std::uint32_t, std::uint32_t>>, 4> downs{
      {{3, {128, 64}}, {5, {256, 256}}, {7, {512, 128}}, {9, {1024, 128}}}};
  for (const auto& [step, shape] : downs) {
    const VaeConvSpec& c = stem(plan.steps[step].first_conv);
    ZT_CHECK_EQ(c.stem, "down_blocks." + std::to_string(step - 2) + ".conv");
    ZT_CHECK_EQ(c.in_channels, shape.first);
    ZT_CHECK_EQ(c.out_channels, shape.second);
  }
  ZT_CHECK_EQ(plan.convs.back().stem, std::string("conv_out"));
  ZT_CHECK(plan.convs.back().in_channels == 1024 && plan.convs.back().out_channels == 129);

  ZT_CHECK_EQ(plan.temporal_scale(), 8U);
  ZT_CHECK((plan.spatial_scale() == std::array<std::uint32_t, 2>{32, 32}));
}

ZT_TEST(ltx25_video_encoder, the_plan_knows_what_pixels_encode_to) {
  const VideoEncoderPlan plan = ltx25_video_encoder_plan();
  ZT_CHECK((plan.output_extent({1, 512, 832}) == VideoExtent{1, 16, 26}));       // a picture: one latent frame
  ZT_CHECK((plan.output_extent({9, 64, 64}) == VideoExtent{2, 2, 2}));
  ZT_CHECK((plan.output_extent({121, 512, 768}) == VideoExtent{16, 16, 24}));    // 1 + 8 * 15 frames
  ZT_CHECK((plan.output_extent({361, 704, 1280}) == VideoExtent{46, 22, 40}));
  // the largest tensor is conv_in's: every 4 x 4 patch is a position of 128 channels, and nothing after it is larger
  ZT_CHECK_EQ(plan.peak_elements({1, 512, 832}), std::uint64_t{128} * 208 * 128);
  ZT_CHECK_EQ(plan.peak_elements({9, 64, 64}), std::uint64_t{9} * 16 * 16 * 128);
  // one frame more or less changes what the first frame's repeat does, and the extent step by step is what the shuffles make of it
  VideoExtent e{9, 64, 96};
  const std::array<VideoExtent, 14> steps{{{9, 16, 24}, {9, 16, 24}, {9, 16, 24}, {9, 8, 12}, {9, 8, 12}, {5, 8, 12}, {5, 8, 12}, {3, 4, 6}, {3, 4, 6}, {2, 2, 3},
                                          {2, 2, 3}, {2, 2, 3}, {2, 2, 3}, {2, 2, 3}}};
  for (std::size_t i = 0; i < steps.size(); ++i) {
    e = plan.step_output_extent(i, e);
    ZT_CHECK(e == steps[i]);
  }
}

ZT_TEST(ltx25_video_encoder, the_small_plan_is_what_the_reference_assumes) {
  const VideoEncoderPlan plan = small_plan();
  ZT_REQUIRE_EQ(plan.steps.size(), std::size_t{14});
  ZT_CHECK_EQ(plan.steps[1].out_channels, 8U);
  // the downsamples: (1, 2, 2) 8 -> 16 with 4 convolution outputs and groups of 2, (2, 1, 1) 16 -> 32 with 16 and groups of 1, (2, 2, 2) 32 -> 64 with 8 and groups
  // of 4, (2, 2, 2) 64 -> 64 with 8 and groups of 8
  struct Down {
    std::size_t step;
    std::uint32_t out, conv_out, group;
  };
  for (const Down& d : {Down{3, 16, 4, 2}, Down{5, 32, 16, 1}, Down{7, 64, 8, 4}, Down{9, 64, 8, 8}}) {
    ZT_CHECK(plan.steps[d.step].kind == EncoderStepKind::Downsample);
    ZT_CHECK_EQ(plan.steps[d.step].out_channels, d.out);
    ZT_CHECK_EQ(plan.steps[d.step].conv_out_channels, d.conv_out);
    ZT_CHECK_EQ(plan.steps[d.step].group_size, d.group);
  }
  ZT_CHECK_EQ(plan.steps[12].out_channels, 5U);  // conv_out: four latent channels and the log-variance
  ZT_CHECK_EQ(plan.steps[13].out_channels, 4U);
  ZT_CHECK(plan.output_extent(kSmallPixels) == kSmallLatent);
  ZT_CHECK((plan.output_extent(kSmallPicture) == VideoExtent{1, 2, 2}));
  ZT_CHECK_EQ(plan.temporal_scale(), 8U);
  ZT_CHECK((plan.spatial_scale() == std::array<std::uint32_t, 2>{16, 16}));
}

ZT_TEST(ltx25_video_encoder, a_plan_that_cannot_be_built_is_refused) {
  using K = EncoderBlockSpec::Kind;
  const std::array<EncoderBlockSpec, 2> good{{{K::Res, 1, {1, 1, 1}, 1}, {K::Downsample, 1, {2, 2, 2}, 2}}};
  ZT_CHECK_OK(make_video_encoder_plan(4, 8, good, 3, 2));
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(0, 8, good, 3, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 0, good, 3, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, good, 0, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, good, 3, 0), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, std::span<const EncoderBlockSpec>{}, 3, 2), Errc::InvalidArgument, "at least one block");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, good, 3, 2, -1.0F), Errc::InvalidArgument, "epsilon");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, good, 3, 2, std::nanf("")), Errc::InvalidArgument, "epsilon");
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, good, 3, 70000), Errc::InvalidArgument, "patch is too large");
  const std::array<EncoderBlockSpec, 1> no_layers{{{K::Res, 0, {1, 1, 1}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, no_layers, 3, 2), Errc::InvalidArgument, "no residual blocks");
  const std::array<EncoderBlockSpec, 1> flat{{{K::Downsample, 1, {1, 1, 1}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, flat, 3, 2), Errc::InvalidArgument, "does not reduce anything");
  const std::array<EncoderBlockSpec, 1> zero_axis{{{K::Downsample, 1, {2, 0, 2}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, zero_axis, 3, 2), Errc::InvalidArgument, "does not reduce anything");
  // a first stride the engine has no rule for (it repeats the first frame for a stride of 2 and does nothing else)
  const std::array<EncoderBlockSpec, 1> triple{{{K::Downsample, 1, {3, 1, 1}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, triple, 3, 2), Errc::Unsupported, "first stride of 3");
  // a multiplier that does not divide the shuffle block: the skip connection averages whole channels of the shuffle
  const std::array<EncoderBlockSpec, 1> odd_multiplier{{{K::Downsample, 1, {2, 2, 2}, 3}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, odd_multiplier, 3, 2), Errc::InvalidArgument, "does not divide the shuffle block");
  const std::array<EncoderBlockSpec, 1> no_multiplier{{{K::Downsample, 1, {2, 2, 2}, 0}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 8, no_multiplier, 3, 2), Errc::InvalidArgument, "does not divide the shuffle block");
  // channels that do not divide into the block: 6 x 2 = 12 outputs of the convolution for a block of 8
  const std::array<EncoderBlockSpec, 1> ragged{{{K::Downsample, 1, {2, 2, 2}, 2}}};
  ZT_CHECK_ERR_MSG(make_video_encoder_plan(4, 6, ragged, 3, 2), Errc::InvalidArgument, "do not divide into a shuffle block");
}

// ===================================================================================================================== the geometry

ZT_TEST(ltx25_video_encoder, a_clip_has_one_frame_more_than_a_multiple_of_the_time_reduction_and_a_picture_is_one_frame) {
  const VideoEncoderPlan plan = ltx25_video_encoder_plan();
  for (const std::uint32_t frames : {1U, 9U, 17U, 25U, 121U, 361U}) ZT_CHECK_OK(check_encode_geometry(plan, {frames, 64, 96}));
  // even counts, and odd ones that are not 1 + 8 k: the second halving meets an even count
  for (const std::uint32_t frames : {2U, 3U, 5U, 7U, 8U, 10U, 11U, 13U, 16U, 120U, 360U}) {
    ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {frames, 64, 96}), Errc::InvalidArgument, "the count must be 1 + 8 k");
  }
  // rows and columns: multiples of 32 (patch 4, then 2 x 2 x 2)
  ZT_CHECK_OK(check_encode_geometry(plan, {1, 32, 32}));
  ZT_CHECK_OK(check_encode_geometry(plan, {1, 512, 832}));
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {1, 48, 32}), Errc::InvalidArgument, "must be a multiple of 32");
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {1, 32, 33}), Errc::InvalidArgument, "must be a multiple of 32");
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {1, 16, 32}), Errc::InvalidArgument, "multiple of 32");
  // a zero axis, an absurd one, and a tensor the operations cannot index
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {0, 64, 64}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {1, 0, 64}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {1, 64, 65568}), Errc::LimitExceeded, "above 65536");
  ZT_CHECK_ERR_MSG(check_encode_geometry(plan, {56001, 60000, 60000}), Errc::LimitExceeded, "more than the operations index");
  // the small plan's reduction is 8 in time and 16 in space
  const VideoEncoderPlan small = small_plan();
  ZT_CHECK_OK(check_encode_geometry(small, kSmallPixels));
  ZT_CHECK_OK(check_encode_geometry(small, kSmallPicture));
  ZT_CHECK_ERR_MSG(check_encode_geometry(small, {9, 32, 40}), Errc::InvalidArgument, "multiple of 16");
  ZT_CHECK_ERR_MSG(check_encode_geometry(small, {10, 32, 48}), Errc::InvalidArgument, "1 + 8 k");
}

// ============================================================================================================== against the reference

ZT_TEST(ltx25_video_encoder, the_encoder_matches_a_float64_reference_in_float32) {
  encode_and_compare(DType::F32, kF32Bound, kSmallPixels, 30, "enc_f32.safetensors");
}

ZT_TEST(ltx25_video_encoder, the_encoder_in_bfloat16_stays_close_to_the_reference) {
  encode_and_compare(DType::BF16, kBf16Bound, kSmallPixels, 31, "enc_bf16.safetensors");
}

ZT_TEST(ltx25_video_encoder, pictures_and_clips_of_other_shapes_encode_against_the_reference_too) {
  // a picture (the first frame repeated by every causal convolution and by the two downsamples that halve the frames), the smallest extents there are, a clip
  // of 17 frames (four latent frames' worth: 17 -> 9 -> 5 -> 3) and one of 25
  const std::array<VideoExtent, 5> extents{{kSmallPicture, {1, 16, 16}, {9, 16, 16}, {17, 32, 16}, {25, 16, 32}}};
  std::uint64_t seed = 40;
  for (const VideoExtent extent : extents) {
    encode_and_compare(DType::F32, kF32Bound, extent, seed, strf("enc_shapes_%llu.safetensors", static_cast<unsigned long long>(seed)));
    seed += 2;
  }
  encode_and_compare(DType::BF16, kBf16Bound, kSmallPicture, 60, "enc_shapes_bf16.safetensors");
}

ZT_TEST(ltx25_video_encoder, a_float16_file_is_read_to_the_same_encoder_as_the_float32_file_of_its_values) {
  // The checkpoint's own type is bfloat16 and a float16 file is read to float32 by the source; the encoder made from either is the one the weights say.
  const VideoEncoderPlan plan = small_plan();
  Synthetic model = make_synthetic(plan, DType::F32, 70);
  for (TensorSpec& t : model.tensors) {
    if (t.name.rfind("encoder.", 0) != 0 && t.name.rfind("per_channel", 0) != 0) continue;
    // every value to what a float16 holds, and the same values in a float32 file next to it
    std::vector<float> values(t.bytes.size() / 4);
    std::memcpy(values.data(), t.bytes.data(), t.bytes.size());
    for (float& v : values) v = f16_to_f32(f32_to_f16(v));
    t.bytes = f32_bytes(values);
  }
  Synthetic as_f16 = model;
  for (TensorSpec& t : as_f16.tensors) {
    std::vector<float> values(t.bytes.size() / 4);
    std::memcpy(values.data(), t.bytes.data(), t.bytes.size());
    t.dtype = "F16";
    t.bytes = f16_bytes(values);
  }
  Result<SafetensorsFile> a = SafetensorsFile::open(write_safetensors("enc_h_f32.safetensors", model.tensors));
  Result<SafetensorsFile> b = SafetensorsFile::open(write_safetensors("enc_h_f16.safetensors", as_f16.tensors));
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  CheckpointVideoVaeSource from_a(a.value(), "encoder."), from_b(b.value(), "encoder.");
  host::Context ctx = mock_context();
  Result<VideoEncoder> ea = VideoEncoder::create(ctx, plan, DType::F32, from_a);
  Result<VideoEncoder> eb = VideoEncoder::create(ctx, plan, DType::F32, from_b);
  ZT_REQUIRE_OK(ea);
  ZT_REQUIRE_OK(eb);
  const std::vector<float> pixels = make_pixels(kSmallPixels, 3, DType::F32, 71);
  Result<VideoEncodeResult> ra = ea.value().encode(pixels, kSmallPixels);
  Result<VideoEncodeResult> rb = eb.value().encode(pixels, kSmallPixels);
  ZT_REQUIRE_OK(ra);
  ZT_REQUIRE_OK(rb);
  ZT_CHECK(identical(ra.value().latent, rb.value().latent));
}

// ===================================================================================================== the host's steps on their own

ZT_TEST(ltx25_video_encoder, patchify_puts_the_width_offset_before_the_height_offset) {
  Rig rig(DType::F32, 80, "enc_patchify.safetensors");
  const VideoExtent extent{1, 16, 16};
  // every pixel is its own address: 1000 c + 20 y + x, exact in float32
  std::vector<float> pixels(extent.positions() * 3);
  for (std::uint32_t y = 0; y < 16; ++y) {
    for (std::uint32_t x = 0; x < 16; ++x) {
      for (std::uint32_t c = 0; c < 3; ++c) pixels[(std::size_t{y} * 16 + x) * 3 + c] = static_cast<float>(1000 * c + 20 * y + x);
    }
  }
  Result<std::vector<float>> patched = rig.encoder->patchify(pixels, extent);
  ZT_REQUIRE_OK(patched);
  ZT_REQUIRE_EQ(patched.value().size(), std::size_t{8} * 8 * 12);
  for (std::uint32_t hy = 0; hy < 8; ++hy) {
    for (std::uint32_t wx = 0; wx < 8; ++wx) {
      for (std::uint32_t c = 0; c < 3; ++c) {
        for (std::uint32_t dw = 0; dw < 2; ++dw) {
          for (std::uint32_t dh = 0; dh < 2; ++dh) {
            const std::size_t channel = (std::size_t{c} * 2 + dw) * 2 + dh;  // (c, width offset, height offset)
            const float want = static_cast<float>(1000 * c + 20 * (hy * 2 + dh) + (wx * 2 + dw));
            ZT_CHECK_EQ(patched.value()[(std::size_t{hy} * 8 + wx) * 12 + channel], want);
          }
        }
      }
    }
  }
  // the same through the step interface, and the plan's own extent
  Result<VideoStepResult> step = rig.encoder->run_step(0, extent, pixels);
  ZT_REQUIRE_OK(step);
  ZT_CHECK((step.value().extent == VideoExtent{1, 8, 8}));
  ZT_CHECK(identical(step.value().values, patched.value()));
}

ZT_TEST(ltx25_video_encoder, patchify_rounds_the_pixels_to_the_activation_type) {
  Rig rig(DType::BF16, 81, "enc_patchify_bf16.safetensors");
  const VideoExtent extent{1, 16, 16};
  std::vector<float> pixels(extent.positions() * 3, 0.0F);
  pixels[0] = 1.0F + 0x1p-10F;   // a quarter of a bfloat16 step above one: rounds down to 1
  pixels[1] = 1.0F + 0x1p-7F * 0.75F;  // three quarters of a step: rounds up to 1 + 2^-7
  pixels[2] = -0.3F;
  Result<std::vector<float>> patched = rig.encoder->patchify(pixels, extent);
  ZT_REQUIRE_OK(patched);
  const auto at = [&](std::uint32_t c) { return patched.value()[std::size_t{c} * 4]; };  // pixel (0, 0): offset (0, 0) of each channel's patch
  ZT_CHECK_EQ(at(0), 1.0F);
  ZT_CHECK_EQ(at(1), 1.0F + 0x1p-7F);
  ZT_CHECK_EQ(at(2), bf16_to_f32(f32_to_bf16(-0.3F)));
}

ZT_TEST(ltx25_video_encoder, the_statistics_step_rounds_every_operation_in_the_activation_type) {
  for (const DType act : {DType::F32, DType::BF16}) {
    Rig rig(act, 82, std::string("enc_stats_") + dtype_name(act) + ".safetensors");
    const VideoEncoderPlan& plan = rig.plan;
    const std::size_t last = plan.steps.size() - 1;
    const VideoExtent extent{2, 2, 3};
    Lcg rng(83);
    std::vector<float> conv_out = random_floats(rng, extent.positions() * plan.steps[last].in_channels, 3.0);
    if (act == DType::BF16) {
      for (float& v : conv_out) v = bf16_to_f32(f32_to_bf16(v));
    }
    Result<VideoStepResult> step = rig.encoder->run_step(last, extent, conv_out);
    ZT_REQUIRE_OK(step);
    ZT_CHECK((step.value().extent == extent));
    ZT_REQUIRE_EQ(step.value().values.size(), extent.positions() * plan.latent_channels);
    const auto round = [act](float v) { return act == DType::BF16 ? bf16_to_f32(f32_to_bf16(v)) : v; };
    const std::size_t with_extra = plan.latent_channels + plan.extra_channels;
    for (std::size_t p = 0; p < extent.positions(); ++p) {
      for (std::size_t c = 0; c < plan.latent_channels; ++c) {
        const float mean = static_cast<float>(rig.model.mean_of_means[c]);
        const float stdev = static_cast<float>(rig.model.std_of_means[c]);
        const float want = round(round(round(conv_out[p * with_extra + c]) - mean) / stdev);  // (x - mean) / std, each operation rounded once
        ZT_CHECK_EQ(step.value().values[p * plan.latent_channels + c], want);
      }
    }
  }
}

// ========================================================================================================== one step on its own

// Each step run alone from the output of the step before it gives that step's output in the chain, bit for bit: the chain is its steps, and a step has no state.
void steps_match_the_chain(DType act) {
  Rig rig(act, 90, std::string("enc_steps_") + dtype_name(act) + ".safetensors");
  for (const VideoExtent extent : {kSmallPixels, kSmallPicture}) {
    const std::vector<float> pixels = rig.pixels(extent, 91);
    VideoEncodeOptions options;
    options.capture_stages = true;
    Result<VideoEncodeResult> run = rig.encoder->encode(pixels, extent, options);
    ZT_REQUIRE_OK(run);
    const std::vector<BlockStage>& stages = run.value().stages;
    ZT_REQUIRE_EQ(stages.size(), rig.plan.steps.size());
    VideoExtent in = extent;
    std::span<const float> input = pixels;
    for (std::size_t i = 0; i < stages.size(); ++i) {
      Result<VideoStepResult> step = rig.encoder->run_step(i, in, input);
      ZT_REQUIRE_OK(step);
      ZT_CHECK((step.value().extent == rig.plan.step_output_extent(i, in)));
      ZT_CHECK(identical(step.value().values, stages[i].values));
      in = step.value().extent;
      input = stages[i].values;
    }
  }
}

ZT_TEST(ltx25_video_encoder, one_step_from_the_chains_own_input_equals_the_chains_output_in_float32) { steps_match_the_chain(DType::F32); }
ZT_TEST(ltx25_video_encoder, one_step_from_the_chains_own_input_equals_the_chains_output_in_bfloat16) { steps_match_the_chain(DType::BF16); }

ZT_TEST(ltx25_video_encoder, an_encoder_is_reused_over_pictures_and_clips_of_different_extents) {
  Rig rig(DType::BF16, 95, "enc_reuse.safetensors");
  const VideoExtent a = kSmallPixels, b = kSmallPicture, c{17, 16, 32};
  const std::vector<float> pa = rig.pixels(a, 96), pb = rig.pixels(b, 97), pc = rig.pixels(c, 98);
  Result<VideoEncodeResult> first = rig.encoder->encode(pa, a);
  ZT_REQUIRE_OK(first);
  // a larger tensor than the first grows the activation buffers, a smaller one reuses them, and neither changes what an encode makes
  Result<VideoEncodeResult> rb = rig.encoder->encode(pb, b);
  Result<VideoEncodeResult> rc = rig.encoder->encode(pc, c);
  Result<VideoEncodeResult> again = rig.encoder->encode(pa, a);
  ZT_REQUIRE_OK(rb);
  ZT_REQUIRE_OK(rc);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(identical(first.value().latent, again.value().latent));
  ZT_CHECK((rb.value().extent == VideoExtent{1, 2, 2}));
  ZT_CHECK((rc.value().extent == VideoExtent{3, 1, 2}));
  // and each is what a fresh encoder makes of it
  Rig fresh(DType::BF16, 95, "enc_reuse_fresh.safetensors");
  Result<VideoEncodeResult> fc = fresh.encoder->encode(pc, c);
  ZT_REQUIRE_OK(fc);
  ZT_CHECK(identical(rc.value().latent, fc.value().latent));
}

ZT_TEST(ltx25_video_encoder, the_encode_times_its_steps_when_asked_and_reports_the_time_it_took) {
  Rig rig(DType::F32, 99, "enc_timed.safetensors");
  const std::vector<float> pixels = rig.pixels(kSmallPixels, 100);
  VideoEncodeOptions options;
  options.time_steps = true;
  Result<VideoEncodeResult> run = rig.encoder->encode(pixels, kSmallPixels, options);
  ZT_REQUIRE_OK(run);
  ZT_CHECK_EQ(run.value().step_seconds.size(), rig.plan.steps.size());
  for (const double s : run.value().step_seconds) ZT_CHECK(s >= 0.0);
  ZT_CHECK(run.value().seconds > 0.0);
  ZT_CHECK(run.value().stages.empty());  // no capture, no stages
  Result<VideoEncodeResult> plain = rig.encoder->encode(pixels, kSmallPixels);
  ZT_REQUIRE_OK(plain);
  ZT_CHECK(plain.value().step_seconds.empty());
  ZT_CHECK(identical(plain.value().latent, run.value().latent));
}

// ======================================================================================================================= refusals

ZT_TEST(ltx25_video_encoder, an_encode_that_cannot_run_is_refused_and_the_encoder_stays_usable) {
  Rig rig(DType::F32, 105, "enc_refuse.safetensors");
  VideoEncoder& e = *rig.encoder;
  const std::vector<float> pixels = rig.pixels(kSmallPixels, 106);
  ZT_CHECK_ERR_MSG(e.encode(std::span<const float>(pixels).first(pixels.size() - 1), kSmallPixels), Errc::InvalidArgument, "pixel values");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{9, 30, 48}), Errc::InvalidArgument, "multiple of 16");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{9, 32, 47}), Errc::InvalidArgument, "multiple of 16");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{8, 32, 48}), Errc::InvalidArgument, "1 + 8 k");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{0, 32, 48}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{9, 0, 48}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(e.encode(pixels, VideoExtent{9, 32, 0}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(e.encode({}, VideoExtent{9, 65552, 48}), Errc::LimitExceeded, "above 65536");
  ZT_CHECK_ERR_MSG(e.encode({}, VideoExtent{56001, 60000, 60000}), Errc::LimitExceeded, "more than the operations index");
  ZT_CHECK_ERR_MSG(e.patchify(std::span<const float>(pixels).first(3), kSmallPixels), Errc::InvalidArgument, "pixel values");
  ZT_CHECK_ERR_MSG(e.patchify({}, VideoExtent{9, 30, 48}), Errc::InvalidArgument, "multiple of 16");

  const VideoEncoderPlan& plan = rig.plan;
  std::vector<float> step_input(kSmallPixels.positions() * 3, 0.0F);
  ZT_CHECK_ERR_MSG(e.run_step(plan.steps.size(), kSmallPixels, step_input), Errc::InvalidArgument, "does not exist");
  ZT_CHECK_ERR_MSG(e.run_step(0, kSmallPixels, std::span<const float>(step_input).first(step_input.size() - 1)), Errc::InvalidArgument, "takes");
  ZT_CHECK_ERR_MSG(e.run_step(0, VideoExtent{9, 0, 48}, step_input), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(e.run_step(0, VideoExtent{9, 31, 47}, {}), Errc::InvalidArgument, "takes");
  // a patch that does not divide the extent, and a downsample whose block does not divide it, on their own
  std::vector<float> odd(std::size_t{9} * 31 * 48 * 3, 0.0F);
  ZT_CHECK_ERR_MSG(e.run_step(0, VideoExtent{9, 31, 48}, odd), Errc::InvalidArgument, "does not divide into patches");
  ZT_CHECK_ERR_MSG(e.run_step(5, VideoExtent{4, 4, 4}, std::vector<float>(std::size_t{4} * 4 * 4 * plan.steps[5].in_channels, 0.0F)), Errc::InvalidArgument,
                   "an odd frame count");
  ZT_CHECK_ERR_MSG(e.run_step(3, VideoExtent{4, 3, 4}, std::vector<float>(std::size_t{4} * 3 * 4 * plan.steps[3].in_channels, 0.0F)), Errc::InvalidArgument,
                   "does not divide into blocks");

  // none of the refusals touched the encoder
  Result<VideoEncodeResult> run = e.encode(pixels, kSmallPixels);
  ZT_REQUIRE_OK(run);
  const std::vector<Stage> want = reference_encode(rig.model, pixels, kSmallPixels);
  ZT_CHECK(rel_l2(run.value().latent, want.back().values) <= kF32Bound);
}

namespace {

// The small encoder's file with `edit` applied to its tensors, or the encoder's creation error.
Result<VideoEncoder> create_from_edited(host::Context& ctx, const std::string& file_name, DType activation,
                                        const std::function<void(std::vector<TensorSpec>&)>& edit) {
  const VideoEncoderPlan plan = small_plan();
  Synthetic model = make_synthetic(plan, DType::F32, 110);
  edit(model.tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(file_name, model.tensors));
  if (!file) return std::move(file).take_error();
  CheckpointVideoVaeSource source(file.value(), "encoder.");
  return VideoEncoder::create(ctx, plan, activation, source);
}

TensorSpec& find_tensor(std::vector<TensorSpec>& tensors, const std::string& name) {
  for (TensorSpec& t : tensors) {
    if (t.name == name) return t;
  }
  zt::fatal(__FILE__, __LINE__, "no tensor " + name);
}

}  // namespace

ZT_TEST(ltx25_video_encoder, an_encoder_that_does_not_fit_its_checkpoint_is_refused_by_layer) {
  host::Context ctx = mock_context();
  const auto none = [](std::vector<TensorSpec>&) {};
  ZT_CHECK_OK(create_from_edited(ctx, "enc_ok.safetensors", DType::F32, none));
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_f16.safetensors", DType::F16, none), Errc::Unsupported, "F32 or BF16");

  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_missing.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        const std::string name = "encoder.down_blocks.1.conv.conv.bias";
                                        t.erase(std::remove_if(t.begin(), t.end(), [&](const TensorSpec& s) { return s.name == name; }), t.end());
                                      }),
                   Errc::NotFound, "convolution 'down_blocks.1.conv'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_channels.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "encoder.conv_in.conv.weight");
                                        w.shape = {3, 12, 3, 3, 3};
                                        w.bytes.resize(3 * 12 * 27 * 4);
                                        TensorSpec& b = find_tensor(t, "encoder.conv_in.conv.bias");  // a consistent file: three outputs
                                        b.shape = {3};
                                        b.bytes.resize(3 * 4);
                                      }),
                   Errc::InvalidArgument, "the plan needs [8, 12, 3 x 3 x 3]");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_kernel.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "encoder.conv_in.conv.weight");
                                        w.shape = {8, 12, 1, 3, 3};
                                        w.bytes.resize(8 * 12 * 9 * 4);
                                      }),
                   Errc::InvalidArgument, "convolution 'conv_in'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_i8.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "encoder.conv_out.conv.weight");
                                        w.dtype = "I8";
                                        w.bytes.resize(w.bytes.size() / 4);
                                      }),
                   Errc::Unsupported, "convolution 'conv_out'");
  // a decoder's file: the encoder's keys are not in it
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_decoder_keys.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        for (TensorSpec& s : t) {
                                          if (s.name.rfind("encoder.", 0) == 0) s.name = "decoder." + s.name.substr(8);
                                        }
                                      }),
                   Errc::NotFound, "encoder.conv_in.conv.weight");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "enc_stats.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& s = find_tensor(t, "per_channel_statistics.mean-of-means");
                                        s.shape = {5};
                                        s.bytes.resize(5 * 4);
                                      }),
                   Errc::InvalidArgument, "per-channel statistics");
  ZT_CHECK_ERR(create_from_edited(ctx, "enc_no_stats.safetensors", DType::F32,
                                  [](std::vector<TensorSpec>& t) {
                                    t.erase(std::remove_if(t.begin(), t.end(), [](const TensorSpec& s) { return s.name.rfind("per_channel", 0) == 0; }),
                                            t.end());
                                  }),
               Errc::NotFound);
}

ZT_TEST(ltx25_video_encoder, a_plan_the_encoder_cannot_run_is_refused_at_create) {
  const VideoEncoderPlan good = small_plan();
  const Synthetic model = make_synthetic(good, DType::F32, 112);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("enc_plans.safetensors", model.tensors));
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  const auto create = [&](const VideoEncoderPlan& plan) {
    CheckpointVideoVaeSource source(file.value(), "encoder.");
    return VideoEncoder::create(ctx, plan, DType::F32, source);
  };
  ZT_CHECK_OK(create(good));
  VideoEncoderPlan empty;
  ZT_CHECK_ERR_MSG(create(empty), Errc::InvalidArgument, "must begin with a patchify step");
  VideoEncoderPlan headless = good;
  headless.steps.erase(headless.steps.begin());
  ZT_CHECK_ERR_MSG(create(headless), Errc::InvalidArgument, "must begin with a patchify step");
  VideoEncoderPlan tailless = good;
  tailless.steps.pop_back();
  ZT_CHECK_ERR_MSG(create(tailless), Errc::InvalidArgument, "end with conv_out and the statistics");
  VideoEncoderPlan short_convs = good;
  short_convs.convs.resize(short_convs.convs.size() - 1);
  ZT_CHECK_ERR_MSG(create(short_convs), Errc::InvalidArgument, "names convolutions the plan does not have");
  // a downsample whose skip groups do not divide its block, one with more than two frames in its first stride, one whose channels are not the block's
  VideoEncoderPlan ragged_groups = good;
  ragged_groups.steps[3].group_size = 3;
  ZT_CHECK_ERR_MSG(create(ragged_groups), Errc::InvalidArgument, "not a downsample this encoder can run");
  VideoEncoderPlan triple = good;
  triple.steps[5].stride = {3, 1, 1};
  ZT_CHECK_ERR_MSG(create(triple), Errc::InvalidArgument, "not a downsample this encoder can run");
  VideoEncoderPlan wrong_channels = good;
  wrong_channels.steps[7].conv_out_channels += 1;
  ZT_CHECK_ERR_MSG(create(wrong_channels), Errc::InvalidArgument, "not a downsample this encoder can run");
}

// ================================================================================================== the op gate: pieces and cancels
// The encode runs seconds of operations, each convolution long enough to hold a cancel up, so a gate on the context (host::OpGate; host::PacedOps is the one the
// encoder installs for an encode that has a cancel) asks before each operation and can ask that a convolution be cut along its frames (rows, for a picture). The
// cut is the same convolution, bit for bit. The encoder's depthwise strided convolutions are never cut: their piece boundaries are not the arithmetic of stride 1.

ZT_TEST(ltx25_video_encoder, an_encode_with_its_convolutions_cut_into_pieces_is_the_encode_whole_bit_for_bit) {
  for (const DType act : {DType::F32, DType::BF16}) {
    Rig rig(act, 120, std::string("enc_slices_") + dtype_name(act) + ".safetensors");
    // frames first (a clip), rows when there is one frame (a picture), and the smallest there is
    for (const VideoExtent extent : {kSmallPixels, kSmallPicture, VideoExtent{1, 16, 16}, VideoExtent{17, 16, 32}}) {
      const std::vector<float> pixels = rig.pixels(extent, 121 + 7 * extent.frames + 3 * extent.height + extent.width);
      SliceGate whole(1);
      rig.ctx.set_op_gate(&whole);
      Result<VideoEncodeResult> want = rig.encoder->encode(pixels, extent);
      rig.ctx.set_op_gate(nullptr);
      ZT_REQUIRE_OK(want);
      ZT_REQUIRE(!whole.convs.empty());
      // the encoder's own convolutions, the two depthwise ones of each downsample among them: eight of those, which carry a stride and groups
      std::size_t strided = 0;
      for (const zethus_op_desc& d : whole.convs) {
        if (d.groups > 1) {
          ++strided;
          ZT_CHECK(d.stride[0] * d.stride[1] * d.stride[2] > 1);
          ZT_CHECK_EQ(d.kernel[0], d.stride[0]);  // a block: kernel = stride
          ZT_CHECK_EQ(d.kernel[1], d.stride[1]);
          ZT_CHECK_EQ(d.kernel[2], d.stride[2]);
        }
      }
      ZT_CHECK_EQ(strided, std::size_t{8});
      for (const std::uint32_t slices : {2U, 3U, 5U, 64U}) {
        SliceGate cut(slices);
        rig.ctx.set_op_gate(&cut);
        Result<VideoEncodeResult> got = rig.encoder->encode(pixels, extent);
        rig.ctx.set_op_gate(nullptr);
        ZT_REQUIRE_OK(got);
        ZT_CHECK(got.value().extent == want.value().extent);
        ZT_CHECK(identical(got.value().latent, want.value().latent));  // bit for bit
        check_pieces(whole.convs, cut.convs, slices);
        ZT_CHECK_EQ(cut.asked, cut.told);
        ZT_CHECK_EQ(cut.told - cut.convs.size(), whole.told - whole.convs.size());  // the operations that are not convolutions ran once, as before
        ZT_CHECK_EQ(cut.conv_weight, whole.conv_weight);                             // the output positions of the pieces are the whole's
        if (extent.frames * extent.height * extent.width > 1) ZT_CHECK(cut.convs.size() > whole.convs.size());
      }
    }
  }
}

ZT_TEST(ltx25_video_encoder, a_refusal_between_the_pieces_of_a_cut_convolution_ends_the_encode_and_nothing_is_queued_after_it) {
  Rig rig(DType::F32, 127, "enc_refuse_cut.safetensors");
  const VideoExtent extent = kSmallPixels;  // frames first: the encoder's own convolutions are cut along them
  const std::vector<float> pixels = rig.pixels(extent, 128);
  Result<VideoEncodeResult> clean = rig.encoder->encode(pixels, extent);
  ZT_REQUIRE_OK(clean);
  SliceGate census(3);
  rig.ctx.set_op_gate(&census);
  Result<VideoEncodeResult> counted = rig.encoder->encode(pixels, extent);
  rig.ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(counted);
  const std::uint32_t total = census.asked;
  ZT_REQUIRE(census.convs.size() > 8U);
  ZT_REQUIRE(total > census.convs.size());
  // the gate refuses the n-th operation, whichever it is: the encode says so, the operations before it ran and the one refused and every one after it were never queued
  for (std::uint32_t n = 1; n <= total; ++n) {
    SliceGate refusing(3);
    refusing.refuse_from = n;
    rig.ctx.set_op_gate(&refusing);
    Result<VideoEncodeResult> got = rig.encoder->encode(pixels, extent);
    rig.ctx.set_op_gate(nullptr);
    ZT_CHECK_ERR_MSG(got, Errc::Cancelled, "refused by the test gate");
    ZT_CHECK_EQ(refusing.asked, n);
    ZT_CHECK_EQ(refusing.told, n - 1);
  }
  Result<VideoEncodeResult> after = rig.encoder->encode(pixels, extent);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(identical(after.value().latent, clean.value().latent));
}

ZT_TEST(ltx25_video_encoder, a_cancel_asked_before_every_operation_ends_the_encode_and_the_encoder_goes_on_working) {
  Rig rig(DType::F32, 130, "enc_cancel.safetensors");
  const VideoExtent extent = kSmallPixels;
  const std::vector<float> pixels = rig.pixels(extent, 131);

  // how many operations an encode makes, and what it makes
  SliceGate census(1);
  rig.ctx.set_op_gate(&census);
  Result<VideoEncodeResult> clean = rig.encoder->encode(pixels, extent);
  rig.ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(clean);
  const std::uint32_t total = census.told;
  ZT_REQUIRE(total > 8U);

  // never cancelled: one ask per operation from the place the encode names, the latent what it was, and the gate that was on the context put back
  SliceGate outer(1);
  rig.ctx.set_op_gate(&outer);
  std::uint32_t asks = 0;
  std::string site;
  const std::function<bool()> never = [&] {
    ++asks;
    site = host::current_poll_site;
    return false;
  };
  VideoEncodeOptions options;
  options.cancel = &never;
  options.run_ahead_ms = 0.0;  // the bound has its own test; here every operation is one
  Result<VideoEncodeResult> run = rig.encoder->encode(pixels, extent, options);
  ZT_REQUIRE_OK(run);
  ZT_CHECK_EQ(asks, total);
  ZT_CHECK_EQ(site, "inside the video VAE encode");
  ZT_CHECK(identical(run.value().latent, clean.value().latent));
  ZT_CHECK(rig.ctx.op_gate() == &outer);  // the encode's own gate replaced it while it ran
  ZT_CHECK_EQ(outer.told, 0U);
  ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);

  // a yes at the k-th ask: Cancelled from the step it landed in, no ask after it, and the encoder encodes as before
  std::size_t last_step = 0;
  for (const std::uint32_t k : {1U, 2U, 3U, total / 2, total - 1, total}) {
    std::uint32_t asked = 0;
    const std::function<bool()> yes_at_k = [&asked, k] { return ++asked == k; };
    options.cancel = &yes_at_k;
    Result<VideoEncodeResult> cancelled = rig.encoder->encode(pixels, extent, options);
    ZT_CHECK_ERR_MSG(cancelled, Errc::Cancelled, "the job was cancelled inside the video VAE encode");
    ZT_CHECK_EQ(asked, k);  // nothing was asked after the yes, so nothing was queued after it
    ZT_CHECK(rig.ctx.op_gate() == &outer);
    ZT_CHECK_EQ(std::string(host::current_poll_site), "inside the video VAE encode");
    if (!cancelled.ok()) {
      const std::size_t step = step_of(cancelled.error().message);
      ZT_CHECK(step < rig.plan.steps.size());
      ZT_CHECK(step >= last_step);  // a later ask lands in a later step
      if (k == 1U) ZT_CHECK_EQ(step, 1U);  // step 0 is the host's patchify, which asks nothing: the first operation is conv_in's
      if (k == total) ZT_CHECK_EQ(step, rig.plan.steps.size() - 2);  // the last operation is conv_out's; the statistics run on the host
      last_step = step;
    }
    rig.ctx.set_op_gate(nullptr);
    Result<VideoEncodeResult> after = rig.encoder->encode(pixels, extent);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(identical(after.value().latent, clean.value().latent));
    rig.ctx.set_op_gate(&outer);
  }
  rig.ctx.set_op_gate(nullptr);
}

ZT_TEST(ltx25_video_encoder, an_encode_with_no_cancel_is_not_paced_and_leaves_the_gate_on_the_context_alone) {
  Rig rig(DType::F32, 135, "enc_unpaced.safetensors");
  const std::vector<float> pixels = rig.pixels(kSmallPixels, 136);
  const std::function<bool()> empty;  // a predicate with nothing in it is no cancel either
  for (const std::function<bool()>* cancel : {static_cast<const std::function<bool()>*>(nullptr), &empty}) {
    VideoEncodeOptions options;
    options.cancel = cancel;
    options.run_ahead_ms = 5.0;  // with nothing to ask there is no bound, whatever this says
    SliceGate mine(1);
    rig.ctx.set_op_gate(&mine);
    Result<VideoEncodeResult> run = rig.encoder->encode(pixels, kSmallPixels, options);
    rig.ctx.set_op_gate(nullptr);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(mine.told > 8U);  // the gate that was there saw every operation, so the encode installed none of its own
    ZT_CHECK_EQ(mine.asked, mine.told);
    ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);
    ZT_CHECK_EQ(run.value().run_ahead_wait_seconds, 0.0);
    ZT_CHECK_EQ(run.value().run_ahead_longest_window_ms, 0.0);
  }
}

// ==================================================================================================================== the create path
// Making the encoder reads, permutes and copies every convolution's weights (about 0.64 GB of bfloat16 for the 22B encoder). Given a cancel, `create` asks before each
// convolution and between the blocks of rows it reads and copies, and before and between the blocks of each downsample's two small weights, which are made, not read.

ZT_TEST(ltx25_video_encoder, a_create_given_a_cancel_asks_before_every_convolution_and_a_yes_ends_it_with_nothing_kept) {
  for (const bool from_stored : {true, false}) {  // the weights made from the stored bytes (the checkpoint's own way), and from the float32 reads
    for (const DType act : {DType::F32, DType::BF16}) {
      const VideoEncoderPlan plan = small_plan();
      const Synthetic model = make_synthetic(plan, act, 140);
      Result<SafetensorsFile> file =
          SafetensorsFile::open(write_safetensors(std::string("enc_create_") + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointVideoVaeSource checkpoint(file.value(), "encoder.");
      ReadsToFloat to_float(checkpoint);
      VideoVaeWeightSource& source = from_stored ? static_cast<VideoVaeWeightSource&>(checkpoint) : to_float;
      host::Context ctx = mock_context();
      const VideoExtent extent = kSmallPixels;
      const std::vector<float> pixels = make_pixels(extent, plan.pixel_channels, act, 141);
      // one ask before each convolution, and between the blocks of its read and permute, of the copy of its weight and of the copy of its bias (from the stored bytes:
      // between the blocks of the one pass that permutes, converts and copies the weight, and of the copy of its bias); then, for each downsample, one ask before the
      // two weights it makes and the asks between the blocks of the copy of each
      const std::function<std::uint32_t(std::uint64_t)> expected = [&plan, from_stored](std::uint64_t block) {
        std::uint32_t asks = 0;
        for (const VaeConvSpec& c : plan.convs) {
          const std::uint64_t taps = std::uint64_t{c.kernel[0]} * c.kernel[1] * c.kernel[2];
          asks += from_stored ? stored_conv_load_asks(c.out_channels, c.in_channels, taps, block)
                              : conv_load_asks(c.out_channels, c.in_channels, taps, block);
        }
        for (const EncoderStep& s : plan.steps) {
          if (s.kind != EncoderStepKind::Downsample) continue;
          const std::uint64_t elements = std::uint64_t{s.out_channels} * s.stride[0] * s.stride[1] * s.stride[2];
          asks += 1 + 2 * copy_load_asks(elements, block);
        }
        return asks;
      };
      check_create_cancel(
          ctx, "while the video VAE encoder's weights load", expected,
          [&](const std::function<bool()>* cancel) { return VideoEncoder::create(ctx, plan, act, source, cancel); },
          [&](VideoEncoder& encoder) {
            Result<VideoEncodeResult> run = encoder.encode(pixels, extent);
            ZT_CHECK_OK(run);
            return run.ok() ? run.value().latent : std::vector<float>{};
          });
    }
  }
}

// A device that runs out of memory while the weights go up fails the create at the weight or the bias that did not fit, and the message says which convolution it was,
// or which downsample's unshuffle or skip weights, in the encoder's words in front of the device's. The walk fails each of the encoder's allocations once, in order.
ZT_TEST(ltx25_video_encoder, a_create_that_runs_out_of_device_memory_names_what_it_was_uploading) {
  for (const bool from_stored : {true, false}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const VideoEncoderPlan plan = tiny_plan();
      const Synthetic model = make_synthetic(plan, act, 150);
      Result<SafetensorsFile> file =
          SafetensorsFile::open(write_safetensors(std::string("enc_create_full_") + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointVideoVaeSource checkpoint(file.value(), "encoder.");
      ReadsToFloat to_float(checkpoint);
      VideoVaeWeightSource& source = from_stored ? static_cast<VideoVaeWeightSource&>(checkpoint) : to_float;
      const std::vector<std::string> failures =
          walk_create_out_of_memory([&](host::Context& ctx) { return VideoEncoder::create(ctx, plan, act, source, nullptr); });
      // a weight and then a bias for each convolution, in the plan's order, then the two small weights of each downsample, and nothing else is allocated
      std::size_t downsamples = 0;
      for (const EncoderStep& s : plan.steps) downsamples += s.kind == EncoderStepKind::Downsample ? 1 : 0;
      ZT_REQUIRE_EQ(failures.size(), 2 * plan.convs.size() + 2 * downsamples);
      for (std::size_t i = 0; i < 2 * plan.convs.size(); ++i) {
        const std::string said = strf("LTX 2.5 video encoder, convolution '%s': upload: ", plan.convs[i / 2].stem.c_str());
        ZT_CHECK(failures[i].starts_with(said));
        ZT_CHECK(failures[i].find("the mock device has ") != std::string::npos);
      }
      std::size_t at = 2 * plan.convs.size();
      for (const EncoderStep& s : plan.steps) {
        if (s.kind != EncoderStepKind::Downsample) continue;
        ZT_CHECK(failures[at].starts_with(strf("LTX 2.5 video encoder, step '%s': the unshuffle's weights: ", s.name.c_str())));
        ZT_CHECK(failures[at + 1].starts_with(strf("LTX 2.5 video encoder, step '%s': the skip connection's weights: ", s.name.c_str())));
        at += 2;
      }
    }
  }
}

// The weights an encoder makes from the stored bytes are the weights it makes from the float32 reads, bit for bit, for a file stored in either type and an encoder in
// either: one picture encoded by both with every stage kept, and the same bytes on the device.
ZT_TEST(ltx25_video_encoder, an_encoder_made_from_the_stored_bytes_is_the_encoder_made_from_the_float32_reads_to_the_bit) {
  for (const DType storage : {DType::F32, DType::BF16}) {
    for (const DType act : {DType::F32, DType::BF16}) {
      const VideoEncoderPlan plan = small_plan();
      const Synthetic model = make_synthetic(plan, storage, 160);
      Result<SafetensorsFile> file = SafetensorsFile::open(
          write_safetensors(std::string("enc_stored_") + dtype_name(storage) + "_" + dtype_name(act) + ".safetensors", model.tensors));
      ZT_REQUIRE_OK(file);
      CheckpointVideoVaeSource checkpoint(file.value(), "encoder.");
      ReadsToFloat to_float(checkpoint);
      host::Context ctx = mock_context();
      Result<VideoEncoder> from_stored = VideoEncoder::create(ctx, plan, act, checkpoint);
      Result<VideoEncoder> from_floats = VideoEncoder::create(ctx, plan, act, to_float);
      ZT_REQUIRE_OK(from_stored);
      ZT_REQUIRE_OK(from_floats);
      ZT_CHECK_EQ(from_stored.value().weight_bytes(), from_floats.value().weight_bytes());
      const std::vector<float> pixels = make_pixels(kSmallPixels, plan.pixel_channels, act, 161);
      VideoEncodeOptions options;
      options.capture_stages = true;
      Result<VideoEncodeResult> a = from_stored.value().encode(pixels, kSmallPixels, options);
      Result<VideoEncodeResult> b = from_floats.value().encode(pixels, kSmallPixels, options);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      ZT_CHECK(identical(a.value().latent, b.value().latent));
      ZT_REQUIRE_EQ(a.value().stages.size(), b.value().stages.size());
      ZT_CHECK_EQ(a.value().stages.size(), plan.steps.size());
      for (std::size_t i = 0; i < a.value().stages.size(); ++i) {
        ZT_CHECK_EQ(a.value().stages[i].name, b.value().stages[i].name);
        ZT_CHECK(identical(a.value().stages[i].values, b.value().stages[i].values));
      }
    }
  }
}

// What is on the device: every convolution's weight and bias in the activation type, and the two small weights of each downsample (one-hot, and 1 / G on the group's
// taps), nothing else. Counted from the plan and not from the code that uploads them.
ZT_TEST(ltx25_video_encoder, the_weights_on_the_device_are_the_plans_convolutions_and_the_downsamples_small_weights) {
  for (const DType act : {DType::F32, DType::BF16}) {
    Rig rig(act, 170, std::string("enc_bytes_") + dtype_name(act) + ".safetensors");
    std::uint64_t elements = 0;
    for (const VaeConvSpec& c : rig.plan.convs) elements += std::uint64_t{c.out_channels} * c.kernel[0] * c.kernel[1] * c.kernel[2] * c.in_channels + c.out_channels;
    for (const EncoderStep& s : rig.plan.steps) {
      if (s.kind == EncoderStepKind::Downsample) elements += 2 * std::uint64_t{s.out_channels} * s.stride[0] * s.stride[1] * s.stride[2];
    }
    ZT_CHECK_EQ(rig.encoder->weight_bytes(), elements * (act == DType::F32 ? 4U : 2U));
    ZT_CHECK(rig.encoder->activation() == act);
    ZT_CHECK_EQ(rig.encoder->plan().steps.size(), rig.plan.steps.size());
  }
}
