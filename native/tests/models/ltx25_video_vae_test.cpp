// The LTX 2.5 video decoder, its plan, its weight reader and its refusals, with no checkpoint: a small decoder with synthetic weights
// through the mock backend plugin, checked against a float64 implementation written in this file that shares no code with the one
// under test (it follows the engine's definitions of the convolution, PixelNorm + SiLU, the residual block, the pixel shuffle and the
// unpatchify, not the operations the decoder is made of). The same graph against the real checkpoint and the engine's golden tensors is
// ltx25_video_vae_golden_test.
//
// What is checked, in the order of the file: the plan of the 22B model and of the small one (channels, convolutions, extents, the
// largest tensor); the checkpoint reader (the weight permutation, every float type, how a bad file is refused by name); the decoder
// in float32 and in bfloat16 stage by stage; one step on its own against the chain; the decoder reused over extents; the refusals.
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
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_video_vae.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

// ---------------------------------------------------------------------------------------------------------- random

class Lcg {
 public:
  explicit Lcg(std::uint64_t seed) : state_(seed * 2862933555777941757ULL + 3037000493ULL) {}
  // Uniform in (-1, 1).
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }

 private:
  std::uint64_t state_;
};

std::vector<float> random_floats(Lcg& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.next() * scale);
  return out;
}

using Vec = std::vector<double>;

Vec widen(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

double rel_l2(const std::vector<float>& got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

bool identical(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// ----------------------------------------------------------------------------------------------- a safetensors file

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}
std::vector<std::uint8_t> half_bytes(const std::vector<float>& v, bool bfloat) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = bfloat ? f32_to_bf16(v[i]) : f32_to_f16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}
std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& v) { return half_bytes(v, true); }
std::vector<std::uint8_t> f16_bytes(const std::vector<float>& v) { return half_bytes(v, false); }

std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(),
                   shape.c_str(), static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file(8);
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF);
  file.insert(file.end(), header.begin(), header.end());
  for (const TensorSpec& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  const std::filesystem::path path = zt::scratch_dir() / file_name;
  zt::write_file(path, file);
  return path;
}

// ------------------------------------------------------------------------------------------- the reference, float64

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

// 3x3x3, stride 1; the first and the last frame are repeated past the ends of the frame axis, the two spatial axes are padded with zeros.
Grid conv_ref(const Grid& x, const ConvRef& c) {
  ZT_REQUIRE_EQ(x.channels, c.in);
  Grid y(x.frames, x.height, x.width, c.out);
  for (std::uint32_t f = 0; f < x.frames; ++f) {
    for (std::uint32_t h = 0; h < x.height; ++h) {
      for (std::uint32_t w = 0; w < x.width; ++w) {
        for (std::uint32_t co = 0; co < c.out; ++co) {
          double acc = c.bias[co];
          for (std::uint32_t kf = 0; kf < 3; ++kf) {
            const std::uint32_t ff = kf == 0 ? (f == 0 ? 0 : f - 1) : kf == 1 ? f : std::min(f + 1, x.frames - 1);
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
  Grid h = conv_ref(norm_silu_ref(x, eps), conv1);
  h = conv_ref(norm_silu_ref(h, eps), conv2);
  Grid y = x;
  for (std::size_t i = 0; i < y.v.size(); ++i) y.v[i] += h.v[i];
  return y;
}

// "b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)", then the first frame of the result is dropped when asked.
Grid shuffle_ref(const Grid& x, const std::array<std::uint32_t, 3>& s, bool drop_first) {
  const std::uint32_t volume = s[0] * s[1] * s[2];
  ZT_REQUIRE_EQ(x.channels % volume, 0U);
  const std::uint32_t c_out = x.channels / volume;
  const std::uint32_t skip = drop_first ? 1 : 0;
  Grid y(x.frames * s[0] - skip, x.height * s[1], x.width * s[2], c_out);
  for (std::uint32_t of = 0; of < y.frames; ++of) {
    const std::uint32_t full = of + skip;
    for (std::uint32_t oh = 0; oh < y.height; ++oh) {
      for (std::uint32_t ow = 0; ow < y.width; ++ow) {
        for (std::uint32_t c = 0; c < c_out; ++c) {
          const std::uint32_t channel = ((c * s[0] + full % s[0]) * s[1] + oh % s[1]) * s[2] + ow % s[2];
          y.v[y.at(of, oh, ow, c)] = x.v[x.at(full / s[0], oh / s[1], ow / s[2], channel)];
        }
      }
    }
  }
  return y;
}

// "b (c p r q) f h w -> b c (f p) (h q) (w r)" with p = 1 and q = r = patch: the width offset comes before the height offset.
Grid unpatchify_ref(const Grid& x, std::uint32_t patch) {
  ZT_REQUIRE_EQ(x.channels % (patch * patch), 0U);
  const std::uint32_t c_out = x.channels / (patch * patch);
  Grid y(x.frames, x.height * patch, x.width * patch, c_out);
  for (std::uint32_t f = 0; f < y.frames; ++f) {
    for (std::uint32_t oy = 0; oy < y.height; ++oy) {
      for (std::uint32_t ox = 0; ox < y.width; ++ox) {
        for (std::uint32_t c = 0; c < c_out; ++c) {
          const std::uint32_t channel = (c * patch + ox % patch) * patch + oy % patch;
          y.v[y.at(f, oy, ox, c)] = x.v[x.at(f, oy / patch, ox / patch, channel)];
        }
      }
    }
  }
  return y;
}

// ---------------------------------------------------------------------------------------------------- a small decoder

// latent 4 channels, 8 features, patch 2: conv_in, res(1), shuffle (2,2,2) /2, res(2), shuffle (2,1,1), res(1), shuffle (1,2,2) /2, act,
// conv_out (2 -> 12), unpatchify. Every kind of step, every shuffle, the frame dropping and not.
VideoDecoderPlan small_plan() {
  using K = VaeBlockSpec::Kind;
  const std::array<VaeBlockSpec, 6> blocks{{
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 2, 2}, 2},
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 1, 1}, 1},
      {K::Res, 1, {1, 1, 1}, 1},
      {K::Upsample, 1, {1, 2, 2}, 2},
  }};
  Result<VideoDecoderPlan> plan = make_video_decoder_plan(4, 8, blocks, 3, 2);
  ZT_REQUIRE_OK(plan);
  return std::move(plan).value();
}

struct Synthetic {
  VideoDecoderPlan plan;
  std::map<std::string, ConvRef> convs;  // by stem
  Vec std_of_means, mean_of_means;
  std::vector<TensorSpec> tensors;       // the file's contents, in the checkpoint's names and layout
};

// Weights that keep the activations of order one; with BF16 storage every value is rounded to bfloat16 first, so the file and the
// reference hold the same numbers.
Synthetic make_synthetic(const VideoDecoderPlan& plan, DType storage, std::uint64_t seed) {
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
    m.tensors.push_back({"decoder." + spec.stem + ".conv.weight", type, {spec.out_channels, spec.in_channels, 3, 3, 3}, bytes(weight)});
    m.tensors.push_back({"decoder." + spec.stem + ".conv.bias", type, {spec.out_channels}, bytes(bias)});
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

// The whole decode in float64, with the stages a capture returns.
std::vector<Stage> reference_decode(const Synthetic& m, const std::vector<float>& latent, VideoExtent extent) {
  const VideoDecoderPlan& plan = m.plan;
  const double eps = static_cast<double>(plan.norm_eps);
  std::vector<Stage> stages;
  Grid x(extent.frames, extent.height, extent.width, plan.latent_channels);
  for (std::size_t i = 0; i < x.v.size(); ++i) {
    const std::size_t c = i % plan.latent_channels;
    x.v[i] = static_cast<double>(latent[i]) * m.std_of_means[c] + m.mean_of_means[c];
  }
  stages.push_back({"unnorm", x.v});
  for (const VaeStep& s : plan.steps) {
    const auto conv = [&](std::uint32_t index) -> const ConvRef& { return m.convs.at(plan.convs[index].stem); };
    switch (s.kind) {
      case VaeStepKind::ConvIn:
      case VaeStepKind::ConvOut: x = conv_ref(x, conv(s.first_conv)); break;
      case VaeStepKind::ResBlocks:
        for (std::uint32_t l = 0; l < s.layers; ++l) x = residual_ref(x, conv(s.first_conv + 2 * l), conv(s.first_conv + 2 * l + 1), eps);
        break;
      case VaeStepKind::Upsample: x = shuffle_ref(conv_ref(x, conv(s.first_conv)), s.block, s.drop_first); break;
      case VaeStepKind::NormAct: x = norm_silu_ref(x, eps); break;
      case VaeStepKind::Unpatchify: x = unpatchify_ref(x, plan.patch); break;
    }
    stages.push_back({s.name, x.v});
  }
  return stages;
}

constexpr VideoExtent kSmallLatent{2, 2, 3};
constexpr VideoExtent kSmallVideo{5, 16, 24};  // (2 * 2 - 1) * 2 - 1 frames, 2 * 2 * 2 rows, 3 * 2 * 2 * 2 columns

// ---------------------------------------------------------------------------------------------------------- bounds
// Both bounds are what this small decoder measures, with a margin of about three (the stage goldens against the real checkpoint have
// their own bounds, from the engine's own noise). Float32: the operations round once per element, the worst stage over every shape in
// this file measures 8.2e-7 of relative L2 error. Bfloat16 rounds every operation's result to 8 bits of mantissa, a noise of about
// 2e-3 per operation that adds up along the chain: the worst stage measures 1.7e-2.
constexpr double kF32Bound = 3e-6;
constexpr double kBf16Bound = 5e-2;

void decode_and_compare(DType activation, double bound, VideoExtent extent, std::uint64_t seed, const std::string& file_name) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, activation, seed);
  const std::filesystem::path path = write_safetensors(file_name, model.tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointVideoVaeSource source(file.value());
  host::Context ctx = mock_context();
  Result<VideoDecoder> decoder = VideoDecoder::create(ctx, plan, activation, source);
  ZT_REQUIRE_OK(decoder);

  Lcg rng(seed + 1);
  const std::vector<float> latent = random_floats(rng, extent.positions() * plan.latent_channels, 1.0);
  VideoDecodeOptions options;
  options.capture_stages = true;
  Result<VideoDecodeResult> run = decoder.value().decode(latent, extent, options);
  ZT_REQUIRE_OK(run);
  const std::vector<Stage> want = reference_decode(model, latent, extent);
  ZT_REQUIRE_EQ(run.value().stages.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_CHECK_EQ(run.value().stages[i].name, want[i].name);
    const double e = rel_l2(run.value().stages[i].values, want[i].values);
    worst = std::max(worst, e);
    if (!(e <= bound)) {
      zt::record_failure(__FILE__, __LINE__,
                         strf("%s, latent %u x %u x %u: stage '%s' has a relative L2 error of %.3e, the bound is %.3e", dtype_name(activation),
                              extent.frames, extent.height, extent.width, want[i].name.c_str(), e, bound));
    }
  }
  std::printf("[ltx25_video_vae] %s latent %ux%ux%u: worst stage error %.3e (bound %.1e)\n", dtype_name(activation), extent.frames,
              extent.height, extent.width, worst, bound);
  const VideoExtent video = plan.output_extent(extent);
  ZT_CHECK(run.value().extent == video);
  ZT_CHECK_EQ(run.value().pixels.size(), video.positions() * plan.pixel_channels);
  ZT_CHECK(identical(run.value().pixels, run.value().stages.back().values));
}

}  // namespace

// ================================================================================================================== plan

ZT_TEST(ltx25_video_vae, the_plan_of_the_22b_model_is_its_decoder) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  ZT_CHECK_EQ(plan.latent_channels, 128U);
  ZT_CHECK_EQ(plan.pixel_channels, 3U);
  ZT_CHECK_EQ(plan.patch, 4U);
  ZT_REQUIRE_EQ(plan.steps.size(), 13U);
  ZT_REQUIRE_EQ(plan.convs.size(), 42U);

  const char* const names[13] = {"conv_in", "u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8", "act", "conv_out", "final"};
  const std::uint32_t channels[13][2] = {{128, 1024}, {1024, 1024}, {1024, 512}, {512, 512}, {512, 512}, {512, 512}, {512, 256},
                                         {256, 256},  {256, 128},   {128, 128},  {128, 128}, {128, 48},   {48, 3}};
  for (std::size_t i = 0; i < 13; ++i) {
    ZT_CHECK_EQ(plan.steps[i].name, std::string(names[i]));
    ZT_CHECK_EQ(plan.steps[i].in_channels, channels[i][0]);
    ZT_CHECK_EQ(plan.steps[i].out_channels, channels[i][1]);
  }
  const VaeStepKind kinds[13] = {VaeStepKind::ConvIn,     VaeStepKind::ResBlocks, VaeStepKind::Upsample,   VaeStepKind::ResBlocks,
                                 VaeStepKind::Upsample,   VaeStepKind::ResBlocks, VaeStepKind::Upsample,   VaeStepKind::ResBlocks,
                                 VaeStepKind::Upsample,   VaeStepKind::ResBlocks, VaeStepKind::NormAct,   VaeStepKind::ConvOut,
                                 VaeStepKind::Unpatchify};
  for (std::size_t i = 0; i < 13; ++i) ZT_CHECK(plan.steps[i].kind == kinds[i]);

  // the residual blocks per block and the shuffles
  const std::uint32_t layers[9] = {2, 0, 2, 0, 4, 0, 6, 0, 4};
  for (std::size_t b = 0; b < 9; ++b) ZT_CHECK_EQ(plan.steps[1 + b].layers, layers[b]);
  const std::array<std::uint32_t, 3> blocks[4] = {{2, 2, 2}, {2, 2, 2}, {2, 1, 1}, {1, 2, 2}};
  const bool drops[4] = {true, true, true, false};
  const std::size_t shuffles[4] = {2, 4, 6, 8};
  for (std::size_t i = 0; i < 4; ++i) {
    ZT_CHECK(plan.steps[shuffles[i]].block == blocks[i]);
    ZT_CHECK_EQ(plan.steps[shuffles[i]].drop_first, drops[i]);
  }
  ZT_CHECK_EQ(plan.steps[2].conv_out_channels, 4096U);
  ZT_CHECK_EQ(plan.steps[4].conv_out_channels, 4096U);
  ZT_CHECK_EQ(plan.steps[6].conv_out_channels, 512U);
  ZT_CHECK_EQ(plan.steps[8].conv_out_channels, 512U);
  const VaeStep& last = plan.steps[12];
  ZT_CHECK((last.block == std::array<std::uint32_t, 3>{1, 4, 4}));
  ZT_CHECK(last.width_first);
  ZT_CHECK(!last.drop_first);

  // the convolutions, in the order the steps use them, under the checkpoint's key stems
  ZT_CHECK_EQ(plan.convs[0].stem, std::string("conv_in"));
  ZT_CHECK_EQ(plan.convs[0].in_channels, 128U);
  ZT_CHECK_EQ(plan.convs[1].stem, std::string("up_blocks.0.res_blocks.0.conv1"));
  ZT_CHECK_EQ(plan.convs[4].stem, std::string("up_blocks.0.res_blocks.1.conv2"));
  ZT_CHECK_EQ(plan.convs[5].stem, std::string("up_blocks.1.conv"));
  ZT_CHECK_EQ(plan.convs[5].in_channels, 1024U);
  ZT_CHECK_EQ(plan.convs[5].out_channels, 4096U);
  ZT_CHECK_EQ(plan.convs[10].stem, std::string("up_blocks.3.conv"));
  ZT_CHECK_EQ(plan.convs[10].in_channels, 512U);
  ZT_CHECK_EQ(plan.convs[10].out_channels, 4096U);
  ZT_CHECK_EQ(plan.convs[19].stem, std::string("up_blocks.5.conv"));
  ZT_CHECK_EQ(plan.convs[19].out_channels, 512U);
  ZT_CHECK_EQ(plan.convs[32].stem, std::string("up_blocks.7.conv"));
  ZT_CHECK_EQ(plan.convs[32].in_channels, 256U);
  ZT_CHECK_EQ(plan.convs[32].out_channels, 512U);
  ZT_CHECK_EQ(plan.convs[40].stem, std::string("up_blocks.8.res_blocks.3.conv2"));
  ZT_CHECK_EQ(plan.convs[41].stem, std::string("conv_out"));
  ZT_CHECK_EQ(plan.convs[41].in_channels, 128U);
  ZT_CHECK_EQ(plan.convs[41].out_channels, 48U);
  // every residual layer keeps its channel count
  for (std::size_t i = 1; i < 41; ++i) {
    if (plan.convs[i].stem.find("res_blocks") != std::string::npos) ZT_CHECK_EQ(plan.convs[i].in_channels, plan.convs[i].out_channels);
  }
}

ZT_TEST(ltx25_video_vae, the_plan_knows_what_a_latent_decodes_to) {
  const VideoDecoderPlan plan = ltx25_video_decoder_plan();
  // F = 8 (F' - 1) + 1, H = 32 H', W = 32 W'
  ZT_CHECK(plan.output_extent({1, 1, 1}) == (VideoExtent{1, 32, 32}));
  ZT_CHECK(plan.output_extent({2, 2, 2}) == (VideoExtent{9, 64, 64}));
  ZT_CHECK(plan.output_extent({3, 5, 7}) == (VideoExtent{17, 160, 224}));
  ZT_CHECK(plan.output_extent({16, 16, 24}) == (VideoExtent{121, 512, 768}));  // the 768 x 512 x 121 clip of the speed claim
  ZT_CHECK(plan.step_output_extent(2, {2, 2, 2}) == (VideoExtent{3, 4, 4}));    // u1: shuffle (2,2,2), first frame dropped
  ZT_CHECK(plan.step_output_extent(8, {9, 8, 8}) == (VideoExtent{9, 16, 16}));  // u7: shuffle (1,2,2)
  ZT_CHECK(plan.step_output_extent(1, {2, 2, 2}) == (VideoExtent{2, 2, 2}));    // res blocks change nothing

  // the largest tensor of a decode: the output of u7's convolution (and of its shuffle), in elements
  ZT_CHECK_EQ(plan.peak_elements({2, 2, 2}), 294912ULL);                        // 576 positions x 512 = 2304 x 128
  ZT_CHECK_EQ(plan.peak_elements({16, 16, 24}), 380633088ULL);                  // 743424 positions x 512 = 2973696 x 128
  ZT_CHECK(plan.peak_elements({16, 16, 24}) < (1ULL << 31));
  // an absurd extent does not wrap around into a small number
  ZT_CHECK(plan.peak_elements({65536, 65536, 65536}) > (1ULL << 40));
}

ZT_TEST(ltx25_video_vae, the_small_plan_is_what_the_reference_assumes) {
  const VideoDecoderPlan plan = small_plan();
  ZT_REQUIRE_EQ(plan.steps.size(), 10U);
  ZT_REQUIRE_EQ(plan.convs.size(), 13U);
  const std::uint32_t channels[10][2] = {{4, 8}, {8, 8}, {8, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 2}, {2, 2}, {2, 12}, {12, 3}};
  for (std::size_t i = 0; i < 10; ++i) {
    ZT_CHECK_EQ(plan.steps[i].in_channels, channels[i][0]);
    ZT_CHECK_EQ(plan.steps[i].out_channels, channels[i][1]);
  }
  ZT_CHECK(plan.output_extent(kSmallLatent) == kSmallVideo);
  ZT_CHECK(plan.output_extent({1, 1, 1}) == (VideoExtent{1, 8, 8}));
  // the largest tensor is conv_out's: 5 x 8 x 12 positions x 12 channels = 5760 (the pixels, 5 x 16 x 24 x 3, are the same count)
  ZT_CHECK_EQ(plan.peak_elements(kSmallLatent), 5760ULL);
}

ZT_TEST(ltx25_video_vae, a_plan_that_cannot_be_built_is_refused) {
  using K = VaeBlockSpec::Kind;
  const std::array<VaeBlockSpec, 2> good{{{K::Res, 1, {1, 1, 1}, 1}, {K::Upsample, 1, {2, 2, 2}, 2}}};
  ZT_CHECK_OK(make_video_decoder_plan(4, 8, good, 3, 2));
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(0, 8, good, 3, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 0, good, 3, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, good, 0, 2), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, good, 3, 0), Errc::InvalidArgument, "must not be zero");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, std::span<const VaeBlockSpec>{}, 3, 2), Errc::InvalidArgument, "at least one block");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, good, 3, 2, -1.0F), Errc::InvalidArgument, "epsilon");
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, good, 3, 2, std::nanf("")), Errc::InvalidArgument, "epsilon");
  const std::array<VaeBlockSpec, 1> no_layers{{{K::Res, 0, {1, 1, 1}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, no_layers, 3, 2), Errc::InvalidArgument, "no residual blocks");
  const std::array<VaeBlockSpec, 1> flat{{{K::Upsample, 1, {1, 1, 1}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, flat, 3, 2), Errc::InvalidArgument, "does not enlarge");
  const std::array<VaeBlockSpec, 1> zero_axis{{{K::Upsample, 1, {2, 0, 2}, 1}}};
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, zero_axis, 3, 2), Errc::InvalidArgument, "does not enlarge");
  const std::array<VaeBlockSpec, 1> odd_multiplier{{{K::Upsample, 1, {2, 2, 2}, 3}}};
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, odd_multiplier, 3, 2), Errc::InvalidArgument, "multiplier");
  const std::array<VaeBlockSpec, 1> no_multiplier{{{K::Upsample, 1, {2, 2, 2}, 0}}};
  ZT_CHECK_ERR_MSG(make_video_decoder_plan(4, 8, no_multiplier, 3, 2), Errc::InvalidArgument, "multiplier");
}

// ======================================================================================================= the weight reader

namespace {

// A [2, 3, 3, 3, 3] convolution whose value at checkpoint index i is i (exact in every float type up to 256).
std::vector<TensorSpec> counting_conv(const std::string& stem, const std::string& type) {
  std::vector<float> w(2 * 3 * 27), b{10.0F, 20.0F};
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(i);
  const auto bytes = [&](const std::vector<float>& v) { return type == "F32" ? f32_bytes(v) : type == "BF16" ? bf16_bytes(v) : f16_bytes(v); };
  return {{"decoder." + stem + ".conv.weight", type, {2, 3, 3, 3, 3}, bytes(w)}, {"decoder." + stem + ".conv.bias", type, {2}, bytes(b)}};
}

void stats_into(std::vector<TensorSpec>& tensors, std::size_t n) {
  std::vector<float> a(n), b(n);
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = static_cast<float>(i + 1);
    b[i] = -static_cast<float>(i + 1);
  }
  tensors.push_back({"per_channel_statistics.std-of-means", "F32", {n}, f32_bytes(a)});
  tensors.push_back({"per_channel_statistics.mean-of-means", "F32", {n}, f32_bytes(b)});
}

void reads_the_counting_conv(const std::string& type) {
  std::vector<TensorSpec> tensors = counting_conv("up_blocks.1.conv", type);
  stats_into(tensors, 3);
  const std::filesystem::path path = write_safetensors("vae_source_" + type + ".safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointVideoVaeSource source(file.value());
  Result<ConvWeights> conv = source.conv("up_blocks.1.conv");
  ZT_REQUIRE_OK(conv);
  const ConvWeights& c = conv.value();
  ZT_CHECK_EQ(c.out_channels, 2U);
  ZT_CHECK_EQ(c.in_channels, 3U);
  ZT_CHECK((c.kernel == std::array<std::uint32_t, 3>{3, 3, 3}));
  ZT_REQUIRE_EQ(c.weight.size(), 162U);
  // the checkpoint's [out, in, tap] arrives as [out, tap, in]
  std::size_t wrong = 0;
  for (std::size_t co = 0; co < 2; ++co) {
    for (std::size_t ci = 0; ci < 3; ++ci) {
      for (std::size_t tap = 0; tap < 27; ++tap) {
        if (c.weight[(co * 27 + tap) * 3 + ci] != static_cast<float>((co * 3 + ci) * 27 + tap)) ++wrong;
      }
    }
  }
  ZT_CHECK_EQ(wrong, 0U);
  ZT_REQUIRE_EQ(c.bias.size(), 2U);
  ZT_CHECK_EQ(c.bias[0], 10.0F);
  ZT_CHECK_EQ(c.bias[1], 20.0F);

  Result<std::vector<float>> stdv = source.statistic(VaeStatistic::StdOfMeans);
  Result<std::vector<float>> mean = source.statistic(VaeStatistic::MeanOfMeans);
  ZT_REQUIRE_OK(stdv);
  ZT_REQUIRE_OK(mean);
  ZT_CHECK((stdv.value() == std::vector<float>{1.0F, 2.0F, 3.0F}));
  ZT_CHECK((mean.value() == std::vector<float>{-1.0F, -2.0F, -3.0F}));
}

}  // namespace

ZT_TEST(ltx25_video_vae, the_reader_permutes_a_float32_convolution_to_the_native_layout) { reads_the_counting_conv("F32"); }
ZT_TEST(ltx25_video_vae, the_reader_permutes_a_bfloat16_convolution_to_the_native_layout) { reads_the_counting_conv("BF16"); }
ZT_TEST(ltx25_video_vae, the_reader_permutes_a_float16_convolution_to_the_native_layout) { reads_the_counting_conv("F16"); }

ZT_TEST(ltx25_video_vae, the_reader_refuses_what_is_not_a_convolution_by_name) {
  const auto source_of = [](const std::string& file_name, const std::vector<TensorSpec>& tensors, Result<SafetensorsFile>& file) {
    file = SafetensorsFile::open(write_safetensors(file_name, tensors));
    ZT_REQUIRE_OK(file);
  };
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("vae_empty.safetensors", {{"unrelated", "F32", {1}, f32_bytes({1.0F})}}));
  ZT_REQUIRE_OK(file);
  {
    CheckpointVideoVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("conv_in"), Errc::NotFound, "decoder.conv_in.conv.weight");
    ZT_CHECK_ERR_MSG(source.statistic(VaeStatistic::StdOfMeans), Errc::NotFound, "std-of-means");
  }

  std::vector<TensorSpec> tensors = counting_conv("c", "F32");
  tensors.erase(tensors.begin() + 1);  // no bias
  source_of("vae_no_bias.safetensors", tensors, file);
  {
    CheckpointVideoVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::NotFound, "decoder.c.conv.bias");
  }

  tensors = counting_conv("c", "F32");
  tensors[0].shape = {2, 3, 3, 9};  // rank four, the same 162 elements
  source_of("vae_rank4.safetensors", tensors, file);
  {
    CheckpointVideoVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::InvalidArgument, "rank 4");
  }

  tensors = counting_conv("c", "F32");
  tensors[0].dtype = "I8";
  tensors[0].bytes.resize(162);
  source_of("vae_int8.safetensors", tensors, file);
  {
    CheckpointVideoVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::Unsupported, "I8");
  }

  tensors = counting_conv("c", "F32");
  tensors[1].shape = {3};
  tensors[1].bytes = f32_bytes({1.0F, 2.0F, 3.0F});
  source_of("vae_bias_length.safetensors", tensors, file);
  {
    CheckpointVideoVaeSource source(file.value());
    ZT_CHECK_ERR_MSG(source.conv("c"), Errc::InvalidArgument, "one bias per output channel");
  }

  // a prefix that is not the file's
  tensors = counting_conv("c", "F32");
  source_of("vae_prefix.safetensors", tensors, file);
  {
    CheckpointVideoVaeSource other(file.value(), "model.decoder.", "stats.");
    ZT_CHECK_ERR_MSG(other.conv("c"), Errc::NotFound, "model.decoder.c.conv.weight");
    CheckpointVideoVaeSource right(file.value());
    ZT_CHECK_OK(right.conv("c"));
  }
}

// ============================================================================================================== the decoder

ZT_TEST(ltx25_video_vae, the_decoder_matches_a_float64_reference_in_float32) {
  decode_and_compare(DType::F32, kF32Bound, kSmallLatent, 31, "vae_f32.safetensors");
}

ZT_TEST(ltx25_video_vae, the_decoder_in_bfloat16_stays_close_to_the_reference) {
  decode_and_compare(DType::BF16, kBf16Bound, kSmallLatent, 32, "vae_bf16.safetensors");
}

ZT_TEST(ltx25_video_vae, latents_of_other_shapes_decode_against_the_reference_too) {
  // a single position (both temporal neighbours of a frame are the frame itself), one frame, a single column, odd axes
  const VideoExtent extents[] = {{1, 1, 1}, {1, 3, 2}, {3, 1, 1}, {3, 2, 5}, {2, 5, 1}};
  std::uint64_t seed = 40;
  for (const VideoExtent& e : extents) decode_and_compare(DType::F32, kF32Bound, e, seed++, "vae_shapes.safetensors");
}

ZT_TEST(ltx25_video_vae, the_un_normalise_step_rounds_every_operation_in_the_activation_type) {
  const VideoDecoderPlan plan = small_plan();
  host::Context ctx = mock_context();
  for (const DType activation : {DType::F32, DType::BF16}) {
    const Synthetic model = make_synthetic(plan, activation, 50);
    Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("vae_unnorm.safetensors", model.tensors));
    ZT_REQUIRE_OK(file);
    CheckpointVideoVaeSource source(file.value());
    Result<VideoDecoder> decoder = VideoDecoder::create(ctx, plan, activation, source);
    ZT_REQUIRE_OK(decoder);
    Lcg rng(51);
    const std::vector<float> latent = random_floats(rng, kSmallLatent.positions() * plan.latent_channels, 1.0);
    Result<std::vector<float>> got = decoder.value().un_normalise(latent, kSmallLatent);
    ZT_REQUIRE_OK(got);
    ZT_REQUIRE_EQ(got.value().size(), latent.size());
    const auto round = [&](float v) { return activation == DType::BF16 ? bf16_to_f32(f32_to_bf16(v)) : v; };
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < latent.size(); ++i) {
      const std::size_t c = i % plan.latent_channels;
      const float product = round(round(latent[i]) * static_cast<float>(model.std_of_means[c]));
      const float want = round(product + static_cast<float>(model.mean_of_means[c]));
      if (got.value()[i] != want) ++wrong;
    }
    ZT_CHECK_EQ(wrong, 0U);
  }
}

namespace {

void steps_match_the_chain(DType activation) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, activation, 60);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("vae_steps.safetensors", model.tensors));
  ZT_REQUIRE_OK(file);
  CheckpointVideoVaeSource source(file.value());
  host::Context ctx = mock_context();
  Result<VideoDecoder> decoder = VideoDecoder::create(ctx, plan, activation, source);
  ZT_REQUIRE_OK(decoder);

  Lcg rng(61);
  const std::vector<float> latent = random_floats(rng, kSmallLatent.positions() * plan.latent_channels, 1.0);
  VideoDecodeOptions options;
  options.capture_stages = true;
  options.time_steps = true;
  Result<VideoDecodeResult> chain = decoder.value().decode(latent, kSmallLatent, options);
  ZT_REQUIRE_OK(chain);
  ZT_REQUIRE_EQ(chain.value().stages.size(), plan.steps.size() + 1);
  ZT_CHECK_EQ(chain.value().step_seconds.size(), plan.steps.size());
  ZT_CHECK(chain.value().seconds >= 0.0);

  // a step run from the chain's own input gives the chain's own output, bit for bit
  VideoExtent extent = kSmallLatent;
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    Result<VideoStepResult> step = decoder.value().run_step(i, extent, chain.value().stages[i].values);
    ZT_REQUIRE_OK(step);
    extent = plan.step_output_extent(i, extent);
    ZT_CHECK(step.value().extent == extent);
    if (!identical(step.value().values, chain.value().stages[i + 1].values)) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: step %zu '%s' on its own differs from the chain", dtype_name(activation), i, plan.steps[i].name.c_str()));
    }
  }
  // the unnormalised input of step 0 is what un_normalise returns
  Result<std::vector<float>> input = decoder.value().un_normalise(latent, kSmallLatent);
  ZT_REQUIRE_OK(input);
  ZT_CHECK(identical(input.value(), chain.value().stages[0].values));

  // the same decode without a capture gives the same pixels
  Result<VideoDecodeResult> plain = decoder.value().decode(latent, kSmallLatent);
  ZT_REQUIRE_OK(plain);
  ZT_CHECK(plain.value().stages.empty());
  ZT_CHECK(identical(plain.value().pixels, chain.value().pixels));
}

}  // namespace

ZT_TEST(ltx25_video_vae, one_step_from_the_chains_own_input_equals_the_chains_output_in_float32) { steps_match_the_chain(DType::F32); }
ZT_TEST(ltx25_video_vae, one_step_from_the_chains_own_input_equals_the_chains_output_in_bfloat16) { steps_match_the_chain(DType::BF16); }

ZT_TEST(ltx25_video_vae, a_decoder_is_reused_over_latents_of_different_extents) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 70);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("vae_reuse.safetensors", model.tensors));
  ZT_REQUIRE_OK(file);
  CheckpointVideoVaeSource source(file.value());
  host::Context ctx = mock_context();
  Result<VideoDecoder> decoder = VideoDecoder::create(ctx, plan, DType::F32, source);
  ZT_REQUIRE_OK(decoder);
  ZT_CHECK(decoder.value().weight_bytes() > 0);
  ZT_CHECK(decoder.value().activation() == DType::F32);

  // small, large, small again, the large one a second time: the buffers grow once and every result stays right
  const VideoExtent order[] = {{1, 1, 1}, {2, 2, 3}, {1, 2, 1}, {2, 2, 3}};
  std::uint64_t seed = 71;
  std::vector<float> first_large;
  for (const VideoExtent& e : order) {
    Lcg rng(seed++);
    const std::vector<float> latent = random_floats(rng, e.positions() * plan.latent_channels, 1.0);
    Result<VideoDecodeResult> run = decoder.value().decode(latent, e);
    ZT_REQUIRE_OK(run);
    const std::vector<Stage> want = reference_decode(model, latent, e);
    const double err = rel_l2(run.value().pixels, want.back().values);
    if (!(err <= kF32Bound)) {
      zt::record_failure(__FILE__, __LINE__, strf("latent %u x %u x %u after other extents: error %.3e", e.frames, e.height, e.width, err));
    }
  }
  // the same latent twice gives the same pixels, bit for bit
  Lcg rng(99);
  const std::vector<float> latent = random_floats(rng, kSmallLatent.positions() * plan.latent_channels, 1.0);
  Result<VideoDecodeResult> a = decoder.value().decode(latent, kSmallLatent);
  Result<VideoDecodeResult> b = decoder.value().decode(latent, kSmallLatent);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(identical(a.value().pixels, b.value().pixels));
}

// ============================================================================================================== tiling

namespace {

// The intervals of one axis as the engine's tiling cuts them, and the output positions they cover: the test's own copy of the
// arithmetic of video_vae/tiling.py (split_in_spatial, split_in_temporal, map_temporal_slice, map_spatial_slice), from the engine
// sources, not from the decoder under test. Along one axis, an output position covered by more than one interval is a seam.
std::vector<int> axis_coverage(std::uint32_t length, std::uint32_t tile, std::uint32_t overlap, std::uint32_t scale, bool temporal) {
  std::vector<std::array<std::uint32_t, 2>> intervals;
  if (tile == 0 || length <= tile) {
    intervals.push_back({0, length});
  } else {
    const std::uint32_t amount = (length + tile - 2 * overlap - 1) / (tile - overlap);
    for (std::uint32_t i = 0; i < amount; ++i) {
      std::uint32_t begin = i * (tile - overlap);
      intervals.push_back({begin, i + 1 == amount ? length : begin + tile});
      if (temporal && i > 0) intervals.back()[0] -= 1;
    }
  }
  const std::uint32_t out_length = temporal ? scale * (length - 1) + 1 : length * scale;
  std::vector<int> coverage(out_length, 0);
  for (const auto& interval : intervals) {
    const std::uint32_t begin = interval[0] * scale;
    const std::uint32_t end = temporal ? 1 + (interval[1] - 1) * scale : interval[1] * scale;
    for (std::uint32_t p = begin; p < end; ++p) coverage[p] += 1;
  }
  return coverage;
}

// Worst per-position error of the tiled decode against the untiled one, split by whether the position is covered by more than one
// tile (a seam) or by exactly one, in units of the video's peak value.
std::array<double, 2> seam_errors(const std::vector<float>& tiled, const std::vector<float>& whole, VideoExtent video,
                                  std::uint32_t channels, const std::vector<int>& frames_cov, const std::vector<int>& rows_cov,
                                  const std::vector<int>& cols_cov) {
  ZT_REQUIRE_EQ(tiled.size(), whole.size());
  double peak = 0.0;
  for (const float v : whole) peak = std::max(peak, std::fabs(static_cast<double>(v)));
  double seam = 0.0, interior = 0.0;
  for (std::uint32_t f = 0; f < video.frames; ++f) {
    for (std::uint32_t h = 0; h < video.height; ++h) {
      for (std::uint32_t w = 0; w < video.width; ++w) {
        double err = 0.0;
        const std::size_t base = (std::size_t{f} * video.height + h) * video.width + w;
        for (std::uint32_t c = 0; c < channels; ++c) {
          err = std::max(err, std::fabs(static_cast<double>(tiled[base * channels + c]) - static_cast<double>(whole[base * channels + c])));
        }
        if (frames_cov[f] > 1 || rows_cov[h] > 1 || cols_cov[w] > 1) {
          seam = std::max(seam, err);
        } else {
          interior = std::max(interior, err);
        }
      }
    }
  }
  const double unit = peak > 0.0 ? peak : 1.0;
  return {seam / unit, interior / unit};
}

VideoDecoder build_decoder(host::Context& ctx, const Synthetic& model, DType activation, const std::string& file_name,
                           std::unique_ptr<SafetensorsFile>& keep_file, std::unique_ptr<CheckpointVideoVaeSource>& keep_source) {
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(file_name, model.tensors));
  ZT_REQUIRE_OK(file);
  keep_file = std::make_unique<SafetensorsFile>(std::move(file).value());
  keep_source = std::make_unique<CheckpointVideoVaeSource>(*keep_file);
  Result<VideoDecoder> decoder = VideoDecoder::create(ctx, model.plan, activation, *keep_source);
  ZT_REQUIRE_OK(decoder);
  return std::move(decoder).value();
}

// A decoder whose weights read only the centre tap of every convolution: each output position then depends on exactly one latent
// position (the norms and residuals are per position, the shuffles rearrange inside one position's block), so a tiled decode of it
// must reproduce the untiled one to float precision however it is cut. What this isolates is the tiling itself - the slicing of
// the latent, where each tile lands, the masks and their normalisation - from the boundary approximation any real decoder makes.
Synthetic make_pointwise(const VideoDecoderPlan& plan, DType storage, std::uint64_t seed) {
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
    std::vector<float> weight(static_cast<std::size_t>(spec.out_channels) * spec.in_channels * 27, 0.0f);
    for (std::uint32_t co = 0; co < spec.out_channels; ++co) {
      weight[(static_cast<std::size_t>(co) * spec.in_channels + (co % spec.in_channels)) * 27 + 13] = 0.7f;  // the centre tap
    }
    weight = keep(std::move(weight));
    const std::vector<float> bias = keep(random_floats(rng, spec.out_channels, 0.2));
    ConvRef ref;
    ref.out = spec.out_channels;
    ref.in = spec.in_channels;
    ref.weight = widen(weight);
    ref.bias = widen(bias);
    m.convs[spec.stem] = std::move(ref);
    m.tensors.push_back({"decoder." + spec.stem + ".conv.weight", type, {spec.out_channels, spec.in_channels, 3, 3, 3}, bytes(weight)});
    m.tensors.push_back({"decoder." + spec.stem + ".conv.bias", type, {spec.out_channels}, bytes(bias)});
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

// One exactness case on the pointwise decoder: tiled against untiled (rel), tiled against the float64 reference, and the worst
// errors at seams and away from them, all of the video's peak.
std::array<double, 3> pointwise_case(DType activation, VideoExtent extent, const VideoTiling& tiling, std::uint64_t seed,
                                     const std::string& file_name) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_pointwise(plan, activation, seed);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> keep_file;
  std::unique_ptr<CheckpointVideoVaeSource> keep_source;
  VideoDecoder decoder = build_decoder(ctx, model, activation, file_name, keep_file, keep_source);
  Lcg rng(seed + 1);
  const std::vector<float> latent = random_floats(rng, extent.positions() * plan.latent_channels, 1.0);

  Result<VideoDecodeResult> whole = decoder.decode(latent, extent);
  ZT_REQUIRE_OK(whole);
  Result<VideoDecodeResult> tiled = decoder.decode_tiled(latent, extent, tiling);
  ZT_REQUIRE_OK(tiled);
  ZT_CHECK(tiled.value().extent == whole.value().extent);
  ZT_REQUIRE_EQ(tiled.value().pixels.size(), whole.value().pixels.size());

  const double rel = rel_l2(tiled.value().pixels, widen(whole.value().pixels));
  const std::vector<Stage> ref = reference_decode(model, latent, extent);
  const double ref_err = rel_l2(tiled.value().pixels, ref.back().values);
  const VideoExtent video = whole.value().extent;
  const std::uint32_t scale_f = plan.output_extent({2, 1, 1}).frames - plan.output_extent({1, 1, 1}).frames;
  const std::uint32_t scale_h = plan.output_extent({1, 1, 1}).height;
  const std::uint32_t scale_w = plan.output_extent({1, 1, 1}).width;
  const auto seams = seam_errors(tiled.value().pixels, whole.value().pixels, video, plan.pixel_channels,
                                 axis_coverage(extent.frames, tiling.tile_frames, tiling.overlap_frames, scale_f, true),
                                 axis_coverage(extent.height, tiling.tile_rows, tiling.overlap_rows, scale_h, false),
                                 axis_coverage(extent.width, tiling.tile_cols, tiling.overlap_cols, scale_w, false));
  std::printf("[ltx25_video_vae] pointwise tiled %s latent %ux%ux%u tiles f%u/%u r%u/%u c%u/%u: vs whole rel %.3e, vs reference %.3e, "
              "seam %.3e, interior %.3e (of peak)\n",
              dtype_name(activation), extent.frames, extent.height, extent.width, tiling.tile_frames, tiling.overlap_frames,
              tiling.tile_rows, tiling.overlap_rows, tiling.tile_cols, tiling.overlap_cols, rel, ref_err, seams[0], seams[1]);
  return {rel, seams[0], seams[1]};
}

}  // namespace

ZT_TEST(ltx25_video_vae, a_tiling_that_cuts_nothing_is_the_decode_bit_for_bit) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 130);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> keep_file;
  std::unique_ptr<CheckpointVideoVaeSource> keep_source;
  VideoDecoder decoder = build_decoder(ctx, model, DType::F32, "vae_tiling_identity.safetensors", keep_file, keep_source);
  const VideoExtent extent{3, 4, 5};
  Lcg rng(131);
  const std::vector<float> latent = random_floats(rng, extent.positions() * plan.latent_channels, 1.0);
  Result<VideoDecodeResult> whole = decoder.decode(latent, extent);
  ZT_REQUIRE_OK(whole);
  // no tile sizes at all, and tile sizes that still leave every axis in one piece: both are the decode itself
  for (const VideoTiling tiling : {VideoTiling{}, VideoTiling{9, 2, 9, 2, 9, 2}, VideoTiling{3, 1, 4, 1, 5, 1}}) {
    Result<VideoDecodeResult> tiled = decoder.decode_tiled(latent, extent, tiling);
    ZT_REQUIRE_OK(tiled);
    ZT_CHECK(tiled.value().extent == whole.value().extent);
    ZT_CHECK(identical(tiled.value().pixels, whole.value().pixels));
  }
}

// With a decoder that sees one latent position at a time, any tiling must give the untiled decode: this is the seam test proper.
// (A real decoder's convolutions reach about seven latent positions, so on real weights the tiles near a cut are approximations
// the masks blend; that is measured by the overlap test below, as it is in the engine.)
ZT_TEST(ltx25_video_vae, on_a_pointwise_decoder_every_tiling_is_the_untiled_decode) {
  const std::array<double, 3> worst = [&] {
    std::array<double, 3> w{0, 0, 0};
    const auto take = [&](std::array<double, 3> got) {
      for (std::size_t i = 0; i < 3; ++i) w[i] = std::max(w[i], got[i]);
    };
    take(pointwise_case(DType::F32, {4, 5, 6}, VideoTiling{0, 0, 3, 1, 4, 1}, 140, "vae_tiling_pw_spatial.safetensors"));
    take(pointwise_case(DType::F32, {4, 5, 6}, VideoTiling{3, 1, 0, 0, 0, 0}, 141, "vae_tiling_pw_temporal.safetensors"));
    take(pointwise_case(DType::F32, {4, 5, 6}, VideoTiling{3, 1, 3, 1, 4, 1}, 142, "vae_tiling_pw_all.safetensors"));
    take(pointwise_case(DType::F32, {5, 6, 7}, VideoTiling{2, 1, 2, 1, 3, 2}, 143, "vae_tiling_pw_small.safetensors"));
    take(pointwise_case(DType::F32, {1, 5, 6}, VideoTiling{0, 0, 2, 1, 2, 1}, 144, "vae_tiling_pw_one_frame.safetensors"));
    take(pointwise_case(DType::F32, {3, 4, 1}, VideoTiling{2, 1, 3, 1, 0, 0}, 145, "vae_tiling_pw_one_column.safetensors"));
    return w;
  }();
  // measured: every case is exact to float rounding (worst rel and seam printed above); the bounds keep two orders of room
  ZT_CHECK(worst[0] <= 1e-5);
  ZT_CHECK(worst[1] <= 1e-5);
  ZT_CHECK(worst[2] <= 1e-5);
  const std::array<double, 3> bf = pointwise_case(DType::BF16, {4, 5, 6}, VideoTiling{3, 1, 3, 1, 4, 1}, 146, "vae_tiling_pw_bf16.safetensors");
  ZT_CHECK(bf[0] <= 1e-4);
  ZT_CHECK(bf[1] <= 1e-4);
  ZT_CHECK(bf[2] <= 1e-4);
}

// On real weights the overlap is what stands between the seams and the convolutions' reach: with none, neighbouring tiles are cut
// hard and their boundary errors stand; each added latent position of overlap must buy error down, everywhere including the seams.
ZT_TEST(ltx25_video_vae, the_overlap_is_what_keeps_the_seams_quiet) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 160);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> keep_file;
  std::unique_ptr<CheckpointVideoVaeSource> keep_source;
  VideoDecoder decoder = build_decoder(ctx, model, DType::F32, "vae_tiling_overlap.safetensors", keep_file, keep_source);
  const VideoExtent extent{6, 9, 9};
  Lcg rng(161);
  const std::vector<float> latent = random_floats(rng, extent.positions() * plan.latent_channels, 1.0);
  Result<VideoDecodeResult> whole = decoder.decode(latent, extent);
  ZT_REQUIRE_OK(whole);
  const VideoExtent video = whole.value().extent;
  const std::uint32_t scale_f = plan.output_extent({2, 1, 1}).frames - plan.output_extent({1, 1, 1}).frames;
  const std::uint32_t scale_h = plan.output_extent({1, 1, 1}).height;

  std::array<double, 3> rels{};
  std::array<std::array<double, 2>, 3> splits{};
  const std::array<VideoTiling, 3> tilings{VideoTiling{4, 0, 4, 0, 4, 0}, VideoTiling{4, 1, 4, 1, 4, 1}, VideoTiling{4, 3, 4, 3, 4, 3}};
  for (std::size_t i = 0; i < tilings.size(); ++i) {
    Result<VideoDecodeResult> tiled = decoder.decode_tiled(latent, extent, tilings[i]);
    ZT_REQUIRE_OK(tiled);
    rels[i] = rel_l2(tiled.value().pixels, widen(whole.value().pixels));
    splits[i] = seam_errors(tiled.value().pixels, whole.value().pixels, video, plan.pixel_channels,
                            axis_coverage(extent.frames, tilings[i].tile_frames, tilings[i].overlap_frames, scale_f, true),
                            axis_coverage(extent.height, tilings[i].tile_rows, tilings[i].overlap_rows, scale_h, false),
                            axis_coverage(extent.width, tilings[i].tile_cols, tilings[i].overlap_cols, scale_h, false));
    std::printf("[ltx25_video_vae] overlap %u: vs whole rel %.3e, seam %.3e, interior %.3e (of peak)\n", tilings[i].overlap_frames,
                rels[i], splits[i][0], splits[i][1]);
  }
  // Measured on this decoder (the printed lines are the record): no overlap 1.02, one latent position 0.87, three 0.66 of
  // relative L2 error, and at three the worst seam is 0.93 of the peak against 0.53 away from the seams. This little decoder's
  // convolutions reach about seven latent positions while its tiles here are four, so no overlap makes the seams exact - the
  // checks keep what the tiling promises: every added position of overlap buys error down, and the seams end up the same kind
  // of wrong as the rest of a tile, not a different kind.
  ZT_CHECK(rels[1] < rels[0]);
  ZT_CHECK(rels[2] < rels[1]);
  ZT_CHECK(rels[2] <= 0.75);
  ZT_CHECK(splits[2][0] <= 2.5 * splits[2][1]);
}

ZT_TEST(ltx25_video_vae, a_tiling_that_cannot_be_used_is_refused) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 150);
  host::Context ctx = mock_context();
  std::unique_ptr<SafetensorsFile> keep_file;
  std::unique_ptr<CheckpointVideoVaeSource> keep_source;
  VideoDecoder decoder = build_decoder(ctx, model, DType::F32, "vae_tiling_refused.safetensors", keep_file, keep_source);
  const VideoExtent extent{3, 4, 5};
  Lcg rng(151);
  const std::vector<float> latent = random_floats(rng, extent.positions() * plan.latent_channels, 1.0);

  VideoDecodeOptions capture;
  capture.capture_stages = true;
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{}, capture), Errc::InvalidArgument, "neither stages nor step times");
  VideoDecodeOptions timed;
  timed.time_steps = true;
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{}, timed), Errc::InvalidArgument, "neither stages nor step times");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{0, 1, 0, 0, 0, 0}), Errc::InvalidArgument, "no frame tile size");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{2, 2, 0, 0, 0, 0}), Errc::InvalidArgument, "not smaller than the frame tile");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{0, 0, 3, 3, 0, 0}), Errc::InvalidArgument, "not smaller than the row tile");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(latent, extent, VideoTiling{0, 0, 0, 0, 1, 1}), Errc::InvalidArgument, "not smaller than the column tile");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled({}, {0, 4, 5}, VideoTiling{}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled(std::span<const float>(latent).first(latent.size() - 1), extent, VideoTiling{2, 1, 2, 1, 2, 1}),
                   Errc::InvalidArgument, "latent values");
  // a tile that still passes the operations' element index is refused by geometry, before any latent data is needed: the whole
  // extent does not fit, tiles of a quarter of it do (the plan's own arithmetic says so, checked here, not assumed)
  const VideoExtent big{24, 400, 400};
  const std::uint64_t limit = (1ull << 31) - 1;
  ZT_CHECK(plan.peak_elements(big) > limit);
  ZT_CHECK(plan.peak_elements({24, 100, 100}) <= limit);
  ZT_CHECK_ERR_MSG(decoder.decode_tiled({}, big, VideoTiling{24, 0, 400, 0, 400, 0}), Errc::LimitExceeded, "make the tiles smaller");
  ZT_CHECK_ERR_MSG(decoder.decode_tiled({}, big, VideoTiling{24, 0, 100, 0, 100, 0}), Errc::InvalidArgument, "latent values");
  // and after every refusal the decoder still decodes
  ZT_CHECK_OK(decoder.decode(latent, extent));
  Result<VideoDecodeResult> tiled = decoder.decode_tiled(latent, extent, VideoTiling{2, 1, 3, 1, 4, 1});
  ZT_REQUIRE_OK(tiled);
}
// ============================================================================================================== refusals

namespace {

// The small decoder's file with `edit` applied to its tensors, or the decoder's creation error.
Result<VideoDecoder> create_from_edited(host::Context& ctx, const std::string& file_name, DType activation,
                                        const std::function<void(std::vector<TensorSpec>&)>& edit) {
  const VideoDecoderPlan plan = small_plan();
  Synthetic model = make_synthetic(plan, DType::F32, 80);
  edit(model.tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors(file_name, model.tensors));
  if (!file) return std::move(file).take_error();
  CheckpointVideoVaeSource source(file.value());
  return VideoDecoder::create(ctx, plan, activation, source);
}

TensorSpec& find_tensor(std::vector<TensorSpec>& tensors, const std::string& name) {
  for (TensorSpec& t : tensors) {
    if (t.name == name) return t;
  }
  zt::fatal(__FILE__, __LINE__, "no tensor " + name);
}

}  // namespace

ZT_TEST(ltx25_video_vae, a_decoder_that_does_not_fit_its_checkpoint_is_refused_by_layer) {
  host::Context ctx = mock_context();
  const auto none = [](std::vector<TensorSpec>&) {};
  ZT_CHECK_OK(create_from_edited(ctx, "vae_ok.safetensors", DType::F32, none));
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_f16.safetensors", DType::F16, none), Errc::Unsupported, "F32 or BF16");

  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_missing.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        const std::string name = "decoder.up_blocks.1.conv.conv.bias";
                                        t.erase(std::remove_if(t.begin(), t.end(), [&](const TensorSpec& s) { return s.name == name; }), t.end());
                                      }),
                   Errc::NotFound, "convolution 'up_blocks.1.conv'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_channels.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "decoder.conv_in.conv.weight");
                                        w.shape = {3, 4, 3, 3, 3};
                                        w.bytes.resize(3 * 4 * 27 * 4);
                                        TensorSpec& b = find_tensor(t, "decoder.conv_in.conv.bias");  // a consistent file: three outputs
                                        b.shape = {3};
                                        b.bytes.resize(3 * 4);
                                      }),
                   Errc::InvalidArgument, "the plan needs [8, 4, 3 x 3 x 3]");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_kernel.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "decoder.conv_in.conv.weight");
                                        w.shape = {8, 4, 1, 3, 3};
                                        w.bytes.resize(8 * 4 * 9 * 4);
                                      }),
                   Errc::InvalidArgument, "convolution 'conv_in'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_i8.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& w = find_tensor(t, "decoder.conv_out.conv.weight");
                                        w.dtype = "I8";
                                        w.bytes.resize(w.bytes.size() / 4);
                                      }),
                   Errc::Unsupported, "convolution 'conv_out'");
  ZT_CHECK_ERR_MSG(create_from_edited(ctx, "vae_stats.safetensors", DType::F32,
                                      [](std::vector<TensorSpec>& t) {
                                        TensorSpec& s = find_tensor(t, "per_channel_statistics.mean-of-means");
                                        s.shape = {5};
                                        s.bytes.resize(5 * 4);
                                      }),
                   Errc::InvalidArgument, "per-channel statistics");
  ZT_CHECK_ERR(create_from_edited(ctx, "vae_no_stats.safetensors", DType::F32,
                                  [](std::vector<TensorSpec>& t) {
                                    t.erase(std::remove_if(t.begin(), t.end(), [](const TensorSpec& s) { return s.name.rfind("per_channel", 0) == 0; }),
                                            t.end());
                                  }),
               Errc::NotFound);
}

ZT_TEST(ltx25_video_vae, a_decode_that_cannot_run_is_refused_and_the_decoder_stays_usable) {
  const VideoDecoderPlan plan = small_plan();
  const Synthetic model = make_synthetic(plan, DType::F32, 90);
  Result<SafetensorsFile> file = SafetensorsFile::open(write_safetensors("vae_decode_refusals.safetensors", model.tensors));
  ZT_REQUIRE_OK(file);
  CheckpointVideoVaeSource source(file.value());
  host::Context ctx = mock_context();
  Result<VideoDecoder> decoder = VideoDecoder::create(ctx, plan, DType::F32, source);
  ZT_REQUIRE_OK(decoder);
  VideoDecoder& d = decoder.value();

  const std::vector<float> latent(kSmallLatent.positions() * plan.latent_channels, 0.5F);
  ZT_CHECK_ERR_MSG(d.decode(std::span<const float>(latent).first(latent.size() - 1), kSmallLatent), Errc::InvalidArgument, "latent values");
  ZT_CHECK_ERR_MSG(d.decode(latent, VideoExtent{0, 2, 3}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.decode(latent, VideoExtent{2, 0, 3}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.decode(latent, VideoExtent{2, 2, 0}), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.decode({}, VideoExtent{2, 65537, 3}), Errc::LimitExceeded, "above 65536");
  // an extent whose largest tensor the operations cannot index: refused before the data is looked at, with the way out in the message
  ZT_CHECK_ERR_MSG(d.decode({}, VideoExtent{60000, 60000, 60000}), Errc::LimitExceeded, "decode it in tiles");
  ZT_CHECK_ERR_MSG(d.un_normalise({}, VideoExtent{60000, 60000, 60000}), Errc::LimitExceeded, "decode it in tiles");
  ZT_CHECK_ERR_MSG(d.un_normalise(std::span<const float>(latent).first(3), kSmallLatent), Errc::InvalidArgument, "latent values");

  // run_step
  const std::vector<float> step_input(kSmallLatent.positions() * plan.steps[0].in_channels, 1.0F);
  ZT_CHECK_ERR_MSG(d.run_step(plan.steps.size(), kSmallLatent, step_input), Errc::InvalidArgument, "does not exist");
  ZT_CHECK_ERR_MSG(d.run_step(0, kSmallLatent, std::span<const float>(step_input).first(step_input.size() - 1)), Errc::InvalidArgument,
                   "takes 48 values");
  ZT_CHECK_ERR_MSG(d.run_step(0, VideoExtent{2, 0, 3}, step_input), Errc::InvalidArgument, "zero axis");
  ZT_CHECK_ERR_MSG(d.run_step(1, VideoExtent{60000, 60000, 60000}, {}), Errc::InvalidArgument, "values");

  // none of the refusals touched the decoder
  Lcg rng(91);
  const std::vector<float> good = random_floats(rng, kSmallLatent.positions() * plan.latent_channels, 1.0);
  Result<VideoDecodeResult> run = d.decode(good, kSmallLatent);
  ZT_REQUIRE_OK(run);
  const std::vector<Stage> want = reference_decode(model, good, kSmallLatent);
  ZT_CHECK(rel_l2(run.value().pixels, want.back().values) <= kF32Bound);
}
