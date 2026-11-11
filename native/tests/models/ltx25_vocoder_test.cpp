// The LTX 2.5 vocoder (VocoderWithBWE) with no checkpoint: small generators with synthetic weights through the mock backend
// plugin, checked against a float64 implementation written in this file that shares no code with the one under test. It follows
// the engine's definitions (audio_vae/vocoder.py): the mel rearranged channel = channel * bins + bin, the transposed
// convolutions with (kernel - stride) / 2 of padding, the AMP blocks of three activation/convolution pairs with a residual
// per pair and a mean over the parallel blocks, the anti-aliased activation as upsample (replicate pad, transposed
// convolution, crop) -> SnakeBeta -> low-pass (replicate pad (5, 6), strided convolution), the causal STFT (left pad of
// filter - hop, real rows then imaginary rows), the log-mel, and the hann-sinc resampler of the skip connection (replicate
// pad of width, transposed convolution, crop [2 * width * ratio, kernel - ratio]). The same graph against the real
// checkpoint and the engine's golden tensors is ltx25_vocoder_golden_test.
//
// What is checked: the family dimensions; the whole vocoder in float32 and in bfloat16 against the reference; the captured
// base waveform; reuse over mel lengths; the checkpoint reader on a file written in the test (the "vocoder." prefix, a
// bfloat16 tensor among float32 ones); the refusals.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/ltx25_vocoder.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

// Small but faithful: two base stages (x4), two BWE stages (x6), two mel bins, a filter of 8 with hop 2, 2 Hz in and
// 6 Hz out so the resampler's ratio is the family's 3.
VocoderDims tiny_dims() {
  VocoderDims d;
  d.base.in_channels = 4;
  d.base.initial_channel = 8;
  d.base.upsample_rates = {2, 2};
  d.base.upsample_kernels = {4, 4};
  d.base.resblock_kernels = {3, 5};
  d.base.resblock_dilations = {{1, 3, 5}, {1, 3, 5}};
  d.bwe.in_channels = 4;
  d.bwe.initial_channel = 8;
  d.bwe.upsample_rates = {3, 2};
  d.bwe.upsample_kernels = {5, 4};
  d.bwe.resblock_kernels = {3, 5};
  d.bwe.resblock_dilations = {{1, 3, 5}, {1, 3, 5}};
  d.bwe.apply_final_activation = false;
  d.stft_filter = 8;
  d.stft_hop = 2;
  d.mel_bins = 2;
  d.input_sample_rate = 2;
  d.output_sample_rate = 6;
  return d;
}

// --------------------------------------------------------------------------------------------- the synthetic weights

// A weight source filled by formula: every tensor the loader asks for, from one seeded generator, in the checkpoint's
// layouts. `tensor` refuses a name it does not hold, like a checkpoint that lacks it.
class SynthSource final : public VocoderWeightSource {
 public:
  std::map<std::string, std::vector<float>> store;

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    const auto found = store.find(name);
    if (found == store.end()) return make_error(Errc::NotFound, "no synthetic tensor '" + name + "'");
    std::uint64_t expect = 1;
    for (const std::uint64_t d : shape) expect *= d;
    if (found->second.size() != expect) {
      return make_error(Errc::InvalidArgument, strf("synthetic tensor '%s' has %zu values, %llu asked", name.c_str(), found->second.size(),
                                                   static_cast<unsigned long long>(expect)));
    }
    return found->second;
  }
};

void put(SynthSource& s, Lcg& rng, const std::string& name, std::size_t n, double scale) { s.store[name] = random_floats(rng, n, scale); }

// A source that remembers what it was asked for, and answers from another.
class RecordingSource final : public VocoderWeightSource {
 public:
  struct Request {
    std::string name;
    std::vector<std::uint64_t> shape;
  };
  explicit RecordingSource(VocoderWeightSource& inner) : inner_(inner) {}
  std::vector<Request> requests;

  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    requests.push_back({name, std::vector<std::uint64_t>(shape.begin(), shape.end())});
    return inner_.tensor(name, shape);
  }

 private:
  VocoderWeightSource& inner_;
};

void put_activation(SynthSource& s, Lcg& rng, const std::string& stem, std::uint32_t channels) {
  put(s, rng, stem + ".upsample.filter", 12, 0.3);
  put(s, rng, stem + ".downsample.lowpass.filter", 12, 0.3);
  put(s, rng, stem + ".act.alpha", channels, 0.4);
  put(s, rng, stem + ".act.beta", channels, 0.4);
}

void put_generator(SynthSource& s, Lcg& rng, const std::string& prefix, const BigVganDims& d) {
  put(s, rng, prefix + ".conv_pre.weight", std::size_t{d.initial_channel} * d.in_channels * 7, 0.2);
  put(s, rng, prefix + ".conv_pre.bias", d.initial_channel, 0.1);
  for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
    const std::uint32_t cin = d.initial_channel >> i;
    const std::uint32_t cout = d.initial_channel >> (i + 1);
    put(s, rng, prefix + ".ups." + std::to_string(i) + ".weight", std::size_t{cin} * cout * d.upsample_kernels[i], 0.2);
    put(s, rng, prefix + ".ups." + std::to_string(i) + ".bias", cout, 0.1);
    for (std::size_t j = 0; j < d.resblock_kernels.size(); ++j) {
      const std::string stem = prefix + ".resblocks." + std::to_string(i * d.resblock_kernels.size() + j);
      for (int p = 0; p < 3; ++p) {
        const std::string pair = std::to_string(p);
        put(s, rng, stem + ".convs1." + pair + ".weight", std::size_t{cout} * cout * d.resblock_kernels[j], 0.15);
        put(s, rng, stem + ".convs1." + pair + ".bias", cout, 0.1);
        put(s, rng, stem + ".convs2." + pair + ".weight", std::size_t{cout} * cout * d.resblock_kernels[j], 0.15);
        put(s, rng, stem + ".convs2." + pair + ".bias", cout, 0.1);
        put_activation(s, rng, stem + ".acts1." + pair, cout);
        put_activation(s, rng, stem + ".acts2." + pair, cout);
      }
    }
  }
  put_activation(s, rng, prefix + ".act_post", d.final_channel());
  put(s, rng, prefix + ".conv_post.weight", std::size_t{2} * d.final_channel() * 7, 0.2);
  if (d.bias_at_final) put(s, rng, prefix + ".conv_post.bias", 2, 0.1);
}

SynthSource make_source(const VocoderDims& dims) {
  SynthSource s;
  Lcg rng(4242);
  put_generator(s, rng, "vocoder", dims.base);
  put_generator(s, rng, "bwe_generator", dims.bwe);
  const std::uint32_t freqs = dims.stft_filter / 2 + 1;
  put(s, rng, "mel_stft.stft_fn.forward_basis", std::size_t{2} * freqs * dims.stft_filter, 0.4);
  put(s, rng, "mel_stft.mel_basis", std::size_t{dims.mel_bins} * freqs, 0.4);
  return s;
}

// ------------------------------------------------------------------------------------------------ the reference, f64

// [length][channels], channels last.
struct Sig {
  std::uint32_t len{0}, ch{0};
  Vec v;
  Sig() = default;
  Sig(std::uint32_t l, std::uint32_t c) : len(l), ch(c), v(std::size_t{l} * c, 0.0) {}
  std::size_t at(std::uint32_t t, std::uint32_t c) const { return std::size_t{t} * ch + c; }
};

// A copy on purpose: callers hold one tensor while asking for the next.
Vec W(const SynthSource& s, const std::string& name) {
  const auto found = s.store.find(name);
  ZT_REQUIRE(found != s.store.end());
  return widen(found->second);
}

// Zero-padded convolution, weight [out][in][k].
Sig conv_ref(const Sig& x, const Vec& w, const Vec& b, std::uint32_t out, std::uint32_t k, std::uint32_t pad_l, std::uint32_t pad_r,
             std::uint32_t dil = 1, std::uint32_t stride = 1) {
  Sig y((x.len + pad_l + pad_r - dil * (k - 1) - 1) / stride + 1, out);
  for (std::uint32_t t = 0; t < y.len; ++t) {
    for (std::uint32_t co = 0; co < out; ++co) {
      double acc = b[co];
      for (std::uint32_t ci = 0; ci < x.ch; ++ci) {
        for (std::uint32_t tap = 0; tap < k; ++tap) {
          const long src = static_cast<long>(t * stride) + static_cast<long>(tap * dil) - static_cast<long>(pad_l);
          if (src < 0 || src >= static_cast<long>(x.len)) continue;
          acc += w[(std::size_t{co} * x.ch + ci) * k + tap] * x.v[x.at(static_cast<std::uint32_t>(src), ci)];
        }
      }
      y.v[y.at(t, co)] = acc;
    }
  }
  return y;
}

// Transposed convolution, weight [in][out][k], as the engine defines it: the scatter, cropped `pad` on each side.
Sig transpose_ref(const Sig& x, const Vec& w, const Vec* b, std::uint32_t out, std::uint32_t k, std::uint32_t stride, std::uint32_t pad) {
  Sig full((x.len - 1) * stride + k, out);
  for (std::uint32_t t = 0; t < x.len; ++t) {
    for (std::uint32_t ci = 0; ci < x.ch; ++ci) {
      for (std::uint32_t tap = 0; tap < k; ++tap) {
        const std::uint32_t q = t * stride + tap;
        for (std::uint32_t co = 0; co < out; ++co) {
          full.v[full.at(q, co)] += x.v[x.at(t, ci)] * w[(std::size_t{ci} * out + co) * k + tap];
        }
      }
    }
  }
  Sig y(full.len - 2 * pad, out);
  for (std::uint32_t t = 0; t < y.len; ++t) {
    for (std::uint32_t co = 0; co < out; ++co) y.v[y.at(t, co)] = full.v[full.at(t + pad, co)] + (b != nullptr ? (*b)[co] : 0.0);
  }
  return y;
}

Sig replicate_pad(const Sig& x, std::uint32_t left, std::uint32_t right) {
  Sig y(x.len + left + right, x.ch);
  for (std::uint32_t t = 0; t < y.len; ++t) {
    const long clamped = std::min(std::max(static_cast<long>(t) - static_cast<long>(left), 0L), static_cast<long>(x.len) - 1);
    const std::uint32_t src = static_cast<std::uint32_t>(clamped);
    for (std::uint32_t c = 0; c < x.ch; ++c) y.v[y.at(t, c)] = x.v[x.at(src, c)];
  }
  return y;
}

// Activation1d(SnakeBeta): upsample x2 (the engine multiplies by the ratio), the snake, the low-pass at stride 2.
Sig activation_ref(const Sig& x, const SynthSource& s, const std::string& stem) {
  const Vec& up_f = W(s, stem + ".upsample.filter");
  const Vec& down_f = W(s, stem + ".downsample.lowpass.filter");
  const Vec& alpha_log = W(s, stem + ".act.alpha");
  const Vec& beta_log = W(s, stem + ".act.beta");
  // replicate pad (5, 5), transposed convolution stride 2 of 12 taps, crop [15, 15 + 2L)
  const Sig padded = replicate_pad(x, 5, 5);
  Sig full((padded.len - 1) * 2 + 12, x.ch);
  for (std::uint32_t t = 0; t < padded.len; ++t) {
    for (std::uint32_t tap = 0; tap < 12; ++tap) {
      for (std::uint32_t c = 0; c < x.ch; ++c) full.v[full.at(t * 2 + tap, c)] += padded.v[padded.at(t, c)] * up_f[tap] * 2.0;
    }
  }
  Sig up(2 * x.len, x.ch);
  for (std::uint32_t t = 0; t < up.len; ++t) {
    for (std::uint32_t c = 0; c < x.ch; ++c) {
      const double a = std::exp(alpha_log[c]);
      const double value = full.v[full.at(t + 15, c)];
      up.v[up.at(t, c)] = value + std::sin(a * value) * std::sin(a * value) / (std::exp(beta_log[c]) + 1e-9);
    }
  }
  const Sig lp = replicate_pad(up, 5, 6);
  Sig y(x.len, x.ch);
  for (std::uint32_t t = 0; t < y.len; ++t) {
    for (std::uint32_t c = 0; c < x.ch; ++c) {
      double acc = 0.0;
      for (std::uint32_t tap = 0; tap < 12; ++tap) acc += down_f[tap] * lp.v[lp.at(2 * t + tap, c)];
      y.v[y.at(t, c)] = acc;
    }
  }
  return y;
}

Sig block_ref(const Sig& x, const SynthSource& s, const std::string& stem, std::uint32_t k, const std::array<std::uint32_t, 3>& dilations) {
  Sig cur = x;
  for (std::size_t p = 0; p < 3; ++p) {
    const std::string pair = std::to_string(p);
    Sig xt = activation_ref(cur, s, stem + ".acts1." + pair);
    xt = conv_ref(xt, W(s, stem + ".convs1." + pair + ".weight"), W(s, stem + ".convs1." + pair + ".bias"), x.ch, k,
                  dilations[p] * (k - 1) / 2, dilations[p] * (k - 1) / 2, dilations[p]);
    xt = activation_ref(xt, s, stem + ".acts2." + pair);
    xt = conv_ref(xt, W(s, stem + ".convs2." + pair + ".weight"), W(s, stem + ".convs2." + pair + ".bias"), x.ch, k, (k - 1) / 2, (k - 1) / 2);
    for (std::size_t i = 0; i < cur.v.size(); ++i) cur.v[i] += xt.v[i];
  }
  return cur;
}

Sig generator_ref(const Sig& input, const SynthSource& s, const std::string& prefix, const BigVganDims& d) {
  Sig x = conv_ref(input, W(s, prefix + ".conv_pre.weight"), W(s, prefix + ".conv_pre.bias"), d.initial_channel, 7, 3, 3);
  for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
    const std::uint32_t cout = d.initial_channel >> (i + 1);
    const Vec up_weight = W(s, prefix + ".ups." + std::to_string(i) + ".weight");
    const Vec up_bias = W(s, prefix + ".ups." + std::to_string(i) + ".bias");
    x = transpose_ref(x, up_weight, &up_bias, cout, d.upsample_kernels[i], d.upsample_rates[i],
                      (d.upsample_kernels[i] - d.upsample_rates[i]) / 2);
    Sig acc;
    for (std::size_t j = 0; j < d.resblock_kernels.size(); ++j) {
      Sig block = block_ref(x, s, prefix + ".resblocks." + std::to_string(i * d.resblock_kernels.size() + j), d.resblock_kernels[j],
                            d.resblock_dilations[j]);
      if (j == 0) {
        acc = block;
      } else {
        for (std::size_t n = 0; n < acc.v.size(); ++n) acc.v[n] += block.v[n];
      }
    }
    const double mean = 1.0 / static_cast<double>(d.resblock_kernels.size());
    for (double& v : acc.v) v *= mean;
    x = acc;
  }
  x = activation_ref(x, s, prefix + ".act_post");
  const Vec post_bias = d.bias_at_final ? W(s, prefix + ".conv_post.bias") : Vec(2, 0.0);
  x = conv_ref(x, W(s, prefix + ".conv_post.weight"), post_bias, 2, 7, 3, 3);
  if (d.apply_final_activation) {
    for (double& v : x.v) v = std::clamp(v, -1.0, 1.0);
  }
  return x;
}

struct RefOut {
  Sig base;
  Sig wave;
};

RefOut vocoder_ref(const std::vector<float>& mel, std::uint32_t frames, const SynthSource& s, const VocoderDims& dims) {
  Sig input(frames, dims.base.in_channels);
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t ch = 0; ch < 2; ++ch) {
      for (std::uint32_t bin = 0; bin < dims.mel_bins; ++bin) {
        input.v[input.at(t, ch * dims.mel_bins + bin)] = mel[(std::size_t{t} * dims.mel_bins + bin) * 2 + ch];
      }
    }
  }
  RefOut out;
  out.base = generator_ref(input, s, "vocoder", dims.base);
  const std::uint32_t hop = dims.stft_hop;
  const std::uint32_t padded_len = (out.base.len + hop - 1) / hop * hop;
  const std::uint32_t mel_frames = padded_len / hop;
  const std::uint32_t freqs = dims.stft_filter / 2 + 1;
  const Vec& basis = W(s, "mel_stft.stft_fn.forward_basis");
  const Vec& mel_basis = W(s, "mel_stft.mel_basis");
  Sig bwe_in(mel_frames, dims.bwe.in_channels);
  for (std::uint32_t ch = 0; ch < 2; ++ch) {
    for (std::uint32_t f = 0; f < mel_frames; ++f) {
      std::vector<double> magnitude(freqs, 0.0);
      for (std::uint32_t k = 0; k < freqs; ++k) {
        double re = 0.0, im = 0.0;
        for (std::uint32_t tap = 0; tap < dims.stft_filter; ++tap) {
          const long src = static_cast<long>(f * hop + tap) - static_cast<long>(dims.stft_filter - hop);
          const double sample = (src >= 0 && src < static_cast<long>(out.base.len)) ? out.base.v[out.base.at(static_cast<std::uint32_t>(src), ch)] : 0.0;
          re += basis[std::size_t{k} * dims.stft_filter + tap] * sample;
          im += basis[std::size_t{freqs + k} * dims.stft_filter + tap] * sample;
        }
        magnitude[k] = std::sqrt(re * re + im * im);
      }
      for (std::uint32_t bin = 0; bin < dims.mel_bins; ++bin) {
        double sum = 0.0;
        for (std::uint32_t k = 0; k < freqs; ++k) sum += mel_basis[std::size_t{bin} * freqs + k] * magnitude[k];
        bwe_in.v[bwe_in.at(f, ch * dims.mel_bins + bin)] = std::log(std::max(sum, 1e-5));
      }
    }
  }
  const Sig residual = generator_ref(bwe_in, s, "bwe_generator", dims.bwe);
  // the hann-windowed sinc resampler of the padded base waveform
  const std::uint32_t ratio = dims.output_sample_rate / dims.input_sample_rate;
  const double rolloff = 0.99;
  const std::uint32_t width = static_cast<std::uint32_t>(std::ceil(6.0 / rolloff));
  const std::uint32_t ksize = 2 * width * ratio + 1;
  std::vector<double> filter(ksize);
  for (std::uint32_t n = 0; n < ksize; ++n) {
    const double t = (static_cast<double>(n) / ratio - width) * rolloff;
    const double clamped = std::clamp(t, -6.0, 6.0);
    const double window = std::pow(std::cos(clamped * 3.141592653589793 / 6.0 / 2.0), 2.0);
    const double sinc = t == 0.0 ? 1.0 : std::sin(3.141592653589793 * t) / (3.141592653589793 * t);
    filter[n] = sinc * window * rolloff / ratio;  // as stored; the forward multiplies by the ratio (below)
  }
  Sig wave(residual.len, 2);
  for (std::uint32_t ch = 0; ch < 2; ++ch) {
    Sig padded(padded_len, 1);
    for (std::uint32_t t = 0; t < out.base.len; ++t) padded.v[t] = out.base.v[out.base.at(t, ch)];
    const Sig rep = replicate_pad(padded, width, width);
    Sig full((rep.len - 1) * ratio + ksize, 1);
    for (std::uint32_t t = 0; t < rep.len; ++t) {
      for (std::uint32_t tap = 0; tap < ksize; ++tap) full.v[t * ratio + tap] += rep.v[t] * filter[tap] * ratio;
    }
    for (std::uint32_t t = 0; t < wave.len; ++t) {
      const double skip = full.v[t + 2 * width * ratio];
      wave.v[wave.at(t, ch)] = std::clamp(residual.v[residual.at(t, ch)] + skip, -1.0, 1.0);
    }
  }
  const std::uint32_t samples = out.base.len * ratio;
  Sig trimmed(samples, 2);
  for (std::uint32_t t = 0; t < samples; ++t) {
    for (std::uint32_t c = 0; c < 2; ++c) trimmed.v[trimmed.at(t, c)] = wave.v[wave.at(t, c)];
  }
  out.wave = trimmed;
  return out;
}

// The same source with every resblock tensor zeroed: each block returns its input, each stage returns its
// upsampled input, and the generator is conv_pre -> ups -> act_post -> conv_post. Isolates the skeleton.
SynthSource make_skeleton_source(const VocoderDims& dims) {
  SynthSource s = make_source(dims);
  for (auto& [name, values] : s.store) {
    if (name.find("resblocks") != std::string::npos) std::fill(values.begin(), values.end(), 0.0F);
  }
  return s;
}

// The same source with the whole bandwidth-extension generator zeroed: its output is then the constant the
// zero graph produces, and the final wave tests the skip resampler, the add and the clamp alone.
SynthSource make_no_bwe_source(const VocoderDims& dims) {
  SynthSource s = make_source(dims);
  for (auto& [name, values] : s.store) {
    if (name.starts_with("bwe_generator.")) std::fill(values.begin(), values.end(), 0.0F);
  }
  return s;
}

std::vector<float> make_mel(std::uint32_t frames, std::uint32_t bins, std::uint64_t seed) {
  Lcg rng(seed);
  return random_floats(rng, std::size_t{frames} * bins * 2, 0.6);
}

void check_against_ref(host::Context& ctx, const VocoderDims& dims, DType activation, double bound, const char* label) {
  SynthSource source = make_source(dims);
  Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(ctx, dims, activation, source);
  ZT_REQUIRE_OK(vocoder);
  const std::uint32_t frames = 5;
  const std::vector<float> mel = make_mel(frames, dims.mel_bins, 777);
  Result<VocoderResult> run = vocoder.value().run(mel, frames, true);
  ZT_REQUIRE_OK(run);
  const RefOut ref = vocoder_ref(mel, frames, source, dims);
  ZT_REQUIRE(!run.value().base_waveform.empty());
  const double base_err = rel_l2(run.value().base_waveform, ref.base.v);
  const double wave_err = rel_l2(run.value().waveform, ref.wave.v);
  std::printf("%s: base rel_l2 %.3e, wave rel_l2 %.3e (bound %.1e)\n", label, base_err, wave_err, bound);
  ZT_CHECK(base_err <= bound);
  ZT_CHECK(wave_err <= bound);
  ZT_CHECK_EQ(run.value().sample_rate, dims.output_sample_rate);
  ZT_CHECK_EQ(run.value().samples, ref.wave.len);
}

}  // namespace

ZT_TEST(ltx25_vocoder, the_family_dimensions_are_the_engines) {
  const VocoderDims d = ltx25_vocoder_dims();
  ZT_CHECK_EQ(d.base.in_channels, 128U);
  ZT_CHECK_EQ(d.base.initial_channel, 1536U);
  ZT_CHECK(d.base.upsample_rates == (std::vector<std::uint32_t>{5, 2, 2, 2, 2, 2}));
  ZT_CHECK(d.base.upsample_kernels == (std::vector<std::uint32_t>{11, 4, 4, 4, 4, 4}));
  ZT_CHECK_EQ(d.base.final_channel(), 24U);
  ZT_CHECK_EQ(d.base.upsample_factor(), 160U);
  ZT_CHECK_EQ(d.bwe.initial_channel, 512U);
  ZT_CHECK(d.bwe.upsample_rates == (std::vector<std::uint32_t>{6, 5, 2, 2, 2}));
  ZT_CHECK(d.bwe.upsample_kernels == (std::vector<std::uint32_t>{12, 11, 4, 4, 4}));
  ZT_CHECK_EQ(d.bwe.final_channel(), 16U);
  ZT_CHECK_EQ(d.bwe.upsample_factor(), 240U);
  ZT_CHECK(!d.bwe.apply_final_activation);
  ZT_CHECK(!d.base.tanh_at_final && !d.base.bias_at_final);
  ZT_CHECK_EQ(d.stft_filter, 512U);
  ZT_CHECK_EQ(d.stft_hop, 80U);
  ZT_CHECK_EQ(d.mel_bins, 64U);
  ZT_CHECK_EQ(d.input_sample_rate, 16000U);
  ZT_CHECK_EQ(d.output_sample_rate, 48000U);
}

ZT_TEST(ltx25_vocoder, the_skeleton_with_zero_blocks_matches_the_reference) {
  host::Context ctx = mock_context();
  const VocoderDims dims = tiny_dims();
  SynthSource source = make_skeleton_source(dims);
  Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(vocoder);
  const std::vector<float> mel = make_mel(5, dims.mel_bins, 777);
  Result<VocoderResult> run = vocoder.value().run(mel, 5, true);
  ZT_REQUIRE_OK(run);
  const RefOut ref = vocoder_ref(mel, 5, source, dims);
  std::printf("skeleton: base rel_l2 %.3e\n", rel_l2(run.value().base_waveform, ref.base.v));
  ZT_CHECK(rel_l2(run.value().base_waveform, ref.base.v) <= 1e-4);
}

ZT_TEST(ltx25_vocoder, with_no_bwe_generator_the_wave_is_the_resampled_base) {
  host::Context ctx = mock_context();
  const VocoderDims dims = tiny_dims();
  SynthSource source = make_no_bwe_source(dims);
  Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(vocoder);
  const std::vector<float> mel = make_mel(5, dims.mel_bins, 777);
  Result<VocoderResult> run = vocoder.value().run(mel, 5);
  ZT_REQUIRE_OK(run);
  const RefOut ref = vocoder_ref(mel, 5, source, dims);
  std::printf("no-bwe: wave rel_l2 %.3e\n", rel_l2(run.value().waveform, ref.wave.v));
  ZT_CHECK(rel_l2(run.value().waveform, ref.wave.v) <= 1e-4);
}

ZT_TEST(ltx25_vocoder, the_vocoder_matches_a_float64_reference_in_float32) {
  host::Context ctx = mock_context();
  check_against_ref(ctx, tiny_dims(), DType::F32, 1e-4, "f32");
}

ZT_TEST(ltx25_vocoder, the_vocoder_in_bfloat16_stays_close_to_the_reference) {
  host::Context ctx = mock_context();
  check_against_ref(ctx, tiny_dims(), DType::BF16, 3e-2, "bf16");
}

ZT_TEST(ltx25_vocoder, clips_of_other_lengths_run_against_the_reference_too) {
  host::Context ctx = mock_context();
  const VocoderDims dims = tiny_dims();
  SynthSource source = make_source(dims);
  Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(vocoder);
  for (const std::uint32_t frames : {3U, 5U, 2U}) {  // growth, then reuse of the larger slots
    const std::vector<float> mel = make_mel(frames, dims.mel_bins, 100 + frames);
    Result<VocoderResult> run = vocoder.value().run(mel, frames);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(run.value().base_waveform.empty());
    const RefOut ref = vocoder_ref(mel, frames, source, dims);
    ZT_CHECK(rel_l2(run.value().waveform, ref.wave.v) <= 1e-4);
  }
}

ZT_TEST(ltx25_vocoder, the_checkpoint_reader_strips_the_prefix_and_reads_every_float_type) {
  const VocoderDims dims = tiny_dims();
  SynthSource source = make_source(dims);
  std::vector<TensorSpec> tensors;
  const auto add = [&](const std::string& name, std::vector<std::uint64_t> shape) {
    const std::vector<float>& values = source.store.at(name);
    TensorSpec t;
    t.name = "vocoder." + name;
    t.shape = std::move(shape);
    if (name.ends_with("conv_pre.weight")) {
      t.dtype = "BF16";
      t.bytes = bf16_bytes(values);
    } else if (name.ends_with("mel_basis")) {
      t.dtype = "F16";
      t.bytes = f16_bytes(values);
    } else {
      t.dtype = "F32";
      t.bytes = f32_bytes(values);
    }
    tensors.push_back(std::move(t));
  };
  const auto gen_shapes = [&](const std::string& prefix, const BigVganDims& d) {
    add(prefix + ".conv_pre.weight", {d.initial_channel, d.in_channels, 7});
    add(prefix + ".conv_pre.bias", {d.initial_channel});
    for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
      const std::uint32_t cin = d.initial_channel >> i;
      const std::uint32_t cout = d.initial_channel >> (i + 1);
      add(prefix + ".ups." + std::to_string(i) + ".weight", {cin, cout, d.upsample_kernels[i]});
      add(prefix + ".ups." + std::to_string(i) + ".bias", {cout});
      for (std::size_t j = 0; j < d.resblock_kernels.size(); ++j) {
        const std::string stem = prefix + ".resblocks." + std::to_string(i * d.resblock_kernels.size() + j);
        for (int p = 0; p < 3; ++p) {
          const std::string pair = std::to_string(p);
          add(stem + ".convs1." + pair + ".weight", {cout, cout, d.resblock_kernels[j]});
          add(stem + ".convs1." + pair + ".bias", {cout});
          add(stem + ".convs2." + pair + ".weight", {cout, cout, d.resblock_kernels[j]});
          add(stem + ".convs2." + pair + ".bias", {cout});
          for (const char* side : {"acts1", "acts2"}) {
            add(stem + "." + side + "." + pair + ".upsample.filter", {1, 1, 12});
            add(stem + "." + side + "." + pair + ".downsample.lowpass.filter", {1, 1, 12});
            add(stem + "." + side + "." + pair + ".act.alpha", {cout});
            add(stem + "." + side + "." + pair + ".act.beta", {cout});
          }
        }
      }
    }
    add(prefix + ".act_post.upsample.filter", {1, 1, 12});
    add(prefix + ".act_post.downsample.lowpass.filter", {1, 1, 12});
    add(prefix + ".act_post.act.alpha", {d.final_channel()});
    add(prefix + ".act_post.act.beta", {d.final_channel()});
    add(prefix + ".conv_post.weight", {2, d.final_channel(), 7});
    if (d.bias_at_final) add(prefix + ".conv_post.bias", {2});
  };
  gen_shapes("vocoder", dims.base);
  gen_shapes("bwe_generator", dims.bwe);
  add("mel_stft.stft_fn.forward_basis", {2ull * (dims.stft_filter / 2 + 1), 1, dims.stft_filter});
  add("mel_stft.mel_basis", {dims.mel_bins, dims.stft_filter / 2 + 1});

  const std::filesystem::path path = write_safetensors("ltx25_vocoder_synth.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointVocoderSource from_file(file.value());
  host::Context ctx = mock_context();
  Result<Ltx25Vocoder> vocoder = Ltx25Vocoder::create(ctx, dims, DType::F32, from_file);
  ZT_REQUIRE_OK(vocoder);
  const std::vector<float> mel = make_mel(4, dims.mel_bins, 31);
  Result<VocoderResult> run = vocoder.value().run(mel, 4);
  ZT_REQUIRE_OK(run);
  // the same weights through the in-memory source agree closely (two of them detoured through half precision)
  SynthSource again = make_source(dims);
  Result<Ltx25Vocoder> vocoder2 = Ltx25Vocoder::create(ctx, dims, DType::F32, again);
  ZT_REQUIRE_OK(vocoder2);
  Result<VocoderResult> run2 = vocoder2.value().run(mel, 4);
  ZT_REQUIRE_OK(run2);
  ZT_CHECK(rel_l2(run.value().waveform, widen(run2.value().waveform)) <= 2e-3);
}

ZT_TEST(ltx25_vocoder, refusals) {
  host::Context ctx = mock_context();
  const VocoderDims dims = tiny_dims();
  SynthSource source = make_source(dims);
  {
    VocoderDims bad = dims;
    bad.base.initial_channel = 7;  // does not halve exactly
    Result<Ltx25Vocoder> v = Ltx25Vocoder::create(ctx, bad, DType::F32, source);
    ZT_CHECK(!v.ok());
  }
  {
    VocoderDims bad = dims;
    bad.base.upsample_rates = {2, 0};
    Result<Ltx25Vocoder> v = Ltx25Vocoder::create(ctx, bad, DType::F32, source);
    ZT_CHECK(!v.ok());
  }
  {
    Result<Ltx25Vocoder> v = Ltx25Vocoder::create(ctx, dims, DType::F16, source);
    ZT_CHECK(!v.ok());
  }
  {
    SynthSource empty;
    Result<Ltx25Vocoder> v = Ltx25Vocoder::create(ctx, dims, DType::F32, empty);
    ZT_CHECK(!v.ok());
    if (!v.ok()) ZT_CHECK(v.error().message.find("conv_pre") != std::string::npos);
  }
  {
    Result<Ltx25Vocoder> v = Ltx25Vocoder::create(ctx, dims, DType::F32, source);
    ZT_REQUIRE_OK(v);
    const std::vector<float> mel = make_mel(4, dims.mel_bins, 5);
    Result<VocoderResult> zero = v.value().run(mel, 0);
    ZT_CHECK(!zero.ok());
    Result<VocoderResult> short_mel = v.value().run(std::span<const float>(mel.data(), mel.size() - 1), 4);
    ZT_CHECK(!short_mel.ok());
    VocoderDims tanh = dims;
    tanh.base.tanh_at_final = true;
    SynthSource source2 = make_source(tanh);
    Result<Ltx25Vocoder> vt = Ltx25Vocoder::create(ctx, tanh, DType::F32, source2);
    ZT_REQUIRE_OK(vt);
    Result<VocoderResult> run = vt.value().run(mel, 4);
    ZT_CHECK(!run.ok());
  }
}

// ================================================================================================= the op gate (Z-267, B3)
// The vocoder is two generators of hundreds of operations each. Given a cancel it asks before every one of them (host::PacedOps), a yes ends the run with
// Errc::Cancelled with nothing queued after it, and the vocoder runs as before afterwards; with no cancel it is not paced and leaves alone any gate the
// context already holds. The video decoder's tests hold the same of its decode (ltx25_video_vae_test), with the cutting of its convolutions on top.

namespace {

struct GateRig {
  VocoderDims dims = tiny_dims();
  SynthSource source;
  host::Context ctx = mock_context();
  std::optional<Ltx25Vocoder> vocoder;

  explicit GateRig(DType act) : source(make_source(dims)) {
    Result<Ltx25Vocoder> created = Ltx25Vocoder::create(ctx, dims, act, source);
    ZT_REQUIRE_OK(created);
    vocoder.emplace(std::move(created).value());
  }
};

constexpr std::uint32_t kGateFrames = 5;

}  // namespace

ZT_TEST(ltx25_vocoder, a_cancel_asked_before_every_operation_ends_the_run_and_the_vocoder_goes_on_working) {
  GateRig rig(DType::F32);
  const std::vector<float> mel = make_mel(kGateFrames, rig.dims.mel_bins, 300);

  // how many operations a run makes
  SliceGate census(1);
  rig.ctx.set_op_gate(&census);
  Result<VocoderResult> clean = rig.vocoder->run(mel, kGateFrames);
  rig.ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(clean);
  const std::uint32_t total = census.told;
  ZT_REQUIRE(total > 100U);  // two generators of blocks of convolutions and activations

  // never cancelled: one ask per operation from the place the run names, the waveform what it was, and the gate that was on the context put back
  SliceGate outer(1);
  rig.ctx.set_op_gate(&outer);
  std::uint32_t asks = 0;
  std::string site;
  const std::function<bool()> never = [&] {
    ++asks;
    site = host::current_poll_site;
    return false;
  };
  Result<VocoderResult> run = rig.vocoder->run(mel, kGateFrames, false, &never, 0.0);
  ZT_REQUIRE_OK(run);
  ZT_CHECK_EQ(asks, total);
  ZT_CHECK_EQ(site, "inside the vocoder");
  ZT_CHECK(identical(run.value().waveform, clean.value().waveform));
  ZT_CHECK(rig.ctx.op_gate() == &outer);
  ZT_CHECK_EQ(outer.told, 0U);
  ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);

  // a yes at the k-th ask, in the first generator, at the join of the two, in the second and at the last operation of all
  for (const std::uint32_t k : {1U, 2U, total / 4, total / 2, 3 * total / 4, total - 1, total}) {
    std::uint32_t asked = 0;
    const std::function<bool()> yes_at_k = [&asked, k] { return ++asked == k; };
    Result<VocoderResult> cancelled = rig.vocoder->run(mel, kGateFrames, false, &yes_at_k, 0.0);
    ZT_CHECK_ERR_MSG(cancelled, Errc::Cancelled, "the job was cancelled inside the vocoder");
    ZT_CHECK_EQ(asked, k);  // nothing was asked after the yes, so nothing was queued after it
    ZT_CHECK(rig.ctx.op_gate() == &outer);
    ZT_CHECK_EQ(std::string(host::current_poll_site), "inside the vocoder");
    rig.ctx.set_op_gate(nullptr);
    Result<VocoderResult> after = rig.vocoder->run(mel, kGateFrames);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(identical(after.value().waveform, clean.value().waveform));
    rig.ctx.set_op_gate(&outer);
  }
  rig.ctx.set_op_gate(nullptr);
}

ZT_TEST(ltx25_vocoder, a_run_ahead_bound_of_next_to_nothing_drains_the_device_through_the_run_and_changes_no_sample) {
  GateRig rig(DType::F32);
  const std::vector<float> mel = make_mel(kGateFrames, rig.dims.mel_bins, 310);
  Result<VocoderResult> clean = rig.vocoder->run(mel, kGateFrames);
  ZT_REQUIRE_OK(clean);
  std::uint32_t asks = 0;
  const std::function<bool()> never = [&asks] {
    ++asks;
    return false;
  };
  Result<VocoderResult> run = rig.vocoder->run(mel, kGateFrames, false, &never, 1e-6);
  ZT_REQUIRE_OK(run);
  ZT_CHECK(identical(run.value().waveform, clean.value().waveform));
  ZT_CHECK(run.value().run_ahead_drains >= 1U);
  ZT_CHECK(run.value().run_ahead_drains <= asks);
  ZT_CHECK(run.value().run_ahead_wait_seconds > 0.0);  // hundreds of drains, each a few clock ticks at least: a run that reports none is not reporting
  ZT_CHECK(run.value().run_ahead_longest_window_ms > 0.0);
  ZT_CHECK(rig.ctx.op_gate() == nullptr);
}

ZT_TEST(ltx25_vocoder, a_run_with_no_cancel_is_not_paced_and_leaves_the_gate_on_the_context_alone) {
  GateRig rig(DType::F32);
  const std::vector<float> mel = make_mel(kGateFrames, rig.dims.mel_bins, 320);
  const std::function<bool()> empty;  // a predicate with nothing in it is no cancel either
  for (const std::function<bool()>* cancel : {static_cast<const std::function<bool()>*>(nullptr), &empty}) {
    SliceGate mine(1);
    rig.ctx.set_op_gate(&mine);
    Result<VocoderResult> run = rig.vocoder->run(mel, kGateFrames, false, cancel, 5.0);  // with nothing to ask there is no bound, whatever this says
    rig.ctx.set_op_gate(nullptr);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(mine.told > 100U);  // the gate that was there saw every operation, so the run installed none of its own
    ZT_CHECK_EQ(mine.asked, mine.told);
    ZT_CHECK_EQ(run.value().run_ahead_drains, 0U);
    ZT_CHECK_EQ(run.value().run_ahead_wait_seconds, 0.0);
    ZT_CHECK_EQ(run.value().run_ahead_longest_window_ms, 0.0);
  }
}

// ================================================================================================= the create path (Z-267, B3)
// The vocoder's create reads, permutes and copies a few hundred tensors (0.7 s on the real checkpoint, 2 s when the file is cold), asking its cancel
// before each convolution, transposed convolution and activation, before the mel basis, and between the blocks of rows inside a tensor
// (ltx25_weight_load.hpp), from "while the vocoder's weights load". What every create owes its cancel is checked in check_create_cancel
// (ltx25_vae_test_util.hpp).

ZT_TEST(ltx25_vocoder, a_create_given_a_cancel_asks_before_what_it_loads_and_a_yes_ends_it_with_nothing_kept) {
  for (const DType act : {DType::F32, DType::BF16}) {
    const VocoderDims dims = tiny_dims();
    SynthSource source = make_source(dims);
    host::Context ctx = mock_context();
    const std::vector<float> mel = make_mel(5, dims.mel_bins, 310);
    // What the tiny vocoder's create asks at each block, counted once from what it loads and kept as the numbers they are (the loads are a few hundred
    // convolutions, transposed convolutions and activations whose sizes the tiny dims fix; the video decoder's and the upscaler's tests count theirs from
    // the definition, and this is the same arithmetic over a longer list). At a block that holds every tensor an ask is one before each convolution,
    // transposed convolution and activation and one before the STFT basis, which is counted below from what the vocoder was asked for; the others add the asks
    // between the blocks of what was cut.
    const std::function<std::uint32_t(std::uint64_t)> expected = [](std::uint64_t block) -> std::uint32_t {
      switch (block) {
        case 4194304: return 107;
        case 4099: return 107;
        case 97: return 119;
        case 7: return 620;
        case 2: return 1686;
        default: return 0;  // a block the test does not make: nothing is expected, and the check says so
      }
    };
    {
      RecordingSource recorder(source);
      Result<Ltx25Vocoder> once = Ltx25Vocoder::create(ctx, dims, act, recorder);
      ZT_REQUIRE_OK(once);
      std::uint32_t asking = 1;  // the STFT basis
      for (const RecordingSource::Request& r : recorder.requests) {
        const bool conv_like = r.name.ends_with(".weight") && r.shape.size() == 3;
        const bool activation = r.name.ends_with(".upsample.filter");
        if (conv_like || activation) ++asking;
      }
      ZT_CHECK_EQ(expected(4194304), asking);
    }
    check_create_cancel(
        ctx, "while the vocoder's weights load", expected,
        [&](const std::function<bool()>* cancel) { return Ltx25Vocoder::create(ctx, dims, act, source, cancel); },
        [&](Ltx25Vocoder& vocoder) {
          Result<VocoderResult> run = vocoder.run(mel, 5);
          ZT_CHECK_OK(run);
          return run.ok() ? run.value().waveform : std::vector<float>{};
        },
        {"", "4099", "97", "7", "2"});  // the biases of the transposed convolutions and the computed weights are a few elements: only a block of two cuts them
  }
}

#if defined(_WIN32)
// Z-803. The place an audio decode's last ask names stays in host::current_poll_site after the decode's objects are gone, and the next ask that names no place
// hands it to the predicate: so it must be a string literal (poll_site.hpp), never memory a decoder owned on the heap.
ZT_TEST(ltx25_vocoder, z803_the_place_the_audio_decode_leaves_for_the_next_ask_is_a_literal) {
  GateRig rig(DType::F32);
  const std::vector<float> mel = make_mel(kGateFrames, rig.dims.mel_bins, 300);
  const std::function<bool()> never = [] { return false; };
  const char* const before = "";
  host::current_poll_site = before;
  Result<VocoderResult> run = rig.vocoder->run(mel, kGateFrames, false, &never, 0.0);
  ZT_REQUIRE_OK(run);
  const char* left = host::current_poll_site;
  ZT_REQUIRE(left != nullptr && left != before);
  ZT_CHECK_EQ(std::string(left), "inside the vocoder");
  HMODULE image = nullptr;
  const BOOL in_an_image = GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                              reinterpret_cast<LPCWSTR>(left), &image);
  ZT_CHECK(in_an_image != FALSE);
}
#endif
