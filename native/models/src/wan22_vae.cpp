#include "zethus/models/wan22_vae.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace zethus::models::wan22 {
namespace {

// Private unwinding only; every public boundary translates to Result/Status.
[[noreturn]] void fail(Errc code, const char* message) { throw make_error(code, message); }
void require(bool condition, const char* message) {
  if (!condition) fail(Errc::InvalidArgument, message);
}
void poll(const VaeOptions& o) {
  if (o.cancel && o.cancel()) fail(Errc::Cancelled, "Wan VAE cancelled");
}
void options(const VaeOptions& o) {
  require(o.max_tensor_elements > 0, "VAE allocation bound must be positive");
  require(o.attention_query_chunk > 0, "VAE query chunk must be positive");
  poll(o);
}
std::size_t add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    fail(Errc::LimitExceeded, "VAE dimension addition overflow");
  return a + b;
}
std::size_t mul(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    fail(Errc::LimitExceeded, "VAE dimension product overflow");
  return a * b;
}
std::size_t count(VaeShape s, const VaeOptions& o) {
  require(s.c && s.t && s.h && s.w, "VAE tensor dimensions must be positive");
  const auto n = mul(mul(mul(s.c, s.t), s.h), s.w);
  if (n > o.max_tensor_elements || n > std::vector<float>().max_size() ||
      n > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
    fail(Errc::LimitExceeded, "VAE tensor exceeds allocation/index bound");
  return n;
}
void finite(const std::vector<float>& v, const VaeOptions& o) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i % 4096 == 0) poll(o);
    if (!std::isfinite(v[i])) fail(Errc::Corrupt, "VAE nonfinite input, weight or intermediate");
  }
}
void tensor(const VaeTensor& x, const VaeOptions& o) {
  require(x.values.size() == count(x.shape, o), "VAE tensor storage/shape mismatch");
  finite(x.values, o);
}
VaeTensor allocate(VaeShape s, const VaeOptions& o) { return {s, std::vector<float>(count(s, o))}; }
std::size_t ix(VaeShape s, std::size_t c, std::size_t t, std::size_t y, std::size_t x) {
  return ((c * s.t + t) * s.h + y) * s.w + x;
}
void empty(const VaeConvWeights& w) {
  require(w.in_channels == 0 && w.out_channels == 0 &&
          w.kernel == std::array<std::size_t, 3>{0, 0, 0} &&
          w.weight.empty() && w.bias.empty(), "VAE unexpected convolution weights");
}
void conv_weights(const VaeConvWeights& w, std::size_t in, std::size_t out,
                  std::array<std::size_t, 3> kernel, const VaeOptions& o) {
  require(w.in_channels == in && w.out_channels == out && w.kernel == kernel,
          "VAE convolution geometry mismatch");
  require(in && out && kernel[0] && kernel[1] && kernel[2], "VAE empty convolution");
  auto n = mul(mul(mul(mul(in, out), kernel[0]), kernel[1]), kernel[2]);
  if (n > o.max_tensor_elements || n > std::vector<float>().max_size())
    fail(Errc::LimitExceeded, "VAE convolution weight allocation bound");
  require(w.weight.size() == n && w.bias.size() == out, "VAE convolution weight/bias size mismatch");
  finite(w.weight, o);
  finite(w.bias, o);
}
void norm_weights(const VaeNormWeights& w, std::size_t c, const VaeOptions& o) {
  require(w.gamma.size() == c && c, "VAE normalization gamma size mismatch");
  finite(w.gamma, o);
}
void residual_weights(const VaeResidualWeights& w, std::size_t in, std::size_t out,
                      const VaeOptions& o) {
  norm_weights(w.norm1, in, o);
  norm_weights(w.norm2, out, o);
  conv_weights(w.conv1, in, out, {3, 3, 3}, o);
  conv_weights(w.conv2, out, out, {3, 3, 3}, o);
  if (in == out) empty(w.shortcut);
  else conv_weights(w.shortcut, in, out, {1, 1, 1}, o);
}
void attention_weights(const VaeAttentionWeights& w, std::size_t c, const VaeOptions& o) {
  norm_weights(w.norm, c, o);
  conv_weights(w.qkv, c, mul(c, 3), {1, 1, 1}, o);
  conv_weights(w.projection, c, c, {1, 1, 1}, o);
}
bool up(VaeResampleMode m) { return m == VaeResampleMode::Up2d || m == VaeResampleMode::Up3d; }
void resample_weights(const VaeResampleWeights& w, std::size_t c, VaeResampleMode mode,
                      const VaeOptions& o) {
  require(w.mode == mode, "VAE resample mode mismatch");
  require(mode == VaeResampleMode::Down2d || mode == VaeResampleMode::Down3d ||
          mode == VaeResampleMode::Up2d || mode == VaeResampleMode::Up3d, "VAE invalid resample mode");
  require(!up(mode) || (c >= 2 && c % 2 == 0), "VAE upsample channels must be even");
  conv_weights(w.spatial, c, up(mode) ? c / 2 : c, {1, 3, 3}, o);
  if (mode == VaeResampleMode::Up3d) conv_weights(w.temporal, c, mul(c, 2), {3, 1, 1}, o);
  else if (mode == VaeResampleMode::Down3d) conv_weights(w.temporal, c, c, {3, 1, 1}, o);
  else empty(w.temporal);
}
void middle_weights(const VaeMiddleWeights& w, std::size_t c, const VaeOptions& o) {
  residual_weights(w.first, c, c, o);
  attention_weights(w.attention, c, o);
  residual_weights(w.second, c, c, o);
}
void config(const VaeConfig& c) {
  require(c.dim >= 2 && c.dim % 2 == 0 && c.z_dim && c.num_res_blocks,
          "VAE config requires positive latent/residual counts and even dim >= 2");
  if (c.num_res_blocks > 1024) fail(Errc::LimitExceeded, "VAE residual count bound");
  (void)mul(c.dim, 4);
  (void)mul(c.z_dim, 2);
}
void encoder_weights(const VaeEncoderWeights& w, const VaeConfig& c, const VaeOptions& o) {
  config(c);
  conv_weights(w.input, 3, c.dim, {3, 3, 3}, o);
  const std::array<std::size_t, 4> dims{c.dim, mul(c.dim, 2), mul(c.dim, 4), mul(c.dim, 4)};
  auto in = c.dim;
  for (std::size_t i = 0; i < 4; ++i) {
    poll(o);
    require(w.stages[i].residuals.size() == c.num_res_blocks, "VAE encoder residual count mismatch");
    for (const auto& r : w.stages[i].residuals) {
      residual_weights(r, in, dims[i], o);
      in = dims[i];
    }
    if (i < 3) resample_weights(w.stages[i].resample, in,
                               i == 0 ? VaeResampleMode::Down2d : VaeResampleMode::Down3d, o);
    else { empty(w.stages[i].resample.spatial); empty(w.stages[i].resample.temporal); }
  }
  middle_weights(w.middle, in, o);
  norm_weights(w.head_norm, in, o);
  conv_weights(w.head, in, mul(c.z_dim, 2), {3, 3, 3}, o);
  conv_weights(w.posterior, mul(c.z_dim, 2), mul(c.z_dim, 2), {1, 1, 1}, o);
}
void decoder_weights(const VaeDecoderWeights& w, const VaeConfig& c, const VaeOptions& o) {
  config(c);
  conv_weights(w.latent, c.z_dim, c.z_dim, {1, 1, 1}, o);
  conv_weights(w.input, c.z_dim, mul(c.dim, 4), {3, 3, 3}, o);
  middle_weights(w.middle, mul(c.dim, 4), o);
  const std::array<std::size_t, 4> dims{mul(c.dim, 4), mul(c.dim, 4), mul(c.dim, 2), c.dim};
  auto in = dims[0];
  for (std::size_t i = 0; i < 4; ++i) {
    poll(o);
    require(w.stages[i].residuals.size() == add(c.num_res_blocks, 1), "VAE decoder residual count mismatch");
    for (const auto& r : w.stages[i].residuals) {
      residual_weights(r, in, dims[i], o);
      in = dims[i];
    }
    if (i < 3) {
      resample_weights(w.stages[i].resample, in,
                       i == 2 ? VaeResampleMode::Up2d : VaeResampleMode::Up3d, o);
      in /= 2;
    } else { empty(w.stages[i].resample.spatial); empty(w.stages[i].resample.temporal); }
  }
  norm_weights(w.head_norm, in, o);
  conv_weights(w.head, in, 3, {3, 3, 3}, o);
}
void scale_weights(const VaeScale& s, std::size_t z, const VaeOptions& o) {
  require(s.mean.size() == z && s.inverse_std.size() == z, "VAE scale channel count mismatch");
  finite(s.mean, o);
  finite(s.inverse_std, o);
  for (float v : s.inverse_std) require(v > 0, "VAE inverse standard deviations must be positive");
}

VaeTensor slice(const VaeTensor& x, std::size_t first, std::size_t length, const VaeOptions& o) {
  require(length && first <= x.shape.t && length <= x.shape.t - first, "VAE temporal slice out of range");
  auto s = x.shape;
  s.t = length;
  auto y = allocate(s, o);
  const auto area = mul(s.h, s.w);
  for (std::size_t c = 0; c < s.c; ++c) {
    poll(o);
    std::copy_n(x.values.data() + ix(x.shape, c, first, 0, 0), mul(length, area),
                y.values.data() + ix(s, c, 0, 0, 0));
  }
  return y;
}
VaeTensor concatenate(const VaeTensor& a, const VaeTensor& b, const VaeOptions& o) {
  require(a.shape.c == b.shape.c && a.shape.h == b.shape.h && a.shape.w == b.shape.w,
          "VAE history/activation geometry mismatch");
  auto s = b.shape;
  s.t = add(a.shape.t, b.shape.t);
  auto y = allocate(s, o);
  const auto area = mul(s.h, s.w);
  for (std::size_t c = 0; c < s.c; ++c) {
    poll(o);
    std::copy_n(a.values.data() + ix(a.shape, c, 0, 0, 0), mul(a.shape.t, area),
                y.values.data() + ix(s, c, 0, 0, 0));
    std::copy_n(b.values.data() + ix(b.shape, c, 0, 0, 0), mul(b.shape.t, area),
                y.values.data() + ix(s, c, a.shape.t, 0, 0));
  }
  return y;
}
void history(const VaeTensor& h, VaeShape s, std::size_t max_t, const VaeOptions& o) {
  if (h.values.empty()) {
    require(h.shape == VaeShape{}, "VAE malformed empty cache");
    return;
  }
  tensor(h, o);
  require(h.shape.c == s.c && h.shape.h == s.h && h.shape.w == s.w && h.shape.t <= max_t,
          "VAE cache geometry mismatch");
}

// General internal convolution. Padding is explicit (before/after), so the
// causal temporal left pad and right/bottom-only downsample cannot be confused.
VaeTensor convolution(const VaeTensor& x, const VaeConvWeights& w,
                      std::array<std::size_t, 3> before, std::array<std::size_t, 3> after,
                      std::array<std::size_t, 3> stride, const VaeOptions& o) {
  poll(o);
  const std::array<std::size_t, 3> input{x.shape.t, x.shape.h, x.shape.w};
  std::array<std::size_t, 3> output{};
  for (std::size_t i = 0; i < 3; ++i) {
    const auto padded = add(add(input[i], before[i]), after[i]);
    require(padded >= w.kernel[i] && stride[i], "VAE convolution input smaller than kernel");
    output[i] = add((padded - w.kernel[i]) / stride[i], 1);
  }
  auto y = allocate({w.out_channels, output[0], output[1], output[2]}, o);
  std::size_t positions = 0;
  for (std::size_t oc = 0; oc < y.shape.c; ++oc)
    for (std::size_t t = 0; t < y.shape.t; ++t)
      for (std::size_t h = 0; h < y.shape.h; ++h)
        for (std::size_t v = 0; v < y.shape.w; ++v) {
          if (positions++ % 64 == 0) poll(o);
          double sum = w.bias[oc];
          for (std::size_t ic = 0; ic < x.shape.c; ++ic) {
            if (ic % 32 == 0) poll(o);
            for (std::size_t kt = 0; kt < w.kernel[0]; ++kt) {
              const auto pt = t * stride[0] + kt;
              if (pt < before[0] || pt - before[0] >= x.shape.t) continue;
              for (std::size_t kh = 0; kh < w.kernel[1]; ++kh) {
                const auto ph = h * stride[1] + kh;
                if (ph < before[1] || ph - before[1] >= x.shape.h) continue;
                for (std::size_t kw = 0; kw < w.kernel[2]; ++kw) {
                  const auto pw = v * stride[2] + kw;
                  if (pw < before[2] || pw - before[2] >= x.shape.w) continue;
                  const auto wi = ((((oc * x.shape.c + ic) * w.kernel[0] + kt) *
                                    w.kernel[1] + kh) * w.kernel[2] + kw);
                  sum += static_cast<double>(x.values[ix(x.shape, ic, pt - before[0],
                                                        ph - before[1], pw - before[2])]) * w.weight[wi];
                }
              }
            }
          }
          const float value = static_cast<float>(sum);
          if (!std::isfinite(value)) fail(Errc::Corrupt, "VAE nonfinite convolution output");
          y.values[ix(y.shape, oc, t, h, v)] = value;
        }
  return y;
}
VaeTensor causal(const VaeTensor& x, const VaeConvWeights& w, VaeCausalCache* cache,
                 const VaeOptions& o) {
  const auto pad_t = w.kernel[0] - 1;
  VaeTensor input;
  const VaeTensor* source = &x;
  std::size_t cached = 0;
  if (cache && !cache->history.values.empty()) {
    cached = cache->history.shape.t;
    require(cached <= pad_t, "VAE cache longer than causal padding");
    input = concatenate(cache->history, x, o);
    source = &input;
  }
  auto y = convolution(*source, w, {pad_t - cached, w.kernel[1] / 2, w.kernel[2] / 2},
                        {0, w.kernel[1] / 2, w.kernel[2] / 2}, {1, 1, 1}, o);
  if (cache && pad_t) {
    // Retain current INPUT last two, with previous last when current has one.
    const auto keep = std::min(pad_t, source->shape.t);
    cache->history = slice(*source, source->shape.t - keep, keep, o);
  }
  return y;
}
VaeTensor normalize(const VaeTensor& x, const VaeNormWeights& w, const VaeOptions& o) {
  auto y = allocate(x.shape, o);
  const auto rows = mul(mul(x.shape.t, x.shape.h), x.shape.w);
  const float scale = std::sqrt(static_cast<float>(x.shape.c));
  for (std::size_t r = 0; r < rows; ++r) {
    if (r % 64 == 0) poll(o);
    double sum = 0;
    for (std::size_t c = 0; c < x.shape.c; ++c) {
      const double v = x.values[c * rows + r];
      sum += v * v;
    }
    // F.normalize's eps clamps the L2 LENGTH, not mean-square + eps.
    const double length = std::max(std::sqrt(sum), 1e-12);
    const float denom = static_cast<float>(length);
    for (std::size_t c = 0; c < x.shape.c; ++c) {
      const float unit = std::isfinite(denom) ? x.values[c * rows + r] / denom
          : static_cast<float>(static_cast<double>(x.values[c * rows + r]) / length);
      y.values[c * rows + r] = unit * scale * w.gamma[c];
    }
  }
  finite(y.values, o);
  return y;
}
void silu(VaeTensor& x, const VaeOptions& o) {
  for (std::size_t i = 0; i < x.values.size(); ++i) {
    if (i % 4096 == 0) poll(o);
    const float v = x.values[i];
    // Stable even for large negative values.
    x.values[i] = v >= 0 ? v / (1.0f + std::exp(-v)) : v * std::exp(v) / (1.0f + std::exp(v));
  }
  finite(x.values, o);
}
VaeTensor residual(const VaeTensor& x, const VaeResidualWeights& w, VaeResidualCache* cache,
                   const VaeOptions& o) {
  poll(o);
  auto h = w.shortcut.weight.empty() ? x : causal(x, w.shortcut, nullptr, o);
  auto y = normalize(x, w.norm1, o);
  silu(y, o);
  y = causal(y, w.conv1, cache ? &cache->first : nullptr, o);
  y = normalize(y, w.norm2, o);
  silu(y, o);
  y = causal(y, w.conv2, cache ? &cache->second : nullptr, o);
  require(y.shape == h.shape, "VAE residual geometry mismatch");
  for (std::size_t i = 0; i < y.values.size(); ++i) y.values[i] += h.values[i];
  finite(y.values, o);
  return y;
}
VaeTensor attention(const VaeTensor& x, const VaeAttentionWeights& w, const VaeOptions& o) {
  poll(o);
  const auto qkv = causal(normalize(x, w.norm, o), w.qkv, nullptr, o);
  const auto area = mul(x.shape.h, x.shape.w);
  auto y = allocate(x.shape, o);
  if (area > o.max_tensor_elements) fail(Errc::LimitExceeded, "VAE attention scratch bound");
  std::vector<double> scores(area);
  const double scale = 1.0 / std::sqrt(static_cast<double>(x.shape.c));
  for (std::size_t t = 0; t < x.shape.t; ++t) {
    for (std::size_t start = 0; start < area;) {
      poll(o);
      const auto end = start + std::min(o.attention_query_chunk, area - start);
      for (std::size_t q = start; q < end; ++q) {
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < area; ++k) {
          if (k % 256 == 0) poll(o);
          double dot = 0;
          for (std::size_t c = 0; c < x.shape.c; ++c)
            dot += static_cast<double>(qkv.values[(c * x.shape.t + t) * area + q]) *
                   qkv.values[((x.shape.c + c) * x.shape.t + t) * area + k];
          scores[k] = dot * scale;
          maximum = std::max(maximum, scores[k]);
        }
        double total = 0;
        for (double& score : scores) { score = std::exp(score - maximum); total += score; }
        for (std::size_t c = 0; c < x.shape.c; ++c) {
          double sum = 0;
          for (std::size_t k = 0; k < area; ++k) {
            if (k % 256 == 0) poll(o);
            sum += scores[k] / total * qkv.values[((2 * x.shape.c + c) * x.shape.t + t) * area + k];
          }
          y.values[(c * x.shape.t + t) * area + q] = static_cast<float>(sum);
        }
      }
      start = end;
    }
  }
  finite(y.values, o);
  y = causal(y, w.projection, nullptr, o);
  for (std::size_t i = 0; i < y.values.size(); ++i) y.values[i] += x.values[i];
  finite(y.values, o);
  return y;
}
VaeTensor spatial_up(const VaeTensor& x, const VaeOptions& o) {
  auto y = allocate({x.shape.c, x.shape.t, mul(x.shape.h, 2), mul(x.shape.w, 2)}, o);
  for (std::size_t c = 0; c < y.shape.c; ++c)
    for (std::size_t t = 0; t < y.shape.t; ++t)
      for (std::size_t h = 0; h < y.shape.h; ++h) {
        poll(o);
        for (std::size_t w = 0; w < y.shape.w; ++w)
          y.values[ix(y.shape, c, t, h, w)] = x.values[ix(x.shape, c, t, h / 2, w / 2)];
      }
  return y;
}
VaeTensor resample(const VaeTensor& x, const VaeResampleWeights& w, VaeResampleCache& cache,
                   const VaeOptions& o) {
  poll(o);
  auto y = x;
  if (w.mode == VaeResampleMode::Up3d) {
    if (cache.state == VaeResampleCache::State::Fresh) {
      cache.state = VaeResampleCache::State::Repeat;  // skip temporal convolution of first latent
    } else {
      VaeCausalCache temporal;
      if (cache.state == VaeResampleCache::State::History) temporal.history = cache.history;
      auto doubled = causal(x, w.temporal, &temporal, o);
      if (cache.state == VaeResampleCache::State::Repeat && x.shape.t == 1) {
        // The skipped first chunk is NOT history: Rep starts with zero history.
        auto zero = allocate(x.shape, o);
        temporal.history = concatenate(zero, x, o);
      }
      cache.history = std::move(temporal.history);
      cache.state = VaeResampleCache::State::History;
      y = allocate({x.shape.c, mul(x.shape.t, 2), x.shape.h, x.shape.w}, o);
      const auto area = mul(x.shape.h, x.shape.w);
      for (std::size_t c = 0; c < x.shape.c; ++c) {
        poll(o);
        for (std::size_t t = 0; t < x.shape.t; ++t)
          for (std::size_t phase = 0; phase < 2; ++phase)
            std::copy_n(doubled.values.data() + ix(doubled.shape, phase * x.shape.c + c, t, 0, 0),
                        area, y.values.data() + ix(y.shape, c, 2 * t + phase, 0, 0));
      }
    }
  }
  if (up(w.mode)) {
    y = convolution(spatial_up(y, o), w.spatial, {0, 1, 1}, {0, 1, 1}, {1, 1, 1}, o);
  } else {
    y = convolution(y, w.spatial, {0, 0, 0}, {0, 1, 1}, {1, 2, 2}, o);
  }
  if (w.mode == VaeResampleMode::Down3d) {
    auto last = slice(y, y.shape.t - 1, 1, o);
    if (cache.state != VaeResampleCache::State::Fresh) {
      y = convolution(concatenate(cache.history, y, o), w.temporal,
                      {0, 0, 0}, {0, 0, 0}, {2, 1, 1}, o);
    }
    cache.history = std::move(last);
    cache.state = VaeResampleCache::State::History;
  }
  return y;
}
struct Session {
  std::map<const VaeConvWeights*, VaeCausalCache> convolutions;
  std::map<const VaeResidualWeights*, VaeResidualCache> residuals;
  std::map<const VaeResampleWeights*, VaeResampleCache> resamples;
};
VaeTensor middle(VaeTensor x, const VaeMiddleWeights& w, Session& s, const VaeOptions& o) {
  x = residual(x, w.first, &s.residuals[&w.first], o);
  x = attention(x, w.attention, o);
  return residual(x, w.second, &s.residuals[&w.second], o);
}
VaeTensor encoder_chunk(VaeTensor x, const VaeEncoderWeights& w, Session& s, const VaeOptions& o) {
  x = causal(x, w.input, &s.convolutions[&w.input], o);
  for (std::size_t i = 0; i < 4; ++i) {
    poll(o);
    for (const auto& r : w.stages[i].residuals) x = residual(x, r, &s.residuals[&r], o);
    if (i < 3) x = resample(x, w.stages[i].resample, s.resamples[&w.stages[i].resample], o);
  }
  x = middle(std::move(x), w.middle, s, o);
  x = normalize(x, w.head_norm, o);
  silu(x, o);
  return causal(x, w.head, &s.convolutions[&w.head], o);
}
VaeTensor decoder_chunk(VaeTensor x, const VaeDecoderWeights& w, Session& s, const VaeOptions& o) {
  x = causal(x, w.input, &s.convolutions[&w.input], o);
  x = middle(std::move(x), w.middle, s, o);
  for (std::size_t i = 0; i < 4; ++i) {
    poll(o);
    for (const auto& r : w.stages[i].residuals) x = residual(x, r, &s.residuals[&r], o);
    if (i < 3) x = resample(x, w.stages[i].resample, s.resamples[&w.stages[i].resample], o);
  }
  x = normalize(x, w.head_norm, o);
  silu(x, o);
  return causal(x, w.head, &s.convolutions[&w.head], o);
}
void write_chunk(VaeTensor& y, const VaeTensor& x, std::size_t offset, const VaeOptions& o) {
  require(y.shape.c == x.shape.c && y.shape.h == x.shape.h && y.shape.w == x.shape.w &&
          offset <= y.shape.t && x.shape.t <= y.shape.t - offset, "VAE chunk output shape mismatch");
  for (std::size_t c = 0; c < x.shape.c; ++c) {
    poll(o);
    std::copy_n(x.values.data() + ix(x.shape, c, 0, 0, 0), mul(mul(x.shape.t, x.shape.h), x.shape.w),
                y.values.data() + ix(y.shape, c, offset, 0, 0));
  }
}
template <class F> auto boundary(const VaeOptions& o, F&& f) -> Result<decltype(f())> {
  try {
    options(o);
    auto y = f();
    poll(o);
    return y;
  } catch (const Error& e) { return e; }
  catch (const std::bad_alloc&) { return make_error(Errc::OutOfMemory, "VAE host allocation failed"); }
  catch (const std::length_error&) { return make_error(Errc::LimitExceeded, "VAE host allocation too large"); }
  catch (const std::exception& e) { return make_error(Errc::Internal, std::string("VAE callback/internal exception: ") + e.what()); }
  catch (...) { return make_error(Errc::Internal, "VAE callback/internal exception"); }
}
void resample_history(const VaeResampleCache& c, VaeShape shape, VaeResampleMode mode,
                       const VaeOptions& o) {
  require(c.state == VaeResampleCache::State::Fresh || c.state == VaeResampleCache::State::Repeat ||
          c.state == VaeResampleCache::State::History, "VAE invalid cache state");
  if (c.state == VaeResampleCache::State::History) {
    require(mode == VaeResampleMode::Up3d || mode == VaeResampleMode::Down3d,
            "VAE 2d resample cannot carry temporal history");
    if (mode == VaeResampleMode::Down3d) { shape.h /= 2; shape.w /= 2; }
    history(c.history, shape, mode == VaeResampleMode::Up3d ? 2 : 1, o);
    require(!c.history.values.empty(), "VAE missing resample history");
  } else {
    require(c.history.values.empty() && c.history.shape == VaeShape{}, "VAE unexpected fresh/Rep history");
    require(c.state != VaeResampleCache::State::Repeat || mode == VaeResampleMode::Up3d,
            "VAE Rep is only valid for up3d");
  }
}
}  // namespace

VaeScale vae_default_scale() {
  VaeScale s{{-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
              0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f},
             {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
              3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f}};
  for (float& v : s.inverse_std) v = 1.0f / v;
  return s;
}
Result<VaeTensor> vae_channel_l2_norm(const VaeTensor& x, const VaeNormWeights& w, const VaeOptions& o) {
  return boundary(o, [&] { tensor(x, o); norm_weights(w, x.shape.c, o); return normalize(x, w, o); });
}
Result<VaeTensor> vae_causal_conv3d(const VaeTensor& x, const VaeConvWeights& w,
                                  VaeCausalCache* cache, const VaeOptions& o) {
  VaeCausalCache next;
  auto result = boundary(o, [&] {
    tensor(x, o);
    require((w.kernel == std::array<std::size_t, 3>{3, 3, 3}) ||
            (w.kernel == std::array<std::size_t, 3>{3, 1, 1}) ||
            (w.kernel == std::array<std::size_t, 3>{1, 1, 1}), "VAE unsupported causal kernel");
    conv_weights(w, x.shape.c, w.out_channels, w.kernel, o);
    if (cache) { history(cache->history, x.shape, w.kernel[0] - 1, o); next = *cache; }
    return causal(x, w, cache ? &next : nullptr, o);
  });
  if (result && cache) *cache = std::move(next);
  return result;
}
Result<VaeTensor> vae_residual(const VaeTensor& x, const VaeResidualWeights& w,
                              VaeResidualCache* cache, const VaeOptions& o) {
  VaeResidualCache next;
  auto result = boundary(o, [&] {
    tensor(x, o);
    residual_weights(w, x.shape.c, w.conv1.out_channels, o);
    if (cache) {
      history(cache->first.history, x.shape, 2, o);
      auto s = x.shape; s.c = w.conv1.out_channels;
      history(cache->second.history, s, 2, o);
      next = *cache;
    }
    return residual(x, w, cache ? &next : nullptr, o);
  });
  if (result && cache) *cache = std::move(next);
  return result;
}
Result<VaeTensor> vae_attention(const VaeTensor& x, const VaeAttentionWeights& w, const VaeOptions& o) {
  return boundary(o, [&] { tensor(x, o); attention_weights(w, x.shape.c, o); return attention(x, w, o); });
}
Result<VaeTensor> vae_resample(const VaeTensor& x, const VaeResampleWeights& w,
                              VaeResampleCache& cache, const VaeOptions& o) {
  VaeResampleCache next;
  auto result = boundary(o, [&] {
    tensor(x, o);
    resample_weights(w, x.shape.c, w.mode, o);
    resample_history(cache, x.shape, w.mode, o);
    if (w.mode == VaeResampleMode::Down3d) {
      require(cache.state == VaeResampleCache::State::Fresh ? x.shape.t == 1 : x.shape.t % 2 == 0,
              "VAE down3d requires first frame then even temporal chunks");
    } else if (w.mode == VaeResampleMode::Up3d && cache.state == VaeResampleCache::State::Fresh) {
      require(x.shape.t == 1, "VAE up3d first chunk must be one frame");
    }
    next = cache;
    return resample(x, w, next, o);
  });
  if (result) cache = std::move(next);
  return result;
}
Status vae_validate_encoder(const VaeEncoderWeights& w, const VaeConfig& c, const VaeOptions& o) {
  auto result = boundary(o, [&] { encoder_weights(w, c, o); return true; });
  return result ? Status{} : Status{result.error()};
}
Status vae_validate_decoder(const VaeDecoderWeights& w, const VaeConfig& c, const VaeOptions& o) {
  auto result = boundary(o, [&] { decoder_weights(w, c, o); return true; });
  return result ? Status{} : Status{result.error()};
}
Result<VaeTensor> vae_encode(const VaeTensor& x, const VaeEncoderWeights& w, const VaeConfig& c,
                            const VaeScale& scale, const VaeOptions& o) {
  return boundary(o, [&] {
    config(c);
    tensor(x, o);
    require(x.shape.c == 3 && (x.shape.t - 1) % 4 == 0 && x.shape.h % 8 == 0 && x.shape.w % 8 == 0,
            "VAE encode requires RGB, T=1+4*n, H/W multiples of eight");
    scale_weights(scale, c.z_dim, o);
    const auto frames = add((x.shape.t - 1) / 4, 1);
    (void)count({c.z_dim, frames, x.shape.h / 8, x.shape.w / 8}, o);
    encoder_weights(w, c, o);
    auto posterior = allocate({mul(c.z_dim, 2), frames, x.shape.h / 8, x.shape.w / 8}, o);
    Session session;
    for (std::size_t i = 0; i < frames; ++i) {
      poll(o);
      auto chunk = encoder_chunk(slice(x, i == 0 ? 0 : 1 + 4 * (i - 1), i == 0 ? 1 : 4, o), w, session, o);
      require(chunk.shape.t == 1, "VAE encoder chunk did not yield one latent frame");
      write_chunk(posterior, chunk, i, o);
    }
    posterior = causal(posterior, w.posterior, nullptr, o);
    auto y = allocate({c.z_dim, frames, posterior.shape.h, posterior.shape.w}, o);
    const auto rows = y.values.size() / c.z_dim;
    for (std::size_t channel = 0; channel < c.z_dim; ++channel) {
      poll(o);
      for (std::size_t r = 0; r < rows; ++r)
        y.values[channel * rows + r] = (posterior.values[channel * rows + r] - scale.mean[channel]) *
                                       scale.inverse_std[channel];
    }
    finite(y.values, o);
    return y;
  });
}
Result<VaeTensor> vae_decode(const VaeTensor& z, const VaeDecoderWeights& w, const VaeConfig& c,
                            const VaeScale& scale, const VaeOptions& o) {
  return boundary(o, [&] {
    config(c);
    tensor(z, o);
    require(z.shape.c == c.z_dim, "VAE decode latent channel count mismatch");
    scale_weights(scale, c.z_dim, o);
    const VaeShape output{3, add(mul(z.shape.t - 1, 4), 1), mul(z.shape.h, 8), mul(z.shape.w, 8)};
    (void)count(output, o);  // before copying or allocating any model activation
    decoder_weights(w, c, o);
    auto input = z;
    const auto rows = z.values.size() / c.z_dim;
    for (std::size_t channel = 0; channel < c.z_dim; ++channel) {
      poll(o);
      for (std::size_t r = 0; r < rows; ++r)
        input.values[channel * rows + r] = z.values[channel * rows + r] / scale.inverse_std[channel] + scale.mean[channel];
    }
    finite(input.values, o);
    input = causal(input, w.latent, nullptr, o);
    auto y = allocate(output, o);
    Session session;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < z.shape.t; ++i) {
      poll(o);
      auto chunk = decoder_chunk(slice(input, i, 1, o), w, session, o);
      require(chunk.shape.t == (i == 0 ? 1u : 4u), "VAE decoder chunk frame count mismatch");
      write_chunk(y, chunk, offset, o);
      offset = add(offset, chunk.shape.t);
    }
    require(offset == output.t, "VAE decode output frame count mismatch");
    finite(y.values, o);
    return y;
  });
}
}  // namespace zethus::models::wan22
