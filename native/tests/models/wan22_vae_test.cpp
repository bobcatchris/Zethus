#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

#include "wan22_vae_golden.hpp"
#include "zethus/models/wan22_vae.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
namespace golden = wan22_vae_golden;

namespace {
wan::VaeConfig small_config() { return {4, 2, 2}; }
wan::VaeScale small_scale() { return {{-0.3f, 0.4f}, {0.8f, 1.25f}}; }
std::vector<float> generated(std::size_t n, std::size_t offset) {
  std::vector<float> result(n);
  for (std::size_t i = 0; i < n; ++i)
    result[i] = static_cast<float>(static_cast<int>((i * 37 + offset * 101) % 200) - 100) / 1000.0f;
  return result;
}
wan::VaeTensor input(wan::VaeShape shape, std::size_t offset) {
  return {shape, generated(shape.c * shape.t * shape.h * shape.w, offset)};
}
wan::VaeTensor part(const wan::VaeTensor& x, std::size_t first, std::size_t length) {
  auto s = x.shape;
  s.t = length;
  wan::VaeTensor result{s, std::vector<float>(s.c * s.t * s.h * s.w)};
  const auto area = s.h * s.w;
  for (std::size_t c = 0; c < s.c; ++c)
    std::copy_n(x.values.data() + (c * x.shape.t + first) * area, length * area,
                result.values.data() + c * length * area);
  return result;
}
struct Fill {
  std::size_t seed{1};
  std::vector<float> values(std::size_t n) { return generated(n, seed++); }
  wan::VaeNormWeights norm(std::size_t c) {
    auto gamma = values(c);
    for (float& v : gamma) v += 1.0f;
    return {std::move(gamma)};
  }
  wan::VaeConvWeights conv(std::size_t in, std::size_t out, std::array<std::size_t, 3> k) {
    return {in, out, k, values(in * out * k[0] * k[1] * k[2]), values(out)};
  }
  wan::VaeResidualWeights residual(std::size_t in, std::size_t out) {
    wan::VaeResidualWeights r;
    r.norm1 = norm(in);
    r.conv1 = conv(in, out, {3, 3, 3});
    r.norm2 = norm(out);
    r.conv2 = conv(out, out, {3, 3, 3});
    if (in != out) r.shortcut = conv(in, out, {1, 1, 1});
    return r;
  }
  wan::VaeAttentionWeights attention(std::size_t c) {
    wan::VaeAttentionWeights a;
    a.norm = norm(c);
    a.qkv = conv(c, c * 3, {1, 1, 1});
    a.projection = conv(c, c, {1, 1, 1});
    return a;
  }
  wan::VaeResampleWeights resample(std::size_t c, wan::VaeResampleMode mode) {
    wan::VaeResampleWeights r;
    r.mode = mode;
    const bool up = mode == wan::VaeResampleMode::Up2d || mode == wan::VaeResampleMode::Up3d;
    r.spatial = conv(c, up ? c / 2 : c, {1, 3, 3});
    if (mode == wan::VaeResampleMode::Up3d) r.temporal = conv(c, 2 * c, {3, 1, 1});
    if (mode == wan::VaeResampleMode::Down3d) r.temporal = conv(c, c, {3, 1, 1});
    return r;
  }
  wan::VaeMiddleWeights middle(std::size_t c) {
    wan::VaeMiddleWeights m;
    m.first = residual(c, c);
    m.attention = attention(c);
    m.second = residual(c, c);
    return m;
  }
  wan::VaeWeights model(wan::VaeConfig c = small_config()) {
    wan::VaeWeights w;
    auto& e = w.encoder;
    e.input = conv(3, c.dim, {3, 3, 3});
    const std::array<std::size_t, 4> enc{c.dim, 2 * c.dim, 4 * c.dim, 4 * c.dim};
    auto in = c.dim;
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t r = 0; r < c.num_res_blocks; ++r) {
        e.stages[i].residuals.push_back(residual(in, enc[i]));
        in = enc[i];
      }
      if (i < 3) e.stages[i].resample = resample(in,
          i == 0 ? wan::VaeResampleMode::Down2d : wan::VaeResampleMode::Down3d);
    }
    e.middle = middle(in);
    e.head_norm = norm(in);
    e.head = conv(in, 2 * c.z_dim, {3, 3, 3});
    e.posterior = conv(2 * c.z_dim, 2 * c.z_dim, {1, 1, 1});
    auto& d = w.decoder;
    d.latent = conv(c.z_dim, c.z_dim, {1, 1, 1});
    d.input = conv(c.z_dim, 4 * c.dim, {3, 3, 3});
    d.middle = middle(4 * c.dim);
    const std::array<std::size_t, 4> dec{4 * c.dim, 4 * c.dim, 2 * c.dim, c.dim};
    in = dec[0];
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t r = 0; r < c.num_res_blocks + 1; ++r) {
        d.stages[i].residuals.push_back(residual(in, dec[i]));
        in = dec[i];
      }
      if (i < 3) {
        d.stages[i].resample = resample(in,
            i == 2 ? wan::VaeResampleMode::Up2d : wan::VaeResampleMode::Up3d);
        in /= 2;
      }
    }
    d.head_norm = norm(in);
    d.head = conv(in, 3, {3, 3, 3});
    return w;
  }
};
const wan::VaeWeights& weights() {
  static const wan::VaeWeights w = [] {
    Fill fill;
    auto result = fill.model();
    ZT_REQUIRE_EQ(fill.seed, golden::final_weight_seed);
    return result;
  }();
  return w;
}
template <class Values> void near(const wan::VaeTensor& x, const Values& expected, double tolerance = 2e-5) {
  ZT_REQUIRE_EQ(x.values.size(), expected.size());
  double error = 0, reference = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    ZT_CHECK_NEAR(x.values[i], expected[i], tolerance);
    const double delta = static_cast<double>(x.values[i]) - expected[i];
    error += delta * delta;
    reference += static_cast<double>(expected[i]) * expected[i];
  }
  ZT_CHECK(std::sqrt(error / std::max(reference, 1e-30)) < 1e-4);
}
void same(const wan::VaeTensor& a, const wan::VaeTensor& b) {
  ZT_REQUIRE(a.shape == b.shape);
  near(a, b.values);
}
template <class Values> void model_golden(const char* name, const wan::VaeTensor& x,
                                        const Values& expected, double tolerance) {
  near(x, expected, tolerance);
  double maximum = 0, error = 0, reference = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double delta = static_cast<double>(x.values[i]) - expected[i];
    maximum = std::max(maximum, std::abs(delta));
    error += delta * delta;
    reference += static_cast<double>(expected[i]) * expected[i];
  }
  std::printf("  %s: max_abs=%.3g, relative_L2=%.3g\n", name, maximum,
              std::sqrt(error / std::max(reference, 1e-30)));
}
}  // namespace

ZT_TEST(wan22_vae, production_defaults_without_allocating_production_weights) {
  wan::VaeConfig c;
  ZT_CHECK_EQ(c.dim, 96u);
  ZT_CHECK_EQ(c.z_dim, 16u);
  ZT_CHECK_EQ(c.num_res_blocks, 2u);
  const auto s = wan::vae_default_scale();
  const std::array<float, 16> means{-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f,
      0.9653f, -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f,
      -0.1922f, -0.9497f, 0.2503f, -0.2921f};
  const std::array<float, 16> deviations{2.8184f, 1.4541f, 2.3275f, 2.6558f,
      1.2196f, 1.7708f, 2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f,
      1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
  for (std::size_t i = 0; i < 16; ++i) {
    ZT_CHECK_EQ(s.mean[i], means[i]);
    ZT_CHECK_EQ(s.inverse_std[i], 1.0f / deviations[i]);
  }
  ZT_REQUIRE_OK(wan::vae_validate_encoder(weights().encoder, small_config()));
  ZT_REQUIRE_OK(wan::vae_validate_decoder(weights().decoder, small_config()));
}

ZT_TEST(wan22_vae, complete_encoder_first_and_nine_frames_match_vendored_cpu) {
  auto first = wan::vae_encode(input({3, 1, 16, 16}, 501), weights().encoder, small_config(), small_scale());
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE(first->shape == (wan::VaeShape{2, 1, 2, 2}));
  model_golden("encode1", *first, golden::encode1, 2e-5);
  auto nine = wan::vae_encode(input({3, 9, 16, 16}, 501), weights().encoder, small_config(), small_scale());
  ZT_REQUIRE_OK(nine);
  ZT_REQUIRE(nine->shape == (wan::VaeShape{2, 3, 2, 2}));
  model_golden("encode9", *nine, golden::encode9, 2e-5);
}

ZT_TEST(wan22_vae, complete_decoder_one_and_three_latents_match_vendored_cpu) {
  auto first = wan::vae_decode(input({2, 1, 2, 2}, 502), weights().decoder, small_config(), small_scale());
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE(first->shape == (wan::VaeShape{3, 1, 16, 16}));
  // FP64 reductions in the host reference vs torch's FP32 reductions;
  // repeated channel-L2 norms amplify rounding through the full decoder.
  // Individual convolution/attention/resample goldens still use 2e-6.
  model_golden("decode1", *first, golden::decode1, 5e-5);
  auto three = wan::vae_decode(input({2, 3, 2, 2}, 502), weights().decoder, small_config(), small_scale());
  ZT_REQUIRE_OK(three);
  ZT_REQUIRE(three->shape == (wan::VaeShape{3, 9, 16, 16}));
  model_golden("decode3", *three, golden::decode3, 5e-5);
}

ZT_TEST(wan22_vae, causal_padding_and_input_cache_one_then_four_and_single_frames) {
  Fill fill{700};
  const auto w = fill.conv(2, 3, {3, 3, 3});
  const auto x = input({2, 5, 2, 3}, 601);
  auto whole = wan::vae_causal_conv3d(x, w);
  ZT_REQUIRE_OK(whole);
  near(*whole, golden::causal, 2e-6);
  wan::VaeCausalCache cache;
  auto first = wan::vae_causal_conv3d(part(x, 0, 1), w, &cache);
  ZT_REQUIRE_OK(first);
  same(*first, part(*whole, 0, 1));
  same(cache.history, part(x, 0, 1));  // input has two channels, output has three
  auto later = wan::vae_causal_conv3d(part(x, 1, 4), w, &cache);
  ZT_REQUIRE_OK(later);
  same(*later, part(*whole, 1, 4));
  same(cache.history, part(x, 3, 2));
  cache = {};
  for (std::size_t i = 0; i < 5; ++i) {
    auto frame = wan::vae_causal_conv3d(part(x, i, 1), w, &cache);
    ZT_REQUIRE_OK(frame);
    same(*frame, part(*whole, i, 1));
    if (i > 0) same(cache.history, part(x, i - 1, 2));
  }
}

ZT_TEST(wan22_vae, residual_has_independent_normalized_input_histories_and_shortcut) {
  Fill fill{740};
  const auto w = fill.residual(2, 4);
  const auto x = input({2, 5, 2, 3}, 620);
  const auto whole = wan::vae_residual(x, w);
  ZT_REQUIRE_OK(whole);
  wan::VaeResidualCache cache;
  for (std::size_t i = 0; i < 5; ++i) {
    auto frame = wan::vae_residual(part(x, i, 1), w, &cache);
    ZT_REQUIRE_OK(frame);
    same(*frame, part(*whole, i, 1));
  }
  ZT_CHECK_EQ(cache.first.history.shape.c, 2u);
  ZT_CHECK_EQ(cache.second.history.shape.c, 4u);
  ZT_CHECK_EQ(cache.first.history.shape.t, 2u);
  ZT_CHECK_EQ(cache.second.history.shape.t, 2u);
}

ZT_TEST(wan22_vae, l2_length_clamp_not_rms_epsilon_or_groupnorm) {
  wan::VaeTensor x{{4, 1, 1, 3}, {3e-14f, 0, 3, 4e-14f, 0, 4, 0, 0, 0, 0, 0, 0}};
  const wan::VaeNormWeights w{{1.0f, 0.7f, 1.3f, -0.5f}};
  auto result = wan::vae_channel_l2_norm(x, w);
  ZT_REQUIRE_OK(result);
  near(*result, golden::l2_tiny, 2e-7);
  ZT_CHECK_NEAR(result->values[0], 0.06, 1e-7);
  ZT_CHECK_EQ(result->values[1], 0.0f);
  ZT_CHECK_NEAR(result->values[2], 1.2, 1e-7);
}

ZT_TEST(wan22_vae, attention_all_spatial_keys_biased_projection_and_no_temporal_attention) {
  Fill fill{710};
  const auto w = fill.attention(4);
  const auto x = input({4, 2, 2, 3}, 602);
  for (std::size_t chunk : {1u, 2u, 32u}) {
    wan::VaeOptions o;
    o.attention_query_chunk = chunk;
    auto result = wan::vae_attention(x, w, o);
    ZT_REQUIRE_OK(result);
    near(*result, golden::attention, 2e-6);
    for (std::size_t t = 0; t < 2; ++t) {
      auto frame = wan::vae_attention(part(x, t, 1), w, o);
      ZT_REQUIRE_OK(frame);
      same(*frame, part(*result, t, 1));
    }
    double delta = 0;
    for (std::size_t i = 0; i < x.values.size(); ++i) delta += std::abs(result->values[i] - x.values[i]);
    ZT_CHECK(delta > 0.1);  // not the zero-initialized identity attention stub
  }
}

ZT_TEST(wan22_vae, up3d_rep_zero_history_and_phase_major_temporal_order) {
  Fill fill{720};
  const auto w = fill.resample(4, wan::VaeResampleMode::Up3d);
  wan::VaeResampleCache cache;
  auto first = wan::vae_resample(input({4, 1, 2, 2}, 603), w, cache);
  ZT_REQUIRE_OK(first);
  near(*first, golden::upsample3d0, 2e-6);
  ZT_CHECK_EQ(first->shape.t, 1u);
  ZT_CHECK_EQ(cache.state, wan::VaeResampleCache::State::Repeat);
  ZT_CHECK(cache.history.values.empty());
  auto second = wan::vae_resample(input({4, 1, 2, 2}, 604), w, cache);
  ZT_REQUIRE_OK(second);
  near(*second, golden::upsample3d1, 2e-6);
  ZT_CHECK_EQ(second->shape.t, 2u);
  ZT_CHECK_EQ(cache.history.shape.t, 2u);
  const auto zeros = part(cache.history, 0, 1);
  for (float v : zeros.values) ZT_CHECK_EQ(v, 0.0f);
  same(part(cache.history, 1, 1), input({4, 1, 2, 2}, 604));
  auto third = wan::vae_resample(input({4, 1, 2, 2}, 605), w, cache);
  ZT_REQUIRE_OK(third);
  near(*third, golden::upsample3d2, 2e-6);
  same(part(cache.history, 0, 1), input({4, 1, 2, 2}, 604));
  same(part(cache.history, 1, 1), input({4, 1, 2, 2}, 605));
}

ZT_TEST(wan22_vae, down3d_right_bottom_padding_stride_and_cache_continuity) {
  Fill fill{730};
  const auto w = fill.resample(4, wan::VaeResampleMode::Down3d);
  wan::VaeResampleCache cache;
  auto first = wan::vae_resample(input({4, 1, 4, 4}, 613), w, cache);
  ZT_REQUIRE_OK(first);
  near(*first, golden::downsample3d0, 2e-6);
  ZT_REQUIRE(first->shape == (wan::VaeShape{4, 1, 2, 2}));
  auto second = wan::vae_resample(input({4, 4, 4, 4}, 614), w, cache);
  ZT_REQUIRE_OK(second);
  near(*second, golden::downsample3d1, 2e-6);
  ZT_CHECK_EQ(second->shape.t, 2u);
  auto third = wan::vae_resample(input({4, 4, 4, 4}, 615), w, cache);
  ZT_REQUIRE_OK(third);
  near(*third, golden::downsample3d2, 2e-6);
  ZT_CHECK_EQ(cache.history.shape.t, 1u);
}

ZT_TEST(wan22_vae, complete_calls_are_causal_and_reusable) {
  const auto c = small_config();
  const auto scale = small_scale();
  auto x = input({3, 9, 16, 16}, 501);
  auto z = input({2, 3, 2, 2}, 502);
  auto e = wan::vae_encode(x, weights().encoder, c, scale);
  auto d = wan::vae_decode(z, weights().decoder, c, scale);
  ZT_REQUIRE_OK(e);
  ZT_REQUIRE_OK(d);
  auto ef = wan::vae_encode(part(x, 0, 1), weights().encoder, c, scale);
  auto df = wan::vae_decode(part(z, 0, 1), weights().decoder, c, scale);
  ZT_REQUIRE_OK(ef);
  ZT_REQUIRE_OK(df);
  same(*ef, part(*e, 0, 1));
  same(*df, part(*d, 0, 1));
  auto ep = wan::vae_encode(part(x, 0, 5), weights().encoder, c, scale);
  auto dp = wan::vae_decode(part(z, 0, 2), weights().decoder, c, scale);
  ZT_REQUIRE_OK(ep);
  ZT_REQUIRE_OK(dp);
  same(*ep, part(*e, 0, 2));
  same(*dp, part(*d, 0, 5));
  // Reuse the same const weights after unrelated calls; cache state is private.
  auto again = wan::vae_decode(z, weights().decoder, c, scale);
  ZT_REQUIRE_OK(again);
  same(*again, *d);
  auto concurrent = std::async(std::launch::async, [&] {
    return wan::vae_encode(x, weights().encoder, c, scale);
  });
  auto parallel = wan::vae_decode(z, weights().decoder, c, scale);
  auto encoded = concurrent.get();
  ZT_REQUIRE_OK(parallel);
  ZT_REQUIRE_OK(encoded);
  same(*parallel, *d);
  same(*encoded, *e);
}

ZT_TEST(wan22_vae, cancellation_inside_full_calls_never_poison_reuse) {
  const auto x = input({3, 9, 16, 16}, 501);
  const auto z = input({2, 3, 2, 2}, 502);
  for (bool decode : {false, true}) {
    std::size_t total = 0;
    wan::VaeOptions o;
    o.cancel = [&] { ++total; return false; };
    auto run = [&] {
      return decode ? wan::vae_decode(z, weights().decoder, small_config(), small_scale(), o)
                    : wan::vae_encode(x, weights().encoder, small_config(), small_scale(), o);
    };
    auto baseline = run();
    ZT_REQUIRE_OK(baseline);
    ZT_REQUIRE(total > 500);
    for (std::size_t stop : {std::size_t{1}, std::size_t{100}, total / 3, total * 2 / 3, total - 1, total}) {
      std::size_t calls = 0;
      o.cancel = [&] { return ++calls == stop; };
      ZT_CHECK_ERR(run(), Errc::Cancelled);
      ZT_CHECK_EQ(calls, stop);
    }
    o.cancel = {};
    auto reused = run();
    ZT_REQUIRE_OK(reused);
    same(*reused, *baseline);
  }
}

ZT_TEST(wan22_vae, explicit_cache_transactions_and_attention_cancellation) {
  Fill fill{700};
  auto w = fill.conv(2, 3, {3, 3, 3});
  wan::VaeCausalCache cache;
  ZT_REQUIRE_OK(wan::vae_causal_conv3d(input({2, 1, 2, 3}, 601), w, &cache));
  const auto saved = cache.history;
  const auto x = input({2, 4, 2, 3}, 602);
  wan::VaeOptions o;
  std::size_t total = 0;
  o.cancel = [&] { ++total; return false; };
  auto copy = cache;
  ZT_REQUIRE_OK(wan::vae_causal_conv3d(x, w, &copy, o));
  std::size_t calls = 0;
  o.cancel = [&] { return ++calls == total; };  // final boundary poll after working cache update
  ZT_CHECK_ERR(wan::vae_causal_conv3d(x, w, &cache, o), Errc::Cancelled);
  same(cache.history, saved);
  o.cancel = []() -> bool { throw std::runtime_error("cancel callback"); };
  ZT_CHECK_ERR(wan::vae_causal_conv3d(x, w, &cache, o), Errc::Internal);
  same(cache.history, saved);
  Fill af{710};
  auto aw = af.attention(4);
  total = 0;
  o.cancel = [&] { ++total; return false; };
  const auto ax = input({4, 2, 2, 3}, 602);
  ZT_REQUIRE_OK(wan::vae_attention(ax, aw, o));
  calls = 0;
  o.cancel = [&] { return ++calls == total / 2; };
  ZT_CHECK_ERR(wan::vae_attention(ax, aw, o), Errc::Cancelled);
  ZT_CHECK_EQ(calls, total / 2);
  o.cancel = {};
  auto result = wan::vae_attention(ax, aw, o);
  ZT_REQUIRE_OK(result);
  near(*result, golden::attention);
}

ZT_TEST(wan22_vae, shapes_products_scale_and_allocation_limits_before_work) {
  const auto c = small_config();
  const auto s = small_scale();
  auto x = input({3, 1, 16, 16}, 501);
  auto z = input({2, 1, 2, 2}, 502);
  auto bad = z;
  bad.shape.t = 0;
  ZT_CHECK_ERR(wan::vae_decode(bad, weights().decoder, c, s), Errc::InvalidArgument);
  bad = z;
  bad.values.pop_back();
  ZT_CHECK_ERR(wan::vae_decode(bad, weights().decoder, c, s), Errc::InvalidArgument);
  bad = {{2, std::numeric_limits<std::size_t>::max(), 2, 2}, {}};
  ZT_CHECK_ERR(wan::vae_decode(bad, weights().decoder, c, s), Errc::LimitExceeded);
  ZT_CHECK_ERR(wan::vae_encode(input({3, 2, 16, 16}, 501), weights().encoder, c, s), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::vae_encode(input({3, 1, 7, 16}, 501), weights().encoder, c, s), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::vae_encode(input({4, 1, 16, 16}, 501), weights().encoder, c, s), Errc::InvalidArgument);
  ZT_CHECK_ERR(wan::vae_decode(z, weights().decoder, c), Errc::InvalidArgument);
  auto bs = s;
  bs.inverse_std[0] = 0;
  ZT_CHECK_ERR(wan::vae_decode(z, weights().decoder, c, bs), Errc::InvalidArgument);
  bs = s;
  bs.mean[1] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(wan::vae_encode(x, weights().encoder, c, bs), Errc::Corrupt);
  auto bc = c;
  bc.dim = std::numeric_limits<std::size_t>::max() - 1;
  ZT_CHECK_ERR(wan::vae_validate_encoder(weights().encoder, bc), Errc::LimitExceeded);
  wan::VaeOptions o;
  o.attention_query_chunk = 0;
  ZT_CHECK_ERR(wan::vae_decode(z, weights().decoder, c, s, o), Errc::InvalidArgument);
  o.attention_query_chunk = 1;
  o.max_tensor_elements = 20;
  ZT_CHECK_ERR(wan::vae_decode(z, weights().decoder, c, s, o), Errc::LimitExceeded);
  o.max_tensor_elements = 0;
  ZT_CHECK_ERR(wan::vae_encode(x, weights().encoder, c, s, o), Errc::InvalidArgument);
}

ZT_TEST(wan22_vae, malformed_and_nonfinite_weights_inputs_and_outputs_are_rejected) {
  auto w = weights();
  const auto c = small_config();
  auto x = input({3, 1, 16, 16}, 501);
  auto z = input({2, 1, 2, 2}, 502);
  w.encoder.stages[1].residuals[0].shortcut.bias.pop_back();
  ZT_CHECK_ERR(wan::vae_validate_encoder(w.encoder, c), Errc::InvalidArgument);
  w = weights();
  w.decoder.stages[1].residuals[0].conv1.in_channels *= 2;
  ZT_CHECK_ERR(wan::vae_validate_decoder(w.decoder, c), Errc::InvalidArgument);
  w = weights();
  w.decoder.middle.attention.norm.gamma[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(wan::vae_decode(z, w.decoder, c, small_scale()), Errc::Corrupt);
  w = weights();
  w.encoder.posterior.weight.back() = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(wan::vae_encode(x, w.encoder, c, small_scale()), Errc::Corrupt);
  w = weights();
  w.decoder.stages[0].resample.mode = wan::VaeResampleMode::Up2d;
  ZT_CHECK_ERR(wan::vae_validate_decoder(w.decoder, c), Errc::InvalidArgument);
  w = weights();
  w.encoder.stages[3].residuals.pop_back();
  ZT_CHECK_ERR(wan::vae_validate_encoder(w.encoder, c), Errc::InvalidArgument);
  x.values[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(wan::vae_encode(x, weights().encoder, c, small_scale()), Errc::Corrupt);
  Fill fill{700};
  auto conv = fill.conv(2, 3, {3, 3, 3});
  auto huge = input({2, 2, 2, 3}, 601);
  std::fill(huge.values.begin(), huge.values.end(), std::numeric_limits<float>::max());
  std::fill(conv.weight.begin(), conv.weight.end(), std::numeric_limits<float>::max());
  ZT_CHECK_ERR(wan::vae_causal_conv3d(huge, conv), Errc::Corrupt);
}

ZT_TEST(wan22_vae, invalid_streaming_cache_geometry_is_transactionally_rejected) {
  Fill fill{720};
  const auto w = fill.resample(4, wan::VaeResampleMode::Up3d);
  wan::VaeResampleCache cache;
  ZT_CHECK_ERR(wan::vae_resample(input({4, 2, 2, 2}, 603), w, cache), Errc::InvalidArgument);
  ZT_CHECK_EQ(cache.state, wan::VaeResampleCache::State::Fresh);
  ZT_REQUIRE_OK(wan::vae_resample(input({4, 1, 2, 2}, 603), w, cache));
  cache.state = wan::VaeResampleCache::State::History;
  ZT_CHECK_ERR(wan::vae_resample(input({4, 1, 2, 2}, 604), w, cache), Errc::InvalidArgument);
  Fill cf{700};
  auto cw = cf.conv(2, 3, {3, 3, 3});
  wan::VaeCausalCache cc{input({2, 3, 2, 3}, 601)};
  ZT_CHECK_ERR(wan::vae_causal_conv3d(input({2, 1, 2, 3}, 602), cw, &cc), Errc::InvalidArgument);
  ZT_CHECK_EQ(cc.history.shape.t, 3u);
  cc = {input({2, 1, 3, 3}, 601)};
  ZT_CHECK_ERR(wan::vae_causal_conv3d(input({2, 1, 2, 3}, 602), cw, &cc), Errc::InvalidArgument);
}
