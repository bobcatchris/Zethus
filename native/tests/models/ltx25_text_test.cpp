// The LTX 2.5 text conditioning head, its weight readers and its refusals, with no checkpoint: synthetic weights through the mock
// backend plugin, checked against a float64 implementation that is written in this file and shares no code with the one under test.
// The same graph against the real checkpoint files and the engine's golden tensors is ltx25_connector_golden_test.
//
// What is checked, in the order of the file: the normalisation of the hidden states (the engine's per-token, per-layer RMS rule, the
// padded tokens' rows set to zero); the feature projection in float32 and bfloat16, and how it is refused; how a left-padded mask is
// read and how the registers replace the padding; the embeddings connector stage by stage in float32 (plain layers and ConvRot
// layers), in bfloat16, with teacher forcing, and how it is refused; the checkpoint readers on files written here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_text.hpp"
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

void check_stage(const std::string& what, const std::vector<float>& got, const Vec& want, double bound) {
  if (got.size() != want.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s has %zu values, expected %zu", what.c_str(), got.size(), want.size()));
    return;
  }
  const double e = rel_l2(got, want);
  if (!(e <= bound)) zt::record_failure(__FILE__, __LINE__, strf("%s: relative L2 error %.3e exceeds %.3e", what.c_str(), e, bound));
}

// Entry (i, j) of the regular Hadamard matrix of a group of 4^n: the product, over the base-4 digits of i and j, of the 4x4 matrix with -1
// on its anti-diagonal and +1 elsewhere; scaled by group^(-1/2). Written here again on purpose.
double hadamard_entry(std::uint32_t group, std::uint32_t i, std::uint32_t j) {
  double sign = 1.0;
  for (std::uint32_t rest = group; rest > 1; rest /= 4, i >>= 2, j >>= 2) {
    if (((i & 3U) + (j & 3U)) == 3U) sign = -sign;
  }
  return sign / std::sqrt(static_cast<double>(group));
}

Vec linear_ref(const Vec& x, std::size_t rows, const LinearWeights& w) {
  const std::size_t K = w.in_features, N = w.out_features;
  Vec input = x;
  if (w.rotation_group != 0) {
    const std::size_t g = w.rotation_group;
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t block = 0; block < K / g; ++block) {
        for (std::size_t j = 0; j < g; ++j) {
          double acc = 0.0;
          for (std::size_t i = 0; i < g; ++i) {
            acc += x[r * K + block * g + i] * hadamard_entry(w.rotation_group, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
          }
          input[r * K + block * g + j] = acc;
        }
      }
    }
  }
  Vec y(rows * N);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t n = 0; n < N; ++n) {
      double acc = w.bias.empty() ? 0.0 : static_cast<double>(w.bias[n]);
      for (std::size_t k = 0; k < K; ++k) acc += input[r * K + k] * static_cast<double>(w.weight[n * K + k]);
      y[r * N + n] = acc;
    }
  }
  return y;
}

Vec rms_rows(const Vec& x, std::size_t rows, std::size_t cols, double eps) {
  Vec y(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (std::size_t c = 0; c < cols; ++c) sum += x[r * cols + c] * x[r * cols + c];
    const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(cols) + eps);
    for (std::size_t c = 0; c < cols; ++c) y[r * cols + c] = x[r * cols + c] * inverse;
  }
  return y;
}

// ================================================================================================== the projection fixtures

ProjectionDims small_projection() {
  ProjectionDims d;
  d.source_dim = 12;
  d.layers = 5;
  d.out_dim = 24;
  return d;
}

// [tokens, source_dim, layers]: every layer at its own magnitude and one channel much larger, as the text encoder's states are.
std::vector<float> make_hidden(const ProjectionDims& d, std::uint32_t tokens, std::uint64_t seed) {
  Lcg rng(seed);
  std::vector<float> hidden(static_cast<std::size_t>(tokens) * d.flat());
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t c = 0; c < d.source_dim; ++c) {
      for (std::uint32_t l = 0; l < d.layers; ++l) {
        const double magnitude = (0.5 + static_cast<double>(l)) * (c == 3 ? 30.0 : 1.0);
        hidden[(static_cast<std::size_t>(t) * d.source_dim + c) * d.layers + l] = static_cast<float>(rng.next() * magnitude);
      }
    }
  }
  return hidden;
}

LinearWeights make_layer(Lcg& rng, std::uint32_t out, std::uint32_t in, bool bias, std::uint32_t group = 0) {
  LinearWeights w;
  w.out_features = out;
  w.in_features = in;
  w.rotation_group = group;
  w.weight = random_floats(rng, static_cast<std::size_t>(out) * in, 1.6 / std::sqrt(static_cast<double>(in)));
  if (bias) w.bias = random_floats(rng, out, 0.2);
  return w;
}

std::vector<std::uint8_t> left_padded(std::uint32_t tokens, std::uint32_t valid) {
  std::vector<std::uint8_t> mask(tokens, 0);
  for (std::uint32_t t = tokens - valid; t < tokens; ++t) mask[t] = 1;
  return mask;
}

// The engine's rule in float64: every (token, layer) row of source_dim values scaled by rsqrt(mean(x^2) + eps), padded tokens zeroed,
// everything times sqrt(out / source), then the layer.
Vec project_ref(const ProjectionDims& d, std::uint32_t tokens, const std::vector<float>& hidden, const std::vector<std::uint8_t>& mask,
                const LinearWeights& w) {
  Vec x(static_cast<std::size_t>(tokens) * d.flat(), 0.0);
  const double scale = std::sqrt(static_cast<double>(d.out_dim) / static_cast<double>(d.source_dim));
  for (std::uint32_t t = 0; t < tokens; ++t) {
    if (mask[t] == 0) continue;
    for (std::uint32_t l = 0; l < d.layers; ++l) {
      double sum = 0.0;
      for (std::uint32_t c = 0; c < d.source_dim; ++c) {
        const double v = hidden[(static_cast<std::size_t>(t) * d.source_dim + c) * d.layers + l];
        sum += v * v;
      }
      const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(d.source_dim) + static_cast<double>(d.eps));
      for (std::uint32_t c = 0; c < d.source_dim; ++c) {
        const std::size_t at = (static_cast<std::size_t>(t) * d.source_dim + c) * d.layers + l;
        x[at] = static_cast<double>(hidden[at]) * inverse * scale;
      }
    }
  }
  return linear_ref(x, tokens, w);
}

}  // namespace

// ================================================================================================== the normalisation

ZT_TEST(ltx25_text, the_normalisation_follows_the_engines_rule) {
  const ProjectionDims d = small_projection();
  const std::uint32_t tokens = 6;
  const std::vector<float> hidden = make_hidden(d, tokens, 11);
  const std::vector<std::uint8_t> mask = left_padded(tokens, 4);
  const Result<NormalisedStates> n = normalise_hidden_states(d, tokens, hidden, mask);
  ZT_REQUIRE_OK(n);
  ZT_REQUIRE_EQ(n.value().rows.size(), static_cast<std::size_t>(tokens) * d.flat());
  ZT_REQUIRE_EQ(n.value().inv_rms.size(), static_cast<std::size_t>(tokens) * d.layers);

  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t l = 0; l < d.layers; ++l) {
      double sum = 0.0;
      for (std::uint32_t c = 0; c < d.source_dim; ++c) {
        const double v = hidden[(static_cast<std::size_t>(t) * d.source_dim + c) * d.layers + l];
        sum += v * v;
      }
      const double inverse = 1.0 / std::sqrt(sum / static_cast<double>(d.source_dim) + 1e-6);
      // the factor exists for padded tokens too, and is one float32 rounding of the exact value
      const double got_inverse = n.value().inv_rms[static_cast<std::size_t>(t) * d.layers + l];
      ZT_CHECK(std::fabs(got_inverse - inverse) <= 1e-7 * inverse);
      for (std::uint32_t c = 0; c < d.source_dim; ++c) {
        const std::size_t at = (static_cast<std::size_t>(t) * d.source_dim + c) * d.layers + l;
        const double want = mask[t] != 0 ? static_cast<double>(hidden[at]) * inverse : 0.0;
        const double got = n.value().rows[at];
        if (mask[t] == 0) {
          ZT_CHECK_EQ(got, 0.0);  // a padded token's row is exactly zero
        } else if (std::fabs(got - want) > 3e-7 * std::fabs(want)) {
          ZT_CHECK_NEAR(got, want, 3e-7 * std::fabs(want));
        }
      }
    }
  }
}

ZT_TEST(ltx25_text, a_row_of_equal_values_is_scaled_to_unit_rms) {
  ProjectionDims d;
  d.source_dim = 4;
  d.layers = 2;
  d.out_dim = 8;
  const std::vector<float> hidden = {2.0F, -3.0F, 2.0F, -3.0F, 2.0F, -3.0F, 2.0F, -3.0F};  // one token: layer 0 is +2, layer 1 is -3
  const Result<NormalisedStates> n = normalise_hidden_states(d, 1, hidden, std::vector<std::uint8_t>{1});
  ZT_REQUIRE_OK(n);
  // mean(x^2) is 4 and 9; the epsilon is 1e-6
  ZT_CHECK_NEAR(n.value().inv_rms[0], 1.0 / std::sqrt(4.0 + 1e-6), 1e-7);
  ZT_CHECK_NEAR(n.value().inv_rms[1], 1.0 / std::sqrt(9.0 + 1e-6), 1e-7);
  ZT_CHECK_NEAR(n.value().rows[0], 1.0, 1e-6);
  ZT_CHECK_NEAR(n.value().rows[1], -1.0, 1e-6);
  ZT_CHECK_NEAR(n.value().rows[6], 1.0, 1e-6);
  ZT_CHECK_NEAR(n.value().rows[7], -1.0, 1e-6);
}

ZT_TEST(ltx25_text, the_normalisation_refuses_what_is_not_a_prompt) {
  const ProjectionDims d = small_projection();
  const std::vector<float> hidden = make_hidden(d, 4, 3);
  const std::vector<std::uint8_t> mask = left_padded(4, 2);
  ZT_CHECK_OK(normalise_hidden_states(d, 4, hidden, mask));
  ZT_CHECK_ERR_MSG(normalise_hidden_states(d, 0, {}, {}), Errc::InvalidArgument, "at least one token");
  ZT_CHECK_ERR_MSG(normalise_hidden_states(d, 5, hidden, left_padded(5, 2)), Errc::InvalidArgument, "hidden-state values");
  ZT_CHECK_ERR_MSG(normalise_hidden_states(d, 4, hidden, left_padded(3, 2)), Errc::InvalidArgument, "mask");
  ProjectionDims zero = d;
  zero.layers = 0;
  ZT_CHECK_ERR_MSG(normalise_hidden_states(zero, 4, hidden, mask), Errc::InvalidArgument, "must not be zero");
  ProjectionDims bad_eps = d;
  bad_eps.eps = -1.0F;
  ZT_CHECK_ERR_MSG(normalise_hidden_states(bad_eps, 4, hidden, mask), Errc::InvalidArgument, "epsilon");
}

// ================================================================================================== the projection

namespace {

void project_and_compare(DType activation, double bound, bool padded_rows_are_the_bias) {
  const ProjectionDims d = small_projection();
  const std::uint32_t tokens = 7;
  Lcg rng(5);
  const LinearWeights layer = make_layer(rng, d.out_dim, d.flat(), true);
  const std::vector<float> hidden = make_hidden(d, tokens, 21);
  const std::vector<std::uint8_t> mask = left_padded(tokens, 4);

  host::Context ctx = mock_context();
  Result<Ltx25TextProjection> projection = Ltx25TextProjection::create(ctx, d, activation, layer);
  ZT_REQUIRE_OK(projection);
  ZT_CHECK(projection.value().activation() == activation);
  ZT_CHECK_EQ(projection.value().dims().out_dim, d.out_dim);
  Result<ProjectionResult> run = projection.value().run(tokens, hidden, mask);
  ZT_REQUIRE_OK(run);
  const Vec want = project_ref(d, tokens, hidden, mask, layer);
  check_stage("projection", run.value().features, want, bound);

  if (padded_rows_are_the_bias) {
    // a padded token's input row is zero, so its feature row is the layer's bias
    for (std::uint32_t t = 0; t < tokens; ++t) {
      if (mask[t] != 0) continue;
      for (std::uint32_t c = 0; c < d.out_dim; ++c) {
        ZT_CHECK_EQ(run.value().features[static_cast<std::size_t>(t) * d.out_dim + c], layer.bias[c]);
      }
    }
  }
  ZT_CHECK(run.value().seconds >= run.value().normalise_seconds);
}

}  // namespace

ZT_TEST(ltx25_text, the_projection_matches_a_float64_reference_in_float32) { project_and_compare(DType::F32, 2e-6, true); }

ZT_TEST(ltx25_text, the_projection_in_bfloat16_stays_close_to_the_reference) { project_and_compare(DType::BF16, 2e-2, false); }

ZT_TEST(ltx25_text, a_prompt_without_padding_and_a_prompt_of_padding_alone_are_projected) {
  const ProjectionDims d = small_projection();
  Lcg rng(9);
  const LinearWeights layer = make_layer(rng, d.out_dim, d.flat(), true);
  host::Context ctx = mock_context();
  Result<Ltx25TextProjection> projection = Ltx25TextProjection::create(ctx, d, DType::F32, layer);
  ZT_REQUIRE_OK(projection);
  for (const std::uint32_t valid : {0U, 5U}) {
    const std::vector<float> hidden = make_hidden(d, 5, 31 + valid);
    const std::vector<std::uint8_t> mask = left_padded(5, valid);
    Result<ProjectionResult> run = projection.value().run(5, hidden, mask);  // the same projection serves two prompts in a row
    ZT_REQUIRE_OK(run);
    check_stage(strf("%u valid tokens", valid), run.value().features, project_ref(d, 5, hidden, mask, layer), 2e-6);
  }
  // a different prompt length reallocates the scratch and still agrees
  const std::vector<float> hidden = make_hidden(d, 3, 77);
  const std::vector<std::uint8_t> mask = left_padded(3, 2);
  Result<ProjectionResult> run = projection.value().run(3, hidden, mask);
  ZT_REQUIRE_OK(run);
  check_stage("3 tokens", run.value().features, project_ref(d, 3, hidden, mask, layer), 2e-6);
}

ZT_TEST(ltx25_text, the_projection_refuses_what_it_cannot_run) {
  const ProjectionDims d = small_projection();
  Lcg rng(13);
  const LinearWeights layer = make_layer(rng, d.out_dim, d.flat(), true);
  host::Context ctx = mock_context();

  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::F16, layer), Errc::Unsupported, "F32 or BF16");
  LinearWeights rotated = layer;
  rotated.rotation_group = 4;
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::F32, rotated), Errc::Unsupported, "plain floating-point");
  LinearWeights no_bias = layer;
  no_bias.bias.clear();
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::F32, no_bias), Errc::InvalidArgument, "bias");
  LinearWeights wrong_rows = make_layer(rng, d.out_dim + 1, d.flat(), true);
  ZT_CHECK_ERR(Ltx25TextProjection::create(ctx, d, DType::F32, wrong_rows), Errc::InvalidArgument);
  LinearWeights wrong_columns = make_layer(rng, d.out_dim, d.flat() - 1, true);
  ZT_CHECK_ERR(Ltx25TextProjection::create(ctx, d, DType::F32, wrong_columns), Errc::InvalidArgument);
  ProjectionDims zero = d;
  zero.out_dim = 0;
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, zero, DType::F32, layer), Errc::InvalidArgument, "non-zero");

  Result<Ltx25TextProjection> projection = Ltx25TextProjection::create(ctx, d, DType::F32, layer);
  ZT_REQUIRE_OK(projection);
  const std::vector<float> hidden = make_hidden(d, 4, 3);
  ZT_CHECK_ERR_MSG(projection.value().run(4, std::vector<float>(hidden.begin(), hidden.end() - 1), left_padded(4, 2)), Errc::InvalidArgument,
                   "hidden-state values");
  ZT_CHECK_ERR_MSG(projection.value().run(4, hidden, left_padded(5, 2)), Errc::InvalidArgument, "mask");
  ZT_CHECK_ERR_MSG(projection.value().run(0, {}, {}), Errc::InvalidArgument, "at least one token");
  ZT_CHECK_ERR_MSG(projection.value().run(4097, {}, {}), Errc::LimitExceeded, "at most 4096");
  // a refused run leaves the projection usable
  ZT_CHECK_OK(projection.value().run(4, hidden, left_padded(4, 2)));
}

// ============================================================================================= masks and registers

ZT_TEST(ltx25_text, a_left_padded_mask_is_read_and_anything_else_is_refused) {
  const auto padding = [](std::vector<std::uint8_t> mask) { return left_padding_length(mask); };
  const Result<std::uint32_t> some = padding({0, 0, 0, 1, 1});
  ZT_REQUIRE_OK(some);
  ZT_CHECK_EQ(some.value(), 3U);
  const Result<std::uint32_t> none = padding({1, 1, 1});
  ZT_REQUIRE_OK(none);
  ZT_CHECK_EQ(none.value(), 0U);
  const Result<std::uint32_t> all = padding({0, 0});
  ZT_REQUIRE_OK(all);
  ZT_CHECK_EQ(all.value(), 2U);
  const Result<std::uint32_t> empty = padding({});
  ZT_REQUIRE_OK(empty);
  ZT_CHECK_EQ(empty.value(), 0U);
  const Result<std::uint32_t> counts = padding({0, 2, 255});  // any non-zero entry is a real token
  ZT_REQUIRE_OK(counts);
  ZT_CHECK_EQ(counts.value(), 1U);
  ZT_CHECK_ERR_MSG(padding({0, 1, 0, 1}), Errc::InvalidArgument, "left-padded");
  ZT_CHECK_ERR_MSG(padding({1, 0}), Errc::InvalidArgument, "left-padded");
}

ZT_TEST(ltx25_text, the_registers_replace_the_padding_and_move_nothing_else) {
  const std::uint32_t tokens = 8, dim = 3, count = 4;
  std::vector<float> features(static_cast<std::size_t>(tokens) * dim), registers(static_cast<std::size_t>(count) * dim);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t c = 0; c < dim; ++c) features[static_cast<std::size_t>(t) * dim + c] = static_cast<float>(t) + 0.25F * static_cast<float>(c);
  }
  for (std::uint32_t r = 0; r < count; ++r) {
    for (std::uint32_t c = 0; c < dim; ++c) registers[static_cast<std::size_t>(r) * dim + c] = 100.0F + static_cast<float>(r) + 0.5F * static_cast<float>(c);
  }
  const std::vector<std::uint8_t> mask = left_padded(tokens, 5);  // three padded rows first
  const Result<std::vector<float>> out = replace_padding_with_registers(tokens, dim, features, mask, registers);
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().size(), features.size());
  for (std::uint32_t i = 0; i < tokens; ++i) {
    for (std::uint32_t c = 0; c < dim; ++c) {
      // rows 0..4 are the real rows (features 3..7) in order; rows 5..7 are registers 5 % 4, 6 % 4, 7 % 4
      const float want = i < 5 ? features[static_cast<std::size_t>(3 + i) * dim + c] : registers[static_cast<std::size_t>(i % count) * dim + c];
      ZT_CHECK_EQ(out.value()[static_cast<std::size_t>(i) * dim + c], want);
    }
  }
  // a prompt of no padding is itself; a prompt of padding alone is the registers tiled
  const Result<std::vector<float>> whole = replace_padding_with_registers(tokens, dim, features, left_padded(tokens, tokens), registers);
  ZT_REQUIRE_OK(whole);
  ZT_CHECK(whole.value() == features);
  const Result<std::vector<float>> empty = replace_padding_with_registers(tokens, dim, features, left_padded(tokens, 0), registers);
  ZT_REQUIRE_OK(empty);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    for (std::uint32_t c = 0; c < dim; ++c) ZT_CHECK_EQ(empty.value()[static_cast<std::size_t>(i) * dim + c], registers[static_cast<std::size_t>(i % count) * dim + c]);
  }

  ZT_CHECK_ERR_MSG(replace_padding_with_registers(6, dim, std::vector<float>(18), left_padded(6, 3), registers), Errc::InvalidArgument, "multiple");
  ZT_CHECK_ERR_MSG(replace_padding_with_registers(tokens, dim, std::vector<float>(7), mask, registers), Errc::InvalidArgument, "feature values");
  ZT_CHECK_ERR_MSG(replace_padding_with_registers(tokens, dim, features, left_padded(7, 3), registers), Errc::InvalidArgument, "mask");
  ZT_CHECK_ERR_MSG(replace_padding_with_registers(tokens, dim, features, mask, std::vector<float>(7)), Errc::InvalidArgument, "register values");
  const std::vector<std::uint8_t> gap = {0, 1, 0, 1, 1, 1, 1, 1};
  ZT_CHECK_ERR_MSG(replace_padding_with_registers(tokens, dim, features, gap, registers), Errc::InvalidArgument, "left-padded");
  ZT_CHECK_ERR(replace_padding_with_registers(0, dim, {}, {}, registers), Errc::InvalidArgument);
}

// ====================================================================================================== the connector

namespace {

ConnectorDims small_connector(std::uint32_t layers = 3) {
  ConnectorDims d;
  d.dim = 32;
  d.heads = 2;
  d.head_dim = 16;
  d.ff_dim = 64;
  d.layers = layers;
  d.registers = 8;
  d.norm_eps = 1e-6F;
  d.rope_theta = 10000.0;
  d.rope_max_pos = 64;
  return d;
}

// Written out here again on purpose: the connector's own table must agree with it.
struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};
Shape shape_of(ConnectorLinear slot, const ConnectorDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case ConnectorLinear::Q:
    case ConnectorLinear::K:
    case ConnectorLinear::V: return {inner, d.dim};
    case ConnectorLinear::Out: return {d.dim, inner};
    case ConnectorLinear::Gate: return {d.heads, d.dim};
    case ConnectorLinear::FfIn: return {d.ff_dim, d.dim};
    case ConnectorLinear::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

class SyntheticConnector final : public ConnectorWeightSource {
 public:
  // Quantised layers rotate with `group` (the gate is plain, as in the files).
  SyntheticConnector(const ConnectorDims& d, std::uint32_t group, std::uint64_t seed) : dims(d) {
    Lcg rng(seed);
    linears.resize(d.layers);
    vectors.resize(d.layers);
    for (std::uint32_t b = 0; b < d.layers; ++b) {
      for (std::size_t i = 0; i < kConnectorLinearCount; ++i) {
        const auto slot = static_cast<ConnectorLinear>(i);
        const Shape s = shape_of(slot, d);
        linears[b][i] = make_layer(rng, s.out, s.in, true, slot == ConnectorLinear::Gate ? 0U : group);
      }
      for (std::size_t i = 0; i < kConnectorVectorCount; ++i) {
        vectors[b][i] = random_floats(rng, d.inner(), 0.2);
        for (float& v : vectors[b][i]) v += 1.0F;
      }
    }
    reg = random_floats(rng, static_cast<std::size_t>(d.registers) * d.dim, 1.0);
  }

  Result<LinearWeights> linear(std::uint32_t block, ConnectorLinear slot) override {
    if (block >= linears.size()) return make_error(Errc::NotFound, strf("no block %u", block));
    return linears[block][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> vector(std::uint32_t block, ConnectorVector slot) override {
    if (block >= vectors.size()) return make_error(Errc::NotFound, strf("no block %u", block));
    return vectors[block][static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> registers() override { return reg; }

  ConnectorDims dims;
  std::vector<std::array<LinearWeights, kConnectorLinearCount>> linears;
  std::vector<std::array<std::vector<float>, kConnectorVectorCount>> vectors;
  std::vector<float> reg;
};

// What the base source hands out with one thing edited, for the refusal tests.
class EditedConnector final : public ConnectorWeightSource {
 public:
  explicit EditedConnector(SyntheticConnector& base) : base_(base) {}
  std::function<void(std::uint32_t, ConnectorLinear, Result<LinearWeights>&)> edit_linear;
  std::function<void(std::uint32_t, ConnectorVector, Result<std::vector<float>>&)> edit_vector;
  std::function<void(Result<std::vector<float>>&)> edit_registers;

  Result<LinearWeights> linear(std::uint32_t block, ConnectorLinear slot) override {
    Result<LinearWeights> w = base_.linear(block, slot);
    if (edit_linear) edit_linear(block, slot, w);
    return w;
  }
  Result<std::vector<float>> vector(std::uint32_t block, ConnectorVector slot) override {
    Result<std::vector<float>> v = base_.vector(block, slot);
    if (edit_vector) edit_vector(block, slot, v);
    return v;
  }
  Result<std::vector<float>> registers() override {
    Result<std::vector<float>> r = base_.registers();
    if (edit_registers) edit_registers(r);
    return r;
  }

 private:
  SyntheticConnector& base_;
};

// The float64 connector: the engine's embeddings connector written out, every stage kept.
using StageMap = std::map<std::string, Vec>;

void rope_ref(const ConnectorDims& d, std::uint32_t tokens, Vec& cos, Vec& sin) {
  const std::size_t H = d.heads, half = d.head_dim / 2, n = d.inner() / 2;
  std::vector<double> grid(n);
  for (std::size_t j = 0; j < n; ++j) {
    const double t = n > 1 ? static_cast<double>(j) / static_cast<double>(n - 1) : 0.0;
    grid[j] = static_cast<double>(static_cast<float>(std::pow(d.rope_theta, t) * (3.141592653589793 / 2.0)));  // rounded once to float32
  }
  cos.assign(H * tokens * half, 0.0);
  sin.assign(H * tokens * half, 0.0);
  for (std::size_t tok = 0; tok < tokens; ++tok) {
    // The engine forms the angle in float32 and the highest frequency is theta * pi / 2 (15708 radians), so the angle's own float32
    // rounding is the largest term of a float64 table's difference: the angle is formed here the same way, and only the cosine and
    // the sine of that angle are taken in float64.
    const float fraction = static_cast<float>(tok) / static_cast<float>(d.rope_max_pos);
    const float scaled = fraction * 2.0F - 1.0F;
    for (std::size_t j = 0; j < n; ++j) {
      const double angle = static_cast<double>(static_cast<float>(grid[j]) * scaled);
      const std::size_t at = ((j / half) * tokens + tok) * half + j % half;
      cos[at] = std::cos(angle);
      sin[at] = std::sin(angle);
    }
  }
}

StageMap block_ref(SyntheticConnector& w, std::uint32_t index, const Vec& x, std::uint32_t tokens, const Vec& cos, const Vec& sin) {
  const ConnectorDims& d = w.dims;
  const std::size_t T = tokens, D = d.dim, H = d.heads, hd = d.head_dim, inner = H * hd;
  const double eps = static_cast<double>(d.norm_eps);
  const auto& L = w.linears[index];
  const auto& V = w.vectors[index];
  const auto layer = [&](ConnectorLinear slot) -> const LinearWeights& { return L[static_cast<std::size_t>(slot)]; };
  StageMap stages;

  const Vec n1 = rms_rows(x, T, D, eps);
  const Vec qp = linear_ref(n1, T, layer(ConnectorLinear::Q)), kp = linear_ref(n1, T, layer(ConnectorLinear::K)),
            vp = linear_ref(n1, T, layer(ConnectorLinear::V)), logits = linear_ref(n1, T, layer(ConnectorLinear::Gate));
  const auto weighted = [&](const Vec& v, const std::vector<float>& weight) {
    Vec y = rms_rows(v, T, inner, eps);
    for (std::size_t r = 0; r < T; ++r) {
      for (std::size_t c = 0; c < inner; ++c) y[r * inner + c] *= static_cast<double>(weight[c]);
    }
    return y;
  };
  Vec qn = weighted(qp, V[static_cast<std::size_t>(ConnectorVector::QNorm)]), kn = weighted(kp, V[static_cast<std::size_t>(ConnectorVector::KNorm)]);
  const auto rotate = [&](const Vec& v) {
    Vec y = v;
    for (std::size_t h = 0; h < H; ++h) {
      for (std::size_t tok = 0; tok < T; ++tok) {
        for (std::size_t i = 0; i < hd / 2; ++i) {
          const double c = cos[(h * T + tok) * (hd / 2) + i], s = sin[(h * T + tok) * (hd / 2) + i];
          const std::size_t base = tok * inner + h * hd;
          const double a = v[base + i], b = v[base + hd / 2 + i];
          y[base + i] = a * c - b * s;
          y[base + hd / 2 + i] = b * c + a * s;
        }
      }
    }
    return y;
  };
  qn = rotate(qn);
  kn = rotate(kn);

  Vec core(T * inner);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (std::size_t h = 0; h < H; ++h) {
    for (std::size_t tok = 0; tok < T; ++tok) {
      Vec row(T);
      double peak = -1e300;
      for (std::size_t u = 0; u < T; ++u) {
        double acc = 0.0;
        for (std::size_t i = 0; i < hd; ++i) acc += qn[tok * inner + h * hd + i] * kn[u * inner + h * hd + i];
        row[u] = acc * scale;
        peak = std::max(peak, row[u]);
      }
      double total = 0.0;
      for (double& e : row) total += (e = std::exp(e - peak));
      const double gate_scale = 2.0 / (1.0 + std::exp(-logits[tok * H + h]));
      for (std::size_t i = 0; i < hd; ++i) {
        double acc = 0.0;
        for (std::size_t u = 0; u < T; ++u) acc += row[u] / total * vp[u * inner + h * hd + i];
        core[tok * inner + h * hd + i] = acc * gate_scale;
      }
    }
  }
  const Vec a = linear_ref(core, T, layer(ConnectorLinear::Out));
  Vec mid = x;
  for (std::size_t i = 0; i < mid.size(); ++i) mid[i] += a[i];

  const Vec n2 = rms_rows(mid, T, D, eps);
  Vec hidden = linear_ref(n2, T, layer(ConnectorLinear::FfIn));
  for (double& v : hidden) v = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
  const Vec f = linear_ref(hidden, T, layer(ConnectorLinear::FfOut));
  Vec out = mid;
  for (std::size_t i = 0; i < out.size(); ++i) out[i] += f[i];
  stages["attn"] = a;
  stages["mid"] = mid;
  stages["ff"] = f;
  stages["out"] = out;
  return stages;
}

struct ChainRef {
  Vec registered;
  std::vector<StageMap> blocks;
  Vec final_out;
  Vec cos, sin;
};

ChainRef chain_ref(SyntheticConnector& w, std::uint32_t tokens, const std::vector<float>& features, const std::vector<std::uint8_t>& mask) {
  const ConnectorDims& d = w.dims;
  ChainRef ref;
  std::uint32_t real = 0;
  for (const std::uint8_t m : mask) real += m != 0 ? 1U : 0U;
  const std::uint32_t pad = tokens - real;
  ref.registered.resize(static_cast<std::size_t>(tokens) * d.dim);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    for (std::uint32_t c = 0; c < d.dim; ++c) {
      ref.registered[static_cast<std::size_t>(i) * d.dim + c] =
          i < real ? static_cast<double>(features[static_cast<std::size_t>(pad + i) * d.dim + c])
                   : static_cast<double>(w.reg[static_cast<std::size_t>(i % d.registers) * d.dim + c]);
    }
  }
  rope_ref(d, tokens, ref.cos, ref.sin);
  Vec x = ref.registered;
  for (std::uint32_t b = 0; b < d.layers; ++b) {
    ref.blocks.push_back(block_ref(w, b, x, tokens, ref.cos, ref.sin));
    x = ref.blocks.back().at("out");
  }
  ref.final_out = rms_rows(x, tokens, d.dim, static_cast<double>(d.norm_eps));
  return ref;
}

const std::vector<float>& stage_of(const ConnectorResult& r, const std::string& name) {
  for (const BlockStage& s : r.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the connector reported no stage '" + name + "'");
}

struct Prompt {
  std::uint32_t tokens;
  std::vector<float> features;
  std::vector<std::uint8_t> mask;
  ConnectorInputs inputs() const { return ConnectorInputs{tokens, features, mask, nullptr}; }
};

Prompt make_prompt(const ConnectorDims& d, std::uint32_t tokens, std::uint32_t valid, std::uint64_t seed) {
  Lcg rng(seed);
  Prompt p;
  p.tokens = tokens;
  p.features = random_floats(rng, static_cast<std::size_t>(tokens) * d.dim, 2.0);
  p.mask = left_padded(tokens, valid);
  return p;
}

// Runs the connector with capture and judges every stage against the float64 chain.
void connector_against_reference(DType activation, std::uint32_t group, double bound) {
  const ConnectorDims d = small_connector();
  SyntheticConnector weights(d, group, 41 + group);
  const Prompt prompt = make_prompt(d, 16, 6, 7);
  const ChainRef ref = chain_ref(weights, prompt.tokens, prompt.features, prompt.mask);

  host::Context ctx = mock_context();
  Result<Ltx25Connector> connector = Ltx25Connector::create(ctx, d, activation, weights);
  ZT_REQUIRE_OK(connector);
  ZT_CHECK(connector.value().activation() == activation);
  Result<ConnectorResult> run = connector.value().run(prompt.inputs(), true);
  ZT_REQUIRE_OK(run);
  const ConnectorResult& r = run.value();
  ZT_CHECK_EQ(r.real_tokens, 6U);
  ZT_CHECK_EQ(r.stages.size(), 1U + 4U * d.layers + 3U);
  ZT_CHECK(r.seconds >= r.block_load_seconds + r.block_run_seconds - 1e-9);

  check_stage("registered", stage_of(r, "registered"), ref.registered, activation == DType::F32 ? 0.0 : bound);
  for (std::uint32_t b = 0; b < d.layers; ++b) {
    for (const char* name : {"attn", "mid", "ff", "out"}) {
      check_stage(strf("block %u %s", b, name), stage_of(r, strf("b%u.%s", b, name)), ref.blocks[b].at(name), bound);
    }
  }
  check_stage("final", stage_of(r, "final"), ref.final_out, bound);
  ZT_CHECK(r.out == stage_of(r, "final"));
  check_stage("cos", stage_of(r, "cos"), ref.cos, 1e-6);
  check_stage("sin", stage_of(r, "sin"), ref.sin, 1e-6);
}

}  // namespace

ZT_TEST(ltx25_text, the_connector_matches_a_float64_reference_in_float32) { connector_against_reference(DType::F32, 0, 5e-6); }

ZT_TEST(ltx25_text, the_connector_matches_a_float64_reference_with_convrot_layers_in_float32) { connector_against_reference(DType::F32, 16, 5e-6); }

ZT_TEST(ltx25_text, the_connector_in_bfloat16_stays_close_to_the_reference) { connector_against_reference(DType::BF16, 0, 6e-2); }

ZT_TEST(ltx25_text, the_connector_in_bfloat16_with_convrot_layers_stays_close_to_the_reference) { connector_against_reference(DType::BF16, 16, 6e-2); }

ZT_TEST(ltx25_text, a_connector_runs_prompts_of_different_lengths_and_paddings_in_a_row) {
  const ConnectorDims d = small_connector(2);
  SyntheticConnector weights(d, 16, 5);
  host::Context ctx = mock_context();
  Result<Ltx25Connector> connector = Ltx25Connector::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(connector);
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> cases = {{16, 6}, {8, 8}, {24, 0}, {16, 15}, {16, 6}};
  for (const auto& [tokens, valid] : cases) {
    const Prompt prompt = make_prompt(d, tokens, valid, 100 + tokens + valid);
    const ChainRef ref = chain_ref(weights, tokens, prompt.features, prompt.mask);
    Result<ConnectorResult> run = connector.value().run(prompt.inputs(), false);
    ZT_REQUIRE_OK(run);
    ZT_CHECK(run.value().stages.empty());  // no capture: nothing is read back but the output
    check_stage(strf("%u tokens, %u valid", tokens, valid), run.value().out, ref.final_out, 5e-6);
  }
}

ZT_TEST(ltx25_text, a_forced_block_input_replaces_the_previous_blocks_output) {
  const ConnectorDims d = small_connector();
  SyntheticConnector weights(d, 16, 17);
  const Prompt prompt = make_prompt(d, 16, 9, 3);
  const ChainRef ref = chain_ref(weights, prompt.tokens, prompt.features, prompt.mask);

  // block 0 starts from the registered sequence, blocks 1 and 2 from sequences of their own that the chain never produced
  Lcg rng(23);
  const std::size_t n = static_cast<std::size_t>(prompt.tokens) * d.dim;
  std::vector<float> registered(n);
  for (std::size_t i = 0; i < n; ++i) registered[i] = static_cast<float>(ref.registered[i]);
  std::vector<std::vector<float>> forced = {registered, random_floats(rng, n, 3.0), random_floats(rng, n, 3.0)};
  ConnectorInputs inputs = prompt.inputs();
  inputs.forced_inputs = &forced;

  host::Context ctx = mock_context();
  Result<Ltx25Connector> connector = Ltx25Connector::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(connector);
  Result<ConnectorResult> run = connector.value().run(inputs, true);
  ZT_REQUIRE_OK(run);
  for (std::uint32_t b = 0; b < d.layers; ++b) {
    const StageMap want = block_ref(weights, b, widen(forced[b]), prompt.tokens, ref.cos, ref.sin);
    for (const char* name : {"attn", "mid", "ff", "out"}) {
      check_stage(strf("forced block %u %s", b, name), stage_of(run.value(), strf("b%u.%s", b, name)), want.at(name), 5e-6);
    }
  }
  // the output is the last block's, not the chain's
  const Vec last = rms_rows(block_ref(weights, 2, widen(forced[2]), prompt.tokens, ref.cos, ref.sin).at("out"), prompt.tokens, d.dim, 1e-6);
  check_stage("forced final", run.value().out, last, 5e-6);

  std::vector<std::vector<float>> short_list(forced.begin(), forced.begin() + 2);
  inputs.forced_inputs = &short_list;
  ZT_CHECK_ERR_MSG(connector.value().run(inputs, false), Errc::InvalidArgument, "forced block inputs");
  std::vector<std::vector<float>> wrong_size = forced;
  wrong_size[1].pop_back();
  inputs.forced_inputs = &wrong_size;
  ZT_CHECK_ERR_MSG(connector.value().run(inputs, false), Errc::InvalidArgument, "forced input 1");
}

ZT_TEST(ltx25_text, the_connector_refuses_what_it_cannot_run) {
  const ConnectorDims d = small_connector();
  SyntheticConnector weights(d, 16, 29);
  host::Context ctx = mock_context();

  ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, d, DType::F16, weights), Errc::Unsupported, "F32 or BF16");
  ConnectorDims zero = d;
  zero.heads = 0;
  ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, zero, DType::F32, weights), Errc::InvalidArgument, "non-zero");
  ConnectorDims odd = d;
  odd.head_dim = 15;
  ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, odd, DType::F32, weights), Errc::InvalidArgument, "even");
  ConnectorDims bad_theta = d;
  bad_theta.rope_theta = 1.0;
  ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, bad_theta, DType::F32, weights), Errc::InvalidArgument, "theta");

  {
    EditedConnector short_registers(weights);
    short_registers.edit_registers = [](Result<std::vector<float>>& r) { r.value().pop_back(); };
    ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, d, DType::F32, short_registers), Errc::InvalidArgument, "registers");
    EditedConnector no_registers(weights);
    no_registers.edit_registers = [](Result<std::vector<float>>& r) { r = make_error(Errc::NotFound, "no such tensor 'learnable_registers'"); };
    ZT_CHECK_ERR_MSG(Ltx25Connector::create(ctx, d, DType::F32, no_registers), Errc::NotFound, "learnable_registers");
  }

  Result<Ltx25Connector> connector = Ltx25Connector::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(connector);
  const Prompt prompt = make_prompt(d, 16, 6, 7);
  ZT_CHECK_OK(connector.value().run(prompt.inputs(), false));

  ConnectorInputs bad = prompt.inputs();
  bad.tokens = 12;
  bad.features = std::span<const float>(prompt.features.data(), static_cast<std::size_t>(12) * d.dim);
  bad.mask = std::span<const std::uint8_t>(prompt.mask.data(), 12);
  ZT_CHECK_ERR_MSG(connector.value().run(bad, false), Errc::InvalidArgument, "multiple");
  bad = prompt.inputs();
  bad.tokens = 0;
  ZT_CHECK_ERR(connector.value().run(bad, false), Errc::InvalidArgument);
  bad = prompt.inputs();
  bad.tokens = 8192;
  ZT_CHECK_ERR_MSG(connector.value().run(bad, false), Errc::InvalidArgument, "takes 1 to 4096");
  bad = prompt.inputs();
  bad.features = std::span<const float>(prompt.features.data(), prompt.features.size() - 1);
  ZT_CHECK_ERR_MSG(connector.value().run(bad, false), Errc::InvalidArgument, "feature values");
  bad = prompt.inputs();
  bad.mask = std::span<const std::uint8_t>(prompt.mask.data(), prompt.mask.size() - 1);
  ZT_CHECK_ERR_MSG(connector.value().run(bad, false), Errc::InvalidArgument, "mask");
  std::vector<std::uint8_t> right_padded(prompt.mask.rbegin(), prompt.mask.rend());
  bad = prompt.inputs();
  bad.mask = right_padded;
  ZT_CHECK_ERR_MSG(connector.value().run(bad, false), Errc::InvalidArgument, "left-padded");
  // refused runs leave the connector usable
  ZT_CHECK_OK(connector.value().run(prompt.inputs(), false));

  // a layer of the wrong shape, a vector of the wrong length and a source that fails are each reported with the block and the layer
  {
    EditedConnector edited(weights);
    edited.edit_linear = [](std::uint32_t block, ConnectorLinear slot, Result<LinearWeights>& w) {
      Lcg local(1);
      if (block == 1 && slot == ConnectorLinear::K) w = make_layer(local, 16, 32, true);  // 16 rows instead of 32
    };
    Result<Ltx25Connector> c = Ltx25Connector::create(ctx, d, DType::F32, edited);
    ZT_REQUIRE_OK(c);
    ZT_CHECK_ERR_MSG(c.value().run(prompt.inputs(), false), Errc::InvalidArgument, "attn1.to_k");
  }
  {
    EditedConnector edited(weights);
    edited.edit_vector = [](std::uint32_t block, ConnectorVector slot, Result<std::vector<float>>& v) {
      if (block == 2 && slot == ConnectorVector::QNorm) v.value().pop_back();
    };
    Result<Ltx25Connector> c = Ltx25Connector::create(ctx, d, DType::F32, edited);
    ZT_REQUIRE_OK(c);
    ZT_CHECK_ERR_MSG(c.value().run(prompt.inputs(), false), Errc::InvalidArgument, "block 2 vector 'attn1.q_norm.weight'");
  }
  {
    EditedConnector edited(weights);
    edited.edit_linear = [](std::uint32_t block, ConnectorLinear slot, Result<LinearWeights>& w) {
      if (block == 0 && slot == ConnectorLinear::FfOut) w = make_error(Errc::NotFound, "the checkpoint has no tensor 'ff.net.2.weight'");
    };
    Result<Ltx25Connector> c = Ltx25Connector::create(ctx, d, DType::F32, edited);
    ZT_REQUIRE_OK(c);
    ZT_CHECK_ERR_MSG(c.value().run(prompt.inputs(), false), Errc::NotFound, "block 0 layer 'ff.net.2'");
  }
}

ZT_TEST(ltx25_text, the_family_dimensions_are_the_models) {
  const ConnectorDims video = video_connector_dims(), audio = audio_connector_dims();
  ZT_CHECK_EQ(video.dim, 4096U);
  ZT_CHECK_EQ(video.heads * video.head_dim, 4096U);
  ZT_CHECK_EQ(video.head_dim, 128U);
  ZT_CHECK_EQ(video.ff_dim, 16384U);
  ZT_CHECK_EQ(audio.dim, 2048U);
  ZT_CHECK_EQ(audio.heads * audio.head_dim, 2048U);
  ZT_CHECK_EQ(audio.head_dim, 64U);
  ZT_CHECK_EQ(audio.ff_dim, 8192U);
  for (const ConnectorDims& d : {video, audio}) {
    ZT_CHECK_EQ(d.layers, 8U);
    ZT_CHECK_EQ(d.registers, 128U);
    ZT_CHECK_EQ(d.rope_max_pos, 4096U);
    ZT_CHECK_EQ(d.rope_theta, 10000.0);
    ZT_CHECK_EQ(d.norm_eps, 1e-6F);
  }
  const ProjectionDims pv = video_projection_dims(), pa = audio_projection_dims();
  ZT_CHECK_EQ(pv.source_dim, 3840U);
  ZT_CHECK_EQ(pv.layers, 49U);
  ZT_CHECK_EQ(pv.flat(), 188160U);
  ZT_CHECK_EQ(pv.out_dim, 4096U);
  ZT_CHECK_EQ(pa.out_dim, 2048U);
  ZT_CHECK_EQ(pa.flat(), 188160U);
  ZT_CHECK_EQ(pv.out_dim, video.dim);  // the projection of a stream feeds that stream's connector
  ZT_CHECK_EQ(pa.out_dim, audio.dim);
}

// ======================================================================================== the checkpoint readers

namespace {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 4);
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}
std::vector<std::uint8_t> bf16_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_bf16(v[i]);
    std::memcpy(out.data() + 2 * i, &h, 2);
  }
  return out;
}
std::vector<std::uint8_t> i8_bytes(const std::vector<int>& v) {
  std::vector<std::uint8_t> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v[i]));
  return out;
}
std::vector<std::uint8_t> text_bytes(const std::string& s) { return std::vector<std::uint8_t>(s.begin(), s.end()); }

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

const char* const kRecord16 = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 16})";

// A quantised layer [4, 16] under `key` (no ".weight"), with a bias.
std::vector<TensorSpec> quantised_layer(const std::string& key, float bias_base) {
  std::vector<int> q(64);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int>(i % 11) - 5;
  return {
      {key + ".weight", "I8", {4, 16}, i8_bytes(q)},
      {key + ".weight_scale", "F32", {4, 1}, f32_bytes({0.5F, 0.25F, 2.0F, 0.125F})},
      {key + ".comfy_quant", "U8", {std::strlen(kRecord16)}, text_bytes(kRecord16)},
      {key + ".bias", "BF16", {4}, bf16_bytes({bias_base, bias_base + 1.0F, bias_base + 2.0F, bias_base + 3.0F})},
  };
}

}  // namespace

ZT_TEST(ltx25_text, the_connector_source_reads_each_streams_names) {
  const std::string video = "model.diffusion_model.video_embeddings_connector.", audio = "model.diffusion_model.audio_embeddings_connector.";
  std::vector<TensorSpec> tensors;
  const auto add = [&](const std::vector<TensorSpec>& more) { tensors.insert(tensors.end(), more.begin(), more.end()); };
  add(quantised_layer(video + "transformer_1d_blocks.2.attn1.to_q", 1.0F));
  add(quantised_layer(audio + "transformer_1d_blocks.2.attn1.to_q", 7.0F));
  add(quantised_layer(video + "transformer_1d_blocks.5.ff.net.2", 20.0F));
  tensors.push_back({video + "transformer_1d_blocks.2.attn1.to_gate_logits.weight", "BF16", {2, 16}, bf16_bytes(std::vector<float>(32, 0.25F))});
  tensors.push_back({video + "transformer_1d_blocks.2.attn1.to_gate_logits.bias", "BF16", {2}, bf16_bytes({0.5F, -0.5F})});
  tensors.push_back({video + "transformer_1d_blocks.2.attn1.q_norm.weight", "BF16", {4}, bf16_bytes({1.0F, 2.0F, 3.0F, 4.0F})});
  tensors.push_back({audio + "transformer_1d_blocks.2.attn1.q_norm.weight", "BF16", {4}, bf16_bytes({1.5F, 2.5F, 3.5F, 4.5F})});
  tensors.push_back({video + "transformer_1d_blocks.2.attn1.k_norm.weight", "F32", {4}, f32_bytes({5.0F, 6.0F, 7.0F, 8.0F})});
  tensors.push_back({video + "learnable_registers", "BF16", {2, 3}, bf16_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F})});
  tensors.push_back({audio + "learnable_registers", "BF16", {1, 3}, bf16_bytes({-1.0F, -2.0F, -3.0F})});
  const std::filesystem::path path = write_safetensors("connector_source.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  CheckpointConnectorSource video_source(file.value(), Stream::Video), audio_source(file.value(), Stream::Audio);
  Result<LinearWeights> vq = video_source.linear(2, ConnectorLinear::Q), aq = audio_source.linear(2, ConnectorLinear::Q);
  ZT_REQUIRE_OK(vq);
  ZT_REQUIRE_OK(aq);
  ZT_CHECK_EQ(vq.value().out_features, 4U);
  ZT_CHECK_EQ(vq.value().in_features, 16U);
  ZT_CHECK_EQ(vq.value().rotation_group, 16U);
  ZT_REQUIRE_EQ(vq.value().weight.size(), 64U);
  const float scales[4] = {0.5F, 0.25F, 2.0F, 0.125F};
  for (std::size_t r = 0; r < 4; ++r) {
    for (std::size_t c = 0; c < 16; ++c) {
      const float want = static_cast<float>(static_cast<int>((r * 16 + c) % 11) - 5) * scales[r];
      if (vq.value().weight[r * 16 + c] != want) ZT_CHECK_EQ(vq.value().weight[r * 16 + c], want);
    }
  }
  ZT_REQUIRE_EQ(vq.value().bias.size(), 4U);
  ZT_CHECK_EQ(vq.value().bias[0], 1.0F);  // the video stream's own, not the audio stream's 7
  ZT_CHECK_EQ(aq.value().bias[0], 7.0F);
  Result<LinearWeights> ff = video_source.linear(5, ConnectorLinear::FfOut);
  ZT_REQUIRE_OK(ff);
  ZT_CHECK_EQ(ff.value().bias[3], 23.0F);

  Result<LinearWeights> gate = video_source.linear(2, ConnectorLinear::Gate);
  ZT_REQUIRE_OK(gate);
  ZT_CHECK_EQ(gate.value().rotation_group, 0U);
  ZT_CHECK_EQ(gate.value().out_features, 2U);
  ZT_CHECK_EQ(gate.value().bias[1], -0.5F);

  Result<std::vector<float>> qn = video_source.vector(2, ConnectorVector::QNorm), kn = video_source.vector(2, ConnectorVector::KNorm),
                             aqn = audio_source.vector(2, ConnectorVector::QNorm);
  ZT_REQUIRE_OK(qn);
  ZT_REQUIRE_OK(kn);
  ZT_REQUIRE_OK(aqn);
  ZT_CHECK_EQ(qn.value()[3], 4.0F);
  ZT_CHECK_EQ(kn.value()[0], 5.0F);
  ZT_CHECK_EQ(aqn.value()[3], 4.5F);

  Result<std::vector<float>> vr = video_source.registers(), ar = audio_source.registers();
  ZT_REQUIRE_OK(vr);
  ZT_REQUIRE_OK(ar);
  ZT_CHECK_EQ(vr.value().size(), 6U);
  ZT_CHECK_EQ(vr.value()[5], 6.0F);
  ZT_CHECK_EQ(ar.value().size(), 3U);
  ZT_CHECK_EQ(ar.value()[2], -3.0F);

  // what is not there is named
  ZT_CHECK_ERR_MSG(video_source.linear(3, ConnectorLinear::Q), Errc::NotFound, "transformer_1d_blocks.3.attn1.to_q");
  ZT_CHECK_ERR_MSG(audio_source.linear(5, ConnectorLinear::FfOut), Errc::NotFound, "audio_embeddings_connector");
  ZT_CHECK_ERR_MSG(audio_source.vector(2, ConnectorVector::KNorm), Errc::NotFound, "attn1.k_norm.weight");
}

ZT_TEST(ltx25_text, the_projection_layer_is_read_from_the_projection_file) {
  std::vector<TensorSpec> tensors;
  tensors.push_back({"text_embedding_projection.video_aggregate_embed.weight", "BF16", {4, 6}, bf16_bytes(std::vector<float>(24, 0.5F))});
  tensors.push_back({"text_embedding_projection.video_aggregate_embed.bias", "BF16", {4}, bf16_bytes({1.0F, 2.0F, 3.0F, 4.0F})});
  const std::filesystem::path path = write_safetensors("projection_source.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const Result<LinearWeights> video = read_projection_layer(file.value(), Stream::Video);
  ZT_REQUIRE_OK(video);
  ZT_CHECK_EQ(video.value().out_features, 4U);
  ZT_CHECK_EQ(video.value().in_features, 6U);
  ZT_CHECK_EQ(video.value().rotation_group, 0U);
  ZT_REQUIRE_EQ(video.value().weight.size(), 24U);
  ZT_CHECK_EQ(video.value().weight[23], 0.5F);
  ZT_REQUIRE_EQ(video.value().bias.size(), 4U);
  ZT_CHECK_EQ(video.value().bias[2], 3.0F);
  ZT_CHECK_ERR_MSG(read_projection_layer(file.value(), Stream::Audio), Errc::NotFound, "audio_aggregate_embed");
}

// ============================================================================ the projection made from its file

ZT_TEST(ltx25_text, a_projection_made_from_its_file_projects_as_the_one_made_from_decoded_floats) {
  const ProjectionDims d = small_projection();
  const std::uint32_t tokens = 9;
  Lcg rng(23);
  const std::uint32_t flat = d.flat();
  const std::string video = "text_embedding_projection.video_aggregate_embed", audio = "text_embedding_projection.audio_aggregate_embed";
  const std::vector<float> video_weight = random_floats(rng, static_cast<std::size_t>(d.out_dim) * flat, 0.2);
  const std::vector<float> audio_weight = random_floats(rng, static_cast<std::size_t>(d.out_dim) * flat, 0.2);
  const std::vector<float> bias = random_floats(rng, d.out_dim, 0.2);
  // the video layer is stored in bfloat16 as the model file stores it, the audio layer in float32: each activation type meets a layer
  // that is stored as it is (the bytes go up from the mapping) and a layer that is not (decoded, rounded once, then up)
  std::vector<TensorSpec> tensors;
  tensors.push_back({video + ".weight", "BF16", {d.out_dim, flat}, bf16_bytes(video_weight)});
  tensors.push_back({video + ".bias", "BF16", {d.out_dim}, bf16_bytes(bias)});
  tensors.push_back({audio + ".weight", "F32", {d.out_dim, flat}, f32_bytes(audio_weight)});
  tensors.push_back({audio + ".bias", "F32", {d.out_dim}, f32_bytes(bias)});
  const std::filesystem::path path = write_safetensors("projection_from_file.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  // a layer stored in the activation type is not copied: the encoded layer is a view into the file
  const Result<EncodedLinear> as_stored = read_linear_encoded(file.value(), video, DType::BF16);
  ZT_REQUIRE_OK(as_stored);
  ZT_CHECK(as_stored.value().weight == nullptr);
  ZT_CHECK_EQ(as_stored.value().mapped.size(), static_cast<std::size_t>(d.out_dim) * flat * 2);
  ZT_CHECK_EQ(as_stored.value().weight_data().size(), as_stored.value().mapped.size());
  const Result<EncodedLinear> converted = read_linear_encoded(file.value(), video, DType::F32);
  ZT_REQUIRE_OK(converted);
  ZT_CHECK(converted.value().weight != nullptr);
  ZT_CHECK_EQ(converted.value().weight_data().size(), static_cast<std::size_t>(d.out_dim) * flat * 4);

  const std::vector<float> hidden = make_hidden(d, tokens, 29);
  const std::vector<std::uint8_t> mask = left_padded(tokens, 5);
  host::Context ctx = mock_context();
  for (const Stream stream : {Stream::Video, Stream::Audio}) {
    for (const DType activation : {DType::F32, DType::BF16}) {
      const std::string what = strf("%s stream, %s activations", stream == Stream::Video ? "video" : "audio", dtype_name(activation));
      Result<LinearWeights> floats = read_projection_layer(file.value(), stream);
      ZT_REQUIRE_OK(floats);
      Result<Ltx25TextProjection> from_floats = Ltx25TextProjection::create(ctx, d, activation, floats.value());
      Result<Ltx25TextProjection> from_file = Ltx25TextProjection::create(ctx, d, activation, file.value(), stream);
      ZT_REQUIRE_OK(from_floats);
      ZT_REQUIRE_OK(from_file);
      Result<ProjectionResult> a = from_floats.value().run(tokens, hidden, mask);
      Result<ProjectionResult> b = from_file.value().run(tokens, hidden, mask);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      if (a.value().features != b.value().features) zt::record_failure(__FILE__, __LINE__, what + ": the two projections differ");
    }
  }

  // what the file lacks, and what does not fit, is refused before anything is uploaded
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::F16, file.value(), Stream::Video), Errc::Unsupported, "F32 or BF16");
  ProjectionDims wide = d;
  wide.out_dim += 1;
  ZT_CHECK_ERR(Ltx25TextProjection::create(ctx, wide, DType::F32, file.value(), Stream::Video), Errc::InvalidArgument);
  std::vector<TensorSpec> bare;
  bare.push_back({video + ".weight", "BF16", {d.out_dim, flat}, bf16_bytes(video_weight)});
  Result<SafetensorsFile> no_bias = SafetensorsFile::open(write_safetensors("projection_without_bias.safetensors", bare));
  ZT_REQUIRE_OK(no_bias);
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::BF16, no_bias.value(), Stream::Video), Errc::InvalidArgument, "bias");
  ZT_CHECK_ERR_MSG(Ltx25TextProjection::create(ctx, d, DType::BF16, no_bias.value(), Stream::Audio), Errc::NotFound, "audio_aggregate_embed");
}

ZT_TEST(ltx25_text, the_normalisation_of_many_tokens_is_the_normalisation_of_each_token_alone) {
  // Enough values (4.5 million) that the tokens are spread over several threads: the result must not depend on how they are divided.
  ProjectionDims d;
  d.source_dim = 384;
  d.layers = 49;
  d.out_dim = 64;
  const std::uint32_t tokens = 240;
  const std::vector<float> hidden = make_hidden(d, tokens, 61);
  const std::vector<std::uint8_t> mask = left_padded(tokens, 200);
  const Result<NormalisedStates> all = normalise_hidden_states(d, tokens, hidden, mask);
  ZT_REQUIRE_OK(all);
  const std::size_t flat = d.flat();
  ZT_REQUIRE_EQ(all.value().rows.size(), static_cast<std::size_t>(tokens) * flat);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::span<const float> row(hidden.data() + static_cast<std::size_t>(t) * flat, flat);
    const std::vector<std::uint8_t> one(1, mask[t]);
    const Result<NormalisedStates> alone = normalise_hidden_states(d, 1, row, one);
    ZT_REQUIRE_OK(alone);
    const bool same_rows = std::memcmp(alone.value().rows.data(), all.value().rows.data() + static_cast<std::size_t>(t) * flat, flat * sizeof(float)) == 0;
    const bool same_factors = std::memcmp(alone.value().inv_rms.data(), all.value().inv_rms.data() + static_cast<std::size_t>(t) * d.layers,
                                          d.layers * sizeof(float)) == 0;
    if (!same_rows || !same_factors) zt::record_failure(__FILE__, __LINE__, strf("token %u is normalised differently inside the prompt", t));
  }
}

// ======================================================================================= one resident connector block

namespace {

// A connector checkpoint of `d.layers` blocks written here, for the video stream: the six large layers of each block are int8 ConvRot layers
// (group 16), the gate is stored in bfloat16, the norm weights in float32 and the registers in bfloat16, as the model file stores them.
std::vector<TensorSpec> connector_checkpoint(const ConnectorDims& d, std::uint64_t seed) {
  Lcg rng(seed);
  const std::string prefix = "model.diffusion_model.video_embeddings_connector.";
  std::vector<TensorSpec> tensors;
  for (std::uint32_t b = 0; b < d.layers; ++b) {
    const std::string block = prefix + "transformer_1d_blocks." + std::to_string(b) + ".";
    for (std::size_t i = 0; i < kConnectorLinearCount; ++i) {
      const auto slot = static_cast<ConnectorLinear>(i);
      const Shape want = shape_of(slot, d);
      const std::string key = block + connector_linear_name(slot);
      const std::vector<float> bias = random_floats(rng, want.out, 0.1);
      if (slot == ConnectorLinear::Gate) {
        tensors.push_back({key + ".weight", "BF16", {want.out, want.in}, bf16_bytes(random_floats(rng, static_cast<std::size_t>(want.out) * want.in, 0.3))});
        tensors.push_back({key + ".bias", "BF16", {want.out}, bf16_bytes(bias)});
        continue;
      }
      std::vector<int> q(static_cast<std::size_t>(want.out) * want.in);
      for (int& v : q) v = static_cast<int>(rng.next() * 12.0);
      std::vector<float> scales(want.out);
      for (float& scale : scales) scale = static_cast<float>(0.01 * (2.0 + rng.next()));
      tensors.push_back({key + ".weight", "I8", {want.out, want.in}, i8_bytes(q)});
      tensors.push_back({key + ".weight_scale", "F32", {want.out, 1}, f32_bytes(scales)});
      tensors.push_back({key + ".comfy_quant", "U8", {std::strlen(kRecord16)}, text_bytes(kRecord16)});
      tensors.push_back({key + ".bias", "BF16", {want.out}, bf16_bytes(bias)});
    }
    for (std::size_t i = 0; i < kConnectorVectorCount; ++i) {
      std::vector<float> weight = random_floats(rng, d.inner(), 0.2);
      for (float& v : weight) v += 1.0F;
      tensors.push_back({block + connector_vector_name(static_cast<ConnectorVector>(i)), "F32", {d.inner()}, f32_bytes(weight)});
    }
  }
  tensors.push_back({prefix + "learnable_registers", "BF16", {d.registers, d.dim}, bf16_bytes(random_floats(rng, static_cast<std::size_t>(d.registers) * d.dim, 1.0))});
  return tensors;
}

ConnectorDims checkpoint_connector(std::uint32_t layers) {
  ConnectorDims d = small_connector(layers);
  d.dim = 16;  // every int8 layer takes 16 or 32 inputs: whole groups of the checkpoint's ConvRot group 16
  d.heads = 2;
  d.head_dim = 8;
  d.ff_dim = 32;
  return d;
}

BlockOptions with_residency(BlockOptions::Residency residency, BlockOptions::WeightDecode decode = BlockOptions::WeightDecode::Auto) {
  BlockOptions o;
  o.residency = residency;
  o.weight_decode = decode;
  return o;
}

// Every stage and the output of two runs are the same bits.
void check_same_run(const std::string& what, const ConnectorResult& a, const ConnectorResult& b) {
  if (a.out != b.out) zt::record_failure(__FILE__, __LINE__, what + ": the outputs differ");
  if (a.stages.size() != b.stages.size()) {
    zt::record_failure(__FILE__, __LINE__, strf("%s: %zu stages against %zu", what.c_str(), a.stages.size(), b.stages.size()));
    return;
  }
  for (std::size_t i = 0; i < a.stages.size(); ++i) {
    if (a.stages[i].name != b.stages[i].name || a.stages[i].values != b.stages[i].values) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: stage '%s' differs", what.c_str(), a.stages[i].name.c_str()));
    }
  }
}

}  // namespace

ZT_TEST(ltx25_text, one_resident_connector_block_gives_the_bits_of_a_block_made_for_each_use) {
  using Residency = BlockOptions::Residency;
  const ConnectorDims d = small_connector(4);
  const std::uint64_t per_block = kConnectorLinearCount;
  for (const DType activation : {DType::F32, DType::BF16}) {
    for (const std::uint32_t group : {0U, 16U}) {
      SyntheticConnector weights(d, group, 77 + group);
      const Prompt prompt = make_prompt(d, 16, 6, 3);
      host::Context ctx = mock_context();
      Result<Ltx25Connector> fresh = Ltx25Connector::create(ctx, d, activation, weights, with_residency(Residency::Recreate));
      Result<Ltx25Connector> resident = Ltx25Connector::create(ctx, d, activation, weights, with_residency(Residency::Resident));
      ZT_REQUIRE_OK(fresh);
      ZT_REQUIRE_OK(resident);
      const std::string what = strf("%s, group %u", dtype_name(activation), group);

      Result<ConnectorResult> a = fresh.value().run(prompt.inputs(), true);
      Result<ConnectorResult> b = resident.value().run(prompt.inputs(), true);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      check_same_run(what, a.value(), b.value());
      // a block made for each use has nothing to count; the resident one reloaded every block after the first (this source holds decoded
      // values, so on the host)
      ZT_CHECK_EQ(fresh.value().weight_decode_counts().host_layers + fresh.value().weight_decode_counts().device_layers, 0U);
      ZT_CHECK_EQ(resident.value().weight_decode_counts().device_layers, 0U);
      ZT_CHECK_EQ(resident.value().weight_decode_counts().host_layers, per_block * (d.layers - 1));

      // the second run starts from the block the first left behind: every block is reloaded, the first as well, and nothing is stale
      Result<ConnectorResult> again = resident.value().run(prompt.inputs(), true);
      ZT_REQUIRE_OK(again);
      check_same_run(what + " (second run)", a.value(), again.value());
      ZT_CHECK_EQ(resident.value().weight_decode_counts().host_layers, per_block * (d.layers - 1) + per_block * d.layers);

      // a different prompt through the same resident block still agrees with a fresh one
      const Prompt other = make_prompt(d, 24, 10, 9);
      Result<ConnectorResult> c = fresh.value().run(other.inputs(), true);
      Result<ConnectorResult> e = resident.value().run(other.inputs(), true);
      ZT_REQUIRE_OK(c);
      ZT_REQUIRE_OK(e);
      check_same_run(what + " (another prompt)", c.value(), e.value());
    }
  }
}

ZT_TEST(ltx25_text, a_connector_checkpoints_int8_layers_are_decoded_on_the_device_to_the_bits_of_the_host_decode) {
  using Residency = BlockOptions::Residency;
  using Decode = BlockOptions::WeightDecode;
  const ConnectorDims d = checkpoint_connector(3);
  const std::filesystem::path path = write_safetensors("connector_resident.safetensors", connector_checkpoint(d, 5));
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const Prompt prompt = make_prompt(d, 16, 6, 11);
  const Prompt other = make_prompt(d, 8, 8, 12);

  for (const DType activation : {DType::F32, DType::BF16}) {
    const std::string what = dtype_name(activation);
    CheckpointConnectorSource reference_source(file.value(), Stream::Video), device_source(file.value(), Stream::Video),
        host_source(file.value(), Stream::Video);
    host::Context ctx = mock_context();
    // the reference: a block made for each use, the layers decoded on the host to float32 and rounded once, as the connector always did
    Result<Ltx25Connector> reference = Ltx25Connector::create(ctx, d, activation, reference_source, with_residency(Residency::Recreate, Decode::Host));
    Result<Ltx25Connector> on_device = Ltx25Connector::create(ctx, d, activation, device_source, with_residency(Residency::Resident, Decode::Auto));
    Result<Ltx25Connector> on_host = Ltx25Connector::create(ctx, d, activation, host_source, with_residency(Residency::Resident, Decode::Host));
    ZT_REQUIRE_OK(reference);
    ZT_REQUIRE_OK(on_device);
    ZT_REQUIRE_OK(on_host);

    for (const Prompt* p : {&prompt, &other}) {
      Result<ConnectorResult> want = reference.value().run(p->inputs(), true);
      Result<ConnectorResult> device = on_device.value().run(p->inputs(), true);
      Result<ConnectorResult> host = on_host.value().run(p->inputs(), true);
      ZT_REQUIRE_OK(want);
      ZT_REQUIRE_OK(device);
      ZT_REQUIRE_OK(host);
      check_same_run(what + ": the device decode", want.value(), device.value());
      check_same_run(what + ": the host decode of a resident block", want.value(), host.value());
    }

    // the six int8 layers of every reloaded block went up as the checkpoint stores them; the gate (bfloat16 in the file) is a host layer. Two
    // runs: the first reloaded blocks 1 and 2, the second all three.
    const std::uint64_t reloads = (d.layers - 1) + d.layers;
    ZT_CHECK_EQ(on_device.value().weight_decode_counts().device_layers, 6U * reloads);
    ZT_CHECK_EQ(on_device.value().weight_decode_counts().host_layers, 1U * reloads);
    ZT_CHECK_EQ(on_host.value().weight_decode_counts().device_layers, 0U);
    ZT_CHECK_EQ(on_host.value().weight_decode_counts().host_layers, 7U * reloads);
  }
}

ZT_TEST(ltx25_text, a_connector_source_that_names_its_pages_in_advance_changes_no_value) {
  const ConnectorDims d = checkpoint_connector(2);
  const std::filesystem::path path = write_safetensors("connector_hinted.safetensors", connector_checkpoint(d, 7));
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const Prompt prompt = make_prompt(d, 16, 9, 21);
  CheckpointConnectorSource plain(file.value(), Stream::Video), hinted(file.value(), Stream::Video);
  hinted.will_need();
  hinted.will_need();  // again: the source queues the same ranges again and nothing else changes
  host::Context ctx = mock_context();
  Result<Ltx25Connector> a = Ltx25Connector::create(ctx, d, DType::BF16, plain);
  Result<Ltx25Connector> b = Ltx25Connector::create(ctx, d, DType::BF16, hinted);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  Result<ConnectorResult> x = a.value().run(prompt.inputs(), true);
  Result<ConnectorResult> y = b.value().run(prompt.inputs(), true);
  ZT_REQUIRE_OK(x);
  ZT_REQUIRE_OK(y);
  check_same_run("hinted source", x.value(), y.value());
  // a source with nothing to hint (decoded values) accepts the hint and does nothing
  SyntheticConnector synthetic(small_connector(), 0, 3);
  synthetic.will_need();
}
