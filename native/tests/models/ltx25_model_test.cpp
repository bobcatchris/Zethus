// The LTX 2.5 video transformer as a whole, with no checkpoint: the conditioning formulas against float64 definitions written
// in this file, and the model runner (input projection, conditioning, the blocks in turn, output head) with synthetic weights
// on the mock backend plugin, every stage against an independent float64 computation or against the blocks composed by hand.
// The same forward on the real checkpoint against the engine's golden tensors is ltx25_transformer_golden_test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_conditioning.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_sampler.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/json.hpp"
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

Vec widen(std::span<const float> v) { return Vec(v.begin(), v.end()); }

double rel_l2(std::span<const float> got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// -------------------------------------------------------------------------------------------------- the dimensions

BlockDims small_block() {
  BlockDims d;
  d.dim = 32;
  d.heads = 2;
  d.head_dim = 16;
  d.ff_dim = 64;
  d.context_dim = 32;
  d.norm_eps = 1e-6F;
  return d;
}

ModelDims small_model() {
  ModelDims m;
  m.block = small_block();
  m.layers = 3;
  m.in_channels = 6;
  m.out_channels = 5;
  m.timestep_channels = 16;
  m.timestep_scale = 1000.0F;
  m.rope_theta = 10000.0;
  m.rope_max_pos = {20, 2048, 2048};
  m.rope_middle_grid = true;
  return m;
}

struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};

// Written out here again on purpose: the runner's own table must agree with it.
Shape block_shape(LinearSlot slot, const BlockDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case LinearSlot::Attn1Q:
    case LinearSlot::Attn1K:
    case LinearSlot::Attn1V:
    case LinearSlot::Attn2Q: return {inner, d.dim};
    case LinearSlot::Attn2K:
    case LinearSlot::Attn2V: return {inner, d.context_dim};
    case LinearSlot::Attn1Out:
    case LinearSlot::Attn2Out: return {d.dim, inner};
    case LinearSlot::Attn1Gate:
    case LinearSlot::Attn2Gate: return {d.heads, d.dim};
    case LinearSlot::FfIn: return {d.ff_dim, d.dim};
    case LinearSlot::FfOut: return {d.dim, d.ff_dim};
  }
  return {0, 0};
}

Shape head_shape(HeadLinear slot, const ModelDims& m) {
  const std::uint32_t dim = m.block.dim;
  switch (slot) {
    case HeadLinear::Patchify: return {dim, m.in_channels};
    case HeadLinear::TimeEmbed1:
    case HeadLinear::PromptEmbed1: return {dim, m.timestep_channels};
    case HeadLinear::TimeEmbed2:
    case HeadLinear::PromptEmbed2: return {dim, dim};
    case HeadLinear::TimeModulation: return {9 * dim, dim};
    case HeadLinear::PromptModulation: return {2 * dim, dim};
    case HeadLinear::ProjOut: return {m.out_channels, dim};
  }
  return {0, 0};
}

// One block's weights: quantized layers rotate with group 16, the gates are plain, the feed-forward has no bias (the video
// stream's) unless `ff_bias` asks for one (the audio stream's).
class RandomBlock final : public BlockWeightSource {
 public:
  RandomBlock(const BlockDims& d, std::uint64_t seed, bool ff_bias = false) {
    Lcg rng(seed);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      const Shape s = block_shape(slot, d);
      LinearWeights& w = linears_[i];
      w.out_features = s.out;
      w.in_features = s.in;
      const bool gate = slot == LinearSlot::Attn1Gate || slot == LinearSlot::Attn2Gate;
      const bool ff = slot == LinearSlot::FfIn || slot == LinearSlot::FfOut;
      w.rotation_group = gate ? 0 : 16;
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
      if (!ff || ff_bias) w.bias = random_floats(rng, s.out, 0.2);
    }
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      const auto slot = static_cast<VectorSlot>(i);
      if (slot == VectorSlot::ScaleShiftTable) {
        vectors_[i] = random_floats(rng, 9ULL * d.dim, 0.3);
      } else if (slot == VectorSlot::PromptScaleShiftTable) {
        vectors_[i] = random_floats(rng, 2ULL * d.context_dim, 0.3);
      } else {
        vectors_[i] = random_floats(rng, static_cast<std::size_t>(d.heads) * d.head_dim, 0.2);
        for (float& v : vectors_[i]) v += 1.0F;
      }
    }
  }
  Result<LinearWeights> linear(LinearSlot slot) override { return linears_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> vector(VectorSlot slot) override { return vectors_[static_cast<std::size_t>(slot)]; }

 private:
  std::array<LinearWeights, kLinearSlotCount> linears_;
  std::array<std::vector<float>, kVectorSlotCount> vectors_;
};

// A source of a whole synthetic model. It counts the blocks it hands out and how many are alive at once, and can be made to fail
// at a block or to hand out an edited head layer.
class RandomModel final : public ModelWeightSource {
 public:
  RandomModel(const ModelDims& m, std::uint64_t seed, bool ff_bias = false) : dims_(m), seed_(seed), ff_bias_(ff_bias) {
    Lcg rng(seed ^ 0x5eedULL);
    for (std::size_t i = 0; i < kHeadLinearCount; ++i) {
      const Shape s = head_shape(static_cast<HeadLinear>(i), m);
      LinearWeights& w = head_[i];
      w.out_features = s.out;
      w.in_features = s.in;
      w.rotation_group = 0;
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.2 / std::sqrt(static_cast<double>(s.in)));
      w.bias = random_floats(rng, s.out, 0.1);
    }
    table_ = random_floats(rng, 2ULL * m.block.dim, 0.3);
  }

  Result<LinearWeights> head_linear(HeadLinear slot) override {
    LinearWeights w = head_[static_cast<std::size_t>(slot)];
    if (edit_slot_ == slot && edit_) edit_(w);
    return w;
  }
  Result<std::vector<float>> output_table() override { return table_; }
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override {
    requested.push_back(index);
    if (index == fail_block) return make_error(Errc::Io, "synthetic block failure");
    ++alive;
    max_alive = std::max(max_alive, alive);
    return std::unique_ptr<BlockWeightSource>(std::make_unique<Counted>(this, index, dims_.block, seed_ * 1009 + index, ff_bias_));
  }

  const LinearWeights& head(HeadLinear slot) const { return head_[static_cast<std::size_t>(slot)]; }
  const std::vector<float>& table() const { return table_; }
  void edit(HeadLinear slot, void (*fn)(LinearWeights&)) {
    edit_slot_ = slot;
    edit_ = fn;
  }
  void edit_table(std::size_t new_size) { table_.assign(new_size, 0.5F); }

  std::vector<std::uint32_t> requested;
  int alive{0};
  int max_alive{0};
  std::uint32_t fail_block{0xFFFFFFFFU};

 private:
  class Counted final : public BlockWeightSource {
   public:
    Counted(RandomModel* owner, std::uint32_t, const BlockDims& d, std::uint64_t seed, bool ff_bias) : owner_(owner), inner_(d, seed, ff_bias) {}
    ~Counted() override { --owner_->alive; }
    Result<LinearWeights> linear(LinearSlot slot) override { return inner_.linear(slot); }
    Result<std::vector<float>> vector(VectorSlot slot) override { return inner_.vector(slot); }

   private:
    RandomModel* owner_;
    RandomBlock inner_;
  };

  ModelDims dims_;
  std::uint64_t seed_;
  bool ff_bias_;
  std::array<LinearWeights, kHeadLinearCount> head_;
  std::vector<float> table_;
  HeadLinear edit_slot_{HeadLinear::Patchify};
  void (*edit_)(LinearWeights&){nullptr};
};

// The block weights the model draws for block `index`, to build the same block by hand.
RandomBlock block_weights(const ModelDims& m, std::uint64_t model_seed, std::uint32_t index, bool ff_bias = false) {
  return RandomBlock(m.block, model_seed * 1009 + index, ff_bias);
}

struct Inputs {
  std::uint32_t tokens{0}, context_tokens{0};
  float sigma{0.0F};
  std::vector<float> latent, positions, context;
  std::vector<float> token_scale;  // empty: every token at the pass's sigma

  ModelInputs view() const { return ModelInputs{tokens, context_tokens, sigma, latent, positions, context, token_scale}; }
};

// The scale of every token when each latent frame has one: `per_frame`, each repeated for the frame's tokens.
std::vector<float> frame_scales(std::initializer_list<float> per_frame, std::uint32_t tokens_per_frame) {
  std::vector<float> out;
  for (const float scale : per_frame) out.insert(out.end(), tokens_per_frame, scale);
  return out;
}

Inputs make_inputs(const ModelDims& m, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, std::uint32_t context_tokens, float sigma,
                   std::uint64_t seed) {
  Lcg rng(seed);
  Inputs in;
  in.tokens = frames * rows * cols;
  in.context_tokens = context_tokens;
  in.sigma = sigma;
  in.latent = random_floats(rng, static_cast<std::size_t>(in.tokens) * m.in_channels, 1.5);
  in.context = random_floats(rng, static_cast<std::size_t>(context_tokens) * m.block.context_dim, 1.5);
  in.positions.resize(3ULL * in.tokens * 2);
  std::uint32_t t = 0;
  for (std::uint32_t f = 0; f < frames; ++f) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t c = 0; c < cols; ++c, ++t) {
        const float coordinate[3] = {static_cast<float>(f) * 8.0F, static_cast<float>(r) * 32.0F, static_cast<float>(c) * 32.0F};
        const float extent[3] = {8.0F, 32.0F, 32.0F};
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
          in.positions[(static_cast<std::size_t>(axis) * in.tokens + t) * 2] = coordinate[axis];
          in.positions[(static_cast<std::size_t>(axis) * in.tokens + t) * 2 + 1] = coordinate[axis] + extent[axis];
        }
      }
    }
  }
  return in;
}

// The audio stream's positions as the engine's patchifier forms them, [1, tokens, 2]: latent frame i covers the mel frames
// [max(0, 4i - 3), 4i + 1) of 10 ms each, in seconds.
std::vector<float> audio_positions(std::uint32_t tokens) {
  std::vector<float> out(static_cast<std::size_t>(tokens) * 2);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    const std::int64_t start = std::max<std::int64_t>(0, 4LL * i - 3), end = 4LL * i + 1;
    out[2ULL * i] = static_cast<float>(start) * 160.0F / 16000.0F;
    out[2ULL * i + 1] = static_cast<float>(end) * 160.0F / 16000.0F;
  }
  return out;
}

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// ---------------------------------------------------------------------------------------- float64 definitions

// y = x . W^T + b over `rows` rows.
Vec linear64(const Vec& x, std::size_t rows, const LinearWeights& w) {
  const std::size_t K = w.in_features, N = w.out_features;
  ZT_REQUIRE_EQ(x.size(), rows * K);
  Vec y(rows * N);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t n = 0; n < N; ++n) {
      double acc = w.bias.empty() ? 0.0 : static_cast<double>(w.bias[n]);
      for (std::size_t k = 0; k < K; ++k) acc += x[r * K + k] * static_cast<double>(w.weight[n * K + k]);
      y[r * N + n] = acc;
    }
  }
  return y;
}

Vec silu64(const Vec& x) {
  Vec y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] / (1.0 + std::exp(-x[i]));
  return y;
}

// cos of timestep * f_i, then sin, f_i = exp(-ln(10000) * i / half).
Vec sinusoid64(double timestep, std::uint32_t width) {
  const std::uint32_t half = width / 2;
  Vec out(width);
  for (std::uint32_t i = 0; i < half; ++i) {
    const double f = std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
    out[i] = std::cos(timestep * f);
    out[half + i] = std::sin(timestep * f);
  }
  return out;
}

// The split RoPE tables from their definition, indexed by the flat entry u of a token's axes * frequencies angles.
struct Rope64 {
  Vec cos, sin;
};

Rope64 rope64(const RopeSpec& s, const std::vector<float>& positions, std::uint32_t tokens) {
  const std::uint32_t axes = s.axes;
  const std::uint32_t total = s.dim / 2, frequencies = s.dim / (2 * axes), pad = total - axes * frequencies, per_head = total / s.heads;
  Rope64 out;
  out.cos.assign(static_cast<std::size_t>(s.heads) * tokens * per_head, 1.0);
  out.sin.assign(out.cos.size(), 0.0);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t p = pad; p < total; ++p) {
      const std::uint32_t u = p - pad, j = u / axes, axis = u % axes;
      const double lo = positions[(static_cast<std::size_t>(axis) * tokens + t) * 2];
      const double hi = positions[(static_cast<std::size_t>(axis) * tokens + t) * 2 + 1];
      const double where = s.middle_grid ? 0.5 * (lo + hi) : lo;
      const double fraction = where / static_cast<double>(s.max_pos[axis]);
      const double point = frequencies > 1 ? static_cast<double>(j) / static_cast<double>(frequencies - 1) : 0.0;
      const double frequency = std::pow(s.theta, point) * 3.141592653589793 / 2.0;
      const double angle = frequency * (2.0 * fraction - 1.0);
      const std::size_t at = (static_cast<std::size_t>(p / per_head) * tokens + t) * per_head + p % per_head;
      out.cos[at] = std::cos(angle);
      out.sin[at] = std::sin(angle);
    }
  }
  return out;
}

double max_abs_diff(std::span<const float> got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
  return worst;
}

const std::vector<float>& stage(const ModelResult& r, const std::string& name) {
  for (const ModelStage& s : r.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the model reported no stage '" + name + "'");
}

std::vector<std::string> expected_stage_names(std::uint32_t layers) {
  std::vector<std::string> names = {"x0", "t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod", "cos", "sin"};
  for (std::uint32_t i = 0; i < layers; ++i) names.push_back(strf("x_block%02u", i));
  for (const char* tail : {"out_shift", "out_scale", "out_norm", "velocity"}) names.push_back(tail);
  return names;
}

}  // namespace

// ============================================================================================ the formulas

ZT_TEST(ltx25_conditioning, the_sinusoid_follows_its_definition_and_is_strict_about_its_arguments) {
  for (const std::uint32_t width : {16U, 256U}) {
    for (const float timestep : {0.0F, 1.0F, 37.5F, 900.0F, 1000.0F}) {
      const Result<std::vector<float>> got = timestep_sinusoid(timestep, width);
      ZT_REQUIRE_OK(got);
      ZT_REQUIRE_EQ(got.value().size(), static_cast<std::size_t>(width));
      const Vec want = sinusoid64(static_cast<double>(timestep), width);
      // float32 arithmetic: the argument of entry i is timestep * f_i, up to 1e3 radians, and it carries a few units of 6e-8
      // relative error, which the sine and the cosine pass on in absolute terms
      const std::uint32_t half = width / 2;
      for (std::uint32_t i = 0; i < width; ++i) {
        const double f = std::exp(-std::log(10000.0) * static_cast<double>(i % half) / static_cast<double>(half));
        const double bound = 3e-7 * static_cast<double>(timestep) * f + 2e-7;
        if (std::fabs(static_cast<double>(got.value()[i]) - want[i]) > bound) {
          zt::record_failure(__FILE__, __LINE__, strf("width %u, timestep %g, entry %u: %.9g against the float64 definition %.9g (bound %.3g)", width,
                                                      static_cast<double>(timestep), i, static_cast<double>(got.value()[i]), want[i], bound));
        }
      }
    }
  }
  // the structure, exactly: cosines first, the first frequency is 1, a zero timestep rotates nothing
  const Result<std::vector<float>> zero = timestep_sinusoid(0.0F, 16);
  ZT_REQUIRE_OK(zero);
  for (std::size_t i = 0; i < 8; ++i) {
    ZT_CHECK_EQ(zero.value()[i], 1.0F);
    ZT_CHECK_EQ(zero.value()[8 + i], 0.0F);
  }
  const Result<std::vector<float>> small = timestep_sinusoid(0.5F, 16);
  ZT_REQUIRE_OK(small);
  ZT_CHECK_NEAR(static_cast<double>(small.value()[0]), std::cos(0.5), 1e-7);
  ZT_CHECK_NEAR(static_cast<double>(small.value()[8]), std::sin(0.5), 1e-7);
  // determinism
  const Result<std::vector<float>> again = timestep_sinusoid(0.5F, 16);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(same_bits(small.value(), again.value()));

  ZT_CHECK_ERR(timestep_sinusoid(1.0F, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR(timestep_sinusoid(1.0F, 15), Errc::InvalidArgument);
  ZT_CHECK_ERR(timestep_sinusoid(std::nanf(""), 16), Errc::InvalidArgument);
  ZT_CHECK_ERR(timestep_sinusoid(HUGE_VALF, 16), Errc::InvalidArgument);
}

ZT_TEST(ltx25_conditioning, the_rope_tables_follow_their_definition) {
  struct Case {
    RopeSpec spec;
    std::uint32_t frames, rows, cols;
  };
  RopeSpec base;
  base.dim = 32;
  base.heads = 2;
  RopeSpec lower = base;
  lower.middle_grid = false;
  RopeSpec wide = base;
  wide.dim = 96;  // 32 frequencies per axis, no padding
  wide.heads = 4;
  wide.theta = 5000.0;
  wide.max_pos = {16, 64, 64};
  for (const Case& c : {Case{base, 2, 2, 3}, Case{lower, 2, 2, 3}, Case{wide, 1, 3, 2}}) {
    const Inputs in = make_inputs(small_model(), c.frames, c.rows, c.cols, 1, 0.5F, 3);
    const Result<RopeTables> got = split_rope_tables(c.spec, in.positions, in.tokens);
    ZT_REQUIRE_OK(got);
    const Rope64 want = rope64(c.spec, in.positions, in.tokens);
    ZT_REQUIRE_EQ(got.value().cos.size(), want.cos.size());
    ZT_REQUIRE_EQ(got.value().sin.size(), want.sin.size());
    // The angles reach about 1.6e4 radians, so the float32 grid and angle move cos and sin by up to 1e-3: that is the format's
    // limit, and it is what the engine's tables carry too.
    ZT_CHECK(max_abs_diff(got.value().cos, want.cos) < 2e-3);
    ZT_CHECK(max_abs_diff(got.value().sin, want.sin) < 2e-3);
    ZT_CHECK(rel_l2(got.value().cos, want.cos) < 2e-3);
  }

  // the audio stream: one position axis over time (positions [1, tokens, 2], as the engine's audio patchifier forms them), a
  // frequency for every entry, so no leading entries that rotate nothing
  {
    RopeSpec audio;
    audio.dim = 64;  // 32 entries per token over 2 heads of 16
    audio.heads = 2;
    audio.axes = 1;
    audio.max_pos = {20, 0, 0};
    for (const std::uint32_t tokens : {1U, 7U, 125U}) {
      const std::vector<float> positions = audio_positions(tokens);
      const Result<RopeTables> got = split_rope_tables(audio, positions, tokens);
      ZT_REQUIRE_OK(got);
      const Rope64 want = rope64(audio, positions, tokens);
      ZT_REQUIRE_EQ(got.value().cos.size(), want.cos.size());
      ZT_CHECK(max_abs_diff(got.value().cos, want.cos) < 2e-3);
      ZT_CHECK(max_abs_diff(got.value().sin, want.sin) < 2e-3);
      ZT_CHECK(rel_l2(got.value().sin, want.sin) < 2e-3);
      // the first entry of the first head rotates by the first frequency (theta^0 * pi/2) times (2 * position / max_pos - 1)
      for (std::uint32_t t = 0; t < tokens; ++t) {
        const double middle = 0.5 * (static_cast<double>(positions[2ULL * t]) + static_cast<double>(positions[2ULL * t + 1]));
        const double angle = (3.141592653589793 / 2.0) * (2.0 * middle / 20.0 - 1.0);
        const std::size_t at = static_cast<std::size_t>(t) * 16;
        ZT_CHECK_NEAR(static_cast<double>(got.value().cos[at]), std::cos(angle), 1e-6);
        ZT_CHECK_NEAR(static_cast<double>(got.value().sin[at]), std::sin(angle), 1e-6);
      }
    }
    // the same spec on a pass of one axis is not the 3-axis tables of the first axis: the frequencies are spread over one axis
    const std::vector<float> positions = audio_positions(5);
    RopeSpec three = audio;
    three.axes = 3;
    three.max_pos = {20, 20, 20};
    std::vector<float> triple(positions);
    triple.insert(triple.end(), positions.begin(), positions.end());
    triple.insert(triple.end(), positions.begin(), positions.end());
    const Result<RopeTables> one_axis = split_rope_tables(audio, positions, 5);
    const Result<RopeTables> three_axes = split_rope_tables(three, triple, 5);
    ZT_REQUIRE_OK(one_axis);
    ZT_REQUIRE_OK(three_axes);
    ZT_CHECK(!same_bits(one_axis.value().cos, three_axes.value().cos));
  }

  // the leading entries that rotate nothing: dim 32 has 16 entries per token, 15 of them angles, so the first one is (1, 0) for
  // every token of the first head
  {
    const Inputs in = make_inputs(small_model(), 2, 2, 2, 1, 0.5F, 3);
    const Result<RopeTables> got = split_rope_tables(base, in.positions, in.tokens);
    ZT_REQUIRE_OK(got);
    for (std::uint32_t t = 0; t < in.tokens; ++t) {
      ZT_CHECK_EQ(got.value().cos[static_cast<std::size_t>(t) * 8], 1.0F);
      ZT_CHECK_EQ(got.value().sin[static_cast<std::size_t>(t) * 8], 0.0F);
    }
    // the angle of the first real entry is the first frequency (theta^0 * pi/2) times (2 * position / max_pos - 1), on the time axis
    for (std::uint32_t t = 0; t < in.tokens; ++t) {
      const double lo = in.positions[static_cast<std::size_t>(t) * 2], hi = in.positions[static_cast<std::size_t>(t) * 2 + 1];
      const double angle = (3.141592653589793 / 2.0) * (2.0 * (0.5 * (lo + hi)) / 20.0 - 1.0);
      ZT_CHECK_NEAR(static_cast<double>(got.value().cos[static_cast<std::size_t>(t) * 8 + 1]), std::cos(angle), 1e-6);
      ZT_CHECK_NEAR(static_cast<double>(got.value().sin[static_cast<std::size_t>(t) * 8 + 1]), std::sin(angle), 1e-6);
    }
  }

  // refusals, each naming what is wrong
  const Inputs in = make_inputs(small_model(), 1, 2, 2, 1, 0.5F, 3);
  ZT_CHECK_ERR(split_rope_tables(base, in.positions, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR_MSG(split_rope_tables(base, std::span<const float>(in.positions).first(5), in.tokens), Errc::InvalidArgument, "position values");
  RopeSpec bad = base;
  bad.heads = 3;  // 16 entries do not divide over 3 heads
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "heads");
  bad = base;
  bad.heads = 0;
  ZT_CHECK_ERR(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument);
  bad = base;
  bad.dim = 31;
  ZT_CHECK_ERR(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument);
  bad = base;
  bad.dim = 4;  // too small for three axes
  bad.heads = 1;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "too small");
  bad = base;
  bad.max_pos[1] = 0;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "max_pos[1]");
  bad = base;
  bad.axes = 0;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "position axes");
  bad.axes = 4;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "position axes");
  bad = base;
  bad.axes = 1;  // positions of three axes are not one
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "position values");
  bad = base;
  bad.axes = 1;
  bad.max_pos[0] = 0;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, audio_positions(in.tokens), in.tokens), Errc::InvalidArgument, "max_pos[0]");
  bad = base;
  bad.theta = 1.0;
  ZT_CHECK_ERR_MSG(split_rope_tables(bad, in.positions, in.tokens), Errc::InvalidArgument, "theta");
}

// ============================================================================================ the model

ZT_TEST(ltx25_model, every_stage_matches_an_independent_float64_computation) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 5);
  const Inputs in = make_inputs(dims, 2, 2, 3, 4, 0.9F, 21);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> run = model.value().run(in.view(), true);
  ZT_REQUIRE_OK(run);
  const ModelResult& r = run.value();

  const std::vector<std::string> names = expected_stage_names(dims.layers);
  ZT_REQUIRE_EQ(r.stages.size(), names.size());
  for (std::size_t i = 0; i < names.size(); ++i) ZT_CHECK_EQ(r.stages[i].name, names[i]);

  const std::size_t T = in.tokens, D = dims.block.dim;
  double worst = 0.0;
  const auto judge = [&](const char* what, std::span<const float> got, const Vec& want, double bound) {
    const double e = rel_l2(got, want);
    worst = std::max(worst, e);
    if (!(e <= bound)) zt::record_failure(__FILE__, __LINE__, strf("stage %s: relative error %.3g against float64 (bound %.3g)", what, e, bound));
  };

  // the input projection
  judge("x0", stage(r, "x0"), linear64(widen(in.latent), T, source.head(HeadLinear::Patchify)), 2e-6);

  // the sinusoid is the formula's own, fed 1000 * sigma in float32
  const Result<std::vector<float>> sinusoid = timestep_sinusoid(in.sigma * dims.timestep_scale, dims.timestep_channels);
  ZT_REQUIRE_OK(sinusoid);
  ZT_CHECK(same_bits(stage(r, "t_proj"), sinusoid.value()));

  // the two AdaLN heads, each stage computed in float64 from the stage the runner reported before it
  const Vec t_proj = widen(stage(r, "t_proj"));
  const Vec t_h1 = linear64(t_proj, 1, source.head(HeadLinear::TimeEmbed1));
  judge("t_h1", stage(r, "t_h1"), t_h1, 2e-6);
  const Vec t_emb = linear64(silu64(widen(stage(r, "t_h1"))), 1, source.head(HeadLinear::TimeEmbed2));
  judge("t_emb", stage(r, "t_emb"), t_emb, 2e-6);
  judge("mod", stage(r, "mod"), linear64(silu64(widen(stage(r, "t_emb"))), 1, source.head(HeadLinear::TimeModulation)), 2e-6);
  ZT_CHECK_EQ(stage(r, "mod").size(), 9 * D);
  judge("p_h1", stage(r, "p_h1"), linear64(t_proj, 1, source.head(HeadLinear::PromptEmbed1)), 2e-6);
  judge("p_emb", stage(r, "p_emb"), linear64(silu64(widen(stage(r, "p_h1"))), 1, source.head(HeadLinear::PromptEmbed2)), 2e-6);
  judge("prompt_mod", stage(r, "prompt_mod"), linear64(silu64(widen(stage(r, "p_emb"))), 1, source.head(HeadLinear::PromptModulation)), 2e-6);
  ZT_CHECK_EQ(stage(r, "prompt_mod").size(), 2 * D);

  // the position tables are the formula's own
  RopeSpec rope;
  rope.dim = dims.block.dim;
  rope.heads = dims.block.heads;
  rope.theta = dims.rope_theta;
  rope.max_pos = dims.rope_max_pos;
  const Result<RopeTables> tables = split_rope_tables(rope, in.positions, in.tokens);
  ZT_REQUIRE_OK(tables);
  ZT_CHECK(same_bits(stage(r, "cos"), tables.value().cos));
  ZT_CHECK(same_bits(stage(r, "sin"), tables.value().sin));

  // the blocks, composed by hand from the same weights and the same inputs: the runner must add nothing and drop nothing
  std::vector<float> x = stage(r, "x0");
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    RandomBlock weights = block_weights(dims, 5, i);
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims.block, DType::F32, weights);
    ZT_REQUIRE_OK(block);
    BlockInputs bi;
    bi.tokens = in.tokens;
    bi.context_tokens = in.context_tokens;
    bi.x = x;
    bi.context = in.context;
    bi.mod = stage(r, "mod");
    bi.prompt_mod = stage(r, "prompt_mod");
    bi.cos = stage(r, "cos");
    bi.sin = stage(r, "sin");
    Result<BlockResult> by_hand = block.value().run(bi, false);
    ZT_REQUIRE_OK(by_hand);
    x = by_hand.value().x;
    if (!same_bits(stage(r, strf("x_block%02u", i)), x)) {
      zt::record_failure(__FILE__, __LINE__, strf("block %u: the runner's output differs from the same block run by hand", i));
    }
  }

  // the output head
  const std::string last_name = strf("x_block%02u", dims.layers - 1);
  const std::vector<float>& last = stage(r, last_name);
  Vec shift(D), scale(D);
  for (std::size_t i = 0; i < D; ++i) {
    shift[i] = static_cast<double>(source.table()[i]) + static_cast<double>(stage(r, "t_emb")[i]);
    scale[i] = static_cast<double>(source.table()[D + i]) + static_cast<double>(stage(r, "t_emb")[i]);
  }
  judge("out_shift", stage(r, "out_shift"), shift, 1e-7);
  judge("out_scale", stage(r, "out_scale"), scale, 1e-7);
  Vec normed(T * D);
  for (std::size_t t = 0; t < T; ++t) {
    double mean = 0.0;
    for (std::size_t i = 0; i < D; ++i) mean += static_cast<double>(last[t * D + i]);
    mean /= static_cast<double>(D);
    double var = 0.0;
    for (std::size_t i = 0; i < D; ++i) var += (static_cast<double>(last[t * D + i]) - mean) * (static_cast<double>(last[t * D + i]) - mean);
    var /= static_cast<double>(D);
    for (std::size_t i = 0; i < D; ++i) {
      normed[t * D + i] = (static_cast<double>(last[t * D + i]) - mean) / std::sqrt(var + 1e-6) * (1.0 + scale[i]) + shift[i];
    }
  }
  judge("out_norm", stage(r, "out_norm"), normed, 2e-6);
  judge("velocity", stage(r, "velocity"), linear64(widen(stage(r, "out_norm")), T, source.head(HeadLinear::ProjOut)), 2e-6);
  std::printf("  float32 model against the float64 computation: worst stage relative L2 error %.3e\n", worst);

  // the head on its own, fed the runner's own stream, gives the runner's own head stages bit for bit, and is strict about its sizes
  {
    Result<HeadResult> head = model.value().output_head(last, stage(r, "t_emb"), in.tokens);
    ZT_REQUIRE_OK(head);
    ZT_CHECK(same_bits(head.value().shift, stage(r, "out_shift")));
    ZT_CHECK(same_bits(head.value().scale, stage(r, "out_scale")));
    ZT_CHECK(same_bits(head.value().normed, stage(r, "out_norm")));
    ZT_CHECK(same_bits(head.value().velocity, stage(r, "velocity")));
    ZT_CHECK_ERR_MSG(model.value().output_head(std::span<const float>(last).first(last.size() - 1), stage(r, "t_emb"), in.tokens), Errc::InvalidArgument,
                     "stream");
    ZT_CHECK_ERR_MSG(model.value().output_head(last, std::span<const float>(stage(r, "t_emb")).first(D - 1), in.tokens), Errc::InvalidArgument,
                     "embedded timestep");
    ZT_CHECK_ERR(model.value().output_head(last, stage(r, "t_emb"), 0), Errc::InvalidArgument);
  }

  // the result is the last stage, and the shape is what the dimensions say
  ZT_CHECK_EQ(r.velocity.size(), T * dims.out_channels);
  ZT_CHECK(same_bits(r.velocity, stage(r, "velocity")));
  ZT_CHECK(r.seconds > 0.0);
  ZT_CHECK(r.block_load_seconds >= 0.0 && r.block_run_seconds >= 0.0);
  // the model did something: the velocity is not the input
  ZT_CHECK(rel_l2(r.velocity, widen(std::span<const float>(in.latent).first(r.velocity.size()))) > 1e-2);

  // a second run, asked for nothing, gives the same velocity and keeps nothing
  Result<ModelResult> again = model.value().run(in.view(), false);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(same_bits(again.value().velocity, r.velocity));
  ZT_CHECK(again.value().stages.empty());
}

ZT_TEST(ltx25_model, blocks_are_loaded_in_order_one_at_a_time) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 9);
  const Inputs in = make_inputs(dims, 1, 2, 2, 3, 0.4F, 5);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  ZT_CHECK(source.requested.empty());  // create() reads the head, never a block
  ZT_REQUIRE_OK(model.value().run(in.view(), false));
  ZT_REQUIRE_OK(model.value().run(in.view(), false));
  const std::vector<std::uint32_t> want = {0, 1, 2, 0, 1, 2};
  ZT_CHECK(source.requested == want);
  ZT_CHECK_EQ(source.max_alive, 1);
  ZT_CHECK_EQ(source.alive, 0);
}

ZT_TEST(ltx25_model, the_noise_level_moves_only_what_it_should) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 13);
  Inputs a = make_inputs(dims, 2, 2, 2, 3, 0.25F, 8);
  Inputs b = a;
  b.sigma = 0.75F;
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> ra = model.value().run(a.view(), true);
  Result<ModelResult> rb = model.value().run(b.view(), true);
  ZT_REQUIRE_OK(ra);
  ZT_REQUIRE_OK(rb);
  // what does not depend on sigma is bit-identical
  for (const char* same : {"x0", "cos", "sin"}) ZT_CHECK(same_bits(stage(ra.value(), same), stage(rb.value(), same)));
  // what does, differs
  for (const char* different : {"t_proj", "t_emb", "mod", "prompt_mod", "velocity"}) ZT_CHECK(!same_bits(stage(ra.value(), different), stage(rb.value(), different)));
}

// ================================================================================================ the audio stream

ZT_TEST(ltx25_model, the_two_streams_have_the_22b_models_dimensions) {
  const ModelDims video = video_stream_dims(), audio = audio_stream_dims();
  ZT_CHECK_EQ(video.block.dim, 4096U);
  ZT_CHECK_EQ(video.block.heads, 32U);
  ZT_CHECK_EQ(video.block.head_dim, 128U);
  ZT_CHECK_EQ(video.block.ff_dim, 16384U);
  ZT_CHECK_EQ(video.block.context_dim, 4096U);
  ZT_CHECK_EQ(video.rope_axes, 3U);
  ZT_CHECK_EQ(video.layers, 48U);
  ZT_CHECK_EQ(audio.block.dim, 2048U);
  ZT_CHECK_EQ(audio.block.heads, 32U);
  ZT_CHECK_EQ(audio.block.head_dim, 64U);
  ZT_CHECK_EQ(audio.block.inner(), audio.block.dim);
  ZT_CHECK_EQ(audio.block.ff_dim, 8192U);
  ZT_CHECK_EQ(audio.block.context_dim, 2048U);
  ZT_CHECK_EQ(audio.rope_axes, 1U);
  ZT_CHECK_EQ(audio.rope_max_pos[0], 20U);
  ZT_CHECK_EQ(audio.layers, 48U);
  ZT_CHECK_EQ(audio.in_channels, 128U);
  ZT_CHECK_EQ(audio.out_channels, 128U);
  ZT_CHECK_EQ(audio.timestep_channels, 256U);
  ZT_CHECK_EQ(std::string(stream_name(Stream::Video)), std::string("video"));
  ZT_CHECK_EQ(std::string(stream_name(Stream::Audio)), std::string("audio"));
  ZT_CHECK_EQ(std::string(stream_prefix(Stream::Video)), std::string());
  ZT_CHECK_EQ(std::string(stream_prefix(Stream::Audio)), std::string("audio_"));
}

ZT_TEST(ltx25_model, the_audio_stream_runs_on_one_position_axis_with_a_feed_forward_bias) {
  ModelDims dims = small_model();
  dims.rope_axes = 1;
  dims.rope_max_pos = {20, 0, 0};
  RandomModel source(dims, 61, true);
  const std::uint32_t tokens = 7;
  Inputs in = make_inputs(dims, 1, 1, tokens, 3, 0.8F, 17);  // the latent and the context; the 3-axis positions are replaced
  in.positions = audio_positions(tokens);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> run = model.value().run(in.view(), true);
  ZT_REQUIRE_OK(run);
  const ModelResult& r = run.value();
  const std::vector<std::string> names = expected_stage_names(dims.layers);
  ZT_REQUIRE_EQ(r.stages.size(), names.size());
  for (std::size_t i = 0; i < names.size(); ++i) ZT_CHECK_EQ(r.stages[i].name, names[i]);

  // the tables are the one-axis tables of the token positions
  RopeSpec rope;
  rope.dim = dims.block.dim;
  rope.heads = dims.block.heads;
  rope.theta = dims.rope_theta;
  rope.max_pos = dims.rope_max_pos;
  rope.axes = 1;
  const Result<RopeTables> tables = split_rope_tables(rope, in.positions, in.tokens);
  ZT_REQUIRE_OK(tables);
  ZT_CHECK(same_bits(stage(r, "cos"), tables.value().cos));
  ZT_CHECK(same_bits(stage(r, "sin"), tables.value().sin));

  // the blocks composed by hand from the same weights, feed-forward biases included: the runner adds nothing and drops nothing
  std::vector<float> x = stage(r, "x0");
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    RandomBlock weights = block_weights(dims, 61, i, true);
    ZT_REQUIRE(!weights.linear(LinearSlot::FfIn).value().bias.empty());
    ZT_REQUIRE(!weights.linear(LinearSlot::FfOut).value().bias.empty());
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims.block, DType::F32, weights);
    ZT_REQUIRE_OK(block);
    BlockInputs bi;
    bi.tokens = in.tokens;
    bi.context_tokens = in.context_tokens;
    bi.x = x;
    bi.context = in.context;
    bi.mod = stage(r, "mod");
    bi.prompt_mod = stage(r, "prompt_mod");
    bi.cos = stage(r, "cos");
    bi.sin = stage(r, "sin");
    Result<BlockResult> by_hand = block.value().run(bi, false);
    ZT_REQUIRE_OK(by_hand);
    x = by_hand.value().x;
    if (!same_bits(stage(r, strf("x_block%02u", i)), x)) {
      zt::record_failure(__FILE__, __LINE__, strf("block %u: the runner's output differs from the same block run by hand", i));
    }
  }
  ZT_CHECK_EQ(r.velocity.size(), static_cast<std::size_t>(tokens) * dims.out_channels);

  // positions of the video stream's size are not this stream's, whichever way the sizes are cut
  Inputs wrong = in;
  wrong.positions.assign(3ULL * tokens * 2, 0.5F);
  ZT_CHECK_ERR_MSG(model.value().run(wrong.view(), false), Errc::InvalidArgument, "positions");

  // a model that is told it has no position axis, or more than it has bounds for, cannot be created
  ModelDims bad = dims;
  bad.rope_axes = 0;
  ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::InvalidArgument, "rope_axes");
  bad.rope_axes = 4;
  ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::InvalidArgument, "rope_axes");
}

// ================================================================================ tokens with their own timestep

ZT_TEST(ltx25_model, token_scales_are_cut_into_runs_of_equal_values_and_the_cut_is_bounded) {
  {  // no scales: one run of every token at 1
    const Result<std::vector<TokenRun>> runs = partition_token_scale({}, 5);
    ZT_REQUIRE_OK(runs);
    ZT_REQUIRE_EQ(runs.value().size(), std::size_t{1});
    ZT_CHECK_EQ(runs.value()[0].first, 0U);
    ZT_CHECK_EQ(runs.value()[0].tokens, 5U);
    ZT_CHECK_EQ(runs.value()[0].scale, 1.0F);
  }
  {  // consecutive equal values form a run; equal values apart are two runs
    const std::vector<float> scale = {0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 0.5F, 0.0F};
    const Result<std::vector<TokenRun>> runs = partition_token_scale(scale, 7);
    ZT_REQUIRE_OK(runs);
    const std::vector<TokenRun> want = {{0, 2, 0.0F}, {2, 3, 1.0F}, {5, 1, 0.5F}, {6, 1, 0.0F}};
    ZT_REQUIRE_EQ(runs.value().size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      ZT_CHECK_EQ(runs.value()[i].first, want[i].first);
      ZT_CHECK_EQ(runs.value()[i].tokens, want[i].tokens);
      ZT_CHECK_EQ(runs.value()[i].scale, want[i].scale);
    }
  }
  {  // the two zeros are one value: the timestep is zero either way
    const std::vector<float> scale = {0.0F, -0.0F, 0.0F};
    const Result<std::vector<TokenRun>> runs = partition_token_scale(scale, 3);
    ZT_REQUIRE_OK(runs);
    ZT_CHECK_EQ(runs.value().size(), std::size_t{1});
  }
  {  // refusals
    const std::vector<float> not_a_number = {0.0F, std::nanf(""), 1.0F};
    ZT_CHECK_ERR_MSG(partition_token_scale(not_a_number, 3), Errc::InvalidArgument, "token 1 is not finite");
    const std::vector<float> infinite = {0.0F, 1.0F, std::numeric_limits<float>::infinity()};
    ZT_CHECK_ERR_MSG(partition_token_scale(infinite, 3), Errc::InvalidArgument, "token 2 is not finite");
    const std::vector<float> short_list(4, 1.0F);
    ZT_CHECK_ERR_MSG(partition_token_scale(short_list, 5), Errc::InvalidArgument, "hold 4 values for 5 tokens");
    ZT_CHECK_ERR(partition_token_scale({}, 0), Errc::InvalidArgument);
  }
  {  // sixteen runs are the most; one more is refused as unsupported and says where it would have started
    std::vector<float> alternating(16);
    for (std::size_t i = 0; i < alternating.size(); ++i) alternating[i] = (i % 2 == 0) ? 0.0F : 1.0F;
    const Result<std::vector<TokenRun>> sixteen = partition_token_scale(alternating, 16);
    ZT_REQUIRE_OK(sixteen);
    ZT_CHECK_EQ(sixteen.value().size(), std::size_t{16});
    alternating.push_back(0.0F);
    ZT_CHECK_ERR_MSG(partition_token_scale(alternating, 17), Errc::Unsupported, "at most 16");
    ZT_CHECK_ERR_MSG(partition_token_scale(alternating, 17), Errc::Unsupported, "run 17 would start at token 16");
  }
}

ZT_TEST(ltx25_model, a_scale_of_one_for_every_token_is_the_plain_pass_bit_for_bit) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 43);
  const Inputs plain = make_inputs(dims, 2, 2, 2, 3, 0.6F, 47);
  Inputs ones = plain;
  ones.token_scale.assign(plain.tokens, 1.0F);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> a = model.value().run(plain.view(), true);
  Result<ModelResult> b = model.value().run(ones.view(), true);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(a.value().stages.size(), b.value().stages.size());
  for (std::size_t i = 0; i < a.value().stages.size(); ++i) {
    ZT_CHECK_EQ(a.value().stages[i].name, b.value().stages[i].name);
    if (!same_bits(a.value().stages[i].values, b.value().stages[i].values)) {
      zt::record_failure(__FILE__, __LINE__, "stage " + a.value().stages[i].name + " differs between no scales and scales of one");
    }
  }
  ZT_CHECK(same_bits(a.value().velocity, b.value().velocity));
}

ZT_TEST(ltx25_model, tokens_with_their_own_timestep_get_their_own_conditioning_in_every_stage) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 37);
  Inputs in = make_inputs(dims, 3, 2, 2, 4, 0.7F, 41);  // three frames of four tokens
  in.token_scale = frame_scales({0.0F, 0.4F, 1.0F}, 4);
  const std::size_t T = in.tokens, D = dims.block.dim, W = dims.timestep_channels, runs = 3;
  const std::vector<std::uint32_t> run_rows = {4, 4, 4};
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> run = model.value().run(in.view(), true);
  ZT_REQUIRE_OK(run);
  const ModelResult& r = run.value();

  const std::vector<std::string> names = expected_stage_names(dims.layers);
  ZT_REQUIRE_EQ(r.stages.size(), names.size());
  for (std::size_t i = 0; i < names.size(); ++i) ZT_CHECK_EQ(r.stages[i].name, names[i]);

  double worst = 0.0;
  const auto judge = [&](const std::string& what, std::span<const float> got, const Vec& want, double bound) {
    const double e = rel_l2(got, want);
    worst = std::max(worst, e);
    if (!(e <= bound)) zt::record_failure(__FILE__, __LINE__, strf("stage %s: relative error %.3g against float64 (bound %.3g)", what.c_str(), e, bound));
  };

  // the main conditioning has one row per run, each formed from its own timestep: (scale * sigma) * timestep_scale in float32
  ZT_REQUIRE_EQ(stage(r, "t_proj").size(), runs * W);
  ZT_REQUIRE_EQ(stage(r, "t_h1").size(), runs * D);
  ZT_REQUIRE_EQ(stage(r, "t_emb").size(), runs * D);
  ZT_REQUIRE_EQ(stage(r, "mod").size(), runs * 9 * D);
  for (std::size_t k = 0; k < runs; ++k) {
    const float scale = in.token_scale[k * 4];
    const Result<std::vector<float>> sinusoid = timestep_sinusoid((scale * in.sigma) * dims.timestep_scale, dims.timestep_channels);
    ZT_REQUIRE_OK(sinusoid);
    const std::span<const float> t_proj = std::span<const float>(stage(r, "t_proj")).subspan(k * W, W);
    ZT_CHECK(same_bits(t_proj, sinusoid.value()));
    const std::string row = strf(" (run %zu)", k);
    const Vec h1 = linear64(widen(t_proj), 1, source.head(HeadLinear::TimeEmbed1));
    judge("t_h1" + row, std::span<const float>(stage(r, "t_h1")).subspan(k * D, D), h1, 2e-6);
    const std::span<const float> t_emb = std::span<const float>(stage(r, "t_emb")).subspan(k * D, D);
    judge("t_emb" + row, t_emb, linear64(silu64(widen(std::span<const float>(stage(r, "t_h1")).subspan(k * D, D))), 1, source.head(HeadLinear::TimeEmbed2)), 2e-6);
    judge("mod" + row, std::span<const float>(stage(r, "mod")).subspan(k * 9 * D, 9 * D), linear64(silu64(widen(t_emb)), 1, source.head(HeadLinear::TimeModulation)), 2e-6);
  }
  // a token held at its clean latent has timestep zero: cosines of zero, sines of zero
  {
    const std::span<const float> held = std::span<const float>(stage(r, "t_proj")).first(W);
    for (std::size_t i = 0; i < W / 2; ++i) ZT_CHECK_EQ(held[i], 1.0F);
    for (std::size_t i = W / 2; i < W; ++i) ZT_CHECK_EQ(held[i], 0.0F);
  }

  // the prompt's conditioning does not see the scales: one row, from the pass's sigma
  {
    const Result<std::vector<float>> sinusoid = timestep_sinusoid(in.sigma * dims.timestep_scale, dims.timestep_channels);
    ZT_REQUIRE_OK(sinusoid);
    const Vec p_h1 = linear64(widen(sinusoid.value()), 1, source.head(HeadLinear::PromptEmbed1));
    judge("p_h1", stage(r, "p_h1"), p_h1, 2e-6);
    judge("p_emb", stage(r, "p_emb"), linear64(silu64(widen(stage(r, "p_h1"))), 1, source.head(HeadLinear::PromptEmbed2)), 2e-6);
    judge("prompt_mod", stage(r, "prompt_mod"), linear64(silu64(widen(stage(r, "p_emb"))), 1, source.head(HeadLinear::PromptModulation)), 2e-6);
    ZT_CHECK_EQ(stage(r, "p_emb").size(), D);
    ZT_CHECK_EQ(stage(r, "prompt_mod").size(), 2 * D);
  }

  // the blocks, composed by hand from the same weights, inputs and runs: the runner must add nothing and drop nothing
  std::vector<float> x = stage(r, "x0");
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    RandomBlock weights = block_weights(dims, 37, i);
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims.block, DType::F32, weights);
    ZT_REQUIRE_OK(block);
    BlockInputs bi;
    bi.tokens = in.tokens;
    bi.context_tokens = in.context_tokens;
    bi.x = x;
    bi.context = in.context;
    bi.mod = stage(r, "mod");
    bi.prompt_mod = stage(r, "prompt_mod");
    bi.cos = stage(r, "cos");
    bi.sin = stage(r, "sin");
    bi.run_rows = run_rows;
    Result<BlockResult> by_hand = block.value().run(bi, false);
    ZT_REQUIRE_OK(by_hand);
    x = by_hand.value().x;
    if (!same_bits(stage(r, strf("x_block%02u", i)), x)) {
      zt::record_failure(__FILE__, __LINE__, strf("block %u: the runner's output differs from the same block run by hand with the same runs", i));
    }
  }

  // the output head: shift and scale per run, and each token normed with its run's
  const std::string last_name = strf("x_block%02u", dims.layers - 1);
  const std::vector<float>& last = stage(r, last_name);
  Vec shift(runs * D), scale(runs * D);
  for (std::size_t k = 0; k < runs; ++k) {
    for (std::size_t i = 0; i < D; ++i) {
      shift[k * D + i] = static_cast<double>(source.table()[i]) + static_cast<double>(stage(r, "t_emb")[k * D + i]);
      scale[k * D + i] = static_cast<double>(source.table()[D + i]) + static_cast<double>(stage(r, "t_emb")[k * D + i]);
    }
  }
  judge("out_shift", stage(r, "out_shift"), shift, 1e-7);
  judge("out_scale", stage(r, "out_scale"), scale, 1e-7);
  Vec normed(T * D);
  for (std::size_t t = 0; t < T; ++t) {
    const std::size_t k = t / 4;
    double mean = 0.0;
    for (std::size_t i = 0; i < D; ++i) mean += static_cast<double>(last[t * D + i]);
    mean /= static_cast<double>(D);
    double var = 0.0;
    for (std::size_t i = 0; i < D; ++i) var += (static_cast<double>(last[t * D + i]) - mean) * (static_cast<double>(last[t * D + i]) - mean);
    var /= static_cast<double>(D);
    for (std::size_t i = 0; i < D; ++i) {
      normed[t * D + i] = (static_cast<double>(last[t * D + i]) - mean) / std::sqrt(var + 1e-6) * (1.0 + scale[k * D + i]) + shift[k * D + i];
    }
  }
  judge("out_norm", stage(r, "out_norm"), normed, 2e-6);
  judge("velocity", stage(r, "velocity"), linear64(widen(stage(r, "out_norm")), T, source.head(HeadLinear::ProjOut)), 2e-6);
  std::printf("  float32 model with three runs of tokens against the float64 computation: worst stage relative L2 error %.3e\n", worst);

  // the scales matter: the same pass with every token at the pass's sigma is another pass
  Inputs plain = in;
  plain.token_scale.clear();
  Result<ModelResult> other = model.value().run(plain.view(), false);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(rel_l2(other.value().velocity, widen(r.velocity)) > 1e-3);
}

ZT_TEST(ltx25_model, the_output_head_with_runs_is_the_head_of_each_run) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 53);
  Inputs in = make_inputs(dims, 3, 2, 2, 4, 0.8F, 59);
  in.token_scale = frame_scales({0.0F, 0.4F, 1.0F}, 4);
  const std::size_t T = in.tokens, D = dims.block.dim;
  const std::vector<std::uint32_t> run_rows = {4, 4, 4};
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  Result<ModelResult> run = model.value().run(in.view(), true);
  ZT_REQUIRE_OK(run);
  const std::string last_name = strf("x_block%02u", dims.layers - 1);
  const std::string t_emb_name = "t_emb";
  const std::vector<float>& last = stage(run.value(), last_name);
  const std::vector<float>& t_emb = stage(run.value(), t_emb_name);

  // the head on its own, with the runs, is the runner's own head
  Result<HeadResult> whole = model.value().output_head(last, t_emb, in.tokens, run_rows);
  ZT_REQUIRE_OK(whole);
  ZT_CHECK(same_bits(whole.value().shift, stage(run.value(), "out_shift")));
  ZT_CHECK(same_bits(whole.value().scale, stage(run.value(), "out_scale")));
  ZT_CHECK(same_bits(whole.value().normed, stage(run.value(), "out_norm")));
  ZT_CHECK(same_bits(whole.value().velocity, stage(run.value(), "velocity")));

  // and it is, run by run, the head of the run's own rows with the run's own embedded timestep
  for (std::size_t k = 0; k < 3; ++k) {
    const std::span<const float> rows = std::span<const float>(last).subspan(k * 4 * D, 4 * D);
    Result<HeadResult> part = model.value().output_head(rows, std::span<const float>(t_emb).subspan(k * D, D), 4);
    ZT_REQUIRE_OK(part);
    ZT_CHECK(same_bits(part.value().shift, std::span<const float>(whole.value().shift).subspan(k * D, D)));
    ZT_CHECK(same_bits(part.value().scale, std::span<const float>(whole.value().scale).subspan(k * D, D)));
    ZT_CHECK(same_bits(part.value().normed, std::span<const float>(whole.value().normed).subspan(k * 4 * D, 4 * D)));
    ZT_CHECK(same_bits(part.value().velocity, std::span<const float>(whole.value().velocity).subspan(k * 4 * dims.out_channels, 4 * dims.out_channels)));
  }

  // refusals: the embedded timestep must have a row for every run, the runs must be the sequence, and few enough
  ZT_CHECK_ERR_MSG(model.value().output_head(last, std::span<const float>(t_emb).first(2 * D), in.tokens, run_rows), Errc::InvalidArgument, "embedded timestep");
  ZT_CHECK_ERR_MSG(model.value().output_head(last, t_emb, in.tokens), Errc::InvalidArgument, "embedded timestep");  // three rows, no runs given
  const std::vector<std::uint32_t> short_runs = {4, 4, 3};
  ZT_CHECK_ERR_MSG(model.value().output_head(last, t_emb, in.tokens, short_runs), Errc::InvalidArgument, "add up to 11 tokens");
  const std::vector<std::uint32_t> empty_run = {4, 0, 8};
  ZT_CHECK_ERR_MSG(model.value().output_head(last, t_emb, in.tokens, empty_run), Errc::InvalidArgument, "run 1 has no tokens");
  const std::vector<std::uint32_t> many(17, 1);
  const std::vector<float> wide_emb(17 * D, 0.0F);
  const std::vector<float> wide_stream(17 * D, 0.5F);
  ZT_CHECK_ERR_MSG(model.value().output_head(wide_stream, wide_emb, 17, many), Errc::Unsupported, "at most 16");
  (void)T;
}

ZT_TEST(ltx25_model, bf16_activations_stay_close_and_are_really_bf16) {
  const ModelDims dims = small_model();
  RandomModel source(dims, 17);
  const Inputs in = make_inputs(dims, 2, 2, 2, 3, 0.9F, 31);
  host::Context ctx = mock_context();
  Result<Ltx25Model> f32 = Ltx25Model::create(ctx, dims, DType::F32, source);
  Result<Ltx25Model> bf16 = Ltx25Model::create(ctx, dims, DType::BF16, source);
  ZT_REQUIRE_OK(f32);
  ZT_REQUIRE_OK(bf16);
  ZT_CHECK(bf16.value().activation() == DType::BF16);
  Result<ModelResult> a = f32.value().run(in.view(), true);
  Result<ModelResult> b = bf16.value().run(in.view(), true);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  const double error = rel_l2(b.value().velocity, widen(a.value().velocity));
  std::printf("  bfloat16 model against the float32 model: velocity relative L2 error %.3e\n", error);
  ZT_CHECK(error < 8e-2);
  ZT_CHECK(error > 1e-5);  // storage really is bfloat16: it differs from float32
  // every block output is a bfloat16 value: its low 16 bits are zero
  for (std::uint32_t i = 0; i < dims.layers; ++i) {
    const std::string block_stage = strf("x_block%02u", i);
    for (const float v : stage(b.value(), block_stage)) {
      std::uint32_t bits;
      std::memcpy(&bits, &v, sizeof bits);
      if ((bits & 0xFFFFU) != 0U) {
        zt::record_failure(__FILE__, __LINE__, strf("block %u output holds %.9g, which is not a bfloat16 value", i, static_cast<double>(v)));
        break;
      }
    }
  }
}

ZT_TEST(ltx25_model, a_model_that_cannot_be_built_or_run_says_why) {
  const ModelDims dims = small_model();
  host::Context ctx = mock_context();
  {
    RandomModel source(dims, 1);
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, dims, DType::F16, source), Errc::Unsupported, "F16");
    ModelDims bad = dims;
    bad.layers = 0;
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::InvalidArgument, "at least one block");
    bad = dims;
    bad.timestep_channels = 15;
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::InvalidArgument, "timestep_channels");
    bad = dims;
    bad.block.context_dim = 64;
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::Unsupported, "context_dim");
    bad = dims;
    bad.in_channels = 0;
    ZT_CHECK_ERR(Ltx25Model::create(ctx, bad, DType::F32, source), Errc::InvalidArgument);
  }
  {  // a layer of the wrong shape is refused by name
    RandomModel source(dims, 1);
    source.edit(HeadLinear::TimeModulation, [](LinearWeights& w) {
      w.out_features -= 1;
      w.weight.resize(static_cast<std::size_t>(w.out_features) * w.in_features);
      w.bias.resize(w.out_features);
    });
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, dims, DType::F32, source), Errc::InvalidArgument, "adaln_single.linear");
  }
  {  // a rotated layer is not something the head has
    RandomModel source(dims, 1);
    source.edit(HeadLinear::ProjOut, [](LinearWeights& w) { w.rotation_group = 16; });
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, dims, DType::F32, source), Errc::Unsupported, "proj_out");
  }
  {  // every head layer has a bias
    RandomModel source(dims, 1);
    source.edit(HeadLinear::Patchify, [](LinearWeights& w) { w.bias.clear(); });
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, dims, DType::F32, source), Errc::InvalidArgument, "patchify_proj");
  }
  {  // a table of the wrong size
    RandomModel source(dims, 1);
    source.edit_table(dims.block.dim);
    ZT_CHECK_ERR_MSG(Ltx25Model::create(ctx, dims, DType::F32, source), Errc::InvalidArgument, "scale_shift_table");
  }

  RandomModel source(dims, 1);
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  const Inputs good = make_inputs(dims, 1, 2, 2, 3, 0.5F, 4);
  ZT_REQUIRE_OK(model.value().run(good.view(), false));
  {
    Inputs in = good;
    in.latent.pop_back();
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "latent");
    in = good;
    in.positions.pop_back();
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "positions");
    in = good;
    in.context.pop_back();
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "context");
    in = good;
    in.sigma = std::nanf("");
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "sigma");
    in = good;
    in.tokens = 0;
    in.latent.clear();
    in.positions.clear();
    ZT_CHECK_ERR(model.value().run(in.view(), false), Errc::InvalidArgument);
    in = good;
    in.context_tokens = 0;
    in.context.clear();
    ZT_CHECK_ERR(model.value().run(in.view(), false), Errc::InvalidArgument);
    // the tokens' timestep scales: a wrong count, a value that is not a number, and more runs than the model takes
    in = good;
    in.token_scale = {0.5F};
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "hold 1 values for 4 tokens");
    in = good;
    in.token_scale = {0.0F, 1.0F, std::numeric_limits<float>::infinity(), 1.0F};
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::InvalidArgument, "token 2 is not finite");
    in = make_inputs(dims, 1, 1, 17, 3, 0.5F, 4);  // seventeen tokens, each of which would be a run of its own
    for (std::uint32_t t = 0; t < in.tokens; ++t) in.token_scale.push_back((t % 2 == 0) ? 0.0F : 1.0F);
    ZT_CHECK_ERR_MSG(model.value().run(in.view(), false), Errc::Unsupported, "at most 16");
  }
  // a block that cannot be read stops the run and is named
  source.fail_block = 1;
  ZT_CHECK_ERR_MSG(model.value().run(good.view(), false), Errc::Io, "block 1");
  source.fail_block = 0xFFFFFFFFU;
  ZT_REQUIRE_OK(model.value().run(good.view(), false));  // and the model is still usable
  ZT_CHECK_EQ(source.alive, 0);
}

// ============================================================================================ the sampler around the model

// model_velocity hands the sampler's latent and the step's sigma to the model once per step, and the sampler around it is the
// model's runs composed by hand with the sampler's own pieces. The velocity has to be as long as the latent, so the synthetic
// model gets as many output channels as input channels, as the real one has (128 and 128).
ZT_TEST(ltx25_model, the_sampler_around_the_model_runs_it_once_per_step_with_that_steps_sigma_and_latent) {
  ModelDims dims = small_model();
  dims.out_channels = dims.in_channels;
  RandomModel source(dims, 23);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  const Inputs in = make_inputs(dims, 2, 2, 2, 3, 0.5F, 6);  // its sigma is replaced at every step
  const Layout layout{in.tokens, dims.in_channels};
  const std::size_t n = layout.size();

  const std::array<float, 4> schedule = {0.9F, 0.6F, 0.3F, 0.0F};
  SamplerPass pass;
  pass.sigmas = schedule;
  pass.rule = StepRule::EulerAncestral;
  SamplerInputs inputs;
  inputs.layout = layout;
  inputs.latent = in.latent;
  Lcg rng(77);
  std::vector<std::vector<float>> draws;
  for (int i = 0; i < 3; ++i) draws.push_back(random_floats(rng, n, 1.0));

  std::vector<StepInfo> observed;
  std::vector<std::size_t> observed_stages;
  ModelStepContext context{in.tokens, in.context_tokens, in.positions, in.context, true, {}};
  SamplerCallbacks callbacks;
  callbacks.velocity = model_velocity(model.value(), context, [&](const StepInfo& info, const ModelResult& result) {
    observed.push_back(info);
    observed_stages.push_back(result.stages.size());
  });
  callbacks.noise = [&](const StepInfo& info, std::span<float> out) -> Status {
    std::memcpy(out.data(), draws[info.index].data(), out.size() * sizeof(float));
    return {};
  };
  Result<SamplerResult> run = run_sampler(pass, inputs, callbacks, true);
  ZT_REQUIRE_OK(run);
  ZT_REQUIRE_EQ(run.value().trace.size(), std::size_t{3});

  // the same work by hand, the model run directly with each step's latent and sigma
  std::vector<float> latent = in.latent, denoised(n), next(n);
  for (std::uint32_t i = 0; i < 3; ++i) {
    Inputs step = in;
    step.latent = latent;
    step.sigma = schedule[i];
    Result<ModelResult> direct = model.value().run(step.view(), false);
    ZT_REQUIRE_OK(direct);
    ZT_CHECK(same_bits(run.value().trace[i].velocity, direct.value().velocity));
    ZT_REQUIRE_OK(denoised_from_velocity(layout, latent, direct.value().velocity, schedule[i], {}, {}, denoised));
    ZT_REQUIRE_OK(ancestral_step(layout, latent, denoised, draws[i], schedule[i], schedule[i + 1], AncestralParams{}, {}, {}, next));
    latent = next;
    ZT_CHECK(same_bits(run.value().trace[i].next, latent));
  }
  ZT_CHECK(same_bits(run.value().latent, latent));
  // the velocity moves from step to step, as the latent and the sigma it is a function of do
  ZT_CHECK(!same_bits(run.value().trace[0].velocity, run.value().trace[1].velocity));

  // the observer saw every step once, in order, with the stages the model captured
  ZT_REQUIRE_EQ(observed.size(), std::size_t{3});
  for (std::uint32_t i = 0; i < 3; ++i) {
    ZT_CHECK_EQ(observed[i].index, i);
    ZT_CHECK_EQ(observed[i].steps, 3U);
    ZT_CHECK_EQ(observed[i].sigma, schedule[i]);
    ZT_CHECK_EQ(observed_stages[i], expected_stage_names(dims.layers).size());
  }
  // without stage capture the model reports none, and an adapter with no observer is fine
  context.capture_stages = false;
  observed_stages.clear();
  callbacks.velocity = model_velocity(model.value(), context, [&](const StepInfo&, const ModelResult& result) { observed_stages.push_back(result.stages.size()); });
  Result<SamplerResult> lean = run_sampler(pass, inputs, callbacks);
  ZT_REQUIRE_OK(lean);
  ZT_CHECK(same_bits(lean.value().latent, run.value().latent));  // capturing stages changes nothing about the numbers
  ZT_REQUIRE_EQ(observed_stages.size(), std::size_t{3});
  for (const std::size_t count : observed_stages) ZT_CHECK_EQ(count, std::size_t{0});
  callbacks.velocity = model_velocity(model.value(), context);
  Result<SamplerResult> quiet = run_sampler(pass, inputs, callbacks);
  ZT_REQUIRE_OK(quiet);
  ZT_CHECK(same_bits(quiet.value().latent, run.value().latent));

  // the model's own refusal reaches the caller unchanged, before the sampler has spent a second step
  ModelStepContext bad = context;
  bad.positions = std::span<const float>(in.positions).first(in.positions.size() - 1);
  callbacks.velocity = model_velocity(model.value(), bad);
  ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::InvalidArgument, "positions");
  // and a block that cannot be read stops the pass, named
  source.fail_block = 2;
  callbacks.velocity = model_velocity(model.value(), context);
  ZT_CHECK_ERR_MSG(run_sampler(pass, inputs, callbacks), Errc::Io, "block 2");
  source.fail_block = 0xFFFFFFFFU;
  ZT_CHECK_EQ(source.alive, 0);
}

// A pass with held tokens: model_velocity hands the tokens' timestep scales to the model, the scales the pass forms from its mask
// and first sigma. Without them the same latent and sigma are another call.
ZT_TEST(ltx25_model, the_sampler_hands_the_token_timestep_scales_to_the_model) {
  ModelDims dims = small_model();
  dims.out_channels = dims.in_channels;
  RandomModel source(dims, 29);
  host::Context ctx = mock_context();
  Result<Ltx25Model> model = Ltx25Model::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(model);
  const Inputs in = make_inputs(dims, 2, 2, 2, 3, 0.5F, 12);  // two frames of four tokens
  const std::vector<float> mask = frame_scales({0.0F, 1.0F}, 4);
  const Result<std::vector<float>> scale = token_scale_from_mask(mask, 0.9F);
  ZT_REQUIRE_OK(scale);

  ModelStepContext held{in.tokens, in.context_tokens, in.positions, in.context, false, scale.value()};
  ModelStepContext free_pass{in.tokens, in.context_tokens, in.positions, in.context, false, {}};
  const VelocityFn with_scale = model_velocity(model.value(), held);
  const VelocityFn without = model_velocity(model.value(), free_pass);
  const StepInfo info{1, 3, 0.7F, 0.4F};
  const Result<std::vector<float>> a = with_scale(info, in.latent);
  const Result<std::vector<float>> b = without(info, in.latent);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);

  Inputs direct = in;
  direct.sigma = info.sigma;
  direct.token_scale = scale.value();
  const Result<ModelResult> by_hand = model.value().run(direct.view(), false);
  ZT_REQUIRE_OK(by_hand);
  ZT_CHECK(same_bits(a.value(), by_hand.value().velocity));
  direct.token_scale.clear();
  const Result<ModelResult> plain = model.value().run(direct.view(), false);
  ZT_REQUIRE_OK(plain);
  ZT_CHECK(same_bits(b.value(), plain.value().velocity));
  ZT_CHECK(!same_bits(a.value(), b.value()));

  // a scale list of the wrong length is the model's refusal, unchanged
  const std::vector<float> short_scale(3, 1.0F);
  ModelStepContext bad = held;
  bad.token_scale = short_scale;
  const VelocityFn refused = model_velocity(model.value(), bad);
  ZT_CHECK_ERR_MSG(refused(info, in.latent), Errc::InvalidArgument, "hold 3 values for 8 tokens");
}

// ==================================================================================== the golden's summary

// The summary of the engine's golden run is committed, so it is checked here, on every machine, against what the runner
// does: the model dimensions it was produced with and the names and order of the stages it holds. The numerical comparison
// itself needs the checkpoint and the golden file and is ltx25_transformer_golden_test.
ZT_TEST(ltx25_model, the_committed_golden_summary_agrees_with_the_default_dimensions_and_the_stage_names) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_transformer_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value& root = parsed.value();
  const json::Value* schema = root.find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string("zethus.native.ltx_transformer_golden/1"));

  const json::Value* reference = root.find("reference");
  ZT_REQUIRE(reference != nullptr);
  const json::Value* parameters = reference->find("parameters");
  ZT_REQUIRE(parameters != nullptr);
  const auto number = [&](const char* key) {
    const json::Value* v = parameters->find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("the summary has no number '") + key + "'");
    return v->as_number().f64;
  };
  const ModelDims dims;  // the 22B model's video stream, as the runner defaults it
  ZT_CHECK_EQ(number("layers"), static_cast<double>(dims.layers));
  ZT_CHECK_EQ(number("dim"), static_cast<double>(dims.block.dim));
  ZT_CHECK_EQ(number("heads"), static_cast<double>(dims.block.heads));
  ZT_CHECK_EQ(number("head_dim"), static_cast<double>(dims.block.head_dim));
  ZT_CHECK_EQ(number("ffn_dim"), static_cast<double>(dims.block.ff_dim));
  ZT_CHECK_EQ(number("in_channels"), static_cast<double>(dims.in_channels));
  ZT_CHECK_EQ(number("out_channels"), static_cast<double>(dims.out_channels));
  ZT_CHECK_EQ(number("timestep_scale_multiplier"), static_cast<double>(dims.timestep_scale));
  ZT_CHECK_EQ(number("positional_embedding_theta"), dims.rope_theta);
  ZT_CHECK_NEAR(number("norm_eps"), static_cast<double>(dims.block.norm_eps), 1e-12);
  const json::Value* max_pos = parameters->find("max_pos");
  ZT_REQUIRE(max_pos != nullptr && max_pos->is_array());
  ZT_REQUIRE_EQ(max_pos->as_array().size(), dims.rope_max_pos.size());
  for (std::size_t i = 0; i < dims.rope_max_pos.size(); ++i) ZT_CHECK_EQ(max_pos->as_array()[i].as_number().f64, static_cast<double>(dims.rope_max_pos[i]));
  const json::Value* middle = parameters->find("use_middle_indices_grid");
  ZT_REQUIRE(middle != nullptr && middle->is_bool());
  ZT_CHECK_EQ(middle->as_bool(), dims.rope_middle_grid);

  // the stages, in the runner's order and under its names
  const json::Value* goldens = root.find("golden");
  ZT_REQUIRE(goldens != nullptr);
  const json::Value* entry = goldens->find("ltx25_transformer_t64_s32");
  ZT_REQUIRE(entry != nullptr);
  const json::Value* order = entry->find("stage_order");
  ZT_REQUIRE(order != nullptr && order->is_array());
  const std::vector<std::string> want = expected_stage_names(dims.layers);
  ZT_REQUIRE_EQ(order->as_array().size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_REQUIRE(order->as_array()[i].is_string());
    ZT_CHECK_EQ(order->as_array()[i].as_string(), want[i]);
  }
  // and the engine's own bfloat16 noise figure exists for every stage the bfloat16 policy judges by it
  const json::Value* noise = entry->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr);
  for (const std::string& name : want) {
    if (name == "t_proj" || name == "cos" || name == "sin") continue;  // formed in float32 in every run, judged by the float32 rule
    const json::Value* figure = noise->find(name);
    if (figure == nullptr || figure->find("rel_l2") == nullptr) zt::record_failure(__FILE__, __LINE__, "no bfloat16 noise figure for stage " + name);
  }
}

// The same for the audio stream's golden (native/tools/ltx_audio_golden.py): the dimensions it was produced with, the one position
// axis, the names and order of the stages its forward holds, the engine's bfloat16 noise figure of each, and the per-step figures
// of its chain. The numerical comparison needs the checkpoint and the golden files and is ltx25_audio_golden_test.
ZT_TEST(ltx25_model, the_committed_audio_golden_summary_agrees_with_the_audio_stream_dimensions_and_the_stage_names) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_audio_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value& root = parsed.value();
  const json::Value* schema = root.find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), std::string("zethus.native.ltx_audio_golden/1"));

  const json::Value* reference = root.find("reference");
  ZT_REQUIRE(reference != nullptr);
  const json::Value* summary_dims = reference->find("dims");
  ZT_REQUIRE(summary_dims != nullptr);
  const auto number = [](const json::Value& where, const char* key) {
    const json::Value* v = where.find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("the summary has no number '") + key + "'");
    return v->as_number().f64;
  };
  const ModelDims dims = audio_stream_dims();
  ZT_CHECK_EQ(number(*summary_dims, "layers"), static_cast<double>(dims.layers));
  ZT_CHECK_EQ(number(*summary_dims, "dim"), static_cast<double>(dims.block.dim));
  ZT_CHECK_EQ(number(*summary_dims, "heads"), static_cast<double>(dims.block.heads));
  ZT_CHECK_EQ(number(*summary_dims, "head_dim"), static_cast<double>(dims.block.head_dim));
  ZT_CHECK_EQ(number(*summary_dims, "context_dim"), static_cast<double>(dims.block.context_dim));
  ZT_CHECK_EQ(number(*summary_dims, "ffn_dim"), static_cast<double>(dims.block.ff_dim));
  ZT_CHECK_EQ(number(*summary_dims, "in_channels"), static_cast<double>(dims.in_channels));
  ZT_CHECK_EQ(number(*summary_dims, "out_channels"), static_cast<double>(dims.out_channels));
  const json::Value* max_pos = summary_dims->find("max_pos");
  ZT_REQUIRE(max_pos != nullptr && max_pos->is_array());
  ZT_REQUIRE_EQ(max_pos->as_array().size(), static_cast<std::size_t>(dims.rope_axes));
  for (std::size_t i = 0; i < dims.rope_axes; ++i) ZT_CHECK_EQ(max_pos->as_array()[i].as_number().f64, static_cast<double>(dims.rope_max_pos[i]));
  const json::Value* ff_bias = summary_dims->find("ff_bias");
  ZT_REQUIRE(ff_bias != nullptr && ff_bias->is_bool());
  ZT_CHECK(ff_bias->as_bool());  // the audio feed-forward has biases, the video one has none
  const json::Value* rope = reference->find("rope");
  ZT_REQUIRE(rope != nullptr);
  ZT_CHECK_EQ(number(*rope, "axes"), static_cast<double>(dims.rope_axes));
  ZT_CHECK_EQ(number(*rope, "positional_embedding_theta"), dims.rope_theta);
  const json::Value* middle = rope->find("use_middle_indices_grid");
  ZT_REQUIRE(middle != nullptr && middle->is_bool());
  ZT_CHECK_EQ(middle->as_bool(), dims.rope_middle_grid);
  ZT_CHECK_EQ(number(*reference, "timestep_scale_multiplier"), static_cast<double>(dims.timestep_scale));
  ZT_CHECK_NEAR(number(*reference, "norm_eps"), static_cast<double>(dims.block.norm_eps), 1e-12);

  // the forward's stages, in the runner's order and under its names: the video stream's
  const json::Value* goldens = root.find("golden");
  ZT_REQUIRE(goldens != nullptr);
  const json::Value* entry = goldens->find("ltx25_audio_t125_s32");
  ZT_REQUIRE(entry != nullptr);
  const json::Value* order = entry->find("stage_order");
  ZT_REQUIRE(order != nullptr && order->is_array());
  const std::vector<std::string> want = expected_stage_names(dims.layers);
  ZT_REQUIRE_EQ(order->as_array().size(), want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    ZT_REQUIRE(order->as_array()[i].is_string());
    ZT_CHECK_EQ(order->as_array()[i].as_string(), want[i]);
  }
  const json::Value* noise = entry->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr);
  for (const std::string& name : want) {
    if (name == "t_proj" || name == "cos" || name == "sin") continue;  // formed in float32 in every run, judged by the float32 rule
    const json::Value* figure = noise->find(name);
    if (figure == nullptr || figure->find("rel_l2") == nullptr) zt::record_failure(__FILE__, __LINE__, "no bfloat16 noise figure for stage " + name);
  }

  // the chain: eight steps, and the engine's own bfloat16 figure for each step's latent, velocity and estimate
  const json::Value* chain = root.find("chain");
  ZT_REQUIRE(chain != nullptr);
  const json::Value* chain_noise = chain->find("engine_bf16_vs_f32");
  ZT_REQUIRE(chain_noise != nullptr && chain_noise->is_object());
  for (const char* quantity : {"latent_after_step", "velocity", "denoised"}) {
    const json::Value* list = chain_noise->find(quantity);
    ZT_REQUIRE(list != nullptr && list->is_array());
    ZT_CHECK_EQ(list->as_array().size(), static_cast<std::size_t>(8));
    for (const json::Value& figure : list->as_array()) ZT_CHECK(figure.find("rel_l2") != nullptr && figure.find("rel_l2")->is_number());
  }
}

// ====================================================================================== the checkpoint source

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

}  // namespace

ZT_TEST(ltx25_model, the_checkpoint_source_reads_the_heads_keys) {
  // The layer names are the checkpoint's own; this is the one place they are spelled out a second time.
  const char* const stems[kHeadLinearCount] = {"patchify_proj",
                                               "adaln_single.emb.timestep_embedder.linear_1",
                                               "adaln_single.emb.timestep_embedder.linear_2",
                                               "adaln_single.linear",
                                               "prompt_adaln_single.emb.timestep_embedder.linear_1",
                                               "prompt_adaln_single.emb.timestep_embedder.linear_2",
                                               "prompt_adaln_single.linear",
                                               "proj_out"};
  for (std::size_t i = 0; i < kHeadLinearCount; ++i) ZT_CHECK_EQ(std::string(head_linear_name(static_cast<HeadLinear>(i))), std::string(stems[i]));

  // a file with one BF16 head layer, the F32 output table and a vector in block 1
  const std::string prefix = "model.diffusion_model.";
  std::vector<TensorSpec> tensors = {
      {prefix + "patchify_proj.weight", "BF16", {3, 2}, bf16_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F})},
      {prefix + "patchify_proj.bias", "BF16", {3}, bf16_bytes({0.5F, -0.5F, 0.25F})},
      {prefix + "scale_shift_table", "F32", {2, 3}, f32_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F})},
      {prefix + "transformer_blocks.1.attn1.q_norm.weight", "F32", {4}, f32_bytes({0.5F, 1.5F, 2.5F, 3.5F})},
  };
  const std::filesystem::path path = write_safetensors("model_source.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointModelSource source(file.value());

  Result<LinearWeights> patchify = source.head_linear(HeadLinear::Patchify);
  ZT_REQUIRE_OK(patchify);
  ZT_CHECK_EQ(patchify.value().out_features, 3U);
  ZT_CHECK_EQ(patchify.value().in_features, 2U);
  ZT_CHECK_EQ(patchify.value().rotation_group, 0U);
  ZT_REQUIRE_EQ(patchify.value().weight.size(), 6U);
  ZT_CHECK_EQ(patchify.value().weight[5], 6.0F);
  ZT_REQUIRE_EQ(patchify.value().bias.size(), 3U);
  ZT_CHECK_EQ(patchify.value().bias[1], -0.5F);

  Result<std::vector<float>> table = source.output_table();
  ZT_REQUIRE_OK(table);
  ZT_REQUIRE_EQ(table.value().size(), 6U);
  ZT_CHECK_EQ(table.value()[4], 5.0F);

  Result<std::unique_ptr<BlockWeightSource>> block = source.block(1);
  ZT_REQUIRE_OK(block);
  Result<std::vector<float>> norm = block.value()->vector(VectorSlot::Attn1QNorm);
  ZT_REQUIRE_OK(norm);
  ZT_REQUIRE_EQ(norm.value().size(), 4U);
  ZT_CHECK_EQ(norm.value()[2], 2.5F);
  // the same layer of another block is not in the file
  Result<std::unique_ptr<BlockWeightSource>> other = source.block(2);
  ZT_REQUIRE_OK(other);
  ZT_CHECK_ERR_MSG(other.value()->vector(VectorSlot::Attn1QNorm), Errc::NotFound, "transformer_blocks.2.attn1.q_norm.weight");

  // a layer the file lacks is named
  ZT_CHECK_ERR_MSG(source.head_linear(HeadLinear::ProjOut), Errc::NotFound, "proj_out.weight");
}
