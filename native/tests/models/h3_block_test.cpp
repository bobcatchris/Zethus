// The MiniMax H3 block with no checkpoint: synthetic weights through the mock backend plugin, checked against a float64
// implementation of the block that is written in this file and shares no code with the one under test (it takes the Hadamard matrix
// of a ConvRot group from the LTX weight reader, which has its own tests, and nothing else). The same graph against the real
// checkpoint and the engine's golden tensors is h3_block_golden_test.
//
// What is checked, beyond every stage against the float64 definition (float32 and bfloat16 activations):
//   * the partial RoPE rotates the first 2 * pairs channels of a head and leaves the rest bit for bit as they were;
//   * the AdaLN row of a Segment is the one that modulates its tokens, and cutting a run of tokens that share a row into several
//     Segments changes nothing;
//   * the result does not depend on the attention score budget (the pieces of query rows are independent);
//   * the fused attention agrees with the dense definition within bfloat16 resolution, over a length that is not a multiple of 64;
//   * the block runs again over other sequence lengths and other Segment layouts;
//   * every refusal: malformed inputs, tables of the wrong sequence or type, a layer or a vector of the wrong shape.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::h3;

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

// ------------------------------------------------------------------------------------------------ synthetic weights

// A block of the real model's shape ratios, small: 2 heads of 16 channels, 5 rotated pairs (10 of 16 channels), a time embedding of 16.
BlockDims small_dims() {
  BlockDims d;
  d.hidden = 32;
  d.heads = 2;
  d.head_dim = 16;
  d.ffn = 24;
  d.time_dim = 16;
  d.rope_pairs = 5;
  d.norm_eps = 1e-5F;
  return d;
}

// The fused attention is written for heads of 128 channels.
BlockDims flash_dims() {
  BlockDims d;
  d.hidden = 64;
  d.heads = 2;
  d.head_dim = 128;
  d.ffn = 32;
  d.time_dim = 16;
  d.rope_pairs = 48;
  d.norm_eps = 1e-5F;
  return d;
}

struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};

// Written out here again on purpose: the block's own table must agree with it.
Shape shape_of(LinearSlot slot, const BlockDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case LinearSlot::Adaln: return {6 * 3 * d.hidden, d.time_dim};
    case LinearSlot::Qkv: return {3 * inner, d.hidden};
    case LinearSlot::Out: return {d.hidden, inner};
    case LinearSlot::Fc1: return {2 * d.ffn, d.hidden};
    case LinearSlot::Fc2: return {d.hidden, d.ffn};
  }
  return {0, 0};
}

std::uint32_t width_of(VectorSlot slot, const BlockDims& d) {
  return slot == VectorSlot::QNorm || slot == VectorSlot::KNorm ? d.head_dim : d.hidden;
}

// ConvRot groups the synthetic layers rotate with (a power of four that divides the layer's input): the AdaLN's and the feed-forward
// output's differ from the others', as the real model's do (64 and 256).
std::uint32_t group_of(LinearSlot slot, const BlockDims& d) {
  const std::uint32_t in = shape_of(slot, d).in;
  const std::uint32_t wanted = slot == LinearSlot::Adaln || slot == LinearSlot::Fc2 ? 16 : 64;
  std::uint32_t group = wanted;
  while (group > 4 && in % group != 0) group /= 4;
  return in % group == 0 ? group : 0;
}

class SyntheticWeights final : public BlockWeightSource {
 public:
  SyntheticWeights(const BlockDims& d, std::uint64_t seed) {
    Lcg rng(seed);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      const Shape s = shape_of(slot, d);
      LinearWeights& w = linears_[i];
      w.out_features = s.out;
      w.in_features = s.in;
      w.rotation_group = group_of(slot, d);
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
      if (slot == LinearSlot::Adaln) w.bias = random_floats(rng, s.out, 0.3);  // the checkpoint's only biased layer
    }
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      vectors_[i] = random_floats(rng, width_of(static_cast<VectorSlot>(i), d), 0.2);
      for (float& v : vectors_[i]) v += 1.0F;
    }
  }

  Result<LinearWeights> linear(LinearSlot slot) override { return linears_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> vector(VectorSlot slot) override { return vectors_[static_cast<std::size_t>(slot)]; }

  const LinearWeights& layer(LinearSlot slot) const { return linears_[static_cast<std::size_t>(slot)]; }
  const std::vector<float>& vec(VectorSlot slot) const { return vectors_[static_cast<std::size_t>(slot)]; }

 private:
  std::array<LinearWeights, kLinearSlotCount> linears_;
  std::array<std::vector<float>, kVectorSlotCount> vectors_;
};

// What the base source holds with one layer or one vector edited, for the refusal tests.
class EditedWeights final : public BlockWeightSource {
 public:
  EditedWeights(SyntheticWeights& base, LinearSlot layer, void (*edit_layer)(LinearWeights&), VectorSlot vector,
                void (*edit_vector)(std::vector<float>&))
      : base_(base), layer_(layer), edit_layer_(edit_layer), vector_(vector), edit_vector_(edit_vector) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    Result<LinearWeights> w = base_.linear(slot);
    if (w && slot == layer_ && edit_layer_ != nullptr) edit_layer_(w.value());
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override {
    Result<std::vector<float>> v = base_.vector(slot);
    if (v && slot == vector_ && edit_vector_ != nullptr) edit_vector_(v.value());
    return v;
  }

 private:
  SyntheticWeights& base_;
  LinearSlot layer_;
  void (*edit_layer_)(LinearWeights&);
  VectorSlot vector_;
  void (*edit_vector_)(std::vector<float>&);
};

struct Sequence {
  std::uint32_t tokens{0};
  std::uint32_t temb_rows{0};
  std::vector<float> x, temb, cos, sin;
  std::vector<Segment> segments;
};

// Three Segments of different rows, over 10 tokens: rows 1 (timestep 0, text), 0 (timestep 0, video) and 5 (timestep 1, audio).
std::vector<Segment> three_segments() { return {{0, 3, 1}, {3, 2, 0}, {5, 5, 5}}; }

Sequence make_sequence(const BlockDims& d, std::uint32_t tokens, std::uint32_t temb_rows, std::vector<Segment> segments, std::uint64_t seed) {
  Lcg rng(seed);
  Sequence s;
  s.tokens = tokens;
  s.temb_rows = temb_rows;
  s.x = random_floats(rng, static_cast<std::size_t>(tokens) * d.hidden, 1.0);
  s.temb = random_floats(rng, static_cast<std::size_t>(temb_rows) * d.time_dim, 1.5);
  s.cos.resize(static_cast<std::size_t>(tokens) * d.rope_pairs);
  s.sin.resize(s.cos.size());
  for (std::size_t i = 0; i < s.cos.size(); ++i) {
    const double angle = rng.next() * 3.0;
    s.cos[i] = static_cast<float>(std::cos(angle));
    s.sin[i] = static_cast<float>(std::sin(angle));
  }
  s.segments = std::move(segments);
  return s;
}

// ---------------------------------------------------------------------------------------- the float64 definition

using Vec = std::vector<double>;

Vec to_double(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

double silu_of(double v) { return v / (1.0 + std::exp(-v)); }

// x . blockdiag(H), H the group's Hadamard matrix: the rotation a ConvRot layer applies to its input.
Vec rotate_ref(const Vec& x, std::size_t rows, std::size_t cols, std::uint32_t group) {
  Result<std::vector<float>> hadamard = ltx25::regular_hadamard(group);
  ZT_REQUIRE_OK(hadamard);
  Vec out(x.size());
  for (std::size_t g = 0; g < rows * cols / group; ++g) {
    for (std::size_t j = 0; j < group; ++j) {
      double acc = 0.0;
      for (std::size_t i = 0; i < group; ++i) acc += x[g * group + i] * static_cast<double>(hadamard.value()[i * group + j]);
      out[g * group + j] = acc;
    }
  }
  return out;
}

Vec linear_ref(const LinearWeights& w, const Vec& x, std::size_t rows) {
  const Vec in = w.rotation_group != 0 ? rotate_ref(x, rows, w.in_features, w.rotation_group) : x;
  Vec out(rows * w.out_features);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t o = 0; o < w.out_features; ++o) {
      double acc = w.bias.empty() ? 0.0 : static_cast<double>(w.bias[o]);
      for (std::size_t i = 0; i < w.in_features; ++i) {
        acc += in[r * w.in_features + i] * static_cast<double>(w.weight[o * w.in_features + i]);
      }
      out[r * w.out_features + o] = acc;
    }
  }
  return out;
}

struct Stages {
  std::map<std::string, Vec> by_name;
};

Stages reference_stages(const BlockDims& d, const SyntheticWeights& w, const Sequence& s) {
  Stages out;
  const std::size_t T = s.tokens, D = d.hidden, H = d.heads, hd = d.head_dim, in = d.inner(), F = d.ffn, P = d.rope_pairs;
  const std::size_t rows = static_cast<std::size_t>(s.temb_rows) * 3;
  const double eps = static_cast<double>(d.norm_eps);

  Vec activated = to_double(s.temb);
  for (double& v : activated) v = silu_of(v);
  const Vec ada = linear_ref(w.layer(LinearSlot::Adaln), activated, s.temb_rows);  // [rows, 6, D]
  auto chunk = [&](std::uint32_t row, std::size_t c) { return ada.data() + (static_cast<std::size_t>(row) * 6 + c) * D; };
  {
    Vec chunked(6 * rows * D);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < 6; ++c) std::copy_n(chunk(static_cast<std::uint32_t>(r), c), D, chunked.data() + (c * rows + r) * D);
    }
    out.by_name["adaln"] = std::move(chunked);
  }

  const Vec x = to_double(s.x);
  auto modulate = [&](const Vec& src, const std::vector<float>& norm, std::size_t scale_chunk, std::size_t shift_chunk) {
    Vec dst(T * D);
    for (const Segment& seg : s.segments) {
      const double* scale = chunk(seg.row, scale_chunk);
      const double* shift = chunk(seg.row, shift_chunk);
      for (std::size_t t = seg.first; t < static_cast<std::size_t>(seg.first) + seg.rows; ++t) {
        double ms = 0.0;
        for (std::size_t i = 0; i < D; ++i) ms += src[t * D + i] * src[t * D + i];
        const double inv = 1.0 / std::sqrt(ms / static_cast<double>(D) + eps);
        for (std::size_t i = 0; i < D; ++i) dst[t * D + i] = src[t * D + i] * inv * static_cast<double>(norm[i]) * (1.0 + scale[i]) + shift[i];
      }
    }
    return dst;
  };
  auto gated = [&](Vec base, const Vec& delta, std::size_t gate_chunk) {
    for (const Segment& seg : s.segments) {
      const double* gate = chunk(seg.row, gate_chunk);
      for (std::size_t t = seg.first; t < static_cast<std::size_t>(seg.first) + seg.rows; ++t) {
        for (std::size_t i = 0; i < D; ++i) base[t * D + i] += delta[t * D + i] * gate[i];
      }
    }
    return base;
  };

  const Vec n1 = modulate(x, w.vec(VectorSlot::Norm1), 1, 0);
  out.by_name["n1"] = n1;
  const Vec qkv = linear_ref(w.layer(LinearSlot::Qkv), n1, T);
  out.by_name["qkv"] = qkv;
  Vec q(T * in), k(T * in), v(T * in);
  for (std::size_t t = 0; t < T; ++t) {
    std::copy_n(qkv.data() + t * 3 * in, in, q.data() + t * in);
    std::copy_n(qkv.data() + t * 3 * in + in, in, k.data() + t * in);
    std::copy_n(qkv.data() + t * 3 * in + 2 * in, in, v.data() + t * in);
  }
  auto head_norm = [&](Vec& m, const std::vector<float>& weight) {
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t h = 0; h < H; ++h) {
        double* row = m.data() + t * in + h * hd;
        double ms = 0.0;
        for (std::size_t i = 0; i < hd; ++i) ms += row[i] * row[i];
        const double inv = 1.0 / std::sqrt(ms / static_cast<double>(hd) + eps);
        for (std::size_t i = 0; i < hd; ++i) row[i] = row[i] * inv * static_cast<double>(weight[i]);
      }
    }
  };
  head_norm(q, w.vec(VectorSlot::QNorm));
  head_norm(k, w.vec(VectorSlot::KNorm));
  out.by_name["qn"] = q;
  out.by_name["kn"] = k;
  auto rope = [&](Vec& m) {
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t h = 0; h < H; ++h) {
        double* row = m.data() + t * in + h * hd;
        for (std::size_t i = 0; i < P; ++i) {
          const double c = static_cast<double>(s.cos[t * P + i]), sn = static_cast<double>(s.sin[t * P + i]);
          const double a = row[i], b = row[i + P];
          row[i] = a * c - b * sn;
          row[i + P] = b * c + a * sn;
        }
      }
    }
  };
  rope(q);
  rope(k);
  out.by_name["qr"] = q;
  out.by_name["kr"] = k;

  Vec probs(H * T * T), core(T * in);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (std::size_t h = 0; h < H; ++h) {
    for (std::size_t tq = 0; tq < T; ++tq) {
      double* p = probs.data() + (h * T + tq) * T;
      double peak = -1e300;
      for (std::size_t tk = 0; tk < T; ++tk) {
        double acc = 0.0;
        for (std::size_t i = 0; i < hd; ++i) acc += q[tq * in + h * hd + i] * k[tk * in + h * hd + i];
        p[tk] = acc * scale;
        peak = std::max(peak, p[tk]);
      }
      double sum = 0.0;
      for (std::size_t tk = 0; tk < T; ++tk) sum += (p[tk] = std::exp(p[tk] - peak));
      for (std::size_t tk = 0; tk < T; ++tk) p[tk] /= sum;
      for (std::size_t i = 0; i < hd; ++i) {
        double acc = 0.0;
        for (std::size_t tk = 0; tk < T; ++tk) acc += p[tk] * v[tk * in + h * hd + i];
        core[tq * in + h * hd + i] = acc;
      }
    }
  }
  out.by_name["probs"] = probs;
  out.by_name["core"] = core;
  const Vec attn_out = linear_ref(w.layer(LinearSlot::Out), core, T);
  out.by_name["attn_out"] = attn_out;
  const Vec x1 = gated(x, attn_out, 2);
  out.by_name["x1"] = x1;

  const Vec n2 = modulate(x1, w.vec(VectorSlot::Norm2), 4, 3);
  out.by_name["n2"] = n2;
  const Vec fc1 = linear_ref(w.layer(LinearSlot::Fc1), n2, T);
  out.by_name["fc1"] = fc1;
  Vec act(T * F);
  for (std::size_t t = 0; t < T; ++t) {
    for (std::size_t j = 0; j < F; ++j) act[t * F + j] = silu_of(fc1[t * 2 * F + j]) * fc1[t * 2 * F + F + j];
  }
  out.by_name["act"] = act;
  const Vec mlp_out = linear_ref(w.layer(LinearSlot::Fc2), act, T);
  out.by_name["mlp_out"] = mlp_out;
  out.by_name["out"] = gated(x1, mlp_out, 5);
  return out;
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

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) { return rel_l2(got, to_double(want)); }

// ------------------------------------------------------------------------------------------------------ the runs

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

const char* const kStages[] = {"adaln", "n1", "qkv", "qn", "kn", "qr", "kr", "probs", "core", "attn_out", "x1", "n2", "fc1", "act", "mlp_out", "out"};

struct Run {
  BlockResult result;
  std::map<std::string, std::vector<float>> stages;
};

Run run_block(host::Context& ctx, const BlockDims& d, DType act, BlockWeightSource& weights, const Sequence& s, Attention attention,
              BlockOptions options = {}, bool capture = true, AttentionProvider* provider = nullptr, std::uint32_t layer = 0) {
  Result<H3Block> block = H3Block::create(ctx, d, act, weights, options);
  ZT_REQUIRE_OK(block);
  Result<RopeTables> rope = RopeTables::create(ctx, d, act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  BlockInputs in;
  in.tokens = s.tokens;
  in.x = s.x;
  in.time_embedding = s.temb;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = attention;
  in.provider = provider;
  in.layer = layer;
  Result<BlockResult> result = block.value().run(in, capture);
  ZT_REQUIRE_OK(result);
  Run run;
  run.result = std::move(result).value();
  for (BlockStage& stage : run.result.stages) run.stages[stage.name] = stage.values;
  return run;
}

// ---------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_block, slot_names_are_the_checkpoints) {
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Adaln)), std::string("adaln_proj.linear"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Qkv)), std::string("attn.qkv_proj"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Out)), std::string("attn.out_proj"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Fc1)), std::string("mlp.fc1"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Fc2)), std::string("mlp.fc2"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::Norm1)), std::string("norm1.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::Norm2)), std::string("norm2.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::QNorm)), std::string("attn.q_norm.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::KNorm)), std::string("attn.k_norm.weight"));
}

// The default dims are the real model's: the numbers the manifest and the golden record.
ZT_TEST(h3_block, default_dims_are_the_models) {
  const BlockDims d;
  ZT_CHECK_EQ(d.hidden, 5376u);
  ZT_CHECK_EQ(d.heads, 56u);
  ZT_CHECK_EQ(d.head_dim, 128u);
  ZT_CHECK_EQ(d.inner(), 7168u);
  ZT_CHECK_EQ(d.ffn, 14336u);
  ZT_CHECK_EQ(d.time_dim, 2688u);
  ZT_CHECK_EQ(d.rope_pairs, 48u);
  ZT_CHECK_EQ(shape_of(LinearSlot::Adaln, d).out, 96768u);
}

ZT_TEST(h3_block, float32_matches_a_float64_definition) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 11);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 101);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);

  ZT_REQUIRE_EQ(run.result.stages.size(), std::size(kStages));
  for (std::size_t i = 0; i < std::size(kStages); ++i) ZT_CHECK_EQ(run.result.stages[i].name, std::string(kStages[i]));
  for (const char* name : kStages) {
    const auto got = run.stages.find(name);
    ZT_REQUIRE(got != run.stages.end());
    const double rel = rel_l2(got->second, want.by_name.at(name));
    std::printf("  f32  %-9s rel_l2 %.3e\n", name, rel);
    if (!(rel <= 2e-5)) zt::record_failure(__FILE__, __LINE__, strf("stage %s: rel_l2 %.3e exceeds 2e-5", name, rel));
  }
  ZT_CHECK_EQ(run.result.x.size(), static_cast<std::size_t>(10) * d.hidden);
  ZT_CHECK(run.result.seconds >= 0.0);
}

ZT_TEST(h3_block, bfloat16_stays_near_a_float64_definition) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 11);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 101);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);
  // bfloat16 has 8 bits of significand: every rounded value is off by up to 2^-9, and the errors add up over a block of seven products
  for (const char* name : {"n1", "qkv", "core", "attn_out", "x1", "n2", "act", "mlp_out", "out"}) {
    const double rel = rel_l2(run.stages.at(name), want.by_name.at(name));
    std::printf("  bf16 %-9s rel_l2 %.3e\n", name, rel);
    if (!(rel <= 5e-2)) zt::record_failure(__FILE__, __LINE__, strf("bf16 stage %s: rel_l2 %.3e exceeds 5e-2", name, rel));
  }
}

ZT_TEST(h3_block, the_partial_rope_rotates_only_the_named_channels) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 12);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 102);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const std::size_t T = s.tokens, in = d.inner(), hd = d.head_dim, P = d.rope_pairs;
  for (const auto& pair : {std::pair<const char*, const char*>{"qn", "qr"}, {"kn", "kr"}}) {
    const std::vector<float>& before = run.stages.at(pair.first);
    const std::vector<float>& after = run.stages.at(pair.second);
    std::size_t untouched = 0, mismatched = 0;
    double worst = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t h = 0; h < d.heads; ++h) {
        const std::size_t base = t * in + h * hd;
        for (std::size_t c = 2 * P; c < hd; ++c) {  // the channels past the rotated ones: not a bit different
          ++untouched;
          if (std::memcmp(&before[base + c], &after[base + c], sizeof(float)) != 0) ++mismatched;
        }
        for (std::size_t i = 0; i < P; ++i) {  // the rotated pairs, by the definition
          const double cs = static_cast<double>(s.cos[t * P + i]), sn = static_cast<double>(s.sin[t * P + i]);
          const double a = before[base + i], b = before[base + i + P];
          worst = std::max(worst, std::fabs(after[base + i] - (a * cs - b * sn)));
          worst = std::max(worst, std::fabs(after[base + i + P] - (b * cs + a * sn)));
        }
      }
    }
    ZT_CHECK(untouched > 0);
    ZT_CHECK_EQ(mismatched, static_cast<std::size_t>(0));
    ZT_CHECK(worst <= 1e-6);
  }
}

ZT_TEST(h3_block, a_segment_takes_its_own_adaln_row) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 13);
  const Sequence base = make_sequence(d, 10, 2, {{0, 10, 0}}, 103);
  Sequence other = base;
  other.segments = {{0, 10, 4}};
  host::Context ctx = mock_context();
  const Run a = run_block(ctx, d, DType::F32, weights, base, Attention::Dense, {}, false);
  const Run b = run_block(ctx, d, DType::F32, weights, other, Attention::Dense, {}, false);
  ZT_CHECK(rel_l2(a.result.x, b.result.x) > 1e-3);  // another row modulates differently

  // cutting a run of tokens that share a row into pieces changes nothing, not a bit
  Sequence cut = other;
  cut.segments = {{0, 1, 4}, {1, 4, 4}, {5, 5, 4}};
  const Run c = run_block(ctx, d, DType::F32, weights, cut, Attention::Dense, {}, false);
  ZT_CHECK(b.result.x == c.result.x);

  // and each token is modulated by its own row: the same tokens with two rows match the float64 definition
  const Sequence mixed = make_sequence(d, 10, 2, {{0, 6, 3}, {6, 4, 2}}, 103);
  const Run m = run_block(ctx, d, DType::F32, weights, mixed, Attention::Dense);
  const Stages want = reference_stages(d, weights, mixed);
  ZT_CHECK(rel_l2(m.stages.at("out"), want.by_name.at("out")) <= 2e-5);
}

ZT_TEST(h3_block, the_score_budget_does_not_change_the_result) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 14);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 104);
  host::Context ctx = mock_context();
  BlockOptions tiny;
  tiny.score_budget_elements = 1;  // one query row per piece
  const Run whole = run_block(ctx, d, DType::F32, weights, s, Attention::Dense, {}, false);
  const Run pieces = run_block(ctx, d, DType::F32, weights, s, Attention::Dense, tiny, false);
  ZT_CHECK(whole.result.x == pieces.result.x);
  const Run whole16 = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, {}, false);
  const Run pieces16 = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, tiny, false);
  ZT_CHECK(whole16.result.x == pieces16.result.x);
}

ZT_TEST(h3_block, the_fused_attention_agrees_with_the_dense_definition) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 15);
  // 70 tokens: not a multiple of 64, so the value transpose scratch is padded
  const Sequence s = make_sequence(d, 70, 2, {{0, 20, 1}, {20, 50, 2}}, 105);
  host::Context ctx = mock_context();
  const Run dense = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, {}, false);
  const Run fused = run_block(ctx, d, DType::BF16, weights, s, Attention::Flash, {}, false);
  const double rel = rel_l2(fused.result.x, dense.result.x);
  std::printf("  fused vs dense (bf16, 70 tokens): rel_l2 %.3e\n", rel);
  ZT_CHECK(rel <= 2e-2);

  // the float32 run with the dense attention is the float64 definition: the fused one is judged by the dense one, not by itself
  const Run dense32 = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);
  ZT_CHECK(rel_l2(dense32.stages.at("out"), want.by_name.at("out")) <= 2e-5);
  ZT_CHECK(rel_l2(fused.result.x, want.by_name.at("out")) <= 5e-2);
}

// An attention provider that asks the backend for the fused operation itself and keeps what it was told: the seam the sparse module
// plugs into, in miniature. Its result must be the block's own FLASH result to the bit, because it is the same operation on the same
// buffers.
class FlashProvider final : public AttentionProvider {
 public:
  Status attend(const AttentionCall& call) override {
    ++calls;
    last = call;
    if (call.context == nullptr || call.q == nullptr || call.k == nullptr || call.v == nullptr || call.out == nullptr) {
      return make_error(Errc::InvalidArgument, "the block handed the provider an empty call");
    }
    const std::uint64_t rounded = (static_cast<std::uint64_t>(call.tokens) + 63u) / 64u * 64u;
    Result<host::Buffer> scratch = call.context->allocate(static_cast<std::uint64_t>(call.heads) * call.head_dim * rounded * sizeof(std::uint16_t));
    if (!scratch) return std::move(scratch).take_error();
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_FLASH_ATTN;
    d.dtype = ZETHUS_DTYPE_BF16;
    d.rows = call.tokens;
    d.heads = call.heads;
    d.head_dim = call.head_dim;
    d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(call.head_dim));
    d.attn_batch = 1;
    d.attn_key_rows = call.tokens;
    const host::BufferRef refs[] = {{call.q, 0}, {call.k, 0}, {call.v, 0}, {call.out, 0}, {&scratch.value(), 0}};
    if (Status s = call.context->op(d, refs); !s.ok()) return s;
    return call.context->synchronize();  // the scratch is freed when this function returns
  }

  int calls{0};
  AttentionCall last;
};

ZT_TEST(h3_block, a_provided_attention_is_told_its_layer_and_shape_and_matches_the_fused_one) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 18);
  const Sequence s = make_sequence(d, 70, 2, {{0, 20, 1}, {20, 50, 2}}, 107);
  host::Context ctx = mock_context();
  const Run fused = run_block(ctx, d, DType::BF16, weights, s, Attention::Flash, {}, false);
  FlashProvider provider;
  const Run provided = run_block(ctx, d, DType::BF16, weights, s, Attention::Provided, {}, false, &provider, 37);
  ZT_CHECK_EQ(provider.calls, 1);
  ZT_CHECK_EQ(provider.last.layer, 37u);
  ZT_CHECK_EQ(provider.last.tokens, 70u);
  ZT_CHECK_EQ(provider.last.heads, d.heads);
  ZT_CHECK_EQ(provider.last.head_dim, d.head_dim);
  ZT_CHECK(provider.last.activation == DType::BF16);
  ZT_REQUIRE_EQ(provided.result.x.size(), fused.result.x.size());
  std::size_t differing = 0;
  for (std::size_t i = 0; i < fused.result.x.size(); ++i) differing += provided.result.x[i] != fused.result.x[i] ? 1u : 0u;
  ZT_CHECK_EQ(differing, 0u);  // the same operation on the same buffers

  // a second run asks again, with the layer it is given
  const Run again = run_block(ctx, d, DType::BF16, weights, s, Attention::Provided, {}, false, &provider, 3);
  ZT_CHECK_EQ(provider.calls, 2);
  ZT_CHECK_EQ(provider.last.layer, 3u);
  (void)again;
}

ZT_TEST(h3_block, a_provided_attention_without_a_provider_is_refused_and_a_provider_failure_names_the_attention) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 19);
  const Sequence s = make_sequence(d, 40, 1, {{0, 40, 0}}, 108);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::BF16, weights);
  ZT_REQUIRE_OK(block);
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::BF16, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  BlockInputs in;
  in.tokens = s.tokens;
  in.x = s.x;
  in.time_embedding = s.temb;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Provided;
  ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "provider");

  // a provider that fails: the error comes back through the block with the stage that was running
  class Failing final : public AttentionProvider {
   public:
    Status attend(const AttentionCall&) override { return make_error(Errc::Unsupported, "no sparse tables for this layer"); }
  } failing;
  in.provider = &failing;
  Result<BlockResult> result = block.value().run(in, false);
  ZT_CHECK(!result);
  if (!result) {
    ZT_CHECK(result.error().message.find("no sparse tables for this layer") != std::string::npos);
    ZT_CHECK(result.error().message.find("attention") != std::string::npos);
  }
}

ZT_TEST(h3_block, runs_again_over_other_lengths_and_layouts) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 16);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  struct Case {
    std::uint32_t tokens, temb_rows;
    std::vector<Segment> segments;
  };
  const Case cases[] = {
      {10, 2, three_segments()},
      {7, 1, {{0, 7, 2}}},
      {13, 3, {{0, 4, 8}, {4, 1, 0}, {5, 8, 4}}},
      {10, 2, three_segments()},  // back to the first, after the scratch was resized twice
  };
  std::uint64_t seed = 200;
  for (const Case& c : cases) {
    const Sequence s = make_sequence(d, c.tokens, c.temb_rows, c.segments, seed++);
    Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    Result<BlockResult> result = block.value().run(in, false);
    ZT_REQUIRE_OK(result);
    const Stages want = reference_stages(d, weights, s);
    const double rel = rel_l2(result.value().x, want.by_name.at("out"));
    std::printf("  %u tokens, %u time rows, %zu segments: rel_l2 %.3e\n", c.tokens, c.temb_rows, c.segments.size(), rel);
    ZT_CHECK(rel <= 2e-5);
  }
}

ZT_TEST(h3_block, refuses_malformed_inputs) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 17);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 106);
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  Result<RopeTables> rope_other = RopeTables::create(ctx, d, DType::F32, 9, std::span<const float>(s.cos).first(9 * d.rope_pairs),
                                                     std::span<const float>(s.sin).first(9 * d.rope_pairs));
  ZT_REQUIRE_OK(rope_other);
  Result<RopeTables> rope_bf16 = RopeTables::create(ctx, d, DType::BF16, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope_bf16);

  const auto inputs = [&]() {
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    return in;
  };
  ZT_REQUIRE_OK(block.value().run(inputs(), false));  // the baseline is fine

  {
    BlockInputs in = inputs();
    in.tokens = 0;
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "at least one token");
  }
  {
    BlockInputs in = inputs();
    in.x = std::span<const float>(s.x).first(s.x.size() - 1);
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "'x'");
  }
  {
    BlockInputs in = inputs();
    in.time_embedding = std::span<const float>(s.temb).first(s.temb.size() - 1);
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "time embedding");
  }
  {
    BlockInputs in = inputs();
    in.time_embedding = {};
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "time embedding");
  }
  const auto with_segments = [&](std::vector<Segment> segments, Errc code, const char* text) {
    BlockInputs in = inputs();
    in.segments = segments;
    Result<BlockResult> r = block.value().run(in, false);
    if (r.ok() || r.error().code != code || r.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("expected ") + text + "  -> " + zt::error_text(r));
    }
  };
  with_segments({}, Errc::InvalidArgument, "segments");
  with_segments({{0, 4, 0}, {5, 5, 0}}, Errc::InvalidArgument, "starts at token 5");     // a gap
  with_segments({{0, 6, 0}, {5, 5, 0}}, Errc::InvalidArgument, "starts at token 5");     // an overlap
  with_segments({{0, 10, 0}, {10, 1, 0}}, Errc::InvalidArgument, "cover");               // past the end
  with_segments({{0, 9, 0}}, Errc::InvalidArgument, "cover");                            // short of the end
  with_segments({{0, 0, 0}, {0, 10, 0}}, Errc::InvalidArgument, "no tokens");            // an empty segment
  with_segments({{0, 10, 6}}, Errc::InvalidArgument, "AdaLN row 6");                     // 2 time rows -> 6 AdaLN rows
  with_segments(std::vector<Segment>(kMaxSegments + 1, Segment{0, 1, 0}), Errc::InvalidArgument, "segments");
  {
    BlockInputs in = inputs();
    in.rope = nullptr;
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "RoPE tables");
  }
  {
    BlockInputs in = inputs();
    in.rope = &rope_other.value();
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "9 tokens");
  }
  {
    BlockInputs in = inputs();
    in.rope = &rope_bf16.value();
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "BF16");
  }
  {
    BlockInputs in = inputs();
    in.attention = Attention::Flash;  // float32 activations, heads of 16
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::Unsupported, "bfloat16");
  }
  ZT_CHECK_OK(block.value().run(inputs(), false));  // still usable after every refusal
}

ZT_TEST(h3_block, refuses_what_it_cannot_build) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 18);
  host::Context ctx = mock_context();

  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F16, weights), Errc::Unsupported, "F16");
  {
    BlockDims bad = d;
    bad.rope_pairs = 9;  // 18 channels in a head of 16
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "rotated pairs");
  }
  {
    BlockDims bad = d;
    bad.rope_pairs = 0;
    ZT_CHECK_ERR(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument);
  }
  {
    BlockDims bad = d;
    bad.heads = 0;
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "non-zero");
  }
  {
    BlockDims bad = d;
    bad.norm_eps = -1.0F;
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "norm_eps");
  }
  // a layer of the wrong shape
  EditedWeights short_layer(
      weights, LinearSlot::Fc1,
      [](LinearWeights& w) {
        w.out_features -= 1;
        w.weight.resize(static_cast<std::size_t>(w.out_features) * w.in_features);
      },
      VectorSlot::Norm1, nullptr);
  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F32, short_layer), Errc::InvalidArgument, "mlp.fc1");
  // a vector of the wrong width
  EditedWeights short_norm(weights, LinearSlot::Qkv, nullptr, VectorSlot::QNorm, [](std::vector<float>& v) { v.pop_back(); });
  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F32, short_norm), Errc::InvalidArgument, "attn.q_norm.weight");
  // a layer that does not divide into its ConvRot groups
  EditedWeights odd_group(
      weights, LinearSlot::Out, [](LinearWeights& w) { w.rotation_group = 5; }, VectorSlot::Norm1, nullptr);
  ZT_CHECK_ERR(H3Block::create(ctx, d, DType::F32, odd_group), Errc::InvalidArgument);
  ZT_CHECK_OK(H3Block::create(ctx, d, DType::F32, weights));  // the unedited one still builds
}

ZT_TEST(h3_block, refuses_malformed_rope_tables) {
  const BlockDims d = small_dims();
  host::Context ctx = mock_context();
  const std::vector<float> ones(10 * d.rope_pairs, 1.0F);
  ZT_CHECK_OK(RopeTables::create(ctx, d, DType::F32, 10, ones, ones));
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 0, ones, ones), Errc::InvalidArgument, "non-zero");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 10, std::span<const float>(ones).first(ones.size() - 1), ones), Errc::InvalidArgument, "each");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 10, ones, std::span<const float>(ones).first(ones.size() - 1)), Errc::InvalidArgument, "each");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F16, 10, ones, ones), Errc::Unsupported, "F16");
  BlockDims wide = d;
  wide.rope_pairs = 9;
  const std::vector<float> wide_ones(10 * 9, 1.0F);
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, wide, DType::F32, 10, wide_ones, wide_ones), Errc::InvalidArgument, "channels");
  Result<RopeTables> tables = RopeTables::create(ctx, d, DType::BF16, 10, ones, ones);
  ZT_REQUIRE_OK(tables);
  ZT_CHECK_EQ(tables.value().tokens(), 10u);
  ZT_CHECK(tables.value().activation() == DType::BF16);
}

}  // namespace
