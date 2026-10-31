// What the H3 block tests share: seeded synthetic weights of a small block with the real model's shape ratios, the float64 definition of
// the block that shares no code with the one under test, and the helpers that run a block through the mock backend plugin. The block test
// (h3_block_test.cpp) judges one block against it and the transformer test (h3_transformer_test.cpp) judges the chain of them.
#pragma once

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
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace zethus::h3::ref {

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

inline std::vector<float> random_floats(Lcg& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.next() * scale);
  return out;
}

// ------------------------------------------------------------------------------------------------ synthetic weights

// A block of the real model's shape ratios, small: 2 heads of 16 channels, 5 rotated pairs (10 of 16 channels), a time embedding of 16.
inline BlockDims small_dims() {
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
inline BlockDims flash_dims() {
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
inline Shape shape_of(LinearSlot slot, const BlockDims& d) {
  const std::uint32_t inner = d.heads * d.head_dim;
  switch (slot) {
    case LinearSlot::Adaln: return {6 * 3 * d.hidden, d.time_dim};
    case LinearSlot::Qkv: return {3 * inner, d.hidden};
    case LinearSlot::Out: return {d.hidden, inner};
    case LinearSlot::Fc1: return {2 * d.ffn, d.hidden};
    case LinearSlot::Fc2: return {d.hidden, d.ffn};
    case LinearSlot::Gate: return {inner, d.hidden};
  }
  return {0, 0};
}

inline std::uint32_t width_of(VectorSlot slot, const BlockDims& d) {
  return slot == VectorSlot::QNorm || slot == VectorSlot::KNorm ? d.head_dim : d.hidden;
}

// ConvRot groups the synthetic layers rotate with (a power of four that divides the layer's input): the AdaLN's and the feed-forward
// output's differ from the others', as the real model's do (64 and 256).
inline std::uint32_t group_of(LinearSlot slot, const BlockDims& d) {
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
    const auto make_layer = [&](LinearSlot slot) {
      const Shape s = shape_of(slot, d);
      // `at`, not `[]`: shape_of's switch has a path for a slot outside the six (it returns {0, 0}), and GCC 15 at -O3 threads that path into
      // this subscript and reports 6 into the six layers. The check is what a slot that cannot exist would meet; no slot ever does.
      LinearWeights& w = linears_.at(static_cast<std::size_t>(slot));
      w.out_features = s.out;
      w.in_features = s.in;
      w.rotation_group = group_of(slot, d);
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
      if (slot == LinearSlot::Adaln) w.bias = random_floats(rng, s.out, 0.3);  // the checkpoint's only biased layer
    };
    for (const LinearSlot slot : {LinearSlot::Adaln, LinearSlot::Qkv, LinearSlot::Out, LinearSlot::Fc1, LinearSlot::Fc2}) make_layer(slot);
    for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
      vectors_[i] = random_floats(rng, width_of(static_cast<VectorSlot>(i), d), 0.2);
      for (float& v : vectors_[i]) v += 1.0F;
    }
    make_layer(LinearSlot::Gate);  // drawn last, so the layers and vectors every older test was written against are what they were
  }

  Result<LinearWeights> linear(LinearSlot slot) override { return linears_[static_cast<std::size_t>(slot)]; }
  Result<std::vector<float>> vector(VectorSlot slot) override { return vectors_[static_cast<std::size_t>(slot)]; }

  // The AdaLN linear zeroed and its bias set so that every AdaLN row reads (shift 0, scale 0, gate 1, shift 0, scale 0, gate 1): the block
  // as the token refiner runs it, which has no modulation at all, through the AdaLN path, so that the float64 definition below covers it.
  void identity_modulation(const BlockDims& d) {
    LinearWeights& w = linears_[static_cast<std::size_t>(LinearSlot::Adaln)];
    std::fill(w.weight.begin(), w.weight.end(), 0.0F);
    w.bias.assign(w.out_features, 0.0F);
    for (std::size_t group = 0; group < w.out_features / d.hidden; ++group) {  // the output is (modality, chunk) groups of `hidden`
      const std::size_t chunk = group % kAdaChunks;
      if (chunk == 2 || chunk == 5) std::fill_n(w.bias.begin() + static_cast<std::ptrdiff_t>(group * d.hidden), d.hidden, 1.0F);
    }
  }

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
inline std::vector<Segment> three_segments() { return {{0, 3, 1}, {3, 2, 0}, {5, 5, 5}}; }

inline Sequence make_sequence(const BlockDims& d, std::uint32_t tokens, std::uint32_t temb_rows, std::vector<Segment> segments, std::uint64_t seed) {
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

inline Vec to_double(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

inline double silu_of(double v) { return v / (1.0 + std::exp(-v)); }

// x . blockdiag(H), H the group's Hadamard matrix: the rotation a ConvRot layer applies to its input.
inline Vec rotate_ref(const Vec& x, std::size_t rows, std::size_t cols, std::uint32_t group) {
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

inline Vec linear_ref(const LinearWeights& w, const Vec& x, std::size_t rows) {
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

inline Stages reference_stages(const BlockDims& d, const SyntheticWeights& w, const Sequence& s) {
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

inline double rel_l2(const std::vector<float>& got, const Vec& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

inline double rel_l2(const std::vector<float>& got, const std::vector<float>& want) { return rel_l2(got, to_double(want)); }

// ------------------------------------------------------------------------------------------------------ the runs

inline host::Context mock_context() {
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

inline Run run_block(host::Context& ctx, const BlockDims& d, DType act, BlockWeightSource& weights, const Sequence& s, Attention attention,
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

}  // namespace zethus::h3::ref
