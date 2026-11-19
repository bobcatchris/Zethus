// The LTX 2.5 block, its weight reader and the ConvRot rules, with no checkpoint: synthetic weights through the mock backend
// plugin, checked against a float64 implementation of the block that is written in this file and shares no code with the
// one under test. The same graph against the real checkpoint and the engine's golden tensors is ltx25_block_golden_test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "../../core/src/ltx25_weight_load.hpp"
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

// ------------------------------------------------------------------------------------------------ synthetic weights

BlockDims small_dims() {
  BlockDims d;
  d.dim = 32;
  d.heads = 2;
  d.head_dim = 16;
  d.ff_dim = 64;
  d.context_dim = 32;
  d.norm_eps = 1e-6F;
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

class SyntheticWeights final : public BlockWeightSource {
 public:
  // Quantized layers rotate with `group`; the gates and the feed-forward are as in the checkpoint (gates plain, the video
  // stream's feed-forward without bias, the audio stream's with one: `feed_forward_bias`).
  SyntheticWeights(const BlockDims& d, std::uint32_t group, std::uint64_t seed, bool feed_forward_bias = false) : dims_(d) {
    Lcg rng(seed);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      const Shape s = shape_of(slot, d);
      LinearWeights& w = linears_[i];
      w.out_features = s.out;
      w.in_features = s.in;
      const bool gate = slot == LinearSlot::Attn1Gate || slot == LinearSlot::Attn2Gate;
      const bool ff = slot == LinearSlot::FfIn || slot == LinearSlot::FfOut;
      w.rotation_group = gate ? 0 : group;
      w.weight = random_floats(rng, static_cast<std::size_t>(s.out) * s.in, 1.6 / std::sqrt(static_cast<double>(s.in)));
      if (!ff || feed_forward_bias) w.bias = random_floats(rng, s.out, 0.2);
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

  const LinearWeights& layer(LinearSlot slot) const { return linears_[static_cast<std::size_t>(slot)]; }
  const std::vector<float>& vec(VectorSlot slot) const { return vectors_[static_cast<std::size_t>(slot)]; }
  std::array<LinearWeights, kLinearSlotCount>& layers() { return linears_; }

 private:
  BlockDims dims_;
  std::array<LinearWeights, kLinearSlotCount> linears_;
  std::array<std::vector<float>, kVectorSlotCount> vectors_;
};

// A source that hands out what the base source holds with one layer edited, for the refusal tests.
class EditedWeights final : public BlockWeightSource {
 public:
  EditedWeights(SyntheticWeights& base, LinearSlot slot, void (*edit)(LinearWeights&)) : base_(base), slot_(slot), edit_(edit) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    Result<LinearWeights> w = base_.linear(slot);
    if (w && slot == slot_) edit_(w.value());
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 private:
  SyntheticWeights& base_;
  LinearSlot slot_;
  void (*edit_)(LinearWeights&);
};

struct Inputs {
  std::uint32_t tokens{0}, context_tokens{0};
  std::vector<float> x, context, mod, prompt_mod, cos, sin;
  std::vector<std::uint32_t> run_rows;  // empty: one run of every token

  BlockInputs view() const { return BlockInputs{tokens, context_tokens, x, context, mod, prompt_mod, cos, sin, run_rows}; }
};

// `run_rows` cuts the sequence into runs, each with its own set of nine AdaLN vectors (empty: one run).
Inputs make_inputs(const BlockDims& d, std::uint32_t tokens, std::uint32_t context_tokens, std::uint64_t seed,
                   std::vector<std::uint32_t> run_rows = {}) {
  Lcg rng(seed);
  Inputs in;
  in.tokens = tokens;
  in.context_tokens = context_tokens;
  in.run_rows = std::move(run_rows);
  in.x = random_floats(rng, static_cast<std::size_t>(tokens) * d.dim, 2.0);
  in.context = random_floats(rng, static_cast<std::size_t>(context_tokens) * d.context_dim, 2.0);
  in.mod = random_floats(rng, 9ULL * d.dim * std::max<std::size_t>(in.run_rows.size(), 1), 0.4);
  in.prompt_mod = random_floats(rng, 2ULL * d.context_dim, 0.4);
  const std::size_t table = static_cast<std::size_t>(d.heads) * tokens * (d.head_dim / 2);
  in.cos.resize(table);
  in.sin.resize(table);
  for (std::size_t i = 0; i < table; ++i) {
    const double angle = rng.next() * 3.141592653589793;
    in.cos[i] = static_cast<float>(std::cos(angle));
    in.sin[i] = static_cast<float>(std::sin(angle));
  }
  return in;
}

// ---------------------------------------------------------------------------------------- the float64 reference

using Vec = std::vector<double>;

Vec widen(const std::vector<float>& v) { return Vec(v.begin(), v.end()); }

// Entry (i, j) of the regular Hadamard matrix of a group of 4^n: the product, over the base-4 digits of i and j, of the
// 4x4 matrix with -1 on its anti-diagonal and +1 elsewhere; scaled by group^(-1/2).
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
          for (std::size_t i = 0; i < g; ++i) acc += x[r * K + block * g + i] * hadamard_entry(w.rotation_group, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j));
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

Vec modulate_ref(const Vec& x, std::size_t rows, std::size_t cols, bool rms, double eps, const Vec& scale, const Vec& shift) {
  const Vec base = rms ? rms_rows(x, rows, cols, eps) : x;
  Vec y(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) y[r * cols + c] = base[r * cols + c] * (1.0 + scale[c]) + shift[c];
  }
  return y;
}

Vec slice(const Vec& v, std::size_t from, std::size_t count) { return Vec(v.begin() + static_cast<std::ptrdiff_t>(from), v.begin() + static_cast<std::ptrdiff_t>(from + count)); }

using StageMap = std::map<std::string, Vec>;

// One attention of the block, every stage kept under the names the block uses.
Vec attention_ref(const SyntheticWeights& w, const BlockDims& d, const Inputs& in, StageMap& stages, const char* tag, bool self, LinearSlot q,
                  LinearSlot k, LinearSlot v, LinearSlot out, LinearSlot gate, VectorSlot q_norm, VectorSlot k_norm, const Vec& q_input,
                  const Vec& kv_input, std::size_t key_tokens) {
  const std::size_t T = in.tokens, H = d.heads, hd = d.head_dim, inner = H * hd;
  const std::string t = tag;
  Vec qp = linear_ref(q_input, T, w.layer(q)), kp = linear_ref(kv_input, key_tokens, w.layer(k)), vp = linear_ref(kv_input, key_tokens, w.layer(v));
  const Vec logits = linear_ref(q_input, T, w.layer(gate));
  stages["q_proj" + t] = qp;
  stages["k_proj" + t] = kp;
  stages["v_proj" + t] = vp;
  stages["gate_logits" + t] = logits;

  auto weighted = [&](const Vec& x, std::size_t rows, VectorSlot slot) {
    Vec y = rms_rows(x, rows, inner, static_cast<double>(d.norm_eps));
    const std::vector<float>& weight = w.vec(slot);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < inner; ++c) y[r * inner + c] *= static_cast<double>(weight[c]);
    }
    return y;
  };
  Vec qn = weighted(qp, T, q_norm), kn = weighted(kp, key_tokens, k_norm);
  stages["qn" + t] = qn;
  stages["kn" + t] = kn;

  auto rotate = [&](const Vec& x, std::size_t tokens) {
    Vec y = x;
    for (std::size_t h = 0; h < H; ++h) {
      for (std::size_t tok = 0; tok < tokens; ++tok) {
        for (std::size_t i = 0; i < hd / 2; ++i) {
          const double c = static_cast<double>(in.cos[(h * tokens + tok) * (hd / 2) + i]);
          const double s = static_cast<double>(in.sin[(h * tokens + tok) * (hd / 2) + i]);
          const std::size_t base = tok * inner + h * hd;
          const double a = x[base + i], b = x[base + hd / 2 + i];
          y[base + i] = a * c - b * s;
          y[base + hd / 2 + i] = b * c + a * s;
        }
      }
    }
    return y;
  };
  if (self) {
    qn = rotate(qn, T);
    kn = rotate(kn, key_tokens);
    stages["qr" + t] = qn;
    stages["kr" + t] = kn;
  }

  Vec probs(H * T * key_tokens), core(T * inner);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  for (std::size_t h = 0; h < H; ++h) {
    for (std::size_t tok = 0; tok < T; ++tok) {
      Vec row(key_tokens);
      double peak = -1e300;
      for (std::size_t u = 0; u < key_tokens; ++u) {
        double acc = 0.0;
        for (std::size_t i = 0; i < hd; ++i) acc += qn[tok * inner + h * hd + i] * kn[u * inner + h * hd + i];
        row[u] = acc * scale;
        peak = std::max(peak, row[u]);
      }
      double total = 0.0;
      for (double& e : row) total += (e = std::exp(e - peak));
      const double gate_scale = 2.0 / (1.0 + std::exp(-logits[tok * H + h]));
      for (std::size_t u = 0; u < key_tokens; ++u) probs[(h * T + tok) * key_tokens + u] = row[u] / total;
      for (std::size_t i = 0; i < hd; ++i) {
        double acc = 0.0;
        for (std::size_t u = 0; u < key_tokens; ++u) acc += probs[(h * T + tok) * key_tokens + u] * vp[u * inner + h * hd + i];
        core[tok * inner + h * hd + i] = acc * gate_scale;
      }
    }
  }
  stages["probs" + t] = probs;
  stages["core" + t] = core;
  Vec a = linear_ref(core, T, w.layer(out));
  stages["a" + t] = a;
  return a;
}

StageMap block_ref(const SyntheticWeights& w, const BlockDims& d, const Inputs& in) {
  const std::size_t T = in.tokens, S = in.context_tokens, D = d.dim, C = d.context_dim, FF = d.ff_dim;
  const double eps = static_cast<double>(d.norm_eps);
  StageMap stages;

  // the runs of tokens that share one set of AdaLN vectors: first row and rows
  std::vector<std::pair<std::size_t, std::size_t>> runs;
  if (in.run_rows.empty()) {
    runs.push_back({0, T});
  } else {
    std::size_t first = 0;
    for (const std::uint32_t rows : in.run_rows) {
      runs.push_back({first, rows});
      first += rows;
    }
  }
  const Vec ada_table = widen(w.vec(VectorSlot::ScaleShiftTable)), mod = widen(in.mod);
  Vec ada(runs.size() * 9 * D);
  for (std::size_t r = 0; r < runs.size(); ++r) {
    for (std::size_t i = 0; i < 9 * D; ++i) ada[r * 9 * D + i] = ada_table[i] + mod[r * 9 * D + i];
  }
  Vec prompt(2 * C);
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<double>(w.vec(VectorSlot::PromptScaleShiftTable)[i]) + static_cast<double>(in.prompt_mod[i]);
  auto row_of = [&](const Vec& v, std::size_t index, std::size_t width) { return slice(v, index * width, width); };
  // the stream's modulated norm, each run with its own scale and shift (slots of the nine vectors)
  auto modulate_runs = [&](const Vec& x, std::size_t scale_slot, std::size_t shift_slot) {
    Vec y(x.size());
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const auto [first, rows] = runs[r];
      const Vec part = modulate_ref(slice(x, first * D, rows * D), rows, D, true, eps, row_of(ada, r * 9 + scale_slot, D), row_of(ada, r * 9 + shift_slot, D));
      std::copy(part.begin(), part.end(), y.begin() + static_cast<std::ptrdiff_t>(first * D));
    }
    return y;
  };
  auto residual = [&](Vec x, const Vec& a, std::size_t gate_slot) {
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const Vec gate = row_of(ada, r * 9 + gate_slot, D);
      for (std::size_t row = runs[r].first; row < runs[r].first + runs[r].second; ++row) {
        for (std::size_t c = 0; c < D; ++c) x[row * D + c] += a[row * D + c] * gate[c];
      }
    }
    return x;
  };

  Vec x = widen(in.x);
  const Vec n1 = modulate_runs(x, 1, 0);
  stages["n1"] = n1;
  Vec a1 = attention_ref(w, d, in, stages, "1", true, LinearSlot::Attn1Q, LinearSlot::Attn1K, LinearSlot::Attn1V, LinearSlot::Attn1Out,
                         LinearSlot::Attn1Gate, VectorSlot::Attn1QNorm, VectorSlot::Attn1KNorm, n1, n1, T);
  x = residual(x, a1, 2);
  stages["x1"] = x;

  const Vec ctx_mod = modulate_ref(widen(in.context), S, C, false, eps, row_of(prompt, 1, C), row_of(prompt, 0, C));
  stages["ctx_mod"] = ctx_mod;
  const Vec n2 = modulate_runs(x, 7, 6);
  stages["n2"] = n2;
  Vec a2 = attention_ref(w, d, in, stages, "2", false, LinearSlot::Attn2Q, LinearSlot::Attn2K, LinearSlot::Attn2V, LinearSlot::Attn2Out,
                         LinearSlot::Attn2Gate, VectorSlot::Attn2QNorm, VectorSlot::Attn2KNorm, n2, ctx_mod, S);
  x = residual(x, a2, 8);
  stages["x2"] = x;

  const Vec nf = modulate_runs(x, 4, 3);
  stages["nf"] = nf;
  Vec h = linear_ref(nf, T, w.layer(LinearSlot::FfIn));
  stages["h1"] = h;
  for (double& v : h) v = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
  Vec f = linear_ref(h, T, w.layer(LinearSlot::FfOut));
  stages["f"] = f;
  x = residual(x, f, 5);
  stages["out"] = x;
  (void)FF;
  return stages;
}

// --------------------------------------------------------------------------------------------------------- running

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

double rel_l2(const std::vector<float>& got, const Vec& want) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - want[i];
    diff += e * e;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

// Every stage the block reports, in the engine's order and under its names.
const char* const kStageNames[] = {"n1",  "q_proj1", "k_proj1",      "v_proj1", "gate_logits1", "qn1",  "kn1",  "qr1", "kr1", "probs1",
                                   "core1", "a1",    "x1",           "ctx_mod", "n2",           "q_proj2", "k_proj2", "v_proj2",
                                   "gate_logits2", "qn2", "kn2", "probs2", "core2", "a2", "x2", "nf", "h1", "f", "out"};

}  // namespace

// ================================================================================================ ConvRot rules

ZT_TEST(ltx25_convrot, the_record_is_read_strictly) {
  const auto group_of = [](const char* text) { return parse_convrot_config(text); };
  const Result<ConvRotConfig> basic = group_of(R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})");
  ZT_REQUIRE_OK(basic);
  ZT_CHECK_EQ(basic.value().group_size, 256U);
  const Result<ConvRotConfig> dflt = group_of(R"({"format":"int8_tensorwise","convrot":true})");
  ZT_REQUIRE_OK(dflt);
  ZT_CHECK_EQ(dflt.value().group_size, 256U);
  const Result<ConvRotConfig> sixteen = group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16,"other":[1,2]})");
  ZT_REQUIRE_OK(sixteen);
  ZT_CHECK_EQ(sixteen.value().group_size, 16U);

  ZT_CHECK_ERR_MSG(group_of(R"({"format":"fp8","convrot":true})"), Errc::Unsupported, "int8_tensorwise");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":false})"), Errc::Unsupported, "convrot");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise"})"), Errc::Unsupported, "convrot");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":100})"), Errc::Unsupported, "100");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":0})"), Errc::Unsupported, "0");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":2})"), Errc::Unsupported, "2");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":2048})"), Errc::Unsupported, "2048");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":-4})"), Errc::Corrupt, "convrot_groupsize");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":"256"})"), Errc::Corrupt, "convrot_groupsize");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64.0})"), Errc::Corrupt, "convrot_groupsize");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","convrot":"yes"})"), Errc::Corrupt, "convrot");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":7,"convrot":true})"), Errc::Corrupt, "format");
  ZT_CHECK_ERR_MSG(group_of(R"({"convrot":true})"), Errc::Corrupt, "format");
  ZT_CHECK_ERR_MSG(group_of("[1, 2]"), Errc::Corrupt, "object");
  ZT_CHECK_ERR_MSG(group_of("not json"), Errc::Corrupt, "JSON");
  ZT_CHECK_ERR_MSG(group_of(""), Errc::Corrupt, "JSON");
  ZT_CHECK_ERR_MSG(group_of(R"({"format":"int8_tensorwise","format":"int8_tensorwise","convrot":true})"), Errc::Corrupt, "JSON");
}

ZT_TEST(ltx25_convrot, the_hadamard_matrix_is_orthonormal_and_follows_its_definition) {
  for (const std::uint32_t group : {4U, 16U, 64U, 256U}) {
    const Result<std::vector<float>> h = regular_hadamard(group);
    ZT_REQUIRE_OK(h);
    ZT_REQUIRE_EQ(h.value().size(), static_cast<std::size_t>(group) * group);
    for (std::uint32_t i = 0; i < group; ++i) {
      for (std::uint32_t j = 0; j < group; ++j) {
        // the value, not just the sign: an exact power of two, the same in every float type
        if (h.value()[static_cast<std::size_t>(i) * group + j] != static_cast<float>(hadamard_entry(group, i, j))) {
          ZT_CHECK_EQ(h.value()[static_cast<std::size_t>(i) * group + j], static_cast<float>(hadamard_entry(group, i, j)));
          return;
        }
      }
    }
    // H H^T = I, in float64
    double worst = 0.0;
    for (std::uint32_t i = 0; i < group; ++i) {
      for (std::uint32_t j = 0; j < group; ++j) {
        double acc = 0.0;
        for (std::uint32_t k = 0; k < group; ++k) {
          acc += static_cast<double>(h.value()[static_cast<std::size_t>(i) * group + k]) * static_cast<double>(h.value()[static_cast<std::size_t>(j) * group + k]);
        }
        worst = std::max(worst, std::fabs(acc - (i == j ? 1.0 : 0.0)));
      }
    }
    ZT_CHECK(worst < 1e-12);
  }
  // the 4x4 base case, entry by entry
  const Result<std::vector<float>> four = regular_hadamard(4);
  ZT_REQUIRE_OK(four);
  const float expected[16] = {0.5F, 0.5F, 0.5F, -0.5F, 0.5F, 0.5F, -0.5F, 0.5F, 0.5F, -0.5F, 0.5F, 0.5F, -0.5F, 0.5F, 0.5F, 0.5F};
  for (std::size_t i = 0; i < 16; ++i) ZT_CHECK_EQ(four.value()[i], expected[i]);

  for (const std::uint32_t bad : {0U, 1U, 2U, 3U, 8U, 12U, 32U, 100U, 255U, 2048U, 4096U}) {
    ZT_CHECK_ERR(regular_hadamard(bad), Errc::InvalidArgument);
  }
}

// ======================================================================================== the checkpoint source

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
std::vector<std::uint8_t> f16_bytes(const std::vector<float>& v) {
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_f16(v[i]);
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
constexpr const char* kPrefix = "model.diffusion_model.transformer_blocks.3.";

// A quantized layer [4, 16] named `stem`, optionally bias, with every part overridable by the caller afterwards.
std::vector<TensorSpec> quantized_layer(const std::string& stem, bool with_bias) {
  std::vector<int> q(64);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int>(i % 11) - 5;
  std::vector<TensorSpec> t = {
      {kPrefix + stem + ".weight", "I8", {4, 16}, i8_bytes(q)},
      {kPrefix + stem + ".weight_scale", "F32", {4, 1}, f32_bytes({0.5F, 0.25F, 2.0F, 0.125F})},
      {kPrefix + stem + ".comfy_quant", "U8", {strlen(kRecord16)}, text_bytes(kRecord16)},
  };
  if (with_bias) t.push_back({kPrefix + stem + ".bias", "BF16", {4}, bf16_bytes({1.0F, -2.0F, 0.5F, 3.0F})});
  return t;
}

Result<LinearWeights> read_layer(const std::vector<TensorSpec>& tensors, LinearSlot slot, const char* file_name) {
  const std::filesystem::path path = write_safetensors(file_name, tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);
  return source.linear(slot);
}

}  // namespace

ZT_TEST(ltx25_weights, a_quantized_layer_is_dequantized_exactly) {
  std::vector<TensorSpec> tensors = quantized_layer("attn1.to_q", true);
  tensors.push_back({std::string(kPrefix) + "attn1.to_gate_logits.weight", "BF16", {2, 16}, bf16_bytes(std::vector<float>(32, 0.25F))});
  tensors.push_back({std::string(kPrefix) + "attn1.to_gate_logits.bias", "F32", {2}, f32_bytes({0.5F, -0.5F})});
  tensors.push_back({std::string(kPrefix) + "attn1.q_norm.weight", "F16", {8}, f16_bytes({1.0F, 2.0F, 3.0F, 4.0F, 0.5F, 0.25F, -1.0F, -2.0F})});
  const std::filesystem::path path = write_safetensors("source_basic.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);
  ZT_CHECK_EQ(source.key_prefix(), std::string(kPrefix));

  Result<LinearWeights> q = source.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().out_features, 4U);
  ZT_CHECK_EQ(q.value().in_features, 16U);
  ZT_CHECK_EQ(q.value().rotation_group, 16U);
  ZT_REQUIRE_EQ(q.value().weight.size(), 64U);
  const float scales[4] = {0.5F, 0.25F, 2.0F, 0.125F};
  for (std::size_t r = 0; r < 4; ++r) {
    for (std::size_t c = 0; c < 16; ++c) {
      const float want = static_cast<float>(static_cast<int>((r * 16 + c) % 11) - 5) * scales[r];
      if (q.value().weight[r * 16 + c] != want) ZT_CHECK_EQ(q.value().weight[r * 16 + c], want);
    }
  }
  ZT_REQUIRE_EQ(q.value().bias.size(), 4U);
  ZT_CHECK_EQ(q.value().bias[0], 1.0F);
  ZT_CHECK_EQ(q.value().bias[1], -2.0F);
  ZT_CHECK_EQ(q.value().bias[3], 3.0F);

  Result<LinearWeights> gate = source.linear(LinearSlot::Attn1Gate);
  ZT_REQUIRE_OK(gate);
  ZT_CHECK_EQ(gate.value().rotation_group, 0U);
  ZT_CHECK_EQ(gate.value().out_features, 2U);
  ZT_CHECK_EQ(gate.value().in_features, 16U);
  ZT_CHECK_EQ(gate.value().weight[31], 0.25F);
  ZT_CHECK_EQ(gate.value().bias[1], -0.5F);

  Result<std::vector<float>> norm = source.vector(VectorSlot::Attn1QNorm);
  ZT_REQUIRE_OK(norm);
  ZT_REQUIRE_EQ(norm.value().size(), 8U);
  ZT_CHECK_EQ(norm.value()[3], 4.0F);
  ZT_CHECK_EQ(norm.value()[7], -2.0F);
}

ZT_TEST(ltx25_weights, the_audio_stream_reads_the_audio_names_and_the_video_stream_does_not) {
  // One file holding both streams' layers under different values, so that reading the wrong stream would show.
  std::vector<TensorSpec> tensors = quantized_layer("attn1.to_q", true);  // the video stream's: bias 1, -2, 0.5, 3
  std::vector<TensorSpec> audio_q = quantized_layer("audio_attn1.to_q", true);
  audio_q[3].bytes = bf16_bytes({7.0F, 8.0F, 9.0F, 10.0F});
  tensors.insert(tensors.end(), audio_q.begin(), audio_q.end());
  const std::vector<TensorSpec> audio_ff = quantized_layer("audio_ff.net.0.proj", true);  // the audio feed-forward has a bias
  tensors.insert(tensors.end(), audio_ff.begin(), audio_ff.end());
  tensors.push_back({std::string(kPrefix) + "attn1.q_norm.weight", "F32", {4}, f32_bytes({1.0F, 2.0F, 3.0F, 4.0F})});
  tensors.push_back({std::string(kPrefix) + "audio_attn1.q_norm.weight", "F32", {4}, f32_bytes({1.5F, 2.5F, 3.5F, 4.5F})});
  tensors.push_back({std::string(kPrefix) + "audio_scale_shift_table", "F32", {2}, f32_bytes({0.25F, -0.25F})});
  const std::filesystem::path path = write_safetensors("source_streams.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  CheckpointBlockSource video(file.value(), 3);
  CheckpointBlockSource audio(file.value(), 3, Stream::Audio);
  ZT_CHECK(video.stream() == Stream::Video);
  ZT_CHECK(audio.stream() == Stream::Audio);
  ZT_CHECK_EQ(audio.key_prefix(), std::string(kPrefix));  // the stream is not in the prefix, it is in the module names

  Result<LinearWeights> v = video.linear(LinearSlot::Attn1Q), a = audio.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(v);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_EQ(v.value().bias.size(), 4U);
  ZT_REQUIRE_EQ(a.value().bias.size(), 4U);
  ZT_CHECK_EQ(v.value().bias[0], 1.0F);
  ZT_CHECK_EQ(a.value().bias[0], 7.0F);
  ZT_CHECK_EQ(a.value().bias[3], 10.0F);
  ZT_CHECK_EQ(a.value().rotation_group, 16U);

  Result<std::vector<float>> vn = video.vector(VectorSlot::Attn1QNorm), an = audio.vector(VectorSlot::Attn1QNorm);
  ZT_REQUIRE_OK(vn);
  ZT_REQUIRE_OK(an);
  ZT_CHECK_EQ(vn.value()[0], 1.0F);
  ZT_CHECK_EQ(an.value()[0], 1.5F);
  Result<std::vector<float>> table = audio.vector(VectorSlot::ScaleShiftTable);
  ZT_REQUIRE_OK(table);
  ZT_CHECK_EQ(table.value()[1], -0.25F);

  // the audio feed-forward's bias is read; the video stream has no such layer in this file and says which name it looked for
  Result<LinearWeights> ff = audio.linear(LinearSlot::FfIn);
  ZT_REQUIRE_OK(ff);
  ZT_CHECK_EQ(ff.value().bias.size(), 4U);
  ZT_CHECK_ERR_MSG(video.linear(LinearSlot::FfIn), Errc::NotFound, "ff.net.0.proj.weight");
  // and the other way: a layer only the video stream has in this file is not found under the audio name
  ZT_CHECK_ERR_MSG(audio.linear(LinearSlot::Attn2Q), Errc::NotFound, "audio_attn2.to_q.weight");
  ZT_CHECK_ERR_MSG(video.vector(VectorSlot::ScaleShiftTable), Errc::NotFound, "scale_shift_table");

  // a source made from a key prefix takes the stream as well
  CheckpointBlockSource by_prefix(file.value(), std::string(kPrefix), Stream::Audio);
  Result<LinearWeights> b = by_prefix.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(b);
  ZT_CHECK_EQ(b.value().bias[0], 7.0F);
}

ZT_TEST(ltx25_weights, the_audio_blocks_have_the_22b_models_dimensions) {
  const BlockDims video = video_block_dims(), audio = audio_block_dims();
  ZT_CHECK_EQ(video.dim, 4096U);
  ZT_CHECK_EQ(video.inner(), 4096U);
  ZT_CHECK_EQ(audio.dim, 2048U);
  ZT_CHECK_EQ(audio.heads, 32U);
  ZT_CHECK_EQ(audio.head_dim, 64U);
  ZT_CHECK_EQ(audio.inner(), 2048U);
  ZT_CHECK_EQ(audio.ff_dim, 8192U);
  ZT_CHECK_EQ(audio.context_dim, 2048U);
  ZT_CHECK_EQ(std::string(stream_prefix(Stream::Audio)) + linear_slot_name(LinearSlot::Attn1Q), std::string("audio_attn1.to_q"));
  ZT_CHECK_EQ(std::string(stream_prefix(Stream::Audio)) + linear_slot_name(LinearSlot::FfOut), std::string("audio_ff.net.2"));
  ZT_CHECK_EQ(std::string(stream_prefix(Stream::Audio)) + vector_slot_name(VectorSlot::PromptScaleShiftTable),
              std::string("audio_prompt_scale_shift_table"));
}

ZT_TEST(ltx25_weights, a_layer_the_loader_does_not_understand_is_refused_by_name) {
  // absent
  ZT_CHECK_ERR_MSG(read_layer({}, LinearSlot::Attn1K, "source_empty.safetensors"), Errc::NotFound, "attn1.to_k.weight");

  // int8 without its scale, without its record
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t.erase(t.begin() + 1);
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_no_scale.safetensors"), Errc::Corrupt, "weight_scale");
  }
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t.erase(t.begin() + 2);
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_no_record.safetensors"), Errc::Unsupported, "comfy_quant");
  }
  // a record that says something else, and the key it came from is named
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t[2].bytes = text_bytes(R"({"format": "int8_tensorwise", "convrot": false})");
    t[2].shape = {t[2].bytes.size()};
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_no_rotation.safetensors"), Errc::Unsupported, "attn1.to_q.comfy_quant");
  }
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t[2].bytes = text_bytes("{");
    t[2].shape = {1};
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_bad_record.safetensors"), Errc::Corrupt, "attn1.to_q.comfy_quant");
  }
  // a group that does not divide the input features
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t[2].bytes = text_bytes(R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 64})");
    t[2].shape = {t[2].bytes.size()};
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_group.safetensors"), Errc::InvalidArgument, "multiple");
  }
  // a scale of the wrong length or type
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t[1].shape = {3, 1};
    t[1].bytes = f32_bytes({1.0F, 1.0F, 1.0F});
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_scale_length.safetensors"), Errc::InvalidArgument, "weight_scale");
  }
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", false);
    t[1].dtype = "BF16";
    t[1].bytes = bf16_bytes({1.0F, 1.0F, 1.0F, 1.0F});
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_scale_type.safetensors"), Errc::InvalidArgument, "weight_scale");
  }
  // a float weight that carries a quantization record
  {
    std::vector<TensorSpec> t = {
        {std::string(kPrefix) + "attn1.to_q.weight", "BF16", {4, 16}, bf16_bytes(std::vector<float>(64, 1.0F))},
        {std::string(kPrefix) + "attn1.to_q.comfy_quant", "U8", {strlen(kRecord16)}, text_bytes(kRecord16)},
    };
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_float_with_record.safetensors"), Errc::Unsupported, "quantization record");
  }
  // an FP8 weight without its per-tensor scale, a rank that is not a matrix, a bias of the wrong length
  {
    std::vector<TensorSpec> t = {{std::string(kPrefix) + "attn1.to_q.weight", "F8_E4M3", {4, 16}, std::vector<std::uint8_t>(64, 0)}};
    // (the merged loader reads FP8 through its quantization record; with none it refuses the dtype itself)
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_fp8_no_scale.safetensors"), Errc::Unsupported, "F8_E4M3");
  }
  {
    std::vector<TensorSpec> t = {{std::string(kPrefix) + "attn1.to_q.weight", "F32", {64}, f32_bytes(std::vector<float>(64, 1.0F))}};
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_rank1.safetensors"), Errc::InvalidArgument, "rank");
  }
  {
    std::vector<TensorSpec> t = quantized_layer("attn1.to_q", true);
    t[3].shape = {3};
    t[3].bytes = bf16_bytes({1.0F, 2.0F, 3.0F});
    ZT_CHECK_ERR_MSG(read_layer(t, LinearSlot::Attn1Q, "source_bias_length.safetensors"), Errc::InvalidArgument, "shape");
  }
}

namespace {

// The bytes float32 values take in `storage`: one rounding to nearest even, by the public conversions.
std::vector<std::uint8_t> stored_as(DType storage, const std::vector<float>& values) {
  switch (storage) {
    case DType::F32: return f32_bytes(values);
    case DType::BF16: return bf16_bytes(values);
    default: return f16_bytes(values);
  }
}

std::vector<std::uint8_t> bytes_of(const EncodedLinear& layer) {
  const std::span<const std::byte> data = layer.weight_data();
  std::vector<std::uint8_t> out(data.size());
  if (!out.empty()) std::memcpy(out.data(), data.data(), out.size());
  return out;
}

// A source that supplies float32 values, as a test's or a converter's does: linear_encoded() must encode what it gives.
class FixedSource final : public BlockWeightSource {
 public:
  explicit FixedSource(LinearWeights layer) : layer_(std::move(layer)) {}
  Result<LinearWeights> linear(LinearSlot) override { return layer_; }
  Result<std::vector<float>> vector(VectorSlot) override { return std::vector<float>{}; }

 private:
  LinearWeights layer_;
};

}  // namespace

ZT_TEST(ltx25_weights, an_encoded_layer_is_the_decoded_layer_rounded_once) {
  std::vector<TensorSpec> tensors = quantized_layer("attn1.to_q", true);
  tensors.push_back({std::string(kPrefix) + "attn1.to_gate_logits.weight", "BF16", {2, 16}, bf16_bytes(std::vector<float>(32, 0.3F))});
  tensors.push_back({std::string(kPrefix) + "attn1.to_gate_logits.bias", "F32", {2}, f32_bytes({0.5F, -0.5F})});
  const std::filesystem::path path = write_safetensors("source_encoded.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);

  for (const DType storage : {DType::F32, DType::BF16, DType::F16}) {
    // the quantized layer and the layer stored in a float type: the same bytes as decoding to float32 and rounding after
    for (const LinearSlot slot : {LinearSlot::Attn1Q, LinearSlot::Attn1Gate}) {
      Result<LinearWeights> plain = source.linear(slot);
      Result<EncodedLinear> encoded = source.linear_encoded(slot, storage);
      ZT_REQUIRE_OK(plain);
      ZT_REQUIRE_OK(encoded);
      ZT_CHECK_EQ(encoded.value().out_features, plain.value().out_features);
      ZT_CHECK_EQ(encoded.value().in_features, plain.value().in_features);
      ZT_CHECK_EQ(encoded.value().rotation_group, plain.value().rotation_group);
      ZT_CHECK(encoded.value().storage == storage);
      ZT_CHECK_EQ(encoded.value().weight_bytes, static_cast<std::uint64_t>(plain.value().weight.size()) * dtype_size(storage));
      ZT_CHECK(bytes_of(encoded.value()) == stored_as(storage, plain.value().weight));
      ZT_CHECK(encoded.value().bias == plain.value().bias);
    }
  }
  // the quantized layer's group and bias survive
  Result<EncodedLinear> q = source.linear_encoded(LinearSlot::Attn1Q, DType::BF16);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().rotation_group, 16U);
  ZT_REQUIRE_EQ(q.value().bias.size(), 4U);
  ZT_CHECK_EQ(q.value().bias[3], 3.0F);

  // what is not a layer of the file, and a storage type the device does not hold, are refused as the plain read refuses them
  ZT_CHECK_ERR_MSG(source.linear_encoded(LinearSlot::Attn1K, DType::BF16), Errc::NotFound, "attn1.to_k.weight");
  ZT_CHECK_ERR_MSG(source.linear_encoded(LinearSlot::Attn1Q, DType::I8), Errc::Unsupported, "F32, BF16 or F16");
}

ZT_TEST(ltx25_weights, a_source_of_float_values_is_encoded_by_default) {
  LinearWeights layer;
  layer.out_features = 2;
  layer.in_features = 3;
  layer.rotation_group = 0;
  layer.weight = {0.1F, -0.2F, 0.3F, 1e-3F, 65504.0F, -7.0F};
  layer.bias = {0.25F, -0.75F};
  FixedSource source(layer);
  for (const DType storage : {DType::F32, DType::BF16, DType::F16}) {
    Result<EncodedLinear> encoded = source.linear_encoded(LinearSlot::FfOut, storage);
    ZT_REQUIRE_OK(encoded);
    ZT_CHECK_EQ(encoded.value().out_features, 2U);
    ZT_CHECK_EQ(encoded.value().in_features, 3U);
    ZT_CHECK(bytes_of(encoded.value()) == stored_as(storage, layer.weight));
    ZT_CHECK(encoded.value().bias == layer.bias);
  }
  ZT_CHECK_ERR(source.linear_encoded(LinearSlot::FfOut, DType::I8), Errc::Unsupported);
}

// The decode splits a layer's rows between threads; the bytes must not depend on how.
ZT_TEST(ltx25_weights, a_large_layer_decodes_to_the_same_bytes_across_the_cores) {
  constexpr std::size_t rows = 1531;  // does not divide evenly between workers
  constexpr std::size_t cols = 1500;  // 2.3 million weights: enough for the decoder to use several threads
  std::vector<int> q(rows * cols);
  std::uint32_t state = 12345U;
  for (int& v : q) {
    state = state * 1664525U + 1013904223U;
    v = static_cast<int>((state >> 24) % 255U) - 127;  // the whole int8 range but -128
  }
  std::vector<float> scales(rows);
  for (std::size_t r = 0; r < rows; ++r) scales[r] = 0.001F * static_cast<float>(1 + (r * 7) % 13);
  const std::string record = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 4})";
  const std::vector<TensorSpec> tensors = {
      {std::string(kPrefix) + "ff.net.0.proj.weight", "I8", {rows, cols}, i8_bytes(q)},
      {std::string(kPrefix) + "ff.net.0.proj.weight_scale", "F32", {rows, 1}, f32_bytes(scales)},
      {std::string(kPrefix) + "ff.net.0.proj.comfy_quant", "U8", {record.size()}, text_bytes(record)},
  };
  const std::filesystem::path path = write_safetensors("source_large.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);

  Result<LinearWeights> plain = source.linear(LinearSlot::FfIn);
  ZT_REQUIRE_OK(plain);
  ZT_REQUIRE_EQ(plain.value().weight.size(), rows * cols);
  for (const DType storage : {DType::F32, DType::BF16, DType::F16}) {
    Result<EncodedLinear> encoded = source.linear_encoded(LinearSlot::FfIn, storage);
    ZT_REQUIRE_OK(encoded);
    ZT_CHECK_EQ(encoded.value().rotation_group, 4U);
    ZT_CHECK(bytes_of(encoded.value()) == stored_as(storage, plain.value().weight));
  }
}

// ======================================================================================================= the block

ZT_TEST(ltx25_block, every_stage_matches_an_independent_float64_block) {
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 7);
  const Inputs inputs = make_inputs(dims, 6, 3, 11);

  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  Result<BlockResult> run = block.value().run(inputs.view(), true);
  ZT_REQUIRE_OK(run);

  const StageMap reference = block_ref(weights, dims, inputs);
  ZT_REQUIRE_EQ(run.value().stages.size(), std::size(kStageNames));
  double worst = 0.0;
  const char* worst_stage = "";
  for (std::size_t i = 0; i < std::size(kStageNames); ++i) {
    const BlockStage& stage = run.value().stages[i];
    ZT_CHECK_EQ(stage.name, std::string(kStageNames[i]));
    const auto want = reference.find(stage.name);
    ZT_REQUIRE(want != reference.end());
    ZT_REQUIRE_EQ(stage.values.size(), want->second.size());
    const double error = rel_l2(stage.values, want->second);
    if (error > worst) {
      worst = error;
      worst_stage = kStageNames[i];
    }
    if (!(error <= 2e-5)) {
      zt::record_failure(__FILE__, __LINE__, strf("stage %s: relative error %.3g against the float64 block", stage.name.c_str(), error));
    }
  }
  std::printf("  float32 block against the float64 reference: worst stage %s, relative L2 error %.3e\n", worst_stage, worst);
  // the block's output is the last stage
  ZT_REQUIRE_EQ(run.value().x.size(), inputs.x.size());
  ZT_CHECK(std::memcmp(run.value().x.data(), run.value().stages.back().values.data(), run.value().x.size() * sizeof(float)) == 0);
  // the run really changed the stream
  ZT_CHECK(rel_l2(run.value().x, widen(inputs.x)) > 1e-2);

  // a second run on the same block gives the same answer: nothing is left behind in the scratch buffers
  Result<BlockResult> again = block.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(std::memcmp(again.value().x.data(), run.value().x.data(), run.value().x.size() * sizeof(float)) == 0);
  ZT_CHECK(again.value().stages.empty());
}

ZT_TEST(ltx25_block, another_shape_and_group_still_matches) {
  // Different token counts (including one token), the 64-wide rotation group, and a context longer than the sequence.
  BlockDims dims = small_dims();
  dims.dim = 64;
  dims.context_dim = 64;
  dims.heads = 4;
  dims.head_dim = 16;
  dims.ff_dim = 128;
  SyntheticWeights weights(dims, 64, 23);
  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  for (const auto& [tokens, context_tokens] : {std::pair<std::uint32_t, std::uint32_t>{1, 1}, {5, 9}, {9, 2}}) {
    const Inputs inputs = make_inputs(dims, tokens, context_tokens, 100 + tokens);
    Result<BlockResult> run = block.value().run(inputs.view(), false);
    ZT_REQUIRE_OK(run);
    const StageMap reference = block_ref(weights, dims, inputs);
    const double error = rel_l2(run.value().x, reference.at("out"));
    if (!(error <= 2e-5)) {
      zt::record_failure(__FILE__, __LINE__, strf("%u tokens, %u context tokens: relative error %.3g", tokens, context_tokens, error));
    }
  }
}

ZT_TEST(ltx25_block, the_audio_streams_shape_and_a_feed_forward_with_biases_match_the_float64_block) {
  // The audio stream's blocks are the video stream's with other dimensions (width 2048 = 32 heads of 64, a feed-forward of four
  // times the width, a context as wide as the stream) and a bias on both feed-forward layers, which the video stream does not
  // have. Scaled down to the same ratios: width 64 = 4 heads of 16, feed-forward 256. The reference's linear layer adds a bias
  // wherever the weights hold one, so a bias the runner dropped would show.
  BlockDims dims = small_dims();
  dims.dim = 64;
  dims.context_dim = 64;
  dims.heads = 4;
  dims.head_dim = 16;
  dims.ff_dim = 256;
  SyntheticWeights weights(dims, 16, 41, true);
  ZT_REQUIRE(!weights.layer(LinearSlot::FfIn).bias.empty());
  ZT_REQUIRE(!weights.layer(LinearSlot::FfOut).bias.empty());
  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  for (const auto& [tokens, context_tokens] : {std::pair<std::uint32_t, std::uint32_t>{9, 5}, {1, 3}, {125, 4}}) {
    const Inputs inputs = make_inputs(dims, tokens, context_tokens, 300 + tokens);
    Result<BlockResult> run = block.value().run(inputs.view(), true);
    ZT_REQUIRE_OK(run);
    const StageMap reference = block_ref(weights, dims, inputs);
    double worst = 0.0;
    for (const BlockStage& stage : run.value().stages) {
      const auto want = reference.find(stage.name);
      ZT_REQUIRE(want != reference.end());
      const double error = rel_l2(stage.values, want->second);
      worst = std::max(worst, error);
      if (!(error <= 2e-5)) {
        zt::record_failure(__FILE__, __LINE__, strf("%u tokens, stage %s: relative error %.3g against the float64 block", tokens, stage.name.c_str(), error));
      }
    }
    std::printf("  audio-shaped block, %u tokens: worst stage relative L2 error %.3e\n", tokens, worst);
  }
  // the bias is part of the answer: the same weights without the two feed-forward biases give another stream
  SyntheticWeights without(dims, 16, 41, true);
  without.layers()[static_cast<std::size_t>(LinearSlot::FfIn)].bias.clear();
  without.layers()[static_cast<std::size_t>(LinearSlot::FfOut)].bias.clear();
  Result<Ltx25Block> plain = Ltx25Block::create(ctx, dims, DType::F32, without);
  ZT_REQUIRE_OK(plain);
  const Inputs inputs = make_inputs(dims, 9, 5, 309);
  Result<BlockResult> biased_run = block.value().run(inputs.view(), false);
  Result<BlockResult> plain_run = plain.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(biased_run);
  ZT_REQUIRE_OK(plain_run);
  ZT_CHECK(rel_l2(plain_run.value().x, widen(biased_run.value().x)) > 1e-3);
}

// Records a failure for every stage that is further than `bound` from the reference (relative L2); returns the worst error.
double check_stages(const BlockResult& run, const StageMap& reference, double bound, const char* label) {
  double worst = 0.0;
  ZT_REQUIRE_EQ(run.stages.size(), std::size(kStageNames));
  for (std::size_t i = 0; i < std::size(kStageNames); ++i) {
    const BlockStage& stage = run.stages[i];
    ZT_CHECK_EQ(stage.name, std::string(kStageNames[i]));
    const auto want = reference.find(stage.name);
    ZT_REQUIRE(want != reference.end());
    ZT_REQUIRE_EQ(stage.values.size(), want->second.size());
    const double error = rel_l2(stage.values, want->second);
    worst = std::max(worst, error);
    if (!(error <= bound)) {
      zt::record_failure(__FILE__, __LINE__, strf("%s, stage %s: relative error %.3g against the float64 block", label, stage.name.c_str(), error));
    }
  }
  return worst;
}

ZT_TEST(ltx25_block, runs_of_tokens_with_their_own_timestep_match_the_float64_block) {
  // Eight tokens in three runs of 3, 1 and 4: each run has its own nine AdaLN vectors, so the norms before the attention, the
  // cross-attention and the feed-forward and the three gated residuals differ from run to run.
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 61);
  const Inputs inputs = make_inputs(dims, 8, 3, 67, {3, 1, 4});
  ZT_REQUIRE_EQ(inputs.mod.size(), std::size_t{3} * 9 * dims.dim);
  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  Result<BlockResult> run = block.value().run(inputs.view(), true);
  ZT_REQUIRE_OK(run);
  const StageMap reference = block_ref(weights, dims, inputs);
  const double worst = check_stages(run.value(), reference, 2e-5, "three runs");
  std::printf("  float32 block with three runs of tokens against the float64 reference: worst relative L2 error %.3e\n", worst);

  // the runs matter: the same tokens with every run taking the first run's vectors give another stream, by far more than the error
  Inputs first_only = inputs;
  const std::size_t per_run = 9 * dims.dim;
  for (std::size_t r = 1; r < 3; ++r) std::copy_n(inputs.mod.begin(), per_run, first_only.mod.begin() + static_cast<std::ptrdiff_t>(r * per_run));
  Result<BlockResult> same_vectors = block.value().run(first_only.view(), false);
  ZT_REQUIRE_OK(same_vectors);
  ZT_CHECK(rel_l2(same_vectors.value().x, widen(run.value().x)) > 1e-3);

  // The first stage shows it row by row: n1 depends on x and the run's own vectors only, so the first run's three rows are the same
  // in both calls and the rows of the other runs are not.
  Result<BlockResult> shared = block.value().run(first_only.view(), true);
  ZT_REQUIRE_OK(shared);
  const BlockStage& n1_split = run.value().stages.front();
  const BlockStage& n1_shared = shared.value().stages.front();
  ZT_REQUIRE_EQ(n1_split.name, std::string("n1"));
  ZT_REQUIRE_EQ(n1_shared.name, std::string("n1"));
  ZT_REQUIRE_EQ(n1_split.values.size(), n1_shared.values.size());
  const std::size_t first_run_values = 3 * static_cast<std::size_t>(dims.dim);
  ZT_CHECK(std::memcmp(n1_split.values.data(), n1_shared.values.data(), first_run_values * sizeof(float)) == 0);
  ZT_CHECK(std::memcmp(n1_split.values.data() + first_run_values, n1_shared.values.data() + first_run_values,
                       (n1_split.values.size() - first_run_values) * sizeof(float)) != 0);
}

ZT_TEST(ltx25_block, runs_that_share_their_vectors_are_the_one_run_bit_for_bit) {
  // However the rows are cut into runs, a run is the same operations on fewer rows. When every run takes the same vectors the
  // result is the single run's, to the bit, in float32 and in bfloat16, every stage; one block serves every cut in turn.
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 71);
  host::Context ctx = mock_context();
  const std::vector<std::vector<std::uint32_t>> cuts = {{9}, {4, 5}, {1, 7, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 3, 4}};
  for (const DType type : {DType::F32, DType::BF16}) {
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, type, weights);
    ZT_REQUIRE_OK(block);
    const Inputs single = make_inputs(dims, 9, 3, 73);
    Result<BlockResult> want = block.value().run(single.view(), true);
    ZT_REQUIRE_OK(want);
    for (const std::vector<std::uint32_t>& cut : cuts) {
      Inputs split = single;
      split.run_rows = cut;
      split.mod.clear();
      for (std::size_t r = 0; r < cut.size(); ++r) split.mod.insert(split.mod.end(), single.mod.begin(), single.mod.end());
      Result<BlockResult> got = block.value().run(split.view(), true);
      ZT_REQUIRE_OK(got);
      ZT_REQUIRE_EQ(got.value().stages.size(), want.value().stages.size());
      for (std::size_t i = 0; i < got.value().stages.size(); ++i) {
        const BlockStage& a = got.value().stages[i];
        const BlockStage& b = want.value().stages[i];
        ZT_CHECK_EQ(a.name, b.name);
        if (a.values.size() != b.values.size() || std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) != 0) {
          zt::record_failure(__FILE__, __LINE__,
                             strf("%s, %zu runs: stage %s differs from the single run", dtype_name(type), cut.size(), a.name.c_str()));
        }
      }
    }
    // and back to the plain call: the scratch buffers follow the run count in both directions
    Result<BlockResult> back = block.value().run(single.view(), false);
    ZT_REQUIRE_OK(back);
    ZT_CHECK(std::memcmp(back.value().x.data(), want.value().x.data(), want.value().x.size() * sizeof(float)) == 0);
  }
}

ZT_TEST(ltx25_block, the_score_budget_changes_nothing) {
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 31);
  const Inputs inputs = make_inputs(dims, 7, 4, 37);
  host::Context ctx = mock_context();

  Result<Ltx25Block> whole = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(whole);
  Result<BlockResult> want = whole.value().run(inputs.view(), true);
  ZT_REQUIRE_OK(want);

  // 2 heads x 7 key tokens = 14 elements per query row (the self-attention's), 2 x 4 = 8 (the text cross-attention's): budgets of one row, three
  // rows, and less than a row; and 27 and 55, where the cross-attention fits more rows than the self-attention and so makes the larger piece (24
  // scores against 14, 48 against 42), which the scratch of the longer one has to hold as well
  for (const std::uint64_t budget : {std::uint64_t{14}, std::uint64_t{42}, std::uint64_t{27}, std::uint64_t{55}, std::uint64_t{1}, std::uint64_t{0}}) {
    BlockOptions options;
    options.score_budget_elements = budget;
    Result<Ltx25Block> pieces = Ltx25Block::create(ctx, dims, DType::F32, weights, options);
    ZT_REQUIRE_OK(pieces);
    Result<BlockResult> got = pieces.value().run(inputs.view(), true);
    ZT_REQUIRE_OK(got);
    ZT_REQUIRE_EQ(got.value().stages.size(), want.value().stages.size());
    for (std::size_t i = 0; i < got.value().stages.size(); ++i) {
      const BlockStage& a = got.value().stages[i];
      const BlockStage& b = want.value().stages[i];
      ZT_CHECK_EQ(a.name, b.name);
      if (a.values.size() != b.values.size() || std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) != 0) {
        zt::record_failure(__FILE__, __LINE__, strf("budget %llu: stage %s differs from the unchunked run", static_cast<unsigned long long>(budget), a.name.c_str()));
      }
    }
  }
}

namespace {

// ZETHUS_LTX_ATTENTION for the length of a scope.
class AttentionVariable {
 public:
  explicit AttentionVariable(const std::string& value) { set(value); }
  ~AttentionVariable() { set(""); }
  AttentionVariable(const AttentionVariable&) = delete;
  AttentionVariable& operator=(const AttentionVariable&) = delete;

 private:
  static void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_LTX_ATTENTION", value.c_str());  // an empty value removes the variable
#else
    if (value.empty()) {
      (void)unsetenv("ZETHUS_LTX_ATTENTION");
    } else {
      (void)setenv("ZETHUS_LTX_ATTENTION", value.c_str(), 1);
    }
#endif
  }
};

// The block's dimensions with heads of 64 channels, the narrowest the fused attention takes (the checkpoint's video heads are 128 wide, the audio's 64).
BlockDims fused_dims() {
  BlockDims d;
  d.heads = 2;
  d.head_dim = 64;
  d.dim = d.heads * d.head_dim;
  d.ff_dim = 256;
  d.context_dim = 128;
  d.norm_eps = 1e-6F;
  return d;
}

BlockOptions with_kernel(BlockOptions::AttentionKernel kernel) {
  BlockOptions options;
  options.attention_kernel = kernel;
  return options;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

ZT_TEST(ltx25_block, the_fused_attention_follows_the_dense_one_to_bf16_resolution) {
  // 70 tokens: a second tile of 64 keys with a ragged end, and two tiles of query rows' worth of work for the dense pieces; 9 context tokens: the text
  // cross-attention's short keys, which the fused operation takes as `attn_key_rows` different from the query rows.
  const BlockDims dims = fused_dims();
  SyntheticWeights weights(dims, 16, 211);
  const Inputs inputs = make_inputs(dims, 70, 9, 213);
  host::Context ctx = mock_context();
  using Kernel = BlockOptions::AttentionKernel;

  const StageMap reference = block_ref(weights, dims, inputs);
  Result<Ltx25Block> dense = Ltx25Block::create(ctx, dims, DType::BF16, weights, with_kernel(Kernel::Dense));
  ZT_REQUIRE_OK(dense);
  Result<Ltx25Block> fused = Ltx25Block::create(ctx, dims, DType::BF16, weights, with_kernel(Kernel::Flash));
  ZT_REQUIRE_OK(fused);
  Result<BlockResult> dense_run = dense.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(dense_run);
  Result<BlockResult> fused_run = fused.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(fused_run);

  const double dense_error = rel_l2(dense_run.value().x, reference.at("out"));
  const double fused_error = rel_l2(fused_run.value().x, reference.at("out"));
  const double drift = rel_l2(fused_run.value().x, widen(dense_run.value().x));
  std::printf("  fused attention against the float64 reference: relative L2 error %.3e (dense form: %.3e); fused against dense: %.3e\n", fused_error,
              dense_error, drift);
  ZT_CHECK(fused_error <= 6e-2);                          // the bound the dense bfloat16 block is held to
  ZT_CHECK(fused_error <= 1.5 * dense_error + 1e-3);      // as close to the exact block as the dense form is
  ZT_CHECK(drift <= 3e-2);
  ZT_CHECK(!same_bits(fused_run.value().x, dense_run.value().x));  // the fused kernel really ran: its rounding points are not the dense form's

  // the second run of the same block reuses its scratch and gives the same bits (the fused scratch is not left half used)
  Result<BlockResult> again = fused.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(same_bits(again.value().x, fused_run.value().x));

  // a run that captures its stages reads the probabilities, which only the dense form has: it runs that form on the very block that otherwise runs the fused one
  Result<BlockResult> captured = fused.value().run(inputs.view(), true);
  ZT_REQUIRE_OK(captured);
  ZT_CHECK(same_bits(captured.value().x, dense_run.value().x));
  bool has_probabilities = false;
  for (const BlockStage& stage : captured.value().stages) has_probabilities = has_probabilities || stage.name == "probs1";
  ZT_CHECK(has_probabilities);
  // and back to the fused form, with the dense scratch the capture made left alone
  Result<BlockResult> after = fused.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(same_bits(after.value().x, fused_run.value().x));
}

ZT_TEST(ltx25_block, the_attention_kernel_is_chosen_by_option_environment_and_what_the_backend_takes) {
  const BlockDims dims = fused_dims();
  SyntheticWeights weights(dims, 16, 221);
  const Inputs inputs = make_inputs(dims, 20, 5, 223);
  host::Context ctx = mock_context();
  using Kernel = BlockOptions::AttentionKernel;

  const auto run_with = [&](DType type, const BlockOptions& options) -> Result<BlockResult> {
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, type, weights, options);
    if (!block) return std::move(block).take_error();
    return block.value().run(inputs.view(), false);
  };

  Result<BlockResult> dense = run_with(DType::BF16, with_kernel(Kernel::Dense));
  ZT_REQUIRE_OK(dense);
  Result<BlockResult> flash = run_with(DType::BF16, with_kernel(Kernel::Flash));
  ZT_REQUIRE_OK(flash);
  ZT_REQUIRE(!same_bits(dense.value().x, flash.value().x));

  // Auto is the dense form on a device that is not an NVIDIA one (this is the host reference, whose architecture is "host"): another backend's qualified
  // numerics change only when it is asked for the fused form ...
  Result<BlockResult> automatic = run_with(DType::BF16, with_kernel(Kernel::Auto));
  ZT_REQUIRE_OK(automatic);
  ZT_CHECK(same_bits(automatic.value().x, dense.value().x));
  // ... and the environment asks for it (a diagnostic knob, read at every attention) where the option says Auto; the option wins over the environment
  {
    const AttentionVariable variable("flash");
    Result<BlockResult> forced_flash = run_with(DType::BF16, with_kernel(Kernel::Auto));
    ZT_REQUIRE_OK(forced_flash);
    ZT_CHECK(same_bits(forced_flash.value().x, flash.value().x));
    Result<BlockResult> option_wins = run_with(DType::BF16, with_kernel(Kernel::Dense));
    ZT_REQUIRE_OK(option_wins);
    ZT_CHECK(same_bits(option_wins.value().x, dense.value().x));
  }
  // "flash_if_able" is the fused form where the backend takes the stage's heads, and the option still wins over it
  {
    const AttentionVariable variable("flash_if_able");
    Result<BlockResult> able = run_with(DType::BF16, with_kernel(Kernel::Auto));
    ZT_REQUIRE_OK(able);
    ZT_CHECK(same_bits(able.value().x, flash.value().x));
    Result<BlockResult> option_wins = run_with(DType::BF16, with_kernel(Kernel::Dense));
    ZT_REQUIRE_OK(option_wins);
    ZT_CHECK(same_bits(option_wins.value().x, dense.value().x));
  }
  {
    const AttentionVariable variable("dense");
    Result<BlockResult> forced_dense = run_with(DType::BF16, with_kernel(Kernel::Auto));
    ZT_REQUIRE_OK(forced_dense);
    ZT_CHECK(same_bits(forced_dense.value().x, dense.value().x));
    Result<BlockResult> option_wins = run_with(DType::BF16, with_kernel(Kernel::Flash));
    ZT_REQUIRE_OK(option_wins);
    ZT_CHECK(same_bits(option_wins.value().x, flash.value().x));
  }

  // float32 activations have no fused form: Auto and Dense are the dense form, and insisting on the fused one fails, naming the operation
  Result<BlockResult> f32_auto = run_with(DType::F32, with_kernel(Kernel::Auto));
  ZT_REQUIRE_OK(f32_auto);
  Result<BlockResult> f32_dense = run_with(DType::F32, with_kernel(Kernel::Dense));
  ZT_REQUIRE_OK(f32_dense);
  ZT_CHECK(same_bits(f32_auto.value().x, f32_dense.value().x));
  ZT_CHECK_ERR_MSG(run_with(DType::F32, with_kernel(Kernel::Flash)), Errc::Unsupported, "FLASH_ATTN");
  {
    // "flash_if_able" on a stage with no fused form is the dense form, quietly
    const AttentionVariable variable("flash_if_able");
    Result<BlockResult> f32_able = run_with(DType::F32, with_kernel(Kernel::Auto));
    ZT_REQUIRE_OK(f32_able);
    ZT_CHECK(same_bits(f32_able.value().x, f32_dense.value().x));
  }

  // heads of 16 channels are not a width the operation takes: Auto is the dense form, Flash is refused
  {
    const BlockDims narrow = small_dims();
    SyntheticWeights narrow_weights(narrow, 16, 227);
    const Inputs narrow_inputs = make_inputs(narrow, 12, 5, 229);
    Result<Ltx25Block> narrow_auto = Ltx25Block::create(ctx, narrow, DType::BF16, narrow_weights, with_kernel(Kernel::Auto));
    ZT_REQUIRE_OK(narrow_auto);
    Result<Ltx25Block> narrow_dense = Ltx25Block::create(ctx, narrow, DType::BF16, narrow_weights, with_kernel(Kernel::Dense));
    ZT_REQUIRE_OK(narrow_dense);
    Result<BlockResult> a = narrow_auto.value().run(narrow_inputs.view(), false);
    ZT_REQUIRE_OK(a);
    Result<BlockResult> d = narrow_dense.value().run(narrow_inputs.view(), false);
    ZT_REQUIRE_OK(d);
    ZT_CHECK(same_bits(a.value().x, d.value().x));
    Result<Ltx25Block> narrow_flash = Ltx25Block::create(ctx, narrow, DType::BF16, narrow_weights, with_kernel(Kernel::Flash));
    ZT_REQUIRE_OK(narrow_flash);
    ZT_CHECK_ERR_MSG(narrow_flash.value().run(narrow_inputs.view(), false), Errc::Unsupported, "heads of 16 channels");
    // "flash_if_able" on heads the backend does not take is the dense form, where "flash" is the error above
    const AttentionVariable variable("flash_if_able");
    Result<BlockResult> able = narrow_auto.value().run(narrow_inputs.view(), false);
    ZT_REQUIRE_OK(able);
    ZT_CHECK(same_bits(able.value().x, d.value().x));
  }
}

ZT_TEST(ltx25_block, bf16_activations_stay_close_and_are_really_bf16) {
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 41);
  const Inputs inputs = make_inputs(dims, 6, 3, 43);
  host::Context ctx = mock_context();

  const StageMap reference = block_ref(weights, dims, inputs);
  Result<Ltx25Block> f32_block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(f32_block);
  Result<Ltx25Block> bf16_block = Ltx25Block::create(ctx, dims, DType::BF16, weights);
  ZT_REQUIRE_OK(bf16_block);
  ZT_CHECK(bf16_block.value().activation() == DType::BF16);

  Result<BlockResult> f32_run = f32_block.value().run(inputs.view(), false);
  ZT_REQUIRE_OK(f32_run);
  Result<BlockResult> bf16_run = bf16_block.value().run(inputs.view(), true);
  ZT_REQUIRE_OK(bf16_run);

  const double f32_error = rel_l2(f32_run.value().x, reference.at("out"));
  const double bf16_error = rel_l2(bf16_run.value().x, reference.at("out"));
  std::printf("  bfloat16 block against the float64 reference: relative L2 error %.3e (float32: %.3e)\n", bf16_error, f32_error);
  ZT_CHECK(f32_error <= 2e-5);
  ZT_CHECK(bf16_error <= 6e-2);   // twelve rounded matrices and a rounded stream, twenty operations deep
  ZT_CHECK(bf16_error > 20.0 * f32_error);  // the bf16 path rounds: its error is not the float32 one
  // every value of a bf16 stage is exactly representable in bf16
  for (const BlockStage& stage : bf16_run.value().stages) {
    if (stage.name == "gate_logits1" || stage.name == "gate_logits2") continue;  // float32 by design
    for (const float v : stage.values) {
      if (bf16_to_f32(f32_to_bf16(v)) != v) {
        zt::record_failure(__FILE__, __LINE__, "stage " + stage.name + " holds a value that is not a bfloat16");
        break;
      }
    }
  }
}

ZT_TEST(ltx25_block, a_block_that_cannot_be_built_or_run_says_why) {
  const BlockDims dims = small_dims();
  SyntheticWeights weights(dims, 16, 53);
  host::Context ctx = mock_context();

  // dimensions
  {
    BlockDims d = dims;
    d.context_dim = 48;
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, weights), Errc::Unsupported, "context_dim");
  }
  {
    BlockDims d = dims;
    d.head_dim = 15;
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "head_dim");
  }
  {
    BlockDims d = dims;
    d.heads = 0;
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, d, DType::F32, weights), Errc::InvalidArgument, "non-zero");
  }
  ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F16, weights), Errc::Unsupported, "F16");
  ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::I8, weights), Errc::Unsupported, "I8");

  // weights that do not fit the dimensions, each naming its layer
  {
    EditedWeights edited(weights, LinearSlot::Attn1Q, [](LinearWeights& w) { w.out_features += 1; });
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F32, edited), Errc::InvalidArgument, "attn1.to_q");
  }
  {
    EditedWeights edited(weights, LinearSlot::FfOut, [](LinearWeights& w) { w.weight.pop_back(); });
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F32, edited), Errc::InvalidArgument, "ff.net.2");
  }
  {
    EditedWeights edited(weights, LinearSlot::Attn2K, [](LinearWeights& w) { w.bias.pop_back(); });
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F32, edited), Errc::InvalidArgument, "attn2.to_k");
  }
  {
    EditedWeights edited(weights, LinearSlot::Attn1V, [](LinearWeights& w) { w.rotation_group = 12; });
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F32, edited), Errc::InvalidArgument, "attn1.to_v");
  }
  {
    // a layer the group does not divide (32 input features, group 64) is refused before it can corrupt a product
    EditedWeights edited(weights, LinearSlot::Attn1Out, [](LinearWeights& w) { w.rotation_group = 64; });
    ZT_CHECK_ERR_MSG(Ltx25Block::create(ctx, dims, DType::F32, edited), Errc::InvalidArgument, "attn1.to_out.0");
  }

  // inputs
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  Inputs good = make_inputs(dims, 4, 3, 59);
  ZT_REQUIRE_OK(block.value().run(good.view(), false));
  {
    Inputs in = good;
    in.tokens = 0;
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "at least one token");
  }
  {
    Inputs in = good;
    in.context_tokens = 0;
    in.context.clear();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "context token");
  }
  {
    Inputs in = good;
    in.x.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'x'");
  }
  {
    Inputs in = good;
    in.mod.push_back(0.0F);
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'mod'");
  }
  {
    Inputs in = good;
    in.cos.pop_back();
    ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'cos'");
  }
  // runs of tokens that have their own timestep
  {
    const Inputs runs = make_inputs(dims, 4, 3, 61, {1, 3});
    ZT_REQUIRE_OK(block.value().run(runs.view(), false));
    {
      Inputs in = runs;
      in.mod.pop_back();  // one value short of two sets of vectors
      ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'mod'");
    }
    {
      Inputs in = runs;
      in.mod.resize(9 * dims.dim);  // one set for two runs
      ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "'mod'");
    }
    {
      Inputs in = runs;
      in.run_rows = {1, 2};  // three of the four tokens
      in.mod.resize(2 * 9 * dims.dim);
      ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "add up to 3 tokens");
    }
    {
      Inputs in = runs;
      in.run_rows = {0, 4};
      ZT_CHECK_ERR_MSG(block.value().run(in.view(), false), Errc::InvalidArgument, "run 0 has no tokens");
    }
    {
      // seventeen runs: more than the block takes, refused as unsupported and not approximated
      const Inputs many = make_inputs(dims, 17, 3, 79, std::vector<std::uint32_t>(17, 1));
      ZT_CHECK_ERR_MSG(block.value().run(many.view(), false), Errc::Unsupported, "at most 16");
      const Inputs limit = make_inputs(dims, 16, 3, 83, std::vector<std::uint32_t>(16, 1));
      ZT_CHECK_OK(block.value().run(limit.view(), false));
    }
  }

  // and after every refusal the block still runs
  Result<BlockResult> after = block.value().run(good.view(), false);
  ZT_REQUIRE_OK(after);
  ZT_CHECK_EQ(after.value().x.size(), good.x.size());
}

// Z-351b: the int8 ConvRot layer (the distilled model's form, B2c's) is decoded in row slices that ask the cancel named to the thread (ltx25_weight_load.hpp's
// ScopedDecodeCancel), in the plain float32 form and the encoded forms, and the bytes out are those of the one call. [64, 16] at a slice of 64 weights is 4 rows a
// slice: 16 slices, 15 asks (none before the first).
ZT_TEST(ltx25_weights, an_int8_layers_decode_asks_the_cancel_between_row_slices_and_gives_the_bytes_of_the_one_call) {
  struct EnvPin {
    EnvPin() { set("64"); }
    ~EnvPin() { set(nullptr); }
    static void set(const char* value) {
#ifdef _WIN32
      _putenv_s("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", value != nullptr ? value : "");
#else
      if (value != nullptr) setenv("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", value, 1); else unsetenv("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS");
#endif
    }
  };
  std::vector<int> q(64 * 16);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int>((i * 7) % 23) - 11;
  std::vector<float> scales(64);
  for (std::size_t r = 0; r < scales.size(); ++r) scales[r] = 0.0625F * static_cast<float>(r + 1);
  const std::vector<TensorSpec> tensors = {
      {std::string(kPrefix) + "attn1.to_q.weight", "I8", {64, 16}, i8_bytes(q)},
      {std::string(kPrefix) + "attn1.to_q.weight_scale", "F32", {64, 1}, f32_bytes(scales)},
      {std::string(kPrefix) + "attn1.to_q.comfy_quant", "U8", {strlen(kRecord16)}, text_bytes(kRecord16)},
  };
  const std::filesystem::path path = write_safetensors("z351b_int8_layer.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);
  const EnvPin pin;

  // nothing in scope: the one call, no ask
  Result<LinearWeights> whole_plain = source.linear(LinearSlot::Attn1Q);
  Result<EncodedLinear> whole_bf16 = source.linear_encoded(LinearSlot::Attn1Q, DType::BF16);
  Result<EncodedLinear> whole_f16 = source.linear_encoded(LinearSlot::Attn1Q, DType::F16);
  ZT_REQUIRE_OK(whole_plain);
  ZT_REQUIRE_OK(whole_bf16);
  ZT_REQUIRE_OK(whole_f16);

  int asks = 0;
  int yes_at = 0;
  std::string site_seen;
  const std::function<bool()> cancel = [&] {
    ++asks;
    site_seen = host::current_poll_site;
    return yes_at > 0 && asks >= yes_at;
  };
  {
    const detail::ScopedDecodeCancel scope(&cancel, "while the test's int8 layer decodes");
    Result<LinearWeights> plain = source.linear(LinearSlot::Attn1Q);
    ZT_REQUIRE_OK(plain);
    ZT_CHECK(plain.value().weight == whole_plain.value().weight);
    ZT_CHECK_EQ(asks, 15);
    ZT_CHECK_EQ(site_seen, std::string("while the test's int8 layer decodes"));

    asks = 0;
    Result<EncodedLinear> bf16 = source.linear_encoded(LinearSlot::Attn1Q, DType::BF16);
    ZT_REQUIRE_OK(bf16);
    ZT_CHECK_EQ(bf16.value().weight_bytes, whole_bf16.value().weight_bytes);
    ZT_CHECK(std::memcmp(bf16.value().weight.get(), whole_bf16.value().weight.get(), static_cast<std::size_t>(bf16.value().weight_bytes)) == 0);
    ZT_CHECK_EQ(asks, 15);

    asks = 0;
    Result<EncodedLinear> f16 = source.linear_encoded(LinearSlot::Attn1Q, DType::F16);
    ZT_REQUIRE_OK(f16);
    ZT_CHECK(std::memcmp(f16.value().weight.get(), whole_f16.value().weight.get(), static_cast<std::size_t>(f16.value().weight_bytes)) == 0);
    ZT_CHECK_EQ(asks, 15);

    asks = 0;
    yes_at = 4;
    Result<LinearWeights> stopped = source.linear(LinearSlot::Attn1Q);
    ZT_REQUIRE(!stopped.ok());
    ZT_CHECK(stopped.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(asks, 4);
  }
  asks = 0;
  Result<LinearWeights> again = source.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().weight == whole_plain.value().weight);
  ZT_CHECK_EQ(asks, 0);
}

// Z-351b: the BF16 (and F16, F32) layer, which is what the distilled model's head layers are, is read to float32 in slices that ask the cancel in scope, the values the
// ones of the one call. [64, 16] at a slice of 64 values is 16 slices, 15 asks.
ZT_TEST(ltx25_weights, a_bf16_layers_read_asks_the_cancel_between_slices_and_gives_the_values_of_the_one_call) {
  struct EnvPin {
    EnvPin() {
#ifdef _WIN32
      _putenv_s("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "64");
#else
      setenv("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "64", 1);
#endif
    }
    ~EnvPin() {
#ifdef _WIN32
      _putenv_s("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "");
#else
      unsetenv("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS");
#endif
    }
  };
  std::vector<float> values(64 * 16);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = 0.015625F * static_cast<float>(static_cast<int>((i * 5) % 37) - 18);
  const std::filesystem::path path =
      write_safetensors("z351b_bf16_layer.safetensors", {{std::string(kPrefix) + "attn1.to_q.weight", "BF16", {64, 16}, bf16_bytes(values)}});
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointBlockSource source(file.value(), 3);
  const EnvPin pin;
  Result<LinearWeights> whole = source.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(whole);
  ZT_REQUIRE_EQ(whole.value().weight.size(), values.size());

  int asks = 0;
  int yes_at = 0;
  const std::function<bool()> cancel = [&] {
    ++asks;
    return yes_at > 0 && asks >= yes_at;
  };
  {
    const detail::ScopedDecodeCancel scope(&cancel, "while the test's bf16 layer reads");
    Result<LinearWeights> sliced = source.linear(LinearSlot::Attn1Q);
    ZT_REQUIRE_OK(sliced);
    ZT_CHECK(sliced.value().weight == whole.value().weight);
    ZT_CHECK_EQ(asks, 15);
    asks = 0;
    yes_at = 6;
    Result<LinearWeights> stopped = source.linear(LinearSlot::Attn1Q);
    ZT_REQUIRE(!stopped.ok());
    ZT_CHECK(stopped.error().code == Errc::Cancelled);
    ZT_CHECK_EQ(asks, 6);
  }
  asks = 0;
  Result<LinearWeights> again = source.linear(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().weight == whole.value().weight);
  ZT_CHECK_EQ(asks, 0);
}