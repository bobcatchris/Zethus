// The MiniMax H3 text encoder (h3_text.hpp: the Qwen3-VL language model of 50 NVFP4 layers) on the host reference backend (the mock plugin), for a small
// model of the same architecture: 4 query heads over 2 key/value heads (grouped-query attention), per-head q and k norms, split-half RoPE, SwiGLU, AWQ's
// pre_quant_scale on the output and down projections, NVFP4 projections and an int8 token table. The model's weights are made here (random matrices
// quantized to NVFP4 by the repository's own quantizer, so the host decode of the codes is what the model is) and the run is held against a float64
// definition of the model written in this file, from the same decoded weights, independent of the stage operations:
//
//   float32 run, decoded weights:  every stage relative L2 <= 5e-5
//   bfloat16 run, decoded weights: the last layer's output relative L2 <= 3e-2 (bfloat16 keeps 8 bits: three layers of roundings)
//   4-bit product (bfloat16):      the last layer's output relative L2 <= 0.35, and not equal to the decoded run's (the activation is rounded to 4 bits)
//
// What else is pinned: the default is the decoded weight (a prompt has a few rows: the 4-bit units would only round the activations) and the 4-bit
// product is opt-in; asking for it where the backend has no units is refused by name; a row of the output depends only on the rows before it; a run
// repeats and does not depend on what ran before (another length, a release); a file source reads what the memory source holds; the configuration
// reader and every refusal. No checkpoint, no GPU.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_text.hpp"
#include "zethus/core/h3_vision.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::h3;

namespace {

constexpr double kStrictRelL2 = 5e-5;
constexpr double kBf16RelL2 = 3e-2;
constexpr double kFp4RelL2 = 0.35;

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// Sets an environment variable for a scope.
class EnvVariable {
 public:
  EnvVariable(const char* name, const std::string& value) : name_(name) { set(value); }
  ~EnvVariable() { set(""); }
  EnvVariable(const EnvVariable&) = delete;
  EnvVariable& operator=(const EnvVariable&) = delete;

 private:
  void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

// A small deterministic generator of uniform values in [-1, 1).
class Lcg {
 public:
  explicit Lcg(std::uint64_t seed) : state_(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / 4503599627370496.0 - 1.0;  // 2^52
  }

 private:
  std::uint64_t state_;
};

TextDims tiny_dims() {
  TextDims d;
  d.vocab = 50;
  d.hidden = 128;
  d.ffn = 192;
  d.layers = 3;
  d.heads = 4;
  d.kv_heads = 2;
  d.head_dim = 32;
  d.norm_eps = 1e-6F;
  d.rope_theta = 5.0e6;
  d.mrope_section = {6, 5, 5};  // 16 rotary pairs: the height axis takes 1, 4, 7, 10, 13 and the width axis 2, 5, 8, 11, 14
  d.image_token = 49;           // the last id of the 50-token vocabulary stands for <|image_pad|>
  return d;
}

struct StoredLinear {
  std::uint32_t out{0}, in{0};
  std::vector<std::uint8_t> packed, scales;
  float tensor_scale{1.0F};
  std::vector<float> pre_scale;  // AWQ, empty for the layers that have none
  std::vector<float> decoded;    // what the codes are: the host decode, float32 [out, in]
};

struct StoredLayer {
  std::array<StoredLinear, kTextLinearCount> linears;
  std::array<std::vector<float>, kTextVectorCount> vectors;
};

// The model as the checkpoint would hold it.
struct TinyModel {
  TextDims dims;
  std::vector<StoredLayer> layers;
  std::vector<std::int8_t> table;    // int8 [vocab, hidden]
  std::vector<float> table_scales;   // [vocab]
};

TinyModel make_model(std::uint64_t seed) {
  TinyModel m;
  m.dims = tiny_dims();
  const TextDims& d = m.dims;
  Lcg rng(seed);
  const auto shape_of = [&](TextLinear slot) -> std::pair<std::uint32_t, std::uint32_t> {
    switch (slot) {
      case TextLinear::Q: return {d.q_width(), d.hidden};
      case TextLinear::K:
      case TextLinear::V: return {d.kv_width(), d.hidden};
      case TextLinear::Out: return {d.hidden, d.q_width()};
      case TextLinear::Gate:
      case TextLinear::Up: return {d.ffn, d.hidden};
      case TextLinear::Down: return {d.hidden, d.ffn};
    }
    return {0, 0};
  };
  for (std::uint32_t l = 0; l < d.layers; ++l) {
    StoredLayer layer;
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const auto slot = static_cast<TextLinear>(i);
      StoredLinear& s = layer.linears[i];
      std::tie(s.out, s.in) = shape_of(slot);
      std::vector<float> w(static_cast<std::size_t>(s.out) * s.in);
      const double amplitude = 1.7 / std::sqrt(static_cast<double>(s.in));
      for (float& v : w) v = static_cast<float>(rng.next() * amplitude);
      s.packed.resize(static_cast<std::size_t>(s.out) * s.in / 2);
      s.scales.assign(static_cast<std::size_t>(nvfp4::scale_storage_bytes(s.out, s.in)), 0);
      s.tensor_scale = nvfp4::quantize_rows(w.data(), s.out, s.in, s.packed.data(), s.scales.data());
      s.decoded.resize(w.size());
      const nvfp4::Layer view{s.out, s.in, s.packed, s.scales, s.tensor_scale};
      ZT_REQUIRE_OK(nvfp4::decode_rows(view, 0, s.out, nvfp4::Output::F32, reinterpret_cast<std::byte*>(s.decoded.data())));
      if (slot == TextLinear::Out || slot == TextLinear::Down) {
        s.pre_scale.resize(s.in);
        for (float& v : s.pre_scale) v = bf16_to_f32(f32_to_bf16(static_cast<float>(1.0 + 0.5 * rng.next())));
      }
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      const std::uint32_t width = (i == static_cast<std::size_t>(TextVector::QNorm) || i == static_cast<std::size_t>(TextVector::KNorm)) ? d.head_dim : d.hidden;
      layer.vectors[i].resize(width);
      for (float& v : layer.vectors[i]) v = static_cast<float>(1.0 + 0.3 * rng.next());
    }
    m.layers.push_back(std::move(layer));
  }
  m.table.resize(static_cast<std::size_t>(d.vocab) * d.hidden);
  for (std::int8_t& v : m.table) v = static_cast<std::int8_t>(std::lround(rng.next() * 127.0));
  m.table_scales.resize(d.vocab);
  for (float& v : m.table_scales) v = static_cast<float>(0.012 + 0.008 * rng.next());
  return m;
}

// The row of the token table the engine forms: bf16(int8) * bf16(scale), rounded to bfloat16.
std::vector<float> embedding_row(const TinyModel& m, std::int32_t id) {
  std::vector<float> row(m.dims.hidden);
  const float scale = bf16_to_f32(f32_to_bf16(m.table_scales[static_cast<std::size_t>(id)]));
  for (std::uint32_t c = 0; c < m.dims.hidden; ++c) {
    row[c] = bf16_to_f32(f32_to_bf16(static_cast<float>(m.table[static_cast<std::size_t>(id) * m.dims.hidden + c]) * scale));
  }
  return row;
}

class MemorySource final : public TextWeightSource {
 public:
  explicit MemorySource(const TinyModel& model) : model_(model) {}

  Result<TextLinearWeights> linear(std::uint32_t layer, TextLinear slot) override {
    ++linear_reads;
    if (layer >= model_.layers.size()) return make_error(Errc::NotFound, "no such layer");
    const StoredLinear& s = model_.layers[layer].linears[static_cast<std::size_t>(slot)];
    TextLinearWeights w;
    w.fp4.out_features = s.out;
    w.fp4.in_features = s.in;
    w.fp4.packed = s.packed;
    w.fp4.scales = s.scales;
    w.fp4.tensor_scale = s.tensor_scale;
    w.fp4.pre_scale = s.pre_scale;
    return w;
  }
  Result<std::vector<float>> vector(std::uint32_t layer, TextVector slot) override {
    if (layer >= model_.layers.size()) return make_error(Errc::NotFound, "no such layer");
    return model_.layers[layer].vectors[static_cast<std::size_t>(slot)];
  }
  Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) override {
    std::vector<float> out;
    for (std::int32_t id : ids) {
      if (id < 0 || static_cast<std::uint32_t>(id) >= model_.dims.vocab) return make_error(Errc::InvalidArgument, "token outside the vocabulary");
      const std::vector<float> row = embedding_row(model_, id);
      out.insert(out.end(), row.begin(), row.end());
    }
    return out;
  }
  void will_need() override { ++hints; }

  int linear_reads{0};
  int hints{0};

 private:
  const TinyModel& model_;
};

// ------------------------------------------------------------------------------------------------------------------------ the definition

using Matrix = std::vector<double>;  // row-major

Matrix project(const Matrix& x, std::size_t rows, const StoredLinear& s) {
  Matrix y(rows * s.out, 0.0);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::uint32_t o = 0; o < s.out; ++o) {
      double acc = 0.0;
      for (std::uint32_t i = 0; i < s.in; ++i) acc += x[r * s.in + i] * static_cast<double>(s.decoded[static_cast<std::size_t>(o) * s.in + i]);
      y[r * s.out + o] = acc;
    }
  }
  return y;
}

Matrix with_awq(Matrix x, std::size_t rows, const StoredLinear& s) {
  if (s.pre_scale.empty()) return x;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::uint32_t i = 0; i < s.in; ++i) x[r * s.in + i] *= static_cast<double>(s.pre_scale[i]);
  }
  return x;
}

// rms_norm over every row of `cols`, times the weight.
Matrix rms_norm(const Matrix& x, std::size_t rows, std::size_t cols, const std::vector<float>& weight, double eps) {
  Matrix y(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (std::size_t c = 0; c < cols; ++c) sum += x[r * cols + c] * x[r * cols + c];
    const double inv = 1.0 / std::sqrt(sum / static_cast<double>(cols) + eps);
    for (std::size_t c = 0; c < cols; ++c) y[r * cols + c] = x[r * cols + c] * inv * static_cast<double>(weight[c]);
  }
  return y;
}

struct Reference {
  Matrix embed;
  std::vector<Matrix> q_proj, k_proj, attn, x1, mlp, out;  // by layer
};

// A picture of a prompt for the definition: its rows, the merged grid, the tower's features for the placeholders and its deep-stack maps (float values, as the
// tower hands them over).
struct RefVisual {
  std::size_t start{0}, rows{0}, cols{0};
  std::vector<float> merged;                  // [rows * cols, hidden]
  std::vector<std::vector<float>> deepstack;  // [maps][rows * cols, hidden]
};

// The three position axes of the engine's `_mrope_positions` (written out here again, in plain integers): text advances all three; a picture's rows share the first axis,
// take their row and their column on the other two, and the text after it resumes past the picture's larger side.
std::array<std::vector<long long>, 3> definition_positions(const std::vector<RefVisual>& visuals, std::size_t T) {
  std::array<std::vector<long long>, 3> p;
  for (auto& axis : p) axis.assign(T, 0);
  long long cursor = 0, offset = 0;
  const auto text_until = [&](long long end) {
    for (long long t = cursor; t < end; ++t) {
      for (auto& axis : p) axis[static_cast<std::size_t>(t)] = t + offset;
    }
  };
  for (const RefVisual& v : visuals) {
    const long long start = static_cast<long long>(v.start), size = static_cast<long long>(v.rows * v.cols);
    text_until(start);
    for (long long i = 0; i < size; ++i) {
      p[0][static_cast<std::size_t>(start + i)] = start + offset;
      p[1][static_cast<std::size_t>(start + i)] = start + offset + i / static_cast<long long>(v.cols);
      p[2][static_cast<std::size_t>(start + i)] = start + offset + i % static_cast<long long>(v.cols);
    }
    offset += static_cast<long long>(std::max(v.rows, v.cols)) - size;
    cursor = start + size;
  }
  text_until(static_cast<long long>(T));
  return p;
}

Reference reference(const TinyModel& m, std::span<const std::int32_t> ids, const std::vector<RefVisual>& visuals = {}) {
  const TextDims& d = m.dims;
  const std::size_t T = ids.size(), H = d.hidden, hd = d.head_dim, half = hd / 2, group = d.group();
  Reference ref;
  Matrix x(T * H);
  for (std::size_t t = 0; t < T; ++t) {
    const std::vector<float> row = embedding_row(m, ids[t]);
    for (std::size_t c = 0; c < H; ++c) x[t * H + c] = static_cast<double>(row[c]);
  }
  for (const RefVisual& v : visuals) {
    for (std::size_t i = 0; i < v.rows * v.cols * H; ++i) x[v.start * H + i] = static_cast<double>(v.merged[i]);
  }
  const std::array<std::vector<long long>, 3> positions = definition_positions(visuals, T);
  // the interleaved mrope: the pair's axis (the height axis takes 1, 4, ... below 3 * section[1], the width axis 2, 5, ... below 3 * section[2])
  const auto axis_of = [&](std::size_t pair) -> std::size_t {
    if (pair % 3 == 1 && pair < static_cast<std::size_t>(d.mrope_section[1]) * 3) return 1;
    if (pair % 3 == 2 && pair < static_cast<std::size_t>(d.mrope_section[2]) * 3) return 2;
    return 0;
  };
  ref.embed = x;
  for (std::uint32_t l = 0; l < d.layers; ++l) {
    const StoredLayer& layer = m.layers[l];
    const auto lin = [&](TextLinear slot) -> const StoredLinear& { return layer.linears[static_cast<std::size_t>(slot)]; };
    const auto vec = [&](TextVector slot) -> const std::vector<float>& { return layer.vectors[static_cast<std::size_t>(slot)]; };

    const Matrix n = rms_norm(x, T, H, vec(TextVector::InputNorm), d.norm_eps);
    Matrix q = project(n, T, lin(TextLinear::Q)), k = project(n, T, lin(TextLinear::K)), v = project(n, T, lin(TextLinear::V));
    ref.q_proj.push_back(q);
    ref.k_proj.push_back(k);
    q = rms_norm(q, T * d.heads, hd, vec(TextVector::QNorm), d.norm_eps);
    k = rms_norm(k, T * d.kv_heads, hd, vec(TextVector::KNorm), d.norm_eps);
    // split-half RoPE over the whole head
    const auto rotate = [&](Matrix& a, std::size_t heads) {
      for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t h = 0; h < heads; ++h) {
          double* head = &a[(t * heads + h) * hd];
          for (std::size_t p = 0; p < half; ++p) {
            const double angle = static_cast<double>(positions[axis_of(p)][t]) * std::pow(d.rope_theta, -static_cast<double>(2 * p) / static_cast<double>(hd));
            const double c = std::cos(angle), s = std::sin(angle);
            const double a0 = head[p], a1 = head[p + half];
            head[p] = a0 * c - a1 * s;
            head[p + half] = a1 * c + a0 * s;
          }
        }
      }
    };
    rotate(q, d.heads);
    rotate(k, d.kv_heads);
    Matrix context(T * d.q_width(), 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    for (std::size_t h = 0; h < d.heads; ++h) {
      const std::size_t kv = h / group;
      for (std::size_t i = 0; i < T; ++i) {
        std::vector<double> p(i + 1);
        double peak = -1e300;
        for (std::size_t j = 0; j <= i; ++j) {
          double acc = 0.0;
          for (std::size_t c = 0; c < hd; ++c) acc += q[(i * d.heads + h) * hd + c] * k[(j * d.kv_heads + kv) * hd + c];
          p[j] = acc * scale;
          peak = std::max(peak, p[j]);
        }
        double total = 0.0;
        for (double& e : p) {
          e = std::exp(e - peak);
          total += e;
        }
        for (std::size_t j = 0; j <= i; ++j) {
          for (std::size_t c = 0; c < hd; ++c) context[i * d.q_width() + h * hd + c] += p[j] / total * v[(j * d.kv_heads + kv) * hd + c];
        }
      }
    }
    const Matrix attn = project(with_awq(context, T, lin(TextLinear::Out)), T, lin(TextLinear::Out));
    ref.attn.push_back(attn);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += attn[i];
    ref.x1.push_back(x);

    const Matrix n2 = rms_norm(x, T, H, vec(TextVector::PostAttentionNorm), d.norm_eps);
    Matrix gate = project(n2, T, lin(TextLinear::Gate)), up = project(n2, T, lin(TextLinear::Up));
    for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1.0 + std::exp(-gate[i])) * up[i];
    const Matrix mlp = project(with_awq(gate, T, lin(TextLinear::Down)), T, lin(TextLinear::Down));
    ref.mlp.push_back(mlp);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += mlp[i];
    ref.out.push_back(x);
    // the deep-stack maps: added to the pictures' rows after the first layers
    for (const RefVisual& picture : visuals) {
      if (l < picture.deepstack.size()) {
        for (std::size_t i = 0; i < picture.rows * picture.cols * H; ++i) x[picture.start * H + i] += static_cast<double>(picture.deepstack[l][i]);
      }
    }
  }
  return ref;
}

double rel_l2(std::span<const float> got, const Matrix& want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double diff = static_cast<double>(got[i]) - want[i];
    num += diff * diff;
    den += want[i] * want[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double rel_l2_floats(std::span<const float> got, std::span<const float> want) {
  ZT_REQUIRE_EQ(got.size(), want.size());
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double diff = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    num += diff * diff;
    den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

const std::vector<float>& stage_values(const TextResult& r, const std::string& name) {
  for (const ltx25::BlockStage& s : r.stages) {
    if (s.name == name) return s.values;
  }
  zt::fatal(__FILE__, __LINE__, "the result has no stage '" + name + "'");
}

struct Run {
  TextResult result;
  ltx25::WeightDecodeCounts counts;
};

Run run_encoder(const TinyModel& m, DType act, std::span<const std::int32_t> ids, ltx25::BlockOptions options = {}, bool capture = true) {
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, act, source, options);
  ZT_REQUIRE_OK(encoder);
  TextInputs in;
  in.ids = ids;
  Result<TextResult> result = encoder.value().run(in, capture);
  ZT_REQUIRE_OK(result);
  ZT_CHECK(source.hints >= 1);
  return {std::move(result).value(), encoder.value().weight_decode_counts()};
}

const std::vector<std::int32_t> kPrompt = {3, 17, 17, 42, 8, 0, 29};  // 7 tokens, one repeated

ltx25::BlockOptions dequant_options() {
  ltx25::BlockOptions o;
  o.nvfp4_compute = ltx25::BlockOptions::Nvfp4Compute::Dequant;
  return o;
}

ltx25::BlockOptions fp4_options() {
  ltx25::BlockOptions o;
  o.nvfp4_compute = ltx25::BlockOptions::Nvfp4Compute::Fp4;
  return o;
}

}  // namespace

// ============================================================================================================================ the definition

ZT_TEST(h3_text, a_float32_run_is_the_float64_definition_stage_by_stage) {
  const TinyModel m = make_model(7);
  const Reference ref = reference(m, kPrompt);
  const Run run = run_encoder(m, DType::F32, kPrompt, dequant_options());
  ZT_CHECK_EQ(run.result.tokens, kPrompt.size());
  ZT_CHECK_EQ(run.counts.device_layers, static_cast<std::uint64_t>(m.dims.layers) * kTextLinearCount);
  ZT_CHECK_EQ(run.counts.fp4_layers, 0u);
  ZT_CHECK_EQ(run.result.stages.size(), 1u + m.dims.layers * 6u);
  ZT_CHECK(rel_l2(stage_values(run.result, "embed"), ref.embed) <= kStrictRelL2);
  for (std::uint32_t l = 0; l < m.dims.layers; ++l) {
    const auto name = [&](const char* what) { return strf("L%u.%s", l, what); };
    ZT_CHECK(rel_l2(stage_values(run.result, name("q_proj")), ref.q_proj[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("k_proj")), ref.k_proj[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("attn")), ref.attn[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("x1")), ref.x1[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("mlp")), ref.mlp[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("out")), ref.out[l]) <= kStrictRelL2);
  }
  // the states are the last layer's output, with no final norm
  ZT_CHECK(rel_l2(run.result.states, ref.out.back()) <= kStrictRelL2);
  ZT_CHECK(run.result.states == stage_values(run.result, strf("L%u.out", m.dims.layers - 1)));
  ZT_CHECK(run.result.seconds >= 0.0 && run.result.layer_load_seconds >= 0.0 && run.result.layer_run_seconds >= 0.0);
}

ZT_TEST(h3_text, the_awq_factors_matter) {
  // the definition without the factors is far from the model, so the stages above would have failed had the encoder left them out
  TinyModel m = make_model(7);
  const Reference with = reference(m, kPrompt);
  for (StoredLayer& layer : m.layers) {
    for (StoredLinear& s : layer.linears) std::fill(s.pre_scale.begin(), s.pre_scale.end(), 1.0F);
  }
  const Reference without = reference(m, kPrompt);
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < with.out.back().size(); ++i) {
    const double diff = with.out.back()[i] - without.out.back()[i];
    num += diff * diff;
    den += with.out.back()[i] * with.out.back()[i];
  }
  ZT_CHECK(std::sqrt(num / den) > 0.05);
}

ZT_TEST(h3_text, a_bfloat16_run_is_near_the_definition) {
  const TinyModel m = make_model(7);
  const Reference ref = reference(m, kPrompt);
  const Run run = run_encoder(m, DType::BF16, kPrompt, dequant_options());
  const double err = rel_l2(run.result.states, ref.out.back());
  std::printf("[h3_text] bfloat16 vs the definition: relative L2 %.3g\n", err);
  ZT_CHECK(err <= kBf16RelL2);
  ZT_CHECK(err > kStrictRelL2);  // bfloat16 does round
  for (float v : run.result.states) ZT_CHECK(bf16_to_f32(f32_to_bf16(v)) == v);  // the states are bfloat16's values
}

// ============================================================================================================================ the 4-bit product

ZT_TEST(h3_text, the_default_is_the_decoded_weight_and_the_4bit_product_is_opt_in) {
  const TinyModel m = make_model(7);
  const Reference ref = reference(m, kPrompt);
  const Run decoded = run_encoder(m, DType::BF16, kPrompt, dequant_options(), false);
  const Run defaulted = run_encoder(m, DType::BF16, kPrompt, {}, false);
  ZT_CHECK_EQ(defaulted.counts.fp4_layers, 0u);
  ZT_CHECK(defaulted.result.states == decoded.result.states);

  const Run fp4 = run_encoder(m, DType::BF16, kPrompt, fp4_options(), false);
  ZT_CHECK_EQ(fp4.counts.fp4_layers, static_cast<std::uint64_t>(m.dims.layers) * kTextLinearCount);
  const double err = rel_l2(fp4.result.states, ref.out.back());
  std::printf("[h3_text] 4-bit product vs the definition: relative L2 %.3g\n", err);
  ZT_CHECK(err <= kFp4RelL2);
  ZT_CHECK(fp4.result.states != decoded.result.states);

  {  // the diagnostic variable, when the options say nothing
    EnvVariable variable("ZETHUS_H3_TEXT_COMPUTE", "fp4");
    const Run named = run_encoder(m, DType::BF16, kPrompt, {}, false);
    ZT_CHECK_EQ(named.counts.fp4_layers, static_cast<std::uint64_t>(m.dims.layers) * kTextLinearCount);
    ZT_CHECK(named.result.states == fp4.result.states);
    // ... and the options win over it
    const Run overridden = run_encoder(m, DType::BF16, kPrompt, dequant_options(), false);
    ZT_CHECK_EQ(overridden.counts.fp4_layers, 0u);
  }
}

ZT_TEST(h3_text, the_4bit_product_asked_for_where_the_backend_has_none_is_refused_by_name) {
  const TinyModel m = make_model(7);
  EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", "33,34");
  host::Context ctx = mock_context();
  MemorySource source(m);
  {
    Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::BF16, source, fp4_options());
    ZT_REQUIRE_OK(encoder);
    TextInputs in;
    in.ids = kPrompt;
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::Unsupported, "4-bit product was asked for");
  }
  {  // the default does not ask, and the decoded run goes on
    Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::BF16, source, {});
    ZT_REQUIRE_OK(encoder);
    TextInputs in;
    in.ids = kPrompt;
    Result<TextResult> result = encoder.value().run(in);
    ZT_REQUIRE_OK(result);
    ZT_CHECK_EQ(encoder.value().weight_decode_counts().fp4_layers, 0u);
  }
}

// ============================================================================================================================ the run

ZT_TEST(h3_text, a_row_depends_only_on_the_rows_before_it_and_a_run_repeats) {
  const TinyModel m = make_model(11);
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::BF16, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  TextInputs full, prefix, other;
  full.ids = kPrompt;
  prefix.ids = std::span<const std::int32_t>(kPrompt).first(4);
  const std::vector<std::int32_t> different = {5, 5, 5};
  other.ids = different;

  Result<TextResult> a = encoder.value().run(full);
  ZT_REQUIRE_OK(a);
  Result<TextResult> p = encoder.value().run(prefix);  // another length: the scratch and the tables are made again
  ZT_REQUIRE_OK(p);
  Result<TextResult> o = encoder.value().run(other);
  ZT_REQUIRE_OK(o);
  Result<TextResult> again = encoder.value().run(full);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(a->states == again->states);  // nothing of the runs in between is left in the next
  const std::size_t H = m.dims.hidden;
  ZT_REQUIRE_EQ(p->states.size(), 4 * H);
  ZT_CHECK(std::equal(p->states.begin(), p->states.end(), a->states.begin()));  // causal: the first four rows of the prompt are the four-token prompt's rows

  ZT_REQUIRE_OK(encoder.value().release());
  Result<TextResult> released = encoder.value().run(full);
  ZT_REQUIRE_OK(released);
  ZT_CHECK(a->states == released->states);

  // the same prompt on a second encoder
  const Run other_encoder = run_encoder(m, DType::BF16, kPrompt, dequant_options(), false);
  ZT_CHECK(a->states == other_encoder.result.states);
}

ZT_TEST(h3_text, the_stages_asked_for_come_back_and_no_others) {
  const TinyModel m = make_model(7);
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::F32, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  TextInputs in;
  in.ids = kPrompt;
  const std::array<std::uint32_t, 1> wanted = {1};
  Result<TextResult> r = encoder.value().run(in, true, wanted);
  ZT_REQUIRE_OK(r);
  ZT_CHECK_EQ(r->stages.size(), 1u + 6u);
  ZT_CHECK(r->stages.front().name == "embed");
  for (std::size_t i = 1; i < r->stages.size(); ++i) ZT_CHECK(r->stages[i].name.rfind("L1.", 0) == 0);
  Result<TextResult> none = encoder.value().run(in);
  ZT_REQUIRE_OK(none);
  ZT_CHECK(none->stages.empty());
  ZT_CHECK(none->states == r->states);
}

ZT_TEST(h3_text, refusals_and_the_cancel_hook) {
  const TinyModel m = make_model(7);
  host::Context ctx = mock_context();
  MemorySource source(m);
  {  // the activation type and the dimensions
    ZT_CHECK_ERR_MSG(H3TextEncoder::create(ctx, m.dims, DType::F16, source), Errc::Unsupported, "F32 or BF16");
    TextDims odd = m.dims;
    odd.kv_heads = 3;
    ZT_CHECK_ERR_MSG(H3TextEncoder::create(ctx, odd, DType::BF16, source), Errc::InvalidArgument, "key/value heads");
    odd = m.dims;
    odd.head_dim = 31;
    ZT_CHECK_ERR_MSG(H3TextEncoder::create(ctx, odd, DType::BF16, source), Errc::InvalidArgument, "even");
    odd = m.dims;
    odd.layers = 0;
    ZT_CHECK_ERR_MSG(H3TextEncoder::create(ctx, odd, DType::BF16, source), Errc::InvalidArgument, "non-zero");
  }
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::BF16, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  {  // the prompt
    TextInputs in;
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::InvalidArgument, "tokens");
    const std::vector<std::int32_t> bad = {1, 50};
    in.ids = bad;
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::InvalidArgument, "vocabulary");
    const std::vector<std::int32_t> negative = {-1};
    in.ids = negative;
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::InvalidArgument, "vocabulary");
    const std::vector<std::int32_t> too_many(kTextMaxTokens + 1, 1);
    in.ids = too_many;
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::InvalidArgument, "tokens");
  }
  {  // the cancel hook is asked before every layer and stops the run
    TextInputs in;
    in.ids = kPrompt;
    int asked = 0;
    in.cancelled = [&] { return ++asked == 2; };
    ZT_CHECK_ERR_MSG(encoder.value().run(in), Errc::Cancelled, "before layer 2 of 3");
    ZT_CHECK_EQ(asked, 2);
    // and the encoder is usable afterwards
    in.cancelled = {};
    ZT_CHECK(encoder.value().run(in).ok());
  }
}

// ---------------------------------------------------------------------------------------------------------------------- pictures in the prompt

namespace {

// A picture with seeded features: `maps` deep-stack maps, values of the size the tower makes (a few units).
RefVisual make_visual(const TextDims& d, std::size_t start, std::size_t rows, std::size_t cols, std::size_t maps, std::uint64_t seed) {
  RefVisual v;
  v.start = start;
  v.rows = rows;
  v.cols = cols;
  Lcg rng(seed);
  const auto fill = [&](std::size_t count) {
    std::vector<float> out(count);
    for (float& value : out) value = static_cast<float>(rng.next() * 3.0);
    return out;
  };
  v.merged = fill(rows * cols * d.hidden);
  for (std::size_t k = 0; k < maps; ++k) v.deepstack.push_back(fill(rows * cols * d.hidden));
  return v;
}

// The prompt of the pictures below: three text tokens, a 2 x 2 picture (rows 3 to 6), three text tokens, a 1 x 3 picture (rows 10 to 12), two text tokens.
std::vector<std::int32_t> picture_prompt(const TextDims& d) {
  std::vector<std::int32_t> ids = {3, 17, 5};
  ids.insert(ids.end(), 4, d.image_token);
  for (std::int32_t t : {6, 17, 8}) ids.push_back(t);
  ids.insert(ids.end(), 3, d.image_token);
  ids.push_back(29);
  ids.push_back(2);
  return ids;
}

std::vector<RefVisual> picture_set(const TextDims& d, std::size_t maps, std::uint64_t seed = 11) {
  return {make_visual(d, 3, 2, 2, maps, seed), make_visual(d, 10, 1, 3, maps, seed + 1)};
}

std::vector<TextVisual> text_visuals(const std::vector<RefVisual>& pictures) {
  std::vector<TextVisual> out;
  for (const RefVisual& p : pictures) {
    TextVisual v;
    v.start = static_cast<std::uint32_t>(p.start);
    v.rows = static_cast<std::uint32_t>(p.rows);
    v.cols = static_cast<std::uint32_t>(p.cols);
    v.merged = p.merged;
    for (const std::vector<float>& map : p.deepstack) v.deepstack.emplace_back(map);
    out.push_back(std::move(v));
  }
  return out;
}

Run run_pictured(const TinyModel& m, DType act, std::span<const std::int32_t> ids, const std::vector<TextVisual>& visuals, ltx25::BlockOptions options = dequant_options(),
                 bool capture = true) {
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, act, source, options);
  ZT_REQUIRE_OK(encoder);
  TextInputs in;
  in.ids = ids;
  in.visuals = visuals;
  Result<TextResult> result = encoder.value().run(in, capture);
  ZT_REQUIRE_OK(result);
  return {std::move(result).value(), encoder.value().weight_decode_counts()};
}

}  // namespace

ZT_TEST(h3_text, a_prompt_with_pictures_is_the_float64_definition_stage_by_stage) {
  const TinyModel m = make_model(7);
  const std::vector<std::int32_t> ids = picture_prompt(m.dims);
  ZT_REQUIRE_EQ(ids.size(), std::size_t{15});
  const std::vector<RefVisual> pictures = picture_set(m.dims, 3);
  const Reference ref = reference(m, ids, pictures);
  const std::vector<TextVisual> visuals = text_visuals(pictures);
  const Run run = run_pictured(m, DType::F32, ids, visuals);

  // the placeholders' rows are the tower's features, not the token table's
  ZT_CHECK(rel_l2(stage_values(run.result, "embed"), ref.embed) <= kStrictRelL2);
  for (std::uint32_t l = 0; l < m.dims.layers; ++l) {
    const auto name = [&](const char* what) { return strf("L%u.%s", l, what); };
    ZT_CHECK(rel_l2(stage_values(run.result, name("q_proj")), ref.q_proj[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("k_proj")), ref.k_proj[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("attn")), ref.attn[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("x1")), ref.x1[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("mlp")), ref.mlp[l]) <= kStrictRelL2);
    ZT_CHECK(rel_l2(stage_values(run.result, name("out")), ref.out[l]) <= kStrictRelL2);
  }
  // the states are the last layer's output after its deep-stack add (the stage "out" is taken before it; with three maps and three layers the last layer has one)
  const std::size_t H = m.dims.hidden;
  Matrix want = ref.out.back();
  for (const RefVisual& v : pictures) {
    for (std::size_t i = 0; i < v.rows * v.cols * H; ++i) want[v.start * H + i] += static_cast<double>(v.deepstack[m.dims.layers - 1][i]);
  }
  ZT_CHECK(rel_l2(run.result.states, want) <= kStrictRelL2);

  // the tags: the placeholders and the markers around each picture are 0
  std::vector<std::uint8_t> tags(ids.size(), 1);
  for (const RefVisual& v : pictures) {
    for (std::size_t t = v.start == 0 ? 0 : v.start - 1; t < std::min(ids.size(), v.start + v.rows * v.cols + 1); ++t) tags[t] = 0;
  }
  ZT_CHECK(run.result.tags == tags);

  // the pictures change what the prompt means: the same ids as plain tokens are another result
  const Run plain = run_encoder(m, DType::F32, ids, dequant_options());
  ZT_CHECK(rel_l2_floats(plain.result.states, std::vector<float>(run.result.states.begin(), run.result.states.end())) > 1e-2);
  ZT_CHECK(plain.result.tags.empty());
}

ZT_TEST(h3_text, the_positions_of_the_definition_are_the_vision_modules) {
  const TextDims d = tiny_dims();
  const std::vector<RefVisual> pictures = picture_set(d, 0);
  std::vector<vision::VisualSpan> spans;
  for (const RefVisual& v : pictures) spans.push_back({static_cast<std::uint32_t>(v.start), static_cast<std::uint32_t>(v.rows), static_cast<std::uint32_t>(v.cols)});
  const std::array<std::vector<long long>, 3> mine = definition_positions(pictures, 15);
  const std::array<std::vector<std::int64_t>, 3> theirs = vision::mrope_positions(spans, 15);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    ZT_REQUIRE_EQ(mine[axis].size(), theirs[axis].size());
    for (std::size_t t = 0; t < mine[axis].size(); ++t) ZT_CHECK_EQ(mine[axis][t], static_cast<long long>(theirs[axis][t]));
  }
  // and the picture's rows differ across the axes (the 2 x 2 picture: row and column of each placeholder)
  ZT_CHECK_EQ(mine[1][3], 3);
  ZT_CHECK_EQ(mine[1][5], 4);
  ZT_CHECK_EQ(mine[2][4], 4);
  ZT_CHECK_EQ(mine[0][6], 3);
  ZT_CHECK_EQ(mine[0][7], 5);  // the text after the picture resumes after its larger side (2): 7 + (2 - 4)
}

ZT_TEST(h3_text, fewer_deep_stack_maps_than_layers_and_a_bfloat16_run) {
  const TinyModel m = make_model(7);
  const std::vector<std::int32_t> ids = picture_prompt(m.dims);
  // two maps over three layers: the third layer adds nothing
  {
    const std::vector<RefVisual> pictures = picture_set(m.dims, 2);
    const Reference ref = reference(m, ids, pictures);
    const std::vector<TextVisual> visuals = text_visuals(pictures);
    const Run run = run_pictured(m, DType::F32, ids, visuals);
    ZT_CHECK(rel_l2(run.result.states, ref.out.back()) <= kStrictRelL2);
  }
  // no maps at all: the features replace the rows and the positions differ, nothing is added
  {
    const std::vector<RefVisual> pictures = picture_set(m.dims, 0);
    const Reference ref = reference(m, ids, pictures);
    const Run run = run_pictured(m, DType::F32, ids, text_visuals(pictures));
    ZT_CHECK(rel_l2(run.result.states, ref.out.back()) <= kStrictRelL2);
  }
  // bfloat16: the activation type's rounding of everything, the last layer's output near the definition
  {
    const std::vector<RefVisual> pictures = picture_set(m.dims, 3);
    const Reference ref = reference(m, ids, pictures);
    const std::size_t H = m.dims.hidden;
    Matrix want = ref.out.back();
    for (const RefVisual& v : pictures) {
      for (std::size_t i = 0; i < v.rows * v.cols * H; ++i) want[v.start * H + i] += static_cast<double>(v.deepstack[m.dims.layers - 1][i]);
    }
    const Run run = run_pictured(m, DType::BF16, ids, text_visuals(pictures));
    const double err = rel_l2(run.result.states, want);
    std::printf("[h3_text] bfloat16 run with pictures: states rel L2 %.3e (limit %.1e)\n", err, kBf16RelL2);
    ZT_CHECK(err <= kBf16RelL2);
    // every state is a bfloat16 value
    std::size_t not_bf16 = 0;
    for (float value : run.result.states) not_bf16 += bf16_to_f32(f32_to_bf16(value)) != value ? std::size_t{1} : std::size_t{0};
    ZT_CHECK_EQ(not_bf16, std::size_t{0});
  }
}

ZT_TEST(h3_text, one_encoder_serves_a_prompt_with_pictures_and_one_without) {
  const TinyModel m = make_model(7);
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::F32, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  const std::vector<std::int32_t> ids = picture_prompt(m.dims);
  const std::vector<RefVisual> pictures = picture_set(m.dims, 3);
  const std::vector<TextVisual> visuals = text_visuals(pictures);
  TextInputs plain;
  plain.ids = ids;
  TextInputs pictured = plain;
  pictured.visuals = visuals;
  Result<TextResult> a = encoder.value().run(plain);
  Result<TextResult> b = encoder.value().run(pictured);
  Result<TextResult> c = encoder.value().run(plain);  // the RoPE tables are the plain ones again
  Result<TextResult> d = encoder.value().run(pictured);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(c);
  ZT_REQUIRE_OK(d);
  ZT_CHECK(a->states == c->states);
  ZT_CHECK(b->states == d->states);
  ZT_CHECK(a->states != b->states);
  // a different picture at the same rows is a different result: the features are read, not cached
  const std::vector<RefVisual> other = picture_set(m.dims, 3, 99);
  const std::vector<TextVisual> other_visuals = text_visuals(other);
  TextInputs second = plain;
  second.visuals = other_visuals;
  Result<TextResult> e = encoder.value().run(second);
  ZT_REQUIRE_OK(e);
  ZT_CHECK(e->states != b->states);
}

ZT_TEST(h3_text, pictures_that_do_not_fit_the_prompt_are_refused_by_name) {
  const TinyModel m = make_model(7);
  host::Context ctx = mock_context();
  MemorySource source(m);
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::F32, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  const std::vector<std::int32_t> ids = picture_prompt(m.dims);
  const auto attempt = [&](std::vector<RefVisual> pictures, const std::vector<std::int32_t>& prompt = {}) {
    const std::vector<TextVisual> visuals = text_visuals(pictures);
    TextInputs in;
    in.ids = prompt.empty() ? std::span<const std::int32_t>(ids) : std::span<const std::int32_t>(prompt);
    in.visuals = visuals;
    return encoder.value().run(in);
  };
  {  // overlapping and out of order
    std::vector<RefVisual> p = picture_set(m.dims, 3);
    p[1].start = 5;
    ZT_CHECK_ERR_MSG(attempt(p), Errc::InvalidArgument, "do not overlap");
    std::vector<RefVisual> swapped = picture_set(m.dims, 3);
    std::swap(swapped[0], swapped[1]);
    ZT_CHECK_ERR_MSG(attempt(swapped), Errc::InvalidArgument, "do not overlap");
  }
  {  // past the end
    std::vector<RefVisual> p = picture_set(m.dims, 3);
    p[1].start = 13;
    ZT_CHECK_ERR_MSG(attempt(p), Errc::InvalidArgument, "past the prompt");
  }
  {  // no rows
    std::vector<RefVisual> p = picture_set(m.dims, 3);
    p[0].rows = 0;
    p[0].merged.clear();
    p[0].deepstack.assign(3, {});
    ZT_CHECK_ERR_MSG(attempt(p), Errc::InvalidArgument, "no rows");
  }
  {  // features of the wrong length
    std::vector<RefVisual> p = picture_set(m.dims, 3);
    p[0].merged.pop_back();
    ZT_CHECK_ERR_MSG(attempt(p), Errc::InvalidArgument, "feature values");
  }
  {  // a map of the wrong length, a picture with another number of maps, more maps than layers
    std::vector<RefVisual> p = picture_set(m.dims, 3);
    p[1].deepstack[1].pop_back();
    ZT_CHECK_ERR_MSG(attempt(p), Errc::InvalidArgument, "deep-stack map 1");
    std::vector<RefVisual> uneven = picture_set(m.dims, 3);
    uneven[1].deepstack.pop_back();
    ZT_CHECK_ERR_MSG(attempt(uneven), Errc::InvalidArgument, "deep-stack maps");
    ZT_CHECK_ERR_MSG(attempt(picture_set(m.dims, 4)), Errc::InvalidArgument, "deep-stack maps");
  }
  {  // a row that does not hold the placeholder
    std::vector<std::int32_t> prompt = ids;
    prompt[4] = 1;
    ZT_CHECK_ERR_MSG(attempt(picture_set(m.dims, 3), prompt), Errc::InvalidArgument, "not the picture placeholder");
  }
  // and the encoder runs after every refusal
  ZT_CHECK(attempt(picture_set(m.dims, 3)).ok());
}

// ---------------------------------------------------------------------------------------------------------------------- a source that is wrong

namespace {

class Wrong final : public TextWeightSource {
 public:
  enum class Fault { WrongShape, ShortFactors, Bias, ShortVector, Missing };
  Wrong(const TinyModel& model, Fault fault) : inner_(model), fault_(fault) {}
  Result<TextLinearWeights> linear(std::uint32_t layer, TextLinear slot) override {
    Result<TextLinearWeights> w = inner_.linear(layer, slot);
    if (!w) return w;
    if (layer == 1 && slot == TextLinear::Gate) {
      if (fault_ == Fault::WrongShape) w.value().fp4.out_features -= 16;
      if (fault_ == Fault::Missing) return make_error(Errc::NotFound, "gone");
    }
    if (layer == 1 && slot == TextLinear::Out && fault_ == Fault::ShortFactors) w.value().fp4.pre_scale.pop_back();
    if (layer == 1 && slot == TextLinear::Up && fault_ == Fault::Bias) {
      bias_ = std::vector<float>(w.value().fp4.out_features, 0.5F);
      w.value().fp4.bias = bias_;
    }
    return w;
  }
  Result<std::vector<float>> vector(std::uint32_t layer, TextVector slot) override {
    Result<std::vector<float>> v = inner_.vector(layer, slot);
    if (v && layer == 2 && slot == TextVector::KNorm && fault_ == Fault::ShortVector) v.value().pop_back();
    return v;
  }
  Result<std::vector<float>> embedding_rows(std::span<const std::int32_t> ids) override { return inner_.embedding_rows(ids); }

 private:
  MemorySource inner_;
  Fault fault_;
  std::vector<float> bias_;
};

}  // namespace

ZT_TEST(h3_text, a_source_that_is_wrong_is_refused_naming_the_layer) {
  const TinyModel m = make_model(7);
  host::Context ctx = mock_context();
  const auto run_with = [&](Wrong::Fault fault) {
    Wrong source(m, fault);
    Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, m.dims, DType::BF16, source, dequant_options());
    ZT_REQUIRE_OK(encoder);
    TextInputs in;
    in.ids = kPrompt;
    return encoder.value().run(in);
  };
  ZT_CHECK_ERR_MSG(run_with(Wrong::Fault::WrongShape), Errc::InvalidArgument, "layer 1 'mlp.gate_proj'");
  ZT_CHECK_ERR_MSG(run_with(Wrong::Fault::ShortFactors), Errc::InvalidArgument, "layer 1 'self_attn.o_proj'");
  ZT_CHECK_ERR_MSG(run_with(Wrong::Fault::Bias), Errc::Unsupported, "layer 1 'mlp.up_proj'");
  ZT_CHECK_ERR_MSG(run_with(Wrong::Fault::ShortVector), Errc::InvalidArgument, "layer 2 vector 'self_attn.k_norm.weight'");
  ZT_CHECK_ERR_MSG(run_with(Wrong::Fault::Missing), Errc::NotFound, "layer 1 'mlp.gate_proj'");
}

// ============================================================================================================================ the configuration

namespace {

// The fields of the Qwen3-VL text configuration, as they sit in the file (the 64 layers the model has; the engine cuts it at 50).
const char* const kConfigFields = R"(
    "attention_bias": false,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "intermediate_size": 25600,
    "num_attention_heads": 64,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},
    "rope_theta": 5000000,
    "vocab_size": 151936
)";

// The configuration file (the fields inside "text_config", as the file has them) or just the object of the fields; with one edit of the text.
std::string config_text(const std::string& edit_from = "", const std::string& edit_to = "", bool wrapped = true) {
  std::string fields = kConfigFields;
  if (!edit_from.empty()) {
    const std::size_t at = fields.find(edit_from);
    if (at == std::string::npos) zt::fatal(__FILE__, __LINE__, "the config text has no '" + edit_from + "'");
    fields.replace(at, edit_from.size(), edit_to);
  }
  if (!wrapped) return "{" + fields + "}";
  return R"({"architectures": ["Qwen3VLForConditionalGeneration"], "text_config": {)" + fields + "}}";
}

}  // namespace

ZT_TEST(h3_text, the_config_is_read_and_what_the_port_does_not_run_is_refused) {
  Result<TextDims> d = parse_text_config(config_text());
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d->vocab, 151936u);
  ZT_CHECK_EQ(d->hidden, 5120u);
  ZT_CHECK_EQ(d->ffn, 25600u);
  ZT_CHECK_EQ(d->layers, 64u);  // the config's count: read_text_dims cuts it to what the file holds
  ZT_CHECK_EQ(d->heads, 64u);
  ZT_CHECK_EQ(d->kv_heads, 8u);
  ZT_CHECK_EQ(d->head_dim, 128u);
  ZT_CHECK_EQ(d->group(), 8u);
  ZT_CHECK_EQ(d->q_width(), 8192u);
  ZT_CHECK_EQ(d->kv_width(), 1024u);
  ZT_CHECK(d->rope_theta == 5.0e6);
  ZT_CHECK(std::fabs(d->norm_eps - 1e-6F) < 1e-12F);
  ZT_CHECK((d->mrope_section == std::array<std::uint32_t, 3>{24, 20, 20}));
  ZT_CHECK_EQ(d->image_token, 151655);

  // the sections and the placeholder's id are the config's when it names them (the id sits at the top of the file, beside text_config)
  {
    Result<TextDims> named = parse_text_config(config_text("\"mrope_section\": [24, 20, 20]", "\"mrope_section\": [30, 17, 17]"));
    ZT_REQUIRE_OK(named);
    ZT_CHECK((named->mrope_section == std::array<std::uint32_t, 3>{30, 17, 17}));
    Result<TextDims> token = parse_text_config(R"({"image_token_id": 4242, "text_config": {)" + std::string(kConfigFields) + "}}");
    ZT_REQUIRE_OK(token);
    ZT_CHECK_EQ(token->image_token, 4242);
    ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"mrope_section\": [24, 20, 20]", "\"mrope_section\": [24, 20]")), Errc::Corrupt, "mrope_section");
    ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"mrope_section\": [24, 20, 20]", "\"mrope_section\": [24, -1, 20]")), Errc::Corrupt, "mrope_section");
    ZT_CHECK_ERR_MSG(parse_text_config(R"({"image_token_id": "x", "text_config": {)" + std::string(kConfigFields) + "}}"), Errc::Corrupt, "image_token_id");
  }

  // without the text_config wrapper the same fields are read from the top
  {
    Result<TextDims> flattened = parse_text_config(config_text("", "", false));
    ZT_REQUIRE_OK(flattened);
    ZT_CHECK_EQ(flattened->hidden, 5120u);
  }

  ZT_CHECK_ERR_MSG(parse_text_config("{"), Errc::Corrupt, "Qwen3-VL config");
  ZT_CHECK_ERR_MSG(parse_text_config("[]"), Errc::Corrupt, "not a JSON object");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"hidden_size\": 5120,", "")), Errc::Corrupt, "hidden_size");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"hidden_size\": 5120", "\"hidden_size\": \"big\"")), Errc::Corrupt, "hidden_size");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"rms_norm_eps\": 1e-06,", "")), Errc::Corrupt, "rms_norm_eps");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"attention_bias\": false", "\"attention_bias\": true")), Errc::Unsupported, "attention_bias");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"")), Errc::Unsupported, "hidden_act");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"")), Errc::Unsupported, "rope_type");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"mrope_interleaved\": true", "\"mrope_interleaved\": false")), Errc::Unsupported, "interleaved");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 7")), Errc::InvalidArgument, "key/value heads");
  ZT_CHECK_ERR_MSG(parse_text_config(config_text("\"head_dim\": 128", "\"head_dim\": 127")), Errc::InvalidArgument, "even");
}

// ============================================================================================================================ the file source

namespace {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> raw_bytes(const void* data, std::size_t n) {
  std::vector<std::uint8_t> out(n);
  std::memcpy(out.data(), data, n);
  return out;
}

std::filesystem::path write_safetensors(const std::string& file_name, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(), shape.c_str(),
                   static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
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

// The tiny model as a checkpoint file: ComfyUI's tensor names, the AWQ vectors as bfloat16, the table as int8 with a float32 scale per row.
std::filesystem::path write_model(const TinyModel& m, const std::string& file_name, std::uint32_t layers_in_file) {
  const std::string record = R"({"format":"nvfp4"})";
  std::vector<TensorSpec> t;
  t.push_back({"model.embed_tokens.weight", "I8", {m.dims.vocab, m.dims.hidden}, raw_bytes(m.table.data(), m.table.size())});
  t.push_back({std::string("model.embed_tokens.weight_scale"), "F32", {m.dims.vocab, 1}, raw_bytes(m.table_scales.data(), m.table_scales.size() * 4)});
  for (std::uint32_t l = 0; l < layers_in_file; ++l) {
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const StoredLinear& s = m.layers[l].linears[i];
      const std::string stem = strf("model.layers.%u.%s", l, text_linear_name(static_cast<TextLinear>(i)));
      t.push_back({stem + ".weight", "U8", {s.out, s.in / 2}, s.packed});
      t.push_back({stem + ".weight_scale", "F8_E4M3", {(s.out + 127) / 128 * 128, (s.in + 63) / 64 * 4}, s.scales});  // the swizzled tiles, padded to whole tiles
      t.push_back({stem + ".weight_scale_2", "F32", {}, raw_bytes(&s.tensor_scale, 4)});
      t.push_back({stem + ".comfy_quant", "U8", {record.size()}, std::vector<std::uint8_t>(record.begin(), record.end())});
      if (!s.pre_scale.empty()) {
        std::vector<std::uint16_t> bits(s.pre_scale.size());
        for (std::size_t c = 0; c < bits.size(); ++c) bits[c] = f32_to_bf16(s.pre_scale[c]);
        t.push_back({stem + ".pre_quant_scale", "BF16", {s.in}, raw_bytes(bits.data(), bits.size() * 2)});
      }
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      const std::vector<float>& v = m.layers[l].vectors[i];
      t.push_back({strf("model.layers.%u.%s", l, text_vector_name(static_cast<TextVector>(i))), "F32", {v.size()}, raw_bytes(v.data(), v.size() * 4)});
    }
  }
  return write_safetensors(file_name, t);
}

}  // namespace

ZT_TEST(h3_text, a_file_source_reads_what_the_memory_source_holds) {
  const TinyModel m = make_model(5);
  const std::filesystem::path path = write_model(m, "h3_text_tiny.safetensors", m.dims.layers);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  // the dimensions: the config's, with the layers cut to what the file holds
  const std::string config = R"({"text_config": {"attention_bias": false, "head_dim": 32, "hidden_act": "silu", "hidden_size": 128, "intermediate_size": 192,
    "num_attention_heads": 4, "num_hidden_layers": 64, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 5000000, "vocab_size": 50,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [8, 4, 4], "rope_type": "default"}}})";
  const std::filesystem::path config_path = zt::scratch_dir() / "h3_text_tiny_config.json";
  zt::write_file(config_path, std::vector<std::uint8_t>(config.begin(), config.end()));
  Result<TextDims> dims = read_text_dims(config_path, file.value());
  ZT_REQUIRE_OK(dims);
  ZT_CHECK_EQ(dims->layers, m.dims.layers);  // 3 of the config's 64
  ZT_CHECK_EQ(dims->hidden, m.dims.hidden);
  ZT_CHECK_EQ(dims->vocab, m.dims.vocab);
  ZT_CHECK_EQ(dims->ffn, m.dims.ffn);
  ZT_CHECK_EQ(dims->heads, m.dims.heads);
  ZT_CHECK_EQ(dims->kv_heads, m.dims.kv_heads);
  ZT_CHECK_EQ(dims->head_dim, m.dims.head_dim);
  ZT_CHECK(dims->rope_theta == m.dims.rope_theta);
  ZT_CHECK_ERR(read_text_dims(zt::scratch_dir() / "h3_text_no_such_config.json", file.value()), Errc::NotFound);

  // the rows of the table
  CheckpointTextSource source(file.value());
  const std::vector<std::int32_t> ids = {0, 49, 17, 17};
  Result<std::vector<float>> rows = source.embedding_rows(ids);
  ZT_REQUIRE_OK(rows);
  std::vector<float> want;
  for (std::int32_t id : ids) {
    const std::vector<float> row = embedding_row(m, id);
    want.insert(want.end(), row.begin(), row.end());
  }
  ZT_CHECK(rows.value() == want);
  const std::vector<std::int32_t> outside = {50};
  ZT_CHECK_ERR_MSG(source.embedding_rows(outside), Errc::InvalidArgument, "vocabulary");

  // a layer: the codes, the block scales, the tensor scale and the AWQ factors
  Result<TextLinearWeights> down = source.linear(1, TextLinear::Down);
  ZT_REQUIRE_OK(down);
  const StoredLinear& stored = m.layers[1].linears[static_cast<std::size_t>(TextLinear::Down)];
  ZT_CHECK(down->kind == TextLinearWeights::Kind::Fp4);
  ZT_CHECK_EQ(down->fp4.out_features, stored.out);
  ZT_CHECK_EQ(down->fp4.in_features, stored.in);
  ZT_CHECK(down->fp4.tensor_scale == stored.tensor_scale);
  ZT_CHECK(down->fp4.pre_scale == stored.pre_scale);
  ZT_CHECK(std::equal(down->fp4.packed.begin(), down->fp4.packed.end(), stored.packed.begin(), stored.packed.end()));
  Result<TextLinearWeights> q = source.linear(0, TextLinear::Q);
  ZT_REQUIRE_OK(q);
  ZT_CHECK(q->fp4.pre_scale.empty());
  ZT_CHECK_ERR(source.linear(3, TextLinear::Q), Errc::NotFound);
  Result<std::vector<float>> norm = source.vector(2, TextVector::QNorm);
  ZT_REQUIRE_OK(norm);
  ZT_CHECK(norm.value() == m.layers[2].vectors[static_cast<std::size_t>(TextVector::QNorm)]);
  source.will_need();  // a hint: nothing to see, nothing to fail

  // the whole run: the same bits from the file as from memory
  const Run from_memory = run_encoder(m, DType::BF16, kPrompt, dequant_options(), false);
  host::Context ctx = mock_context();
  Result<H3TextEncoder> encoder = H3TextEncoder::create(ctx, dims.value(), DType::BF16, source, dequant_options());
  ZT_REQUIRE_OK(encoder);
  TextInputs in;
  in.ids = kPrompt;
  Result<TextResult> from_file = encoder.value().run(in);
  ZT_REQUIRE_OK(from_file);
  ZT_CHECK(from_file->states == from_memory.result.states);
  ZT_CHECK(rel_l2_floats(from_file->states, from_memory.result.states) == 0.0);

  // a file that holds fewer layers than the config says is cut there; one that holds none is refused
  const std::filesystem::path short_path = write_model(m, "h3_text_tiny_short.safetensors", 2);
  Result<SafetensorsFile> short_file = SafetensorsFile::open(short_path);
  ZT_REQUIRE_OK(short_file);
  Result<TextDims> short_dims = read_text_dims(config_path, short_file.value());
  ZT_REQUIRE_OK(short_dims);
  ZT_CHECK_EQ(short_dims->layers, 2u);
  const std::filesystem::path empty_path = write_model(m, "h3_text_tiny_empty.safetensors", 0);
  Result<SafetensorsFile> empty_file = SafetensorsFile::open(empty_path);
  ZT_REQUIRE_OK(empty_file);
  ZT_CHECK_ERR_MSG(read_text_dims(config_path, empty_file.value()), Errc::NotFound, "input_layernorm");
}

// The whole stage the IPC route runs (encode_text_from_ids): the checkpoint file, the config.json beside it, the run in bfloat16, the card given back. It is the
// run of the memory source bit for bit, and each way it can go wrong is named.
ZT_TEST(h3_text, the_whole_stage_from_a_checkpoint_file_is_the_run_of_the_memory_source_and_names_what_is_missing) {
  const TinyModel m = make_model(7);
  const std::filesystem::path folder = zt::scratch_dir() / "h3_text_stage";
  std::error_code ignored;
  std::filesystem::remove_all(folder, ignored);
  std::filesystem::create_directories(folder);
  const std::filesystem::path path = write_model(m, "h3_text_stage/model.safetensors", m.dims.layers);
  const std::string config = R"({"text_config": {"attention_bias": false, "head_dim": 32, "hidden_act": "silu", "hidden_size": 128, "intermediate_size": 192,
    "num_attention_heads": 4, "num_hidden_layers": 64, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 5000000, "vocab_size": 50,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [8, 4, 4], "rope_type": "default"}}})";

  // no config.json beside the file: named
  host::Context ctx = mock_context();
  ZT_CHECK_ERR_MSG(encode_text_from_ids(ctx, path, kPrompt, {}, dequant_options()), Errc::NotFound, "configuration");
  zt::write_file(folder / "config.json", std::vector<std::uint8_t>(config.begin(), config.end()));

  const Run from_memory = run_encoder(m, DType::BF16, kPrompt, dequant_options(), false);
  Result<EncodedPrompt> staged = encode_text_from_ids(ctx, path, kPrompt, {}, dequant_options());
  ZT_REQUIRE_OK(staged);
  ZT_CHECK_EQ(staged->run.tokens, kPrompt.size());
  ZT_CHECK(staged->run.states == from_memory.result.states);  // the same bits as the memory source in bfloat16
  ZT_CHECK(staged->seconds >= staged->run.seconds);
  ZT_CHECK(staged->seconds > 0.0);
  ZT_CHECK_EQ(staged->decoded.device_layers + staged->decoded.host_layers, m.dims.layers * static_cast<std::uint32_t>(kTextLinearCount));
  ZT_CHECK_EQ(staged->decoded.fp4_layers, 0u);  // the decoded weight is the default

  // a second stage on the same context is the same (the first gave the card back), a cancel is asked and answered, and the stage after a cancel is whole
  Result<EncodedPrompt> again = encode_text_from_ids(ctx, path, kPrompt, {}, dequant_options());
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again->run.states == staged->run.states);
  int asked = 0;
  const auto stop_at_the_second = [&asked] { return ++asked >= 2; };
  ZT_CHECK_ERR_MSG(encode_text_from_ids(ctx, path, kPrompt, stop_at_the_second, dequant_options()), Errc::Cancelled, "cancelled before layer");
  ZT_CHECK(asked >= 2);
  Result<EncodedPrompt> after = encode_text_from_ids(ctx, path, kPrompt, {}, dequant_options());
  ZT_REQUIRE_OK(after);
  ZT_CHECK(after->run.states == staged->run.states);

  // a token outside the vocabulary, a prompt of nothing, and a checkpoint that is not there
  const std::vector<std::int32_t> outside = {1, 50};
  ZT_CHECK_ERR_MSG(encode_text_from_ids(ctx, path, outside, {}, dequant_options()), Errc::InvalidArgument, "vocabulary");
  ZT_CHECK_ERR(encode_text_from_ids(ctx, path, std::span<const std::int32_t>{}, {}, dequant_options()), Errc::InvalidArgument);
  ZT_CHECK_ERR_MSG(encode_text_from_ids(ctx, folder / "gone.safetensors", kPrompt, {}, dequant_options()), Errc::NotFound, "checkpoint");
}

// ==================================================================================================== the plain HF-style exports (Z-843)
// The 4B/8B encoders of the DiT families ship as raw HF exports: "language_model.*" tensor names,
// plain bf16 weights (the 8B) or quanto int8 ("weight._data" + "weight._scale", the 4B), the config
// as config_legacy.json with rope_theta left to its default. These tests hold the reader and the
// seam against the same float64 definition the NVFP4 path is held to, and the captured layers
// against the definition's post-block states - the exact stack the Krea 2 pipeline consumes.

namespace {

std::vector<std::uint8_t> bf16_bytes(std::span<const float> values) {
  std::vector<std::uint8_t> bytes(values.size() * 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t h = f32_to_bf16(values[i]);
    std::memcpy(bytes.data() + 2 * i, &h, 2);
  }
  return bytes;
}

std::filesystem::path write_safetensors_at(const std::filesystem::path& path, const std::vector<TensorSpec>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorSpec& t = tensors[i];
    std::string shape;
    for (std::size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    header += strf("%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}", i ? "," : "", t.name.c_str(), t.dtype.c_str(), shape.c_str(),
                   static_cast<unsigned long long>(offset), static_cast<unsigned long long>(offset + t.bytes.size()));
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file(8);
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF);
  file.insert(file.end(), header.begin(), header.end());
  for (const TensorSpec& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  zt::write_file(path, file);
  return path;
}

// The model with every weight the plain writers store, rounded once to bfloat16: what the device
// multiplies is exactly these values, so the definition of the plain runs is the reference of this.
TinyModel bf16_rounded(const TinyModel& m) {
  TinyModel r = m;
  for (StoredLayer& layer : r.layers) {
    for (StoredLinear& s : layer.linears) {
      for (float& v : s.decoded) v = bf16_to_f32(f32_to_bf16(v));
      s.packed.clear();
      s.scales.clear();
      s.tensor_scale = 1.0F;
      s.pre_scale.clear();  // a plain export carries no AWQ factors
    }
    for (std::vector<float>& v : layer.vectors) {
      for (float& value : v) value = bf16_to_f32(f32_to_bf16(value));
    }
  }
  return r;
}

// The bf16 table of the plain export: the values the engine's int8 embedding forms, as bfloat16's.
std::vector<std::uint8_t> plain_table_bytes(const TinyModel& m) {
  std::vector<float> rows(static_cast<std::size_t>(m.dims.vocab) * m.dims.hidden);
  for (std::uint32_t id = 0; id < m.dims.vocab; ++id) {
    const std::vector<float> row = embedding_row(m, static_cast<std::int32_t>(id));
    std::copy(row.begin(), row.end(), rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(id) * m.dims.hidden));
  }
  return bf16_bytes(rows);
}

std::filesystem::path write_plain_model(const TinyModel& m, const std::filesystem::path& path, std::string_view prefix) {
  std::vector<TensorSpec> t;
  t.push_back({std::string(prefix) + ".embed_tokens.weight", "BF16", {m.dims.vocab, m.dims.hidden}, plain_table_bytes(m)});
  for (std::uint32_t l = 0; l < static_cast<std::uint32_t>(m.layers.size()); ++l) {
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const StoredLinear& s = m.layers[l].linears[i];
      t.push_back({strf("%s.layers.%u.%s.weight", std::string(prefix).c_str(), l, text_linear_name(static_cast<TextLinear>(i))), "BF16", {s.out, s.in},
                   bf16_bytes(s.decoded)});
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      t.push_back({strf("%s.layers.%u.%s", std::string(prefix).c_str(), l, text_vector_name(static_cast<TextVector>(i))), "BF16",
                   {static_cast<std::uint64_t>(m.layers[l].vectors[i].size())}, bf16_bytes(m.layers[l].vectors[i])});
    }
  }
  return write_safetensors_at(path, t);
}

struct QuantoModel {
  TinyModel model;  // decoded holds exactly what the reader returns; the table holds the int8 codes
};

float quanto_row_scale(std::uint32_t r) { return bf16_to_f32(f32_to_bf16(0.015F + 0.004F * (r % 5))); }

QuantoModel make_quanto(const TinyModel& m) {
  QuantoModel q;
  q.model = m;
  for (std::uint32_t l = 0; l < static_cast<std::uint32_t>(m.layers.size()); ++l) {
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      StoredLinear& s = q.model.layers[l].linears[i];
      s.packed.assign(static_cast<std::size_t>(s.out) * s.in, 0);
      s.pre_scale.clear();  // a quanto export carries no AWQ factors
      for (std::uint32_t r = 0; r < s.out; ++r) {
        const float scale = quanto_row_scale(r);
        for (std::uint32_t c = 0; c < s.in; ++c) {
          const float want = m.layers[l].linears[i].decoded[static_cast<std::size_t>(r) * s.in + c];
          const std::int8_t code = static_cast<std::int8_t>(std::clamp(std::lround(want / scale), -127L, 127L));
          s.packed[static_cast<std::size_t>(r) * s.in + c] = static_cast<std::uint8_t>(code);
          s.decoded[static_cast<std::size_t>(r) * s.in + c] = static_cast<float>(code) * scale;
        }
      }
      s.scales.clear();
      s.tensor_scale = 1.0F;
    }
  }
  // the table: int8 rows whose bfloat16-rounded products are what the reader returns
  for (std::uint32_t id = 0; id < m.dims.vocab; ++id) {
    q.model.table_scales[static_cast<std::size_t>(id)] = quanto_row_scale(id);
    const std::vector<float> row = embedding_row(m, static_cast<std::int32_t>(id));
    for (std::uint32_t c = 0; c < m.dims.hidden; ++c) {
      const std::int8_t code = static_cast<std::int8_t>(std::clamp(std::lround(row[c] / q.model.table_scales[static_cast<std::size_t>(id)]), -127L, 127L));
      q.model.table[static_cast<std::size_t>(id) * m.dims.hidden + c] = code;
    }
  }
  return q;
}

std::vector<float> quanto_embedding_row(const QuantoModel& q, std::int32_t id) {
  std::vector<float> row(q.model.dims.hidden);
  const float scale = q.model.table_scales[static_cast<std::size_t>(id)];
  for (std::uint32_t c = 0; c < q.model.dims.hidden; ++c) {
    const float v = static_cast<float>(q.model.table[static_cast<std::size_t>(id) * q.model.dims.hidden + c]) * scale;
    row[c] = bf16_to_f32(f32_to_bf16(v));
  }
  return row;
}

std::filesystem::path write_quanto_model(const QuantoModel& q, const std::filesystem::path& path) {
  const TinyModel& m = q.model;
  std::vector<TensorSpec> t;
  t.push_back({"language_model.embed_tokens.weight._data", "I8", {m.dims.vocab, m.dims.hidden}, raw_bytes(m.table.data(), m.table.size())});
  {
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(m.dims.vocab) * 2);
    for (std::uint32_t id = 0; id < m.dims.vocab; ++id) {
      const std::uint16_t h = f32_to_bf16(m.table_scales[static_cast<std::size_t>(id)]);
      std::memcpy(scales.data() + 2 * id, &h, 2);
    }
    t.push_back({"language_model.embed_tokens.weight._scale", "BF16", {m.dims.vocab, 1}, std::move(scales)});
  }
  for (std::uint32_t l = 0; l < static_cast<std::uint32_t>(m.layers.size()); ++l) {
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const StoredLinear& s = m.layers[l].linears[i];
      const std::string stem = strf("language_model.layers.%u.%s", l, text_linear_name(static_cast<TextLinear>(i)));
      t.push_back({stem + ".weight._data", "I8", {s.out, s.in}, s.packed});
      std::vector<std::uint8_t> scales(static_cast<std::size_t>(s.out) * 2);
      for (std::uint32_t r = 0; r < s.out; ++r) {
        const std::uint16_t h = f32_to_bf16(quanto_row_scale(r));
        std::memcpy(scales.data() + 2 * r, &h, 2);
      }
      t.push_back({stem + ".weight._scale", "BF16", {s.out, 1}, std::move(scales)});
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      t.push_back({strf("language_model.layers.%u.%s", l, text_vector_name(static_cast<TextVector>(i))), "BF16",
                   {static_cast<std::uint64_t>(m.layers[l].vectors[i].size())}, bf16_bytes(m.layers[l].vectors[i])});
    }
  }
  return write_safetensors_at(path, t);
}

}  // namespace

ZT_TEST(h3_text, a_plain_bf16_export_with_the_language_model_prefix_runs_and_the_config_legacy_fallback_is_read) {
  const TinyModel m = make_model(11);
  const TinyModel rounded = bf16_rounded(m);
  const std::filesystem::path folder = zt::scratch_dir() / "h3_text_plain";
  std::error_code ignored;
  std::filesystem::remove_all(folder, ignored);
  std::filesystem::create_directories(folder);
  const std::filesystem::path path = write_plain_model(rounded, folder / "plain.safetensors", "language_model");
  // the 8B layout: no config.json, the config as config_legacy.json, rope_theta left to its default (5e6)
  const std::string config = R"({"text_config": {"attention_bias": false, "head_dim": 32, "hidden_act": "silu", "hidden_size": 128, "intermediate_size": 192,
    "num_attention_heads": 4, "num_hidden_layers": 64, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "vocab_size": 50,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [8, 4, 4], "rope_type": "default"}}})";
  zt::write_file(folder / "config_legacy.json", std::vector<std::uint8_t>(config.begin(), config.end()));

  host::Context ctx = mock_context();
  const Reference ref = reference(rounded, kPrompt);
  Result<EncodedPrompt> staged = encode_text_from_ids(ctx, path, kPrompt, {});
  ZT_REQUIRE_OK(staged);
  ZT_CHECK_EQ(staged->run.tokens, kPrompt.size());
  ZT_CHECK_EQ(staged->decoded.fp4_layers, 0u);
  ZT_CHECK(std::fabs(staged->run.seconds) >= 0.0);
  const double err = rel_l2(staged->run.states, ref.out.back());
  std::printf("[h3_text] plain bf16 export vs the definition: relative L2 %.3g\n", err);
  ZT_CHECK(err <= kBf16RelL2);

  // the captured layers are the definition's post-block states, and only those asked for come back
  // (the tiny model has three layers; capture the first and the last of them)
  const std::vector<std::uint32_t> capture{0, 2};
  Result<EncodedPrompt> with_capture = encode_text_from_ids(ctx, path, kPrompt, {}, {}, capture);
  ZT_REQUIRE_OK(with_capture);
  std::size_t outs = 0;
  for (const ltx25::BlockStage& s : with_capture->run.stages) {
    if (s.name.size() > 4 && s.name[0] == 'L' && s.name.rfind(".out") == s.name.size() - 4) ++outs;
  }
  ZT_CHECK_EQ(outs, static_cast<std::size_t>(capture.size()));
  for (std::uint32_t layer : capture) {
    const std::string want = "L" + std::to_string(layer) + ".out";
    const auto found = std::find_if(with_capture->run.stages.begin(), with_capture->run.stages.end(),
                                    [&](const ltx25::BlockStage& s) { return s.name == want; });
    if (found == with_capture->run.stages.end()) {
      ZT_CHECK(false);
      continue;
    }
    const double cerr = rel_l2(found->values, ref.out[layer]);
    std::printf("[h3_text] captured %s vs the definition: relative L2 %.3g\n", want.c_str(), cerr);
    ZT_CHECK(cerr <= kBf16RelL2);
  }
}

ZT_TEST(h3_text, a_quanto_int8_export_is_decoded_and_runs) {
  const TinyModel m = make_model(13);
  const QuantoModel q = make_quanto(m);
  const std::filesystem::path folder = zt::scratch_dir() / "h3_text_quanto";
  std::error_code ignored;
  std::filesystem::remove_all(folder, ignored);
  std::filesystem::create_directories(folder);
  const std::filesystem::path path = write_quanto_model(q, folder / "quanto.safetensors");
  const std::string config = R"({"text_config": {"attention_bias": false, "head_dim": 32, "hidden_act": "silu", "hidden_size": 128, "intermediate_size": 192,
    "num_attention_heads": 4, "num_hidden_layers": 64, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "vocab_size": 50,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [8, 4, 4], "rope_type": "default"}, "rope_theta": 5000000}})";
  zt::write_file(folder / "config.json", std::vector<std::uint8_t>(config.begin(), config.end()));

  // the source reads the split tensors: the dense rows are int8 * scale, the table's rows the bfloat16-rounded products
  {
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    CheckpointTextSource source(file.value());
    Result<std::vector<float>> rows = source.embedding_rows(kPrompt);
    ZT_REQUIRE_OK(rows);
    for (std::size_t i = 0; i < kPrompt.size(); ++i) {
      const std::vector<float> want = quanto_embedding_row(q, kPrompt[i]);
      const float* got = rows.value().data() + i * q.model.dims.hidden;
      ZT_CHECK(std::equal(got, got + q.model.dims.hidden, want.begin(), want.end()));
    }
    Result<TextLinearWeights> gate = source.linear(2, TextLinear::Gate);
    ZT_REQUIRE_OK(gate);
    ZT_CHECK(gate->kind == TextLinearWeights::Kind::DenseInt8);
    const StoredLinear& want = q.model.layers[2].linears[static_cast<std::size_t>(TextLinear::Gate)];
    ZT_CHECK_EQ(gate->quanto.out_features, want.out);
    ZT_CHECK_EQ(gate->quanto.in_features, want.in);
    ZT_CHECK(gate->quanto.q.size() == static_cast<std::size_t>(want.out) * want.in);
    ZT_CHECK(std::equal(gate->quanto.q.begin(), gate->quanto.q.end(),
                        reinterpret_cast<const std::int8_t*>(want.packed.data())));
    for (std::size_t r = 0; r < want.out; ++r) {
      ZT_CHECK(gate->quanto.scale[r] == quanto_row_scale(static_cast<std::uint32_t>(r)));
    }
  }

  // the run against the reference of the decoded model, its table's rows as they are read
  const Reference ref = reference(q.model, kPrompt);
  host::Context ctx = mock_context();
  Result<EncodedPrompt> staged = encode_text_from_ids(ctx, path, kPrompt, {});
  ZT_REQUIRE_OK(staged);
  const double err = rel_l2(staged->run.states, ref.out.back());
  std::printf("[h3_text] quanto int8 export vs the definition: relative L2 %.3g\n", err);
  ZT_CHECK(err <= kBf16RelL2);
}
