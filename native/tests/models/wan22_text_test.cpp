// Host-mock numerical/ownership evidence for the pretokenized component, not tokenizer or GPU qualification.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/core/wan22_text.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace text = zethus::wan22;
namespace {
using fixtures::Tensor;
constexpr std::array<const char*, 8> stems{
    "attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate.0", "ffn.fc1", "ffn.fc2", "pos_embedding.embedding"};
text::Umt5Config config(std::uint32_t dim = 8, std::uint32_t blocks = 2) {
  text::Umt5Config c;
  c.vocab = 19; c.dim = c.dim_attn = dim; c.ffn_dim = dim == 8 ? 11 : 17;
  c.num_heads = dim == 8 ? 2 : 4; c.num_blocks = blocks;
  return c;
}
text::TextOptions options(DType dtype, std::uint32_t tokens, std::uint32_t chunk = 3) {
  text::TextOptions o;
  o.activation = dtype; o.tokens = tokens; o.query_chunk = chunk;
  return o;
}
float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }
void store(Tensor& t, std::size_t i, float x) {
  if (t.dtype == DType::F32) std::memcpy(t.data.data() + i * 4, &x, 4);
  else { const auto b = f32_to_bf16(x); std::memcpy(t.data.data() + i * 2, &b, 2); }
}
float load(const Tensor& t, std::size_t i) {
  if (t.dtype == DType::F32) { float x; std::memcpy(&x, t.data.data() + i * 4, 4); return x; }
  std::uint16_t x; std::memcpy(&x, t.data.data() + i * 2, 2); return bf16_to_f32(x);
}
Tensor& named(std::vector<Tensor>& set, const std::string& name) {
  const auto it = std::find_if(set.begin(), set.end(), [&](const auto& t) { return t.name == name; });
  ZT_REQUIRE(it != set.end()); return *it;
}
const Tensor& named(const std::vector<Tensor>& set, const std::string& name) {
  const auto it = std::find_if(set.begin(), set.end(), [&](const auto& t) { return t.name == name; });
  ZT_REQUIRE(it != set.end()); return *it;
}
std::string prefix(std::uint32_t i) { return "blocks." + std::to_string(i) + "."; }
Tensor values(std::string name, std::vector<std::uint64_t> shape, int seed, float base, float amplitude) {
  auto t = fixtures::make_tensor(std::move(name), DType::BF16, std::move(shape));
  for (std::size_t i = 0; i < t.data.size() / 2; ++i)
    store(t, i, base + static_cast<float>(static_cast<int>((i * 13 + seed * 11) % 29) - 14) * amplitude);
  return t;
}
std::vector<Tensor> fixture(text::Umt5Config c = config()) {
  std::vector<Tensor> ts;
  ts.push_back(values("token_embedding.weight", {c.vocab, c.dim}, 3, 0, 0.063f));
  ts.push_back(values("norm.weight", {c.dim}, 5, 1.05f, 0.028f));
  for (std::uint32_t b = 0; b < c.num_blocks; ++b) {
    const auto p = prefix(b);
    ts.push_back(values(p + "norm1.weight", {c.dim}, static_cast<int>(b) + 6, 1.0f, 0.033f));
    ts.push_back(values(p + "norm2.weight", {c.dim}, static_cast<int>(b) + 8, 0.95f, 0.025f));
    for (std::size_t j = 0; j < stems.size(); ++j) {
      const auto out = j == 7 ? c.num_buckets : j == 4 || j == 5 ? c.ffn_dim : c.dim;
      const auto in = j == 7 ? c.num_heads : j == 6 ? c.ffn_dim : c.dim;
      const auto stem = p + stems[j];
      auto t = fixtures::make_tensor(stem + ".weight._data", DType::I8, {out, in});
      for (std::size_t i = 0; i < t.data.size(); ++i) {
        const int raw = static_cast<int>((i * 17 + b * 7 + j * 13) % 23) - 11;
        t.data[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(raw));
      }
      // Include signed extrema without destabilizing activations.
      if (j == 7) { t.data[0] = 128; t.data[1] = 127; }
      ts.push_back(std::move(t));
      auto scale = values(stem + ".weight._scale", {out, 1}, 0, 0, 0);
      for (std::uint32_t r = 0; r < out; ++r)
        store(scale, r, (r % 3 == 0 ? -1.0f : 1.0f) * (j == 7 ? 0.0137f : 0.0073f) * static_cast<float>(r % 5 + 1));
      ts.push_back(std::move(scale));
      // Intentionally not unity: treating metadata as activation scaling must fail numerical tests.
      ts.push_back(values(stem + ".input_scale", {}, 0, 11.5f + static_cast<float>(b), 0));
      ts.push_back(values(stem + ".output_scale", {}, 0, 0.0234375f, 0));
    }
  }
  // Valid unrelated scope with nonfinite payload: ignored even with a production-looking block prefix.
  ts.push_back(values("blocks.23.foreign.weight", {3}, 0, std::numeric_limits<float>::quiet_NaN(), 0));
  return ts;
}
std::shared_ptr<SafetensorsFile> open_file(const std::vector<Tensor>& set) {
  static unsigned serial = 0;
  const auto path = zt::scratch_dir() / ("umt5_" + std::to_string(++serial) + ".safetensors");
  zt::write_file(path, fixtures::build_file(set));
  auto f = SafetensorsFile::open(path); ZT_REQUIRE_OK(f);
  return std::make_shared<SafetensorsFile>(std::move(f).value());
}
host::Context context() {
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock")); ZT_REQUIRE_OK(p);
  auto c = p->create_context(); ZT_REQUIRE_OK(c); return std::move(c).value();
}
std::vector<float> fetch(host::Context& ctx, text::TextDeviceView v) {
  ZT_REQUIRE(v.values.buffer != nullptr);
  std::vector<std::byte> bytes(std::size_t{v.rows} * v.dim * dtype_size(v.dtype));
  ZT_REQUIRE_OK(ctx.download(*v.values.buffer, v.values.offset_bytes, bytes));
  std::vector<float> out(std::size_t{v.rows} * v.dim);
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (v.dtype == DType::F32) std::memcpy(&out[i], bytes.data() + i * 4, 4);
    else { std::uint16_t x; std::memcpy(&x, bytes.data() + i * 2, 2); out[i] = bf16_to_f32(x); }
  }
  return out;
}
double relative(std::span<const float> a, std::span<const float> b) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  double e = 0, n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { const double d = double(a[i]) - b[i]; e += d*d; n += double(b[i])*b[i]; }
  return std::sqrt(e / std::max(n, 1e-30));
}
void compare(std::span<const float> a, std::span<const float> b, DType type) {
  ZT_CHECK_NEAR(relative(a, b), 0, type == DType::BF16 ? 0.002 : 2e-6);
}
// Independent bucket oracle: integer transition thresholds for the actual float32 default expression.
// Does not call the implementation or share its logarithmic calculation.
unsigned bucket(int rel) {
  const unsigned d = static_cast<unsigned>(std::abs(rel));
  constexpr std::array<unsigned, 8> transitions{8, 12, 16, 23, 32, 46, 64, 91};
  unsigned local = d;
  if (d >= 8) { local = 8; for (unsigned i = 1; i < transitions.size(); ++i) if (d >= transitions[i]) local = 8 + i; }
  return local + (rel > 0 ? 16 : 0);
}
struct Oracle {
  const std::vector<Tensor>& ts;
  text::Umt5Config c;
  DType type;
  bool wrong_scaled{false}, shared_relative{false}, all_keys{false}, fused_norm{false}, wrong_quanto{false}, ungated{false};
  float round(float x) const { return type == DType::BF16 ? bf(x) : x; }
  std::vector<float> dense(const std::string& stem) const {
    const auto& data = named(ts, stem + ".weight._data"); const auto& scales = named(ts, stem + ".weight._scale");
    std::vector<float> w(data.data.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
      std::int8_t raw; std::memcpy(&raw, data.data.data() + i, 1);
      const float x = static_cast<float>(raw) * load(scales, i / data.shape[1]);
      w[i] = wrong_quanto ? x : bf(x);  // Quanto materializes BF16 BEFORE F32 widening
    }
    return w;
  }
  std::vector<float> matmul(std::span<const float> x, std::span<const float> w, unsigned rows, unsigned in, unsigned out) const {
    std::vector<float> y(std::size_t{rows} * out);
    for (unsigned r = 0; r < rows; ++r) for (unsigned o = 0; o < out; ++o) {
      double sum = 0; for (unsigned k = 0; k < in; ++k) sum += double(x[r*in+k]) * w[o*in+k];
      y[r*out+o] = round(static_cast<float>(sum));
    }
    return y;
  }
  std::vector<float> norm(std::span<const float> x, const std::string& name, unsigned tokens) const {
    const auto& gamma = named(ts, name); std::vector<float> y(x.size());
    for (unsigned t = 0; t < tokens; ++t) {
      double sum = 0; for (unsigned d = 0; d < c.dim; ++d) sum += double(x[t*c.dim+d]) * x[t*c.dim+d];
      const float inv = 1.0f / std::sqrt(static_cast<float>(sum / c.dim) + c.eps);
      for (unsigned d = 0; d < c.dim; ++d) {
        const float normalized = x[t*c.dim+d] * inv;
        y[t*c.dim+d] = round((fused_norm ? normalized : round(normalized)) * load(gamma, d));
      }
    }
    return y;
  }
  std::vector<float> run(std::span<const std::int64_t> ids, unsigned valid, unsigned tokens) const {
    const auto& embedding = named(ts, "token_embedding.weight");
    std::vector<float> x(std::size_t{tokens} * c.dim);
    for (unsigned t = 0; t < tokens; ++t) for (unsigned d = 0; d < c.dim; ++d)
      x[t*c.dim+d] = load(embedding, static_cast<std::size_t>(t < ids.size() ? ids[t] : 0) * c.dim + d);
    const auto hd = c.dim / c.num_heads;
    for (unsigned b = 0; b < c.num_blocks; ++b) {
      const auto p = prefix(b);
      const auto n = norm(x, p + "norm1.weight", tokens);
      const auto q = matmul(n, dense(p + "attn.q"), tokens, c.dim, c.dim);
      const auto k = matmul(n, dense(p + "attn.k"), tokens, c.dim, c.dim);
      const auto v = matmul(n, dense(p + "attn.v"), tokens, c.dim, c.dim);
      const auto pos = dense(prefix(shared_relative ? 0 : b) + "pos_embedding.embedding");
      std::vector<float> core(x.size());
      for (unsigned h = 0; h < c.num_heads; ++h) for (unsigned qt = 0; qt < tokens; ++qt) {
        std::vector<float> scores(tokens);
        float peak = -std::numeric_limits<float>::max();
        for (unsigned kt = 0; kt < tokens; ++kt) {
          double sum = 0; for (unsigned d = 0; d < hd; ++d) sum += double(q[qt*c.dim+h*hd+d]) * k[kt*c.dim+h*hd+d];
          if (wrong_scaled) sum /= std::sqrt(double(hd));
          const float mask_min = type == DType::BF16 ? -0x1.fep127f : -std::numeric_limits<float>::max();
          const float bias = kt < valid || all_keys ? pos[bucket(int(kt)-int(qt))*c.num_heads+h] : mask_min;
          scores[kt] = round(round(static_cast<float>(sum)) + bias);
          peak = std::max(peak, scores[kt]);
        }
        double total = 0; for (auto& s : scores) { s = std::exp(s - peak); total += s; }
        for (auto& s : scores) s = round(s / static_cast<float>(total));
        for (unsigned d = 0; d < hd; ++d) {
          double sum = 0; for (unsigned kt = 0; kt < tokens; ++kt) sum += double(scores[kt]) * v[kt*c.dim+h*hd+d];
          core[qt*c.dim+h*hd+d] = round(static_cast<float>(sum));
        }
      }
      const auto attn = matmul(core, dense(p + "attn.o"), tokens, c.dim, c.dim);
      for (std::size_t i = 0; i < x.size(); ++i) x[i] = round(x[i] + attn[i]);
      const auto n2 = norm(x, p + "norm2.weight", tokens);
      auto gate = matmul(n2, dense(p + "ffn.gate.0"), tokens, c.dim, c.ffn_dim);
      auto value = matmul(n2, dense(p + "ffn.fc1"), tokens, c.dim, c.ffn_dim);
      for (std::size_t i = 0; i < gate.size(); ++i) {
        const float g = gate[i];
        const float gelu = round(0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f*g*g*g))));
        value[i] = ungated ? value[i] : round(value[i] * gelu);
      }
      const auto ffn = matmul(value, dense(p + "ffn.fc2"), tokens, c.ffn_dim, c.dim);
      for (std::size_t i = 0; i < x.size(); ++i) x[i] = round(x[i] + ffn[i]);
    }
    auto y = norm(x, "norm.weight", tokens); y.resize(std::size_t{valid} * c.dim); return y;
  }
};
struct Refuse : host::OpGate {
  zethus_op_kind kind;
  explicit Refuse(zethus_op_kind k) : kind(k) {}
  Status before_op(const zethus_op_desc& d) override {
    if (d.kind == kind) return make_error(Errc::Unsupported, "mock deliberately unsupported UMT5 operation");
    return {};
  }
  Status after_op(const zethus_op_desc&) override { return {}; }
};
struct Audit : host::OpGate {
  DType act;
  unsigned tokens;
  unsigned norms{0}, gammas{0}, decodes{0}, widens{0}, splits{0}, gelus{0};
  Audit(DType a, unsigned t) : act(a), tokens(t) {}
  Status before_op(const zethus_op_desc& d) override {
    if (d.kind == ZETHUS_OP_ROW_NORM) {
      ZT_CHECK_EQ(d.rows, tokens);
      ZT_CHECK_EQ(d.dtype, static_cast<zethus_dtype>(act));
      if (d.flags == ZETHUS_ROWNORM_RMS) { ++norms; ZT_CHECK_NEAR(d.eps, 1e-6, 1e-12); }
      else { ++gammas; ZT_CHECK_EQ(d.flags, static_cast<std::uint32_t>(ZETHUS_ROWNORM_WEIGHT)); ZT_CHECK_EQ(d.eps, 0); ZT_CHECK_EQ(d.aux_dtype, d.dtype); }
    }
    if (d.kind == ZETHUS_OP_DEQUANT_INT8) { ++decodes; ZT_CHECK_EQ(d.dtype, ZETHUS_DTYPE_BF16); ZT_CHECK_EQ(d.aux_dtype, ZETHUS_DTYPE_F32); }
    if (d.kind == ZETHUS_OP_CONVERT_ROWS && d.dtype == ZETHUS_DTYPE_F32 && d.aux_dtype == ZETHUS_DTYPE_BF16) ++widens;
    if (d.kind == ZETHUS_OP_HEADS_SPLIT) { ++splits; ZT_CHECK_EQ(d.flags, 0u); ZT_CHECK_EQ(d.rows, tokens); }
    if (d.kind == ZETHUS_OP_GELU_TANH) ++gelus;
    return {};
  }
  Status after_op(const zethus_op_desc&) override { return {}; }
};
}  // namespace

static_assert(!std::is_copy_constructible_v<text::Wan22TextEncoder>);
static_assert(std::is_nothrow_move_constructible_v<text::Wan22TextEncoder>);
static_assert(std::is_nothrow_move_assignable_v<text::Wan22TextEncoder>);

ZT_TEST(wan22_text, independent_reduced_oracle_bf16_layer_boundaries_and_f32_widening) {
  auto ctx = context();
  for (const auto dim : {8u, 16u}) for (const auto blocks : {2u, 3u}) {
    const auto c = config(dim, blocks); const auto ts = fixture(c); auto f = open_file(ts);
    for (const auto t : {1u, 7u, 17u}) for (const auto type : {DType::BF16, DType::F32}) {
      std::vector<std::int64_t> ids(t); for (unsigned i = 0; i < t; ++i) ids[i] = (i * 3 + 2) % c.vocab;
      const unsigned valid = t == 1 ? 1 : t - 3;
      const Oracle oracle{ts, c, type}; const auto expected = oracle.run(ids, valid, t);
      for (const auto chunk : {1u, 3u, 32u}) {
        auto o = options(type, t, chunk); o.score_budget_elements = std::uint64_t{c.num_heads} * t * std::min(t, chunk);
        auto encoder = text::Wan22TextEncoder::create(ctx, f, c, o); ZT_REQUIRE_OK(encoder);
        Audit audit(type, t); auto* prior = ctx.set_op_gate(&audit);
        auto out = encoder->encode(ids, valid); ctx.set_op_gate(prior); ZT_REQUIRE_OK(out);
        compare(*out, expected, type); compare(fetch(ctx, encoder->output()), expected, type);
        ZT_CHECK_EQ(out->size(), std::size_t{valid} * c.dim);
        ZT_CHECK_EQ(audit.norms, 2 * blocks + 1); ZT_CHECK_EQ(audit.gammas, audit.norms);
        ZT_CHECK_EQ(audit.decodes, 7 * blocks); ZT_CHECK_EQ(audit.gelus, blocks); ZT_CHECK_EQ(audit.splits, 3 * blocks);
        ZT_CHECK_EQ(audit.widens, type == DType::F32 ? 7 * blocks + 1 : 0u);
      }
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_text, oracle_distinguishes_unscaled_perblock_masked_gamma_gated_and_quanto_math) {
  const auto c = config(16, 3); const auto ts = fixture(c);
  const std::vector<std::int64_t> ids{2,5,8,11,14,17,1};
  auto ctx = context(); auto f = open_file(ts);
  for (const auto type : {DType::BF16, DType::F32}) {
    const Oracle correct{ts, c, type}; const auto good = correct.run(ids, 4, 7);
    auto e = text::Wan22TextEncoder::create(ctx, f, c, options(type, 7)); ZT_REQUIRE_OK(e);
    auto actual = e->encode(ids, 4); ZT_REQUIRE_OK(actual); compare(*actual, good, type);
    for (unsigned mutant = 0; mutant < 6; ++mutant) {
      auto wrong = correct;
      switch (mutant) {
        case 0: wrong.wrong_scaled = true; break;
        case 1: wrong.shared_relative = true; break;
        case 2: wrong.all_keys = true; break;
        case 3: wrong.fused_norm = true; break;
        case 4: wrong.wrong_quanto = true; break;
        case 5: wrong.ungated = true; break;
      }
      if (mutant == 3 && type == DType::F32) continue; // this particular precision boundary differs only in BF16
      ZT_CHECK(relative(good, wrong.run(ids, 4, 7)) > 1e-5);
    }
  }
}

ZT_TEST(wan22_text, quanto_bf16_materialization_then_f32_widen_is_exact_not_direct_f32_dequant) {
  auto ctx = context();
  const std::array<std::int8_t, 10> raw{-128,-17,-1,0,127, -128,-7,3,29,127};
  const std::array<float, 2> scales{bf(0.0037f), bf(-0.0137f)};
  auto q = ctx.allocate(raw.size()); auto s = ctx.allocate(sizeof(scales));
  auto narrow = ctx.allocate(raw.size() * 2); auto wide = ctx.allocate(raw.size() * 4);
  ZT_REQUIRE_OK(q); ZT_REQUIRE_OK(s); ZT_REQUIRE_OK(narrow); ZT_REQUIRE_OK(wide);
  ZT_REQUIRE_OK(ctx.upload_async(*q, 0, std::as_bytes(std::span(raw))));
  ZT_REQUIRE_OK(ctx.upload_async(*s, 0, std::as_bytes(std::span(scales))));
  ZT_REQUIRE_OK(ctx.fence_uploads());
  auto decode = host::make_op_desc(); decode.kind = ZETHUS_OP_DEQUANT_INT8;
  decode.dtype = ZETHUS_DTYPE_BF16; decode.aux_dtype = ZETHUS_DTYPE_F32; decode.rows = 2; decode.cols = 5;
  const std::array<host::BufferRef, 3> dequant_refs{{{&*q,0}, {&*s,0}, {&*narrow,0}}};
  ZT_REQUIRE_OK(ctx.op(decode, dequant_refs));
  auto widen = host::make_op_desc(); widen.kind = ZETHUS_OP_CONVERT_ROWS;
  widen.dtype = ZETHUS_DTYPE_F32; widen.aux_dtype = ZETHUS_DTYPE_BF16; widen.rows = 2; widen.cols = 5;
  const std::array<host::BufferRef, 2> convert_refs{{{&*narrow,0}, {&*wide,0}}};
  ZT_REQUIRE_OK(ctx.op(widen, convert_refs)); ZT_REQUIRE_OK(ctx.synchronize());
  std::array<std::uint16_t, 10> bits{}; std::array<float, 10> actual{};
  ZT_REQUIRE_OK(ctx.download(*narrow, 0, std::as_writable_bytes(std::span(bits))));
  ZT_REQUIRE_OK(ctx.download(*wide, 0, std::as_writable_bytes(std::span(actual))));
  unsigned differs = 0;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const float direct = static_cast<float>(raw[i]) * scales[i / 5];
    ZT_CHECK_EQ(bits[i], f32_to_bf16(direct)); ZT_CHECK_EQ(actual[i], bf16_to_f32(bits[i]));
    if (actual[i] != direct) ++differs;
  }
  ZT_REQUIRE(differs > 0); // fixture would detect silently skipping the BF16 materialization
}

ZT_TEST(wan22_text, signed_bucket_exact_and_float32_log_transitions_through_512) {
  for (int d = -512; d <= 512; ++d) ZT_CHECK_EQ(text::umt5_relative_bucket(d), bucket(d));
  for (int d = 0; d <= 7; ++d) { ZT_CHECK_EQ(text::umt5_relative_bucket(-d), static_cast<unsigned>(d));
    ZT_CHECK_EQ(text::umt5_relative_bucket(d), static_cast<unsigned>(d + (d ? 16 : 0))); }
  ZT_CHECK_EQ(text::umt5_relative_bucket(128), 31u); ZT_CHECK_EQ(text::umt5_relative_bucket(-128), 15u);
  ZT_CHECK_EQ(text::umt5_relative_bucket(std::numeric_limits<std::int32_t>::min()), 15u);
  ZT_CHECK_EQ(text::umt5_relative_bucket(std::numeric_limits<std::int32_t>::max()), 31u);
}

ZT_TEST(wan22_text, all_binding_metadata_mutants_and_foreign_scope_before_allocation) {
  auto ctx = context(); const auto c = config(); const auto ts = fixture(c); auto f = open_file(ts);
  ZT_REQUIRE_OK(text::validate_umt5_checkpoint(f->index(), c));
  const auto before = ctx.allocation_stats().allocations;
  for (const auto& original : f->index().tensors) {
    if (original.name == "blocks.23.foreign.weight") continue;
    for (unsigned mutant = 0; mutant < 9; ++mutant) {
      auto index = f->index(); auto& t = index.tensors[index.by_name.at(original.name)];
      switch (mutant) {
        case 0: index.by_name.erase(original.name); break;
        case 1: t.dtype = DType::F32; break;
        case 2: ++t.rank; break;
        case 3: ++t.dims[0]; if (!t.rank) ++t.rank; break;
        case 4: ++t.nbytes; break;
        case 5: ++t.element_count; break;
        case 6: ++t.file_offset; break;
        case 7: ++t.data_end; break;
        case 8: ++t.data_begin; break;
      }
      const auto s = text::validate_umt5_checkpoint(index, c);
      ZT_CHECK_ERR_MSG(s, mutant == 0 ? Errc::NotFound : Errc::Corrupt, original.name);
    }
  }
  // A late missing binding beats an early NaN payload: no payload reads until the whole metadata scope is proven.
  auto bad = ts; store(named(bad, "norm.weight"), 0, std::numeric_limits<float>::quiet_NaN());
  const auto missing = prefix(c.num_blocks - 1) + "ffn.fc2.output_scale";
  bad.erase(std::remove_if(bad.begin(), bad.end(), [&](auto& t) { return t.name == missing; }), bad.end());
  auto broken = open_file(bad);
  ZT_CHECK_ERR_MSG(text::Wan22TextEncoder::create(ctx, broken, c, options(DType::BF16, 7)), Errc::NotFound, missing);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
}

ZT_TEST(wan22_text, finite_small_payloads_row_scale_overflow_and_requested_embedding_only) {
  auto ctx = context(); const auto c = config(); const auto original = fixture(c);
  const auto before = ctx.allocation_stats().allocations;
  for (const auto& t : original) {
    if (t.dtype != DType::BF16 || t.name == "token_embedding.weight" || t.name == "blocks.23.foreign.weight") continue;
    auto bad = original; auto& target = named(bad, t.name);
    store(target, target.data.size() / 2 - 1, std::numeric_limits<float>::infinity());
    auto f = open_file(bad);
    ZT_REQUIRE_OK(text::validate_umt5_checkpoint(f->index(), c)); // metadata-only never judges values
    ZT_CHECK_ERR_MSG(text::Wan22TextEncoder::create(ctx, f, c, options(DType::F32, 7)), Errc::Corrupt, t.name);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
  }
  for (const auto* stem : {"attn.q", "pos_embedding.embedding"}) {
    auto bad = original; const auto name = prefix(1) + stem + ".weight._scale";
    store(named(bad, name), 0, 0x1.fep127f); auto f = open_file(bad);
    ZT_CHECK_ERR_MSG(text::Wan22TextEncoder::create(ctx, f, c, options(DType::BF16, 7)), Errc::Corrupt, name);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
  }
  auto ts = original; store(named(ts, "token_embedding.weight"), 18*c.dim, std::numeric_limits<float>::quiet_NaN());
  auto f = open_file(ts); auto e = text::Wan22TextEncoder::create(ctx, f, c, options(DType::BF16, 7)); ZT_REQUIRE_OK(e);
  const std::vector<std::int64_t> good{1,2,3}; auto first = e->encode(good, 3); ZT_REQUIRE_OK(first);
  const auto saved = fetch(ctx, e->output()); const auto allocations = ctx.allocation_stats().allocations;
  const std::vector<std::int64_t> badpad{1,2,3,18};
  ZT_CHECK_ERR_MSG(e->encode(badpad, 3), Errc::Corrupt, "token_embedding.weight row 18");
  ZT_CHECK(fetch(ctx, e->output()) == saved); ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_text, validates_geometry_ids_prefix_mask_and_closed_mapping) {
  auto ctx = context(); const auto c = config(); auto f = open_file(fixture(c));
  const auto before = ctx.allocation_stats().allocations;
  for (unsigned mutant = 0; mutant < 17; ++mutant) {
    auto cfg = c; auto o = options(DType::BF16, 7);
    switch (mutant) {
      case 0: cfg.vocab = 0; break; case 1: cfg.vocab = std::numeric_limits<unsigned>::max(); break;
      case 2: cfg.dim = cfg.dim_attn = 4097; break; case 3: cfg.dim_attn = 16; break;
      case 4: cfg.num_heads = 0; break; case 5: cfg.num_heads = 3; break;
      case 6: cfg.ffn_dim = 10241; break; case 7: cfg.num_blocks = 0; break;
      case 8: cfg.num_blocks = 25; break; case 9: cfg.shared_pos = true; break;
      case 10: cfg.eps = std::numeric_limits<float>::quiet_NaN(); break;
      case 11: cfg.num_buckets = 30; break; case 12: cfg.max_distance = 8; break;
      case 13: o.tokens = 513; break; case 14: o.query_chunk = 0; break;
      case 15: o.score_budget_elements = 13; break; case 16: o.activation = DType::F16; break;
    }
    ZT_CHECK(!text::Wan22TextEncoder::create(ctx, f, cfg, o)); ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
  }
  auto e = text::Wan22TextEncoder::create(ctx, f, c, options(DType::BF16, 7)); ZT_REQUIRE_OK(e);
  const std::vector<std::int64_t> ids{1,2,3,0,0,0,0};
  const std::vector<std::uint8_t> mask{1,1,1,0,0,0,0};
  auto first = e->encode(ids, mask); ZT_REQUIRE_OK(first); const auto saved = fetch(ctx, e->output());
  for (const std::vector<std::uint8_t> bad : {std::vector<std::uint8_t>{}, {0,0,0,0,0,0,0}, {1,0,1,0,0,0,0}, {1,2,0,0,0,0,0}})
    ZT_CHECK_ERR(e->encode_device(ids, bad), Errc::InvalidArgument);
  for (const auto id : {-1ll, 19ll, std::numeric_limits<long long>::max()}) {
    auto bad = ids; bad.back() = id; ZT_CHECK_ERR(e->encode(bad, mask), Errc::InvalidArgument);
  }
  ZT_CHECK_ERR(e->encode(ids, 0), Errc::InvalidArgument); ZT_CHECK_ERR(e->encode(ids, 8), Errc::InvalidArgument);
  ZT_CHECK(fetch(ctx, e->output()) == saved);
  f->close(); ZT_CHECK_ERR_MSG(e->encode(ids, mask), Errc::InvalidHandle, "closed");
  ZT_CHECK(fetch(ctx, e->output()) == saved);
  ZT_CHECK_ERR_MSG(text::Wan22TextEncoder::create(ctx, f, c), Errc::InvalidHandle, "closed");
  ZT_REQUIRE_OK(text::validate_umt5_checkpoint(f->index(), c)); // remains available after close, still metadata-only
}

ZT_TEST(wan22_text, mapping_ownership_moves_fixed_allocations_padding_and_owned_cropped_output) {
  auto ctx = context(); const auto c = config(); const auto ts = fixture(c);
  const std::vector<std::int64_t> prefix_ids{1,2,3};
  for (const auto type : {DType::BF16, DType::F32}) {
    auto f = open_file(ts); std::weak_ptr<const SafetensorsFile> weak = f;
    auto e = text::Wan22TextEncoder::create(ctx, f, c, options(type, 7)); ZT_REQUIRE_OK(e); f.reset(); ZT_CHECK(!weak.expired());
    auto moved = std::move(e).value(); ZT_CHECK_ERR(e->encode(prefix_ids, 3), Errc::InvalidHandle);
    auto result = moved.encode_device(prefix_ids, 3); ZT_REQUIRE_OK(result);
    const auto view = *result; const auto saved = fetch(ctx, view);
    ZT_CHECK_EQ(view.rows, 3u); ZT_CHECK_EQ(view.dim, c.dim);
    compare(saved, Oracle{ts, c, type}.run(prefix_ids, 3, 7), type);
    const auto allocations = ctx.allocation_stats().allocations;
    auto second_move = std::move(moved); ZT_CHECK(fetch(ctx, view) == saved);
    for (unsigned i = 0; i < 3; ++i) {
      auto out = second_move.encode(prefix_ids, 3); ZT_REQUIRE_OK(out); compare(*out, saved, type);
      ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    }
    const std::vector<std::int64_t> padded{1,2,3,9,8,7,6};
    auto out = second_move.encode(padded, 3); ZT_REQUIRE_OK(out);
    // Masked queries still execute; they cannot influence active queries when their keys are masked.
    compare(*out, saved, type); ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_text, cancellation_every_publication_checkpoint_partial_refill_never_published_and_retry) {
  auto ctx = context(); const auto c = config(); auto f = open_file(fixture(c));
  const std::vector<std::int64_t> first_ids{1,2,3}, retry_ids{7,8,9,10};
  for (const auto type : {DType::BF16, DType::F32}) {
    auto e = text::Wan22TextEncoder::create(ctx, f, c, options(type, 7)); ZT_REQUIRE_OK(e);
    unsigned polls = 0; auto ok = e->encode_device(retry_ids, 4, [&] { ++polls; return false; }); ZT_REQUIRE_OK(ok);
    const auto retry_expected = fetch(ctx, *ok);
    auto first = e->encode_device(first_ids, 3); ZT_REQUIRE_OK(first);
    const auto saved = fetch(ctx, *first); const auto raw = first->values.buffer->raw();
    const auto allocations = ctx.allocation_stats().allocations;
    ZT_REQUIRE(polls > 100);
    for (unsigned stop = 1; stop <= polls; ++stop) {
      unsigned at = 0; auto failed = e->encode_device(retry_ids, 4, [&] { return ++at == stop; });
      ZT_CHECK_ERR(failed, Errc::Cancelled); ZT_CHECK_EQ(at, stop);
      ZT_CHECK_EQ(e->output().rows, 3u); ZT_CHECK_EQ(e->output().values.buffer->raw(), raw);
      ZT_CHECK(fetch(ctx, e->output()) == saved);
      ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    }
    auto recovered = e->encode_device(retry_ids, 4); ZT_REQUIRE_OK(recovered);
    compare(fetch(ctx, *recovered), retry_expected, type);
    // Host convenience includes final download/finite checks in the same transaction.
    auto reset = e->encode(first_ids, 3); ZT_REQUIRE_OK(reset); unsigned host_polls = 0;
    auto count = e->encode(retry_ids, 4, [&] { ++host_polls; return false; }); ZT_REQUIRE_OK(count);
    reset = e->encode(first_ids, 3); ZT_REQUIRE_OK(reset);
    for (unsigned stop = host_polls - 3; stop <= host_polls; ++stop) {
      unsigned at = 0; ZT_CHECK_ERR(e->encode(retry_ids, 4, [&] { return ++at == stop; }), Errc::Cancelled);
      ZT_CHECK(fetch(ctx, e->output()) == saved);
    }
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    std::printf("  %s cancelled and recovered at %u device checkpoints\n", dtype_name(type), polls);
  }
}

ZT_TEST(wan22_text, creation_metadata_cancellation_is_bounded_and_no_device_payload_work) {
  auto ctx = context(); const auto c = config(); auto f = open_file(fixture(c));
  unsigned polls = 0; ZT_REQUIRE_OK(text::validate_umt5_checkpoint(f->index(), c, [&] { ++polls; return false; }));
  const auto allocations = ctx.allocation_stats().allocations;
  for (unsigned stop = 1; stop <= polls; ++stop) {
    unsigned at = 0;
    ZT_CHECK_ERR(text::Wan22TextEncoder::create(ctx, f, c, options(DType::BF16, 7), [&] { return ++at == stop; }), Errc::Cancelled);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations); ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
  }
  for (const auto type : {DType::BF16, DType::F32}) {
    unsigned creation_polls = 0;
    {
      auto e = text::Wan22TextEncoder::create(ctx, f, c, options(type, 7), [&] { ++creation_polls; return false; });
      ZT_REQUIRE_OK(e);
    }
    ZT_REQUIRE(creation_polls > polls);
    // Includes every small-metadata conversion, allocation boundary, upload and final drain check.
    for (unsigned stop = 1; stop <= creation_polls; ++stop) {
      unsigned at = 0;
      ZT_CHECK_ERR(text::Wan22TextEncoder::create(ctx, f, c, options(type, 7), [&] { return ++at == stop; }), Errc::Cancelled);
      ZT_CHECK_EQ(at, stop); ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
    }
  }
}

ZT_TEST(wan22_text, unsupported_backend_decode_activation_and_gemm_have_no_host_fallback) {
  auto ctx = context(); const auto c = config(); auto f = open_file(fixture(c)); const std::vector<std::int64_t> ids{1,2,3};
  auto e = text::Wan22TextEncoder::create(ctx, f, c, options(DType::F32, 7)); ZT_REQUIRE_OK(e);
  auto ok = e->encode_device(ids, 3); ZT_REQUIRE_OK(ok); const auto saved = fetch(ctx, *ok);
  const auto allocations = ctx.allocation_stats().allocations;
  for (const auto kind : {ZETHUS_OP_DEQUANT_INT8, ZETHUS_OP_ROW_NORM, ZETHUS_OP_GELU_TANH,
                          ZETHUS_OP_SOFTMAX_ROWS, ZETHUS_OP_HEADS_SPLIT, ZETHUS_OP_CONVERT_ROWS}) {
    Refuse refuse(kind); auto* prior = ctx.set_op_gate(&refuse);
    auto out = e->encode_device(ids, 3); ctx.set_op_gate(prior);
    ZT_CHECK_ERR(out, Errc::Unsupported); ZT_CHECK(fetch(ctx, e->output()) == saved);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    auto retry = e->encode_device(ids, 3); ZT_REQUIRE_OK(retry); compare(fetch(ctx, *retry), saved, DType::F32);
  }
  auto o = options(DType::F32, 7); o.gemm_implementation = "umt5_nonexistent_gemm";
  auto named_gemm = text::Wan22TextEncoder::create(ctx, f, c, o); ZT_REQUIRE_OK(named_gemm);
  ZT_CHECK(!named_gemm->encode_device(ids, 3)); ZT_CHECK_EQ(named_gemm->output().rows, 0u);
}

ZT_TEST(wan22_text, optional_real_quanto_header_only_bounded_one_mib_read) {
  // Explicit opt-in; no mapping or payload access, no torch, no accelerator. Path is supplied by the parent when desired.
  const char* path = std::getenv("ZETHUS_UMT5_HEADER_FIXTURE");
  if (!path || !*path) ZT_SKIP("set ZETHUS_UMT5_HEADER_FIXTURE for production header-only preflight");
  std::ifstream in(std::filesystem::path(path), std::ios::binary); ZT_REQUIRE(in.good());
  in.seekg(0, std::ios::end); const auto file_size = in.tellg(); ZT_REQUIRE(file_size >= 8); in.seekg(0);
  std::array<std::uint8_t, 8> first{}; in.read(reinterpret_cast<char*>(first.data()), 8); ZT_REQUIRE(in.good());
  std::uint64_t length = 0; for (unsigned i = 0; i < 8; ++i) length |= std::uint64_t{first[i]} << (8*i);
  ZT_REQUIRE(length <= (1ull << 20) - 8);
  std::vector<std::byte> header(static_cast<std::size_t>(length + 8)); std::memcpy(header.data(), first.data(), 8);
  in.read(reinterpret_cast<char*>(header.data() + 8), static_cast<std::streamsize>(length)); ZT_REQUIRE(in.good());
  SafetensorsLimits limits; limits.max_header_bytes = (1ull << 20) - 8;
  auto index = parse_safetensors_header(header, static_cast<std::uint64_t>(file_size), limits); ZT_REQUIRE_OK(index);
  ZT_REQUIRE_OK(text::validate_umt5_checkpoint(*index));
  ZT_CHECK_EQ(index->header_length, 109442u); ZT_CHECK_EQ(index->tensors.size(), 818u);
  unsigned int8 = 0, bf16 = 0;
  for (const auto& t : index->tensors) { if (t.dtype == DType::I8) ++int8; if (t.dtype == DType::BF16) ++bf16; }
  ZT_CHECK_EQ(int8, 192u); ZT_CHECK_EQ(bf16, 626u);
}
