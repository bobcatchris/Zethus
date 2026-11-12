// CPU mock tests of the complete native conditioning encoder; no GPU/checkpoint required.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "wan22_vae_golden.hpp"
#include "zethus/core/wan22_vae_encoder.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace m = zethus::models::wan22;
using Encoder = zethus::wan22::Wan22VaeEncoder;
using Options = zethus::wan22::Wan22VaeEncoderOptions;

namespace {
host::Context mock_context() {
  static const auto plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(); ZT_REQUIRE_OK(ctx); return std::move(ctx).value();
}
std::vector<float> generated(std::size_t n, std::size_t seed) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = static_cast<float>(static_cast<int>((i*37 + seed*101) % 200) - 100) / 1000.0f;
  return v;
}
struct Fill {
  std::size_t seed{1};
  std::vector<float> values(std::size_t n) { return generated(n, seed++); }
  m::VaeNormWeights norm(std::size_t c) { auto v = values(c); for (auto& x : v) x += 1; return {std::move(v)}; }
  m::VaeConvWeights conv(std::size_t in, std::size_t out, std::array<std::size_t, 3> k) {
    return {in, out, k, values(in*out*k[0]*k[1]*k[2]), values(out)};
  }
  m::VaeResidualWeights residual(std::size_t in, std::size_t out) {
    m::VaeResidualWeights r;
    r.norm1 = norm(in); r.conv1 = conv(in, out, {3,3,3});
    r.norm2 = norm(out); r.conv2 = conv(out, out, {3,3,3});
    if (in != out) r.shortcut = conv(in, out, {1,1,1});
    return r;
  }
  m::VaeEncoderWeights model(m::VaeConfig c) {
    m::VaeEncoderWeights e;
    e.input = conv(3, c.dim, {3,3,3});
    const std::array<std::size_t,4> enc{c.dim, 2*c.dim, 4*c.dim, 4*c.dim};
    auto in = c.dim;
    for (std::size_t i = 0; i < 4; ++i) {
      for (std::size_t r = 0; r < c.num_res_blocks; ++r) {
        e.stages[i].residuals.push_back(residual(in, enc[i])); in = enc[i];
      }
      if (i < 3) {
        auto& rs = e.stages[i].resample;
        rs.mode = i == 0 ? m::VaeResampleMode::Down2d : m::VaeResampleMode::Down3d;
        rs.spatial = conv(in, in, {1,3,3});
        if (i > 0) rs.temporal = conv(in, in, {3,1,1});
      }
    }
    e.middle.first = residual(in, in);
    e.middle.attention.norm = norm(in);
    e.middle.attention.qkv = conv(in, 3*in, {1,1,1});
    e.middle.attention.projection = conv(in, in, {1,1,1});
    e.middle.second = residual(in, in);
    e.head_norm = norm(in); e.head = conv(in, 2*c.z_dim, {3,3,3});
    e.posterior = conv(2*c.z_dim, 2*c.z_dim, {1,1,1});
    return e;
  }
};
m::VaeScale scale(std::size_t c) {
  m::VaeScale s;
  for (std::size_t i = 0; i < c; ++i) { s.mean.push_back(-0.3f + 0.7f*static_cast<float>(i)); s.inverse_std.push_back(0.8f + 0.45f*static_cast<float>(i)); }
  return s;
}
m::VaeTensor input(m::VaeShape s, std::size_t seed = 501) { return {s, generated(s.c*s.t*s.h*s.w, seed)}; }
std::vector<float> channels_last(const m::VaeTensor& x) {
  std::vector<float> v(x.values.size()); const auto rows = x.shape.t*x.shape.h*x.shape.w;
  for (std::size_t p = 0; p < rows; ++p) for (std::size_t c = 0; c < x.shape.c; ++c) v[p*x.shape.c+c] = x.values[c*rows+p];
  return v;
}
std::vector<float> fetch(host::Context& ctx, host::BufferRef ref, std::size_t n) {
  ZT_REQUIRE(ref.buffer); std::vector<float> v(n);
  ZT_REQUIRE_OK(ctx.download(*ref.buffer, ref.offset_bytes, std::as_writable_bytes(std::span<float>(v)))); return v;
}
std::size_t count(m::VaeShape s) { return s.c*s.t*s.h*s.w; }
void near(std::span<const float> a, std::span<const float> b, double tol = 4e-5) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  double error = 0, norm = 0, maximum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    ZT_CHECK(std::isfinite(a[i])); ZT_CHECK_NEAR(a[i], b[i], tol);
    const auto d = static_cast<double>(a[i]) - b[i]; error += d*d; norm += static_cast<double>(b[i])*b[i]; maximum = std::max(maximum, std::abs(d));
  }
  ZT_CHECK(std::sqrt(error / std::max(norm, 1e-30)) < 3e-4);
  std::printf("  encoder max_abs=%.3g relative_L2=%.3g\n", maximum, std::sqrt(error / std::max(norm, 1e-30)));
}
bool identical(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
Encoder create(host::Context& ctx, const m::VaeEncoderWeights& w, m::VaeConfig c, m::VaeShape s, Options o = {}) {
  auto e = Encoder::create(ctx, w, c, s, scale(c.z_dim), o); ZT_REQUIRE_OK(e); return std::move(e).value();
}
struct Gate final : host::OpGate {
  std::size_t before{}, after{}, stop{};
  bool stop_after{};
  std::uint32_t slices{1};
  std::vector<zethus_op_desc> descriptors;
  Status before_op(const zethus_op_desc& d) override {
    ++before; descriptors.push_back(d);
    if (!stop_after && before == stop) return make_error(Errc::Cancelled, "encoder test before gate"); return {};
  }
  Status after_op(const zethus_op_desc&) override {
    ++after; if (stop_after && after == stop) return make_error(Errc::Device, "encoder test after gate"); return {};
  }
  std::uint32_t slices_wanted(const zethus_op_desc&) const override { return slices; }
};
struct InstalledGate {
  host::Context& ctx; host::OpGate* old;
  InstalledGate(host::Context& c, host::OpGate& g) : ctx(c), old(c.set_op_gate(&g)) {}
  ~InstalledGate() { ctx.set_op_gate(old); }
};
class RefuseOps {
  std::string old;
  bool had{};
  static void set(const char* value) {
#ifdef _WIN32
    _putenv_s("ZETHUS_MOCK_REFUSE_OPS", value);
#else
    if (*value) setenv("ZETHUS_MOCK_REFUSE_OPS", value, 1); else unsetenv("ZETHUS_MOCK_REFUSE_OPS");
#endif
  }
 public:
  explicit RefuseOps(const std::string& value) {
#ifdef _WIN32
    char* p = nullptr; std::size_t size = 0;
    if (_dupenv_s(&p, &size, "ZETHUS_MOCK_REFUSE_OPS") == 0 && p) { old = p; had = true; }
    std::free(p);
#else
    if (const auto* p = std::getenv("ZETHUS_MOCK_REFUSE_OPS")) { old = p; had = true; }
#endif
    set(value.c_str());
  }
  ~RefuseOps() { set(had ? old.c_str() : ""); }
};
}  // namespace

ZT_TEST(wan22_device_vae_encoder, reduced_models_first_five_nine_and_asymmetric_grids) {
  for (auto c : {m::VaeConfig{2,2,1}, m::VaeConfig{4,3,2}}) {
    Fill f; const auto w = f.model(c); auto ctx = mock_context();
    for (auto s : {m::VaeShape{3,1,8,16}, m::VaeShape{3,5,16,8}, m::VaeShape{3,9,16,16}}) {
      auto e = create(ctx, w, c, s); ZT_CHECK(!e.last_published().buffer);
      const auto x = input(s); const auto oracle = m::vae_encode(x, w, c, scale(c.z_dim)); ZT_REQUIRE_OK(oracle);
      const auto baseline = ctx.allocation_stats(); ZT_CHECK_EQ(e.device_bytes(), baseline.live_bytes);
      for (int repeat = 0; repeat < 3; ++repeat) {
        auto got = e.encode(x); ZT_REQUIRE_OK(got); ZT_REQUIRE(got->shape == oracle->shape);
        near(got->values, oracle->values); ZT_CHECK_EQ(ctx.allocation_stats().allocations, baseline.allocations);
        near(fetch(ctx, e.last_published(), count(got->shape)), channels_last(*got));
      }
    }
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
  }
}

ZT_TEST(wan22_device_vae_encoder, existing_numpy_full_encoder_goldens) {
  const m::VaeConfig c{4,2,2}; Fill f; const auto w = f.model(c); auto ctx = mock_context();
  for (auto frames : {1u, 9u}) {
    auto e = create(ctx, w, c, {3,frames,16,16}); auto got = e.encode(input({3,frames,16,16})); ZT_REQUIRE_OK(got);
    if (frames == 1) near(got->values, wan22_vae_golden::encode1);
    else near(got->values, wan22_vae_golden::encode9);
  }
}

ZT_TEST(wan22_device_vae_encoder, full_key_attention_chunk_one_uneven_and_all) {
  const m::VaeConfig c{4,3,1}; Fill f; auto w = f.model(c);
  // Amplify q/k and break spatial symmetries so a query-local key window cannot pass.
  for (auto& x : w.middle.attention.qkv.weight) x *= 3;
  const auto x = input({3,5,16,16}, 531); auto ctx = mock_context();
  auto oracle = m::vae_encode(x, w, c, scale(c.z_dim)); ZT_REQUIRE_OK(oracle);
  std::vector<float> first;
  for (auto chunk : {1u,3u,32u}) {
    Options o; o.attention_query_chunk = chunk; auto e = create(ctx, w, c, x.shape, o);
    auto got = e.encode(x); ZT_REQUIRE_OK(got); near(got->values, oracle->values);
    if (first.empty()) first = got->values; else ZT_CHECK(identical(first, got->values));
  }
}

ZT_TEST(wan22_device_vae_encoder, exact_slabs_and_installed_gate_observe_padding_and_caches) {
  const m::VaeConfig c{2,2,1}; Fill f; const auto w = f.model(c); auto ctx = mock_context();
  const auto x = input({3,9,16,8}); auto e = create(ctx, w, c, x.shape);
  auto plain = e.encode(x); ZT_REQUIRE_OK(plain);
  Gate gate; gate.slices = 7;
  { InstalledGate install(ctx, gate); auto slabbed = e.encode(x); ZT_REQUIRE_OK(slabbed); ZT_CHECK(identical(plain->values, slabbed->values)); ZT_CHECK_EQ(ctx.op_gate(), &gate); }
  ZT_CHECK(ctx.op_gate() == nullptr); ZT_CHECK(gate.before > 100u);
  // Whole descriptors carry pad-after-only 1. Interior height slabs correctly omit it;
  // their exact-halo equality to the whole convolution was checked above.
  Gate whole;
  { InstalledGate install(ctx, whole); ZT_REQUIRE_OK(e.encode(x)); }
  bool spatial_down = false, temporal_down = false, l2 = false;
  for (const auto& d : whole.descriptors) {
    if (d.kind == ZETHUS_OP_CONV && d.stride[1] == 2) {
      spatial_down = true; ZT_CHECK_EQ(d.pad_before[1], 0); ZT_CHECK_EQ(d.pad_after[1], 1);
      ZT_CHECK_EQ(d.pad_before[2], 0); ZT_CHECK_EQ(d.pad_after[2], 1);
    }
    if (d.kind == ZETHUS_OP_CONV && d.stride[0] == 2) { temporal_down = true; ZT_CHECK_EQ(d.pad_before[0], 0); ZT_CHECK_EQ(d.pad_after[0], 0); }
    if (d.kind == ZETHUS_OP_ROW_NORM && d.flags & ZETHUS_ROWNORM_L2_CLAMP) { l2 = true; ZT_CHECK(!(d.flags & ZETHUS_ROWNORM_RMS)); ZT_CHECK_EQ(d.eps, 1e-12); }
  }
  ZT_CHECK(spatial_down && temporal_down && l2);
  auto oracle = m::vae_encode(x, w, c, scale(c.z_dim)); ZT_REQUIRE_OK(oracle); near(plain->values, oracle->values);
}

ZT_TEST(wan22_device_vae_encoder, malformed_preflight_and_named_nonfinite_payloads_allocate_nothing) {
  auto ctx = mock_context(); const m::VaeConfig c{2,2,1}; Fill f; auto w = f.model(c); const m::VaeShape s{3,5,8,8};
  const auto baseline = ctx.allocation_stats().allocations;
  auto attempt = [&](m::VaeShape shape, Options o = {}) { return Encoder::create(ctx, w, c, shape, scale(2), o); };
  for (auto shape : {m::VaeShape{3,0,8,8}, m::VaeShape{3,4,8,8}, m::VaeShape{3,1,0,8}, m::VaeShape{3,1,8,9}, m::VaeShape{2,1,8,8}})
    ZT_CHECK_ERR(attempt(shape), Errc::InvalidArgument);
  Options o; o.activation = DType::BF16; ZT_CHECK_ERR(attempt(s,o), Errc::Unsupported);
  o = {}; o.max_tensor_elements = 8; ZT_CHECK_ERR(attempt(s,o), Errc::LimitExceeded);
  o = {}; o.max_device_bytes = 1; ZT_CHECK_ERR(attempt(s,o), Errc::LimitExceeded);
  o = {}; o.attention_query_chunk = 0; ZT_CHECK_ERR(attempt(s,o), Errc::InvalidArgument);
  o = {}; o.max_tensor_elements = (1ull<<31)-1;
  auto huge = s; huge.h = std::numeric_limits<std::size_t>::max() - 7; huge.w = 16;
  ZT_CHECK_ERR(attempt(huge,o), Errc::LimitExceeded);
  auto sc = scale(2); sc.mean[1] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR_MSG(Encoder::create(ctx,w,c,s,sc), Errc::Corrupt, "scale.mean");
  sc = scale(2); sc.inverse_std[0] = 0; ZT_CHECK_ERR(Encoder::create(ctx,w,c,s,sc), Errc::InvalidArgument);
  w.middle.second.norm2.gamma[0] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR_MSG(attempt(s), Errc::Corrupt, "encoder.middle.second.norm2.gamma");
  w = f.model(c); w.stages[1].residuals[0].conv1.weight[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR_MSG(attempt(s), Errc::Corrupt, "encoder.stages.1.residuals.0.conv1.weight");
  w = f.model(c); w.posterior.bias.pop_back(); ZT_CHECK_ERR(attempt(s), Errc::InvalidArgument);
  ZT_CHECK_ERR(Encoder::create(ctx,w,{98,2,1},s,scale(2)), Errc::InvalidArgument);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, baseline); ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, 0u);
}

ZT_TEST(wan22_device_vae_encoder, unsupported_backend_is_preflight_not_host_fallback) {
  const m::VaeConfig c{2,2,1}; Fill f; auto w = f.model(c); auto ctx = mock_context();
  const auto baseline = ctx.allocation_stats().allocations;
  for (auto kind : {ZETHUS_OP_ROW_NORM, ZETHUS_OP_CONV, ZETHUS_OP_CONVERT_ROWS, ZETHUS_OP_HEADS_SPLIT, ZETHUS_OP_SOFTMAX_ROWS}) {
    RefuseOps refusal(std::to_string(kind));
    ZT_CHECK_ERR(Encoder::create(ctx,w,c,{3,5,8,8},scale(2)), Errc::Unsupported);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, baseline);
  }
}

ZT_TEST(wan22_device_vae_encoder, device_offset_layout_live_buffers_and_move_ownership) {
  static_assert(!std::is_copy_constructible_v<Encoder> && std::is_nothrow_move_constructible_v<Encoder>);
  const m::VaeConfig c{2,3,2}; Fill f; const auto w = f.model(c); auto ctx = mock_context();
  const auto x = input({3,5,8,16}); auto e = create(ctx,w,c,x.shape);
  auto packed = channels_last(x); auto storage = ctx.allocate((packed.size()+13)*sizeof(float)); ZT_REQUIRE_OK(storage);
  constexpr std::uint64_t off = 7*sizeof(float);
  ZT_REQUIRE_OK(ctx.upload(*storage, off, std::as_bytes(std::span<const float>(packed))));
  const auto allocations = ctx.allocation_stats().allocations;
  auto got = e.encode_device({&*storage,off}); ZT_REQUIRE_OK(got);
  auto oracle = m::vae_encode(x,w,c,scale(3)); ZT_REQUIRE_OK(oracle);
  near(fetch(ctx,*got,count(e.output_shape())),channels_last(*oracle));
  const auto published = fetch(ctx,e.last_published(),count(e.output_shape()));
  ZT_CHECK_ERR(e.encode_device({}),Errc::InvalidArgument);
  ZT_CHECK_ERR(e.encode_device({&*storage,1}),Errc::InvalidArgument);
  ZT_CHECK_ERR(e.encode_device({&*storage,storage->size_bytes()}),Errc::InvalidArgument);
  auto freed = ctx.allocate(packed.size()*sizeof(float)); ZT_REQUIRE_OK(freed); ZT_REQUIRE_OK(freed->free());
  ZT_CHECK_ERR(e.encode_device({&*freed,0}),Errc::InvalidArgument);
  auto foreign_ctx = mock_context(); auto foreign = foreign_ctx.allocate(packed.size()*sizeof(float)); ZT_REQUIRE_OK(foreign);
  auto foreign_result = e.encode_device({&*foreign,0}); ZT_CHECK(!foreign_result);
  ZT_CHECK(identical(published,fetch(ctx,e.last_published(),published.size())));
  Encoder moved(std::move(e)); ZT_CHECK(!e.last_published().buffer); ZT_CHECK_ERR(e.encode(x),Errc::InvalidHandle);
  auto destination = create(ctx,w,c,x.shape); const auto sync = ctx.synchronize_count();
  destination = std::move(moved); ZT_CHECK(ctx.synchronize_count() > sync); ZT_CHECK(!moved.last_published().buffer);
  auto retry = destination.encode_device({&*storage,off}); ZT_REQUIRE_OK(retry);
  near(fetch(ctx,*retry,published.size()),channels_last(*oracle));
  ZT_CHECK(ctx.allocation_stats().allocations >= allocations); // the explicit second encoder/freed test allocation only
}

ZT_TEST(wan22_device_vae_encoder, every_cancel_poll_preserves_published_and_retry_is_fresh) {
  const m::VaeConfig c{2,2,1}; Fill f; const auto w = f.model(c); auto ctx = mock_context();
  const auto x = input({3,5,8,8}), different = input(x.shape, 609); auto e = create(ctx,w,c,x.shape);
  auto baseline = e.encode(x); ZT_REQUIRE_OK(baseline);
  const auto saved = fetch(ctx,e.last_published(),count(e.output_shape()));
  std::size_t asks = 0; auto success = e.encode(different,[&] { ++asks; return false; }); ZT_REQUIRE_OK(success);
  ZT_REQUIRE(asks > 100u);
  ZT_REQUIRE_OK(e.encode(x));
  const auto allocations = ctx.allocation_stats().allocations;
  for (std::size_t stop = 1; stop <= asks; ++stop) {
    std::size_t asked = 0; const auto sync = ctx.synchronize_count();
    auto cancelled = e.encode(different,[&] { return ++asked == stop; }); ZT_CHECK_ERR(cancelled,Errc::Cancelled);
    ZT_CHECK(identical(saved,fetch(ctx,e.last_published(),saved.size())));
    ZT_CHECK(ctx.synchronize_count() > sync);
  }
  auto retry = e.encode(different); ZT_REQUIRE_OK(retry); ZT_CHECK(identical(retry->values,success->values));
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
  // Exercise the public device entry's own final sync/cancel/commit sequence as well.
  auto packed = channels_last(different);
  auto device_input = ctx.allocate(packed.size()*sizeof(float)); ZT_REQUIRE_OK(device_input);
  ZT_REQUIRE_OK(ctx.upload(*device_input,0,std::as_bytes(std::span<const float>(packed))));
  std::size_t device_asks = 0;
  ZT_REQUIRE_OK(e.encode_device({&*device_input,0},[&] { ++device_asks; return false; }));
  ZT_REQUIRE_OK(e.encode(x));
  const auto device_allocations = ctx.allocation_stats().allocations;
  for (std::size_t stop = 1; stop <= device_asks; ++stop) {
    std::size_t asked = 0;
    ZT_CHECK_ERR(e.encode_device({&*device_input,0},[&] { return ++asked == stop; }),Errc::Cancelled);
    ZT_CHECK(identical(saved,fetch(ctx,e.last_published(),saved.size())));
  }
  auto device_retry = e.encode_device({&*device_input,0}); ZT_REQUIRE_OK(device_retry);
  near(fetch(ctx,*device_retry,saved.size()),channels_last(*success));
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,device_allocations);
  std::printf("  cancellation sites: host=%zu device=%zu\n",asks,device_asks);
  auto before = fetch(ctx,e.last_published(),saved.size());
  auto thrown = e.encode(x,[]() -> bool { throw std::runtime_error("callback failure"); });
  ZT_CHECK_ERR(thrown,Errc::Internal); ZT_CHECK(identical(before,fetch(ctx,e.last_published(),saved.size())));
  auto malformed = x; malformed.values[0] = std::numeric_limits<float>::quiet_NaN(); ZT_CHECK_ERR(e.encode(malformed),Errc::Corrupt);
  malformed = x; malformed.values.pop_back(); ZT_CHECK_ERR(e.encode(malformed),Errc::InvalidArgument);
  ZT_CHECK(identical(before,fetch(ctx,e.last_published(),saved.size())));
}

ZT_TEST(wan22_device_vae_encoder, owned_weights_mean_only_unclamped_and_subtract_then_multiply) {
  const m::VaeConfig c{4,3,1}; Fill f; auto w = f.model(c); auto ctx = mock_context();
  std::fill(w.posterior.weight.begin(),w.posterior.weight.end(),0.0f);
  w.posterior.bias = {0.12345f,-2.75f,12.125f,1e20f,-1000.0f,99.0f};
  const m::VaeScale s{{0.12f,-0.5f,0.125f},{1.2345f,0.75f,2.0000002f}};
  const auto x = input({3,5,8,16});
  auto made = Encoder::create(ctx,w,c,x.shape,s); ZT_REQUIRE_OK(made);
  const auto mu = w.posterior.bias;
  w = {}; // typed weights have no lifetime obligation after create
  auto e = std::move(made).value(); auto got = e.encode(x); ZT_REQUIRE_OK(got);
  const auto positions = got->shape.t*got->shape.h*got->shape.w;
  for (std::size_t channel = 0; channel < c.z_dim; ++channel) {
    const float expected = (mu[channel]-s.mean[channel])*s.inverse_std[channel];
    for (std::size_t p = 0; p < positions; ++p) ZT_CHECK_EQ(got->values[channel*positions+p],expected);
  }
  ZT_CHECK(got->values[positions] < -1.0f); ZT_CHECK(got->values[2*positions] > 1.0f);
}

ZT_TEST(wan22_device_vae_encoder, before_after_gate_errors_preserve_published_and_fresh_retry) {
  const m::VaeConfig c{2,2,1}; Fill f; const auto w = f.model(c); auto ctx = mock_context();
  const auto x = input({3,5,8,8}); auto e = create(ctx,w,c,x.shape);
  auto success = e.encode(x); ZT_REQUIRE_OK(success); const auto saved = fetch(ctx,e.last_published(),count(e.output_shape()));
  Gate measure;
  { InstalledGate installed(ctx,measure); ZT_REQUIRE_OK(e.encode(x)); }
  const auto allocations = ctx.allocation_stats().allocations;
  for (bool after : {false,true}) {
    for (std::size_t stop = 1; stop <= measure.before; ++stop) {
      Gate gate; gate.stop = stop; gate.stop_after = after;
      { InstalledGate installed(ctx,gate); auto failed = e.encode(input(x.shape,603)); ZT_CHECK_ERR(failed,after ? Errc::Device : Errc::Cancelled); }
      ZT_CHECK(identical(saved,fetch(ctx,e.last_published(),saved.size())));
    }
    auto retry = e.encode(x); ZT_REQUIRE_OK(retry); ZT_CHECK(identical(success->values,retry->values));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
}
