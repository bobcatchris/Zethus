#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "zethus/core/wan22_vae.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace model = zethus::models::wan22;
namespace device = zethus::wan22;
namespace {
// Independent reduced fixture: nonperiodic, biased, signed learned gamma and
// distinct filters for every shortcut, temporal tap and temporal output phase.
struct Fixture {
  std::uint32_t state{0x9123abcdu};
  std::vector<float> values(std::size_t n, float amplitude = 0.045f) {
    std::vector<float> v(n);
    for (auto& x : v) {
      state = state * 1664525u + 1013904223u;
      x = (static_cast<float>((state >> 8) & 65535u) / 32768.0f - 1.0f) * amplitude;
    }
    return v;
  }
  model::VaeNormWeights norm(std::size_t c) {
    auto v = values(c, 0.2f);
    for (std::size_t i = 0; i < c; ++i) v[i] = (i % 3 == 0 ? -1.0f : 1.0f) * (1.0f + v[i]);
    return {std::move(v)};
  }
  model::VaeConvWeights conv(std::size_t in, std::size_t out, std::array<std::size_t, 3> k) {
    return {in, out, k, values(in * out * k[0] * k[1] * k[2]), values(out, 0.09f)};
  }
  model::VaeResidualWeights res(std::size_t in, std::size_t out) {
    model::VaeResidualWeights r;
    r.norm1 = norm(in); r.norm2 = norm(out);
    r.conv1 = conv(in, out, {3,3,3}); r.conv2 = conv(out, out, {3,3,3});
    if (in != out) r.shortcut = conv(in, out, {1,1,1}); return r;
  }
  model::VaeDecoderWeights weights(model::VaeConfig c) {
    model::VaeDecoderWeights w;
    w.latent = conv(c.z_dim, c.z_dim, {1,1,1}); w.input = conv(c.z_dim, 4*c.dim, {3,3,3});
    w.middle.first = res(4*c.dim,4*c.dim); w.middle.second = res(4*c.dim,4*c.dim);
    w.middle.attention.norm = norm(4*c.dim);
    w.middle.attention.qkv = conv(4*c.dim,12*c.dim,{1,1,1});
    w.middle.attention.projection = conv(4*c.dim,4*c.dim,{1,1,1});
    const std::array<std::size_t,4> dims{4*c.dim,4*c.dim,2*c.dim,c.dim};
    auto in = dims[0];
    for (std::size_t s = 0; s < 4; ++s) {
      for (std::size_t r = 0; r <= c.num_res_blocks; ++r) { w.stages[s].residuals.push_back(res(in,dims[s])); in = dims[s]; }
      if (s < 3) {
        auto& up = w.stages[s].resample;
        up.mode = s == 2 ? model::VaeResampleMode::Up2d : model::VaeResampleMode::Up3d;
        up.spatial = conv(in,in/2,{1,3,3});
        if (s < 2) up.temporal = conv(in,2*in,{3,1,1});
        in /= 2;
      }
    }
    w.head_norm = norm(in); w.head = conv(in,3,{3,3,3}); return w;
  }
};
model::VaeScale scale(std::size_t c) {
  model::VaeScale s;
  for (std::size_t i = 0; i < c; ++i) { s.mean.push_back(static_cast<float>(i)*0.19f-0.3f); s.inverse_std.push_back(0.8f+static_cast<float>(i)*0.45f); }
  return s;
}
model::VaeTensor input(model::VaeShape s) {
  Fixture f; return {s,f.values(s.c*s.t*s.h*s.w,0.3f)};
}
host::Context context() {
#ifdef ZETHUS_WAN22_HIP_VAE
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held");
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR,backend)); ZT_REQUIRE_OK(p);
  auto c = p->create_context(); ZT_REQUIRE_OK(c); return std::move(c).value();
}
std::vector<float> channels_last(const model::VaeTensor& x) {
  const auto n = x.shape.t*x.shape.h*x.shape.w; std::vector<float> y(x.values.size());
  for (std::size_t r = 0; r < n; ++r) for (std::size_t c = 0; c < x.shape.c; ++c) y[r*x.shape.c+c] = x.values[c*n+r];
  return y;
}
std::vector<float> fetch(host::Context& ctx, host::BufferRef r, std::size_t n) {
  std::vector<float> v(n); ZT_REQUIRE_OK(ctx.download(*r.buffer,r.offset_bytes,std::as_writable_bytes(std::span(v)))); return v;
}
host::Buffer upload(host::Context& ctx, const std::vector<float>& v, std::uint64_t offset = 0) {
  auto b = ctx.allocate(v.size()*4+offset); ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(ctx.upload(*b,offset,std::as_bytes(std::span<const float>(v)))); return std::move(b).value();
}
void compare(std::span<const float> a, std::span<const float> b, double tolerance = 2e-5) {
  ZT_REQUIRE_EQ(a.size(),b.size()); double maximum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { ZT_REQUIRE(std::isfinite(a[i])); maximum = std::max(maximum,std::abs(static_cast<double>(a[i])-b[i])); }
  ZT_CHECK_NEAR(maximum,0,tolerance);
}
struct Env {
  std::string key, previous;
  bool present{false};
  Env(const char* k, const std::string& value) : key(k) {
#ifdef _WIN32
    char v[1024]; const auto n = GetEnvironmentVariableA(k,v,sizeof(v));
    if (n && n < sizeof(v)) { present = true; previous.assign(v,n); }
    SetEnvironmentVariableA(k,value.c_str());
#else
    if (const auto* p = std::getenv(k)) { present = true; previous = p; }
    setenv(k,value.c_str(),1);
#endif
  }
  ~Env() {
#ifdef _WIN32
    SetEnvironmentVariableA(key.c_str(),present ? previous.c_str() : nullptr);
#else
    if (present) setenv(key.c_str(),previous.c_str(),1); else unsetenv(key.c_str());
#endif
  }
};
struct Gate : host::OpGate {
  std::size_t count{0}, refuse_at{0};
  bool after{false};
  zethus_op_kind refuse_kind{0};
  std::vector<zethus_op_desc> seen;
  Status before_op(const zethus_op_desc& d) override {
    seen.push_back(d); ++count;
    if (!after && ((refuse_at && count == refuse_at) || d.kind == refuse_kind)) return make_error(Errc::Cancelled,"test before-op cancel");
    return {};
  }
  Status after_op(const zethus_op_desc& d) override {
    if (after && ((refuse_at && count == refuse_at) || d.kind == refuse_kind)) return make_error(Errc::Device,"test after-op error");
    return {};
  }
  std::uint32_t slices_wanted(const zethus_op_desc&) const override { return 97; }
};
struct GateHold {
  host::Context& ctx; host::OpGate* old;
  GateHold(host::Context& c, host::OpGate& g) : ctx(c),old(c.set_op_gate(&g)) {}
  ~GateHold() { ctx.set_op_gate(old); }
};
}

ZT_TEST(wan22_device_vae, complete_oracle_parity_shapes_scaling_full_keys_and_fixed_allocations) {
  auto ctx = context();
  for (const model::VaeConfig cfg : {model::VaeConfig{2,2,1},model::VaeConfig{4,3,2}}) {
    for (const std::size_t frames : {1u,2u,4u}) {
      const model::VaeShape shape{cfg.z_dim,frames,2,3}; const auto z = input(shape); const auto s = scale(cfg.z_dim);
      Fixture f; const auto w = f.weights(cfg);
      auto oracle = model::vae_decode(z,w,cfg,s); ZT_REQUIRE_OK(oracle);
      for (const std::size_t chunk : {1u,4u,6u}) {
        device::VaeDeviceOptions options; options.attention_query_chunk = chunk;
        auto vae = device::Wan22VaeDecoder::create(ctx,w,cfg,shape,s,options); ZT_REQUIRE_OK(vae);
        ZT_CHECK(vae->last_output().buffer == nullptr);
        const auto before = ctx.allocation_stats();
        ZT_CHECK_EQ(vae->device_memory().total_bytes,before.live_bytes);
        auto result = vae->decode(z); ZT_REQUIRE_OK(result); ZT_CHECK(result->shape == oracle->shape); compare(result->values,oracle->values);
        compare(fetch(ctx,vae->last_output(),oracle->values.size()),channels_last(*oracle));
        // Both public paths reuse all storage. Device input offset is nonzero.
        auto external = upload(ctx,channels_last(z),28);
        const auto allocations = ctx.allocation_stats().allocations;
        for (int retry = 0; retry < 2; ++retry) {
          ZT_REQUIRE_OK(vae->decode_device({&external,28}));
          compare(fetch(ctx,vae->last_output(),oracle->values.size()),channels_last(*oracle));
          result = vae->decode(z); ZT_REQUIRE_OK(result); compare(result->values,oracle->values);
        }
        ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
        ZT_CHECK(fetch(ctx,{&external,28},z.values.size()) == channels_last(z));
      }
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes,0u);
}

ZT_TEST(wan22_device_vae, temporal_phase_shortcuts_input_histories_and_exact_sliced_convolutions) {
  auto ctx = context(); const model::VaeConfig cfg{2,3,1}; Fixture f; auto w = f.weights(cfg);
  // Strong phase/tap asymmetry makes [phase*C+c] vs [2*c+phase] observable.
  for (std::size_t s = 0; s < 2; ++s) {
    auto& t = w.stages[s].resample.temporal;
    for (std::size_t out = 0; out < t.out_channels; ++out) t.bias[out] = static_cast<float>(out)*0.031f-0.2f;
  }
  const auto z = input({3,4,1,3}); auto oracle = model::vae_decode(z,w,cfg,scale(3)); ZT_REQUIRE_OK(oracle);
  device::VaeDeviceOptions options; options.conv_slices = 1;
  auto vae = device::Wan22VaeDecoder::create(ctx,w,cfg,z.shape,scale(3),options); ZT_REQUIRE_OK(vae);
  auto whole = vae->decode(z); ZT_REQUIRE_OK(whole); compare(whole->values,oracle->values);
  Gate g;
  { GateHold hold(ctx,g); auto sliced = vae->decode(z); ZT_REQUIRE_OK(sliced); compare(sliced->values,whole->values,0); }
  bool saw_shortcut = false, saw_first = false, saw_one_history = false, saw_two_history = false, saw_shuffle = false;
  for (const auto& d : g.seen) {
    if (d.kind == ZETHUS_OP_ROW_NORM && (d.flags & ZETHUS_ROWNORM_WEIGHT)) {
      ZT_CHECK(d.flags & ZETHUS_ROWNORM_L2_CLAMP);
      ZT_CHECK(!(d.flags & ZETHUS_ROWNORM_RMS));
      ZT_CHECK_NEAR(d.eps,1e-12,0);
    }
    if (d.kind == ZETHUS_OP_CONV) {
      saw_shortcut |= d.kernel[0] == 1 && d.channels_in != d.channels_out;
      if (d.kernel[0] == 3) {
        saw_first |= d.pad_before[0] == 2; saw_one_history |= d.extent[0] == 2 && d.pad_before[0] == 1;
        saw_two_history |= d.extent[0] == 3 && d.pad_before[0] == 0;
      }
    }
    if (d.kind == ZETHUS_OP_DEPTH_TO_SPACE) { saw_shuffle = true; ZT_CHECK_EQ(d.flags,0u); ZT_CHECK_EQ(d.stride[0],2); }
  }
  ZT_CHECK(saw_shortcut && saw_first && saw_one_history && saw_two_history && saw_shuffle);
  // Change all later inputs, then retry the original: each whole call must start
  // Fresh, not carry private normal/Repeat histories from an earlier invocation.
  auto altered = z; for (std::size_t i = 0; i < altered.values.size(); ++i) altered.values[i] += static_cast<float>(i)*0.13f;
  ZT_REQUIRE_OK(vae->decode(altered)); auto again = vae->decode(z); ZT_REQUIRE_OK(again); compare(again->values,whole->values,0);
}

ZT_TEST(wan22_device_vae, zero_near_zero_l2_signed_gamma_and_unclamped_rgb) {
  auto ctx = context(); const model::VaeConfig cfg{2,2,1};
  for (const float tiny : {0.0f,1e-15f,1e-11f}) {
    Fixture f; auto w = f.weights(cfg);
    std::fill(w.input.weight.begin(),w.input.weight.end(),0.0f);
    for (std::size_t c = 0; c < w.input.bias.size(); ++c) w.input.bias[c] = tiny*static_cast<float>(c+1);
    const auto z = input({2,2,1,2}); auto expected = model::vae_decode(z,w,cfg,scale(2)); ZT_REQUIRE_OK(expected);
    auto vae = device::Wan22VaeDecoder::create(ctx,w,cfg,z.shape,scale(2)); ZT_REQUIRE_OK(vae);
    auto out = vae->decode(z); ZT_REQUIRE_OK(out); compare(out->values,expected->values);
  }
  Fixture f; auto w = f.weights(cfg); std::fill(w.head.weight.begin(),w.head.weight.end(),0.0f); w.head.bias = {-2.0f,0.25f,3.0f};
  const auto z = input({2,2,1,2}); auto vae = device::Wan22VaeDecoder::create(ctx,w,cfg,z.shape,scale(2)); ZT_REQUIRE_OK(vae);
  auto out = vae->decode(z); ZT_REQUIRE_OK(out);
  const auto n = out->values.size()/3;
  for (std::size_t c = 0; c < 3; ++c) for (std::size_t r = 0; r < n; ++r) ZT_REQUIRE_EQ(out->values[c*n+r],w.head.bias[c]);
}

ZT_TEST(wan22_device_vae, validation_and_full_preflight_allocate_nothing) {
  auto ctx = context(); const model::VaeConfig cfg{2,2,1}; Fixture f; const auto weights = f.weights(cfg);
  const model::VaeShape shape{2,2,2,3};
  const auto allocations = ctx.allocation_stats().allocations;
  auto bad = weights; bad.stages[1].residuals[0].shortcut.bias.clear();
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,bad,cfg,shape,scale(2)),Errc::InvalidArgument);
  bad = weights; bad.head.weight[0] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,bad,cfg,shape,scale(2)),Errc::Corrupt);
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,{2,0,2,3},scale(2)),Errc::InvalidArgument);
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,{2,2,std::numeric_limits<std::size_t>::max(),3},scale(2)),Errc::LimitExceeded);
  auto s = scale(2); s.inverse_std[0] = 0;
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,s),Errc::InvalidArgument);
  s = scale(2); s.mean[1] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,s),Errc::Corrupt);
  device::VaeDeviceOptions o; o.max_device_bytes = 64;
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,scale(2),o),Errc::LimitExceeded);
  o = {}; o.max_tensor_elements = 128;
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,scale(2),o),Errc::LimitExceeded);
  o = {}; o.attention_query_chunk = 0;
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,scale(2),o),Errc::InvalidArgument);
  o = {}; o.gemm_implementation = "missing_wan_vae_f32_gemm";
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,scale(2),o),Errc::NotFound);
  ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,{3,2,1},shape,scale(2)),Errc::InvalidArgument);
#ifndef ZETHUS_WAN22_HIP_VAE
  for (const auto kind : {ZETHUS_OP_ROW_NORM,ZETHUS_OP_CONV_TRANSPOSE,ZETHUS_OP_DEPTH_TO_SPACE,
                         ZETHUS_OP_SOFTMAX_ROWS,ZETHUS_OP_CONVERT_ROWS,ZETHUS_OP_DIV_ROWS,ZETHUS_OP_FINITE_ROWS}) {
    Env refusal("ZETHUS_MOCK_REFUSE_OPS",std::to_string(kind));
    ZT_CHECK_ERR(device::Wan22VaeDecoder::create(ctx,weights,cfg,shape,scale(2)),Errc::Unsupported);
  }
#endif
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
}

ZT_TEST(wan22_device_vae, cancel_error_retry_preserve_publication_and_drain_before_reuse) {
  auto ctx = context(); const model::VaeConfig cfg{2,2,1}; Fixture f; const auto w = f.weights(cfg);
  const auto z = input({2,3,1,2}); auto vae = device::Wan22VaeDecoder::create(ctx,w,cfg,z.shape,scale(2)); ZT_REQUIRE_OK(vae);
  auto cancelled = vae->decode(z,[]{ return true; }); ZT_CHECK_ERR(cancelled,Errc::Cancelled); ZT_CHECK(!vae->last_output().buffer);
  auto sentinel = vae->decode(z); ZT_REQUIRE_OK(sentinel); const auto ref = vae->last_output();
  const auto bytes = fetch(ctx,ref,sentinel->values.size());
  auto other = z; for (auto& x : other.values) x += 3;
  const auto allocations = ctx.allocation_stats().allocations;
  for (const bool after : {false,true}) {
    for (const std::size_t point : {1u,13u,80u,180u}) {
      Gate gate; gate.refuse_at = point; gate.after = after;
      const auto syncs = ctx.synchronize_count();
      { GateHold hold(ctx,gate); auto failed = vae->decode(other); ZT_CHECK_ERR(failed,after ? Errc::Device : Errc::Cancelled); }
      ZT_CHECK(ctx.synchronize_count() > syncs);
      ZT_CHECK(vae->last_output().buffer == ref.buffer); ZT_CHECK(fetch(ctx,ref,bytes.size()) == bytes);
      auto again = vae->decode(z); ZT_REQUIRE_OK(again); compare(again->values,sentinel->values,0);
      // Publication bank toggles after a successful retry, so refresh the baseline
      // by one more success to return to the original bank address.
      ZT_REQUIRE_OK(vae->decode(z)); ZT_CHECK(vae->last_output().buffer == ref.buffer);
    }
  }
  std::size_t polls = 0;
  auto failed = vae->decode(other,[&]{ return ++polls == 45; }); ZT_CHECK_ERR(failed,Errc::Cancelled);
  ZT_CHECK(fetch(ctx,vae->last_output(),bytes.size()) == bytes);
  auto again = vae->decode(z); ZT_REQUIRE_OK(again); compare(again->values,sentinel->values,0);
  // Last poll (after the final synchronization/download/layout conversion) also
  // belongs to the transaction. Discover the deterministic poll count first.
  polls = 0; ZT_REQUIRE_OK(vae->decode(z,[&]{ ++polls; return false; })); const auto last = polls;
  const auto published_ref = vae->last_output(); polls = 0;
  ZT_CHECK_ERR(vae->decode(other,[&]{ return ++polls == last; }),Errc::Cancelled);
  ZT_CHECK(vae->last_output().buffer == published_ref.buffer);
  ZT_CHECK(fetch(ctx,published_ref,bytes.size()) == bytes);
  ZT_CHECK_ERR(vae->decode(z,[]() -> bool { throw std::runtime_error("cancel throws"); }),Errc::Internal);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
  auto external = upload(ctx,channels_last(other),12);
  const auto device_allocations = ctx.allocation_stats().allocations;
  const auto device_ref = vae->last_output();
  ZT_CHECK_ERR(vae->decode_device({&external,12},[]{ return true; }),Errc::Cancelled);
  Gate device_gate; device_gate.refuse_kind = ZETHUS_OP_SOFTMAX_ROWS; device_gate.after = true;
  { GateHold hold(ctx,device_gate); ZT_CHECK_ERR(vae->decode_device({&external,12}),Errc::Device); }
  ZT_CHECK(vae->last_output().buffer == device_ref.buffer);
  ZT_CHECK(fetch(ctx,device_ref,bytes.size()) == bytes);
  ZT_REQUIRE_OK(vae->decode_device({&external,12}));
  auto other_oracle = model::vae_decode(other,w,cfg,scale(2)); ZT_REQUIRE_OK(other_oracle);
  compare(fetch(ctx,vae->last_output(),bytes.size()),channels_last(*other_oracle));
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,device_allocations);
}

ZT_TEST(wan22_device_vae, host_finite_device_ranges_aliases_and_move_lifetime) {
  auto ctx = context(); const model::VaeConfig cfg{2,2,1}; Fixture f; const auto z = input({2,2,1,3});
  auto vae = device::Wan22VaeDecoder::create(ctx,f.weights(cfg),cfg,z.shape,scale(2)); ZT_REQUIRE_OK(vae);
  auto bad = z; bad.values[0] = std::numeric_limits<float>::quiet_NaN(); ZT_CHECK_ERR(vae->decode(bad),Errc::Corrupt);
  bad = z; bad.values.pop_back(); ZT_CHECK_ERR(vae->decode(bad),Errc::InvalidArgument);
  bad = z; bad.shape.t = 1; ZT_CHECK_ERR(vae->decode(bad),Errc::InvalidArgument);
  auto ext = upload(ctx,channels_last(z),16);
  ZT_CHECK_ERR(vae->decode_device({}),Errc::InvalidArgument);
  ZT_CHECK_ERR(vae->decode_device({&ext,17}),Errc::InvalidArgument);
  ZT_CHECK_ERR(vae->decode_device({&ext,20}),Errc::InvalidArgument);
  auto out = vae->decode(z); ZT_REQUIRE_OK(out);
  ZT_CHECK_ERR(vae->decode_device(vae->last_output()),Errc::InvalidArgument);
  {
    auto arena = host::Arena::create(ctx,z.values.size()*4+64); ZT_REQUIRE_OK(arena);
    auto view = arena->carve(32,z.values.size()*4+16); ZT_REQUIRE_OK(view);
    const auto packed = channels_last(z);
    ZT_REQUIRE_OK(ctx.upload(*view,16,std::as_bytes(std::span<const float>(packed))));
    ZT_REQUIRE_OK(vae->decode_device({&*view,16}));
    compare(fetch(ctx,vae->last_output(),out->values.size()),channels_last(*out));
    ZT_CHECK_ERR(vae->decode_device({&*view,20}),Errc::InvalidArgument);
  }
  const auto allocations = ctx.allocation_stats().allocations;
  auto moved = std::move(*vae); ZT_CHECK(!vae->last_output().buffer);
  ZT_CHECK_ERR(vae->decode(z),Errc::InvalidHandle); auto again = moved.decode(z); ZT_REQUIRE_OK(again); compare(again->values,out->values,0);
  {
    auto destination = device::Wan22VaeDecoder::create(ctx,f.weights(cfg),cfg,z.shape,scale(2)); ZT_REQUIRE_OK(destination);
    const auto waits = ctx.synchronize_count(); *destination = std::move(moved);
    ZT_CHECK(ctx.synchronize_count() > waits); ZT_CHECK(!moved.last_output().buffer);
    ZT_REQUIRE_OK(destination->decode_device({&ext,16}));
  }
  ZT_CHECK(ctx.allocation_stats().allocations > allocations); // Only the second create allocated.
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers,1u); // External input only.
}
