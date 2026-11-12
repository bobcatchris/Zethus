#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "wan22_block_golden.hpp"
#include "zethus/core/wan22_block.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace model = zethus::models::wan22;
namespace device = zethus::wan22;

namespace {
constexpr std::uint32_t D = 256, F = 512, H = 2, C = 3;
model::BlockConfig config() { return {D, F, H, 1e-6f}; }
std::vector<float> gen(std::size_t n, std::int64_t offset) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = static_cast<float>((static_cast<std::int64_t>(i) * 37 + offset * 101) % 200 - 100) / 1000.0f;
  return v;
}
std::vector<float> norm(std::int64_t off) { auto v = gen(D, off); for (auto& x : v) x += 1; return v; }
model::LinearWeights linear(std::uint32_t out, std::uint32_t in, std::int64_t off) {
  return {out, in, gen(std::size_t{out} * in, off), gen(out, off + 1)};
}
model::BlockWeights weights() {
  model::BlockWeights w;
  w.self_q = linear(D, D, 1); w.self_k = linear(D, D, 3); w.self_v = linear(D, D, 5); w.self_o = linear(D, D, 7);
  w.self_norm_q.weight = norm(9); w.self_norm_k.weight = norm(10); w.norm3.weight = norm(11); w.norm3.bias = gen(D, 12);
  w.cross_q = linear(D, D, 13); w.cross_k = linear(D, D, 15); w.cross_v = linear(D, D, 17); w.cross_o = linear(D, D, 19);
  w.cross_norm_q.weight = norm(21); w.cross_norm_k.weight = norm(22);
  w.ffn_up = linear(F, D, 23); w.ffn_down = linear(D, F, 25); w.modulation = gen(6 * D, 27);
  return w;
}
host::Context test_context() {
#ifdef ZETHUS_WAN22_HIP_BLOCK
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, backend)); ZT_REQUIRE_OK(p);
  auto c = p->create_context(); ZT_REQUIRE_OK(c); return std::move(c).value();
}
std::uint64_t token_count(device::BlockGeometry g) { return std::uint64_t{g.frames} * g.height * g.width; }
device::BlockGeometry geometry(const wan22_block_golden::Case& c) { return {c.grid[0], c.grid[1], c.grid[2], C}; }

double relative(std::span<const float> a, std::span<const float> b) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  double e = 0, n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { const double d = static_cast<double>(a[i]) - b[i]; e += d*d; n += static_cast<double>(b[i])*b[i]; }
  return std::sqrt(e / std::max(n, 1e-30));
}
void compare(std::span<const float> a, std::span<const float> b, double tolerance) {
  const auto r = relative(a, b);
  std::printf("  rel_l2 %.9e (limit %.1e)\n", r, tolerance);
  ZT_CHECK_NEAR(r, 0, tolerance);
}
std::vector<std::byte> encode(DType type, std::span<const float> v) {
  std::vector<std::byte> b(v.size() * dtype_size(type));
  if (type == DType::F32) std::memcpy(b.data(), v.data(), b.size());
  else for (std::size_t i = 0; i < v.size(); ++i) { auto x = f32_to_bf16(v[i]); std::memcpy(b.data() + i*2, &x, 2); }
  return b;
}
host::Buffer upload(host::Context& ctx, std::span<const float> v, DType type = DType::F32, std::uint64_t offset = 0) {
  auto b = ctx.allocate(offset + v.size() * dtype_size(type)); ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(ctx.upload(b.value(), offset, encode(type, v))); return std::move(b).value();
}
std::vector<float> fetch(host::Context& ctx, const host::Buffer& b, std::size_t n, DType type = DType::F32, std::uint64_t offset = 0) {
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::byte> bytes(n * dtype_size(type)); ZT_REQUIRE_OK(ctx.download(b, offset, bytes));
  std::vector<float> out(n);
  if (type == DType::F32) std::memcpy(out.data(), bytes.data(), bytes.size());
  else for (std::size_t i = 0; i < n; ++i) { std::uint16_t x; std::memcpy(&x, bytes.data() + i*2, 2); out[i] = bf16_to_f32(x); }
  return out;
}

struct FailGelu : host::OpGate {
  Status before_op(const zethus_op_desc& d) override {
    if (d.kind == ZETHUS_OP_GELU_TANH) return make_error(Errc::Unsupported, "test backend GELU refusal");
    return {};
  }
  Status after_op(const zethus_op_desc&) override { return {}; }
};
}  // namespace

ZT_TEST(wan22_device_block, f32_all_multiframe_goldens_and_chunk_budgets) {
  auto ctx = test_context(); const auto w = weights(); const auto e = gen(6*D, 28), c = gen(C*D, 30);
  for (const auto& golden : wan22_block_golden::cases) {
    const auto g = geometry(golden); const auto t = token_count(g); const auto x = gen(t*D, 29); const auto copy = x;
    std::vector<float> previous;
    for (const auto budget : {H * std::max<std::uint64_t>(t, C), 3 * H * std::max<std::uint64_t>(t, C),
                              std::uint64_t{H} * t * std::max<std::uint64_t>(t, C)}) {
      device::BlockOptions options; options.score_budget_elements = budget;
      auto block = device::Wan22Block::create(ctx, w, config(), g, options); ZT_REQUIRE_OK(block);
      auto out = block->forward(x, e, c); ZT_REQUIRE_OK(out);
      compare(out.value(), golden.output, 1e-4);
      if (!previous.empty()) compare(out.value(), previous, 1e-6);
      previous = out.value();
      ZT_CHECK(x == copy);
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_device_block, bf16_host_backend_multiframe_numerical_evidence_only) {
  auto ctx = test_context(); const auto w = weights(); const auto e = gen(6*D, 28), c = gen(C*D, 30);
  for (const auto& golden : wan22_block_golden::cases) {
    const auto g = geometry(golden); const auto t = token_count(g);
    device::BlockOptions options; options.activation = DType::BF16; options.score_budget_elements = H * std::max<std::uint64_t>(t, C);
    auto block = device::Wan22Block::create(ctx, w, config(), g, options); ZT_REQUIRE_OK(block);
    auto out = block->forward(gen(t*D, 29), e, c); ZT_REQUIRE_OK(out);
    // Eight-bit significand with rounding at projections, RoPE and residuals; NOT the 1e-4 F32 qualification gate.
    compare(out.value(), golden.output, 5e-2);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_device_block, direct_device_offsets_aliasing_and_fixed_scratch) {
  auto ctx = test_context(); const auto& golden = wan22_block_golden::cases[1]; const auto g = geometry(golden);
  const auto x = gen(token_count(g)*D, 29), e = gen(6*D, 28), c = gen(C*D, 30);
  for (const auto type : {DType::F32, DType::BF16}) {
    device::BlockOptions options; options.activation = type; options.score_budget_elements = H * token_count(g);
    auto block = device::Wan22Block::create(ctx, weights(), config(), g, options); ZT_REQUIRE_OK(block);
    auto xb = upload(ctx, x, type, 32), eb = upload(ctx, e, DType::F32, 16), cb = upload(ctx, c, type, 64);
    auto ob = upload(ctx, std::vector<float>(x.size(), 123), type, 48);
    const auto allocations = ctx.allocation_stats().allocations;
    ZT_REQUIRE_OK(block->forward_device({&xb, 32}, {&eb, 16}, {&cb, 64}, {&ob, 48}));
    compare(fetch(ctx, ob, x.size(), type, 48), golden.output, type == DType::F32 ? 1e-4 : 5e-2);
    auto stored = fetch(ctx, xb, x.size(), type, 32);
    if (type == DType::F32) ZT_CHECK(stored == x);
    ZT_REQUIRE_OK(block->forward_device({&xb, 32}, {&eb, 16}, {&cb, 64}, {&xb, 32}));
    compare(fetch(ctx, xb, x.size(), type, 32), golden.output, type == DType::F32 ? 1e-4 : 5e-2);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, 0u);
}

ZT_TEST(wan22_device_block, cancellation_at_every_checkpoint_never_publishes_and_recovers) {
  auto ctx = test_context(); const auto& golden = wan22_block_golden::cases[1]; const auto g = geometry(golden);
  const auto x = gen(token_count(g)*D, 29), e = gen(6*D, 28), c = gen(C*D, 30);
  device::BlockOptions options; options.score_budget_elements = H * token_count(g);
  auto block = device::Wan22Block::create(ctx, weights(), config(), g, options); ZT_REQUIRE_OK(block);
  auto xb = upload(ctx, x), eb = upload(ctx, e), cb = upload(ctx, c), ob = upload(ctx, std::vector<float>(x.size(), 123));
  int asks = 0;
  ZT_REQUIRE_OK(block->forward_device({&xb,0}, {&eb,0}, {&cb,0}, {&ob,0}, [&] { ++asks; return false; }));
  ZT_REQUIRE(asks >= 4);
  const auto allocations = ctx.allocation_stats().allocations;
  for (int stop = 1; stop <= asks; ++stop) {
    ZT_REQUIRE_OK(ctx.upload(ob, 0, encode(DType::F32, std::vector<float>(x.size(), 123))));
    int count = 0;
    const auto s = block->forward_device({&xb,0}, {&eb,0}, {&cb,0}, {&ob,0}, [&] { return ++count == stop; });
    ZT_CHECK_ERR(s, Errc::Cancelled); ZT_CHECK_EQ(count, stop);
    for (const auto v : fetch(ctx, ob, x.size())) ZT_CHECK_EQ(v, 123.0f);
    ZT_CHECK(fetch(ctx, xb, x.size()) == x);
  }
  ZT_REQUIRE_OK(block->forward_device({&xb,0}, {&eb,0}, {&cb,0}, {&ob,0}));
  compare(fetch(ctx, ob, x.size()), golden.output, 1e-4);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  std::printf("  cancelled/recovered at all %d checkpoints\n", asks);
}

ZT_TEST(wan22_device_block, validates_all_geometry_and_weights_before_allocation) {
  auto ctx = test_context(); const auto original = weights(); const device::BlockGeometry g{2,2,2,C};
  const auto before = ctx.allocation_stats().allocations;
  for (int bad = 0; bad < 12; ++bad) {
    auto w = original; auto cfg = config(); auto grid = g; device::BlockOptions o;
    switch (bad) {
      case 0: cfg.num_heads = 0; break;
      case 1: cfg.dim = 255; break;
      case 2: cfg.ffn_dim = std::numeric_limits<std::uint32_t>::max(); break;
      case 3: cfg.eps = std::numeric_limits<float>::quiet_NaN(); break;
      case 4: grid.frames = 0; break;
      case 5: grid.frames = grid.height = grid.width = std::numeric_limits<std::uint32_t>::max(); break;
      case 6: grid.context_tokens = std::numeric_limits<std::uint32_t>::max(); break;
      case 7: o.activation = DType::F16; break;
      case 8: o.score_budget_elements = 15; break;
      case 9: o.score_budget_elements = 0x80000000ull; break;
      case 10: w.ffn_down.weight.pop_back(); break;
      case 11: w.cross_norm_k.bias = {0}; break;
    }
    auto block = device::Wan22Block::create(ctx, w, cfg, grid, o); ZT_CHECK_ERR(block, Errc::InvalidArgument);
  }
  for (int i = 0; i < 7; ++i) {
    auto w = original;
    switch (i) {
      case 0: w.self_norm_q.weight.pop_back(); break;
      case 1: w.self_norm_k.weight.pop_back(); break;
      case 2: w.norm3.weight.pop_back(); break;
      case 3: w.norm3.bias.pop_back(); break;
      case 4: w.cross_norm_q.weight.pop_back(); break;
      case 5: w.cross_norm_k.weight.pop_back(); break;
      case 6: w.modulation.pop_back(); break;
    }
    auto block = device::Wan22Block::create(ctx, w, config(), g); ZT_CHECK_ERR(block, Errc::InvalidArgument);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
}

ZT_TEST(wan22_device_block, malformed_host_and_device_extents_do_not_allocate_or_publish) {
  auto ctx = test_context(); const auto g = geometry(wan22_block_golden::cases[0]);
  auto block = device::Wan22Block::create(ctx, weights(), config(), g); ZT_REQUIRE_OK(block);
  const auto x = gen(4*D,29), e = gen(6*D,28), c = gen(C*D,30);
  const auto before = ctx.allocation_stats().allocations;
  ZT_CHECK_ERR(block->forward(std::span(x).first(x.size()-1), e, c), Errc::InvalidArgument);
  ZT_CHECK_ERR(block->forward(x, std::span(e).first(D), c), Errc::InvalidArgument);
  ZT_CHECK_ERR(block->forward(x, e, std::span(c).first(D)), Errc::InvalidArgument);
  ZT_CHECK_ERR(block->forward(x, e, c, [] { return true; }), Errc::Cancelled);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, before);
  auto xb = upload(ctx,x), eb = upload(ctx,e), cb = upload(ctx,c), ob = upload(ctx,std::vector<float>(x.size(),123));
  for (int bad = 0; bad < 6; ++bad) {
    host::BufferRef xr{&xb,0}, er{&eb,0}, cr{&cb,0}, out{&ob,0};
    switch (bad) {
      case 0: xr.buffer = nullptr; break;
      case 1: xr.offset_bytes = 1; break;
      case 2: er.offset_bytes = 4; break;
      case 3: cr.offset_bytes = std::numeric_limits<std::uint64_t>::max()-3; break;
      case 4: out.offset_bytes = 4; break;
      case 5: er.buffer = &cb; break;  // context storage is too small for the shared time table
    }
    ZT_CHECK_ERR(block->forward_device(xr,er,cr,out), Errc::InvalidArgument);
    for (const auto v : fetch(ctx,ob,x.size())) ZT_CHECK_EQ(v,123.0f);
  }
}

ZT_TEST(wan22_device_block, refill_reuses_allocations_and_rejects_entire_invalid_set) {
  auto ctx = test_context(); const auto g = geometry(wan22_block_golden::cases[1]);
  const auto x = gen(token_count(g)*D,29), e = gen(6*D,28), c = gen(C*D,30);
  auto w = weights(); auto block = device::Wan22Block::create(ctx,w,config(),g); ZT_REQUIRE_OK(block);
  auto initial = block->forward(x,e,c); ZT_REQUIRE_OK(initial);
  auto bad = w; bad.ffn_down.bias.pop_back();
  const auto allocations = ctx.allocation_stats().allocations;
  ZT_CHECK_ERR(block->refill(bad), Errc::InvalidArgument);
  bad = w; bad.self_q.bias.clear(); ZT_CHECK_ERR(block->refill(bad), Errc::InvalidArgument);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  auto unchanged = block->forward(x,e,c); ZT_REQUIRE_OK(unchanged); ZT_CHECK(unchanged.value() == initial.value());
  for (auto& v : w.ffn_down.bias) v += 0.25f;
  w.cross_norm_q.weight[17] *= 1.5f; w.modulation[2*D + 9] = -0.7f;
  const auto allocated = ctx.allocation_stats().allocations;
  ZT_REQUIRE_OK(block->refill(w)); ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocated);
  auto actual = block->forward(x,e,c); ZT_REQUIRE_OK(actual);
  std::vector<float> oracle(x.size());
  ZT_REQUIRE_OK(model::block_forward(w,config(),x.data(),e.data(),c.data(),C,g.frames,g.height,g.width,oracle.data()));
  compare(actual.value(),oracle,1e-4); ZT_CHECK(relative(actual.value(),initial.value()) > 1e-3);
}

ZT_TEST(wan22_device_block, bf16_refill_matches_a_fresh_block_bit_for_bit) {
  auto ctx = test_context(); const auto g = geometry(wan22_block_golden::cases[2]);
  const auto x = gen(token_count(g)*D,29), e = gen(6*D,28), c = gen(C*D,30);
  auto w = weights(); device::BlockOptions o; o.activation = DType::BF16;
  auto block = device::Wan22Block::create(ctx,w,config(),g,o); ZT_REQUIRE_OK(block);
  w.self_q.weight[75] += 0.5f; w.cross_v.bias[21] -= 0.1f; w.norm3.bias[127] = 0.3f; w.modulation[5*D+9] = -0.7f;
  const auto allocated = ctx.allocation_stats().allocations;
  ZT_REQUIRE_OK(block->refill(w)); ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocated);
  auto actual = block->forward(x,e,c); ZT_REQUIRE_OK(actual);
  auto fresh = device::Wan22Block::create(ctx,w,config(),g,o); ZT_REQUIRE_OK(fresh);
  auto expected = fresh->forward(x,e,c); ZT_REQUIRE_OK(expected);
  ZT_CHECK(actual.value() == expected.value());
}

ZT_TEST(wan22_device_block, non_power_of_two_full_dim_long_context_and_unbiased_layers) {
  auto ctx = test_context(); const device::BlockGeometry g{2,2,1,17};
  const model::BlockConfig cfg{384,640,3,3e-5f}; auto w = weights();
  std::array<model::LinearWeights*,10> ls = {&w.self_q,&w.self_k,&w.self_v,&w.self_o,&w.cross_q,&w.cross_k,&w.cross_v,&w.cross_o,
                                           &w.ffn_up,&w.ffn_down};
  for (std::size_t i = 0; i < ls.size(); ++i) {
    const auto out = i == 8 ? cfg.ffn_dim : cfg.dim, in = i == 9 ? cfg.ffn_dim : cfg.dim;
    *ls[i] = linear(out,in,static_cast<std::int64_t>(i)*2+1);
    ls[i]->bias.clear();
  }
  for (auto* n : {&w.self_norm_q,&w.self_norm_k,&w.norm3,&w.cross_norm_q,&w.cross_norm_k}) {
    n->weight = gen(cfg.dim,9); for (auto& v : n->weight) v += 1;
  }
  w.norm3.bias = gen(cfg.dim,12); w.modulation = gen(6*cfg.dim,27);
  const auto x = gen(token_count(g)*cfg.dim,29), e = gen(6*cfg.dim,28), c = gen(std::size_t{g.context_tokens}*cfg.dim,30);
  device::BlockOptions o; o.score_budget_elements = std::uint64_t{cfg.num_heads} * g.context_tokens;
  auto block = device::Wan22Block::create(ctx,w,cfg,g,o); ZT_REQUIRE_OK(block);
  auto actual = block->forward(x,e,c); ZT_REQUIRE_OK(actual);
  std::vector<float> oracle(x.size());
  ZT_REQUIRE_OK(model::block_forward(w,cfg,x.data(),e.data(),c.data(),g.context_tokens,g.frames,g.height,g.width,oracle.data()));
  compare(actual.value(),oracle,1e-4);
  // Move ownership; the moved-from object fails cleanly and all buffers retain their lifetime.
  auto moved = std::move(block).value();
  ZT_CHECK_ERR(block->forward(x,e,c),Errc::InvalidArgument);
  actual = moved.forward(x,e,c); ZT_REQUIRE_OK(actual); compare(actual.value(),oracle,1e-4);
}

ZT_TEST(wan22_device_block, unsupported_operation_returns_error_without_host_fallback) {
  auto ctx = test_context(); const auto g = geometry(wan22_block_golden::cases[0]);
  auto block = device::Wan22Block::create(ctx,weights(),config(),g); ZT_REQUIRE_OK(block);
  const auto x = gen(4*D,29); auto xb = upload(ctx,x), eb = upload(ctx,gen(6*D,28)), cb = upload(ctx,gen(C*D,30));
  auto ob = upload(ctx,std::vector<float>(x.size(),123)); FailGelu gate; auto* previous = ctx.set_op_gate(&gate);
  const auto s = block->forward_device({&xb,0},{&eb,0},{&cb,0},{&ob,0}); ctx.set_op_gate(previous);
  ZT_CHECK_ERR_MSG(s,Errc::Unsupported,"test backend GELU refusal");
  for (const auto v : fetch(ctx,ob,x.size())) ZT_CHECK_EQ(v,123.0f);
  ZT_REQUIRE_OK(block->forward_device({&xb,0},{&eb,0},{&cb,0},{&ob,0}));
  compare(fetch(ctx,ob,x.size()),wan22_block_golden::cases[0].output,1e-4);
}

ZT_TEST(wan22_device_block, ungated_cross_attention_and_raw_residual_gates) {
  auto ctx = test_context(); const device::BlockGeometry g{3,1,2,C}; auto w = weights();
  auto e = gen(6*D,28); const auto x = gen(token_count(g)*D,29), c = gen(C*D,30);
  // Zero self/FFN gates cancel those branches completely, even with nonzero projected biases.
  for (std::size_t d = 0; d < D; ++d) { e[2*D+d] = -w.modulation[2*D+d]; e[5*D+d] = -w.modulation[5*D+d]; }
  auto block = device::Wan22Block::create(ctx,w,config(),g); ZT_REQUIRE_OK(block);
  auto out = block->forward(x,e,c); ZT_REQUIRE_OK(out);
  std::vector<float> oracle(x.size());
  ZT_REQUIRE_OK(model::block_forward(w,config(),x.data(),e.data(),c.data(),C,g.frames,g.height,g.width,oracle.data()));
  compare(out.value(),oracle,1e-4); ZT_CHECK(relative(out.value(),x) > 1e-2);
  // Negative gates are multipliers, not sigmoid logits; shared e applies to first and later frames alike.
  for (std::size_t d = 0; d < D; ++d) { e[2*D+d] = -0.25f-w.modulation[2*D+d]; e[5*D+d] = -0.5f-w.modulation[5*D+d]; }
  out = block->forward(x,e,c); ZT_REQUIRE_OK(out);
  ZT_REQUIRE_OK(model::block_forward(w,config(),x.data(),e.data(),c.data(),C,g.frames,g.height,g.width,oracle.data()));
  compare(out.value(),oracle,1e-4);
}
