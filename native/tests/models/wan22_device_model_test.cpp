#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "wan22_model_golden.hpp"
#include "zethus/core/wan22_model.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
namespace device = zethus::wan22;

namespace {
#ifdef ZETHUS_WAN22_HIP_MODEL
[[maybe_unused]] const bool hip_lease_marker = (zt::require_gpu_lease(), true);
#endif
constexpr std::uint32_t D = 256, F = 512;
std::vector<float> gen(std::size_t size, std::int64_t offset) {
  std::vector<float> v(size);
  for (std::size_t i = 0; i < size; ++i)
    v[i] = static_cast<float>((static_cast<std::int64_t>(i) * 37 + offset * 101) % 200 - 100) / 1000.0f;
  return v;
}
std::vector<float> norm(std::int64_t off) {
  auto v = gen(D, off); for (auto& x : v) x += 1; return v;
}
wan::LinearWeights lin(std::uint32_t out, std::uint32_t in, std::int64_t off) {
  return {out, in, gen(std::size_t{out} * in, off), gen(out, off + 1)};
}
wan::BlockWeights block_weights() {
  wan::BlockWeights w;
  w.self_q = lin(D,D,1); w.self_k = lin(D,D,3); w.self_v = lin(D,D,5); w.self_o = lin(D,D,7);
  w.self_norm_q.weight = norm(9); w.self_norm_k.weight = norm(10); w.norm3.weight = norm(11); w.norm3.bias = gen(D,12);
  w.cross_q = lin(D,D,13); w.cross_k = lin(D,D,15); w.cross_v = lin(D,D,17); w.cross_o = lin(D,D,19);
  w.cross_norm_q.weight = norm(21); w.cross_norm_k.weight = norm(22);
  w.ffn_up = lin(F,D,23); w.ffn_down = lin(D,F,25); w.modulation = gen(D*6,27);
  return w;
}
wan::ModelWeights model_weights() {
  wan::ModelWeights w;
  w.patch = lin(D,144,31); w.time_in = lin(D,8,33); w.time_out = lin(D,D,35);
  w.time_projection = lin(D*6,D,37); w.text_in = lin(D,8,39); w.text_out = lin(D,D,41);
  w.head = lin(64,D,43); w.head_modulation = gen(D*2,45);
  return w;
}
wan::ModelConfig config() { return {{D,F,2,1e-6f},8,8,5,2}; }
wan::ModelGrid grid(const wan22_model_golden::Case& c) { return {c.grid[0],c.grid[1],c.grid[2]}; }
std::size_t pixels(wan::ModelGrid g) { return std::size_t{g.frames} * g.height * g.width; }
host::Context test_context() {
#ifdef ZETHUS_WAN22_HIP_MODEL
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR,backend)); ZT_REQUIRE_OK(p);
  auto c = p->create_context(); ZT_REQUIRE_OK(c); return std::move(c).value();
}
host::Buffer upload(host::Context& ctx, std::span<const float> v, std::uint64_t offset = 0) {
  auto b = ctx.allocate(std::max<std::uint64_t>(offset + v.size_bytes(),16)); ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(ctx.upload(b.value(),offset,std::as_bytes(v))); return std::move(b).value();
}
std::vector<float> fetch(host::Context& ctx, host::BufferRef ref, std::size_t n) {
  ZT_REQUIRE_OK(ctx.synchronize()); std::vector<float> out(n);
  ZT_REQUIRE_OK(ctx.download(*ref.buffer,ref.offset_bytes,std::as_writable_bytes(std::span(out)))); return out;
}
void compare(std::span<const float> actual, std::span<const float> expected, double tolerance = 1e-4) {
  ZT_REQUIRE_EQ(actual.size(),expected.size());
  double error = 0, reference = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ZT_REQUIRE(std::isfinite(actual[i]));
    const double delta = static_cast<double>(actual[i])-expected[i]; error += delta*delta;
    reference += static_cast<double>(expected[i])*expected[i];
  }
  const double relative = std::sqrt(error/std::max(reference,1e-30));
  std::printf("  rel_l2 %.9e (limit %.1e)\n",relative,tolerance);
  ZT_CHECK_NEAR(relative,0,tolerance);
}
std::vector<float> packed(std::span<const float> input, wan::ModelGrid g) {
  std::vector<float> out(input.size());
  for (std::uint32_t f = 0; f < g.frames; ++f)
    for (std::uint32_t y = 0; y < g.height/2; ++y)
      for (std::uint32_t x = 0; x < g.width/2; ++x)
        for (std::uint32_t c = 0; c < 36; ++c)
          for (std::uint32_t dy = 0; dy < 2; ++dy)
            for (std::uint32_t dx = 0; dx < 2; ++dx) {
              const auto row = (std::size_t{f}*(g.height/2)+y)*(g.width/2)+x;
              const auto source = ((std::size_t{c}*g.frames+f)*g.height+2*y+dy)*g.width+2*x+dx;
              out[row*144+c*4+dy*2+dx] = input[source];
            }
  return out;
}
std::vector<float> padded(std::span<const float> text, wan::ModelConfig c = config()) {
  std::vector<float> out(std::size_t{c.text_tokens}*c.text_dim,0);
  std::copy(text.begin(),text.end(),out.begin()); return out;
}
std::vector<float> output_patches(std::span<const float> latent, wan::ModelGrid g) {
  std::vector<float> out(latent.size());
  for (std::uint32_t f = 0; f < g.frames; ++f)
    for (std::uint32_t y = 0; y < g.height/2; ++y)
      for (std::uint32_t x = 0; x < g.width/2; ++x)
        for (std::uint32_t dy = 0; dy < 2; ++dy)
          for (std::uint32_t dx = 0; dx < 2; ++dx)
            for (std::uint32_t c = 0; c < 16; ++c) {
              const auto row = (std::size_t{f}*(g.height/2)+y)*(g.width/2)+x;
              const auto source = ((std::size_t{c}*g.frames+f)*g.height+2*y+dy)*g.width+2*x+dx;
              out[row*64+(dy*2+dx)*16+c] = latent[source];
            }
  return out;
}
device::BlockOptions options(wan::ModelGrid g) {
  device::BlockOptions o; o.score_budget_elements = 2*std::max<std::uint64_t>(pixels(g)/4,5); return o;
}
device::ModelDeviceBlockFn blocks(host::Context& ctx, wan::ModelGrid g, DType act = DType::F32) {
  auto owned = std::make_shared<std::vector<device::Wan22Block>>();
  auto o = options(g);
  o.activation = act;
  for (std::uint32_t i = 0; i < config().blocks; ++i) {
    auto b = device::Wan22Block::create(ctx,block_weights(),config().block,
                                       {g.frames,g.height/2,g.width/2,5},o); ZT_REQUIRE_OK(b);
    owned->push_back(std::move(b).value());
  }
  return [owned,g](std::uint32_t index, const wan::ModelGrid& p, auto x, auto e, auto c, auto out, const auto& cancel) -> Status {
    ZT_REQUIRE(index < owned->size()); ZT_CHECK_EQ(p.frames,g.frames);
    ZT_CHECK_EQ(p.height,g.height/2); ZT_CHECK_EQ(p.width,g.width/2);
    return (*owned)[index].forward_device(x,e,c,out,cancel);
  };
}
void sentinel(host::Context& ctx, host::BufferRef out, std::size_t n) {
  for (const auto v : fetch(ctx,out,n)) ZT_CHECK_EQ(v,123.0f);
}
struct Refusal : host::OpGate {
  zethus_op_kind kind;
  Errc error;
  bool after;
  Refusal(zethus_op_kind k, Errc e, bool a = false) : kind(k),error(e),after(a) {}
  Status before_op(const zethus_op_desc& d) override {
    if (!after && d.kind == kind) return make_error(error,"injected device operation refusal"); return {};
  }
  Status after_op(const zethus_op_desc& d) override {
    if (after && d.kind == kind) return make_error(error,"injected device operation refusal"); return {};
  }
};
}

ZT_TEST(wan22_device_model, complete_f32_model_matches_three_independent_cpu_torch_goldens) {
  auto ctx = test_context();
  for (const auto& golden : wan22_model_golden::cases) {
    const auto g = grid(golden); const auto input = gen(36*pixels(g),47), text = gen(24,48);
    auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,blocks(ctx,g),options(g)); ZT_REQUIRE_OK(m);
    const auto allocations = ctx.allocation_stats().allocations;
    auto out = m->forward(input,text,golden.timestep); ZT_REQUIRE_OK(out); compare(*out,golden.output);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
    out = m->forward(input,text,golden.timestep); ZT_REQUIRE_OK(out); compare(*out,golden.output);
    ZT_REQUIRE_OK(m->forward(input,gen(40,49),golden.timestep));
    out = m->forward(input,text,golden.timestep); ZT_REQUIRE_OK(out); compare(*out,golden.output);
    ZT_REQUIRE_OK(m->forward(input,{},golden.timestep));
    out = m->forward(input,text,golden.timestep); ZT_REQUIRE_OK(out); compare(*out,golden.output);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
    ZT_CHECK(input == gen(36*pixels(g),47)); ZT_CHECK(text == gen(24,48));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers,0u);
}

ZT_TEST(wan22_device_model, direct_patches_offsets_aliasing_and_fixed_allocations) {
  auto ctx = test_context();
  for (const auto& golden : wan22_model_golden::cases) {
    const auto g = grid(golden); const auto input = packed(gen(36*pixels(g),47),g), text = padded(gen(24,48));
    const auto expected = output_patches(golden.output,g);
    auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,blocks(ctx,g),options(g)); ZT_REQUIRE_OK(m);
    auto xb = upload(ctx,input,32), cb = upload(ctx,text,16), ob = upload(ctx,std::vector<float>(expected.size(),123),48);
    const auto allocations = ctx.allocation_stats().allocations;
    for (int repeat = 0; repeat < 3; ++repeat) {
      ZT_REQUIRE_OK(m->forward_device({&xb,32},{&cb,16},golden.timestep,{&ob,48}));
      compare(fetch(ctx,{&ob,48},expected.size()),expected);
      ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
    }
    ZT_CHECK(fetch(ctx,{&xb,32},input.size()) == input); ZT_CHECK(fetch(ctx,{&cb,16},text.size()) == text);
    ZT_REQUIRE_OK(m->forward_device({&xb,32},{&cb,16},golden.timestep,{&xb,32}));
    compare(fetch(ctx,{&xb,32},expected.size()),expected);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes,0u);
}

ZT_TEST(wan22_device_model, raw_zero_padding_is_projected_and_shared_time_is_exact) {
  auto ctx = test_context(); const auto& golden = wan22_model_golden::cases[1]; const auto g = grid(golden);
  auto run_block = blocks(ctx,g); std::uint32_t calls = 0;
  device::ModelDeviceBlockFn inspect = [&](std::uint32_t index, const auto& p, auto x, auto e, auto c, auto out, const auto& cancel) -> Status {
    ZT_CHECK_EQ(index,calls++);
    if (index == 0) {
      const auto time = fetch(ctx,e,6*D), context = fetch(ctx,c,5*D);
      compare(time,golden.modulation,1e-5); compare(context,golden.context,1e-5);
      ZT_CHECK(std::any_of(context.begin()+3*D,context.end(),[](float v) { return v != 0; }));
      for (std::size_t i = 0; i < D; ++i) ZT_CHECK_EQ(context[3*D+i],context[4*D+i]);
    }
    return run_block(index,p,x,e,c,out,cancel);
  };
  auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,inspect,options(g)); ZT_REQUIRE_OK(m);
  auto out = m->forward(gen(36*pixels(g),47),gen(24,48),golden.timestep); ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(calls,2u); compare(*out,golden.output);
  calls = 0;
  auto full = padded(gen(24,48));
  auto again = m->forward(gen(36*pixels(g),47),full,golden.timestep); ZT_REQUIRE_OK(again);
  ZT_CHECK(*out == *again);
}

ZT_TEST(wan22_device_model, layout_pack_and_unpatchify_are_exact) {
  auto ctx = test_context(); const wan::ModelGrid g{2,2,4}; auto cfg = config(); cfg.blocks = 1;
  auto w = model_weights(); std::fill(w.patch.weight.begin(),w.patch.weight.end(),0.0f);
  std::fill(w.patch.bias.begin(),w.patch.bias.end(),0.0f);
  for (std::size_t i = 0; i < 144; ++i) w.patch.weight[i*144+i] = 1;
  std::fill(w.head.weight.begin(),w.head.weight.end(),0.0f);
  for (std::size_t i = 0; i < 64; ++i) w.head.bias[i] = static_cast<float>(i);
  std::vector<float> input(36*pixels(g));
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i);
  device::ModelDeviceBlockFn inspect = [&](std::uint32_t, const auto&, auto x, auto, auto, auto out, const auto&) -> Status {
    const auto hidden = fetch(ctx,x,pixels(g)/4*D);
    for (std::uint32_t f = 0; f < g.frames; ++f)
      for (std::uint32_t xcol = 0; xcol < 2; ++xcol)
        for (std::uint32_t c = 0; c < 36; ++c)
          for (std::uint32_t dy = 0; dy < 2; ++dy)
            for (std::uint32_t dx = 0; dx < 2; ++dx) {
              const auto source = ((std::size_t{c}*2+f)*2+dy)*4+2*xcol+dx;
              ZT_CHECK_EQ(hidden[(f*2+xcol)*D+c*4+dy*2+dx],input[source]);
            }
    auto d = host::make_op_desc(); d.kind = ZETHUS_OP_CONVERT_ROWS; d.dtype = d.aux_dtype = ZETHUS_DTYPE_F32;
    d.rows = static_cast<std::int64_t>(pixels(g)/4); d.cols = D; const std::array refs{x,out};
    return ctx.op(d,refs);
  };
  auto m = device::Wan22Model::create(ctx,w,cfg,g,inspect); ZT_REQUIRE_OK(m);
  auto out = m->forward(input,{},0); ZT_REQUIRE_OK(out);
  for (std::uint32_t c = 0; c < 16; ++c)
    for (std::uint32_t f = 0; f < 2; ++f)
      for (std::uint32_t y = 0; y < 2; ++y)
        for (std::uint32_t x = 0; x < 4; ++x)
          ZT_CHECK_EQ((*out)[((c*2+f)*2+y)*4+x],static_cast<float>((y*2+x%2)*16+c));
}

ZT_TEST(wan22_device_model, cancellation_at_every_model_and_block_checkpoint_preserves_output_and_retries) {
  auto ctx = test_context(); const auto& golden = wan22_model_golden::cases[1]; const auto g = grid(golden);
  auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,blocks(ctx,g),options(g)); ZT_REQUIRE_OK(m);
  const auto x = packed(gen(36*pixels(g),47),g), c = padded(gen(24,48)), expected = output_patches(golden.output,g);
  auto xb = upload(ctx,x), cb = upload(ctx,c), ob = upload(ctx,std::vector<float>(expected.size(),123));
  int polls = 0;
  ZT_REQUIRE_OK(m->forward_device({&xb,0},{&cb,0},golden.timestep,{&ob,0},[&] { ++polls; return false; }));
  ZT_REQUIRE(polls > 20); const auto allocations = ctx.allocation_stats().allocations;
  for (int stop = 1; stop <= polls; ++stop) {
    ZT_REQUIRE_OK(ctx.synchronize()); const std::vector<float> values(expected.size(),123);
    ZT_REQUIRE_OK(ctx.upload(ob,0,std::as_bytes(std::span(values)))); int count = 0;
    ZT_CHECK_ERR(m->forward_device({&xb,0},{&cb,0},golden.timestep,{&ob,0},[&] { return ++count == stop; }),Errc::Cancelled);
    ZT_CHECK_EQ(count,stop); sentinel(ctx,{&ob,0},expected.size());
    ZT_CHECK(fetch(ctx,{&xb,0},x.size()) == x); ZT_CHECK(fetch(ctx,{&cb,0},c.size()) == c);
    ZT_REQUIRE_OK(m->forward_device({&xb,0},{&cb,0},golden.timestep,{&ob,0}));
    compare(fetch(ctx,{&ob,0},expected.size()),expected);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
  std::printf("  cancelled and retried all %d device checkpoints\n",polls);
  auto input = gen(36*pixels(g),47), text = gen(24,48); int host_polls = 0;
  ZT_REQUIRE_OK(m->forward(input,text,golden.timestep,[&] { ++host_polls; return false; }));
  for (int stop = 1; stop <= host_polls; ++stop) {
    int count = 0;
    ZT_CHECK_ERR(m->forward(input,text,golden.timestep,[&] { return ++count == stop; }),Errc::Cancelled);
  }
  auto retry = m->forward(input,text,golden.timestep); ZT_REQUIRE_OK(retry); compare(*retry,golden.output);
  ZT_CHECK(input == gen(36*pixels(g),47)); ZT_CHECK(text == gen(24,48));
  std::printf("  cancelled all %d host convenience checkpoints\n",host_polls);
}

ZT_TEST(wan22_device_model, invalid_configuration_grid_and_every_global_weight_are_refused_before_allocation) {
  auto ctx = test_context(); const auto original = model_weights(); const wan::ModelGrid g{1,4,4};
  auto callback = blocks(ctx,g); const auto allocations = ctx.allocation_stats().allocations;
  for (int bad = 0; bad < 23; ++bad) {
    auto cfg = config(); auto shape = g; auto o = options(g);
    switch (bad) {
      case 0: cfg.block.dim = 0; break;
      case 1: cfg.block.dim = 5248; break;
      case 2: cfg.block.dim = 255; break;
      case 3: cfg.block.num_heads = 0; break;
      case 4: cfg.block.num_heads = 4; break;
      case 5: cfg.block.ffn_dim = 0; break;
      case 6: cfg.block.ffn_dim = 13825; break;
      case 7: cfg.block.eps = 0; break;
      case 8: cfg.block.eps = std::numeric_limits<float>::quiet_NaN(); break;
      case 9: cfg.blocks = 0; break;
      case 10: cfg.blocks = 41; break;
      case 11: cfg.text_dim = 0; break;
      case 12: cfg.text_dim = 4097; break;
      case 13: cfg.text_tokens = 0; break;
      case 14: cfg.text_tokens = 513; break;
      case 15: cfg.frequency_dim = 0; break;
      case 16: cfg.frequency_dim = 7; break;
      case 17: cfg.frequency_dim = 258; break;
      case 18: shape.frames = 0; break;
      case 19: shape.height = 3; break;
      case 20: shape.width = 1; break;
      case 21: shape = {0xffffffffu,0xfffffffeu,0xfffffffeu}; break;
      case 22: shape = {2000000,4,4}; break;
    }
    ZT_CHECK_ERR(device::Wan22Model::create(ctx,original,cfg,shape,callback,o),Errc::InvalidArgument);
  }
  for (int bad = 0; bad < 4; ++bad) {
    auto o = options(g);
    switch (bad) {
      case 0: o.activation = DType::F16; break;
      case 1: o.score_budget_elements = 0; break;
      case 2: o.score_budget_elements = 9; break;
      case 3: o.score_budget_elements = 0x80000000ull; break;
    }
    ZT_CHECK_ERR(device::Wan22Model::create(ctx,original,config(),g,callback,o),Errc::InvalidArgument);
  }
  for (std::size_t layer = 0; layer < 7; ++layer) {
    for (int bad = 0; bad < 6; ++bad) {
      auto w = original;
      const std::array ls{&w.patch,&w.time_in,&w.time_out,&w.time_projection,&w.text_in,&w.text_out,&w.head};
      auto& l = *ls[layer];
      switch (bad) {
        case 0: ++l.out; break;
        case 1: ++l.in; break;
        case 2: l.weight.pop_back(); break;
        case 3: l.bias.clear(); break;
        case 4: l.weight[0] = std::numeric_limits<float>::infinity(); break;
        case 5: l.bias[0] = std::numeric_limits<float>::quiet_NaN(); break;
      }
      ZT_CHECK_ERR(device::Wan22Model::create(ctx,w,config(),g,callback),Errc::InvalidArgument);
    }
  }
  auto w = original; w.head_modulation.pop_back();
  ZT_CHECK_ERR(device::Wan22Model::create(ctx,w,config(),g,callback),Errc::InvalidArgument);
  w = original; w.head_modulation[0] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(device::Wan22Model::create(ctx,w,config(),g,callback),Errc::InvalidArgument);
  ZT_CHECK_ERR(device::Wan22Model::create(ctx,original,config(),g,{}),Errc::InvalidArgument);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
}

ZT_TEST(wan22_device_model, malformed_host_and_device_inputs_never_publish_or_allocate) {
  auto ctx = test_context(); const wan::ModelGrid g{1,4,4};
  auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,blocks(ctx,g)); ZT_REQUIRE_OK(m);
  auto input = gen(36*pixels(g),47), text = gen(24,48); const auto allocations = ctx.allocation_stats().allocations;
  ZT_CHECK_ERR(m->forward(std::span(input).first(input.size()-1),text,0),Errc::InvalidArgument);
  for (const auto n : {7,41}) ZT_CHECK_ERR(m->forward(input,gen(n,48),0),Errc::InvalidArgument);
  for (const std::int64_t t : {-1,1001}) ZT_CHECK_ERR(m->forward(input,text,t),Errc::InvalidArgument);
  input[0] = std::numeric_limits<float>::infinity(); ZT_CHECK_ERR(m->forward(input,text,0),Errc::InvalidArgument);
  input = gen(36*pixels(g),47); text[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(m->forward(input,text,0),Errc::InvalidArgument);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
  auto xb = upload(ctx,packed(input,g)), cb = upload(ctx,padded(gen(24,48))), ob = upload(ctx,std::vector<float>(16*pixels(g),123));
  host::Buffer freed = upload(ctx,std::vector<float>(4,0)); ZT_REQUIRE_OK(freed.free());
  const auto before = ctx.allocation_stats().allocations;
  for (int bad = 0; bad < 10; ++bad) {
    host::BufferRef x{&xb,0}, c{&cb,0}, out{&ob,0}; std::int64_t t = 0;
    switch (bad) {
      case 0: x.buffer = nullptr; break;
      case 1: x.offset_bytes = 1; break;
      case 2: x.offset_bytes = 4; break;
      case 3: c.offset_bytes = 4; break;
      case 4: c.offset_bytes = 0xfffffffffffffffcull; break;
      case 5: out.offset_bytes = 4; break;
      case 6: out.buffer = &freed; break;
      case 7: c.buffer = &freed; break;
      case 8: t = -1; break;
      case 9: t = 1001; break;
    }
    ZT_CHECK_ERR(m->forward_device(x,c,t,out),Errc::InvalidArgument); sentinel(ctx,{&ob,0},16*pixels(g));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,before);
}

ZT_TEST(wan22_device_model, callback_device_error_refuses_output_and_can_retry) {
  auto ctx = test_context(); const auto& golden = wan22_model_golden::cases[0]; const auto g = grid(golden);
  auto run_block = blocks(ctx,g); bool refuse = true;
  device::ModelDeviceBlockFn callback = [&](std::uint32_t index, const auto& p, auto x, auto e, auto c, auto out, const auto& cancel) -> Status {
    if (refuse && index == 1) return make_error(Errc::Device,"injected streamed block failure");
    return run_block(index,p,x,e,c,out,cancel);
  };
  auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,callback); ZT_REQUIRE_OK(m);
  auto xb = upload(ctx,packed(gen(36*pixels(g),47),g)), cb = upload(ctx,padded(gen(24,48)));
  auto ob = upload(ctx,std::vector<float>(16*pixels(g),123));
  ZT_CHECK_ERR_MSG(m->forward_device({&xb,0},{&cb,0},0,{&ob,0}),Errc::Device,"streamed block failure");
  sentinel(ctx,{&ob,0},16*pixels(g)); refuse = false;
  ZT_REQUIRE_OK(m->forward_device({&xb,0},{&cb,0},0,{&ob,0}));
  compare(fetch(ctx,{&ob,0},16*pixels(g)),output_patches(golden.output,g));
}

ZT_TEST(wan22_device_model, unsupported_operations_and_after_queue_cancellation_propagate_without_fallback) {
  auto ctx = test_context(); const auto& golden = wan22_model_golden::cases[0]; const auto g = grid(golden);
  auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,blocks(ctx,g)); ZT_REQUIRE_OK(m);
  auto xb = upload(ctx,packed(gen(36*pixels(g),47),g)), cb = upload(ctx,padded(gen(24,48)));
  auto ob = upload(ctx,std::vector<float>(16*pixels(g),123)); const auto allocations = ctx.allocation_stats().allocations;
  for (const auto kind : {ZETHUS_OP_HEADS_MERGE,ZETHUS_OP_GELU_TANH,ZETHUS_OP_ROW_NORM,ZETHUS_OP_CONVERT_ROWS,ZETHUS_OP_ADD}) {
    for (const bool after : {false,true}) {
      const std::vector<float> values(16*pixels(g),123); ZT_REQUIRE_OK(ctx.synchronize());
      ZT_REQUIRE_OK(ctx.upload(ob,0,std::as_bytes(std::span(values))));
      Refusal gate(kind,after ? Errc::Cancelled : Errc::Unsupported,after); auto* previous = ctx.set_op_gate(&gate);
      auto s = m->forward_device({&xb,0},{&cb,0},0,{&ob,0}); ctx.set_op_gate(previous);
      ZT_CHECK_ERR_MSG(s,after ? Errc::Cancelled : Errc::Unsupported,"injected device operation refusal");
      sentinel(ctx,{&ob,0},16*pixels(g));
      ZT_REQUIRE_OK(m->forward_device({&xb,0},{&cb,0},0,{&ob,0}));
      compare(fetch(ctx,{&ob,0},16*pixels(g)),output_patches(golden.output,g));
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations,allocations);
}

ZT_TEST(wan22_device_model, bf16_blocks_run_mixed_type_and_move_ownership_drains_scratch) {
  auto ctx = test_context(); const auto& golden = wan22_model_golden::cases[0]; const auto g = grid(golden);
  {
    auto bf16_cb = blocks(ctx,g,DType::BF16); auto o = options(g); o.activation = DType::BF16;
    auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,bf16_cb,o); ZT_REQUIRE_OK(m);
    auto result = m->forward(gen(36*pixels(g),47),gen(24,48),0); ZT_REQUIRE_OK(result);
    compare(*result,golden.output,2e-2);
  }
  auto callback = blocks(ctx,g);
  {
    auto m = device::Wan22Model::create(ctx,model_weights(),config(),g,callback); ZT_REQUIRE_OK(m);
    auto moved = std::move(m).value();
    ZT_CHECK_ERR(m->forward(gen(36*pixels(g),47),gen(24,48),0),Errc::InvalidArgument);
    ZT_CHECK_ERR(m->forward_device({}, {},0,{}),Errc::InvalidArgument);
    auto result = moved.forward(gen(36*pixels(g),47),gen(24,48),0); ZT_REQUIRE_OK(result); compare(*result,golden.output);
    auto second = device::Wan22Model::create(ctx,model_weights(),config(),g,callback); ZT_REQUIRE_OK(second);
    const auto syncs = ctx.synchronize_count();
    second.value() = std::move(moved); ZT_CHECK(ctx.synchronize_count() > syncs);
    ZT_CHECK_ERR(moved.forward_device({}, {},0,{}),Errc::InvalidArgument);
    result = second->forward(gen(36*pixels(g),47),gen(24,48),0); ZT_REQUIRE_OK(result); compare(*result,golden.output);
  }
  callback = {}; ZT_CHECK_EQ(ctx.allocation_stats().live_bytes,0u);
}
