#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/core/wan22_transformer.hpp"
#include "zethus/models/wan22_checkpoint.hpp"
#include "zethus/models/wan22_sampler.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
namespace device = zethus::wan22;
using fixtures::Tensor;
using wan::Component;

namespace {
static_assert(!std::is_copy_constructible_v<device::Wan22Transformer>);
static_assert(std::is_nothrow_move_constructible_v<device::Wan22Transformer>);
static_assert(std::is_nothrow_move_assignable_v<device::Wan22Transformer>);

wan::ModelConfig config(std::uint32_t variant = 0) {
  return {{128, 17, 1, 1e-6f}, 4, variant == 0 ? 3u : 5u, variant == 0 ? 3u : 4u,
          variant == 0 ? 2u : 3u};
}
std::size_t pixels(wan::ModelGrid g) { return std::size_t{g.frames} * g.height * g.width; }
std::vector<float> values(std::size_t n, std::uint32_t seed, float magnitude = 0.2f) {
  fixtures::XorShift random{0x12345678abcdefull + seed * 179ull};
  std::vector<float> out(n);
  for (auto& x : out) x = (static_cast<float>(random.below(2001)) - 1000.0f) * (magnitude / 1000.0f);
  return out;
}
void store(Tensor& t, std::size_t index, float value) {
  if (t.dtype == DType::F32) std::memcpy(t.data.data() + 4 * index, &value, sizeof value);
  else {
    const auto bits = f32_to_bf16(value);
    t.data[2 * index] = static_cast<std::uint8_t>(bits);
    t.data[2 * index + 1] = static_cast<std::uint8_t>(bits >> 8);
  }
}
Tensor plain(std::string name, DType dtype, std::vector<std::uint64_t> shape,
             std::uint32_t seed, float magnitude = 0.02f, float base = 0.0f) {
  auto t = fixtures::make_tensor(std::move(name), dtype, std::move(shape));
  std::size_t n = 1;
  for (auto extent : t.shape) n *= static_cast<std::size_t>(extent);
  const auto v = values(n, seed, magnitude);
  for (std::size_t i = 0; i < v.size(); ++i) store(t, i, base + v[i]);
  return t;
}
void add_linear(std::vector<Tensor>& tensors, const char* name, DType type,
                std::vector<std::uint64_t> shape, std::uint32_t seed) {
  const auto out = shape[0];
  tensors.push_back(plain(std::string(name) + ".weight", type, std::move(shape), seed));
  tensors.push_back(plain(std::string(name) + ".bias", type, {out}, seed + 1, 0.06f));
}
// Independent synthetic checkpoint construction: exact names/layouts, not runtime callbacks.
// Each expert and each index has distinct, nontrivial weights including non-power-of-two scales.
std::vector<Tensor> tensors(wan::ModelConfig c, std::uint32_t expert_seed) {
  const auto d = c.block.dim;
  std::vector<Tensor> out;
  add_linear(out, "patch_embedding", DType::F32, {d, 36, 1, 2, 2}, expert_seed + 1);
  add_linear(out, "text_embedding.0", DType::BF16, {d, c.text_dim}, expert_seed + 3);
  add_linear(out, "text_embedding.2", DType::BF16, {d, d}, expert_seed + 5);
  add_linear(out, "time_embedding.0", DType::F32, {d, c.frequency_dim}, expert_seed + 7);
  add_linear(out, "time_embedding.2", DType::F32, {d, d}, expert_seed + 9);
  add_linear(out, "time_projection.1", DType::F32, {6 * d, d}, expert_seed + 11);
  add_linear(out, "head.head", DType::F32, {64, d}, expert_seed + 13);
  out.push_back(plain("head.modulation", DType::F32, {1, 2, d}, expert_seed + 15, 0.1f));
  constexpr const char* names[]{"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
      "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};
  for (std::uint32_t index = 0; index < c.blocks; ++index) {
    const auto prefix = "blocks." + std::to_string(index) + ".";
    auto seed = expert_seed + 97 * index + 23;
    for (std::size_t layer = 0; layer < 10; ++layer) {
      const auto rows = layer == 8 ? c.block.ffn_dim : d;
      const auto cols = layer == 9 ? c.block.ffn_dim : d;
      const auto stem = prefix + names[layer];
      auto data = fixtures::make_tensor(stem + ".weight._data", DType::I8, {rows, cols});
      fixtures::XorShift random{0xface1234ull + seed * 139ull};
      for (auto& byte : data.data)
        byte = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(random.below(33)) - 16));
      out.push_back(std::move(data));
      out.push_back(plain(stem + ".weight._scale", DType::BF16, {rows, 1}, seed, 0.0013f, 0.0031f));
      out.push_back(plain(stem + ".bias", DType::BF16, {rows}, seed + 1, 0.08f));
      out.push_back(plain(stem + ".input_scale", DType::BF16, {}, seed + 2, 0, 11.5f));
      out.push_back(plain(stem + ".output_scale", DType::BF16, {}, seed + 3, 0, 0.0234375f));
      seed += 7;
    }
    for (const char* norm : {"self_attn.norm_q.weight", "self_attn.norm_k.weight",
                             "cross_attn.norm_q.weight", "cross_attn.norm_k.weight"})
      out.push_back(plain(prefix + norm, DType::BF16, {d}, seed++, 0.1f, 1.0f));
    out.push_back(plain(prefix + "norm3.weight", DType::F32, {d}, seed++, 0.1f, 1.0f));
    out.push_back(plain(prefix + "norm3.bias", DType::F32, {d}, seed++, 0.1f));
    out.push_back(plain(prefix + "modulation", DType::BF16, {1, 6, d}, seed, 0.25f));
  }
  std::reverse(out.begin(), out.end());  // bindings must not depend on file order
  return out;
}
Tensor& named(std::vector<Tensor>& ts, const std::string& name) {
  const auto it = std::find_if(ts.begin(), ts.end(), [&](const auto& t) { return t.name == name; });
  ZT_REQUIRE(it != ts.end());
  return *it;
}
SafetensorsFile open_set(const std::vector<Tensor>& ts) {
  static std::uint32_t serial = 0;
  const auto path = zt::scratch_dir() / ("wan22_transformer_" + std::to_string(++serial) + ".safetensors");
  zt::write_file(path, fixtures::build_file(ts));
  auto file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  return std::move(file).value();
}
host::Context context() {
#ifdef ZETHUS_WAN22_HIP_TRANSFORMER
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held");
  const char* backend = "hip";
#else
  const char* backend = "mock";
#endif
  auto p = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, backend));
  ZT_REQUIRE_OK(p);
  auto c = p->create_context();
  ZT_REQUIRE_OK(c);
  return std::move(c).value();
}
host::Buffer upload(host::Context& ctx, std::span<const float> v, std::uint64_t offset = 0) {
  auto b = ctx.allocate(std::max<std::uint64_t>(offset + v.size_bytes(), 16));
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(ctx.upload(*b, offset, std::as_bytes(v)));
  return std::move(b).value();
}
std::vector<float> fetch(host::Context& ctx, host::BufferRef ref, std::size_t n) {
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<float> out(n);
  ZT_REQUIRE_OK(ctx.download(*ref.buffer, ref.offset_bytes, std::as_writable_bytes(std::span(out))));
  return out;
}
void compare(std::span<const float> actual, std::span<const float> expected, double tolerance = 1e-4) {
  ZT_REQUIRE_EQ(actual.size(), expected.size());
  double error = 0, norm = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ZT_REQUIRE(std::isfinite(actual[i]));
    const double delta = static_cast<double>(actual[i]) - expected[i];
    error += delta * delta;
    norm += static_cast<double>(expected[i]) * expected[i];
  }
  ZT_CHECK_NEAR(std::sqrt(error / std::max(norm, 1e-30)), 0, tolerance);
}
std::vector<float> pack(std::span<const float> input, wan::ModelGrid g) {
  std::vector<float> out(input.size());
  for (std::uint32_t f = 0; f < g.frames; ++f)
    for (std::uint32_t y = 0; y < g.height / 2; ++y)
      for (std::uint32_t x = 0; x < g.width / 2; ++x)
        for (std::uint32_t c = 0; c < 36; ++c)
          for (std::uint32_t dy = 0; dy < 2; ++dy)
            for (std::uint32_t dx = 0; dx < 2; ++dx) {
              const auto row = (std::size_t{f} * (g.height / 2) + y) * (g.width / 2) + x;
              out[row * 144 + c * 4 + dy * 2 + dx] = input[((std::size_t{c} * g.frames + f) *
                  g.height + 2 * y + dy) * g.width + 2 * x + dx];
            }
  return out;
}
std::vector<float> output_patches(std::span<const float> latent, wan::ModelGrid g) {
  std::vector<float> out(latent.size());
  for (std::uint32_t f = 0; f < g.frames; ++f)
    for (std::uint32_t y = 0; y < g.height / 2; ++y)
      for (std::uint32_t x = 0; x < g.width / 2; ++x)
        for (std::uint32_t dy = 0; dy < 2; ++dy)
          for (std::uint32_t dx = 0; dx < 2; ++dx)
            for (std::uint32_t c = 0; c < 16; ++c) {
              const auto row = (std::size_t{f} * (g.height / 2) + y) * (g.width / 2) + x;
              out[row * 64 + (dy * 2 + dx) * 16 + c] = latent[((std::size_t{c} * g.frames + f) *
                  g.height + y * 2 + dy) * g.width + x * 2 + dx];
            }
  return out;
}
std::vector<float> padded(std::span<const float> raw, wan::ModelConfig c) {
  std::vector<float> out(std::size_t{c.text_dim} * c.text_tokens, 0);
  std::copy(raw.begin(), raw.end(), out.begin());
  return out;
}
std::vector<float> cpu(const SafetensorsFile& globals, const SafetensorsFile& blocks,
                       wan::ModelConfig c, wan::ModelGrid g, std::span<const float> input,
                       std::span<const float> raw, std::int64_t timestep, int order = 0) {
  auto weights = wan::load_model_weights(globals, c);
  ZT_REQUIRE_OK(weights);
  std::uint32_t visits = 0;
  wan::ModelBlockFn callback = [&](std::uint32_t i, const auto& patch, auto x, auto time, auto text, auto out) {
    ZT_REQUIRE_EQ(i, visits++);
    const auto index = order == 1 ? c.blocks - i - 1 : order == 2 ? 0 : i;
    auto w = wan::load_block_weights(blocks, index, c.block);
    ZT_REQUIRE_OK(w);
    return wan::block_forward(*w, c.block, x.data(), time.data(), text.data(), c.text_tokens,
                              patch.frames, patch.height, patch.width, out.data());
  };
  auto result = wan::model_forward(c, *weights, g, timestep, input, raw, callback);
  ZT_REQUIRE_OK(result);
  ZT_CHECK_EQ(visits, c.blocks);
  return std::move(result).value();
}
device::Wan22Model dense(host::Context& ctx, const SafetensorsFile& file, wan::ModelConfig c, wan::ModelGrid g) {
  auto blocks = std::make_shared<std::vector<device::Wan22Block>>();
  for (std::uint32_t i = 0; i < c.blocks; ++i) {
    auto weights = wan::load_block_weights(file, i, c.block);
    ZT_REQUIRE_OK(weights);
    auto b = device::Wan22Block::create(ctx, *weights, c.block, {g.frames, g.height / 2, g.width / 2, c.text_tokens});
    ZT_REQUIRE_OK(b);
    blocks->push_back(std::move(b).value());
  }
  auto globals = wan::load_model_weights(file, c);
  ZT_REQUIRE_OK(globals);
  auto m = device::Wan22Model::create(ctx, *globals, c, g,
      [blocks](std::uint32_t i, const auto&, auto x, auto time, auto text, auto out, const auto& cancel) {
        return (*blocks)[i].forward_device(x, time, text, out, cancel);
      });
  ZT_REQUIRE_OK(m);
  return std::move(m).value();
}
void sentinel(host::Context& ctx, const host::Buffer& out, std::size_t n, std::uint64_t offset = 0) {
  for (auto v : fetch(ctx, {&out, offset}, n)) ZT_CHECK_EQ(v, 123.0f);
}
struct Refusal : host::OpGate {
  zethus_op_kind kind;
  std::uint32_t stop, count{0};
  bool after;
  Refusal(zethus_op_kind k, std::uint32_t n, bool a) : kind(k), stop(n), after(a) {}
  Status before_op(const zethus_op_desc& d) override {
    if (!after && d.kind == kind && ++count == stop)
      return make_error(Errc::Unsupported, "injected transformer operation refusal");
    return {};
  }
  Status after_op(const zethus_op_desc& d) override {
    if (after && d.kind == kind && ++count == stop)
      return make_error(Errc::Cancelled, "injected transformer after-queue cancellation");
    return {};
  }
};
struct GateScope {
  host::Context& ctx;
  host::OpGate* previous;
  GateScope(host::Context& c, host::OpGate& gate) : ctx(c), previous(c.set_op_gate(&gate)) {}
  ~GateScope() { ctx.set_op_gate(previous); }
};
// Forces the transformer's streamed standby path for the tests that pin its pending-prefetch
// semantics; the resident cache is the default everywhere else.
struct ResidentOff {
  ResidentOff() {
#ifdef _WIN32
    _putenv_s("ZETHUS_WAN22_RESIDENT", "0");
#else
    setenv("ZETHUS_WAN22_RESIDENT", "0", 1);
#endif
  }
  ~ResidentOff() {
#ifdef _WIN32
    _putenv_s("ZETHUS_WAN22_RESIDENT", "");
#else
    unsetenv("ZETHUS_WAN22_RESIDENT");
#endif
  }
};
}  // namespace

ZT_TEST(wan22_transformer, both_experts_all_indices_raw_padding_cpu_and_dense_bit_parity) {
  auto ctx = context();
  for (std::uint32_t variant : {0u, 1u}) {
    const auto c = config(variant);
    const wan::ModelGrid g = variant == 0 ? wan::ModelGrid{1, 2, 4} : wan::ModelGrid{2, 4, 2};
    auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
    auto runtime = device::Wan22Transformer::create(ctx, high, low, c, g);
    ZT_REQUIRE_OK(runtime);
    auto dh = dense(ctx, high, c, g), dl = dense(ctx, low, c, g);
    const auto allocations = ctx.allocation_stats().allocations;
    const auto input = values(36 * pixels(g), 401);
    for (const auto expert : {Component::High, Component::High, Component::Low, Component::Low, Component::High}) {
      const auto& file = expert == Component::High ? high : low;
      const auto& other = expert == Component::High ? low : high;
      // High at 900 and Low at 901 must NOT be implicitly rescheduled.
      const auto timestep = expert == Component::High ? 900 : 901;
      for (const auto raw : {values(c.text_dim * (c.text_tokens - 1), 409), values(c.text_dim, 419), std::vector<float>{}}) {
        const auto expected = cpu(file, file, c, g, input, raw, timestep);
        auto actual = runtime->forward(expert, input, raw, timestep);
        ZT_REQUIRE_OK(actual);
        compare(*actual, expected);
        auto independent = (expert == Component::High ? dh : dl).forward(input, raw, timestep);
        ZT_REQUIRE_OK(independent);
        ZT_CHECK(*actual == *independent);  // separate dense device composition, exact BF16 decode boundary
        auto full = runtime->forward(expert, input, padded(raw, c), timestep);
        ZT_REQUIRE_OK(full);
        ZT_CHECK(*actual == *full);
        // Pin the fixture's sensitivity to expert/index mistakes, not only global differences.
        ZT_CHECK(expected != cpu(file, other, c, g, input, raw, timestep));
        ZT_CHECK(expected != cpu(file, file, c, g, input, raw, timestep, 1));
        ZT_CHECK(expected != cpu(file, file, c, g, input, raw, timestep, 2));
      }
    }
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
    ZT_CHECK(input == values(36 * pixels(g), 401));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_transformer, the_resident_cache_serves_repeats_and_the_switch_from_the_same_buffers) {
  auto ctx = context();
  const auto c = config(1);
  const wan::ModelGrid g{2, 2, 4};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto runtime = device::Wan22Transformer::create(ctx, high, low, c, g);
  ZT_REQUIRE_OK(runtime);
  const auto decided = runtime->resident_stats();
  ZT_CHECK(decided.resident_active);  // the mock's 4 GB capacity holds the tiny payload plus margin
  ZT_CHECK(decided.resident_bytes > 0);
  const auto allocations = ctx.allocation_stats().allocations;
  const auto input = values(36 * pixels(g), 401);
  const auto raw = values(c.text_dim * 2, 409);
  auto first = runtime->forward(Component::High, input, raw, 900);
  ZT_REQUIRE_OK(first);
  auto repeat = runtime->forward(Component::High, input, raw, 900);
  ZT_REQUIRE_OK(repeat);
  ZT_CHECK(*first == *repeat);  // the repeat is served from the resident cache, identical bytes
  auto switched = runtime->forward(Component::Low, input, raw, 901);
  ZT_REQUIRE_OK(switched);
  auto back = runtime->forward(Component::High, input, raw, 900);
  ZT_REQUIRE_OK(back);
  ZT_CHECK(*first == *back);  // the switch re-uploaded into the same buffers, identical bytes
  ZT_CHECK(*first != *switched);
  const auto stats = runtime->resident_stats();
  ZT_CHECK_EQ(stats.streamed_activations, 0u);  // every activation decoded from the cache
  ZT_CHECK(stats.resident_activations >= 3ull * c.blocks);
  // no forward-time allocation - not at first use, not at the expert switch
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_transformer, device_packed_layout_offsets_aliasing_and_no_forward_allocations) {
  auto ctx = context(); const auto c = config(1); const wan::ModelGrid g{2, 2, 4};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
  const auto input = values(36 * pixels(g), 431), text = values(2 * c.text_dim, 433);
  const auto packed = pack(input, g), raw = padded(text, c);
  auto xb = upload(ctx, packed, 32), cb = upload(ctx, raw, 16);
  auto ob = upload(ctx, std::vector<float>(16 * pixels(g), 123), 48);
  const auto count = ctx.allocation_stats().allocations;
  for (const auto expert : {Component::High, Component::Low, Component::High, Component::Low}) {
    const auto& file = expert == Component::High ? high : low;
    const auto expected = output_patches(cpu(file, file, c, g, input, text, 900), g);
    ZT_REQUIRE_OK(m->forward_device(expert, {&xb, 32}, {&cb, 16}, 900, {&ob, 48}));
    compare(fetch(ctx, {&ob, 48}, expected.size()), expected);
    ZT_CHECK(fetch(ctx, {&xb, 32}, packed.size()) == packed);
    ZT_CHECK(fetch(ctx, {&cb, 16}, raw.size()) == raw);
    ZT_REQUIRE_OK(m->forward_device(expert, {&xb, 32}, {&cb, 16}, 900, {&xb, 32}));
    compare(fetch(ctx, {&xb, 32}, expected.size()), expected);
    ZT_REQUIRE_OK(ctx.upload(xb, 32, std::as_bytes(std::span(packed))));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, count);
}

ZT_TEST(wan22_transformer, closed_both_files_late_header_errors_precede_every_payload_and_allocation) {
  auto ctx = context(); const auto c = config(1); const wan::ModelGrid g{1, 2, 2};
  const auto high = tensors(c, 101), low = tensors(c, 307);
  for (const bool corrupt_low : {false, true}) {
    for (int fault = 0; fault < 8; ++fault) {
      auto ts = corrupt_low ? low : high;
      const auto last = "blocks." + std::to_string(c.blocks - 1) + ".";
      std::string name; Errc code = Errc::InvalidArgument;
      switch (fault) {
        case 0: name = "head.modulation"; named(ts, name).shape = {2, c.block.dim}; break;
        case 1: name = last + "modulation"; named(ts, name).shape = {6, c.block.dim}; break;
        case 2: name = last + "cross_attn.norm_k.weight"; named(ts, name).dtype = DType::F16; code = Errc::Unsupported; break;
        case 3:
          name = last + "ffn.2.weight._scale"; code = Errc::NotFound;
          ts.erase(std::find_if(ts.begin(), ts.end(), [&](const auto& t) { return t.name == name; })); break;
        case 4:
          name = last + "self_attn.q.weight"; code = Errc::Unsupported;
          ts.push_back(plain(name, DType::BF16, {128, 128}, 1)); break;
        case 5:
          name = last + "norm1.weight"; code = Errc::Unsupported;
          ts.push_back(plain(name, DType::BF16, {128}, 1)); break;
        case 6:
          name = "time_embedding.0.weight._data"; code = Errc::Unsupported;
          ts.push_back(fixtures::make_tensor(name, DType::I8, {128, 4})); break;
        case 7:
          name = last + "ffn.0.weight._data"; std::reverse(named(ts, name).shape.begin(), named(ts, name).shape.end()); break;
      }
      auto hf = open_set(corrupt_low ? high : ts), lf = open_set(corrupt_low ? ts : low);
      hf.close(); lf.close();
      ZT_CHECK_ERR_MSG(device::Wan22Transformer::create(ctx, hf, lf, c, g), code, name);
      ZT_CHECK_EQ(ctx.allocation_stats().allocations, 0u);
    }
  }
}

ZT_TEST(wan22_transformer, all_config_grid_and_f32_bounds_precede_header_lookup) {
  auto ctx = context(); auto empty = open_set({}); empty.close();
  for (int bad = 0; bad < 31; ++bad) {
    auto c = config(); wan::ModelGrid g{1, 2, 2}; device::BlockOptions o;
    switch (bad) {
      case 0: c.block.dim = 0; break;
      case 1: c.block.dim = 5248; break;
      case 2: c.block.dim = 127; break;
      case 3: c.block.num_heads = 0; break;
      case 4: c.block.num_heads = 2; break;
      case 5: c.block.ffn_dim = 0; break;
      case 6: c.block.ffn_dim = 13825; break;
      case 7: c.block.eps = 0; break;
      case 8: c.block.eps = std::numeric_limits<float>::quiet_NaN(); break;
      case 9: c.blocks = 0; break;
      case 10: c.blocks = 41; break;
      case 11: c.text_dim = 0; break;
      case 12: c.text_dim = 4097; break;
      case 13: c.text_tokens = 0; break;
      case 14: c.text_tokens = 513; break;
      case 15: c.frequency_dim = 0; break;
      case 16: c.frequency_dim = 7; break;
      case 17: c.frequency_dim = 258; break;
      case 18: g.frames = 0; break;
      case 19: g.height = 3; break;
      case 20: g.width = 1; break;
      case 21: g = {0xffffffffu, 0xfffffffeu, 0xfffffffeu}; break;
      case 22: g = {4000000, 4, 4}; break;
      case 23: o.score_budget_elements = 0; break;
      case 24: o.score_budget_elements = 2; break;
      case 25: o.score_budget_elements = 0x80000000ull; break;
      case 26: o.activation = DType::F16; break;
      case 27: o.activation = DType::I8; break;
      case 28: g.height = 0; break;
      case 29: c.block.eps = std::numeric_limits<float>::infinity(); break;
      case 30: c.block.dim = std::numeric_limits<std::uint32_t>::max(); break;
    }
    ZT_CHECK_ERR(device::Wan22Transformer::create(ctx, empty, empty, c, g, o), Errc::InvalidArgument);
    ZT_CHECK_EQ(ctx.allocation_stats().allocations, 0u);
  }
  auto moved = std::move(ctx);
  ZT_CHECK_ERR(device::Wan22Transformer::create(ctx, empty, empty, config(), {1, 2, 2}), Errc::InvalidArgument);
}

ZT_TEST(wan22_transformer, finite_payload_refusals_release_all_partial_creation_resources) {
  auto ctx = context(); const auto c = config();
  for (const bool corrupt_low : {false, true}) {
    for (const auto name : {std::string("head.modulation"), std::string("blocks.1.modulation"),
                            std::string("blocks.1.ffn.2.weight._scale"), std::string("blocks.1.self_attn.q.input_scale")}) {
      auto hs = tensors(c, 101), ls = tensors(c, 307);
      auto& t = named(corrupt_low ? ls : hs, name);
      const auto width = t.dtype == DType::F32 ? 4u : 2u;
      store(t, t.data.size() / width - 1, std::numeric_limits<float>::infinity());
      auto hf = open_set(hs), lf = open_set(ls);
      ZT_CHECK_ERR_MSG(device::Wan22Transformer::create(ctx, hf, lf, c, {1, 2, 2}), Errc::Corrupt, name);
      ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
    }
  }
}

ZT_TEST(wan22_transformer, owns_mapping_across_external_close_moves_assignment_and_destruction) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 4};
  const auto input = values(36 * pixels(g), 503), raw = values(2 * c.text_dim, 509);
  std::weak_ptr<const MappedFile> high_map, low_map;
  {
    auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
    high_map = high.mapping(); low_map = low.mapping();
    const auto eh = cpu(high, high, c, g, input, raw, 1000), el = cpu(low, low, c, g, input, raw, 900);
    auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
    high.close(); low.close();
    ZT_CHECK(!high_map.expired()); ZT_CHECK(!low_map.expired());
    auto moved = std::move(m).value();
    ZT_CHECK_ERR(m->forward(Component::High, input, raw, 1000), Errc::InvalidArgument);
    ZT_CHECK_ERR(m->forward_device(Component::Low, {}, {}, 0, {}), Errc::InvalidArgument);
    auto actual = moved.forward(Component::High, input, raw, 1000); ZT_REQUIRE_OK(actual); compare(*actual, eh);
    actual = moved.forward(Component::Low, input, raw, 900); ZT_REQUIRE_OK(actual); compare(*actual, el);
    auto h2 = open_set(tensors(c, 601)), l2 = open_set(tensors(c, 607));
    auto second = device::Wan22Transformer::create(ctx, h2, l2, c, g); ZT_REQUIRE_OK(second);
    const auto syncs = ctx.synchronize_count();
    second.value() = std::move(moved);
    ZT_CHECK(ctx.synchronize_count() > syncs);
    ZT_CHECK_ERR(moved.forward_device(Component::High, {}, {}, 0, {}), Errc::InvalidArgument);
    actual = second->forward(Component::High, input, raw, 1000); ZT_REQUIRE_OK(actual); compare(*actual, eh);
  }
  ZT_CHECK(high_map.expired()); ZT_CHECK(low_map.expired());
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
}

ZT_TEST(wan22_transformer, create_cancellation_many_positions_no_retained_callback_and_retry) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 2};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  std::uint32_t polls = 0;
  { auto m = device::Wan22Transformer::create(ctx, high, low, c, g, {}, [&] { ++polls; return false; }); ZT_REQUIRE_OK(m); }
  ZT_REQUIRE(polls > 300);
  std::vector<std::uint32_t> stops{1, 2, 3, polls - 2, polls - 1, polls};
  for (std::uint32_t i = 1; i < polls; i += std::max(1u, polls / 48)) stops.push_back(i);
  for (const auto stop : stops) {
    std::uint32_t count = 0;
    ZT_CHECK_ERR(device::Wan22Transformer::create(ctx, high, low, c, g, {}, [&] { return ++count == stop; }), Errc::Cancelled);
    ZT_CHECK_EQ(count, stop);
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
  }
  auto life = std::make_shared<int>(0); std::weak_ptr<int> weak = life;
  auto m = device::Wan22Transformer::create(ctx, high, low, c, g, {}, [life] { return false; }); ZT_REQUIRE_OK(m);
  life.reset(); ZT_CHECK(weak.expired());
  ZT_REQUIRE_OK(m->forward(Component::Low, values(144, 613), {}, 900));
}

ZT_TEST(wan22_transformer, every_device_cancel_poll_pending_prefetch_same_and_other_expert_retries) {
  const ResidentOff streamed;  // this test pins the standby stream's pending semantics
  auto ctx = context(); const auto c = config(1); const wan::ModelGrid g{1, 2, 2};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
  const auto input = values(144, 631), raw = values(c.text_dim * 2, 641);
  const auto packed = pack(input, g), text = padded(raw, c);
  const auto eh = output_patches(cpu(high, high, c, g, input, raw, 901), g);
  const auto el = output_patches(cpu(low, low, c, g, input, raw, 900), g);
  auto xb = upload(ctx, packed), cb = upload(ctx, text), ob = upload(ctx, std::vector<float>(64, 123));
  ZT_REQUIRE_OK(m->forward_device(Component::High, {&xb, 0}, {&cb, 0}, 901, {&ob, 0}));
  std::uint32_t polls = 0;
  ZT_REQUIRE_OK(m->forward_device(Component::High, {&xb, 0}, {&cb, 0}, 901, {&ob, 0}, [&] { ++polls; return false; }));
  ZT_REQUIRE(polls > 100);
  const auto count = ctx.allocation_stats().allocations;
  for (std::uint32_t stop = 1; stop <= polls; ++stop) {
    const std::vector<float> sent(64, 123); ZT_REQUIRE_OK(ctx.synchronize());
    ZT_REQUIRE_OK(ctx.upload(ob, 0, std::as_bytes(std::span(sent))));
    std::uint32_t asks = 0;
    ZT_CHECK_ERR(m->forward_device(Component::High, {&xb, 0}, {&cb, 0}, 901, {&ob, 0},
        [&] { return ++asks == stop; }), Errc::Cancelled);
    ZT_CHECK_EQ(asks, stop); sentinel(ctx, ob, 64);
    // Some stops are after a complete prefetch: retry must consume it rather than
    // erase its identity and accidentally duplicate prefetch into live standby data.
    const auto retry = stop % 2 == 0 ? Component::High : Component::Low;
    ZT_REQUIRE_OK(m->forward_device(retry, {&xb, 0}, {&cb, 0}, retry == Component::High ? 901 : 900, {&ob, 0}));
    compare(fetch(ctx, {&ob, 0}, 64), retry == Component::High ? eh : el);
    ZT_REQUIRE_OK(m->forward_device(Component::High, {&xb, 0}, {&cb, 0}, 901, {&ob, 0}));
    compare(fetch(ctx, {&ob, 0}, 64), eh);  // reset to identical last-block state for the next poll
  }
  ZT_CHECK(fetch(ctx, {&xb, 0}, packed.size()) == packed);
  ZT_CHECK(fetch(ctx, {&cb, 0}, text.size()) == text);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, count);
  std::uint32_t host_polls = 0;
  ZT_REQUIRE_OK(m->forward(Component::Low, input, raw, 900, [&] { ++host_polls; return false; }));
  for (std::uint32_t stop = 1; stop <= host_polls; stop += 7) {
    std::uint32_t asks = 0;
    ZT_CHECK_ERR(m->forward(Component::Low, input, raw, 900, [&] { return ++asks == stop; }), Errc::Cancelled);
    auto again = m->forward(Component::High, input, raw, 901); ZT_REQUIRE_OK(again);
    compare(output_patches(*again, g), eh);
    ZT_REQUIRE_OK(m->forward(Component::Low, input, raw, 900));
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, count);
}

ZT_TEST(wan22_transformer, partial_activation_and_after_queue_failures_reload_no_fallback) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 2};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
  const auto input = values(144, 647), raw = values(c.text_dim, 653);
  auto xb = upload(ctx, pack(input, g)), cb = upload(ctx, padded(raw, c)), ob = upload(ctx, std::vector<float>(64, 123));
  const auto expected = output_patches(cpu(low, low, c, g, input, raw, 900), g);
  const auto allocations = ctx.allocation_stats().allocations;
  for (const auto kind : {ZETHUS_OP_DEQUANT_INT8, ZETHUS_OP_ROW_NORM, ZETHUS_OP_CONVERT_ROWS}) {
    for (const bool after : {false, true}) {
      for (const auto stop : {1u, 5u, 10u}) {
        ZT_REQUIRE_OK(m->forward_device(Component::High, {&xb, 0}, {&cb, 0}, 901, {&ob, 0}));
        const std::vector<float> sent(64, 123); ZT_REQUIRE_OK(ctx.synchronize());
        ZT_REQUIRE_OK(ctx.upload(ob, 0, std::as_bytes(std::span(sent))));
        Refusal refusal(kind, stop, after);
        {
          GateScope scope(ctx, refusal);
          ZT_CHECK_ERR_MSG(m->forward_device(Component::Low, {&xb, 0}, {&cb, 0}, 900, {&ob, 0}),
              after ? Errc::Cancelled : Errc::Unsupported, "injected transformer");
        }
        sentinel(ctx, ob, 64);
        ZT_REQUIRE_OK(m->forward_device(Component::Low, {&xb, 0}, {&cb, 0}, 900, {&ob, 0}));
        compare(fetch(ctx, {&ob, 0}, 64), expected);
      }
    }
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_transformer, invalid_components_host_and_device_inputs_never_publish) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 2};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
  auto input = values(144, 659), raw = values(c.text_dim, 661);
  auto xb = upload(ctx, input), cb = upload(ctx, padded(raw, c)), ob = upload(ctx, std::vector<float>(64, 123));
  auto freed = upload(ctx, values(4, 1)); ZT_REQUIRE_OK(freed.free());
  const auto allocations = ctx.allocation_stats().allocations;
  for (const auto expert : {Component::TextEncoder, static_cast<Component>(255)}) {
    const auto syncs = ctx.synchronize_count();
    std::uint32_t polls = 0;
    ZT_CHECK_ERR(m->forward(expert, input, raw, 900, [&] { ++polls; return false; }), Errc::InvalidArgument);
    ZT_CHECK_ERR(m->forward_device(expert, {&xb, 0}, {&cb, 0}, 900, {&ob, 0}, [&] { ++polls; return false; }), Errc::InvalidArgument);
    ZT_CHECK_EQ(polls, 0u); ZT_CHECK_EQ(ctx.synchronize_count(), syncs);
  }
  ZT_CHECK_ERR(m->forward(Component::High, std::span(input).first(143), raw, 900), Errc::InvalidArgument);
  ZT_CHECK_ERR(m->forward(Component::Low, input, values(4, 1), 900), Errc::InvalidArgument);
  ZT_CHECK_ERR(m->forward(Component::Low, input, values(12, 1), 900), Errc::InvalidArgument);
  input[0] = std::numeric_limits<float>::infinity();
  ZT_CHECK_ERR(m->forward(Component::High, input, raw, 900), Errc::InvalidArgument);
  input[0] = 0; raw[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(m->forward(Component::Low, input, raw, 900), Errc::InvalidArgument);
  for (int bad = 0; bad < 10; ++bad) {
    host::BufferRef x{&xb, 0}, text{&cb, 0}, out{&ob, 0}; std::int64_t timestep = 900;
    switch (bad) {
      case 0: x.buffer = nullptr; break;
      case 1: x.offset_bytes = 1; break;
      case 2: x.offset_bytes = 4; break;
      case 3: text.offset_bytes = 4; break;
      case 4: text.offset_bytes = 0xfffffffffffffffcull; break;
      case 5: out.offset_bytes = 4; break;
      case 6: out.buffer = &freed; break;
      case 7: text.buffer = &freed; break;
      case 8: timestep = -1; break;
      case 9: timestep = 1001; break;
    }
    ZT_CHECK_ERR(m->forward_device(Component::High, x, text, timestep, out), Errc::InvalidArgument);
    sentinel(ctx, ob, 64);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_transformer, forty_blocks_only_increase_host_metadata_not_device_allocations) {
  const ResidentOff streamed;  // pins the streamed executor's allocation property; the budgeted
                               // resident cache (the default) holds one payload per block by design
  auto ctx = context(); auto c = config(); const wan::ModelGrid g{1, 2, 2};
  std::uint64_t count = 0, bytes = 0;
  for (const auto blocks : {2u, 40u}) {
    c.blocks = blocks;
    auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
    const auto before = ctx.allocation_stats().allocations;
    {
      auto m = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(m);
      const auto stats = ctx.allocation_stats();
      if (blocks == 2) { count = stats.allocations - before; bytes = stats.live_bytes; }
      else { ZT_CHECK_EQ(stats.allocations - before, count); ZT_CHECK_EQ(stats.live_bytes, bytes); }
      const auto input = values(144, 673), text = values(6, 677);
      for (const auto expert : {Component::High, Component::Low, Component::High}) {
        auto actual = m->forward(expert, input, text, 900); ZT_REQUIRE_OK(actual);
        const auto& file = expert == Component::High ? high : low;
        compare(*actual, cpu(file, file, c, g, input, text, 900));
      }
      ZT_CHECK_EQ(ctx.allocation_stats().allocations, stats.allocations);
    }
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, 0u);
  }
}

ZT_TEST(wan22_transformer, explicit_cpu_unipc_composition_uses_schedule_boundary_before_runtime_call) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 2};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  auto runtime = device::Wan22Transformer::create(ctx, high, low, c, g); ZT_REQUIRE_OK(runtime);
  // The scheduler starts at float32 sigma_max=0.999. This shift puts step one
  // inside integer timestep 900, exercising the inclusive LOW boundary exactly.
  wan::SamplerConfig sc; sc.steps = 10; sc.shift = 1.02; sc.high_guidance = 1.25f; sc.low_guidance = 1.5f;
  auto schedule = wan::sampler_schedule(sc); ZT_REQUIRE_OK(schedule);
  ZT_REQUIRE_EQ((*schedule)[0].timestep, 999); ZT_REQUIRE_EQ((*schedule)[0].expert, Component::High);
  ZT_REQUIRE_EQ((*schedule)[1].timestep, 900); ZT_REQUIRE_EQ((*schedule)[1].expert, Component::Low);
  const auto initial = values(64, 683), mask = values(16, 691), image = values(64, 701);
  const auto positive = values(2 * c.text_dim, 709), negative = values(c.text_dim, 719);
  auto sample = [&](bool on_device) {
    std::vector<std::pair<std::uint32_t, bool>> visits;
    wan::SamplerCallbacks callbacks;
    callbacks.denoise = [&](const wan::SamplerStep& step, bool neg, auto noisy, auto output) -> Status {
      ZT_CHECK_EQ(step.expert, step.timestep <= 900 ? Component::Low : Component::High);
      visits.emplace_back(step.index, neg);
      auto input = wan::i2v_input(g, noisy, mask, image); ZT_REQUIRE_OK(input);
      const auto& text = neg ? negative : positive;
      std::vector<float> prediction;
      if (on_device) {
        auto result = runtime->forward(step.expert, *input, text, step.timestep); ZT_REQUIRE_OK(result);
        prediction = std::move(result).value();
      } else {
        const auto& file = step.expert == Component::High ? high : low;
        prediction = cpu(file, file, c, g, *input, text, step.timestep);
      }
      std::copy(prediction.begin(), prediction.end(), output.begin());
      return {};
    };
    auto result = wan::sample_unipc(sc, initial, callbacks); ZT_REQUIRE_OK(result);
    ZT_CHECK_EQ(visits.size(), 2 * sc.steps);
    for (std::uint32_t i = 0; i < sc.steps; ++i) {
      ZT_CHECK_EQ(visits[2 * i].first, i); ZT_CHECK_EQ(visits[2 * i + 1].first, i);
      ZT_CHECK(!visits[2 * i].second); ZT_CHECK(visits[2 * i + 1].second);
    }
    return std::move(result).value();
  };
  const auto allocations = ctx.allocation_stats().allocations;
  const auto expected = sample(false), actual = sample(true);
  compare(actual, expected);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_transformer, mixed_bf16_blocks_and_expert_switches_match_reference_closely) {
  auto ctx = context(); const auto c = config(); const wan::ModelGrid g{1, 2, 4};
  auto high = open_set(tensors(c, 101)), low = open_set(tensors(c, 307));
  device::BlockOptions opts;
  opts.activation = DType::BF16;
  auto runtime = device::Wan22Transformer::create(ctx, high, low, c, g, opts); ZT_REQUIRE_OK(runtime);
  const auto stats = runtime->resident_stats();
  ZT_CHECK(stats.resident_active);
  ZT_CHECK(stats.resident_bytes > 0);
  const auto allocations = ctx.allocation_stats().allocations;
  const auto input = values(36 * pixels(g), 727), text = values(2 * c.text_dim, 733);
  for (const auto expert : {Component::High, Component::High, Component::Low, Component::Low}) {
    auto actual = runtime->forward(expert, input, text, 900); ZT_REQUIRE_OK(actual);
    const auto& file = expert == Component::High ? high : low;
    compare(*actual, cpu(file, file, c, g, input, text, 900), 2e-2);
  }
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
  ZT_CHECK_EQ(runtime->resident_stats().streamed_activations, 0u);
  ZT_CHECK(runtime->resident_stats().resident_activations >= 4u);
}
