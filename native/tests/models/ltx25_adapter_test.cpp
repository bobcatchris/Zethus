// Low-rank adapters beside the LTX 2.5 layers (Z-179 item 4): the branch y = W x + factor * B (A x) on the device, behind the product of every
// layer a block runs, against the same block run with the adapter merged into its weights (W + factor * B A, formed in double). The block is the
// unit here: one stream's block on the mock plugin with synthetic weights, so the two runs differ by float32 rounding only and the test can say
// how much an adapter changes the answer (a branch that was dropped, or applied to the wrong input, would show). The wrapping weight sources that
// name the layers by the checkpoint's own spelling are checked on fakes. The joint model's own layers (cross attention, the heads) and the
// streamed forward are in ltx25_joint_test. No checkpoint. Built a second time with ZETHUS_ADAPTER_TEST_HIP (ltx25_adapter_hip_test) the same
// cases run on the AMD plugin, and with ZETHUS_ADAPTER_TEST_CUDA (cuda_ltx25_adapter_test) on the NVIDIA plugin, under the GPU lease, with the same tolerances: the branch is two GEMMs and an accumulating third, and a device that
// rounded or ordered them differently from the host would show here before the real checkpoint is involved.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_weights.hpp"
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

#if defined(ZETHUS_ADAPTER_TEST_HIP)
constexpr const char* kPluginName = "hip";
#elif defined(ZETHUS_ADAPTER_TEST_CUDA)
constexpr const char* kPluginName = "cuda";
#else
constexpr const char* kPluginName = "mock";
#endif

host::Context plugin_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, kPluginName));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// ------------------------------------------------------------------------------------------------------ the block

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

// Entry (i, j) of the regular Hadamard matrix of a group of 4^n (the block test's own definition, again).
double hadamard_entry(std::uint32_t group, std::uint32_t i, std::uint32_t j) {
  double sign = 1.0;
  for (std::uint32_t rest = group; rest > 1; rest /= 4, i >>= 2, j >>= 2) {
    if (((i & 3U) + (j & 3U)) == 3U) sign = -sign;
  }
  return sign / std::sqrt(static_cast<double>(group));
}

// One adapter's factors for one layer, as floats: A is [rank, in] and B is [out, rank].
struct Adapter {
  std::uint32_t rank{0};
  std::uint32_t in{0};
  std::uint32_t out{0};
  double factor{1.0};
  DType storage{DType::F32};
  std::vector<float> a;
  std::vector<float> b;
};

// Factors as a trainer leaves them (small, centred), stored as `storage`: the values a layer reads are the stored ones, so the floats kept here
// are rounded through the storage type and the merged weights below are formed from exactly what the device is given.
std::shared_ptr<const Adapter> make_adapter(Lcg& rng, Shape layer, std::uint32_t rank, double factor, DType storage = DType::F32) {
  auto adapter = std::make_shared<Adapter>();
  adapter->rank = rank;
  adapter->in = layer.in;
  adapter->out = layer.out;
  adapter->factor = factor;
  adapter->storage = storage;
  adapter->a = random_floats(rng, static_cast<std::size_t>(rank) * layer.in, 1.0 / std::sqrt(static_cast<double>(layer.in)));
  adapter->b = random_floats(rng, static_cast<std::size_t>(layer.out) * rank, 1.0 / std::sqrt(static_cast<double>(rank)));
  if (storage == DType::BF16) {
    for (float& v : adapter->a) v = bf16_to_f32(f32_to_bf16(v));
    for (float& v : adapter->b) v = bf16_to_f32(f32_to_bf16(v));
  }
  return adapter;
}

std::vector<std::byte> stored_bytes(const Adapter& adapter, const std::vector<float>& values) {
  std::vector<std::byte> out;
  if (adapter.storage == DType::BF16) {
    out.resize(values.size() * 2);
    for (std::size_t i = 0; i < values.size(); ++i) {
      const std::uint16_t h = f32_to_bf16(values[i]);
      std::memcpy(out.data() + 2 * i, &h, sizeof h);
    }
  } else {
    out.resize(values.size() * sizeof(float));
    std::memcpy(out.data(), values.data(), out.size());
  }
  return out;
}

// What the block asks the source for, from a block of random weights and a stack of adapters per layer. The adapters are kept as the bytes the
// views in LowRankFactors point into.
class Weights final : public BlockWeightSource {
 public:
  Weights(const BlockDims& d, std::uint32_t group, std::uint64_t seed) {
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
      if (!ff) w.bias = random_floats(rng, s.out, 0.2);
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

  Result<std::vector<LowRankFactors>> adapters(LinearSlot slot) override {
    ++asked;
    if (fail_adapters) return make_error(Errc::Internal, "synthetic adapter failure");
    std::vector<LowRankFactors> out;
    for (const Kept& kept : stack_[static_cast<std::size_t>(slot)]) {
      LowRankFactors f;
      f.rank = kept.adapter->rank;
      f.in_features = kept.adapter->in;
      f.out_features = kept.adapter->out;
      f.storage = kept.adapter->storage;
      f.factor = kept.adapter->factor;
      f.a = kept.a;
      f.b = kept.b;
      out.push_back(f);
    }
    return out;
  }

  // The adapter goes on top of the layer's stack.
  void add(LinearSlot slot, const std::shared_ptr<const Adapter>& adapter) {
    Kept kept;
    kept.adapter = adapter;
    kept.a = stored_bytes(*adapter, adapter->a);
    kept.b = stored_bytes(*adapter, adapter->b);
    stack_[static_cast<std::size_t>(slot)].push_back(std::move(kept));
  }
  void clear() {
    for (auto& stack : stack_) stack.clear();
  }

  // The same weights with every adapter merged in, and none beside them: W + factor * B (A H) for a layer that rotates its input with H (the
  // branch reads the input as it came, and the layer's weights take it rotated, so the merge puts the rotation into A), in double.
  Weights merged() const {
    Weights out = *this;
    out.clear();
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      LinearWeights& w = out.linears_[i];
      for (const Kept& kept : stack_[i]) {
        const Adapter& ad = *kept.adapter;
        const std::size_t group = w.rotation_group;
        std::vector<double> rotated(ad.a.begin(), ad.a.end());
        if (group != 0) {
          for (std::size_t r = 0; r < ad.rank; ++r) {
            for (std::size_t block = 0; block < ad.in / group; ++block) {
              for (std::size_t j = 0; j < group; ++j) {
                double acc = 0.0;
                for (std::size_t k = 0; k < group; ++k) {
                  acc += static_cast<double>(ad.a[r * ad.in + block * group + k]) *
                         hadamard_entry(w.rotation_group, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(j));
                }
                rotated[r * ad.in + block * group + j] = acc;
              }
            }
          }
        }
        for (std::size_t n = 0; n < ad.out; ++n) {
          for (std::size_t k = 0; k < ad.in; ++k) {
            double acc = 0.0;
            for (std::size_t r = 0; r < ad.rank; ++r) acc += static_cast<double>(ad.b[n * ad.rank + r]) * rotated[r * ad.in + k];
            w.weight[n * ad.in + k] = static_cast<float>(static_cast<double>(w.weight[n * ad.in + k]) + ad.factor * acc);
          }
        }
      }
    }
    return out;
  }

  std::size_t asked{0};
  bool fail_adapters{false};

 private:
  struct Kept {
    std::shared_ptr<const Adapter> adapter;
    std::vector<std::byte> a;
    std::vector<std::byte> b;
  };
  std::array<LinearWeights, kLinearSlotCount> linears_;
  std::array<std::vector<float>, kVectorSlotCount> vectors_;
  std::array<std::vector<Kept>, kLinearSlotCount> stack_;
};

// The copies of the views must stay valid: a Weights is copied by merged(), and the byte vectors it copies are the ones the copy's views would
// point into, which is fine because adapters() builds its views from the copy's own vectors on every call.

struct Inputs {
  std::uint32_t tokens{0}, context_tokens{0};
  std::vector<float> x, context, mod, prompt_mod, cos, sin;

  BlockInputs view() const { return BlockInputs{tokens, context_tokens, x, context, mod, prompt_mod, cos, sin, {}}; }
};

Inputs make_inputs(const BlockDims& d, std::uint32_t tokens, std::uint32_t context_tokens, std::uint64_t seed) {
  Lcg rng(seed);
  Inputs in;
  in.tokens = tokens;
  in.context_tokens = context_tokens;
  in.x = random_floats(rng, static_cast<std::size_t>(tokens) * d.dim, 2.0);
  in.context = random_floats(rng, static_cast<std::size_t>(context_tokens) * d.context_dim, 2.0);
  in.mod = random_floats(rng, 9ULL * d.dim, 0.4);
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

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double e = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    diff += e * e;
    norm += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> run(Ltx25Block& block, const Inputs& inputs) {
  Result<BlockResult> result = block.run(inputs.view(), false);
  ZT_REQUIRE_OK(result);
  return std::move(result).value().x;
}

// The block made from `weights` (adapters included), run on `inputs`.
std::vector<float> run_fresh(host::Context& ctx, const BlockDims& dims, DType act, Weights& weights, const Inputs& inputs) {
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, act, weights);
  ZT_REQUIRE_OK(block);
  return run(block.value(), inputs);
}

constexpr LinearSlot kSomeLayers[] = {LinearSlot::Attn1Q, LinearSlot::Attn1Out, LinearSlot::Attn2K, LinearSlot::Attn1Gate, LinearSlot::FfIn,
                                      LinearSlot::FfOut};

}  // namespace

// ================================================================================================== the branch in a block

ZT_TEST(ltx25_adapter, a_block_with_adapters_is_the_block_with_the_adapters_merged) {
  const BlockDims dims = small_dims();
  Lcg rng(5);
  // ConvRot layers (the layers rotate their input with a group of 16 and the gates do not): the branch must read the input as it came
  Weights weights(dims, 16, 7);
  for (const LinearSlot slot : kSomeLayers) weights.add(slot, make_adapter(rng, shape_of(slot, dims), 3, 0.5));
  // a stack of two on one layer, of other ranks, one of them negative: the branches add up
  weights.add(LinearSlot::Attn1Q, make_adapter(rng, shape_of(LinearSlot::Attn1Q, dims), 5, -0.75));
  weights.add(LinearSlot::Attn2K, make_adapter(rng, shape_of(LinearSlot::Attn2K, dims), 1, 1.25));
  Weights merged = weights.merged();
  Weights plain = weights;
  plain.clear();

  const Inputs inputs = make_inputs(dims, 6, 3, 11);
  host::Context ctx = plugin_context();
  const std::vector<float> branched = run_fresh(ctx, dims, DType::F32, weights, inputs);
  const std::vector<float> reference = run_fresh(ctx, dims, DType::F32, merged, inputs);
  const std::vector<float> without = run_fresh(ctx, dims, DType::F32, plain, inputs);

  const double error = rel_l2(branched, reference);
  const double effect = rel_l2(without, reference);
  std::printf("  float32 block, 8 adapters on 6 layers: branch against merged %.3e, the adapters move the output by %.3e\n", error, effect);
  ZT_CHECK(effect > 1e-2);  // the adapters change the answer
  ZT_CHECK(error < 1e-5);   // and the branch gives the merged answer, up to float32 rounding
  ZT_CHECK(error < effect * 1e-3);
}

ZT_TEST(ltx25_adapter, a_layer_without_rotation_and_a_wider_block_agree_too) {
  BlockDims dims = small_dims();
  dims.dim = 64;
  dims.context_dim = 64;
  dims.heads = 4;
  dims.head_dim = 16;
  dims.ff_dim = 128;
  Lcg rng(21);
  Weights weights(dims, 0, 23);  // no rotation anywhere
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    weights.add(slot, make_adapter(rng, shape_of(slot, dims), 4, 0.4));
  }
  Weights merged = weights.merged();
  host::Context ctx = plugin_context();
  for (const auto& [tokens, context_tokens] : {std::pair<std::uint32_t, std::uint32_t>{1, 1}, {5, 9}, {9, 2}}) {
    const Inputs inputs = make_inputs(dims, tokens, context_tokens, 100 + tokens);
    const double error = rel_l2(run_fresh(ctx, dims, DType::F32, weights, inputs), run_fresh(ctx, dims, DType::F32, merged, inputs));
    if (!(error < 1e-5)) zt::record_failure(__FILE__, __LINE__, strf("%u tokens, %u context tokens: branch against merged %.3g", tokens, context_tokens, error));
  }
}

ZT_TEST(ltx25_adapter, a_factor_of_zero_and_an_empty_stack_change_nothing_bit_for_bit) {
  const BlockDims dims = small_dims();
  Lcg rng(9);
  Weights plain(dims, 16, 3);
  Weights zeroed = plain;
  for (const LinearSlot slot : kSomeLayers) zeroed.add(slot, make_adapter(rng, shape_of(slot, dims), 4, 0.0));
  const Inputs inputs = make_inputs(dims, 5, 4, 13);
  host::Context ctx = plugin_context();
  const std::vector<float> want = run_fresh(ctx, dims, DType::F32, plain, inputs);
  ZT_CHECK(same_bits(run_fresh(ctx, dims, DType::F32, zeroed, inputs), want));
  ZT_CHECK(zeroed.asked == kLinearSlotCount);  // and the block did ask every layer
}

ZT_TEST(ltx25_adapter, a_reloaded_block_carries_the_new_blocks_adapters_whatever_their_rank_and_not_the_old_ones) {
  const BlockDims dims = small_dims();
  Lcg rng(31);
  Weights base(dims, 16, 17);
  const Inputs inputs = make_inputs(dims, 6, 3, 19);
  host::Context ctx = plugin_context();
  const std::vector<float> none = run_fresh(ctx, dims, DType::F32, base, inputs);

  // the block is made with adapters of rank 2 on three layers ...
  Weights first = base;
  for (const LinearSlot slot : {LinearSlot::Attn1Q, LinearSlot::Attn1V, LinearSlot::FfIn}) first.add(slot, make_adapter(rng, shape_of(slot, dims), 2, 0.5));
  // ... then reloaded with rank 8 on four layers (the buffers made for rank 2 are replaced) ...
  Weights second = base;
  for (const LinearSlot slot : {LinearSlot::Attn1Q, LinearSlot::Attn1Out, LinearSlot::Attn2V, LinearSlot::FfIn}) {
    second.add(slot, make_adapter(rng, shape_of(slot, dims), 8, 0.5));
  }
  second.add(LinearSlot::Attn1Q, make_adapter(rng, shape_of(LinearSlot::Attn1Q, dims), 1, 0.3));
  // ... then with rank 3 on one (smaller than the buffers: kept) ...
  Weights third = base;
  third.add(LinearSlot::FfOut, make_adapter(rng, shape_of(LinearSlot::FfOut, dims), 3, -0.6));
  // ... then with none

  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, first);
  ZT_REQUIRE_OK(block);
  Weights first_merged = first.merged(), second_merged = second.merged(), third_merged = third.merged();
  const std::vector<float> first_want = run_fresh(ctx, dims, DType::F32, first_merged, inputs);
  const std::vector<float> second_want = run_fresh(ctx, dims, DType::F32, second_merged, inputs);
  const std::vector<float> third_want = run_fresh(ctx, dims, DType::F32, third_merged, inputs);
  ZT_CHECK(rel_l2(none, first_want) > 1e-3);
  ZT_CHECK(rel_l2(first_want, second_want) > 1e-3);
  ZT_CHECK(rel_l2(second_want, third_want) > 1e-3);

  ZT_CHECK(rel_l2(run(block.value(), inputs), first_want) < 1e-5);
  ZT_REQUIRE_OK(block.value().reload(second));
  ZT_CHECK(rel_l2(run(block.value(), inputs), second_want) < 1e-5);
  ZT_REQUIRE_OK(block.value().reload(third));
  ZT_CHECK(rel_l2(run(block.value(), inputs), third_want) < 1e-5);
  ZT_REQUIRE_OK(block.value().reload(base));
  ZT_CHECK(same_bits(run(block.value(), inputs), none));  // nothing of the earlier adapters is left behind
  // and back again: a reload after the branches were emptied makes them again
  ZT_REQUIRE_OK(block.value().reload(second));
  ZT_CHECK(rel_l2(run(block.value(), inputs), second_want) < 1e-5);
}

ZT_TEST(ltx25_adapter, bfloat16_activations_and_factors_stay_close_to_the_merged_block) {
  const BlockDims dims = small_dims();
  Lcg rng(41);
  Weights weights(dims, 16, 43);
  // one adapter stored as float32 (converted to bfloat16 for the device) and one stored as bfloat16 (read as it is)
  weights.add(LinearSlot::Attn1Q, make_adapter(rng, shape_of(LinearSlot::Attn1Q, dims), 4, 0.5, DType::F32));
  weights.add(LinearSlot::Attn1Out, make_adapter(rng, shape_of(LinearSlot::Attn1Out, dims), 4, 0.5, DType::BF16));
  weights.add(LinearSlot::FfIn, make_adapter(rng, shape_of(LinearSlot::FfIn, dims), 4, 0.5, DType::BF16));
  weights.add(LinearSlot::Attn1Gate, make_adapter(rng, shape_of(LinearSlot::Attn1Gate, dims), 4, 0.5, DType::BF16));
  Weights merged = weights.merged();
  Weights plain = weights;
  plain.clear();
  const Inputs inputs = make_inputs(dims, 6, 3, 47);
  host::Context ctx = plugin_context();
  const std::vector<float> branched = run_fresh(ctx, dims, DType::BF16, weights, inputs);
  const std::vector<float> reference = run_fresh(ctx, dims, DType::BF16, merged, inputs);
  const std::vector<float> without = run_fresh(ctx, dims, DType::BF16, plain, inputs);
  const double error = rel_l2(branched, reference);
  const double effect = rel_l2(without, reference);
  std::printf("  bfloat16 block: branch against merged %.3e, the adapters move the output by %.3e\n", error, effect);
  ZT_CHECK(effect > 2e-2);
  ZT_CHECK(error < 3e-2);  // bfloat16 keeps 8 bits: the two orders of rounding differ by a few of them
  ZT_CHECK(error < effect * 0.5);
}

ZT_TEST(ltx25_adapter, factors_that_do_not_fit_the_layer_are_refused_by_layer_and_adapter) {
  const BlockDims dims = small_dims();
  Lcg rng(51);
  host::Context ctx = plugin_context();
  const auto refused = [&](Weights& weights, const char* part, const char* layer) {
    Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, weights);
    ZT_REQUIRE(!block);
    const std::string& message = block.error().message;
    if (message.find(part) == std::string::npos || message.find(layer) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("expected '%s' and '%s' in: %s", part, layer, message.c_str()));
    }
  };

  {  // factors made for another layer's shape (the feed-forward's: the attention's layers of this small block are all square)
    Weights weights(dims, 16, 1);
    weights.add(LinearSlot::Attn2K, make_adapter(rng, shape_of(LinearSlot::FfIn, dims), 2, 1.0));
    refused(weights, "adapter 1: its factors take", "attn2.to_k");
  }
  {  // the second adapter of a stack is the wrong one: it is named by its place
    Weights weights(dims, 16, 1);
    weights.add(LinearSlot::FfIn, make_adapter(rng, shape_of(LinearSlot::FfIn, dims), 2, 1.0));
    weights.add(LinearSlot::FfIn, make_adapter(rng, shape_of(LinearSlot::FfOut, dims), 2, 1.0));
    refused(weights, "adapter 2", "ff.net.0.proj");
  }
  {  // a factor that is not a number
    Weights weights(dims, 16, 1);
    weights.add(LinearSlot::Attn1K, make_adapter(rng, shape_of(LinearSlot::Attn1K, dims), 2, std::nan("")));
    refused(weights, "not a finite number", "attn1.to_k");
  }
  {  // a rank of 0
    Weights weights(dims, 16, 1);
    auto empty = std::make_shared<Adapter>();
    empty->in = shape_of(LinearSlot::Attn1V, dims).in;
    empty->out = shape_of(LinearSlot::Attn1V, dims).out;
    weights.add(LinearSlot::Attn1V, empty);
    refused(weights, "rank 0", "attn1.to_v");
  }
  {  // factors whose bytes are not the shape's
    Weights weights(dims, 16, 1);
    auto adapter = std::make_shared<Adapter>(*make_adapter(rng, shape_of(LinearSlot::Attn1Q, dims), 4, 1.0));
    auto cut = std::make_shared<Adapter>(*adapter);
    cut->a.resize(cut->a.size() - 1);
    weights.add(LinearSlot::Attn1Q, cut);
    refused(weights, "bytes", "attn1.to_q");
  }
  {  // a source that cannot say what a layer carries
    Weights weights(dims, 16, 1);
    weights.fail_adapters = true;
    refused(weights, "synthetic adapter failure", "adapters");
  }
}

ZT_TEST(ltx25_adapter, a_reload_that_refuses_the_adapters_says_why) {
  const BlockDims dims = small_dims();
  Lcg rng(61);
  host::Context ctx = plugin_context();
  Weights base(dims, 16, 5);
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, base);
  ZT_REQUIRE_OK(block);
  Weights wrong = base;
  wrong.add(LinearSlot::Attn1Q, make_adapter(rng, shape_of(LinearSlot::FfOut, dims), 2, 1.0));
  const Status refused = block.value().reload(wrong);
  ZT_REQUIRE(!refused.ok());
  ZT_CHECK(refused.error().message.find("attn1.to_q") != std::string::npos);
  ZT_CHECK(refused.error().message.find("adapter 1") != std::string::npos);
}

// ================================================================================== the weight sources that carry the adapters

namespace {

// What the provider was asked, and what it holds.
class MapProvider final : public AdapterProvider {
 public:
  std::vector<LowRankFactors> layers(std::string_view module) const override {
    asked.emplace_back(module);
    const auto it = held.find(std::string(module));
    return it == held.end() ? std::vector<LowRankFactors>{} : it->second;
  }
  mutable std::vector<std::string> asked;
  std::map<std::string, std::vector<LowRankFactors>> held;
};

LowRankFactors marker(std::uint32_t rank, double factor) {
  LowRankFactors f;
  f.rank = rank;
  f.in_features = 7;
  f.out_features = 9;
  f.storage = DType::F32;
  f.factor = factor;
  return f;
}

class FakeBlock final : public BlockWeightSource {
 public:
  explicit FakeBlock(std::uint32_t tag) : tag_(tag) {}
  Result<LinearWeights> linear(LinearSlot) override {
    LinearWeights w;
    w.out_features = tag_;
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot) override { return std::vector<float>{static_cast<float>(tag_)}; }

 private:
  std::uint32_t tag_;
};

class FakeCross final : public CrossWeightSource {
 public:
  explicit FakeCross(std::uint32_t tag) : tag_(tag) {}
  Result<LinearWeights> linear(CrossDirection, CrossLinearSlot) override {
    LinearWeights w;
    w.out_features = tag_;
    return w;
  }
  Result<std::vector<float>> vector(CrossDirection, CrossVectorSlot) override { return std::vector<float>{static_cast<float>(tag_)}; }
  Result<std::vector<float>> table(Stream) override { return std::vector<float>{static_cast<float>(tag_), 1.0F}; }

 private:
  std::uint32_t tag_;
};

class FakeStream final : public ModelWeightSource {
 public:
  explicit FakeStream(std::uint32_t tag) : tag_(tag) {}
  Result<LinearWeights> head_linear(HeadLinear) override {
    LinearWeights w;
    w.out_features = tag_;
    return w;
  }
  Result<std::vector<float>> output_table() override { return std::vector<float>{static_cast<float>(tag_)}; }
  Result<std::unique_ptr<BlockWeightSource>> block(std::uint32_t index) override {
    return std::unique_ptr<BlockWeightSource>(std::make_unique<FakeBlock>(tag_ + index));
  }

 private:
  std::uint32_t tag_;
};

class FakeJoint final : public JointModelWeightSource {
 public:
  ModelWeightSource& stream(Stream which) override { return which == Stream::Video ? static_cast<ModelWeightSource&>(video) : audio; }
  Result<LinearWeights> cross_head_linear(Stream which, CrossHeadLinear) override {
    LinearWeights w;
    w.out_features = which == Stream::Video ? 11 : 12;
    return w;
  }
  Result<std::unique_ptr<CrossWeightSource>> cross_block(std::uint32_t index) override {
    return std::unique_ptr<CrossWeightSource>(std::make_unique<FakeCross>(500 + index));
  }
  void will_need_block(std::uint32_t index) override { needed.push_back(index); }

  FakeStream video{100};
  FakeStream audio{200};
  std::vector<std::uint32_t> needed;
};

std::string asked_last(const MapProvider& provider) { return provider.asked.empty() ? std::string("<nothing>") : provider.asked.back(); }

}  // namespace

ZT_TEST(ltx25_adapter, the_wrapping_sources_ask_for_each_layer_by_the_checkpoints_own_name_and_pass_every_weight_through) {
  FakeJoint inner;
  MapProvider provider;
  AdaptedJointSource joint(inner, provider);

  // the head layers, by stream
  ZT_CHECK(joint.stream(Stream::Video).head_adapters(HeadLinear::Patchify).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("patchify_proj"));
  ZT_CHECK(joint.stream(Stream::Audio).head_adapters(HeadLinear::ProjOut).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("audio_proj_out"));
  ZT_CHECK(joint.stream(Stream::Video).head_adapters(HeadLinear::TimeModulation).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("adaln_single.linear"));
  ZT_CHECK(joint.stream(Stream::Audio).head_adapters(HeadLinear::PromptEmbed1).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("audio_prompt_adaln_single.emb.timestep_embedder.linear_1"));
  // and the two streams' own weights are the inner source's
  ZT_CHECK_EQ(joint.stream(Stream::Video).head_linear(HeadLinear::Patchify).value().out_features, 100U);
  ZT_CHECK_EQ(joint.stream(Stream::Audio).head_linear(HeadLinear::Patchify).value().out_features, 200U);
  ZT_CHECK_EQ(joint.stream(Stream::Audio).output_table().value().front(), 200.0F);

  // the cross heads
  ZT_CHECK(joint.cross_head_adapters(Stream::Video, CrossHeadLinear::GateModulation).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("av_ca_a2v_gate_adaln_single.linear"));
  ZT_CHECK(joint.cross_head_adapters(Stream::Audio, CrossHeadLinear::ScaleShiftEmbed2).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2"));
  ZT_CHECK_EQ(joint.cross_head_linear(Stream::Audio, CrossHeadLinear::GateEmbed1).value().out_features, 12U);

  // a block of each stream
  Result<std::unique_ptr<BlockWeightSource>> video_block = joint.stream(Stream::Video).block(7);
  Result<std::unique_ptr<BlockWeightSource>> audio_block = joint.stream(Stream::Audio).block(7);
  ZT_REQUIRE_OK(video_block);
  ZT_REQUIRE_OK(audio_block);
  struct Expect {
    LinearSlot slot;
    const char* video;
    const char* audio;
  };
  const Expect expected[] = {
      {LinearSlot::Attn1Q, "transformer_blocks.7.attn1.to_q", "transformer_blocks.7.audio_attn1.to_q"},
      {LinearSlot::Attn1Out, "transformer_blocks.7.attn1.to_out.0", "transformer_blocks.7.audio_attn1.to_out.0"},
      {LinearSlot::Attn1Gate, "transformer_blocks.7.attn1.to_gate_logits", "transformer_blocks.7.audio_attn1.to_gate_logits"},
      {LinearSlot::Attn2K, "transformer_blocks.7.attn2.to_k", "transformer_blocks.7.audio_attn2.to_k"},
      {LinearSlot::FfIn, "transformer_blocks.7.ff.net.0.proj", "transformer_blocks.7.audio_ff.net.0.proj"},
      {LinearSlot::FfOut, "transformer_blocks.7.ff.net.2", "transformer_blocks.7.audio_ff.net.2"},
  };
  for (const Expect& e : expected) {
    ZT_CHECK(video_block.value()->adapters(e.slot).value().empty());
    ZT_CHECK_EQ(asked_last(provider), std::string(e.video));
    ZT_CHECK(audio_block.value()->adapters(e.slot).value().empty());
    ZT_CHECK_EQ(asked_last(provider), std::string(e.audio));
  }
  // the block's own weights are the inner block's: block 7 of the video stream is 100 + 7, of the audio stream 200 + 7
  ZT_CHECK_EQ(video_block.value()->linear(LinearSlot::FfOut).value().out_features, 107U);
  ZT_CHECK_EQ(audio_block.value()->linear(LinearSlot::FfOut).value().out_features, 207U);
  ZT_CHECK_EQ(video_block.value()->vector(VectorSlot::ScaleShiftTable).value().front(), 107.0F);

  // the cross attention of a block
  Result<std::unique_ptr<CrossWeightSource>> cross = joint.cross_block(9);
  ZT_REQUIRE_OK(cross);
  ZT_CHECK(cross.value()->adapters(CrossDirection::VideoToAudio, CrossLinearSlot::Gate).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("transformer_blocks.9.video_to_audio_attn.to_gate_logits"));
  ZT_CHECK(cross.value()->adapters(CrossDirection::AudioToVideo, CrossLinearSlot::Out).value().empty());
  ZT_CHECK_EQ(asked_last(provider), std::string("transformer_blocks.9.audio_to_video_attn.to_out.0"));
  ZT_CHECK_EQ(cross.value()->linear(CrossDirection::AudioToVideo, CrossLinearSlot::Query).value().out_features, 509U);
  ZT_CHECK_EQ(cross.value()->table(Stream::Audio).value().front(), 509.0F);

  // a hint passes through
  joint.will_need_block(4);
  ZT_CHECK_EQ(inner.needed.size(), std::size_t{1});
  ZT_CHECK_EQ(inner.needed.front(), 4U);

  // what the provider holds comes out as it is, in its order
  provider.held["transformer_blocks.7.attn1.to_q"] = {marker(2, 0.5), marker(5, -1.0)};
  const Result<std::vector<LowRankFactors>> held = video_block.value()->adapters(LinearSlot::Attn1Q);
  ZT_REQUIRE_OK(held);
  ZT_REQUIRE_EQ(held.value().size(), std::size_t{2});
  ZT_CHECK_EQ(held.value()[0].rank, 2U);
  ZT_CHECK_EQ(held.value()[1].rank, 5U);
  ZT_CHECK_EQ(held.value()[1].factor, -1.0);
  // and an audio layer of the same number is not that one
  ZT_CHECK(audio_block.value()->adapters(LinearSlot::Attn1Q).value().empty());
}

ZT_TEST(ltx25_adapter, the_modules_the_joint_model_can_apply_an_adapter_to_are_the_22b_models_1660) {
  const std::vector<std::string> names = adapter_module_names(JointDims{});
  // 48 blocks of 12 + 12 layers of the two streams and 2 x 5 of the cross attention, and the heads: 8 per stream and 6 cross heads per stream
  ZT_CHECK_EQ(names.size(), std::size_t{48 * (12 + 12 + 10) + 2 * (8 + 6)});
  ZT_CHECK_EQ(names.size(), std::size_t{1660});
  ZT_CHECK(std::is_sorted(names.begin(), names.end()));
  ZT_CHECK(std::adjacent_find(names.begin(), names.end()) == names.end());
  const auto has = [&](const char* name) { return std::binary_search(names.begin(), names.end(), std::string(name)); };
  ZT_CHECK(has("transformer_blocks.0.attn1.to_q"));
  ZT_CHECK(has("transformer_blocks.47.audio_ff.net.2"));
  ZT_CHECK(has("transformer_blocks.12.audio_to_video_attn.to_k"));
  ZT_CHECK(has("transformer_blocks.12.video_to_audio_attn.to_gate_logits"));
  ZT_CHECK(has("patchify_proj"));
  ZT_CHECK(has("audio_proj_out"));
  ZT_CHECK(has("adaln_single.emb.timestep_embedder.linear_2"));
  ZT_CHECK(has("audio_prompt_adaln_single.linear"));
  ZT_CHECK(has("av_ca_v2a_gate_adaln_single.linear"));
  ZT_CHECK(!has("transformer_blocks.48.attn1.to_q"));  // there are 48 blocks
  ZT_CHECK(!has("text_embedding_projection.video_aggregate_embed"));
  // a model of fewer layers has fewer names
  JointDims small;
  small.video.layers = 3;
  small.audio.layers = 3;
  ZT_CHECK_EQ(adapter_module_names(small).size(), std::size_t{3 * 34 + 28});
}
