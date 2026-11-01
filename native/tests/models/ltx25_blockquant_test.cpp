// The Q6_K layers of a GGUF checkpoint inside an LTX 2.5 block, with no checkpoint: layers are random Q6_K blocks, and
// the block that decodes them on the device (ABI 1.15's DEQUANT_Q6_K through StageOps' BlockQuant standby and refill)
// must produce the very bytes the block that is handed the host decode of the same blocks produces, because the device
// product and the host product are the same ggml product rounded once. The mock backend runs the production host
// reference of the operation, so this pins the wiring (which layers take which way, what the counts say, what a bad
// block count refuses), not the kernel; the kernel's own bits are hip_dequant_q6_k_test's and the real pipeline's.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

class Lcg {
 public:
  explicit Lcg(std::uint64_t seed) : state_(seed * 2862933555777941757ULL + 3037000493ULL) {}
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }
  std::uint32_t bits() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state_ >> 32);
  }

 private:
  std::uint64_t state_;
};

std::vector<float> random_floats(Lcg& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (float& v : out) v = static_cast<float>(rng.next() * scale);
  return out;
}

// Every width a multiple of 256, as a Q6_K layer needs: this is the smallest block the format can hold.
BlockDims q6k_dims() {
  BlockDims d;
  d.dim = 256;
  d.heads = 4;
  d.head_dim = 64;
  d.ff_dim = 512;
  d.context_dim = 256;
  d.norm_eps = 1e-6F;
  return d;
}

struct Shape {
  std::uint32_t out;
  std::uint32_t in;
};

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

// One set of layers, held three ways: the Q6_K blocks, and their decode. The blocks are random bytes with a sane
// scale, so the decode is whatever the ggml product makes of them; the test never writes a quantizer, which would be
// a second definition of the format to keep honest.
struct LayerSet {
  struct Layer {
    std::uint32_t out{0};
    std::uint32_t in{0};
    std::vector<std::byte> blocks;
    std::vector<float> decoded;
    std::vector<float> bias;
  };
  std::array<Layer, kLinearSlotCount> linears;
  std::array<std::vector<float>, kVectorSlotCount> vectors;
};

LayerSet make_layers(const BlockDims& d, std::uint64_t seed) {
  Lcg rng(seed);
  LayerSet set;
  for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
    const auto slot = static_cast<LinearSlot>(i);
    const Shape s = shape_of(slot, d);
    LayerSet::Layer& w = set.linears[i];
    w.out = s.out;
    w.in = s.in;
    const std::size_t n_blocks = static_cast<std::size_t>(s.out) * (s.in / 256);
    w.blocks.resize(n_blocks * kQ6KBlockBytes);
    for (std::size_t b = 0; b < n_blocks; ++b) {
      std::byte* block = w.blocks.data() + b * kQ6KBlockBytes;
      for (std::size_t k = 0; k < 192; ++k) block[k] = static_cast<std::byte>(rng.bits() & 0xFF);
      for (std::size_t k = 0; k < 16; ++k) block[192 + k] = static_cast<std::byte>((static_cast<int>(rng.bits() % 13) - 6));
      const std::uint16_t d_bits = f32_to_f16(0.02F);
      block[208] = static_cast<std::byte>(d_bits & 0xFF);
      block[209] = static_cast<std::byte>(d_bits >> 8);
    }
    w.decoded.resize(static_cast<std::size_t>(s.out) * s.in); if (const Status st = dequantize_q6_k(w.blocks, w.decoded); !st.ok()) std::abort();
    const bool ff = slot == LinearSlot::FfIn || slot == LinearSlot::FfOut;
    if (!ff) w.bias = random_floats(rng, s.out, 0.2);
  }
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const auto slot = static_cast<VectorSlot>(i);
    if (slot == VectorSlot::ScaleShiftTable) {
      set.vectors[i] = random_floats(rng, 9ULL * d.dim, 0.3);
    } else if (slot == VectorSlot::PromptScaleShiftTable) {
      set.vectors[i] = random_floats(rng, 2ULL * d.context_dim, 0.3);
    } else {
      set.vectors[i] = random_floats(rng, static_cast<std::size_t>(d.heads) * d.head_dim, 0.2);
      for (float& v : set.vectors[i]) v += 1.0F;
    }
  }
  return set;
}

// A source that hands the layers out as a GGUF file stores them, with the host decode behind linear_encoded for the
// runs that ask to decode on the host (as GgufBlockSource holds it).
class GgufStyleSource final : public BlockWeightSource {
 public:
  explicit GgufStyleSource(const LayerSet& set) : set_(set) {}

  Result<LinearWeights> linear(LinearSlot slot) override {
    const LayerSet::Layer& w = set_.linears[static_cast<std::size_t>(slot)];
    LinearWeights out;
    out.out_features = w.out;
    out.in_features = w.in;
    out.weight = w.decoded;
    out.bias = w.bias;
    return out;
  }

  Result<BlockQuantLinear> linear_blockquant(LinearSlot slot) override {
    const LayerSet::Layer& w = set_.linears[static_cast<std::size_t>(slot)];
    BlockQuantLinear out;
    out.out_features = w.out;
    out.in_features = w.in;
    out.blocks = std::span<const std::byte>(blocks_of(slot));
    out.bias = w.bias;
    return out;
  }

  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override {
    const LayerSet::Layer& w = set_.linears[static_cast<std::size_t>(slot)];
    EncodedLinear out;
    out.out_features = w.out;
    out.in_features = w.in;
    out.storage = storage;
    out.bias = w.bias;
    const std::size_t n = w.decoded.size();
    if (storage == DType::F32) {
      out.weight_bytes = n * 4;
      out.weight = std::make_unique<std::byte[]>(out.weight_bytes);
      std::memcpy(out.weight.get(), w.decoded.data(), out.weight_bytes);
    } else if (storage == DType::BF16) {
      out.weight_bytes = n * 2;
      out.weight = std::make_unique<std::byte[]>(out.weight_bytes);
      for (std::size_t k = 0; k < n; ++k) {
        const std::uint16_t bits = f32_to_bf16(w.decoded[k]);
        out.weight[2 * k] = static_cast<std::byte>(bits & 0xFF);
        out.weight[2 * k + 1] = static_cast<std::byte>(bits >> 8);
      }
    } else {
      return make_error(Errc::Unsupported, strf("storage type %u is not one this source writes", static_cast<unsigned>(storage)));
    }
    return out;
  }

  Result<std::vector<float>> vector(VectorSlot slot) override { return set_.vectors[static_cast<std::size_t>(slot)]; }

  const std::vector<std::byte>& blocks_of(LinearSlot slot) const { return set_.linears[static_cast<std::size_t>(slot)].blocks; }

 private:
  const LayerSet& set_;
};

// The same layers with no blocks at all: what a host-decode-only run is handed.
class DecodedOnlySource final : public BlockWeightSource {
 public:
  explicit DecodedOnlySource(GgufStyleSource& inner) : inner_(inner) {}
  Result<LinearWeights> linear(LinearSlot slot) override { return inner_.linear(slot); }
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override { return inner_.linear_encoded(slot, storage); }
  Result<std::vector<float>> vector(VectorSlot slot) override { return inner_.vector(slot); }

 private:
  GgufStyleSource& inner_;
};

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

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void set_cache_budget(const char* value) {
#if defined(_WIN32)
  _putenv_s("ZETHUS_Q6K_CACHE_MB", value);
#else
  if (value != nullptr && *value != '\0') {
    setenv("ZETHUS_Q6K_CACHE_MB", value, 1);
  } else {
    unsetenv("ZETHUS_Q6K_CACHE_MB");
  }
#endif
}

void set_decode_choice(const char* value) {
#if defined(_WIN32)
  _putenv_s("ZETHUS_WEIGHT_DECODE", value);
#else
  if (value != nullptr && *value != '\0') {
    setenv("ZETHUS_WEIGHT_DECODE", value, 1);
  } else {
    unsetenv("ZETHUS_WEIGHT_DECODE");
  }
#endif
}

}  // namespace

ZT_TEST(ltx25_blockquant, layers_decoded_on_the_device_are_the_host_decodes_bytes) {
  const BlockDims dims = q6k_dims();
  const LayerSet set = make_layers(dims, 7);
  GgufStyleSource gguf(set);
  DecodedOnlySource decoded(gguf);
  const Inputs inputs = make_inputs(dims, 5, 3, 11);

  host::Context ctx = mock_context();
  // create holds the first block's host decode (as it does for every source); reload is where a streamed block's
  // layers are read, and where the Q6_K blocks must take the device way.
  Result<Ltx25Block> device_block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(device_block);
  ZT_REQUIRE_OK(device_block.value().reload(gguf));
  // Every layer took the device way, and none fell back to the host decode the source also holds.
  ZT_CHECK_EQ(device_block.value().weight_decode_counts().device_layers, static_cast<std::size_t>(kLinearSlotCount));
  ZT_CHECK_EQ(device_block.value().weight_decode_counts().host_layers, 0U);

  Result<Ltx25Block> host_block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(host_block);
  ZT_REQUIRE_OK(host_block.value().reload(decoded));
  ZT_CHECK_EQ(host_block.value().weight_decode_counts().host_layers, static_cast<std::size_t>(kLinearSlotCount));

  Result<BlockResult> device_run = device_block.value().run(inputs.view());
  ZT_REQUIRE_OK(device_run);
  Result<BlockResult> host_run = host_block.value().run(inputs.view());
  ZT_REQUIRE_OK(host_run);
  ZT_REQUIRE_EQ(device_run.value().x.size(), host_run.value().x.size());
  ZT_CHECK(std::memcmp(device_run.value().x.data(), host_run.value().x.data(), device_run.value().x.size() * sizeof(float)) == 0);
}

ZT_TEST(ltx25_blockquant, the_bf16_block_decodes_on_the_device_too) {
  const BlockDims dims = q6k_dims();
  const LayerSet set = make_layers(dims, 19);
  GgufStyleSource gguf(set);
  DecodedOnlySource decoded(gguf);
  const Inputs inputs = make_inputs(dims, 4, 2, 23);

  host::Context ctx = mock_context();
  Result<Ltx25Block> device_block = Ltx25Block::create(ctx, dims, DType::BF16, decoded);
  ZT_REQUIRE_OK(device_block);
  ZT_REQUIRE_OK(device_block.value().reload(gguf));
  ZT_CHECK_EQ(device_block.value().weight_decode_counts().device_layers, static_cast<std::size_t>(kLinearSlotCount));

  Result<Ltx25Block> host_block = Ltx25Block::create(ctx, dims, DType::BF16, decoded);
  ZT_REQUIRE_OK(host_block);
  ZT_REQUIRE_OK(host_block.value().reload(decoded));

  Result<BlockResult> device_run = device_block.value().run(inputs.view());
  ZT_REQUIRE_OK(device_run);
  Result<BlockResult> host_run = host_block.value().run(inputs.view());
  ZT_REQUIRE_OK(host_run);
  ZT_CHECK(std::memcmp(device_run.value().x.data(), host_run.value().x.data(), device_run.value().x.size() * sizeof(float)) == 0);
}

ZT_TEST(ltx25_blockquant, the_host_choice_never_touches_the_blocks) {
  const BlockDims dims = q6k_dims();
  const LayerSet set = make_layers(dims, 31);
  GgufStyleSource gguf(set);
  DecodedOnlySource decoded(gguf);
  const Inputs inputs = make_inputs(dims, 3, 2, 37);

  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(block);
  set_decode_choice("host");
  const Status reloaded = block.value().reload(gguf);
  set_decode_choice("");
  ZT_REQUIRE_OK(reloaded);
  ZT_CHECK_EQ(block.value().weight_decode_counts().device_layers, 0U);
  ZT_CHECK_EQ(block.value().weight_decode_counts().host_layers, static_cast<std::size_t>(kLinearSlotCount));
  Result<BlockResult> run = block.value().run(inputs.view());
  ZT_REQUIRE_OK(run);
}

ZT_TEST(ltx25_blockquant, the_resident_cache_decodes_the_same_bytes_again) {
  const BlockDims dims = q6k_dims();
  const LayerSet set = make_layers(dims, 53);
  GgufStyleSource gguf(set);
  DecodedOnlySource decoded(gguf);
  const Inputs inputs = make_inputs(dims, 3, 2, 59);

  host::Context ctx = mock_context();
  // The mock reports no device memory, so the cache is enabled by its diagnostic budget (the layers here are
  // well under a megabyte of blocks).
  set_cache_budget("64");
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(block);
  ZT_REQUIRE_OK(block.value().reload(gguf));
  Result<BlockResult> first = block.value().run(inputs.view());
  ZT_REQUIRE_OK(first);
  // The second reload finds every layer's blocks already resident and decodes from the cache copies.
  ZT_REQUIRE_OK(block.value().reload(gguf));
  set_cache_budget("");
  Result<BlockResult> second = block.value().run(inputs.view());
  ZT_REQUIRE_OK(second);
  ZT_CHECK(std::memcmp(first.value().x.data(), second.value().x.data(), first.value().x.size() * sizeof(float)) == 0);
  ZT_CHECK_EQ(block.value().weight_decode_counts().device_layers, static_cast<std::size_t>(2 * kLinearSlotCount));
}

ZT_TEST(ltx25_blockquant, the_resident_cache_holds_many_layers_in_few_buffers) {
  // Z-267: the cache used to allocate one device buffer per layer tensor, so a job-scale cache (some sixteen
  // hundred layers) cost that many device frees when the model went away - 1,956 frees, 232-241 ms of the
  // 245-255 ms cancel unwind on the judged cell. The entries now pack into slabs, so staging layer after layer
  // grows the stage's buffer count by slabs, not by layers, and a hit allocates nothing. The block's other
  // buffers are made by create and do not move between reloads, so the growth between reloads is the cache's.
  const BlockDims dims = q6k_dims();
  const LayerSet set_a = make_layers(dims, 61);
  const LayerSet set_b = make_layers(dims, 67);
  const LayerSet set_c = make_layers(dims, 71);
  GgufStyleSource gguf_a(set_a), gguf_b(set_b), gguf_c(set_c);
  DecodedOnlySource decoded(gguf_a);
  const Inputs inputs = make_inputs(dims, 3, 2, 73);

  host::Context ctx = mock_context();
  set_cache_budget("64");
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(block);
  ZT_REQUIRE_OK(block.value().reload(gguf_a));
  Result<BlockResult> first = block.value().run(inputs.view());
  ZT_REQUIRE_OK(first);
  const std::uint64_t buffers_a = ctx.allocation_stats().live_buffers;

  // Two more whole layer sets go resident: 2 * kLinearSlotCount new entries, in (at this size) the one slab.
  ZT_REQUIRE_OK(block.value().reload(gguf_b));
  ZT_REQUIRE_OK(block.value().run(inputs.view()));
  ZT_REQUIRE_OK(block.value().reload(gguf_c));
  Result<BlockResult> third = block.value().run(inputs.view());
  ZT_REQUIRE_OK(third);
  const std::uint64_t buffers_c = ctx.allocation_stats().live_buffers;
  ZT_CHECK(buffers_c - buffers_a <= 4);
  ZT_CHECK_EQ(block.value().weight_decode_counts().device_layers, static_cast<std::size_t>(3 * kLinearSlotCount));

  // A set that is already resident is a hit: no new entry, no new buffer, and the same bytes decode.
  ZT_REQUIRE_OK(block.value().reload(gguf_a));
  set_cache_budget("");
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, buffers_c);
  Result<BlockResult> again = block.value().run(inputs.view());
  ZT_REQUIRE_OK(again);
  ZT_CHECK(std::memcmp(first.value().x.data(), again.value().x.data(), first.value().x.size() * sizeof(float)) == 0);
}

ZT_TEST(ltx25_blockquant, a_layer_with_the_wrong_number_of_blocks_is_refused) {
  const BlockDims dims = q6k_dims();
  LayerSet set = make_layers(dims, 43);
  // One block short on the first layer: the byte count no longer matches the shape.
  set.linears[0].blocks.resize(set.linears[0].blocks.size() - kQ6KBlockBytes);
  GgufStyleSource gguf(set);
  DecodedOnlySource decoded(gguf);

  host::Context ctx = mock_context();
  Result<Ltx25Block> block = Ltx25Block::create(ctx, dims, DType::F32, decoded);
  ZT_REQUIRE_OK(block);
  ZT_CHECK_ERR(block.value().reload(gguf), Errc::InvalidArgument);

  // The host decode of the same layers is unaffected: the refusal is the blocks', not the weights'.
  ZT_REQUIRE_OK(block.value().reload(decoded));
}
