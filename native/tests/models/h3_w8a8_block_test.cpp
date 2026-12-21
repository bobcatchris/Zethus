// The W8A8 linear layers of the H3 block (Z-148), with no checkpoint: synthetic int8 layers through the mock backend plugin.
//
// A layer the checkpoint stores as int8 rows with one float32 scale per row (FastH3: qkv, out, fc1, fc2 and the VSA gate, ConvRot group 256)
// can run the way the engine runs it: ROTATE_QUANT_INT8 on the activation, an int8 x int8 -> int32 product against the rows as stored, and
// DEQUANT_ACC for the scales (ABI 1.9), in place of a bfloat16 weight decoded from the rows (W8A16, which rotates by a GEMM). The arithmetic
// of the operations is held by w8a8_ops_test (against its definitions) and hip_w8a8_test (the plugin on the card); what is checked here is
// the wiring of the block around them:
//   * the W8A8 block stays within bfloat16 and activation-quantization resolution of the float32 W8A16 block, stage by stage, and is not
//     the W8A16 block (the quantization is real), for the five layers and for the gate;
//   * Auto takes W8A8 where the source supplies the rows, the layer has ConvRot group 256 and no bias, the activations are bfloat16 and the
//     backend passes the probe; ZETHUS_H3_LINEAR and the option move that choice (the option wins); a layer that cannot run W8A8 runs
//     W8A16 beside the others, and forcing W8A8 where it cannot be is an error that names the layer;
//   * the rows of a product in chunks (ZETHUS_H3_INT8_CHUNK_ROWS) change nothing, bit for bit, and the scratch regrows over longer runs;
//   * a reload replaces the int8 rows and the scales in place, is the block made from the new weights bit for bit, counts its int8 layers
//     as int8_layers (the AdaLN layer is a float layer with a bias, and stays host-decoded), and refuses damaged, misshapen, biased or
//     foreign-group rows and a source without rows by the layer's name, then recovers;
//   * streaming ahead (ABI 1.10): a block's weights queued into a second set behind the run before it (H3Block::prefetch, after the mark
//     taken after the run that read that set) and switched to by activate_prefetched are the reloaded block bit for bit, over a chain of
//     blocks on one resident stream; a forgotten mark is refused by the backend and queues nothing, a prefetch replaces one that waits, one
//     that fails leaves nothing staged, and only a block of W8A8 layers streams ahead;
//   * the transformer that does it (TransformerOptions::prefetch_blocks), on a FastH3-shaped synthetic model: a step is the serial step
//     bit for bit, every block but the first is switched to ahead, a block that cannot stream ahead (a float layer, W8A16) and the
//     diagnostic variable keep the original sequence with the same values, and a cancel at any point of a step leaves a transformer whose next
//     step is the serial one;
//   * W4A8 layers (ABI 1.20, the h3_w4a8 suite at the end): a block whose four big layers are stored as 4-bit indices, E4M3 group scales, a
//     codebook and row scales is the W8A8 block of the int8 rows those decode to, to the bit, made, reloaded and streamed ahead (indices
//     decoded at the activation; with and without the resident cache), and a backend that declines DEQUANT_W4A8 has the host form the same rows.

//     step is the serial one.
//   * W4A8 layers (ABI 1.20, the h3_w4a8 suite at the end): a block whose four big layers are stored as 4-bit indices, E4M3 group scales, a codebook and row scales is
//     the W8A8 block of the int8 rows those decode to, to the bit, made, reloaded and streamed ahead (indices decoded at the activation; with and without the
//     resident cache), and a backend that declines DEQUANT_W4A8 has the host form the same rows.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/w4a8.hpp"
#include "h3_reference.hpp"
#include "h3_synthetic.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::h3;

namespace {

using namespace zethus::h3::ref;
using Mode = BlockOptions::Int8Linear;

// Two heads of 128 channels, a hidden width and a feed-forward width of 256: every int8 layer reads 256 columns, one ConvRot group, the
// smallest block the W8A8 operations take. The AdaLN layer reads the time embedding, 16 wide (a float layer with a bias, as the real one).
BlockDims w8a8_dims() {
  BlockDims d;
  d.hidden = 256;
  d.heads = 2;
  d.head_dim = 128;
  d.ffn = 256;
  d.time_dim = 16;
  d.rope_pairs = 48;
  d.norm_eps = 1e-5F;
  return d;
}

constexpr std::size_t index_of(LinearSlot slot) { return static_cast<std::size_t>(slot); }

// The layers of a block as the checkpoint stores them: int8 rows with one float32 scale per row, group 256, and the values those decode to.
// The AdaLN layer and the four vectors are SyntheticWeights'.
class W8A8Weights final : public BlockWeightSource {
 public:
  W8A8Weights(const BlockDims& d, std::uint64_t seed) : base_(d, seed) {
    Lcg rng(seed * 17 + 9);
    for (const LinearSlot slot : {LinearSlot::Qkv, LinearSlot::Out, LinearSlot::Fc1, LinearSlot::Fc2, LinearSlot::Gate}) {
      const Shape s = shape_of(slot, d);
      Stored& st = stored_[index_of(slot)];
      st.out = s.out;
      st.in = s.in;
      st.q.resize(static_cast<std::size_t>(s.out) * s.in);
      // every kind of value, the edge -128 included
      for (std::size_t k = 0; k < st.q.size(); ++k) {
        st.q[k] = k % 97 == 0 ? static_cast<std::int8_t>(-128) : static_cast<std::int8_t>(std::lround(rng.next() * 127.0));
      }
      st.scale.resize(s.out);
      for (float& v : st.scale) v = static_cast<float>((0.5 + 0.5 * std::fabs(rng.next())) * 1.6 / (std::sqrt(static_cast<double>(s.in)) * 64.0));
    }
  }

  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == LinearSlot::Adaln) {
      ++adaln_reads;
      return base_.linear(slot);
    }
    const Stored& st = stored_[index_of(slot)];
    LinearWeights w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = groups[index_of(slot)];
    w.weight.resize(st.q.size());
    for (std::size_t r = 0; r < st.out; ++r) {
      for (std::size_t c = 0; c < st.in; ++c) w.weight[r * st.in + c] = static_cast<float>(st.q[r * st.in + c]) * st.scale[r];
    }
    w.bias = biases[index_of(slot)];
    return w;
  }
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    ++rows_asked;
    if (slot == LinearSlot::Adaln || !offered[index_of(slot)]) return make_error(Errc::Unsupported, "this layer is stored as floats");
    const Stored& st = stored_[index_of(slot)];
    ltx25::QuantizedLinear w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = groups[index_of(slot)];
    w.q = st.q;
    w.scale = st.scale;
    w.bias = biases[index_of(slot)];
    if (edit != nullptr) {
      if (Status s = edit(slot, w); !s.ok()) return std::move(s).take_error();
    }
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

  // Gives the int8 layers (not AdaLN's, which is SyntheticWeights' own) a bias each, in float32, of values that matter next to the layer's outputs.
  void add_biases(std::uint64_t seed, double amplitude = 0.6) {
    Lcg rng(seed * 29 + 3);
    for (const LinearSlot slot : {LinearSlot::Qkv, LinearSlot::Out, LinearSlot::Fc1, LinearSlot::Fc2, LinearSlot::Gate}) {
      biases[index_of(slot)] = random_floats(rng, stored_[index_of(slot)].out, amplitude);
    }
  }

  std::array<std::vector<float>, kLinearSlotCount> biases{};  // empty: the layer has none (as the DiT's)
  std::array<bool, kLinearSlotCount> offered{{true, true, true, true, true, true}};  // false: Unsupported, a layer stored in a float type
  std::array<std::uint32_t, kLinearSlotCount> groups{{16, 256, 256, 256, 256, 256}};
  Status (*edit)(LinearSlot, ltx25::QuantizedLinear&){nullptr};  // changes what the rows say: damage, another shape, a bias
  int rows_asked{0};
  int adaln_reads{0};  // how often the AdaLN layer was asked for (the one layer the source stores as floats)

 private:
  struct Stored {
    std::uint32_t out{0}, in{0};
    std::vector<std::int8_t> q;
    std::vector<float> scale;
  };
  SyntheticWeights base_;
  std::array<Stored, kLinearSlotCount> stored_;
};

// An environment variable for the length of a scope (an empty value removes it).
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

// A provider that hands the block's value rows back as the attention (so that it can go on) and keeps the gate it was given.
class GateProvider final : public AttentionProvider {
 public:
  bool wants_gate() const override { return true; }
  Status attend(const AttentionCall& call) override {
    ++calls;
    const std::uint64_t elements = static_cast<std::uint64_t>(call.tokens) * call.heads * call.head_dim;
    std::vector<std::byte> raw(static_cast<std::size_t>(elements * dtype_size(call.activation)));
    if (Status s = call.context->synchronize(); !s.ok()) return s;
    if (call.gate == nullptr) return make_error(Errc::InvalidArgument, "no gate was handed to a provider that wants it");
    if (Status s = call.context->download(*call.gate, 0, raw); !s.ok()) return s;
    gate.assign(static_cast<std::size_t>(elements), 0.0F);
    for (std::size_t i = 0; i < gate.size(); ++i) {
      if (call.activation == DType::F32) {
        std::memcpy(&gate[i], raw.data() + i * sizeof(float), sizeof(float));
      } else {
        std::uint16_t bits;
        std::memcpy(&bits, raw.data() + i * sizeof(std::uint16_t), sizeof bits);
        gate[i] = bf16_to_f32(bits);
      }
    }
    if (Status s = call.context->download(*call.v, 0, raw); !s.ok()) return s;
    return call.context->upload(*call.out, 0, raw);
  }

  int calls{0};
  std::vector<float> gate;
};

// The same provider, asking the cancel it was handed once, first thing, the way the VSA module asks it when its scores are on the host.
class AskingProvider final : public AttentionProvider {
 public:
  bool wants_gate() const override { return true; }
  Status attend(const AttentionCall& call) override {
    ++calls;
    handed = call.cancel;
    if (call.cancel != nullptr && *call.cancel && (*call.cancel)()) return make_error(Errc::Cancelled, "the provider's own cancel");
    return inner.attend(call);
  }

  int calls{0};
  const std::function<bool()>* handed{nullptr};
  GateProvider inner;
};

// A mock device, one activation type, and the sequences the blocks of a test run over.
class Rig {
 public:
  explicit Rig(DType activation) : Rig(activation, mock_context()) {}
  Rig(DType activation, host::Context context) : act(activation), ctx(std::move(context)), dims(w8a8_dims()), seq(sequence(10)) {}

  // `tokens` split into three segments of different AdaLN rows (10 is the layout of three_segments()); a run of fewer than 10 is one segment
  Sequence sequence(std::uint32_t tokens) const {
    if (tokens < 10) return make_sequence(dims, tokens, 2, {{0, tokens, 1}}, 141 + tokens);
    const std::uint32_t a = tokens * 3 / 10, b = tokens * 2 / 10;
    return make_sequence(dims, tokens, 2, {{0, a, 1}, {a, b, 0}, {a + b, tokens - a - b, 5}}, 141 + tokens);
  }

  Result<H3Block> make(BlockWeightSource& from, Mode mode, bool with_gate = false,
                       BlockOptions::SwigluAcc swiglu = BlockOptions::SwigluAcc::Auto, bool int8_bias = false) {
    BlockOptions options;
    options.int8_linear = mode;
    options.swiglu_acc = swiglu;
    options.int8_bias = int8_bias;
    return H3Block::create(ctx, dims, act, from, options, true, with_gate);
  }

  Result<BlockResult> run(H3Block& block, const Sequence& s, bool capture = false, AttentionProvider* provider = nullptr,
                          const std::function<bool()>* cancel = nullptr) {
    Result<RopeTables> rope = RopeTables::create(ctx, dims, act, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    in.attention = provider != nullptr ? Attention::Provided : Attention::Dense;
    in.provider = provider;
    in.cancel = cancel;
    return block.run(in, capture);
  }

  std::vector<float> x(H3Block& block) {
    Result<BlockResult> r = run(block, seq);
    ZT_REQUIRE_OK(r);
    return r.value().x;
  }

  DType act;
  host::Context ctx;
  BlockDims dims;
  Sequence seq;
};

const std::vector<float>& stage_of(const BlockResult& result, const std::string& name) {
  for (const BlockStage& stage : result.stages) {
    if (stage.name == name) return stage.values;
  }
  zt::fatal(__FILE__, __LINE__, "the block did not report the stage '" + name + "'");
}

// ---------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_w8a8, the_w8a8_block_stays_near_the_float32_block_stage_by_stage_and_is_not_the_w8a16_block) {
  W8A8Weights weights(w8a8_dims(), 31);
  Rig reference_rig(DType::F32), rig(DType::BF16);
  Result<H3Block> reference = reference_rig.make(weights, Mode::W8A16);
  Result<H3Block> w8a16 = rig.make(weights, Mode::W8A16);
  Result<H3Block> w8a8 = rig.make(weights, Mode::W8A8);
  ZT_REQUIRE_OK(reference);
  ZT_REQUIRE_OK(w8a16);
  ZT_REQUIRE_OK(w8a8);
  Result<BlockResult> want = reference_rig.run(reference.value(), reference_rig.seq, true);
  Result<BlockResult> got16 = rig.run(w8a16.value(), rig.seq, true);
  Result<BlockResult> got8 = rig.run(w8a8.value(), rig.seq, true);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_OK(got16);
  ZT_REQUIRE_OK(got8);

  // The activation of an int8 layer is rounded to 255 levels a row (one part in 254 of the row's largest value) on top of bfloat16's
  // rounding; the bound is the one the bfloat16 block of h3_block_test is held to.
  for (const char* name : {"n1", "qkv", "core", "attn_out", "x1", "n2", "fc1", "act", "mlp_out", "out"}) {
    const double rel8 = rel_l2(stage_of(got8.value(), name), stage_of(want.value(), name));
    const double rel16 = rel_l2(stage_of(got16.value(), name), stage_of(want.value(), name));
    std::printf("  %-9s W8A8 rel_l2 %.3e   W8A16 rel_l2 %.3e\n", name, rel8, rel16);
    if (!(rel8 <= 5e-2)) zt::record_failure(__FILE__, __LINE__, strf("W8A8 stage %s: rel_l2 %.3e exceeds 5e-2", name, rel8));
  }
  // the quantization is real: the products are not the W8A16 ones
  ZT_CHECK(stage_of(got8.value(), "qkv") != stage_of(got16.value(), "qkv"));
  ZT_CHECK(stage_of(got8.value(), "fc1") != stage_of(got16.value(), "fc1"));
  ZT_CHECK(got8.value().x != got16.value().x);
  // and the rows before the first int8 layer are the same arithmetic: the normalised input does not know the mode
  ZT_CHECK(stage_of(got8.value(), "n1") == stage_of(got16.value(), "n1"));
  ZT_CHECK(stage_of(got8.value(), "adaln") == stage_of(got16.value(), "adaln"));
}

// The video VAE's layers all have a bias, which the DiT's do not. A W8A8 layer carries one only where the block is made to add it (after the
// dequantization, in a second rounding); without that every biased layer runs W8A16 as it always did.
ZT_TEST(h3_w8a8, a_w8a8_layer_with_a_bias_adds_it_after_the_dequantization_and_stays_near_the_float32_block) {
  const BlockDims d = w8a8_dims();
  W8A8Weights biased(d, 41), plain(d, 41);
  biased.add_biases(5);
  Rig reference_rig(DType::F32), rig(DType::BF16);
  Result<H3Block> reference = reference_rig.make(biased, Mode::W8A16);
  Result<H3Block> w8a16 = rig.make(biased, Mode::W8A16);
  Result<H3Block> w8a8 = rig.make(biased, Mode::W8A8, false, BlockOptions::SwigluAcc::Auto, /*int8_bias=*/true);
  Result<H3Block> unbiased = rig.make(plain, Mode::W8A8);
  ZT_REQUIRE_OK(reference);
  ZT_REQUIRE_OK(w8a16);
  ZT_REQUIRE_OK(w8a8);
  ZT_REQUIRE_OK(unbiased);
  Result<BlockResult> want = reference_rig.run(reference.value(), reference_rig.seq, true);
  Result<BlockResult> got16 = rig.run(w8a16.value(), rig.seq, true);
  Result<BlockResult> got8 = rig.run(w8a8.value(), rig.seq, true);
  Result<BlockResult> got_plain = rig.run(unbiased.value(), rig.seq, true);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_OK(got16);
  ZT_REQUIRE_OK(got8);
  ZT_REQUIRE_OK(got_plain);

  for (const char* name : {"qkv", "core", "attn_out", "x1", "fc1", "act", "mlp_out", "out"}) {
    const double rel8 = rel_l2(stage_of(got8.value(), name), stage_of(want.value(), name));
    const double rel16 = rel_l2(stage_of(got16.value(), name), stage_of(want.value(), name));
    const double rel_plain = rel_l2(stage_of(got_plain.value(), name), stage_of(want.value(), name));
    std::printf("  %-9s biased W8A8 rel_l2 %.3e   W8A16 %.3e   W8A8 with the biases dropped %.3e\n", name, rel8, rel16, rel_plain);
    if (!(rel8 <= 5e-2)) zt::record_failure(__FILE__, __LINE__, strf("biased W8A8 stage %s: rel_l2 %.3e exceeds 5e-2", name, rel8));
  }
  // the biases are really added: a block that drops them is far from the float32 one at the first biased product, and this one is not
  ZT_CHECK(rel_l2(stage_of(got_plain.value(), "qkv"), stage_of(want.value(), "qkv")) > 4.0 * rel_l2(stage_of(got8.value(), "qkv"), stage_of(want.value(), "qkv")));
  ZT_CHECK(rel_l2(stage_of(got_plain.value(), "fc1"), stage_of(want.value(), "fc1")) > 4.0 * rel_l2(stage_of(got8.value(), "fc1"), stage_of(want.value(), "fc1")));
  // and the quantization is real: the products are not the W8A16 ones
  ZT_CHECK(stage_of(got8.value(), "qkv") != stage_of(got16.value(), "qkv"));
  ZT_CHECK(got8.value().x != got16.value().x);

  // not asked for, a biased layer is what it was: Auto runs it W8A16, bit for bit the W8A16 block's, and forcing W8A8 on it is refused by the bias
  Result<H3Block> automatic = rig.make(biased, Mode::Auto);
  ZT_REQUIRE_OK(automatic);
  ZT_CHECK(rig.x(automatic.value()) == rig.x(w8a16.value()));
  ZT_CHECK_ERR_MSG(rig.make(biased, Mode::W8A8), Errc::Unsupported, "bias");
  // asked for with Auto, the layers are W8A8 (the block is the forced one, bit for bit)
  Result<H3Block> automatic_bias = rig.make(biased, Mode::Auto, false, BlockOptions::SwigluAcc::Auto, true);
  ZT_REQUIRE_OK(automatic_bias);
  ZT_CHECK(rig.x(automatic_bias.value()) == rig.x(w8a8.value()));
}

ZT_TEST(h3_w8a8, a_biased_fc1_takes_the_unfused_swiglu_whatever_the_option_says) {
  W8A8Weights biased(w8a8_dims(), 43);
  biased.add_biases(6);
  Rig rig(DType::BF16);
  // SWIGLU_ACC has no place to add a bias before the activation: with or without it asked for, the block is the four operations
  Result<H3Block> fused = rig.make(biased, Mode::W8A8, false, BlockOptions::SwigluAcc::On, true);
  Result<H3Block> chain = rig.make(biased, Mode::W8A8, false, BlockOptions::SwigluAcc::Off, true);
  ZT_REQUIRE_OK(fused);
  ZT_REQUIRE_OK(chain);
  ZT_CHECK(rig.x(fused.value()) == rig.x(chain.value()));
  // and without biases the fused operation is still the chain's bits, as before
  W8A8Weights plain(w8a8_dims(), 43);
  Result<H3Block> plain_fused = rig.make(plain, Mode::W8A8, false, BlockOptions::SwigluAcc::On, true);
  Result<H3Block> plain_chain = rig.make(plain, Mode::W8A8, false, BlockOptions::SwigluAcc::Off, true);
  ZT_REQUIRE_OK(plain_fused);
  ZT_REQUIRE_OK(plain_chain);
  ZT_CHECK(rig.x(plain_fused.value()) == rig.x(plain_chain.value()));
}

ZT_TEST(h3_w8a8, a_reload_of_biased_int8_rows_replaces_them_and_their_biases_in_place_and_a_change_of_bias_is_refused) {
  const BlockDims d = w8a8_dims();
  W8A8Weights a(d, 45), b(d, 46), plain(d, 47);
  a.add_biases(7);
  b.add_biases(8);
  Rig rig(DType::BF16);
  const auto fresh = [&](W8A8Weights& from) {
    Result<H3Block> block = rig.make(from, Mode::W8A8, false, BlockOptions::SwigluAcc::Auto, true);
    ZT_REQUIRE_OK(block);
    return rig.x(block.value());
  };
  const std::vector<float> out_a = fresh(a), out_b = fresh(b);
  ZT_CHECK(out_a != out_b);

  Result<H3Block> block = rig.make(a, Mode::W8A8, false, BlockOptions::SwigluAcc::Auto, true);
  ZT_REQUIRE_OK(block);
  ZT_CHECK(rig.x(block.value()) == out_a);
  ZT_REQUIRE_OK(block.value().reload(b));
  ZT_CHECK(rig.x(block.value()) == out_b);  // b's rows, scales AND biases, nothing of a
  ZT_REQUIRE_OK(block.value().reload(a));
  ZT_CHECK(rig.x(block.value()) == out_a);
  const H3Block::WeightDecodeCounts counts = block.value().weight_decode_counts();
  ZT_CHECK_EQ(counts.int8_layers, 8u);  // qkv, out, fc1 and fc2, loaded twice by the two reloads; biased layers are int8 layers

  // a layer that lost its biases, or gained one the block's does not have, is refused by the layer's name, and the block goes on
  {
    const Status s = block.value().reload(plain);
    ZT_CHECK(!s.ok());
    ZT_CHECK(zt::error_text(s).find("has no bias") != std::string::npos);
    ZT_CHECK(zt::error_text(s).find("attn.qkv_proj") != std::string::npos);
    ZT_REQUIRE_OK(block.value().reload(b));
    ZT_CHECK(rig.x(block.value()) == out_b);
  }
  {
    Result<H3Block> unbiased_block = rig.make(plain, Mode::W8A8, false, BlockOptions::SwigluAcc::Auto, true);
    ZT_REQUIRE_OK(unbiased_block);
    const Status s = unbiased_block.value().reload(a);
    ZT_CHECK(!s.ok());
    ZT_CHECK(zt::error_text(s).find("has a bias") != std::string::npos);
  }
  // a bias of the wrong length
  {
    W8A8Weights bad(d, 48);
    bad.add_biases(11);  // every layer has its bias: only fc2's is the wrong length
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc2) {
        w.bias.assign(w.out_features, 0.25F);
        w.bias.pop_back();  // one value short
      }
      return {};
    };
    const Status s = block.value().reload(bad);
    ZT_CHECK(!s.ok());
    ZT_CHECK(zt::error_text(s).find("mlp.fc2") != std::string::npos);
    ZT_CHECK(zt::error_text(s).find("bias values") != std::string::npos);
    ZT_REQUIRE_OK(block.value().reload(a));
    ZT_CHECK(rig.x(block.value()) == out_a);
  }
}

ZT_TEST(h3_w8a8, the_gate_layer_is_a_w8a8_layer_too) {
  W8A8Weights weights(w8a8_dims(), 32);
  Rig reference_rig(DType::F32), rig(DType::BF16);
  Result<H3Block> reference = reference_rig.make(weights, Mode::W8A16, true);
  Result<H3Block> w8a8 = rig.make(weights, Mode::W8A8, true);
  ZT_REQUIRE_OK(reference);
  ZT_REQUIRE_OK(w8a8);
  GateProvider want_gate, got_gate;
  Result<BlockResult> want = reference_rig.run(reference.value(), reference_rig.seq, true, &want_gate);
  Result<BlockResult> got = rig.run(w8a8.value(), rig.seq, true, &got_gate);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got_gate.calls, 1);
  ZT_REQUIRE_EQ(got_gate.gate.size(), want_gate.gate.size());
  const double rel = rel_l2(got_gate.gate, want_gate.gate);
  std::printf("  gate W8A8 rel_l2 %.3e\n", rel);
  ZT_CHECK(rel <= 5e-2);
  ZT_CHECK(stage_of(got.value(), "gate") == got_gate.gate);  // the capture reports the buffer the provider read

  // the five int8 layers (qkv, out, fc1, fc2 and the gate) go up as int8 rows, and a reload counts them as such; the AdaLN layer is a float
  // layer with a bias, which the host decodes
  ZT_REQUIRE_OK(w8a8.value().reload(weights));
  const H3Block::WeightDecodeCounts counts = w8a8.value().weight_decode_counts();
  ZT_CHECK_EQ(counts.int8_layers, 5u);
  ZT_CHECK_EQ(counts.device_layers, 5u);
  ZT_CHECK_EQ(counts.host_layers, 1u);
}

// ABI 1.12: the SwiGLU of fc1 as one SWIGLU_ACC over the two int32 products, against the chain the block runs when it is asked not to (or when the run
// captures stages): two DEQUANT_ACC, a ROW_NORM with SILU and a MUL. The operation rounds where the chain rounds, so the block's output is the same
// bits, whole or in chunks of rows.
ZT_TEST(h3_w8a8, the_fused_swiglu_is_the_chain_of_four_operations_to_the_bit) {
  using Swiglu = BlockOptions::SwigluAcc;
  const BlockDims d = w8a8_dims();
  for (const std::uint64_t seed : {51u, 52u, 53u}) {
    W8A8Weights weights(d, seed);
    Rig rig(DType::BF16);
    Result<H3Block> chain = rig.make(weights, Mode::W8A8, false, Swiglu::Off);
    Result<H3Block> fused = rig.make(weights, Mode::W8A8, false, Swiglu::On);  // insists: create fails where the backend has none
    ZT_REQUIRE_OK(chain);
    ZT_REQUIRE_OK(fused);
    const std::vector<float> a = rig.x(chain.value()), b = rig.x(fused.value());
    ZT_REQUIRE_EQ(a.size(), b.size());
    ZT_CHECK(a == b);

    // the run is not all zeros: another input gives another result
    Sequence other = rig.seq;
    for (float& v : other.x) v = -v;
    Result<BlockResult> shifted = rig.run(fused.value(), other);
    ZT_REQUIRE_OK(shifted);
    ZT_CHECK(shifted.value().x != b);

    // a run that captures takes the chain (it reads the two halves and the activation between them): the stages are the chain's, and the
    // fused block's output is the same with and without the capture
    Result<BlockResult> chain_stages = rig.run(chain.value(), rig.seq, true), fused_stages = rig.run(fused.value(), rig.seq, true);
    ZT_REQUIRE_OK(chain_stages);
    ZT_REQUIRE_OK(fused_stages);
    for (const char* name : {"fc1", "act", "mlp_out", "out"}) ZT_CHECK(stage_of(fused_stages.value(), name) == stage_of(chain_stages.value(), name));
    ZT_CHECK(fused_stages.value().x == b);

    // the chunked products (a diagnostic knob) are the same bits: three rows at a time makes chunks of 3, 3, 3 and 1 of the 10 tokens
    EnvVariable chunk("ZETHUS_H3_INT8_CHUNK_ROWS", "3");
    Result<H3Block> chunked = rig.make(weights, Mode::W8A8, false, Swiglu::On);
    ZT_REQUIRE_OK(chunked);
    ZT_CHECK(rig.x(chunked.value()) == b);
  }

  // Auto uses it where the block runs W8A8 (the same bits again), and the diagnostic variable can turn it off
  {
    W8A8Weights weights(d, 54);
    Rig rig(DType::BF16);
    Result<H3Block> off = rig.make(weights, Mode::W8A8, false, Swiglu::Off);
    ZT_REQUIRE_OK(off);
    const std::vector<float> want = rig.x(off.value());
    Result<H3Block> automatic = rig.make(weights, Mode::W8A8);
    ZT_REQUIRE_OK(automatic);
    ZT_CHECK(rig.x(automatic.value()) == want);
    EnvVariable variable("ZETHUS_H3_SWIGLU_ACC", "off");
    Result<H3Block> disabled = rig.make(weights, Mode::W8A8);
    ZT_REQUIRE_OK(disabled);
    ZT_CHECK(rig.x(disabled.value()) == want);
  }

  // where the block has no W8A8 layers there is nothing for it to fuse: insisting is an error that says why
  {
    W8A8Weights weights(d, 55);
    Rig rig(DType::BF16), f32(DType::F32);
    ZT_CHECK_ERR_MSG(rig.make(weights, Mode::W8A16, false, Swiglu::On), Errc::Unsupported, "W8A8");
    ZT_CHECK_ERR_MSG(f32.make(weights, Mode::Auto, false, Swiglu::On), Errc::Unsupported, "W8A8");
  }
}

ZT_TEST(h3_w8a8, the_choice_follows_the_source_the_group_the_activation_and_the_switches) {
  const BlockDims d = w8a8_dims();
  W8A8Weights weights(d, 33);
  Rig rig(DType::BF16);
  const auto run_mode = [&](BlockWeightSource& from, Mode mode) {
    Result<H3Block> block = rig.make(from, mode);
    ZT_REQUIRE_OK(block);
    return rig.x(block.value());
  };
  const std::vector<float> w8a8 = run_mode(weights, Mode::W8A8);
  const std::vector<float> w8a16 = run_mode(weights, Mode::W8A16);
  ZT_CHECK(w8a8 != w8a16);

  // Auto is W8A8 where it can be; the diagnostic variable moves Auto and the option wins over it
  ZT_CHECK(run_mode(weights, Mode::Auto) == w8a8);
  {
    EnvVariable variable("ZETHUS_H3_LINEAR", "w8a16");
    ZT_CHECK(run_mode(weights, Mode::Auto) == w8a16);
    ZT_CHECK(run_mode(weights, Mode::W8A8) == w8a8);
  }
  {
    EnvVariable variable("ZETHUS_H3_LINEAR", "w8a8");
    ZT_CHECK(run_mode(weights, Mode::Auto) == w8a8);
    ZT_CHECK(run_mode(weights, Mode::W8A16) == w8a16);
  }
  {
    EnvVariable variable("ZETHUS_H3_LINEAR", "sideways");  // a value it does not know is no choice
    ZT_CHECK(run_mode(weights, Mode::Auto) == w8a8);
  }

  // float32 activations have no W8A8: Auto is W8A16, and asking for W8A8 is an error that says why
  {
    Rig f32(DType::F32);
    Result<H3Block> automatic = f32.make(weights, Mode::Auto);
    Result<H3Block> forced = f32.make(weights, Mode::W8A16);
    ZT_REQUIRE_OK(automatic);
    ZT_REQUIRE_OK(forced);
    ZT_CHECK(f32.x(automatic.value()) == f32.x(forced.value()));
    ZT_CHECK_ERR_MSG(f32.make(weights, Mode::W8A8), Errc::Unsupported, "bfloat16");
  }

  // a source that has no int8 rows at all (SyntheticWeights, groups 16 and 64): Auto is W8A16 for every layer; forcing W8A8 names the layer
  {
    SyntheticWeights floats(d, 34);
    ZT_CHECK(run_mode(floats, Mode::Auto) == run_mode(floats, Mode::W8A16));
    ZT_CHECK_ERR_MSG(rig.make(floats, Mode::W8A8), Errc::Unsupported, "attn.qkv_proj");
  }

  // one layer stored as floats: it runs W8A16 beside the W8A8 ones, and the block is neither of the pure ones; forcing names the layer
  {
    W8A8Weights mixed(d, 33);
    mixed.offered[index_of(LinearSlot::Fc1)] = false;
    const std::vector<float> out = run_mode(mixed, Mode::Auto);
    ZT_CHECK(out != w8a8);
    ZT_CHECK(out != w8a16);
    Rig reference_rig(DType::F32);
    Result<H3Block> reference = reference_rig.make(weights, Mode::W8A16);
    ZT_REQUIRE_OK(reference);
    const std::vector<float> want = reference_rig.x(reference.value());
    const double rel = rel_l2(out, want);
    std::printf("  one float layer among int8 ones: rel_l2 %.3e\n", rel);
    ZT_CHECK(rel <= 5e-2);
    ZT_CHECK_ERR_MSG(rig.make(mixed, Mode::W8A8), Errc::Unsupported, "mlp.fc1");
  }

  // rows with a ConvRot group other than 256: that layer rotates by a GEMM, the others by the operation
  {
    W8A8Weights other(d, 33);
    other.groups[index_of(LinearSlot::Out)] = 64;
    const std::vector<float> out = run_mode(other, Mode::Auto);
    ZT_CHECK(out != w8a8);
    ZT_CHECK(out != w8a16);
    ZT_CHECK_ERR_MSG(rig.make(other, Mode::W8A8), Errc::Unsupported, "attn.out_proj");
    ZT_CHECK_ERR_MSG(rig.make(other, Mode::W8A8), Errc::Unsupported, "group");
  }

  // an error that is not "unsupported" is the source's to report: Auto does not hide it behind the other route
  {
    W8A8Weights damaged(d, 33);
    damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc2) w.scale.pop_back();
      return {};
    };
    ZT_CHECK_ERR_MSG(rig.make(damaged, Mode::Auto), Errc::InvalidArgument, "mlp.fc2");
    ZT_CHECK_ERR_MSG(rig.make(damaged, Mode::W8A8), Errc::InvalidArgument, "mlp.fc2");
    ZT_CHECK_OK(rig.make(damaged, Mode::W8A16));  // W8A16 never reads the rows at create
  }
}

ZT_TEST(h3_w8a8, a_product_in_chunks_of_rows_is_the_product_bit_for_bit_and_the_scratch_regrows) {
  W8A8Weights weights(w8a8_dims(), 35);
  Rig rig(DType::BF16);
  Result<H3Block> whole = rig.make(weights, Mode::W8A8);
  ZT_REQUIRE_OK(whole);
  const Sequence ten = rig.sequence(10), twenty_five = rig.sequence(25), one = rig.sequence(1);
  const auto outputs = [&](H3Block& block) {
    std::vector<std::vector<float>> all;
    for (const Sequence* s : {&ten, &twenty_five, &one, &ten}) {  // growing, then shrinking, over the one block
      Result<BlockResult> r = rig.run(block, *s);
      ZT_REQUIRE_OK(r);
      all.push_back(r.value().x);
    }
    return all;
  };
  const std::vector<std::vector<float>> want = outputs(whole.value());
  ZT_CHECK(want[0] == want[3]);  // the scratch regrown and reused: the first length again is the same bits
  ZT_CHECK(want[0].size() == static_cast<std::size_t>(10) * rig.dims.hidden);
  ZT_CHECK(want[1].size() == static_cast<std::size_t>(25) * rig.dims.hidden);

  // a block made fresh for the longer sequence agrees with the one that grew into it
  Result<H3Block> fresh = rig.make(weights, Mode::W8A8);
  ZT_REQUIRE_OK(fresh);
  {
    Result<BlockResult> r = rig.run(fresh.value(), twenty_five);
    ZT_REQUIRE_OK(r);
    ZT_CHECK(r.value().x == want[1]);
  }

  for (const char* rows : {"1", "3", "4", "9", "10", "11", "24", "25", "1000", "0", "garbage"}) {
    EnvVariable variable("ZETHUS_H3_INT8_CHUNK_ROWS", rows);
    Result<H3Block> block = rig.make(weights, Mode::W8A8);
    ZT_REQUIRE_OK(block);
    const std::vector<std::vector<float>> got = outputs(block.value());
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (got[i] != want[i]) zt::record_failure(__FILE__, __LINE__, strf("ZETHUS_H3_INT8_CHUNK_ROWS=%s: the run %zu differs from the unchunked one", rows, i));
    }
  }
}

ZT_TEST(h3_w8a8, a_reload_replaces_the_int8_rows_in_place_and_counts_them) {
  const BlockDims d = w8a8_dims();
  W8A8Weights a(d, 36), b(d, 37);
  Rig rig(DType::BF16);
  const auto fresh = [&](W8A8Weights& from) {
    Result<H3Block> block = rig.make(from, Mode::W8A8);
    ZT_REQUIRE_OK(block);
    return rig.x(block.value());
  };
  const std::vector<float> out_a = fresh(a), out_b = fresh(b);
  ZT_CHECK(out_a != out_b);

  // Auto picks W8A8 here, so the reload of an Auto block is the int8 one
  Result<H3Block> block = rig.make(a, Mode::Auto);
  ZT_REQUIRE_OK(block);
  ZT_CHECK(rig.x(block.value()) == out_a);
  ZT_REQUIRE_OK(block.value().reload(b));
  ZT_CHECK(rig.x(block.value()) == out_b);  // the rows and the scales of b, nothing of a
  H3Block::WeightDecodeCounts counts = block.value().weight_decode_counts();
  ZT_CHECK_EQ(counts.int8_layers, 4u);  // qkv, out, fc1 and fc2 (a block made without the gate): int8 rows, never decoded
  ZT_CHECK_EQ(counts.device_layers, 4u);
  ZT_CHECK_EQ(counts.host_layers, 1u);  // and the AdaLN layer, a float layer with a bias, decoded on the host
  ZT_REQUIRE_OK(block.value().reload(a));
  ZT_CHECK(rig.x(block.value()) == out_a);
  counts = block.value().weight_decode_counts();
  ZT_CHECK_EQ(counts.int8_layers, 8u);
  ZT_CHECK_EQ(counts.device_layers, 8u);
  ZT_CHECK_EQ(counts.host_layers, 2u);

  // the W8A16 block reloads the way it always did, and counts no int8 layer
  Result<H3Block> w8a16 = rig.make(a, Mode::W8A16);
  ZT_REQUIRE_OK(w8a16);
  ZT_REQUIRE_OK(w8a16.value().reload(b));
  counts = w8a16.value().weight_decode_counts();
  ZT_CHECK_EQ(counts.int8_layers, 0u);
  ZT_CHECK_EQ(counts.device_layers + counts.host_layers, 5u);

  // what it refuses, by the layer's name; after each refusal the block can be reloaded and is the block of the new rows
  const auto refuses = [&](W8A8Weights& source, Errc code, const char* layer, const char* text) {
    const Status s = block.value().reload(source);
    if (s.ok() || s.error().code != code || s.error().message.find(layer) == std::string::npos ||
        s.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("reload refusing %s with \"%s\": got %s", layer, text, zt::error_text(s).c_str()));
    }
    ZT_REQUIRE_OK(block.value().reload(b));
    ZT_CHECK(rig.x(block.value()) == out_b);
  };
  {
    W8A8Weights bad(d, 38);
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Qkv) w.out_features += 1;  // another shape
      return {};
    };
    refuses(bad, Errc::InvalidArgument, "attn.qkv_proj", "dimensions");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Out) w.scale.pop_back();  // scales missing
      return {};
    };
    refuses(bad, Errc::InvalidArgument, "attn.out_proj", "scales");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc1) w.bias.assign(w.out_features, 0.5F);  // a layer that gained a bias
      return {};
    };
    refuses(bad, Errc::Unsupported, "mlp.fc1", "bias");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc2) w.rotation_group = 64;  // another ConvRot group
      return {};
    };
    refuses(bad, Errc::Unsupported, "mlp.fc2", "group");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear&) -> Status {
      if (slot == LinearSlot::Fc2) return make_error(Errc::Corrupt, "the rows are damaged");  // the source's own error
      return {};
    };
    refuses(bad, Errc::Corrupt, "mlp.fc2", "the rows are damaged");
  }
  {
    W8A8Weights floats(d, 39);  // a layer the source stores as floats cannot refill int8 buffers: the error names it and the mode
    floats.offered[index_of(LinearSlot::Fc1)] = false;
    refuses(floats, Errc::Unsupported, "mlp.fc1", "W8A8");
  }
  // a different source of the same layers is fine to reload to and from, after all that
  ZT_REQUIRE_OK(block.value().reload(a));
  ZT_CHECK(rig.x(block.value()) == out_a);
}

// ------------------------------------------------------------------------------------------------ streaming ahead (ABI 1.10)

// The residual stream of a chain of blocks, bfloat16 on the device, as the transformer keeps it between blocks.
host::Buffer upload_stream(host::Context& ctx, const std::vector<float>& x) {
  std::vector<std::byte> bytes(x.size() * sizeof(std::uint16_t));
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::uint16_t h = f32_to_bf16(x[i]);
    std::memcpy(bytes.data() + i * sizeof(h), &h, sizeof(h));
  }
  Result<host::Buffer> buffer = ctx.allocate(bytes.size());
  ZT_REQUIRE_OK(buffer);
  ZT_REQUIRE_OK(ctx.upload(buffer.value(), 0, bytes));
  return std::move(buffer).value();
}

std::vector<float> read_stream(host::Context& ctx, const host::Buffer& buffer, std::size_t elements) {
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::byte> bytes(elements * sizeof(std::uint16_t));
  ZT_REQUIRE_OK(ctx.download(buffer, 0, bytes));
  std::vector<float> out(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    std::uint16_t h;
    std::memcpy(&h, bytes.data() + i * sizeof(h), sizeof(h));
    out[i] = bf16_to_f32(h);
  }
  return out;
}

// The modulation of the FastH3 path (a block without an AdaLN layer takes it with each run): [rows, 6, hidden], shifts and scales near zero,
// the two gates near one.
std::vector<float> make_modulation(const BlockDims& d, std::size_t rows, std::uint64_t seed) {
  Lcg rng(seed);
  std::vector<float> m = random_floats(rng, rows * kAdaChunks * d.hidden, 0.4);
  for (std::size_t r = 0; r < rows; ++r) {
    for (const std::size_t chunk : {std::size_t{2}, std::size_t{5}}) {
      for (std::uint32_t c = 0; c < d.hidden; ++c) m[(r * kAdaChunks + chunk) * d.hidden + c] += 1.0F;
    }
  }
  return m;
}

// A block as the FastH3 transformer streams it: no AdaLN layer (the modulation comes with each run), no gate.
Result<H3Block> make_streaming_block(Rig& rig, BlockWeightSource& from, Mode mode, bool int8_bias = false,
                                     BlockOptions::Nvfp4Compute nvfp4 = BlockOptions::Nvfp4Compute::Auto) {
  BlockOptions options;
  options.int8_linear = mode;
  options.int8_bias = int8_bias;
  options.nvfp4_compute = nvfp4;
  return H3Block::create(rig.ctx, rig.dims, rig.act, from, options, /*with_adaln=*/false, /*with_gate=*/false);
}

ZT_TEST(h3_w8a8, a_block_of_biased_int8_layers_is_reloaded_in_place_and_does_not_stream_ahead) {
  const BlockDims d = w8a8_dims();
  W8A8Weights weights(d, 90), next(d, 91);
  weights.add_biases(9);
  next.add_biases(10);
  Rig rig(DType::BF16);
  Result<H3Block> block = make_streaming_block(rig, weights, Mode::W8A8, /*int8_bias=*/true);
  ZT_REQUIRE_OK(block);
  ZT_CHECK_ERR_MSG(block.value().prefetch(next, 0), Errc::Unsupported, "bias");
  ZT_CHECK(!block.value().has_prefetched());
  ZT_CHECK_OK(block.value().reload(next));  // and the block goes on as it was

  // a block of layers without biases that was made to accept them has standby buffers to stream into, and a biased block offered to it is still refused by
  // the bias (the standby has nowhere to hold it): the staging is the layer's own check, not only the allocation's
  W8A8Weights plain(d, 92);
  Result<H3Block> unbiased = make_streaming_block(rig, plain, Mode::W8A8, /*int8_bias=*/true);
  ZT_REQUIRE_OK(unbiased);
  ZT_CHECK_ERR_MSG(unbiased.value().prefetch(next, 0), Errc::Unsupported, "bias");
  ZT_CHECK(!unbiased.value().has_prefetched());
}

ZT_TEST(h3_w8a8, a_chain_streamed_ahead_is_the_reloaded_chain_bit_for_bit) {
  const BlockDims d = w8a8_dims();
  constexpr std::size_t kBlocks = 4;
  std::vector<W8A8Weights> sources;
  for (std::size_t i = 0; i < kBlocks; ++i) sources.emplace_back(d, 60 + i);
  Rig rig(DType::BF16);
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 71);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;

  BlockInputs in;  // every run is on the one resident buffer, which no download ends: the work stays queued behind the host
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  struct Chain {
    std::vector<float> out;
    H3Block::WeightDecodeCounts counts;
  };
  // ahead = false: block i's weights are reloaded after the run of block i - 1. ahead = true: they are queued behind that run, into the set the
  // block before it read (its mark is `before`), and switched to by the fence.
  const auto chain = [&](bool ahead) {
    Result<H3Block> block = make_streaming_block(rig, sources[0], Mode::W8A8);
    ZT_REQUIRE_OK(block);
    ZT_CHECK(!block.value().has_prefetched());
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < kBlocks; ++i) {
      if (i > 0) {
        if (ahead) {
          ZT_REQUIRE(block.value().has_prefetched());
          ZT_REQUIRE_OK(block.value().activate_prefetched());
          ZT_CHECK(!block.value().has_prefetched());
        } else {
          ZT_REQUIRE_OK(block.value().reload(sources[i]));
        }
      }
      ZT_REQUIRE_OK(block.value().run(in, false));
      if (ahead && i + 1 < kBlocks) {
        Result<std::uint64_t> mark = rig.ctx.mark();
        ZT_REQUIRE_OK(mark);
        ZT_REQUIRE_OK(block.value().prefetch(sources[i + 1], before));
        ZT_CHECK(block.value().has_prefetched());
        before = mark.value();
      }
    }
    Chain result;
    result.out = read_stream(rig.ctx, hidden, elements);
    result.counts = block.value().weight_decode_counts();
    in.hidden = nullptr;
    return result;
  };

  const Chain serial = chain(false);
  const Chain streamed = chain(true);
  ZT_CHECK(serial.out == streamed.out);  // the same blocks on the same values: not a bit apart
  ZT_CHECK(serial.out != s.x);
  ZT_CHECK_EQ(streamed.counts.int8_layers, serial.counts.int8_layers);
  ZT_CHECK_EQ(streamed.counts.device_layers, serial.counts.device_layers);
  ZT_CHECK_EQ(streamed.counts.host_layers, serial.counts.host_layers);
  ZT_CHECK_EQ(streamed.counts.int8_layers, 4u * (kBlocks - 1));  // qkv, out, fc1 and fc2 of each block after the first

  // the chain is sensitive to the weights it is given: another set in the middle is another stream
  std::swap(sources[1], sources[2]);
  const Chain swapped = chain(true);
  ZT_CHECK(swapped.out != serial.out);
}

ZT_TEST(h3_w8a8, the_backend_refuses_a_prefetch_that_forgot_its_mark_and_nothing_is_staged) {
  const BlockDims d = w8a8_dims();
  W8A8Weights w0(d, 80), w1(d, 81), w2(d, 82), w3(d, 83);
  Rig rig(DType::BF16);
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 72);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;
  BlockInputs in;
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  // the reference: the four blocks one after the other by reload
  std::vector<float> want;
  {
    Result<H3Block> block = make_streaming_block(rig, w0, Mode::W8A8);
    ZT_REQUIRE_OK(block);
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    ZT_REQUIRE_OK(block.value().run(in, false));
    for (BlockWeightSource* next : std::initializer_list<BlockWeightSource*>{&w1, &w2, &w3}) {
      ZT_REQUIRE_OK(block.value().reload(*next));
      ZT_REQUIRE_OK(block.value().run(in, false));
    }
    want = read_stream(rig.ctx, hidden, elements);
  }

  Result<H3Block> block = make_streaming_block(rig, w0, Mode::W8A8);
  ZT_REQUIRE_OK(block);
  host::Buffer hidden = upload_stream(rig.ctx, s.x);
  in.hidden = &hidden;
  ZT_CHECK_ERR_MSG(block.value().activate_prefetched(), Errc::Internal, "without a prefetched block");

  ZT_REQUIRE_OK(block.value().run(in, false));  // block 0 on the first set
  Result<std::uint64_t> after_block_0 = rig.ctx.mark();
  ZT_REQUIRE_OK(after_block_0);
  ZT_REQUIRE_OK(block.value().prefetch(w1, 0));  // the second set has never been read: nothing to wait for
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_REQUIRE_OK(block.value().run(in, false));  // block 1 on the second set
  Result<std::uint64_t> after_block_1 = rig.ctx.mark();
  ZT_REQUIRE_OK(after_block_1);

  // the first set is the standby set again, and block 0's run read it after the last synchronization: the copy of block 2 would race it
  ZT_CHECK_ERR_MSG(block.value().prefetch(w2, 0), Errc::InvalidArgument, "could overtake");
  ZT_CHECK(!block.value().has_prefetched());
  ZT_CHECK_ERR_MSG(block.value().activate_prefetched(), Errc::Internal, "without a prefetched block");
  // a mark the context never returned is no mark
  ZT_CHECK_ERR_MSG(block.value().prefetch(w2, after_block_1.value() + 1000), Errc::InvalidArgument, "never returned");
  ZT_CHECK(!block.value().has_prefetched());
  // the mark taken after block 0's run is what the copy waits for
  ZT_REQUIRE_OK(block.value().prefetch(w2, after_block_0.value()));
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_REQUIRE_OK(block.value().run(in, false));  // block 2 on the first set again
  Result<std::uint64_t> after_block_2 = rig.ctx.mark();
  ZT_REQUIRE_OK(after_block_2);

  // a prefetch that finds a block waiting replaces it: the later weights are the ones that run (both ride the same mark; the copies are ordered)
  ZT_REQUIRE_OK(block.value().prefetch(w0, after_block_1.value()));  // the wrong block, staged and never activated
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().prefetch(w3, after_block_1.value()));
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_CHECK(!block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().run(in, false));
  ZT_CHECK(read_stream(rig.ctx, hidden, elements) == want);

  // a prefetch that fails stages nothing, by the layer's name, and the one after it is as good as if it had not happened
  const auto refuses = [&](W8A8Weights& source, Errc code, const char* layer, const char* text) {
    const Status status = block.value().prefetch(source, after_block_2.value());
    if (status.ok() || status.error().code != code || status.error().message.find(layer) == std::string::npos ||
        status.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("prefetch refusing %s with \"%s\": got %s", layer, text, zt::error_text(status).c_str()));
    }
    ZT_CHECK(!block.value().has_prefetched());
  };
  {
    W8A8Weights floats(d, 84);
    floats.offered[index_of(LinearSlot::Fc1)] = false;  // a layer the file stores as floats
    refuses(floats, Errc::Unsupported, "mlp.fc1", "W8A8");
    W8A8Weights bad(d, 85);
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Qkv) w.out_features += 1;
      return {};
    };
    refuses(bad, Errc::InvalidArgument, "attn.qkv_proj", "dimensions");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc2) w.scale.pop_back();
      return {};
    };
    refuses(bad, Errc::InvalidArgument, "mlp.fc2", "scales");
    bad.edit = [](LinearSlot slot, ltx25::QuantizedLinear&) -> Status {
      if (slot == LinearSlot::Out) return make_error(Errc::Corrupt, "the rows are damaged");
      return {};
    };
    refuses(bad, Errc::Corrupt, "attn.out_proj", "the rows are damaged");
  }
  ZT_REQUIRE_OK(block.value().prefetch(w1, after_block_2.value()));
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_REQUIRE_OK(block.value().reload(w3));  // the original sequence still works on the same block, and a reload leaves a staged block alone
  ZT_REQUIRE_OK(block.value().run(in, false));
}

ZT_TEST(h3_w8a8, only_a_block_of_w8a8_layers_streams_ahead) {
  const BlockDims d = w8a8_dims();
  W8A8Weights weights(d, 90), next(d, 91);
  Rig rig(DType::BF16);

  // W8A16 layers are decoded (or rotated) on their way up: nothing to queue as stored
  {
    Result<H3Block> block = make_streaming_block(rig, weights, Mode::W8A16);
    ZT_REQUIRE_OK(block);
    ZT_CHECK_ERR_MSG(block.value().prefetch(next, 0), Errc::Unsupported, "not a W8A8 layer");
    ZT_CHECK(!block.value().has_prefetched());
    ZT_CHECK_OK(block.value().reload(next));  // and the block goes on as it was
  }
  // a block with a layer that fell back to W8A16 among W8A8 ones
  {
    W8A8Weights mixed(d, 92);
    mixed.offered[index_of(LinearSlot::Fc1)] = false;
    Result<H3Block> block = make_streaming_block(rig, mixed, Mode::Auto);
    ZT_REQUIRE_OK(block);
    ZT_CHECK_ERR_MSG(block.value().prefetch(next, 0), Errc::Unsupported, "mlp.fc1");
    ZT_CHECK(!block.value().has_prefetched());
  }
  // a block with an AdaLN layer (a float layer with a bias, decoded on the host)
  {
    Result<H3Block> block = rig.make(weights, Mode::W8A8);
    ZT_REQUIRE_OK(block);
    ZT_CHECK_ERR_MSG(block.value().prefetch(next, 0), Errc::Unsupported, "adaln_proj.linear");
    ZT_CHECK(!block.value().has_prefetched());
  }
  // and the block of W8A8 layers does, from the same source
  {
    Result<H3Block> block = make_streaming_block(rig, weights, Mode::Auto);
    ZT_REQUIRE_OK(block);
    ZT_CHECK_OK(block.value().prefetch(next, 0));
    ZT_CHECK(block.value().has_prefetched());
  }
}

// ------------------------------------------------------- the vectors, packed, streamed ahead (BlockOptions::vector_upload)
//
// A block that streams ahead has two weight sets. With BlockOptions::vector_upload Packed each set's four vectors are views of that set's
// own allocation, never of one allocation between the active set and the standby set: a plugin tracks an asynchronous upload's ownership
// by buffer (the kit refuses a copy into a buffer that work queued after its mark still reads, and a run reading the active views would be
// that work; and it refuses a run on a buffer whose async copy no fence has covered). Checked here on the mock:
//   * a chain streamed ahead with packed vectors is the reloaded chain bit for bit, one vector upload per weight set;
//   * while the standby range's copy is queued and unfenced, the active set runs on untouched (the same output bit for bit);
//   * a refill of the range the device refuses half way stages nothing: nothing to activate, the active set runs on as it was, and the
//     next good prefetch is the reloaded block bit for bit.

// A streaming block as make_streaming_block makes it, with its vectors packed.
Result<H3Block> make_packed_streaming_block(Rig& rig, BlockWeightSource& from) {
  BlockOptions options;
  options.int8_linear = Mode::W8A8;
  options.vector_upload = BlockOptions::VectorUpload::Packed;
  return H3Block::create(rig.ctx, rig.dims, rig.act, from, options, /*with_adaln=*/false, /*with_gate=*/false);
}

ZT_TEST(h3_w8a8, a_chain_streamed_ahead_with_packed_vectors_is_the_reloaded_chain_bit_for_bit) {
  const BlockDims d = w8a8_dims();
  constexpr std::size_t kBlocks = 4;
  std::vector<W8A8Weights> sources;
  for (std::size_t i = 0; i < kBlocks; ++i) sources.emplace_back(d, 160 + i);
  Rig rig(DType::BF16);
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 161);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;

  BlockInputs in;  // every run is on the one resident buffer, which no download ends: the work stays queued behind the host
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  struct Chain {
    std::vector<float> out;
    H3Block::VectorStats vectors;
  };
  // ahead = false: block i's weights are reloaded after the run of block i - 1. ahead = true: they are queued behind that run, into the set
  // the block before it read (its mark is `before`), and switched to by the fence.
  const auto chain = [&](bool ahead) {
    Result<H3Block> block = make_packed_streaming_block(rig, sources[0]);
    ZT_REQUIRE_OK(block);
    ZT_CHECK(!block.value().has_prefetched());
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < kBlocks; ++i) {
      if (i > 0) {
        if (ahead) {
          ZT_REQUIRE(block.value().has_prefetched());
          ZT_REQUIRE_OK(block.value().activate_prefetched());
          ZT_CHECK(!block.value().has_prefetched());
        } else {
          ZT_REQUIRE_OK(block.value().reload(sources[i]));
        }
      }
      ZT_REQUIRE_OK(block.value().run(in, false));
      if (ahead && i + 1 < kBlocks) {
        Result<std::uint64_t> mark = rig.ctx.mark();
        ZT_REQUIRE_OK(mark);
        ZT_REQUIRE_OK(block.value().prefetch(sources[i + 1], before));
        ZT_CHECK(block.value().has_prefetched());
        before = mark.value();
      }
    }
    Chain result;
    result.out = read_stream(rig.ctx, hidden, elements);
    result.vectors = block.value().vector_stats();
    in.hidden = nullptr;
    return result;
  };

  const Chain serial = chain(false), streamed = chain(true);
  ZT_CHECK(serial.out == streamed.out);  // the same blocks on the same values: not a bit apart
  ZT_CHECK(serial.out != s.x);
  // the four vectors of every weight set the chain used went up in one upload each: the block's own, then one per block after the first
  ZT_CHECK_EQ(serial.vectors.uploads, std::uint64_t{kBlocks});
  ZT_CHECK_EQ(streamed.vectors.uploads, std::uint64_t{kBlocks});
  ZT_CHECK_EQ(streamed.vectors.staging_allocations, std::uint64_t{1});
  ZT_CHECK_EQ(serial.vectors.payload_bytes, streamed.vectors.payload_bytes);

  // the chain is sensitive to the weights it is given: another set in the middle is another stream
  std::swap(sources[1], sources[2]);
  ZT_CHECK(chain(true).out != serial.out);
}

ZT_TEST(h3_w8a8, a_packed_standby_range_awaiting_its_fence_is_not_the_active_set_and_a_refused_one_stages_nothing) {
  const BlockDims d = w8a8_dims();
  W8A8Weights w0(d, 170), w1(d, 171);
  Rig rig(DType::BF16);
  // every run starts from the sequence's x (no resident stream), bringing the modulation a block without AdaLN takes
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, rig.seq.tokens, rig.seq.cos, rig.seq.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(rig.seq.temb_rows) * kModalities, 172);
  BlockInputs in;
  in.tokens = rig.seq.tokens;
  in.x = rig.seq.x;
  in.modulation = modulation;  // the span names the vector: it must outlive every run below
  in.segments = rig.seq.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;
  const auto run = [&](H3Block& block) {
    Result<BlockResult> r = block.run(in, false);
    ZT_REQUIRE_OK(r);
    return r.value().x;
  };

  // what a block of each source answers, made from it
  const std::vector<float> out0 = [&] {
    Result<H3Block> made = make_packed_streaming_block(rig, w0);
    ZT_REQUIRE_OK(made);
    return run(made.value());
  }();
  const std::vector<float> out1 = [&] {
    Result<H3Block> made = make_packed_streaming_block(rig, w1);
    ZT_REQUIRE_OK(made);
    return run(made.value());
  }();
  ZT_CHECK(out0 != out1);

  Result<H3Block> block = make_packed_streaming_block(rig, w0);
  ZT_REQUIRE_OK(block);
  const auto answer = [&]() { return run(block.value()); };
  ZT_CHECK(answer() == out0);
  Result<std::uint64_t> after_block_0 = rig.ctx.mark();
  ZT_REQUIRE_OK(after_block_0);

  // a good prefetch, counted: its last upload is the vectors' range
  std::uint64_t uploads_per_prefetch = 0;
  {
    Result<host::CopyStats> before = rig.ctx.copy_stats();
    ZT_REQUIRE_OK(before);
    ZT_REQUIRE_OK(block.value().prefetch(w1, after_block_0.value()));
    Result<host::CopyStats> after = rig.ctx.copy_stats();
    ZT_REQUIRE_OK(after);
    uploads_per_prefetch = host::copy_stats_delta(before.value(), after.value()).calls;
    ZT_CHECK(uploads_per_prefetch > 1);  // the layers, and the range
    ZT_CHECK(block.value().has_prefetched());
    // the standby range's copy is queued and no fence has covered it: it is another allocation, and the active set runs on untouched
    ZT_CHECK(answer() == out0);
  }
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_CHECK(answer() == out1);

  // the mock refuses the range's upload after half its bytes: the standby layers hold the new rows and half its range the new vectors,
  // and none of it is read
  Result<std::uint64_t> after_block_1 = rig.ctx.mark();
  ZT_REQUIRE_OK(after_block_1);
  {
    const EnvVariable arm("ZETHUS_MOCK_UPLOAD_FAIL_AT", std::to_string(uploads_per_prefetch));
    ZT_CHECK_ERR_MSG(block.value().prefetch(w0, after_block_1.value()), Errc::Device, "the four vectors");
  }
  ZT_CHECK(!block.value().has_prefetched());
  ZT_CHECK_ERR_MSG(block.value().activate_prefetched(), Errc::Internal, "without a prefetched block");
  ZT_CHECK(answer() == out1);

  // the next good prefetch is what a reload gives, bit for bit
  Result<std::uint64_t> after_run = rig.ctx.mark();
  ZT_REQUIRE_OK(after_run);
  ZT_REQUIRE_OK(block.value().prefetch(w0, after_run.value()));
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_CHECK(answer() == out0);
}

// ----------------------------------------------------------------------------------------------- the transformer streaming ahead

// A FastH3-shaped synthetic model: AdaLN curves (a table, and a float32 AdaLN layer for each block and the final layer), blocks of int8 layers.
TransformerDims streaming_dims() {
  TransformerDims t;
  t.block = w8a8_dims();
  t.blocks = 4;
  t.refiner_blocks = 0;
  t.text_dim = 20;
  t.time_freq = 8;
  t.time_hidden = 12;
  t.adaln_curve_grid = 9;
  t.final_norm_eps = 1e-5F;
  return t;
}

class StreamingModel final : public TransformerWeights {
 public:
  StreamingModel(const TransformerDims& d, std::uint64_t seed) : base_(d, seed) {
    Lcg rng(seed * 13 + 7);
    base_.vectors["adaln_t_table"] = random_floats(rng, static_cast<std::size_t>(d.adaln_curve_grid) * d.block.time_dim, 1.0);
    for (std::uint32_t i = 0; i < d.blocks; ++i) {
      base_.layers[strf("blocks.%u.adaln_proj.linear", i)] = random_layer(rng, kModalities * kAdaChunks * d.block.hidden, d.block.time_dim, true);
      int8_blocks_.emplace_back(d.block, seed * 100 + i);
    }
  }

  Result<LinearWeights> layer(std::string_view stem) override { return base_.layer(stem); }
  Result<std::vector<float>> vector(std::string_view key) override { return base_.vector(key); }
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override { return base_.refiner_source(index); }
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override {
    ++block_reads;
    log.push_back({false, index});
    return std::make_unique<Forwarding>(int8_blocks_.at(index));
  }
  void will_need_block(std::uint32_t index) override { log.push_back({true, index}); }
  W8A8Weights& block(std::uint32_t index) { return int8_blocks_.at(index); }

  int block_reads{0};
  // what the transformer asked of the weights, in order: a block it said is coming (hint), or a block it asked for (source)
  struct Event {
    bool hint;
    std::uint32_t block;
  };
  std::vector<Event> log;

 private:
  class Forwarding final : public BlockWeightSource {
   public:
    explicit Forwarding(W8A8Weights& inner) : inner_(inner) {}
    Result<LinearWeights> linear(LinearSlot slot) override { return inner_.linear(slot); }
    Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override { return inner_.linear_quantized(slot); }
    Result<std::vector<float>> vector(VectorSlot slot) override { return inner_.vector(slot); }

   private:
    W8A8Weights& inner_;
  };

  SyntheticModel base_;
  std::vector<W8A8Weights> int8_blocks_;
};

struct Steps {
  std::vector<std::vector<float>> video, audio;
  std::vector<std::uint64_t> prefetched, device_layers, host_layers;
};

// `count` forwards of the same step on one transformer (the second begins where the first ended: block 0 is reloaded, not carried over).
Steps run_steps(host::Context& ctx, StreamingModel& model, const TransformerDims& dims, const JobData& job, const StepData& step,
                const TransformerOptions& options, int count) {
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  Steps steps;
  for (int i = 0; i < count; ++i) {
    Result<StepOutputs> out = t.value().forward(si);
    ZT_REQUIRE_OK(out);
    steps.video.push_back(out.value().video);
    steps.audio.push_back(out.value().audio);
    steps.prefetched.push_back(out.value().timings.prefetched_blocks);
    steps.device_layers.push_back(out.value().timings.device_decoded_layers);
    steps.host_layers.push_back(out.value().timings.host_decoded_layers);
  }
  return steps;
}

TransformerOptions streaming_options(bool prefetch, Mode mode = Mode::W8A8) {
  TransformerOptions options;
  options.attention = Attention::Dense;
  options.prefetch_blocks = prefetch;
  options.block.int8_linear = mode;
  return options;
}

ZT_TEST(h3_w8a8, a_step_that_streams_ahead_is_the_serial_step_bit_for_bit) {
  const TransformerDims dims = streaming_dims();
  StreamingModel model(dims, 5);
  const JobData job = make_job(dims, 81);
  const StepData step = make_step(job.spec, 82, 0.7F, 0.45F);
  host::Context ctx = mock_context();

  const Steps serial = run_steps(ctx, model, dims, job, step, streaming_options(false), 3);
  const Steps ahead = run_steps(ctx, model, dims, job, step, streaming_options(true), 3);
  ZT_REQUIRE_EQ(serial.video.size(), 3u);
  ZT_REQUIRE_EQ(ahead.video.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    ZT_CHECK(ahead.video[i] == serial.video[i]);
    ZT_CHECK(ahead.audio[i] == serial.audio[i]);
    ZT_CHECK_EQ(serial.prefetched[i], 0u);
    ZT_CHECK_EQ(ahead.prefetched[i], static_cast<std::uint64_t>(dims.blocks) - 1);  // every block but the first
    // the layers are counted the same whichever way they went up
    ZT_CHECK_EQ(ahead.device_layers[i], serial.device_layers[i]);
    ZT_CHECK_EQ(ahead.host_layers[i], serial.host_layers[i]);
  }
  ZT_CHECK(ahead.video[1] == ahead.video[0]);  // the same step again: block 0 is back on the device, nothing of the last block stays in it
  ZT_CHECK(ahead.video[2] == ahead.video[0]);
  ZT_CHECK(ahead.audio[2] == ahead.audio[0]);
  ZT_CHECK(!ahead.video[0].empty());
  ZT_CHECK(std::any_of(ahead.video[0].begin(), ahead.video[0].end(), [](float v) { return v != 0.0F; }));

  // the diagnostic variable keeps the original sequence, and the values are the same
  {
    EnvVariable variable("ZETHUS_H3_PREFETCH", "0");
    const Steps off = run_steps(ctx, model, dims, job, step, streaming_options(true), 2);
    for (std::size_t i = 0; i < 2; ++i) {
      ZT_CHECK(off.video[i] == serial.video[i]);
      ZT_CHECK_EQ(off.prefetched[i], 0u);
    }
  }
  // a value other than "0" is no switch
  {
    EnvVariable variable("ZETHUS_H3_PREFETCH", "1");
    const Steps on = run_steps(ctx, model, dims, job, step, streaming_options(true), 1);
    ZT_CHECK_EQ(on.prefetched[0], static_cast<std::uint64_t>(dims.blocks) - 1);
    ZT_CHECK(on.video[0] == serial.video[0]);
  }
}

ZT_TEST(h3_w8a8, a_block_that_cannot_stream_ahead_keeps_the_original_sequence_with_the_same_values) {
  const TransformerDims dims = streaming_dims();
  const JobData job = make_job(dims, 83);
  const StepData step = make_step(job.spec, 84, 0.55F, 0.3F);
  host::Context ctx = mock_context();

  // W8A16: every layer is decoded on its way up, and the first block says so
  {
    StreamingModel model(dims, 6);
    const Steps serial = run_steps(ctx, model, dims, job, step, streaming_options(false, Mode::W8A16), 2);
    const Steps ahead = run_steps(ctx, model, dims, job, step, streaming_options(true, Mode::W8A16), 2);
    for (std::size_t i = 0; i < 2; ++i) {
      ZT_CHECK(ahead.video[i] == serial.video[i]);
      ZT_CHECK(ahead.audio[i] == serial.audio[i]);
      ZT_CHECK_EQ(ahead.prefetched[i], 0u);
    }
  }
  // the first block has a float layer among the int8 ones, so the block the transformer streams is a mixed block (the float layer runs W8A16);
  // the first block says so, and every step is the original sequence
  {
    StreamingModel model(dims, 7);
    model.block(0).offered[index_of(LinearSlot::Fc1)] = false;
    const Steps serial = run_steps(ctx, model, dims, job, step, streaming_options(false, Mode::Auto), 2);
    const Steps ahead = run_steps(ctx, model, dims, job, step, streaming_options(true, Mode::Auto), 2);
    for (std::size_t i = 0; i < 2; ++i) {
      ZT_CHECK(ahead.video[i] == serial.video[i]);
      ZT_CHECK(ahead.audio[i] == serial.audio[i]);
      ZT_CHECK_EQ(ahead.prefetched[i], 0u);  // and a transformer that was refused once does not ask again
      ZT_CHECK_EQ(ahead.device_layers[i], serial.device_layers[i]);
      ZT_CHECK_EQ(ahead.host_layers[i], serial.host_layers[i]);
    }
  }
  // the weights of a later block that the file stores as floats cannot refill the int8 buffers: streaming ahead says Unsupported, falls back
  // to the original sequence for the rest of the step, and that sequence reports the same error as it always did
  {
    StreamingModel model(dims, 8);
    model.block(2).offered[index_of(LinearSlot::Fc1)] = false;
    Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, streaming_options(true, Mode::W8A8));
    ZT_REQUIRE_OK(t);
    JobInputs in;
    in.layout = job.spec;
    in.text_states = job.text;
    in.condition_rows = job.condition;
    ZT_REQUIRE_OK(t.value().begin_job(in));
    StepInputs si;
    si.video = step.video;
    si.audio = step.audio;
    si.sigma_video = step.sigma_video;
    si.sigma_audio = step.sigma_audio;
    ZT_CHECK_ERR_MSG(t.value().forward(si), Errc::Unsupported, "mlp.fc1");
    model.block(2).offered[index_of(LinearSlot::Fc1)] = true;  // the file is mended: the transformer is usable again, on the original sequence
    Result<StepOutputs> mended = t.value().forward(si);
    ZT_REQUIRE_OK(mended);
    ZT_CHECK_EQ(mended.value().timings.prefetched_blocks, 0u);
    StreamingModel reference(dims, 8);
    const Steps serial = run_steps(ctx, reference, dims, job, step, streaming_options(false, Mode::W8A8), 1);
    ZT_CHECK(mended.value().video == serial.video[0]);
    ZT_CHECK(mended.value().audio == serial.audio[0]);
  }
}

ZT_TEST(h3_w8a8, a_block_asks_its_cancel_where_the_queue_is_short_and_runs_again_after_one) {
  W8A8Weights weights(w8a8_dims(), 41);
  Rig rig(DType::BF16);
  Result<H3Block> block = rig.make(weights, Mode::W8A8, true);
  ZT_REQUIRE_OK(block);
  GateProvider plain;
  Result<BlockResult> want = rig.run(block.value(), rig.seq, false, &plain);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_OK(rig.ctx.synchronize());

  int polls = 0;
  bool set = false;
  const std::function<bool()> cancel = [&] {
    ++polls;
    return set;
  };

  // no cancel in the inputs: the provider is handed none, and the answer is the one above
  {
    AskingProvider provider;
    Result<BlockResult> none = rig.run(block.value(), rig.seq, false, &provider);
    ZT_REQUIRE_OK(none);
    ZT_CHECK_EQ(provider.calls, 1);
    ZT_CHECK(provider.handed == nullptr);
    ZT_CHECK(none.value().x == want.value().x);
  }
  // a cancel that is never set is asked three times, by the provider, between the attention and the feed-forward and half way through the
  // feed-forward, and changes nothing
  {
    AskingProvider provider;
    polls = 0;
    Result<BlockResult> through = rig.run(block.value(), rig.seq, false, &provider, &cancel);
    ZT_REQUIRE_OK(through);
    ZT_CHECK(provider.handed == &cancel);  // the very callback, not a copy of it
    ZT_CHECK_EQ(polls, 3);
    ZT_CHECK(through.value().x == want.value().x);
  }
  // said at the third ask, it stops the block half way through the feed-forward, with the first half done and the second not queued; the block
  // runs again with the same answer
  {
    AskingProvider provider;
    polls = 0;
    const std::function<bool()> third = [&] { return ++polls == 3; };
    ZT_CHECK_ERR_MSG(rig.run(block.value(), rig.seq, false, &provider, &third), Errc::Cancelled, "cancelled inside the feed-forward");
    ZT_CHECK_EQ(polls, 3);
    ZT_REQUIRE_OK(rig.ctx.synchronize());
    Result<BlockResult> after = rig.run(block.value(), rig.seq, false, &plain);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(after.value().x == want.value().x);
  }
  // set before the run: a provider that asks answers it, and the block's own check is never reached
  {
    AskingProvider provider;
    set = true;
    polls = 0;
    ZT_CHECK_ERR_MSG(rig.run(block.value(), rig.seq, false, &provider, &cancel), Errc::Cancelled, "the provider's own cancel");
    ZT_CHECK_EQ(polls, 1);
    ZT_REQUIRE_OK(rig.ctx.synchronize());
    set = false;
    Result<BlockResult> after = rig.run(block.value(), rig.seq, false, &plain);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(after.value().x == want.value().x);
  }
  // a provider that never asks leaves it to the block: it answers between the two phases, and the feed-forward is not queued
  {
    set = true;
    polls = 0;
    const int before = plain.calls;
    ZT_CHECK_ERR_MSG(rig.run(block.value(), rig.seq, false, &plain, &cancel), Errc::Cancelled, "cancelled before the feed-forward");
    ZT_CHECK_EQ(polls, 1);
    ZT_CHECK_EQ(plain.calls, before + 1);  // the attention did run
    ZT_REQUIRE_OK(rig.ctx.synchronize());
    set = false;
    Result<BlockResult> after = rig.run(block.value(), rig.seq, false, &plain);
    ZT_REQUIRE_OK(after);
    ZT_CHECK(after.value().x == want.value().x);
  }
  // a block with no provider asks only itself
  {
    set = true;
    polls = 0;
    ZT_CHECK_ERR_MSG(rig.run(block.value(), rig.seq, false, nullptr, &cancel), Errc::Cancelled, "cancelled before the feed-forward");
    ZT_CHECK_EQ(polls, 1);
    ZT_REQUIRE_OK(rig.ctx.synchronize());
  }
}

ZT_TEST(h3_w8a8, a_cancel_at_any_point_of_a_step_leaves_a_transformer_whose_next_step_is_the_serial_one) {
  const TransformerDims dims = streaming_dims();
  StreamingModel model(dims, 8);
  const JobData job = make_job(dims, 85);
  const StepData step = make_step(job.spec, 86, 0.8F, 0.6F);
  host::Context ctx = mock_context();
  const Steps serial = run_steps(ctx, model, dims, job, step, streaming_options(false), 1);

  int polls = 0, cancel_at = 0;
  TransformerOptions options = streaming_options(true);
  options.cancel = [&]() { return ++polls == cancel_at; };
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;

  int cancelled = 0, completed_at = -1;
  for (cancel_at = 1; cancel_at <= 400; ++cancel_at) {
    polls = 0;
    Result<StepOutputs> out = t.value().forward(si);
    if (out.ok()) {  // the point is past the last poll of a step: every earlier point has been tried
      completed_at = cancel_at;
      ZT_CHECK(out.value().video == serial.video[0]);
      break;
    }
    ZT_CHECK_EQ(static_cast<int>(out.error().code), static_cast<int>(Errc::Cancelled));
    ++cancelled;
    // what the next step does is what a transformer that was never cancelled does
    polls = 0;
    const int saved = cancel_at;
    cancel_at = 0;  // no point is the cancel's
    Result<StepOutputs> next = t.value().forward(si);
    ZT_REQUIRE_OK(next);
    if (!(next.value().video == serial.video[0]) || !(next.value().audio == serial.audio[0])) {
      zt::record_failure(__FILE__, __LINE__, strf("the step after a cancel at poll %d differs from the serial step", saved));
    }
    cancel_at = saved;
  }
  std::printf("  cancelled at %d points of a step, which polls %d times\n", cancelled, completed_at - 1);
  ZT_CHECK(cancelled >= 8);  // a poll per block and per layer and vector of every block read
  ZT_CHECK(completed_at > 0);
}

ZT_TEST(h3_w8a8, a_matrix_that_crosses_between_the_device_and_the_host_in_slices_crosses_the_same_bits) {
  const TransformerDims dims = streaming_dims();
  StreamingModel model(dims, 6);
  const JobData job = make_job(dims, 87);
  const StepData step = make_step(job.spec, 88, 0.75F, 0.5F);
  host::Context ctx = mock_context();

  // the patch embeddings come back to the host, and the heads' inputs go from it, a matrix of the sequence's size each: the whole of it in the
  // default (the slices are 24 MiB, far more than this model has), and a row at a time here. (That is the host passes: ABI 1.14's CONVERT_ROWS does
  // both on the device, and has the next test.)
  int whole_polls = 0, row_polls = 0;
  TransformerOptions whole = streaming_options(true);
  whole.convert_rows = TransformerOptions::ConvertRows::Off;
  whole.cancel = [&] {
    ++whole_polls;
    return false;
  };
  TransformerOptions rows = streaming_options(true);
  rows.convert_rows = TransformerOptions::ConvertRows::Off;
  rows.host_slice_bytes = 1;
  rows.cancel = [&] {
    ++row_polls;
    return false;
  };
  const Steps all = run_steps(ctx, model, dims, job, step, whole, 2);
  const Steps sliced = run_steps(ctx, model, dims, job, step, rows, 2);
  for (std::size_t i = 0; i < 2; ++i) {
    ZT_CHECK(sliced.video[i] == all.video[i]);
    ZT_CHECK(sliced.audio[i] == all.audio[i]);
  }
  ZT_CHECK(!sliced.video[0].empty());
  // a poll after every slice but the last of each of the four matrices (the video and the audio embeddings, the two heads' inputs)
  ZT_CHECK(row_polls > whole_polls + 8);
  std::printf("  polls of two steps: %d whole, %d by the row\n", whole_polls, row_polls);
}

ZT_TEST(h3_w8a8, the_embeddings_and_the_heads_inputs_formed_on_the_device_are_the_host_passes_bit_for_bit) {
  const TransformerDims dims = streaming_dims();
  StreamingModel model(dims, 9);
  const JobData job = make_job(dims, 89);
  const StepData step = make_step(job.spec, 90, 0.65F, 0.4F);
  host::Context ctx = mock_context();
  using Convert = TransformerOptions::ConvertRows;

  // The host passes ask the cancel callback after every slice of rows (a row a slice here); the device path has no stretch to ask in, so its
  // count of asks is the proof of which way a run went.
  int host_polls = 0, device_polls = 0, auto_polls = 0;
  const auto counted = [](Convert mode, int& polls) {
    TransformerOptions options = streaming_options(true);
    options.convert_rows = mode;
    options.host_slice_bytes = 1;
    options.cancel = [&polls] {
      ++polls;
      return false;
    };
    return options;
  };
  const Steps by_host = run_steps(ctx, model, dims, job, step, counted(Convert::Off, host_polls), 2);
  const Steps on_device = run_steps(ctx, model, dims, job, step, counted(Convert::On, device_polls), 2);
  ZT_REQUIRE_EQ(by_host.video.size(), 2u);
  ZT_REQUIRE_EQ(on_device.video.size(), 2u);
  for (std::size_t i = 0; i < 2; ++i) {
    ZT_CHECK(on_device.video[i] == by_host.video[i]);
    ZT_CHECK(on_device.audio[i] == by_host.audio[i]);
  }
  ZT_CHECK(!by_host.video[0].empty());
  ZT_CHECK(std::any_of(by_host.video[0].begin(), by_host.video[0].end(), [](float v) { return v != 0.0F; }));
  ZT_CHECK(device_polls + 8 < host_polls);  // the four matrices of each step, a row at a time, are not crossed on the device
  std::printf("  polls of two steps: %d on the host, %d on the device\n", host_polls, device_polls);

  // Auto is the device path where the backend has the operation, and the diagnostic variable settles it
  {
    const Steps automatic = run_steps(ctx, model, dims, job, step, counted(Convert::Auto, auto_polls), 2);
    for (std::size_t i = 0; i < 2; ++i) {
      ZT_CHECK(automatic.video[i] == by_host.video[i]);
      ZT_CHECK(automatic.audio[i] == by_host.audio[i]);
    }
    ZT_CHECK(auto_polls + 8 < host_polls);
  }
  {
    EnvVariable variable("ZETHUS_H3_CONVERT_ROWS", "off");
    int polls = 0;
    const Steps off = run_steps(ctx, model, dims, job, step, counted(Convert::Auto, polls), 2);
    ZT_CHECK(off.video[1] == by_host.video[1]);
    ZT_CHECK(polls > device_polls + 8);  // the host passes
  }
  {
    EnvVariable variable("ZETHUS_H3_CONVERT_ROWS", "off");
    int polls = 0;
    const Steps option_wins = run_steps(ctx, model, dims, job, step, counted(Convert::On, polls), 2);
    ZT_CHECK(option_wins.video[1] == by_host.video[1]);
    ZT_CHECK(polls + 8 < host_polls);  // an option that says so is not the variable's to undo
  }

  // a backend that lacks the operation: Auto keeps the host passes, On is an error that names it
  {
    EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", std::to_string(static_cast<int>(ZETHUS_OP_CONVERT_ROWS)));
    int polls = 0;
    const Steps refused = run_steps(ctx, model, dims, job, step, counted(Convert::Auto, polls), 2);
    for (std::size_t i = 0; i < 2; ++i) {
      ZT_CHECK(refused.video[i] == by_host.video[i]);
      ZT_CHECK(refused.audio[i] == by_host.audio[i]);
    }
    ZT_CHECK(polls > device_polls + 8);
    int unused = 0;
    Result<H3Transformer> asked = H3Transformer::create(ctx, dims, DType::BF16, model, counted(Convert::On, unused));
    ZT_CHECK_ERR_MSG(asked, Errc::Unsupported, "CONVERT_ROWS");
  }

  // an observer is handed the host's copies of the embeddings and of the sequence, so it has the host passes whatever the option says
  {
    int polls = 0;
    TransformerOptions options = counted(Convert::On, polls);
    std::vector<std::string> seen;
    options.observe = [&seen](std::string_view name, std::span<const float>) -> Status {
      seen.emplace_back(name);
      return {};
    };
    const Steps observed = run_steps(ctx, model, dims, job, step, options, 2);
    for (std::size_t i = 0; i < 2; ++i) ZT_CHECK(observed.video[i] == by_host.video[i]);
    ZT_CHECK(std::find(seen.begin(), seen.end(), "video_embeds") != seen.end());
    ZT_CHECK(std::find(seen.begin(), seen.end(), "hidden") != seen.end());
    ZT_CHECK(polls > device_polls + 8);
  }
}

// ----------------------------------------------------------------------------------------- the AdaLN made ahead (the job's plan)

// A run of `block` over `s` with the modulation brought instead of the time embedding.
Result<BlockResult> run_with_modulation(Rig& rig, H3Block& block, const Sequence& s, std::span<const float> modulation) {
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  BlockInputs in;
  in.tokens = s.tokens;
  in.x = s.x;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;
  return block.run(in, false);
}

ZT_TEST(h3_w8a8, the_tables_of_a_block_are_its_own_adaln_bit_for_bit_and_a_skipped_layer_is_not_read) {
  const BlockDims d = w8a8_dims();
  W8A8Weights w0(d, 120), w1(d, 121), w2(d, 122);
  Rig rig(DType::BF16);
  // three sequences whose time embeddings have one, two and three rows (a segment's AdaLN row is the embedding's row times three, and a modality)
  const Sequence one = make_sequence(d, 8, 1, {{0, 3, 0}, {3, 5, 2}}, 300);
  const Sequence& two = rig.seq;
  const Sequence three = make_sequence(d, 9, 3, {{0, 2, 8}, {2, 4, 4}, {6, 3, 1}}, 301);
  const std::array<const Sequence*, 3> sequences{&one, &two, &three};
  const std::array<std::span<const float>, 3> embeddings{std::span<const float>(one.temb), std::span<const float>(two.temb),
                                                         std::span<const float>(three.temb)};

  Result<H3Block> block = rig.make(w0, Mode::W8A8);
  ZT_REQUIRE_OK(block);
  ZT_CHECK(!block.value().adaln_skipped());
  ZT_CHECK(!block.value().can_prefetch());  // the AdaLN layer is a float layer: it is read, and it is no W8A8 layer

  // the AdaLN each run makes itself
  std::vector<std::vector<float>> own;
  for (const Sequence* s : sequences) {
    Result<BlockResult> r = rig.run(block.value(), *s);
    ZT_REQUIRE_OK(r);
    own.push_back(r.value().x);
    ZT_CHECK(!own.back().empty());
  }
  // the tables of the three embeddings, in one call: a run that brings one is the run that made its own, bit for bit
  Result<std::vector<std::vector<float>>> tables = block.value().adaln_tables(embeddings);
  ZT_REQUIRE_OK(tables);
  ZT_REQUIRE_EQ(tables.value().size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    ZT_CHECK_EQ(tables.value()[i].size(), static_cast<std::size_t>(sequences[i]->temb_rows) * kModalities * kAdaChunks * d.hidden);
    Result<BlockResult> r = run_with_modulation(rig, block.value(), *sequences[i], tables.value()[i]);
    ZT_REQUIRE_OK(r);
    ZT_CHECK(r.value().x == own[i]);
  }
  // asked again, in another order and by one at a time, the tables are the same ones (the scratch is reused: nothing of the first is left in it)
  for (std::size_t i = 3; i-- > 0;) {
    const std::array<std::span<const float>, 1> alone{embeddings[i]};
    Result<std::vector<std::vector<float>>> again = block.value().adaln_tables(alone);
    ZT_REQUIRE_OK(again);
    ZT_REQUIRE_EQ(again.value().size(), 1u);
    ZT_CHECK(again.value()[0] == tables.value()[i]);
  }
  {
    const std::vector<float> not_a_row(d.time_dim + 1, 0.5F);
    const std::array<std::span<const float>, 1> bad{std::span<const float>(not_a_row)};
    ZT_CHECK_ERR_MSG(block.value().adaln_tables(bad), Errc::InvalidArgument, "whole number of rows");
  }

  // skipped: a reload does not read the layer, no table is made from it, and a run must bring the modulation
  block.value().set_adaln_skipped(true);
  ZT_CHECK(block.value().adaln_skipped());
  ZT_CHECK(block.value().can_prefetch());
  const H3Block::WeightDecodeCounts before = block.value().weight_decode_counts();
  ZT_REQUIRE_OK(block.value().reload(w1));
  const H3Block::WeightDecodeCounts after = block.value().weight_decode_counts();
  ZT_CHECK_EQ(w1.adaln_reads, 0);
  ZT_CHECK_EQ(after.host_layers, before.host_layers);  // the AdaLN layer is the one a reload decodes on the host
  ZT_CHECK_EQ(after.int8_layers, before.int8_layers + 4);
  ZT_CHECK_ERR_MSG(block.value().adaln_tables(embeddings), Errc::InvalidArgument, "does not hold");
  ZT_CHECK_ERR_MSG(rig.run(block.value(), two), Errc::InvalidArgument, "skipped");
  // the block reloaded under the skip is the block made from the new weights, run with the tables made from them
  Result<H3Block> fresh = rig.make(w1, Mode::W8A8);
  ZT_REQUIRE_OK(fresh);
  Result<std::vector<std::vector<float>>> fresh_tables = fresh.value().adaln_tables(embeddings);
  ZT_REQUIRE_OK(fresh_tables);
  for (std::size_t i = 0; i < 3; ++i) {
    Result<BlockResult> want = rig.run(fresh.value(), *sequences[i]);
    ZT_REQUIRE_OK(want);
    Result<BlockResult> got = run_with_modulation(rig, block.value(), *sequences[i], fresh_tables.value()[i]);
    ZT_REQUIRE_OK(got);
    ZT_CHECK(got.value().x == want.value().x);
    ZT_CHECK(got.value().x != own[i]);  // another block: the weights really changed
  }

  // the block streams ahead while the layer is skipped, the AdaLN layer staying where it is
  ZT_REQUIRE_OK(block.value().prefetch(w2, 0));
  ZT_CHECK(block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  ZT_CHECK(!block.value().has_prefetched());
  ZT_CHECK_EQ(w2.adaln_reads, 0);
  Result<H3Block> fresh2 = rig.make(w2, Mode::W8A8);
  ZT_REQUIRE_OK(fresh2);
  Result<std::vector<std::vector<float>>> fresh2_tables = fresh2.value().adaln_tables(embeddings);
  ZT_REQUIRE_OK(fresh2_tables);
  for (std::size_t i = 0; i < 3; ++i) {
    Result<BlockResult> want = rig.run(fresh2.value(), *sequences[i]);
    ZT_REQUIRE_OK(want);
    Result<BlockResult> got = run_with_modulation(rig, block.value(), *sequences[i], fresh2_tables.value()[i]);
    ZT_REQUIRE_OK(got);
    ZT_CHECK(got.value().x == want.value().x);
  }
  // and on to the next one, as a chain does
  ZT_REQUIRE_OK(block.value().prefetch(w1, 0));
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  {
    Result<BlockResult> want = rig.run(fresh.value(), two);
    ZT_REQUIRE_OK(want);
    Result<BlockResult> got = run_with_modulation(rig, block.value(), two, fresh_tables.value()[1]);
    ZT_REQUIRE_OK(got);
    ZT_CHECK(got.value().x == want.value().x);
  }

  // the setting changed back drops the block that was staged, and the layer holds an earlier block's weights until a reload reads it
  ZT_REQUIRE_OK(block.value().prefetch(w2, 0));
  ZT_CHECK(block.value().has_prefetched());
  block.value().set_adaln_skipped(false);
  ZT_CHECK(!block.value().has_prefetched());
  ZT_CHECK(!block.value().can_prefetch());
  ZT_CHECK_ERR_MSG(rig.run(block.value(), two), Errc::InvalidArgument, "reload before running");
  ZT_CHECK_ERR_MSG(block.value().adaln_tables(embeddings), Errc::InvalidArgument, "does not hold");
  const int reads = w2.adaln_reads;
  ZT_REQUIRE_OK(block.value().reload(w2));
  ZT_CHECK_EQ(w2.adaln_reads, reads + 1);
  Result<BlockResult> mended = rig.run(block.value(), two);
  ZT_REQUIRE_OK(mended);
  Result<BlockResult> want = rig.run(fresh2.value(), two);
  ZT_REQUIRE_OK(want);
  ZT_CHECK(mended.value().x == want.value().x);

  // a block that was never reloaded under the skip, only streamed ahead, holds an earlier block's AdaLN weights just the same
  {
    Result<H3Block> streamed = rig.make(w0, Mode::W8A8);
    ZT_REQUIRE_OK(streamed);
    streamed.value().set_adaln_skipped(true);
    ZT_REQUIRE_OK(streamed.value().prefetch(w1, 0));
    ZT_REQUIRE_OK(streamed.value().activate_prefetched());
    streamed.value().set_adaln_skipped(false);
    ZT_CHECK_ERR_MSG(rig.run(streamed.value(), two), Errc::InvalidArgument, "reload before running");
    ZT_CHECK_ERR_MSG(streamed.value().adaln_tables(embeddings), Errc::InvalidArgument, "does not hold");
    ZT_REQUIRE_OK(streamed.value().reload(w1));  // and a reload that reads the layer is what mends it
    Result<BlockResult> mended_run = rig.run(streamed.value(), two);
    ZT_REQUIRE_OK(mended_run);
    Result<BlockResult> block1_run = rig.run(fresh.value(), two);  // block 1's own run: `fresh` was made from w1
    ZT_REQUIRE_OK(block1_run);
    ZT_CHECK(mended_run.value().x == block1_run.value().x);
  }

  // a block made without AdaLN has no tables to make
  Result<H3Block> bare = make_streaming_block(rig, w0, Mode::W8A8);
  ZT_REQUIRE_OK(bare);
  ZT_CHECK_ERR_MSG(bare.value().adaln_tables(embeddings), Errc::InvalidArgument, "no AdaLN weights");
}

// The streaming model with its blocks' AdaLN layers (what the FL2VA checkpoint's blocks carry), not the curves'.
TransformerDims adaln_dims() {
  TransformerDims t = streaming_dims();
  t.adaln_curve_grid = 0;
  return t;
}

int adaln_reads(StreamingModel& model, const TransformerDims& dims) {
  int total = 0;
  for (std::uint32_t i = 0; i < dims.blocks; ++i) total += model.block(i).adaln_reads;
  return total;
}

// One transformer, one job over `latents`, and a forward for each of `forwards` (their noise levels, the latents the same); `announce`, when
// given, is the job's plan, handed over before the first.
Steps run_sigmas(host::Context& ctx, StreamingModel& model, const TransformerDims& dims, const JobData& job, const StepData& latents,
                 const std::vector<PlannedStep>& forwards, const TransformerOptions& options, const std::vector<PlannedStep>* announce) {
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  if (announce != nullptr) ZT_REQUIRE_OK(t.value().plan_steps(*announce));
  StepInputs si;
  si.video = latents.video;
  si.audio = latents.audio;
  Steps steps;
  for (const PlannedStep& sigma : forwards) {
    si.sigma_video = sigma.sigma_video;
    si.sigma_audio = sigma.sigma_audio;
    Result<StepOutputs> out = t.value().forward(si);
    ZT_REQUIRE_OK(out);
    steps.video.push_back(out.value().video);
    steps.audio.push_back(out.value().audio);
    steps.prefetched.push_back(out.value().timings.prefetched_blocks);
    steps.device_layers.push_back(out.value().timings.device_decoded_layers);
    steps.host_layers.push_back(out.value().timings.host_decoded_layers);
  }
  return steps;
}

void check_same_values(const Steps& got, const Steps& want) {
  ZT_REQUIRE_EQ(got.video.size(), want.video.size());
  for (std::size_t i = 0; i < want.video.size(); ++i) {
    if (!(got.video[i] == want.video[i]) || !(got.audio[i] == want.audio[i])) {
      zt::record_failure(__FILE__, __LINE__, strf("step %zu is not the step the model makes without the plan", i + 1));
    }
  }
}

ZT_TEST(h3_w8a8, a_job_that_announces_its_steps_reads_each_blocks_adaln_layer_once_and_streams_the_rest_ahead_with_the_same_values) {
  const TransformerDims dims = adaln_dims();
  const JobData job = make_job(dims, 91);
  const StepData latents = make_step(job.spec, 92, 0.0F, 0.0F);
  host::Context ctx = mock_context();
  // four steps, the audio's level equal to the video's in the second (a timestep row fewer in the embedding)
  const std::vector<PlannedStep> sigmas{{0.7F, 0.45F}, {0.6F, 0.6F}, {0.3F, 0.2F}, {0.1F, 0.05F}};
  const std::uint64_t blocks = dims.blocks;
  const int steps = static_cast<int>(sigmas.size());

  StreamingModel plain_model(dims, 12), planned_model(dims, 12);
  const Steps plain = run_sigmas(ctx, plain_model, dims, job, latents, sigmas, streaming_options(true), nullptr);
  const Steps planned = run_sigmas(ctx, planned_model, dims, job, latents, sigmas, streaming_options(true), &sigmas);
  check_same_values(planned, plain);
  ZT_REQUIRE_EQ(plain.video.size(), sigmas.size());
  ZT_CHECK(std::any_of(plain.video[0].begin(), plain.video[0].end(), [](float v) { return v != 0.0F; }));
  ZT_CHECK(plain.video[1] != plain.video[0]);  // the steps differ: their noise levels do

  // without the plan the AdaLN layer rides with every block of every step, and the block that carries it does not stream ahead
  ZT_CHECK_EQ(adaln_reads(plain_model, dims), static_cast<int>(blocks) * steps);
  for (std::size_t i = 0; i < sigmas.size(); ++i) {
    ZT_CHECK_EQ(plain.prefetched[i], 0u);
    ZT_CHECK_EQ(plain.host_layers[i], i == 0 ? blocks - 1 : blocks);  // the first step's first block is the one create made
  }
  // with it the first step is that same sequence, and no later step reads the layer: its other four layers stream ahead
  ZT_CHECK_EQ(adaln_reads(planned_model, dims), static_cast<int>(blocks));
  ZT_CHECK_EQ(planned.prefetched[0], 0u);
  ZT_CHECK_EQ(planned.host_layers[0], blocks - 1);
  for (std::size_t i = 1; i < sigmas.size(); ++i) {
    ZT_CHECK_EQ(planned.prefetched[i], blocks - 1);
    ZT_CHECK_EQ(planned.host_layers[i], 0u);
  }
  for (std::size_t i = 0; i < sigmas.size(); ++i) ZT_CHECK_EQ(planned.device_layers[i], plain.device_layers[i]);  // counted the same either way

  // every way the layers can be taken, with and without streaming ahead and with the engine's call casts: the plan changes no value
  for (const bool prefetch : {true, false}) {
    for (const Mode mode : {Mode::W8A8, Mode::W8A16}) {
      for (const bool casts : {false, true}) {
        TransformerOptions options = streaming_options(prefetch, mode);
        options.engine_call_casts = casts;
        StreamingModel a(dims, 13), b(dims, 13);
        const Steps want = run_sigmas(ctx, a, dims, job, latents, sigmas, options, nullptr);
        const Steps got = run_sigmas(ctx, b, dims, job, latents, sigmas, options, &sigmas);
        check_same_values(got, want);
        ZT_CHECK_EQ(adaln_reads(b, dims), static_cast<int>(blocks));
        ZT_CHECK_EQ(adaln_reads(a, dims), static_cast<int>(blocks) * steps);
        for (std::size_t i = 0; i < sigmas.size(); ++i) {
          ZT_CHECK_EQ(want.prefetched[i], 0u);
          ZT_CHECK_EQ(got.prefetched[i], prefetch && mode == Mode::W8A8 && i > 0 ? blocks - 1 : 0u);
        }
      }
    }
  }

  // the switches: the option, and the diagnostic variable (a value other than "0" is no switch)
  {
    TransformerOptions off = streaming_options(true);
    off.adaln_ahead = false;
    StreamingModel m(dims, 12);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, off, &sigmas);
    check_same_values(got, plain);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks) * steps);
    for (std::size_t i = 0; i < sigmas.size(); ++i) ZT_CHECK_EQ(got.prefetched[i], 0u);
  }
  {
    EnvVariable variable("ZETHUS_H3_ADALN_AHEAD", "0");
    StreamingModel m(dims, 12);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, streaming_options(true), &sigmas);
    check_same_values(got, plain);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks) * steps);
  }
  {
    EnvVariable variable("ZETHUS_H3_ADALN_AHEAD", "1");
    StreamingModel m(dims, 12);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, streaming_options(true), &sigmas);
    check_same_values(got, plain);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks));
  }

  // a job of one step has nothing to make ahead; the same step twice in a plan is two planned steps
  {
    StreamingModel m(dims, 12);
    const std::vector<PlannedStep> first{sigmas[0]};
    const Steps got = run_sigmas(ctx, m, dims, job, latents, first, streaming_options(true), &first);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks));
    ZT_CHECK_EQ(got.prefetched[0], 0u);
  }
  {
    const std::vector<PlannedStep> twice{sigmas[0], sigmas[0], sigmas[2]};
    StreamingModel a(dims, 12), b(dims, 12);
    const Steps want = run_sigmas(ctx, a, dims, job, latents, twice, streaming_options(true), nullptr);
    const Steps got = run_sigmas(ctx, b, dims, job, latents, twice, streaming_options(true), &twice);
    check_same_values(got, want);
    ZT_CHECK_EQ(adaln_reads(b, dims), static_cast<int>(blocks));
    ZT_CHECK_EQ(got.prefetched[1], blocks - 1);
    ZT_CHECK_EQ(got.prefetched[2], blocks - 1);
  }
}

ZT_TEST(h3_w8a8, a_forward_that_is_not_the_next_planned_step_ends_the_plan_and_the_model_goes_on_without_one) {
  const TransformerDims dims = adaln_dims();
  const JobData job = make_job(dims, 93);
  const StepData latents = make_step(job.spec, 94, 0.0F, 0.0F);
  host::Context ctx = mock_context();
  const std::vector<PlannedStep> sigmas{{0.7F, 0.45F}, {0.6F, 0.6F}, {0.3F, 0.2F}, {0.1F, 0.05F}};
  const std::uint64_t blocks = dims.blocks;
  const int steps = static_cast<int>(sigmas.size());

  // the second call is the third planned step: the plan ends there, and the layer is read again from then on
  {
    const std::vector<PlannedStep> order{sigmas[0], sigmas[2], sigmas[1], sigmas[3]};
    StreamingModel a(dims, 14), b(dims, 14);
    const Steps want = run_sigmas(ctx, a, dims, job, latents, order, streaming_options(true), nullptr);
    const Steps got = run_sigmas(ctx, b, dims, job, latents, order, streaming_options(true), &sigmas);
    check_same_values(got, want);
    ZT_CHECK_EQ(adaln_reads(b, dims), static_cast<int>(blocks) * steps);
    for (std::size_t i = 1; i < order.size(); ++i) {
      ZT_CHECK_EQ(got.prefetched[i], 0u);
      ZT_CHECK_EQ(got.host_layers[i], blocks);
    }
  }
  // fewer steps announced than run: the planned ones take their tables, and the call after the last of them ends the plan
  {
    const std::vector<PlannedStep> two{sigmas[0], sigmas[1]};
    StreamingModel a(dims, 14), b(dims, 14);
    const Steps want = run_sigmas(ctx, a, dims, job, latents, sigmas, streaming_options(true), nullptr);
    const Steps got = run_sigmas(ctx, b, dims, job, latents, sigmas, streaming_options(true), &two);
    check_same_values(got, want);
    ZT_CHECK_EQ(got.host_layers[1], 0u);
    ZT_CHECK_EQ(got.prefetched[1], blocks - 1);
    for (std::size_t i = 2; i < sigmas.size(); ++i) {
      ZT_CHECK_EQ(got.prefetched[i], 0u);
      ZT_CHECK_EQ(got.host_layers[i], blocks);
    }
  }
  // a step the plan has already passed is no planned step either
  {
    const std::vector<PlannedStep> replay{sigmas[0], sigmas[1], sigmas[1], sigmas[2]};
    StreamingModel a(dims, 14), b(dims, 14);
    const Steps want = run_sigmas(ctx, a, dims, job, latents, replay, streaming_options(true), nullptr);
    const Steps got = run_sigmas(ctx, b, dims, job, latents, replay, streaming_options(true), &sigmas);
    check_same_values(got, want);
    ZT_CHECK_EQ(got.host_layers[1], 0u);
    ZT_CHECK_EQ(got.host_layers[2], blocks);
    ZT_CHECK_EQ(got.host_layers[3], blocks);
  }

  // what the plan is handed is checked: a job, finite noise levels
  {
    StreamingModel model(dims, 14);
    Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, streaming_options(true));
    ZT_REQUIRE_OK(t);
    ZT_CHECK_ERR_MSG(t.value().plan_steps(sigmas), Errc::InvalidArgument, "needs a job");
    JobInputs in;
    in.layout = job.spec;
    in.text_states = job.text;
    in.condition_rows = job.condition;
    ZT_REQUIRE_OK(t.value().begin_job(in));
    const std::vector<PlannedStep> broken{{0.5F, 0.5F}, {std::numeric_limits<float>::quiet_NaN(), 0.4F}};
    ZT_CHECK_ERR_MSG(t.value().plan_steps(broken), Errc::InvalidArgument, "planned step 2");
    ZT_CHECK_OK(t.value().plan_steps(sigmas));
  }

  // a model with AdaLN curves has no layer to skip: the plan changes nothing there, and its blocks stream ahead as they did
  {
    const TransformerDims curves = streaming_dims();
    const JobData curve_job = make_job(curves, 95);
    const StepData curve_latents = make_step(curve_job.spec, 96, 0.0F, 0.0F);
    StreamingModel a(curves, 15), b(curves, 15);
    const Steps want = run_sigmas(ctx, a, curves, curve_job, curve_latents, sigmas, streaming_options(true), nullptr);
    const Steps got = run_sigmas(ctx, b, curves, curve_job, curve_latents, sigmas, streaming_options(true), &sigmas);
    check_same_values(got, want);
    for (std::size_t i = 0; i < sigmas.size(); ++i) {
      ZT_CHECK_EQ(got.prefetched[i], static_cast<std::uint64_t>(curves.blocks) - 1);
      ZT_CHECK_EQ(want.prefetched[i], static_cast<std::uint64_t>(curves.blocks) - 1);
    }
  }
}

ZT_TEST(h3_w8a8, a_cancel_in_the_step_that_makes_the_tables_leaves_a_transformer_whose_next_job_is_the_unplanned_one) {
  const TransformerDims dims = adaln_dims();
  const JobData job = make_job(dims, 97);
  const StepData latents = make_step(job.spec, 98, 0.0F, 0.0F);
  host::Context ctx = mock_context();
  const std::vector<PlannedStep> sigmas{{0.7F, 0.45F}, {0.6F, 0.6F}, {0.3F, 0.2F}};

  StreamingModel reference(dims, 16);
  const Steps want = run_sigmas(ctx, reference, dims, job, latents, sigmas, streaming_options(true), nullptr);

  StreamingModel model(dims, 16);
  int polls = 0, cancel_at = 0;
  TransformerOptions options = streaming_options(true);
  options.cancel = [&]() { return ++polls == cancel_at; };
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  StepInputs si;
  si.video = latents.video;
  si.audio = latents.audio;
  const auto set_step = [&si, &sigmas](std::size_t i) {
    si.sigma_video = sigmas[i].sigma_video;
    si.sigma_audio = sigmas[i].sigma_audio;
  };

  // one job, planned, whose first step is cancelled at `point` (the polls are counted from the step's start); then, with no cancel, what follows
  // is run twice: the same job going on, and a new job on the same transformer. Both are the job that was never cancelled.
  const auto check_job = [&](const char* what, int point) {
    for (std::size_t i = 0; i < sigmas.size(); ++i) {
      set_step(i);
      Result<StepOutputs> next = t.value().forward(si);
      ZT_REQUIRE_OK(next);
      if (!(next.value().video == want.video[i]) || !(next.value().audio == want.audio[i])) {
        zt::record_failure(__FILE__, __LINE__, strf("step %zu of %s after a cancel at poll %d differs from the unplanned job", i + 1, what, point));
      }
    }
  };
  int cancelled = 0, completed_at = -1;
  for (int point = 1; point <= 300; ++point) {
    cancel_at = 0;  // no point is the cancel's while a job begins
    ZT_REQUIRE_OK(t.value().begin_job(in));
    ZT_REQUIRE_OK(t.value().plan_steps(sigmas));
    cancel_at = point;
    polls = 0;
    set_step(0);
    Result<StepOutputs> out = t.value().forward(si);
    if (out.ok()) {  // the point is past the last poll of the step that makes the tables: every earlier point has been tried
      completed_at = point;
      ZT_CHECK(out.value().video == want.video[0]);
      break;
    }
    ZT_CHECK_EQ(static_cast<int>(out.error().code), static_cast<int>(Errc::Cancelled));
    ++cancelled;
    cancel_at = 0;
    check_job("the same job", point);
    ZT_REQUIRE_OK(t.value().begin_job(in));
    ZT_REQUIRE_OK(t.value().plan_steps(sigmas));
    check_job("a new job", point);
  }
  std::printf("  cancelled at %d points of the step that makes the tables, which polls %d times\n", cancelled, completed_at - 1);
  ZT_CHECK(cancelled >= 8);
  ZT_CHECK(completed_at > 0);

  // and in the step after it, which brings its tables to blocks whose AdaLN layer is skipped and streams their other layers ahead
  int cancelled_later = 0, later_completed_at = -1;
  for (int point = 1; point <= 300; ++point) {
    cancel_at = 0;
    ZT_REQUIRE_OK(t.value().begin_job(in));
    ZT_REQUIRE_OK(t.value().plan_steps(sigmas));
    set_step(0);
    Result<StepOutputs> first = t.value().forward(si);
    ZT_REQUIRE_OK(first);
    cancel_at = point;
    polls = 0;
    set_step(1);
    Result<StepOutputs> out = t.value().forward(si);
    if (out.ok()) {
      later_completed_at = point;
      ZT_CHECK(out.value().video == want.video[1]);
      break;
    }
    ZT_CHECK_EQ(static_cast<int>(out.error().code), static_cast<int>(Errc::Cancelled));
    ++cancelled_later;
    cancel_at = 0;
    check_job("the same job (a later step)", point);
    ZT_REQUIRE_OK(t.value().begin_job(in));
    ZT_REQUIRE_OK(t.value().plan_steps(sigmas));
    check_job("a new job (a later step)", point);
  }
  std::printf("  cancelled at %d points of the step after it, which polls %d times\n", cancelled_later, later_completed_at - 1);
  ZT_CHECK(cancelled_later >= 8);
  ZT_CHECK(later_completed_at > 0);
}

ZT_TEST(h3_w8a8, a_plan_that_needs_more_host_memory_than_its_budget_is_cut_where_it_runs_out_and_the_steps_past_the_cut_run_without_one) {
  const TransformerDims dims = adaln_dims();
  const JobData job = make_job(dims, 99);
  const StepData latents = make_step(job.spec, 100, 0.0F, 0.0F);
  host::Context ctx = mock_context();
  // six steps, five after the first, none of them with equal levels (a timestep row each for the video and the audio, at least two a step)
  const std::vector<PlannedStep> sigmas{{0.9F, 0.8F}, {0.7F, 0.45F}, {0.6F, 0.5F}, {0.3F, 0.2F}, {0.1F, 0.05F}, {0.08F, 0.03F}};
  const std::uint64_t blocks = dims.blocks;
  const int steps = static_cast<int>(sigmas.size());
  // a timestep row of every block's table: kModalities * kAdaChunks * hidden floats
  const std::uint64_t row_bytes = static_cast<std::uint64_t>(kModalities) * kAdaChunks * dims.block.hidden * sizeof(float) * blocks;

  StreamingModel reference(dims, 17);
  const Steps want = run_sigmas(ctx, reference, dims, job, latents, sigmas, streaming_options(true), nullptr);

  // room for five timestep rows: two steps of two rows, or one of three (a step has two or three rows); never the five steps
  {
    TransformerOptions options = streaming_options(true);
    options.adaln_tables_bytes = row_bytes * 5;
    StreamingModel m(dims, 17);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, options, &sigmas);
    check_same_values(got, want);
    int planned_steps = 0;  // the steps after the first that did not read the layer: they come first, and the cut ends them
    while (planned_steps + 1 < steps && got.host_layers[static_cast<std::size_t>(planned_steps + 1)] == 0) ++planned_steps;
    ZT_CHECK(planned_steps >= 1);
    ZT_CHECK(planned_steps <= 2);
    for (int i = planned_steps + 1; i < steps; ++i) {
      ZT_CHECK_EQ(got.host_layers[static_cast<std::size_t>(i)], blocks);
      ZT_CHECK_EQ(got.prefetched[static_cast<std::size_t>(i)], 0u);
    }
    for (int i = 1; i <= planned_steps; ++i) ZT_CHECK_EQ(got.prefetched[static_cast<std::size_t>(i)], blocks - 1);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks) * (steps - planned_steps));
  }
  // no room for a step: no plan at all
  {
    TransformerOptions options = streaming_options(true);
    options.adaln_tables_bytes = 0;
    StreamingModel m(dims, 17);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, options, &sigmas);
    check_same_values(got, want);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks) * steps);
    for (int i = 0; i < steps; ++i) ZT_CHECK_EQ(got.prefetched[static_cast<std::size_t>(i)], 0u);
  }
  // the default holds all five
  {
    StreamingModel m(dims, 17);
    const Steps got = run_sigmas(ctx, m, dims, job, latents, sigmas, streaming_options(true), &sigmas);
    check_same_values(got, want);
    ZT_CHECK_EQ(adaln_reads(m, dims), static_cast<int>(blocks));
  }
}

// ------------------------------------------------------------------------------------------- the pages ahead of the stream

ZT_TEST(h3_w8a8, the_weights_are_told_which_blocks_come_a_window_ahead_of_the_one_streamed_and_nothing_else_changes) {
  const TransformerDims dims = streaming_dims();  // four blocks
  const JobData job = make_job(dims, 91);
  const StepData step = make_step(job.spec, 92, 0.65F, 0.4F);
  host::Context ctx = mock_context();
  const std::uint32_t blocks = dims.blocks;
  ZT_CHECK_EQ(TransformerOptions{}.prefault_blocks, 8u);

  using Log = std::vector<StreamingModel::Event>;
  struct Run {
    Log made;  // from the creation of the transformer: the hints it gave, and the block it was made with
    std::vector<Log> forwards;
    std::vector<std::vector<float>> video;
  };
  const auto run = [&](std::uint32_t window, bool prefetch, int count) {
    StreamingModel model(dims, 9);
    TransformerOptions options = streaming_options(prefetch);
    options.prefault_blocks = window;
    Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::BF16, model, options);
    ZT_REQUIRE_OK(t);
    Run out;
    out.made = model.log;
    JobInputs in;
    in.layout = job.spec;
    in.text_states = job.text;
    in.condition_rows = job.condition;
    ZT_REQUIRE_OK(t.value().begin_job(in));
    StepInputs si;
    si.video = step.video;
    si.audio = step.audio;
    si.sigma_video = step.sigma_video;
    si.sigma_audio = step.sigma_audio;
    for (int i = 0; i < count; ++i) {
      model.log.clear();
      Result<StepOutputs> o = t.value().forward(si);
      ZT_REQUIRE_OK(o);
      out.forwards.push_back(model.log);
      out.video.push_back(o.value().video);
    }
    return out;
  };
  const auto hints_of = [](const Log& log) {
    std::vector<std::uint32_t> hinted;
    for (const StreamingModel::Event& e : log) {
      if (e.hint) hinted.push_back(e.block);
    }
    return hinted;
  };
  const auto position = [](const Log& log, bool hint, std::uint32_t block) -> int {
    for (std::size_t i = 0; i < log.size(); ++i) {
      if (log[i].hint == hint && log[i].block == block) return static_cast<int>(i);
    }
    return -1;
  };
  std::vector<std::uint32_t> every_block;
  for (std::uint32_t b = 0; b < blocks; ++b) every_block.push_back(b);

  for (const bool prefetch : {false, true}) {
    // a window of 0 says nothing to the weights, and is the reference for the values
    const Run quiet = run(0, prefetch, 2);
    ZT_CHECK(hints_of(quiet.made).empty());
    for (const Log& f : quiet.forwards) ZT_CHECK(hints_of(f).empty());
    ZT_CHECK(!quiet.forwards[0].empty());  // and the blocks were asked for all the same

    for (const std::uint32_t window : {1U, 2U, 3U, 8U}) {
      const Run told = run(window, prefetch, 2);
      // when the transformer is made: the first blocks of the window, before it asks for any
      std::vector<std::uint32_t> first;
      for (std::uint32_t b = 0; b < std::min(window, blocks); ++b) first.push_back(b);
      ZT_CHECK(hints_of(told.made) == first);
      ZT_REQUIRE(!told.made.empty());
      ZT_CHECK(told.made.front().hint);
      // each step: every block once, in order, and each block is told before it is asked for, the one `window` before it before that
      for (const Log& f : told.forwards) {
        ZT_CHECK(hints_of(f) == every_block);
        for (std::uint32_t b = 0; b < blocks; ++b) {
          const int asked = position(f, false, b);
          if (asked < 0) continue;  // block 0 of the first step is the one the transformer was made with
          const int heard = position(f, true, b);
          ZT_CHECK(heard >= 0 && heard < asked);
          if (b >= 1) ZT_CHECK(position(f, true, std::min(b - 1 + window, blocks - 1)) < asked);
        }
      }
      // what the weights were told changes no value
      ZT_REQUIRE_EQ(told.video.size(), quiet.video.size());
      for (std::size_t i = 0; i < told.video.size(); ++i) ZT_CHECK(told.video[i] == quiet.video[i]);
    }

    // the diagnostic variable gives no hints whatever the option says; a number above 0 is no switch
    {
      EnvVariable variable("ZETHUS_H3_PREFAULT", "0");
      const Run off = run(4, prefetch, 1);
      ZT_CHECK(hints_of(off.made).empty());
      ZT_CHECK(hints_of(off.forwards[0]).empty());
      ZT_CHECK(off.video[0] == quiet.video[0]);
    }
    {
      EnvVariable variable("ZETHUS_H3_PREFAULT", "3");
      const Run on = run(4, prefetch, 1);
      ZT_CHECK(hints_of(on.made) == every_block);
      ZT_CHECK(hints_of(on.forwards[0]) == every_block);
      ZT_CHECK(on.video[0] == quiet.video[0]);
    }
  }
}

// ------------------------------------------------------------------------------------------------------ NVFP4 layers streaming ahead

// The layers of a block as an NVFP4 checkpoint stores them: packed E2M1 codes, E4M3 block scales in cuBLAS's 128 x 4 tiles and a tensor scale, for the
// slots in `fp4` (qkv and fc1 in the Eros file, the output projection of some blocks too); the other layers are 16-bit floats, which the block takes
// as an encoded weight. No layer is rotated. The scale bytes are normal E4M3 values (no NaN), so that a chain over them stays finite.
class Nvfp4Weights final : public BlockWeightSource {
 public:
  Nvfp4Weights(const BlockDims& d, std::uint64_t seed, std::array<bool, kLinearSlotCount> fp4_slots) : fp4(fp4_slots), base_(d, seed) {
    Lcg rng(seed * 23 + 11);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      if (slot == LinearSlot::Adaln || slot == LinearSlot::Gate || !fp4[i]) continue;
      const Shape sh = shape_of(slot, d);
      Stored& st = stored_[i];
      st.out = sh.out;
      st.in = sh.in;
      st.packed.resize(static_cast<std::size_t>(sh.out) * sh.in / 2);
      for (std::uint8_t& b : st.packed) b = static_cast<std::uint8_t>(std::clamp(std::lround(rng.next() * 127.5 + 127.5), 0L, 255L));
      st.scales.resize(static_cast<std::size_t>((sh.out + 127) / 128) * ((sh.in + 63) / 64) * 512);
      for (std::uint8_t& b : st.scales) {
        const auto e = static_cast<std::uint32_t>(5 + std::min(4L, std::lround((rng.next() * 0.5 + 0.5) * 4.99)));
        const auto m = static_cast<std::uint32_t>(std::min(7L, std::lround((rng.next() * 0.5 + 0.5) * 7.99)));
        b = static_cast<std::uint8_t>((e << 3) | m);
      }
      st.tensor_scale = 0.004F + 0.002F * static_cast<float>(i);
    }
  }

  Result<LinearWeights> linear(LinearSlot slot) override {
    Result<LinearWeights> w = base_.linear(slot);
    if (w) w.value().rotation_group = 0;  // an NVFP4 model's layers are not rotated
    return w;
  }
  Result<ltx25::Nvfp4Linear> linear_nvfp4(LinearSlot slot) override {
    ++asked;
    const std::size_t i = static_cast<std::size_t>(slot);
    if (!fp4[i] || stored_[i].packed.empty()) return make_error(Errc::Unsupported, "this layer is stored as 16-bit floats");
    const Stored& st = stored_[i];
    ltx25::Nvfp4Linear w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.packed = st.packed;
    w.scales = st.scales;
    w.tensor_scale = st.tensor_scale;
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

  std::array<bool, kLinearSlotCount> fp4;
  int asked{0};

 private:
  struct Stored {
    std::uint32_t out{0}, in{0};
    std::vector<std::uint8_t> packed, scales;
    float tensor_scale{1.0F};
  };
  SyntheticWeights base_;
  std::array<Stored, kLinearSlotCount> stored_;
};

constexpr std::array<bool, kLinearSlotCount> kQkvFc1{{false, true, false, true, false, false}};      // the slots' order is LinearSlot's
constexpr std::array<bool, kLinearSlotCount> kQkvOutFc1{{false, true, true, true, false, false}};

ZT_TEST(h3_nvfp4, a_chain_of_nvfp4_blocks_streamed_ahead_is_the_reloaded_chain_bit_for_bit) {
  static_assert(index_of(LinearSlot::Qkv) == 1 && index_of(LinearSlot::Out) == 2 && index_of(LinearSlot::Fc1) == 3);
  const BlockDims d = w8a8_dims();
  constexpr std::size_t kBlocks = 5;
  // the blocks differ in which layers are 4-bit (the Eros file keeps the output projection of some blocks in 16 bits), so the layer of a slot
  // alternates between a decode and a swap from one block to the next
  const auto make_sources = [&]() {
    std::vector<Nvfp4Weights> sources;
    for (std::size_t i = 0; i < kBlocks; ++i) sources.emplace_back(d, 80 + i, i % 2 == 0 ? kQkvFc1 : kQkvOutFc1);
    return sources;
  };
  Rig rig(DType::BF16);
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 72);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;

  BlockInputs in;
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  struct Chain {
    std::vector<float> out;
    H3Block::WeightDecodeCounts counts;
    std::uint32_t prefetched{0};
  };
  // The transformer's order: block 0 is reloaded (which is what makes the block know it holds an NVFP4 model), block i + 1 is queued behind the run of
  // block i with the mark taken after the run of block i - 1, and block i is switched to by the fence.
  const auto chain = [&](std::vector<Nvfp4Weights>& sources, bool ahead) {
    Result<H3Block> block = make_streaming_block(rig, sources[0], Mode::Auto, false, BlockOptions::Nvfp4Compute::Dequant);
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(sources[0]));
    ZT_CHECK(block.value().can_prefetch());
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    Chain result;
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < kBlocks; ++i) {
      if (i > 0) {
        if (ahead) {
          ZT_REQUIRE(block.value().has_prefetched());
          ZT_REQUIRE_OK(block.value().activate_prefetched());
          ++result.prefetched;
        } else {
          ZT_REQUIRE_OK(block.value().reload(sources[i]));
        }
      }
      ZT_REQUIRE_OK(block.value().run(in, false));
      if (ahead && i + 1 < kBlocks) {
        Result<std::uint64_t> mark = rig.ctx.mark();
        ZT_REQUIRE_OK(mark);
        ZT_REQUIRE_OK(block.value().prefetch(sources[i + 1], before));
        ZT_CHECK(block.value().has_prefetched());
        before = mark.value();
      }
    }
    result.out = read_stream(rig.ctx, hidden, elements);
    result.counts = block.value().weight_decode_counts();
    in.hidden = nullptr;
    return result;
  };

  // with no resident cache every layer's codes wait in the layer's standby buffers; with one they are copied once and named
  for (const char* cache_mb : {"0", "64"}) {
    EnvVariable cache("ZETHUS_Q6K_CACHE_MB", cache_mb);
    std::vector<Nvfp4Weights> serial_sources = make_sources(), ahead_sources = make_sources();
    const Chain serial = chain(serial_sources, false);
    const Chain streamed = chain(ahead_sources, true);
    ZT_CHECK(serial.out == streamed.out);  // the same blocks on the same values: not a bit apart
    ZT_CHECK(serial.out != s.x);
    ZT_CHECK_EQ(streamed.prefetched, static_cast<std::uint32_t>(kBlocks - 1));
    ZT_CHECK_EQ(streamed.counts.int8_layers, 0u);
    ZT_CHECK_EQ(streamed.counts.device_layers, serial.counts.device_layers);
    ZT_CHECK_EQ(streamed.counts.host_layers, serial.counts.host_layers);
    ZT_CHECK(streamed.counts.device_layers > 0);
    ZT_CHECK(streamed.counts.host_layers > 0);  // the 16-bit layers beside the 4-bit ones take the swap
    // a second pass over the same sources (the next step of a job) takes the codes from the cache, where there is one, and changes nothing
    const Chain again = chain(ahead_sources, true);
    ZT_CHECK(again.out == streamed.out);
  }

  // the chain is sensitive to the weights it is given: another set in the middle is another stream
  EnvVariable cache("ZETHUS_Q6K_CACHE_MB", "0");
  std::vector<Nvfp4Weights> sources = make_sources();
  const Chain plain = chain(sources, true);
  std::swap(sources[1], sources[2]);
  const Chain swapped = chain(sources, true);
  ZT_CHECK(swapped.out != plain.out);
}

ZT_TEST(h3_nvfp4, a_block_that_never_decoded_nvfp4_on_the_device_does_not_stream_ahead_unless_it_is_w8a8) {
  const BlockDims d = w8a8_dims();
  Nvfp4Weights weights(d, 90, kQkvFc1), next(d, 91, kQkvFc1);
  Rig rig(DType::BF16);
  Result<H3Block> block = make_streaming_block(rig, weights, Mode::Auto, false, BlockOptions::Nvfp4Compute::Dequant);
  ZT_REQUIRE_OK(block);
  // made from the 16-bit values, not reloaded from the codes: the block has not met an NVFP4 layer, and its layers are no W8A8 layers
  ZT_CHECK(!block.value().can_prefetch());
  ZT_CHECK_ERR_MSG(block.value().prefetch(next, 0), Errc::Unsupported, "not a W8A8 layer");
  ZT_CHECK(!block.value().has_prefetched());
  ZT_REQUIRE_OK(block.value().reload(weights));
  ZT_CHECK(block.value().can_prefetch());
}

// ------------------------------------------------------------------------------------------------------ NVFP4 layers on the 4-bit units (ABI 1.19)

constexpr std::array<bool, kLinearSlotCount> kAllFp4{{false, true, true, true, true, false}};

using Compute = BlockOptions::Nvfp4Compute;

// A block over an NVFP4 source, with the NVFP4 layers multiplied as `compute` says.
Result<H3Block> make_nvfp4_block(Rig& rig, BlockWeightSource& from, Compute compute, bool with_adaln) {
  BlockOptions options;
  options.nvfp4_compute = compute;
  return H3Block::create(rig.ctx, rig.dims, rig.act, from, options, with_adaln, /*with_gate=*/false);
}

// The block with its stages: what the 4-bit product changes is the products, and the rest of the chain is the same arithmetic on them.
void check_stages_near(const BlockResult& got, const BlockResult& want, double bound) {
  for (const char* name : {"n1", "qkv", "core", "attn_out", "x1", "n2", "fc1", "act", "mlp_out", "out"}) {
    const double rel = rel_l2(stage_of(got, name), stage_of(want, name));
    std::printf("  %-9s 4-bit vs decoded rel_l2 %.3e\n", name, rel);
    if (!(rel <= bound)) zt::record_failure(__FILE__, __LINE__, strf("4-bit stage %s: rel_l2 %.3e exceeds %.2e", name, rel, bound));
  }
}

ZT_TEST(h3_nvfp4, the_4bit_product_stays_near_the_decoded_block_stage_by_stage_and_is_not_it) {
  const BlockDims d = w8a8_dims();
  Nvfp4Weights weights(d, 95, kAllFp4);
  Rig rig(DType::BF16);
  // The reference: the layers decoded on the device from the codes (made from the 16-bit values, then reloaded from the codes).
  Result<H3Block> decoded = make_nvfp4_block(rig, weights, Compute::Dequant, true);
  ZT_REQUIRE_OK(decoded);
  ZT_REQUIRE_OK(decoded.value().reload(weights));
  Result<H3Block> fp4 = make_nvfp4_block(rig, weights, Compute::Fp4, true);
  ZT_REQUIRE_OK(fp4);
  ZT_REQUIRE_OK(fp4.value().reload(weights));
  ZT_CHECK_EQ(decoded.value().weight_decode_counts().fp4_layers, 0u);
  ZT_CHECK_EQ(fp4.value().weight_decode_counts().fp4_layers, 4u);  // qkv, out, fc1 and fc2: the codes stayed codes, nothing was decoded for them

  Result<BlockResult> want = rig.run(decoded.value(), rig.seq, true);
  Result<BlockResult> got = rig.run(fp4.value(), rig.seq, true);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_OK(got);
  // Both activations are rounded to 4 bits (a quarter of a bit's worth of the row's range at each group of 16), so a stage is near the decoded one and not it.
  check_stages_near(got.value(), want.value(), 0.35);
  ZT_CHECK(stage_of(got.value(), "n1") == stage_of(want.value(), "n1"));  // before the first 4-bit layer the chain is the same arithmetic
  ZT_CHECK(stage_of(got.value(), "adaln") == stage_of(want.value(), "adaln"));
  ZT_CHECK(stage_of(got.value(), "qkv") != stage_of(want.value(), "qkv"));
  ZT_CHECK(stage_of(got.value(), "fc1") != stage_of(want.value(), "fc1"));
  ZT_CHECK(stage_of(got.value(), "mlp_out") != stage_of(want.value(), "mlp_out"));
  ZT_CHECK(got.value().x != want.value().x);

  // and the same input is the same bits again: nothing in the product is left over from the run before
  Result<BlockResult> again = rig.run(fp4.value(), rig.seq, true);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(again.value().x == got.value().x);

  // A block made from the codes alone never decodes them: the same numbers as the one that was reloaded
  Result<H3Block> made = make_nvfp4_block(rig, weights, Compute::Fp4, true);
  ZT_REQUIRE_OK(made);
  Result<BlockResult> from_made = rig.run(made.value(), rig.seq, true);
  ZT_REQUIRE_OK(from_made);
  ZT_CHECK(from_made.value().x == got.value().x);
}

ZT_TEST(h3_nvfp4, a_product_the_backend_refuses_is_formed_from_the_decoded_weight_and_is_the_decoded_block_to_the_bit) {
  const BlockDims d = w8a8_dims();
  Nvfp4Weights weights(d, 96, kAllFp4);
  Rig rig(DType::BF16);
  Result<H3Block> decoded = make_nvfp4_block(rig, weights, Compute::Dequant, true);
  ZT_REQUIRE_OK(decoded);
  ZT_REQUIRE_OK(decoded.value().reload(weights));
  Result<BlockResult> want = rig.run(decoded.value(), rig.seq, true);
  ZT_REQUIRE_OK(want);

  Result<H3Block> fp4 = make_nvfp4_block(rig, weights, Compute::Fp4, true);  // the probe passes: the backend has both operations when the block is made
  ZT_REQUIRE_OK(fp4);
  ZT_REQUIRE_OK(fp4.value().reload(weights));
  Result<BlockResult> quantized = rig.run(fp4.value(), rig.seq, true);
  ZT_REQUIRE_OK(quantized);
  ZT_CHECK(quantized.value().x != want.value().x);
  // then it is refused, the product or the activation's rounding: every part takes the other way, and the other way is the decoded block's own arithmetic
  for (const char* refused : {"34", "33", "33,34"}) {
    EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", refused);
    Result<BlockResult> got = rig.run(fp4.value(), rig.seq, true);
    ZT_REQUIRE_OK(got);
    for (const char* name : {"qkv", "fc1", "act", "mlp_out", "attn_out", "out"}) {
      ZT_CHECK(stage_of(got.value(), name) == stage_of(want.value(), name));
    }
    ZT_CHECK(got.value().x == want.value().x);
  }
  // the units are used again once the backend takes the shape
  Result<BlockResult> back = rig.run(fp4.value(), rig.seq, true);
  ZT_REQUIRE_OK(back);
  ZT_CHECK(back.value().x == quantized.value().x);
}

ZT_TEST(h3_nvfp4, the_4bit_product_asked_for_on_a_backend_without_it_is_an_error_and_the_decoded_product_is_the_other_choice) {
  const BlockDims d = w8a8_dims();
  Nvfp4Weights weights(d, 97, kAllFp4);
  Rig rig(DType::BF16);
  {
    EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", "34");
    Result<H3Block> asked = make_nvfp4_block(rig, weights, Compute::Fp4, true);
    ZT_CHECK_ERR_MSG(asked, Errc::Unsupported, "4-bit product");
    EnvVariable by_name("ZETHUS_NVFP4_COMPUTE", "fp4");
    Result<H3Block> by_variable = make_nvfp4_block(rig, weights, Compute::Auto, true);
    ZT_CHECK_ERR_MSG(by_variable, Errc::Unsupported, "4-bit product");
    Result<H3Block> decoded = make_nvfp4_block(rig, weights, Compute::Dequant, true);  // the other choice is a block like any other
    ZT_REQUIRE_OK(decoded);
    ZT_REQUIRE_OK(decoded.value().reload(weights));
    ZT_CHECK_EQ(decoded.value().weight_decode_counts().fp4_layers, 0u);
  }
  // the variable decides when the option is Auto, and the option beats it
  {
    EnvVariable by_name("ZETHUS_NVFP4_COMPUTE", "fp4");
    Result<H3Block> block = make_nvfp4_block(rig, weights, Compute::Auto, true);
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(weights));
    ZT_CHECK_EQ(block.value().weight_decode_counts().fp4_layers, 4u);
    Result<H3Block> beaten = make_nvfp4_block(rig, weights, Compute::Dequant, true);
    ZT_REQUIRE_OK(beaten);
    ZT_REQUIRE_OK(beaten.value().reload(weights));
    ZT_CHECK_EQ(beaten.value().weight_decode_counts().fp4_layers, 0u);
  }
}

ZT_TEST(h3_nvfp4, the_default_is_the_4bit_product_where_the_backend_has_it_and_the_decoded_one_where_it_has_not) {
  const BlockDims d = w8a8_dims();
  Nvfp4Weights weights(d, 98, kAllFp4);
  Rig rig(DType::BF16);
  {
    Result<H3Block> block = make_nvfp4_block(rig, weights, Compute::Auto, true);
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(weights));
    ZT_CHECK_EQ(block.value().weight_decode_counts().fp4_layers, 4u);
  }
  {
    // not asked for, so a backend without the units is no error: the layers are decoded on the device and multiplied in 16 bits
    EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", "33,34");
    Result<H3Block> block = make_nvfp4_block(rig, weights, Compute::Auto, true);
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(weights));
    ZT_CHECK_EQ(block.value().weight_decode_counts().fp4_layers, 0u);
    ZT_CHECK(block.value().weight_decode_counts().device_layers > 0);
  }
}

ZT_TEST(h3_nvfp4, a_chain_of_blocks_on_the_4bit_units_streamed_ahead_is_the_reloaded_chain_bit_for_bit) {
  const BlockDims d = w8a8_dims();
  constexpr std::size_t kBlocks = 5;
  // the blocks differ in which layers are 4-bit (the Eros file keeps the output projection of some blocks in 16 bits), so the layer of a slot alternates
  // between the 4-bit product and the 16-bit one from one block to the next
  const auto make_sources = [&]() {
    std::vector<Nvfp4Weights> sources;
    for (std::size_t i = 0; i < kBlocks; ++i) sources.emplace_back(d, 120 + i, i % 2 == 0 ? kQkvFc1 : kQkvOutFc1);
    return sources;
  };
  Rig rig(DType::BF16);
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 73);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;

  BlockInputs in;
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  struct Chain {
    std::vector<float> out;
    H3Block::WeightDecodeCounts counts;
  };
  const auto chain = [&](std::vector<Nvfp4Weights>& sources, Compute compute, bool ahead, bool reload_first) {
    Result<H3Block> block = make_nvfp4_block(rig, sources[0], compute, false);
    ZT_REQUIRE_OK(block);
    if (reload_first) ZT_REQUIRE_OK(block.value().reload(sources[0]));
    // a block made from the codes is an NVFP4 model from its first run: it streams ahead without a reload first
    if (compute == Compute::Fp4 || reload_first) ZT_CHECK(block.value().can_prefetch());
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < kBlocks; ++i) {
      if (i > 0) {
        if (ahead) {
          ZT_REQUIRE(block.value().has_prefetched());
          ZT_REQUIRE_OK(block.value().activate_prefetched());
        } else {
          ZT_REQUIRE_OK(block.value().reload(sources[i]));
        }
      } else if (!reload_first) {
        // made from block 0's codes (or values) and not reloaded: the first run is on what create put there
      }
      ZT_REQUIRE_OK(block.value().run(in, false));
      if (ahead && i + 1 < kBlocks) {
        Result<std::uint64_t> mark = rig.ctx.mark();
        ZT_REQUIRE_OK(mark);
        ZT_REQUIRE_OK(block.value().prefetch(sources[i + 1], before));
        before = mark.value();
      }
    }
    Chain result;
    result.out = read_stream(rig.ctx, hidden, elements);
    result.counts = block.value().weight_decode_counts();
    in.hidden = nullptr;
    return result;
  };

  // with no resident cache every layer's codes wait in the layer's standby buffers and are swapped in; with one they are copied once and named
  for (const char* cache_mb : {"0", "64"}) {
    EnvVariable cache("ZETHUS_Q6K_CACHE_MB", cache_mb);
    for (const bool reload_first : {true, false}) {
      std::vector<Nvfp4Weights> serial_sources = make_sources(), ahead_sources = make_sources();
      const Chain serial = chain(serial_sources, Compute::Fp4, false, reload_first);
      const Chain streamed = chain(ahead_sources, Compute::Fp4, true, reload_first);
      ZT_CHECK(serial.out == streamed.out);  // the same blocks on the same values: not a bit apart
      ZT_CHECK(serial.out != s.x);
      ZT_CHECK(streamed.counts.fp4_layers > 0);
      ZT_CHECK_EQ(streamed.counts.fp4_layers, serial.counts.fp4_layers);
      ZT_CHECK_EQ(streamed.counts.int8_layers, 0u);
      ZT_CHECK(streamed.counts.host_layers > 0);  // the 16-bit layers beside the 4-bit ones take the swap
      // a second pass over the same sources (the next step of a job) takes the codes from the cache, where there is one, and changes nothing
      const Chain again = chain(ahead_sources, Compute::Fp4, true, reload_first);
      ZT_CHECK(again.out == streamed.out);
    }
  }

  // near the chain that decodes every layer, and not it
  EnvVariable cache("ZETHUS_Q6K_CACHE_MB", "0");
  std::vector<Nvfp4Weights> fp4_sources = make_sources(), decoded_sources = make_sources();
  const Chain fp4 = chain(fp4_sources, Compute::Fp4, true, true);
  const Chain decoded = chain(decoded_sources, Compute::Dequant, true, true);
  ZT_CHECK_EQ(decoded.counts.fp4_layers, 0u);
  ZT_CHECK(fp4.out != decoded.out);
  const double rel = rel_l2(fp4.out, decoded.out);
  std::printf("  five blocks, 4-bit vs decoded rel_l2 %.3e\n", rel);
  ZT_CHECK(rel <= 0.5);

  // the chain is sensitive to the weights it is given: another set in the middle is another stream
  std::swap(fp4_sources[1], fp4_sources[2]);
  const Chain swapped = chain(fp4_sources, Compute::Fp4, true, true);
  ZT_CHECK(swapped.out != fp4.out);
}

}  // namespace

// ------------------------------------------------------------------------------------------------------ W4A8 layers (ABI 1.20)

// The plugin the W4A8 cases run on: the mock, or the card's (cuda_h3_w4a8_block_test and hip_h3_w4a8_block_test are this source with ZETHUS_W4A8_BLOCK_CUDA or _HIP, under the
// GPU lease): on a device the same cases hold DEQUANT_W4A8, the layers it forms and the streaming ahead of their indices to the bit. The one case that steers the backend through
// the mock's environment (the operations it refuses) stays on the mock.
#if defined(ZETHUS_W4A8_BLOCK_HIP)
constexpr const char* kW4a8Plugin = "hip";
#elif defined(ZETHUS_W4A8_BLOCK_CUDA)
constexpr const char* kW4a8Plugin = "cuda";
#else
constexpr const char* kW4a8Plugin = "mock";
#endif

host::Context w4a8_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, kW4a8Plugin));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

#define W4A8_NEEDS_LEASE()                                                                              \
  do {                                                                                                  \
    if (std::string_view(kW4a8Plugin) != "mock" && !zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held"); \
  } while (0)

// The layers of a block as a W4A8 checkpoint stores them: two 4-bit indices to a byte, an E4M3 scale per 16 values, a 16-entry codebook and a float32 scale per output row (ConvRot
// group 256) for qkv, out, fc1 and fc2; the AdaLN layer and the vectors are SyntheticWeights'. `as_rows` is the same model as an int8 checkpoint would store it: the rows the indices
// decode to (formats/w4a8's host decode, the definition every backend is held to) and the row scales, offered through linear_quantized and nothing else, which is the reference
// the W4A8 block must be, to the bit.
class W4a8Weights final : public BlockWeightSource {
 public:
  W4a8Weights(const BlockDims& d, std::uint64_t seed, bool as_rows = false) : as_rows_(as_rows), base_(d, seed) {
    Lcg rng(seed * 31 + 17);
    for (const LinearSlot slot : {LinearSlot::Qkv, LinearSlot::Out, LinearSlot::Fc1, LinearSlot::Fc2}) {
      const Shape sh = shape_of(slot, d);
      Stored& st = stored_[index_of(slot)];
      st.out = sh.out;
      st.in = sh.in;
      st.packed.resize(static_cast<std::size_t>(sh.out) * sh.in / 2);
      for (std::uint8_t& b : st.packed) b = static_cast<std::uint8_t>(std::clamp(std::lround(rng.next() * 127.5 + 127.5), 0L, 255L));
      st.scales.resize(static_cast<std::size_t>(sh.out) * sh.in / 16);
      for (std::uint8_t& b : st.scales) {
        // a normal E4M3 value of either sign (never the format's NaN): 2^-4 .. 2^2 times 1 .. 1.875
        const auto sign = static_cast<std::uint32_t>(rng.next() < 0.0 ? 1 : 0);
        const auto e = static_cast<std::uint32_t>(3 + std::min(6L, std::lround((rng.next() * 0.5 + 0.5) * 6.99)));
        const auto m = static_cast<std::uint32_t>(std::min(7L, std::lround((rng.next() * 0.5 + 0.5) * 7.99)));
        b = static_cast<std::uint8_t>((sign << 7) | (e << 3) | m);
      }
      st.book.resize(w4a8::kCodebookSize);
      for (std::size_t k = 0; k < st.book.size(); ++k) st.book[k] = static_cast<float>((static_cast<double>(k) - 7.5) * 9.0 + rng.next() * 2.0);  // reaches the clamp at +-127
      st.channel.resize(sh.out);
      for (float& v : st.channel) v = static_cast<float>((0.5 + 0.5 * std::fabs(rng.next())) * 1.6 / (std::sqrt(static_cast<double>(sh.in)) * 64.0));
      w4a8::Layer layer;
      layer.out_features = sh.out;
      layer.in_features = sh.in;
      layer.packed = st.packed;
      layer.scales = st.scales;
      layer.codebook = st.book;
      st.rows.resize(static_cast<std::size_t>(sh.out) * sh.in);
      if (!w4a8::decode_rows(layer, 0, sh.out, st.rows.data()).ok()) zt::fatal(__FILE__, __LINE__, "the host decode of a synthetic W4A8 layer failed");
    }
  }

  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == LinearSlot::Adaln || slot == LinearSlot::Gate) return base_.linear(slot);
    const Stored& st = stored_[index_of(slot)];
    LinearWeights w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = 256;
    w.weight.resize(st.rows.size());
    for (std::size_t r = 0; r < st.out; ++r) {
      for (std::size_t c = 0; c < st.in; ++c) w.weight[r * st.in + c] = static_cast<float>(st.rows[r * st.in + c]) * st.channel[r];
    }
    return w;
  }
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    ++rows_asked;
    if (!as_rows_ || slot == LinearSlot::Adaln || slot == LinearSlot::Gate) return make_error(Errc::Unsupported, "this layer is stored as W4A8 indices, or as floats");
    const Stored& st = stored_[index_of(slot)];
    ltx25::QuantizedLinear w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = 256;
    w.q = st.rows;
    w.scale = st.channel;
    return w;
  }
  Result<ltx25::W4a8Linear> linear_w4a8(LinearSlot slot) override {
    ++asked;
    if (as_rows_ || slot == LinearSlot::Adaln || slot == LinearSlot::Gate) return make_error(Errc::Unsupported, "this layer is stored as int8 rows or as floats");
    const Stored& st = stored_[index_of(slot)];
    ltx25::W4a8Linear w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = 256;
    w.packed = st.packed;
    w.scales = st.scales;
    w.codebook = st.book;
    w.channel_scale = st.channel;
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

  int asked{0};
  int rows_asked{0};

 private:
  struct Stored {
    std::uint32_t out{0}, in{0};
    std::vector<std::uint8_t> packed, scales;
    std::vector<float> book, channel;
    std::vector<std::int8_t> rows;
  };
  bool as_rows_;
  SyntheticWeights base_;
  std::array<Stored, kLinearSlotCount> stored_;
};

// One block run on the FastH3 path (the modulation comes with the run) over `weights`, from the same input every time.
struct W4a8Run {
  std::vector<float> out;
  H3Block::WeightDecodeCounts counts;
};

W4a8Run run_streaming_block(Rig& rig, H3Block& block) {
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(rig.dims, static_cast<std::size_t>(s.temb_rows) * kModalities, 73);
  host::Buffer hidden = upload_stream(rig.ctx, s.x);
  BlockInputs in;
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;
  in.hidden = &hidden;
  ZT_REQUIRE_OK(block.run(in, false));
  W4a8Run result;
  result.out = read_stream(rig.ctx, hidden, static_cast<std::size_t>(s.tokens) * rig.dims.hidden);
  result.counts = block.weight_decode_counts();
  return result;
}

ZT_TEST(h3_w4a8, a_w4a8_block_is_the_w8a8_block_of_its_decoded_rows_to_the_bit) {
  W4A8_NEEDS_LEASE();
  const BlockDims d = w8a8_dims();
  W4a8Weights indices(d, 100), rows(d, 100, /*as_rows=*/true);  // the same seed: the same layers
  Rig rig(DType::BF16, w4a8_context());
  Result<H3Block> from_indices = make_streaming_block(rig, indices, Mode::Auto);
  Result<H3Block> from_rows = make_streaming_block(rig, rows, Mode::Auto);
  ZT_REQUIRE_OK(from_indices);
  ZT_REQUIRE_OK(from_rows);
  ZT_CHECK_EQ(indices.asked, 4);       // qkv, out, fc1, fc2 asked for their indices once
  ZT_CHECK_EQ(indices.rows_asked, 0);  // and nothing asked for rows: the layers were W4A8 ones
  ZT_CHECK(rows.rows_asked >= 4);
  const W4a8Run a = run_streaming_block(rig, from_indices.value());
  const W4a8Run b = run_streaming_block(rig, from_rows.value());
  ZT_CHECK(a.out == b.out);
  ZT_CHECK(a.out != rig.seq.x);
  // the same again: nothing is left over from the run before
  const W4a8Run again = run_streaming_block(rig, from_indices.value());
  ZT_CHECK(again.out == a.out);

  // a reload from the indices (the layers exist: the rows are formed in their buffers) is the made block too, and counts its layers as int8 ones
  Result<H3Block> reloaded = make_streaming_block(rig, indices, Mode::Auto);
  ZT_REQUIRE_OK(reloaded);
  W4a8Weights other(d, 101), other_rows(d, 101, true);
  ZT_REQUIRE_OK(reloaded.value().reload(other));
  Result<H3Block> reference = make_streaming_block(rig, other_rows, Mode::Auto);
  ZT_REQUIRE_OK(reference);
  const W4a8Run r = run_streaming_block(rig, reloaded.value());
  const W4a8Run want = run_streaming_block(rig, reference.value());
  ZT_CHECK(r.out == want.out);
  ZT_CHECK(r.out != a.out);  // another set of layers is another block
  ZT_CHECK_EQ(r.counts.int8_layers, 4u);
  ZT_CHECK_EQ(r.counts.device_layers, 4u);
  ZT_CHECK_EQ(r.counts.host_layers, 0u);
  // and back: the rows the first reload left are replaced, whole
  ZT_REQUIRE_OK(reloaded.value().reload(indices));
  ZT_CHECK(run_streaming_block(rig, reloaded.value()).out == a.out);
}

ZT_TEST(h3_w4a8, a_backend_that_declines_the_decode_has_the_host_form_the_same_rows) {
  const BlockDims d = w8a8_dims();
  W4a8Weights indices(d, 102), rows(d, 102, true);
  Rig rig(DType::BF16);
  Result<H3Block> reference = make_streaming_block(rig, rows, Mode::Auto);
  ZT_REQUIRE_OK(reference);
  const W4a8Run want = run_streaming_block(rig, reference.value());
  {
    EnvVariable refuse("ZETHUS_MOCK_REFUSE_OPS", "35");  // DEQUANT_W4A8
    Result<H3Block> made = make_streaming_block(rig, indices, Mode::Auto);
    ZT_REQUIRE_OK(made);
    ZT_CHECK(run_streaming_block(rig, made.value()).out == want.out);
    W4a8Weights next(d, 103), next_rows(d, 103, true);
    ZT_REQUIRE_OK(made.value().reload(next));
    Result<H3Block> next_reference = make_streaming_block(rig, next_rows, Mode::Auto);
    ZT_REQUIRE_OK(next_reference);
    ZT_CHECK(run_streaming_block(rig, made.value()).out == run_streaming_block(rig, next_reference.value()).out);
    // a layer that declines is not streamed ahead (the host's rows have no standby), and says so
    ZT_CHECK_ERR_MSG(made.value().prefetch(indices, 0), Errc::Unsupported, "DEQUANT_W4A8");
  }
}

ZT_TEST(h3_w4a8, a_chain_streamed_ahead_is_the_reloaded_chain_bit_for_bit) {
  W4A8_NEEDS_LEASE();
  const BlockDims d = w8a8_dims();
  constexpr std::size_t kBlocks = 5;
  const auto make_sources = [&]() {
    std::vector<W4a8Weights> sources;
    for (std::size_t i = 0; i < kBlocks; ++i) sources.emplace_back(d, 110 + i);
    return sources;
  };
  Rig rig(DType::BF16, w4a8_context());
  const Sequence& s = rig.seq;
  Result<RopeTables> rope = RopeTables::create(rig.ctx, rig.dims, rig.act, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const std::vector<float> modulation = make_modulation(d, static_cast<std::size_t>(s.temb_rows) * kModalities, 74);
  const std::size_t elements = static_cast<std::size_t>(s.tokens) * d.hidden;

  BlockInputs in;
  in.tokens = s.tokens;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Dense;

  struct Chain {
    std::vector<float> out;
    H3Block::WeightDecodeCounts counts;
    std::uint32_t prefetched{0};
  };
  // The transformer's order: block 0 is made from its indices, block i + 1 is queued behind the run of block i with the mark taken after the run of block i - 1, and block i is
  // switched to by the fence (its indices are decoded there, on the compute stream).
  const auto chain = [&](std::vector<W4a8Weights>& sources, bool ahead) {
    Result<H3Block> block = make_streaming_block(rig, sources[0], Mode::Auto);
    ZT_REQUIRE_OK(block);
    ZT_CHECK(block.value().can_prefetch());
    host::Buffer hidden = upload_stream(rig.ctx, s.x);
    in.hidden = &hidden;
    Chain result;
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < kBlocks; ++i) {
      if (i > 0) {
        if (ahead) {
          ZT_REQUIRE(block.value().has_prefetched());
          ZT_REQUIRE_OK(block.value().activate_prefetched());
          ++result.prefetched;
        } else {
          ZT_REQUIRE_OK(block.value().reload(sources[i]));
        }
      }
      ZT_REQUIRE_OK(block.value().run(in, false));
      if (ahead && i + 1 < kBlocks) {
        Result<std::uint64_t> mark = rig.ctx.mark();
        ZT_REQUIRE_OK(mark);
        ZT_REQUIRE_OK(block.value().prefetch(sources[i + 1], before));
        ZT_CHECK(block.value().has_prefetched());
        before = mark.value();
      }
    }
    result.out = read_stream(rig.ctx, hidden, elements);
    result.counts = block.value().weight_decode_counts();
    in.hidden = nullptr;
    return result;
  };

  // with no resident cache every layer's indices wait in the layer's standby buffers; with one they are copied once and named
  for (const char* cache_mb : {"0", "64"}) {
    EnvVariable cache("ZETHUS_Q6K_CACHE_MB", cache_mb);
    std::vector<W4a8Weights> serial_sources = make_sources(), ahead_sources = make_sources();
    const Chain serial = chain(serial_sources, false);
    const Chain streamed = chain(ahead_sources, true);
    ZT_CHECK(serial.out == streamed.out);  // the same blocks on the same values: not a bit apart
    ZT_CHECK(serial.out != s.x);
    ZT_CHECK_EQ(streamed.prefetched, static_cast<std::uint32_t>(kBlocks - 1));
    ZT_CHECK_EQ(streamed.counts.int8_layers, 4u * (kBlocks - 1));
    ZT_CHECK_EQ(serial.counts.int8_layers, 4u * (kBlocks - 1));
    ZT_CHECK_EQ(streamed.counts.device_layers, serial.counts.device_layers);
    ZT_CHECK_EQ(streamed.counts.host_layers, serial.counts.host_layers);
    // a second pass over the same sources (the next step of a job) takes the indices from the cache, where there is one, and changes nothing
    const Chain again = chain(ahead_sources, true);
    ZT_CHECK(again.out == streamed.out);
  }

  // and it is the chain of the int8 rows those layers decode to, through the W8A8 path that was there
  {
    EnvVariable cache("ZETHUS_Q6K_CACHE_MB", "0");
    std::vector<W4a8Weights> indices = make_sources();
    const Chain from_indices = chain(indices, true);
    std::vector<W4a8Weights> rows;
    for (std::size_t i = 0; i < kBlocks; ++i) rows.emplace_back(d, 110 + i, true);
    const auto rows_chain = [&]() {
      Result<H3Block> block = make_streaming_block(rig, rows[0], Mode::Auto);
      ZT_REQUIRE_OK(block);
      host::Buffer hidden = upload_stream(rig.ctx, s.x);
      in.hidden = &hidden;
      for (std::size_t i = 0; i < kBlocks; ++i) {
        if (i > 0) ZT_REQUIRE_OK(block.value().reload(rows[i]));
        ZT_REQUIRE_OK(block.value().run(in, false));
      }
      std::vector<float> out = read_stream(rig.ctx, hidden, elements);
      in.hidden = nullptr;
      return out;
    };
    ZT_CHECK(rows_chain() == from_indices.out);
    // the chain is sensitive to the weights it is given: another set in the middle is another stream
    std::swap(indices[1], indices[2]);
    ZT_CHECK(chain(indices, true).out != from_indices.out);
  }
}

ZT_TEST(h3_w4a8, a_layer_of_a_streamed_block_that_changes_its_form_is_refused_by_name_and_the_block_recovers) {
  W4A8_NEEDS_LEASE();
  const BlockDims d = w8a8_dims();
  W4a8Weights indices(d, 120), next(d, 121), rows(d, 122, true);
  Rig rig(DType::BF16, w4a8_context());
  Result<H3Block> block = make_streaming_block(rig, indices, Mode::Auto);
  ZT_REQUIRE_OK(block);
  ZT_REQUIRE_OK(block.value().prefetch(next, 0));  // the second set is made: W4A8 layers have no place in it
  ZT_REQUIRE_OK(block.value().activate_prefetched());
  // the same block reloaded with int8 rows (a layer that was W4A8 now holds rows) and then asked to stream ahead: the layer has no place in the set that was made
  ZT_REQUIRE_OK(block.value().reload(rows));
  ZT_CHECK_ERR_MSG(block.value().prefetch(rows, 0), Errc::Unsupported, "second set");
  ZT_CHECK(!block.value().has_prefetched());
  // and back to indices: it streams again
  ZT_REQUIRE_OK(block.value().reload(indices));
  ZT_REQUIRE_OK(block.value().prefetch(next, 0));
  ZT_CHECK(block.value().has_prefetched());
}



// W8A8Weights with one norm vector a value short (the vectors are the base's, through it).
class ShortVectorWeights final : public BlockWeightSource {
 public:
  ShortVectorWeights(const BlockDims& d, std::uint64_t seed) : inner_(d, seed) {}
  Result<ltx25::LinearWeights> linear(LinearSlot slot) override { return inner_.linear(slot); }
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override { return inner_.linear_quantized(slot); }
  Result<std::vector<float>> vector(VectorSlot slot) override {
    Result<std::vector<float>> v = inner_.vector(slot);
    if (v && slot == VectorSlot::Norm2) v.value().pop_back();
    return v;
  }

 private:
  W8A8Weights inner_;
};

// ------------------------------------------------------- a prefetch checked whole before it is queued
//
// can_prefetch says what the block's layers are, not what a source holds: a layer with a scale short, a bias, a ConvRot group the
// operations do not have, damaged rows, or a vector a value short is refused by its refill. Refused after the layers before it were
// queued and the second set was made, that left a half-staged standby set for nothing. Every layer and vector is now asked for and
// checked first, with the message the refill would have given and by the layer's name, and nothing is queued or allocated.
ZT_TEST(h3_w8a8, a_prefetch_checks_every_layer_and_vector_before_it_queues_one) {
  const BlockDims d = w8a8_dims();
  W8A8Weights good(d, 94);
  Rig rig(DType::BF16);
  Result<H3Block> block = make_streaming_block(rig, good, Mode::Auto);
  ZT_REQUIRE_OK(block);
  const std::uint64_t held = rig.ctx.allocation_stats().live_bytes;
  const auto refuses_whole = [&](BlockWeightSource& source, Errc code, const char* layer, const char* text) {
    const Status status = block.value().prefetch(source, 0);
    if (status.ok() || status.error().code != code || status.error().message.find(layer) == std::string::npos ||
        status.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("prefetch refusing %s with \"%s\": got %s", layer, text, zt::error_text(status).c_str()));
    }
    ZT_CHECK(!block.value().has_prefetched());
    ZT_CHECK_EQ(rig.ctx.allocation_stats().live_bytes, held);  // no copy queued, no second set made
  };
  {
    W8A8Weights short_scales(d, 95);
    short_scales.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
      if (slot == LinearSlot::Fc2) w.scale.pop_back();
      return {};
    };
    refuses_whole(short_scales, Errc::InvalidArgument, "mlp.fc2", "scales");
  }
  {
    W8A8Weights damaged(d, 96);
    damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear&) -> Status {
      if (slot == LinearSlot::Fc2) return make_error(Errc::Corrupt, "the rows are damaged");
      return {};
    };
    refuses_whole(damaged, Errc::Corrupt, "mlp.fc2", "the rows are damaged");
  }
  {
    W8A8Weights biased(d, 97);
    biased.biases[index_of(LinearSlot::Fc2)] = std::vector<float>(d.ffn, 0.25F);
    refuses_whole(biased, Errc::Unsupported, "mlp.fc2", "bias");
  }
  {
    W8A8Weights grouped(d, 98);
    grouped.groups[index_of(LinearSlot::Fc2)] = 128;
    refuses_whole(grouped, Errc::Unsupported, "mlp.fc2", "ConvRot group 128");
  }
  {
    ShortVectorWeights short_vector(d, 99);
    refuses_whole(short_vector, Errc::InvalidArgument, "vector", "expected");
  }
  // and the good source goes up whole afterwards, second set and all
  ZT_REQUIRE_OK(block.value().prefetch(good, 0));
  ZT_CHECK(block.value().has_prefetched());
  ZT_CHECK(rig.ctx.allocation_stats().live_bytes > held);
}
