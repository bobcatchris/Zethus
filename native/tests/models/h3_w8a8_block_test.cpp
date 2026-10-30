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
//     foreign-group rows and a source without rows by the layer's name, then recovers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "h3_reference.hpp"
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
    if (slot == LinearSlot::Adaln) return base_.linear(slot);
    const Stored& st = stored_[index_of(slot)];
    LinearWeights w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = groups[index_of(slot)];
    w.weight.resize(st.q.size());
    for (std::size_t r = 0; r < st.out; ++r) {
      for (std::size_t c = 0; c < st.in; ++c) w.weight[r * st.in + c] = static_cast<float>(st.q[r * st.in + c]) * st.scale[r];
    }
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
    if (edit != nullptr) {
      if (Status s = edit(slot, w); !s.ok()) return std::move(s).take_error();
    }
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

  std::array<bool, kLinearSlotCount> offered{{true, true, true, true, true, true}};  // false: Unsupported, a layer stored in a float type
  std::array<std::uint32_t, kLinearSlotCount> groups{{16, 256, 256, 256, 256, 256}};
  Status (*edit)(LinearSlot, ltx25::QuantizedLinear&){nullptr};  // changes what the rows say: damage, another shape, a bias
  int rows_asked{0};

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

// A mock device, one activation type, and the sequences the blocks of a test run over.
class Rig {
 public:
  explicit Rig(DType activation) : act(activation), ctx(mock_context()), dims(w8a8_dims()), seq(sequence(10)) {}

  // `tokens` split into three segments of different AdaLN rows (10 is the layout of three_segments()); a run of fewer than 10 is one segment
  Sequence sequence(std::uint32_t tokens) const {
    if (tokens < 10) return make_sequence(dims, tokens, 2, {{0, tokens, 1}}, 141 + tokens);
    const std::uint32_t a = tokens * 3 / 10, b = tokens * 2 / 10;
    return make_sequence(dims, tokens, 2, {{0, a, 1}, {a, b, 0}, {a + b, tokens - a - b, 5}}, 141 + tokens);
  }

  Result<H3Block> make(BlockWeightSource& from, Mode mode, bool with_gate = false) {
    BlockOptions options;
    options.int8_linear = mode;
    return H3Block::create(ctx, dims, act, from, options, true, with_gate);
  }

  Result<BlockResult> run(H3Block& block, const Sequence& s, bool capture = false, AttentionProvider* provider = nullptr) {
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

}  // namespace
