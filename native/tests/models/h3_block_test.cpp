// The MiniMax H3 block with no checkpoint: synthetic weights through the mock backend plugin, checked against a float64
// implementation of the block that is written in this file and shares no code with the one under test (it takes the Hadamard matrix
// of a ConvRot group from the LTX weight reader, which has its own tests, and nothing else). The same graph against the real
// checkpoint and the engine's golden tensors is h3_block_golden_test.
//
// What is checked, beyond every stage against the float64 definition (float32 and bfloat16 activations):
//   * the partial RoPE rotates the first 2 * pairs channels of a head and leaves the rest bit for bit as they were;
//   * the AdaLN row of a Segment is the one that modulates its tokens, and cutting a run of tokens that share a row into several
//     Segments changes nothing;
//   * the result does not depend on the attention score budget (the pieces of query rows are independent);
//   * the fused attention agrees with the dense definition within bfloat16 resolution, over a length that is not a multiple of 64;
//   * the block runs again over other sequence lengths and other Segment layouts;
//   * a layer reloaded through the device decode (ABI 1.6 DEQUANT_INT8) is the layer the host decode makes, bit for bit; the choice between the
//     two (BlockOptions::weight_decode, ZETHUS_WEIGHT_DECODE) falls back to the host only where it may; and a device reload names the layer
//     whose rows are damaged or misshapen and recovers afterwards;
//   * every refusal: malformed inputs, tables of the wrong sequence or type, a layer or a vector of the wrong shape;
//   * the four norm vectors packed into one allocation per weight set and uploaded as one range (BlockOptions::vector_upload): the layout,
//     the packing, the views, one upload per set, the same output bit for bit, every vector checked before any is written, and what a
//     refused upload, a cancelled load and a refused allocation leave behind.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numbers>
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

// ---------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_block, slot_names_are_the_checkpoints) {
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Adaln)), std::string("adaln_proj.linear"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Qkv)), std::string("attn.qkv_proj"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Out)), std::string("attn.out_proj"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Fc1)), std::string("mlp.fc1"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Fc2)), std::string("mlp.fc2"));
  ZT_CHECK_EQ(std::string(linear_slot_name(LinearSlot::Gate)), std::string("attn.gate_proj"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::Norm1)), std::string("norm1.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::Norm2)), std::string("norm2.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::QNorm)), std::string("attn.q_norm.weight"));
  ZT_CHECK_EQ(std::string(vector_slot_name(VectorSlot::KNorm)), std::string("attn.k_norm.weight"));
}

// The default dims are the real model's: the numbers the manifest and the golden record.
ZT_TEST(h3_block, default_dims_are_the_models) {
  const BlockDims d;
  ZT_CHECK_EQ(d.hidden, 5376u);
  ZT_CHECK_EQ(d.heads, 56u);
  ZT_CHECK_EQ(d.head_dim, 128u);
  ZT_CHECK_EQ(d.inner(), 7168u);
  ZT_CHECK_EQ(d.ffn, 14336u);
  ZT_CHECK_EQ(d.time_dim, 2688u);
  ZT_CHECK_EQ(d.rope_pairs, 48u);
  ZT_CHECK_EQ(shape_of(LinearSlot::Adaln, d).out, 96768u);
}

ZT_TEST(h3_block, float32_matches_a_float64_definition) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 11);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 101);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);

  ZT_REQUIRE_EQ(run.result.stages.size(), std::size(kStages));
  for (std::size_t i = 0; i < std::size(kStages); ++i) ZT_CHECK_EQ(run.result.stages[i].name, std::string(kStages[i]));
  for (const char* name : kStages) {
    const auto got = run.stages.find(name);
    ZT_REQUIRE(got != run.stages.end());
    const double rel = rel_l2(got->second, want.by_name.at(name));
    std::printf("  f32  %-9s rel_l2 %.3e\n", name, rel);
    if (!(rel <= 2e-5)) zt::record_failure(__FILE__, __LINE__, strf("stage %s: rel_l2 %.3e exceeds 2e-5", name, rel));
  }
  ZT_CHECK_EQ(run.result.x.size(), static_cast<std::size_t>(10) * d.hidden);
  ZT_CHECK(run.result.seconds >= 0.0);
}

ZT_TEST(h3_block, bfloat16_stays_near_a_float64_definition) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 11);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 101);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);
  // bfloat16 has 8 bits of significand: every rounded value is off by up to 2^-9, and the errors add up over a block of seven products
  for (const char* name : {"n1", "qkv", "core", "attn_out", "x1", "n2", "act", "mlp_out", "out"}) {
    const double rel = rel_l2(run.stages.at(name), want.by_name.at(name));
    std::printf("  bf16 %-9s rel_l2 %.3e\n", name, rel);
    if (!(rel <= 5e-2)) zt::record_failure(__FILE__, __LINE__, strf("bf16 stage %s: rel_l2 %.3e exceeds 5e-2", name, rel));
  }
}

ZT_TEST(h3_block, the_partial_rope_rotates_only_the_named_channels) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 12);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 102);
  host::Context ctx = mock_context();
  const Run run = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const std::size_t T = s.tokens, in = d.inner(), hd = d.head_dim, P = d.rope_pairs;
  for (const auto& pair : {std::pair<const char*, const char*>{"qn", "qr"}, {"kn", "kr"}}) {
    const std::vector<float>& before = run.stages.at(pair.first);
    const std::vector<float>& after = run.stages.at(pair.second);
    std::size_t untouched = 0, mismatched = 0;
    double worst = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
      for (std::size_t h = 0; h < d.heads; ++h) {
        const std::size_t base = t * in + h * hd;
        for (std::size_t c = 2 * P; c < hd; ++c) {  // the channels past the rotated ones: not a bit different
          ++untouched;
          if (std::memcmp(&before[base + c], &after[base + c], sizeof(float)) != 0) ++mismatched;
        }
        for (std::size_t i = 0; i < P; ++i) {  // the rotated pairs, by the definition
          const double cs = static_cast<double>(s.cos[t * P + i]), sn = static_cast<double>(s.sin[t * P + i]);
          const double a = before[base + i], b = before[base + i + P];
          worst = std::max(worst, std::fabs(after[base + i] - (a * cs - b * sn)));
          worst = std::max(worst, std::fabs(after[base + i + P] - (b * cs + a * sn)));
        }
      }
    }
    ZT_CHECK(untouched > 0);
    ZT_CHECK_EQ(mismatched, static_cast<std::size_t>(0));
    ZT_CHECK(worst <= 1e-6);
  }
}

ZT_TEST(h3_block, a_segment_takes_its_own_adaln_row) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 13);
  const Sequence base = make_sequence(d, 10, 2, {{0, 10, 0}}, 103);
  Sequence other = base;
  other.segments = {{0, 10, 4}};
  host::Context ctx = mock_context();
  const Run a = run_block(ctx, d, DType::F32, weights, base, Attention::Dense, {}, false);
  const Run b = run_block(ctx, d, DType::F32, weights, other, Attention::Dense, {}, false);
  ZT_CHECK(rel_l2(a.result.x, b.result.x) > 1e-3);  // another row modulates differently

  // cutting a run of tokens that share a row into pieces changes nothing, not a bit
  Sequence cut = other;
  cut.segments = {{0, 1, 4}, {1, 4, 4}, {5, 5, 4}};
  const Run c = run_block(ctx, d, DType::F32, weights, cut, Attention::Dense, {}, false);
  ZT_CHECK(b.result.x == c.result.x);

  // and each token is modulated by its own row: the same tokens with two rows match the float64 definition
  const Sequence mixed = make_sequence(d, 10, 2, {{0, 6, 3}, {6, 4, 2}}, 103);
  const Run m = run_block(ctx, d, DType::F32, weights, mixed, Attention::Dense);
  const Stages want = reference_stages(d, weights, mixed);
  ZT_CHECK(rel_l2(m.stages.at("out"), want.by_name.at("out")) <= 2e-5);
}

ZT_TEST(h3_block, the_score_budget_does_not_change_the_result) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 14);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 104);
  host::Context ctx = mock_context();
  BlockOptions tiny;
  tiny.score_budget_elements = 1;  // one query row per piece
  const Run whole = run_block(ctx, d, DType::F32, weights, s, Attention::Dense, {}, false);
  const Run pieces = run_block(ctx, d, DType::F32, weights, s, Attention::Dense, tiny, false);
  ZT_CHECK(whole.result.x == pieces.result.x);
  const Run whole16 = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, {}, false);
  const Run pieces16 = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, tiny, false);
  ZT_CHECK(whole16.result.x == pieces16.result.x);
}

// ABI 1.11: the q and k norm and RoPE as one HEAD_ROPE each, against the chain of five operations (ROW_NORM, the exchange GEMM, MUL, MUL, ADD)
// the block runs when it is asked not to (or when the run captures stages). The operation rounds where the chain rounds, so the block's output
// is the same bits; the dims are the small ones (heads of 16 channels, 5 of 8 pairs rotated) and the model's (heads of 128, 48 pairs).
ZT_TEST(h3_block, the_fused_head_rope_is_the_chain_of_five_operations_to_the_bit) {
  BlockOptions chain, fused;
  chain.head_rope = BlockOptions::HeadRope::Off;
  fused.head_rope = BlockOptions::HeadRope::On;  // insists: create fails where the backend has none
  for (const DType type : {DType::F32, DType::BF16}) {
    for (const BlockDims& d : {small_dims(), flash_dims()}) {
      SyntheticWeights weights(d, 41);
      const Sequence s = make_sequence(d, 70, 2, {{0, 20, 1}, {20, 50, 2}}, 109);
      host::Context ctx = mock_context();
      const Run a = run_block(ctx, d, type, weights, s, Attention::Dense, chain, false);
      const Run b = run_block(ctx, d, type, weights, s, Attention::Dense, fused, false);
      ZT_REQUIRE_EQ(a.result.x.size(), b.result.x.size());
      ZT_CHECK(a.result.x == b.result.x);
      // the run is not all zeros or all the same: another angle table gives another result
      Sequence other = s;
      for (float& angle : other.sin) angle = -angle;
      const Run c = run_block(ctx, d, type, weights, other, Attention::Dense, fused, false);
      ZT_CHECK(c.result.x != b.result.x);
    }
  }
}

ZT_TEST(h3_block, the_fused_attention_agrees_with_the_dense_definition) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 15);
  // 70 tokens: not a multiple of 64, so the value transpose scratch is padded
  const Sequence s = make_sequence(d, 70, 2, {{0, 20, 1}, {20, 50, 2}}, 105);
  host::Context ctx = mock_context();
  const Run dense = run_block(ctx, d, DType::BF16, weights, s, Attention::Dense, {}, false);
  const Run fused = run_block(ctx, d, DType::BF16, weights, s, Attention::Flash, {}, false);
  const double rel = rel_l2(fused.result.x, dense.result.x);
  std::printf("  fused vs dense (bf16, 70 tokens): rel_l2 %.3e\n", rel);
  ZT_CHECK(rel <= 2e-2);

  // the float32 run with the dense attention is the float64 definition: the fused one is judged by the dense one, not by itself
  const Run dense32 = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);
  ZT_CHECK(rel_l2(dense32.stages.at("out"), want.by_name.at("out")) <= 2e-5);
  ZT_CHECK(rel_l2(fused.result.x, want.by_name.at("out")) <= 5e-2);
}

// An attention provider that asks the backend for the fused operation itself and keeps what it was told: the seam the sparse module
// plugs into, in miniature. Its result must be the block's own FLASH result to the bit, because it is the same operation on the same
// buffers.
class FlashProvider final : public AttentionProvider {
 public:
  Status attend(const AttentionCall& call) override {
    ++calls;
    last = call;
    if (call.context == nullptr || call.q == nullptr || call.k == nullptr || call.v == nullptr || call.out == nullptr) {
      return make_error(Errc::InvalidArgument, "the block handed the provider an empty call");
    }
    const std::uint64_t rounded = (static_cast<std::uint64_t>(call.tokens) + 63u) / 64u * 64u;
    Result<host::Buffer> scratch = call.context->allocate(static_cast<std::uint64_t>(call.heads) * call.head_dim * rounded * sizeof(std::uint16_t));
    if (!scratch) return std::move(scratch).take_error();
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_FLASH_ATTN;
    d.dtype = ZETHUS_DTYPE_BF16;
    d.rows = call.tokens;
    d.heads = call.heads;
    d.head_dim = call.head_dim;
    d.scalar = std::numbers::log2e / std::sqrt(static_cast<double>(call.head_dim));
    d.attn_batch = 1;
    d.attn_key_rows = call.tokens;
    const host::BufferRef refs[] = {{call.q, 0}, {call.k, 0}, {call.v, 0}, {call.out, 0}, {&scratch.value(), 0}};
    if (Status s = call.context->op(d, refs); !s.ok()) return s;
    return call.context->synchronize();  // the scratch is freed when this function returns
  }

  int calls{0};
  AttentionCall last;
};

ZT_TEST(h3_block, a_provided_attention_is_told_its_layer_and_shape_and_matches_the_fused_one) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 18);
  const Sequence s = make_sequence(d, 70, 2, {{0, 20, 1}, {20, 50, 2}}, 107);
  host::Context ctx = mock_context();
  const Run fused = run_block(ctx, d, DType::BF16, weights, s, Attention::Flash, {}, false);
  FlashProvider provider;
  const Run provided = run_block(ctx, d, DType::BF16, weights, s, Attention::Provided, {}, false, &provider, 37);
  ZT_CHECK_EQ(provider.calls, 1);
  ZT_CHECK_EQ(provider.last.layer, 37u);
  ZT_CHECK_EQ(provider.last.tokens, 70u);
  ZT_CHECK_EQ(provider.last.heads, d.heads);
  ZT_CHECK_EQ(provider.last.head_dim, d.head_dim);
  ZT_CHECK(provider.last.activation == DType::BF16);
  ZT_REQUIRE_EQ(provided.result.x.size(), fused.result.x.size());
  std::size_t differing = 0;
  for (std::size_t i = 0; i < fused.result.x.size(); ++i) differing += provided.result.x[i] != fused.result.x[i] ? 1u : 0u;
  ZT_CHECK_EQ(differing, 0u);  // the same operation on the same buffers

  // a second run asks again, with the layer it is given
  const Run again = run_block(ctx, d, DType::BF16, weights, s, Attention::Provided, {}, false, &provider, 3);
  ZT_CHECK_EQ(provider.calls, 2);
  ZT_CHECK_EQ(provider.last.layer, 3u);
  (void)again;
}

// A provider that keeps what the block handed it, the gate included, and returns the value rows as its result so that the block can go on:
// the seam VSA plugs into, in miniature.
class GateProvider final : public AttentionProvider {
 public:
  explicit GateProvider(bool wanted) : wanted_(wanted) {}
  bool wants_gate() const override { return wanted_; }
  Status attend(const AttentionCall& call) override {
    ++calls;
    handed_gate = call.gate != nullptr;
    const std::uint64_t elements = static_cast<std::uint64_t>(call.tokens) * call.heads * call.head_dim;
    const std::uint64_t bytes = elements * dtype_size(call.activation);
    if (Status s = call.context->synchronize(); !s.ok()) return s;
    std::vector<std::byte> raw(static_cast<std::size_t>(bytes));
    if (call.gate != nullptr) {
      if (Status s = call.context->download(*call.gate, 0, raw); !s.ok()) return s;
      gate.assign(static_cast<std::size_t>(elements), 0.0F);
      if (call.activation == DType::F32) {
        std::memcpy(gate.data(), raw.data(), raw.size());
      } else {
        for (std::size_t i = 0; i < gate.size(); ++i) {
          std::uint16_t bits;
          std::memcpy(&bits, raw.data() + 2 * i, sizeof bits);
          gate[i] = bf16_to_f32(bits);
        }
      }
    }
    if (Status s = call.context->download(*call.v, 0, raw); !s.ok()) return s;
    return call.context->upload(*call.out, 0, raw);
  }

  int calls{0};
  bool handed_gate{false};
  std::vector<float> gate;

 private:
  bool wanted_;
};

// The gate of VSA is a fourth product of the input the query, key and value read: what the provider is handed, and what the capture reports,
// is Linear(n1) of the gate layer by the float64 definition; a provider that does not want it is handed nothing and the block does not make it.
ZT_TEST(h3_block, a_provider_that_wants_the_gate_is_handed_the_projection_of_the_attention_input) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 21);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 121);
  const Stages want = reference_stages(d, weights, s);
  const Vec gate_want = linear_ref(weights.layer(LinearSlot::Gate), want.by_name.at("n1"), s.tokens);

  const auto run = [&](DType act, bool with_gate, GateProvider& provider) -> Result<BlockResult> {
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, act, weights, {}, true, with_gate);
    ZT_REQUIRE_OK(block);
    Result<RopeTables> rope = RopeTables::create(ctx, d, act, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    in.attention = Attention::Provided;
    in.provider = &provider;
    return block.value().run(in, true);
  };

  for (const auto& [act, bound] : {std::pair<DType, double>{DType::F32, 2e-5}, {DType::BF16, 5e-2}}) {
    GateProvider wanting(true);
    Result<BlockResult> done = run(act, true, wanting);
    ZT_REQUIRE_OK(done);
    ZT_CHECK_EQ(wanting.calls, 1);
    ZT_CHECK(wanting.handed_gate);
    const double rel = rel_l2(wanting.gate, gate_want);
    std::printf("  %s gate rel_l2 %.3e\n", dtype_name(act), rel);
    ZT_CHECK(rel <= bound);
    // the capture reports the buffer the provider read, right after the projections it was made with
    std::vector<std::string> names;
    for (const BlockStage& stage : done.value().stages) names.push_back(stage.name);
    const auto qkv = std::find(names.begin(), names.end(), "qkv");
    ZT_REQUIRE(qkv != names.end() && qkv + 1 != names.end());
    ZT_CHECK_EQ(*(qkv + 1), std::string("gate"));
    for (const BlockStage& stage : done.value().stages) {
      if (stage.name == "gate") ZT_CHECK(stage.values == wanting.gate);
    }

    // a provider that does not want it is handed nothing, and the block neither makes it nor reports it
    GateProvider declining(false);
    Result<BlockResult> plain = run(act, true, declining);
    ZT_REQUIRE_OK(plain);
    ZT_CHECK(!declining.handed_gate);
    for (const BlockStage& stage : plain.value().stages) ZT_CHECK(stage.name != "gate");
    // ... and the attention's own output is the same whatever the gate did: the gate belongs to the provider
    ZT_CHECK(plain.value().x == done.value().x);

    // a block made without the layer refuses a provider that reads it, by the layer's name, before anything runs
    GateProvider refused(true);
    ZT_CHECK_ERR_MSG(run(act, false, refused), Errc::InvalidArgument, "attn.gate_proj");
    ZT_CHECK_EQ(refused.calls, 0);
  }
}

ZT_TEST(h3_block, a_provided_attention_without_a_provider_is_refused_and_a_provider_failure_names_the_attention) {
  const BlockDims d = flash_dims();
  SyntheticWeights weights(d, 19);
  const Sequence s = make_sequence(d, 40, 1, {{0, 40, 0}}, 108);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::BF16, weights);
  ZT_REQUIRE_OK(block);
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::BF16, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  BlockInputs in;
  in.tokens = s.tokens;
  in.x = s.x;
  in.time_embedding = s.temb;
  in.segments = s.segments;
  in.rope = &rope.value();
  in.attention = Attention::Provided;
  ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "provider");

  // a provider that fails: the error comes back through the block with the stage that was running
  class Failing final : public AttentionProvider {
   public:
    Status attend(const AttentionCall&) override { return make_error(Errc::Unsupported, "no sparse tables for this layer"); }
  } failing;
  in.provider = &failing;
  Result<BlockResult> result = block.value().run(in, false);
  ZT_CHECK(!result);
  if (!result) {
    ZT_CHECK(result.error().message.find("no sparse tables for this layer") != std::string::npos);
    ZT_CHECK(result.error().message.find("attention") != std::string::npos);
  }
}

// An environment variable of the process for the length of a scope (an empty value removes it), in the process's own block, which is
// where the mock plugin reads its test switches (process_env, mock_backend.cpp). The plugin has its own C runtime, whose copy of the
// environment is the one the process had when the plugin was loaded: std::getenv there would never see a change made since.
class ScopedProcessVariable {
 public:
  ScopedProcessVariable(const char* name, const char* value) : name_(name) { set(value); }
  ~ScopedProcessVariable() { set(""); }
  ScopedProcessVariable(const ScopedProcessVariable&) = delete;
  ScopedProcessVariable& operator=(const ScopedProcessVariable&) = delete;

 private:
  void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value);
#else
    if (*value == '\0') {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value, 1);
    }
#endif
  }
  const char* name_;
};

// make_resident drains each set's upload so the vendor runtime reuses one staging buffer. A drain the device refuses (a lost context, a
// fault) means that set's upload is not known to have landed: the error comes back, the table does not keep the set as a usable one, and
// the block runs on its born set as after any other load that stopped (the contract on make_resident). The mock refuses the drain on
// demand: a set's reload is the first synchronize after arming and its drain the second.
ZT_TEST(h3_block, a_refused_drain_after_a_resident_upload_is_not_ignored) {
  const BlockDims d = small_dims();
  SyntheticWeights born(d, 31);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 111);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, born);
  ZT_REQUIRE_OK(block);
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  const auto run_born = [&]() {
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    in.attention = Attention::Dense;
    return block.value().run(in, false);
  };
  Result<BlockResult> before = run_born();
  ZT_REQUIRE_OK(before);
  const std::vector<float> expected = before.value().x;
  const auto source_for = [&](std::uint32_t j) {
    return std::unique_ptr<BlockWeightSource>(new SyntheticWeights(d, 500 + j));
  };

  Status made = [&] {
    ScopedProcessVariable arm("ZETHUS_MOCK_SYNC_FAIL_AT", "2");
    return block.value().make_resident(3, source_for, {});
  }();
  if (made.ok()) {
    // A made-resident block has empty working vectors until use_resident swaps a set in, so nothing else can be checked on this one.
    ::zt::record_failure(__FILE__, __LINE__, "make_resident returned Ok after the drain of resident set 1 was refused");
    return;
  }
  // the drain after set 1 was refused: the load stopped there, with the device's words and the set named
  ZT_CHECK(made.error().code == Errc::Device);
  ZT_CHECK(made.error().message.find("injected synchronize failure") != std::string::npos);
  ZT_CHECK(made.error().message.find("resident set 1") != std::string::npos);
  ZT_CHECK(made.error().message.find("drain") != std::string::npos);
  ZT_CHECK(!block.value().resident_ready());
  // the block is on its born set: the same answer as before, through the streaming path
  Result<BlockResult> after = run_born();
  ZT_REQUIRE_OK(after);
  ZT_CHECK(after.value().x == expected);
  // and it is whole: a load that is not interrupted makes it resident, and set 0 (the born set) answers as it did
  Status again = block.value().make_resident(3, source_for, {});
  ZT_REQUIRE_OK(again);
  ZT_CHECK(block.value().resident_ready());
  ZT_REQUIRE_OK(block.value().use_resident(0));
  Result<BlockResult> resident = run_born();
  ZT_REQUIRE_OK(resident);
  ZT_CHECK(resident.value().x == expected);
}

// ------------------------------------------------------------------ the norm vectors, packed (BlockOptions::vector_upload)
//
// A weight set's four norm vectors go up as four buffers and four uploads (every block's default), or as one allocation whose four views the
// run reads and whose whole range one upload writes. What is checked here, on the mock (a copy is a memcpy and a submission is counted):
//   * the layout: Krea 2's widths are 50,176 payload bytes with no padding at all, every vector starts at a multiple of the alignment and
//     after the last one's end, and the widest widths a block can be given do not wrap;
//   * the packing: each vector's bytes where the layout puts them, and nothing but zero in the padding;
//   * the views: four views of one allocation at the layout's offsets, each holding its own vector after the upload (the mock fills fresh
//     memory with 0xCD, so a byte nobody wrote is visible), and a transfer through a view staying inside it;
//   * one upload per weight set, by the block's own count and by the plugin's submissions beside a separate block's; and the one staging
//     buffer reused, however many reloads follow;
//   * a packed block is the separate block bit for bit over reloads and resident sets, float32 and bfloat16;
//   * every vector is checked before any is written, packed or not;
//   * an upload the device refuses half way, a resident load cancelled, and an allocation the device has no room for: each leaves the
//     block on a whole set and gives back what it had allocated.

BlockOptions vector_options(BlockOptions::VectorUpload mode) {
  BlockOptions options;
  options.vector_upload = mode;
  return options;
}

// Krea 2's hidden and head widths (two 6,144-element and two 128-element vectors) on the smallest layers such a shape allows: the
// vectors are what this shape is for.
BlockDims krea_vector_dims() {
  BlockDims d;
  d.hidden = 6144;
  d.heads = 1;
  d.head_dim = 128;
  d.ffn = 8;
  d.time_dim = 8;
  d.rope_pairs = 1;
  d.norm_eps = 1e-5F;
  return d;
}

std::vector<float> read_vector(host::Context& ctx, const host::Buffer& buffer) {
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::byte> bytes(static_cast<std::size_t>(buffer.size_bytes()));
  ZT_REQUIRE_OK(ctx.download(buffer, 0, bytes));
  std::vector<float> out(bytes.size() / sizeof(float));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

// The four vectors the block holds, read back through the buffers the run reads.
std::array<std::vector<float>, kVectorSlotCount> read_vectors(host::Context& ctx, const H3Block& block) {
  std::array<std::vector<float>, kVectorSlotCount> out;
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) out[i] = read_vector(ctx, block.vector_buffer(static_cast<VectorSlot>(i)));
  return out;
}

// Whether the block holds exactly `weights`' four vectors, bit for bit.
bool holds_vectors(const std::array<std::vector<float>, kVectorSlotCount>& held, const SyntheticWeights& weights) {
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const std::vector<float>& want = weights.vec(static_cast<VectorSlot>(i));
    if (held[i].size() != want.size()) return false;
    if (std::memcmp(held[i].data(), want.data(), want.size() * sizeof(float)) != 0) return false;
  }
  return true;
}

using VectorUpload = BlockOptions::VectorUpload;

// A block of `act` on the sequence `s` through the dense attention, with its rope tables made: a call is the block's output for whatever
// weights it holds.
struct BlockRun {
  RopeTables rope;
  BlockInputs in;
  BlockRun(host::Context& ctx, const BlockDims& d, DType act, const Sequence& s) : rope(make_rope(ctx, d, act, s)) {
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope;
    in.attention = Attention::Dense;
  }
  std::vector<float> operator()(H3Block& block) const {
    Result<BlockResult> r = block.run(in, false);
    ZT_REQUIRE_OK(r);
    return r.value().x;
  }
  static RopeTables make_rope(host::Context& ctx, const BlockDims& d, DType act, const Sequence& s) {
    Result<RopeTables> made = RopeTables::create(ctx, d, act, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(made);
    return std::move(made).value();
  }
};

ZT_TEST(h3_block, the_packed_layout_is_kreas_50176_payload_bytes_and_aligns_every_vector) {
  // Krea 2: Norm1 and Norm2 of the hidden width, QNorm and KNorm of the head width, float32
  const VectorLayout krea = packed_vector_layout(krea_vector_dims());
  ZT_CHECK_EQ(krea.bytes[0], std::uint64_t{6144 * 4});
  ZT_CHECK_EQ(krea.bytes[2], std::uint64_t{128 * 4});
  ZT_CHECK_EQ(krea.payload_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(krea.offset[0], std::uint64_t{0});
  ZT_CHECK_EQ(krea.offset[1], std::uint64_t{24576});
  ZT_CHECK_EQ(krea.offset[2], std::uint64_t{49152});
  ZT_CHECK_EQ(krea.offset[3], std::uint64_t{49664});
  ZT_CHECK_EQ(krea.range_bytes, std::uint64_t{50176});  // every end is already a multiple of the alignment: no padding at Krea 2's widths
  for (const std::uint64_t at : krea.offset) ZT_CHECK_EQ(at % kVectorAlign, std::uint64_t{0});

  // the small block (128, 128, 64 and 64 bytes): each vector after the last one's end at the next multiple of the alignment, and the range
  // as long as the last rounded end
  const VectorLayout small = packed_vector_layout(small_dims());
  ZT_CHECK_EQ(small.payload_bytes, std::uint64_t{384});
  ZT_CHECK_EQ(small.offset[0], std::uint64_t{0});
  ZT_CHECK_EQ(small.offset[1], std::uint64_t{256});
  ZT_CHECK_EQ(small.offset[2], std::uint64_t{512});
  ZT_CHECK_EQ(small.offset[3], std::uint64_t{768});
  ZT_CHECK_EQ(small.range_bytes, std::uint64_t{1024});
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    ZT_CHECK_EQ(small.offset[i] % kVectorAlign, std::uint64_t{0});
    if (i > 0) {
      ZT_CHECK(small.offset[i] >= small.offset[i - 1] + small.bytes[i - 1]);  // no two views share a byte
      ZT_CHECK(small.offset[i] - (small.offset[i - 1] + small.bytes[i - 1]) < kVectorAlign);
    }
  }

  // the widest widths a block can be given are placed in 64 bits: none of them wraps onto another (a 4,294,967,295-element vector
  // is 17,179,869,180 bytes, not a multiple of 256, so each one after the first starts 4 bytes further still)
  BlockDims widest = small_dims();
  widest.hidden = 0xFFFFFFFFu;
  widest.head_dim = 0xFFFFFFFFu;
  const VectorLayout wide = packed_vector_layout(widest);
  const std::uint64_t one = std::uint64_t{0xFFFFFFFFu} * 4;
  const std::uint64_t slot = ((one + kVectorAlign - 1) / kVectorAlign) * kVectorAlign;
  ZT_CHECK_EQ(slot - one, std::uint64_t{4});
  ZT_CHECK_EQ(wide.bytes[0], one);
  ZT_CHECK_EQ(wide.payload_bytes, 4 * one);
  ZT_CHECK_EQ(wide.offset[0], std::uint64_t{0});
  ZT_CHECK_EQ(wide.offset[1], slot);
  ZT_CHECK_EQ(wide.offset[2], 2 * slot);
  ZT_CHECK_EQ(wide.offset[3], 3 * slot);
  ZT_CHECK_EQ(wide.range_bytes, 4 * slot);
  ZT_CHECK(wide.range_bytes > (std::uint64_t{1} << 32));  // past 32 bits, whole
  ZT_CHECK_EQ(wide.range_bytes - wide.payload_bytes, 3 * (slot - one) + (slot - one));
}

ZT_TEST(h3_block, the_pack_writes_each_vector_where_the_layout_puts_it_and_nothing_but_zero_in_the_padding) {
  const BlockDims d = small_dims();
  const VectorLayout layout = packed_vector_layout(d);
  SyntheticWeights weights(d, 51);
  std::array<std::span<const float>, kVectorSlotCount> values{};
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) values[i] = weights.vec(static_cast<VectorSlot>(i));
  std::vector<std::byte> out(static_cast<std::size_t>(layout.range_bytes), std::byte{0xCD});
  ZT_REQUIRE_OK(pack_vectors(layout, values, out));
  std::vector<bool> written(out.size(), false);
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const std::vector<float>& v = weights.vec(static_cast<VectorSlot>(i));
    ZT_CHECK(std::memcmp(out.data() + layout.offset[i], v.data(), v.size() * sizeof(float)) == 0);  // the source's floats, as bytes
    std::fill(written.begin() + static_cast<std::ptrdiff_t>(layout.offset[i]),
              written.begin() + static_cast<std::ptrdiff_t>(layout.offset[i] + layout.bytes[i]), true);
  }
  std::size_t padding = 0;
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (written[k]) continue;
    ++padding;
    ZT_CHECK(out[k] == std::byte{0});
  }
  ZT_CHECK_EQ(padding, static_cast<std::size_t>(layout.range_bytes - layout.payload_bytes));

  // a vector of another width, or a buffer too short: refused, and then nothing is written
  std::array<std::span<const float>, kVectorSlotCount> wrong = values;
  const std::vector<float> longer(d.hidden + 1, 1.0F);
  wrong[0] = longer;
  std::vector<std::byte> untouched(static_cast<std::size_t>(layout.range_bytes), std::byte{0xCD});
  ZT_CHECK_ERR(pack_vectors(layout, wrong, untouched), Errc::InvalidArgument);
  ZT_CHECK_ERR(pack_vectors(layout, values, std::span<std::byte>(untouched).first(untouched.size() - 1)), Errc::InvalidArgument);
  ZT_CHECK(std::all_of(untouched.begin(), untouched.end(), [](std::byte b) { return b == std::byte{0xCD}; }));
}

ZT_TEST(h3_block, a_packed_block_holds_its_four_vectors_as_views_of_one_allocation_and_uploads_them_once) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 61), b(d, 62);
  const VectorLayout layout = packed_vector_layout(d);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(VectorUpload::Packed));
  ZT_REQUIRE_OK(block);

  // four views of one allocation, where the layout puts them, each as long as its vector; and each holds its own vector, the source's
  // values bit for bit (fresh mock memory is 0xCD: a byte nobody wrote would show)
  const host::Buffer& first = block.value().vector_buffer(VectorSlot::Norm1);
  ZT_CHECK(first.is_view());
  for (std::size_t i = 0; i < kVectorSlotCount; ++i) {
    const auto slot = static_cast<VectorSlot>(i);
    const host::Buffer& view = block.value().vector_buffer(slot);
    ZT_CHECK(view.is_view());
    ZT_CHECK_EQ(view.raw(), first.raw());
    ZT_CHECK_EQ(view.base_offset(), layout.offset[i]);
    ZT_CHECK_EQ(view.size_bytes(), layout.bytes[i]);
    ZT_CHECK(read_vector(ctx, view) == a.vec(slot));
  }
  // a transfer through a view stays inside it: the bytes after it are its neighbour's
  {
    std::vector<std::byte> too_many(static_cast<std::size_t>(layout.bytes[3] + 1));
    ZT_CHECK_ERR(ctx.download(block.value().vector_buffer(VectorSlot::KNorm), 0, too_many), Errc::InvalidArgument);
  }

  // one upload for the four, by the block's own count
  ZT_CHECK_EQ(block.value().vector_stats().uploads, std::uint64_t{1});
  {
    // and by the plugin's submissions, beside a separate block given the same reload: the layers move alike, and the vectors are one
    // submission against four
    host::Context other = mock_context();
    Result<H3Block> separate = H3Block::create(other, d, DType::F32, a);  // the default
    ZT_REQUIRE_OK(separate);
    ZT_CHECK(!separate.value().vector_buffer(VectorSlot::Norm1).is_view());
    ZT_CHECK_EQ(separate.value().vector_stats().uploads, std::uint64_t{4});
    Result<host::CopyStats> packed_before = ctx.copy_stats(), separate_before = other.copy_stats();
    ZT_REQUIRE_OK(packed_before);
    ZT_REQUIRE_OK(separate_before);
    ZT_REQUIRE_OK(block.value().reload(b));
    ZT_REQUIRE_OK(separate.value().reload(b));
    Result<host::CopyStats> packed_after = ctx.copy_stats(), separate_after = other.copy_stats();
    ZT_REQUIRE_OK(packed_after);
    ZT_REQUIRE_OK(separate_after);
    const host::CopyStats packed = host::copy_stats_delta(packed_before.value(), packed_after.value());
    const host::CopyStats apart = host::copy_stats_delta(separate_before.value(), separate_after.value());
    ZT_CHECK_EQ(apart.submits - packed.submits, std::uint64_t{3});
    // the range carries its padding: at these widths 640 bytes more cross than the vectors hold (none at Krea 2's, below)
    ZT_CHECK_EQ(packed.submit_bytes - apart.submit_bytes, std::uint64_t{1024 - 384});
    ZT_CHECK_EQ(block.value().vector_stats().uploads, std::uint64_t{2});
    ZT_CHECK_EQ(separate.value().vector_stats().uploads, std::uint64_t{8});
    ZT_CHECK_EQ(separate.value().vector_stats().staging_allocations, std::uint64_t{8});  // an encode buffer per vector
    ZT_CHECK_EQ(separate.value().vector_stats().pack_buffer_bytes, std::uint64_t{0});
  }
  ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), b));

  // the one staging buffer, made once: however many reloads follow, nothing more is staged on a new buffer
  const H3Block::VectorStats stats = block.value().vector_stats();
  ZT_CHECK_EQ(stats.staging_allocations, std::uint64_t{1});
  ZT_CHECK_EQ(stats.pack_buffer_bytes, layout.range_bytes);
  ZT_CHECK_EQ(stats.payload_bytes, std::uint64_t{2 * 384});
  ZT_CHECK_EQ(stats.pad_bytes, std::uint64_t{2 * 640});
  for (int r = 0; r < 5; ++r) ZT_REQUIRE_OK(block.value().reload(r % 2 == 0 ? a : b));
  const H3Block::VectorStats again = block.value().vector_stats();
  ZT_CHECK_EQ(again.uploads, std::uint64_t{7});
  ZT_CHECK_EQ(again.staging_allocations, std::uint64_t{1});
  ZT_CHECK_EQ(again.pack_buffer_bytes, layout.range_bytes);
  ZT_CHECK_EQ(again.payload_bytes, std::uint64_t{7 * 384});
  ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), a));  // the last of the five was a's
}

// A block made from each of a, b and c answers with out_a, out_b, out_c; a block made from a, reloaded with b then c, answers the same;
// and the three as resident sets (set 0 the born one, sets 1 and 2 loaded through the same refills) answer the same. Packed or not.
ZT_TEST(h3_block, a_packed_block_is_the_separate_block_bit_for_bit_over_reloads_and_resident_sets) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 71), b(d, 72), c(d, 73);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 151);
  const auto source_for = [&](std::uint32_t j) {
    return std::unique_ptr<BlockWeightSource>(new SyntheticWeights(d, j == 1 ? 72 : 73));
  };
  for (const DType act : {DType::F32, DType::BF16}) {
    std::vector<std::vector<float>> separate;
    for (const VectorUpload mode : {VectorUpload::Separate, VectorUpload::Packed}) {
      host::Context ctx = mock_context();
      Result<H3Block> block = H3Block::create(ctx, d, act, a, vector_options(mode));
      ZT_REQUIRE_OK(block);
      BlockRun run(ctx, d, act, s);
      std::vector<std::vector<float>> outs;
      outs.push_back(run(block.value()));
      ZT_REQUIRE_OK(block.value().reload(b));
      outs.push_back(run(block.value()));
      ZT_REQUIRE_OK(block.value().reload(c));
      outs.push_back(run(block.value()));
      ZT_REQUIRE_OK(block.value().make_resident(3, source_for, {}));
      for (std::uint32_t j = 0; j < 3; ++j) {
        ZT_REQUIRE_OK(block.value().use_resident(j));
        outs.push_back(run(block.value()));
      }
      ZT_REQUIRE_EQ(outs.size(), std::size_t{6});
      if (mode == VectorUpload::Separate) {
        separate = outs;
        ZT_CHECK(separate[0] != separate[1]);
        ZT_CHECK(separate[1] != separate[2]);
      } else {
        ZT_REQUIRE_EQ(separate.size(), outs.size());
        for (std::size_t k = 0; k < outs.size(); ++k) ZT_CHECK(outs[k] == separate[k]);  // born, reloaded twice, three resident sets
        ZT_CHECK_EQ(block.value().vector_stats().uploads, std::uint64_t{1 + 2 + 2});     // the block's, two reloads, sets 1 and 2
      }
    }
  }
}

// The last vector one short: refused by the vector's name, and not one of the four was written, packed or not; a reload from good weights
// writes all four.
ZT_TEST(h3_block, every_vector_is_checked_before_any_is_written) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 81), b(d, 82);
  for (const VectorUpload mode : {VectorUpload::Separate, VectorUpload::Packed}) {
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(mode));
    ZT_REQUIRE_OK(block);
    const std::uint64_t uploads = block.value().vector_stats().uploads;
    EditedWeights short_norm(b, LinearSlot::Qkv, nullptr, VectorSlot::KNorm, [](std::vector<float>& v) { v.pop_back(); });
    ZT_CHECK_ERR_MSG(block.value().reload(short_norm), Errc::InvalidArgument, "attn.k_norm.weight");
    ZT_CHECK_EQ(block.value().vector_stats().uploads, uploads);
    ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), a));

    // whole again: the four are written, as one upload or as four
    ZT_REQUIRE_OK(block.value().reload(b));
    ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), b));
    ZT_CHECK_EQ(block.value().vector_stats().uploads, uploads + (mode == VectorUpload::Packed ? 1 : 4));
  }
}

// The mock refuses the k-th upload after ZETHUS_MOCK_UPLOAD_FAIL_AT is set, once, after writing half its bytes: a copy the driver took in
// pieces and refused the second. In a reload the layers go first and the vectors' range last (where that is, a good reload says), so half
// the range holds the new block's Norm1 and Norm2 and the rest the old: not a set to run. The error comes back naming the vectors, and a
// reload from good weights makes the block whole.
ZT_TEST(h3_block, an_upload_the_device_refuses_half_way_is_reported_and_a_good_reload_makes_the_block_whole) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 91), b(d, 92);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(VectorUpload::Packed));
  ZT_REQUIRE_OK(block);
  std::uint64_t uploads_per_reload = 0;
  {
    Result<host::CopyStats> before = ctx.copy_stats();
    ZT_REQUIRE_OK(before);
    ZT_REQUIRE_OK(block.value().reload(a));
    Result<host::CopyStats> after = ctx.copy_stats();
    ZT_REQUIRE_OK(after);
    uploads_per_reload = host::copy_stats_delta(before.value(), after.value()).submits;
    ZT_CHECK(uploads_per_reload > 1);  // the layers, and the range
  }
  const std::uint64_t uploads = block.value().vector_stats().uploads;  // a refused upload is not one of the block's
  {
    ScopedProcessVariable arm("ZETHUS_MOCK_UPLOAD_FAIL_AT", std::to_string(uploads_per_reload).c_str());
    ZT_CHECK_ERR_MSG(block.value().reload(b), Errc::Device, "the four vectors");
  }
  ZT_CHECK_EQ(block.value().vector_stats().uploads, uploads);
  const auto held = read_vectors(ctx, block.value());
  ZT_CHECK(held[1] == b.vec(VectorSlot::Norm2));  // inside the first half of the range
  ZT_CHECK(held[3] == a.vec(VectorSlot::KNorm));  // outside it
  ZT_REQUIRE_OK(block.value().reload(b));
  ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), b));
  ZT_CHECK_EQ(block.value().vector_stats().uploads, uploads + 1);
}

// make_resident asks the caller's cancel before each set after the first. The sets loaded before the refusal are given back with the rest
// of the table (each set's four buffers, or its one range), the born set comes back, and the block answers as it did.
ZT_TEST(h3_block, a_resident_load_cancelled_gives_back_every_set_it_loaded_packed_or_not) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 101);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 161);
  const auto source_for = [&](std::uint32_t j) {
    return std::unique_ptr<BlockWeightSource>(new SyntheticWeights(d, 500 + j));
  };
  for (const VectorUpload mode : {VectorUpload::Separate, VectorUpload::Packed}) {
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(mode));
    ZT_REQUIRE_OK(block);
    BlockRun run(ctx, d, DType::F32, s);
    const std::vector<float> expected = run(block.value());
    ZT_REQUIRE_OK(block.value().reload(a));  // whatever a reload keeps (its rotation scratch), it keeps from here on
    const std::uint64_t live = ctx.allocation_stats().live_bytes;

    int asks = 0;
    Status made = block.value().make_resident(5, source_for, [&] { return ++asks > 2; });  // sets 1 and 2 load; the third ask refuses
    ZT_CHECK_ERR(made, Errc::Cancelled);
    ZT_CHECK_EQ(asks, 3);
    ZT_CHECK(!block.value().resident_ready());
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, live);
    ZT_CHECK(run(block.value()) == expected);

    // and it is whole: the same load, not interrupted
    ZT_REQUIRE_OK(block.value().make_resident(3, source_for, {}));
    ZT_REQUIRE_OK(block.value().use_resident(0));
    ZT_CHECK(run(block.value()) == expected);
    ZT_REQUIRE_OK(block.value().use_resident(2));
    ZT_CHECK(run(block.value()) != expected);
    ZT_REQUIRE_OK(block.value().use_resident(0));
    ZT_CHECK(run(block.value()) == expected);
  }
}

// A device with room for the born block and for the next resident set's layers, but not for its vectors' range: the plugin's refusal
// comes back (OutOfMemory) with the set and the vectors named, the half-loaded set is given back, the born set is whole, and the same
// block loads on a device with room.
ZT_TEST(h3_block, a_packed_range_the_device_has_no_room_for_is_refused_by_name_and_leaves_the_born_set_whole) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 111), b(d, 112);
  const VectorLayout layout = packed_vector_layout(d);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 171);
  const auto source_for = [&](std::uint32_t j) {
    return std::unique_ptr<BlockWeightSource>(new SyntheticWeights(d, 500 + j));
  };

  // what the block holds once it has run, and what one more resident set takes: measured on a device with room
  std::uint64_t held = 0, per_set = 0;
  {
    host::Context roomy = mock_context();
    Result<H3Block> block = H3Block::create(roomy, d, DType::F32, a, vector_options(VectorUpload::Packed));
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(b));
    BlockRun run(roomy, d, DType::F32, s);
    ZT_REQUIRE_OK(block.value().run(run.in, false));
    held = roomy.allocation_stats().live_bytes;
    ZT_REQUIRE_OK(block.value().make_resident(2, source_for, {}));
    per_set = roomy.allocation_stats().live_bytes - held;
    ZT_CHECK(per_set > layout.range_bytes);
  }
  {
    const ScopedProcessVariable capacity("ZETHUS_MOCK_MEMORY_BYTES",
                                         std::to_string(held + (per_set - layout.range_bytes) + layout.range_bytes / 2).c_str());
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(VectorUpload::Packed));
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(b));
    BlockRun run(ctx, d, DType::F32, s);
    const std::vector<float> expected = run(block.value());
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, held);
    Status made = block.value().make_resident(2, source_for, {});
    ZT_CHECK_ERR(made, Errc::OutOfMemory);
    if (!made.ok()) {
      ZT_CHECK(made.error().message.find("resident set 1") != std::string::npos);
      ZT_CHECK(made.error().message.find("vectors") != std::string::npos);
    }
    ZT_CHECK(!block.value().resident_ready());
    ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, held);  // the set whose range was refused is gone whole
    ZT_CHECK(run(block.value()) == expected);
  }
  {
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(VectorUpload::Packed));
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().make_resident(3, source_for, {}));
    ZT_CHECK(block.value().resident_ready());
    ZT_REQUIRE_OK(block.value().use_resident(1));
    ZT_CHECK_EQ(block.value().vector_stats().uploads, std::uint64_t{1 + 2});  // the block's, sets 1 and 2
    ZT_REQUIRE_OK(block.value().use_resident(0));
  }
}

// The shape this is for: a block of Krea 2's hidden and head widths uploads exactly 50,176 bytes for its four vectors, once per weight
// set, with no padding.
ZT_TEST(h3_block, a_block_of_kreas_widths_uploads_exactly_50176_bytes_for_its_vectors_once) {
  const BlockDims d = krea_vector_dims();
  SyntheticWeights a(d, 121), b(d, 122);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, a, vector_options(VectorUpload::Packed));
  ZT_REQUIRE_OK(block);
  H3Block::VectorStats stats = block.value().vector_stats();
  ZT_CHECK_EQ(stats.uploads, std::uint64_t{1});
  ZT_CHECK_EQ(stats.payload_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(stats.pad_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(stats.pack_buffer_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(block.value().vector_buffer(VectorSlot::Norm1).size_bytes(), std::uint64_t{24576});
  ZT_CHECK_EQ(block.value().vector_buffer(VectorSlot::KNorm).size_bytes(), std::uint64_t{512});
  ZT_REQUIRE_OK(block.value().reload(b));
  stats = block.value().vector_stats();
  ZT_CHECK_EQ(stats.uploads, std::uint64_t{2});
  ZT_CHECK_EQ(stats.payload_bytes, std::uint64_t{2 * 50176});
  ZT_CHECK_EQ(stats.pad_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(stats.staging_allocations, std::uint64_t{1});
  ZT_CHECK(holds_vectors(read_vectors(ctx, block.value()), b));
}

ZT_TEST(h3_block, runs_again_over_other_lengths_and_layouts) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 16);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  struct Case {
    std::uint32_t tokens, temb_rows;
    std::vector<Segment> segments;
  };
  const Case cases[] = {
      {10, 2, three_segments()},
      {7, 1, {{0, 7, 2}}},
      {13, 3, {{0, 4, 8}, {4, 1, 0}, {5, 8, 4}}},
      {10, 2, three_segments()},  // back to the first, after the scratch was resized twice
  };
  std::uint64_t seed = 200;
  for (const Case& c : cases) {
    const Sequence s = make_sequence(d, c.tokens, c.temb_rows, c.segments, seed++);
    Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    Result<BlockResult> result = block.value().run(in, false);
    ZT_REQUIRE_OK(result);
    const Stages want = reference_stages(d, weights, s);
    const double rel = rel_l2(result.value().x, want.by_name.at("out"));
    std::printf("  %u tokens, %u time rows, %zu segments: rel_l2 %.3e\n", c.tokens, c.temb_rows, c.segments.size(), rel);
    ZT_CHECK(rel <= 2e-5);
  }
}

ZT_TEST(h3_block, refuses_malformed_inputs) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 17);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 106);
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  Result<RopeTables> rope_other = RopeTables::create(ctx, d, DType::F32, 9, std::span<const float>(s.cos).first(9 * d.rope_pairs),
                                                     std::span<const float>(s.sin).first(9 * d.rope_pairs));
  ZT_REQUIRE_OK(rope_other);
  Result<RopeTables> rope_bf16 = RopeTables::create(ctx, d, DType::BF16, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope_bf16);

  const auto inputs = [&]() {
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    return in;
  };
  ZT_REQUIRE_OK(block.value().run(inputs(), false));  // the baseline is fine

  {
    BlockInputs in = inputs();
    in.tokens = 0;
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "at least one token");
  }
  {
    BlockInputs in = inputs();
    in.x = std::span<const float>(s.x).first(s.x.size() - 1);
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "'x'");
  }
  {
    BlockInputs in = inputs();
    in.time_embedding = std::span<const float>(s.temb).first(s.temb.size() - 1);
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "time embedding");
  }
  {
    BlockInputs in = inputs();
    in.time_embedding = {};
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "time embedding");
  }
  const auto with_segments = [&](std::vector<Segment> segments, Errc code, const char* text) {
    BlockInputs in = inputs();
    in.segments = segments;
    Result<BlockResult> r = block.value().run(in, false);
    if (r.ok() || r.error().code != code || r.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("expected ") + text + "  -> " + zt::error_text(r));
    }
  };
  with_segments({}, Errc::InvalidArgument, "segments");
  with_segments({{0, 4, 0}, {5, 5, 0}}, Errc::InvalidArgument, "starts at token 5");     // a gap
  with_segments({{0, 6, 0}, {5, 5, 0}}, Errc::InvalidArgument, "starts at token 5");     // an overlap
  with_segments({{0, 10, 0}, {10, 1, 0}}, Errc::InvalidArgument, "cover");               // past the end
  with_segments({{0, 9, 0}}, Errc::InvalidArgument, "cover");                            // short of the end
  with_segments({{0, 0, 0}, {0, 10, 0}}, Errc::InvalidArgument, "no tokens");            // an empty segment
  with_segments({{0, 10, 6}}, Errc::InvalidArgument, "AdaLN row 6");                     // 2 time rows -> 6 AdaLN rows
  with_segments(std::vector<Segment>(kMaxSegments + 1, Segment{0, 1, 0}), Errc::InvalidArgument, "segments");
  {
    BlockInputs in = inputs();
    in.rope = nullptr;
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "RoPE tables");
  }
  {
    BlockInputs in = inputs();
    in.rope = &rope_other.value();
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "9 tokens");
  }
  {
    BlockInputs in = inputs();
    in.rope = &rope_bf16.value();
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "BF16");
  }
  {
    BlockInputs in = inputs();
    in.attention = Attention::Flash;  // float32 activations, heads of 16
    ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::Unsupported, "bfloat16");
  }
  ZT_CHECK_OK(block.value().run(inputs(), false));  // still usable after every refusal
}

// Whether a backend runs the fused attention is asked of it by descriptor, per head width: the DiT's 128, the video VAE's 64 (ABI 1.17), nothing else. The mock
// does the two (the shared validation), so this holds the question and the widths it names; a backend that answers Unsupported for 64 makes the VAE's Auto
// attention the dense one (h3_video_vae_decoder_test).
ZT_TEST(h3_block, the_fused_attention_is_asked_for_by_head_width) {
  host::Context ctx = mock_context();
  ZT_CHECK(H3Block::flash_supported(ctx, 128));
  ZT_CHECK(H3Block::flash_supported(ctx, 64));
  ZT_CHECK(!H3Block::flash_supported(ctx, 96));
  ZT_CHECK(!H3Block::flash_supported(ctx, 32));
  ZT_CHECK(!H3Block::flash_supported(ctx, 256));
  ZT_CHECK(!H3Block::flash_supported(ctx, 0));
}

ZT_TEST(h3_block, refuses_what_it_cannot_build) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 18);
  host::Context ctx = mock_context();

  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F16, weights), Errc::Unsupported, "F16");
  {
    BlockDims bad = d;
    bad.rope_pairs = 9;  // 18 channels in a head of 16
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "rotated pairs");
  }
  {
    BlockDims bad = d;
    bad.rope_pairs = 0;
    ZT_CHECK_ERR(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument);
  }
  {
    BlockDims bad = d;
    bad.heads = 0;
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "non-zero");
  }
  {
    BlockDims bad = d;
    bad.norm_eps = -1.0F;
    ZT_CHECK_ERR_MSG(H3Block::create(ctx, bad, DType::F32, weights), Errc::InvalidArgument, "norm_eps");
  }
  // a layer of the wrong shape
  EditedWeights short_layer(
      weights, LinearSlot::Fc1,
      [](LinearWeights& w) {
        w.out_features -= 1;
        w.weight.resize(static_cast<std::size_t>(w.out_features) * w.in_features);
      },
      VectorSlot::Norm1, nullptr);
  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F32, short_layer), Errc::InvalidArgument, "mlp.fc1");
  // a vector of the wrong width
  EditedWeights short_norm(weights, LinearSlot::Qkv, nullptr, VectorSlot::QNorm, [](std::vector<float>& v) { v.pop_back(); });
  ZT_CHECK_ERR_MSG(H3Block::create(ctx, d, DType::F32, short_norm), Errc::InvalidArgument, "attn.q_norm.weight");
  // a layer that does not divide into its ConvRot groups
  EditedWeights odd_group(
      weights, LinearSlot::Out, [](LinearWeights& w) { w.rotation_group = 5; }, VectorSlot::Norm1, nullptr);
  ZT_CHECK_ERR(H3Block::create(ctx, d, DType::F32, odd_group), Errc::InvalidArgument);
  ZT_CHECK_OK(H3Block::create(ctx, d, DType::F32, weights));  // the unedited one still builds
}

ZT_TEST(h3_block, refuses_malformed_rope_tables) {
  const BlockDims d = small_dims();
  host::Context ctx = mock_context();
  const std::vector<float> ones(10 * d.rope_pairs, 1.0F);
  ZT_CHECK_OK(RopeTables::create(ctx, d, DType::F32, 10, ones, ones));
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 0, ones, ones), Errc::InvalidArgument, "non-zero");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 10, std::span<const float>(ones).first(ones.size() - 1), ones), Errc::InvalidArgument, "each");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F32, 10, ones, std::span<const float>(ones).first(ones.size() - 1)), Errc::InvalidArgument, "each");
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, d, DType::F16, 10, ones, ones), Errc::Unsupported, "F16");
  BlockDims wide = d;
  wide.rope_pairs = 9;
  const std::vector<float> wide_ones(10 * 9, 1.0F);
  ZT_CHECK_ERR_MSG(RopeTables::create(ctx, wide, DType::F32, 10, wide_ones, wide_ones), Errc::InvalidArgument, "channels");
  Result<RopeTables> tables = RopeTables::create(ctx, d, DType::BF16, 10, ones, ones);
  ZT_REQUIRE_OK(tables);
  ZT_CHECK_EQ(tables.value().tokens(), 10u);
  ZT_CHECK(tables.value().activation() == DType::BF16);
}

// ---------------------------------------------------------------------------------- what the transformer needs of a block
// The residual stream on the device between blocks, the modulation brought by the caller (the token refiner has none, the AdaLN tables of
// a job can be made ahead), and one set of device buffers that a forward streams its blocks through.

host::Buffer upload_hidden(host::Context& ctx, DType act, const std::vector<float>& x) {
  std::vector<std::byte> bytes;
  if (act == DType::F32) {
    bytes.resize(x.size() * sizeof(float));
    std::memcpy(bytes.data(), x.data(), bytes.size());
  } else {
    bytes.resize(x.size() * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < x.size(); ++i) {
      const std::uint16_t h = f32_to_bf16(x[i]);
      std::memcpy(bytes.data() + i * sizeof(std::uint16_t), &h, sizeof(h));
    }
  }
  Result<host::Buffer> buffer = ctx.allocate(bytes.size());
  ZT_REQUIRE_OK(buffer);
  ZT_REQUIRE_OK(ctx.upload(buffer.value(), 0, bytes));
  return std::move(buffer).value();
}

std::vector<float> read_hidden(host::Context& ctx, DType act, const host::Buffer& buffer, std::size_t elements) {
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::byte> bytes(elements * dtype_size(act));
  ZT_REQUIRE_OK(ctx.download(buffer, 0, bytes));
  std::vector<float> out(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    if (act == DType::F32) {
      std::memcpy(&out[i], bytes.data() + i * sizeof(float), sizeof(float));
    } else {
      std::uint16_t h;
      std::memcpy(&h, bytes.data() + i * sizeof(std::uint16_t), sizeof(h));
      out[i] = bf16_to_f32(h);
    }
  }
  return out;
}

// Refuses to be asked for the AdaLN linear: what a block made without it must never do.
class NoAdalnWeights final : public BlockWeightSource {
 public:
  explicit NoAdalnWeights(SyntheticWeights& base) : base_(base) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == LinearSlot::Adaln) {
      asked_ = true;
      return make_error(Errc::Internal, "the AdaLN layer was asked for");
    }
    return base_.linear(slot);
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }
  bool asked() const noexcept { return asked_; }

 private:
  SyntheticWeights& base_;
  bool asked_{false};
};

ZT_TEST(h3_block, a_block_without_adaln_runs_on_the_modulation_it_is_given) {
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 21);
  weights.identity_modulation(d);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 121);
  host::Context ctx = mock_context();

  // the block with its AdaLN linear, which produces the identity modulation, against the float64 definition
  const Run with_adaln = run_block(ctx, d, DType::F32, weights, s, Attention::Dense);
  const Stages want = reference_stages(d, weights, s);
  ZT_CHECK(rel_l2(with_adaln.stages.at("out"), want.by_name.at("out")) <= 2e-5);

  // the block without it, the same modulation brought by the caller: [rows, 6, hidden], gate chunks 1
  const std::size_t rows = static_cast<std::size_t>(s.temb_rows) * kModalities;
  std::vector<float> modulation(rows * kAdaChunks * d.hidden, 0.0F);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t chunk : {2u, 5u}) std::fill_n(modulation.begin() + static_cast<std::ptrdiff_t>((r * kAdaChunks + chunk) * d.hidden), d.hidden, 1.0F);
  }
  NoAdalnWeights source(weights);
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, source, {}, false);
  ZT_REQUIRE_OK(block);
  ZT_CHECK(!source.asked());
  Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
  ZT_REQUIRE_OK(rope);
  BlockInputs in;
  in.tokens = s.tokens;
  in.x = s.x;
  in.modulation = modulation;
  in.segments = s.segments;
  in.rope = &rope.value();
  Result<BlockResult> out = block.value().run(in, true);
  ZT_REQUIRE_OK(out);
  // the same arithmetic on the same values: not one bit apart
  ZT_CHECK(out.value().x == with_adaln.result.x);
  ZT_REQUIRE_EQ(out.value().stages.front().name, std::string("adaln"));
  ZT_CHECK(out.value().stages.front().values.size() == with_adaln.stages.at("adaln").size());

  // such a block has no AdaLN weights to compute the modulation from
  in.modulation = {};
  in.time_embedding = s.temb;
  ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "no AdaLN weights");
  // a modulation that is not whole rows, and a segment naming a row it does not have
  in.time_embedding = {};
  in.modulation = std::span<const float>(modulation).first(modulation.size() - 1);
  ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "whole number of rows");
  in.modulation = std::span<const float>(modulation).first(2 * kAdaChunks * d.hidden);  // two rows; the segments use up to row 5
  ZT_CHECK_ERR_MSG(block.value().run(in, false), Errc::InvalidArgument, "AdaLN row");
  in.modulation = modulation;
  ZT_CHECK_OK(block.value().run(in, false));  // usable again

  // and the block that has the AdaLN linear takes the same modulation in its place, bit for bit
  Result<H3Block> full = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(full);
  Result<BlockResult> via_input = full.value().run(in, false);
  ZT_REQUIRE_OK(via_input);
  ZT_CHECK(via_input.value().x == with_adaln.result.x);
}

ZT_TEST(h3_block, a_resident_hidden_buffer_chains_blocks_without_leaving_the_device) {
  const BlockDims d = small_dims();
  SyntheticWeights first(d, 31), second(d, 32);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 131);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = mock_context();
    Result<H3Block> a = H3Block::create(ctx, d, act, first);
    Result<H3Block> b = H3Block::create(ctx, d, act, second);
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(b);
    Result<RopeTables> rope = RopeTables::create(ctx, d, act, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();

    // through the host: x -> a -> y1 -> b -> y2
    in.x = s.x;
    Result<BlockResult> y1 = a.value().run(in, false);
    ZT_REQUIRE_OK(y1);
    in.x = y1.value().x;
    Result<BlockResult> y2 = b.value().run(in, false);
    ZT_REQUIRE_OK(y2);

    // on the device: the same two blocks on one buffer, read once at the end
    host::Buffer hidden = upload_hidden(ctx, act, s.x);
    in.x = {};
    in.hidden = &hidden;
    Result<BlockResult> r1 = a.value().run(in, false);
    ZT_REQUIRE_OK(r1);
    ZT_CHECK(r1.value().x.empty());  // nothing came back
    Result<BlockResult> r2 = b.value().run(in, false);
    ZT_REQUIRE_OK(r2);
    ZT_CHECK(r2.value().x.empty());
    const std::vector<float> got = read_hidden(ctx, act, hidden, y2.value().x.size());
    ZT_CHECK(got == y2.value().x);  // the same operations on the same values, not a bit apart

    // the stages can still be asked for, and "out" is then the stream
    in.x = {};
    host::Buffer again = upload_hidden(ctx, act, s.x);
    in.hidden = &again;
    Result<BlockResult> captured = a.value().run(in, true);
    ZT_REQUIRE_OK(captured);
    ZT_CHECK(captured.value().x == y1.value().x);

    // a buffer too small for the sequence is refused by name
    Result<host::Buffer> small = ctx.allocate(16);
    ZT_REQUIRE_OK(small);
    in.hidden = &small.value();
    ZT_CHECK_ERR_MSG(a.value().run(in, false), Errc::InvalidArgument, "hidden buffer");
  }
}

ZT_TEST(h3_block, a_resident_run_over_new_lengths_replaces_its_scratch_and_matches_the_definition) {
  // No download ends a resident run, so a run over another length replaces the scratch while earlier work may still be queued: the block
  // synchronizes first. The mock backend executes at once and in order and cannot show that race; this checks the replacement path and
  // the results, and the device test of the block is where the wait matters.
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 33);
  host::Context ctx = mock_context();
  Result<H3Block> block = H3Block::create(ctx, d, DType::F32, weights);
  ZT_REQUIRE_OK(block);
  struct Case {
    std::uint32_t tokens, temb_rows;
    std::vector<Segment> segments;
  };
  const Case cases[] = {{10, 2, three_segments()}, {7, 1, {{0, 7, 2}}}, {13, 3, {{0, 4, 8}, {4, 1, 0}, {5, 8, 4}}}};
  for (const Case& c : cases) {
    const std::uint32_t tokens = c.tokens;
    const Sequence s = make_sequence(d, c.tokens, c.temb_rows, c.segments, 300 + c.tokens);
    Result<RopeTables> rope = RopeTables::create(ctx, d, DType::F32, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    host::Buffer hidden = upload_hidden(ctx, DType::F32, s.x);
    BlockInputs in;
    in.tokens = s.tokens;
    in.hidden = &hidden;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    ZT_REQUIRE_OK(block.value().run(in, false));
    const Stages want = reference_stages(d, weights, s);
    const double rel = rel_l2(read_hidden(ctx, DType::F32, hidden, static_cast<std::size_t>(tokens) * d.hidden), want.by_name.at("out"));
    std::printf("  resident, %u tokens: rel_l2 %.3e\n", tokens, rel);
    ZT_CHECK(rel <= 2e-5);
  }
}

ZT_TEST(h3_block, a_scratch_made_again_for_another_row_count_is_not_held_beside_the_old_one) {
  // A job's first step runs the blocks on the time embedding of the rows its noise levels make and the later steps on the modulation tables, and the two
  // do not always have as many rows. The scratch is keyed on the token count and on that row count, so it is made once again at the second step, and it
  // was made with the whole old set still alive: one set on top of the plateau for the length of the replacement (+3.5 GB at the FastH3 clip, which the
  // 9070 XT's board read for about 60 ms and a once-a-second VRAM guard can catch). The old set goes first; the most the context ever held is then
  // the larger of the two sets, which the wrapper's peak shows: the same tokens, one row more, and the peak does not move by a set.
  const BlockDims d = small_dims();
  SyntheticWeights weights(d, 34);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = mock_context();
    Result<H3Block> block = H3Block::create(ctx, d, act, weights);
    ZT_REQUIRE_OK(block);
    const Sequence few = make_sequence(d, 10, 2, three_segments(), 410);
    const Sequence many = make_sequence(d, 10, 3, three_segments(), 411);
    Result<RopeTables> rope_few = RopeTables::create(ctx, d, act, few.tokens, few.cos, few.sin);
    Result<RopeTables> rope_many = RopeTables::create(ctx, d, act, many.tokens, many.cos, many.sin);
    ZT_REQUIRE_OK(rope_few);
    ZT_REQUIRE_OK(rope_many);
    host::Buffer hidden = upload_hidden(ctx, act, few.x);

    BlockInputs in;
    in.tokens = few.tokens;
    in.hidden = &hidden;
    in.segments = few.segments;

    const host::AllocationStats before = ctx.allocation_stats();
    in.time_embedding = few.temb;
    in.rope = &rope_few.value();
    ZT_REQUIRE_OK(block.value().run(in, false));
    const host::AllocationStats first = ctx.allocation_stats();

    in.time_embedding = many.temb;  // the same sequence length, another row count: the scratch is made again
    in.segments = many.segments;
    in.rope = &rope_many.value();
    ZT_REQUIRE_OK(block.value().run(in, false));
    const host::AllocationStats second = ctx.allocation_stats();

    const std::uint64_t set = first.live_bytes - before.live_bytes;  // what the first run's scratch holds
    std::printf("  %s: scratch %llu B; live %llu -> %llu B, peak %llu -> %llu B\n", dtype_name(act), static_cast<unsigned long long>(set),
                static_cast<unsigned long long>(first.live_bytes), static_cast<unsigned long long>(second.live_bytes),
                static_cast<unsigned long long>(first.peak_live_bytes), static_cast<unsigned long long>(second.peak_live_bytes));
    ZT_CHECK(set > 0);
    ZT_CHECK(second.allocations > first.allocations);               // the set was made again (the test is about that path)
    ZT_CHECK(second.frees > first.frees);                           // and the old one given back
    ZT_CHECK(second.live_bytes <= first.live_bytes + set / 4);      // a set about the size of the old one (the two row counts differ in two small buffers)
    ZT_CHECK(second.peak_live_bytes <= first.peak_live_bytes + set / 2);  // never both: a whole set more would be `set`
  }
}

ZT_TEST(h3_block, reload_replaces_the_weights_in_place_and_refuses_what_does_not_fit) {
  const BlockDims d = small_dims();
  SyntheticWeights a(d, 41), b(d, 42);
  const Sequence s = make_sequence(d, 10, 2, three_segments(), 141);
  for (DType act : {DType::F32, DType::BF16}) {
    host::Context ctx = mock_context();
    Result<RopeTables> rope = RopeTables::create(ctx, d, act, s.tokens, s.cos, s.sin);
    ZT_REQUIRE_OK(rope);
    BlockInputs in;
    in.tokens = s.tokens;
    in.x = s.x;
    in.time_embedding = s.temb;
    in.segments = s.segments;
    in.rope = &rope.value();
    const auto run = [&](H3Block& block) {
      Result<BlockResult> r = block.run(in, false);
      ZT_REQUIRE_OK(r);
      return r.value().x;
    };

    Result<H3Block> fresh_a = H3Block::create(ctx, d, act, a);
    Result<H3Block> fresh_b = H3Block::create(ctx, d, act, b);
    ZT_REQUIRE_OK(fresh_a);
    ZT_REQUIRE_OK(fresh_b);
    const std::vector<float> out_a = run(fresh_a.value()), out_b = run(fresh_b.value());
    ZT_CHECK(out_a != out_b);

    // a block made from a, reloaded with b, is the block made from b, bit for bit; and back
    Result<H3Block> block = H3Block::create(ctx, d, act, a);
    ZT_REQUIRE_OK(block);
    ZT_CHECK(run(block.value()) == out_a);
    ZT_REQUIRE_OK(block.value().reload(b));
    ZT_CHECK(run(block.value()) == out_b);
    ZT_REQUIRE_OK(block.value().reload(a));
    ZT_CHECK(run(block.value()) == out_a);

    // a layer of another shape, a layer that gains or loses its bias, a vector of another width: refused by name
    EditedWeights wide(
        b, LinearSlot::Qkv,
        [](LinearWeights& w) {
          w.out_features += 1;
          w.weight.resize(static_cast<std::size_t>(w.out_features) * w.in_features);
        },
        VectorSlot::Norm1, nullptr);
    ZT_CHECK_ERR_MSG(block.value().reload(wide), Errc::InvalidArgument, "attn.qkv_proj");
    EditedWeights unbiased(b, LinearSlot::Adaln, [](LinearWeights& w) { w.bias.clear(); }, VectorSlot::Norm1, nullptr);
    ZT_CHECK_ERR_MSG(block.value().reload(unbiased), Errc::InvalidArgument, "has no bias");
    EditedWeights biased(b, LinearSlot::Qkv, [](LinearWeights& w) { w.bias.assign(w.out_features, 0.5F); }, VectorSlot::Norm1, nullptr);
    ZT_CHECK_ERR_MSG(block.value().reload(biased), Errc::InvalidArgument, "has a bias");
    EditedWeights short_norm(b, LinearSlot::Qkv, nullptr, VectorSlot::KNorm, [](std::vector<float>& v) { v.pop_back(); });
    ZT_CHECK_ERR_MSG(block.value().reload(short_norm), Errc::InvalidArgument, "attn.k_norm.weight");
    // after a refusal part of the new weights may be in place; a reload from good weights makes the block whole again
    ZT_REQUIRE_OK(block.value().reload(a));
    ZT_CHECK(run(block.value()) == out_a);
  }
}

// ------------------------------------------------------------------------------------------- the device decode

// A block's layers as the checkpoint stores them: int8 rows with one float32 scale per row, and the values those decode to (the product the
// host's decode forms, in float32). linear gives the decoded layer, which is what the host route uploads; linear_quantized gives the rows as
// stored, which is what the device route uploads and what `edit` may damage.
class Int8Weights final : public BlockWeightSource {
 public:
  Int8Weights(const BlockDims& d, std::uint64_t seed) : vectors_(d, seed) {
    Lcg rng(seed * 13 + 5);
    for (std::size_t i = 0; i < kLinearSlotCount; ++i) {
      const auto slot = static_cast<LinearSlot>(i);
      const Shape s = shape_of(slot, d);
      Stored& st = stored_[i];
      st.out = s.out;
      st.in = s.in;
      st.group = group_of(slot, d);
      st.q.resize(static_cast<std::size_t>(s.out) * s.in);
      // every kind of value, the edge -128 included
      for (std::size_t k = 0; k < st.q.size(); ++k) {
        st.q[k] = k % 89 == 0 ? static_cast<std::int8_t>(-128) : static_cast<std::int8_t>(std::lround(rng.next() * 127.0));
      }
      st.scale.resize(s.out);
      for (float& v : st.scale) v = static_cast<float>(0.004 + 0.02 * std::fabs(rng.next()));
      if (slot == LinearSlot::Adaln) st.bias = random_floats(rng, s.out, 0.3);  // the checkpoint's only biased layer
    }
  }

  Result<LinearWeights> linear(LinearSlot slot) override {
    const Stored& st = stored_[static_cast<std::size_t>(slot)];
    LinearWeights w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = st.group;
    w.bias = st.bias;
    w.weight.resize(st.q.size());
    for (std::size_t r = 0; r < st.out; ++r) {
      for (std::size_t c = 0; c < st.in; ++c) w.weight[r * st.in + c] = static_cast<float>(st.q[r * st.in + c]) * st.scale[r];
    }
    return w;
  }
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    ++rows_asked;
    if (!offered[static_cast<std::size_t>(slot)]) return make_error(Errc::Unsupported, "this layer is stored as floats");
    const Stored& st = stored_[static_cast<std::size_t>(slot)];
    ltx25::QuantizedLinear w;
    w.out_features = st.out;
    w.in_features = st.in;
    w.rotation_group = st.group;
    w.q = st.q;
    w.scale = st.scale;
    w.bias = st.bias;
    if (edit != nullptr) {
      if (Status s = edit(slot, w); !s.ok()) return std::move(s).take_error();
    }
    return w;
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return vectors_.vector(slot); }

  std::array<bool, kLinearSlotCount> offered{{true, true, true, true, true, true}};  // false: Unsupported, as a layer stored in a float type
  Status (*edit)(LinearSlot, ltx25::QuantizedLinear&){nullptr};                // changes what the rows say: damage, another shape
  int rows_asked{0};

 private:
  struct Stored {
    std::uint32_t out{0}, in{0}, group{0};
    std::vector<std::int8_t> q;
    std::vector<float> scale, bias;
  };
  SyntheticWeights vectors_;
  std::array<Stored, kLinearSlotCount> stored_;
};

// The block of the device-decode tests, its inputs and its mock device. The AdaLN layer is the smallest here (its input is the time
// embedding, 4 wide), so the scratch the device decode keeps has to grow over the layers that follow it, as it does for the real model.
class DecodeRig {
 public:
  explicit DecodeRig(DType activation) : act(activation), ctx(mock_context()), dims(small_dims()) {
    dims.time_dim = 4;
    seq = make_sequence(dims, 10, 2, three_segments(), 151);
    Result<RopeTables> made = RopeTables::create(ctx, dims, act, seq.tokens, seq.cos, seq.sin);
    ZT_REQUIRE_OK(made);
    rope.emplace(std::move(made).value());
    in.tokens = seq.tokens;
    in.x = seq.x;
    in.time_embedding = seq.temb;
    in.segments = seq.segments;
    in.rope = &*rope;
  }
  Result<H3Block> make(BlockWeightSource& from, BlockOptions::WeightDecode decode) {
    BlockOptions options;
    options.weight_decode = decode;
    return H3Block::create(ctx, dims, act, from, options);
  }
  std::vector<float> run(H3Block& block) {
    Result<BlockResult> r = block.run(in, false);
    ZT_REQUIRE_OK(r);
    return r.value().x;
  }

  DType act;
  host::Context ctx;
  BlockDims dims;
  Sequence seq;
  std::optional<RopeTables> rope;
  BlockInputs in;
};

// ZETHUS_WEIGHT_DECODE for the length of a scope.
class DecodeVariable {
 public:
  explicit DecodeVariable(const std::string& value) { set(value); }
  ~DecodeVariable() { set(""); }
  DecodeVariable(const DecodeVariable&) = delete;
  DecodeVariable& operator=(const DecodeVariable&) = delete;

 private:
  static void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_WEIGHT_DECODE", value.c_str());  // an empty value removes the variable
#else
    if (value.empty()) {
      (void)unsetenv("ZETHUS_WEIGHT_DECODE");
    } else {
      (void)setenv("ZETHUS_WEIGHT_DECODE", value.c_str(), 1);
    }
#endif
  }
};

bool decoded_as(const H3Block& block, std::uint64_t device_layers, std::uint64_t host_layers) {
  const H3Block::WeightDecodeCounts counts = block.weight_decode_counts();
  return counts.device_layers == device_layers && counts.host_layers == host_layers;
}

ZT_TEST(h3_block, a_reload_decoded_on_the_device_is_the_one_decoded_on_the_host_bit_for_bit) {
  using Decode = BlockOptions::WeightDecode;
  const auto layers = static_cast<std::uint64_t>(kLinearSlotCount - 1);  // a block made without the gate has the other five
  for (DType act : {DType::F32, DType::BF16}) {
    DecodeRig rig(act);
    Int8Weights a(rig.dims, 51), b(rig.dims, 52);

    // the block made from b: what both reloads below have to become
    Result<H3Block> fresh_b = rig.make(b, Decode::Host);
    ZT_REQUIRE_OK(fresh_b);
    const std::vector<float> out_b = rig.run(fresh_b.value());

    Result<H3Block> on_device = rig.make(a, Decode::Device);
    Result<H3Block> on_host = rig.make(a, Decode::Host);
    Result<H3Block> automatic = rig.make(a, Decode::Auto);
    ZT_REQUIRE_OK(on_device);
    ZT_REQUIRE_OK(on_host);
    ZT_REQUIRE_OK(automatic);
    const std::vector<float> out_a = rig.run(on_host.value());
    ZT_CHECK(out_a != out_b);
    ZT_CHECK(rig.run(on_device.value()) == out_a);  // create decodes on the host whatever the option says
    ZT_CHECK(rig.run(automatic.value()) == out_a);
    ZT_CHECK(decoded_as(on_device.value(), 0, 0));  // and counts nothing: the counts are of reloads

    ZT_REQUIRE_OK(on_device.value().reload(b));
    ZT_REQUIRE_OK(on_host.value().reload(b));
    ZT_REQUIRE_OK(automatic.value().reload(b));
    // the bytes the device forms are the bytes the host forms, so the block computes the same bits
    ZT_CHECK(rig.run(on_device.value()) == out_b);
    ZT_CHECK(rig.run(on_host.value()) == out_b);
    ZT_CHECK(rig.run(automatic.value()) == out_b);
    ZT_CHECK(decoded_as(on_device.value(), layers, 0));
    ZT_CHECK(decoded_as(on_host.value(), 0, layers));
    ZT_CHECK(decoded_as(automatic.value(), layers, 0));  // the device where it can be

    // back and forth: the scratch the first reload grew serves the later ones
    ZT_REQUIRE_OK(on_device.value().reload(a));
    ZT_CHECK(rig.run(on_device.value()) == out_a);
    ZT_REQUIRE_OK(on_device.value().reload(b));
    ZT_CHECK(rig.run(on_device.value()) == out_b);
    ZT_CHECK(decoded_as(on_device.value(), 3 * layers, 0));
  }
}

ZT_TEST(h3_block, the_weight_decode_choice_falls_back_to_the_host_only_where_it_may) {
  using Decode = BlockOptions::WeightDecode;
  const auto layers = static_cast<std::uint64_t>(kLinearSlotCount - 1);
  for (DType act : {DType::F32, DType::BF16}) {
    DecodeRig rig(act);
    Int8Weights a(rig.dims, 61), b(rig.dims, 62);
    Result<H3Block> fresh_b = rig.make(b, Decode::Host);
    ZT_REQUIRE_OK(fresh_b);
    const std::vector<float> out_b = rig.run(fresh_b.value());
    Result<H3Block> probe = rig.make(a, Decode::Host);
    ZT_REQUIRE_OK(probe);
    const std::vector<float> out_a = rig.run(probe.value());

    // a source that has only decoded values (SyntheticWeights does not override linear_quantized): the host decode, however it is asked
    SyntheticWeights floats(rig.dims, 63);
    Result<H3Block> floats_block = rig.make(floats, Decode::Host);
    ZT_REQUIRE_OK(floats_block);
    const std::vector<float> out_floats = rig.run(floats_block.value());
    {
      Result<H3Block> block = rig.make(a, Decode::Auto);
      ZT_REQUIRE_OK(block);
      ZT_REQUIRE_OK(block.value().reload(floats));
      ZT_CHECK(rig.run(block.value()) == out_floats);
      ZT_CHECK(decoded_as(block.value(), 0, layers));
      // asking for the device and not getting it is an error that names the layer and the switch, not a quiet fall back
      Result<H3Block> strict = rig.make(a, Decode::Device);
      ZT_REQUIRE_OK(strict);
      ZT_CHECK_ERR_MSG(strict.value().reload(floats), Errc::Unsupported, "adaln_proj.linear");
      ZT_CHECK_ERR_MSG(strict.value().reload(floats), Errc::Unsupported, "ZETHUS_WEIGHT_DECODE=device");
      ZT_REQUIRE_OK(strict.value().reload(a));
      ZT_CHECK(rig.run(strict.value()) == out_a);
    }

    // a layer the checkpoint stores in a float type among int8 ones: that layer on the host, the rest on the device, the same bits
    {
      Int8Weights mixed(rig.dims, 62);
      mixed.offered[static_cast<std::size_t>(LinearSlot::Fc1)] = false;
      Result<H3Block> block = rig.make(a, Decode::Auto);
      ZT_REQUIRE_OK(block);
      ZT_REQUIRE_OK(block.value().reload(mixed));
      ZT_CHECK(rig.run(block.value()) == out_b);
      ZT_CHECK(decoded_as(block.value(), layers - 1, 1));
      Result<H3Block> strict = rig.make(a, Decode::Device);
      ZT_REQUIRE_OK(strict);
      ZT_CHECK_ERR_MSG(strict.value().reload(mixed), Errc::Unsupported, "mlp.fc1");
    }

    // the diagnostic variable moves the Auto choice and nothing else
    {
      Result<H3Block> block = rig.make(a, Decode::Auto);
      ZT_REQUIRE_OK(block);
      {
        DecodeVariable variable("host");
        ZT_REQUIRE_OK(block.value().reload(b));
        ZT_CHECK(rig.run(block.value()) == out_b);
        ZT_CHECK(decoded_as(block.value(), 0, layers));
      }
      {
        DecodeVariable variable("device");
        ZT_REQUIRE_OK(block.value().reload(a));
        ZT_CHECK(rig.run(block.value()) == out_a);
        ZT_CHECK(decoded_as(block.value(), layers, layers));
        ZT_CHECK_ERR_MSG(block.value().reload(floats), Errc::Unsupported, "ZETHUS_WEIGHT_DECODE=device");
      }
      {
        DecodeVariable variable("sideways");  // a value it does not know is no choice
        ZT_REQUIRE_OK(block.value().reload(b));
        ZT_CHECK(rig.run(block.value()) == out_b);
        ZT_CHECK(decoded_as(block.value(), 2 * layers, layers));
      }
      // an option that is not Auto wins over the variable
      Result<H3Block> forced = rig.make(a, Decode::Host);
      ZT_REQUIRE_OK(forced);
      DecodeVariable variable("device");
      ZT_REQUIRE_OK(forced.value().reload(b));
      ZT_CHECK(decoded_as(forced.value(), 0, layers));
    }
  }
}

ZT_TEST(h3_block, a_device_reload_refuses_damaged_or_misshapen_rows_by_name_and_recovers) {
  using Decode = BlockOptions::WeightDecode;
  DecodeRig rig(DType::BF16);
  Int8Weights a(rig.dims, 71), damaged(rig.dims, 72);
  Result<H3Block> block = rig.make(a, Decode::Auto);
  ZT_REQUIRE_OK(block);
  const std::vector<float> out_a = rig.run(block.value());

  // an error that is not "unsupported" is the source's to report: the block does not hide it behind the host decode
  damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear&) -> Status {
    if (slot == LinearSlot::Qkv) return make_error(Errc::Corrupt, "the rows are damaged");
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::Corrupt, "attn.qkv_proj");
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::Corrupt, "the rows are damaged");

  // rows of another shape, rows with scales missing, a layer that gains or loses its bias: each refused by the layer's name
  damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Qkv) w.out_features += 1;
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::InvalidArgument, "attn.qkv_proj");
  damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Out) w.scale.pop_back();
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::InvalidArgument, "attn.out_proj");
  damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Adaln) w.bias.clear();
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::InvalidArgument, "has no bias");
  damaged.edit = [](LinearSlot slot, ltx25::QuantizedLinear& w) -> Status {
    if (slot == LinearSlot::Fc2) w.bias.assign(w.out_features, 0.5F);
    return {};
  };
  ZT_CHECK_ERR_MSG(block.value().reload(damaged), Errc::InvalidArgument, "has a bias");

  // after a refusal part of the new weights may be in place; a reload from good weights makes the block whole again
  ZT_REQUIRE_OK(block.value().reload(a));
  ZT_CHECK(rig.run(block.value()) == out_a);
}

}  // namespace
