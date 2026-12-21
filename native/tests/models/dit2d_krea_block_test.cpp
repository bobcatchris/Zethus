// Stage B2: the native Krea 2 block, smoke test (docs/NATIVE_DIT2D_PLAN.md).
//
// Builds the block from a synthetic fixture with the real Krea 2 shapes (docs/native_dit2d_tensor_map.md:
// 28 blocks, hidden 6144, 48 heads, 12 KV heads of 128, ffn 16384) and runs one forward on the
// mock backend: the output must be shaped, finite and non-zero. (The attention gate and the
// GQA expansion are documented, not numerically verified, this turn - there is no golden for
// the gate product yet; the H3Block machinery the block runs on is the Qwen21 smoke test's.)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

#include "adapter_fixture.hpp"
#include "h3_reference.hpp"
#include "zethus/core/dit2d_krea_block.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;
using zt::adapter_fixture::Tensor;
using zt::adapter_fixture::write_safetensors;

constexpr std::uint32_t kHidden = 6144, kHeads = 48, kKvHeads = 12, kHeadDim = 128, kFFN = 16384;
using XVec = std::vector<float>;

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

struct CaptureOps final : host::OpGate {
  Status before_op(const zethus_op_desc& desc) override {
    kinds.push_back(desc.kind);
    descs.push_back(desc);
    return {};
  }
  Status after_op(const zethus_op_desc&) override { return {}; }
  std::vector<zethus_op_kind> kinds;
  std::vector<zethus_op_desc> descs;
};

// An I8 ConvRot linear + F32 row scales, as the checkpoint stores it.
void push_i8(std::vector<Tensor>& out, const std::string& stem, std::uint32_t rows, std::uint32_t cols, int seed) {
  std::vector<std::int8_t> q(static_cast<std::size_t>(rows) * cols);
  std::vector<float> scale(rows);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < cols; ++c) q[static_cast<std::size_t>(r) * cols + c] = static_cast<std::int8_t>(((r * 31 + c * 17 + seed * 7) % 19) - 9);
    scale[r] = 0.01F * (1.0F + static_cast<float>(r % 5)) + static_cast<float>(r % 3) * 0.001F;
  }
  out.push_back({stem + ".weight", "I8", {rows, cols},
                 std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(q.data()),
                                            reinterpret_cast<const std::uint8_t*>(q.data()) + q.size())});
  out.push_back({stem + ".weight_scale", "F32", {rows, 1},
                 std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(scale.data()),
                                            reinterpret_cast<const std::uint8_t*>(scale.data()) + scale.size() * 4)});
}

// An F32 norm vector.
void push_vec(std::vector<Tensor>& out, const std::string& name, std::uint32_t n) {
  std::vector<float> v(n);
  for (std::uint32_t i = 0; i < n; ++i) v[i] = 0.5F + 0.1F * static_cast<float>(i);
  out.push_back({name, "F32", {n}, std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(v.data()),
                                                             reinterpret_cast<const std::uint8_t*>(v.data()) + v.size() * 4)});
}

std::string t(const std::string& name) { return block_tensor("krea", 0, name); }

std::vector<Tensor> fixture_tensors() {
  std::vector<Tensor> out;
  push_i8(out, t("attn.wq"), kHidden, kHidden, 1);
  push_i8(out, t("attn.wk"), kKvHeads * kHeadDim, kHidden, 2);
  push_i8(out, t("attn.wv"), kKvHeads * kHeadDim, kHidden, 3);
  push_i8(out, t("attn.wo"), kHidden, kHidden, 4);
  push_i8(out, t("attn.gate"), kHidden, kHidden, 5);
  push_i8(out, t("mlp.gate"), kFFN, kHidden, 6);
  push_i8(out, t("mlp.up"), kFFN, kHidden, 7);
  push_i8(out, t("mlp.down"), kHidden, kFFN, 8);
  push_vec(out, t("attn.qknorm.qnorm.scale"), kHeadDim);
  push_vec(out, t("attn.qknorm.knorm.scale"), kHeadDim);
  push_vec(out, t("prenorm.scale"), kHidden);
  push_vec(out, t("postnorm.scale"), kHidden);
  return out;
}

}  // namespace

// The worker's gate (krea2_mmdit.py, ops.sigmoid_gate_): no factor of two. A red-light pin:
// with the first native cut's 2 * sigmoid these checks fail.
ZT_TEST(dit2d_krea, gate_is_sigmoid) {
  ZT_CHECK(std::abs(krea_gate_multiplier(0.0F) - 0.5F) < 1e-7F);
  const float g = 1.25F;
  const float want = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(g))));
  ZT_CHECK(std::abs(krea_gate_multiplier(g) - want) < 1e-7F);
  ZT_CHECK(krea_gate_multiplier(12.0F) < 1.0F);
  ZT_CHECK(krea_gate_multiplier(12.0F) > 0.99F);
  ZT_CHECK(krea_gate_multiplier(-12.0F) > 0.0F);
}

// The time projection's activation is the checkpoint's GELU(tanh) (krea2_mmdit.py:
// self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), nn.Linear(features, 6 * features)),
// prepare_timestep: tvec = tproj(t)). The expected values are the tanh form evaluated by hand,
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3))). A red-light pin: with the first native
// cut's SiLU (x * sigmoid(x)) these checks fail, hardest on the negative side (x = -1: -0.1587
// against SiLU's -0.2689) - and every block's modulation row is tvec + mod.lin, so a SiLU there
// mis-modulates all 28 blocks of every Krea job.
ZT_TEST(dit2d_krea, time_projection_activation_is_gelu_tanh) {
  constexpr float xs[] = {-3.0F, -2.0F, -1.0F, -0.5F, 0.0F, 0.5F, 1.0F, 2.0F, 3.0F};
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  for (const float x : xs) {
    const double inner = kSqrt2OverPi * (static_cast<double>(x) + 0.044715 * std::pow(static_cast<double>(x), 3.0));
    const double want = 0.5 * static_cast<double>(x) * (1.0 + std::tanh(inner));
    ZT_CHECK(std::abs(static_cast<double>(krea2_tproj_activation(x)) - want) < 1e-5);
  }
  // Pinned values, so a different smooth ramp that happens to agree near zero still fails.
  ZT_CHECK(std::abs(krea2_tproj_activation(-1.0F) - (-0.158808F)) < 1e-5F);
  ZT_CHECK(std::abs(krea2_tproj_activation(-2.0F) - (-0.045402F)) < 1e-5F);
  ZT_CHECK(std::abs(krea2_tproj_activation(2.0F) - 1.954598F) < 1e-5F);
  // Not SiLU: x * sigmoid(x) is far off on the negative side.
  const double silu_minus_one = -1.0 * (1.0 / (1.0 + std::exp(1.0)));
  ZT_CHECK(std::abs(static_cast<double>(krea2_tproj_activation(-1.0F)) - silu_minus_one) > 0.05);
}

// Conditioning (edit/style/pose) rope: text rows are zero; each reference frame's tokens
// carry (frame_no 1..N, row+offset, col+offset) with the frame centered on the target grid -
// the reference's reference_positions (krea2_main.py __call__), and the plain table's
// extension: with no spans it must equal krea2_rope_table exactly.
ZT_TEST(dit2d_krea, rope_table_with_conditioning_frames_matches_the_reference_layout) {
  constexpr std::uint32_t L = 2, GH = 2, GW = 3;
  Result<std::vector<float>> plain = krea2_rope_table(L, GH, GW);
  ZT_REQUIRE_OK(plain);
  const std::vector<CondSpan> spans{CondSpan{1, 2}};  // frame 1, grid 1x2
  Result<std::vector<float>> with_refs = krea2_rope_table(L, GH, GW, spans);
  ZT_REQUIRE_OK(with_refs);
  const std::uint32_t T = L + 2 + GH * GW;
  ZT_REQUIRE_EQ(with_refs.value().size(), static_cast<std::size_t>(T) * 64 * 2);
  // Text rows identical to the plain table.
  for (std::uint32_t t = 0; t < L; ++t) {
    for (std::size_t p = 0; p < 128; ++p) {
      ZT_CHECK(std::fabs(with_refs.value()[(static_cast<std::size_t>(t) * 64) * 2 + p] -
                         plain.value()[(static_cast<std::size_t>(t) * 64) * 2 + p]) < 1e-6F);
    }
  }
  // Image rows identical to the plain table's image rows (frame 0).
  for (std::uint32_t r = 0; r < GH * GW; ++r) {
    const std::uint32_t plain_row = L + r, cond_row = L + 2 + r;
    for (std::size_t p = 0; p < 128; ++p) {
      ZT_CHECK(std::fabs(with_refs.value()[(static_cast<std::size_t>(cond_row) * 64) * 2 + p] -
                         plain.value()[(static_cast<std::size_t>(plain_row) * 64) * 2 + p]) < 1e-6F);
    }
  }
  // Reference rows: frame axis = 1 (pairs 32..63 of axis 0 carry angle 1.0*omega), so the
  // first reference token differs from the (0,0,0) identity exactly on the frame-axis pairs.
  const std::uint32_t ref0 = L;
  bool frame_axis_differs = false;
  for (std::size_t pair = 0; pair < 64; ++pair) {
    const float c = with_refs.value()[(static_cast<std::size_t>(ref0) * 64 + pair) * 2];
    // axis 0 (the frame axis) owns pairs 0..15 (dim 32); a frame-1 token differs from the
    // identity there (cos(omega) < 1 for the low frequencies), axes 1/2 agree (row/col 0).
    if (pair < 16 && std::fabs(c - 1.0F) > 1e-3F) frame_axis_differs = true;
  }
  ZT_CHECK(frame_axis_differs);
  for (const float v : with_refs.value()) ZT_CHECK(std::isfinite(v));
}

ZT_TEST(dit2d_krea, rope_table_is_interleaved_and_centered) {
  constexpr std::uint32_t L = 2, GH = 2, GW = 3, T = L + GH * GW;
  Result<std::vector<float>> rope = krea2_rope_table(L, GH, GW);
  ZT_REQUIRE_OK(rope);
  ZT_REQUIRE_EQ(rope.value().size(), static_cast<std::size_t>(T) * 64 * 2);
  for (std::uint32_t t = 0; t < L + 1; ++t) {  // text and the first image token: position (0,0,0)
    for (std::size_t p = 0; p < 128; ++p) {
      ZT_CHECK(std::fabs(rope.value()[(static_cast<std::size_t>(t) * 64) * 2 + p] - (p % 2 == 0 ? 1.0F : 0.0F)) < 1e-6F);
    }
  }
  for (const float v : rope.value()) ZT_CHECK(std::isfinite(v));
}

ZT_TEST(dit2d_krea, device_attention_matches_a_float64_reference) {
  // Full (unmasked) Flash attention plus the per-channel sigmoid gate, pinned on the F32 mock.
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 5, H = 3, d = 128;
  constexpr std::size_t kInner = H * d, kCount = T * kInner;
  std::vector<float> q(kCount), k(kCount), v(kCount), gate(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    q[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.11F;
    k[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.13F;
    v[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.17F;
    gate[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.19F;
  }
  Result<host::Buffer> qb = ctx.allocate(kCount * 4), kb = ctx.allocate(kCount * 4), vb = ctx.allocate(kCount * 4);
  Result<host::Buffer> gb = ctx.allocate(kCount * 4), out = ctx.allocate((static_cast<std::size_t>(T) + 1) * kInner * 4);
  ZT_REQUIRE_OK(qb);
  ZT_REQUIRE_OK(kb);
  ZT_REQUIRE_OK(vb);
  ZT_REQUIRE_OK(gb);
  ZT_REQUIRE_OK(out);
  auto put = [&](const host::Buffer& b, const std::vector<float>& src) {
    return ctx.upload(b, 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(src.data()), src.size() * 4));
  };
  ZT_REQUIRE_OK(put(qb.value(), q));
  ZT_REQUIRE_OK(put(kb.value(), k));
  ZT_REQUIRE_OK(put(vb.value(), v));
  ZT_REQUIRE_OK(put(gb.value(), gate));
  h3::AttentionCall call;
  call.context = &ctx;
  call.tokens = T;
  call.heads = H;
  call.head_dim = d;
  call.activation = DType::F32;
  call.q = &qb.value();
  call.k = &kb.value();
  call.v = &vb.value();
  call.gate = &gb.value();
  call.out = &out.value();
  auto provider = make_krea_attention_provider();
  ZT_REQUIRE(provider != nullptr);
  CaptureOps capture;
  host::OpGate* previous = ctx.set_op_gate(&capture);
  const Status attended = provider->attend(call);
  (void)ctx.set_op_gate(previous);
  ZT_REQUIRE_OK(attended);
  const std::vector<zethus_op_kind> expected{ZETHUS_OP_CONVERT_ROWS, ZETHUS_OP_CONVERT_ROWS, ZETHUS_OP_CONVERT_ROWS,
                                             ZETHUS_OP_FLASH_ATTN,   ZETHUS_OP_HEADS_SPLIT,  ZETHUS_OP_HEADS_MERGE,
                                             ZETHUS_OP_CONVERT_ROWS};
  ZT_CHECK(capture.kinds == expected);
  ZT_REQUIRE_EQ(capture.descs.size(), expected.size());
  const zethus_op_desc& flash = capture.descs[3];
  ZT_CHECK_EQ(flash.dtype, ZETHUS_DTYPE_BF16);
  ZT_CHECK_EQ(flash.heads, H);
  ZT_CHECK_EQ(flash.head_dim, d);
  ZT_CHECK_EQ(flash.attn_batch, 1);
  ZT_CHECK_EQ(flash.attn_key_rows, T);
  ZT_CHECK(std::abs(flash.scalar - std::numbers::log2e / std::sqrt(static_cast<double>(d))) < 1e-6);
  std::vector<float> got(kCount, 0.0F);
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 4)));
  const double inv = 1.0 / std::sqrt(static_cast<double>(d));
  for (std::uint32_t h = 0; h < H; ++h) {
    for (std::uint32_t t = 0; t < T; ++t) {
      std::vector<double> score(T);
      double mx = -1e300;
      for (std::uint32_t s = 0; s < T; ++s) {
        double acc = 0.0;
        for (std::uint32_t j = 0; j < d; ++j) {
          acc += static_cast<double>(q[(static_cast<std::size_t>(t) * H + h) * d + j]) *
                 static_cast<double>(k[(static_cast<std::size_t>(s) * H + h) * d + j]);
        }
        score[s] = acc * inv;
        mx = std::max(mx, score[s]);
      }
      double sum = 0.0;
      for (double& s : score) sum += (s = std::exp(s - mx));
      for (std::uint32_t j = 0; j < d; ++j) {
        double acc = 0.0;
        for (std::uint32_t s = 0; s < T; ++s) {
          acc += (score[s] / sum) * static_cast<double>(v[(static_cast<std::size_t>(s) * H + h) * d + j]);
        }
        const std::size_t oi = (static_cast<std::size_t>(t) * H + h) * d + j;
        const float want = static_cast<float>(acc * static_cast<double>(krea_gate_multiplier(gate[oi])));
        ZT_CHECK(std::fabs(got[oi] - want) < 2e-2F);
      }
    }
  }
}

ZT_TEST(dit2d_krea, dense_fallback_for_other_head_widths) {
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 2, H = 1, d = 4;
  constexpr std::size_t count = T * H * d;
  std::vector<float> zeros(count, 0.0F), values(count, 1.0F);
  std::fill(values.begin() + H * d, values.end(), 3.0F);
  Result<host::Buffer> q = ctx.allocate(count * 4), k = ctx.allocate(count * 4), v = ctx.allocate(count * 4);
  Result<host::Buffer> gate = ctx.allocate(count * 4), out = ctx.allocate((count + H * d) * 4);
  ZT_REQUIRE_OK(q);
  ZT_REQUIRE_OK(k);
  ZT_REQUIRE_OK(v);
  ZT_REQUIRE_OK(gate);
  ZT_REQUIRE_OK(out);
  auto put = [&](const host::Buffer& b, const std::vector<float>& src) {
    return ctx.upload(b, 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(src.data()), src.size() * 4));
  };
  ZT_REQUIRE_OK(put(q.value(), zeros));
  ZT_REQUIRE_OK(put(k.value(), zeros));
  ZT_REQUIRE_OK(put(v.value(), values));
  ZT_REQUIRE_OK(put(gate.value(), zeros));
  h3::AttentionCall call;
  call.context = &ctx;
  call.tokens = T;
  call.heads = H;
  call.head_dim = d;
  call.activation = DType::F32;
  call.q = &q.value();
  call.k = &k.value();
  call.v = &v.value();
  call.gate = &gate.value();
  call.out = &out.value();
  auto provider = make_krea_attention_provider();
  CaptureOps capture;
  (void)ctx.set_op_gate(&capture);
  const Status attended = provider->attend(call);
  (void)ctx.set_op_gate(nullptr);
  ZT_REQUIRE_OK(attended);
  ZT_CHECK(std::find(capture.kinds.begin(), capture.kinds.end(), ZETHUS_OP_FLASH_ATTN) == capture.kinds.end());
  std::vector<float> got(count);
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 4)));
  // Mean(1,3)=2, followed once by sigmoid(0)=0.5.
  for (const float x : got) ZT_CHECK(std::abs(x - 1.0F) < 1e-6F);
}

ZT_TEST(dit2d_krea, block_runs_finite) {
  const std::vector<Tensor> tensors = fixture_tensors();
  const std::filesystem::path path = write_safetensors(zt::scratch_dir() / "dit2d_krea_block_fixture.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<DitBlock> block = krea2_turbo_block(ctx, file.value(), 0, DType::F32);
  ZT_REQUIRE_OK(block);
  ZT_REQUIRE_EQ(block.value().dims().hidden, kHidden);
  ZT_REQUIRE_EQ(block.value().dims().kv_heads, kKvHeads);

  constexpr std::uint32_t T = 5;
  XVec x(static_cast<std::size_t>(T) * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.05F * (static_cast<float>(i % 7) - 3.0F);
  DitBlockIO io;
  io.src = &x;
  io.tokens = T;
  Result<DitBlockResult> got = block.value().run(io);
  ZT_REQUIRE_OK(got);
  ZT_REQUIRE_EQ(got.value().tokens, T);
  ZT_REQUIRE_EQ(got.value().hidden, kHidden);
  ZT_REQUIRE_EQ(got.value().x.size(), x.size());

  double norm = 0.0;
  bool finite = true;
  for (const float v : got.value().x) {
    if (!std::isfinite(v)) finite = false;
    norm += static_cast<double>(v) * v;
  }
  ZT_CHECK(finite);
  ZT_CHECK(norm > 0.0);
}

ZT_TEST(dit2d_krea, rope_table_uses_32_48_48_axes) {
  constexpr std::uint32_t L = 1, GH = 2, GW = 3;
  Result<std::vector<float>> rope = krea2_rope_table(L, GH, GW);
  ZT_REQUIRE_OK(rope);
  // Token at (L=1 + y=1, x=2 -> index L + 1*3 + 2 = 6): pos = (0, 1, 2), axes = [32, 48, 48] (pairs: 16, 24, 24).
  const std::size_t tok = L + 1 * GW + 2;
  const float* base = rope.value().data() + tok * 64 * 2;
  // Pair 0 (axis 0, pos 0) -> angle 0 -> (1, 0)
  ZT_CHECK(std::fabs(base[0] - 1.0F) < 1e-6F);
  ZT_CHECK(std::fabs(base[1] - 0.0F) < 1e-6F);
  // Pair 16 (start of spatial row axis 1, i=0 -> angle = 1.0) -> (cos(1), sin(1))
  ZT_CHECK(std::fabs(base[16 * 2] - std::cos(1.0F)) < 1e-5F);
  ZT_CHECK(std::fabs(base[16 * 2 + 1] - std::sin(1.0F)) < 1e-5F);
  // Pair 40 (start of spatial col axis 2, i=0 -> angle = 2.0) -> (cos(2), sin(2))
  ZT_CHECK(std::fabs(base[40 * 2] - std::cos(2.0F)) < 1e-5F);
  ZT_CHECK(std::fabs(base[40 * 2 + 1] - std::sin(2.0F)) < 1e-5F);
}

ZT_TEST(dit2d_krea, zero_centered_norm_with_zero_scale_updates_stream) {
  std::vector<Tensor> tensors;
  push_i8(tensors, t("attn.wq"), kHidden, kHidden, 1);
  push_i8(tensors, t("attn.wk"), kKvHeads * kHeadDim, kHidden, 2);
  push_i8(tensors, t("attn.wv"), kKvHeads * kHeadDim, kHidden, 3);
  push_i8(tensors, t("attn.wo"), kHidden, kHidden, 4);
  push_i8(tensors, t("attn.gate"), kHidden, kHidden, 5);
  push_i8(tensors, t("mlp.gate"), kFFN, kHidden, 6);
  push_i8(tensors, t("mlp.up"), kFFN, kHidden, 7);
  push_i8(tensors, t("mlp.down"), kHidden, kFFN, 8);
  auto push_zeros = [&](const std::string& name, std::uint32_t n) {
    std::vector<float> zeros(n, 0.0F);
    tensors.push_back({name, "F32", {n},
                       std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(zeros.data()),
                                                 reinterpret_cast<const std::uint8_t*>(zeros.data()) + zeros.size() * 4)});
  };
  push_zeros(t("attn.qknorm.qnorm.scale"), kHeadDim);
  push_zeros(t("attn.qknorm.knorm.scale"), kHeadDim);
  push_zeros(t("prenorm.scale"), kHidden);
  push_zeros(t("postnorm.scale"), kHidden);

  const std::filesystem::path path = write_safetensors(zt::scratch_dir() / "dit2d_krea_zero_scale.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<DitBlock> block = krea2_turbo_block(ctx, file.value(), 0, DType::F32);
  ZT_REQUIRE_OK(block);

  constexpr std::uint32_t T = 2;
  XVec x(static_cast<std::size_t>(T) * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.05F * (static_cast<float>(i % 7) - 3.0F);
  DitBlockIO io;
  io.src = &x;
  io.tokens = T;
  Result<DitBlockResult> got = block.value().run(io);
  ZT_REQUIRE_OK(got);

  double max_delta = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    max_delta = std::max(max_delta, std::abs(static_cast<double>(got.value().x[i]) - x[i]));
  }
  ZT_CHECK(max_delta > 1e-3);
}

ZT_TEST(dit2d_krea, quanto_and_convrot_sources_set_expected_rotation_group) {
  auto push_quanto = [](std::vector<Tensor>& out, const std::string& stem, std::uint32_t rows, std::uint32_t cols) {
    std::vector<std::int8_t> q(static_cast<std::size_t>(rows) * cols, 1);
    std::vector<std::uint16_t> scale(rows, 0x3C00u);  // 0.0078125-ish / valid finite BF16
    out.push_back({stem + ".weight._data", "I8", {rows, cols},
                   std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(q.data()),
                                             reinterpret_cast<const std::uint8_t*>(q.data()) + q.size())});
    out.push_back({stem + ".weight._scale", "BF16", {rows, 1},
                   std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(scale.data()),
                                             reinterpret_cast<const std::uint8_t*>(scale.data()) + scale.size() * 2)});
  };

  std::vector<Tensor> quanto_tensors;
  push_quanto(quanto_tensors, t("attn.wq"), kHidden, kHidden);
  push_quanto(quanto_tensors, t("attn.wk"), kKvHeads * kHeadDim, kHidden);
  push_quanto(quanto_tensors, t("attn.wv"), kKvHeads * kHeadDim, kHidden);
  push_quanto(quanto_tensors, t("attn.wo"), kHidden, kHidden);
  push_quanto(quanto_tensors, t("attn.gate"), kHidden, kHidden);
  push_quanto(quanto_tensors, t("mlp.gate"), kFFN, kHidden);
  push_quanto(quanto_tensors, t("mlp.up"), kFFN, kHidden);
  push_quanto(quanto_tensors, t("mlp.down"), kHidden, kFFN);
  const std::filesystem::path qpath = write_safetensors(zt::scratch_dir() / "dit2d_krea_quanto_rot.safetensors", quanto_tensors);
  Result<SafetensorsFile> qfile = SafetensorsFile::open(qpath);
  ZT_REQUIRE_OK(qfile);
  auto qsrc = krea_block_source(qfile.value(), kKrea2, 0);
  for (const h3::LinearSlot slot :
       {h3::LinearSlot::Qkv, h3::LinearSlot::Out, h3::LinearSlot::Fc1, h3::LinearSlot::Fc2, h3::LinearSlot::Gate}) {
    Result<ltx25::QuantizedLinear> lin = qsrc->linear_quantized(slot);
    ZT_REQUIRE_OK(lin);
    ZT_CHECK_EQ(lin.value().rotation_group, 0u);
  }

  const std::vector<Tensor> convrot_tensors = fixture_tensors();
  const std::filesystem::path cpath = write_safetensors(zt::scratch_dir() / "dit2d_krea_convrot_rot.safetensors", convrot_tensors);
  Result<SafetensorsFile> cfile = SafetensorsFile::open(cpath);
  ZT_REQUIRE_OK(cfile);
  auto csrc = krea_block_source(cfile.value(), kKrea2, 0);
  for (const h3::LinearSlot slot :
       {h3::LinearSlot::Qkv, h3::LinearSlot::Out, h3::LinearSlot::Fc1, h3::LinearSlot::Fc2, h3::LinearSlot::Gate}) {
    Result<ltx25::QuantizedLinear> lin = csrc->linear_quantized(slot);
    ZT_REQUIRE_OK(lin);
    ZT_CHECK_EQ(lin.value().rotation_group, 256u);
  }
}

// An environment variable of the process for the length of a scope (an empty value removes it): the core reads its diagnostic knobs with
// std::getenv, in this test's own runtime.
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

// The Krea 2 block takes the diagnostic's choice (BlockOptions::VectorUpload::Auto, what K2DiT hands a job without adapters): the variable
// ZETHUS_VECTOR_PACK decides, and the verified separate path is the default. Either way the four vectors hold what the source gives (Krea's
// RMSNorm is zero-centered: a zero scale goes up as a vector of ones), and the block's output is the same bits.
ZT_TEST(dit2d_krea, the_vectors_are_packed_only_when_the_knob_says_so_and_the_output_is_the_same_bits) {
  std::vector<Tensor> tensors;
  push_i8(tensors, t("attn.wq"), kHidden, kHidden, 1);
  push_i8(tensors, t("attn.wk"), kKvHeads * kHeadDim, kHidden, 2);
  push_i8(tensors, t("attn.wv"), kKvHeads * kHeadDim, kHidden, 3);
  push_i8(tensors, t("attn.wo"), kHidden, kHidden, 4);
  push_i8(tensors, t("attn.gate"), kHidden, kHidden, 5);
  push_i8(tensors, t("mlp.gate"), kFFN, kHidden, 6);
  push_i8(tensors, t("mlp.up"), kFFN, kHidden, 7);
  push_i8(tensors, t("mlp.down"), kHidden, kFFN, 8);
  const auto push_zeros = [&](const std::string& name, std::uint32_t n) {
    std::vector<float> zeros(n, 0.0F);
    tensors.push_back({name, "F32", {n},
                       std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(zeros.data()),
                                                 reinterpret_cast<const std::uint8_t*>(zeros.data()) + zeros.size() * 4)});
  };
  push_zeros(t("attn.qknorm.qnorm.scale"), kHeadDim);
  push_zeros(t("attn.qknorm.knorm.scale"), kHeadDim);
  push_zeros(t("prenorm.scale"), kHidden);
  push_zeros(t("postnorm.scale"), kHidden);
  const std::filesystem::path path = write_safetensors(zt::scratch_dir() / "dit2d_krea_packed_vectors.safetensors", tensors);
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);

  constexpr std::uint32_t T = 2;
  XVec x(static_cast<std::size_t>(T) * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.05F * (static_cast<float>(i % 7) - 3.0F);

  struct Run {
    h3::H3Block::VectorStats stats;
    bool views{false};
    std::uint64_t knorm_at{0};
    XVec norm1;  // the pre-norm vector as the device holds it
    XVec out;
  };
  const auto run = [&](h3::BlockOptions::VectorUpload mode) {
    host::Context ctx = mock_context();
    Result<DitBlock> made = krea2_turbo_block(ctx, file.value(), 0, DType::F32, mode);
    ZT_REQUIRE_OK(made);
    Run out;
    out.stats = made.value().vector_stats();
    out.views = made.value().vector_buffer(h3::VectorSlot::Norm1).is_view();
    out.knorm_at = made.value().vector_buffer(h3::VectorSlot::KNorm).base_offset();
    ZT_REQUIRE_OK(ctx.synchronize());
    std::vector<std::byte> norm1(static_cast<std::size_t>(kHidden) * 4);
    ZT_REQUIRE_OK(ctx.download(made.value().vector_buffer(h3::VectorSlot::Norm1), 0, norm1));
    out.norm1.resize(kHidden);
    std::memcpy(out.norm1.data(), norm1.data(), norm1.size());
    DitBlockIO io;
    io.src = &x;
    io.tokens = T;
    Result<DitBlockResult> got = made.value().run(io);
    ZT_REQUIRE_OK(got);
    out.out = std::move(got.value().x);
    return out;
  };

  using VectorUpload = h3::BlockOptions::VectorUpload;
  const Run separate = run(VectorUpload::Separate);
  ZT_CHECK(!separate.views);
  ZT_CHECK_EQ(separate.stats.uploads, std::uint64_t{4});
  ZT_CHECK_EQ(separate.stats.payload_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(separate.stats.pack_buffer_bytes, std::uint64_t{0});
  ZT_REQUIRE_EQ(separate.out.size(), x.size());
  ZT_CHECK(separate.out != x);  // the block did something
  ZT_REQUIRE_EQ(separate.norm1.size(), static_cast<std::size_t>(kHidden));
  for (const float v : separate.norm1) ZT_CHECK(v == 1.0F);  // the zero scale, plus one, in float32

  {
    const ScopedProcessVariable knob("ZETHUS_VECTOR_PACK", "packed");
    const Run packed = run(VectorUpload::Auto);
    ZT_CHECK(packed.views);
    ZT_CHECK_EQ(packed.knorm_at, std::uint64_t{49664});
    ZT_CHECK_EQ(packed.stats.uploads, std::uint64_t{1});
    ZT_CHECK_EQ(packed.stats.payload_bytes, std::uint64_t{50176});
    ZT_CHECK_EQ(packed.stats.pad_bytes, std::uint64_t{0});
    ZT_CHECK_EQ(packed.stats.pack_buffer_bytes, std::uint64_t{50176});
    ZT_CHECK_EQ(packed.stats.staging_allocations, std::uint64_t{1});
    ZT_CHECK(packed.norm1 == separate.norm1);
    ZT_REQUIRE_EQ(packed.out.size(), separate.out.size());
    ZT_CHECK(packed.out == separate.out);  // the same bits
  }
  {
    const ScopedProcessVariable unset("ZETHUS_VECTOR_PACK", "");  // no knob: the verified path
    const Run plain = run(VectorUpload::Auto);
    ZT_CHECK(!plain.views);
    ZT_CHECK_EQ(plain.stats.uploads, std::uint64_t{4});
    ZT_REQUIRE_EQ(plain.out.size(), separate.out.size());
    ZT_CHECK(plain.out == separate.out);
  }
}
