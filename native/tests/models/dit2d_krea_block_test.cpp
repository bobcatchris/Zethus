// Stage B2: the native Krea 2 block, smoke test (docs/NATIVE_DIT2D_PLAN.md).
//
// Builds the block from a synthetic fixture with the real Krea 2 shapes (docs/native_dit2d_tensor_map.md:
// 28 blocks, hidden 6144, 48 heads, 12 KV heads of 128, ffn 16384) and runs one forward on the
// mock backend: the output must be shaped, finite and non-zero. (The attention gate and the
// GQA expansion are documented, not numerically verified, this turn - there is no golden for
// the gate product yet; the H3Block machinery the block runs on is the Qwen21 smoke test's.)
#include <cmath>
#include <cstdint>
#include <cstring>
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
  // Full (unmasked) dense attention plus the per-channel sigmoid gate, pinned on the F32 mock.
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 5, H = 3, d = 4;
  constexpr std::size_t kInner = H * d, kCount = T * kInner;
  std::vector<float> q(kCount), k(kCount), v(kCount), gate(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    q[i] = static_cast<float>((i % 11) - 5) * 0.11F;
    k[i] = static_cast<float>((i % 7) - 3) * 0.13F;
    v[i] = static_cast<float>((i % 5) - 2) * 0.17F;
    gate[i] = static_cast<float>((i % 9) - 4) * 0.19F;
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
  ZT_REQUIRE_OK(provider->attend(call));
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
        ZT_CHECK(std::fabs(got[oi] - want) < 2e-4F);
      }
    }
  }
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
  DitBlockIO io{&x, T};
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
