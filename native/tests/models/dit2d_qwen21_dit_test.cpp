// Stage B3-C: the native Qwen-Image-2.1 DiT forward smoke test (docs/NATIVE_DIT2D_PLAN.md).
//
// The rope table and the mean-centred LayerNorm are pinned by host cases that need no checkpoint.
// The forward itself builds Qwen21DiT from the real turbo checkpoint (one of its 32 blocks, since
// the mock is a host-sized pretend device) and checks the velocity is shaped, finite and non-zero.
// This is a wiring/shape test, not a numerical golden: no worker and no fabricated output.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/dit2d_qwen21_block.hpp"
#include "zethus/core/dit2d_qwen21_dit.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;

const std::filesystem::path kQwen21Checkpoint =
    std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";

struct MockDevice {
  MockDevice() {
#ifdef _WIN32
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "8192");
#else
    (void)setenv("ZETHUS_MOCK_MEMORY_MB", "8192", 1);
#endif
  }
};

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

ZT_TEST(dit2d_qwen21_dit, rope_layout_rotates_adjacent_channels_on_the_device_path) {
  // The two H3Block rope conventions differ only in the swap matrix and where the expanded cos/sin
  // are written. This pins the interleaved one Qwen21 needs, without a checkpoint or a device.
  h3::BlockDims dims;
  dims.hidden = 8;
  dims.heads = 2;
  dims.head_dim = 4;
  dims.rope_pairs = 2;
  const float cos[2] = {0.8F, 0.6F}, sin[2] = {0.6F, 0.8F};
  Result<h3::RopeLayout> half = h3::build_rope_layout(dims, 1, cos, sin, h3::RopeMode::SplitHalf);
  Result<h3::RopeLayout> inter = h3::build_rope_layout(dims, 1, cos, sin, h3::RopeMode::Interleaved);
  ZT_REQUIRE_OK(half);
  ZT_REQUIRE_OK(inter);
  const std::size_t d = 4;
  // Split-half: channel 0 <-> 2, channel 1 <-> 3.
  ZT_CHECK(half->swap[2 * d + 0] == -1.0F);
  ZT_CHECK(half->swap[0 * d + 2] == 1.0F);
  ZT_CHECK(half->swap[3 * d + 1] == -1.0F);
  // Interleaved: channel 0 <-> 1, channel 2 <-> 3.
  ZT_CHECK(inter->swap[1 * d + 0] == -1.0F);
  ZT_CHECK(inter->swap[0 * d + 1] == 1.0F);
  ZT_CHECK(inter->swap[3 * d + 2] == -1.0F);
  ZT_CHECK(inter->swap[2 * d + 3] == 1.0F);
  ZT_CHECK(half->swap[1 * d + 0] == 0.0F);
  // Every head of token 0 sees the same per-pair angles, written to both members of the pair.
  for (std::size_t h = 0; h < 2; ++h) {
    const std::size_t base = h * d;
    ZT_CHECK(inter->cos_ext[base + 0] == 0.8F);
    ZT_CHECK(inter->cos_ext[base + 1] == 0.8F);
    ZT_CHECK(inter->cos_ext[base + 2] == 0.6F);
    ZT_CHECK(inter->cos_ext[base + 3] == 0.6F);
    ZT_CHECK(inter->sin_ext[base + 0] == 0.6F);
    ZT_CHECK(inter->sin_ext[base + 1] == 0.6F);
  }
  // The three operations H3Block queues with these tables must be the worker's complex product:
  // y = x * cos_ext + (x * swap) * sin_ext, for every channel of every head.
  const float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (std::size_t c = 0; c < 8; ++c) {
    double partner = 0.0;
    for (std::size_t k = 0; k < 4; ++k) partner += x[c / 4 * 4 + k] * inter->swap[k * 4 + c % 4];
    const float got = static_cast<float>(x[c] * inter->cos_ext[c] + partner * inter->sin_ext[c]);
    const std::size_t p = (c % 4) / 2;
    const std::size_t a = c % 4 == 2 * p ? c : c - 1;
    const float re = x[a], im = x[a + 1];
    const float want = (c % 2 == 0) ? re * cos[p] - im * sin[p] : re * sin[p] + im * cos[p];
    ZT_CHECK(std::fabs(got - want) < 1e-5F);
  }
}

ZT_TEST(dit2d_qwen21_dit, rope_table_is_interleaved_and_centered) {
  constexpr std::uint32_t L = 3, H = 2, W = 2, T = L + H * W, kPairs = 64;
  Result<std::vector<float>> rope = qwen21_rope_table(L, H, W);
  ZT_REQUIRE_OK(rope);
  ZT_REQUIRE_EQ(rope.value().size(), static_cast<std::size_t>(T) * kPairs * 2);
  // Token 0's three axis indices are all 0: every pair is (cos 0, sin 0) = (1, 0).
  for (std::uint32_t p = 0; p < kPairs; ++p) {
    ZT_CHECK(std::fabs(rope.value()[p * 2] - 1.0F) < 1e-6F);
    ZT_CHECK(std::fabs(rope.value()[p * 2 + 1]) < 1e-6F);
  }
  // The image block starts at frame index L; its height and width indices are the centred grid
  // -1, 0, so the first image token's first-axis angle is L times the axis-0 base frequency.
  const double base = 1.0;  // axis 0's first frequency is 1 / theta^0
  const double expected = std::cos(static_cast<double>(L) * base);
  ZT_CHECK(std::fabs(rope.value()[static_cast<std::size_t>(L) * kPairs * 2] - static_cast<float>(expected)) < 1e-5F);
  // No NaN/infs anywhere in the table (negative indices are wrapped, not left as -1).
  for (const float v : rope.value()) ZT_CHECK(std::isfinite(v));
}

ZT_TEST(dit2d_qwen21_dit, norm_is_mean_centred_and_modulated_per_segment) {
  const MockDevice device;
  host::Context ctx = mock_context();
  constexpr std::uint32_t D = 8, Rows = 4, Chunks = 6;
  const float x[Rows * D] = {
      1, 2, 3, 4, 5, 6, 7, 100,  // a row where the mean and the RMS differ a lot
      2, 1, 4, 3, 6, 5, 8, 90,
      9, 9, 9, 9, 9, 9, 9, 9,    // a constant row: the centred norm must be 0
      1, 1, 1, 1, 1, 1, 1, 2,
  };
  // Two segments, rows 1 (prefix) and 0 (target), with distinct scale/shift chunks.
  const h3::Segment segments[2] = {{0, 2, 1}, {2, 2, 0}};
  std::vector<float> modulation(2 * Chunks * D, 0.0F);
  for (std::uint32_t j = 0; j < D; ++j) {
    modulation[(1 * Chunks + 1) * D + j] = 0.5F;  // prefix scale
    modulation[(1 * Chunks + 0) * D + j] = 0.1F;  // prefix shift
    modulation[(0 * Chunks + 1) * D + j] = -0.25F;  // target scale
    modulation[(0 * Chunks + 4) * D + j] = 0.3F;   // target MLP scale (unused here)
  }
  Result<host::Buffer> src = ctx.allocate(Rows * D * 4);
  Result<host::Buffer> dst = ctx.allocate(Rows * D * 4);
  ZT_REQUIRE_OK(src);
  ZT_REQUIRE_OK(dst);
  ZT_REQUIRE_OK(ctx.upload(src.value(), 0,
                           std::span<const std::byte>(reinterpret_cast<const std::byte*>(x), sizeof(x))));
  h3::NormCall call;
  call.context = &ctx;
  call.activation = DType::F32;
  call.tokens = Rows;
  call.hidden = D;
  call.src = &src.value();
  call.dst = &dst.value();
  call.modulation = std::span<const float>(modulation);
  call.segments = std::span<const h3::Segment>(segments, 2);
  call.scale_chunk = 1;
  call.shift_chunk = 0;
  call.eps = 1e-6F;
  Qwen21NormProvider provider;
  ZT_REQUIRE_OK(provider.modulate(call));

  float out[Rows * D] = {};
  ZT_REQUIRE_OK(ctx.download(dst.value(), 0,
                             std::span<std::byte>(reinterpret_cast<std::byte*>(out), sizeof(out))));
  for (std::uint32_t r = 0; r < Rows; ++r) {
    const float* row = x + r * D;
    double sum = 0.0, squares = 0.0;
    for (std::uint32_t j = 0; j < D; ++j) sum += row[j];
    const double mean = sum / D;
    for (std::uint32_t j = 0; j < D; ++j) {
      const double d = row[j] - mean;
      squares += d * d;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(squares / D + 1e-6));
    const float scale = r < 2 ? 0.5F : -0.25F;
    const float shift = r < 2 ? 0.1F : 0.0F;
    for (std::uint32_t j = 0; j < D; ++j) {
      const float want = static_cast<float>(row[j] - mean) * inv * (1.0F + scale) + shift;
      ZT_CHECK(std::fabs(out[r * D + j] - want) < 2e-5F);
    }
  }
}

ZT_TEST(dit2d_qwen21_dit, target_attention_matches_a_float64_reference) {
  // The target half of the joint attention now runs entirely on the device (batched GEMM scores,
  // softmax, GEMM values, heads merge). Pin it against the definition on a tiny F32 case; the
  // causal prefix is checked separately by the worker-derived layout above.
  const MockDevice device;
  host::Context ctx = mock_context();
  constexpr std::uint32_t T = 6, H = 2, d = 4, kPrefix = 2;
  constexpr std::size_t kInner = H * d, kCount = T * kInner;
  std::vector<float> q(kCount), k(kCount), v(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    q[i] = static_cast<float>((i % 11) - 5) * 0.13F;
    k[i] = static_cast<float>((i % 7) - 3) * 0.17F;
    v[i] = static_cast<float>((i % 5) - 2) * 0.23F;
  }
  Result<host::Buffer> qb = ctx.allocate(kCount * 4), kb = ctx.allocate(kCount * 4), vb = ctx.allocate(kCount * 4);
  Result<host::Buffer> out = ctx.allocate((static_cast<std::size_t>(T) + 1) * kInner * 4);
  ZT_REQUIRE_OK(qb);
  ZT_REQUIRE_OK(kb);
  ZT_REQUIRE_OK(vb);
  ZT_REQUIRE_OK(out);
  auto put = [&](const host::Buffer& b, const std::vector<float>& src) {
    return ctx.upload(b, 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(src.data()), src.size() * 4));
  };
  ZT_REQUIRE_OK(put(qb.value(), q));
  ZT_REQUIRE_OK(put(kb.value(), k));
  ZT_REQUIRE_OK(put(vb.value(), v));
  h3::AttentionCall call;
  call.context = &ctx;
  call.tokens = T;
  call.heads = H;
  call.head_dim = d;
  call.activation = DType::F32;
  call.q = &qb.value();
  call.k = &kb.value();
  call.v = &vb.value();
  call.out = &out.value();
  Qwen21AttentionState state;
  state.prefix = kPrefix;
  state.tokens = T;
  auto provider = make_qwen21_attention_provider(state);
  ZT_REQUIRE(provider != nullptr);
  ZT_REQUIRE_OK(provider->attend(call));

  std::vector<float> got(kCount, 0.0F);
  ZT_REQUIRE_OK(ctx.download(out.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(got.data()), got.size() * 4)));
  const double inv = 1.0 / std::sqrt(static_cast<double>(d));
  for (std::uint32_t t = 0; t < T; ++t) {
    const std::uint32_t keys = t < kPrefix ? t + 1 : T;
    for (std::uint32_t h = 0; h < H; ++h) {
      std::vector<double> score(keys);
      double mx = -1e300;
      for (std::uint32_t s = 0; s < keys; ++s) {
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
        for (std::uint32_t s = 0; s < keys; ++s) {
          acc += (score[s] / sum) * static_cast<double>(v[(static_cast<std::size_t>(s) * H + h) * d + j]);
        }
        ZT_CHECK(std::fabs(got[(static_cast<std::size_t>(t) * H + h) * d + j] - static_cast<float>(acc)) < 2e-4F);
      }
    }
  }
}

ZT_TEST(dit2d_qwen21_dit, run_finite_on_the_mock_backend) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<Qwen21DiT> dit = Qwen21DiT::create(ctx, file.value(), /*block_count=*/1);
  ZT_REQUIRE_OK(dit);
  ZT_REQUIRE_EQ(dit.value().block_count(), 1u);

  constexpr std::uint32_t T = 4, L = 3;
  std::vector<float> latent(static_cast<std::size_t>(T) * 64, 0.01F);
  std::vector<float> text(static_cast<std::size_t>(L) * 4096, 0.01F);
  Result<std::vector<float>> out = dit.value().run(latent, text, /*height=*/2, /*width=*/2, /*t=*/0.5);
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().size(), static_cast<std::size_t>(T) * 64);
  double norm = 0.0;
  bool finite = true;
  for (const float v : out.value()) {
    if (!std::isfinite(v)) finite = false;
    norm += static_cast<double>(v) * v;
  }
  ZT_CHECK(finite);
  ZT_CHECK(norm > 0.0);
}

ZT_TEST(dit2d_qwen21_dit, run_twice_with_streaming_blocks_matches_fresh_model) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21Checkpoint);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();

  constexpr std::uint32_t T = 4, L = 3;
  std::vector<float> latent1(static_cast<std::size_t>(T) * 64, 0.01F);
  std::vector<float> latent2(static_cast<std::size_t>(T) * 64);
  for (std::size_t i = 0; i < latent2.size(); ++i) latent2[i] = 0.02F * (static_cast<float>(i % 5) - 2.0F);
  std::vector<float> text(static_cast<std::size_t>(L) * 4096, 0.01F);

  std::vector<float> got_reused;
  {
    Result<Qwen21DiT> dit = Qwen21DiT::create(ctx, file.value(), /*block_count=*/2);
    ZT_REQUIRE_OK(dit);
    ZT_REQUIRE_OK(dit.value().run(latent1, text, /*height=*/2, /*width=*/2, /*t=*/0.8));
    Result<std::vector<float>> out2 = dit.value().run(latent2, text, /*height=*/2, /*width=*/2, /*t=*/0.4);
    ZT_REQUIRE_OK(out2);
    got_reused = std::move(out2).value();
  }

  Result<Qwen21DiT> fresh = Qwen21DiT::create(ctx, file.value(), /*block_count=*/2);
  ZT_REQUIRE_OK(fresh);
  Result<std::vector<float>> expected = fresh.value().run(latent2, text, /*height=*/2, /*width=*/2, /*t=*/0.4);
  ZT_REQUIRE_OK(expected);

  ZT_REQUIRE_EQ(got_reused.size(), expected.value().size());
  double max_diff = 0.0;
  for (std::size_t i = 0; i < got_reused.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(static_cast<double>(got_reused[i]) - expected.value()[i]));
  }
  ZT_CHECK(max_diff < 1e-4);
}
