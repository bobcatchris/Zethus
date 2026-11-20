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
