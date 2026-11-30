// Stage B3-D: the native Qwen-Image-2.1 VAE decoder smoke test (docs/NATIVE_DIT2D_PLAN.md).
//
// Loads the real 242 MB BF16 checkpoint (qwen_vae.safetensors) into the native Wan VAE decoder
// weights and decodes one 2x2 DiT latent grid on the mock backend. Shape/finite/wiring test, not
// a golden: no worker, no fabricated image.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/dit2d_qwen_vae.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;

const std::filesystem::path kQwenVae =
    std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
const std::filesystem::path kQwen21Vae =
    std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "qwen_2_1" / "qwen_image_21_vae.safetensors";

struct MockDevice {
  MockDevice() {
#ifdef _WIN32
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "6144");
#else
    (void)setenv("ZETHUS_MOCK_MEMORY_MB", "6144", 1);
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

ZT_TEST(dit2d_qwen_vae, loads_the_real_checkpoint_into_the_wan_decoder) {
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwenVae);
  ZT_REQUIRE_OK(file);
  Result<wan22::VaeDecoderWeights> w = load_qwen_vae_decoder(file.value());
  ZT_REQUIRE_OK(w);
  ZT_CHECK_EQ(w.value().latent.in_channels, 16u);
  ZT_CHECK_EQ(w.value().latent.out_channels, 16u);
  ZT_CHECK_EQ(w.value().input.out_channels, 384u);
  ZT_CHECK_EQ(w.value().head.out_channels, 3u);
  ZT_CHECK_EQ(w.value().stages.size(), std::size_t(4));
  for (const auto& stage : w.value().stages) ZT_CHECK_EQ(stage.residuals.size(), std::size_t(3));
}

ZT_TEST(dit2d_qwen_vae, decodes_a_finite_image_on_the_mock_backend) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwenVae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<QwenVaeDecoder> decoder = QwenVaeDecoder::create(ctx, file.value(), /*grid_h=*/2, /*grid_w=*/2);
  ZT_REQUIRE_OK(decoder);

  std::vector<float> latent(4 * 64);
  for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.02F * (static_cast<float>(i % 7) - 3.0F);
  Result<wan22::VaeTensor> out = decoder.value().decode(latent);
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().shape.c, std::size_t(3));
  ZT_REQUIRE_EQ(out.value().shape.t, std::size_t(1));
  ZT_REQUIRE_EQ(out.value().shape.h, std::size_t(32));
  ZT_REQUIRE_EQ(out.value().shape.w, std::size_t(32));
  ZT_REQUIRE_EQ(out.value().values.size(), std::size_t(3 * 1 * 32 * 32));
  double norm = 0.0;
  bool finite = true;
  for (const float v : out.value().values) {
    if (!std::isfinite(v)) finite = false;
    norm += static_cast<double>(v) * v;
  }
  ZT_CHECK(finite);
  ZT_CHECK(norm > 0.0);
}

ZT_TEST(dit2d_qwen_vae, vertical_latent_stripes_stay_vertical_after_unpatchify) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwenVae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  constexpr std::uint32_t kGh = 2, kGw = 2;
  Result<QwenVaeDecoder> decoder = QwenVaeDecoder::create(ctx, file.value(), kGh, kGw);
  ZT_REQUIRE_OK(decoder);

  // Build pure vertical latent stripes in the Krea2 patch layout: [h*w, c*ph*pw] where first=ph, second=pw.
  // Each channel takes +1.0 on even latent columns (second == 0) and -1.0 on odd columns (second == 1),
  // invariant across rows (first). Swapping first/second turns vertical stripes into horizontal ones.
  std::vector<float> latent(static_cast<std::size_t>(kGh) * kGw * 64, 0.0F);
  for (std::uint32_t y = 0; y < kGh; ++y) {
    for (std::uint32_t x = 0; x < kGw; ++x) {
      float* patch = latent.data() + (static_cast<std::size_t>(y) * kGw + x) * 64;
      for (std::size_t c = 0; c < 16; ++c) {
        for (std::size_t ph = 0; ph < 2; ++ph) {
          for (std::size_t pw = 0; pw < 2; ++pw) {
            patch[c * 4 + ph * 2 + pw] = (pw == 0) ? 1.5F : -1.5F;
          }
        }
      }
    }
  }

  Result<wan22::VaeTensor> out = decoder.value().decode(latent);
  ZT_REQUIRE_OK(out);
  const std::size_t H = out.value().shape.h;
  const std::size_t W = out.value().shape.w;
  ZT_REQUIRE_EQ(H, std::size_t(32));
  ZT_REQUIRE_EQ(W, std::size_t(32));

  double horiz_grad = 0.0;
  double vert_grad = 0.0;
  for (std::size_t c = 0; c < out.value().shape.c; ++c) {
    const float* plane = out.value().values.data() + c * H * W;
    for (std::size_t y = 4; y + 5 < H; ++y) {
      for (std::size_t x = 4; x + 5 < W; ++x) {
        const double dx = plane[y * W + (x + 1)] - plane[y * W + x];
        const double dy = plane[(y + 1) * W + x] - plane[y * W + x];
        horiz_grad += dx * dx;
        vert_grad += dy * dy;
      }
    }
  }
  ZT_CHECK(horiz_grad > vert_grad * 4.0);
}

ZT_TEST(dit2d_qwen_vae, decodes_qwen21_64_channel_vae_matching_reference) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21Vae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<QwenVaeDecoder> decoder = QwenVaeDecoder::create(ctx, file.value(), /*grid_h=*/1, /*grid_w=*/1);
  ZT_REQUIRE_OK(decoder);

  std::vector<float> latent(64);
  for (std::size_t i = 0; i < 64; ++i) latent[i] = 0.02F * (static_cast<float>(i % 7) - 3.0F);
  Result<wan22::VaeTensor> out = decoder.value().decode(latent);
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().shape.c, std::size_t(3));
  ZT_REQUIRE_EQ(out.value().shape.t, std::size_t(1));
  ZT_REQUIRE_EQ(out.value().shape.h, std::size_t(16));
  ZT_REQUIRE_EQ(out.value().shape.w, std::size_t(16));
  ZT_REQUIRE_EQ(out.value().values.size(), std::size_t(3 * 1 * 16 * 16));

  // Pinned against PyTorch AutoencoderKLQwenImage21 on the same 1x1 latent input.
  constexpr std::size_t kPixels = 16 * 16;
  const std::size_t pts[4] = {0 * 16 + 0, 0 * 16 + 15, 8 * 16 + 8, 15 * 16 + 15};
  const float want_r[4] = {0.058668F, 0.00099F, -0.034759F, 0.077037F};
  const float want_g[4] = {0.00444F, 0.028016F, 0.218584F, -0.043341F};
  const float want_b[4] = {-0.215201F, -0.163413F, -0.300266F, -0.09198F};
  for (int i = 0; i < 4; ++i) {
    ZT_CHECK(std::fabs(out.value().values[0 * kPixels + pts[i]] - want_r[i]) < 5e-4F);
    ZT_CHECK(std::fabs(out.value().values[1 * kPixels + pts[i]] - want_g[i]) < 5e-4F);
    ZT_CHECK(std::fabs(out.value().values[2 * kPixels + pts[i]] - want_b[i]) < 5e-4F);
  }
}
