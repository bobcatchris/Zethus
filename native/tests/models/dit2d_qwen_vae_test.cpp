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

ZT_TEST(dit2d_qwen_vae, qwen21_encoder_rejects_nonmultiple_and_wrong_size) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21Vae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<QwenVaeEncoder> encoder = QwenVaeEncoder::create(ctx, file.value());
  ZT_REQUIRE_OK(encoder);
  // 16x16 is not a multiple of 32: the patch grid needs it (the old Wan-16 path takes it).
  std::vector<float> small(16 * 16 * 3, 0.0F);
  Result<std::vector<float>> bad = encoder.value().encode(small, 16, 16);
  ZT_CHECK(!bad);
  std::vector<float> wrong(32 * 32 * 3 - 1, 0.0F);
  Result<std::vector<float>> bad2 = encoder.value().encode(wrong, 32, 32);
  ZT_CHECK(!bad2);
}

// RED-light for the reference-conditioning fix: encode a smooth vertical gradient at 32x32 and
// decode it back through the native decoder. A correct encoder/decoder pair reproduces the
// gradient (bright right edge, dark left edge, near-constant down each column); the wrong
// input patchify scrambles it. Reference: PyTorch AutoencoderKLQwenImage21 encode->decode arm.
ZT_TEST(dit2d_qwen_vae, qwen21_encode_then_decode_reproduces_a_vertical_gradient) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21Vae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<QwenVaeEncoder> encoder = QwenVaeEncoder::create(ctx, file.value());
  ZT_REQUIRE_OK(encoder);
  constexpr std::uint32_t kSide = 32;
  std::vector<float> rgb(static_cast<std::size_t>(kSide) * kSide * 3);
  for (std::uint32_t y = 0; y < kSide; ++y) {
    for (std::uint32_t x = 0; x < kSide; ++x) {
      const float v = static_cast<float>(x) / static_cast<float>(kSide - 1) * 2.0F - 1.0F;
      for (std::size_t c = 0; c < 3; ++c) {
        rgb[(static_cast<std::size_t>(y) * kSide + x) * 3 + c] = v;
      }
    }
  }
  Result<std::vector<float>> latent = encoder.value().encode(rgb, kSide, kSide);
  ZT_REQUIRE_OK(latent);
  ZT_CHECK_EQ(latent.value().size(), std::size_t(2 * 2 * 64));
  bool finite = true;
  for (const float v : latent.value()) {
    if (!std::isfinite(v)) finite = false;
  }
  ZT_CHECK(finite);

  Result<QwenVaeDecoder> decoder = QwenVaeDecoder::create(ctx, file.value(), /*grid_h=*/2, /*grid_w=*/2);
  ZT_REQUIRE_OK(decoder);
  Result<wan22::VaeTensor> out = decoder.value().decode(latent.value());
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().shape.h, std::size_t(32));
  ZT_REQUIRE_EQ(out.value().shape.w, std::size_t(32));
  const std::size_t W = out.value().shape.w, H = out.value().shape.h;
  double left = 0.0, right = 0.0, grad_x = 0.0, grad_y = 0.0;
  std::size_t n_left = 0, n_right = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    const float* plane = out.value().values.data() + c * H * W;
    for (std::size_t y = 2; y + 2 < H; ++y) {
      for (std::size_t x = 2; x + 2 < W; ++x) {
        grad_x += std::fabs(static_cast<double>(plane[y * W + x + 1] - plane[y * W + x]));
        grad_y += std::fabs(static_cast<double>(plane[(y + 1) * W + x] - plane[y * W + x]));
      }
      left += plane[y * W + 1];
      right += plane[y * W + (W - 2)];
      ++n_left;
      ++n_right;
    }
  }
  left /= static_cast<double>(n_left);
  right /= static_cast<double>(n_right);
  // The gradient runs left(-1) to right(+1): mostly horizontal variation, and the right edge
  // is brighter than the left by a wide margin. A transposed patchify fails both.
  ZT_CHECK(grad_x > grad_y * 3.0);
  ZT_CHECK(right - left > 0.8);
  ZT_CHECK(right > 0.3);
  ZT_CHECK(left < -0.3);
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

// The Krea families' 16-channel space: encode a vertical gradient through the Wan-shaped
// encoder and decode it back through the 16ch decoder path. A wrong stage map, patchify or
// normalization scrambles it (the live Krea img2img failure this pins).
ZT_TEST(dit2d_qwen_vae, qwen16_encode_then_decode_reproduces_a_vertical_gradient) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwenVae);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  Result<QwenVaeEncoder16> encoder = QwenVaeEncoder16::create(ctx, file.value());
  ZT_REQUIRE_OK(encoder);
  constexpr std::uint32_t kSide = 64;
  std::vector<float> rgb(static_cast<std::size_t>(kSide) * kSide * 3);
  for (std::uint32_t y = 0; y < kSide; ++y) {
    for (std::uint32_t x = 0; x < kSide; ++x) {
      const float v = static_cast<float>(x) / static_cast<float>(kSide - 1) * 2.0F - 1.0F;
      for (std::size_t c = 0; c < 3; ++c) {
        rgb[(static_cast<std::size_t>(y) * kSide + x) * 3 + c] = v;
      }
    }
  }
  Result<std::vector<float>> latent = encoder.value().encode(rgb, kSide, kSide);
  ZT_REQUIRE_OK(latent);
  ZT_CHECK_EQ(latent.value().size(), std::size_t(4 * 4 * 64));
  bool finite = true;
  double lmax = 0.0;
  for (const float v : latent.value()) {
    if (!std::isfinite(v)) finite = false;
    else if (std::fabs(v) > lmax) lmax = std::fabs(v);
  }
  ZT_CHECK(finite);
  // Normalized latents sit near unit scale. The Wan encoder applies qwen_scale internally;
  // applying it again here (the bug this pins) shrinks every channel by ~1/std and shifts
  // means - a smooth gradient's latent max stays O(1), not O(0.1).
  ZT_CHECK(lmax > 0.3);

  Result<QwenVaeDecoder> decoder = QwenVaeDecoder::create(ctx, file.value(), /*grid_h=*/4, /*grid_w=*/4);
  ZT_REQUIRE_OK(decoder);
  Result<wan22::VaeTensor> out = decoder.value().decode(latent.value());
  ZT_REQUIRE_OK(out);
  ZT_REQUIRE_EQ(out.value().shape.h, std::size_t(64));
  ZT_REQUIRE_EQ(out.value().shape.w, std::size_t(64));
  const std::size_t W = out.value().shape.w, H = out.value().shape.h;
  double left = 0.0, right = 0.0, grad_x = 0.0, grad_y = 0.0;
  std::size_t n = 0;
  for (std::size_t c = 0; c < 3; ++c) {
    const float* plane = out.value().values.data() + c * H * W;
    for (std::size_t y = 2; y + 2 < H; ++y) {
      for (std::size_t x = 2; x + 2 < W; ++x) {
        grad_x += std::fabs(static_cast<double>(plane[y * W + x + 1] - plane[y * W + x]));
        grad_y += std::fabs(static_cast<double>(plane[(y + 1) * W + x] - plane[y * W + x]));
      }
      left += plane[y * W + 1];
      right += plane[y * W + (W - 2)];
      ++n;
    }
  }
  left /= static_cast<double>(n);
  right /= static_cast<double>(n);
  // The 16ch VAE compresses x8 (64px -> 8px latent), so the roundtrip is noisier than the
  // 64ch path's: orientation is pinned by the level checks below (a transpose inverts them),
  // and the gradient ratio only needs to dominate, not triple.
  ZT_CHECK(grad_x > grad_y * 1.8);
  ZT_CHECK(right - left > 0.8);
  ZT_CHECK(right > 0.3);
  ZT_CHECK(left < -0.3);
}
