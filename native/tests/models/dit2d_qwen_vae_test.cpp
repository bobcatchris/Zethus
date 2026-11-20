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
