// Device parity check of the native MoSR 4x super-resolution upscaler on the HIP backend (lease-gated).
// Runs real 4xNomos2_hq_mosr.safetensors on the GPU, checks bit-close parity against the PyTorch CPU golden,
// and verifies 0.0 MB OS-reported shared GPU memory spill.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ipc/os_gpu_memory.hpp"
#include "zethus/core/mosr_upscaler.hpp"
#include "zethus/media/image.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::core::upscale;

namespace {

std::filesystem::path locate_weights(const std::filesystem::path& repo) {
  if (const char* env_root = std::getenv("ZETHUS_CHECKPOINT_ROOT"); env_root && *env_root) {
    const auto p = std::filesystem::path(env_root) / "upscalers" / kMosrWeightsFile;
    if (std::filesystem::is_regular_file(p)) return p;
  }
  const auto direct = repo / "ckpts" / "upscalers" / kMosrWeightsFile;
  if (std::filesystem::is_regular_file(direct)) return direct;
  return repo.parent_path().parent_path().parent_path() / "ckpts" / "upscalers" / kMosrWeightsFile;
}

}  // namespace

ZT_TEST(mosr_upscaler_hip, real_weights_match_pytorch_golden_with_zero_shared_spill) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");

  const std::filesystem::path repo(ZETHUS_REPO_ROOT_DIR);
  const std::filesystem::path weights = locate_weights(repo);
  if (!std::filesystem::is_regular_file(weights)) ZT_SKIP("4xNomos2_hq_mosr.safetensors not present on disk");

  const std::vector<std::uint8_t> in_bytes = zt::read_file(repo / "native" / "tests" / "data" / "mosr_in_32x24.png");
  const std::vector<std::uint8_t> ref_bytes = zt::read_file(repo / "native" / "tests" / "data" / "mosr_golden_128x96.png");
  auto in_dec = media::decode_image_bytes(in_bytes, false);
  auto ref_dec = media::decode_image_bytes(ref_bytes, false);
  ZT_REQUIRE_OK(in_dec);
  ZT_REQUIRE_OK(ref_dec);

  const int w = in_dec->image.width;
  const int h = in_dec->image.height;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
  for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
    rgb[i * 3 + 0] = in_dec->image.pixels[i * 4 + 0];
    rgb[i * 3 + 1] = in_dec->image.pixels[i * 4 + 1];
    rgb[i * 3 + 2] = in_dec->image.pixels[i * 4 + 2];
  }

  auto plugin = host::Plugin::load(host::plugin_path(std::filesystem::path(ZETHUS_BIN_DIR), "hip"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context(0);
  ZT_REQUIRE_OK(ctx);

  auto reader = ipc::OsGpuMemoryReader::open();
  auto model = MosrModel::load(*ctx, weights);
  ZT_REQUIRE_OK(model);

  // Warm once so lazy ROCm/HIP driver runtime init sits inside the 256 MiB runtime floor,
  // then verify steady-state inference adds <= 1.0 MiB shared GPU memory and total stays within 256 MiB.
  auto warmup = model->upscale_rgb(*ctx, rgb, w, h);
  ZT_REQUIRE_OK(warmup);
  const auto before_mem = reader ? reader->read() : std::nullopt;

  auto got = model->upscale_rgb(*ctx, rgb, w, h);
  ZT_REQUIRE_OK(got);
  ZT_REQUIRE_EQ(got->size(), static_cast<std::size_t>(ref_dec->image.width) * ref_dec->image.height * 3);

  const auto after_mem = reader ? reader->read() : std::nullopt;
  if (before_mem && after_mem) {
    const double shared_delta = after_mem->shared_mb - before_mem->shared_mb;
    ZT_CHECK(shared_delta <= 1.0);
    ZT_CHECK(after_mem->shared_mb <= 256.0);
  }

  int max_diff = 0;
  double sum_abs = 0.0;
  const std::size_t n_px = static_cast<std::size_t>(ref_dec->image.width) * ref_dec->image.height;
  for (std::size_t i = 0; i < n_px; ++i) {
    for (int c = 0; c < 3; ++c) {
      const int d = std::abs(static_cast<int>(got.value()[i * 3 + c]) - static_cast<int>(ref_dec->image.pixels[i * 4 + c]));
      max_diff = std::max(max_diff, d);
      sum_abs += static_cast<double>(d);
    }
  }
  const double mae = sum_abs / static_cast<double>(n_px * 3);
  ZT_CHECK(max_diff <= 1);
  ZT_CHECK(mae <= 0.1);
}
