// Device verification of the native 2D DiT lane on the real checkpoints (lease-gated).
// This is the hardware receipt the qualification claims stay build_verified without: a real
// generate - latent, flow-match ladder, full DiT, VAE, PNG - on the HIP plugin, for both families.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/dit2d_pipeline.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;

const std::filesystem::path kRoot(ZETHUS_REPO_ROOT_DIR);

host::Context hip_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void check_png(const std::filesystem::path& path) {
  ZT_REQUIRE(std::filesystem::exists(path));
  std::error_code ec;
  ZT_REQUIRE(std::filesystem::file_size(path, ec) > 1024u);
  ZT_REQUIRE(!ec);
}

}  // namespace

ZT_TEST(dit2d_gpu, qwen21_generates_a_real_png_on_the_device) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  (void)hip_context();  // the lease runner requires a device context; the pipeline makes its own

  core::dit2d::PipelineFiles files;
  files.transformer = kRoot / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = kRoot / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "hip";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out = zt::scratch_dir() / "dit2d_gpu_qwen21.png";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 64;
  job.height = 64;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 4;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.output_file = out;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 64u);
  // The turbo family ships the fixed 8-sigma ladder regardless of the requested steps.
  ZT_CHECK_EQ(res->steps_executed, 8u);
  check_png(out);
}

ZT_TEST(dit2d_gpu, krea_generates_a_real_png_on_the_device) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  (void)hip_context();

  core::dit2d::PipelineFiles files;
  files.transformer = kRoot / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = kRoot / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "hip";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out = zt::scratch_dir() / "dit2d_gpu_krea.png";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  core::dit2d::PipelineJob job;
  job.family = "krea_noct";
  job.width = 64;
  job.height = 64;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 4;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
  job.output_file = out;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 64u);
  check_png(out);
}
