// Device verification of the native 2D DiT lane on the real checkpoints (lease-gated).
// This is the hardware receipt the qualification claims stay build_verified without: a real
// generate - latent, flow-match ladder, full DiT, VAE, PNG - on the HIP plugin, for both families.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "adapter_fixture.hpp"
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

void run_family(const char* transformer, std::uint32_t text_width, const char* family,
                const char* name) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family(family);
  ZT_REQUIRE(spec != nullptr);
  (void)hip_context();  // one device context for the lease runner; the pipeline makes its own

  core::dit2d::PipelineFiles files;
  files.transformer = kRoot / transformer;
  files.vae = kRoot / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "hip";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out = zt::scratch_dir() / (std::string("dit2d_gpu_") + name + ".png");
  std::error_code ec;
  std::filesystem::remove(out, ec);
  core::dit2d::PipelineJob job;
  job.family = family;
  job.width = 64;
  job.height = 64;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 4;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * text_width, 0.01F);
  job.output_file = out;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 64u);
  check_png(out);
}

}  // namespace

ZT_TEST(dit2d_gpu, qwen21_turbo_generates_a_real_png_on_the_device) {
  run_family("ckpts/qwen_2_1/qwen-image-2.1-turbo-int8-convrot.safetensors", 4096, "qwen21_turbo", "qwen21_turbo");
}
ZT_TEST(dit2d_gpu, qwen21_base_generates_a_real_png_on_the_device) {
  run_family("ckpts/qwen_2_1/qwen_image_21_7B_int8_convrot.safetensors", 4096, "qwen21_base", "qwen21_base");
}
ZT_TEST(dit2d_gpu, qwen21_noctq_generates_a_real_png_on_the_device) {
  run_family("ckpts/qwen_2_1/NoctQ_V4_int8_convrot.safetensors", 4096, "qwen21_noctq", "qwen21_noctq");
}
ZT_TEST(dit2d_gpu, krea_noct_generates_a_real_png_on_the_device) {
  run_family("ckpts/krea/KreaNoct_V4_int8_convrot.safetensors", 12 * 2560, "krea_noct", "krea_noct");
}
ZT_TEST(dit2d_gpu, krea2_turbo_generates_a_real_png_on_the_device) {
  run_family("ckpts/krea/Krea2Turbo_quanto_bf16_int8.safetensors", 12 * 2560, "krea2_turbo", "krea2_turbo");
}
ZT_TEST(dit2d_gpu, krea2_raw_generates_a_real_png_on_the_device) {
  run_family("ckpts/krea/Krea2Raw_quanto_bf16_int8.safetensors", 12 * 2560, "krea2_raw", "krea2_raw");
}

ZT_TEST(dit2d_gpu, qwen21_encodes_a_real_prompt_on_the_device) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  (void)hip_context();

  core::dit2d::PipelineFiles files;
  files.transformer = kRoot / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = kRoot / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.text_encoder = kRoot / "ckpts" / "encoders" / "Qwen3-VL-8B-Instruct" / "Qwen3-VL-8B-Instruct_bf16.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "hip";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out = zt::scratch_dir() / "dit2d_gpu_qwen21_prompt.png";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 64;
  job.height = 64;
  job.steps = 2;
  job.seed = 7;
  // Token ids of a short prompt (the gateway normally tokenises; here we pin a fixed sequence).
  job.token_ids = {151644, 872, 151645};
  job.output_file = out;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  check_png(out);
}

ZT_TEST(dit2d_gpu, qwen21_production_geometry_with_cfg_and_lora) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  (void)hip_context();

  core::dit2d::PipelineFiles files;
  files.transformer = kRoot / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = kRoot / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.checkpoint_root = kRoot / "ckpts" / "qwen_2_1";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "hip";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  // A fixed synthetic PEFT adapter on a fused slot (to_q) and a one-to-one slot (img_mlp.out).
  // Built in host memory and written under the scratch dir; the pipeline opens it by path.
  const std::filesystem::path lora = zt::scratch_dir() / "dit2d_gpu_lora.safetensors";
  {
    const auto putf = [](std::vector<std::uint8_t>& b, std::size_t i, float v) {
      std::memcpy(b.data() + i * 4, &v, 4);
    };
    zt::adapter_fixture::Tensor a1{"transformer_blocks.0.attn.to_q.lora_A.weight", "F32", {2, 4096},
                                   std::vector<std::uint8_t>(2 * 4096 * 4)};
    zt::adapter_fixture::Tensor b1{"transformer_blocks.0.attn.to_q.lora_B.weight", "F32", {4096, 2},
                                   std::vector<std::uint8_t>(4096 * 2 * 4)};
    zt::adapter_fixture::Tensor a2{"transformer_blocks.0.img_mlp.out.lora_A.weight", "F32", {2, 12288},
                                   std::vector<std::uint8_t>(2 * 12288 * 4)};
    zt::adapter_fixture::Tensor b2{"transformer_blocks.0.img_mlp.out.lora_B.weight", "F32", {4096, 2},
                                   std::vector<std::uint8_t>(4096 * 2 * 4)};
    for (std::size_t i = 0; i < a1.bytes.size() / 4; ++i) putf(a1.bytes, i, 0.01F * static_cast<float>((i % 11) - 5));
    for (std::size_t i = 0; i < b1.bytes.size() / 4; ++i) putf(b1.bytes, i, 0.01F * static_cast<float>((i % 7) - 3));
    for (std::size_t i = 0; i < a2.bytes.size() / 4; ++i) putf(a2.bytes, i, 0.01F * static_cast<float>((i % 13) - 6));
    for (std::size_t i = 0; i < b2.bytes.size() / 4; ++i) putf(b2.bytes, i, 0.01F * static_cast<float>((i % 9) - 4));
    zt::adapter_fixture::write_safetensors(lora, {a1, b1, a2, b2});
  }

  const std::filesystem::path out = zt::scratch_dir() / "dit2d_gpu_qwen21_prod.png";
  std::error_code ec;
  std::filesystem::remove(out, ec);
  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 256;   // 8x the smoke grid; still one lease, full 32-block stack
  job.height = 256;
  job.steps = 8;     // the family's shipped turbo ladder
  job.seed = 123;
  job.guide_scale = 2.0F;
  job.text_tokens = 4;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.negative_text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, -0.005F);
  job.adapters.push_back({"gpu-lora", lora, 1.0, 2, 0.0});
  job.output_file = out;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 256u);
  ZT_CHECK_EQ(res->steps_executed, 8u);
  check_png(out);
}
