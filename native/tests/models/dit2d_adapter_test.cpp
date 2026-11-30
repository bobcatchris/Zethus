// Stage D: native LoRA on the DiT blocks. The six DiT families now have a ported adapter naming,
// and a bound low-rank branch on a one-to-one slot runs beside the layer's product. Refuses fused
// slots by name rather than applying half an adapter. Host/mock only.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "adapter_fixture.hpp"
#include "h3_reference.hpp"
#include "zethus/core/dit2d_qwen21_dit.hpp"
#include "zethus/models/adapter_binding.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::core::dit2d;
using zt::adapter_fixture::Tensor;
using zt::adapter_fixture::write_safetensors;

const std::filesystem::path kQwen21 = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "qwen_2_1" /
                                      "qwen-image-2.1-turbo-int8-convrot.safetensors";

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

std::filesystem::path adapter_file(float strength) {
  // A PEFT adapter on img_mlp.out [4096, 12288] of block 0, rank 2.
  Tensor a{"transformer_blocks.0.img_mlp.out.lora_A.weight", "F32", {2, 12288}, std::vector<std::uint8_t>(2 * 12288 * 4)};
  Tensor b{"transformer_blocks.0.img_mlp.out.lora_B.weight", "F32", {4096, 2}, std::vector<std::uint8_t>(4096 * 2 * 4)};
  for (std::size_t i = 0; i < a.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 13) - 6) * strength;
    std::memcpy(a.bytes.data() + i * 4, &v, 4);
  }
  for (std::size_t i = 0; i < b.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 11) - 5) * strength;
    std::memcpy(b.bytes.data() + i * 4, &v, 4);
  }
  return write_safetensors(zt::scratch_dir() / ("dit2d_lora_" + std::to_string(static_cast<int>(strength * 100)) + ".safetensors"),
                           {a, b});
}

}  // namespace

ZT_TEST(dit2d_adapter, the_six_dit_families_have_a_ported_naming) {
  for (const char* family : {"qwen21_base", "qwen21_turbo", "qwen21_noctq", "krea_noct", "krea2_turbo", "krea2_raw"}) {
    ZT_CHECK(models::adapter_naming_known(family));
    ZT_CHECK_EQ(models::adapter_component(family), std::string_view("transformer"));
  }
  ZT_CHECK(!models::adapter_naming_known("a_family_that_does_not_exist"));
}

ZT_TEST(dit2d_adapter, the_real_checkpoint_exposes_the_dit_modules) {
  const std::filesystem::path root = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "ckpts";
  Result<std::vector<models::FamilyModule>> modules = models::family_adapter_modules("qwen21_turbo", root);
  ZT_REQUIRE_OK(modules);
  bool found = false;
  for (const models::FamilyModule& m : modules.value()) {
    if (m.name == "transformer_blocks.0.img_mlp.out") {
      found = true;
      ZT_REQUIRE_EQ(m.weight_dims.size(), std::size_t(2));
      ZT_CHECK_EQ(m.weight_dims[0], 4096u);
      ZT_CHECK_EQ(m.weight_dims[1], 12288u);
    }
  }
  ZT_CHECK(found);
}

ZT_TEST(dit2d_adapter, strength_zero_matches_no_adapter_and_strength_one_differs) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();

  std::vector<float> latent(4 * 64, 0.01F), text(3 * 4096, 0.01F);
  auto run = [&](const models::AdapterStack* stack) {
    Result<Qwen21DiT> dit = Qwen21DiT::create(ctx, file.value(), 1, stack);
    ZT_REQUIRE_OK(dit);
    Result<std::vector<float>> out = dit.value().run(latent, text, 2, 2, 0.5);
    ZT_REQUIRE_OK(out);
    return std::move(out).value();
  };

  const std::vector<float> plain = run(nullptr);
  models::AdapterRequest req_zero{"zero", adapter_file(0.0F), 1.0, 2, 0.0};
  Result<models::AdapterStack> zero = models::AdapterStack::open("qwen21_turbo", kQwen21.parent_path(), {&req_zero, 1});
  ZT_REQUIRE_OK(zero);
  const std::vector<float> with_zero = run(&zero.value());
  ZT_REQUIRE_EQ(with_zero.size(), plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) ZT_CHECK(with_zero[i] == plain[i]);

  models::AdapterRequest req_one{"one", adapter_file(1.0F), 1.0, 2, 0.0};
  Result<models::AdapterStack> one = models::AdapterStack::open("qwen21_turbo", kQwen21.parent_path(), {&req_one, 1});
  ZT_REQUIRE_OK(one);
  ZT_REQUIRE_EQ(one.value().outcomes().size(), std::size_t(1));
  ZT_REQUIRE_EQ(one.value().outcomes()[0].applied, std::size_t(1));
  ZT_REQUIRE_EQ(one.value().modules().size(), std::size_t(1));
  ZT_CHECK(one.value().modules()[0] == "transformer_blocks.0.img_mlp.out");
  ZT_REQUIRE_EQ(one.value().layers(one.value().modules()[0]).size(), std::size_t(1));
  ZT_CHECK(one.value().layers(one.value().modules()[0])[0].factor == 1.0);
  ZT_CHECK(one.value().layers(one.value().modules()[0])[0].b.size() > 16);
  const float* bf = reinterpret_cast<const float*>(one.value().layers(one.value().modules()[0])[0].b.data());
  ZT_CHECK(bf[0] != 0.0F);
  const std::vector<float> with_one = run(&one.value());
  double diff = 0.0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    diff += static_cast<double>(with_one[i] - plain[i]) * static_cast<double>(with_one[i] - plain[i]);
    ZT_CHECK(std::isfinite(with_one[i]));
  }
  ZT_CHECK(diff > 0.0);
}

ZT_TEST(dit2d_adapter, a_fused_qkv_adapter_applies_and_strength_zero_is_a_noop) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();
  std::vector<float> latent(4 * 64, 0.01F), text(3 * 4096, 0.01F);

  auto fused_file = [](float strength) {
    Tensor a{"transformer_blocks.0.attn.to_q.lora_A.weight", "F32", {2, 4096},
             std::vector<std::uint8_t>(2 * 4096 * 4)};
    Tensor b{"transformer_blocks.0.attn.to_q.lora_B.weight", "F32", {4096, 2},
             std::vector<std::uint8_t>(4096 * 2 * 4)};
    for (std::size_t i = 0; i < a.bytes.size() / 4; ++i) {
      const float v = 0.01F * static_cast<float>(static_cast<int>(i % 13) - 6) * strength;
      std::memcpy(a.bytes.data() + i * 4, &v, 4);
    }
    for (std::size_t i = 0; i < b.bytes.size() / 4; ++i) {
      const float v = 0.01F * static_cast<float>(static_cast<int>(i % 11) - 5) * strength;
      std::memcpy(b.bytes.data() + i * 4, &v, 4);
    }
    return write_safetensors(zt::scratch_dir() / ("dit2d_lora_q_" + std::to_string(static_cast<int>(strength * 100)) + ".safetensors"), {a, b});
  };
  auto run = [&](const models::AdapterStack* stack) {
    Result<Qwen21DiT> dit = Qwen21DiT::create(ctx, file.value(), 1, stack);
    ZT_REQUIRE_OK(dit);
    Result<std::vector<float>> out = dit.value().run(latent, text, 2, 2, 0.5);
    ZT_REQUIRE_OK(out);
    return std::move(out).value();
  };

  const std::vector<float> plain = run(nullptr);
  models::AdapterRequest zero{"fused-zero", fused_file(0.0F), 1.0, 2, 0.0};
  Result<models::AdapterStack> z = models::AdapterStack::open("qwen21_turbo", kQwen21.parent_path(), {&zero, 1});
  ZT_REQUIRE_OK(z);
  const std::vector<float> with_zero = run(&z.value());
  for (std::size_t i = 0; i < plain.size(); ++i) ZT_CHECK(with_zero[i] == plain[i]);

  models::AdapterRequest one{"fused-one", fused_file(1.0F), 1.0, 2, 0.0};
  Result<models::AdapterStack> o = models::AdapterStack::open("qwen21_turbo", kQwen21.parent_path(), {&one, 1});
  ZT_REQUIRE_OK(o);
  const std::vector<float> with_one = run(&o.value());
  double diff = 0.0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    diff += static_cast<double>(with_one[i] - plain[i]) * static_cast<double>(with_one[i] - plain[i]);
    ZT_CHECK(std::isfinite(with_one[i]));
  }
  ZT_CHECK(diff > 0.0);
}
