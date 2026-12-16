// Stage D: native LoRA on the DiT blocks. The six DiT families now have a ported adapter naming,
// and a bound low-rank branch on a one-to-one slot runs beside the layer's product. Refuses fused
// slots by name rather than applying half an adapter. Host/mock only.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../../core/src/ltx25_branch.hpp"
#include "adapter_fixture.hpp"
#include "h3_reference.hpp"
#include "zethus/core/dit2d_block.hpp"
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

// Regression (2026-12-16): the fused QKV slot expanded a GQA adapter row-major (each single row
// repeated `repeat` times) while the block's expand_kv repeats each KV HEAD's head_dim rows. For
// Krea (48 query heads, 12 KV heads, head_dim 128) the K/V deltas landed on the wrong heads, which
// forced every LoRA image to a near-identical, defective look. The adapter must use the block's
// formula, row for row.
ZT_TEST(dit2d_adapter, fused_gqa_adapter_rows_follow_the_blocks_head_major_expansion) {
  const std::uint32_t heads = 48, kv_heads = 12, head_dim = 128;
  const std::uint32_t repeat = heads / kv_heads;
  std::uint32_t mismatches = 0;
  std::uint32_t first_bad = 0;
  for (std::uint32_t r = 0; r < heads * head_dim; ++r) {
    // dit2d_krea_block.cpp expand_kv, written out independently: each KV head's head_dim rows
    // repeated `repeat` times, head-major.
    const std::uint32_t block_src = (r / head_dim / repeat) * head_dim + (r % head_dim);
    if (fused_adapter_source_row(r, repeat, head_dim) != block_src) {
      if (mismatches == 0) first_bad = r;
      ++mismatches;
    }
  }
  ZT_CHECK_EQ(mismatches, 0u);
  if (mismatches != 0) std::printf("first mismatched row: %u\n", first_bad);
  // The identity case (Qwen21's q/k/v, every FC1) is untouched.
  for (std::uint32_t r = 0; r < 64; ++r) ZT_CHECK_EQ(fused_adapter_source_row(r, 1, 0), r);
}

// Regression (2026-12-15): on the resident path the run loop re-applied the whole adapter stack to
// every block on every denoise step (host fused-factor builds + device uploads per block per step),
// which made a LoRA job ~10x slower than the same job without one. A resident block's weights never
// change between steps, so its adapters must be applied once for the DiT's lifetime. Two runs over
// two resident blocks must therefore count exactly two applications, and stay bit-identical.
ZT_TEST(dit2d_adapter, resident_blocks_apply_adapters_once_not_per_step) {
  const MockDevice device;
  Result<SafetensorsFile> file = SafetensorsFile::open(kQwen21);
  ZT_REQUIRE_OK(file);
  host::Context ctx = mock_context();

  // One-to-one adapters on img_mlp.out of blocks 0 and 1 (rank 2), like adapter_file above.
  std::vector<Tensor> tensors;
  for (int blk = 0; blk < 2; ++blk) {
    const std::string base = "transformer_blocks." + std::to_string(blk) + ".img_mlp.out";
    Tensor a{base + ".lora_A.weight", "F32", {2, 12288}, std::vector<std::uint8_t>(2 * 12288 * 4)};
    Tensor b{base + ".lora_B.weight", "F32", {4096, 2}, std::vector<std::uint8_t>(4096 * 2 * 4)};
    for (std::size_t i = 0; i < a.bytes.size() / 4; ++i) {
      const float v = 0.05F * static_cast<float>(static_cast<int>(i % 13) - 6);
      std::memcpy(a.bytes.data() + i * 4, &v, 4);
    }
    for (std::size_t i = 0; i < b.bytes.size() / 4; ++i) {
      const float v = 0.05F * static_cast<float>(static_cast<int>(i % 11) - 5);
      std::memcpy(b.bytes.data() + i * 4, &v, 4);
    }
    tensors.push_back(std::move(a));
    tensors.push_back(std::move(b));
  }
  const std::filesystem::path lora_path =
      write_safetensors(zt::scratch_dir() / "dit2d_lora_resident.safetensors", tensors);
  models::AdapterRequest req{"resident", lora_path, 1.0, 2, 0.0};
  Result<models::AdapterStack> stack = models::AdapterStack::open("qwen21_turbo", kQwen21.parent_path(), {&req, 1});
  ZT_REQUIRE_OK(stack);

  // A budget that holds both blocks: the all-resident path the production pipeline takes.
  Result<Qwen21DiT> dit = Qwen21DiT::create(ctx, file.value(), 2, &stack.value(), UINT64_MAX / 2);
  ZT_REQUIRE_OK(dit);
  ZT_REQUIRE_EQ(dit.value().resident_block_count(), 2u);

  std::vector<float> latent(4 * 64, 0.01F), text(3 * 4096, 0.01F);
  Result<std::vector<float>> first = dit.value().run(latent, text, 2, 2, 0.5);
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE_EQ(dit.value().adapter_application_count(), 2u);
  Result<std::vector<float>> second = dit.value().run(latent, text, 2, 2, 0.5);
  ZT_REQUIRE_OK(second);
  // The second run must not re-apply: still two applications in total, and identical output.
  ZT_REQUIRE_EQ(dit.value().adapter_application_count(), 2u);
  ZT_REQUIRE_EQ(first.value().size(), second.value().size());
  for (std::size_t i = 0; i < first.value().size(); ++i) ZT_CHECK(first.value()[i] == second.value()[i]);
}

// Regression (2026-12-16): a fused slot's branch was computed into a row-major [rows, parts*width]
// buffer and then added part by part with the flat offset part*width. Part p of row r sits at
// r*parts*width + p*width there, so every row after the first read another part's data: the LoRA
// delta landed on the wrong tokens, which is the owner's "almost identical but with defects". The
// branch must write each part's [rows, width] block contiguously (part-major), so the caller's flat
// offset part*rows*width reaches it.
ZT_TEST(dit2d_adapter, a_fused_branch_writes_each_part_contiguously) {
  const MockDevice device;
  host::Context ctx = mock_context();
  const std::uint32_t in = 4, out = 6, parts = 3, width = out / parts, rows = 3, rank = 2;
  std::vector<float> a(rank * in), b(out * rank), x(rows * in);
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(static_cast<int>(i % 5) - 2);
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>(i % 3) - 1);

  Result<host::Buffer> src = ctx.allocate(x.size() * sizeof(float));
  ZT_REQUIRE_OK(src);
  Result<host::Buffer> dst = ctx.allocate(static_cast<std::size_t>(rows) * out * sizeof(float));
  ZT_REQUIRE_OK(dst);
  ZT_CHECK(ctx.upload(src.value(), 0, std::as_bytes(std::span(x.data(), x.size()))).ok());
  const std::vector<float> zero(static_cast<std::size_t>(rows) * out, 0.0F);
  ZT_CHECK(ctx.upload(dst.value(), 0, std::as_bytes(std::span(zero.data(), zero.size()))).ok());

  ltx25::LowRankFactors factors;
  factors.rank = rank;
  factors.in_features = in;
  factors.out_features = out;
  factors.storage = DType::F32;
  factors.factor = 1.0;
  factors.a = std::as_bytes(std::span(a.data(), a.size()));
  factors.b = std::as_bytes(std::span(b.data(), b.size()));
  std::vector<ltx25::detail::DeviceBranch> branches;
  ZT_CHECK(ltx25::detail::fill_device_branches(ctx, DType::F32, branches, "the test's fused layer", out, in,
                                               std::span(&factors, 1), false, 0)
               .ok());
  std::optional<host::Buffer> scratch;
  ZT_CHECK(ltx25::detail::add_device_branches(ctx, std::string(), DType::F32, branches, in, out, src.value(), rows,
                                              dst.value(), DType::F32, scratch, 1.0, parts)
               .ok());

  std::vector<float> got(static_cast<std::size_t>(rows) * out);
  ZT_REQUIRE(ctx.download(dst.value(), 0, std::as_writable_bytes(std::span(got.data(), got.size()))).ok());
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t p = 0; p < parts; ++p) {
      for (std::uint32_t c = 0; c < width; ++c) {
        double want = 0.0;
        for (std::uint32_t j = 0; j < rank; ++j) {
          double t = 0.0;
          for (std::uint32_t k = 0; k < in; ++k) t += static_cast<double>(a[j * in + k]) * x[r * in + k];
          want += static_cast<double>(b[(p * width + c) * rank + j]) * t;
        }
        ZT_CHECK_EQ(got[static_cast<std::size_t>(p) * rows * width + r * width + c], static_cast<float>(want));
      }
    }
  }
}
