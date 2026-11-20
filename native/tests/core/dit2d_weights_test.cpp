// Stage B0 host test (docs/NATIVE_DIT2D_PLAN.md): the native DiT weight map names exactly the
// tensors the real int8 ConvRot checkpoints hold, and refuses a missing, misshapen or wrongly
// typed layer before any device memory is asked for. Synthetic miniature files only: no GPU,
// no torch, no checkpoint, no worker.
#include "zethus/core/dit2d_weights.hpp"

#include <string>
#include <vector>

#include "adapter_fixture.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using zt::adapter_fixture::Tensor;
using zt::adapter_fixture::write_safetensors;

core::dit2d::BlockDims tiny_qwen() { return {"qwen21_turbo", "transformer_blocks", 2, 8, 2, 2, 4, 12}; }
core::dit2d::BlockDims tiny_krea() { return {"krea_noct", "blocks", 2, 8, 2, 1, 4, 12}; }

void add_linear(std::vector<Tensor>& out, const std::string& name, std::uint64_t rows, std::uint64_t cols) {
  out.push_back({name, "I8", {rows, cols}, {}});
  out.push_back({name + "_scale", "F32", {rows, 1}, {}});
}

std::vector<Tensor> qwen_tensors(const core::dit2d::BlockDims& d, std::uint32_t block) {
  const std::string p = d.prefix + "." + std::to_string(block) + ".";
  std::vector<Tensor> out;
  add_linear(out, p + "attn.to_q.weight", d.hidden, d.hidden);
  add_linear(out, p + "attn.to_k.weight", d.hidden, d.hidden);
  add_linear(out, p + "attn.to_v.weight", d.hidden, d.hidden);
  add_linear(out, p + "attn.to_out.0.weight", d.hidden, d.hidden);
  add_linear(out, p + "img_mlp.gate_layer.weight", d.ffn, d.hidden);
  add_linear(out, p + "img_mlp.proj.weight", d.ffn, d.hidden);
  add_linear(out, p + "img_mlp.out.weight", d.hidden, d.ffn);
  return out;
}

std::vector<Tensor> krea_tensors(const core::dit2d::BlockDims& d, std::uint32_t block) {
  const std::string p = d.prefix + "." + std::to_string(block) + ".";
  const std::uint64_t kv = d.kv_heads * d.head_dim;
  std::vector<Tensor> out;
  add_linear(out, p + "attn.wq.weight", d.hidden, d.hidden);
  add_linear(out, p + "attn.wk.weight", kv, d.hidden);
  add_linear(out, p + "attn.wv.weight", kv, d.hidden);
  add_linear(out, p + "attn.wo.weight", d.hidden, d.hidden);
  add_linear(out, p + "attn.gate.weight", d.hidden, d.hidden);
  add_linear(out, p + "mlp.gate.weight", d.ffn, d.hidden);
  add_linear(out, p + "mlp.up.weight", d.ffn, d.hidden);
  add_linear(out, p + "mlp.down.weight", d.hidden, d.ffn);
  return out;
}

Result<SafetensorsFile> open(const std::filesystem::path& path) { return SafetensorsFile::open(path); }

}  // namespace

ZT_TEST(dit2d_weights, the_family_table_matches_the_real_checkpoint_headers) {
  const core::dit2d::BlockDims* q = core::dit2d::block_dims("qwen21_turbo");
  ZT_REQUIRE(q != nullptr);
  ZT_CHECK_EQ(q->blocks, 32u);
  ZT_CHECK_EQ(q->hidden, 4096u);
  ZT_CHECK_EQ(q->ffn, 12288u);
  ZT_CHECK_EQ(q->prefix, std::string("transformer_blocks"));
  // The Qwen21 block's LayerNorm and per-head QK RMSNorm both use eps 1e-6 (the worker's
  // transformer.py); Krea 2's zero-center RMSNorm defaults to 1e-5 (krea2_mmdit.py).
  ZT_CHECK(q->norm_eps > 0.0F && q->norm_eps <= 1e-6F);
  for (const char* f : {"qwen21_base", "qwen21_noctq"}) {
    ZT_CHECK_EQ(core::dit2d::block_dims(f)->hidden, 4096u);
  }
  const core::dit2d::BlockDims* k = core::dit2d::block_dims("krea_noct");
  ZT_REQUIRE(k != nullptr);
  ZT_CHECK_EQ(k->blocks, 28u);
  ZT_CHECK_EQ(k->hidden, 6144u);
  ZT_CHECK_EQ(k->kv_heads, 12u);
  ZT_CHECK_EQ(k->ffn, 16384u);
  ZT_CHECK(k->norm_eps > 1e-6F && k->norm_eps <= 1e-5F);
  ZT_CHECK(core::dit2d::block_dims("h3_fl2va") == nullptr);
  ZT_CHECK(core::dit2d::block_dims("") == nullptr);
}

ZT_TEST(dit2d_weights, the_name_builder_names_the_checkpoint_tensors) {
  ZT_CHECK_EQ(core::dit2d::block_tensor("qwen21_turbo", 7, "attn.to_q.weight"),
              std::string("transformer_blocks.7.attn.to_q.weight"));
  ZT_CHECK_EQ(core::dit2d::block_tensor("krea_noct", 3, "mlp.down.weight"),
              std::string("blocks.3.mlp.down.weight"));
  ZT_CHECK(core::dit2d::block_tensor("not-a-family", 0, "x").empty());
}

ZT_TEST(dit2d_weights, a_complete_qwen21_block_validates) {
  const auto d = tiny_qwen();
  const auto path = write_safetensors(zt::scratch_dir() / "dit2d_qwen.safetensors", qwen_tensors(d, 0));
  auto file = open(path);
  ZT_REQUIRE(bool(file));
  ZT_CHECK(bool(core::dit2d::validate_block_weights(file.value().index(), d, 0)));
}

ZT_TEST(dit2d_weights, a_complete_krea_block_validates) {
  const auto d = tiny_krea();
  const auto path = write_safetensors(zt::scratch_dir() / "dit2d_krea.safetensors", krea_tensors(d, 1));
  auto file = open(path);
  ZT_REQUIRE(bool(file));
  ZT_CHECK(bool(core::dit2d::validate_block_weights(file.value().index(), d, 1)));
}

ZT_TEST(dit2d_weights, a_missing_or_misshapen_layer_is_named_and_refused) {
  const auto d = tiny_qwen();
  auto tensors = qwen_tensors(d, 0);
  tensors.erase(tensors.begin());  // to_q and its scale
  const auto missing = write_safetensors(zt::scratch_dir() / "dit2d_missing.safetensors", tensors);
  auto file = open(missing);
  ZT_REQUIRE(bool(file));
  auto bad = core::dit2d::validate_block_weights(file.value().index(), d, 0);
  ZT_CHECK(!bool(bad));
  ZT_CHECK(bad.error().message.find("attn.to_q.weight") != std::string::npos);

  auto wrong = qwen_tensors(d, 0);
  for (auto& t : wrong) {
    if (t.name == "transformer_blocks.0.img_mlp.out.weight") t.shape = {7, 12};
  }
  const auto shaped = write_safetensors(zt::scratch_dir() / "dit2d_wrong_shape.safetensors", wrong);
  auto file2 = open(shaped);
  ZT_REQUIRE(bool(file2));
  auto bad2 = core::dit2d::validate_block_weights(file2.value().index(), d, 0);
  ZT_CHECK(!bool(bad2));
  ZT_CHECK(bad2.error().message.find("img_mlp.out.weight") != std::string::npos);
}

ZT_TEST(dit2d_weights, an_unknown_family_and_an_out_of_range_block_are_refused) {
  const auto d = tiny_qwen();
  const auto path = write_safetensors(zt::scratch_dir() / "dit2d_range.safetensors", qwen_tensors(d, 0));
  auto file = open(path);
  ZT_REQUIRE(bool(file));
  ZT_CHECK(!bool(core::dit2d::validate_block_weights(file.value().index(), "not-a-family", 0)));
  ZT_CHECK(!bool(core::dit2d::validate_block_weights(file.value().index(), d, 2)));  // d.blocks == 2
}
