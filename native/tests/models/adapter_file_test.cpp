// What an adapter file holds, read from its safetensors header (models/adapter_file.hpp, Z-179): the two factor spellings, the dotted and
// the flattened module names, a rank that differs from module to module, the alpha tensors in three float types, the delta entries that
// are not modules, and every way a file stops being a plain low-rank adapter, each refused by naming the module or tensor. The files are
// written here, so the cases do not depend on any adapter being on disk (the library's own files are read by adapter_library_test).
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/models/adapter_file.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

struct Tensor {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

using Metadata = std::vector<std::pair<std::string, std::string>>;

std::size_t element_bytes(const std::string& dtype) {
  if (dtype == "F32" || dtype == "I32") return 4;
  if (dtype == "BF16" || dtype == "F16") return 2;
  return 1;
}

Tensor zeros(std::string name, std::string dtype, std::vector<std::uint64_t> shape) {
  std::uint64_t count = 1;
  for (const std::uint64_t d : shape) count *= d;
  const std::size_t size = static_cast<std::size_t>(count) * element_bytes(dtype);
  return Tensor{std::move(name), std::move(dtype), std::move(shape), std::vector<std::uint8_t>(size, 0)};
}

// 16.0 is 0x41800000 in float32, 0x4180 in bfloat16 and 0x4C00 in float16; 8.0 is 0x41000000, 0x4100 and 0x4800.
Tensor scalar(std::string name, const std::string& dtype, double value) {
  Tensor t{std::move(name), dtype, {}, {}};
  if (dtype == "F32") {
    const float v = static_cast<float>(value);
    t.bytes.resize(sizeof v);
    std::memcpy(t.bytes.data(), &v, sizeof v);
  } else {
    const std::uint16_t half = dtype == "BF16" ? (value == 16.0 ? 0x4180 : 0x4100) : (value == 16.0 ? 0x4C00 : 0x4800);
    t.bytes = {static_cast<std::uint8_t>(half & 0xFF), static_cast<std::uint8_t>(half >> 8)};
  }
  return t;
}

// The two factors of one module: A [rank, in] and B [out, rank], spelled lora_A/lora_B or lora_down/lora_up.
std::vector<Tensor> factors(const std::string& module, const std::string& dtype, std::uint64_t rank, std::uint64_t in, std::uint64_t out,
                            bool down_up = false) {
  return {zeros(module + (down_up ? ".lora_down.weight" : ".lora_A.weight"), dtype, {rank, in}),
          zeros(module + (down_up ? ".lora_up.weight" : ".lora_B.weight"), dtype, {out, rank})};
}

void append(std::vector<Tensor>& to, std::vector<Tensor> more) {
  for (Tensor& t : more) to.push_back(std::move(t));
}

std::filesystem::path write_adapter(const std::string& file_name, const std::vector<Tensor>& tensors, const Metadata& metadata = {}) {
  std::string header = "{";
  bool first = true;
  if (!metadata.empty()) {
    header += "\"__metadata__\":{";
    for (std::size_t i = 0; i < metadata.size(); ++i) {
      if (i != 0) header += ",";
      header += "\"" + metadata[i].first + "\":\"" + metadata[i].second + "\"";
    }
    header += "}";
    first = false;
  }
  std::uint64_t offset = 0;
  for (const Tensor& t : tensors) {
    if (!first) header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + t.bytes.size()) + "]}";
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';

  std::vector<std::uint8_t> file;
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file.push_back(static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF));
  file.insert(file.end(), header.begin(), header.end());
  for (const Tensor& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());

  const std::filesystem::path path = zt::scratch_dir() / file_name;
  zt::write_file(path, std::span<const std::uint8_t>(file.data(), file.size()));
  return path;
}

AdapterFileInfo inspect(const std::filesystem::path& path) {
  Result<AdapterFileInfo> info = inspect_adapter_file(path);
  ZT_REQUIRE_OK(info);
  return std::move(info).value();
}

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

bool any_problem_contains(const AdapterFileInfo& info, std::string_view part) {
  for (const std::string& p : info.problems) {
    if (contains(p, part)) return true;
  }
  return false;
}

}  // namespace

ZT_TEST(adapter_file, a_peft_adapter_is_described_module_by_module) {
  std::vector<Tensor> tensors;
  append(tensors, factors("diffusion_model.transformer_blocks.0.attn1.to_q", "BF16", 4, 8, 6));
  append(tensors, factors("diffusion_model.transformer_blocks.0.attn1.to_k", "BF16", 4, 8, 6));
  const AdapterFileInfo info = inspect(write_adapter("adapter_peft.safetensors", tensors,
                                                     {{"lora_alpha", "8"}, {"lora_rank", "4"}, {"modelspec.title", "unrelated"}}));

  ZT_REQUIRE_EQ(info.modules.size(), std::size_t{2});
  ZT_CHECK_EQ(info.modules[0].name, "diffusion_model.transformer_blocks.0.attn1.to_k");  // name order, not file order
  ZT_CHECK_EQ(info.modules[1].name, "diffusion_model.transformer_blocks.0.attn1.to_q");
  ZT_CHECK_EQ(info.modules[1].rank, 4u);
  ZT_CHECK_EQ(info.modules[1].in_features, std::uint64_t{8});
  ZT_CHECK_EQ(info.modules[1].out_features, std::uint64_t{6});
  ZT_CHECK(info.modules[1].dtype == DType::BF16);
  ZT_CHECK(!info.modules[1].alpha.has_value());
  ZT_CHECK(info.factor_names == AdapterFactorNames::LoraAB);
  ZT_CHECK(info.module_spelling == AdapterModuleSpelling::Dotted);
  ZT_CHECK_EQ(info.min_rank, 4u);
  ZT_CHECK_EQ(info.max_rank, 4u);
  ZT_CHECK(!info.variable_rank);
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{0});
  ZT_CHECK(!info.alpha.has_value());
  ZT_CHECK_EQ(info.tensor_count, std::size_t{4});
  ZT_CHECK(info.file_bytes > 0);
  ZT_CHECK(info.problems.empty());
  // The metadata that concerns the scale is reported (in the reader's fixed order), and nothing else.
  ZT_REQUIRE_EQ(info.metadata.size(), std::size_t{2});
  ZT_CHECK_EQ(info.metadata[0].first, "lora_alpha");
  ZT_CHECK_EQ(info.metadata[0].second, "8");
  ZT_CHECK_EQ(info.metadata[1].first, "lora_rank");

  ZT_CHECK(check_adapter_file(info, 0).empty());  // not declared
  ZT_CHECK(check_adapter_file(info, 4).empty());
}

ZT_TEST(adapter_file, a_kohya_adapter_spells_its_modules_flat_and_carries_its_alpha) {
  std::vector<Tensor> tensors;
  append(tensors, factors("lora_unet_blocks_0_attn_out_proj", "F32", 4, 8, 6, true));
  tensors.push_back(scalar("lora_unet_blocks_0_attn_out_proj.alpha", "F32", 16.0));
  append(tensors, factors("lora_unet_blocks_0_mlp_fc1", "F32", 4, 8, 12, true));
  tensors.push_back(scalar("lora_unet_blocks_0_mlp_fc1.alpha", "BF16", 16.0));
  const AdapterFileInfo info = inspect(write_adapter("adapter_kohya.safetensors", tensors));

  ZT_REQUIRE_EQ(info.modules.size(), std::size_t{2});
  ZT_CHECK(info.factor_names == AdapterFactorNames::DownUp);
  ZT_CHECK(info.module_spelling == AdapterModuleSpelling::Flattened);
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{2});
  ZT_REQUIRE(info.alpha.has_value());  // both said 16, in two float types
  ZT_CHECK_EQ(*info.alpha, 16.0);
  ZT_CHECK(info.modules[0].alpha.has_value() && *info.modules[0].alpha == 16.0);
  ZT_CHECK(info.modules[1].alpha.has_value() && *info.modules[1].alpha == 16.0);
  ZT_CHECK(info.problems.empty());
  ZT_CHECK_EQ(std::string(adapter_factor_names_name(info.factor_names)), "lora_down/lora_up");
  ZT_CHECK_EQ(std::string(adapter_module_spelling_name(info.module_spelling)), "flattened");
}

ZT_TEST(adapter_file, alphas_that_differ_are_kept_per_module_and_no_single_alpha_is_claimed) {
  std::vector<Tensor> tensors;
  append(tensors, factors("lora_unet_a", "F16", 4, 8, 6, true));
  tensors.push_back(scalar("lora_unet_a.alpha", "F16", 16.0));
  append(tensors, factors("lora_unet_b", "F16", 4, 8, 6, true));
  tensors.push_back(scalar("lora_unet_b.alpha", "F16", 8.0));
  const AdapterFileInfo info = inspect(write_adapter("adapter_alphas.safetensors", tensors));
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{2});
  ZT_CHECK(!info.alpha.has_value());
  ZT_REQUIRE_EQ(info.modules.size(), std::size_t{2});
  ZT_CHECK(info.modules[0].alpha.has_value() && *info.modules[0].alpha == 16.0);
  ZT_CHECK(info.modules[1].alpha.has_value() && *info.modules[1].alpha == 8.0);
  ZT_CHECK(info.problems.empty());
}

ZT_TEST(adapter_file, the_rank_may_differ_from_module_to_module_and_the_file_has_a_largest_one) {
  std::vector<Tensor> tensors;
  append(tensors, factors("diffusion_model.a", "BF16", 1, 8, 6));
  append(tensors, factors("diffusion_model.b", "BF16", 6, 8, 6));
  append(tensors, factors("diffusion_model.c", "BF16", 3, 8, 6));
  const AdapterFileInfo info = inspect(write_adapter("adapter_ranks.safetensors", tensors));
  ZT_CHECK_EQ(info.min_rank, 1u);
  ZT_CHECK_EQ(info.max_rank, 6u);
  ZT_CHECK(info.variable_rank);
  ZT_CHECK(info.problems.empty());

  ZT_CHECK(check_adapter_file(info, 6).empty());
  ZT_CHECK(check_adapter_file(info, 0).empty());
  const std::string wrong = check_adapter_file(info, 3);
  ZT_CHECK(contains(wrong, "descriptor says rank 3"));
  ZT_CHECK(contains(wrong, "largest rank is 6"));
  ZT_CHECK(contains(wrong, "from 1 to 6"));
}

ZT_TEST(adapter_file, a_descriptor_that_names_the_wrong_rank_is_told_the_files) {
  std::vector<Tensor> tensors;
  append(tensors, factors("diffusion_model.a", "BF16", 32, 8, 6));
  const AdapterFileInfo info = inspect(write_adapter("adapter_rank32.safetensors", tensors));
  const std::string wrong = check_adapter_file(info, 16);
  ZT_CHECK_EQ(wrong, "the descriptor says rank 16, and the file's rank is 32");
  ZT_CHECK(check_adapter_file(info, 32).empty());
}

ZT_TEST(adapter_file, weight_and_bias_deltas_are_counted_and_are_not_modules) {
  std::vector<Tensor> tensors;
  append(tensors, factors("diffusion_model.blocks.0.attn.to_q", "F16", 2, 8, 6, true));
  tensors.push_back(zeros("diffusion_model.blocks.0.attn.q_norm.diff", "F16", {8}));
  tensors.push_back(zeros("diffusion_model.blocks.0.attn.q_norm.diff_b", "F16", {8}));
  tensors.push_back(zeros("diffusion_model.blocks.1.attn.q_norm.diff", "F16", {8}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_diffs.safetensors", tensors));
  ZT_CHECK_EQ(info.modules.size(), std::size_t{1});
  ZT_CHECK_EQ(info.weight_deltas, std::size_t{2});
  ZT_CHECK_EQ(info.bias_deltas, std::size_t{1});
  ZT_CHECK(info.problems.empty());
}

ZT_TEST(adapter_file, a_factor_without_its_partner_is_a_problem_naming_the_module) {
  std::vector<Tensor> tensors;
  append(tensors, factors("diffusion_model.good", "BF16", 4, 8, 6));
  tensors.push_back(zeros("diffusion_model.only_a.lora_A.weight", "BF16", {4, 8}));
  tensors.push_back(zeros("lora_unet_only_up.lora_up.weight", "BF16", {6, 4}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_orphans.safetensors", tensors));
  ZT_CHECK_EQ(info.modules.size(), std::size_t{1});
  ZT_REQUIRE_EQ(info.problems.size(), std::size_t{2});
  ZT_CHECK(any_problem_contains(info, "module 'diffusion_model.only_a' has lora_A but no lora_B"));
  ZT_CHECK(any_problem_contains(info, "module 'lora_unet_only_up' has lora_up but no lora_down"));
  ZT_CHECK(contains(check_adapter_file(info, 0), "2 problems in all"));
}

ZT_TEST(adapter_file, factors_that_do_not_share_a_rank_are_a_problem) {
  std::vector<Tensor> tensors;
  tensors.push_back(zeros("m.lora_A.weight", "BF16", {4, 8}));
  tensors.push_back(zeros("m.lora_B.weight", "BF16", {6, 3}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_rank_mismatch.safetensors", tensors));
  ZT_CHECK(any_problem_contains(info, "module 'm': lora_A is [4, 8] and lora_B is [6, 3], which do not share a rank"));
  ZT_CHECK(info.modules.empty());
}

ZT_TEST(adapter_file, a_factor_that_is_not_a_float_matrix_is_a_problem) {
  std::vector<Tensor> ints;
  append(ints, factors("integer_module", "I8", 2, 8, 6));
  const AdapterFileInfo integer = inspect(write_adapter("adapter_int8.safetensors", ints));
  ZT_CHECK(any_problem_contains(integer, "module 'integer_module': the factors are I8, not a float type"));

  std::vector<Tensor> conv;
  conv.push_back(zeros("conv_module.lora_A.weight", "BF16", {4, 8, 3, 3}));
  conv.push_back(zeros("conv_module.lora_B.weight", "BF16", {6, 4, 1, 1}));
  const AdapterFileInfo convolution = inspect(write_adapter("adapter_conv.safetensors", conv));
  ZT_CHECK(any_problem_contains(convolution, "module 'conv_module'"));
  ZT_CHECK(any_problem_contains(convolution, "only matrices are low-rank factors"));
}

ZT_TEST(adapter_file, an_alpha_is_one_float_beside_factors) {
  std::vector<Tensor> tensors;
  append(tensors, factors("m", "BF16", 4, 8, 6));
  tensors.push_back(zeros("m.alpha", "F32", {2}));                // two numbers
  tensors.push_back(zeros("orphan.alpha", "F32", {}));            // an alpha for a module with no factors
  append(tensors, factors("n", "BF16", 4, 8, 6));
  tensors.push_back(zeros("n.alpha", "I32", {}));                 // not a float
  const AdapterFileInfo info = inspect(write_adapter("adapter_bad_alphas.safetensors", tensors));
  ZT_CHECK(any_problem_contains(info, "tensor 'm.alpha' is F32 [2], and an alpha is one float"));
  ZT_CHECK(any_problem_contains(info, "tensor 'orphan.alpha' is an alpha for a module this file has no usable factors for"));
  ZT_CHECK(any_problem_contains(info, "tensor 'n.alpha' is I32 []"));
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{0});
}

ZT_TEST(adapter_file, tensors_this_reader_does_not_apply_are_named) {
  std::vector<Tensor> tensors;
  append(tensors, factors("m", "BF16", 4, 8, 6));
  tensors.push_back(zeros("m.dora_scale", "BF16", {6}));
  tensors.push_back(zeros("m.lora_mid.weight", "BF16", {4, 4, 3, 3}));
  tensors.push_back(zeros("something.bias", "BF16", {6}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_unsupported.safetensors", tensors));
  ZT_CHECK(any_problem_contains(info, "tensor 'm.dora_scale' is the magnitude vector of a DoRA adapter"));
  ZT_CHECK(any_problem_contains(info, "tensor 'm.lora_mid.weight' is a middle factor of a convolution adapter"));
  ZT_CHECK(any_problem_contains(info, "tensor 'something.bias' is not a low-rank factor, an alpha or a delta"));
  ZT_CHECK(!check_adapter_file(info, 4).empty());
}

ZT_TEST(adapter_file, a_file_of_plain_weights_is_not_an_adapter) {
  std::vector<Tensor> tensors;
  tensors.push_back(zeros("blocks.0.attn.q.weight", "BF16", {4, 4}));
  tensors.push_back(zeros("blocks.0.attn.k.weight", "BF16", {4, 4}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_plain.safetensors", tensors));
  ZT_CHECK(info.modules.empty());
  ZT_CHECK_EQ(info.max_rank, 0u);
  ZT_REQUIRE(!info.problems.empty());
  ZT_CHECK(contains(info.problems.front(), "the file holds no low-rank factor pair (2 tensors"));
  ZT_CHECK(!check_adapter_file(info, 0).empty());
}

ZT_TEST(adapter_file, a_great_many_problems_are_summed_up_rather_than_listed) {
  std::vector<Tensor> tensors;
  append(tensors, factors("m", "BF16", 4, 8, 6));
  for (int i = 0; i < 40; ++i) tensors.push_back(zeros("foreign_" + std::to_string(i) + ".bias", "BF16", {6}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_many_problems.safetensors", tensors));
  ZT_CHECK(info.problems.size() < 20);
  ZT_REQUIRE(!info.problems.empty());
  ZT_CHECK(contains(info.problems.back(), "and 28 more problems of the same kinds"));
}

ZT_TEST(adapter_file, a_file_that_is_not_safetensors_is_an_error_that_names_it) {
  const std::filesystem::path path = zt::scratch_dir() / "adapter_garbage.safetensors";
  const std::string text = "this is not a safetensors file at all";
  zt::write_file(path, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
  const Result<AdapterFileInfo> garbage = inspect_adapter_file(path);
  ZT_REQUIRE(!garbage);
  ZT_CHECK(contains(garbage.error().message, "adapter_garbage.safetensors"));

  const Result<AdapterFileInfo> missing = inspect_adapter_file(zt::scratch_dir() / "adapter_that_is_not_there.safetensors");
  ZT_REQUIRE(!missing);
  ZT_CHECK(contains(missing.error().message, "adapter_that_is_not_there.safetensors"));
}

ZT_TEST(adapter_file, peft_adapter_names_and_dotted_letters_are_the_same_factors) {
  std::vector<Tensor> tensors;
  tensors.push_back(zeros("a.lora_A.default.weight", "BF16", {4, 8}));
  tensors.push_back(zeros("a.lora_B.default.weight", "BF16", {6, 4}));
  tensors.push_back(zeros("b.lora.A.weight", "BF16", {4, 8}));
  tensors.push_back(zeros("b.lora.B.weight", "BF16", {6, 4}));
  tensors.push_back(zeros("c.lora.down.default.weight", "BF16", {2, 8}));
  tensors.push_back(zeros("c.lora.up.default.weight", "BF16", {6, 2}));
  // A pair whose two factors are spelled differently still pairs: the reference loader drops ".default" before it matches them.
  tensors.push_back(zeros("d.lora_A.weight", "BF16", {4, 8}));
  tensors.push_back(zeros("d.lora_B.default.weight", "BF16", {6, 4}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_spellings.safetensors", tensors));

  ZT_CHECK(info.problems.empty());
  ZT_REQUIRE_EQ(info.modules.size(), std::size_t{4});
  ZT_CHECK_EQ(info.modules[0].name, "a");
  ZT_CHECK_EQ(info.modules[1].name, "b");
  ZT_CHECK_EQ(info.modules[2].name, "c");
  ZT_CHECK_EQ(info.modules[3].name, "d");
  ZT_CHECK_EQ(info.modules[2].rank, 2u);
  ZT_CHECK_EQ(info.min_rank, 2u);
  ZT_CHECK_EQ(info.max_rank, 4u);
  ZT_CHECK(info.factor_names == AdapterFactorNames::Mixed);  // a, b and d are lora_A/lora_B, c is lora_down/lora_up
}

ZT_TEST(adapter_file, a_lokr_adapter_is_named_as_one_this_reader_does_not_apply) {
  std::vector<Tensor> tensors;
  tensors.push_back(zeros("m.lokr_w1", "BF16", {4, 4}));
  tensors.push_back(zeros("m.lokr_w2", "BF16", {4, 4}));
  const AdapterFileInfo info = inspect(write_adapter("adapter_lokr.safetensors", tensors));
  ZT_CHECK(info.modules.empty());
  ZT_CHECK(any_problem_contains(info, "tensor 'm.lokr_w1' is a factor of a LoKr adapter"));
  ZT_CHECK(any_problem_contains(info, "tensor 'm.lokr_w2' is a factor of a LoKr adapter"));
  ZT_CHECK(!check_adapter_file(info, 0).empty());
}

ZT_TEST(adapter_file, the_header_alpha_stands_in_for_the_alphas_a_module_does_not_have) {
  std::vector<Tensor> tensors;
  append(tensors, factors("own", "F32", 4, 8, 6));
  tensors.push_back(scalar("own.alpha", "F32", 8.0));
  append(tensors, factors("bare", "F32", 4, 8, 6));
  const AdapterFileInfo info =
      inspect(write_adapter("adapter_header_alpha.safetensors", tensors, {{"alpha", "16"}, {"lora_alpha", "64"}}));

  ZT_REQUIRE(info.header_alpha.has_value());
  ZT_CHECK_EQ(*info.header_alpha, 16.0);
  ZT_REQUIRE_EQ(info.modules.size(), std::size_t{2});
  const AdapterModuleInfo& bare = info.modules[0];  // name order: "bare" before "own"
  const AdapterModuleInfo& own = info.modules[1];
  ZT_CHECK_EQ(bare.name, "bare");
  ZT_CHECK_EQ(own.name, "own");

  // Its own tensor wins; the module without one takes the header's; the scale is alpha over the module's rank.
  ZT_REQUIRE(adapter_module_alpha(info, own).has_value());
  ZT_CHECK_EQ(*adapter_module_alpha(info, own), 8.0);
  ZT_CHECK_EQ(adapter_module_scale(info, own), 2.0);
  ZT_REQUIRE(adapter_module_alpha(info, bare).has_value());
  ZT_CHECK_EQ(*adapter_module_alpha(info, bare), 16.0);
  ZT_CHECK_EQ(adapter_module_scale(info, bare), 4.0);

  // The tensors are not touched by the header: `alpha` on the info is still only what the tensors say, and the key the trainers use is
  // shown and read as nothing.
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{1});
  ZT_REQUIRE_EQ(info.metadata.size(), std::size_t{2});
  ZT_CHECK_EQ(info.metadata[0].first, "alpha");
  ZT_CHECK_EQ(info.metadata[1].first, "lora_alpha");
}

ZT_TEST(adapter_file, a_module_with_no_alpha_anywhere_is_scaled_by_one_and_a_bad_header_alpha_is_dropped) {
  std::vector<Tensor> tensors;
  append(tensors, factors("m", "BF16", 4, 8, 6));

  const AdapterFileInfo none = inspect(write_adapter("adapter_no_alpha.safetensors", tensors, {{"lora_alpha", "64"}}));
  ZT_CHECK(!none.header_alpha.has_value());  // lora_alpha is the trainer's, never the loader's
  ZT_REQUIRE_EQ(none.modules.size(), std::size_t{1});
  ZT_CHECK(!adapter_module_alpha(none, none.modules[0]).has_value());
  ZT_CHECK_EQ(adapter_module_scale(none, none.modules[0]), 1.0);

  for (const char* bad : {"not a number", "", "nan", "inf", "16 and more"}) {
    const AdapterFileInfo info = inspect(write_adapter("adapter_bad_header_alpha.safetensors", tensors, {{"alpha", bad}}));
    ZT_CHECK(!info.header_alpha.has_value());
    ZT_CHECK(info.problems.empty());  // the reference says it ignores the value and loads the file
    ZT_REQUIRE_EQ(info.modules.size(), std::size_t{1});
    ZT_CHECK_EQ(adapter_module_scale(info, info.modules[0]), 1.0);
  }
}
