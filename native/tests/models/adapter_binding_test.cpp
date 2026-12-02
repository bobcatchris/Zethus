// Which modules of a family an adapter addresses, and whether the shapes agree (models/adapter_binding.hpp, Z-179). The decisions are the
// reference loader's (backend/engine/mmgp/offload.py load_loras_into_model behind backend/engine/models/ltx2/ltx2.py's key preprocess):
// the container prefixes, the flattened spelling, a to_out that means to_out.0, the text path that is skipped on purpose, a module the
// model lacks or whose shapes differ that refuses the adapter, and the whole-tensor deltas. The module lists are written by hand and the
// checkpoint is a header the test writes, so nothing depends on a model being on disk (the library's own files are bound against the
// real checkpoint by adapter_library_test).
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/models/adapter_binding.hpp"
#include "zethus/models/adapter_file.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

constexpr const char* kFamily = "ltx25_distilled";

FamilyModule linear(std::string name, std::uint64_t out, std::uint64_t in, bool bias = false) {
  FamilyModule m;
  m.name = std::move(name);
  m.weight_dtype = DType::I8;
  m.weight_dims = {out, in};
  if (bias) m.bias_dims = {out};
  return m;
}

FamilyModule norm(std::string name, std::uint64_t size) {
  FamilyModule m;
  m.name = std::move(name);
  m.weight_dtype = DType::BF16;
  m.weight_dims = {size};
  return m;
}

AdapterModuleInfo factor_pair(std::string name, std::uint32_t rank, std::uint64_t in, std::uint64_t out) {
  AdapterModuleInfo m;
  m.name = std::move(name);
  m.rank = rank;
  m.in_features = in;
  m.out_features = out;
  m.dtype = DType::BF16;
  return m;
}

AdapterDeltaInfo delta(std::string module, bool bias, std::vector<std::uint64_t> dims) {
  AdapterDeltaInfo d;
  d.module = std::move(module);
  d.bias = bias;
  d.dtype = DType::BF16;
  d.dims = std::move(dims);
  return d;
}

AdapterBinding bind(const AdapterFileInfo& info, const std::vector<FamilyModule>& targets, const char* family = kFamily) {
  Result<AdapterBinding> bound = bind_adapter(info, family, std::span<const FamilyModule>(targets.data(), targets.size()));
  ZT_REQUIRE_OK(bound);
  return std::move(bound).value();
}

const ModuleBinding* find_binding(const AdapterBinding& binding, const std::string& module, BindKind kind = BindKind::LowRank) {
  for (const ModuleBinding& m : binding.modules) {
    if (m.module == module && m.kind == kind) return &m;
  }
  return nullptr;
}

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

bool any_problem_contains(const AdapterBinding& binding, std::string_view part) {
  for (const std::string& p : binding.problems) {
    if (contains(p, part)) return true;
  }
  return false;
}

// A safetensors file with the given tensors (shape and dtype only; the bytes are zeros), written under the scratch directory.
struct Tensor {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
};

std::size_t element_bytes(const std::string& dtype) {
  if (dtype == "F32" || dtype == "I32") return 4;
  if (dtype == "BF16" || dtype == "F16") return 2;
  return 1;
}

std::filesystem::path write_checkpoint(const std::filesystem::path& path, const std::vector<Tensor>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  bool first = true;
  for (const Tensor& t : tensors) {
    std::uint64_t count = 1;
    for (const std::uint64_t d : t.shape) count *= d;
    const std::uint64_t bytes = count * element_bytes(t.dtype);
    if (!first) header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) header += (i != 0 ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';

  std::vector<std::uint8_t> file;
  const std::uint64_t length = header.size();
  for (int i = 0; i < 8; ++i) file.push_back(static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF));
  file.insert(file.end(), header.begin(), header.end());
  file.resize(file.size() + static_cast<std::size_t>(offset), 0);

  std::filesystem::create_directories(path.parent_path());
  zt::write_file(path, std::span<const std::uint8_t>(file.data(), file.size()));
  return path;
}

// What an LTX 2.5 transformer file holds, in miniature: one attention block under the wrapper prefix the real file has, a linear with its
// int8 sidecars and bias, a norm, a parameter table, and a tensor of another component.
std::vector<Tensor> miniature_transformer() {
  const std::string p = "model.diffusion_model.transformer_blocks.0.";
  return {
      {p + "attn1.to_q.weight", "I8", {8, 4}},
      {p + "attn1.to_q.weight_scale", "F32", {8, 1}},
      {p + "attn1.to_q.comfy_quant", "U8", {4}},
      {p + "attn1.to_q.bias", "BF16", {8}},
      {p + "attn1.to_out.0.weight", "I8", {4, 8}},
      {p + "attn1.q_norm.weight", "BF16", {8}},
      {p + "scale_shift_table", "F32", {9, 8}},
      {"vae.decoder.conv.weight", "BF16", {4, 4, 3, 3}},
  };
}

}  // namespace

ZT_TEST(adapter_binding, modules_bind_by_the_models_own_names_under_any_container_prefix) {
  const std::vector<FamilyModule> targets = {linear("transformer_blocks.0.attn1.to_q", 16, 8), linear("transformer_blocks.0.attn1.to_k", 16, 8),
                                             linear("transformer_blocks.0.attn1.to_v", 16, 8)};
  AdapterFileInfo info;
  info.modules = {factor_pair("diffusion_model.transformer_blocks.0.attn1.to_q", 4, 8, 16),
                  factor_pair("model.diffusion_model.transformer_blocks.0.attn1.to_k", 4, 8, 16),
                  factor_pair("transformer.transformer_blocks.0.attn1.to_v", 4, 8, 16)};
  const AdapterBinding binding = bind(info, targets);

  ZT_CHECK_EQ(binding.family, "ltx25_distilled");
  ZT_CHECK_EQ(binding.bound, std::size_t{3});
  ZT_CHECK_EQ(binding.skipped + binding.missing + binding.mismatched, std::size_t{0});
  ZT_CHECK(binding.problems.empty());
  ZT_CHECK(check_adapter_binding(binding).empty());
  const ModuleBinding* v = find_binding(binding, "transformer.transformer_blocks.0.attn1.to_v");
  ZT_REQUIRE(v != nullptr);
  ZT_CHECK(v->fate == BindFate::Bound);
  ZT_CHECK_EQ(v->target, "transformer_blocks.0.attn1.to_v");

  // The legacy spelling of the family binds the same way.
  const AdapterBinding legacy = bind(info, targets, "ltx2_5_distilled");
  ZT_CHECK_EQ(legacy.family, "ltx25_distilled");
  ZT_CHECK_EQ(legacy.bound, std::size_t{3});
}

ZT_TEST(adapter_binding, a_flattened_name_is_spelled_back_with_the_underscores_the_model_keeps) {
  const std::vector<FamilyModule> targets = {
      linear("transformer_blocks.3.attn1.to_q", 16, 8),
      linear("transformer_blocks.3.audio_to_video_attn.to_out.0", 16, 8),
      linear("transformer_blocks.3.audio_ff.net.0.proj", 32, 8),
      linear("audio_adaln_single.emb.timestep_embedder.linear_1", 16, 8),
      linear("adaln_single.linear", 16, 8),
  };
  AdapterFileInfo info;
  info.modules = {factor_pair("lora_unet_transformer_blocks_3_attn1_to_q", 4, 8, 16),
                  factor_pair("lora_unet_transformer_blocks_3_audio_to_video_attn_to_out_0", 4, 8, 16),
                  factor_pair("lora_unet_transformer_blocks_3_audio_ff_net_0_proj", 4, 8, 32),
                  factor_pair("lora_unet_audio_adaln_single_emb_timestep_embedder_linear_1", 4, 8, 16),
                  factor_pair("lora_unet_adaln_single_linear", 4, 8, 16)};
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.bound, std::size_t{5});
  ZT_CHECK(binding.problems.empty());
  const ModuleBinding* a = find_binding(binding, "lora_unet_audio_adaln_single_emb_timestep_embedder_linear_1");
  ZT_REQUIRE(a != nullptr);
  ZT_CHECK_EQ(a->target, "audio_adaln_single.emb.timestep_embedder.linear_1");
}

ZT_TEST(adapter_binding, a_container_called_to_out_reaches_its_first_entry) {
  const std::vector<FamilyModule> targets = {linear("transformer_blocks.0.attn1.to_out.0", 8, 16)};
  AdapterFileInfo info;
  info.modules = {factor_pair("diffusion_model.transformer_blocks.0.attn1.to_out", 4, 16, 8)};
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.bound, std::size_t{1});
  ZT_CHECK_EQ(binding.modules[0].target, "transformer_blocks.0.attn1.to_out.0");
}

ZT_TEST(adapter_binding, the_text_path_is_skipped_as_the_reference_skips_it_and_is_not_an_error) {
  const std::vector<FamilyModule> targets = {linear("transformer_blocks.0.attn1.to_q", 16, 8)};
  AdapterFileInfo info;
  info.modules = {factor_pair("diffusion_model.transformer_blocks.0.attn1.to_q", 4, 8, 16),
                  factor_pair("diffusion_model.text_embedding_projection.aggregate_embed", 4, 8, 16),
                  factor_pair("diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q", 4, 8, 16),
                  factor_pair("diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q", 4, 8, 16),
                  factor_pair("feature_extractor_linear.linear", 4, 8, 16),
                  factor_pair("embeddings_connector.transformer_1d_blocks.1.ff.net.2", 4, 8, 16)};
  info.deltas = {delta("diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.q_norm", false, {8})};
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.bound, std::size_t{1});
  ZT_CHECK_EQ(binding.skipped, std::size_t{6});
  ZT_CHECK_EQ(binding.missing + binding.mismatched, std::size_t{0});
  ZT_CHECK(binding.problems.empty());
  ZT_CHECK(check_adapter_binding(binding).empty());
  const ModuleBinding* skipped = find_binding(binding, "diffusion_model.text_embedding_projection.aggregate_embed");
  ZT_REQUIRE(skipped != nullptr);
  ZT_CHECK(skipped->fate == BindFate::Skipped);
}

ZT_TEST(adapter_binding, a_module_the_model_does_not_have_refuses_the_adapter) {
  const std::vector<FamilyModule> targets = {linear("transformer_blocks.0.attn1.to_q", 16, 8)};
  AdapterFileInfo info;
  info.modules = {factor_pair("diffusion_model.transformer_blocks.0.attn1.to_q", 4, 8, 16),
                  factor_pair("diffusion_model.caption_projection.linear_1", 4, 8, 16),
                  factor_pair("diffusion_model.transformer_blocks.40.attn1.to_q", 4, 8, 16)};
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.bound, std::size_t{1});
  ZT_CHECK_EQ(binding.missing, std::size_t{2});
  ZT_REQUIRE_EQ(binding.problems.size(), std::size_t{2});
  ZT_CHECK_EQ(binding.problems[0],
              "module 'diffusion_model.caption_projection.linear_1' is not one of the model's modules; it is likely this adapter was made for "
              "another model");
  const std::string verdict = check_adapter_binding(binding);
  ZT_CHECK(contains(verdict, "caption_projection.linear_1"));
  ZT_CHECK(contains(verdict, "(2 problems in all)"));
  const ModuleBinding* missing = find_binding(binding, "diffusion_model.transformer_blocks.40.attn1.to_q");
  ZT_REQUIRE(missing != nullptr);
  ZT_CHECK(missing->fate == BindFate::Missing);
  ZT_CHECK_EQ(missing->target, "transformer_blocks.40.attn1.to_q");  // the name that was looked for
}

ZT_TEST(adapter_binding, a_module_with_other_shapes_is_another_version_of_the_model) {
  const std::vector<FamilyModule> targets = {linear("adaln_single.linear", 36864, 4096), norm("transformer_blocks.0.attn1.q_norm", 8)};
  AdapterFileInfo info;
  info.modules = {factor_pair("diffusion_model.adaln_single.linear", 64, 4096, 24576),
                  factor_pair("diffusion_model.transformer_blocks.0.attn1.q_norm", 4, 8, 8)};
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.mismatched, std::size_t{2});
  ZT_CHECK_EQ(binding.bound, std::size_t{0});
  ZT_REQUIRE_EQ(binding.problems.size(), std::size_t{2});
  ZT_CHECK(contains(binding.problems[0], "the adapter's factors take 4096 inputs and give 24576 outputs"));
  ZT_CHECK(contains(binding.problems[0], "the model's module takes 4096 and gives 36864"));
  ZT_CHECK(contains(binding.problems[0], "another version of this model"));
  ZT_CHECK(contains(binding.problems[1], "the model's weight is [8], not a linear layer's"));
  const ModuleBinding* adaln = find_binding(binding, "diffusion_model.adaln_single.linear");
  ZT_REQUIRE(adaln != nullptr);
  ZT_CHECK(adaln->fate == BindFate::ShapeMismatch);
  ZT_CHECK_EQ(adaln->target, "adaln_single.linear");  // the module it named, so a report can show both sides
  ZT_CHECK(!check_adapter_binding(binding).empty());
}

ZT_TEST(adapter_binding, whole_tensor_deltas_are_checked_against_the_models_own_weight_and_bias) {
  const std::vector<FamilyModule> targets = {norm("transformer_blocks.0.attn1.q_norm", 8), linear("transformer_blocks.0.attn1.to_q", 16, 8, true),
                                             linear("transformer_blocks.0.attn1.to_k", 16, 8, false)};
  AdapterFileInfo info;
  info.deltas = {delta("diffusion_model.transformer_blocks.0.attn1.q_norm", false, {8}),   // fits
                 delta("diffusion_model.transformer_blocks.0.attn1.to_q", true, {16}),     // fits the bias
                 delta("diffusion_model.transformer_blocks.0.attn1.to_k", true, {16}),     // the module has no bias
                 delta("diffusion_model.transformer_blocks.0.attn1.to_q", false, {16, 9}), // the wrong weight shape
                 delta("diffusion_model.transformer_blocks.7.attn1.q_norm", false, {8})};  // no such module
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.bound, std::size_t{2});
  ZT_CHECK_EQ(binding.missing, std::size_t{2});
  ZT_CHECK_EQ(binding.mismatched, std::size_t{1});
  ZT_CHECK(any_problem_contains(binding, "bias delta of module 'diffusion_model.transformer_blocks.0.attn1.to_k': the model's module has no bias"));
  ZT_CHECK(any_problem_contains(binding, "weight delta of module 'diffusion_model.transformer_blocks.0.attn1.to_q': the delta is [16, 9] and the model's weight is [16, 8]"));
  ZT_CHECK(any_problem_contains(binding, "weight delta of module 'diffusion_model.transformer_blocks.7.attn1.q_norm' is not one of the model's modules"));
  const ModuleBinding* bias = find_binding(binding, "diffusion_model.transformer_blocks.0.attn1.to_q", BindKind::BiasDelta);
  ZT_REQUIRE(bias != nullptr);
  ZT_CHECK(bias->fate == BindFate::Bound);
}

ZT_TEST(adapter_binding, a_great_many_problems_are_summed_up_but_all_of_them_are_counted) {
  const std::vector<FamilyModule> targets = {linear("transformer_blocks.0.attn1.to_q", 16, 8)};
  AdapterFileInfo info;
  for (int i = 0; i < 40; ++i) info.modules.push_back(factor_pair("diffusion_model.nowhere." + std::to_string(i), 4, 8, 16));
  const AdapterBinding binding = bind(info, targets);
  ZT_CHECK_EQ(binding.missing, std::size_t{40});
  ZT_REQUIRE_EQ(binding.problems.size(), std::size_t{13});
  ZT_CHECK_EQ(binding.problems.back(), "and 28 more problems of the same kinds");
  ZT_CHECK(contains(check_adapter_binding(binding), "(40 problems in all)"));
}

ZT_TEST(adapter_binding, a_family_whose_naming_is_not_ported_says_so) {
  AdapterFileInfo info;
  const std::vector<FamilyModule> targets;
  for (const char* family : {"no_such_family", "unported_example"}) {
    Result<AdapterBinding> bound = bind_adapter(info, family, std::span<const FamilyModule>(targets.data(), targets.size()));
    ZT_REQUIRE(!bound);
    ZT_CHECK(bound.error().code == Errc::Unsupported);
    ZT_CHECK(contains(bound.error().message, "is not ported yet"));
    ZT_CHECK(contains(bound.error().message, family));
  }
  ZT_CHECK(adapter_naming_known("ltx25_distilled"));
  ZT_CHECK(adapter_naming_known("ltx2_5_distilled"));
  ZT_CHECK(adapter_naming_known("wan22"));
  ZT_CHECK(!adapter_naming_known("no_such_family"));
}

ZT_TEST(adapter_binding, wan22_adapter_naming_maps_diffusers_and_kohya_and_skips_incompatible_layers) {
  const std::vector<FamilyModule> targets = {
      linear("blocks.0.self_attn.q", 5120, 5120),
      linear("blocks.1.cross_attn.k", 5120, 5120),
      linear("blocks.2.self_attn.v", 5120, 5120),
      linear("blocks.3.self_attn.o", 5120, 5120),
      linear("blocks.4.ffn.0", 13824, 5120),
  };

  AdapterFileInfo info;
  // 1. Direct/PEFT spelling with diffusion_model prefix
  info.modules.push_back(factor_pair("diffusion_model.blocks.0.self_attn.q", 8, 5120, 5120));
  // 2. Kohya lora_unet spelling
  info.modules.push_back(factor_pair("lora_unet_blocks_1_cross_attn_k", 8, 5120, 5120));
  // 3. Diffusers .to_v spelling
  info.modules.push_back(factor_pair("transformer.blocks.2.self_attn.to_v", 8, 5120, 5120));
  // 4. Diffusers .to_out.0 spelling
  info.modules.push_back(factor_pair("blocks.3.self_attn.to_out.0", 8, 5120, 5120));
  // 5. Kohya ffn spelling
  info.modules.push_back(factor_pair("lora_unet_blocks_4_ffn_0", 8, 5120, 13824));
  // 6. Dropped I2V conditioning layers (cross_attn.k_img, img_emb)
  info.modules.push_back(factor_pair("diffusion_model.blocks.0.cross_attn.k_img", 8, 5120, 5120));
  info.modules.push_back(factor_pair("lora_unet_img_emb_proj", 8, 5120, 5120));
  // 7. Strip .default.
  info.modules.push_back(factor_pair("diffusion_model.blocks.0.self_attn.q.default", 8, 5120, 5120));

  Result<AdapterBinding> bound = bind_adapter(info, "wan22", targets);
  ZT_REQUIRE_OK(bound);
  const AdapterBinding& b = bound.value();
  ZT_CHECK_EQ(b.bound, std::size_t{6});
  ZT_CHECK_EQ(b.skipped, std::size_t{2});
  ZT_CHECK_EQ(b.missing, std::size_t{0});
  ZT_CHECK_EQ(b.mismatched, std::size_t{0});
  ZT_CHECK(check_adapter_binding(b).empty());
}

ZT_TEST(adapter_binding, a_component_file_is_read_through_its_key_rule) {
  const std::filesystem::path file = write_checkpoint(zt::scratch_dir() / "binding_transformer.safetensors", miniature_transformer());
  Result<std::vector<FamilyModule>> modules = component_modules(kFamily, "transformer", file);
  ZT_REQUIRE_OK(modules);
  // The sidecars (.weight_scale, .comfy_quant), the parameter table and the other component's tensor are not modules; the wrapper prefix
  // is the key rule's to remove; the bias is attached to its weight; the order is by name.
  ZT_REQUIRE_EQ(modules.value().size(), std::size_t{3});
  const FamilyModule& norm_module = modules.value()[0];
  const FamilyModule& out_module = modules.value()[1];
  const FamilyModule& q_module = modules.value()[2];
  ZT_CHECK_EQ(norm_module.name, "transformer_blocks.0.attn1.q_norm");
  ZT_CHECK(norm_module.weight_dtype == DType::BF16);
  ZT_CHECK(norm_module.weight_dims == std::vector<std::uint64_t>{8});
  ZT_CHECK(norm_module.bias_dims.empty());
  ZT_CHECK_EQ(out_module.name, "transformer_blocks.0.attn1.to_out.0");
  ZT_CHECK_EQ(q_module.name, "transformer_blocks.0.attn1.to_q");
  ZT_CHECK(q_module.weight_dtype == DType::I8);
  ZT_CHECK((q_module.weight_dims == std::vector<std::uint64_t>{8, 4}));
  ZT_CHECK(q_module.bias_dims == std::vector<std::uint64_t>{8});

  Result<std::vector<FamilyModule>> no_rule = component_modules(kFamily, "no_such_component", file);
  ZT_REQUIRE(!no_rule);
  ZT_CHECK(no_rule.error().code == Errc::InvalidArgument);
  ZT_CHECK(contains(no_rule.error().message, "no_such_component"));

  Result<std::vector<FamilyModule>> absent = component_modules(kFamily, "transformer", zt::scratch_dir() / "binding_absent.safetensors");
  ZT_REQUIRE(!absent);
  ZT_CHECK(contains(absent.error().message, "binding_absent.safetensors"));
}

ZT_TEST(adapter_binding, the_family_finds_its_adapter_component_by_name_under_the_checkpoint_root) {
  ZT_CHECK_EQ(std::string(adapter_component("ltx25_distilled")), "transformer");
  ZT_CHECK_EQ(std::string(adapter_component("ltx2_5_distilled")), "transformer");
  ZT_CHECK_EQ(std::string(adapter_component("h3_fl2va")), "transformer");
  ZT_CHECK_EQ(std::string(adapter_component("h3_fasth3_omni")), "transformer");
  ZT_CHECK(adapter_component("no_such_family").empty());

  const std::filesystem::path root = zt::scratch_dir() / "binding_root";
  write_checkpoint(root / "ltx_video" / "ltx_2_5" / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors", miniature_transformer());
  Result<std::vector<FamilyModule>> modules = family_adapter_modules("ltx25_distilled", root);
  ZT_REQUIRE_OK(modules);
  ZT_CHECK_EQ(modules.value().size(), std::size_t{3});

  Result<std::vector<FamilyModule>> empty_root = family_adapter_modules("ltx25_distilled", zt::scratch_dir() / "binding_empty_root");
  ZT_REQUIRE(!empty_root);
  ZT_CHECK(empty_root.error().code == Errc::NotFound);
  ZT_CHECK(contains(empty_root.error().message, "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"));

  Result<std::vector<FamilyModule>> unknown = family_adapter_modules("no_such_family", root);
  ZT_REQUIRE(!unknown);
  ZT_CHECK(unknown.error().code == Errc::InvalidArgument);
}

ZT_TEST(adapter_binding, a_file_read_by_the_reader_binds_against_a_component_file_read_by_the_binder) {
  // The two halves together, on files: an adapter written with the trainers' spelling, a norm delta and a bias delta, against the miniature
  // transformer. This is the path the engine takes before it applies anything.
  const std::filesystem::path checkpoint = write_checkpoint(zt::scratch_dir() / "binding_pair_checkpoint.safetensors", miniature_transformer());
  const std::vector<Tensor> adapter = {
      {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight", "BF16", {2, 4}},
      {"diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight", "BF16", {8, 2}},
      {"diffusion_model.transformer_blocks.0.attn1.to_q.diff_b", "BF16", {8}},
      {"diffusion_model.transformer_blocks.0.attn1.q_norm.diff", "BF16", {8}},
      {"diffusion_model.text_embedding_projection.aggregate_embed.lora_A.weight", "BF16", {2, 4}},
      {"diffusion_model.text_embedding_projection.aggregate_embed.lora_B.weight", "BF16", {8, 2}},
  };
  const std::filesystem::path adapter_file = write_checkpoint(zt::scratch_dir() / "binding_pair_adapter.safetensors", adapter);

  Result<AdapterFileInfo> info = inspect_adapter_file(adapter_file);
  ZT_REQUIRE_OK(info);
  ZT_CHECK(info.value().problems.empty());
  Result<std::vector<FamilyModule>> modules = component_modules(kFamily, "transformer", checkpoint);
  ZT_REQUIRE_OK(modules);
  Result<AdapterBinding> binding = bind_adapter(info.value(), kFamily, modules.value());
  ZT_REQUIRE_OK(binding);
  ZT_CHECK_EQ(binding.value().bound, std::size_t{3});    // the to_q factors, its bias delta, the norm delta
  ZT_CHECK_EQ(binding.value().skipped, std::size_t{1});  // the text projection
  ZT_CHECK(check_adapter_binding(binding.value()).empty());
}

ZT_TEST(adapter_binding, ltx25_uncensored_ltx23_and_sulphur_share_the_ltx_adapter_naming) {
  for (const char* family : {"ltx25_uncensored", "ltx23_distilled", "ltx23_uncensored", "sulphur"}) {
    ZT_CHECK(adapter_naming_known(family));
    ZT_CHECK_EQ(std::string(adapter_component(family)), "transformer");
  }
}

ZT_TEST(adapter_binding, h3_families_report_adapter_naming_known_and_transformer_component) {
  for (const char* family : {"h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fasth3_omni_w4a8"}) {
    ZT_CHECK(adapter_naming_known(family));
    ZT_CHECK_EQ(std::string(adapter_component(family)), "transformer");
  }
}
