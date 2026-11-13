// Tests for the Wan 2.2 Image2Video 14B family in native/models (Z-832): the component and file tables, the
// identity key rules every component is bound with, the section 7.3 declarations, the family registry the
// manifest tools use, and a manifest seeded from and verified against a synthetic three-file set.
//
// The family is two diffusion-transformer experts (high noise, low noise) and the UMT5-XXL text encoder; the VAE
// is loaded separately and is not in the file set. Every checkpoint stores the model's own parameter names (the
// quanto int8 pair "<name>._data" / "<name>._scale" included), so the binding is the identity rule. Tests that
// need the real checkpoints live in models_real_test.cpp.
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../formats/fixtures.hpp"
#include "wan22_sampler_golden.hpp"
#include "zethus/models/key_rules.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/models/wan22.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;
using fixtures::make_tensor;

namespace {

using Pair = std::pair<std::string, std::string>;  // (target, source)

struct Mapped {
  std::vector<Pair> pairs;  // sorted
  std::uint32_t skipped = 0;
  bool passthrough = false;
};

Mapped run(const KeyRule& rule, const std::vector<std::string>& names) {
  std::vector<std::string_view> views(names.begin(), names.end());
  const MappedNames m = map_names(rule, views);
  Mapped out;
  for (const NameMapping& nm : m.mappings) out.pairs.emplace_back(nm.target, names[nm.source]);
  std::sort(out.pairs.begin(), out.pairs.end());
  out.skipped = m.skipped;
  out.passthrough = m.passthrough;
  return out;
}

const KeyRule& rule(wan22::Component c) { return wan22::rule_for(c); }

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

}  // namespace

// ------------------------------------------------------------------------------------------- tables

ZT_TEST(wan22, the_component_and_file_tables_agree) {
  const std::span<const wan22::ComponentSpec> comps = wan22::components();
  const std::span<const wan22::FileSpec> files = wan22::files();
  ZT_REQUIRE_EQ(comps.size(), 3u);
  ZT_REQUIRE_EQ(files.size(), 3u);
  for (std::size_t i = 0; i < comps.size(); ++i) {
    ZT_CHECK_EQ(std::string(comps[i].id), std::string(files[i].id));
    ZT_CHECK(wan22::find_component(comps[i].id) == &comps[i]);
    ZT_CHECK_EQ(std::string(wan22::spec_of(comps[i].component).id), std::string(comps[i].id));
    ZT_CHECK(comps[i].shipped);

    // a path is relative, forward-slashed and names a safetensors file
    const std::string_view path = files[i].path;
    ZT_CHECK(path.size() > 12 && path.substr(path.size() - 12) == ".safetensors");
    ZT_CHECK(path.front() != '/' && path.find('\\') == std::string_view::npos && path.find("..") == std::string_view::npos);
  }
  ZT_CHECK_EQ(std::string(comps[0].id), std::string("high"));
  ZT_CHECK_EQ(std::string(comps[1].id), std::string("low"));
  ZT_CHECK_EQ(std::string(comps[2].id), std::string("text_encoder"));
  ZT_CHECK(wan22::find_component("vocoder") == nullptr);  // an LTX component, not this family's
  ZT_CHECK(wan22::find_component("transformer") == nullptr);  // the experts are "high" and "low", not one transformer
  ZT_CHECK(wan22::find_component("") == nullptr);

  // every component is bound by the identity rule: the checkpoints store the model's own names
  for (const wan22::ComponentSpec& c : comps) {
    ZT_CHECK_EQ(std::string(rule(c.component).name()), std::string("IDENTITY"));
    ZT_CHECK(rule(c.component).kind() == KeyRule::Kind::Identity);
  }
}

ZT_TEST(wan22, the_file_set_is_the_one_the_engine_lists) {
  const std::string text = read_text(repo_file("backend/app/engine/engine_bridge.py"));
  ZT_REQUIRE(!text.empty());
  // The family's own entry. wan22 has no "model_type" key, so the entry runs to the next family's opening brace.
  const std::size_t begin = text.find("\"wan22\": {");
  ZT_REQUIRE(begin != std::string::npos);
  const std::size_t end = text.find("\"h3_eros\": {", begin);
  ZT_REQUIRE(end != std::string::npos);
  const std::string entry = text.substr(begin, end - begin);
  for (const wan22::FileSpec& f : wan22::files()) {
    const std::string line = "\"" + std::string(f.id) + "\": \"" + std::string(f.path) + "\"";
    if (entry.find(line) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, "engine_bridge.py's wan22 entry no longer lists " + line + " (family table drift)");
    }
  }
}

// ----------------------------------------------------------------------------------------- the rules

ZT_TEST(wan22_rules, every_component_keeps_every_name) {
  // the quanto int8 weight-only pair, the modulation table, the patch embedding and a plain bias: all kept as they are
  const std::vector<std::string> names = {"patch_embedding.weight",
                                          "blocks.0.modulation",
                                          "blocks.0.self_attn.q.weight._data",
                                          "blocks.0.self_attn.q.weight._scale",
                                          "blocks.0.self_attn.q.bias",
                                          "blocks.0.norm3.weight",
                                          "head.head.weight"};
  for (const wan22::Component c : {wan22::Component::High, wan22::Component::Low, wan22::Component::TextEncoder}) {
    const Mapped m = run(rule(c), names);
    ZT_CHECK_EQ(m.pairs.size(), names.size());
    ZT_CHECK_EQ(m.skipped, 0u);
    ZT_CHECK(!m.passthrough);
    for (const Pair& p : m.pairs) ZT_CHECK_EQ(p.first, p.second);
  }

  // an empty file maps nothing and skips nothing
  const Mapped empty = run(rule(wan22::Component::High), {});
  ZT_CHECK_EQ(empty.pairs.size(), 0u);
  ZT_CHECK_EQ(empty.skipped, 0u);
}

// ------------------------------------------------------------------------------------ section 7.3 fields

ZT_TEST(wan22_family, the_family_declares_the_engines_contract) {
  const ManifestFamilyFields f = wan22_family_fields();
  ZT_CHECK_EQ(f.scheduler, std::string("shifted_flow_16_steps_unipc"));

  const auto& sigmas = wan22_sampler_golden::cases.front().sigmas;
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), sigmas.size());
  for (std::size_t i = 0; i < sigmas.size(); ++i) {
    ZT_CHECK(f.stage_1_sigmas[i] == static_cast<double>(sigmas[i]));
    if (i > 0) ZT_CHECK(f.stage_1_sigmas[i] < f.stage_1_sigmas[i - 1]);
  }
  ZT_CHECK(f.stage_2_sigmas.empty());
  ZT_CHECK(f.stage_2_compact_sigmas.empty());
  ZT_CHECK(f.shift == 5.0);
  ZT_CHECK(f.audio_shift == 0.0);  // no audio stream

  // the clip grid and rate are the engine's family table; the frame minimum is the grid's first step above the offset
  ZT_CHECK(f.fps == 16.0);
  ZT_CHECK_EQ(f.size_snap, 16u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{4, 1}));
  ZT_CHECK_EQ(f.frame_min, 5u);
  ZT_CHECK_EQ(f.audio_sample_rate, 0u);
  ZT_CHECK_EQ(f.min_abi, std::string("1.18"));  // DIV_ROWS and FINITE_ROWS: the VAE de-scaling and the finite guards
  ZT_CHECK((f.attention_modes == std::vector<std::string>{"sdpa"}));
  ZT_CHECK((f.cache_modes == std::vector<std::string>{"none"}));
  ZT_CHECK(f.golden_workloads.empty());  // none exists yet: the family cannot be qualified past build_verified
  // what the implemented F32 pipeline runs, value for value: the dense blocks, the device int8 decode
  // (so no gemm.int8), the causal-VAE conv stack, and the ABI 1.18 row operations
  const std::vector<std::string> wanted{"gemm",           "op.row_norm",      "op.bias_add",       "op.gelu_tanh",
                                        "op.softmax_rows", "op.heads_split",   "op.heads_merge",    "op.gated_residual",
                                        "op.add",          "op.depth_to_space", "op.conv",          "op.conv_transpose",
                                        "op.mul",          "op.convert_rows",  "op.dequant_int8",   "op.div_rows",
                                        "op.finite_rows"};
  ZT_CHECK(f.backend_capabilities == wanted);
  const auto offers = [&f](const char* capability) {
    return std::find(f.backend_capabilities.begin(), f.backend_capabilities.end(), capability) != f.backend_capabilities.end();
  };
  ZT_CHECK(!offers("gemm.int8"));      // the quanto int8 pairs decode on the device into BF16/F32 weights
  ZT_CHECK(!offers("op.flash_attn"));  // the attention is the dense composition, not a fused kernel

  // the quantization of the three components it loads, in file order, all quanto int8 weight-only
  const std::span<const wan22::FileSpec> files = wan22::files();
  ZT_REQUIRE_EQ(f.quant.size(), files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    ZT_CHECK_EQ(f.quant[i].first, std::string(files[i].id));
    ZT_CHECK_EQ(f.quant[i].second, std::string("quanto_int8"));
  }

  // declared whole, it survives a manifest round trip value for value (the quant map names the three components)
  Manifest m;
  m.family = "wan22";
  m.family_fields = f;
  for (const wan22::FileSpec& file : files) {
    ManifestComponent c;
    c.id = std::string(file.id);
    c.path = std::string(file.path);
    c.rule = "IDENTITY";
    c.file_size = 1;
    c.tensor_count = 1;
    c.tensor_table_sha256 = std::string(64, 'a');
    c.binding_count = 1;
    c.binding_table_sha256 = std::string(64, 'b');
    m.components.push_back(c);
  }
  const std::string text = manifest_to_json(m);
  ZT_CHECK(text.find("\"stage_2\"") == std::string::npos);
  ZT_CHECK(text.find("\"shift\": 5") != std::string::npos);
  ZT_CHECK(text.find("\"audio_shift\"") == std::string::npos);  // not declared: there is no audio stream
  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_CHECK_EQ(manifest_to_json(*back), text);
  ZT_REQUIRE(back->family_fields.has_value());
  ZT_CHECK(back->family_fields->stage_1_sigmas == f.stage_1_sigmas);
  ZT_CHECK(back->family_fields->quant == f.quant);
  ZT_CHECK(back->family_fields->shift == 5.0 && back->family_fields->audio_shift == 0.0);
  ZT_CHECK(back->family_fields->attention_modes == f.attention_modes);
  ZT_CHECK_EQ(back->family_fields->min_abi, std::string("1.18"));
}

ZT_TEST(wan22_family, the_registry_binds_the_family_with_its_own_rules) {
  const std::vector<FamilyComponent> list = family_components("wan22");
  ZT_REQUIRE_EQ(list.size(), 3u);
  ZT_CHECK_EQ(std::string(list[0].id), std::string("high"));
  ZT_CHECK_EQ(std::string(list[1].id), std::string("low"));
  ZT_CHECK_EQ(std::string(list[2].id), std::string("text_encoder"));
  for (const FamilyComponent& c : list) ZT_CHECK(c.shipped);

  // the rule of a component is the family's own object
  ZT_CHECK(component_rule("wan22", "high") == &wan22::rule_for(wan22::Component::High));
  ZT_CHECK(component_rule("wan22", "low") == &wan22::rule_for(wan22::Component::Low));
  ZT_CHECK(component_rule("wan22", "text_encoder") == &wan22::rule_for(wan22::Component::TextEncoder));
  ZT_CHECK(component_rule("wan22", "vocoder") == nullptr);  // not this family's
  ZT_CHECK(component_rule("wan22", "transformer") == nullptr);
  ZT_CHECK(component_rule("nonsense", "high") == nullptr);
}

ZT_TEST(wan22_family, the_committed_manifest_declares_what_the_seeder_writes) {
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/wan22.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, std::string("wan22"));
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  const ManifestFamilyFields seeded = wan22_family_fields();
  ZT_CHECK_EQ(f.scheduler, seeded.scheduler);
  ZT_CHECK(f.stage_1_sigmas == seeded.stage_1_sigmas);
  ZT_CHECK(f.stage_2_sigmas.empty() && f.stage_2_compact_sigmas.empty());
  ZT_CHECK(f.shift == seeded.shift && f.audio_shift == 0.0);
  ZT_CHECK(f.fps == seeded.fps);
  ZT_CHECK_EQ(f.size_snap, seeded.size_snap);
  ZT_CHECK(f.frame_formula == seeded.frame_formula);
  ZT_CHECK_EQ(f.frame_min, seeded.frame_min);
  ZT_CHECK_EQ(f.audio_sample_rate, 0u);
  ZT_CHECK(f.quant == seeded.quant);
  ZT_CHECK_EQ(f.min_abi, seeded.min_abi);
  ZT_CHECK(f.backend_capabilities == seeded.backend_capabilities);
  ZT_CHECK(f.golden_workloads.empty());  // no golden yet: the family cannot be qualified past build_verified
  ZT_CHECK(f.attention_modes == seeded.attention_modes);
  ZT_CHECK(f.cache_modes == seeded.cache_modes);
}

// ----------------------------------------------------------------------------------- a synthetic set

namespace {

// A file set shaped like the family's: the three files at the paths the family lists, each holding names the
// identity rule keeps (the quanto int8 pair among them).
void write_wan22_set(const std::filesystem::path& root, bool extra_low_tensor = false) {
  const auto put = [&](std::string_view relative, const std::vector<fixtures::Tensor>& tensors) {
    const std::filesystem::path path = root / std::string(relative);
    std::filesystem::create_directories(path.parent_path());
    zt::write_file(path, fixtures::build_file(tensors));
  };
  put("wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors",
      {make_tensor("patch_embedding.weight", DType::F32, {2, 2}, 1),
       make_tensor("blocks.0.modulation", DType::BF16, {1, 6, 2}, 2),
       make_tensor("blocks.0.self_attn.q.weight._data", DType::I8, {4, 4}, 3),
       make_tensor("blocks.0.self_attn.q.weight._scale", DType::BF16, {4, 1}, 4)});
  std::vector<fixtures::Tensor> low = {make_tensor("patch_embedding.weight", DType::F32, {2, 2}, 5),
                                       make_tensor("blocks.0.self_attn.q.weight._data", DType::I8, {4, 4}, 6),
                                       make_tensor("blocks.0.self_attn.q.weight._scale", DType::BF16, {4, 1}, 7)};
  if (extra_low_tensor) low.push_back(make_tensor("blocks.0.ffn.0.bias", DType::F32, {2}, 8));
  put("wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors", low);
  put("umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors",
      {make_tensor("shared.weight", DType::BF16, {4, 4}, 9),
       make_tensor("encoder.block.0.layer.0.SelfAttention.q.weight._data", DType::I8, {4, 4}, 10),
       make_tensor("encoder.block.0.layer.0.SelfAttention.q.weight._scale", DType::BF16, {4, 1}, 11)});
}

}  // namespace

ZT_TEST(wan22_family, a_synthetic_file_set_seeds_and_verifies) {
  const std::filesystem::path root = zt::scratch_dir() / "wan22_set";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  write_wan22_set(root);

  const Result<Manifest> seeded = seed_manifest("wan22", root, true);
  ZT_REQUIRE_OK(seeded);
  ZT_CHECK_EQ(seeded->family, std::string("wan22"));
  ZT_REQUIRE(seeded->family_fields.has_value());
  ZT_CHECK_EQ(seeded->family_fields->stage_1_sigmas.size(), 17u);
  ZT_REQUIRE_EQ(seeded->components.size(), 3u);
  const std::span<const wan22::FileSpec> files = wan22::files();
  for (std::size_t i = 0; i < files.size(); ++i) {
    ZT_CHECK_EQ(seeded->components[i].id, std::string(files[i].id));
    ZT_CHECK_EQ(seeded->components[i].path, std::string(files[i].path));
    ZT_CHECK_EQ(seeded->components[i].file_sha256.size(), 64u);
  }

  // each component records the identity rule, and what it did to its file: every name kept, nothing skipped
  const ManifestComponent* high = seeded->find("high");
  ZT_REQUIRE(high != nullptr);
  ZT_CHECK_EQ(high->rule, std::string("IDENTITY"));
  ZT_CHECK_EQ(high->tensor_count, 4u);
  ZT_CHECK_EQ(high->binding_count, 4u);
  ZT_CHECK_EQ(high->skipped, 0u);
  ZT_CHECK(!high->passthrough);
  ZT_CHECK(high->config_sha256.empty());  // the file carries no embedded config

  const ManifestComponent* low = seeded->find("low");
  ZT_REQUIRE(low != nullptr);
  ZT_CHECK_EQ(low->rule, std::string("IDENTITY"));
  ZT_CHECK_EQ(low->tensor_count, 3u);
  ZT_CHECK_EQ(low->binding_count, 3u);

  const ManifestComponent* text = seeded->find("text_encoder");
  ZT_REQUIRE(text != nullptr);
  ZT_CHECK_EQ(text->rule, std::string("IDENTITY"));
  ZT_CHECK_EQ(text->binding_count, 3u);

  // the manifest reads back as it was written
  const std::string json_text = manifest_to_json(*seeded);
  const Result<Manifest> parsed = parse_manifest(json_text);
  ZT_REQUIRE_OK(parsed);
  ZT_CHECK_EQ(manifest_to_json(*parsed), json_text);

  // verified against the files it came from, with and without the whole-file digest, every component matches
  for (const bool with_digest : {true, false}) {
    const std::vector<ComponentVerdict> verdicts = verify_manifest(*seeded, root, with_digest);
    ZT_REQUIRE_EQ(verdicts.size(), 3u);
    for (const ComponentVerdict& v : verdicts) {
      ZT_CHECK(v.verdict == Verdict::Match);
      ZT_CHECK(v.problems.empty());
    }
  }

  // one file changes: that component is reported and the others are not
  write_wan22_set(root, /*extra_low_tensor=*/true);
  const std::vector<ComponentVerdict> changed = verify_manifest(*seeded, root, false);
  ZT_REQUIRE_EQ(changed.size(), 3u);
  for (const ComponentVerdict& v : changed) {
    ZT_CHECK(v.verdict == (v.id == "low" ? Verdict::Mismatch : Verdict::Match));
    if (v.id == "low") ZT_CHECK(!v.problems.empty());
  }

  // the rules a manifest is verified with are its family's: a family nobody has rules for fails every component
  Manifest alien = *seeded;
  alien.family = "nonsense";
  for (const ComponentVerdict& v : verify_manifest(alien, root, false)) {
    ZT_CHECK(v.verdict == Verdict::Failed);
    ZT_REQUIRE(!v.problems.empty());
    ZT_CHECK(v.problems[0].find("no key rules are defined for the family 'nonsense'") != std::string::npos);
  }
  // and a component the family does not have is refused by name, not bound by another family's rule
  Manifest foreign = *seeded;
  foreign.components.push_back(foreign.components.front());
  foreign.components.back().id = "vocoder";
  const std::vector<ComponentVerdict> foreign_verdicts = verify_manifest(foreign, root, false);
  ZT_REQUIRE_EQ(foreign_verdicts.size(), 4u);
  ZT_CHECK(foreign_verdicts.back().verdict == Verdict::Failed);
  ZT_CHECK(foreign_verdicts.back().problems[0].find("no key rule is defined for component 'vocoder'") != std::string::npos);
}

ZT_TEST(wan22_family, seeding_names_what_is_wrong) {
  const std::filesystem::path empty_root = zt::scratch_dir() / "wan22_empty_root";
  std::filesystem::remove_all(empty_root);
  std::filesystem::create_directories(empty_root);
  ZT_CHECK_ERR_MSG(seed_manifest("wan22", empty_root, false), Errc::NotFound,
                   "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors");
  // the wrapper is the same call
  ZT_CHECK_ERR_MSG(seed_wan22(empty_root, false), Errc::NotFound, "cannot find");
}