// Tests for the MiniMax H3 FL2VA family in native/models: the key rules, the file table, the section 7.3
// declarations, the family registry the manifest tools use, and a manifest seeded from and verified against a
// synthetic file set.
//
// The key rules are checked the way the LTX ones are (models_test.cpp): hand-written expectations that state
// the reference behaviour in plain terms, a replay of cases the Python oracle produced by running the REFERENCE
// functions (native/tests/oracle/h3_oracle.py golden), and a check that the file set matches the engine's own
// family table. Tests that need the real checkpoints live in models_real_test.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/key_rules.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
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

const KeyRule& rule(h3::Component c) { return h3::rule_for(c); }

// "target<-source" lines, so a failure shows the whole difference.
std::string text_of(const std::vector<Pair>& pairs) {
  std::string out;
  for (const Pair& p : pairs) out += p.first + " <- " + p.second + "\n";
  return out;
}

// What one name becomes under a rule that looks at each name on its own.
std::string target_of(const KeyRule& r, const std::string& name) {
  const Mapped m = run(r, {name});
  ZT_REQUIRE_EQ(m.pairs.size(), 1u);
  return m.pairs[0].first;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

SafetensorsIndex index_of(const std::vector<fixtures::Tensor>& tensors) {
  const std::vector<std::uint8_t> file = fixtures::build_file(tensors);
  Result<SafetensorsIndex> ix = parse_safetensors_header(fixtures::as_bytes(file), file.size());
  ZT_REQUIRE_OK(ix);
  return std::move(ix).value();
}

}  // namespace

// ------------------------------------------------------------------------------------------- tables

ZT_TEST(h3, the_component_and_file_tables_agree) {
  const std::span<const h3::ComponentSpec> comps = h3::components();
  const std::span<const h3::FileSpec> files = h3::fl2va_files();
  ZT_REQUIRE_EQ(comps.size(), 6u);
  ZT_REQUIRE_EQ(files.size(), 6u);
  for (std::size_t i = 0; i < comps.size(); ++i) {
    ZT_CHECK_EQ(std::string(comps[i].id), std::string(files[i].id));
    ZT_CHECK(h3::find_component(comps[i].id) == &comps[i]);
    ZT_CHECK_EQ(std::string(h3::spec_of(comps[i].component).id), std::string(comps[i].id));
    ZT_CHECK(comps[i].shipped);

    // a path is relative, forward-slashed and names a safetensors file
    const std::string_view path = files[i].path;
    ZT_CHECK(path.size() > 12 && path.substr(path.size() - 12) == ".safetensors");
    ZT_CHECK(path.front() != '/' && path.find('\\') == std::string_view::npos && path.find("..") == std::string_view::npos);
  }
  ZT_CHECK(h3::find_component("vocoder") == nullptr);  // an LTX component, not this family's
  ZT_CHECK(h3::find_component("") == nullptr);

  ZT_CHECK_EQ(std::string(rule(h3::Component::Transformer).name()), std::string("H3_STRIP_WRAPPERS"));
  ZT_CHECK_EQ(std::string(rule(h3::Component::VedaPredictor).name()), std::string("H3_STRIP_WRAPPERS"));
  ZT_CHECK_EQ(std::string(rule(h3::Component::TextEncoder).name()), std::string("H3_STRIP_TEXT_ENCODER_WRAPPER"));
  ZT_CHECK_EQ(std::string(rule(h3::Component::VideoVae).name()), std::string("H3_VIDEO_VAE_PREPROCESS"));
  ZT_CHECK_EQ(std::string(rule(h3::Component::AudioVae).name()), std::string("H3_AUDIO_VAE_PREPROCESS"));
  ZT_CHECK_EQ(std::string(rule(h3::Component::LatentUpscaler).name()), std::string("IDENTITY"));
  ZT_CHECK(rule(h3::Component::Transformer).kind() == KeyRule::Kind::Function);
  ZT_CHECK(rule(h3::Component::LatentUpscaler).kind() == KeyRule::Kind::Identity);
}

ZT_TEST(h3, the_file_set_is_the_one_the_engine_lists) {
  const std::string text = read_text(repo_file("backend/app/engine/engine_bridge.py"));
  ZT_REQUIRE(!text.empty());
  // The family's own entry, not a later family that lists some of the same files.
  const std::size_t begin = text.find("\"h3_fl2va\": {");
  ZT_REQUIRE(begin != std::string::npos);
  const std::size_t end = text.find("\"model_type\": \"minimax_h3_fl2va\"", begin);
  ZT_REQUIRE(end != std::string::npos);
  const std::string entry = text.substr(begin, end - begin);
  for (const h3::FileSpec& f : h3::fl2va_files()) {
    const std::string line = "\"" + std::string(f.id) + "\": \"" + std::string(f.path) + "\"";
    if (entry.find(line) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, "engine_bridge.py's h3_fl2va entry no longer lists " + line + " (family table drift)");
    }
  }
}

// ----------------------------------------------------------------------------------------- the rules

ZT_TEST(h3_rules, the_transformer_loses_its_wrapper_and_moves_its_attention_modules) {
  const KeyRule& r = rule(h3::Component::Transformer);
  // one of the two export prefixes, once
  ZT_CHECK_EQ(target_of(r, "model.diffusion_model.final_layer.video_out.weight"), "final_layer.video_out.weight");
  ZT_CHECK_EQ(target_of(r, "diffusion_model.final_layer.video_out.weight"), "final_layer.video_out.weight");
  ZT_CHECK_EQ(target_of(r, "model.diffusion_model.diffusion_model.y"), "diffusion_model.y");
  ZT_CHECK_EQ(target_of(r, "model.model.diffusion_model.x"), "model.model.diffusion_model.x");  // not at the start
  ZT_CHECK_EQ(target_of(r, "final_layer.video_out.weight"), "final_layer.video_out.weight");

  // under transformer_blocks., the three attention modules gain the "vdn" level and the key moves under blocks.
  ZT_CHECK_EQ(target_of(r, "model.diffusion_model.transformer_blocks.3.attn.linear_attention.qkv.weight"),
              "blocks.3.attn.vdn.linear_attention.qkv.weight");
  ZT_CHECK_EQ(target_of(r, "diffusion_model.transformer_blocks.0.attn.softmax_gate.w"), "blocks.0.attn.vdn.softmax_gate.w");
  ZT_CHECK_EQ(target_of(r, "transformer_blocks.1.attn.to_out_linear.bias"), "blocks.1.attn.vdn.to_out_linear.bias");

  // a transformer_blocks. key that names none of them keeps its name, wrapper stripped or not
  ZT_CHECK_EQ(target_of(r, "transformer_blocks.2.ff.net.0.proj.weight"), "transformer_blocks.2.ff.net.0.proj.weight");
  ZT_CHECK_EQ(target_of(r, "model.diffusion_model.transformer_blocks.2.ff.net.0.proj.weight"),
              "transformer_blocks.2.ff.net.0.proj.weight");

  // near misses stay as they are: already moved, not under transformer_blocks., no dot before "attn"
  ZT_CHECK_EQ(target_of(r, "blocks.5.attn.vdn.linear_attention.q"), "blocks.5.attn.vdn.linear_attention.q");
  ZT_CHECK_EQ(target_of(r, "x.attn.linear_attention.y"), "x.attn.linear_attention.y");
  ZT_CHECK_EQ(target_of(r, "attn.linear_attention.q"), "attn.linear_attention.q");
  ZT_CHECK_EQ(target_of(r, "transformer_blocks.2attn.linear_attention.q"), "transformer_blocks.2attn.linear_attention.q");

  // the modules are tried in order and only the first that the key contains is renamed ...
  ZT_CHECK_EQ(target_of(r, "transformer_blocks.4.attn.linear_attention.a.attn.softmax_gate.b"),
              "blocks.4.attn.vdn.linear_attention.a.attn.softmax_gate.b");
  // ... but every occurrence of that one is
  ZT_CHECK_EQ(target_of(r, "transformer_blocks.6.attn.to_out_linear.x.attn.to_out_linear.y"),
              "blocks.6.attn.vdn.to_out_linear.x.attn.vdn.to_out_linear.y");

  // every name is taken: nothing is skipped and nothing passes through
  const Mapped m = run(r, {"model.diffusion_model.a", "diffusion_model.b", "c"});
  ZT_CHECK_EQ(m.pairs.size(), 3u);
  ZT_CHECK_EQ(m.skipped, 0u);
  ZT_CHECK(!m.passthrough);
}

ZT_TEST(h3_rules, the_veda_predictor_is_bound_the_way_the_transformer_is) {
  const std::vector<std::string> names = {"diffusion_model.transformer_blocks.0.attn.softmax_gate.w",
                                          "model.diffusion_model.transformer_blocks.1.attn.linear_attention.p",
                                          "model.diffusion_model.heads.0.weight", "plain.name"};
  ZT_CHECK_EQ(text_of(run(rule(h3::Component::VedaPredictor), names).pairs),
              text_of(run(rule(h3::Component::Transformer), names).pairs));
}

ZT_TEST(h3_rules, the_text_encoder_root_follows_the_embedding_table) {
  const KeyRule& r = rule(h3::Component::TextEncoder);

  // a file that holds model.embed_tokens.weight: "model." becomes "language_model." and nothing else moves
  const Mapped with_table = run(r, {"model.embed_tokens.weight", "model.layers.0.q.weight", "model.visual.x",
                                    "visual.blocks.0.w", "lm_head.weight", "modelx.y", "model"});
  ZT_CHECK_EQ(text_of(with_table.pairs),
              "language_model.embed_tokens.weight <- model.embed_tokens.weight\n"
              "language_model.layers.0.q.weight <- model.layers.0.q.weight\n"
              "language_model.visual.x <- model.visual.x\n"
              "lm_head.weight <- lm_head.weight\n"
              "model <- model\n"
              "modelx.y <- modelx.y\n"
              "visual.blocks.0.w <- visual.blocks.0.w\n");
  ZT_CHECK_EQ(with_table.skipped, 0u);
  ZT_CHECK(!with_table.passthrough);

  // a file without it: the root is empty and "model." is removed
  const Mapped without_table = run(r, {"model.layers.0.q.weight", "model.norm.weight", "visual.blocks.0.w", "lm_head.weight"});
  ZT_CHECK_EQ(text_of(without_table.pairs),
              "layers.0.q.weight <- model.layers.0.q.weight\n"
              "lm_head.weight <- lm_head.weight\n"
              "norm.weight <- model.norm.weight\n"
              "visual.blocks.0.w <- visual.blocks.0.w\n");

  // only that exact name selects the root: its scale tensor, or the renamed form, does not
  ZT_CHECK_EQ(text_of(run(r, {"model.embed_tokens.weight_scale", "model.layers.0.w"}).pairs),
              "embed_tokens.weight_scale <- model.embed_tokens.weight_scale\n"
              "layers.0.w <- model.layers.0.w\n");
  ZT_CHECK_EQ(text_of(run(r, {"language_model.embed_tokens.weight", "model.layers.0.w"}).pairs),
              "language_model.embed_tokens.weight <- language_model.embed_tokens.weight\n"
              "layers.0.w <- model.layers.0.w\n");

  // with an empty root a key under "model." can land on a name the file already holds; the binding refuses
  // that, where the reference would keep the last one silently
  const SafetensorsIndex clash = index_of({make_tensor("model.x", DType::F32, {1}, 1), make_tensor("x", DType::F32, {1}, 2)});
  ZT_CHECK_ERR_MSG(bind_tensors(r, clash), Errc::Corrupt, "to 'x'");
}

ZT_TEST(h3_rules, the_video_vae_drops_only_its_two_latent_statistics) {
  const KeyRule& r = rule(h3::Component::VideoVae);
  const Mapped m = run(r, {"latents_mean", "latents_std", "encoder.conv_in.weight", "decoder.up.0.w", "latents_mean.extra",
                           "_latents_std", "decoder.latents_mean"});
  ZT_CHECK_EQ(m.skipped, 2u);
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(text_of(m.pairs),
              "_latents_std <- _latents_std\n"
              "decoder.latents_mean <- decoder.latents_mean\n"
              "decoder.up.0.w <- decoder.up.0.w\n"
              "encoder.conv_in.weight <- encoder.conv_in.weight\n"
              "latents_mean.extra <- latents_mean.extra\n");

  // one statistic alone is one skipped
  const Mapped one = run(r, {"latents_std", "a"});
  ZT_CHECK_EQ(one.skipped, 1u);
  ZT_CHECK_EQ(one.pairs.size(), 1u);
}

ZT_TEST(h3_rules, the_audio_vae_renames_the_weight_norm_pair_and_drops_the_statistics) {
  const KeyRule& r = rule(h3::Component::AudioVae);
  ZT_CHECK_EQ(target_of(r, "decoder.conv.weight_g"), "decoder.conv.parametrizations.weight.original0");
  ZT_CHECK_EQ(target_of(r, "decoder.conv.weight_v"), "decoder.conv.parametrizations.weight.original1");
  ZT_CHECK_EQ(target_of(r, "decoder.conv.weight"), "decoder.conv.weight");
  ZT_CHECK_EQ(target_of(r, "decoder.conv.bias"), "decoder.conv.bias");
  // only a suffix ".weight_g" / ".weight_v" counts, and only the final one is replaced
  ZT_CHECK_EQ(target_of(r, "weight_g"), "weight_g");
  ZT_CHECK_EQ(target_of(r, "a.weight_g.b"), "a.weight_g.b");
  ZT_CHECK_EQ(target_of(r, "x.weight_g.weight_g"), "x.weight_g.parametrizations.weight.original0");
  ZT_CHECK_EQ(target_of(r, ".weight_v"), ".parametrizations.weight.original1");
  ZT_CHECK_EQ(target_of(r, "conv.parametrizations.weight.original0"), "conv.parametrizations.weight.original0");

  const Mapped m = run(r, {"latents_mean", "latents_std", "conv.weight_g", "conv.weight_v", "conv.bias"});
  ZT_CHECK_EQ(m.skipped, 2u);
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(text_of(m.pairs),
              "conv.bias <- conv.bias\n"
              "conv.parametrizations.weight.original0 <- conv.weight_g\n"
              "conv.parametrizations.weight.original1 <- conv.weight_v\n");

  // a renamed key that lands on a name the file already holds is refused by the binding
  const SafetensorsIndex clash = index_of({make_tensor("x.weight_g", DType::F32, {1}, 1),
                                           make_tensor("x.parametrizations.weight.original0", DType::F32, {1}, 2)});
  ZT_CHECK_ERR_MSG(bind_tensors(r, clash), Errc::Corrupt, "to 'x.parametrizations.weight.original0'");
}

ZT_TEST(h3_rules, the_latent_upscaler_keeps_every_name) {
  const KeyRule& r = rule(h3::Component::LatentUpscaler);
  const Mapped m = run(r, {"model.diffusion_model.w", "weight_g", "latents_mean", "conv_in.weight"});
  ZT_CHECK_EQ(m.skipped, 0u);
  ZT_CHECK_EQ(m.pairs.size(), 4u);
  for (const Pair& p : m.pairs) ZT_CHECK_EQ(p.first, p.second);
}

ZT_TEST(h3_rules, the_native_rules_replay_the_reference_oracle) {
  const std::string text = read_text(repo_file("native/tests/data/h3_key_rules_golden.json"));
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* schema = doc->find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), "zethus.native.h3_key_rules_golden/1");
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  ZT_CHECK(cases->as_array().size() >= 200);

  std::map<std::string, int> per_rule;
  int dropping_cases = 0;
  for (const json::Value& c : cases->as_array()) {
    const std::string id = c.find("rule")->as_string();
    const h3::ComponentSpec* spec = h3::find_component(id);
    ZT_REQUIRE(spec != nullptr);
    std::vector<std::string> names;
    for (const json::Value& n : c.find("names")->as_array()) names.push_back(n.as_string());
    std::vector<std::pair<std::uint64_t, std::string>> want;
    for (const json::Value& p : c.find("pairs")->as_array()) {
      want.emplace_back(p.as_array()[0].as_number().u64, p.as_array()[1].as_string());
    }
    std::sort(want.begin(), want.end());

    std::vector<std::string_view> views(names.begin(), names.end());
    const MappedNames got_all = map_names(h3::rule_for(spec->component), views);
    std::vector<std::pair<std::uint64_t, std::string>> got;
    for (const NameMapping& nm : got_all.mappings) got.emplace_back(nm.source, nm.target);
    std::sort(got.begin(), got.end());

    if (got != want || got_all.skipped != c.find("skipped")->as_number().u64 ||
        got_all.passthrough != c.find("passthrough")->as_bool()) {
      std::string names_text;
      for (const std::string& n : names) names_text += "    " + n + "\n";
      ZT_CHECK_EQ(got.size(), want.size());
      ZT_CHECK_EQ(got_all.passthrough, c.find("passthrough")->as_bool());
      ZT_CHECK_EQ(got_all.skipped, c.find("skipped")->as_number().u64);
      for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) ZT_CHECK_EQ(got[i].second, want[i].second);
      zt::record_failure(__FILE__, __LINE__, "rule " + id + " differs from the reference on the names:\n" + names_text);
    }
    ++per_rule[id];
    dropping_cases += c.find("skipped")->as_number().u64 > 0 ? 1 : 0;
  }
  ZT_CHECK_EQ(per_rule.size(), 6u);
  for (const auto& [id, n] : per_rule) ZT_CHECK(n >= 25);
  ZT_CHECK(dropping_cases >= 10);  // the statistics the VAE rules drop are covered too
}

// ----------------------------------------------------------------------------------------- the family

ZT_TEST(h3_family, the_section_7_3_fields_are_the_engines_own) {
  const ManifestFamilyFields f = h3_fl2va_family_fields();
  ZT_CHECK_EQ(f.scheduler, std::string("shifted_flow_20_steps_euler"));

  // one stage: the shifted flow schedule, s' = 12 s / (1 + 11 s) over twenty even steps from 1 to 0
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 21u);
  ZT_CHECK(f.stage_1_sigmas.front() == 1.0);
  ZT_CHECK(f.stage_1_sigmas.back() == 0.0);
  ZT_CHECK_NEAR(f.stage_1_sigmas[1], 11.4 / 11.45, 1e-12);   // s = 0.95
  ZT_CHECK_NEAR(f.stage_1_sigmas[10], 6.0 / 6.5, 1e-12);     // s = 0.5
  ZT_CHECK_NEAR(f.stage_1_sigmas[19], 0.6 / 1.55, 1e-12);    // s = 0.05
  for (std::size_t i = 1; i < f.stage_1_sigmas.size(); ++i) ZT_CHECK(f.stage_1_sigmas[i] < f.stage_1_sigmas[i - 1]);
  ZT_CHECK(f.stage_2_sigmas.empty());
  ZT_CHECK(f.stage_2_compact_sigmas.empty());

  // the flow shifts the vector derives from: the family table's 12 for the video stream, the reference's own
  // constant 3 for the audio stream (3 s / (1 + 2 s)); a pipeline derives both for its job's step count
  ZT_CHECK(f.shift == 12.0);
  ZT_CHECK(f.audio_shift == 3.0);
  for (std::size_t i = 0; i < f.stage_1_sigmas.size(); ++i) {
    const double s = static_cast<double>(20 - i) / 20.0;
    ZT_CHECK_NEAR(f.stage_1_sigmas[i], f.shift * s / (1.0 + (f.shift - 1.0) * s), 1e-15);
  }

  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 16u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{17, 5}));
  ZT_CHECK_EQ(f.frame_min, 22u);  // the engine's clip_spec: offset 5 + step 17
  ZT_CHECK_EQ(f.audio_sample_rate, 32000u);
  ZT_CHECK_EQ(f.min_abi, std::string("1.4"));  // the revision that adds the two attention operators

  // the quantization of every component, in the order the files are listed
  const std::span<const h3::FileSpec> files = h3::fl2va_files();
  ZT_REQUIRE_EQ(f.quant.size(), files.size());
  for (std::size_t i = 0; i < files.size(); ++i) ZT_CHECK_EQ(f.quant[i].first, std::string(files[i].id));
  ZT_CHECK_EQ(f.quant[0].second, std::string("int8_convrot"));
  ZT_CHECK_EQ(f.quant[2].second, std::string("nvfp4_awq"));
  ZT_CHECK_EQ(f.quant[4].second, std::string("fp32"));

  ZT_CHECK(f.golden_workloads.empty());  // none yet, and the manifest says so rather than naming any
  // the three modes the gateway offers for this family
  ZT_CHECK((f.attention_modes == std::vector<std::string>{"sdpa", "flash", "veda"}));
  ZT_CHECK_EQ(f.cache_modes.size(), 1u);
  ZT_CHECK(!f.backend_capabilities.empty());
  const auto offers = [&f](const char* capability) {
    return std::find(f.backend_capabilities.begin(), f.backend_capabilities.end(), capability) !=
           f.backend_capabilities.end();
  };
  ZT_CHECK(offers("gemm.int8") && offers("op.flash_attn") && offers("op.veda_sparse_attn"));

  // declared whole, so it survives a manifest round trip value for value (the quant map names components, so the
  // manifest has the six the family lists)
  Manifest m;
  m.family = "h3_fl2va";
  m.family_fields = f;
  for (const h3::FileSpec& file : files) {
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
  ZT_CHECK(text.find("\"shift\": 12") != std::string::npos && text.find("\"audio_shift\": 3") != std::string::npos);
  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_CHECK_EQ(manifest_to_json(*back), text);
  ZT_REQUIRE(back->family_fields.has_value());
  ZT_CHECK(back->family_fields->stage_1_sigmas == f.stage_1_sigmas);
  ZT_CHECK(back->family_fields->quant == f.quant);
  ZT_CHECK(back->family_fields->shift == 12.0 && back->family_fields->audio_shift == 3.0);
  ZT_CHECK(back->family_fields->attention_modes == f.attention_modes);
}

ZT_TEST(h3_family, the_registry_names_what_the_manifest_tools_can_measure) {
  const std::span<const std::string_view> known = known_families();
  ZT_REQUIRE_EQ(known.size(), 2u);
  ZT_CHECK_EQ(std::string(known[0]), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(std::string(known[1]), std::string("h3_fl2va"));
  for (const std::string_view key : known) ZT_CHECK(!family_components(key).empty());

  ZT_CHECK_EQ(family_components("ltx25_distilled").size(), 11u);
  ZT_CHECK_EQ(family_components("ltx2_5_distilled").size(), 11u);  // the older spelling is the same family
  const std::vector<FamilyComponent> h3_list = family_components("h3_fl2va");
  ZT_REQUIRE_EQ(h3_list.size(), 6u);
  ZT_CHECK_EQ(std::string(h3_list[1].id), std::string("veda_predictor"));
  ZT_CHECK_EQ(std::string(h3_list[2].rule), std::string("_strip_text_encoder_wrapper"));
  ZT_CHECK(h3_list[5].shipped);
  ZT_CHECK(family_components("nonsense").empty());
  ZT_CHECK(family_components("").empty());

  // the rule of a component is the family's own, and is the same object the family module hands out
  ZT_CHECK(component_rule("h3_fl2va", "veda_predictor") == &h3::rule_for(h3::Component::VedaPredictor));
  ZT_CHECK(component_rule("ltx25_distilled", "transformer") == &ltx25::rule_for(ltx25::Component::Transformer));
  ZT_CHECK(component_rule("ltx2_5_distilled", "transformer") == &ltx25::rule_for(ltx25::Component::Transformer));
  ZT_CHECK(component_rule("h3_fl2va", "vocoder") == nullptr);  // not this family's
  ZT_CHECK(component_rule("ltx25_distilled", "veda_predictor") == nullptr);
  ZT_CHECK(component_rule("nonsense", "transformer") == nullptr);

  // a component id two families share is bound by each family's own rule
  ZT_CHECK(component_rule("h3_fl2va", "transformer") != component_rule("ltx25_distilled", "transformer"));
  ZT_CHECK(component_rule("h3_fl2va", "video_vae") != component_rule("ltx25_distilled", "video_vae"));
}

// ----------------------------------------------------------------------------------- a synthetic set

namespace {

constexpr const char* kVideoVaeConfig = "{\"k\":1}";

// A file set shaped like the family's: the six files at the paths the family lists, each holding names its rule
// treats differently (renamed, dropped, kept).
void write_fl2va_set(const std::filesystem::path& root, bool extra_audio_tensor = false) {
  const auto put = [&](std::string_view relative, const std::vector<fixtures::Tensor>& tensors,
                       const fixtures::Metadata& meta = {}) {
    const std::filesystem::path path = root / std::string(relative);
    std::filesystem::create_directories(path.parent_path());
    zt::write_file(path, fixtures::build_file(tensors, meta));
  };
  put("MiniMax-H3-FL2VA_int8_convrot.safetensors",
      {make_tensor("model.diffusion_model.transformer_blocks.0.attn.linear_attention.qkv.weight", DType::I8, {4, 4}, 1),
       make_tensor("model.diffusion_model.final_layer.video_out.weight", DType::BF16, {2, 2}, 2)});
  put("minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors",
      {make_tensor("diffusion_model.transformer_blocks.0.attn.softmax_gate.w", DType::F32, {2}, 3)});
  put("Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
      {make_tensor("model.embed_tokens.weight", DType::BF16, {4, 4}, 4), make_tensor("model.layers.0.q.weight", DType::I8, {4, 4}, 5),
       make_tensor("visual.blocks.0.w", DType::F32, {3}, 6)});
  put("minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
      {make_tensor("encoder.conv_in.weight", DType::F16, {2, 2}, 7), make_tensor("latents_mean", DType::F32, {4}, 8),
       make_tensor("latents_std", DType::F32, {4}, 9)},
      {{"minimax_h3_video_vae", kVideoVaeConfig}});
  std::vector<fixtures::Tensor> audio = {make_tensor("decoder.conv.weight_g", DType::F32, {2, 1, 1}, 10),
                                         make_tensor("decoder.conv.weight_v", DType::F32, {2, 3, 3}, 11),
                                         make_tensor("decoder.conv.bias", DType::F32, {2}, 12)};
  if (extra_audio_tensor) audio.push_back(make_tensor("decoder.extra.bias", DType::F32, {2}, 13));
  put("MiniMax-H3-audio_vae_fp32.safetensors", audio);
  put("minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors", {make_tensor("conv.weight", DType::BF16, {2, 2}, 14)});
}

}  // namespace

ZT_TEST(h3_family, a_synthetic_file_set_seeds_and_verifies) {
  const std::filesystem::path root = zt::scratch_dir() / "h3_set";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  write_fl2va_set(root);

  const Result<Manifest> seeded = seed_manifest("h3_fl2va", root, true);
  ZT_REQUIRE_OK(seeded);
  ZT_CHECK_EQ(seeded->family, std::string("h3_fl2va"));
  ZT_REQUIRE(seeded->family_fields.has_value());
  ZT_CHECK_EQ(seeded->family_fields->stage_1_sigmas.size(), 21u);
  ZT_REQUIRE_EQ(seeded->components.size(), 6u);
  const std::span<const h3::FileSpec> files = h3::fl2va_files();
  for (std::size_t i = 0; i < files.size(); ++i) {
    ZT_CHECK_EQ(seeded->components[i].id, std::string(files[i].id));
    ZT_CHECK_EQ(seeded->components[i].path, std::string(files[i].path));
    ZT_CHECK_EQ(seeded->components[i].file_sha256.size(), 64u);
  }

  // each component records the rule, and what the rule did to its file
  const ManifestComponent* transformer = seeded->find("transformer");
  ZT_REQUIRE(transformer != nullptr);
  ZT_CHECK_EQ(transformer->rule, std::string("H3_STRIP_WRAPPERS"));
  ZT_CHECK_EQ(transformer->tensor_count, 2u);
  ZT_CHECK_EQ(transformer->binding_count, 2u);
  ZT_CHECK_EQ(transformer->skipped, 0u);
  ZT_CHECK(!transformer->passthrough);
  ZT_CHECK(transformer->config_sha256.empty());

  const ManifestComponent* text = seeded->find("text_encoder");
  ZT_REQUIRE(text != nullptr);
  ZT_CHECK_EQ(text->rule, std::string("H3_STRIP_TEXT_ENCODER_WRAPPER"));
  ZT_CHECK_EQ(text->binding_count, 3u);

  const ManifestComponent* video = seeded->find("video_vae");
  ZT_REQUIRE(video != nullptr);
  ZT_CHECK_EQ(video->rule, std::string("H3_VIDEO_VAE_PREPROCESS"));
  ZT_CHECK_EQ(video->tensor_count, 3u);
  ZT_CHECK_EQ(video->binding_count, 1u);
  ZT_CHECK_EQ(video->skipped, 2u);
  ZT_CHECK_EQ(video->config_sha256, sha256_hex(std::string_view(kVideoVaeConfig)));  // read from minimax_h3_video_vae

  const ManifestComponent* audio = seeded->find("audio_vae");
  ZT_REQUIRE(audio != nullptr);
  ZT_CHECK_EQ(audio->rule, std::string("H3_AUDIO_VAE_PREPROCESS"));
  ZT_CHECK_EQ(audio->binding_count, 3u);
  ZT_CHECK_EQ(audio->skipped, 0u);

  const ManifestComponent* upscaler = seeded->find("latent_upscaler");
  ZT_REQUIRE(upscaler != nullptr);
  ZT_CHECK_EQ(upscaler->rule, std::string("IDENTITY"));

  // the manifest reads back as it was written
  const std::string json_text = manifest_to_json(*seeded);
  const Result<Manifest> parsed = parse_manifest(json_text);
  ZT_REQUIRE_OK(parsed);
  ZT_CHECK_EQ(manifest_to_json(*parsed), json_text);

  // verified against the files it came from, with and without the whole-file digest, every component matches
  for (const bool with_digest : {true, false}) {
    const std::vector<ComponentVerdict> verdicts = verify_manifest(*seeded, root, with_digest);
    ZT_REQUIRE_EQ(verdicts.size(), 6u);
    for (const ComponentVerdict& v : verdicts) {
      ZT_CHECK(v.verdict == Verdict::Match);
      ZT_CHECK(v.problems.empty());
    }
  }

  // one file changes: that component is reported and the others are not
  write_fl2va_set(root, /*extra_audio_tensor=*/true);
  const std::vector<ComponentVerdict> changed = verify_manifest(*seeded, root, false);
  ZT_REQUIRE_EQ(changed.size(), 6u);
  for (const ComponentVerdict& v : changed) {
    ZT_CHECK(v.verdict == (v.id == "audio_vae" ? Verdict::Mismatch : Verdict::Match));
    if (v.id == "audio_vae") ZT_CHECK(!v.problems.empty());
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
  ZT_REQUIRE_EQ(foreign_verdicts.size(), 7u);
  ZT_CHECK(foreign_verdicts.back().verdict == Verdict::Failed);
  ZT_CHECK(foreign_verdicts.back().problems[0].find("no key rule is defined for component 'vocoder'") != std::string::npos);
}

ZT_TEST(h3_family, seeding_names_what_is_wrong) {
  const std::filesystem::path empty_root = zt::scratch_dir() / "h3_empty_root";
  std::filesystem::remove_all(empty_root);
  std::filesystem::create_directories(empty_root);
  ZT_CHECK_ERR_MSG(seed_manifest("h3_fl2va", empty_root, false), Errc::NotFound, "MiniMax-H3-FL2VA_int8_convrot.safetensors");
  ZT_CHECK_ERR_MSG(seed_manifest("nonsense", empty_root, false), Errc::InvalidArgument, "no family 'nonsense' is known");
  ZT_CHECK_ERR_MSG(seed_manifest("", empty_root, false), Errc::InvalidArgument, "known: ltx25_distilled, h3_fl2va");

  // the older LTX spelling still seeds the LTX family, through the same registry
  ZT_CHECK_ERR_MSG(seed_manifest("ltx2_5_distilled", empty_root, false), Errc::NotFound, "cannot find");

  // the two wrappers are the same call
  ZT_CHECK_ERR_MSG(seed_h3_fl2va(empty_root, false), Errc::NotFound, "cannot find");
  ZT_CHECK_ERR_MSG(seed_ltx25_distilled(empty_root, false), Errc::NotFound, "cannot find");
}
