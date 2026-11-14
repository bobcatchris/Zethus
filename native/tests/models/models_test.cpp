// Tests for native/models: the key rules, the binding, the digests and the manifest.
//
// The key rules are checked three ways: hand-written expectations that state the reference behaviour
// in plain terms, a replay of 300+ cases the Python oracle produced by running the REFERENCE functions
// (native/tests/oracle/ltx_oracle.py golden), and a check that the file set matches the engine's own
// family table. Tests that need the real checkpoints live in models_real_test.cpp.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "../formats/fixtures.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/digest.hpp"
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

const KeyRule& rule(ltx25::Component c) { return ltx25::rule_for(c); }

// "target<-source" lines, so a failure shows the whole difference.
std::string text_of(const std::vector<Pair>& pairs) {
  std::string out;
  for (const Pair& p : pairs) out += p.first + " <- " + p.second + "\n";
  return out;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

SafetensorsFile write_and_open(const char* name, const std::vector<fixtures::Tensor>& tensors,
                               const fixtures::Metadata& meta = {}) {
  const std::filesystem::path path = zt::scratch_dir() / name;
  zt::write_file(path, fixtures::build_file(tensors, meta));
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(opened);
  return std::move(opened).value();
}

SafetensorsIndex index_of(const std::vector<fixtures::Tensor>& tensors) {
  const std::vector<std::uint8_t> file = fixtures::build_file(tensors);
  Result<SafetensorsIndex> ix = parse_safetensors_header(fixtures::as_bytes(file), file.size());
  ZT_REQUIRE_OK(ix);
  return std::move(ix).value();
}

}  // namespace

// ------------------------------------------------------------------------------------ key rules

ZT_TEST(key_rules, strip_model_prefix_removes_every_wrapper_in_front) {
  ZT_CHECK_EQ(strip_model_prefix("model.diffusion_model.x"), "diffusion_model.x");
  ZT_CHECK_EQ(strip_model_prefix("model.model.velocity_model.a"), "a");
  ZT_CHECK_EQ(strip_model_prefix("velocity_model.model.x"), "x");
  ZT_CHECK_EQ(strip_model_prefix("model."), "");
  ZT_CHECK_EQ(strip_model_prefix(""), "");
  // only whole "model." / "velocity_model." prefixes count
  ZT_CHECK_EQ(strip_model_prefix("modelx.y"), "modelx.y");
  ZT_CHECK_EQ(strip_model_prefix("models.a"), "models.a");
  ZT_CHECK_EQ(strip_model_prefix("Model.x"), "Model.x");
  ZT_CHECK_EQ(strip_model_prefix("velocity_model"), "velocity_model");
  ZT_CHECK_EQ(strip_model_prefix("a.model.b"), "a.model.b");
  ZT_CHECK_EQ(strip_vocoder_prefix("vocoder.vocoder.x"), "vocoder.x");  // a single removal
  ZT_CHECK_EQ(strip_vocoder_prefix("x.vocoder."), "x.vocoder.");
}

ZT_TEST(key_rules, matchers_accept_any_and_an_empty_set_accepts_nothing) {
  SdOps none("none");
  ZT_CHECK(!none.apply_to_key("a").has_value());
  ZT_CHECK(!none.apply_to_key("").has_value());

  SdOps two("two");
  two.with_matching("a.", ".z").with_matching("b.");
  ZT_CHECK_EQ(two.apply_to_key("a.q.z").value_or("-"), "a.q.z");
  ZT_CHECK(!two.apply_to_key("a.q").has_value());       // prefix alone is not enough for the first matcher
  ZT_CHECK_EQ(two.apply_to_key("b.q").value_or("-"), "b.q");  // the second matcher accepts it
  ZT_CHECK(!two.apply_to_key("c.q").has_value());

  SdOps overlap("overlap");  // prefix and suffix are tested independently, so they may overlap
  overlap.with_matching("ab", "ba");
  ZT_CHECK(overlap.apply_to_key("aba").has_value());
  ZT_CHECK(!overlap.apply_to_key("ab").has_value());

  SdOps all("all");
  all.with_matching();
  ZT_CHECK_EQ(all.apply_to_key("anything").value_or("-"), "anything");
  ZT_CHECK_EQ(all.apply_to_key("").value_or("-"), "");
}

ZT_TEST(key_rules, replacements_run_in_order_and_replace_every_occurrence) {
  SdOps ops("r");
  ops.with_matching().with_replacement("a", "b").with_replacement("b", "c");
  ZT_CHECK_EQ(ops.apply_to_key("aab").value_or("<none>"), "ccc");  // the second replacement sees the first one's output

  SdOps pairs("pairs");
  pairs.with_matching().with_replacement("aa", "b");
  ZT_CHECK_EQ(pairs.apply_to_key("aaa").value_or("<none>"), "ba");  // left to right, non-overlapping
  ZT_CHECK_EQ(pairs.apply_to_key("aaaa").value_or("<none>"), "bb");

  SdOps grow("grow");
  grow.with_matching().with_replacement("a", "aa");
  ZT_CHECK_EQ(grow.apply_to_key("aba").value_or("<none>"), "aabaa");  // inserted text is not scanned again

  SdOps inner("inner");  // not only a prefix: every occurrence anywhere in the key
  inner.with_matching("x.").with_replacement("m.", "");
  ZT_CHECK_EQ(inner.apply_to_key("x.m.a.m.b").value_or("<none>"), "x.a.b");

  SdOps empty("empty");  // an empty search text changes nothing
  empty.with_matching().with_replacement("", "zzz");
  ZT_CHECK_EQ(empty.apply_to_key("abc").value_or("<none>"), "abc");
}

ZT_TEST(key_rules, the_first_matching_rewrite_is_applied) {
  SdOps ops("rw");
  ops.with_matching("vocoder.")
      .with_rewrite(&strip_vocoder_prefix, "strip", "vocoder.", ".w")
      .with_rewrite(&strip_model_prefix, "model", "vocoder.");
  ZT_CHECK_EQ(ops.apply_rewrites("vocoder.q.w"), "q.w");
  ZT_CHECK_EQ(ops.apply_rewrites("vocoder.q"), "vocoder.q");  // second op strips only model prefixes
  ZT_CHECK_EQ(ops.apply_rewrites("zzz"), "zzz");               // no op matches: unchanged
}

ZT_TEST(key_rules, transformer_rule) {
  const KeyRule& r = rule(ltx25::Component::Transformer);
  ZT_CHECK_EQ(r.name(), "LTXV_MODEL_COMFY_PREFIX_MAP");
  const Mapped m = run(r, {"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
                           "diffusion_model.scale_shift_table",
                           "model.model.diffusion_model.y",
                           "velocity_model.diffusion_model.z",
                           "audio_scale_shift_table",  // no wrapper prefix: not claimed
                           "vocoder.w"});
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(m.skipped, 2u);
  ZT_CHECK_EQ(text_of(m.pairs),
              "scale_shift_table <- diffusion_model.scale_shift_table\n"
              "transformer_blocks.0.attn1.to_q.weight <- model.diffusion_model.transformer_blocks.0.attn1.to_q.weight\n"
              "y <- model.model.diffusion_model.y\n"
              "z <- velocity_model.diffusion_model.z\n");
}

ZT_TEST(key_rules, a_file_the_rule_does_not_describe_passes_through_and_says_so) {
  const KeyRule& r = rule(ltx25::Component::Transformer);
  const Mapped m = run(r, {"transformer_blocks.0.w", "model.final.b", "velocity_model.model.x"});
  ZT_CHECK(m.passthrough);
  ZT_CHECK_EQ(m.skipped, 0u);
  ZT_CHECK_EQ(text_of(m.pairs),
              "final.b <- model.final.b\n"
              "transformer_blocks.0.w <- transformer_blocks.0.w\n"
              "x <- velocity_model.model.x\n");

  // as soon as one tensor is claimed the fallback is off and the rest are skipped
  const Mapped one = run(r, {"transformer_blocks.0.w", "diffusion_model.a"});
  ZT_CHECK(!one.passthrough);
  ZT_CHECK_EQ(one.skipped, 1u);
  ZT_CHECK_EQ(text_of(one.pairs), "a <- diffusion_model.a\n");

  // a rule with no matcher claims nothing, so it always passes through
  const KeyRule bare = KeyRule::sd_ops(SdOps("bare"));
  const Mapped b = run(bare, {"model.q", "r"});
  ZT_CHECK(b.passthrough);
  ZT_CHECK_EQ(text_of(b.pairs), "q <- model.q\nr <- r\n");

  const Mapped empty = run(r, {});
  ZT_CHECK(empty.passthrough);  // no tensor matched, trivially
  ZT_CHECK(empty.pairs.empty());
}

ZT_TEST(key_rules, vocoder_rule_strips_the_prefix_once) {
  const Mapped m = run(rule(ltx25::Component::Vocoder), {"vocoder.vocoder.conv_pre.weight", "vocoder.bwe_generator.act_post.act.alpha",
                                                          "vocoder.mel_stft.stft_fn.forward_basis", "other.w"});
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(m.skipped, 1u);
  ZT_CHECK_EQ(text_of(m.pairs),
              "bwe_generator.act_post.act.alpha <- vocoder.bwe_generator.act_post.act.alpha\n"
              "mel_stft.stft_fn.forward_basis <- vocoder.mel_stft.stft_fn.forward_basis\n"
              "vocoder.conv_pre.weight <- vocoder.vocoder.conv_pre.weight\n");
}

ZT_TEST(key_rules, vae_rules_split_one_file_into_encoder_and_decoder) {
  const KeyRule& video = rule(ltx25::Component::VideoVae);
  const Mapped m = run(video, {"decoder.conv_in.conv.bias", "encoder.down_blocks.0.w", "vae.encoder.x",
                               "per_channel_statistics.mean-of-means", "model.vae.decoder.k", "unrelated.w",
                               "audio_vae.decoder.no"});
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(m.skipped, 2u);
  ZT_CHECK_EQ(text_of(m.pairs),
              "decoder.conv_in.conv.bias <- decoder.conv_in.conv.bias\n"
              "decoder.k <- model.vae.decoder.k\n"
              "decoder.per_channel_statistics.mean-of-means <- per_channel_statistics.mean-of-means\n"
              "encoder.down_blocks.0.w <- encoder.down_blocks.0.w\n"
              "encoder.per_channel_statistics.mean-of-means <- per_channel_statistics.mean-of-means\n"
              "encoder.x <- vae.encoder.x\n");

  const Mapped a = run(rule(ltx25::Component::AudioVae),
                       {"audio_vae.decoder.conv_in.conv.bias", "audio_vae.per_channel_statistics.std-of-means", "vae.encoder.x"});
  ZT_CHECK_EQ(a.skipped, 1u);
  ZT_CHECK_EQ(text_of(a.pairs),
              "decoder.conv_in.conv.bias <- audio_vae.decoder.conv_in.conv.bias\n"
              "decoder.per_channel_statistics.std-of-means <- audio_vae.per_channel_statistics.std-of-means\n"
              "encoder.per_channel_statistics.std-of-means <- audio_vae.per_channel_statistics.std-of-means\n");
}

ZT_TEST(key_rules, text_projection_and_connector_rules) {
  const Mapped tp = run(rule(ltx25::Component::TextProjection), {"text_embedding_projection.audio_aggregate_embed.bias",
                                                                 "feature_extractor.w", "other.q"});
  ZT_CHECK_EQ(tp.skipped, 1u);
  ZT_CHECK_EQ(text_of(tp.pairs),
              "audio_aggregate_embed.bias <- text_embedding_projection.audio_aggregate_embed.bias\n"
              "w <- feature_extractor.w\n");

  const std::string video_key =
      "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_k.weight_scale";
  const Mapped v = run(rule(ltx25::Component::VideoConnector),
                       {video_key, "video_connector.q", "audio_connector.x", "video_embeddings_connector.r"});
  ZT_CHECK(!v.passthrough);
  ZT_CHECK_EQ(v.skipped, 1u);
  ZT_CHECK_EQ(text_of(v.pairs),
              "q <- video_connector.q\n"
              "r <- video_embeddings_connector.r\n"
              "transformer_1d_blocks.0.attn1.to_k.weight_scale <- " + video_key + "\n");

  const Mapped t = run(rule(ltx25::Component::TextConnector),
                       {"video_connector.q", "audio_connector.r", "diffusion_model.video_embeddings_connector.s"});
  ZT_CHECK_EQ(text_of(t.pairs),
              "audio_embeddings_connector.r <- audio_connector.r\n"
              "video_embeddings_connector.q <- video_connector.q\n"
              "video_embeddings_connector.s <- diffusion_model.video_embeddings_connector.s\n");
}

ZT_TEST(key_rules, upscaler_names_are_taken_as_they_are) {
  for (ltx25::Component c : {ltx25::Component::SpatialUpscaler, ltx25::Component::TemporalUpscaler}) {
    const Mapped m = run(rule(c), {"res_blocks.0.conv1.weight", "model.keeps.prefix", "final_conv.bias"});
    ZT_CHECK(!m.passthrough);
    ZT_CHECK_EQ(m.skipped, 0u);
    ZT_CHECK_EQ(text_of(m.pairs),
                "final_conv.bias <- final_conv.bias\n"
                "model.keeps.prefix <- model.keeps.prefix\n"
                "res_blocks.0.conv1.weight <- res_blocks.0.conv1.weight\n");
  }
}

ZT_TEST(key_rules, the_text_encoder_is_a_component_of_its_own_and_keeps_its_names) {
  const ltx25::ComponentSpec* spec = ltx25::find_component("text_encoder");
  ZT_REQUIRE(spec != nullptr);
  ZT_CHECK(spec->component == ltx25::Component::TextEncoder);
  ZT_CHECK(spec->shipped);
  ZT_CHECK_EQ(&ltx25::spec_of(ltx25::Component::TextEncoder), spec);
  ZT_CHECK_EQ(rule(ltx25::Component::TextEncoder).name(), "IDENTITY");

  // its file sits under encoders/, not under ltx_video/, and it is the last file of the family
  const auto files = ltx25::distilled_files();
  ZT_REQUIRE(files.size() == 10);
  ZT_CHECK_EQ(files.back().id, "text_encoder");
  ZT_CHECK_EQ(files.back().path, "encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors");

  // the names of a Gemma checkpoint go through untouched: no prefix is stripped, none is claimed
  const Mapped m = run(rule(ltx25::Component::TextEncoder),
                       {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                        "model.layers.0.self_attn.q_proj.weight_scale", "model.layers.47.layer_scalar", "model.norm.weight"});
  ZT_CHECK(!m.passthrough);
  ZT_CHECK_EQ(m.skipped, 0u);
  ZT_CHECK_EQ(text_of(m.pairs),
              "model.embed_tokens.weight <- model.embed_tokens.weight\n"
              "model.layers.0.self_attn.q_proj.weight <- model.layers.0.self_attn.q_proj.weight\n"
              "model.layers.0.self_attn.q_proj.weight_scale <- model.layers.0.self_attn.q_proj.weight_scale\n"
              "model.layers.47.layer_scalar <- model.layers.47.layer_scalar\n"
              "model.norm.weight <- model.norm.weight\n");
}

ZT_TEST(key_rules, the_component_table_is_complete_and_consistent) {
  const auto comps = ltx25::components();
  ZT_CHECK_EQ(comps.size(), 11u);
  std::set<std::string_view> ids;
  for (const ltx25::ComponentSpec& c : comps) {
    ZT_CHECK(ids.insert(c.id).second);
    ZT_CHECK_EQ(ltx25::find_component(c.id), &c);
    ZT_CHECK_EQ(&ltx25::spec_of(c.component), &c);
    ZT_CHECK(!ltx25::rule_for(c.component).name().empty());
  }
  ZT_CHECK(ltx25::find_component("nonsense") == nullptr);
  ZT_CHECK(ltx25::find_component("") == nullptr);

  // every shipped component has exactly one file, and no file names an unknown or unshipped component
  std::set<std::string_view> with_file;
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    const ltx25::ComponentSpec* c = ltx25::find_component(f.id);
    ZT_REQUIRE(c != nullptr);
    ZT_CHECK(c->shipped);
    ZT_CHECK(with_file.insert(f.id).second);
    ZT_CHECK(ends_with(f.path, ".safetensors"));
    ZT_CHECK(f.path.find("..") == std::string_view::npos);
  }
  for (const ltx25::ComponentSpec& c : comps) ZT_CHECK_EQ(with_file.count(c.id) == 1, c.shipped);
}

ZT_TEST(key_rules, the_native_rules_replay_the_reference_oracle) {
  const std::string text = read_text(repo_file("native/tests/data/key_rules_golden.json"));
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* schema = doc->find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_CHECK_EQ(schema->as_string(), "zethus.native.key_rules_golden/1");
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  ZT_CHECK(cases->as_array().size() >= 300);

  std::map<std::string, int> per_rule;
  int passthrough_cases = 0;
  for (const json::Value& c : cases->as_array()) {
    const std::string id = c.find("rule")->as_string();
    const ltx25::ComponentSpec* spec = ltx25::find_component(id);
    ZT_REQUIRE(spec != nullptr);
    std::vector<std::string> names;
    for (const json::Value& n : c.find("names")->as_array()) names.push_back(n.as_string());
    std::vector<std::pair<std::uint64_t, std::string>> want;
    for (const json::Value& p : c.find("pairs")->as_array()) {
      want.emplace_back(p.as_array()[0].as_number().u64, p.as_array()[1].as_string());
    }
    std::sort(want.begin(), want.end());

    std::vector<std::string_view> views(names.begin(), names.end());
    const MappedNames got_all = map_names(ltx25::rule_for(spec->component), views);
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
      for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        ZT_CHECK_EQ(got[i].second, want[i].second);
      }
      zt::record_failure(__FILE__, __LINE__, "rule " + id + " differs from the reference on the names:\n" + names_text);
    }
    ++per_rule[id];
    passthrough_cases += c.find("passthrough")->as_bool() ? 1 : 0;
  }
  ZT_CHECK_EQ(per_rule.size(), 11u);
  for (const auto& [id, n] : per_rule) ZT_CHECK(n >= 25);
  ZT_CHECK(passthrough_cases >= 50);  // the fallback path is covered too
}

ZT_TEST(key_rules, the_file_set_is_the_one_the_engine_lists) {
  const std::filesystem::path bridge = repo_file("backend/app/engine/engine_bridge.py");
  const std::string text = read_text(bridge);
  ZT_REQUIRE(!text.empty());
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    // The engine lists a file by its name, or by its name behind the one directory it sits in (the text
    // encoder is "gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors"). Either spelling counts as
    // listed; anything else is drift.
    const std::size_t last = f.path.rfind('/');
    const std::string name = std::string(f.path.substr(last + 1));
    std::string in_directory = name;
    if (last != std::string_view::npos && last > 0) {
      const std::size_t before = f.path.rfind('/', last - 1);
      in_directory = std::string(f.path.substr(before == std::string_view::npos ? 0 : before + 1));
    }
    const std::string plain = "\"" + std::string(f.id) + "\": \"" + name + "\"";
    const std::string nested = "\"" + std::string(f.id) + "\": \"" + in_directory + "\"";
    if (text.find(plain) == std::string::npos && text.find(nested) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__,
                         "engine_bridge.py no longer lists " + plain + " or " + nested + " (family table drift)");
    }
  }
}

// ---------------------------------------------------------------------------------------- binding

ZT_TEST(binding, targets_are_sorted_and_independent_of_file_order) {
  const std::vector<fixtures::Tensor> forward = {
      make_tensor("model.diffusion_model.b", DType::F32, {2}, 1),
      make_tensor("model.diffusion_model.a", DType::BF16, {3}, 2),
      make_tensor("zz.not.claimed", DType::U8, {1}, 3),
  };
  std::vector<fixtures::Tensor> reversed(forward.rbegin(), forward.rend());

  const SafetensorsIndex fi = index_of(forward);
  const SafetensorsIndex ri = index_of(reversed);
  const Result<BindingSet> fb = bind_tensors(rule(ltx25::Component::Transformer), fi);
  const Result<BindingSet> rb = bind_tensors(rule(ltx25::Component::Transformer), ri);
  ZT_REQUIRE_OK(fb);
  ZT_REQUIRE_OK(rb);
  ZT_CHECK_EQ(fb->bindings.size(), 2u);
  ZT_CHECK_EQ(fb->skipped, 1u);
  ZT_CHECK(!fb->passthrough);
  ZT_CHECK_EQ(fb->rule, "LTXV_MODEL_COMFY_PREFIX_MAP");
  ZT_CHECK_EQ(fb->bindings[0].target, "a");
  ZT_CHECK_EQ(fi.tensors[fb->bindings[0].tensor].name, "model.diffusion_model.a");
  ZT_CHECK_EQ(fb->bindings[1].target, "b");

  // the same bindings, and so the same digest, whichever order the file lists its tensors in
  ZT_CHECK_EQ(binding_table_digest(*fb, fi), binding_table_digest(*rb, ri));
  ZT_CHECK_EQ(tensor_table_digest(fi), tensor_table_digest(ri));
}

ZT_TEST(binding, two_tensors_for_one_target_is_an_error) {
  const SafetensorsIndex ix = index_of({make_tensor("diffusion_model.a", DType::F32, {1}, 1),
                                         make_tensor("model.diffusion_model.a", DType::F32, {1}, 2),
                                         make_tensor("diffusion_model.b", DType::F32, {1}, 3)});
  const Result<BindingSet> b = bind_tensors(rule(ltx25::Component::Transformer), ix);
  ZT_CHECK_ERR_MSG(b, Errc::Corrupt, "binds both 'diffusion_model.a' and 'model.diffusion_model.a' to 'a'");

  // the VAE statistics are one tensor with two targets, which is not a collision
  const SafetensorsIndex vae = index_of({make_tensor("per_channel_statistics.mean-of-means", DType::F32, {4}, 1),
                                          make_tensor("decoder.w", DType::F32, {2}, 2)});
  const Result<BindingSet> vb = bind_tensors(rule(ltx25::Component::VideoVae), vae);
  ZT_REQUIRE_OK(vb);
  ZT_REQUIRE(vb->bindings.size() == 3);
  // sorted by target: decoder statistics, decoder.w, encoder statistics
  ZT_CHECK_EQ(vb->bindings[0].tensor, vb->bindings[2].tensor);
  ZT_CHECK(vb->bindings[0].tensor != vb->bindings[1].tensor);
  ZT_CHECK_EQ(vb->bindings[1].target, "decoder.w");
}

ZT_TEST(binding, an_empty_file_binds_nothing) {
  const SafetensorsIndex ix = index_of({});
  const Result<BindingSet> b = bind_tensors(rule(ltx25::Component::Vocoder), ix);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(b->bindings.empty());
  ZT_CHECK(b->passthrough);
}

// ---------------------------------------------------------------------------------------- digests

ZT_TEST(digest, tensor_and_binding_tables_match_the_independent_python_digest) {
  // Expected values come from native/tests/oracle/ltx_oracle.py (struct + hashlib, no C++ involved).
  const SafetensorsIndex ix = index_of({make_tensor("b.weight", DType::BF16, {2, 3}, 5),
                                         make_tensor("a.bias", DType::F32, {4}, 7),
                                         make_tensor("c", DType::U8, {3}, 9)});
  ZT_CHECK_EQ(tensor_table_digest(ix), "37977f355e0e7b5f474d2663c011964aa6a0a57dfc9e30a559e8de931b02279a");

  BindingSet set;
  set.bindings.push_back({"x.a", ix.by_name.at("a.bias")});
  set.bindings.push_back({"x.b", ix.by_name.at("b.weight")});
  ZT_CHECK_EQ(binding_table_digest(set, ix), "b2c0e434779e8702bc8497c738bb78f328350d34e2d86c4594e817725588398d");

  ZT_CHECK_EQ(tensor_table_digest(index_of({})), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

ZT_TEST(digest, the_table_digest_changes_with_every_field_it_covers) {
  const std::string base = tensor_table_digest(index_of({make_tensor("w", DType::F32, {2, 3}, 1)}));
  ZT_CHECK(base != tensor_table_digest(index_of({make_tensor("v", DType::F32, {2, 3}, 1)})));       // name
  ZT_CHECK(base != tensor_table_digest(index_of({make_tensor("w", DType::I32, {2, 3}, 1)})));       // dtype
  ZT_CHECK(base != tensor_table_digest(index_of({make_tensor("w", DType::F32, {3, 2}, 1)})));       // shape order
  ZT_CHECK(base != tensor_table_digest(index_of({make_tensor("w", DType::F32, {6}, 1)})));          // rank
  ZT_CHECK(base != tensor_table_digest(index_of({make_tensor("w", DType::F32, {2, 3}, 1),
                                                  make_tensor("x", DType::U8, {0}, 1)})));          // another tensor
  ZT_CHECK_EQ(base, tensor_table_digest(index_of({make_tensor("w", DType::F32, {2, 3}, 99)})));      // data is not covered
}

ZT_TEST(digest, whole_file_digest_streams_and_reports_progress) {
  const std::filesystem::path path = zt::scratch_dir() / "digest.bin";
  std::vector<std::uint8_t> content = fixtures::pattern(20u * 1024 * 1024 + 123, 4);  // spans three 8 MiB blocks
  zt::write_file(path, content);

  std::uint64_t last_done = 0;
  int calls = 0;
  const Result<std::string> d = file_digest(path, [&](std::uint64_t done, std::uint64_t total) {
    ZT_CHECK(done > last_done);
    ZT_CHECK_EQ(total, content.size());
    last_done = done;
    ++calls;
  });
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(*d, sha256_hex(std::span<const std::uint8_t>(content)));
  ZT_CHECK_EQ(last_done, content.size());
  ZT_CHECK_EQ(calls, 3);

  zt::write_file(path, {});
  const Result<std::string> empty = file_digest(path);
  ZT_REQUIRE_OK(empty);
  ZT_CHECK_EQ(*empty, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

  ZT_CHECK_ERR(file_digest(zt::scratch_dir() / "no_such_file.bin"), Errc::NotFound);
}

// --------------------------------------------------------------------------------------- manifest

namespace {

Manifest sample_manifest() {
  Manifest m;
  m.family = "family";
  m.note = "a note with \"quotes\" and a newline\n";
  // The family's real section 7.3 declarations, with the quant map cut down to this fixture's two components.
  ManifestFamilyFields fields = ltx25_distilled_family_fields();
  fields.quant = {{"transformer", "int8_convrot"}, {"vocoder", "bf16"}};
  m.family_fields = fields;
  ManifestComponent c;
  c.id = "transformer";
  c.path = "ltx_video/ltx_2_5/t.safetensors";
  c.rule = "LTXV_MODEL_COMFY_PREFIX_MAP";
  c.file_size = 18446744073709551615ull;
  c.tensor_count = 6779;
  c.tensor_table_sha256 = std::string(64, 'a');
  c.binding_count = 6779;
  c.binding_table_sha256 = std::string(64, '0');
  c.skipped = 3;
  c.passthrough = false;
  c.config_sha256 = std::string(64, 'f');
  m.components.push_back(c);
  c.id = "vocoder";
  c.path = "v.safetensors";
  c.file_sha256 = std::string(64, '1');
  c.config_sha256.clear();
  c.passthrough = true;
  m.components.push_back(c);
  return m;
}

// Replaces the first occurrence of `what` in the sample manifest's JSON.
std::string mutated(const std::string& what, const std::string& with) {
  std::string text = manifest_to_json(sample_manifest());
  const std::size_t at = text.find(what);
  ZT_REQUIRE(at != std::string::npos);
  text.replace(at, what.size(), with);
  return text;
}

}  // namespace

ZT_TEST(manifest, json_round_trips_exactly) {
  const Manifest m = sample_manifest();
  const std::string text = manifest_to_json(m);
  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_CHECK_EQ(back->schema, kManifestSchema);
  ZT_CHECK_EQ(back->family, "family");
  ZT_CHECK_EQ(back->note, m.note);
  ZT_REQUIRE(back->components.size() == 2);
  ZT_CHECK_EQ(back->components[0].file_size, 18446744073709551615ull);  // exact, not a double
  ZT_CHECK_EQ(back->components[1].file_sha256, std::string(64, '1'));
  ZT_CHECK(back->components[1].passthrough);
  ZT_CHECK_EQ(manifest_to_json(*back), text);
  ZT_CHECK(back->find("vocoder") != nullptr);
  ZT_CHECK(back->find("missing") == nullptr);
  ZT_CHECK(diff_components(m.components[0], back->components[0]).empty());

  // the section 7.3 group survived the round trip, value for value
  ZT_REQUIRE(back->family_fields.has_value());
  const ManifestFamilyFields& f = back->family_fields.value();
  ZT_CHECK_EQ(f.scheduler, std::string("distilled_8_steps_ancestral"));
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 9u);
  ZT_CHECK(f.stage_1_sigmas.front() == 1.0 && f.stage_1_sigmas.back() == 0.0);
  ZT_REQUIRE_EQ(f.stage_2_sigmas.size(), 4u);
  ZT_CHECK(f.stage_2_sigmas.front() == 0.85);
  ZT_REQUIRE_EQ(f.stage_2_compact_sigmas.size(), 4u);
  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 32u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{8, 1}));
  ZT_CHECK_EQ(f.frame_min, 17u);
  ZT_CHECK_EQ(f.audio_sample_rate, 48000u);
  ZT_REQUIRE_EQ(f.quant.size(), 2u);
  ZT_CHECK_EQ(f.quant[0].second, std::string("int8_convrot"));
  ZT_CHECK_EQ(f.min_abi, std::string("1.2"));
  ZT_CHECK_EQ(f.golden_workloads.size(), 11u);
  ZT_CHECK_EQ(f.attention_modes.size(), 1u);
  ZT_CHECK_EQ(f.cache_modes.size(), 1u);

  // and a manifest that declares none of the group parses with none of it
  Manifest bare;
  bare.family = "f";
  const Result<Manifest> bare_back = parse_manifest(manifest_to_json(bare));
  ZT_REQUIRE_OK(bare_back);
  ZT_CHECK(!bare_back->family_fields.has_value());
}

ZT_TEST(manifest, half_declared_or_wrong_family_fields_are_refused) {
  // the group is declared whole or not at all, and every value must be the kind of value it claims to be
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"scheduler\":", "\"schedule\":")), Errc::Corrupt, "unknown field 'schedule'");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"fps\": 24", "\"fps\": 0")), Errc::Corrupt, "fps");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("0.421875", "0.8")), Errc::Corrupt, "strictly descend");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"vocoder\": \"bf16\"", "\"vocoder2\": \"bf16\"")), Errc::Corrupt, "not a component");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"min_abi\": \"1.2\"", "\"min_abi\": \"1\"")), Errc::Corrupt, "major.minor");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"size_snap\": 32", "\"size_snap\": 0")), Errc::Corrupt, "size_snap");
}

ZT_TEST(manifest, still_image_family_declares_null_frame_formula_zero_fps_and_empty_sigmas) {
  Manifest img;
  img.family = "qwen21_base";
  img.family_fields = qwen21_base_family_fields();
  ManifestComponent tf;
  tf.id = "transformer";
  tf.path = "qwen.safetensors";
  tf.rule = "identity";
  tf.file_size = 100;
  tf.tensor_count = 1;
  tf.tensor_table_sha256 = std::string(64, 'a');
  tf.binding_count = 1;
  tf.binding_table_sha256 = std::string(64, 'b');
  img.components.push_back(tf);
  ManifestComponent te = tf;
  te.id = "text_encoder";
  te.path = "te.safetensors";
  img.components.push_back(te);

  const std::string text = manifest_to_json(img);
  ZT_CHECK(text.find("\"frame_formula\": null") != std::string::npos);
  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_REQUIRE(back->family_fields.has_value());
  ZT_CHECK(back->family_fields->fps == 0.0);
  ZT_CHECK((back->family_fields->frame_formula == std::array<std::uint32_t, 2>{0, 0}));
  ZT_CHECK(back->family_fields->stage_1_sigmas.empty());
  ZT_CHECK_EQ(manifest_to_json(*back), text);

  // A still-image manifest with a non-zero fps is still rejected
  std::string bad_fps = text;
  const std::size_t at = bad_fps.find("\"fps\": 0");
  ZT_REQUIRE(at != std::string::npos);
  bad_fps.replace(at, std::string("\"fps\": 0").size(), "\"fps\": 24");
  ZT_CHECK_ERR_MSG(parse_manifest(bad_fps), Errc::Corrupt, "fps");
}

ZT_TEST(manifest, a_family_that_runs_one_stage_declares_no_second_one) {
  Manifest one_stage = sample_manifest();
  one_stage.family_fields->stage_2_sigmas.clear();
  one_stage.family_fields->stage_2_compact_sigmas.clear();
  const std::string text = manifest_to_json(one_stage);
  ZT_CHECK(text.find("\"stage_1\"") != std::string::npos);
  ZT_CHECK(text.find("\"stage_2\"") == std::string::npos);  // absent, not an empty list
  ZT_CHECK(text.find("\"stage_2_compact\"") == std::string::npos);

  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_REQUIRE(back->family_fields.has_value());
  ZT_CHECK_EQ(back->family_fields->stage_1_sigmas.size(), 9u);
  ZT_CHECK(back->family_fields->stage_2_sigmas.empty());
  ZT_CHECK(back->family_fields->stage_2_compact_sigmas.empty());
  ZT_CHECK_EQ(manifest_to_json(*back), text);  // and it round-trips byte for byte

  // the shorter variant is of the second stage, so it cannot stand without it
  Manifest orphan = sample_manifest();
  orphan.family_fields->stage_2_sigmas.clear();
  ZT_CHECK_ERR_MSG(parse_manifest(manifest_to_json(orphan)), Errc::Corrupt, "'stage_2_compact' is the shorter variant of 'stage_2'");

  // a stage that is declared is still held to the schedule's rules
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("0.421875", "0.8")), Errc::Corrupt, "strictly descend");
}

ZT_TEST(manifest, a_family_with_no_golden_workload_says_so) {
  Manifest none = sample_manifest();
  none.family_fields->golden_workloads.clear();
  const std::string text = manifest_to_json(none);
  ZT_CHECK(text.find("\"golden_workloads\": []") != std::string::npos);  // declared, and empty
  const Result<Manifest> back = parse_manifest(text);
  ZT_REQUIRE_OK(back);
  ZT_REQUIRE(back->family_fields.has_value());
  ZT_CHECK(back->family_fields->golden_workloads.empty());
  ZT_CHECK_EQ(manifest_to_json(*back), text);

  // the list itself is part of the group: leaving it out is a half-declared group
  std::string without = text;
  const std::size_t at = without.find("\"golden_workloads\": []");
  ZT_REQUIRE(at != std::string::npos);
  without.replace(at, std::string("\"golden_workloads\": []").size(), "\"golden_workload\": []");
  ZT_CHECK_ERR_MSG(parse_manifest(without), Errc::Corrupt, "golden_workload");
}

ZT_TEST(manifest, a_family_that_shifts_its_schedule_declares_the_shifts) {
  // a family whose vectors are fixed tables declares neither shift, and the document says nothing of them
  const std::string fixed = manifest_to_json(sample_manifest());
  ZT_CHECK(fixed.find("\"shift\"") == std::string::npos);
  ZT_CHECK(fixed.find("\"audio_shift\"") == std::string::npos);
  const Result<Manifest> fixed_back = parse_manifest(fixed);
  ZT_REQUIRE_OK(fixed_back);
  ZT_REQUIRE(fixed_back->family_fields.has_value());
  ZT_CHECK(fixed_back->family_fields->shift == 0.0 && fixed_back->family_fields->audio_shift == 0.0);

  // the video shift alone, then both, each round-tripping byte for byte
  Manifest shifted = sample_manifest();
  shifted.family_fields->shift = 12.0;
  const std::string video_only = manifest_to_json(shifted);
  ZT_CHECK(video_only.find("\"shift\": 12") != std::string::npos);
  ZT_CHECK(video_only.find("\"audio_shift\"") == std::string::npos);
  const Result<Manifest> video_back = parse_manifest(video_only);
  ZT_REQUIRE_OK(video_back);
  ZT_CHECK(video_back->family_fields->shift == 12.0 && video_back->family_fields->audio_shift == 0.0);
  ZT_CHECK_EQ(manifest_to_json(*video_back), video_only);

  shifted.family_fields->audio_shift = 3.0;
  const std::string both = manifest_to_json(shifted);
  ZT_CHECK(both.find("\"audio_shift\": 3") != std::string::npos);
  const Result<Manifest> both_back = parse_manifest(both);
  ZT_REQUIRE_OK(both_back);
  ZT_CHECK(both_back->family_fields->shift == 12.0 && both_back->family_fields->audio_shift == 3.0);
  ZT_CHECK_EQ(manifest_to_json(*both_back), both);

  // the audio shift is the counterpart of the video one, so it cannot stand alone
  Manifest orphan = sample_manifest();
  orphan.family_fields->audio_shift = 3.0;
  ZT_CHECK_ERR_MSG(parse_manifest(manifest_to_json(orphan)), Errc::Corrupt,
                   "'audio_shift' is the audio stream's counterpart of 'shift'");

  // a shift is a positive number: a hand-edited zero or negative one is refused, not read as "none"
  const auto edited = [&both](const std::string& what, const std::string& with) {
    std::string text = both;
    const std::size_t at = text.find(what);
    ZT_REQUIRE(at != std::string::npos);
    text.replace(at, what.size(), with);
    return text;
  };
  ZT_CHECK_ERR_MSG(parse_manifest(edited("\"shift\": 12", "\"shift\": 0")), Errc::Corrupt, "'shift' must be above zero");
  ZT_CHECK_ERR_MSG(parse_manifest(edited("\"shift\": 12", "\"shift\": -12")), Errc::Corrupt, "'shift' must be above zero");
  ZT_CHECK_ERR_MSG(parse_manifest(edited("\"audio_shift\": 3", "\"audio_shift\": 0")), Errc::Corrupt,
                   "'audio_shift' must be above zero");
  ZT_CHECK_ERR_MSG(parse_manifest(edited("\"audio_shift\": 3", "\"audio_shift\": \"3\"")), Errc::Corrupt, "audio_shift");
}

ZT_TEST(manifest, the_canonical_family_key_is_the_one_the_gateway_uses) {
  // The spelling used before the key was settled maps to the settled one; every other key maps to itself.
  ZT_CHECK_EQ(std::string(canonical_family("ltx2_5_distilled")), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(std::string(canonical_family("ltx25_distilled")), std::string("ltx25_distilled"));
  ZT_CHECK_EQ(std::string(canonical_family("ltx23_distilled")), std::string("ltx23_distilled"));
  ZT_CHECK_EQ(std::string(canonical_family("")), std::string());
  ZT_CHECK_EQ(std::string(canonical_family("LTX2_5_DISTILLED")), std::string("LTX2_5_DISTILLED"));  // keys are exact, never folded
}

ZT_TEST(manifest, a_malformed_manifest_is_rejected_with_a_reason) {
  ZT_CHECK_ERR_MSG(parse_manifest("[]"), Errc::Corrupt, "not an object");
  ZT_CHECK_ERR_MSG(parse_manifest("{"), Errc::Corrupt, "");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated(kManifestSchema, "zethus.native.manifest/2")), Errc::Corrupt, "schema is");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"family\"", "\"famly\"")), Errc::Corrupt, "unknown field 'famly'");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"skipped\": 3", "\"skipped\": -3")), Errc::Corrupt, "skipped");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"skipped\": 3", "\"skipped\": 3.5")), Errc::Corrupt, "skipped");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"skipped\": 3", "\"skipped\": 4294967296")), Errc::Corrupt, "out of range");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"passthrough\": false", "\"passthrough\": 0")), Errc::Corrupt, "not a boolean");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"rule\"", "\"rulez\"")), Errc::Corrupt, "unknown field 'rulez'");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated(std::string(64, 'a'), std::string(63, 'a'))), Errc::Corrupt, "64 lowercase hex");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated(std::string(64, 'a'), std::string(63, 'a') + "A")), Errc::Corrupt, "64 lowercase hex");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated(std::string(64, 'f'), std::string(63, 'f') + "g")), Errc::Corrupt, "config_sha256");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"id\": \"vocoder\"", "\"id\": \"transformer\"")), Errc::Corrupt,
                   "duplicate id");
  ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"id\": \"vocoder\"", "\"id\": \"\"")), Errc::Corrupt, "id is empty");

  for (const char* bad_path : {"/abs/t.safetensors", "..\\\\t.safetensors", "a/../t.safetensors", "a//t.safetensors",
                               "./t.safetensors", "C:/t.safetensors", "a/", ""}) {
    ZT_CHECK_ERR_MSG(parse_manifest(mutated("\"v.safetensors\"", std::string("\"") + bad_path + "\"")), Errc::Corrupt,
                     "path");
  }
}

ZT_TEST(manifest, measuring_a_file_records_what_a_manifest_pins) {
  const fixtures::Metadata meta = {{"config", "{\"k\":1}"}, {"license", "open"}};
  const SafetensorsFile file =
      write_and_open("measure.safetensors",
                     {make_tensor("model.diffusion_model.b", DType::BF16, {2, 3}, 5),
                      make_tensor("model.diffusion_model.a", DType::F32, {4}, 7), make_tensor("other.c", DType::U8, {3}, 9)},
                     meta);

  const Result<ManifestComponent> c = measure_component("transformer", "x/measure.safetensors", file.path(),
                                                        rule(ltx25::Component::Transformer), true);
  ZT_REQUIRE_OK(c);
  ZT_CHECK_EQ(c->id, "transformer");
  ZT_CHECK_EQ(c->path, "x/measure.safetensors");
  ZT_CHECK_EQ(c->rule, "LTXV_MODEL_COMFY_PREFIX_MAP");
  ZT_CHECK_EQ(c->file_size, file.index().file_size);
  ZT_CHECK_EQ(c->tensor_count, 3u);
  ZT_CHECK_EQ(c->binding_count, 2u);
  ZT_CHECK_EQ(c->skipped, 1u);
  ZT_CHECK(!c->passthrough);
  ZT_CHECK_EQ(c->config_sha256, "a0da1fce57d0e4f9f0ae4e4cbe040d34dcc046255c6c8d18e97f55aaed0655f0");
  ZT_CHECK_EQ(c->file_sha256.size(), 64u);
  ZT_CHECK_EQ(c->tensor_table_sha256, tensor_table_digest(file.index()));

  // measuring again agrees; a changed field is reported by name
  const Result<ManifestComponent> again =
      measure_component("transformer", "x/measure.safetensors", file.path(), rule(ltx25::Component::Transformer), true);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(diff_components(*c, *again).empty());

  ManifestComponent tampered = *c;
  tampered.tensor_table_sha256 = std::string(64, '0');
  tampered.skipped = 9;
  tampered.config_sha256.clear();
  const std::vector<std::string> diff = diff_components(tampered, *c);
  ZT_REQUIRE(diff.size() == 3);
  ZT_CHECK(diff[0].find("tensor_table_sha256") == 0);
  ZT_CHECK(diff[1].find("skipped") == 0);
  ZT_CHECK(diff[2].find("config_sha256") == 0);

  // the whole-file digest is only compared when both sides recorded one
  ManifestComponent no_file_digest = *c;
  no_file_digest.file_sha256.clear();
  ZT_CHECK(diff_components(no_file_digest, *c).empty());
  ManifestComponent wrong_file_digest = *c;
  wrong_file_digest.file_sha256 = std::string(64, '9');
  ZT_CHECK_EQ(diff_components(wrong_file_digest, *c).size(), 1u);

  // a file with no config records an empty config digest
  const SafetensorsFile bare = write_and_open("bare.safetensors", {make_tensor("diffusion_model.w", DType::F32, {1}, 1)});
  const Result<ManifestComponent> bc =
      measure_component("transformer", "bare.safetensors", bare.path(), rule(ltx25::Component::Transformer), false);
  ZT_REQUIRE_OK(bc);
  ZT_CHECK(bc->config_sha256.empty());
  ZT_CHECK(bc->file_sha256.empty());

  // errors keep their code and name the file
  const Result<ManifestComponent> missing = measure_component("x", "y", zt::scratch_dir() / "gone.safetensors",
                                                              rule(ltx25::Component::Transformer), false);
  ZT_CHECK_ERR_MSG(missing, Errc::NotFound, "gone.safetensors");
  const SafetensorsFile clash = write_and_open("clash.safetensors", {make_tensor("diffusion_model.a", DType::F32, {1}, 1),
                                                                      make_tensor("model.diffusion_model.a", DType::F32, {1}, 2)});
  ZT_CHECK_ERR_MSG(measure_component("x", "y", clash.path(), rule(ltx25::Component::Transformer), false), Errc::Corrupt,
                   "clash.safetensors");
}

ZT_TEST(manifest, the_config_digest_comes_from_config_or_else_from_gemma_config) {
  // the LTX files keep the configuration they were saved with under "config", the text encoder's under "gemma_config"
  const SafetensorsFile gemma = write_and_open("gemma_config.safetensors",
                                               {make_tensor("model.norm.weight", DType::BF16, {4}, 3)},
                                               {{"gemma_config", "{\"k\":2}"}, {"license", "open"}});
  const Result<ManifestComponent> g = measure_component("text_encoder", "encoders/g/gemma.safetensors", gemma.path(),
                                                        rule(ltx25::Component::TextEncoder), false);
  ZT_REQUIRE_OK(g);
  ZT_CHECK_EQ(g->id, "text_encoder");
  ZT_CHECK_EQ(g->rule, "IDENTITY");
  ZT_CHECK_EQ(g->tensor_count, 1u);
  ZT_CHECK_EQ(g->binding_count, 1u);
  ZT_CHECK_EQ(g->skipped, 0u);
  ZT_CHECK(!g->passthrough);
  ZT_CHECK_EQ(g->config_sha256, sha256_hex(std::string_view("{\"k\":2}")));

  // "config" is read first when a file carries both, and the two digests differ
  const SafetensorsFile both = write_and_open("both_configs.safetensors",
                                              {make_tensor("model.norm.weight", DType::BF16, {4}, 3)},
                                              {{"config", "{\"k\":1}"}, {"gemma_config", "{\"k\":2}"}});
  const Result<ManifestComponent> b = measure_component("text_encoder", "encoders/g/gemma.safetensors", both.path(),
                                                        rule(ltx25::Component::TextEncoder), false);
  ZT_REQUIRE_OK(b);
  ZT_CHECK_EQ(b->config_sha256, sha256_hex(std::string_view("{\"k\":1}")));
  ZT_CHECK(b->config_sha256 != g->config_sha256);

  // a configuration under any other key is not a configuration the manifest knows
  const SafetensorsFile other = write_and_open("other_config.safetensors",
                                               {make_tensor("model.norm.weight", DType::BF16, {4}, 3)},
                                               {{"format", "pt"}, {"license", "open"}});
  const Result<ManifestComponent> o = measure_component("text_encoder", "encoders/g/gemma.safetensors", other.path(),
                                                        rule(ltx25::Component::TextEncoder), false);
  ZT_REQUIRE_OK(o);
  ZT_CHECK(o->config_sha256.empty());
}

ZT_TEST(manifest, files_are_located_by_path_then_by_name) {
  const std::filesystem::path root = zt::scratch_dir() / "ckpts";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root / "ltx_video" / "ltx_2_5");
  std::filesystem::create_directories(root / "elsewhere" / "deeper");
  zt::write_file(root / "ltx_video" / "ltx_2_5" / "a.safetensors", fixtures::pattern(8, 1));
  zt::write_file(root / "elsewhere" / "deeper" / "b.safetensors", fixtures::pattern(8, 2));
  zt::write_file(root / "elsewhere" / "z.safetensors", fixtures::pattern(8, 3));
  zt::write_file(root / "z.safetensors", fixtures::pattern(8, 4));

  ZT_CHECK_EQ(locate_checkpoint(root, "ltx_video/ltx_2_5/a.safetensors").value_or(std::filesystem::path{}), root / "ltx_video" / "ltx_2_5" / "a.safetensors");
  // the engine finds files by name, wherever under the root they are
  ZT_CHECK_EQ(locate_checkpoint(root, "ltx_video/other_dir/a.safetensors").value_or(std::filesystem::path{}), root / "ltx_video" / "ltx_2_5" / "a.safetensors");
  ZT_CHECK_EQ(locate_checkpoint(root, "b.safetensors").value_or(std::filesystem::path{}), root / "elsewhere" / "deeper" / "b.safetensors");
  // the exact path beats a same-named file elsewhere
  ZT_CHECK_EQ(locate_checkpoint(root, "elsewhere/z.safetensors").value_or(std::filesystem::path{}), root / "elsewhere" / "z.safetensors");
  ZT_CHECK(!locate_checkpoint(root, "nope.safetensors").has_value());
  ZT_CHECK(!locate_checkpoint(root / "no_such_root", "a.safetensors").has_value());
}

#ifdef _WIN32
namespace {

// mklink /J needs backslash paths and no trailing separators; the junction is a reparse point the
// std::filesystem walk treats per directory_options::follow_directory_symlink (the Z-764 test below).
bool make_junction(const std::filesystem::path& link, const std::filesystem::path& target) {
  const std::string cmd = "cmd /c mklink /J \"" + link.string() + "\" \"" + target.string() + "\"";
  return std::system(cmd.c_str()) == 0;
}

}  // namespace

ZT_TEST(manifest, the_name_walk_follows_junctions_and_cuts_their_cycles) {
  namespace fs = std::filesystem;
  // The store shape this row is about: the junction target lives OUTSIDE the walked root (the repo's
  // ckpts junctions point at G:), so the only path from the root to the weights goes through the
  // junction - the unflagged walk has no other way in. That is why the target tree is a sibling.
  const fs::path outside = zt::scratch_dir() / "ckpts_junction_outside";
  const fs::path root = zt::scratch_dir() / "ckpts_junctions";
  std::filesystem::remove_all(outside);
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(outside / "deep");
  std::filesystem::create_directories(root);
  zt::write_file(outside / "deep" / "target.safetensors", fixtures::pattern(8, 7));

  ZT_REQUIRE(make_junction(root / "aliased_store", outside));

  // the direct path resolves through a junction (is_regular_file follows the reparse point) - this
  // half worked before Z-764; it is pinned so the two halves of the function stay distinguishable
  ZT_CHECK_EQ(locate_checkpoint(root, "aliased_store/deep/target.safetensors").value_or(fs::path{}),
              root / "aliased_store" / "deep" / "target.safetensors");

  // THE Z-764 FIX: the by-name discovery walk descends into the junction. The manifest names a path
  // that misses directly, so the walk searches by file name - and the only copy lives behind the
  // junction. Without follow_directory_symlink this returned nullopt (present weights read absent).
  ZT_CHECK_EQ(locate_checkpoint(root, "aliased_store/no_such_dir/target.safetensors").value_or(fs::path{}),
              root / "aliased_store" / "deep" / "target.safetensors");

  // THE MUTANT PROOF, IN TEST: the identical walk WITHOUT the flag sees the junction as a directory
  // entry but never descends - the file behind it does not exist for that walk, and here there is no
  // second copy under the root that could hide the blindness. If a compiler or an STL update ever
  // makes the unflagged walk follow junctions, this check goes red and tells the lane the mutant is
  // no longer real and the discovery pin above no longer proves the flag load-bearing.
  {
    std::error_code ab_ec;
    fs::recursive_directory_iterator ab_it(root, fs::directory_options::skip_permission_denied, ab_ec);
    fs::recursive_directory_iterator ab_end;
    bool mutant_sees_target = false;
    for (; !ab_ec && ab_it != ab_end; ab_it.increment(ab_ec)) {
      std::error_code file_ec;
      if (ab_it->path().filename() == "target.safetensors" && ab_it->is_regular_file(file_ec)) mutant_sees_target = true;
    }
    ZT_CHECK(!mutant_sees_target);
  }

  // THE CYCLE: a junction back to an ancestor. The walk enters it (the flag says follow), the
  // canonical-path dedup cuts the second descent, the function terminates and still answers.
  ZT_REQUIRE(make_junction(root / "loop", root));
  ZT_CHECK_EQ(locate_checkpoint(root, "loop/loop/deeper/target.safetensors").value_or(fs::path{}),
              root / "aliased_store" / "deep" / "target.safetensors");
}
#endif

ZT_TEST(manifest, verify_reports_each_component_separately) {
  const std::filesystem::path root = zt::scratch_dir() / "verify_root";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path good = root / "good.safetensors";
  zt::write_file(good, fixtures::build_file({make_tensor("diffusion_model.w", DType::F32, {4}, 1)}, {{"config", "{}"}}));
  zt::write_file(root / "altered.safetensors", fixtures::build_file({make_tensor("diffusion_model.w", DType::F32, {5}, 1)}));
  zt::write_file(root / "broken.safetensors", fixtures::pattern(40, 1));

  const Result<ManifestComponent> measured = measure_component("transformer", "good.safetensors", good,
                                                               rule(ltx25::Component::Transformer), false);
  ZT_REQUIRE_OK(measured);

  Manifest m;
  m.family = "ltx25_distilled";  // the rules a component is verified with come from its manifest's family
  ManifestComponent match = *measured;
  ManifestComponent altered = *measured;  // same id and rule as the file it points at, but pins the 4-element tensor
  altered.id = "vocoder";
  altered.rule = "VOCODER_COMFY_KEYS_FILTER";
  altered.path = "altered.safetensors";
  ManifestComponent missing = *measured;
  missing.id = "audio_vae";
  missing.path = "missing.safetensors";
  ManifestComponent broken = *measured;
  broken.id = "video_vae";
  broken.path = "broken.safetensors";
  ManifestComponent unknown = *measured;
  unknown.id = "no_such_component";
  m.components = {match, altered, missing, broken, unknown};

  const std::vector<ComponentVerdict> v = verify_manifest(m, root, false);
  ZT_REQUIRE(v.size() == 5);
  ZT_CHECK(v[0].verdict == Verdict::Match);
  ZT_CHECK(v[0].problems.empty());
  ZT_CHECK_EQ(v[0].file, good);
  ZT_CHECK(v[1].verdict == Verdict::Mismatch);
  ZT_CHECK(!v[1].problems.empty());
  ZT_CHECK(v[2].verdict == Verdict::Missing);
  ZT_CHECK(v[3].verdict == Verdict::Failed);
  ZT_REQUIRE(!v[3].problems.empty());  // the file is not a safetensors file: the reader's error code leads the text
  ZT_CHECK(v[4].verdict == Verdict::Failed);
  ZT_CHECK(v[4].problems[0].find("no key rule") != std::string::npos);
}
