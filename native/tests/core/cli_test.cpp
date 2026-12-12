// Drives the zethus-core command line in-process, on synthetic files, and captures what it prints.
#include <algorithm>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../formats/fixtures.hpp"
#include "vendor_modules.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/cli.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zt_test.hpp"

using namespace zethus;
using fixtures::make_tensor;

namespace {

struct Run {
  int code;
  std::string out;
  std::string err;
};

Run run_cli(std::vector<std::string> args) {
  std::ostringstream out, err;
  const int code = zethus::cli::run(args, out, err);
  return {code, out.str(), err.str()};
}

std::string write_sample(const char* name) {
  const std::filesystem::path path = zt::scratch_dir() / name;
  zt::write_file(path, fixtures::build_file({make_tensor("model.diffusion_model.b", DType::BF16, {2, 3}, 5),
                                              make_tensor("model.diffusion_model.a", DType::F32, {4}, 7),
                                              make_tensor("other.c", DType::U8, {3}, 9)},
                                             {{"config", "{\"k\":1}"}, {"license", "open"}}));
  return path_to_utf8(path);
}

bool contains(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

// A fresh directory under the scratch area holding a copy of the mock plugin and nothing else.
std::filesystem::path plugin_dir_with_mock(const char* name) {
  const std::filesystem::path dir = zt::scratch_dir() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::string file = host::plugin_file_name("mock");
  std::filesystem::copy_file(std::filesystem::path(ZETHUS_BIN_DIR) / file, dir / file);
  return dir;
}

// The "backends" array of a --json report, indexed by the plugin file's backend name.
const json::Value* find_backend(const json::Value& doc, const std::string& name) {
  const json::Value* all = doc.find("backends");
  if (all == nullptr || !all->is_array()) return nullptr;
  for (const json::Value& b : all->as_array()) {
    const json::Value* n = b.find("name");
    if (n != nullptr && n->is_string() && n->as_string() == name) return &b;
  }
  return nullptr;
}

// An adapter file whose modules are `<name>.lora_A.weight` [rank, in] and `<name>.lora_B.weight` [out, rank].
struct AdapterModule {
  std::string name;
  std::uint64_t rank;
  std::uint64_t in;
  std::uint64_t out;
};

std::string write_adapter(const char* file, const std::vector<AdapterModule>& modules, const fixtures::Metadata& metadata = {}) {
  std::vector<fixtures::Tensor> tensors;
  for (const AdapterModule& m : modules) {
    tensors.push_back(make_tensor(m.name + ".lora_A.weight", DType::BF16, {m.rank, m.in}, 3));
    tensors.push_back(make_tensor(m.name + ".lora_B.weight", DType::BF16, {m.out, m.rank}, 4));
  }
  const std::filesystem::path path = zt::scratch_dir() / file;
  zt::write_file(path, fixtures::build_file(tensors, metadata));
  return path_to_utf8(path);
}

// A checkpoint root holding a miniature LTX 2.5 transformer where the family keeps it: two attention linears (with the int8 sidecars the
// engine's files carry) and a feed-forward layer, under the wrapper prefix the real file has.
std::filesystem::path write_ltx_root(const char* name) {
  const std::filesystem::path root = zt::scratch_dir() / name;
  std::filesystem::remove_all(root);
  std::string relative;
  for (const models::ltx25::FileSpec& f : models::ltx25::distilled_files()) {
    if (f.id == "transformer") relative = std::string(f.path);
  }
  const std::string p = "model.diffusion_model.transformer_blocks.0.";
  const std::filesystem::path file = root / path_from_utf8(relative);
  std::filesystem::create_directories(file.parent_path());
  zt::write_file(file, fixtures::build_file({make_tensor(p + "attn1.to_q.weight", DType::I8, {8, 4}, 5),
                                             make_tensor(p + "attn1.to_q.weight_scale", DType::F32, {8, 1}, 6),
                                             make_tensor(p + "attn1.to_out.0.weight", DType::I8, {4, 8}, 7),
                                             make_tensor(p + "ff.net.0.proj.weight", DType::I8, {16, 4}, 8)}));
  return root;
}

}  // namespace

ZT_TEST(cli, help_version_and_components) {
  const Run none = run_cli({});
  ZT_CHECK_EQ(none.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(none.out, "manifest verify"));

  const Run help = run_cli({"help"});
  ZT_CHECK_EQ(help.code, zethus::cli::kExitOk);

  const Run v = run_cli({"version"});
  ZT_CHECK_EQ(v.code, 0);
  ZT_CHECK(contains(v.out, "zethus-core 0.1.0"));
  ZT_CHECK(contains(v.out, "vendor backends compiled:"));
  ZT_CHECK_EQ(run_cli({"--version"}).out, v.out);

  const Run c = run_cli({"components"});
  ZT_CHECK_EQ(c.code, 0);
  ZT_CHECK(contains(c.out, "transformer"));
  ZT_CHECK(contains(c.out, "VOCODER_COMFY_KEYS_FILTER"));
  ZT_CHECK(!contains(c.out, "veda_predictor"));  // with no --family the list is LTX 2.5 Distilled's

  // --family names another family's components, by its canonical key or by the older spelling a manifest accepts
  const Run h3 = run_cli({"components", "--family", "h3_fl2va"});
  ZT_CHECK_EQ(h3.code, 0);
  ZT_CHECK(contains(h3.out, "veda_predictor"));
  ZT_CHECK(contains(h3.out, "latent_upscaler"));
  ZT_CHECK(contains(h3.out, "_strip_text_encoder_wrapper"));
  ZT_CHECK(!contains(h3.out, "vocoder"));
  const Run ltx_alias = run_cli({"components", "--family=ltx2_5_distilled"});
  ZT_CHECK_EQ(ltx_alias.code, 0);
  ZT_CHECK_EQ(ltx_alias.out, c.out);

  const Run nope = run_cli({"components", "--family", "nonsense"});
  ZT_CHECK_EQ(nope.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(nope.err, "unknown family 'nonsense'"));
  ZT_CHECK(contains(nope.err, "h3_fl2va"));  // the error lists what is known
  ZT_CHECK(nope.out.empty());
}

ZT_TEST(cli, usage_errors_exit_2_and_name_the_problem) {
  for (const auto& args : std::vector<std::vector<std::string>>{
           {"frobnicate"},
           {"inspect"},
           {"inspect", "a", "b"},
           {"inspect", "a", "--nonsense"},
           {"inspect", "a", "-x"},
           {"inspect", "a", "--json=1"},
           {"bind", "a"},
           {"bind", "a", "--component"},
           {"inspect-adapter"},
           {"inspect-adapter", "a", "b"},
           {"inspect-adapter", "a", "--nonsense"},
           {"inspect-adapter", "a", "--family"},
           {"inspect-adapter", "a", "--json=1"},
           {"hash"},
           {"manifest"},
           {"manifest", "polish"},
           {"manifest", "seed", "extra"},
           {"manifest", "seed", "--family"},
           {"components", "--family"},
           {"components", "extra"},
           {"version", "extra"},
           {"backends", "extra"},
           {"backends", "--nonsense"},
           {"backends", "--json=1"},
           {"backends", "--plugin-dir"},
           {"generate"},
           {"generate", "--model"},
           {"generate", "--model", "mock", "--nonsense"},
           {"generate", "--model", "mock", "--steps", "abc"},
           {"generate", "--model", "mock", "--cfg", "nan"},
           {"generate", "--model", "mock", "--lora", "foo:notanumber"},
           {"generate", "--model", "mock", "--json=1"},
           {"generate", "--model", "mock", "extra"},
       }) {
    const Run r = run_cli(args);
    ZT_CHECK_EQ(r.code, zethus::cli::kExitUsage);
    ZT_CHECK(contains(r.err, "error:"));
    ZT_CHECK(r.out.empty());
  }
  const Run unknown = run_cli({"bind", write_sample("cli_bind.safetensors"), "--component", "nonsense"});
  ZT_CHECK_EQ(unknown.code, 2);
  ZT_CHECK(contains(unknown.err, "unknown component 'nonsense'"));
}

ZT_TEST(cli, inspect_prints_a_summary_and_optionally_json) {
  const std::string file = write_sample("cli_inspect.safetensors");

  const Run text = run_cli({"inspect", file});
  ZT_CHECK_EQ(text.code, 0);
  ZT_CHECK(contains(text.out, "tensors:  3"));
  ZT_CHECK(contains(text.out, "BF16 x1"));
  ZT_CHECK(contains(text.out, "config (7 bytes)"));
  ZT_CHECK(!contains(text.out, "model.diffusion_model.b"));  // tensors only on request

  const Run listed = run_cli({"inspect", file, "--tensors"});
  ZT_CHECK(contains(listed.out, "model.diffusion_model.b"));
  ZT_CHECK(contains(listed.out, "[2, 3]"));

  const Run js = run_cli({"inspect", file, "--json", "--tensors"});
  ZT_CHECK_EQ(js.code, 0);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  ZT_CHECK_EQ(doc->find("tensor_count")->as_number().u64, 3u);
  ZT_CHECK_EQ(doc->find("dtypes")->find("F32")->as_number().u64, 1u);
  ZT_CHECK_EQ(doc->find("tensors")->as_array().size(), 3u);
  ZT_CHECK_EQ(doc->find("metadata")->as_array().size(), 2u);

  const Run missing = run_cli({"inspect", path_to_utf8(zt::scratch_dir() / "nope.safetensors")});
  ZT_CHECK_EQ(missing.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(missing.err, "error: not_found"));
}

ZT_TEST(cli, inspect_adapter_describes_a_file_and_lists_its_modules) {
  const std::string file = write_adapter("cli_adapter.safetensors",
                                         {{"diffusion_model.transformer_blocks.0.attn1.to_q", 2, 4, 8},
                                          {"diffusion_model.transformer_blocks.0.attn1.to_out", 2, 8, 4}},
                                         {{"lora_rank", "2"}, {"lora_alpha", "4"}, {"unrelated", "x"}});

  const Run text = run_cli({"inspect-adapter", file});
  ZT_CHECK_EQ(text.code, 0);
  ZT_CHECK(contains(text.out, "tensors:    4"));
  ZT_CHECK(contains(text.out, "modules:    2 low-rank, rank 2; factors lora_A/lora_B; names dotted"));
  ZT_CHECK(contains(text.out, "alpha:      no alpha tensors (the scale is folded into the factors)"));
  ZT_CHECK(contains(text.out, "metadata:   lora_alpha=4, lora_rank=2"));  // the keys that concern the scale, and no others
  ZT_CHECK(contains(text.out, "problems:   none"));
  ZT_CHECK(!contains(text.out, "binding:"));                                       // no family named, nothing to bind against
  ZT_CHECK(!contains(text.out, "diffusion_model.transformer_blocks.0.attn1.to_q"));  // the modules only on request

  const Run listed = run_cli({"inspect-adapter", file, "--modules"});
  ZT_CHECK_EQ(listed.code, 0);
  ZT_CHECK(contains(listed.out, "diffusion_model.transformer_blocks.0.attn1.to_q"));
  ZT_CHECK(contains(listed.out, "rank 2"));
  ZT_CHECK(contains(listed.out, "scale 1 "));  // no alpha anywhere: the scale is 1

  const Run js = run_cli({"inspect-adapter", file, "--json", "--modules"});
  ZT_CHECK_EQ(js.code, 0);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  ZT_CHECK_EQ(doc->find("module_count")->as_number().u64, 2u);
  ZT_CHECK_EQ(doc->find("min_rank")->as_number().u64, 2u);
  ZT_CHECK_EQ(doc->find("max_rank")->as_number().u64, 2u);
  ZT_CHECK(!doc->find("variable_rank")->as_bool());
  ZT_CHECK_EQ(doc->find("factor_names")->as_string(), "lora_A/lora_B");
  ZT_CHECK_EQ(doc->find("module_spelling")->as_string(), "dotted");
  ZT_CHECK(doc->find("alpha")->is_null());
  ZT_CHECK(doc->find("header_alpha")->is_null());
  ZT_CHECK(doc->find("usable")->as_bool());
  ZT_CHECK_EQ(doc->find("metadata")->as_array().size(), 2u);
  ZT_CHECK(doc->find("binding") == nullptr);
  const json::Value* modules = doc->find("modules");
  ZT_REQUIRE(modules != nullptr && modules->is_array());
  ZT_REQUIRE_EQ(modules->as_array().size(), 2u);
  const json::Value& first = modules->as_array()[0];
  ZT_CHECK_EQ(first.find("name")->as_string(), "diffusion_model.transformer_blocks.0.attn1.to_out");  // name order
  ZT_CHECK_EQ(first.find("rank")->as_number().u64, 2u);
  ZT_CHECK_EQ(first.find("in_features")->as_number().u64, 8u);
  ZT_CHECK_EQ(first.find("out_features")->as_number().u64, 4u);
  ZT_CHECK_EQ(first.find("dtype")->as_string(), "BF16");
  ZT_CHECK_EQ(first.find("scale")->as_number().f64, 1.0);
  ZT_CHECK(first.find("fate") == nullptr);

  // A file that is not an adapter is described, with the reason, and the exit status says it is not usable.
  const Run not_adapter = run_cli({"inspect-adapter", write_sample("cli_adapter_not.safetensors")});
  ZT_CHECK_EQ(not_adapter.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(not_adapter.out, "problems:   the file holds no low-rank factor pair"));

  const Run missing = run_cli({"inspect-adapter", path_to_utf8(zt::scratch_dir() / "nope.safetensors")});
  ZT_CHECK_EQ(missing.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(missing.err, "error: not_found"));
}

ZT_TEST(cli, inspect_adapter_says_whether_the_family_takes_the_adapter) {
  const std::string ckpts = path_to_utf8(write_ltx_root("cli_adapter_root"));
  const auto find_module = [](const json::Value& doc, const std::string& name) -> const json::Value* {
    const json::Value* all = doc.find("modules");
    if (all == nullptr || !all->is_array()) return nullptr;
    for (const json::Value& m : all->as_array()) {
      if (m.find("name")->as_string() == name) return &m;
    }
    return nullptr;
  };

  // The adapter's names are the model's own, except that the file says to_out where the model's layer is to_out.0, and its ranks differ.
  const std::string fits = write_adapter("cli_adapter_fits.safetensors", {{"diffusion_model.transformer_blocks.0.attn1.to_q", 2, 4, 8},
                                                                          {"diffusion_model.transformer_blocks.0.attn1.to_out", 2, 8, 4},
                                                                          {"diffusion_model.transformer_blocks.0.ff.net.0.proj", 3, 4, 16}});
  const Run ok = run_cli({"inspect-adapter", fits, "--family", "ltx25_distilled", "--ckpts", ckpts});
  ZT_CHECK_EQ(ok.code, 0);
  ZT_CHECK(contains(ok.out, "ranks 2 to 3 (they differ from module to module)"));
  ZT_CHECK(contains(ok.out, "family:     ltx25_distilled"));
  ZT_CHECK(contains(ok.out, "binding:    fits: 3 bound, 0 skipped, 0 missing, 0 with shapes that disagree"));
  // The older spelling of the family is the same family and says the same.
  ZT_CHECK_EQ(run_cli({"inspect-adapter", fits, "--family=ltx2_5_distilled", "--ckpts", ckpts}).out, ok.out);

  const Run listed = run_cli({"inspect-adapter", fits, "--family", "ltx25_distilled", "--ckpts", ckpts, "--modules"});
  ZT_CHECK(contains(listed.out, "[bound: transformer_blocks.0.attn1.to_out.0]"));

  const Run js = run_cli({"inspect-adapter", fits, "--family", "ltx25_distilled", "--ckpts", ckpts, "--json", "--modules"});
  ZT_CHECK_EQ(js.code, 0);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  const json::Value* binding = doc->find("binding");
  ZT_REQUIRE(binding != nullptr);
  ZT_CHECK_EQ(binding->find("family")->as_string(), "ltx25_distilled");
  ZT_CHECK_EQ(binding->find("status")->as_string(), "fits");
  ZT_CHECK_EQ(binding->find("reason")->as_string(), "");
  ZT_CHECK_EQ(binding->find("bound")->as_number().u64, 3u);
  ZT_CHECK_EQ(binding->find("mismatched")->as_number().u64, 0u);
  const json::Value* to_out = find_module(*doc, "diffusion_model.transformer_blocks.0.attn1.to_out");
  ZT_REQUIRE(to_out != nullptr);
  ZT_CHECK_EQ(to_out->find("fate")->as_string(), "bound");
  ZT_CHECK_EQ(to_out->find("target")->as_string(), "transformer_blocks.0.attn1.to_out.0");

  // The text path is left out on purpose, as the reference loader leaves it, and the report says so.
  const std::string with_text = write_adapter("cli_adapter_text.safetensors", {{"diffusion_model.transformer_blocks.0.attn1.to_q", 2, 4, 8},
                                                                               {"text_embedding_projection.video_aggregate_embed", 2, 6, 6}});
  const Run text_path = run_cli({"inspect-adapter", with_text, "--family", "ltx25_distilled", "--ckpts", ckpts});
  ZT_CHECK_EQ(text_path.code, 0);
  ZT_CHECK(contains(text_path.out, "binding:    fits: 1 bound, 1 skipped, 0 missing, 0 with shapes that disagree (the text path"));

  // A layer the factors do not fit is another version of the model: refused, with the reason and the exit status.
  const std::string wrong_width = write_adapter("cli_adapter_wide.safetensors", {{"diffusion_model.transformer_blocks.0.attn1.to_q", 2, 5, 8}});
  const Run wide = run_cli({"inspect-adapter", wrong_width, "--family", "ltx25_distilled", "--ckpts", ckpts});
  ZT_CHECK_EQ(wide.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(wide.out, "binding:    refused: module 'diffusion_model.transformer_blocks.0.attn1.to_q'"));
  ZT_CHECK(contains(wide.out, "another version of this model"));
  ZT_CHECK(contains(wide.out, "0 bound, 0 skipped, 0 missing, 1 with shapes that disagree"));

  // A module the model does not have refuses the whole adapter, whatever else binds.
  const std::string stranger = write_adapter("cli_adapter_stranger.safetensors", {{"diffusion_model.transformer_blocks.0.attn1.to_q", 2, 4, 8},
                                                                                  {"diffusion_model.transformer_blocks.0.attn9.to_q", 2, 4, 8}});
  const Run lost = run_cli({"inspect-adapter", stranger, "--family", "ltx25_distilled", "--ckpts", ckpts, "--json"});
  ZT_CHECK_EQ(lost.code, zethus::cli::kExitFailure);
  const Result<json::Value> lost_doc = json::parse(lost.out);
  ZT_REQUIRE_OK(lost_doc);
  ZT_CHECK_EQ(lost_doc->find("binding")->find("status")->as_string(), "refused");
  ZT_CHECK_EQ(lost_doc->find("binding")->find("bound")->as_number().u64, 1u);
  ZT_CHECK_EQ(lost_doc->find("binding")->find("missing")->as_number().u64, 1u);
  ZT_CHECK(contains(lost_doc->find("binding")->find("reason")->as_string(), "is not one of the model's modules"));
  ZT_CHECK_EQ(lost_doc->find("binding")->find("problems")->as_array().size(), 1u);
  ZT_CHECK(lost_doc->find("usable")->as_bool());  // the file is a fine adapter; it is the model that does not take it

  // What cannot be checked is said, and is not a pass: a checkpoint that is not there.
  // (h3_fl2va's naming ported with the H3 LoRA wiring, 20983184a, so the unavailable
  // here is the absent H3 checkpoint under the scratch root, not unported naming.)
  const Run h3 = run_cli({"inspect-adapter", fits, "--family", "h3_fl2va", "--ckpts", ckpts});
  ZT_CHECK_EQ(h3.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(h3.out, "family:     h3_fl2va"));
  ZT_CHECK(contains(h3.out, "binding:    not checked: cannot find"));
  const Run h3_json = run_cli({"inspect-adapter", fits, "--family", "h3_fl2va", "--ckpts", ckpts, "--json"});
  const Result<json::Value> h3_doc = json::parse(h3_json.out);
  ZT_REQUIRE_OK(h3_doc);
  ZT_CHECK_EQ(h3_doc->find("binding")->find("status")->as_string(), "unavailable");
  ZT_CHECK(h3_doc->find("binding")->find("bound") == nullptr);

  const std::filesystem::path empty_root = zt::scratch_dir() / "cli_adapter_empty_root";
  std::filesystem::remove_all(empty_root);
  std::filesystem::create_directories(empty_root);
  const Run absent = run_cli({"inspect-adapter", fits, "--family", "ltx25_distilled", "--ckpts", path_to_utf8(empty_root)});
  ZT_CHECK_EQ(absent.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(absent.out, "binding:    not checked: cannot find"));

  const Run nobody = run_cli({"inspect-adapter", fits, "--family", "nonsense"});
  ZT_CHECK_EQ(nobody.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(nobody.err, "unknown family 'nonsense'"));
  ZT_CHECK(nobody.out.empty());
}

ZT_TEST(cli, bind_reports_the_rule_counts_and_digests) {
  const std::string file = write_sample("cli_bind2.safetensors");
  const Run r = run_cli({"bind", file, "--component", "transformer", "--list"});
  ZT_CHECK_EQ(r.code, 0);
  ZT_CHECK(contains(r.out, "rule:       LTXV_MODEL_COMFY_PREFIX_MAP"));
  ZT_CHECK(contains(r.out, "bindings:   2"));
  ZT_CHECK(contains(r.out, "skipped:    1"));
  ZT_CHECK(contains(r.out, "passthrough: no"));
  ZT_CHECK(contains(r.out, "a <- model.diffusion_model.a"));
  ZT_CHECK(contains(r.out, "b <- model.diffusion_model.b"));

  // the same file under a rule that matches nothing: said out loud, not silent
  const Run pass = run_cli({"bind", file, "--component", "vocoder"});
  ZT_CHECK_EQ(pass.code, 0);
  ZT_CHECK(contains(pass.out, "passthrough: YES"));
}

ZT_TEST(cli, hash_matches_sha256) {
  const std::filesystem::path path = zt::scratch_dir() / "cli_hash.bin";
  const std::vector<std::uint8_t> bytes = fixtures::pattern(1000, 3);
  zt::write_file(path, bytes);
  const Run r = run_cli({"hash", path_to_utf8(path)});
  ZT_CHECK_EQ(r.code, 0);
  ZT_CHECK(r.out.rfind(sha256_hex(std::span<const std::uint8_t>(bytes)) + "  ", 0) == 0);
  ZT_CHECK_EQ(run_cli({"hash", path_to_utf8(zt::scratch_dir() / "nope.bin")}).code, 1);
}

ZT_TEST(cli, manifest_verify_reports_match_and_mismatch_with_the_exit_status) {
  const std::filesystem::path root = zt::scratch_dir() / "cli_manifest_root";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path file = root / "t.safetensors";
  zt::write_file(file, fixtures::build_file({make_tensor("diffusion_model.w", DType::F32, {4}, 1)}, {{"config", "{}"}}));

  Result<models::ManifestComponent> c =
      models::measure_component("transformer", "t.safetensors", file, models::ltx25::rule_for(models::ltx25::Component::Transformer), false);
  ZT_REQUIRE_OK(c);
  models::Manifest m;
  m.family = "ltx25_distilled";  // `manifest verify` binds each component with the rules of the manifest's family
  m.components.push_back(*c);
  const std::filesystem::path manifest = zt::scratch_dir() / "cli_manifest.json";
  const std::string text = models::manifest_to_json(m);
  zt::write_file(manifest, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));

  const Run ok = run_cli({"manifest", "verify", "--manifest", path_to_utf8(manifest), "--ckpts", path_to_utf8(root)});
  ZT_CHECK_EQ(ok.code, 0);
  ZT_CHECK(contains(ok.out, "MATCH    transformer"));
  ZT_CHECK(contains(ok.out, "all components match the manifest"));

  // change the file under the manifest's feet
  zt::write_file(file, fixtures::build_file({make_tensor("diffusion_model.w", DType::F32, {5}, 1)}, {{"config", "{}"}}));
  const Run bad = run_cli({"manifest", "verify", "--manifest", path_to_utf8(manifest), "--ckpts=" + path_to_utf8(root)});
  ZT_CHECK_EQ(bad.code, 1);
  ZT_CHECK(contains(bad.out, "MISMATCH transformer"));
  ZT_CHECK(contains(bad.out, "tensor_table_sha256"));

  std::filesystem::remove(file);
  const Run gone = run_cli({"manifest", "verify", "--manifest", path_to_utf8(manifest), "--ckpts", path_to_utf8(root)});
  ZT_CHECK_EQ(gone.code, 1);
  ZT_CHECK(contains(gone.out, "MISSING  transformer"));

  const Run no_manifest = run_cli({"manifest", "verify", "--manifest", path_to_utf8(zt::scratch_dir() / "none.json")});
  ZT_CHECK_EQ(no_manifest.code, 1);
  ZT_CHECK(contains(no_manifest.err, "not_found"));
}

ZT_TEST(cli, manifest_seed_fails_clearly_when_the_files_are_absent) {
  const std::filesystem::path empty_root = zt::scratch_dir() / "cli_empty_root";
  std::filesystem::remove_all(empty_root);
  std::filesystem::create_directories(empty_root);
  const Run r = run_cli({"manifest", "seed", "--ckpts", path_to_utf8(empty_root)});
  ZT_CHECK_EQ(r.code, 1);
  ZT_CHECK(contains(r.err, "cannot find"));
  ZT_CHECK(r.out.empty());
}

ZT_TEST(cli, the_family_option_selects_the_rules_and_the_files) {
  // bind: the same file is bound by the rule of the family named, and a component the family lacks is a usage error
  const std::filesystem::path path = zt::scratch_dir() / "cli_h3_bind.safetensors";
  zt::write_file(path, fixtures::build_file({make_tensor("model.diffusion_model.transformer_blocks.2.attn.softmax_gate.w",
                                                         DType::F32, {4}, 1),
                                             make_tensor("diffusion_model.final_layer.video_out.weight", DType::BF16, {2, 2}, 2)}));
  const Run h3 = run_cli({"bind", path_to_utf8(path), "--component", "veda_predictor", "--family", "h3_fl2va", "--list"});
  ZT_CHECK_EQ(h3.code, 0);
  ZT_CHECK(contains(h3.out, "component:  veda_predictor"));
  ZT_CHECK(contains(h3.out, "rule:       H3_STRIP_WRAPPERS"));
  ZT_CHECK(contains(h3.out, "bindings:   2"));
  ZT_CHECK(contains(h3.out, "skipped:    0"));
  ZT_CHECK(contains(h3.out, "blocks.2.attn.vdn.softmax_gate.w <- model.diffusion_model.transformer_blocks.2.attn.softmax_gate.w"));
  ZT_CHECK(contains(h3.out, "final_layer.video_out.weight <- diffusion_model.final_layer.video_out.weight"));

  const Run lacks = run_cli({"bind", path_to_utf8(path), "--component", "vocoder", "--family", "h3_fl2va"});
  ZT_CHECK_EQ(lacks.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(lacks.err, "unknown component 'vocoder'"));
  ZT_CHECK(contains(lacks.err, "--family h3_fl2va"));
  const Run other = run_cli({"bind", path_to_utf8(path), "--component", "transformer", "--family", "nonsense"});
  ZT_CHECK_EQ(other.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(other.err, "unknown family 'nonsense'"));

  // manifest seed: the family's own files are looked for, and a family nobody knows is a usage error
  const std::filesystem::path empty_root = zt::scratch_dir() / "cli_h3_empty_root";
  std::filesystem::remove_all(empty_root);
  std::filesystem::create_directories(empty_root);
  const Run seed = run_cli({"manifest", "seed", "--family", "h3_fl2va", "--ckpts", path_to_utf8(empty_root)});
  ZT_CHECK_EQ(seed.code, 1);
  ZT_CHECK(contains(seed.err, "measuring the h3_fl2va files"));
  ZT_CHECK(contains(seed.err, "MiniMax-H3-FL2VA_int8_convrot.safetensors"));  // the first file it looks for
  ZT_CHECK(seed.out.empty());
  const Run nobody = run_cli({"manifest", "seed", "--family", "nonsense", "--ckpts", path_to_utf8(empty_root)});
  ZT_CHECK_EQ(nobody.code, zethus::cli::kExitUsage);
  ZT_CHECK(contains(nobody.err, "unknown family 'nonsense'"));
}

// ------------------------------------------------------------------------------------------- backends

ZT_TEST(cli, backends_reports_what_a_plugin_says_about_itself) {
  const std::filesystem::path dir = plugin_dir_with_mock("cli_backends_ok");

  const Run text = run_cli({"backends", "--plugin-dir", path_to_utf8(dir)});
  ZT_CHECK_EQ(text.code, 0);
  ZT_CHECK(text.err.empty());
  ZT_CHECK(contains(text.out, "backend plugins in "));
  ZT_CHECK(contains(text.out, "mock "));
  ZT_CHECK(contains(text.out, "vendor reference, runs on the host"));
  ZT_CHECK(contains(text.out, "built against: none (host reference arithmetic)"));
  ZT_CHECK(contains(text.out, "does not count the device memory it holds"));  // ABI 1.16: the mock declines by default
  ZT_CHECK(contains(text.out, "gemm reference_gemm"));
  ZT_CHECK(contains(text.out, "F32 x F32 -> F32, compute F32"));
  ZT_CHECK(contains(text.out, "F16 x F16 -> F32, compute F32"));
  ZT_CHECK(contains(text.out, "BF16 x BF16 -> BF16, compute F32"));
  ZT_CHECK(contains(text.out, "I8 x I8 -> I32, compute I32"));
  ZT_CHECK(contains(text.out, "no device context was created and no GPU was touched"));

  const Run js = run_cli({"backends", "--plugin-dir=" + path_to_utf8(dir), "--json"});
  ZT_CHECK_EQ(js.code, 0);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  ZT_CHECK(doc->find("static_queries_only")->as_bool());
  ZT_CHECK_EQ(doc->find("backends")->as_array().size(), 1u);
  const json::Value* mock = find_backend(*doc, "mock");
  ZT_REQUIRE(mock != nullptr);
  ZT_CHECK(mock->find("loaded")->as_bool());
  ZT_CHECK_EQ(mock->find("backend")->as_string(), std::string("mock"));
  ZT_CHECK_EQ(mock->find("vendor")->as_string(), std::string("reference"));
  ZT_CHECK(!mock->find("device")->as_bool());
  ZT_REQUIRE(mock->find("memory_counters") != nullptr);
  ZT_CHECK(!mock->find("memory_counters")->as_bool());
  const json::Value* gemm = mock->find("gemm");
  ZT_REQUIRE(gemm != nullptr && gemm->is_array() && !gemm->as_array().empty());
  const json::Value& first = gemm->as_array().front();
  ZT_CHECK_EQ(first.find("name")->as_string(), std::string("reference_gemm"));
  ZT_CHECK(first.find("strided_batch")->as_bool());
  bool has_int8 = false;
  for (const json::Value& c : first.find("combos")->as_array()) {
    has_int8 = has_int8 || (c.find("a")->as_string() == "I8" && c.find("c")->as_string() == "I32");
  }
  ZT_CHECK(has_int8);
}

ZT_TEST(cli, backends_names_a_file_that_is_not_a_plugin_and_still_lists_the_rest) {
  const std::filesystem::path dir = plugin_dir_with_mock("cli_backends_mixed");
  const std::string not_a_library = "this is not a library";
  zt::write_file(dir / host::plugin_file_name("bogus"),
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(not_a_library.data()), not_a_library.size()));

  const Run text = run_cli({"backends", "--plugin-dir", path_to_utf8(dir)});
  ZT_CHECK_EQ(text.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(text.out, "bogus    FAILED"));
  ZT_CHECK(contains(text.out, "vendor reference"));  // the mock is still reported

  const Run js = run_cli({"backends", "--plugin-dir", path_to_utf8(dir), "--json"});
  ZT_CHECK_EQ(js.code, 1);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  const json::Value* bogus = find_backend(*doc, "bogus");
  ZT_REQUIRE(bogus != nullptr);
  ZT_CHECK(!bogus->find("loaded")->as_bool());
  ZT_CHECK(bogus->find("error") != nullptr && !bogus->find("error")->find("message")->as_string().empty());
  ZT_CHECK(bogus->find("gemm") == nullptr);
  const json::Value* mock = find_backend(*doc, "mock");
  ZT_REQUIRE(mock != nullptr);
  ZT_CHECK(mock->find("loaded")->as_bool());
}

ZT_TEST(cli, backends_fails_clearly_for_a_missing_or_empty_directory) {
  const Run missing = run_cli({"backends", "--plugin-dir", path_to_utf8(zt::scratch_dir() / "cli_backends_nowhere")});
  ZT_CHECK_EQ(missing.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(missing.err, "is not a directory"));
  ZT_CHECK(missing.out.empty());

  const std::filesystem::path empty = zt::scratch_dir() / "cli_backends_empty";
  std::filesystem::remove_all(empty);
  std::filesystem::create_directories(empty);
  const Run none = run_cli({"backends", "--plugin-dir", path_to_utf8(empty)});
  ZT_CHECK_EQ(none.code, zethus::cli::kExitFailure);
  ZT_CHECK(contains(none.err, "no backend plugins"));
  ZT_CHECK(none.out.empty());
}

ZT_TEST(cli, backends_by_default_lists_every_plugin_built_beside_the_program_and_opens_no_vendor_library) {
  // Whatever this build produced (the mock always; the HIP and CUDA plugins when their presets are on) is
  // loaded and described from the program's own directory, and no vendor module is mapped afterwards.
  const std::vector<std::string> built = host::discover_plugins(ZETHUS_BIN_DIR);
  ZT_REQUIRE(!built.empty());

  const Run js = run_cli({"backends", "--json"});
  ZT_CHECK_EQ(js.code, 0);
  const Result<json::Value> doc = json::parse(js.out);
  ZT_REQUIRE_OK(doc);
  const json::Value* all = doc->find("backends");
  ZT_REQUIRE(all != nullptr);
  std::set<std::string> listed;
  for (const json::Value& b : all->as_array()) {
    listed.insert(b.find("name")->as_string());
    ZT_CHECK(b.find("loaded")->as_bool());
    ZT_CHECK(!b.find("gemm")->as_array().empty());
  }
  ZT_CHECK(listed == std::set<std::string>(built.begin(), built.end()));
  ZT_CHECK(listed.count("mock") == 1);
  zt::expect_no_vendor_module();
}

ZT_TEST(cli, generate_runs_standalone_and_honors_json_adapters_and_refusals) {
  const std::filesystem::path plugins = plugin_dir_with_mock("cli_generate_mock");
  const std::filesystem::path empty_manifests = zt::scratch_dir() / "cli_generate_empty_manifests";
  std::filesystem::remove_all(empty_manifests);
  std::filesystem::create_directories(empty_manifests);

  // 1. Standalone mock generation with --json --quiet exits 0 and emits valid JSON outcome.
  {
    const Run r = run_cli({"generate", "--model", "mock", "--steps", "2", "--seed", "42", "--prompt", "hello",
                           "--plugin-dir", path_to_utf8(plugins), "--manifests", path_to_utf8(empty_manifests), "--json", "--quiet"});
    ZT_CHECK_EQ(r.code, zethus::cli::kExitOk);
    ZT_CHECK(r.err.empty());
    const Result<json::Value> doc = json::parse(r.out);
    ZT_REQUIRE_OK(doc);
    ZT_CHECK_EQ(doc->find("status")->as_string(), std::string("completed"));
    ZT_CHECK_EQ(doc->find("event")->as_string(), std::string("job_completed"));
    ZT_CHECK_EQ(doc->find("model")->as_string(), std::string("mock"));
    ZT_CHECK_EQ(doc->find("backend")->as_string(), std::string("mock"));
    const json::Value* outcome = doc->find("outcome");
    ZT_REQUIRE(outcome != nullptr && outcome->is_object());
    ZT_REQUIRE(outcome->find("result") != nullptr && outcome->find("result")->is_object());
  }

  // 2. Repeatable --lora (both name:strength and Windows drive-letter path without breaking on ':') + --image-start.
  {
    const Run r = run_cli({"generate", "--model", "mock", "--steps", "2", "--seed", "7",
                           "--lora", "foo.safetensors:0.75", "--lora", R"(S:\loras\bar.safetensors)",
                           "--image-start", "/tmp/a.png", "--plugin-dir", path_to_utf8(plugins),
                           "--manifests", path_to_utf8(empty_manifests), "--json", "--quiet"});
    ZT_CHECK_EQ(r.code, zethus::cli::kExitOk);
    const Result<json::Value> doc = json::parse(r.out);
    ZT_REQUIRE_OK(doc);
    const json::Value* outcome = doc->find("outcome");
    ZT_REQUIRE(outcome != nullptr);
    const json::Value* result = outcome->find("result");
    ZT_REQUIRE(result != nullptr);
    const json::Value* adapters = result->find("adapters");
    ZT_REQUIRE(adapters != nullptr && adapters->is_array());
    ZT_REQUIRE_EQ(adapters->as_array().size(), 2u);
    ZT_CHECK_EQ(adapters->as_array()[0].find("name")->as_string(), std::string("foo.safetensors"));
    ZT_CHECK_NEAR(adapters->as_array()[0].find("strength")->as_number().f64, 0.75, 1e-9);
    ZT_CHECK_EQ(adapters->as_array()[1].find("name")->as_string(), std::string("bar.safetensors"));
    ZT_CHECK_EQ(adapters->as_array()[1].find("path")->as_string(), std::string(R"(S:\loras\bar.safetensors)"));
    ZT_CHECK_NEAR(adapters->as_array()[1].find("strength")->as_number().f64, 1.0, 1e-9);
  }

  // 3. Unknown model is rejected with exit 1.
  {
    const Run r = run_cli({"generate", "--model", "nonexistent", "--plugin-dir", path_to_utf8(plugins),
                           "--manifests", path_to_utf8(empty_manifests), "--json", "--quiet"});
    ZT_CHECK_EQ(r.code, zethus::cli::kExitFailure);
    const Result<json::Value> doc = json::parse(r.out);
    ZT_REQUIRE_OK(doc);
    ZT_CHECK_EQ(doc->find("status")->as_string(), std::string("rejected"));
    ZT_CHECK(contains(doc->find("error")->as_string(), "unknown model"));
  }

  // 4. Invalid --profile 5 fails settings validation with exit 1.
  {
    const Run r = run_cli({"generate", "--model", "mock", "--profile", "5", "--plugin-dir", path_to_utf8(plugins),
                           "--manifests", path_to_utf8(empty_manifests), "--quiet"});
    ZT_CHECK_EQ(r.code, zethus::cli::kExitFailure);
    ZT_CHECK(contains(r.err, "error:"));
    ZT_CHECK(r.out.empty());
  }

  // 5. Carried manifest family refuses missing pre-staged text cleanly via exit 1.
  {
    const std::filesystem::path ckpts = zt::scratch_dir() / "cli_generate_ltx_ckpts";
    const std::filesystem::path manifests = zt::scratch_dir() / "cli_generate_ltx_manifests";
    const std::filesystem::path outputs = zt::scratch_dir() / "cli_generate_ltx_outputs";
    std::filesystem::remove_all(ckpts);
    std::filesystem::remove_all(manifests);
    std::filesystem::remove_all(outputs);
    std::filesystem::create_directories(ckpts);
    std::filesystem::create_directories(manifests);
    std::filesystem::create_directories(outputs);
    const std::filesystem::path sample = ckpts / "t.safetensors";
    zt::write_file(sample, fixtures::build_file({make_tensor("diffusion_model.w", DType::F32, {4}, 1)}, {{"config", "{}"}}));
    Result<models::ManifestComponent> comp =
        models::measure_component("transformer", "t.safetensors", sample, models::ltx25::rule_for(models::ltx25::Component::Transformer), false);
    ZT_REQUIRE_OK(comp);
    models::Manifest m;
    m.family = "ltx25_distilled";
    m.components.push_back(*comp);
    const std::string mtext = models::manifest_to_json(m);
    zt::write_file(manifests / "ltx25_distilled.json",
                   std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(mtext.data()), mtext.size()));

    const Run r = run_cli({"generate", "--model", "ltx25_distilled", "--steps", "2", "--plugin-dir", path_to_utf8(plugins),
                           "--manifests", path_to_utf8(manifests), "--ckpts", path_to_utf8(ckpts),
                           "--outputs", path_to_utf8(outputs), "--json", "--quiet"});
    ZT_CHECK_EQ(r.code, zethus::cli::kExitFailure);
    const Result<json::Value> doc = json::parse(r.out);
    ZT_REQUIRE_OK(doc);
    ZT_CHECK_EQ(doc->find("status")->as_string(), std::string("rejected"));
    ZT_CHECK(contains(doc->find("error")->as_string(), "staged text"));
  }

  zt::expect_no_vendor_module();
}

ZT_TEST(cli, models_and_list_models_discovery) {
  // Test text output
  const Run text = run_cli({"models"});
  ZT_CHECK_EQ(text.code, 0);
  ZT_CHECK(contains(text.out, "Zethus Native Unified Model Discovery (16 Families + LoRAs + Upscalers)"));
  ZT_CHECK(contains(text.out, "ltx25_distilled"));
  ZT_CHECK(contains(text.out, "wan22"));
  ZT_CHECK(contains(text.out, "h3_fl2va"));
  ZT_CHECK(contains(text.out, "qwen21_base"));
  ZT_CHECK(contains(text.out, "krea2_turbo"));

  // Test --list-models flag
  const Run list_flag = run_cli({"--list-models"});
  ZT_CHECK_EQ(list_flag.code, 0);
  ZT_CHECK(contains(list_flag.out, "Zethus Native Unified Model Discovery"));
  ZT_CHECK(contains(list_flag.out, "sulphur"));

  // Test --json mode
  const Run json_run = run_cli({"--list-models", "--json"});
  ZT_CHECK_EQ(json_run.code, 0);
  const Result<json::Value> doc = json::parse(json_run.out);
  ZT_REQUIRE_OK(doc);
  ZT_CHECK_EQ(doc->find("count")->as_number().u64, 21ull);  // 19 + the FL2VA W4A8 and Ref2VA W4A8 families of the merge
  const json::Value* fams = doc->find("families");
  ZT_REQUIRE(fams != nullptr && fams->is_array());
  ZT_CHECK_EQ(fams->as_array().size(), 21u);

  // Check known families present in JSON
  std::set<std::string> seen_fams;
  for (const json::Value& f : fams->as_array()) {
    seen_fams.insert(f.find("family")->as_string());
  }
  ZT_CHECK(seen_fams.count("ltx25_distilled") == 1);
  ZT_CHECK(seen_fams.count("wan22") == 1);
  ZT_CHECK(seen_fams.count("h3_fl2va") == 1);
  ZT_CHECK(seen_fams.count("h3_fasth3_omni") == 1);
  ZT_CHECK(seen_fams.count("h3_eros") == 1);
  ZT_CHECK(seen_fams.count("sulphur") == 1);
  ZT_CHECK(seen_fams.count("qwen21_base") == 1);
  ZT_CHECK(seen_fams.count("qwen21_turbo") == 1);
  ZT_CHECK(seen_fams.count("qwen21_noctq") == 1);
  ZT_CHECK(seen_fams.count("krea_noct") == 1);
  ZT_CHECK(seen_fams.count("krea2_turbo") == 1);
  ZT_CHECK(seen_fams.count("krea2_raw") == 1);
  ZT_CHECK(seen_fams.count("ph3_image") == 1);
  ZT_CHECK(seen_fams.count("minimax_h3_image") == 1);
  ZT_CHECK(seen_fams.count("minimax_h3_image_hybrid") == 1);

  // Test list-models alias
  const Run alias = run_cli({"list-models"});
  ZT_CHECK_EQ(alias.code, 0);
  ZT_CHECK(contains(alias.out, "Single-Command Serving: zethus-core --backend"));
}
