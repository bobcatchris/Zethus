// Drives the zethus-core command line in-process, on synthetic files, and captures what it prints.
#include <sstream>
#include <string>
#include <vector>

#include "../formats/fixtures.hpp"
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
           {"hash"},
           {"manifest"},
           {"manifest", "polish"},
           {"manifest", "seed", "extra"},
           {"version", "extra"},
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
  m.family = "f";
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
