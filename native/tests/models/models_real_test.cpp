// Tests against the REAL LTX 2.5 Distilled checkpoints (about 54 GB under ckpts/, never committed).
//
// Every case skips itself when a file it needs is absent, and the binary then exits 77 so CTest
// reports it as skipped rather than passed. Nothing here touches a GPU: it parses headers, maps files
// read-only and reads a few megabytes of tensor data.
//
// The expected values were produced by native/tests/oracle/ltx_oracle.py, which reads the headers with
// struct + json (not with this code) and runs the reference loader's own functions for the key rules.
#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>

#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::filesystem::path root() { return checkpoint_root(ZETHUS_REPO_ROOT_DIR); }

// Skips the calling case unless all ten files of the family are present.
void need_all_files() {
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    if (!locate_checkpoint(root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
}

std::filesystem::path file_of(std::string_view id) {
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    if (f.id == id) return locate_checkpoint(root(), f.path).value();
  }
  zt::fatal(__FILE__, __LINE__, "unknown component " + std::string(id));
}

}  // namespace

ZT_TEST(real, the_committed_manifest_matches_every_file) {
  need_all_files();
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/ltx2_5_distilled.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, "ltx25_distilled");
  ZT_REQUIRE(m->components.size() == ltx25::distilled_files().size());
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    const ManifestComponent* c = m->find(f.id);
    ZT_REQUIRE(c != nullptr);
    ZT_CHECK_EQ(c->path, f.path);
  }

  for (const ComponentVerdict& v : verify_manifest(*m, root(), false)) {
    if (v.verdict != Verdict::Match) {
      std::string why;
      for (const std::string& p : v.problems) why += "\n    " + p;
      zt::record_failure(__FILE__, __LINE__, "component " + v.id + " does not match the manifest:" + why);
    }
  }
}

ZT_TEST(real, the_committed_manifest_declares_the_section_73_family_fields) {
  // The values the gateway's family table and the engine's pipeline constants declare for this family;
  // probe_manifest_agreement.py holds the manifest to the same numbers from the other side.
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/ltx2_5_distilled.json"));
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  ZT_CHECK_EQ(f.scheduler, std::string("distilled_8_steps_ancestral"));
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 9u);  // eight locked steps
  ZT_CHECK(f.stage_1_sigmas.front() == 1.0 && f.stage_1_sigmas.back() == 0.0);
  ZT_REQUIRE_EQ(f.stage_2_sigmas.size(), 4u);
  ZT_CHECK(f.stage_2_sigmas.front() == 0.85);
  ZT_REQUIRE_EQ(f.stage_2_compact_sigmas.size(), 4u);
  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 32u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{8, 1}));
  ZT_CHECK_EQ(f.frame_min, 17u);
  ZT_CHECK_EQ(f.audio_sample_rate, 48000u);
  ZT_CHECK_EQ(f.quant.size(), m->components.size());
  ZT_CHECK_EQ(f.min_abi, std::string("1.2"));
  ZT_CHECK(std::find(f.golden_workloads.begin(), f.golden_workloads.end(), "ltx25_video_vae") != f.golden_workloads.end());
  ZT_CHECK(std::find(f.golden_workloads.begin(), f.golden_workloads.end(), "ltx25_audio_vae") != f.golden_workloads.end());
  // what the seeder writes for this family is what the file declares
  const ManifestFamilyFields seeded = ltx25_distilled_family_fields();
  ZT_CHECK(seeded.scheduler == f.scheduler && seeded.stage_1_sigmas == f.stage_1_sigmas && seeded.fps == f.fps &&
           seeded.quant == f.quant && seeded.golden_workloads == f.golden_workloads);
}

ZT_TEST(real, no_file_needs_the_fallback_and_none_leaves_a_tensor_unclaimed) {
  need_all_files();
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/ltx2_5_distilled.json"));
  ZT_REQUIRE_OK(m);
  for (const ManifestComponent& c : m->components) {
    ZT_CHECK(!c.passthrough);
    ZT_CHECK_EQ(c.skipped, 0u);
    // the VAE statistics are bound twice (encoder and decoder); nothing else is bound more than once
    const std::uint32_t aliased = (c.id == "video_vae" || c.id == "audio_vae") ? 2u : 0u;
    ZT_CHECK_EQ(c.binding_count, c.tensor_count + aliased);
  }
}

ZT_TEST(real, every_tensor_is_addressable_and_both_of_its_ends_are_readable) {
  need_all_files();
  std::uint64_t total_tensors = 0;
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
    const Result<SafetensorsFile> file = SafetensorsFile::open(file_of(f.id));
    ZT_REQUIRE_OK(file);
    const SafetensorsIndex& ix = file->index();
    ZT_CHECK_EQ(ix.file_size, std::filesystem::file_size(file->path()));
    std::uint64_t sum = 0;
    for (const TensorInfo& t : ix.tensors) {
      const Result<std::span<const std::byte>> bytes = file->tensor_bytes(t);
      ZT_REQUIRE_OK(bytes);
      ZT_REQUIRE(bytes->size() == t.nbytes);
      if (t.nbytes > 0) {
        sum += static_cast<std::uint8_t>(bytes->front());
        sum += static_cast<std::uint8_t>(bytes->back());
      }
      ++total_tensors;
    }
    ZT_CHECK(sum != 0);  // an all-zero checkpoint would be a read failure, not a model
  }
  ZT_CHECK_EQ(total_tensors, 6779u + 170 + 102 + 1227 + 4 + 225 + 225 + 72 + 72 + 1322);
}

ZT_TEST(real, sampled_tensor_windows_match_the_independent_hashes) {
  need_all_files();
  const std::string text = read_text(repo_file("native/tests/data/real_tensor_samples.json"));
  ZT_REQUIRE(!text.empty());
  const Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* samples = doc->find("samples");
  ZT_REQUIRE(samples != nullptr && samples->is_array());
  ZT_CHECK(samples->as_array().size() >= 100);

  std::map<std::string, std::unique_ptr<SafetensorsFile>> open_files;
  std::map<std::string, int> per_component;
  for (const json::Value& s : samples->as_array()) {
    const std::string component = s.find("component")->as_string();
    if (!open_files.count(component)) {
      Result<SafetensorsFile> f = SafetensorsFile::open(file_of(component));
      ZT_REQUIRE_OK(f);
      open_files[component] = std::make_unique<SafetensorsFile>(std::move(f).value());
    }
    const SafetensorsFile& file = *open_files[component];
    const std::string name = s.find("name")->as_string();
    const TensorInfo* t = file.index().find(name);
    if (t == nullptr) {
      zt::record_failure(__FILE__, __LINE__, component + ": tensor '" + name + "' is not in the file");
      continue;
    }
    ZT_CHECK_EQ(t->nbytes, s.find("nbytes")->as_number().u64);
    ZT_CHECK_EQ(std::string(dtype_name(t->dtype)), s.find("dtype")->as_string());
    const auto& shape = s.find("shape")->as_array();
    ZT_REQUIRE(shape.size() == t->rank);
    for (std::size_t i = 0; i < shape.size(); ++i) ZT_CHECK_EQ(t->dims[i], shape[i].as_number().u64);

    const std::uint64_t window = s.find("window")->as_number().u64;
    const Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
    ZT_REQUIRE_OK(bytes);
    ZT_REQUIRE(window <= bytes->size());
    Sha256 head;
    head.update(bytes->first(window));
    ZT_CHECK_EQ(digest_hex(head.finish()), s.find("head_sha256")->as_string());
    Sha256 tail;
    tail.update(bytes->last(window));
    ZT_CHECK_EQ(digest_hex(tail.finish()), s.find("tail_sha256")->as_string());
    ++per_component[component];
  }
  ZT_CHECK_EQ(per_component.size(), 10u);
}

ZT_TEST(real, a_ranged_copy_agrees_with_the_mapping_and_chunks_cover_a_large_tensor) {
  need_all_files();
  const Result<SafetensorsFile> file = SafetensorsFile::open(file_of("video_vae"));
  ZT_REQUIRE_OK(file);
  const SafetensorsIndex& ix = file->index();
  const TensorInfo* largest = &ix.tensors.front();
  for (const TensorInfo& t : ix.tensors) {
    if (t.nbytes > largest->nbytes) largest = &t;
  }
  ZT_CHECK(largest->nbytes > (1u << 20));

  const Result<std::span<const std::byte>> mapped = file->tensor_bytes(*largest);
  ZT_REQUIRE_OK(mapped);

  // 1 MiB staging pieces, as the memory manager's profile does; reassembling them gives the mapping.
  const Result<std::vector<ByteRange>> plan = plan_chunks(*largest, 1u << 20, 0);
  ZT_REQUIRE_OK(plan);
  Sha256 pieces;
  std::vector<std::byte> staging(1u << 20);
  std::uint64_t covered = 0;
  for (const ByteRange& r : *plan) {
    ZT_REQUIRE(r.offset == covered);
    ZT_REQUIRE_OK(file->copy_tensor_range(*largest, r.offset, std::span<std::byte>(staging.data(), r.length)));
    pieces.update(std::span<const std::byte>(staging.data(), r.length));
    covered += r.length;
  }
  ZT_CHECK_EQ(covered, largest->nbytes);
  Sha256 whole;
  whole.update(*mapped);
  ZT_CHECK_EQ(digest_hex(pieces.finish()), digest_hex(whole.finish()));
}
