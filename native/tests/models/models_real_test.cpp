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
#include <optional>
#include <string>

#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/h3.hpp"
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

// Skips the calling case unless all ten files of the uncensored family are present.
void need_uncensored_files() {
  for (const ltx25::FileSpec& f : ltx25::uncensored_files()) {
    if (!locate_checkpoint(root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
}

ZT_TEST(real_uncensored, the_committed_manifest_matches_every_file) {
  need_uncensored_files();
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/ltx25_uncensored.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, "ltx25_uncensored");
  ZT_REQUIRE(m->components.size() == ltx25::uncensored_files().size());

  // The transformer is the GGUF file: every tensor under its own name, except the embeddings
  // connectors embedded in it, which the family loads from their own files.
  const ManifestComponent* transformer = m->find("transformer");
  ZT_REQUIRE(transformer != nullptr);
  ZT_CHECK_EQ(transformer->rule, std::string("GGUF_LTXV_IDENTITY"));
  ZT_CHECK_EQ(transformer->tensor_count, 4349u);
  ZT_CHECK_EQ(transformer->binding_count, 4091u);
  ZT_CHECK_EQ(transformer->skipped, 258u);
  ZT_CHECK(!transformer->config_sha256.empty());

  for (const ComponentVerdict& v : verify_manifest(*m, root(), false)) {
    if (v.verdict != Verdict::Match) {
      std::string why;
      for (const std::string& p : v.problems) why += "\n    " + p;
      zt::record_failure(__FILE__, __LINE__, "component " + v.id + " does not match the manifest:" + why);
    }
  }
}

ZT_TEST(real_uncensored, the_committed_manifest_declares_the_section_73_family_fields) {
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/ltx25_uncensored.json"));
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  // The distilled pipeline's schedule and rates, the GGUF transformer's quant and the ABI that
  // carries DEQUANT_Q6_K.
  const ManifestFamilyFields distilled = ltx25_distilled_family_fields();
  ZT_CHECK(f.stage_1_sigmas == distilled.stage_1_sigmas && f.stage_2_sigmas == distilled.stage_2_sigmas);
  ZT_CHECK(f.scheduler == distilled.scheduler && f.fps == distilled.fps && f.size_snap == distilled.size_snap &&
           f.frame_formula == distilled.frame_formula && f.frame_min == distilled.frame_min &&
           f.audio_sample_rate == distilled.audio_sample_rate);
  ZT_CHECK_EQ(f.min_abi, std::string("1.15"));
  ZT_CHECK_EQ(f.quant.size(), m->components.size());
  bool transformer_q6k = false;
  for (const auto& [id, spec] : f.quant) {
    if (id == "transformer") transformer_q6k = spec == "q6_k_gguf";
  }
  ZT_CHECK(transformer_q6k);
  ZT_CHECK(std::find(f.backend_capabilities.begin(), f.backend_capabilities.end(), "op.dequant_q6_k") != f.backend_capabilities.end());
  ZT_CHECK(f.golden_workloads.empty());
  // what the seeder writes for this family is what the file declares
  const ManifestFamilyFields seeded = ltx25_uncensored_family_fields();
  ZT_CHECK(seeded.scheduler == f.scheduler && seeded.stage_1_sigmas == f.stage_1_sigmas && seeded.fps == f.fps &&
           seeded.quant == f.quant && seeded.min_abi == f.min_abi && seeded.golden_workloads == f.golden_workloads);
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

// ------------------------------------------------------------------------------ MiniMax H3 FL2VA
// The family's six files (about 54 GB) and its committed manifest. The expected values were produced by
// native/tests/oracle/h3_oracle.py (`check` recomputes the whole manifest from the files with the reference
// loader's own functions), and `zethus-core manifest verify` agrees with it.

namespace {

// Skips the calling case unless all six files of the H3 family are present.
void need_all_h3_files() {
  for (const h3::FileSpec& f : h3::fl2va_files()) {
    if (!locate_checkpoint(root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
}

std::filesystem::path h3_file_of(std::string_view id) {
  for (const h3::FileSpec& f : h3::fl2va_files()) {
    if (f.id == id) return locate_checkpoint(root(), f.path).value();
  }
  zt::fatal(__FILE__, __LINE__, "unknown H3 component " + std::string(id));
}

}  // namespace

ZT_TEST(real_h3, the_committed_manifest_matches_every_file) {
  need_all_h3_files();
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_fl2va.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, "h3_fl2va");
  ZT_REQUIRE(m->components.size() == h3::fl2va_files().size());
  for (const h3::FileSpec& f : h3::fl2va_files()) {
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

ZT_TEST(real_h3, the_committed_manifest_declares_the_section_73_family_fields) {
  // The values the gateway's family table and the reference schedule declare for this family;
  // probe_manifest_agreement.py and h3_oracle.py hold the manifest to the same numbers from the other side.
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_fl2va.json"));
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  ZT_CHECK_EQ(f.scheduler, std::string("shifted_flow_20_steps_euler"));
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 21u);  // twenty steps
  ZT_CHECK(f.stage_1_sigmas.front() == 1.0 && f.stage_1_sigmas.back() == 0.0);
  ZT_CHECK(f.stage_2_sigmas.empty() && f.stage_2_compact_sigmas.empty());  // one stage
  ZT_CHECK(f.shift == 12.0 && f.audio_shift == 3.0);  // the video stream's (family table) and the audio stream's (reference)
  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 16u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{17, 5}));
  ZT_CHECK_EQ(f.frame_min, 22u);
  ZT_CHECK_EQ(f.audio_sample_rate, 32000u);
  ZT_CHECK_EQ(f.quant.size(), m->components.size());
  ZT_CHECK_EQ(f.min_abi, std::string("1.4"));
  ZT_CHECK(f.golden_workloads.empty());
  // what the seeder writes for this family is what the file declares
  const ManifestFamilyFields seeded = h3_fl2va_family_fields();
  ZT_CHECK(seeded.scheduler == f.scheduler && seeded.stage_1_sigmas == f.stage_1_sigmas && seeded.fps == f.fps &&
           seeded.shift == f.shift && seeded.audio_shift == f.audio_shift && seeded.min_abi == f.min_abi &&
           seeded.quant == f.quant && seeded.golden_workloads == f.golden_workloads &&
           seeded.backend_capabilities == f.backend_capabilities && seeded.attention_modes == f.attention_modes &&
           seeded.cache_modes == f.cache_modes);
}

ZT_TEST(real_h3, no_file_needs_the_fallback_and_only_the_video_vae_drops_tensors) {
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_fl2va.json"));
  ZT_REQUIRE_OK(m);
  for (const ManifestComponent& c : m->components) {
    ZT_CHECK(!c.passthrough);
    // the video VAE's two latent statistics are the reference's to pop; every other tensor is bound exactly once
    ZT_CHECK_EQ(c.skipped, c.id == "video_vae" ? 2u : 0u);
    ZT_CHECK_EQ(c.binding_count, c.tensor_count - c.skipped);
  }
}

ZT_TEST(real_h3, the_rules_rename_what_the_reference_renames_in_the_real_files) {
  need_all_h3_files();

  // the text encoder: the file holds model.embed_tokens.weight, so every "model." key moves under language_model.
  {
    const Result<SafetensorsFile> file = SafetensorsFile::open(h3_file_of("text_encoder"));
    ZT_REQUIRE_OK(file);
    ZT_CHECK(file->index().find("model.embed_tokens.weight") != nullptr);
    std::size_t under_model = 0;
    for (const TensorInfo& t : file->index().tensors) under_model += t.name.rfind("model.", 0) == 0 ? 1U : 0U;
    ZT_CHECK(under_model > 0);
    const Result<BindingSet> b = bind_tensors(h3::rule_for(h3::Component::TextEncoder), file->index());
    ZT_REQUIRE_OK(b);
    std::size_t under_language_model = 0;
    for (const Binding& x : b->bindings) {
      ZT_CHECK(x.target.rfind("model.", 0) != 0);
      under_language_model += x.target.rfind("language_model.", 0) == 0 ? 1U : 0U;
    }
    ZT_CHECK_EQ(under_language_model, under_model);
  }

  // the audio VAE: each weight-norm pair moves to the parametrization names, one for one
  {
    const Result<SafetensorsFile> file = SafetensorsFile::open(h3_file_of("audio_vae"));
    ZT_REQUIRE_OK(file);
    std::size_t pairs = 0;
    for (const TensorInfo& t : file->index().tensors) {
      const bool g = t.name.size() > 9 && t.name.compare(t.name.size() - 9, 9, ".weight_g") == 0;
      const bool v = t.name.size() > 9 && t.name.compare(t.name.size() - 9, 9, ".weight_v") == 0;
      pairs += (g || v) ? 1 : 0;
    }
    ZT_CHECK(pairs > 0);
    const Result<BindingSet> b = bind_tensors(h3::rule_for(h3::Component::AudioVae), file->index());
    ZT_REQUIRE_OK(b);
    std::size_t renamed = 0;
    for (const Binding& x : b->bindings) renamed += x.target.find(".parametrizations.weight.original") != std::string::npos ? 1U : 0U;
    ZT_CHECK_EQ(renamed, pairs);
    ZT_CHECK_EQ(b->skipped, 0u);
  }

  // the transformer and the predictor: no wrapper prefix survives, and the three attention modules sit under blocks.
  for (const char* id : {"transformer", "veda_predictor"}) {
    const Result<SafetensorsFile> file = SafetensorsFile::open(h3_file_of(id));
    ZT_REQUIRE_OK(file);
    const Result<BindingSet> b = bind_tensors(h3::rule_for(std::string_view(id) == "transformer" ? h3::Component::Transformer
                                                                                               : h3::Component::VedaPredictor),
                                              file->index());
    ZT_REQUIRE_OK(b);
    ZT_CHECK_EQ(b->bindings.size(), file->index().tensors.size());
    for (const Binding& x : b->bindings) {
      ZT_CHECK(x.target.rfind("model.diffusion_model.", 0) != 0 && x.target.rfind("diffusion_model.", 0) != 0);
      ZT_CHECK(x.target.find(".attn.linear_attention.") == std::string::npos ||
               x.target.find(".attn.vdn.linear_attention.") != std::string::npos);
    }
  }
}

ZT_TEST(real_h3, every_tensor_is_addressable_and_both_of_its_ends_are_readable) {
  need_all_h3_files();
  std::uint64_t total_tensors = 0;
  for (const h3::FileSpec& f : h3::fl2va_files()) {
    const Result<SafetensorsFile> file = SafetensorsFile::open(h3_file_of(f.id));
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
  ZT_CHECK_EQ(total_tensors, 1035u + 16800 + 2054 + 850 + 1087 + 322);
}

// ------------------------------------------------------------------------------ MiniMax H3 FastH3 Omni
// The student's own transformer (23 GB); its other four files are FL2VA's and are covered above. The expected numbers
// are the oracle's (`h3_oracle.py manifest --family h3_fasth3_omni`, which runs the reference's _strip_wrappers with
// pdd=True over the same header).

namespace {

std::optional<std::filesystem::path> fasth3_transformer_file() {
  return locate_checkpoint(root(), h3::fasth3_omni_files()[0].path);
}

}  // namespace

ZT_TEST(real_fasth3, the_pdd_rule_binds_the_real_transformer_the_way_the_reference_does) {
  const std::optional<std::filesystem::path> path = fasth3_transformer_file();
  if (!path) {
    ZT_SKIP("'" + std::string(h3::fasth3_omni_files()[0].path) + "' is not under " + path_to_utf8(root()) +
            " (set ZETHUS_CKPTS_DIR)");
  }
  const Result<SafetensorsFile> file = SafetensorsFile::open(*path);
  ZT_REQUIRE_OK(file);
  const SafetensorsIndex& ix = file->index();
  ZT_CHECK_EQ(ix.file_size, 23071232174ull);
  ZT_CHECK_EQ(ix.tensors.size(), 1082u);

  // the file carries the stacked heads under their own names and no dense output head: nothing is dropped, and each of
  // the four stacked tensors is bound twice
  for (const char* name : {"pdd_heads.video_out.weight", "pdd_heads.video_out.bias", "pdd_heads.audio_out.weight",
                           "pdd_heads.audio_out.bias", "adaln_t_table", "condition_proj.weight", "video_patch_proj.weight"}) {
    ZT_CHECK(ix.find(name) != nullptr);
  }
  ZT_CHECK(ix.find("final_layer.video_out.weight") == nullptr);
  ZT_CHECK(ix.find("final_layer.audio_out.weight") == nullptr);

  const Result<BindingSet> b = bind_tensors(h3::fasth3_rule_for(h3::Component::Transformer), ix);
  ZT_REQUIRE_OK(b);
  ZT_CHECK_EQ(b->rule, std::string("H3_STRIP_WRAPPERS_PDD"));
  ZT_CHECK_EQ(b->bindings.size(), 1086u);
  ZT_CHECK_EQ(b->skipped, 0u);
  ZT_CHECK(!b->passthrough);

  std::map<std::string, std::uint32_t> by_target;
  std::size_t gates = 0;
  for (const Binding& x : b->bindings) {
    by_target[x.target] = x.tensor;
    ZT_CHECK(x.target.rfind("pdd_heads.", 0) != 0);  // renamed under final_layer.
    ZT_CHECK(x.target.rfind("model.diffusion_model.", 0) != 0 && x.target.rfind("diffusion_model.", 0) != 0);
    constexpr std::string_view kGate = ".attn.gate_proj.weight";
    gates += x.target.size() > kGate.size() && x.target.compare(x.target.size() - kGate.size(), kGate.size(), kGate) == 0 ? 1U : 0U;
  }
  ZT_CHECK_EQ(gates, 50u);  // one gate projection per block
  for (const char* head : {"video_out", "audio_out"}) {
    const std::string base = std::string("final_layer.") + head;
    ZT_REQUIRE(by_target.count(base + ".linear.weight") == 1 && by_target.count(base + ".heads") == 1);
    ZT_REQUIRE(by_target.count(base + ".linear.bias") == 1 && by_target.count(base + ".head_biases") == 1);
    ZT_CHECK(by_target.at(base + ".linear.weight") == by_target.at(base + ".heads"));
    ZT_CHECK(by_target.at(base + ".linear.bias") == by_target.at(base + ".head_biases"));
    const TensorInfo& stacked = ix.tensors[by_target.at(base + ".heads")];
    ZT_CHECK_EQ(stacked.rank, 3u);  // [heads, out, in]: the base projection is the first of the heads
    ZT_CHECK_EQ(stacked.dims[0], 32u);
  }
}

ZT_TEST(real_fasth3, the_declared_schedule_is_the_checkpoints_own_contract) {
  const std::optional<std::filesystem::path> path = fasth3_transformer_file();
  if (!path) {
    ZT_SKIP("'" + std::string(h3::fasth3_omni_files()[0].path) + "' is not under " + path_to_utf8(root()) +
            " (set ZETHUS_CKPTS_DIR)");
  }
  const Result<SafetensorsFile> file = SafetensorsFile::open(*path);
  ZT_REQUIRE_OK(file);
  const std::string* text = file->index().find_metadata("fasth3_inference");
  ZT_REQUIRE(text != nullptr);
  const Result<json::Value> contract = json::parse(*text);
  ZT_REQUIRE_OK(contract);
  const auto number = [&contract](const char* key) {
    const json::Value* v = contract->find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("fasth3_inference has no number '") + key + "'");
    return v->as_number().f64;
  };
  const json::Value* indices = contract->find("pdd_step_indices");
  ZT_REQUIRE(indices != nullptr && indices->is_array());

  const ManifestFamilyFields f = h3_fasth3_omni_family_fields();
  ZT_CHECK_EQ(f.stage_1_sigmas.size(), indices->as_array().size());  // one sigma per PDD index: eight steps, nine values
  ZT_CHECK(f.stage_1_sigmas.front() == number("grid_max_t"));        // the grid is scaled to it
  ZT_CHECK(f.stage_1_sigmas.back() == 0.0);
  ZT_CHECK(f.shift == number("video_scheduler_shift"));
  ZT_CHECK(f.audio_shift == number("audio_scheduler_shift"));
  ZT_CHECK_EQ(static_cast<std::size_t>(number("num_inference_steps")), f.stage_1_sigmas.size() - 1);
  ZT_CHECK_EQ(static_cast<std::size_t>(number("transformer_forwards")), f.stage_1_sigmas.size() - 1);
  ZT_CHECK(number("guidance_scale") == 1.0);  // one forward per step: no classifier-free guidance pass
  ZT_CHECK(number("vsa_sparsity") == 0.9);
  ZT_CHECK_EQ(static_cast<std::uint32_t>(number("vsa_tile_size")), 128u);
}

ZT_TEST(real_fasth3, the_committed_manifest_matches_every_file) {
  for (const h3::FileSpec& f : h3::fasth3_omni_files()) {
    if (!locate_checkpoint(root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_fasth3_omni.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, "h3_fasth3_omni");
  ZT_REQUIRE(m->components.size() == h3::fasth3_omni_files().size());
  for (const h3::FileSpec& f : h3::fasth3_omni_files()) {
    const ManifestComponent* c = m->find(f.id);
    ZT_REQUIRE(c != nullptr);
    ZT_CHECK_EQ(c->path, f.path);
  }
  ZT_CHECK(m->find("veda_predictor") == nullptr);  // VSA picks its tiles from the attention's own pooled scores: no predictor bundle

  for (const ComponentVerdict& v : verify_manifest(*m, root(), false)) {
    if (v.verdict != Verdict::Match) {
      std::string why;
      for (const std::string& p : v.problems) why += "\n    " + p;
      zt::record_failure(__FILE__, __LINE__, "component " + v.id + " does not match the manifest:" + why);
    }
  }
}

ZT_TEST(real_fasth3, the_committed_manifest_declares_the_checkpoints_contract) {
  // Held to the same numbers from the other side by h3_oracle.py (check) and probe_manifest_agreement.py.
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_fasth3_omni.json"));
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  ZT_CHECK_EQ(f.scheduler, std::string("pdd_shifted_flow_8_steps_euler"));
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 9u);  // eight steps
  ZT_CHECK(f.stage_1_sigmas.front() == 0.999 && f.stage_1_sigmas.back() == 0.0);  // the grid is scaled to grid_max_t
  ZT_CHECK(f.stage_2_sigmas.empty() && f.stage_2_compact_sigmas.empty());           // one stage
  ZT_CHECK(f.shift == 12.0 && f.audio_shift == 3.0);
  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 16u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{17, 5}));
  ZT_CHECK_EQ(f.frame_min, 22u);
  ZT_CHECK_EQ(f.audio_sample_rate, 32000u);
  ZT_CHECK_EQ(f.quant.size(), m->components.size());
  ZT_CHECK_EQ(f.min_abi, std::string("1.8"));  // the VSA ops are ABI 1.8 (SCATTER_GATED is the newest)
  ZT_CHECK(f.golden_workloads.empty());
  ZT_CHECK((f.attention_modes == std::vector<std::string>{"vsa"}));
  const ManifestFamilyFields seeded = h3_fasth3_omni_family_fields();
  ZT_CHECK(seeded.scheduler == f.scheduler && seeded.stage_1_sigmas == f.stage_1_sigmas && seeded.fps == f.fps &&
           seeded.shift == f.shift && seeded.audio_shift == f.audio_shift && seeded.min_abi == f.min_abi &&
           seeded.quant == f.quant && seeded.golden_workloads == f.golden_workloads &&
           seeded.backend_capabilities == f.backend_capabilities && seeded.attention_modes == f.attention_modes &&
           seeded.cache_modes == f.cache_modes);
  for (const ManifestComponent& c : m->components) {
    ZT_CHECK(!c.passthrough);
    ZT_CHECK_EQ(c.skipped, c.id == "video_vae" ? 2u : 0u);
    // the transformer's binding table has four more rows than the file has tensors: each stacked head tensor is bound twice
    ZT_CHECK_EQ(c.binding_count, c.tensor_count - c.skipped + (c.id == "transformer" ? 4u : 0u));
  }
}

ZT_TEST(real_eros, the_committed_manifest_matches_every_file) {
  for (const h3::FileSpec& f : h3::eros_files()) {
    if (!locate_checkpoint(root(), f.path)) {
      ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root()) + " (set ZETHUS_CKPTS_DIR)");
    }
  }
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_eros.json"));
  ZT_REQUIRE_OK(m);
  ZT_CHECK_EQ(m->family, "h3_eros");
  ZT_REQUIRE(m->components.size() == h3::eros_files().size());
  for (const h3::FileSpec& f : h3::eros_files()) {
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

ZT_TEST(real_eros, the_committed_manifest_declares_the_checkpoints_contract) {
  const Result<Manifest> m = load_manifest(repo_file("native/manifests/h3_eros.json"));
  ZT_REQUIRE_OK(m);
  ZT_REQUIRE(m->family_fields.has_value());
  const ManifestFamilyFields& f = m->family_fields.value();
  ZT_CHECK_EQ(f.scheduler, std::string("shifted_flow_20_steps_euler"));
  ZT_REQUIRE_EQ(f.stage_1_sigmas.size(), 21u);  // twenty steps
  ZT_CHECK(f.shift == 12.0 && f.audio_shift == 3.0);
  ZT_CHECK(f.fps == 24.0);
  ZT_CHECK_EQ(f.size_snap, 16u);
  ZT_CHECK((f.frame_formula == std::array<std::uint32_t, 2>{17, 5}));
  ZT_CHECK_EQ(f.frame_min, 22u);
  ZT_CHECK_EQ(f.audio_sample_rate, 32000u);
  ZT_CHECK_EQ(f.quant.size(), m->components.size());
  ZT_CHECK_EQ(f.min_abi, std::string("1.4"));
  ZT_CHECK((f.attention_modes == std::vector<std::string>{"sdpa", "flash", "veda"}));
  const ManifestFamilyFields seeded = h3_eros_family_fields();
  ZT_CHECK(seeded.scheduler == f.scheduler && seeded.stage_1_sigmas == f.stage_1_sigmas && seeded.fps == f.fps &&
           seeded.shift == f.shift && seeded.audio_shift == f.audio_shift && seeded.min_abi == f.min_abi &&
           seeded.quant == f.quant && seeded.golden_workloads == f.golden_workloads &&
           seeded.backend_capabilities == f.backend_capabilities && seeded.attention_modes == f.attention_modes &&
           seeded.cache_modes == f.cache_modes);
  for (const ManifestComponent& c : m->components) {
    ZT_CHECK(!c.passthrough);
    ZT_CHECK_EQ(c.skipped, c.id == "video_vae" ? 2u : 0u);
    ZT_CHECK_EQ(c.binding_count, c.tensor_count - c.skipped);
  }
}

