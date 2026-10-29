// A manifest pins the checkpoint files a model family is loaded from, so a native load can prove the
// file it opened is the one the family was qualified with: same size, same tensor table, same key
// binding, same embedded config. The digests are specified in digest.hpp.
//
// A manifest is a statement about structure and about the loader's behaviour, not a licence or a
// provenance record; it does not replace the model's own license metadata, which stays in the file.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/models/digest.hpp"
#include "zethus/models/key_rules.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

inline constexpr const char* kManifestSchema = "zethus.native.manifest/1";

// The key a model family goes by on the wire: the capability "model.<key>" and the "family" of every job event. It is
// the spelling the gateway, the bridge and the conformance frames use. A key that was written before that spelling was
// settled maps to the settled one; every other key maps to itself. The core compares and reports families in this form
// only, so a manifest that still carries the older spelling is the same family as one that carries the settled one.
std::string_view canonical_family(std::string_view key) noexcept;

struct ManifestComponent {
  std::string id;
  std::string path;  // relative to the checkpoint root, '/' separators
  std::string rule;  // the key rule this component is bound with
  std::uint64_t file_size = 0;
  std::uint32_t tensor_count = 0;
  std::string tensor_table_sha256;
  std::uint32_t binding_count = 0;
  std::string binding_table_sha256;
  std::uint32_t skipped = 0;
  bool passthrough = false;
  std::string config_sha256;  // of the file's "config" metadata text; empty when the file has none
  std::string file_sha256;    // of the whole file; empty when it was not recorded
};

// The family-level declarations the plan's ModelManifest asks for (section 7.3): how the family is run, as
// opposed to which files it is loaded from. A manifest declares them as one group or not at all; the parser
// refuses a half-declared group rather than inventing the missing half.
struct ManifestFamilyFields {
  std::string scheduler;  // the sampler schedule the family is locked to, by its engine name
  // The schedule's sigma vectors, first to last (steps + 1 values each, strictly descending, ending at 0).
  std::vector<double> stage_1_sigmas;
  std::vector<double> stage_2_sigmas;          // the second stage's schedule
  std::vector<double> stage_2_compact_sigmas;  // its shorter variant; empty when the family has only one
  double fps{0.0};                             // the rate the family's videos are stamped with
  std::uint32_t size_snap{0};                  // width and height snap to multiples of this
  std::array<std::uint32_t, 2> frame_formula{0, 0};  // frames = a * k + b
  std::uint32_t frame_min{0};                        // the smallest frame count the formula admits
  std::uint32_t audio_sample_rate{0};                // Hz of the waveform the family's vocoder makes
  // The quant spec of every component, by component id (the same ids as Manifest::components).
  std::vector<std::pair<std::string, std::string>> quant;
  std::string min_abi;  // the lowest backend ABI that can run the family, "major.minor"
  // What a backend must offer beyond that ABI, by the names the conformance cases use ("op.conv", "gemm").
  std::vector<std::string> backend_capabilities;
  std::vector<std::string> golden_workloads;  // the golden workload IDs this family is qualified against
  std::vector<std::string> attention_modes;   // the attention modes the family may run
  std::vector<std::string> cache_modes;       // the cache modes the family may run
};

// The section 7.3 fields of LTX 2.5 Distilled, as the engine declares them (its pipeline constants and its
// family table). seed_ltx25_distilled writes them; they are here so every reader shares one statement.
ManifestFamilyFields ltx25_distilled_family_fields();

struct Manifest {
  std::string schema = kManifestSchema;
  std::string family;
  std::string note;
  std::optional<ManifestFamilyFields> family_fields;  // the section 7.3 group, when declared
  std::vector<ManifestComponent> components;

  const ManifestComponent* find(std::string_view id) const noexcept;
};

Result<Manifest> parse_manifest(std::string_view json_text);
Result<Manifest> load_manifest(const std::filesystem::path& path);
std::string manifest_to_json(const Manifest& manifest);

// Opens the file, binds its tensors with the rule and measures everything a manifest records.
// with_file_digest also hashes the whole file (slow for the large ones).
Result<ManifestComponent> measure_component(std::string_view id, std::string_view relative_path,
                                            const std::filesystem::path& file, const KeyRule& rule,
                                            bool with_file_digest, const ProgressFn& progress = {});

// What differs between what a manifest says and what was measured. Empty means they agree.
// file_sha256 is only compared when both sides recorded one.
std::vector<std::string> diff_components(const ManifestComponent& expected, const ManifestComponent& measured);

// The checkpoint root: ZETHUS_CKPTS_DIR (the variable the Python backend reads too) when it is set and
// non-empty, otherwise <repo_root>/ckpts.
std::filesystem::path checkpoint_root(const std::filesystem::path& repo_root);

// root/relative_path when it exists, otherwise the file of that name found under root (the engine
// locates checkpoints by name). The first hit in sorted order wins.
std::optional<std::filesystem::path> locate_checkpoint(const std::filesystem::path& root,
                                                       std::string_view relative_path);

// Measures the ten LTX 2.5 Distilled files under root (see ltx25.hpp).
Result<Manifest> seed_ltx25_distilled(const std::filesystem::path& root, bool with_file_digest,
                                      const ProgressFn& progress = {});

enum class Verdict { Match, Mismatch, Missing, Failed };

struct ComponentVerdict {
  std::string id;
  Verdict verdict{Verdict::Failed};
  std::filesystem::path file;
  std::vector<std::string> problems;
};

// Checks every manifest component against the files under root.
std::vector<ComponentVerdict> verify_manifest(const Manifest& manifest, const std::filesystem::path& root,
                                              bool with_file_digest, const ProgressFn& progress = {});

}  // namespace zethus::models
