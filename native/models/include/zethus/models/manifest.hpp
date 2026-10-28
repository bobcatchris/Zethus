// A manifest pins the checkpoint files a model family is loaded from, so a native load can prove the
// file it opened is the one the family was qualified with: same size, same tensor table, same key
// binding, same embedded config. The digests are specified in digest.hpp.
//
// A manifest is a statement about structure and about the loader's behaviour, not a licence or a
// provenance record; it does not replace the model's own license metadata, which stays in the file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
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

struct Manifest {
  std::string schema = kManifestSchema;
  std::string family;
  std::string note;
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

// Measures the nine LTX 2.5 Distilled files under root (see ltx25.hpp).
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
