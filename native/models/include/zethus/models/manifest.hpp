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
#include <span>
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
  std::vector<double> stage_2_sigmas;          // the second stage's schedule; empty for a family that runs one stage
  std::vector<double> stage_2_compact_sigmas;  // its shorter variant; empty when the family has only one (and
                                               // never set on a family without a second stage)
  // A family whose schedule is a flow-shifted one declares the shift, so a pipeline can derive the schedule for
  // the step count of its own job (the vectors above are the family's default one): sigma' = shift * s /
  // (1 + (shift - 1) * s) over a linear grid from 1 to 0. `shift` is the video stream's; `audio_shift` is the
  // audio stream's, for a family that denoises audio on a schedule of its own, and needs `shift` declared with
  // it. 0 means not declared (a family whose vectors are fixed tables declares neither).
  double shift{0.0};
  double audio_shift{0.0};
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
  // The golden workload IDs this family is qualified against. Empty means it has none yet: a family with no
  // golden workload cannot be qualified past build_verified, and the manifest says so instead of naming goldens
  // that do not exist.
  std::vector<std::string> golden_workloads;
  std::vector<std::string> attention_modes;  // the attention modes the family may run
  std::vector<std::string> cache_modes;      // the cache modes the family may run
};

// The section 7.3 fields of LTX 2.5 Distilled, as the engine declares them (its pipeline constants and its
// family table). seed_ltx25_distilled writes them; they are here so every reader shares one statement.
ManifestFamilyFields ltx25_distilled_family_fields();

// The section 7.3 fields of LTX 2.5 Uncensored: the distilled pipeline's schedule and rates, with the
// transformer carried as Q6_K in a GGUF file (so the minimum ABI is 1.15, the revision that adds
// DEQUANT_Q6_K). seed_ltx25_uncensored writes them.
ManifestFamilyFields ltx25_uncensored_family_fields();

// The section 7.3 fields of MiniMax H3 FL2VA: one stage, whose schedule is the engine's own (the shifted flow
// schedule of minimax_h3/pipeline.py, shift 12 over the family's 20 default steps, computed here in double
// where the engine computes it in float32), the audio stream's own shift (3, a constant of the reference
// pipeline), and the rate, snap, frame grid and audio rate of its family table. It needs ABI 1.4, the revision
// that adds the two attention operators the transformer runs on.
// One stage because the engine runs this family with guide_phases 1. The reference also has a two-phase mode (a
// low-resolution phase, the latent upscaler, a short second phase); the engine does not select it for this
// family, so no second stage is declared. The latent upscaler is in the file set all the same: it is the
// family's file, loaded with it, and a manifest pins every file the family loads.
ManifestFamilyFields h3_fl2va_family_fields();

// The section 7.3 fields of MiniMax H3 FL2VA 33B (10Eros NVFP4-HQ + Veda): 20 steps Euler with NVFP4 transformer
// and Veda sparse attention.
ManifestFamilyFields h3_eros_family_fields();

// The section 7.3 fields of MiniMax H3 FastH3 Omni, the 8-step VSA student: one stage on the engine's own FastH3
// schedule (minimax_h3/pipeline.py: the shifted flow schedule, shift 12 over eight even steps, the whole grid then
// scaled by the checkpoint's grid_max_t of 0.999, so the first noise level is 0.999 and the initial noise is scaled
// the same way), the audio stream's shift of 3, and the clip grid, snap, rate and audio rate of its family table
// (the same as FL2VA's). It runs the one attention mode it was trained for, VSA, and needs ABI 1.8, the revision
// that adds the gated scatter VSA's coarse branch ends in. The vector is in double where the engine computes it in
// float32; grid_max_t itself is the checkpoint's ("fasth3_inference" metadata), not a manifest field, because the
// manifest records the family and the file is what states its own training contract.
ManifestFamilyFields h3_fasth3_omni_family_fields();

// The section 7.3 fields of the W4A8 export of MiniMax H3 FastH3 Omni: FastH3 Omni's schedule and grid with the
// transformer carried as W4A8 indices (min_abi 1.20).
ManifestFamilyFields h3_fasth3_omni_w4a8_family_fields();

ManifestFamilyFields ph3_image_family_fields();
ManifestFamilyFields minimax_h3_image_family_fields();

// The section 7.3 fields of Wan 2.2 Image2Video 14B: one stage on the engine's shifted flow schedule (shift 5
// over the family's 16 default steps, the UniPC solver), the rate, snap and frame grid of its family table, and
// no audio stream (the family denoises video only, so audio_shift and audio_sample_rate are not declared). The
// two experts and the text encoder are quanto int8 weight-only checkpoints. golden_workloads is empty: the
// family has no goldens of its own yet, so it cannot be qualified past build_verified, and the manifest says so
// instead of naming goldens that do not exist. seed_wan22 writes them.
ManifestFamilyFields wan22_family_fields();

// The section 7.3 fields of the 6 still-image DiT 2D families (Z-833).
ManifestFamilyFields qwen21_base_family_fields();
ManifestFamilyFields qwen21_turbo_family_fields();
ManifestFamilyFields qwen21_noctq_family_fields();
ManifestFamilyFields krea_noct_family_fields();
ManifestFamilyFields krea2_turbo_family_fields();
ManifestFamilyFields krea2_raw_family_fields();

// The W4A8 exports of the two MiniMax H3 families: FL2VA's declarations and FastH3 Omni's with the transformer's quantization named w4a8 (the files and the key
// rules are those of the int8 family but for the transformer's file; see h3.hpp, fl2va_w4a8_files() and fasth3_omni_w4a8_files()).
ManifestFamilyFields h3_fl2va_w4a8_family_fields();

// MiniMax H3 Ref2VA (pruned) in its W4A8 export: FL2VA W4A8's declarations without the Veda predictor (the five files and the two dense attention modes; see h3.hpp, ref2va_w4a8_files()).
ManifestFamilyFields h3_ref2va_w4a8_family_fields();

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

// The families this library can measure and verify, by canonical key. A manifest's key rules, and the files a
// seed measures, come from its family; there is no default family.
std::span<const std::string_view> known_families() noexcept;

// One component of a known family: the id a manifest and a job use, the reference function its key rule ports
// (for reports), and whether the family's files include one for it. Empty for a family that is not known.
struct FamilyComponent {
  std::string_view id;
  std::string_view rule;
  bool shipped = false;
};
std::vector<FamilyComponent> family_components(std::string_view family);
// The checkpoint path under the root for one component of a known family, " when it has none.
std::string_view family_component_path(std::string_view family, std::string_view component_id);


// The key rule a family binds a component with; nullptr when the family or the component is not known. The
// family is compared by its canonical key.
const KeyRule* component_rule(std::string_view family, std::string_view component_id);

// Measures the family's files under root and declares its section 7.3 fields. Fails with InvalidArgument for a
// family that is not known and NotFound for a file that is not under root.
Result<Manifest> seed_manifest(std::string_view family, const std::filesystem::path& root, bool with_file_digest,
                               const ProgressFn& progress = {});

// Measures the ten LTX 2.5 Distilled files under root (see ltx25.hpp).
Result<Manifest> seed_ltx25_distilled(const std::filesystem::path& root, bool with_file_digest,
                                      const ProgressFn& progress = {});

// Measures the ten LTX 2.5 Uncensored files under root: the distilled companion set with the GGUF
// transformer (see ltx25.hpp).
Result<Manifest> seed_ltx25_uncensored(const std::filesystem::path& root, bool with_file_digest,
                                       const ProgressFn& progress = {});

// Measures the six MiniMax H3 FL2VA files under root (see h3.hpp).
Result<Manifest> seed_h3_fl2va(const std::filesystem::path& root, bool with_file_digest,
                               const ProgressFn& progress = {});

// Measures the five MiniMax H3 FastH3 Omni files under root (see h3.hpp): the FL2VA set without its predictor and
// with the pruned PDD transformer.
Result<Manifest> seed_h3_fasth3_omni(const std::filesystem::path& root, bool with_file_digest,
                                     const ProgressFn& progress = {});

// Measures the five MiniMax H3 FastH3 Omni W4A8 files under root (see h3.hpp).
Result<Manifest> seed_h3_fasth3_omni_w4a8(const std::filesystem::path& root, bool with_file_digest,
                                          const ProgressFn& progress = {});

// Measures the three Wan 2.2 Image2Video 14B files under root (see wan22.hpp): the two experts and the text
// encoder. The VAE is loaded separately and is not part of this set.
Result<Manifest> seed_wan22(const std::filesystem::path& root, bool with_file_digest,
                            const ProgressFn& progress = {});

// Measures the nine LTX 2.3 Distilled files under root.
Result<Manifest> seed_ltx23_distilled(const std::filesystem::path& root, bool with_file_digest,
                                      const ProgressFn& progress = {});

// Measures the nine LTX 2.3 Uncensored files under root: the LTX 2.3 companion set with the GGUF transformer.
Result<Manifest> seed_ltx23_uncensored(const std::filesystem::path& root, bool with_file_digest,
                                       const ProgressFn& progress = {});

// Measures the nine Sulphur Dev 22B files under root (FP8 mixed transformer).
Result<Manifest> seed_sulphur(const std::filesystem::path& root, bool with_file_digest,
                              const ProgressFn& progress = {});

// Measures the two Qwen 2.1 Base files under root (Z-833).
Result<Manifest> seed_qwen21_base(const std::filesystem::path& root, bool with_file_digest,
                                  const ProgressFn& progress = {});

// Measures the two Qwen 2.1 Turbo files under root (Z-833).
Result<Manifest> seed_qwen21_turbo(const std::filesystem::path& root, bool with_file_digest,
                                   const ProgressFn& progress = {});

// Measures the two Qwen 2.1 Noct-Q files under root (Z-833).
Result<Manifest> seed_qwen21_noctq(const std::filesystem::path& root, bool with_file_digest,
                                   const ProgressFn& progress = {});

// Measures the two Krea Noct files under root (Z-833).
Result<Manifest> seed_krea_noct(const std::filesystem::path& root, bool with_file_digest,
                                const ProgressFn& progress = {});

// Measures the two Krea 2 Turbo files under root (Z-833).
Result<Manifest> seed_krea2_turbo(const std::filesystem::path& root, bool with_file_digest,
                                  const ProgressFn& progress = {});

// Measures the two Krea 2 Raw files under root (Z-833).
Result<Manifest> seed_krea2_raw(const std::filesystem::path& root, bool with_file_digest,
                                const ProgressFn& progress = {});

// Measures the six MiniMax H3 Eros files under root (see h3.hpp): FL2VA's set with the NVFP4-HQ transformer.
Result<Manifest> seed_h3_eros(const std::filesystem::path& root, bool with_file_digest, const ProgressFn& progress = {});

// Measures the six (FL2VA) or five (FastH3 Omni) files of a W4A8 export under root (see h3.hpp).
Result<Manifest> seed_h3_fl2va_w4a8(const std::filesystem::path& root, bool with_file_digest, const ProgressFn& progress = {});
// Measures the five files of the Ref2VA W4A8 export under root (see h3.hpp).
Result<Manifest> seed_h3_ref2va_w4a8(const std::filesystem::path& root, bool with_file_digest, const ProgressFn& progress = {});

enum class Verdict { Match, Mismatch, Missing, Failed };

struct ComponentVerdict {
  std::string id;
  Verdict verdict{Verdict::Failed};
  std::filesystem::path file;
  std::vector<std::string> problems;
};

// Checks every manifest component against the files under root, binding each with the key rule of the
// manifest's family. A manifest of a family that is not known fails every component (Verdict::Failed, "no key
// rules are defined for the family"): there is no family whose rules are assumed.
std::vector<ComponentVerdict> verify_manifest(const Manifest& manifest, const std::filesystem::path& root,
                                              bool with_file_digest, const ProgressFn& progress = {});

}  // namespace zethus::models
