// What an adapter (LoRA) file actually holds, read from its safetensors header (Z-179).
//
// The adapter descriptor of the IPC protocol (LoraSpec, 1.3) carries a path, a rank and an alpha, and says that 0 is "not declared: read it
// from the file". This is the reader that does it, and the check that a rank the gateway did declare is the rank the file has. Nothing here
// applies an adapter and nothing reads tensor data except the scalar `.alpha` tensors (a few bytes each); a 7.6 GB adapter inspects in
// the time its header takes to parse.
//
// What the real adapter files look like (the 89 under ckpts/loras, measured, not assumed):
//   * the two factors of a module are `<module>.lora_A.weight` and `.lora_B.weight` (the 37 of 39 LTX files and 5 of 9 H3 files that are
//     PEFT or diffusers exports) or `<module>.lora_down.weight` and `.lora_up.weight` (kohya and the files converted from it); A is
//     [rank, in] and B is [out, rank];
//   * a module is spelled with the model's own dots (`diffusion_model.transformer_blocks.0.attn1.to_q`) or flattened by a trainer that
//     replaced them with underscores (`lora_unet_blocks_0_attn_qkv_proj`, which can only be matched back against the model's own module
//     list, because the model has underscores of its own);
//   * the rank differs from module to module in 12 of the 39 LTX files (re-ranked adapters, ranks 1 to 144 inside one file), so a file has
//     a largest rank and not "a rank";
//   * the scale is carried by `<module>.alpha` scalar tensors where a file has them (kohya style: 3 of 9 H3 files, 2 of 5 krea2, none of the
//     LTX ones) and otherwise is folded into the factors; the metadata keys `lora_alpha`, `ss_network_alpha`, `ss_network_dim` and
//     `lora_rank` are informational and in places contradict the tensors, so they are reported and never used. The one metadata key the
//     reference loader does read is the exact name `alpha` (none of the 89 files carries it); it stands in for the `.alpha` tensor of every
//     module that has none, and is reported as `header_alpha`;
//   * `<module>.diff` (a whole-weight delta) and `<module>.diff_b` (a bias delta) entries exist in some files, beside the factors.
//
// The factor suffixes read are the reference loader's: `.lora_A.weight`/`.lora_B.weight`, `.lora_down.weight`/`.lora_up.weight`, each also
// with PEFT's adapter name (`.lora_A.default.weight`) and with dotted letters (`.lora.A.weight`, `.lora.down.weight`).
//
// The module names are reported as the file spells them, prefix and all: turning a spelling into a checkpoint module is the loader's step,
// and it needs the family's own module list to do it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

// How a file spells the two factors of a module.
enum class AdapterFactorNames : std::uint8_t {
  LoraAB,    // <module>.lora_A.weight and <module>.lora_B.weight
  DownUp,    // <module>.lora_down.weight and <module>.lora_up.weight
  Mixed,     // both spellings occur in one file
};

// How a file spells its module names.
enum class AdapterModuleSpelling : std::uint8_t {
  Dotted,     // the model's own: "diffusion_model.transformer_blocks.0.attn1.to_q"
  Flattened,  // dots replaced by underscores behind a trainer prefix: "lora_unet_blocks_0_attn_qkv_proj"
  Mixed,
};

// One module an adapter file adapts.
struct AdapterModuleInfo {
  std::string name;               // as the file spells it, without the factor suffix
  std::string a_tensor;           // the tensors holding A and B, by the names the file gives them (suffix and all), for whoever reads
  std::string b_tensor;           // their bytes (AdapterStack)
  std::uint32_t rank{0};          // rows of A, columns of B
  std::uint64_t in_features{0};   // columns of A
  std::uint64_t out_features{0};  // rows of B
  DType dtype{DType::Invalid};    // the factors' storage (A's; a pair that disagrees is a problem)
  std::optional<double> alpha;    // this module's own `.alpha` tensor, when it has one
};

// One whole-tensor delta a file carries: `<module>.diff` adds to the module's weight and `<module>.diff_b` to its bias. They are not
// low-rank and not modules of the adapter; the binding step checks each against the checkpoint's own tensor of that name.
struct AdapterDeltaInfo {
  std::string module;  // as the file spells it, without ".diff" / ".diff_b"
  bool bias{false};    // ".diff_b"; otherwise ".diff"
  DType dtype{DType::Invalid};
  std::vector<std::uint64_t> dims;
};

struct AdapterFileInfo {
  std::filesystem::path path;
  std::uint64_t file_bytes{0};
  std::size_t tensor_count{0};

  std::vector<AdapterModuleInfo> modules;  // in name order
  std::vector<AdapterDeltaInfo> deltas;    // in name order, a module's weight delta before its bias delta
  AdapterFactorNames factor_names{AdapterFactorNames::LoraAB};
  AdapterModuleSpelling module_spelling{AdapterModuleSpelling::Dotted};

  std::uint32_t min_rank{0};  // over the modules; 0 when there are none
  std::uint32_t max_rank{0};
  bool variable_rank{false};  // min_rank != max_rank: the file has no single rank

  std::size_t alpha_tensors{0};  // modules with an `.alpha` tensor of their own
  std::optional<double> alpha;   // the one value every `.alpha` tensor holds, when there are some and they agree
  std::optional<double> header_alpha;  // the metadata key "alpha", when it is a finite number (see the file comment)

  std::size_t weight_deltas{0};  // `<module>.diff` tensors (the entries of `deltas` that are not bias deltas)
  std::size_t bias_deltas{0};    // `<module>.diff_b` tensors

  // The metadata keys that concern the scale, verbatim: alpha, lora_alpha, lora_rank, ss_network_alpha, ss_network_dim. Only `alpha` is
  // read as a scale (header_alpha); the others are shown and unused.
  std::vector<std::pair<std::string, std::string>> metadata;

  // Everything that stops the file being applied as a plain low-rank adapter, one sentence each and in file order: a factor without its
  // partner, factors that disagree about the rank, a factor that is not a matrix of floats, an `.alpha` that is not one number, a tensor
  // of a kind this reader does not apply (DoRA, a convolution kernel's middle factor), or no factor pair at all. Empty for a usable file.
  std::vector<std::string> problems;
};

// Reads the file's header (the reader's own bounds and strictness apply) and describes what it finds. A file that is not a well-formed
// safetensors file is an error; a well-formed one that is not a usable adapter is described, with `problems` saying why.
Result<AdapterFileInfo> inspect_adapter_file(const std::filesystem::path& path);

// "" when the file can stand behind a descriptor that declares `declared_rank` (0 is not declared and passes), otherwise why not, in the
// words the engine refuses a job with: the first of the file's problems, or a declared rank that is not the file's largest.
std::string check_adapter_file(const AdapterFileInfo& info, std::uint32_t declared_rank);

// The alpha the reference loader scales a module by: the module's own `.alpha` tensor, else the file's header alpha, else none.
std::optional<double> adapter_module_alpha(const AdapterFileInfo& info, const AdapterModuleInfo& module);

// What the low-rank product is multiplied by before the strength: alpha / rank where an alpha is known, and 1 where none is (the reference
// loader's default; nothing is read from the metadata keys that only the trainers use).
double adapter_module_scale(const AdapterFileInfo& info, const AdapterModuleInfo& module);

// The spelling names, for a receipt and a message.
const char* adapter_factor_names_name(AdapterFactorNames names) noexcept;
const char* adapter_module_spelling_name(AdapterModuleSpelling spelling) noexcept;

}  // namespace zethus::models
