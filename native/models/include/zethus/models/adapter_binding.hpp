// Which of a family's modules an adapter file addresses, and whether the shapes agree (Z-179).
//
// adapter_file.hpp says what a file holds; this says whether it fits a model. It is the native form of the check the reference loader makes
// before it applies an adapter (backend/engine/mmgp/offload.py load_loras_into_model, with the family's own key preprocessing in front of
// it: backend/engine/models/ltx2/ltx2.py _attach_lora_preprocessor), and it makes the same decisions:
//
//   * a module the model does not have is a refusal of the whole adapter ("it is likely made for another model"), never a quiet skip;
//   * a module whose shapes disagree with the model's is a refusal too ("another version of this model"): the factors must take as many
//     inputs and give as many outputs as the model's weight does (the reference has an opt-in, ignore_model_variations, that skips a
//     variant's mismatching modules instead; no caller in the engine sets it, so neither does this);
//   * the one thing the reference skips on purpose is the text path of an LTX adapter (text_embedding_projection and the embeddings
//     connectors), because the engine's LTX2_ENABLE_EMBEDDING_LORAS is off. The binding reports those modules as Skipped, so a receipt
//     can say they were not applied.
//
// Nothing here reads tensor data: the checkpoint side comes from the safetensors header of the file that holds the family's adapter-bearing
// component (the transformer), through that component's key rule, so the names are the ones the engine binds its weights with.
//
// Only LTX 2.5 Distilled has its adapter naming ported. The MiniMax H3 families name their modules differently in an adapter than in the
// checkpoint (fused q/k/v and gate/up, three spellings, a PDD head wrapper) and bind_adapter says so for them instead of guessing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/models/adapter_file.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

// One module of the family's adapter-bearing component, as the engine names it.
struct FamilyModule {
  std::string name;                        // "transformer_blocks.0.attn1.to_q"
  DType weight_dtype{DType::Invalid};      // I8 for an int8 ConvRot weight
  std::vector<std::uint64_t> weight_dims;  // [out, in] for a linear layer
  std::vector<std::uint64_t> bias_dims;    // empty when the module has no bias
};

// The modules of one component file: every `<name>.weight` tensor (and the `<name>.bias` beside it), named by the key rule of
// `component_id`. The quantisation sidecars (`.weight_scale`, `.comfy_quant`) are not modules. In name order.
Result<std::vector<FamilyModule>> component_modules(std::string_view family, std::string_view component_id,
                                                    const std::filesystem::path& file);

// The component of a family that holds the modules its adapters address ("transformer"), or "" for a family without one.
std::string_view adapter_component(std::string_view family) noexcept;

// component_modules of that component, located by name under the checkpoint root.
Result<std::vector<FamilyModule>> family_adapter_modules(std::string_view family, const std::filesystem::path& checkpoint_root);

// True when this build ports the adapter naming of the family (LTX 2.5 Distilled today).
bool adapter_naming_known(std::string_view family) noexcept;

enum class BindFate : std::uint8_t {
  Bound,          // the module exists and the shapes agree
  Skipped,        // left unapplied on purpose, as the reference loader leaves it
  Missing,        // the family has no such module
  ShapeMismatch,  // it has one, and the shapes disagree
};

enum class BindKind : std::uint8_t { LowRank, WeightDelta, BiasDelta };

struct ModuleBinding {
  BindKind kind{BindKind::LowRank};
  BindFate fate{BindFate::Missing};
  std::string module;  // as the adapter file spells it
  std::string target;  // the family's module, for Bound and ShapeMismatch; the normalised name that was not found, for Missing
};

struct AdapterBinding {
  std::string family;                  // canonical
  std::vector<ModuleBinding> modules;  // the low-rank modules in the file's name order, then its deltas
  std::size_t bound{0};
  std::size_t skipped{0};
  std::size_t missing{0};
  std::size_t mismatched{0};
  std::vector<std::string> problems;  // one sentence per Missing or ShapeMismatch, in order, summed up after a dozen
};

// Binds every module and delta of the file against the family's modules. Unsupported for a family whose adapter naming is not ported.
Result<AdapterBinding> bind_adapter(const AdapterFileInfo& info, std::string_view family, std::span<const FamilyModule> targets);

// "" when nothing is Missing or mismatched, otherwise the first problem and how many there are, in the words a job is refused with.
std::string check_adapter_binding(const AdapterBinding& binding);

}  // namespace zethus::models
