// The adapters of one job, opened against the family they are to be applied to (Z-179 item 4).
//
// adapter_file.hpp says what an adapter file holds and adapter_binding.hpp whether it fits the family. This is what the engine does with both
// before it applies anything, and what it hands the model afterwards: for each module of the family's transformer, the factors of every adapter
// that addresses it, in the order the job named the adapters, as views into the memory-mapped files. Nothing is read but the headers and the
// few scalar `.alpha` tensors until the model asks for a layer's factors and copies them to the device.
//
// What it decides, one adapter at a time and in the order of the job, each refusal naming the adapter ("adapter 2 (style.safetensors): ...") and
// the whole job refused when one adapter is (an adapter that is only half applied is not the adapter the user asked for):
//   * the file is a usable low-rank adapter (check_adapter_file), at the rank the descriptor declared, and within what the family declares;
//   * every module it addresses binds to a layer of the family with the shapes the layer has (bind_adapter, check_adapter_binding: a module the
//     model does not have, or one of another shape, is "likely made for another model");
//   * the file carries no whole-weight or bias delta (`.diff`, `.diff_b`): those are not low-rank, and an in-place delta cannot be applied to
//     an int8 weight, so a file that has them is refused rather than applied without them;
//   * both factors of a module are stored in one float type.
// What it leaves out on purpose, as the reference does: the text path of an LTX adapter (BindFate::Skipped), reported in the outcome.
//
// The factor of an adapter on a module is its strength times the module's scale (adapter_module_scale: alpha / rank where the file states an
// alpha, 1 where it does not), or alpha / rank with the alpha the descriptor declared when it declared one (the gateway declares none: the
// file's own tensors decide). An adapter of strength 0 is inspected, checked and bound like any other and then contributes nothing: it is not
// handed out as a layer's factors, and its outcome says so.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/models/adapters.hpp"
#include "zethus/runtime/mapped_file.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

// One adapter the job names.
struct AdapterRequest {
  std::string name;                // as the job named it (the LoRA store's name), for a message and a receipt
  std::filesystem::path path;      // the adapter file
  double strength{1.0};            // the job's multiplier
  std::uint32_t declared_rank{0};  // the descriptor's rank; 0 is "not declared" and is read from the file
  double alpha{0.0};               // the descriptor's alpha; 0 is "not declared" (the file's own alpha, else 1 x the strength), else alpha / rank
};

// One adapter's factors for one module of the family: the module's output gets `factor * B (A x)` added.
struct AdapterFactors {
  std::uint32_t rank{0};
  std::uint32_t in_features{0};
  std::uint32_t out_features{0};
  DType storage{DType::Invalid};     // F32, BF16 or F16: both factors are stored in it
  double factor{0.0};                // strength * scale
  std::span<const std::byte> a;      // [rank, in_features], row-major; a view into the mapped file
  std::span<const std::byte> b;      // [out_features, rank], row-major; a view into the mapped file
};

// What became of one adapter of the job.
struct AdapterOutcome {
  std::string name;
  std::filesystem::path path;
  double strength{0.0};
  std::uint64_t file_bytes{0};
  std::uint32_t min_rank{0};            // over the file's modules
  std::uint32_t max_rank{0};
  std::optional<double> alpha;          // the one value every `.alpha` tensor of the file holds, when there are some and they agree
  std::optional<double> header_alpha;   // the header's exact `alpha` key, when it is a finite number
  double declared_alpha{0.0};           // the alpha the descriptor declared, when it declared one; it then replaces the file's own
  std::size_t modules{0};               // the low-rank modules the file holds
  std::size_t applied{0};               // of those, the ones bound to a layer and handed out (0 for a strength of 0)
  std::size_t skipped{0};               // left out on purpose: the text path
  std::vector<std::string> skipped_modules;  // as the file spells them (the first dozen)
  bool zero_strength{false};            // inspected and checked, and contributes nothing
};

class AdapterStack {
 public:
  // Opens, checks and binds every adapter of the job against `family`'s adapter-bearing component under `checkpoint_root`. `declared`, when
  // given, is the family's declaration: the measured rank (the file's largest) and the strength are judged against it as a descriptor's are.
  // `reachable`, when not empty, is the sorted list of the layers the model can apply an adapter to; a module that binds to a layer outside it
  // refuses its adapter by name, because an adapter with part of it missing is not the adapter the job asked for.
  // An empty list is an empty stack. Unsupported for a family whose adapter naming is not ported (adapter_naming_known).
  static Result<AdapterStack> open(std::string_view family, const std::filesystem::path& checkpoint_root, std::span<const AdapterRequest> requests,
                                   const AdapterDeclaration* declared = nullptr, std::span<const std::string> reachable = {});

  AdapterStack() = default;
  AdapterStack(AdapterStack&&) = default;
  AdapterStack& operator=(AdapterStack&&) = default;
  AdapterStack(const AdapterStack&) = delete;
  AdapterStack& operator=(const AdapterStack&) = delete;

  // The factors that ride beside the family's module `module` (its own name: "transformer_blocks.0.attn1.to_q"), one per adapter that addresses
  // it, in the order of the job; empty for a module no adapter addresses. The views stay valid as long as the stack does.
  std::span<const AdapterFactors> layers(std::string_view module) const noexcept;

  // The modules that carry at least one adapter, in name order.
  std::vector<std::string> modules() const;

  // One outcome per adapter of the job, in the job's order.
  std::span<const AdapterOutcome> outcomes() const noexcept { return outcomes_; }

 private:
  std::vector<std::shared_ptr<const MappedFile>> mappings_;  // what the views point into
  std::map<std::string, std::vector<AdapterFactors>, std::less<>> layers_;
  std::vector<AdapterOutcome> outcomes_;
};

}  // namespace zethus::models
