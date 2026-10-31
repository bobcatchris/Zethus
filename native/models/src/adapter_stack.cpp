#include "zethus/models/adapter_stack.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <unordered_map>
#include <utility>

#include "zethus/formats/safetensors.hpp"
#include "zethus/models/adapter_binding.hpp"
#include "zethus/models/adapter_file.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace {

constexpr std::size_t kMaxSkippedShown = 12;

// A name from a request as a refusal may carry it: at most 64 bytes, cut at a character boundary (a refusal travels as JSON, and must stay valid
// UTF-8 whatever the request held).
std::string shown(std::string_view text) {
  constexpr std::size_t kLimit = 64;
  if (text.size() <= kLimit) return std::string(text);
  std::size_t cut = kLimit;
  while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
  return std::string(text.substr(0, cut)) + "...";
}

// "adapter 2 (style.safetensors)": the adapter as a message names it, by the name the job gave it and else by its file.
std::string who(std::size_t index, const AdapterRequest& request) {
  const std::string name = shown(!request.name.empty() ? request.name : path_to_utf8(request.path.filename()));
  return strf("adapter %zu (%s)", index + 1, name.c_str());
}

Error refuse(Errc code, const std::string& adapter, const std::string& problem) { return make_error(code, adapter + ": " + problem); }

Error prefixed(Error error, const std::string& adapter) {
  error.message = adapter + ": " + error.message;
  return error;
}

}  // namespace

Result<AdapterStack> AdapterStack::open(std::string_view family, const std::filesystem::path& checkpoint_root, std::span<const AdapterRequest> requests,
                                        const AdapterDeclaration* declared, std::span<const std::string> reachable) {
  AdapterStack stack;
  if (requests.empty()) return stack;
  if (!adapter_naming_known(family)) {
    return make_error(Errc::Unsupported, "the adapter naming of family '" + std::string(family) + "' is not ported yet");
  }
  Result<std::vector<FamilyModule>> targets = family_adapter_modules(family, checkpoint_root);
  if (!targets) return std::move(targets).take_error();

  for (std::size_t i = 0; i < requests.size(); ++i) {
    const AdapterRequest& request = requests[i];
    const std::string adapter = who(i, request);
    if (!std::isfinite(request.alpha) || request.alpha < 0.0) {
      return refuse(Errc::InvalidArgument, adapter, "alpha must be a finite number: 0 (the file's own) or more");
    }

    // what the file holds, and whether it can stand behind the descriptor
    Result<AdapterFileInfo> inspected = inspect_adapter_file(request.path);
    if (!inspected) return prefixed(std::move(inspected).take_error(), adapter);
    const AdapterFileInfo& info = inspected.value();
    if (std::string problem = check_adapter_file(info, request.declared_rank); !problem.empty()) {
      return refuse(Errc::InvalidArgument, adapter, problem);
    }
    if (declared != nullptr) {
      // the measured rank, as a descriptor's declared one is judged
      if (std::string problem = check_adapter(*declared, request.strength, info.max_rank, request.alpha); !problem.empty()) {
        return refuse(Errc::InvalidArgument, adapter, problem);
      }
    }

    // whether it fits the family
    Result<AdapterBinding> bound = bind_adapter(info, family, targets.value());
    if (!bound) return prefixed(std::move(bound).take_error(), adapter);
    if (std::string problem = check_adapter_binding(bound.value()); !problem.empty()) {
      return refuse(Errc::InvalidArgument, adapter, problem);
    }
    for (const ModuleBinding& m : bound.value().modules) {
      if (m.kind != BindKind::LowRank && m.fate == BindFate::Bound) {
        return refuse(Errc::Unsupported, adapter,
                      strf("the file carries a %s for '%s' (%s) beside its low-rank factors; this build applies low-rank factors only, and a "
                           "whole-tensor delta cannot be added to an int8 layer's weight",
                           m.kind == BindKind::BiasDelta ? "bias delta" : "weight delta", m.module.c_str(), m.kind == BindKind::BiasDelta ? ".diff_b" : ".diff"));
      }
    }

    // the bytes
    Result<SafetensorsFile> opened = SafetensorsFile::open(request.path);
    if (!opened) return prefixed(std::move(opened).take_error(), adapter);
    const SafetensorsFile& file = opened.value();
    stack.mappings_.push_back(file.mapping());

    AdapterOutcome outcome;
    outcome.name = request.name;
    outcome.path = request.path;
    outcome.strength = request.strength;
    outcome.file_bytes = info.file_bytes;
    outcome.min_rank = info.min_rank;
    outcome.max_rank = info.max_rank;
    outcome.alpha = info.alpha;
    outcome.header_alpha = info.header_alpha;
    outcome.declared_alpha = request.alpha;
    outcome.modules = info.modules.size();
    outcome.zero_strength = request.strength == 0.0;

    std::unordered_map<std::string_view, const AdapterModuleInfo*> by_name;
    by_name.reserve(info.modules.size());
    for (const AdapterModuleInfo& module : info.modules) by_name.emplace(module.name, &module);

    std::set<std::string> targets_of_this_adapter;
    for (const ModuleBinding& m : bound.value().modules) {
      if (m.kind != BindKind::LowRank) continue;  // a delta that is not Bound is the text path's, left out like its factors
      if (m.fate == BindFate::Skipped) {
        ++outcome.skipped;
        if (outcome.skipped_modules.size() < kMaxSkippedShown) outcome.skipped_modules.push_back(m.module);
        continue;
      }
      // Bound: Missing and ShapeMismatch were refused above
      const auto found = by_name.find(m.module);
      if (found == by_name.end()) return refuse(Errc::Internal, adapter, "module '" + m.module + "' is bound but the file does not list it");
      const AdapterModuleInfo& module = *found->second;
      if (!reachable.empty() && !std::binary_search(reachable.begin(), reachable.end(), m.target)) {
        return refuse(Errc::Unsupported, adapter,
                      "module '" + m.module + "' addresses the layer '" + m.target + "', which this build does not apply adapters to");
      }
      if (!targets_of_this_adapter.insert(m.target).second) {
        return refuse(Errc::InvalidArgument, adapter, "two of the file's modules address the layer '" + m.target + "' ('" + m.module + "' is the second)");
      }
      const TensorInfo* a = file.index().find(module.a_tensor);
      const TensorInfo* b = file.index().find(module.b_tensor);
      if (a == nullptr || b == nullptr) {
        return refuse(Errc::Internal, adapter, "module '" + m.module + "': the tensors '" + module.a_tensor + "' and '" + module.b_tensor + "' are not in the file");
      }
      if (a->dtype != b->dtype) {
        return refuse(Errc::Unsupported, adapter,
                      strf("module '%s': A is stored as %s and B as %s; the branch reads both factors in one type", m.module.c_str(), dtype_name(a->dtype),
                           dtype_name(b->dtype)));
      }
      constexpr std::uint64_t kLimit = std::numeric_limits<std::uint32_t>::max();
      if (module.in_features > kLimit || module.out_features > kLimit) {
        return refuse(Errc::LimitExceeded, adapter, "module '" + m.module + "' is larger than a layer's extents can be");
      }
      Result<std::span<const std::byte>> a_bytes = file.tensor_bytes(*a);
      if (!a_bytes) return prefixed(std::move(a_bytes).take_error(), adapter + ", module '" + m.module + "'");
      Result<std::span<const std::byte>> b_bytes = file.tensor_bytes(*b);
      if (!b_bytes) return prefixed(std::move(b_bytes).take_error(), adapter + ", module '" + m.module + "'");

      AdapterFactors factors;
      factors.rank = module.rank;
      factors.in_features = static_cast<std::uint32_t>(module.in_features);
      factors.out_features = static_cast<std::uint32_t>(module.out_features);
      factors.storage = a->dtype;
      const double scale = request.alpha > 0.0 ? request.alpha / static_cast<double>(module.rank) : adapter_module_scale(info, module);
      factors.factor = request.strength * scale;
      factors.a = a_bytes.value();
      factors.b = b_bytes.value();
      if (!std::isfinite(factors.factor)) {
        return refuse(Errc::InvalidArgument, adapter, "module '" + m.module + "': strength times scale is not a finite number");
      }
      if (!outcome.zero_strength) {
        stack.layers_[m.target].push_back(factors);
        ++outcome.applied;
      }
    }
    stack.outcomes_.push_back(std::move(outcome));
  }
  return stack;
}

std::span<const AdapterFactors> AdapterStack::layers(std::string_view module) const noexcept {
  const auto found = layers_.find(module);
  if (found == layers_.end()) return {};
  return found->second;
}

std::vector<std::string> AdapterStack::modules() const {
  std::vector<std::string> names;
  names.reserve(layers_.size());
  for (const auto& entry : layers_) names.push_back(entry.first);
  return names;
}

}  // namespace zethus::models
