#include "zethus/models/adapter_binding.hpp"

#include <algorithm>
#include <array>
#include <map>

#include "zethus/formats/safetensors.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/key_rules.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/models/wan22.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace {

// More than this many problems and the rest are summed up, as adapter_file does.
constexpr std::size_t kMaxProblems = 12;

// backend/engine/models/ltx2/ltx2.py LTX2_COMFY_LORA_UNDERSCORED_NAMES, in the reference's order. A kohya-flattened module name
// ("lora_unet_transformer_blocks_0_attn1_to_q") has every underscore turned into a dot except the ones inside these names; the order
// matters because a name is protected before a shorter one that it contains is looked for.
constexpr std::string_view kLtxUnderscoredNames[] = {
    "av_ca_audio_scale_shift_adaln_single",
    "av_ca_video_scale_shift_adaln_single",
    "av_ca_a2v_gate_adaln_single",
    "av_ca_v2a_gate_adaln_single",
    "audio_prompt_adaln_single",
    "audio_patchify_proj",
    "audio_to_video_attn",
    "prompt_adaln_single",
    "video_to_audio_attn",
    "audio_adaln_single",
    "transformer_blocks",
    "timestep_embedder",
    "audio_proj_out",
    "to_gate_logits",
    "patchify_proj",
    "adaln_single",
    "audio_attn1",
    "audio_attn2",
    "audio_ff",
    "linear_1",
    "linear_2",
    "proj_out",
    "k_norm",
    "q_norm",
    "to_out",
    "to_k",
    "to_q",
    "to_v",
};

// LTX2_EMBEDDING_LORA_PREFIXES: the text path. The engine leaves LTX2_ENABLE_EMBEDDING_LORAS off, so an adapter's modules under these
// names are dropped without an error.
constexpr std::string_view kLtxTextPath[] = {
    "text_embedding_projection.", "feature_extractor_linear.", "text_embeddings_connector.",
    "embeddings_connector.",      "video_embeddings_connector.", "audio_embeddings_connector.",
};

std::string replace_all(std::string text, std::string_view from, std::string_view to) {
  if (from.empty()) return text;
  std::string out;
  out.reserve(text.size());
  std::size_t at = 0;
  for (;;) {
    const std::size_t hit = text.find(from, at);
    if (hit == std::string::npos) break;
    out.append(text, at, hit - at);
    out.append(to.data(), to.size());
    at = hit + from.size();
  }
  out.append(text, at, std::string::npos);
  return out;
}

std::string_view strip_once(std::string_view text, std::string_view prefix) noexcept {
  return starts_with(text, prefix) ? text.substr(prefix.size()) : text;
}

struct LtxName {
  std::string name;
  bool text_path{false};
};

// The name half of the reference's LTX preprocess: the container prefixes, the flattened spelling, and the text path.
LtxName ltx_name(std::string_view raw) {
  std::string_view view = strip_once(raw, "model.");
  view = strip_once(view, "diffusion_model.");
  view = strip_once(view, "transformer.");
  std::string name(view);

  if (starts_with(name, "lora_unet_")) {
    name.erase(0, std::string_view("lora_unet_").size());
    for (const std::string_view protected_name : kLtxUnderscoredNames) {
      name = replace_all(std::move(name), protected_name, replace_all(std::string(protected_name), "_", std::string(1, '\0')));
    }
    std::replace(name.begin(), name.end(), '_', '.');
    std::replace(name.begin(), name.end(), '\0', '_');
  }

  LtxName out;
  for (const std::string_view prefix : kLtxTextPath) {
    if (starts_with(name, prefix)) out.text_path = true;
  }
  out.name = std::move(name);
  return out;
}

struct WanName {
  std::string name;
  bool skipped{false};
};

WanName wan_name(std::string_view raw) {
  std::string_view view = strip_once(raw, "model.");
  view = strip_once(view, "diffusion_model.");
  view = strip_once(view, "transformer.");
  std::string name(view);

  if (name.find(".default.") != std::string::npos) {
    name = replace_all(std::move(name), ".default.", ".");
  }
  if (ends_with(name, ".default")) {
    name.erase(name.size() - 8);
  }

  if (starts_with(name, "lora_unet_")) {
    constexpr std::pair<std::string_view, std::string_view> top_level_repl[] = {
        {"lora_unet__head_head", "head.head"},
        {"lora_unet_head_head", "head.head"},
        {"lora_unet__img_emb", "img_emb"},
        {"lora_unet_img_emb", "img_emb"},
        {"lora_unet__text_embedding", "text_embedding"},
        {"lora_unet_text_embedding", "text_embedding"},
        {"lora_unet__time_embedding", "time_embedding"},
        {"lora_unet_time_embedding", "time_embedding"},
        {"lora_unet__time_projection", "time_projection"},
        {"lora_unet_time_projection", "time_projection"},
    };
    for (const auto& [src, tgt] : top_level_repl) {
      if (starts_with(name, src)) {
        name.replace(0, src.size(), tgt);
        break;
      }
    }
    if (starts_with(name, "lora_unet__blocks_")) {
      name.replace(0, std::string_view("lora_unet__blocks_").size(), "blocks.");
    } else if (starts_with(name, "lora_unet_blocks_")) {
      name.replace(0, std::string_view("lora_unet_blocks_").size(), "blocks.");
    }

    constexpr std::pair<std::string_view, std::string_view> sub_repl[] = {
        {"_cross_attn_", ".cross_attn."},
        {"_self_attn_", ".self_attn."},
        {"_ffn_", ".ffn."},
    };
    for (const auto& [src, tgt] : sub_repl) {
      name = replace_all(std::move(name), src, tgt);
    }
  }

  // Diffusers to_q / to_k / to_v / to_out normalization
  if (ends_with(name, ".to_q")) {
    name = name.substr(0, name.size() - 5) + ".q";
  } else if (ends_with(name, ".to_k")) {
    name = name.substr(0, name.size() - 5) + ".k";
  } else if (ends_with(name, ".to_v")) {
    name = name.substr(0, name.size() - 5) + ".v";
  } else if (ends_with(name, ".to_out.0")) {
    name = name.substr(0, name.size() - 9) + ".o";
  } else if (ends_with(name, ".to_out")) {
    name = name.substr(0, name.size() - 7) + ".o";
  }

  WanName out;
  if (name.find("cross_attn.k_img") != std::string::npos ||
      name.find("cross_attn.v_img") != std::string::npos ||
      starts_with(name, "img_emb") ||
      name.find("img_emb.") != std::string::npos) {
    out.skipped = true;
  }
  out.name = std::move(name);
  return out;
}

// The DiT families spell an adapter's module exactly as the checkpoint does
// ("transformer_blocks.0.attn.to_q"). Only container prefixes and PEFT's ".default." are removed;
// in particular to_q/to_k/to_v/to_out are NOT rewritten to q/k/v/o as the LTX spelling is.
std::string dit_name(std::string_view raw) {
  std::string_view view = strip_once(raw, "model.");
  view = strip_once(view, "diffusion_model.");
  view = strip_once(view, "transformer.");
  std::string name(view);
  if (name.find(".default.") != std::string::npos) name = replace_all(std::move(name), ".default.", ".");
  if (ends_with(name, ".default")) name.erase(name.size() - 8);
  return name;
}

using ModuleIndex = std::map<std::string_view, const FamilyModule*>;

const FamilyModule* find_module(const ModuleIndex& index, const std::string& name) {
  // An adapter written for a container called to_out reaches the module's first entry, as the reference loader reaches it.
  if (ends_with(name, ".to_out")) {
    const auto first = index.find(name + ".0");
    if (first != index.end()) return first->second;
  }
  if (name == "time_projection.0") {
    const auto hit = index.find("time_projection.1");
    if (hit != index.end()) return hit->second;
  }
  const auto exact = index.find(name);
  return exact == index.end() ? nullptr : exact->second;
}

std::string dims_text(const std::vector<std::uint64_t>& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(dims[i]);
  }
  return out + "]";
}

const char* kind_name(BindKind kind) noexcept {
  switch (kind) {
    case BindKind::LowRank: return "module";
    case BindKind::WeightDelta: return "weight delta of module";
    case BindKind::BiasDelta: return "bias delta of module";
  }
  return "module";
}

}  // namespace

std::string_view adapter_component(std::string_view family) noexcept {
  const std::string_view key = canonical_family(family);
  if (key == "ltx25_distilled" || key == "ltx25_uncensored" || key == "ltx23_distilled" ||
      key == "ltx23_uncensored" || key == "sulphur" || key == "h3_fl2va" || key == "h3_eros" ||
      key == "h3_fasth3_omni" || key == "h3_fasth3_omni_w4a8") {
    return "transformer";
  }
  if (key == "wan22") {
    return "high";
  }
  if (key == "qwen21_base" || key == "qwen21_turbo" || key == "qwen21_noctq" || key == "krea_noct" ||
      key == "krea2_turbo" || key == "krea2_raw") {
    return "transformer";
  }
  return {};
}

bool adapter_naming_known(std::string_view family) noexcept {
  const std::string_view key = canonical_family(family);
  return key == "ltx25_distilled" || key == "ltx25_uncensored" || key == "ltx23_distilled" ||
         key == "ltx23_uncensored" || key == "sulphur" || key == "wan22" ||
         key == "h3_fl2va" || key == "h3_eros" || key == "h3_fasth3_omni" || key == "h3_fasth3_omni_w4a8" ||
         key == "qwen21_base" || key == "qwen21_turbo" || key == "qwen21_noctq" ||
         key == "krea_noct" || key == "krea2_turbo" || key == "krea2_raw";
}

Result<std::vector<FamilyModule>> component_modules(std::string_view family, std::string_view component_id,
                                                    const std::filesystem::path& file) {
  const KeyRule* rule = component_rule(family, component_id);
  if (rule == nullptr) {
    return make_error(Errc::InvalidArgument,
                      "family '" + std::string(family) + "' has no key rule for component '" + std::string(component_id) + "'");
  }
  Result<SafetensorsFile> opened = SafetensorsFile::open(file);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsIndex& index = opened.value().index();

  std::vector<std::string_view> names;
  names.reserve(index.tensors.size());
  for (const TensorInfo& tensor : index.tensors) names.emplace_back(tensor.name);
  const MappedNames mapped = map_names(*rule, names);

  std::map<std::string, FamilyModule> by_name;
  for (const NameMapping& mapping : mapped.mappings) {
    const TensorInfo& tensor = index.tensors[mapping.source];
    const std::vector<std::uint64_t> dims(tensor.dims.begin(), tensor.dims.begin() + tensor.rank);
    if (ends_with(mapping.target, ".weight")) {
      const std::string module = mapping.target.substr(0, mapping.target.size() - std::string_view(".weight").size());
      FamilyModule& entry = by_name[module];
      entry.name = module;
      entry.weight_dtype = tensor.dtype;
      entry.weight_dims = dims;
    } else if (ends_with(mapping.target, ".weight._data")) {
      const std::string module = mapping.target.substr(0, mapping.target.size() - std::string_view(".weight._data").size());
      FamilyModule& entry = by_name[module];
      entry.name = module;
      entry.weight_dtype = tensor.dtype;
      entry.weight_dims = dims;
    } else if (ends_with(mapping.target, ".bias")) {
      const std::string module = mapping.target.substr(0, mapping.target.size() - std::string_view(".bias").size());
      FamilyModule& entry = by_name[module];
      entry.name = module;
      entry.bias_dims = dims;
    }
  }

  std::vector<FamilyModule> out;
  out.reserve(by_name.size());
  for (auto& [name, module] : by_name) {
    // A bias with no weight beside it is not a module of this kind (a parameter named "bias" of something else).
    if (!module.weight_dims.empty()) out.push_back(std::move(module));
  }
  return out;
}

Result<std::vector<FamilyModule>> family_adapter_modules(std::string_view family, const std::filesystem::path& checkpoint_root) {
  const std::string_view key = canonical_family(family);
  const std::string_view component = adapter_component(key);
  if (component.empty()) {
    return make_error(Errc::InvalidArgument, "family '" + std::string(family) + "' has no component that holds adapter modules");
  }

  std::string_view path;
  if (key == "ltx25_distilled") {
    for (const ltx25::FileSpec& f : ltx25::distilled_files()) {
      if (f.id == component) path = f.path;
    }
  } else if (key == "h3_fl2va") {
    for (const h3::FileSpec& f : h3::fl2va_files()) {
      if (f.id == component) path = f.path;
    }
  } else if (key == "h3_fasth3_omni") {
    for (const h3::FileSpec& f : h3::fasth3_omni_files()) {
      if (f.id == component) path = f.path;
    }
  } else if (key == "h3_fasth3_omni_w4a8") {
    for (const h3::FileSpec& f : h3::fasth3_omni_w4a8_files()) {
      if (f.id == component) path = f.path;
    }
  } else if (key == "wan22") {
    for (const wan22::FileSpec& f : wan22::files()) {
      if (f.id == component) path = f.path;
    }
  }
  if (path.empty() && !adapter_component(key).empty()) {
    path = family_component_path(key, component);
  }
  if (path.empty()) {
    return make_error(Errc::Internal, "family '" + std::string(key) + "' lists no file for its component '" + std::string(component) + "'");
  }
  const std::optional<std::filesystem::path> file = locate_checkpoint(checkpoint_root, path);
  if (!file) {
    return make_error(Errc::NotFound, "cannot find '" + std::string(path) + "' under '" + path_to_utf8(checkpoint_root) + "'");
  }
  return component_modules(key, component, *file);
}

Result<AdapterBinding> bind_adapter(const AdapterFileInfo& info, std::string_view family, std::span<const FamilyModule> targets) {
  const std::string_view key = canonical_family(family);
  if (!adapter_naming_known(key)) {
    return make_error(Errc::Unsupported, "the adapter naming of family '" + std::string(family) + "' is not ported yet");
  }

  ModuleIndex index;
  for (const FamilyModule& module : targets) index.emplace(module.name, &module);

  AdapterBinding binding;
  binding.family = std::string(key);
  std::size_t problems_dropped = 0;
  const auto problem = [&binding, &problems_dropped](std::string text) {
    if (binding.problems.size() < kMaxProblems) {
      binding.problems.push_back(std::move(text));
    } else {
      ++problems_dropped;
    }
  };
  const auto tally = [&binding](BindFate fate) {
    switch (fate) {
      case BindFate::Bound: ++binding.bound; break;
      case BindFate::Skipped: ++binding.skipped; break;
      case BindFate::Missing: ++binding.missing; break;
      case BindFate::ShapeMismatch: ++binding.mismatched; break;
    }
  };

  const auto missing_text = [](BindKind kind, const std::string& spelled) {
    return std::string(kind_name(kind)) + " '" + spelled + "' is not one of the model's modules; it is likely this adapter was made for another model";
  };

  const bool is_wan = (key == "wan22");
  const bool is_ltx = (key == "ltx25_distilled" || key == "ltx25_uncensored" || key == "ltx23_distilled" ||
                       key == "ltx23_uncensored" || key == "sulphur");
  const bool is_dit = !is_wan && !is_ltx && !adapter_component(key).empty();
  for (const AdapterModuleInfo& module : info.modules) {
    ModuleBinding bound;
    bound.kind = BindKind::LowRank;
    bound.module = module.name;
    std::string normal_name;
    bool skip = false;
    if (is_wan) {
      const WanName normal = wan_name(module.name);
      normal_name = normal.name;
      skip = normal.skipped;
    } else if (is_dit) {
      normal_name = dit_name(module.name);
    } else {
      const LtxName normal = ltx_name(module.name);
      normal_name = normal.name;
      skip = normal.text_path;
    }
    if (skip) {
      bound.fate = BindFate::Skipped;
      bound.target = normal_name;
    } else if (const FamilyModule* target = find_module(index, normal_name); target == nullptr) {
      bound.fate = BindFate::Missing;
      bound.target = normal_name;
      problem(missing_text(bound.kind, module.name));
    } else {
      bound.target = target->name;
      const bool linear = target->weight_dims.size() == 2;
      if (linear && target->weight_dims[1] == module.in_features && target->weight_dims[0] == module.out_features) {
        bound.fate = BindFate::Bound;
      } else {
        bound.fate = BindFate::ShapeMismatch;
        problem("module '" + module.name + "': the adapter's factors take " + std::to_string(module.in_features) + " inputs and give " +
                std::to_string(module.out_features) + " outputs, and the model's " +
                (linear ? "module takes " + std::to_string(target->weight_dims[1]) + " and gives " + std::to_string(target->weight_dims[0])
                        : "weight is " + dims_text(target->weight_dims) + ", not a linear layer's") +
                "; it is likely this adapter was made for another version of this model");
      }
    }
    tally(bound.fate);
    binding.modules.push_back(std::move(bound));
  }

  for (const AdapterDeltaInfo& delta : info.deltas) {
    ModuleBinding bound;
    bound.kind = delta.bias ? BindKind::BiasDelta : BindKind::WeightDelta;
    bound.module = delta.module;
    std::string normal_name;
    bool skip = false;
    if (is_wan) {
      const WanName normal = wan_name(delta.module);
      normal_name = normal.name;
      skip = normal.skipped;
    } else if (is_dit) {
      normal_name = dit_name(delta.module);
    } else {
      const LtxName normal = ltx_name(delta.module);
      normal_name = normal.name;
      skip = normal.text_path;
    }
    if (skip) {
      bound.fate = BindFate::Skipped;
      bound.target = normal_name;
    } else if (const FamilyModule* target = find_module(index, normal_name); target == nullptr) {
      bound.fate = BindFate::Missing;
      bound.target = normal_name;
      problem(missing_text(bound.kind, delta.module));
    } else {
      bound.target = target->name;
      const std::vector<std::uint64_t>& model_dims = delta.bias ? target->bias_dims : target->weight_dims;
      if (delta.bias && target->bias_dims.empty()) {
        bound.fate = BindFate::Missing;
        problem("bias delta of module '" + delta.module + "': the model's module has no bias; it is likely this adapter was made for another version of this model");
      } else if (model_dims != delta.dims) {
        bound.fate = BindFate::ShapeMismatch;
        problem(std::string(kind_name(bound.kind)) + " '" + delta.module + "': the delta is " + dims_text(delta.dims) + " and the model's " +
                (delta.bias ? "bias" : "weight") + " is " + dims_text(model_dims) +
                "; it is likely this adapter was made for another version of this model");
      } else {
        bound.fate = BindFate::Bound;
      }
    }
    tally(bound.fate);
    binding.modules.push_back(std::move(bound));
  }

  if (problems_dropped != 0) binding.problems.push_back(strf("and %zu more problems of the same kinds", problems_dropped));
  return binding;
}

std::string check_adapter_binding(const AdapterBinding& binding) {
  if (binding.missing == 0 && binding.mismatched == 0) return {};
  const std::size_t total = binding.missing + binding.mismatched;
  if (binding.problems.empty()) return strf("%zu modules do not bind to the model", total);
  return total == 1 ? binding.problems.front() : strf("%s (%zu problems in all)", binding.problems.front().c_str(), total);
}

}  // namespace zethus::models
