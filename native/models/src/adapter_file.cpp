#include "zethus/models/adapter_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>

#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace {

// More than this many problems and the rest are summed up: a file of thousands of foreign tensors needs one sentence, not a page.
constexpr std::size_t kMaxProblems = 12;

enum class Kind : std::uint8_t { FactorA, FactorB, Alpha, WeightDelta, BiasDelta, Unsupported };

struct Suffix {
  std::string_view text;
  Kind kind;
  AdapterFactorNames spelling;  // meaningful for the two factor kinds
  std::string_view why;         // for Kind::Unsupported: what the tensor is
};

// The factor spellings are the ones the reference loader reads: the trainers' own (`.lora_A.weight`), PEFT's with an adapter name in the
// middle (`.lora_A.default.weight`), and the dotted letters some converters write (`.lora.A.weight`, `.lora.down.weight`). No entry ends
// another, so the order is for reading and a tensor matches at most one.
constexpr Suffix kSuffixes[] = {
    {".lora_A.weight", Kind::FactorA, AdapterFactorNames::LoraAB, {}},
    {".lora_A.default.weight", Kind::FactorA, AdapterFactorNames::LoraAB, {}},
    {".lora.A.weight", Kind::FactorA, AdapterFactorNames::LoraAB, {}},
    {".lora.A.default.weight", Kind::FactorA, AdapterFactorNames::LoraAB, {}},
    {".lora_B.weight", Kind::FactorB, AdapterFactorNames::LoraAB, {}},
    {".lora_B.default.weight", Kind::FactorB, AdapterFactorNames::LoraAB, {}},
    {".lora.B.weight", Kind::FactorB, AdapterFactorNames::LoraAB, {}},
    {".lora.B.default.weight", Kind::FactorB, AdapterFactorNames::LoraAB, {}},
    {".lora_down.weight", Kind::FactorA, AdapterFactorNames::DownUp, {}},
    {".lora_down.default.weight", Kind::FactorA, AdapterFactorNames::DownUp, {}},
    {".lora.down.weight", Kind::FactorA, AdapterFactorNames::DownUp, {}},
    {".lora.down.default.weight", Kind::FactorA, AdapterFactorNames::DownUp, {}},
    {".lora_up.weight", Kind::FactorB, AdapterFactorNames::DownUp, {}},
    {".lora_up.default.weight", Kind::FactorB, AdapterFactorNames::DownUp, {}},
    {".lora.up.weight", Kind::FactorB, AdapterFactorNames::DownUp, {}},
    {".lora.up.default.weight", Kind::FactorB, AdapterFactorNames::DownUp, {}},
    {".lora_mid.weight", Kind::Unsupported, AdapterFactorNames::LoraAB, "a middle factor of a convolution adapter"},
    {".dora_scale", Kind::Unsupported, AdapterFactorNames::LoraAB, "the magnitude vector of a DoRA adapter"},
    {".lokr_w1", Kind::Unsupported, AdapterFactorNames::LoraAB, "a factor of a LoKr adapter"},
    {".lokr_w2", Kind::Unsupported, AdapterFactorNames::LoraAB, "a factor of a LoKr adapter"},
    {".diff_b", Kind::BiasDelta, AdapterFactorNames::LoraAB, {}},
    {".diff", Kind::WeightDelta, AdapterFactorNames::LoraAB, {}},
    {".alpha", Kind::Alpha, AdapterFactorNames::LoraAB, {}},
};

struct Accumulated {
  const TensorInfo* a{nullptr};
  const TensorInfo* b{nullptr};
  const TensorInfo* alpha{nullptr};
  AdapterFactorNames spelling{AdapterFactorNames::LoraAB};
};

bool is_float(DType type) noexcept { return type == DType::F32 || type == DType::F16 || type == DType::BF16; }

std::string shape_text(const TensorInfo& t) {
  std::string out = "[";
  for (std::uint32_t i = 0; i < t.rank; ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(t.dims[i]);
  }
  return out + "]";
}

const char* factor_name(const Accumulated& m, bool first) noexcept {
  if (m.spelling == AdapterFactorNames::DownUp) return first ? "lora_down" : "lora_up";
  return first ? "lora_A" : "lora_B";
}

// One float from a scalar tensor, or a reason it is not one.
Result<double> read_scalar(const SafetensorsFile& file, const TensorInfo& t) {
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(t);
  if (!bytes) return std::move(bytes).take_error();
  const std::byte* p = bytes.value().data();
  switch (t.dtype) {
    case DType::F32: {
      float v = 0.0f;
      std::memcpy(&v, p, sizeof v);
      return static_cast<double>(v);
    }
    case DType::F16:
    case DType::BF16: {
      std::uint16_t raw = 0;
      std::memcpy(&raw, p, sizeof raw);
      return static_cast<double>(t.dtype == DType::F16 ? f16_to_f32(raw) : bf16_to_f32(raw));
    }
    default: return make_error(Errc::Unsupported, std::string("not a float tensor: ") + dtype_name(t.dtype));
  }
}

bool flattened(std::string_view module) noexcept {
  return starts_with(module, "lora_") && module.find('.') == std::string_view::npos;
}

}  // namespace

Result<AdapterFileInfo> inspect_adapter_file(const std::filesystem::path& path) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(path);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsFile& file = opened.value();
  const SafetensorsIndex& index = file.index();

  AdapterFileInfo info;
  info.path = path;
  info.file_bytes = index.file_size;
  info.tensor_count = index.tensors.size();

  std::size_t problems_dropped = 0;
  const auto problem = [&info, &problems_dropped](std::string text) {
    if (info.problems.size() < kMaxProblems) {
      info.problems.push_back(std::move(text));
    } else {
      ++problems_dropped;
    }
  };

  // The tensors by module, in name order. The index is ordered by offset, which says nothing a reader wants.
  std::map<std::string, Accumulated> by_module;
  std::vector<const TensorInfo*> alphas;  // resolved after the factors, so an alpha with no factors is told apart
  for (const TensorInfo& tensor : index.tensors) {
    const Suffix* found = nullptr;
    for (const Suffix& suffix : kSuffixes) {
      if (ends_with(tensor.name, suffix.text)) {
        found = &suffix;
        break;
      }
    }
    if (found == nullptr) {
      problem("tensor '" + tensor.name + "' is not a low-rank factor, an alpha or a delta; this reader does not apply it");
      continue;
    }
    const std::string module = tensor.name.substr(0, tensor.name.size() - found->text.size());
    switch (found->kind) {
      case Kind::FactorA:
      case Kind::FactorB: {
        Accumulated& acc = by_module[module];
        const TensorInfo*& slot = found->kind == Kind::FactorA ? acc.a : acc.b;
        slot = &tensor;
        acc.spelling = found->spelling;
        break;
      }
      case Kind::Alpha: alphas.push_back(&tensor); break;
      case Kind::WeightDelta:
      case Kind::BiasDelta: {
        const bool bias = found->kind == Kind::BiasDelta;
        ++(bias ? info.bias_deltas : info.weight_deltas);
        AdapterDeltaInfo delta;
        delta.module = module;
        delta.bias = bias;
        delta.dtype = tensor.dtype;
        delta.dims.assign(tensor.dims.begin(), tensor.dims.begin() + tensor.rank);
        info.deltas.push_back(std::move(delta));
        break;
      }
      case Kind::Unsupported:
        problem("tensor '" + tensor.name + "' is " + std::string(found->why) + "; this reader does not apply it");
        break;
    }
  }

  bool saw_lora_ab = false;
  bool saw_down_up = false;
  bool saw_dotted = false;
  bool saw_flattened = false;
  std::vector<double> alpha_values;

  for (const auto& [module, acc] : by_module) {
    if (acc.a == nullptr || acc.b == nullptr) {
      const bool has_a = acc.a != nullptr;
      problem("module '" + module + "' has " + factor_name(acc, has_a) + " but no " + factor_name(acc, !has_a));
      continue;
    }
    const TensorInfo& a = *acc.a;
    const TensorInfo& b = *acc.b;
    if (a.rank != 2 || b.rank != 2) {
      problem("module '" + module + "': " + factor_name(acc, true) + " is " + shape_text(a) + " and " + factor_name(acc, false) + " is " +
              shape_text(b) + ", and only matrices are low-rank factors this reader applies");
      continue;
    }
    if (!is_float(a.dtype) || !is_float(b.dtype)) {
      problem("module '" + module + "': the factors are " + dtype_name(!is_float(a.dtype) ? a.dtype : b.dtype) + ", not a float type");
      continue;
    }
    if (a.dims[0] != b.dims[1] || a.dims[0] == 0) {
      problem("module '" + module + "': " + factor_name(acc, true) + " is " + shape_text(a) + " and " + factor_name(acc, false) + " is " +
              shape_text(b) + ", which do not share a rank");
      continue;
    }
    if (a.dims[0] > 0xFFFFFFFFULL) {
      problem("module '" + module + "': a rank of " + std::to_string(a.dims[0]) + " is beyond what a descriptor can carry");
      continue;
    }

    AdapterModuleInfo m;
    m.name = module;
    m.a_tensor = a.name;
    m.b_tensor = b.name;
    m.rank = static_cast<std::uint32_t>(a.dims[0]);
    m.in_features = a.dims[1];
    m.out_features = b.dims[0];
    m.dtype = a.dtype;
    info.modules.push_back(std::move(m));

    (acc.spelling == AdapterFactorNames::DownUp ? saw_down_up : saw_lora_ab) = true;
    (flattened(module) ? saw_flattened : saw_dotted) = true;
  }

  // The alphas, now that every module is known. An alpha is one number; one with no factors beside it belongs to nothing.
  std::map<std::string, std::size_t> position;
  for (std::size_t i = 0; i < info.modules.size(); ++i) position.emplace(info.modules[i].name, i);
  for (const TensorInfo* tensor : alphas) {
    const std::string module = tensor->name.substr(0, tensor->name.size() - std::string_view(".alpha").size());
    const auto at = position.find(module);
    if (at == position.end()) {
      problem("tensor '" + tensor->name + "' is an alpha for a module this file has no usable factors for");
      continue;
    }
    if (tensor->element_count != 1 || !is_float(tensor->dtype)) {
      problem("tensor '" + tensor->name + "' is " + dtype_name(tensor->dtype) + " " + shape_text(*tensor) + ", and an alpha is one float");
      continue;
    }
    Result<double> value = read_scalar(file, *tensor);
    if (!value) {
      problem("tensor '" + tensor->name + "' cannot be read: " + value.error().message);
      continue;
    }
    if (!std::isfinite(value.value())) {
      problem("tensor '" + tensor->name + "' holds a number that is not finite");
      continue;
    }
    info.modules[at->second].alpha = value.value();
    alpha_values.push_back(value.value());
  }

  std::sort(info.deltas.begin(), info.deltas.end(), [](const AdapterDeltaInfo& x, const AdapterDeltaInfo& y) {
    return x.module != y.module ? x.module < y.module : x.bias < y.bias;
  });

  if (info.modules.empty()) {
    info.problems.insert(info.problems.begin(), strf("the file holds no low-rank factor pair (%zu tensors, none a lora_A and lora_B or a lora_down and lora_up of one module)",
                                                       info.tensor_count));
  }
  if (problems_dropped != 0) info.problems.push_back(strf("and %zu more problems of the same kinds", problems_dropped));

  if (!info.modules.empty()) {
    const auto [lowest, highest] =
        std::minmax_element(info.modules.begin(), info.modules.end(),
                            [](const AdapterModuleInfo& x, const AdapterModuleInfo& y) { return x.rank < y.rank; });
    info.min_rank = lowest->rank;
    info.max_rank = highest->rank;
    info.variable_rank = info.min_rank != info.max_rank;
  }
  info.alpha_tensors = alpha_values.size();
  if (!alpha_values.empty() && std::all_of(alpha_values.begin(), alpha_values.end(), [&](double v) { return v == alpha_values.front(); })) {
    info.alpha = alpha_values.front();
  }

  info.factor_names = saw_lora_ab && saw_down_up ? AdapterFactorNames::Mixed
                                                  : (saw_down_up ? AdapterFactorNames::DownUp : AdapterFactorNames::LoraAB);
  info.module_spelling = saw_dotted && saw_flattened ? AdapterModuleSpelling::Mixed
                                                      : (saw_flattened ? AdapterModuleSpelling::Flattened : AdapterModuleSpelling::Dotted);

  for (const char* key : {"alpha", "lora_alpha", "lora_rank", "ss_network_alpha", "ss_network_dim"}) {
    if (const std::string* value = index.find_metadata(key)) info.metadata.emplace_back(key, *value);
  }
  // The one metadata key the reference loader does read: "alpha" stands in for the `.alpha` tensor of every module that has none. A value
  // that is not a finite number is dropped, as the reference drops it (it says so and loads the file).
  if (const std::string* value = index.find_metadata("alpha")) {
    const std::string text(*value);
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (!text.empty() && end == text.c_str() + text.size() && std::isfinite(parsed)) info.header_alpha = parsed;
  }
  return info;
}

std::optional<double> adapter_module_alpha(const AdapterFileInfo& info, const AdapterModuleInfo& module) {
  if (module.alpha.has_value()) return module.alpha;
  return info.header_alpha;
}

double adapter_module_scale(const AdapterFileInfo& info, const AdapterModuleInfo& module) {
  const std::optional<double> alpha = adapter_module_alpha(info, module);
  if (!alpha.has_value() || module.rank == 0) return 1.0;
  return *alpha / static_cast<double>(module.rank);
}

std::string check_adapter_file(const AdapterFileInfo& info, std::uint32_t declared_rank) {
  if (!info.problems.empty()) {
    return info.problems.size() == 1 ? info.problems.front()
                                     : strf("%s (%zu problems in all)", info.problems.front().c_str(), info.problems.size());
  }
  if (declared_rank != 0 && declared_rank != info.max_rank) {
    if (info.variable_rank) {
      return strf("the descriptor says rank %u, and the file's largest rank is %u (its modules run from %u to %u)", declared_rank,
                  info.max_rank, info.min_rank, info.max_rank);
    }
    return strf("the descriptor says rank %u, and the file's rank is %u", declared_rank, info.max_rank);
  }
  return {};
}

const char* adapter_factor_names_name(AdapterFactorNames names) noexcept {
  switch (names) {
    case AdapterFactorNames::LoraAB: return "lora_A/lora_B";
    case AdapterFactorNames::DownUp: return "lora_down/lora_up";
    case AdapterFactorNames::Mixed: return "mixed";
  }
  return "unknown";
}

const char* adapter_module_spelling_name(AdapterModuleSpelling spelling) noexcept {
  switch (spelling) {
    case AdapterModuleSpelling::Dotted: return "dotted";
    case AdapterModuleSpelling::Flattened: return "flattened";
    case AdapterModuleSpelling::Mixed: return "mixed";
  }
  return "unknown";
}

}  // namespace zethus::models
