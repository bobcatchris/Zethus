#include "zethus/core/ipc/adapters.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <utility>

#include "zethus/core/ipc/engine.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

const std::vector<std::string>& ltx25_adapter_layers() {
  static const std::vector<std::string> names = ltx25::adapter_module_names(ltx25::JointDims{});
  return names;
}

const std::vector<std::string>& wan22_adapter_layers() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> list;
    list.reserve(407);
    list.push_back("head.head");
    list.push_back("patch_embedding");
    list.push_back("text_embedding.0");
    list.push_back("text_embedding.2");
    list.push_back("time_embedding.0");
    list.push_back("time_embedding.2");
    list.push_back("time_projection.1");

    constexpr std::array<const char*, 10> suffixes{
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
        "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o",
        "ffn.0", "ffn.2"
    };
    for (std::uint32_t b = 0; b < 40; ++b) {
      const std::string prefix = "blocks." + std::to_string(b) + ".";
      for (const char* s : suffixes) {
        list.push_back(prefix + s);
      }
    }
    std::sort(list.begin(), list.end());
    return list;
  }();
  return names;
}

Result<std::vector<models::AdapterRequest>> adapter_requests(const std::vector<LoraSpec>& loras) {
  std::vector<models::AdapterRequest> requests;
  requests.reserve(loras.size());
  for (std::size_t i = 0; i < loras.size(); ++i) {
    const LoraSpec& spec = loras[i];
    if (spec.path.empty()) {
      return make_error(Errc::InvalidArgument,
                        strf("adapter %zu: this core applies an adapter from the file the gateway resolved it to, and no path arrived", i + 1));
    }
    models::AdapterRequest request;
    request.name = spec.name;
    request.path = path_from_utf8(spec.path);
    request.strength = spec.strength;
    request.declared_rank = spec.rank;
    request.alpha = spec.alpha;
    requests.push_back(std::move(request));
  }
  return requests;
}

std::vector<ltx25::LowRankFactors> StackAdapterProvider::layers(std::string_view module) const {
  std::vector<ltx25::LowRankFactors> out;
  for (const models::AdapterFactors& f : stack_.layers(module)) {
    ltx25::LowRankFactors factors;
    factors.rank = f.rank;
    factors.in_features = f.in_features;
    factors.out_features = f.out_features;
    factors.storage = f.storage;
    factors.factor = f.factor;
    factors.a = f.a;
    factors.b = f.b;
    out.push_back(factors);
  }
  return out;
}

Result<std::unique_ptr<StackAdapterProvider>> open_job_adapters(std::string_view family, const std::filesystem::path& checkpoint_root,
                                                                const std::vector<LoraSpec>& loras, const models::AdapterDeclaration* declared) {
  Result<std::vector<models::AdapterRequest>> requests = adapter_requests(loras);
  if (!requests) return std::move(requests).take_error();
  const std::string_view canon = models::canonical_family(family);
  const std::vector<std::string>& layers = (canon == "wan22") ? wan22_adapter_layers() : ltx25_adapter_layers();
  Result<models::AdapterStack> stack = models::AdapterStack::open(family, checkpoint_root, requests.value(), declared, layers);
  if (!stack) return std::move(stack).take_error();
  return std::make_unique<StackAdapterProvider>(std::move(stack).value());
}

std::size_t applied_adapters(const models::AdapterStack& stack) noexcept {
  std::size_t count = 0;
  for (const models::AdapterOutcome& outcome : stack.outcomes()) count += outcome.applied != 0 ? 1 : 0;
  return count;
}

void write_family_adapters(json::Writer& w, const std::vector<LoraSpec>& loras, const models::AdapterStack* stack) {
  w.key("adapters").begin_array();
  for (std::size_t i = 0; i < loras.size(); ++i) {
    const LoraSpec& adapter = loras[i];
    w.begin_object();
    w.key("name").value(adapter.name);
    w.key("strength").raw(json_number(adapter.strength));
    w.key("path").value(adapter.path);
    w.key("rank").value(adapter.rank);
    w.key("alpha").raw(json_number(adapter.alpha));
    if (stack != nullptr && i < stack->outcomes().size()) {
      const models::AdapterOutcome& outcome = stack->outcomes()[i];
      w.key("applied").value(outcome.applied != 0);
      w.key("modules").value(static_cast<std::uint64_t>(outcome.modules));
      w.key("applied_modules").value(static_cast<std::uint64_t>(outcome.applied));
      w.key("skipped_modules").value(static_cast<std::uint64_t>(outcome.skipped));
      w.key("rank_min").value(outcome.min_rank);
      w.key("rank_max").value(outcome.max_rank);
      const std::optional<double> file_alpha = outcome.alpha ? outcome.alpha : outcome.header_alpha;
      if (file_alpha) w.key("file_alpha").raw(json_number(*file_alpha));
      if (outcome.zero_strength) w.key("note").value("strength 0: opened and checked, and contributes nothing");
    } else {
      w.key("applied").value(false);
    }
    w.end_object();
  }
  w.end_array();
}

void write_loras_applied(json::Writer& w, const std::vector<LoraSpec>& loras, const models::AdapterStack* stack) {
  w.key("loras_applied").begin_array();
  if (stack != nullptr) {
    for (std::size_t i = 0; i < loras.size() && i < stack->outcomes().size(); ++i) {
      if (stack->outcomes()[i].applied == 0) continue;
      w.begin_object();
      w.key("name").value(loras[i].name.empty() ? path_to_utf8(path_from_utf8(loras[i].path).filename()) : loras[i].name);
      w.key("strength").raw(json_number(loras[i].strength));
      w.end_object();
    }
  }
  w.end_array();
}

}  // namespace zethus::ipc
