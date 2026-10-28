#include "zethus/models/binding.hpp"

#include <algorithm>
#include <string_view>

#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

Result<BindingSet> bind_tensors(const KeyRule& rule, const SafetensorsIndex& index) {
  std::vector<std::string_view> names;
  names.reserve(index.tensors.size());
  for (const TensorInfo& t : index.tensors) names.emplace_back(t.name);

  MappedNames mapped = map_names(rule, names);

  BindingSet out;
  out.rule = rule.name();
  out.skipped = mapped.skipped;
  out.passthrough = mapped.passthrough;
  out.bindings.reserve(mapped.mappings.size());
  for (NameMapping& m : mapped.mappings) out.bindings.push_back({std::move(m.target), m.source});

  // Order by target, then by source name, so that the result does not depend on the order in which
  // the file happens to list its tensors.
  std::sort(out.bindings.begin(), out.bindings.end(), [&](const Binding& a, const Binding& b) {
    const int c = a.target.compare(b.target);
    if (c != 0) return c < 0;
    return index.tensors[a.tensor].name < index.tensors[b.tensor].name;
  });

  for (std::size_t i = 1; i < out.bindings.size(); ++i) {
    const Binding& a = out.bindings[i - 1];
    const Binding& b = out.bindings[i];
    if (a.target == b.target) {
      return make_error(Errc::Corrupt,
                        strf("rule %s binds both '%s' and '%s' to '%s'", rule.name().c_str(),
                             index.tensors[a.tensor].name.c_str(), index.tensors[b.tensor].name.c_str(),
                             a.target.c_str()));
    }
  }
  return out;
}

}  // namespace zethus::models
