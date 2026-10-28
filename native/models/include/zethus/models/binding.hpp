// Binds the tensors of one checkpoint file to the names a component expects.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "zethus/formats/safetensors.hpp"
#include "zethus/models/key_rules.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

struct Binding {
  std::string target;      // the component's own parameter name
  std::uint32_t tensor{0}; // index into SafetensorsIndex::tensors
};

struct BindingSet {
  std::string rule;                // the rule that produced it
  std::vector<Binding> bindings;   // sorted by target
  std::uint32_t skipped = 0;       // tensors in the file that the rule does not claim
  bool passthrough = false;        // the rule matched nothing, so every tensor was taken as it is
};

// Two different tensors bound to the same target is Errc::Corrupt: the reference silently keeps the
// last one, which would hide a wrong file.
Result<BindingSet> bind_tensors(const KeyRule& rule, const SafetensorsIndex& index);

}  // namespace zethus::models
