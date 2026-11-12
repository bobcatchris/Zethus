#include "zethus/models/wan22.hpp"

#include <array>
#include <string>

namespace zethus::models::wan22 {

namespace {

constexpr std::array<ComponentSpec, 3> kComponents{{
    {Component::High, "high", "no key rule (names are the model's own)", true},
    {Component::Low, "low", "no key rule (names are the model's own)", true},
    {Component::TextEncoder, "text_encoder", "no key rule (names are the model's own)", true},
}};

// engine_bridge.py FAMILY_SPECS["wan22"]["files"], in its order: the two experts and the text encoder. The VAE
// is loaded separately and is not in this set.
constexpr std::array<FileSpec, 3> kFiles{{
    {"high", "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors"},
    {"low", "wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors"},
    {"text_encoder", "umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors"},
}};

struct RuleTable {
  std::array<KeyRule, 3> rules;
  RuleTable()
      : rules{KeyRule::identity("IDENTITY"), KeyRule::identity("IDENTITY"), KeyRule::identity("IDENTITY")} {}
};

}  // namespace

std::span<const ComponentSpec> components() noexcept { return kComponents; }

const ComponentSpec* find_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

const ComponentSpec& spec_of(Component c) noexcept { return kComponents[static_cast<std::size_t>(c)]; }

std::span<const FileSpec> files() noexcept { return kFiles; }

const KeyRule& rule_for(Component c) {
  static const RuleTable table;
  return table.rules[static_cast<std::size_t>(c)];
}

}  // namespace zethus::models::wan22