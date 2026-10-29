#include "zethus/models/h3.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace zethus::models::h3 {

namespace {

constexpr std::array<ComponentSpec, 6> kComponents{{
    {Component::Transformer, "transformer", "_strip_wrappers", true},
    {Component::VedaPredictor, "veda_predictor", "_strip_wrappers", true},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
    {Component::AudioVae, "audio_vae", "_load_audio_vae preprocess", true},
    {Component::LatentUpscaler, "latent_upscaler", "no key rule (names are the model's own)", true},
}};

constexpr std::array<FileSpec, 6> kFl2vaFiles{{
    {"transformer", "MiniMax-H3-FL2VA_int8_convrot.safetensors"},
    {"veda_predictor", "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"},
    {"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
    {"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
    {"latent_upscaler", "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors"},
}};

bool starts_with(std::string_view s, std::string_view p) noexcept {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(std::string_view s, std::string_view p) noexcept {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

bool contains(std::string_view s, std::string_view what) noexcept { return s.find(what) != std::string_view::npos; }

// Python's str.replace: every non-overlapping occurrence, left to right, never rescanning what was inserted.
std::string replace_all(std::string_view text, std::string_view what, std::string_view with) {
  std::string out;
  out.reserve(text.size());
  std::size_t pos = 0;
  for (;;) {
    const std::size_t hit = text.find(what, pos);
    if (hit == std::string_view::npos) {
      out.append(text.substr(pos));
      return out;
    }
    out.append(text.substr(pos, hit - pos));
    out.append(with);
    pos = hit + what.size();
  }
}

// ---------------------------------------------------------------------- transformer and Veda predictor

// _strip_wrappers (minimax_h3_main.py), the part that applies to a checkpoint that is not a PDD one. One of the two
// export prefixes is removed once (the first that fits); then a key still under "transformer_blocks." that names
// one of three attention sub-modules moves under "blocks." with the "vdn" level added. A "transformer_blocks." key
// that names none of them keeps its name. The reference tests `in key` on the whole key and replaces in the part
// after the prefix; that difference is kept.
std::string strip_wrappers_key(std::string_view key) {
  for (const std::string_view prefix : {std::string_view("model.diffusion_model."), std::string_view("diffusion_model.")}) {
    if (starts_with(key, prefix)) {
      key.remove_prefix(prefix.size());
      break;
    }
  }
  constexpr std::string_view kBlocks = "transformer_blocks.";
  if (starts_with(key, kBlocks)) {
    for (const std::string_view part : {std::string_view(".attn.linear_attention."), std::string_view(".attn.softmax_gate."),
                                        std::string_view(".attn.to_out_linear.")}) {
      if (contains(key, part)) {
        const std::string with = ".attn.vdn." + std::string(part.substr(std::string_view(".attn.").size()));
        return "blocks." + replace_all(key.substr(kBlocks.size()), part, with);
      }
    }
  }
  return std::string(key);
}

MappedNames strip_wrappers(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());
  for (std::uint32_t i = 0; i < names.size(); ++i) out.mappings.push_back({i, strip_wrappers_key(names[i])});
  return out;
}

// ------------------------------------------------------------------------------------------ text encoder

// _strip_text_encoder_wrapper: the memory manager's map_state_dict with the rule {"model": root}, where root is
// "language_model" when the file holds "model.embed_tokens.weight" and empty otherwise. A key under "model." has
// that segment replaced by the root (or removed when the root is empty); every other key, the vision tower's
// "visual." among them, keeps its name.
MappedNames text_encoder_root(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());
  const bool language_model_root =
      std::find(names.begin(), names.end(), std::string_view("model.embed_tokens.weight")) != names.end();
  for (std::uint32_t i = 0; i < names.size(); ++i) {
    const std::string_view name = names[i];
    if (!starts_with(name, "model.")) {
      out.mappings.push_back({i, std::string(name)});
    } else if (language_model_root) {
      out.mappings.push_back({i, "language_model" + std::string(name.substr(5))});  // keeps the dot
    } else {
      out.mappings.push_back({i, std::string(name.substr(6))});
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ VAEs

bool is_latent_statistic(std::string_view name) noexcept { return name == "latents_mean" || name == "latents_std"; }

// _load_video_vae's preprocess for the decoding VAE (upsampling False): the two latent statistics are popped by
// name, nothing else is renamed. The q/k/v row grouping it also does when the projections are split changes
// tensor layout, not names, and belongs to the loader.
MappedNames video_vae_names(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());
  for (std::uint32_t i = 0; i < names.size(); ++i) {
    if (is_latent_statistic(names[i])) {
      ++out.skipped;
      continue;
    }
    out.mappings.push_back({i, std::string(names[i])});
  }
  return out;
}

// _load_audio_vae's preprocess: the two latent statistics are popped by name (this file holds none, the reference
// pops them if present), and the weight-norm pair of every convolution moves to the parametrization names:
// "<x>.weight_g" -> "<x>.parametrizations.weight.original0", "<x>.weight_v" -> "<x>.parametrizations.weight.original1".
MappedNames audio_vae_names(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());
  constexpr std::string_view kG = ".weight_g";
  constexpr std::string_view kV = ".weight_v";
  for (std::uint32_t i = 0; i < names.size(); ++i) {
    const std::string_view name = names[i];
    if (is_latent_statistic(name)) {
      ++out.skipped;
    } else if (ends_with(name, kG)) {
      out.mappings.push_back({i, std::string(name.substr(0, name.size() - 8)) + "parametrizations.weight.original0"});
    } else if (ends_with(name, kV)) {
      out.mappings.push_back({i, std::string(name.substr(0, name.size() - 8)) + "parametrizations.weight.original1"});
    } else {
      out.mappings.push_back({i, std::string(name)});
    }
  }
  return out;
}

// ----------------------------------------------------------------------------------------------- the table

struct RuleTable {
  std::array<KeyRule, 6> rules;
  RuleTable()
      : rules{KeyRule::function("H3_STRIP_WRAPPERS", &strip_wrappers),
              KeyRule::function("H3_STRIP_WRAPPERS", &strip_wrappers),  // the reference loads the predictor through it too
              KeyRule::function("H3_STRIP_TEXT_ENCODER_WRAPPER", &text_encoder_root),
              KeyRule::function("H3_VIDEO_VAE_PREPROCESS", &video_vae_names),
              KeyRule::function("H3_AUDIO_VAE_PREPROCESS", &audio_vae_names),
              KeyRule::identity("IDENTITY")} {}
};

}  // namespace

std::span<const ComponentSpec> components() noexcept { return kComponents; }

std::span<const FileSpec> fl2va_files() noexcept { return kFl2vaFiles; }

const ComponentSpec* find_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

const ComponentSpec& spec_of(Component c) noexcept { return kComponents[static_cast<std::size_t>(c)]; }

const KeyRule& rule_for(Component c) {
  static const RuleTable table;
  return table.rules[static_cast<std::size_t>(c)];
}

}  // namespace zethus::models::h3
