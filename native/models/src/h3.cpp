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

// engine_bridge.py FAMILY_SPECS["h3_eros"]["files"], in its order: FL2VA's list with the NVFP4-HQ transformer in the first place.
constexpr std::array<FileSpec, 6> kErosFiles{{
    {"transformer", "10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors"},
    {"veda_predictor", "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"},
    {"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
    {"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
    {"latent_upscaler", "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors"},
}};

// engine_bridge.py FAMILY_SPECS["h3_fl2va_w4a8"]["files"], in its order: FL2VA's list with the W4A8 transformer in the first place.
constexpr std::array<FileSpec, 6> kFl2vaW4a8Files{{
    {"transformer", "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors"},
    {"veda_predictor", "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"},
    {"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
    {"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
    {"latent_upscaler", "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors"},
}};

// FastH3 Omni: the same six ids (so the component table indexes by the same enum), the predictor not shipped, and
// the transformer bound by the PDD branch of the reference's _strip_wrappers.
constexpr std::array<ComponentSpec, 6> kFasth3Components{{
    {Component::Transformer, "transformer", "_strip_wrappers (pdd=True)", true},
    {Component::VedaPredictor, "veda_predictor", "_strip_wrappers", false},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
    {Component::AudioVae, "audio_vae", "_load_audio_vae preprocess", true},
    {Component::LatentUpscaler, "latent_upscaler", "no key rule (names are the model's own)", true},
}};

// engine_bridge.py FAMILY_SPECS["h3_fasth3_omni"]["files"], in its order: the pruned rank-8 transformer, then the
// text encoder, the two VAEs and the latent upscaler it shares with FL2VA. There is no predictor entry.
constexpr std::array<FileSpec, 5> kFasth3Files{{
    {"transformer", "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors"},
    {"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
    {"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
    {"latent_upscaler", "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors"},
}};

// engine_bridge.py FAMILY_SPECS["h3_fasth3_omni_w4a8"]["files"]: kFasth3Files with the W4A8 transformer.
constexpr std::array<FileSpec, 5> kFasth3W4a8Files{{
    {"transformer", "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors"},
    {"text_encoder", "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"},
    {"video_vae", "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
    {"latent_upscaler", "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors"},
}};

// Ref2VA, pruned: the same six ids, the predictor not shipped (its own predictor, minimax_h3_r2va_veda_predictor, is not a file the engine carries, and the
// t2va one belongs to FL2VA: a lookup would be a wrong-model load), and the transformer bound by the plain `_strip_wrappers` branch: it is not a PDD file.
constexpr std::array<ComponentSpec, 6> kRef2vaComponents{{
    {Component::Transformer, "transformer", "_strip_wrappers", true},
    {Component::VedaPredictor, "veda_predictor", "_strip_wrappers", false},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
    {Component::AudioVae, "audio_vae", "_load_audio_vae preprocess", true},
    {Component::LatentUpscaler, "latent_upscaler", "no key rule (names are the model's own)", true},
}};

// engine_bridge.py FAMILY_SPECS["h3_ref2va_w4a8"]["files"], in its order: the pruned Ref2VA W4A8 transformer, then the FastH3 five's other four (no predictor).
constexpr std::array<FileSpec, 5> kRef2vaW4a8Files{{
    {"transformer", "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors"},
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

// _strip_wrappers with pdd=True, as the names it produces. Per key, in the reference's order: the wrapper prefix and
// the transformer_blocks move (strip_wrappers_key); the dense output heads "final_layer.video_out." and
// "final_layer.audio_out." (and those two bare names) are dropped; "pdd_heads." becomes "final_layer." (and the
// renamed key is not tested against the drop again). Then, for video_out then audio_out and weight then bias, a
// key "final_layer.<head>.<weight|bias>" that is present is replaced by two: the base projection
// "final_layer.<head>.linear.<weight|bias>" (head 0) and the other heads relative to it, "final_layer.<head>.heads"
// for the weight and "final_layer.<head>.head_biases" for the bias. Both come from the one stacked tensor, which is
// why a source can reach two targets here. The subtraction that makes them relative is the loader's.
bool is_dense_output_head(std::string_view key) noexcept {
  return starts_with(key, "final_layer.video_out.") || starts_with(key, "final_layer.audio_out.") ||
         key == "final_layer.video_out" || key == "final_layer.audio_out";
}

struct StackedHead {
  std::string_view head;    // "video_out" | "audio_out"
  std::string_view suffix;  // "weight" | "bias"
};

// The stacked-head key the reference looks for, or false when the key is not one of the four.
bool stacked_head_of(std::string_view key, StackedHead& found) noexcept {
  constexpr std::string_view kPrefix = "final_layer.";
  for (const std::string_view head : {std::string_view("video_out"), std::string_view("audio_out")}) {
    for (const std::string_view suffix : {std::string_view("weight"), std::string_view("bias")}) {
      if (key.size() == kPrefix.size() + head.size() + 1 + suffix.size() && starts_with(key, kPrefix) &&
          key.compare(kPrefix.size(), head.size(), head) == 0 && key[kPrefix.size() + head.size()] == '.' &&
          key.compare(kPrefix.size() + head.size() + 1, suffix.size(), suffix) == 0) {
        found = {head, suffix};
        return true;
      }
    }
  }
  return false;
}

MappedNames strip_wrappers_pdd(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size() + 4);
  for (std::uint32_t i = 0; i < names.size(); ++i) {
    std::string key = strip_wrappers_key(names[i]);
    if (is_dense_output_head(key)) {
      ++out.skipped;
      continue;
    }
    constexpr std::string_view kPddHeads = "pdd_heads.";
    if (starts_with(key, kPddHeads)) key = "final_layer." + key.substr(kPddHeads.size());
    StackedHead stacked{};
    if (!stacked_head_of(key, stacked)) {
      out.mappings.push_back({i, std::move(key)});
      continue;
    }
    const std::string base = "final_layer." + std::string(stacked.head);
    out.mappings.push_back({i, base + ".linear." + std::string(stacked.suffix)});
    out.mappings.push_back({i, base + (stacked.suffix == "weight" ? ".heads" : ".head_biases")});
  }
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

std::span<const FileSpec> eros_files() noexcept { return kErosFiles; }

std::span<const FileSpec> fl2va_w4a8_files() noexcept { return kFl2vaW4a8Files; }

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

std::span<const ComponentSpec> fasth3_components() noexcept { return kFasth3Components; }

const ComponentSpec* find_fasth3_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kFasth3Components) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

std::span<const FileSpec> fasth3_omni_files() noexcept { return kFasth3Files; }

std::span<const FileSpec> fasth3_omni_w4a8_files() noexcept { return kFasth3W4a8Files; }

const KeyRule& fasth3_rule_for(Component c) {
  static const KeyRule pdd = KeyRule::function("H3_STRIP_WRAPPERS_PDD", &strip_wrappers_pdd);
  return c == Component::Transformer ? pdd : rule_for(c);
}

constexpr std::array<FileSpec, 4> kPh3Files{{
    {"transformer", "ph3_image/p-h3-image_w4a16.safetensors"},
    {"text_encoder", "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors"},
    {"video_vae", "ph3_image/p-h3-image_vae_int8_convrot.safetensors"},
    {"audio_vae", "MiniMax-H3-audio_vae_fp32.safetensors"},
}};

constexpr std::array<ComponentSpec, 6> kPh3Components{{
    {Component::Transformer, "transformer", "_strip_wrappers", true},
    {Component::VedaPredictor, "veda_predictor", "_strip_wrappers", false},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
    {Component::AudioVae, "audio_vae", "_load_audio_vae preprocess", true},
    {Component::LatentUpscaler, "latent_upscaler", "IDENTITY", false},
}};

// MiniMax-H3-Image: the stacked output head "final_layer.video_out.{weight,bias}" ([6*96, hidden]) is the PDD
// head stack the loader reads as "pdd_heads.video_out.*" (make_pdd_head splits head 0 as the base, the rest as
// deltas). The image model has no audio head. Every other key keeps its name (the file has no wrapper prefix).
MappedNames strip_wrappers_image_pdd(std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());
  for (std::uint32_t i = 0; i < names.size(); ++i) {
    std::string key = strip_wrappers_key(names[i]);
    if (starts_with(key, "final_layer.audio_out")) { ++out.skipped; continue; }
    if (key == "final_layer.video_out.weight") key = "pdd_heads.video_out.weight";
    else if (key == "final_layer.video_out.bias") key = "pdd_heads.video_out.bias";
    out.mappings.push_back({i, std::move(key)});
  }
  return out;
}

constexpr std::array<FileSpec, 3> kMinimaxH3ImageFiles{{
    {"transformer", "ph3_image_w4a4/minimax_h3_image_pruned_convrot_w4a4.safetensors"},
    {"text_encoder", "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors"},
    {"video_vae", "minimax_h3_image/minimax_h3_image_vae_fp16.safetensors"},
}};

constexpr std::array<ComponentSpec, 3> kMinimaxH3ImageComponents{{
    {Component::Transformer, "transformer", "_strip_wrappers (image PDD head rename)", true},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
}};

std::span<const FileSpec> minimax_h3_image_files() noexcept { return kMinimaxH3ImageFiles; }
std::span<const ComponentSpec> minimax_h3_image_components() noexcept { return kMinimaxH3ImageComponents; }

const ComponentSpec* find_minimax_h3_image_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kMinimaxH3ImageComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

std::span<const ComponentSpec> ref2va_components() noexcept { return kRef2vaComponents; }

const ComponentSpec* find_ref2va_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kRef2vaComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

const KeyRule& minimax_h3_image_rule_for(Component c) {
  static const KeyRule image_pdd = KeyRule::function("H3_STRIP_WRAPPERS_IMAGE_PDD", &strip_wrappers_image_pdd);
  return c == Component::Transformer ? image_pdd : rule_for(c);
}

// speedyrulz/minimax-h3-image-int8-w4a8-hybrid: the same MiniMax-H3-Image architecture as above, with a
// mixed-precision transformer (blocks 0-29 asym_w4a8_int8, blocks 30-49 and the rest int8_tensorwise ConvRot).
// The loader reads each weight's own quantization record, so the mix needs no new key rule: the image PDD head
// rename and the shared text encoder / fp16 image VAE are identical to minimax_h3_image.
constexpr std::array<FileSpec, 3> kMinimaxH3ImageHybridFiles{{
    {"transformer", "minimax_h3_image_hybrid/minimax_h3_image_pruned_int8_w4a8_hybrid.safetensors"},
    {"text_encoder", "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors"},
    {"video_vae", "minimax_h3_image/minimax_h3_image_vae_fp16.safetensors"},
}};

constexpr std::array<ComponentSpec, 3> kMinimaxH3ImageHybridComponents{{
    {Component::Transformer, "transformer", "_strip_wrappers (image PDD head rename)", true},
    {Component::TextEncoder, "text_encoder", "_strip_text_encoder_wrapper", true},
    {Component::VideoVae, "video_vae", "_load_video_vae preprocess", true},
}};

std::span<const FileSpec> minimax_h3_image_hybrid_files() noexcept { return kMinimaxH3ImageHybridFiles; }
std::span<const ComponentSpec> minimax_h3_image_hybrid_components() noexcept { return kMinimaxH3ImageHybridComponents; }

const ComponentSpec* find_minimax_h3_image_hybrid_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kMinimaxH3ImageHybridComponents) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

const KeyRule& minimax_h3_image_hybrid_rule_for(Component c) {
  static const KeyRule image_pdd = KeyRule::function("H3_STRIP_WRAPPERS_IMAGE_PDD", &strip_wrappers_image_pdd);
  return c == Component::Transformer ? image_pdd : rule_for(c);
}

std::span<const FileSpec> ph3_files() noexcept { return kPh3Files; }

std::span<const ComponentSpec> ph3_components() noexcept { return kPh3Components; }

const ComponentSpec* find_ph3_component(std::string_view id) noexcept {
  for (const ComponentSpec& c : kPh3Components) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

std::span<const FileSpec> ref2va_w4a8_files() noexcept { return kRef2vaW4a8Files; }

}  // namespace zethus::models::h3
