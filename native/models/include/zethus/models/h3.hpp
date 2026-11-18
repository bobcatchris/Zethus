// The MiniMax H3 FL2VA family as the engine ships it: six checkpoint files, each loaded into one component,
// each with the key rule the reference loader applies to it (backend/engine/models/minimax_h3/minimax_h3_main.py:
// the preprocessing every _load_* hands to the memory manager).
//
// The file names and component ids below are the same ones backend/app/engine/engine_bridge.py lists in
// FAMILY_SPECS["h3_fl2va"]; tools/ops/probe_manifest_agreement.py fails if the two ever drift apart.
//
// What the rules are, and what they leave to the loader:
//   * They are rules about NAMES. The reference also changes tensor values and layout while it loads: the video
//     VAE's q/k/v row grouping, the fused-projection splits the memory manager applies, the stacked heads of a
//     PDD checkpoint (the subtraction that makes heads 1.. relative to head 0), the AdaLN table a hybrid Ref2VA
//     checkpoint adds. None of that is a name rule and none is represented here. The transformer's Ref2VA branch
//     is not ported because neither family takes it; its PDD branch is, for FastH3 Omni (the second family
//     below), as the names it produces. A file that needs a branch that is not ported cannot be mistaken for a
//     supported one.
//   * The rules are ports of the reference's functions, kept equivalent for every name: native/tests/oracle/
//     h3_oracle.py extracts those functions from the reference source and cross-checks every real file.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "zethus/models/key_rules.hpp"

namespace zethus::models::h3 {

enum class Component : unsigned char {
  Transformer,    // the FL2VA diffusion transformer (int8 ConvRot)
  VedaPredictor,  // the Veda sparse-attention predictor heads; the reference loads them into the transformer
  TextEncoder,    // the Qwen3-VL language model and vision tower (NVFP4 AWQ); its names are its own after the root
  VideoVae,
  AudioVae,
  LatentUpscaler,  // runs between the reference's two phases; the engine's default for this family (one phase) never calls it
};

struct ComponentSpec {
  Component component;
  std::string_view id;    // the FAMILY_SPECS key
  std::string_view rule;  // the reference function this port follows, for reports
  bool shipped;           // the family has a file for it
};

std::span<const ComponentSpec> components() noexcept;
const ComponentSpec* find_component(std::string_view id) noexcept;
const ComponentSpec& spec_of(Component c) noexcept;

// Where a component's file lives, relative to the checkpoint root (ckpts/). The engine finds files by name, so
// only the final path element is contractual; the directory is where they sit today.
struct FileSpec {
  std::string_view id;
  std::string_view path;
};
std::span<const FileSpec> fl2va_files() noexcept;
std::span<const FileSpec> eros_files() noexcept;

// Built once; the reference is valid for the life of the program.
const KeyRule& rule_for(Component c);

// MiniMax H3 FastH3 Omni (engine family "h3_fasth3_omni"): the 8-step VSA student of the same architecture. Its
// files are FL2VA's but for the transformer, and it ships no Veda predictor (VSA selects its tiles from the
// attention's own pooled scores, so a predictor lookup would be a wrong-model load; engine_bridge.py says so beside
// the family's file list). The checkpoint is a PDD one: the reference loads it through `_strip_wrappers` with
// pdd=True, which drops the dense output heads, renames "pdd_heads." under "final_layer.", and turns each stacked
// head tensor [steps, out, in] into the base projection (head 0) and the other heads relative to it. As with the
// FL2VA rules, only the NAMES are ported here; the subtraction is the loader's.
//
// The six ids are the same as FL2VA's so one component table indexes both; the predictor is listed as not shipped.
std::span<const ComponentSpec> fasth3_components() noexcept;
const ComponentSpec* find_fasth3_component(std::string_view id) noexcept;
// Five files, in the order engine_bridge.py's FAMILY_SPECS["h3_fasth3_omni"] lists them.
std::span<const FileSpec> fasth3_omni_files() noexcept;
// The W4A8 export of FastH3 Omni: the same five files with the W4A8 transformer in place of the int8 one.
std::span<const FileSpec> fasth3_omni_w4a8_files() noexcept;
// The transformer's rule is the PDD one ("H3_STRIP_WRAPPERS_PDD"); every other component is bound by the very
// rule object FL2VA binds it with, because the two families load the same files.
const KeyRule& fasth3_rule_for(Component c);

std::span<const FileSpec> ph3_files() noexcept;
std::span<const ComponentSpec> ph3_components() noexcept;
const ComponentSpec* find_ph3_component(std::string_view id) noexcept;

// MiniMax-H3-Image (Comfy-Org / PotatoForge W4A4): the image-only H3 DiT with six PDD heads, the P-H3 4B text
// encoder, and the 2D-rope image VAE. The transformer rule renames the stacked output head to the PDD loader's name.
std::span<const FileSpec> minimax_h3_image_files() noexcept;
std::span<const ComponentSpec> minimax_h3_image_components() noexcept;
const ComponentSpec* find_minimax_h3_image_component(std::string_view id) noexcept;
const KeyRule& minimax_h3_image_rule_for(Component c);

std::span<const FileSpec> minimax_h3_image_hybrid_files() noexcept;
std::span<const ComponentSpec> minimax_h3_image_hybrid_components() noexcept;
const ComponentSpec* find_minimax_h3_image_hybrid_component(std::string_view id) noexcept;
const KeyRule& minimax_h3_image_hybrid_rule_for(Component c);

}  // namespace zethus::models::h3
