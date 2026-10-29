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
//     PDD checkpoint, the AdaLN table a hybrid Ref2VA checkpoint adds. None of that is a name rule and none is
//     represented here; the transformer's PDD and Ref2VA branches are not ported because an FL2VA checkpoint
//     takes neither. A file that needs one cannot be mistaken for a supported one.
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

// Built once; the reference is valid for the life of the program.
const KeyRule& rule_for(Component c);

}  // namespace zethus::models::h3
