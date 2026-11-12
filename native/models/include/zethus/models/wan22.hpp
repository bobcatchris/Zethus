// The Wan 2.2 Image2Video 14B family as the engine ships it: two diffusion-transformer experts (a high-noise
// model and a low-noise model the sampler switches to at a timestep boundary) and the UMT5-XXL text encoder,
// each a checkpoint file loaded into one component. The VAE is not part of this file set: the engine loads it
// separately (Wan2.1_VAE.safetensors), so the family table does not list it and a manifest does not pin it.
//
// The file names and component ids below are the same ones backend/app/engine/engine_bridge.py lists in
// FAMILY_SPECS["wan22"]; tools/ops/probe_manifest_agreement.py fails if the two ever drift apart.
//
// What the rules are, and what they leave to the loader:
//   * They are rules about NAMES. Every component here is bound by the identity rule: the checkpoint stores the
//     model's own parameter names. The quanto int8 weight-only quantization carries each linear's weight as a
//     pair "<name>._data" (int8 [out, in]) and "<name>._scale" (bf16 [out, 1]); those are the model's own names
//     too, so nothing is renamed. The per-output-channel dequantization (W[o, i] = scale[o] * data[o, i]) is a
//     loader concern, not a name rule, and is not represented here.
//   * The dual-stream schedule (the high/low expert switch at the timestep boundary, the two guidance scales)
//     and the 3D RoPE / text cross-attention of the forward pass belong to the pipeline, not to this table.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "zethus/models/key_rules.hpp"

namespace zethus::models::wan22 {

enum class Component : unsigned char {
  High,         // the high-noise diffusion transformer expert (quanto int8, weight-only)
  Low,          // the low-noise expert the sampler switches to at the timestep boundary
  TextEncoder,  // the UMT5-XXL encoder (quanto int8); its names are its own
};

struct ComponentSpec {
  Component component;
  std::string_view id;    // the FAMILY_SPECS key
  std::string_view rule;  // the reference behaviour this port follows, for reports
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
std::span<const FileSpec> files() noexcept;

// Built once; the reference is valid for the life of the program. Every component is the identity rule.
const KeyRule& rule_for(Component c);

}  // namespace zethus::models::wan22