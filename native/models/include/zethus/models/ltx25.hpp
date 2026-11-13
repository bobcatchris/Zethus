// The LTX 2.5 Distilled family as the engine ships it: ten checkpoint files (nine under
// ckpts/ltx_video/, the text encoder under ckpts/encoders/), each loaded into one component, each with
// the key rule the reference loader applies to it (backend/engine/models/ltx2/ltx2.py, _init_models).
//
// The file names and component ids below are the same ones backend/app/engine/engine_bridge.py
// lists in FAMILY_SPECS; a native test fails if the two ever drift apart.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "zethus/models/key_rules.hpp"

namespace zethus::models::ltx25 {

enum class Component : unsigned char {
  Transformer,
  VideoVae,
  AudioVae,
  Vocoder,
  TextProjection,
  VideoConnector,
  AudioConnector,
  TextConnector,  // the combined connector file; not part of the distilled file set
  SpatialUpscaler,
  TemporalUpscaler,
  TextEncoder,  // the language model whose hidden states feed the text projection; its names are its own
};

struct ComponentSpec {
  Component component;
  std::string_view id;    // the FAMILY_SPECS key
  std::string_view rule;  // the reference rule-set this port follows, for reports
  bool shipped;           // the distilled family has a file for it
};

std::span<const ComponentSpec> components() noexcept;
const ComponentSpec* find_component(std::string_view id) noexcept;
const ComponentSpec& spec_of(Component c) noexcept;

// Where a component's file lives, relative to the checkpoint root (ckpts/). The engine finds files by
// name, so only the final path element is contractual; the directory is where they sit today.
struct FileSpec {
  std::string_view id;
  std::string_view path;
};
std::span<const FileSpec> distilled_files() noexcept;

// The LTX 2.5 uncensored family: the same companion files as the distilled set, with the transformer
// carried by one GGUF file (Q6_K) instead of the int8 ConvRot safetensors. The GGUF names are the
// model's own (no prefix map is applied and nothing is renamed), and the file's embedded
// video/audio embeddings connector tensors are not bound: the family loads the separate connector
// files, as the reference recipe does.
std::span<const FileSpec> uncensored_files() noexcept;

// LTX 2.3 and sulphur components and file sets
std::span<const ComponentSpec> ltx23_components() noexcept;
std::span<const FileSpec> ltx23_distilled_files() noexcept;
std::span<const FileSpec> ltx23_uncensored_files() noexcept;
std::span<const FileSpec> sulphur_files() noexcept;

// Built once; the reference is valid for the life of the program.
const KeyRule& rule_for(Component c);
// The GGUF transformer's key rule: identity. It exists so a manifest can name the binding the
// loader applies (every tensor under its own name, the embedded connectors skipped).
const KeyRule& gguf_transformer_rule();

}  // namespace zethus::models::ltx25
