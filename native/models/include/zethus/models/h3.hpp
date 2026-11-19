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
//     (the packed sequence a job's reference inputs make) is not ported: the Ref2VA W4A8 family below runs a prompt
//     and first/last pictures and no reference inputs; its PDD branch is, for FastH3 Omni (the second family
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

// MiniMax H3 FL2VA with the 10Eros NVFP4-HQ transformer (engine family "h3_eros"): FL2VA's architecture and FL2VA's other five files, the
// transformer a ComfyUI NVFP4 export (E2M1 codes, E4M3 block scales, a tensor scale; its AdaLN is the curve table, grid 4097, rank 16, not
// the time embedder). The six component ids and their key rules are FL2VA's: only the transformer's file differs.
std::span<const FileSpec> eros_files() noexcept;

// MiniMax H3 FL2VA as its W4A8 export ships it (engine family "h3_fl2va_w4a8", minimax_h3_fl2va_pruned_w4a8_mixed.safetensors): FL2VA's architecture and
// FL2VA's other five files; the transformer's four big layers in every block are W4A8 (4-bit indices, E4M3 group scales, a codebook and row scales; the
// file's header names them in _quantization_metadata) and its AdaLN is the curve table, grid 1025, rank 8. The six component ids and their key rules are
// FL2VA's: only the transformer's file differs.
std::span<const FileSpec> fl2va_w4a8_files() noexcept;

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
// FastH3 Omni's W4A8 export (engine family "h3_fasth3_omni_w4a8", FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors): the same five files but for the
// transformer, whose four big layers per block are W4A8 and whose attention gate layer is int8; the 32 PDD heads, the curve table and the VSA contract are the
// int8 file's. Five files, in the order engine_bridge.py's FAMILY_SPECS["h3_fasth3_omni_w4a8"] lists them.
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

// MiniMax H3 Ref2VA, pruned, in its W4A8 export (engine family "h3_ref2va_w4a8", minimax_h3_ref2va_pruned_w4a8_mixed.safetensors): the reference-to-video-and-audio
// model of the same pruned architecture as FL2VA's (every tensor name of the FL2VA W4A8 file is in it, with the same shapes; what it adds is the per-layer
// `comfy_quant` record of every quantized layer, in place of the FL2VA file's `_quantization_metadata` header, and a token refiner that is int8 ConvRot where
// FL2VA's is bf16). The engine runs it for a prompt and a first and a last picture, as it runs FL2VA: the reference inputs (images, videos, audio clips) and
// the reference-only AdaLN table of a hybrid file are the transformer's Ref2VA branch, which is not ported (and which no request of the Studio can ask for: its
// job form has no reference slot). The file is a plain (not PDD, not VSA) one: the transformer is bound by `_strip_wrappers`, FL2VA's rule, and the attention is
// dense (the Veda predictor of this model is a separate file the engine does not carry, so the predictor is listed as not shipped, as FastH3's is).
// The six ids are the same as FL2VA's so one component table indexes both.
std::span<const ComponentSpec> ref2va_components() noexcept;
const ComponentSpec* find_ref2va_component(std::string_view id) noexcept;
// Five files, in the order engine_bridge.py's FAMILY_SPECS["h3_ref2va_w4a8"] lists them. Every component is bound by the very rule object FL2VA binds it with
// (rule_for): the two load the same names.
std::span<const FileSpec> ref2va_w4a8_files() noexcept;

}  // namespace zethus::models::h3
