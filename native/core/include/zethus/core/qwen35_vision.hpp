// Qwen3.5-9B vision tower (the Prompt+ enhancer's eyes), native device-resident.
//
// The checkpoint is Qwen3.5-9B-vision_bf16.safetensors beside the enhancer GGUF: a 27-block
// ViT (hidden 1152, patch 16x16x2 temporal, spatial merge 2) whose patch merger projects to
// the text model's 4096. This mirrors backend/engine/shared/prompt_enhancer/qwen3_5/
// modeling_qwen3_5.py's Qwen3_5VisionModel forward exactly (bilinear-interpolated learned
// position embeddings, 2D rotary on (row, col), per-image full attention, post-norm none on
// the merger input), driven on the device through GEMM/ROW_NORM/GELU_TANH ops - no torch, no
// worker. The output rows are the embeddings the text decoder consumes at the <|image_pad|>
// positions of the chat sequence.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::qwen35_vision {

// One start picture in the processor's normalized space: interleaved RGB in [-1, 1] at the
// smart-resized pixel size (both sides multiples of 32 = patch 16 x merge 2).
struct VisionInput {
  std::vector<float> rgb;  // [height * width, 3]
  std::uint32_t height{0};
  std::uint32_t width{0};
};

class VisionTower {
 public:
  // Loads every `model.visual.*` tensor from the vision checkpoint beside `checkpoint_dir`
  // (Qwen3.5-9B-vision_bf16.safetensors). Refuses by name on a missing/misshapen tensor.
  static Result<VisionTower> create(host::Context& context, const std::filesystem::path& checkpoint_dir);
  ~VisionTower();
  VisionTower(VisionTower&&) noexcept;
  VisionTower& operator=(VisionTower&&) noexcept;

  // Encodes one picture: returns the merger output [merged_tokens, 4096] with
  // merged_tokens = (height/32) * (width/32), in row-major merged-block order - the order
  // the chat sequence's image_pad placeholders are filled in.
  Result<std::vector<float>> encode(const VisionInput& image) const;

  std::uint32_t out_hidden() const noexcept { return 4096; }

 private:
  struct Impl;
  explicit VisionTower(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The Qwen2-VL smart resize (transformers image_processing_qwen2_vl.smart_resize with
// factor = patch*merge = 32, min_pixels 56*56, max_pixels 14*14*4*1280 adjusted for the
// 16px patch: the enhancer loads the fast processor from video_preprocessor_config.json,
// whose size bounds ride longest_edge/shortest_edge; the caption path additionally caps the
// longest edge at 1024 before the processor, which is the bound that matters here).
// Returns the (height, width) the picture is resized to, both multiples of 32.
struct SmartSize {
  std::uint32_t height{0};
  std::uint32_t width{0};
};
SmartSize smart_resize(std::uint32_t height, std::uint32_t width);

}  // namespace zethus::core::qwen35_vision
