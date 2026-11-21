// Qwen3-VL unified vision-language runner for native pipelines (4B, 8B, 32B).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::qwen_vl {

enum class Qwen3VLVariant : std::uint8_t {
  Qwen3VL_4B,   // Krea2 (hidden 2560, intermediate 9728, 36 layers, 32 heads, 8 kv heads)
  Qwen3VL_8B,   // Qwen Image 2.1 (hidden 4096, intermediate 12288, 36 layers, 32 heads, 8 kv heads)
  Qwen3VL_32B,  // MiniMax H3 (hidden 5120, intermediate 25600, 50 layers for H3, 64 heads, 8 kv heads, NVFP4 AWQ)
};

struct Qwen3VLConfig {
  Qwen3VLVariant variant{Qwen3VLVariant::Qwen3VL_4B};
  std::uint32_t vocab_size{151936};
  std::uint32_t hidden_size{2560};
  std::uint32_t intermediate_size{9728};
  std::uint32_t num_layers{36};
  std::uint32_t num_heads{32};
  std::uint32_t num_kv_heads{8};
  std::uint32_t head_dim{128};
  float rms_norm_eps{1e-6f};
  double rope_theta{5000000.0};
  std::vector<std::uint32_t> mrope_sections{24, 20, 20};  // sum = 64 = head_dim / 2

  // Vision encoder parameters
  std::uint32_t patch_size{16};
  std::uint32_t spatial_merge_size{2};
  std::uint32_t temporal_patch_size{2};
  std::uint32_t vision_hidden_size{1152};
  std::uint32_t vision_intermediate_size{4304};
  std::uint32_t vision_num_layers{27};
  std::uint32_t vision_num_heads{16};

  static Qwen3VLConfig for_variant(Qwen3VLVariant v) {
    Qwen3VLConfig cfg;
    cfg.variant = v;
    switch (v) {
      case Qwen3VLVariant::Qwen3VL_4B:
        cfg.hidden_size = 2560;
        cfg.intermediate_size = 9728;
        cfg.num_layers = 36;
        cfg.num_heads = 32;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.vision_hidden_size = 1024;
        cfg.vision_intermediate_size = 4096;
        cfg.vision_num_layers = 24;
        cfg.vision_num_heads = 16;
        break;
      case Qwen3VLVariant::Qwen3VL_8B:
        cfg.hidden_size = 4096;
        cfg.intermediate_size = 12288;
        cfg.num_layers = 36;
        cfg.num_heads = 32;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.vision_hidden_size = 1152;
        cfg.vision_intermediate_size = 4304;
        cfg.vision_num_layers = 27;
        cfg.vision_num_heads = 16;
        break;
      case Qwen3VLVariant::Qwen3VL_32B:
        cfg.hidden_size = 5120;
        cfg.intermediate_size = 25600;
        cfg.num_layers = 50;  // MiniMax H3 truncates from 64 to 50 layers
        cfg.num_heads = 64;
        cfg.num_kv_heads = 8;
        cfg.head_dim = 128;
        cfg.vision_hidden_size = 1152;
        cfg.vision_intermediate_size = 4304;
        cfg.vision_num_layers = 27;
        cfg.vision_num_heads = 16;
        break;
    }
    return cfg;
  }
};

struct Qwen3VLOutput {
  std::vector<float> hidden_states;  // [tokens, hidden_size] in row-major order
  std::vector<std::uint8_t> tags;    // 0: video, 1: text, 2: audio (H3 convention)
  std::uint32_t num_tokens{0};
  std::uint32_t hidden_size{0};
  // Optional mid-layer states for Krea 2: [tokens, mid_layers, hidden_size] row-major, the state
  // after each requested (0-indexed) layer in the order requested, before the final RMSNorm.
  // Empty unless the caller passed capture_layers to encode().
  std::vector<float> mid_states;
  std::uint32_t mid_layers{0};
};

using CancelFn = std::function<bool()>;
using ProgressCallback = std::function<void(std::uint32_t step, std::uint32_t total, std::string_view stage)>;

class Qwen3VLRunner {
 public:
  static Result<std::unique_ptr<Qwen3VLRunner>> load(
      host::Context& context,
      const std::filesystem::path& checkpoint_path,
      Qwen3VLConfig config = {},
      const CancelFn& cancel = {});

  virtual ~Qwen3VLRunner() = default;

  virtual const Qwen3VLConfig& config() const noexcept = 0;

  virtual Result<Qwen3VLOutput> encode(
      std::span<const std::int64_t> input_ids,
      std::span<const float> image_patches = {},
      std::uint32_t image_grid_thw_t = 0,
      std::uint32_t image_grid_thw_h = 0,
      std::uint32_t image_grid_thw_w = 0,
      const CancelFn& cancel = {},
      std::span<const std::uint32_t> capture_layers = {}) = 0;
};

// MRoPE 3D positional rotary embedding computation helper
void compute_mrope_cos_sin(
    std::uint32_t pos_t,
    std::uint32_t pos_h,
    std::uint32_t pos_w,
    const std::vector<std::uint32_t>& mrope_sections,
    std::uint32_t head_dim,
    double rope_theta,
    std::span<float> out_cos,
    std::span<float> out_sin);

}  // namespace zethus::core::qwen_vl
