// Native fast 4x super-resolution (4xNomos2_hq_mosr): 24-block gated convolution network.
// Runs convolutions, LayerNorm, Add, and DepthToSpace on the backend context; Mish and gate
// products execute across host threads per tile so peak VRAM stays tiny (~0.4 GB/tile)
// with zero shared GPU memory spill and strict tile-boundary cancellation.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::upscale {

inline constexpr int kMosrScale = 4;
inline constexpr std::uint32_t kMosrDim = 64;
inline constexpr std::uint32_t kMosrBlocks = 24;
inline constexpr std::uint32_t kMosrKernel = 7;
inline constexpr std::uint32_t kMosrHidden = 96;  // int(1.5 * 64)
inline constexpr int kMosrMaxImageEdge = 8192;
inline constexpr int kMosrMaxVideoEdge = 4096;
inline constexpr int kMosrTile = 640;
inline constexpr int kMosrMargin = 32;

inline constexpr const char* kMosrWeightsFile = "4xNomos2_hq_mosr.safetensors";

struct TileSpan {
  int start{0};
  int end{0};
  int keep_start{0};
  int keep_end{0};
};

struct Size2D {
  int width{0};
  int height{0};
};

// Cuts one axis of `length` input pixels into overlapping tiles (`tile`, `margin`).
Result<std::vector<TileSpan>> mosr_tile_spans(int length, int tile = kMosrTile, int margin = kMosrMargin);

// Number of tiles covered for a `width` x `height` image.
Result<int> mosr_tile_count(int width, int height, int tile = kMosrTile, int margin = kMosrMargin);

// Output dimensions for `scale` held to `limit` px on the longest edge (matches backend/app/engine/mosr.py).
Result<Size2D> mosr_fit_scale(int width, int height, double scale, int limit = kMosrMaxImageEdge);

// Attribution metadata string embedded in upscaled outputs.
std::string mosr_credit(double scale);

// Injects a PNG tEXt metadata chunk (Comment) cleanly before IEND when valid PNG bytes are provided.
Result<std::vector<std::uint8_t>> inject_png_comment(std::span<const std::uint8_t> png, std::string_view comment);

class MosrModel {
 public:
  struct ConvLayer {
    std::uint32_t in_ch{0};
    std::uint32_t out_ch{0};
    std::uint32_t kh{0};
    std::uint32_t kw{0};
    std::uint32_t groups{1};
    std::optional<host::Buffer> weight;
    std::optional<host::Buffer> bias;
  };

  struct GatedBlock {
    std::vector<float> norm_w;
    std::vector<float> norm_b;
    std::optional<ConvLayer> fc1_gt;  // dim -> (hidden + (hidden - dim)) = 128 channels (gate[96] + through[32])
    std::optional<ConvLayer> fc1_c;   // dim -> dim = 64 channels fed straight into depthwise conv on device
    std::optional<ConvLayer> conv;    // dim -> dim, 7x7 depthwise (groups = dim)
    std::optional<ConvLayer> fc2;     // hidden (96) -> dim (64), 3x3
  };

  static Result<MosrModel> load(host::Context& ctx, const std::filesystem::path& weights_path);

  // Upscales an interleaved RGB8 buffer (`height` * `width` * 3 bytes) 4x on `ctx`.
  Result<std::vector<std::uint8_t>> upscale_rgb(
      host::Context& ctx, std::span<const std::uint8_t> rgb, int width, int height, int tile = kMosrTile,
      int margin = kMosrMargin, const std::function<bool()>& cancel = {},
      const std::function<void(int, int)>& progress = {}) const;

  // Decodes an input picture (keeping alpha when non-opaque), runs 4x MoSR, Lanczos-resizes to
  // fit_scale(width, height, scale, kMosrMaxImageEdge), and encodes PNG bytes with Comment metadata.
  struct StillOutcome {
    std::vector<std::uint8_t> png_bytes;
    int width{0};
    int height{0};
    double applied_scale{0.0};
    std::string credit;
  };

  Result<StillOutcome> upscale_still_bytes(
      host::Context& ctx, std::span<const std::uint8_t> image_bytes, double scale,
      const std::function<bool()>& cancel = {}, const std::function<void(int, int)>& progress = {}) const;

  // Decodes video frames from `input_video` using `ffmpeg`, upscales each frame 4x with MoSR,
  // Lanczos-resizes to fit_scale(width, height, scale, kMosrMaxVideoEdge) (even dims for h264),
  // and encodes `output_video` with H.264/ProRes + optional audio stream preservation + credit tag.
  struct VideoOutcome {
    std::filesystem::path output_file;
    int width{0};
    int height{0};
    int frames{0};
    double fps{0.0};
    double applied_scale{0.0};
    std::string codec;
    std::uint64_t file_size_bytes{0};
    std::string credit;
  };

  Result<VideoOutcome> upscale_video_file(
      host::Context& ctx, const std::filesystem::path& input_video, const std::filesystem::path& output_video,
      const std::string& ffmpeg, double scale, double fps, const std::string& codec = "h264",
      const std::function<bool()>& cancel = {}, const std::function<void(int, int)>& progress = {}) const;

 private:
  MosrModel() = default;

  Result<std::vector<float>> run_tile(host::Context& ctx, std::span<const float> x_rgb, int th, int tw) const;

  std::optional<ConvLayer> stem_;
  std::vector<GatedBlock> blocks_;
  std::optional<ConvLayer> tail_25_;
  std::optional<ConvLayer> tail_27_;
  std::optional<ConvLayer> tail_29_;
  std::optional<ConvLayer> shortcut_0_;
  std::optional<ConvLayer> shortcut_2_;
  std::optional<ConvLayer> shortcut_11_;
  std::optional<ConvLayer> upsampler_;
};

}  // namespace zethus::core::upscale
