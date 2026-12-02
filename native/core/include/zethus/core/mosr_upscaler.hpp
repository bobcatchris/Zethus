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

  // The device half of a still upscale: decodes the picture (keeping alpha when non-opaque) and runs 4x MoSR on its
  // RGB. What comes back is the 4x RGB and what the host half needs beside it, nothing of the model, so a caller
  // releases the model and the context once this returns (Z-819: one stage's memory at a time).
  struct StillUpscaled {
    std::vector<std::uint8_t> big_rgb;  // (4 * height) x (4 * width), RGB8
    int width{0};                       // the source's dimensions
    int height{0};
    bool keep_alpha{false};             // a partially transparent source keeps its alpha channel
    std::vector<std::uint8_t> alpha;    // the source's alpha, [height, width]; read only when keep_alpha
  };

  Result<StillUpscaled> upscale_still(
      host::Context& ctx, std::span<const std::uint8_t> image_bytes,
      const std::function<bool()>& cancel = {}, const std::function<void(int, int)>& progress = {}) const;

  // Decodes an input picture (keeping alpha when non-opaque), runs 4x MoSR, Lanczos-resizes to
  // fit_scale(width, height, scale, kMosrMaxImageEdge), and encodes PNG bytes with Comment metadata:
  // upscale_still then mosr_encode_still, for a caller that keeps the model across both.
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

  // What the frame loop leaves for the encoder (mosr_encode_video): the raw upscaled stream and what the mux needs
  // to know about it, nothing of the model. The one object owns its scratch directory and removes it when it dies,
  // so the extracted frames are gone whether or not the encode runs.
  struct VideoFrames {
    VideoFrames() = default;
    VideoFrames(VideoFrames&& other) noexcept;
    VideoFrames(const VideoFrames&) = delete;
    VideoFrames& operator=(const VideoFrames&) = delete;
    ~VideoFrames();

    std::filesystem::path scratch_dir;  // the extracted input frames and frames.rgb24
    std::filesystem::path raw_path;
    int width{0};
    int height{0};
    int frames{0};
    double fps{0.0};
    double applied_scale{0.0};
    std::string codec;
    std::string credit;
  };

  // The device half of a video upscale: ffmpeg extracts the frames under `output_video`'s directory, each is
  // upscaled 4x with MoSR and Lanczos-resized to fit_scale(width, height, scale, kMosrMaxVideoEdge) (even dims for
  // h264), and the raw stream is written for mosr_encode_video. As with a still: once this returns, the model and
  // the context can go.
  Result<VideoFrames> upscale_video_frames(
      host::Context& ctx, const std::filesystem::path& input_video, const std::filesystem::path& output_video,
      const std::string& ffmpeg, double scale, double fps, const std::string& codec = "h264",
      const std::function<bool()>& cancel = {}, const std::function<void(int, int)>& progress = {}) const;

  // The two halves back to back: the frame loop, then the encode of `output_video` with H.264/ProRes + optional
  // audio stream preservation + credit tag, for a caller that keeps the model across both.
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

// The host half of a still upscale, with no model and no context: Lanczos-resizes `upscaled.big_rgb` to
// fit_scale(upscaled.width, upscaled.height, scale, kMosrMaxImageEdge), carries `upscaled.alpha` over when
// keep_alpha, and encodes PNG bytes with the Comment credit.
Result<MosrModel::StillOutcome> mosr_encode_still(const MosrModel::StillUpscaled& upscaled, double scale);

// The host half of a video upscale, with no model and no context: encodes `frames`' raw stream to `output_video`
// with H.264/ProRes (by frames.codec), the input's audio when it has any, and the credit tag. Takes the frames
// over: the scratch directory goes when the encode is done, whichever way it ends.
Result<MosrModel::VideoOutcome> mosr_encode_video(MosrModel::VideoFrames frames, const std::filesystem::path& input_video,
                                                  const std::filesystem::path& output_video, const std::string& ffmpeg,
                                                  const std::function<bool()>& cancel = {});

}  // namespace zethus::core::upscale
