// The Qwen3-VL vision tower of the MiniMax H3 text encoder in the core: what a first or last picture turns into when the language model is shown it.
//
// The engine (backend/engine/models/minimax_h3/text_encoder.py, MiniMaxH3TextEncoder.encode) shows the prompt encoder every conditioning picture as part of the prompt:
// the tokens `<Picture 1>: `, <|vision_start|>, one <|image_pad|> placeholder per visual token, <|vision_end|>, and then the prompt itself. The placeholders' rows are
// not the token table's: they are the tower's output for the picture, and three more maps of the tower's early features (the deep stack) are added to the language
// model's hidden states after its first three layers. This file is the tower and everything the engine does to a picture before it, and the layout it gives the
// prompt around it. The language model that reads them is h3_text.hpp.
//
// A picture, as the engine prepares it (`_visual_patches`, with the defaults the encoder calls it with):
//   * the picture is the conditioning frame the engine already holds, the job's size, [-1, 1] and then ((x + 1) * 0.5) clamped to [0, 1] (`_qwen_frames`);
//   * it is resized with bicubic antialiasing (torch's `F.interpolate(mode="bicubic", antialias=True)`, a = -0.5) to sides that are multiples of 32, each side
//     rounded to the nearest multiple (halves to the even one, as Python's `round`), and then, if that is over 16777216 pixels, scaled down, or under 65536,
//     scaled up (`picture_grid`); a picture whose sides already are what is wanted is not resampled (the filter at a scale of one is the identity);
//   * the two frames of a temporal patch are the picture twice; the values go to [-1, 1] and are cut into 16 x 16 patches, ordered by the 2 x 2 blocks the merger
//     joins (block row, block column, row in the block, column in the block), each patch as (channel, frame, row, column): 1536 values (`picture_patches`).
//
// The tower (`VisionEncoder`, from `Qwen3VLVisionModel.forward`):
//   x    = patch_embed(patches) + pos_embed interpolated to the grid     the patch embedding is a Conv3d with stride equal to its kernel: one product of the
//                                                                        1536 values of a patch with its weight, plus its bias (`interpolate_position_embeddings`:
//                                                                        a bilinear blend of the learned table's four neighbours, in the model's own type)
//   27 blocks:   x = x + proj(attention(LayerNorm(x)))                   LayerNorm with weight and bias, eps 1e-6; one fused qkv projection (with bias); 16 heads of
//                                                                        72 channels over all the picture's tokens (no mask); the 2D rotary embedding of the
//                                                                        patch's row and column on q and k, split-half form (`vision_rotary`); softmax scale 72^-0.5
//                x = x + fc2(gelu_tanh(fc1(LayerNorm(x))))
//   after blocks 8, 16 and 24 (the config's deepstack_visual_indexes): a deep-stack merger over x: the rows of a 2 x 2 block joined (4 * 1152 values), LayerNorm over
//   those, fc1, GELU (exact, erf), fc2 to the language model's width;
//   at the end the main merger: LayerNorm over each patch (1152), the rows of a 2 x 2 block joined, fc1, GELU, fc2.
// The result is `tokens = patches / 4` rows of the language model's width for the placeholders, and three such maps for the deep stack.
//
// Activations are F32 or BF16. In BF16 every operation rounds where the engine's bfloat16 operation does (the products, the sums, the norms, the activations); the
// LayerNorm and the exact GELU are formed on the host in float32 from the stream and rounded once, as the engine's kernels do (the ABI's row norm is RMS or none).
// Not thread safe. The context and the file must outlive the encoder.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3::vision {

// What the engine's `_visual_patches` and the released tower fix. A configuration that differs in any of them is Errc::Unsupported (the port does not implement it).
inline constexpr std::uint32_t kPatchSize = 16;
inline constexpr std::uint32_t kTemporalPatch = 2;
inline constexpr std::uint32_t kMergeSize = 2;
inline constexpr std::uint32_t kChannels = 3;
inline constexpr std::uint32_t kPatchValues = kChannels * kTemporalPatch * kPatchSize * kPatchSize;  // 1536
inline constexpr std::uint32_t kSizeFactor = kPatchSize * kMergeSize;                                  // 32: a picture's sides are multiples of it
inline constexpr std::uint64_t kMinPictureSamples = 65536;                                             // the engine's min_pixels for an image
inline constexpr std::uint64_t kMaxPictureSamples = 16777216;                                          // ... and its max_pixels
// The tokens the vision start/end markers and the placeholders have in the Qwen3-VL tokenizer's vocabulary.
inline constexpr std::int32_t kVisionStartToken = 151652;
inline constexpr std::int32_t kVisionEndToken = 151653;
inline constexpr std::int32_t kImagePadToken = 151655;

struct VisionDims {
  std::uint32_t depth{27};
  std::uint32_t hidden{1152};
  std::uint32_t heads{16};
  std::uint32_t ffn{4304};
  std::uint32_t out_hidden{5120};     // the language model's width (the engine sets vision_config.out_hidden_size to text_config.hidden_size)
  std::uint32_t positions{2304};      // the learned position table's rows: a square grid of 48 x 48
  std::vector<std::uint32_t> deepstack{8, 16, 24};
  float norm_eps{1e-6F};

  std::uint32_t head_dim() const noexcept { return heads == 0 ? 0 : hidden / heads; }
  std::uint32_t merged_width() const noexcept { return hidden * kMergeSize * kMergeSize; }  // 4608
  std::uint32_t grid_side() const noexcept;                                                    // 48
};

// The Qwen3-VL config.json ("vision_config"; `out_hidden_size` is taken from "text_config.hidden_size" when that is there, as the engine's load_h3_qwen_config does).
// Everything the port implements is read from it; a setting that would change the architecture and that it does not implement (a patch, temporal patch, merge or
// channel count other than the released tower's, an activation other than gelu_pytorch_tanh) is Errc::Unsupported, named; a field that is missing or of the wrong
// type is Errc::Corrupt.
Result<VisionDims> parse_vision_config(std::string_view config_json);
// The config file's dimensions with the number of blocks cut to what the checkpoint holds ("visual.blocks.<i>." for i = 0 .. depth - 1, none missing).
Result<VisionDims> read_vision_dims(const std::filesystem::path& config_json, const SafetensorsFile& file);

// ------------------------------------------------------------------------------------------------------------------------ the picture

struct PictureGrid {
  std::uint32_t height{0}, width{0};          // the picture
  std::uint32_t target_h{0}, target_w{0};     // what it is resized to (multiples of 32)
  std::uint32_t grid_h{0}, grid_w{0};         // patches (16 x 16 pixels)

  std::uint32_t patches() const noexcept { return grid_h * grid_w; }
  std::uint32_t merged_rows() const noexcept { return grid_h / kMergeSize; }
  std::uint32_t merged_cols() const noexcept { return grid_w / kMergeSize; }
  std::uint32_t tokens() const noexcept { return merged_rows() * merged_cols(); }  // the placeholders the picture takes in the prompt
};

// The size the engine resizes a picture of `height` x `width` to, and its patch grid. Errc::InvalidArgument for a side of 0 or a picture of more than 2^32 samples.
Result<PictureGrid> picture_grid(std::uint32_t height, std::uint32_t width);

// torch's antialiased bicubic resize of one float32 plane, [in_h, in_w] to [out_h, out_w] (the engine resizes each channel alone, the width first and then the height,
// in float32 with float32 weights): the same arithmetic, to within the last bit of the weights.
std::vector<float> resize_bicubic_aa(std::span<const float> plane, std::uint32_t in_h, std::uint32_t in_w, std::uint32_t out_h, std::uint32_t out_w);

// A picture from 8-bit RGB, [height, width, 3] row-major, as `_visual_patches` hands it to the tower: [patches, 1536] float32 in merge-block order. `grid`, when given,
// receives the sizes. Errc::InvalidArgument for a size that does not match the bytes.
Result<std::vector<float>> picture_patches(std::span<const std::uint8_t> rgb8, std::uint32_t height, std::uint32_t width, PictureGrid* grid = nullptr);
// The patches of planes already prepared: three channel planes [3, target_h, target_w] in [0, 1] (the picture after the resize, before the scaling to [-1, 1]).
std::vector<float> patchify_planes(std::span<const float> planes01, std::uint32_t grid_h, std::uint32_t grid_w);

// The learned position table ([positions, hidden], row-major) interpolated to a grid, one row per patch in merge-block order (`fast_pos_embed_interpolate`: the four
// neighbours of each patch blended with float32 weights). With BF16 activations the blend is done in bfloat16 as the engine's is (the weights, the products and every
// sum rounded); with F32 it is float32.
std::vector<float> interpolate_position_embeddings(std::span<const float> table, std::uint32_t side, std::uint32_t hidden, std::uint32_t grid_h, std::uint32_t grid_w,
                                                   DType activation);

// The 2D rotary angles' cosine and sine, [patches, head_dim / 2] each, in merge-block order: the first half of the pairs turn with the patch's row, the second with its
// column (`rot_pos_emb`, theta 10000, float32).
struct VisionRotary {
  std::vector<float> cos, sin;
};
VisionRotary vision_rotary(std::uint32_t grid_h, std::uint32_t grid_w, std::uint32_t head_dim);

// ------------------------------------------------------------------------------------------------------------------------ the prompt around it

// Where a picture's placeholders sit in the expanded prompt (the tokens after `<|image_pad|>` has been repeated `tokens()` times) and the shape of its merged grid.
struct VisualSpan {
  std::uint32_t start{0};
  std::uint32_t rows{0};
  std::uint32_t cols{0};

  std::uint32_t tokens() const noexcept { return rows * cols; }
};

// The three position axes of the language model's interleaved mrope, one value per token (`_mrope_positions`): text advances all three together; a picture's tokens
// share the first axis, take their row and column on the other two, and the text after it resumes after the picture's larger side. With no picture the three axes are
// the same count, which is the plain RoPE of one axis. The spans must be in order and must not overlap or run past `seq_len`.
std::array<std::vector<std::int64_t>, 3> mrope_positions(std::span<const VisualSpan> visuals, std::uint32_t seq_len);
// The token tags that ride with the states (1 for a text token; 0 for the placeholders and the two markers around each picture).
std::vector<std::uint8_t> token_tags(std::span<const VisualSpan> visuals, std::uint32_t seq_len);

// ------------------------------------------------------------------------------------------------------------------------ the tower

struct VisionResult {
  std::vector<float> merged;                  // [tokens, out_hidden] float32 (the activation type's values)
  std::vector<std::vector<float>> deepstack;  // one [tokens, out_hidden] per deepstack index, in block order
  std::uint32_t tokens{0};
  double seconds{0.0};                        // wall time of the run
  double host_seconds{0.0};                   // of which: the host's share (the norms, the exact GELU, the tables)
  // With capture: "embed" (the stream after the patch and position embedding), "block<i>" for the first and last block, "merged", "deepstack<k>", each [rows, width] float32.
  std::vector<ltx25::BlockStage> stages;
};

class VisionEncoder {
 public:
  // Checks the dimensions and the activation (F32 or BF16) and reads the whole tower from `weights` onto the device (about a gigabyte in BF16). `weights` must outlive
  // the encoder; the keys are the checkpoint's own ("visual.patch_embed.proj.weight", "visual.blocks.<i>.attn.qkv.weight", ...).
  static Result<VisionEncoder> create(host::Context& context, const VisionDims& dims, DType activation, const SafetensorsFile& weights, ltx25::BlockOptions options = {});

  VisionEncoder(VisionEncoder&&) noexcept;
  VisionEncoder& operator=(VisionEncoder&&) noexcept;
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;
  ~VisionEncoder();

  const VisionDims& dims() const noexcept;
  DType activation() const noexcept;

  // `patches`: [grid_h * grid_w, 1536] float32 in merge-block order (picture_patches). grid_h and grid_w must be multiples of 2. `cancelled` is asked before every block; true
  // stops the run with Errc::Cancelled. With `capture` the stages come back.
  Result<VisionResult> run(std::span<const float> patches, std::uint32_t grid_h, std::uint32_t grid_w, const std::function<bool()>& cancelled = {}, bool capture = false);

  // Gives the device memory back (the tower's weights and the scratch); the encoder cannot run again.
  Status release();

 private:
  struct Impl;
  explicit VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::h3::vision
