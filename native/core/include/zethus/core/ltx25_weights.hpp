// The weights of one LTX 2.5 video-stream transformer block, as the native core reads them, and the
// ConvRot rules the quantized ones follow.
//
// A quantized linear layer in the distilled checkpoint is stored as four tensors:
//
//   <name>.weight        I8   [out, in]   the quantized matrix
//   <name>.weight_scale  F32  [out, 1]    one scale per output row
//   <name>.comfy_quant   U8   [n]         JSON: {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
//   <name>.bias          BF16 [out]       optional
//
// and means  y = rotate(x) * (weight * scale)^T + bias,  where rotate multiplies every consecutive group of
// `convrot_groupsize` input features by the orthonormal regular Hadamard matrix of that size. A layer that
// is stored in a float type has no scale, no JSON and no rotation. Anything else is refused by name: the
// loader never guesses at a layout it was not written for.
//
// Weights reach the block runner through a BlockWeightSource, one layer at a time, so a block never holds
// its weights twice: the source decodes a layer to float32, the runner converts and uploads it, the host
// copy is dropped. The checkpoint source reads the file through the bounded safetensors reader; tests
// supply their own source.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The shape of one block. The defaults are the 22B model's video stream.
struct BlockDims {
  std::uint32_t dim{4096};          // width of the video stream
  std::uint32_t heads{32};
  std::uint32_t head_dim{128};
  std::uint32_t ff_dim{16384};      // width of the feed-forward's hidden layer
  std::uint32_t context_dim{4096};  // width of the text context
  float norm_eps{1e-6F};

  // Width of the attention projections: every head side by side.
  std::uint32_t inner() const noexcept { return heads * head_dim; }
};

// One linear layer decoded to float32, row-major [out_features, in_features].
struct LinearWeights {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};  // ConvRot group size; 0 means the layer takes its input as it is
  std::vector<float> weight;
  std::vector<float> bias;          // empty when the layer has none
};

enum class LinearSlot : std::uint8_t {
  Attn1Q,
  Attn1K,
  Attn1V,
  Attn1Out,
  Attn1Gate,
  Attn2Q,
  Attn2K,
  Attn2V,
  Attn2Out,
  Attn2Gate,
  FfIn,
  FfOut,
};
inline constexpr std::size_t kLinearSlotCount = 12;

enum class VectorSlot : std::uint8_t {
  Attn1QNorm,
  Attn1KNorm,
  Attn2QNorm,
  Attn2KNorm,
  ScaleShiftTable,        // [9, dim]
  PromptScaleShiftTable,  // [2, dim]
};
inline constexpr std::size_t kVectorSlotCount = 6;

// The layer's name inside a block ("attn1.to_q", "ff.net.0.proj", ...), which is the checkpoint's key stem.
const char* linear_slot_name(LinearSlot slot) noexcept;
// The vector's full key inside a block ("attn1.q_norm.weight", "scale_shift_table", ...).
const char* vector_slot_name(VectorSlot slot) noexcept;

class BlockWeightSource {
 public:
  virtual ~BlockWeightSource() = default;
  virtual Result<LinearWeights> linear(LinearSlot slot) = 0;
  virtual Result<std::vector<float>> vector(VectorSlot slot) = 0;
};

// ---------------------------------------------------------------------------------------------- ConvRot

struct ConvRotConfig {
  std::uint32_t group_size{0};
};

// Reads the JSON stored beside a quantized weight. Only the layout this port implements is accepted:
// format "int8_tensorwise" with "convrot" true. "convrot_groupsize" defaults to 256 when absent and must
// be a power of four from 4 to 1024. Anything else is Errc::Unsupported (a valid file this loader does not
// read) or Errc::Corrupt (JSON that is not what it claims to be); the message names the field.
Result<ConvRotConfig> parse_convrot_config(std::string_view json_text);

// The orthonormal regular Hadamard matrix of a ConvRot group: the Kronecker power of
//   [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
// scaled by group^(-1/2), row-major [group, group]. The scale is an exact power of two, so every entry is
// exactly +/- 2^-n and the matrix is the same in every float type. group must be a power of four, 4 to 1024.
Result<std::vector<float>> regular_hadamard(std::uint32_t group_size);

// ---------------------------------------------------------------------------------- the checkpoint source

// A linear layer or a vector of the checkpoint by its key, wherever it sits. `stem` is the layer's key without the tensor kind:
// the weight is "<stem>.weight", with "<stem>.weight_scale", "<stem>.comfy_quant" and "<stem>.bias" beside it when present.
// The rules are the block source's: an int8 ConvRot layer is decoded, a float layer is read as it is, anything else is refused
// by name. `file` must outlive the call only.
Result<LinearWeights> read_linear(const SafetensorsFile& file, const std::string& stem);
Result<std::vector<float>> read_vector(const SafetensorsFile& file, const std::string& key);

// Reads one block of the distilled transformer checkpoint ("model.diffusion_model.transformer_blocks.<i>.").
// `file` must outlive the source.
class CheckpointBlockSource final : public BlockWeightSource {
 public:
  CheckpointBlockSource(const SafetensorsFile& file, std::uint32_t block_index);
  // Another key prefix, for a file that names its tensors differently.
  CheckpointBlockSource(const SafetensorsFile& file, std::string key_prefix);

  const std::string& key_prefix() const noexcept { return prefix_; }

  Result<LinearWeights> linear(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
};

}  // namespace zethus::ltx25
