// The weights of one LTX 2.5 transformer block (the video stream's or the audio stream's), as the native core reads them, and
// the ConvRot rules the quantized ones follow.
//
// A quantized linear layer in the distilled checkpoint is stored as four tensors:
//
//   <name>.weight        I8   [out, in]   the quantized matrix
//   <name>.weight_scale  F32  [out, 1]    one scale per output row
//   <name>.comfy_quant   U8   [n]         JSON: {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
//   <name>.bias          BF16 [out]       optional
//
// and means  y = rotate(x) * (weight * scale)^T + bias,  where rotate multiplies every consecutive group of
// `convrot_groupsize` input features by the orthonormal regular Hadamard matrix of that size.
//
// An FP8 (W8A16) linear layer in the sulphur / dev checkpoint is stored as four tensors:
//
//   <name>.weight        F8_E4M3 [out, in]  the quantized matrix (or F8_E5M2)
//   <name>.weight_scale  F32     []         one per-tensor scale
//   <name>.comfy_quant   U8      [n]        JSON: {"format": "float8_e4m3fn"} (or "float8_e5m2")
//   <name>.bias          BF16    [out]      optional
//
// and means  y = x * (weight * scale)^T + bias,  with no rotation: each weight is float32(fp8) * float32(scale),
// rounded once to the storage type, exactly the product the engine's Triton W8A16 kernel forms in registers.
// A layer that is stored in a float type has no scale, no JSON and no rotation. Anything else is refused by name: the
// loader never guesses at a layout it was not written for.
//
// Weights reach the block runner through a BlockWeightSource, one layer at a time, so a block never holds
// its weights twice: the source decodes a layer to float32, the runner converts and uploads it, the host
// copy is dropped. The checkpoint source reads the file through the bounded safetensors reader; tests
// supply their own source.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/formats/gguf.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/prefault.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The two streams of the audio/video checkpoint. Both are made of the same kind of block; the audio stream's tensors carry the
// video stream's names with "audio_" in front of the module ("audio_attn1.to_q", "audio_ff.net.0.proj",
// "audio_scale_shift_table", and at the model level "audio_patchify_proj", "audio_adaln_single", "audio_proj_out").
enum class Stream : std::uint8_t { Video, Audio };

// "video" or "audio", for messages.
const char* stream_name(Stream stream) noexcept;
// What a stream's tensor names carry in front of the module name: "" for the video stream, "audio_" for the audio stream.
const char* stream_prefix(Stream stream) noexcept;

// The shape of one block. The defaults are the 22B model's video stream; the audio stream's are width 2048, 32 heads of 64, a
// feed-forward of 8192 and a text context of 2048 (audio_block_dims()).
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

// The 22B model's blocks, per stream.
inline BlockDims video_block_dims() noexcept { return BlockDims{}; }
inline BlockDims audio_block_dims() noexcept {
  BlockDims d;
  d.dim = 2048;
  d.heads = 32;
  d.head_dim = 64;
  d.ff_dim = 8192;
  d.context_dim = 2048;
  return d;
}

// One linear layer decoded to float32, row-major [out_features, in_features].
struct LinearWeights {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};  // ConvRot group size; 0 means the layer takes its input as it is
  std::vector<float> weight;
  std::vector<float> bias;          // empty when the layer has none
};

// One linear layer already stored in the type the device will hold it in (F32, BF16 or F16): the values LinearWeights carries,
// rounded to `storage` once (to nearest even), row-major [out_features, in_features]. The weight bytes are written exactly once and
// never cleared first: a block is 0.4 GB of int8, and clearing 1.8 GB of float32 that the decode then overwrites, and converting it in
// a second pass, was most of the time a forward spent staging a block (the decode ran on one core).
struct EncodedLinear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};  // ConvRot group size; 0 means the layer takes its input as it is
  DType storage{DType::F32};
  std::uint64_t weight_bytes{0};
  std::unique_ptr<std::byte[]> weight;
  // Instead of `weight`: the bytes where the checkpoint keeps them (a view into the memory-mapped file), for a float layer the file stores in
  // the very type the device will hold it in. There is nothing to convert and nothing to copy: the 1.5 GB of a text projection layer go to the
  // card from the mapping. Valid while the file's mapping is; like QuantizedLinear::q it must not outlive the file it was read from.
  std::span<const std::byte> mapped;
  std::vector<float> bias;          // float32; empty when the layer has none

  std::span<const std::byte> weight_data() const noexcept {
    return weight != nullptr ? std::span<const std::byte>(weight.get(), static_cast<std::size_t>(weight_bytes)) : mapped;
  }
};

// `w` stored as `storage` (F32, BF16 or F16); the bytes are what encoding LinearWeights::weight gives, one rounding per value.
Result<EncodedLinear> encode_linear_weights(const LinearWeights& w, DType storage);

// One int8 ConvRot layer as the checkpoint stores it, for a device that forms the weights itself (ABI 1.6's DEQUANT_INT8): the quantized
// rows are a view into the memory-mapped file, and the scales and the bias are float32, so reading a layer costs the four bytes a row
// of the scales and nothing for the weights. The weight is float32(q[r, c]) * scale[r], the same product the host decode forms, which is
// what makes a device decode and a host decode the same bytes. `q` must not outlive the file it was read from.
struct QuantizedLinear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};  // ConvRot group size
  std::span<const std::int8_t> q;   // [out_features, in_features], row-major; packed int4 (below) holds [out_features, in_features / 2]
  std::vector<float> scale;         // [out_features]
  std::vector<float> bias;          // float32; empty when the layer has none
  // convrot_w4a4 (a packed int4 layer): each byte of `q` holds two signed 4-bit values of the row, low nibble first, and
  // `in_features` is the UNPACKED extent. The rows must be unpacked once, into memory that stays put, before a device
  // reads them; the mapped file cannot serve them as they are.
  bool packed_int4{false};
};

// One Q6_K layer as a GGUF file stores it, for a device that forms the weights itself (ABI 1.15's DEQUANT_Q6_K): the
// 210-byte blocks are a view into the memory-mapped file, and the bias is float32, so reading a layer costs nothing for
// the weights. The weight is (d * sc) * (q - 32) per block, the ggml product DEQUANT_Q6_K forms, which is what makes a
// device decode and a host decode the same bytes. There is no rotation: a GGUF layer takes its input as it is.
// `blocks` must not outlive the file it was read from.
struct BlockQuantLinear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::span<const std::byte> blocks;  // [out_features, (in_features / 256) * 210], row-major
  std::vector<float> bias;            // float32; empty when the layer has none
};

// One NVFP4 layer as the checkpoint stores it, for a device that forms the weights itself (ABI 1.18's DEQUANT_NVFP4): the packed E2M1 codes
// ([out_features, in_features / 2]) and the swizzled E4M3 block scales (scale_storage_bytes(out_features, in_features)) are views into the
// memory-mapped file, the tensor scale is the file's weight_scale_2, and the bias is float32, so reading a layer costs nothing for the weights
// (a quarter of the bytes of a bf16 layer cross the bus). The weight is (value(code) * block scale) * tensor scale in float32, rounded once to
// the stage's type, which is what the host decode (zethus/formats/nvfp4.hpp) forms: a device decode and a host decode are the same bytes.
// There is no rotation. `packed` and `scales` must not outlive the file they were read from.
struct Nvfp4Linear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};         // always 0: an NVFP4 layer is not rotated
  std::span<const std::uint8_t> packed;    // [out_features, in_features / 2], row-major, the first value in the high nibble
  std::span<const std::uint8_t> scales;    // the E4M3 bytes in cuBLAS's 128 x 4 tiles
  float tensor_scale{1.0f};
  std::vector<float> bias;                 // float32; empty when the layer has none
  // AWQ's `pre_quant_scale`: one factor per input feature (float32, the file's bfloat16 values), empty when the layer has none. The input is multiplied by it,
  // column by column and in the activation type, before the product (before the 4-bit rounding of the input as well); the weight is not touched.
  std::vector<float> pre_scale;
};

// One W4A8 layer as the checkpoint stores it (`comfy_quant` {"format": "asym_w4a8_int8"}), for a device that forms the int8 rows itself (ABI 1.20's
// DEQUANT_W4A8): the packed 4-bit indices ([out_features, in_features / 2], two to a byte, the even column in the low nibble) and the E4M3 scales
// ([out_features, in_features / 16], row-major, one per 16 values) are views into the memory-mapped file; the 16-entry codebook, the per-row `channel_scale`
// and the bias are float32. The rows the decode forms, clamp(rint(float32(codebook[index] * scale)), -127, 127), are an int8 ConvRot layer's: the input is
// rotated by the Hadamard matrix of `rotation_group` and quantized to int8, the int8 product is read as q * channel_scale (a QuantizedLinear's `scale`), so
// everything after the decode is the W8A8 path (zethus/formats/w4a8.hpp has the format). A layer with a `weight_correction` tensor is refused by name: the
// product's per-group correction term is not applied anywhere. `packed` and `scales` must not outlive the file they were read from.
struct W4a8Linear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::uint32_t rotation_group{0};         // the ConvRot group of the input's rotation (256 in the Ref2VA file)
  std::span<const std::uint8_t> packed;    // [out_features, in_features / 2]
  std::span<const std::uint8_t> scales;    // [out_features, in_features / 16], E4M3 bytes
  std::vector<float> codebook;             // 16 entries, one per index
  std::vector<float> channel_scale;        // [out_features]
  std::vector<float> bias;                 // float32; empty when the layer has none
};

// One low-rank adapter's factors for one linear layer (Z-179): the layer's output gets `factor * B (A x)` added, A being [rank, in_features] and B
// [out_features, rank], both row-major, stored as `storage` (F32, F16 or BF16: what the adapter file holds). The layer's own weight is never
// touched: a quantized layer stays quantized, and the adapter is a parallel branch computed from the layer's input in the activation type (an
// int8 weight cannot take the delta merged in, which rounds back onto the weight it was added to). `factor` is the adapter's strength times its
// scale (alpha / rank where the file states an alpha, 1 where it does not), formed by whoever supplies the factors.
//
// `a` and `b` are views, usually into the memory-mapped adapter file; they stay valid as long as the AdapterProvider (ltx25_adapters.hpp) they
// came from, and a block copies them to the device before the call that asked for them returns.
struct LowRankFactors {
  std::uint32_t rank{0};
  std::uint32_t in_features{0};
  std::uint32_t out_features{0};
  DType storage{DType::Invalid};
  double factor{0.0};
  std::span<const std::byte> a;
  std::span<const std::byte> b;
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
  // The layer stored as `storage`, which is what the block uploads. The default reads linear() and encodes it, so a source that
  // supplies float32 values (a test's) needs nothing more; the checkpoint source overrides it to dequantize straight into
  // `storage` on every core, with the same bytes.
  virtual Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage);
  // The layer as the checkpoint stores it (QuantizedLinear), for a device that forms the weights itself (ABI 1.6's DEQUANT_INT8; see
  // BlockOptions::weight_decode and Ltx25Block::reload): the int8 rows as a view into the mapped file, their scales, the bias. The default
  // is Errc::Unsupported, because a source of decoded values has no int8 rows; so is a layer that is not an int8 ConvRot one. The caller then
  // reads linear_encoded, as it always did.
  virtual Result<QuantizedLinear> linear_quantized(LinearSlot slot);
  // The layer as a GGUF file stores it (BlockQuantLinear), for a device that forms the weights itself (ABI 1.15's
  // DEQUANT_Q6_K; see Ltx25Block::reload): the Q6_K blocks as a view into the mapped file, the bias. The default is
  // Errc::Unsupported, because a source of safetensors or decoded values has no Q6_K blocks; so is a layer that is not
  // a Q6_K one. The caller then reads linear_encoded, as it always did.
  virtual Result<BlockQuantLinear> linear_blockquant(LinearSlot slot);
  // The layer as a ComfyUI W4A8 checkpoint stores it (W4a8Linear), for a device that forms the int8 rows itself; Errc::Unsupported
  // where the source or layer is not W4A8.

  // The layer as an NVFP4 checkpoint stores it (Nvfp4Linear), for a device that forms the weights itself (ABI 1.18's DEQUANT_NVFP4): the packed
  // codes and block scales as views into the mapped file, the tensor scale, the bias. The default is Errc::Unsupported, because a source of
  // decoded values has no NVFP4 codes; so is a layer that is not an NVFP4 one. The caller then reads linear_encoded, which decodes on the host.
  virtual Result<Nvfp4Linear> linear_nvfp4(LinearSlot slot);
  // The layer as a W4A8 checkpoint stores it (W4A8Linear), for a device that forms the int8 rows itself (ABI 1.20's DEQUANT_W4A8): the indices and scales as views
  // into the mapped file, the codebook, the row scales, the bias. The default is Errc::Unsupported, because a source of decoded values has no 4-bit indices; so is a
  // layer that is not a W4A8 one. The caller then reads linear_encoded, which decodes on the host.
  virtual Result<W4a8Linear> linear_w4a8(LinearSlot slot);
  virtual Result<std::vector<float>> vector(VectorSlot slot) = 0;
  // The low-rank adapters that ride beside the layer, in stack order (empty: none, which is what a source that knows nothing of adapters
  // answers). Each is added to the layer's output as a parallel branch; see LowRankFactors. A source that wraps another (ltx25_adapters.hpp)
  // answers from the adapters of the job.
  virtual Result<std::vector<LowRankFactors>> adapters(LinearSlot slot);
};

// ---------------------------------------------------------------------------------------------- ConvRot

struct ConvRotConfig {
  std::uint32_t group_size{0};
  // convrot_w4a4 stores two signed 4-bit indices to a byte (low nibble = even input column, high nibble = odd),
  // one float32 scale per output row; int8_tensorwise stores one int8 per input column.
  bool nibble_int4{false};
};

// Reads the JSON stored beside a quantized weight. Only the layout this port implements is accepted:
// format "int8_tensorwise" with "convrot" true. "convrot_groupsize" defaults to 256 when absent and must
// be a power of four from 4 to 1024. Anything else is Errc::Unsupported (a valid file this loader does not
// read) or Errc::Corrupt (JSON that is not what it claims to be); the message names the field.
Result<ConvRotConfig> parse_convrot_config(std::string_view json_text);

// Reads the JSON stored beside an FP8 weight: format "float8_e4m3fn" returns DType::F8E4M3,
// "float8_e5m2" returns DType::F8E5M2. There is no rotation and no group size. Anything else is
// Errc::Unsupported (a valid file this loader does not read) or Errc::Corrupt (JSON that is not what
// it claims to be); the message names the field.
Result<DType> parse_fp8_format(std::string_view json_text);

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
// The same layer stored as `storage` (F32, BF16 or F16), under the same checks. An int8 ConvRot layer is dequantized straight into
// `storage` across the machine's cores (ZETHUS_DECODE_THREADS pins the count; the bytes do not depend on it): each value is
// float32(int8) * float32(scale), rounded once, exactly what read_linear followed by an encode gives, with no float32 copy of the layer.
Result<EncodedLinear> read_linear_encoded(const SafetensorsFile& file, const std::string& stem, DType storage);
// The same layer left as the checkpoint stores it (QuantizedLinear), under the same checks. A layer that is not an int8 ConvRot one has
// nothing to decode on a device: that is Errc::Unsupported, and the caller reads it with read_linear_encoded as before.
Result<QuantizedLinear> read_linear_quantized(const SafetensorsFile& file, const std::string& stem);
// The same layer left as a W4A8 checkpoint stores it (W4a8Linear): two 4-bit indices to a byte, E4M3 group scales, a 16-entry
// codebook and one float32 scale per row. Errc::Unsupported where the layer is not W4A8.

// The same layer left as an NVFP4 checkpoint stores it (Nvfp4Linear), under the same checks. A layer that is not an NVFP4 one has nothing to
// decode with DEQUANT_NVFP4: that is Errc::Unsupported, and the caller reads it with read_linear_encoded as before.
Result<Nvfp4Linear> read_linear_nvfp4(const SafetensorsFile& file, const std::string& stem);
// The same layer left as a W4A8 checkpoint stores it (W4a8Linear), under the same checks. A layer that is not a W4A8 one has nothing to decode with DEQUANT_W4A8:
// that is Errc::Unsupported, and the caller reads it with read_linear_encoded as before (which decodes a W4A8 layer on the host, to the same int8 rows).
Result<W4a8Linear> read_linear_w4a8(const SafetensorsFile& file, const std::string& stem);
Result<std::vector<float>> read_vector(const SafetensorsFile& file, const std::string& key);
// The GGUF forms of the same reads, by the same stem rules (a Q6_K layer decoded ggml-exactly, a float layer read as it
// is, anything else refused by name).
Result<LinearWeights> read_linear_gguf(const GgufFile& file, const std::string& stem);
Result<EncodedLinear> read_linear_encoded_gguf(const GgufFile& file, const std::string& stem, DType storage);
Result<BlockQuantLinear> read_linear_blockquant_gguf(const GgufFile& file, const std::string& stem);
Result<std::vector<float>> read_vector_gguf(const GgufFile& file, const std::string& key);

// Reads one block of the distilled transformer checkpoint ("model.diffusion_model.transformer_blocks.<i>."), the video stream's
// or the audio stream's (whose module names carry "audio_" in front, see Stream). `file` must outlive the source.
class CheckpointBlockSource final : public BlockWeightSource {
 public:
  CheckpointBlockSource(const SafetensorsFile& file, std::uint32_t block_index, Stream stream = Stream::Video);
  // Another key prefix, for a file that names its tensors differently.
  CheckpointBlockSource(const SafetensorsFile& file, std::string key_prefix, Stream stream = Stream::Video);

  const std::string& key_prefix() const noexcept { return prefix_; }
  Stream stream() const noexcept { return stream_; }

  Result<LinearWeights> linear(LinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override;
  Result<QuantizedLinear> linear_quantized(LinearSlot slot) override;
  Result<Nvfp4Linear> linear_nvfp4(LinearSlot slot) override;
  Result<W4a8Linear> linear_w4a8(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;

 private:
  const SafetensorsFile& file_;
  std::string prefix_;
  Stream stream_;
};

// ------------------------------------------------------------------------------------ the GGUF source

// Reads one block of a GGUF transformer file ("transformer_blocks.<i>.", the tensor names a GGUF of this model
// carries, with no "model.diffusion_model." prefix), the video stream's or the audio stream's (whose module names
// carry "audio_" in front, see Stream). `file` must outlive the source. The rules are the checkpoint source's: a
// Q6_K layer is decoded ggml-exactly, a float layer is read as it is, anything else is refused by name.
class GgufBlockSource final : public BlockWeightSource {
 public:
  GgufBlockSource(const GgufFile& file, std::uint32_t block_index, Stream stream = Stream::Video);
  // Another key prefix, for a file that names its tensors differently.
  GgufBlockSource(const GgufFile& file, std::string key_prefix, Stream stream = Stream::Video);

  const std::string& key_prefix() const noexcept { return prefix_; }
  Stream stream() const noexcept { return stream_; }

  Result<LinearWeights> linear(LinearSlot slot) override;
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override;
  Result<BlockQuantLinear> linear_blockquant(LinearSlot slot) override;
  Result<std::vector<float>> vector(VectorSlot slot) override;

 private:
  const GgufFile& file_;
  std::string prefix_;
  Stream stream_;
};

// ------------------------------------------------------------------------------------------------ making the pages ready

// The byte ranges (offset, length) of the tensors of `file` whose names start with `prefix`, in the order they lie in the file, ranges that
// touch joined into one. What a zethus::Prefaulter is asked for to have a mapped checkpoint's pages read before the reader gets to them
// (zethus/runtime/prefault.hpp): the first touch of each 4 KiB page of a fresh mapping is a fault, and one reading thread pays for all of them.
std::vector<std::pair<std::uint64_t, std::uint64_t>> tensor_ranges(const SafetensorsFile& file, std::string_view prefix);

// Helper threads for the hints of one weight source: the environment variable `variable` ("0" = no hints at all, a number from 1 to 64 =
// that many threads), else the machine's suggestion (Prefaulter's default). Null when the hints are off. A diagnostic knob and not a setting.
std::unique_ptr<Prefaulter> make_prefaulter(const char* variable);

// Queues the tensors of `file` under `prefix` on `prefaulter`, in file order. A hint: it never fails, and the reads return the same bytes
// whether or not the helpers got to the pages first.
void prefault_tensors(Prefaulter& prefaulter, const SafetensorsFile& file, std::string_view prefix) noexcept;

// The GGUF twins: the byte ranges of the tensors whose names start with `prefix` (in file order,
// touching ranges joined), and the queueing of a GGUF file's tensors under a prefix.
std::vector<std::pair<std::uint64_t, std::uint64_t>> tensor_ranges(const GgufFile& file, std::string_view prefix);
void prefault_tensors(Prefaulter& prefaulter, const GgufFile& file, std::string_view prefix) noexcept;

}  // namespace zethus::ltx25
