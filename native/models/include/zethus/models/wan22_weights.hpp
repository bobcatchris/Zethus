// The weights of a Wan 2.2 quanto int8 checkpoint, as the native host reads them (Z-832).
//
// Every linear in the high-noise expert, the low-noise expert and the UMT5-XXL text encoder is stored
// weight-only quantized, as a pair the model names itself (the identity rule keeps both):
//
//   <stem>.weight._data   I8   [out, in]   the quantized matrix
//   <stem>.weight._scale  BF16 [out, 1]    one scale per output row
//   <stem>.bias           BF16 [out]       optional, added after the matmul
//
// and means  W[o, i] = float32(data[o, i]) * float32(scale[o]),  y = x * W^T + bias.  There is no
// rotation and no quantization record: this is plain quanto, not the ConvRot int8 of the LTX 2.5
// distilled checkpoint (ltx25_weights.hpp), so the loader reads no JSON and forms no Hadamard. The
// product is taken in float32 and rounded once to the storage type (BF16 by default, the scale's own
// type), exactly the value the engine's quanto dequantization produces.
//
// The rest of a checkpoint is plain: the patch embedding and head weights, the per-block modulation
// tables, the RMSNorm weights. `inventory` classifies every tensor by name and pairs the linear stems,
// so a pipeline knows which layers to load and refuses a checkpoint whose pair is broken.
//
// This is host code only: it reads the bounded safetensors reader (mapped_file) and dequantizes into a
// host buffer. The device upload and the block graph are the pipeline's concern, not this loader's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models::wan22 {

// Elements in a block of a linear's rows: 16 MiB of float32, a few milliseconds of host work. The
// dequantization asks its cancel between blocks, so a cancel that lands in a large layer is not waited
// out (the same discipline as ltx25_weight_load.hpp). A row is never cut: a block is whole output rows.
inline constexpr std::uint64_t kWeightBlockElements = std::uint64_t{1} << 22;

// A layer whose float32 copy would not fit comfortably in memory is not a layer of this model; refusing
// it keeps a hostile header from asking for gigabytes.
inline constexpr std::uint64_t kMaxLayerElements = std::uint64_t{1} << 31;

// How a tensor is used, by its name. The quanto pair is recognised by its suffix; a norm is a ".weight"
// whose name carries "norm"; everything else (patch_embedding.weight, head.head.weight, shared.weight)
// is plain.
enum class TensorKind : std::uint8_t {
  LinearData,   // <stem>.weight._data
  LinearScale,  // <stem>.weight._scale
  Bias,         // <stem>.bias
  Modulation,   // <stem>.modulation
  Norm,         // ...norm....weight
  Plain,        // any other tensor
};

const char* tensor_kind_name(TensorKind kind) noexcept;
TensorKind classify_tensor(std::string_view name) noexcept;

// The stem of a quanto linear name: the name without its ".weight._data" or ".weight._scale" suffix.
// Empty for a name that is neither of the pair. The view aliases `name`.
std::string_view linear_stem_of(std::string_view name) noexcept;

// One dequantized linear, on the host. `weight` is out_features * in_features elements row-major
// [out, in] in `storage`; `bias` is out_features floats, empty when the layer has none.
struct QuantoLinear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  DType storage{DType::BF16};
  std::vector<std::byte> weight;
  std::vector<float> bias;
};

// Read and dequantize the quanto linear named by `stem` (the checkpoint holds "<stem>.weight._data",
// "<stem>.weight._scale" and optionally "<stem>.bias"). `storage` is F32, BF16 (the default) or F16.
// `cancel` (null: nothing to ask) is asked before each block of rows after the first; a yes returns
// Errc::Cancelled and keeps nothing. `block_elements` cuts the rows (a diagnostic for tests: a small
// block crosses every boundary a real one does). A missing pair, a foreign dtype or a shape that does
// not match is refused by name; the loader never guesses at a layout it was not written for.
Result<QuantoLinear> load_quanto_linear(const SafetensorsFile& file, std::string_view stem, DType storage = DType::BF16,
                                        const std::function<bool()>* cancel = nullptr,
                                        std::uint64_t block_elements = kWeightBlockElements);

// Every tensor of a checkpoint, classified, in file order, and the quanto linear stems whose _data and
// _scale are both present, sorted. A stem with one half of the pair and not the other is a corrupt
// checkpoint (Errc::Corrupt), named.
struct TensorInventory {
  std::vector<std::pair<std::string, TensorKind>> entries;
  std::vector<std::string> linear_stems;
};

Result<TensorInventory> inventory(const SafetensorsFile& file);

}  // namespace zethus::models::wan22