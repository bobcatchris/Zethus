// W4A8 weights (`comfy_quant` record {"format": "asym_w4a8_int8"}): the host decode, the reference every device decode is held to.
//
// A layer is four tensors of the checkpoint:
//
//   <stem>.weight            I8  [out, in / 2]      two 4-bit indices per byte; the FIRST value of a byte (the even column) is in its LOW nibble
//   <stem>.weight_codebook   F32 [16]               the value an index stands for (the layer's own table, not a fixed grid)
//   <stem>.weight_s_rel      F8_E4M3 [out, in / 16] one scale per 16 consecutive values of a row, row-major (no tiles)
//   <stem>.weight_s_channel  F32 [out]              one scale per output channel, applied after the product, not part of the decode
//
// The decode forms the layer's int8 rows, the operand of the integer matrix units:
//
//   q[r, c] = clamp(rint(float32(codebook[index(r, c)] * e4m3(s_rel[r, c / 16]))), -127, 127)
//
// the product is one float32 multiplication (to nearest even, nothing fused), rint rounds to nearest with ties to even, and a NaN gives 0. The
// layer's value is then q[r, c] * s_channel[r] after the activation is rotated (ConvRot) and quantized to int8: the rows are what the product reads,
// exactly like an int8 ConvRot layer's (native/core/include/zethus/core/ltx25_weights.hpp: QuantizedLinear), so everything after the decode is the
// W8A8 path. The file's optional `weight_correction` tensor ([in / 16, out], a per-group term some W4A8 files add to the product) is not read: the
// layer reader refuses a layer that has one by name.
//
// native/tests/data/w4a8_golden.json holds this code to the repository's Python decode (backend/engine/shared/qtypes/asym_w4a8_int8.py,
// _decode_w4a8_torch) on layers cut from a real file; native/tools/w4a8_golden.py makes it.
//
// Host only: no device, no plugin. It sits in the formats library because the backends' host reference of DEQUANT_W4A8 is this code and so is the
// layer reader's: one implementation, one set of bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "zethus/runtime/result.hpp"

namespace zethus::w4a8 {

inline constexpr std::uint32_t kGroup = 16;          // values that share one s_rel scale
inline constexpr std::uint32_t kCodebookSize = 16;   // entries of the codebook: one per 4-bit index

// The int8 value of an index's codebook entry under a group's scale (both float32): the rule above, for one weight.
std::int8_t quantize_value(float codebook_value, float scale) noexcept;

// A layer as the checkpoint stores it. The spans are views (usually into the mapped file); they must outlive the calls.
struct Layer {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};                 // unpacked values per row; a multiple of kGroup
  std::span<const std::uint8_t> packed;         // [out_features, in_features / 2]
  std::span<const std::uint8_t> scales;         // [out_features, in_features / kGroup] E4M3 bytes
  std::span<const float> codebook;              // kCodebookSize entries
};

// The sizes and divisibility the decode relies on; the decode itself does not look again.
Status check(const Layer& layer);

// Rows [row_begin, row_end) of the layer decoded to int8, row-major, `in_features` values per row, written to `dst` (which must hold
// (row_end - row_begin) * in_features bytes). Rows are independent, so any split of the rows across threads gives the same bytes.
Status decode_rows(const Layer& layer, std::uint32_t row_begin, std::uint32_t row_end, std::int8_t* dst);

}  // namespace zethus::w4a8
