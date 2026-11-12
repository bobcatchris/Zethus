// NVFP4 weights: the host decode (the reference every device decode is held to) and the layout rules of the ComfyUI file format
// (`comfy_quant` record {"format": "nvfp4"}).
//
// A layer is three tensors of the checkpoint:
//
//   <stem>.weight          U8  [out, in / 2]       two 4-bit codes (E2M1) per byte; the FIRST value of a byte is in its HIGH nibble
//   <stem>.weight_scale    F8_E4M3 [out, in / 16]  one scale per 16 consecutive values of a row, stored in cuBLAS's 128 x 4 swizzled tiles
//   <stem>.weight_scale_2  F32 scalar              the tensor's own scale ("alpha")
//
// and the weight is  value(code) * e4m3(block scale) * tensor scale,  where value() is the E2M1 table {0, .5, 1, 1.5, 2, 3, 4, 6} with the
// sign in bit 3 of the code. The product of an E2M1 value and an E4M3 scale is exact in float32; the tensor scale then rounds it once to
// float32, and the narrow output types round once more (to nearest even). That is what the repository's Python reference computes
// (backend/app/quant/nvfp4_qtypes.py, _dequantize_nvfp4_weight_torch, layout "tensorcore"), and native/tests/formats/nvfp4_test.cpp holds
// this code to the arithmetic this comment and the header above define: the E2M1 table, the E4M3 byte, the tile order of the swizzle,
// the high-nibble-first order, the three output types, the split of rows, the refusals and a quantize/decode round trip. The real-file
// golden the test was meant to sit beside - native/tests/data/nvfp4_golden.json, made by native/tools/nvfp4_golden.py - is NOT in the
// tree (Z-834: no NVFP4 checkpoint is on this machine to cut one from), so nothing here yet holds the decode to a file's own bytes.
//
// The scale swizzle (one tile = 128 rows x 4 groups = 512 bytes, tiles in row-tile-major order):
//   offset(row, group) = ((row / 128 * k_tiles + group / 4) * 32 + row % 32) * 16 + (row % 128 / 32) * 4 + group % 4,  k_tiles = ceil(in / 64).
//
// Host only: no device, no plugin. It sits in the formats library because the backends' host reference of DEQUANT_NVFP4 is this code and so
// is the layer reader's decode: one implementation, one set of bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "zethus/runtime/result.hpp"

namespace zethus::nvfp4 {

inline constexpr std::uint32_t kGroup = 16;      // values that share one block scale
inline constexpr std::uint32_t kTileRows = 128;  // rows of one scale tile
inline constexpr std::uint32_t kTileGroups = 4;  // groups of one scale tile (64 values)
inline constexpr std::uint64_t kTileBytes = static_cast<std::uint64_t>(kTileRows) * kTileGroups;

// The 16 values of an E2M1 code (index 8, a negative zero in the format, is +0 in the reference's table, and here).
float code_value(unsigned code) noexcept;

// An E4M3 byte as float32: bias 7, subnormals below the first exponent, a NaN at S.1111.111 and no infinity.
float e4m3_value(std::uint8_t byte) noexcept;

// Tiles of a layer's scales, and the bytes they take: rows round up to a multiple of 128, values to a multiple of 64.
std::uint32_t scale_k_tiles(std::uint32_t in_features) noexcept;
std::uint64_t scale_storage_bytes(std::uint32_t out_features, std::uint32_t in_features) noexcept;

// Where the scale of (row, group) sits in the swizzled storage of a layer with `k_tiles` tiles per row of tiles.
std::uint64_t scale_offset(std::uint32_t row, std::uint32_t group, std::uint32_t k_tiles) noexcept;

// A layer as the checkpoint stores it. The spans are views (usually into the mapped file); they must outlive the calls.
struct Layer {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};            // unpacked values per row; a multiple of kGroup
  std::span<const std::uint8_t> packed;    // [out_features, in_features / 2]
  std::span<const std::uint8_t> scales;    // the swizzled E4M3 bytes, at least scale_storage_bytes(out_features, in_features)
  float tensor_scale{1.0F};                // weight_scale_2
};

// The sizes and divisibility the decode relies on; the decode itself does not look again.
Status check(const Layer& layer);

enum class Output : std::uint8_t { F32, BF16, F16 };

// Rows [row_begin, row_end) of the layer decoded to `output`, row-major, `in_features` values per row, written to `dst` (which must hold
// (row_end - row_begin) * in_features * element size bytes). Rows are independent, so any split of the rows across threads gives the same bytes.
Status decode_rows(const Layer& layer, std::uint32_t row_begin, std::uint32_t row_end, Output output, std::byte* dst);

// ---------------------------------------------------------------------------------------------------------- activations (ABI 1.19)
//
// The quantization of an activation to NVFP4, as ComfyUI's comfy_kitchen quantize_nvfp4 does it and as QUANT_NVFP4's definition in
// zethus/abi/backend.h writes it. Held here so that the host reference of the operation, the tests' fixtures and any caller that needs the bytes
// without a device share one implementation (a device kernel is held to it bit for bit).

// The E4M3 byte nearest to `value` (>= 0): ties go to the even code, the largest finite value (448, byte 0x7E) saturates, and a value below half the
// smallest subnormal (2^-9) is 0. NaN gives 0x7F.
std::uint8_t e4m3_encode(float value) noexcept;

// The E2M1 code of `x`, clamped to [-6, 6]: the magnitude index is the number of the thresholds 0.25 (>), 0.75 (>=), 1.25 (>), 1.75 (>=), 2.5 (>),
// 3.5 (>=), 5 (>) it passes (ties to the even code), the sign is bit 3 (so a negative value that rounds to zero is code 8).
unsigned e2m1_code(float x) noexcept;

// Quantizes `rows` x `cols` float32 values (`cols` a multiple of 16): writes the packed codes ([rows, cols / 2], the first value in the high nibble)
// and the swizzled block scales (scale_storage_bytes(rows, cols) bytes, the padding of a tile written 0), and returns the tensor scale t
// (amax / 2688 in float32, or 1 when every value is 0). `packed` and `scales` must have those sizes.
float quantize_rows(const float* x, std::uint32_t rows, std::uint32_t cols, std::uint8_t* packed, std::uint8_t* scales) noexcept;

}  // namespace zethus::nvfp4
