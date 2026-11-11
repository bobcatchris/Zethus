// The launch contract of the W4A8 decode code object (zethus_w4a8_kernels.hip): the grids and block sizes the host
// runner uses, and the one layout the kernel and native/formats/src/w4a8.cpp agree on. Nothing here includes a vendor
// header, so it is safe in a device compile.
//
// The decode is the host rule of zethus/formats/w4a8.hpp, value for value:
//
//   q[r, c] = clamp(rint(float32(codebook[index(r, c)] * e4m3(s_rel[r, c / 16]))), -127, 127),  NaN -> 0
//
// with the FIRST value of a packed byte (the even column) in its LOW nibble, and a NaN E4M3 scale byte (0x7F or 0xFF)
// zeroing its whole group of 16.
#pragma once

#include <cstdint>

namespace zethus::w4a8 {

inline constexpr std::uint32_t kGroup = 16;        // values that share one s_rel scale (formats/w4a8.hpp: kGroup)
inline constexpr std::uint32_t kCodebookSize = 16; // entries of the codebook (formats/w4a8.hpp: kCodebookSize)

// One thread per output value: in_features values of a row is the block's x extent, so the block size is a divisor of
// the row that keeps a whole group of 16 in one block when in_features is a multiple of 64 (it always is: in_features
// is a multiple of kGroup and the layers are 64-wide at least). The runner picks 256 and falls back to 128, 64 or 16.
inline constexpr std::uint32_t kDecodeThreads = 256;

// The grid of one decode, in the shape zethus/hip/hip_context.hpp's three-dimensional launch takes (blocks_z and
// shared_bytes are named so the runner passes them rather than defaulting them at the call site).
struct LaunchPlan {
  std::uint32_t blocks_x{0};  // one per output row
  std::uint32_t blocks_y{1};
  std::uint32_t blocks_z{1};
  std::uint32_t threads{kDecodeThreads};
  std::uint32_t shared_bytes{0};
};

// One block per output row; a thread covers one column and strides by the block size.
constexpr LaunchPlan decode_plan(std::uint32_t out_features) noexcept {
  return LaunchPlan{out_features, 1u, 1u, kDecodeThreads, 0u};
}

// The kernel's name, written the way the runner looks it up (module-loaded code, so the symbol is the extern "C" one).
inline constexpr const char* kDecodeKernel = "zethus_w4a8_decode_rows";

}  // namespace zethus::w4a8