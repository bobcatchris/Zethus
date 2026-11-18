// The launch arguments of the CONV, DEPTH_TO_SPACE and CONV_TRANSPOSE kernels (backend ABI 1.2 and 1.3), shared by the host-side runner
// (zethus_ops_hip.cpp) and the device code (zethus_conv_kernels.hpp, included by zethus_ops_kernels.hip).
//
// Each struct is passed to a kernel by value as its one argument. Both sides compile this header, so the layout is one
// definition; every member is a pointer or a 32-bit integer and the sizes are asserted on both sides, because the host
// and the device compilers must agree on them for the launch to mean anything.
//
// All counts here are below 2^31: the runner refuses (Unsupported, never splits) a request with a tensor of more than
// 2^31 - 1 elements, or whose padded extent along an axis does not fit 31 bits.
#pragma once

#include <stdint.h>

struct ZethusConvArgs {
  const void* x;       // [E0, E1, E2, cin]
  void* y;             // [O0, O1, O2, cout]
  const void* weight;  // [cout, K0, K1, K2, cin / groups]
  const void* bias;    // [cout], or null
  uint32_t extent[3];
  uint32_t out_extent[3];
  uint32_t kernel[3];
  uint32_t stride[3];
  uint32_t dilation[3];
  uint32_t pad_before[3];
  uint32_t replicate;  // bit a set: axis a repeats its edge element outside the input (otherwise zeros)
  uint32_t reflect;    // ABI 1.19: bit a set: axis a mirrors about its edge outside the input (-1 reads 1, E reads E-2);
                       // refused together with the replicate bit of the same axis (ABI 1.19 conv flags)
  uint32_t cin;
  uint32_t cout;
  uint32_t groups;
  uint32_t cin_group;   // cin / groups
  uint32_t cout_group;  // cout / groups
  uint32_t positions;   // O0 * O1 * O2
  uint32_t tiles_m;     // ceil(positions / tile rows)
  uint32_t tiles_n;     // ceil(cout_group / tile columns)
};
static_assert(sizeof(ZethusConvArgs) == 144, "ZethusConvArgs is part of the host/device launch contract");

struct ZethusShuffleArgs {
  const void* x;  // [E0, E1, E2, cin]
  void* y;        // [F, H, W, cout]
  uint32_t count;  // elements of y
  uint32_t extent1, extent2;
  uint32_t out1, out2;  // H and W of y
  uint32_t cin;
  uint32_t cout;
  uint32_t block0, block1, block2;
  uint32_t drop;         // 1: the first frame of the shuffled result is dropped
  uint32_t width_first;  // 1: the channel digit order is (c, frame, width, height) instead of (c, frame, height, width)
};
static_assert(sizeof(ZethusShuffleArgs) == 64, "ZethusShuffleArgs is part of the host/device launch contract");
