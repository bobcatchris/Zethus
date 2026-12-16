// Low-rank adapters beside an LTX 2.5 linear layer, on the device (Z-179): how the factors an adapter carries are put there and how the
// branch is computed from them. What a block's layers (StageOps::linear) and the layers outside the blocks (run_dense) share, so that there
// is one implementation of the branch. Internal to zethus_ltx25; it is not installed and not part of the library's interface.
//
// The branch is the unmerged form of a PEFT adapter, y = W x + factor * B (A x), computed from the layer's own input beside the layer's own
// product: two more products, t = x A^T and then y += factor * (t B^T), in the activation type, the second accumulating onto the finished
// output with one rounding to the output's type. That is how the reference engine applies an adapter to a model that holds its weights as
// int8 (the factors are cast to the model's type and the branch is an addmm onto the output), and it is the only form that works there:
// merged into an int8 weight, a delta smaller than half a quantization step rounds back onto the value it was added to.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"

namespace zethus::ltx25::detail {

// One adapter's factors for one layer, on the device, in the activation type: A is [rank, in] and B is [out, rank], row-major. The buffers
// are kept when a layer is given another adapter's factors, and replaced only by a larger rank's.
struct DeviceBranch {
  std::optional<host::Buffer> a;
  std::optional<host::Buffer> b;
  std::uint32_t rank{0};
  double factor{0.0};
};

// `factors` written into `into`, which is made to hold exactly as many branches, for a layer of `want_in` inputs and `want_out` outputs. Every
// adapter is checked against the layer before anything is written (a refused adapter leaves `into` as it was): its rank is not 0, its factors
// take the layer's inputs and give its outputs, are stored as F32, F16 or BF16, hold the bytes their shape needs, and its factor is finite. A
// factor stored in another type than `act` is converted on the host (one rounding to nearest even). With `async` the copies are queued on the
// plugin's copy stream behind `after_mark` (the views in `factors` are free when the call returns), otherwise they are done at once. `what`
// names the layer in messages.
Status fill_device_branches(host::Context& ctx, DType act, std::vector<DeviceBranch>& into, const std::string& what, std::uint32_t want_out,
                            std::uint32_t want_in, std::span<const LowRankFactors> factors, bool async, std::uint64_t after_mark);

// For each of `branches` in order: t[rows, rank] = src[rows, in] . A^T, then dst[rows, out] += factor * (t . B^T), `dst` holding `dst_type`.
// `scratch` holds t: it is made, or made larger, when `rows` x the widest rank needs more than it has. `gemm_implementation` is the GEMM
// choice of the caller's options (empty: the first that fits).
//
// `parts` splits the output rows into that many equal blocks written one after another - part p's [rows, out/parts] block starts at
// element p*rows*(out/parts) - which is the layout a fused slot's caller adds each part from with a flat offset. 1 writes the plain
// row-major [rows, out]. A row-major [rows, parts*width] buffer cannot be read part by part with a flat offset: part p of row r sits at
// r*parts*width + p*width, so the add would land on the wrong tokens (the Krea LoRA defect of 2026-12-16).
Status add_device_branches(host::Context& ctx, const std::string& gemm_implementation, DType act, std::span<const DeviceBranch> branches,
                           std::uint32_t in, std::uint32_t out, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst,
                           DType dst_type, std::optional<host::Buffer>& scratch, double beta = 1.0, std::uint32_t parts = 1);

}  // namespace zethus::ltx25::detail
