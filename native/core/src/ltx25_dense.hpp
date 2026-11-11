// The layers of an LTX 2.5 stream that sit outside the blocks (the input projection, the AdaLN heads, the output projection) and
// how they run: a plain Linear with a bias, on the device in the activation type, with its input and output crossing through the
// host as float32 (the vectors they act on are one row per run of tokens, a few thousand values, so the transfer is not the
// cost). What the single-stream model (ltx25_model.cpp) and the joint model (ltx25_joint_model.cpp) share. Internal to
// zethus_ltx25; it is not installed and not part of the library's interface.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_branch.hpp"
#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"

namespace zethus::ltx25::detail {

struct Dense {
  std::optional<host::Buffer> weight;    // [out, in], the activation type
  std::optional<host::Buffer> bias;      // [out], float32; for a float32 activation type
  std::optional<host::Buffer> bias_act;  // [out], the activation type; for a narrower one (the bias joins the product before its one rounding)
  std::uint32_t out{0};
  std::uint32_t in{0};
  // The low-rank adapters beside the layer (Z-179, ltx25_branch.hpp), in stack order: the product's output gets `factor * B (A x)` added for
  // each, from the input the layer was given. They stay on the device as long as the layer does.
  std::vector<DeviceBranch> branches;
};

// x / (1 + exp(-x)), the way the engine's SiLU forms it, in float32.
void silu(std::vector<float>& values);

// `values` stored as `type` in a new device buffer.
Result<host::Buffer> upload_values(host::Context& ctx, DType type, std::span<const float> values);

// out[rows, layer.out] = input[rows, layer.in] . weight^T + bias; the product runs on the backend in `act`, with the GEMM
// implementation named by `gemm_implementation` (empty: the first that fits). In a narrow `act` the bias is summed into the product
// before its one rounding (run_biased_gemm); in float32 it is added after the product. The layer's adapters are added to the finished
// product, one after the other (add_device_branches).
Result<std::vector<float>> run_dense(host::Context& ctx, const std::string& gemm_implementation, DType act, const Dense& layer,
                                     std::span<const float> input, std::uint64_t rows);

// The layer as the weight source decoded it, checked against the shape it must have and uploaded; the host copy is the caller's to
// drop. Every layer outside the blocks is a plain floating-point layer with a bias, anything else is refused. `what` names the
// layer in messages ("layer 'adaln_single.linear'").
// Z-820 O2: the layer already in the activation's own float type, its weight bytes mapped straight out of the checkpoint file:
// the weight uploads from the mapping (a block at a time, the cancel asked between blocks as the block loader does), the float32
// bias goes through the encode path as before, and the Dense is filled exactly as upload_dense fills it. The product is
// bit-identical to the read path - BF16 -> float32 -> BF16 is the identity for a value the file stores as BF16 - with none of the
// 604 MB of host staging a head layer's decode and re-encode took.
Result<Dense> upload_dense_encoded(host::Context& ctx, DType act, const std::string& what, const EncodedLinear& e,
                                   std::uint64_t want_out, std::uint64_t want_in, const std::function<bool()>* cancel = nullptr,
                                   const char* site = nullptr);

Result<Dense> upload_dense(host::Context& ctx, DType act, const std::string& what, const LinearWeights& w, std::uint64_t want_out,
                           std::uint64_t want_in);

// The adapters of `factors` put on an uploaded layer (fill_device_branches: checked against the layer's shape first, converted to `act` where
// they are stored otherwise), to ride beside its product for as long as the layer is on the device.
Status attach_dense_branches(host::Context& ctx, DType act, const std::string& what, Dense& layer, std::span<const LowRankFactors> factors);

}  // namespace zethus::ltx25::detail
