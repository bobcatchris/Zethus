// One LTX 2.5 video-stream transformer block, executed through the backend plugin ABI.
//
// The block is the engine's BasicAVTransformerBlock with the audio stream and the audio/video cross
// attention left out, one timestep for the whole sequence, and the text cross-attention with its own
// AdaLN. In the order it runs (x is the video stream, T tokens of `dim`; ctx the text context):
//
//   n1  = rms_norm(x) * (1 + scale_msa) + shift_msa
//   q,k,v = Linear(n1);  q,k = rms_norm over all heads, with a learned weight;  q,k get split RoPE
//   core1 = softmax(q k^T / sqrt(head_dim)) v, each head scaled by 2 * sigmoid(Linear(n1))
//   x1  = x + Linear(core1) * gate_msa
//   n2  = rms_norm(x1) * (1 + scale_q) + shift_q;   ctx' = ctx * (1 + scale_kv) + shift_kv
//   core2 = the same attention with q from n2, k and v from ctx', no RoPE, gated the same way
//   x2  = x1 + Linear(core2) * gate_q
//   nf  = rms_norm(x2) * (1 + scale_mlp) + shift_mlp
//   out = x2 + Linear(gelu_tanh(Linear(nf))) * gate_mlp
//
// Every Linear of the quantized checkpoint rotates its input with the orthonormal Hadamard matrix of its
// ConvRot group before the product (see ltx25_weights.hpp). The modulation vectors are the block's
// scale_shift_table rows plus the AdaLN's output for the sequence, added on the host in float32.
//
// Everything that is not a table lookup or a host-side vector add goes through the plugin: the products
// as GEMM calls (rotation, projections, attention scores and values) and the rest as ABI 1.1 operations,
// so the same graph runs on the host reference backend and on a device. Vectors and tables stay float32
// whatever the activation type; the activation type (F32 or BF16) is also the weight type on the device.
//
// The attention score matrix [heads, query rows, key tokens] is built in pieces of query rows so it never
// holds more than BlockOptions::score_budget_elements; the pieces are independent rows, so the result is
// bit-identical whatever the budget.
//
// Not thread safe. The context must outlive the block.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

struct BlockOptions {
  // Upper bound on the elements of the attention score matrix held at once (heads * query rows * key
  // tokens). At least one query row is always processed, so a budget below one row is a budget of one row.
  std::uint64_t score_budget_elements{std::uint64_t{1} << 26};
  // GEMM implementation by name, from the backend's list; empty takes the backend's first that fits.
  std::string gemm_implementation;
};

struct BlockInputs {
  std::uint32_t tokens{0};          // T
  std::uint32_t context_tokens{0};  // S
  std::span<const float> x;         // [T, dim]
  std::span<const float> context;   // [S, context_dim]
  std::span<const float> mod;       // [9 * dim]: the AdaLN output for the sequence (shift, scale, gate for attention, FFN, cross-attention)
  std::span<const float> prompt_mod;  // [2 * dim]: the prompt AdaLN output (shift, scale of the context)
  std::span<const float> cos;       // [heads, T, head_dim / 2]
  std::span<const float> sin;       // [heads, T, head_dim / 2]
};

// An intermediate tensor, float32, laid out the way the engine's own block reports it: [T, width] for the
// token-major ones, [heads, T, key tokens] for the attention probabilities.
struct BlockStage {
  std::string name;
  std::vector<float> values;
};

struct BlockResult {
  std::vector<float> x;             // the block's output, [T, dim]
  std::vector<BlockStage> stages;   // in execution order; empty unless they were asked for
  double seconds{0.0};              // wall time of the run, uploads and downloads included
};

class Ltx25Block {
 public:
  // Uploads the block's weights (one layer at a time from `weights`) and builds its constant matrices.
  // `activation` is F32 or BF16.
  static Result<Ltx25Block> create(host::Context& context, const BlockDims& dims, DType activation, BlockWeightSource& weights,
                                   BlockOptions options = {});

  Ltx25Block(Ltx25Block&&) noexcept;
  Ltx25Block& operator=(Ltx25Block&&) noexcept;
  Ltx25Block(const Ltx25Block&) = delete;
  Ltx25Block& operator=(const Ltx25Block&) = delete;
  ~Ltx25Block();

  const BlockDims& dims() const noexcept;
  DType activation() const noexcept;

  // Runs the block on one sequence. With capture_stages the intermediate tensors come back too (each costs
  // a synchronize and a download, so this is for tests and bring-up).
  Result<BlockResult> run(const BlockInputs& inputs, bool capture_stages = false);

 private:
  struct Impl;
  explicit Ltx25Block(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
