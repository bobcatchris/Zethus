// The host reference math of a Wan 2.2 transformer block (Z-832).
//
// These are the kernels one WanAttentionBlock composes, written as plain float32 host code so the
// math can be tested exactly and so the device pipeline (wan22_pipeline.cpp) has a reference to be
// qualified against. They mirror the vendored Zethus module (backend/engine/models/wan/modules):
//
//   rms_norm    WanRMSNorm (model.py:189): x * rsqrt(mean(x^2) + eps) * weight, float32 statistics,
//               over the FULL last axis (norm_q/norm_k normalize all heads together, before the view).
//   layer_norm  WanLayerNorm (model.py:246): (x - mean) * rsqrt(var + eps), then * weight + bias when
//               affine. norm1/norm2 are no-affine; norm3 is affine (cross_attn_norm=True, model.py:1341).
//   gelu_tanh   nn.GELU(approximate='tanh') (model.py:795): the tanh form, not the erf form.
//   rope        get_rotary_pos_embed / apply_rotary_emb (posemb_layers.py): the 3D rotary table of a
//               patch grid, head_dim split [44, 42, 42] over (time, height, width), and the pair rotation.
//   sdpa        pay_attention's exact math (shared/attention.py): softmax(q.k^T / sqrt(head_dim)) . v,
//               non-causal, no mask, float32. The quantized Sage kernels approximate this; the reference is exact.
//   linear      y = x . W^T + bias, the nn.Linear of every projection and the FFN.
//
// Everything computes in float32. The checkpoint's quanto int8 weights are dequantized to BF16 by
// wan22_weights.hpp; the block reference takes float32 weights (the BF16 values widened), so the math
// here is the exact target the BF16 device path is measured against (goldens rel L2 <= 1e-4).
//
// Host code only: no device, no plugin. The buffers are caller-owned and sized by the documented
// shapes; these are internal kernels, so they trust their caller's sizes rather than re-validate them.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::models::wan22 {

// The Wan 2.2 14B block geometry (model.py WanModel config: dim 5120, ffn 13824, 40 heads, eps 1e-6).
// head_dim is dim / num_heads = 128. The kernels below take explicit sizes so they can be tested small.
struct BlockConfig {
  std::uint32_t dim{5120};
  std::uint32_t ffn_dim{13824};
  std::uint32_t num_heads{40};
  float eps{1e-6f};
  constexpr std::uint32_t head_dim() const { return dim / num_heads; }
};

// RMSNorm over the last axis of each of `rows` rows: out = x * rsqrt(mean(x^2) + eps) * weight.
// x and out are rows*dim, weight is dim. The mean and rsqrt are float32, as WanRMSNorm's statistics are.
void rms_norm(const float* x, const float* weight, float eps, std::uint32_t rows, std::uint32_t dim, float* out);

// LayerNorm over the last axis of each of `rows` rows: out = (x - mean) * rsqrt(var + eps), then
// out = out * weight + bias when affine. weight and bias are dim, or both null for the no-affine form
// (norm1/norm2). The variance is the biased mean of squared deviations, as nn.LayerNorm uses.
void layer_norm(const float* x, const float* weight, const float* bias, float eps, std::uint32_t rows,
                std::uint32_t dim, float* out);

// GELU's tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
float gelu_tanh(float x) noexcept;

// The 3D RoPE split of head_dim 128 over (time, height, width): 44 + 42 + 42 (posemb_layers.py:365).
inline constexpr std::uint32_t kRopeDims[3] = {44, 42, 42};

// The cos/sin rotary table of a patch grid. `f, h, w` is the latent grid divided by the patch size
// (1, 2, 2); tokens = f*h*w, token s = (t*h + y)*w + x at integer coordinate (t, y, x). Each axis i
// contributes rope_dims[i] columns (rope_dims[i]/2 frequency pairs, each value duplicated adjacent,
// repeat_interleave(2)); the sections concatenate to head_dim. freqs[j] = theta^(-2j/rope_dims[i]).
// cos and sin are tokens*head_dim. The three rope_dims must be even and sum to head_dim.
struct RopeTables {
  std::uint32_t tokens{0};
  std::uint32_t head_dim{0};
  std::vector<float> cos;
  std::vector<float> sin;
};

RopeTables rope_tables(std::uint32_t f, std::uint32_t h, std::uint32_t w, const std::uint32_t rope_dims[3],
                       std::uint32_t head_dim, float theta = 10000.0f);

// Apply the rotary table to q or k in place: x is tokens*heads*head_dim ([S, H, D], head_first=False),
// tables is tokens*head_dim and broadcasts over the heads. Each adjacent pair (x0, x1) at angle a
// becomes (x0*cos a - x1*sin a, x1*cos a + x0*sin a), in float32 (apply_rotary_emb, posemb_layers.py:297).
void apply_rope(float* x, std::uint32_t tokens, std::uint32_t heads, std::uint32_t head_dim, const RopeTables& tables);

// Exact scaled dot-product attention, non-causal, no mask, float32. q is Sq*heads*head_dim, k and v are
// Sk*heads*head_dim, out is Sq*heads*head_dim ([S, H, D]). scores = q.k^T / sqrt(head_dim), softmax over
// the Sk keys (max-subtracted for stability), out = probs . v. This is pay_attention's reference math.
void sdpa(const float* q, const float* k, const float* v, std::uint32_t Sq, std::uint32_t Sk, std::uint32_t heads,
          std::uint32_t head_dim, float* out);

// y = x . W^T + bias. x is rows*in, W is out*in (row-major [out, in]), bias is out (null: no bias),
// y is rows*out. The accumulation is float32. This is the nn.Linear of every projection and the FFN.
void linear(const float* x, const float* W, const float* bias, std::uint32_t rows, std::uint32_t in,
            std::uint32_t out, float* y);

// One nn.Linear's parameters: weight is out*in (row-major [out, in]), bias is out or empty (no bias).
struct LinearWeights {
  std::uint32_t out{0};
  std::uint32_t in{0};
  std::vector<float> weight;
  std::vector<float> bias;
};

// A norm's affine parameters, dim each. RMSNorm (norm_q/norm_k) carries weight only, bias empty; the
// affine LayerNorm (norm3) carries both. norm1/norm2 are no-affine and carry no parameters at all.
struct NormWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

// One WanAttentionBlock's weights (model.py:752). The self-attn and cross-attn q/k RMSNorms normalize
// the full dim before the head view (model.py:572); norm3 is affine because cross_attn_norm=True for
// the 14B model (model.py:1341); norm1/norm2 are no-affine. modulation is the block's own [6, dim]
// parameter, added to the shared time embedding inside block_forward.
struct BlockWeights {
  LinearWeights self_q, self_k, self_v, self_o;  // dim -> dim
  NormWeights self_norm_q, self_norm_k;          // RMSNorm, weight only
  NormWeights norm3;                             // affine LayerNorm (weight + bias)
  LinearWeights cross_q, cross_k, cross_v, cross_o;  // dim -> dim (q from x, k/v from context)
  NormWeights cross_norm_q, cross_norm_k;        // RMSNorm, weight only
  LinearWeights ffn_up;                          // dim -> ffn_dim
  LinearWeights ffn_down;                        // ffn_dim -> dim
  std::vector<float> modulation;                 // 6*dim
};

// The full WanAttentionBlock forward (model.py:818), float32, single batch. x_in and x_out are S*dim
// with S = f*h*w tokens; e is the shared time embedding [6, dim] (6*dim), to which this block's own
// modulation is added and split into e0..e5 (model.py:876); context is the model text-projection output
// [context_tokens, dim]. The residual stream is x_in copied, so x_in is not mutated.
//
//   self-attn:  xm = norm1(x)*(1+e1)+e0; q/k = RMSNorm(linear(xm)) over full dim, view [S,heads,hd],
//               3D RoPE; v = linear(xm); y = o(sdpa(q,k,v)); x += e2*y            (model.py:882-910)
//   cross-attn: y3 = norm3(x) affine; q = RMSNorm(linear(y3)), k = RMSNorm(linear(context)),
//               v = linear(context); NO RoPE; x += o(sdpa(q,k,v))  (unmodulated) (model.py:919-924)
//   ffn:        y2 = norm2(x)*(1+e4)+e3; x += e5*linear(gelu_tanh(linear(y2)))   (model.py:948-989)
//
// `cancel`, when non-null, is asked between the three stages (and before the first); a true return
// stops the block with Errc::Cancelled and leaves x_out untouched. The kernels trust the caller's
// sizes: dim must be divisible by num_heads, and head_dim must equal the kRopeDims sum (128).
Status block_forward(const BlockWeights& weights, const BlockConfig& cfg, const float* x_in, const float* e,
                     const float* context, std::uint32_t context_tokens, std::uint32_t f, std::uint32_t h,
                     std::uint32_t w, float* x_out, const std::function<bool()>* cancel = nullptr);

}  // namespace zethus::models::wan22