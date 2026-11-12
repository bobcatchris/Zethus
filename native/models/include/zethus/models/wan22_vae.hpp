// Z-832: load-independent FP32 host reference for the Wan2.1 causal VAE
// used by Wan 2.2 14B. No torch, device, checkpoint loader or tiling dependency.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::models::wan22 {

struct VaeShape {
  std::size_t c{0}, t{0}, h{0}, w{0};
  bool operator==(const VaeShape&) const = default;
};

// Contiguous FP32 [C,T,H,W], single batch. Index ((c*T+t)*H+y)*W+x.
// Convolution, L2 statistics and SDPA reductions use double accumulation,
// rounding each layer output to FP32; this is not a bit-exact torch kernel.
struct VaeTensor {
  VaeShape shape;
  std::vector<float> values;
};

struct VaeConfig {
  std::size_t dim{96};
  std::size_t z_dim{16};
  std::size_t num_res_blocks{2};
  // Four stages, multipliers [1,2,4,4], down [2d,3d,3d],
  // up [3d,3d,2d], and middle Res/Attention/Res are invariant.
};

struct VaeScale {
  std::vector<float> mean;
  std::vector<float> inverse_std;
};
VaeScale vae_default_scale();  // exact 16-channel Wan2.1 constants

struct VaeOptions {
  std::function<bool()> cancel;
  std::size_t attention_query_chunk{32};  // every query still sees ALL spatial keys
  std::size_t max_tensor_elements{268435456};  // per-buffer allocation bound, configurable
};

struct VaeConvWeights {
  std::size_t in_channels{0}, out_channels{0};
  std::array<std::size_t, 3> kernel{0, 0, 0};
  std::vector<float> weight;  // [out,in,kt,kh,kw], Conv2d uses kt=1
  std::vector<float> bias;    // exactly out (all Wan VAE convolutions are biased)
};
struct VaeNormWeights {
  std::vector<float> gamma;  // learned channel L2 normalization, not GroupNorm
};
struct VaeResidualWeights {
  VaeNormWeights norm1, norm2;
  VaeConvWeights conv1, conv2;
  VaeConvWeights shortcut;  // empty iff in == out
};
struct VaeAttentionWeights {
  VaeNormWeights norm;
  VaeConvWeights qkv, projection;  // [3C,C,1,1,1], [C,C,1,1,1]
};
enum class VaeResampleMode { Down2d, Down3d, Up2d, Up3d };
struct VaeResampleWeights {
  VaeResampleMode mode{VaeResampleMode::Down2d};
  VaeConvWeights spatial;
  VaeConvWeights temporal;  // empty for 2d
};
struct VaeStageWeights {
  std::vector<VaeResidualWeights> residuals;
  VaeResampleWeights resample;  // unused (must be empty) for last stage
};
struct VaeMiddleWeights {
  VaeResidualWeights first;
  VaeAttentionWeights attention;
  VaeResidualWeights second;
};
struct VaeEncoderWeights {
  VaeConvWeights input;
  std::array<VaeStageWeights, 4> stages;
  VaeMiddleWeights middle;
  VaeNormWeights head_norm;
  VaeConvWeights head, posterior;  // 4*dim -> 2*z, plain k1 2*z -> 2*z
};
struct VaeDecoderWeights {
  VaeConvWeights latent, input;  // plain k1 z -> z, causal k3 z -> 4*dim
  VaeMiddleWeights middle;
  std::array<VaeStageWeights, 4> stages;
  VaeNormWeights head_norm;
  VaeConvWeights head;
};
struct VaeWeights {
  VaeEncoderWeights encoder;
  VaeDecoderWeights decoder;
};

// Explicit low-level streaming state for independent reference/device tests.
// INPUT history of each convolution is independent, never its output.
struct VaeCausalCache { VaeTensor history; };
struct VaeResidualCache { VaeCausalCache first, second; };
struct VaeResampleCache {
  enum class State { Fresh, Repeat, History };
  State state{State::Fresh};
  VaeTensor history;
};

// All public operations validate sizes and finite values. Errors/cancellation
// return no tensor; explicit caches are committed only on success. Allocation
// bounds and overflow are checked before allocation or signed indexing.
Result<VaeTensor> vae_channel_l2_norm(const VaeTensor&, const VaeNormWeights&,
                                      const VaeOptions& = {});
Result<VaeTensor> vae_causal_conv3d(const VaeTensor&, const VaeConvWeights&,
                                 VaeCausalCache* = nullptr, const VaeOptions& = {});
Result<VaeTensor> vae_residual(const VaeTensor&, const VaeResidualWeights&,
                             VaeResidualCache* = nullptr, const VaeOptions& = {});
Result<VaeTensor> vae_attention(const VaeTensor&, const VaeAttentionWeights&,
                              const VaeOptions& = {});
Result<VaeTensor> vae_resample(const VaeTensor&, const VaeResampleWeights&,
                             VaeResampleCache&, const VaeOptions& = {});
Status vae_validate_encoder(const VaeEncoderWeights&, const VaeConfig&,
                            const VaeOptions& = {});
Status vae_validate_decoder(const VaeDecoderWeights&, const VaeConfig&,
                            const VaeOptions& = {});

// Complete calls own fresh private per-layer cache state, so cancellation,
// errors, reuse and concurrent calls cannot contaminate the next invocation.
// Encode accepts RGB T=1+4*n, H/W positive multiples of 8; mean only, no sample.
// Decode accepts z_dim,T,H,W and returns RGB,1+4*(T-1),8*H,8*W (unclamped).
// Reduced z_dim requires an explicit scale. Defaults use production constants.
Result<VaeTensor> vae_encode(const VaeTensor&, const VaeEncoderWeights&,
                            const VaeConfig& = {}, const VaeScale& = vae_default_scale(),
                            const VaeOptions& = {});
Result<VaeTensor> vae_decode(const VaeTensor&, const VaeDecoderWeights&,
                            const VaeConfig& = {}, const VaeScale& = vae_default_scale(),
                            const VaeOptions& = {});

}  // namespace zethus::models::wan22
