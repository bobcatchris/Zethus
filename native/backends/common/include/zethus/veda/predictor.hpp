// The Veda predictor's scores, on the host: the numbers the tile tables are chosen from.
//
// The rule is `backend/engine/models/minimax_h3/veda/attention.py::PredictorHead.forward` read over the checkpoint's
// ConvRot INT8 weights (`backend/engine/shared/qtypes/int8_convrot.py`):
//
//   * a tile's pooled [3 * 128] features are rounded to bf16 and rotated in groups of
//     `convrot_group_size(3 * 128)` = 64 by the group Hadamard `kron(kron(h4, h4), h4) * 64 ** -0.5`, where h4 is
//     Zethus's [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] and not the Sylvester form;
//   * `proj_q` and `proj_k` are [128, 384] INT8 with one FP32 scale per output row: the operand the matmul sees is
//     (INT8 x scale) rounded to bf16, the product accumulates in FP32 and its result is rounded to bf16 once, which
//     is what a bf16 matmul does;
//   * the pooled mean of the first 128 channels rides on that result as the residual, and from there `q_hat` and
//     `k_hat` are FP32;
//   * the score of a tile pair is their FP32 dot product divided by sqrt(128).
//
// Where bit identity holds, and where it does not: the rotation is bit exact whatever the summation order, because
// every Hadamard entry is +/- 1/8 and every feature is a bf16 value, so each product and the whole 64-term sum are
// exactly representable in FP32 and the bf16 rounding sees the same number. From the projection onward the contract is
// a tolerance, not equality: torch blocks its accumulation differently, so the last bits of `q_hat` and of the scores
// can differ. What has to hold is the table, and a score that differs only flips an entry when it straddles a top-k
// boundary; the golden test reports the score distance and the table distance separately.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::veda {

inline constexpr std::int64_t kPredictorHeadDim = 128;               // zethus::kAttnHeadDim
inline constexpr std::int64_t kPredictorFeatures = 3 * kPredictorHeadDim;
inline constexpr std::int64_t kPredictorGroup = 64;                  // convrot_group_size(kPredictorFeatures)

struct PredictorWeights {
  std::int64_t heads{0};
  const std::int8_t* wq{nullptr};  // [heads, 128, 384] row-major
  const float* scale_q{nullptr};   // [heads, 128], one FP32 scale per output row
  const std::int8_t* wk{nullptr};
  const float* scale_k{nullptr};
};

struct Prediction {
  std::vector<std::uint16_t> rotated_q;  // bf16 bits, [heads * tiles, 384]
  std::vector<std::uint16_t> rotated_k;
  std::vector<float> q_hat;              // [heads * tiles, 128]
  std::vector<float> k_hat;
  std::vector<float> scores;             // [heads, tiles, tiles]
};

// One row set: features [rows, 384] FP32, each group of 64 features rotated by the group Hadamard and rounded to
// bf16. `features` is read as the pool wrote it; the rounding to bf16 is the engine's `.to(torch.bfloat16)`.
Result<std::vector<std::uint16_t>> rotate_features(const float* features, std::int64_t rows);

// `features_q` and `features_k` are [heads, tiles, 384] FP32 (what zethus::veda::pool_features produces) and the
// weights are per (head, layer). The scores are [heads, tiles, tiles], the shape selection consumes.
Result<Prediction> predict_scores(const PredictorWeights& weights, const float* features_q, const float* features_k,
                                  std::int64_t heads, std::int64_t tiles);

// The same scores when the projection weights are already the matmul's operands: `wq` and `wk` are bf16 bit patterns, [heads, 128,
// 384] each, which is what DEQUANT_INT8 writes with a BF16 result over the checkpoint's INT8 rows (the product and the one rounding
// `dequant_weight` makes). `rotate` is the ConvRot group rotation of the features (a ConvRot checkpoint) or only their rounding to
// bf16 (a predictor that is not rotated). This is the host reference of the TILE_SCORES operation (ABI 1.7), and `predict_scores`
// over INT8 weights is the same computation with the decode inside it: for the same weights the two agree bit for bit.
Result<Prediction> predict_scores_bf16(const std::uint16_t* wq, const std::uint16_t* wk, const float* features_q,
                                       const float* features_k, std::int64_t heads, std::int64_t tiles, bool rotate);

}  // namespace zethus::veda
