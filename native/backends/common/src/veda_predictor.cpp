// The Veda predictor's scores. See zethus/veda/predictor.hpp.
#include "zethus/veda/predictor.hpp"

#include <array>
#include <cmath>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::veda {
namespace {

// `int8_convrot._regular_hadamard`: h4 is Zethus's checkpoint form, not the Sylvester H4, and a group of 64 is
// kron(kron(h4, h4), h4) scaled by 64 ** -0.5 = 1/8. torch.kron nests the earlier factor on the outside, so a base-4
// digit of a row index pairs with the same level of the nest for the column index; the three factors commute, so the
// digits can be read least significant first. Every entry is +/- 1/8, which bf16 holds exactly, so the Hadamard is
// the same matrix in the engine's bf16 tensor and here.
constexpr std::array<std::int8_t, 16> kHadamardH4{1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1};

std::array<float, kPredictorGroup * kPredictorGroup> group_hadamard() {
  std::array<float, kPredictorGroup * kPredictorGroup> h{};
  for (std::int64_t row = 0; row < kPredictorGroup; ++row) {
    for (std::int64_t col = 0; col < kPredictorGroup; ++col) {
      std::int64_t r = row;
      std::int64_t c = col;
      float sign = 1.0F;
      while (r != 0 || c != 0) {
        sign *= static_cast<float>(kHadamardH4[static_cast<std::size_t>((r % 4) * 4 + (c % 4))]);
        r /= 4;
        c /= 4;
      }
      h[static_cast<std::size_t>(row * kPredictorGroup + col)] = sign * 0.125F;
    }
  }
  return h;
}

// One head's dequantised weight as the matmul sees it: (INT8 x FP32 row scale) rounded to bf16, kept as float because
// a bf16 value is exactly representable in FP32. [128, 384].
std::vector<float> dequant_weight(const std::int8_t* w, const float* scale) {
  std::vector<float> out(static_cast<std::size_t>(kPredictorHeadDim * kPredictorFeatures));
  for (std::int64_t row = 0; row < kPredictorHeadDim; ++row) {
    const float s = scale[row];
    for (std::int64_t col = 0; col < kPredictorFeatures; ++col) {
      out[static_cast<std::size_t>(row * kPredictorFeatures + col)] =
          bf16_to_f32(f32_to_bf16(static_cast<float>(w[row * kPredictorFeatures + col]) * s));
    }
  }
  return out;
}

// rotated [rows, 384] bf16 x weight [128, 384] bf16, FP32 accumulation rounded to bf16 once (a bf16 matmul), then the
// pooled mean of the first 128 channels added back in FP32 as the residual.
void project_head(const std::uint16_t* rotated, const float* weight, const float* features, std::int64_t tiles,
                  float* out) {
  for (std::int64_t tile = 0; tile < tiles; ++tile) {
    const std::uint16_t* bits = rotated + static_cast<std::size_t>(tile * kPredictorFeatures);
    float in[kPredictorFeatures];
    for (std::int64_t c = 0; c < kPredictorFeatures; ++c) in[c] = bf16_to_f32(bits[c]);
    float* row = out + static_cast<std::size_t>(tile * kPredictorHeadDim);
    for (std::int64_t o = 0; o < kPredictorHeadDim; ++o) {
      const float* w = weight + static_cast<std::size_t>(o * kPredictorFeatures);
      float acc = 0.0F;
      for (std::int64_t c = 0; c < kPredictorFeatures; ++c) {
        acc += in[c] * w[c];
      }
      row[o] = bf16_to_f32(f32_to_bf16(acc)) + features[static_cast<std::size_t>(tile * kPredictorFeatures + o)];
    }
  }
}

}  // namespace

Result<std::vector<std::uint16_t>> rotate_features(const float* features, std::int64_t rows) {
  if (features == nullptr) return make_error(Errc::InvalidArgument, "veda predictor: the features are null");
  if (rows <= 0) return make_error(Errc::InvalidArgument, strf("veda predictor: %lld rows", static_cast<long long>(rows)));
  const std::array<float, kPredictorGroup * kPredictorGroup> h = group_hadamard();
  std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * kPredictorFeatures));
  for (std::int64_t row = 0; row < rows; ++row) {
    const float* in = features + static_cast<std::size_t>(row * kPredictorFeatures);
    std::uint16_t* write = out.data() + static_cast<std::size_t>(row * kPredictorFeatures);
    for (std::int64_t group = 0; group < kPredictorFeatures / kPredictorGroup; ++group) {
      float part[kPredictorGroup];
      for (std::int64_t c = 0; c < kPredictorGroup; ++c) {
        part[c] = bf16_to_f32(f32_to_bf16(in[group * kPredictorGroup + c]));  // the engine's .to(torch.bfloat16)
      }
      for (std::int64_t col = 0; col < kPredictorGroup; ++col) {
        float acc = 0.0F;
        for (std::int64_t c = 0; c < kPredictorGroup; ++c) {
          acc += part[c] * h[static_cast<std::size_t>(c * kPredictorGroup + col)];
        }
        write[group * kPredictorGroup + col] = f32_to_bf16(acc);
      }
    }
  }
  return out;
}

namespace {

// The operand of a predictor that is not rotated: each feature rounded to bf16, the engine's `.to(torch.bfloat16)`, and nothing else.
Result<std::vector<std::uint16_t>> round_features(const float* features, std::int64_t rows) {
  if (features == nullptr) return make_error(Errc::InvalidArgument, "veda predictor: the features are null");
  if (rows <= 0) return make_error(Errc::InvalidArgument, strf("veda predictor: %lld rows", static_cast<long long>(rows)));
  std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * kPredictorFeatures));
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(features[i]);
  return out;
}

// What both entry points share: the rotation of the features (or their rounding), the projection of every head by the weight
// operand `weight_for(head, query)` (floats, [128, 384], the value a bf16 operand holds), and the scaled dot products. The decode of
// the weights is the one thing that differs between them, and it stays outside, so for the same operand values the scores are the
// same bits whichever way the weights arrived.
template <class WeightFor>
Result<Prediction> predict_with(const WeightFor& weight_for, const float* features_q, const float* features_k,
                                std::int64_t heads, std::int64_t tiles, bool rotate) {
  Prediction out;
  const std::int64_t rows = heads * tiles;
  Result<std::vector<std::uint16_t>> rotated_q = rotate ? rotate_features(features_q, rows) : round_features(features_q, rows);
  if (!rotated_q) return rotated_q.error();
  Result<std::vector<std::uint16_t>> rotated_k = rotate ? rotate_features(features_k, rows) : round_features(features_k, rows);
  if (!rotated_k) return rotated_k.error();
  out.rotated_q = std::move(rotated_q.value());
  out.rotated_k = std::move(rotated_k.value());
  out.q_hat.assign(static_cast<std::size_t>(rows * kPredictorHeadDim), 0.0F);
  out.k_hat.assign(static_cast<std::size_t>(rows * kPredictorHeadDim), 0.0F);
  for (std::int64_t head = 0; head < heads; ++head) {
    const std::vector<float> wq = weight_for(head, true);
    const std::vector<float> wk = weight_for(head, false);
    const float* features = features_q + static_cast<std::size_t>(head * tiles * kPredictorFeatures);
    project_head(out.rotated_q.data() + static_cast<std::size_t>(head * tiles * kPredictorFeatures), wq.data(), features,
                 tiles, out.q_hat.data() + static_cast<std::size_t>(head * tiles * kPredictorHeadDim));
    features = features_k + static_cast<std::size_t>(head * tiles * kPredictorFeatures);
    project_head(out.rotated_k.data() + static_cast<std::size_t>(head * tiles * kPredictorFeatures), wk.data(), features,
                 tiles, out.k_hat.data() + static_cast<std::size_t>(head * tiles * kPredictorHeadDim));
  }
  // PredictorHead.forward: the scaled dot product of the two, in FP32, over the video tiles only.
  const float divisor = static_cast<float>(std::sqrt(static_cast<double>(kPredictorHeadDim)));
  out.scores.assign(static_cast<std::size_t>(rows * tiles), 0.0F);
  for (std::int64_t head = 0; head < heads; ++head) {
    const float* q = out.q_hat.data() + static_cast<std::size_t>(head * tiles * kPredictorHeadDim);
    const float* k = out.k_hat.data() + static_cast<std::size_t>(head * tiles * kPredictorHeadDim);
    float* scores = out.scores.data() + static_cast<std::size_t>(head * tiles * tiles);
    for (std::int64_t i = 0; i < tiles; ++i) {
      for (std::int64_t j = 0; j < tiles; ++j) {
        float acc = 0.0F;
        for (std::int64_t d = 0; d < kPredictorHeadDim; ++d) {
          acc += q[static_cast<std::size_t>(i * kPredictorHeadDim + d)] * k[static_cast<std::size_t>(j * kPredictorHeadDim + d)];
        }
        scores[static_cast<std::size_t>(i * tiles + j)] = acc / divisor;
      }
    }
  }
  return out;
}

}  // namespace

Result<Prediction> predict_scores(const PredictorWeights& weights, const float* features_q, const float* features_k,
                                  std::int64_t heads, std::int64_t tiles) {
  if (weights.wq == nullptr || weights.wk == nullptr || weights.scale_q == nullptr || weights.scale_k == nullptr ||
      features_q == nullptr || features_k == nullptr) {
    return make_error(Errc::InvalidArgument, "veda predictor: a weight or a feature set is null");
  }
  if (heads <= 0 || tiles <= 0) {
    return make_error(Errc::InvalidArgument,
                      strf("veda predictor: %lld heads over %lld tiles", static_cast<long long>(heads),
                           static_cast<long long>(tiles)));
  }
  if (weights.heads != heads) {
    return make_error(Errc::InvalidArgument,
                      strf("veda predictor: %lld weight heads for %lld feature heads", static_cast<long long>(weights.heads),
                           static_cast<long long>(heads)));
  }
  const auto decode = [&](std::int64_t head, bool query) {
    const std::int8_t* w = query ? weights.wq : weights.wk;
    const float* scale = query ? weights.scale_q : weights.scale_k;
    return dequant_weight(w + static_cast<std::size_t>(head * kPredictorHeadDim * kPredictorFeatures),
                          scale + static_cast<std::size_t>(head * kPredictorHeadDim));
  };
  return predict_with(decode, features_q, features_k, heads, tiles, true);
}

Result<Prediction> predict_scores_bf16(const std::uint16_t* wq, const std::uint16_t* wk, const float* features_q,
                                       const float* features_k, std::int64_t heads, std::int64_t tiles, bool rotate) {
  if (wq == nullptr || wk == nullptr || features_q == nullptr || features_k == nullptr) {
    return make_error(Errc::InvalidArgument, "veda predictor: a weight or a feature set is null");
  }
  if (heads <= 0 || tiles <= 0) {
    return make_error(Errc::InvalidArgument,
                      strf("veda predictor: %lld heads over %lld tiles", static_cast<long long>(heads),
                           static_cast<long long>(tiles)));
  }
  // A bf16 operand is exactly a float32 whose low sixteen bits are zero, so widening it is the value the matmul sees.
  const auto widen = [&](std::int64_t head, bool query) {
    const std::uint16_t* w = (query ? wq : wk) + static_cast<std::size_t>(head * kPredictorHeadDim * kPredictorFeatures);
    std::vector<float> out(static_cast<std::size_t>(kPredictorHeadDim * kPredictorFeatures));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(w[i]);
    return out;
  };
  return predict_with(widen, features_q, features_k, heads, tiles, rotate);
}

}  // namespace zethus::veda
