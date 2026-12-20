// The host reference math of a Wan 2.2 transformer block (Z-832). See wan22_block.hpp for the shapes
// and the Zethus lines each kernel mirrors. float32 throughout; the rotary table is built in double and
// stored float32 so the angles are exact, then the rotation runs float32 as the engine's fp32 RoPE does.
#include "zethus/models/wan22_block.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace zethus::models::wan22 {
namespace {

constexpr float kGeluCoeff = 0.044715f;
const double kSqrt2OverPi = std::sqrt(2.0 / 3.14159265358979323846);

// y = x . W^T + bias for a LinearWeights, deriving the dims from the stored out/in.
void proj(const LinearWeights& lw, const float* x, std::uint32_t rows, float* y) {
  linear(x, lw.weight.data(), lw.bias.empty() ? nullptr : lw.bias.data(), rows, lw.in, lw.out, y);
}

}  // namespace

void rms_norm(const float* x, const float* weight, float eps, std::uint32_t rows, std::uint32_t dim, float* out) {
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<std::size_t>(r) * dim;
    float* orow = out + static_cast<std::size_t>(r) * dim;
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < dim; ++i) sum += xr[i] * xr[i];
    const float scale = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
    for (std::uint32_t i = 0; i < dim; ++i) orow[i] = xr[i] * scale * weight[i];
  }
}

void layer_norm(const float* x, const float* weight, const float* bias, float eps, std::uint32_t rows,
                std::uint32_t dim, float* out) {
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<std::size_t>(r) * dim;
    float* orow = out + static_cast<std::size_t>(r) * dim;
    float mean = 0.0f;
    for (std::uint32_t i = 0; i < dim; ++i) mean += xr[i];
    mean /= static_cast<float>(dim);
    float var = 0.0f;
    for (std::uint32_t i = 0; i < dim; ++i) {
      const float d = xr[i] - mean;
      var += d * d;
    }
    const float scale = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
    for (std::uint32_t i = 0; i < dim; ++i) {
      float v = (xr[i] - mean) * scale;
      if (weight != nullptr) v = v * weight[i] + bias[i];
      orow[i] = v;
    }
  }
}

float gelu_tanh(float x) noexcept {
  const float inner = static_cast<float>(kSqrt2OverPi) * (x + kGeluCoeff * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

RopeTables rope_tables(std::uint32_t f, std::uint32_t h, std::uint32_t w, const std::uint32_t rope_dims[3],
                       std::uint32_t head_dim, float theta) {
  RopeTables tables;
  tables.tokens = f * h * w;
  tables.head_dim = head_dim;
  tables.cos.resize(static_cast<std::size_t>(tables.tokens) * head_dim);
  tables.sin.resize(static_cast<std::size_t>(tables.tokens) * head_dim);
  const double log_theta = std::log(static_cast<double>(theta));
  for (std::uint32_t t = 0; t < f; ++t) {
    for (std::uint32_t y = 0; y < h; ++y) {
      for (std::uint32_t xx = 0; xx < w; ++xx) {
        const std::uint32_t s = (t * h + y) * w + xx;
        const double coord[3] = {static_cast<double>(t), static_cast<double>(y), static_cast<double>(xx)};
        std::uint32_t col = 0;
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
          const std::uint32_t d = rope_dims[axis];
          for (std::uint32_t j = 0; j < d / 2; ++j) {
            const double freq = std::exp(-log_theta * (2.0 * static_cast<double>(j) / static_cast<double>(d)));
            const double angle = coord[axis] * freq;
            const float c = static_cast<float>(std::cos(angle));
            const float sn = static_cast<float>(std::sin(angle));
            const std::size_t at = static_cast<std::size_t>(s) * head_dim + col;
            tables.cos[at] = c;
            tables.cos[at + 1] = c;
            tables.sin[at] = sn;
            tables.sin[at + 1] = sn;
            col += 2;
          }
        }
      }
    }
  }
  return tables;
}

void apply_rope(float* x, std::uint32_t tokens, std::uint32_t heads, std::uint32_t head_dim, const RopeTables& tables) {
  for (std::uint32_t s = 0; s < tokens; ++s) {
    const float* crow = tables.cos.data() + static_cast<std::size_t>(s) * head_dim;
    const float* srow = tables.sin.data() + static_cast<std::size_t>(s) * head_dim;
    for (std::uint32_t hd = 0; hd < heads; ++hd) {
      float* row = x + (static_cast<std::size_t>(s) * heads + hd) * head_dim;
      for (std::uint32_t j = 0; j < head_dim / 2; ++j) {
        const float c = crow[2 * j];
        const float sn = srow[2 * j];
        const float x0 = row[2 * j];
        const float x1 = row[2 * j + 1];
        row[2 * j] = x0 * c - x1 * sn;
        row[2 * j + 1] = x1 * c + x0 * sn;
      }
    }
  }
}

void sdpa(const float* q, const float* k, const float* v, std::uint32_t Sq, std::uint32_t Sk, std::uint32_t heads,
          std::uint32_t head_dim, float* out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(Sk);
  for (std::uint32_t hd = 0; hd < heads; ++hd) {
    for (std::uint32_t i = 0; i < Sq; ++i) {
      const float* qrow = q + (static_cast<std::size_t>(i) * heads + hd) * head_dim;
      float maxv = -std::numeric_limits<float>::infinity();
      for (std::uint32_t j = 0; j < Sk; ++j) {
        const float* krow = k + (static_cast<std::size_t>(j) * heads + hd) * head_dim;
        float dot = 0.0f;
        for (std::uint32_t d = 0; d < head_dim; ++d) dot += qrow[d] * krow[d];
        scores[j] = dot * scale;
        maxv = std::max(maxv, scores[j]);
      }
      float sum = 0.0f;
      for (std::uint32_t j = 0; j < Sk; ++j) {
        scores[j] = std::exp(scores[j] - maxv);
        sum += scores[j];
      }
      for (std::uint32_t j = 0; j < Sk; ++j) scores[j] /= sum;
      float* orow = out + (static_cast<std::size_t>(i) * heads + hd) * head_dim;
      for (std::uint32_t d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (std::uint32_t j = 0; j < Sk; ++j) {
          acc += scores[j] * v[(static_cast<std::size_t>(j) * heads + hd) * head_dim + d];
        }
        orow[d] = acc;
      }
    }
  }
}

void linear(const float* x, const float* W, const float* bias, std::uint32_t rows, std::uint32_t in,
            std::uint32_t out, float* y) {
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<std::size_t>(r) * in;
    float* yr = y + static_cast<std::size_t>(r) * out;
    for (std::uint32_t o = 0; o < out; ++o) {
      const float* wr = W + static_cast<std::size_t>(o) * in;
      float acc = bias != nullptr ? bias[o] : 0.0f;
      for (std::uint32_t i = 0; i < in; ++i) acc += xr[i] * wr[i];
      yr[o] = acc;
    }
  }
}

Status block_forward(const BlockWeights& weights, const BlockConfig& cfg, const float* x_in, const float* e,
                     const float* context, std::uint32_t context_tokens, std::uint32_t f, std::uint32_t h,
                     std::uint32_t w, float* x_out, const std::function<bool()>* cancel) {
  const std::uint32_t dim = cfg.dim;
  const std::uint32_t heads = cfg.num_heads;
  const std::uint32_t head_dim = cfg.head_dim();
  const std::uint32_t ffn = cfg.ffn_dim;
  const float eps = cfg.eps;
  const std::uint32_t S = f * h * w;
  const std::size_t sd = static_cast<std::size_t>(S) * dim;
  const std::size_t cd = static_cast<std::size_t>(context_tokens) * dim;
  const std::size_t sf = static_cast<std::size_t>(S) * ffn;

  const auto cancelled = [&]() { return cancel != nullptr && (*cancel)(); };
  if (cancelled()) return make_error(Errc::Cancelled, "wan22 block: cancelled before self-attention");

  std::vector<float> x(x_in, x_in + sd);  // the residual stream; x_in is not mutated

  // et = modulation + e, split into six dim-vectors e0..e5 (model.py:876).
  std::vector<float> et(static_cast<std::size_t>(6) * dim);
  for (std::size_t i = 0; i < et.size(); ++i) et[i] = weights.modulation[i] + e[i];
  const float* e0 = et.data();
  const float* e1 = et.data() + dim;
  const float* e2 = et.data() + 2 * static_cast<std::size_t>(dim);
  const float* e3 = et.data() + 3 * static_cast<std::size_t>(dim);
  const float* e4 = et.data() + 4 * static_cast<std::size_t>(dim);
  const float* e5 = et.data() + 5 * static_cast<std::size_t>(dim);

  // ---- self-attention (model.py:882-910) ----
  std::vector<float> xm(sd);
  layer_norm(x.data(), nullptr, nullptr, eps, S, dim, xm.data());  // norm1, no-affine
  for (std::uint32_t s = 0; s < S; ++s) {
    for (std::uint32_t d = 0; d < dim; ++d) {
      const std::size_t at = static_cast<std::size_t>(s) * dim + d;
      xm[at] = xm[at] * (1.0f + e1[d]) + e0[d];
    }
  }
  std::vector<float> q(sd), k(sd), v(sd), y(sd);
  proj(weights.self_q, xm.data(), S, q.data());
  proj(weights.self_k, xm.data(), S, k.data());
  proj(weights.self_v, xm.data(), S, v.data());
  rms_norm(q.data(), weights.self_norm_q.weight.data(), eps, S, dim, q.data());  // full dim, before the view
  rms_norm(k.data(), weights.self_norm_k.weight.data(), eps, S, dim, k.data());
  const RopeTables tables = rope_tables(f, h, w, kRopeDims, head_dim);
  apply_rope(q.data(), S, heads, head_dim, tables);  // [S, dim] is [S, heads, head_dim] contiguous
  apply_rope(k.data(), S, heads, head_dim, tables);
  sdpa(q.data(), k.data(), v.data(), S, S, heads, head_dim, y.data());
  proj(weights.self_o, y.data(), S, q.data());  // q is dead after sdpa; reuse it for the o output
  for (std::uint32_t s = 0; s < S; ++s) {
    for (std::uint32_t d = 0; d < dim; ++d) {
      const std::size_t at = static_cast<std::size_t>(s) * dim + d;
      x[at] += e2[d] * q[at];
    }
  }

  if (cancelled()) return make_error(Errc::Cancelled, "wan22 block: cancelled before cross-attention");

  // ---- cross-attention (model.py:919-924): norm3 affine, no RoPE, unmodulated ----
  std::vector<float> y3(sd), cq(sd), ck(cd), cv(cd), yc(sd);
  layer_norm(x.data(), weights.norm3.weight.data(), weights.norm3.bias.data(), eps, S, dim, y3.data());
  proj(weights.cross_q, y3.data(), S, cq.data());
  rms_norm(cq.data(), weights.cross_norm_q.weight.data(), eps, S, dim, cq.data());
  proj(weights.cross_k, context, context_tokens, ck.data());
  proj(weights.cross_v, context, context_tokens, cv.data());
  rms_norm(ck.data(), weights.cross_norm_k.weight.data(), eps, context_tokens, dim, ck.data());
  sdpa(cq.data(), ck.data(), cv.data(), S, context_tokens, heads, head_dim, yc.data());
  proj(weights.cross_o, yc.data(), S, cq.data());  // cq is dead after sdpa; reuse it for the o output
  for (std::size_t at = 0; at < sd; ++at) x[at] += cq[at];

  if (cancelled()) return make_error(Errc::Cancelled, "wan22 block: cancelled before ffn");

  // ---- ffn (model.py:948-989) ----
  std::vector<float> y2(sd), up(sf);
  layer_norm(x.data(), nullptr, nullptr, eps, S, dim, y2.data());  // norm2, no-affine
  for (std::uint32_t s = 0; s < S; ++s) {
    for (std::uint32_t d = 0; d < dim; ++d) {
      const std::size_t at = static_cast<std::size_t>(s) * dim + d;
      y2[at] = y2[at] * (1.0f + e4[d]) + e3[d];
    }
  }
  proj(weights.ffn_up, y2.data(), S, up.data());
  for (std::size_t i = 0; i < sf; ++i) up[i] = gelu_tanh(up[i]);
  proj(weights.ffn_down, up.data(), S, y2.data());  // y2 is dead after the up projection; reuse for down
  for (std::uint32_t s = 0; s < S; ++s) {
    for (std::uint32_t d = 0; d < dim; ++d) {
      const std::size_t at = static_cast<std::size_t>(s) * dim + d;
      x[at] += e5[d] * y2[at];
    }
  }

  if (cancelled()) return make_error(Errc::Cancelled, "wan22 block: cancelled after ffn");

  std::copy(x.begin(), x.end(), x_out);
  return Status{};
}

}  // namespace zethus::models::wan22