#include "zethus/backend/host_ops.hpp"

#include "zethus/backend/attn_bind.hpp"
#include "zethus/backend/host_attn.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/w4a8.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus/veda/predictor.hpp"

namespace zethus::backend {
namespace {

// Loads n elements starting at element `first` of a tensor of type t into float32.
void load_row(DType t, const void* base, std::uint64_t first, std::uint64_t n, float* out) noexcept {
  switch (t) {
    case DType::F32: {
      std::memcpy(out, static_cast<const float*>(base) + first, static_cast<std::size_t>(n) * sizeof(float));
      break;
    }
    case DType::BF16: {
      const auto* p = static_cast<const std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
      break;
    }
    case DType::F16: {
      const auto* p = static_cast<const std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
      break;
    }
    default: break;  // never reached: host_ops_supports() admits only the three types above
  }
}

// Rounds n float32 values to type t (nearest even) and stores them from element `first`.
void store_row(DType t, void* base, std::uint64_t first, std::uint64_t n, const float* in) noexcept {
  switch (t) {
    case DType::F32: {
      std::memcpy(static_cast<float*>(base) + first, in, static_cast<std::size_t>(n) * sizeof(float));
      break;
    }
    case DType::BF16: {
      auto* p = static_cast<std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) p[i] = f32_to_bf16(in[i]);
      break;
    }
    case DType::F16: {
      auto* p = static_cast<std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) p[i] = f32_to_f16(in[i]);
      break;
    }
    default: break;
  }
}

// A float32 rounded to type t (nearest even): the value a store followed by a load gives.
float round_to(DType t, float v) noexcept {
  switch (t) {
    case DType::BF16: return bf16_to_f32(f32_to_bf16(v));
    case DType::F16: return f16_to_f32(f32_to_f16(v));
    default: return v;
  }
}

std::vector<float> load_vector(DType t, const void* base, std::uint64_t n) {
  std::vector<float> out(static_cast<std::size_t>(n));
  load_row(t, base, 0, n, out.data());
  return out;
}

constexpr float kGeluScale = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kGeluCubic = 0.044715f;

inline float gelu_tanh(float x) noexcept {
  const float inner = kGeluScale * (x + kGeluCubic * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float sigmoid(float g) noexcept { return 1.0f / (1.0f + std::exp(-g)); }

Status run_row_norm(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::size_t at = 2;
  std::vector<float> weight, scale, shift;
  if (p.has(ZETHUS_ROWNORM_WEIGHT)) weight = load_vector(p.aux_dtype, o.ptr[at++], cols);
  if (p.has(ZETHUS_ROWNORM_SCALE)) scale = load_vector(p.aux_dtype, o.ptr[at++], cols);
  if (p.has(ZETHUS_ROWNORM_SHIFT)) shift = load_vector(p.aux_dtype, o.ptr[at++], cols);
  const bool rms = p.has(ZETHUS_ROWNORM_RMS);
  const bool l2_clamp = p.has(ZETHUS_ROWNORM_L2_CLAMP);
  const bool layernorm = p.has(ZETHUS_ROWNORM_LAYERNORM);
  const float sqrt_cols = l2_clamp ? std::sqrt(static_cast<float>(cols)) : 1.0f;
  const bool plus_one = p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE);
  const bool silu = p.has(ZETHUS_ROWNORM_SILU);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    float inv = 1.0f, denominator = 1.0f, mean_val = 0.0f;
    if (layernorm) {
      double sum = 0.0;
      for (float v : row) sum += static_cast<double>(v);
      const double mean = sum / static_cast<double>(cols);
      mean_val = static_cast<float>(mean);
      double sq = 0.0;
      for (float v : row) {
        const double d = static_cast<double>(v) - mean;
        sq += d * d;
      }
      inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(cols) + static_cast<double>(p.eps)));
    } else if (rms || l2_clamp) {
      double sum = 0.0;
      for (float v : row) sum += static_cast<double>(v) * static_cast<double>(v);
      if (rms) {
        const float mean = static_cast<float>(sum / static_cast<double>(cols));
        inv = 1.0f / std::sqrt(mean + p.eps);
      } else {
        denominator = std::max(std::sqrt(static_cast<float>(sum)), p.eps);
      }
    }
    for (std::size_t c = 0; c < row.size(); ++c) {
      float v = row[c];
      if (layernorm) v = (v - mean_val) * inv;
      if (rms) v *= inv;
      // Wan normalizes first, then multiplies by sqrt(C), then gamma: keep the float32 rounding points.
      if (l2_clamp) {
        v /= denominator;
        v *= sqrt_cols;
      }
      if (!weight.empty()) v *= weight[c];
      if (!scale.empty()) v *= plus_one ? 1.0f + scale[c] : scale[c];
      if (!shift.empty()) v += shift[c];
      if (silu) v *= sigmoid(v);
      row[c] = v;
    }
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_bias_add(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const std::vector<float> bias = load_vector(p.aux_dtype, o.ptr[2], cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (std::size_t c = 0; c < row.size(); ++c) row[c] += bias[c];
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_gelu_tanh(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (float& v : row) v = gelu_tanh(v);
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_softmax_rows(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const DType out_type = p.has(ZETHUS_SOFTMAX_OUTPUT_AUX) ? p.aux_dtype : p.dtype;
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    float peak = row[0];
    for (float v : row) peak = v > peak ? v : peak;
    double sum = 0.0;
    for (float& v : row) {
      v = std::exp(v - peak);
      sum += static_cast<double>(v);
    }
    const float denominator = static_cast<float>(sum);
    for (float& v : row) v /= denominator;
    store_row(out_type, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_heads_split(const OpProblem& p, const OpOperands& o) {
  const auto tokens = static_cast<std::uint64_t>(p.rows);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto d = static_cast<std::uint64_t>(p.head_dim);
  const bool rope = p.has(ZETHUS_HEADS_SPLIT_ROPE);
  const std::uint64_t half = d / 2;
  std::vector<float> in(static_cast<std::size_t>(d)), out(static_cast<std::size_t>(d));
  std::vector<float> cosv(static_cast<std::size_t>(half)), sinv(static_cast<std::size_t>(half));
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      load_row(p.dtype, o.ptr[0], t * heads * d + h * d, d, in.data());
      const std::uint64_t destination = (h * tokens + t) * d;
      if (!rope) {
        store_row(p.dtype, o.ptr[1], destination, d, in.data());
        continue;
      }
      load_row(p.aux_dtype, o.ptr[2], (h * tokens + t) * half, half, cosv.data());
      load_row(p.aux_dtype, o.ptr[3], (h * tokens + t) * half, half, sinv.data());
      for (std::uint64_t i = 0; i < half; ++i) {
        const float a = in[i], b = in[half + i];
        out[i] = a * cosv[i] - b * sinv[i];
        out[half + i] = b * cosv[i] + a * sinv[i];
      }
      store_row(p.dtype, o.ptr[1], destination, d, out.data());
    }
  }
  return {};
}

Status run_heads_merge(const OpProblem& p, const OpOperands& o) {
  const auto tokens = static_cast<std::uint64_t>(p.rows);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto d = static_cast<std::uint64_t>(p.head_dim);
  const bool gated = p.has(ZETHUS_HEADS_MERGE_GATE);
  const bool gate_channel = p.has(ZETHUS_HEADS_MERGE_GATE_CHANNEL);
  std::vector<float> row(static_cast<std::size_t>(d));
  std::vector<float> gate_row(gate_channel ? static_cast<std::size_t>(d) : 0);
  float gate = 0.0f;
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      load_row(p.dtype, o.ptr[0], (h * tokens + t) * d, d, row.data());
      if (gate_channel) {
        load_row(p.aux_dtype, o.ptr[2], t * heads * d + h * d, d, gate_row.data());
        for (std::size_t c = 0; c < row.size(); ++c) row[c] *= p.scalar * sigmoid(gate_row[c]);
      } else if (gated) {
        load_row(p.aux_dtype, o.ptr[2], t * heads + h, 1, &gate);
        const float factor = p.scalar * sigmoid(gate);
        for (float& v : row) v *= factor;
      }
      store_row(p.dtype, o.ptr[1], t * heads * d + h * d, d, row.data());
    }
  }
  return {};
}

Status run_gated_residual(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const std::vector<float> gate = load_vector(p.aux_dtype, o.ptr[2], cols);
  std::vector<float> x(static_cast<std::size_t>(cols)), a(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, x.data());
    load_row(p.dtype, o.ptr[1], first, cols, a.data());
    for (std::size_t c = 0; c < x.size(); ++c) x[c] += a[c] * gate[c];
    store_row(p.dtype, o.ptr[3], first, cols, x.data());
  }
  return {};
}

Status run_add(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> x(static_cast<std::size_t>(cols)), a(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, x.data());
    load_row(p.dtype, o.ptr[1], first, cols, a.data());
    for (std::size_t c = 0; c < x.size(); ++c) x[c] += a[c];
    store_row(p.dtype, o.ptr[2], first, cols, x.data());
  }
  return {};
}

// Moves every element of x to its place in y; the elements are copied as they are (2 or 4 bytes each), so the type does not matter.
Status run_depth_to_space(const OpProblem& p, const OpOperands& o) {
  const OpGeometry& g = p.geometry;
  const std::size_t element = dtype_size(p.dtype);
  const auto* x = static_cast<const unsigned char*>(o.ptr[0]);
  auto* y = static_cast<unsigned char*>(o.ptr[1]);
  const std::int64_t s0 = g.stride[0], s1 = g.stride[1], s2 = g.stride[2];
  const std::int64_t drop = p.has(ZETHUS_DEPTH_TO_SPACE_DROP_FIRST) ? 1 : 0;
  const bool width_first = p.has(ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST);
  const std::int64_t channels = g.channels_out;
  for (std::int64_t t = 0; t < g.extent[0]; ++t) {
    for (std::int64_t h = 0; h < g.extent[1]; ++h) {
      for (std::int64_t w = 0; w < g.extent[2]; ++w) {
        const std::int64_t source = ((t * g.extent[1] + h) * g.extent[2] + w) * g.channels_in;
        for (std::int64_t a = 0; a < s0; ++a) {
          const std::int64_t frame = t * s0 + a - drop;
          if (frame < 0) continue;
          for (std::int64_t b = 0; b < s1; ++b) {
            for (std::int64_t q = 0; q < s2; ++q) {
              const std::int64_t row = h * s1 + b, column = w * s2 + q;
              const std::int64_t destination = ((frame * g.out_extent[1] + row) * g.out_extent[2] + column) * channels;
              for (std::int64_t c = 0; c < channels; ++c) {
                const std::int64_t channel = width_first ? ((c * s0 + a) * s2 + q) * s1 + b : ((c * s0 + a) * s1 + b) * s2 + q;
                std::memcpy(y + static_cast<std::size_t>(destination + c) * element, x + static_cast<std::size_t>(source + channel) * element,
                            element);
              }
            }
          }
        }
      }
    }
  }
  return {};
}

// A tensor of `count` elements of type t as float32.
std::vector<float> load_all(DType t, const void* base, std::uint64_t count) {
  std::vector<float> out(static_cast<std::size_t>(count));
  load_row(t, base, 0, count, out.data());
  return out;
}

// Runs body(first, last) over [0, count) in contiguous pieces, on several threads when the work is large. Every piece writes its own
// outputs and reads nothing another piece writes, so the result does not depend on how the work is cut.
template <class Body>
void parallel_pieces(std::int64_t count, double work, Body body) {
  unsigned threads = std::thread::hardware_concurrency();
  threads = std::min(threads == 0 ? 1u : threads, 16u);
  if (work < 2.0e7 || count < 2 || threads < 2) {
    body(std::int64_t{0}, count);
    return;
  }
  const std::int64_t pieces = std::min<std::int64_t>(count, static_cast<std::int64_t>(threads) * 4);
  std::atomic<std::int64_t> next{0};
  // A body that throws (its scratch vectors can throw std::bad_alloc) must not leave a worker: an exception leaving a std::thread function is
  // std::terminate, and one leaving this function with the pool joinable is too. The first one is kept, the other workers take no further
  // piece, and it is rethrown after the joins: the caller sees the exception the serial path above gives.
  std::exception_ptr failure;
  std::mutex failure_mutex;
  const auto worker = [&]() {
    for (;;) {
      const std::int64_t piece = next.fetch_add(1);
      if (piece >= pieces) return;
      const std::int64_t first = count * piece / pieces, last = count * (piece + 1) / pieces;
      try {
        body(first, last);
      } catch (...) {
        {
          const std::lock_guard<std::mutex> lock(failure_mutex);
          if (!failure) failure = std::current_exception();
        }
        next.store(pieces);
        return;
      }
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker);
  worker();
  for (std::thread& t : pool) t.join();
  if (failure) std::rethrow_exception(failure);
}

// The sum of a convolution in double: one output element is the bias plus the products of its window, taken in a fixed order
// (taps in order, channels in order), then rounded once to the output type.
Status run_conv(const OpProblem& p, const OpOperands& o) {
  const OpGeometry& g = p.geometry;
  const std::int64_t cin = g.channels_in, cout = g.channels_out;
  const std::int64_t cin_group = cin / g.groups, cout_group = cout / g.groups;
  const std::int64_t taps = g.kernel[0] * g.kernel[1] * g.kernel[2];
  const std::int64_t positions_in = g.extent[0] * g.extent[1] * g.extent[2];
  const std::int64_t positions_out = g.out_extent[0] * g.out_extent[1] * g.out_extent[2];

  const std::vector<float> x = load_all(p.dtype, o.ptr[0], static_cast<std::uint64_t>(positions_in * cin));
  const std::vector<float> weight = load_all(p.aux_dtype, o.ptr[2], static_cast<std::uint64_t>(cout * taps * cin_group));
  std::vector<float> bias;
  if (p.has(ZETHUS_CONV_BIAS)) bias = load_all(p.aux_dtype, o.ptr[3], static_cast<std::uint64_t>(cout));
  const bool replicate[3] = {p.has(ZETHUS_CONV_REPLICATE_AXIS0), p.has(ZETHUS_CONV_REPLICATE_AXIS1), p.has(ZETHUS_CONV_REPLICATE_AXIS2)};
  const bool reflect[3] = {p.has(ZETHUS_CONV_REFLECT_AXIS0), p.has(ZETHUS_CONV_REFLECT_AXIS1), p.has(ZETHUS_CONV_REFLECT_AXIS2)};

  const double work = static_cast<double>(positions_out) * static_cast<double>(cout) * static_cast<double>(taps) * static_cast<double>(cin_group);
  parallel_pieces(positions_out, work, [&](std::int64_t first, std::int64_t last) {
    std::vector<const float*> window(static_cast<std::size_t>(taps));  // the input row of each tap that reads one, in tap order
    std::vector<std::int64_t> window_tap(static_cast<std::size_t>(taps));
    std::vector<float> row(static_cast<std::size_t>(cout));
    for (std::int64_t position = first; position < last; ++position) {
      const std::int64_t o2 = position % g.out_extent[2];
      const std::int64_t o1 = (position / g.out_extent[2]) % g.out_extent[1];
      const std::int64_t o0 = position / (g.out_extent[2] * g.out_extent[1]);
      const std::int64_t origin[3] = {o0 * g.stride[0] - g.pad_before[0], o1 * g.stride[1] - g.pad_before[1], o2 * g.stride[2] - g.pad_before[2]};
      std::size_t reads = 0;
      std::int64_t tap = 0;
      for (std::int64_t k0 = 0; k0 < g.kernel[0]; ++k0) {
        for (std::int64_t k1 = 0; k1 < g.kernel[1]; ++k1) {
          for (std::int64_t k2 = 0; k2 < g.kernel[2]; ++k2, ++tap) {
            const std::int64_t at[3] = {origin[0] + k0 * g.dilation[0], origin[1] + k1 * g.dilation[1], origin[2] + k2 * g.dilation[2]};
            std::int64_t index[3];
            bool inside = true;
            for (int a = 0; a < 3; ++a) {
              index[a] = at[a];
              if (index[a] < 0 || index[a] >= g.extent[a]) {
                if (reflect[a]) {
                  // one mirror lands inside: the runner refuses a reflect pad of extent or more
                  index[a] = index[a] < 0 ? -index[a] : 2 * g.extent[a] - 2 - index[a];
                } else if (!replicate[a]) {
                  inside = false;
                  break;
                } else {
                  index[a] = std::clamp<std::int64_t>(index[a], 0, g.extent[a] - 1);
                }
              }
            }
            if (!inside) continue;  // zero padding: the tap contributes nothing
            window[reads] = x.data() + ((index[0] * g.extent[1] + index[1]) * g.extent[2] + index[2]) * cin;
            window_tap[reads] = tap;
            ++reads;
          }
        }
      }
      for (std::int64_t co = 0; co < cout; ++co) {
        const std::int64_t group = co / cout_group;
        const float* filter = weight.data() + co * taps * cin_group;
        double sum = 0.0;
        for (std::size_t r = 0; r < reads; ++r) {
          const float* in = window[r] + group * cin_group;
          const float* w = filter + window_tap[r] * cin_group;
          for (std::int64_t ci = 0; ci < cin_group; ++ci) sum += static_cast<double>(in[ci]) * static_cast<double>(w[ci]);
        }
        if (!bias.empty()) sum += static_cast<double>(bias[static_cast<std::size_t>(co)]);
        row[static_cast<std::size_t>(co)] = static_cast<float>(sum);
      }
      store_row(p.dtype, o.ptr[1], static_cast<std::uint64_t>(position * cout), static_cast<std::uint64_t>(cout), row.data());
    }
  });
  return {};
}

// The transposed convolution in the gather form of its ABI definition: an output position and a tap meet when
// (p + pad_before - k * dilation) is an exact multiple of stride; the quotient is the input position, clamped to
// the edge on either side with REPLICATE_AXIS. The sum is in double and rounded once, as in run_conv.
Status run_conv_transpose(const OpProblem& p, const OpOperands& o) {
  const OpGeometry& g = p.geometry;
  const std::int64_t cin = g.channels_in, cout = g.channels_out;
  const std::int64_t cin_group = cin / g.groups, cout_group = cout / g.groups;
  const std::int64_t taps = g.kernel[0] * g.kernel[1] * g.kernel[2];
  const std::int64_t positions_in = g.extent[0] * g.extent[1] * g.extent[2];
  const std::int64_t positions_out = g.out_extent[0] * g.out_extent[1] * g.out_extent[2];

  const std::vector<float> x = load_all(p.dtype, o.ptr[0], static_cast<std::uint64_t>(positions_in * cin));
  const std::vector<float> weight = load_all(p.aux_dtype, o.ptr[2], static_cast<std::uint64_t>(cin * taps * cout_group));
  std::vector<float> bias;
  if (p.has(ZETHUS_CONV_TRANSPOSE_BIAS)) bias = load_all(p.aux_dtype, o.ptr[3], static_cast<std::uint64_t>(cout));
  const bool replicate[3] = {p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0), p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1),
                             p.has(ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2)};

  const double work = static_cast<double>(positions_out) * static_cast<double>(cout) * static_cast<double>(taps) * static_cast<double>(cin_group);
  parallel_pieces(positions_out, work, [&](std::int64_t first, std::int64_t last) {
    std::vector<float> row(static_cast<std::size_t>(cout));
    for (std::int64_t position = first; position < last; ++position) {
      const std::int64_t o2 = position % g.out_extent[2];
      const std::int64_t o1 = (position / g.out_extent[2]) % g.out_extent[1];
      const std::int64_t o0 = position / (g.out_extent[2] * g.out_extent[1]);
      const std::int64_t out_at[3] = {o0, o1, o2};
      for (std::int64_t co = 0; co < cout; ++co) {
        const std::int64_t group = co / cout_group;
        double sum = 0.0;
        std::int64_t tap = 0;
        for (std::int64_t k0 = 0; k0 < g.kernel[0]; ++k0) {
          for (std::int64_t k1 = 0; k1 < g.kernel[1]; ++k1) {
            for (std::int64_t k2 = 0; k2 < g.kernel[2]; ++k2, ++tap) {
              const std::int64_t k[3] = {k0, k1, k2};
              std::int64_t index[3];
              bool meets = true;
              for (int a = 0; a < 3; ++a) {
                const std::int64_t numerator = out_at[a] + g.pad_before[a] - k[a] * g.dilation[a];
                if (numerator % g.stride[a] != 0) {
                  meets = false;
                  break;
                }
                index[a] = numerator / g.stride[a];  // exact; may be negative (a tap reaching before the first input)
                if (index[a] < 0 || index[a] >= g.extent[a]) {
                  if (!replicate[a]) {
                    meets = false;
                    break;
                  }
                  index[a] = std::clamp<std::int64_t>(index[a], 0, g.extent[a] - 1);
                }
              }
              if (!meets) continue;
              const float* in = x.data() + ((index[0] * g.extent[1] + index[1]) * g.extent[2] + index[2]) * cin + group * cin_group;
              const std::int64_t tap_offset = tap * cout_group + (co - group * cout_group);
              for (std::int64_t ci = 0; ci < cin_group; ++ci) {
                sum += static_cast<double>(in[ci]) * static_cast<double>(weight[static_cast<std::size_t>((group * cin_group + ci) * taps * cout_group + tap_offset)]);
              }
            }
          }
        }
        if (!bias.empty()) sum += static_cast<double>(bias[static_cast<std::size_t>(co)]);
        row[static_cast<std::size_t>(co)] = static_cast<float>(sum);
      }
      store_row(p.dtype, o.ptr[1], static_cast<std::uint64_t>(position * cout), static_cast<std::uint64_t>(cout), row.data());
    }
  });
  return {};
}

Status run_snake(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const std::vector<float> alpha = load_vector(p.aux_dtype, o.ptr[2], cols);
  const std::vector<float> beta = load_vector(p.aux_dtype, o.ptr[3], cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (std::size_t c = 0; c < row.size(); ++c) {
      const float s = std::sin(alpha[c] * row[c]);
      row[c] += s * s * beta[c];
    }
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_clamp(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (float& v : row) v = v < p.eps ? p.eps : (v > p.scalar ? p.scalar : v);  // a NaN fails both tests and stays NaN
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_mul(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> x(static_cast<std::size_t>(cols)), a(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, x.data());
    load_row(p.dtype, o.ptr[1], first, cols, a.data());
    for (std::size_t c = 0; c < x.size(); ++c) x[c] *= a[c];
    store_row(p.dtype, o.ptr[2], first, cols, x.data());
  }
  return {};
}

Status run_sqrt(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (float& v : row) v = std::sqrt(v);
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_log(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (float& v : row) v = std::log(v);
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

}  // namespace

bool host_ops_dtype_supported(DType type) noexcept {
  return type == DType::F32 || type == DType::BF16 || type == DType::F16;
}

Status host_ops_supports(const OpProblem& p) {
  if (p.kind == OpKind::DivRows || p.kind == OpKind::FiniteRows) {
    const DType aux = p.kind == OpKind::DivRows ? DType::F32 : DType::I32;
    if (p.dtype != DType::F32 || p.aux_dtype != aux) {
      return make_error(Errc::Unsupported, "DIV_ROWS and FINITE_ROWS require F32 activations and their declared auxiliary type");
    }
    auto buffers = op_buffers(p);
    if (!buffers) return std::move(buffers).take_error();
    if (op_max_elements(buffers.value()) > kOpInt32Elements) {
      return make_error(Errc::Unsupported, "DIV_ROWS and FINITE_ROWS exceed the 32-bit element-index limit");
    }
    return {};
  }
  if (p.kind == OpKind::DequantInt8) {  // int8 in, float32 scales, the result in any of the three float types (validate_op_desc checked)
    return {};
  }
  if (p.kind == OpKind::DequantQ6K) {  // Q6_K blocks in, the result in any of the three float types (validate_op_desc checked)
    return {};
  }
  if (p.kind == OpKind::Q4KGemv) {  // Q4_K blocks, the F32/BF16 vector and one result per row
    return {};
  }
  if (p.kind == OpKind::Q6KGemv) {  // Q6_K blocks, the F32/BF16 vector and one result per row
    return {};
  }
  if (p.kind == OpKind::Q4KGemm || p.kind == OpKind::Q6KGemm) {  // ABI 1.26: the same blocks, a batch of F32 vectors (heads)
    return {};
  }
  if (p.kind == OpKind::Q4KGemvSplit || p.kind == OpKind::Q6KGemvSplit) {  // ABI 1.26: the matvec, summed per block; out is pre-zeroed by the caller
    return {};
  }
  if (p.kind == OpKind::SiluMul) {  // ABI 1.26: three F32 tensors
    return {};
  }
  if (p.kind == OpKind::QwenGdnConv || p.kind == OpKind::QwenGdnHeads || p.kind == OpKind::QwenAttnPrep ||
      p.kind == OpKind::QwenAttnCore) {  // ABI 1.26: the Prompt+ fused stage references, all F32
    return {};
  }
  if (p.kind == OpKind::F32Gemm) {  // ABI 1.26: a dense F32 weight and a batch of F32 vectors
    return {};
  }
  if (p.kind == OpKind::DequantNvfp4) {  // NVFP4 codes and swizzled block scales in, the result in any of the three float types (validate_op_desc checked)
    return {};
  }
  if (p.kind == OpKind::DequantW4a8) {  // W4A8 indices, group scales and codebook in, int8 rows out (validate_op_desc checked the types)
    return {};
  }
  if (p.kind == OpKind::QuantNvfp4 || p.kind == OpKind::GemmNvfp4) {  // ABI 1.19: F32 or BF16 (validate_op_desc checked); the host reference is the definition
    return {};
  }
  if (p.kind == OpKind::RotateQuantInt8 || p.kind == OpKind::DequantAcc) {  // ABI 1.9: bf16 and int8 over float32 scales; int32 accumulators
    return {};
  }
  if (p.kind == OpKind::TileScores) {  // F32 features and scores over bf16 weights, 128-wide heads and 384 features (validate_op_desc checked)
    return {};
  }
  if (p.kind == OpKind::VsaSelect) {  // ABI 1.13: F32 scores, I32 tables, at most ZETHUS_VSA_SELECT_MAX_TILES tiles (validate_op_desc checked)
    return {};
  }
  if (op_is_attention(p.kind) || op_is_veda_tiles(p.kind)) {  // bf16 tensors, and I32 tables where there are tables
    if (p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("the host reference is written for bf16 attention tensors; %s is not one of them (%s)",
                                                dtype_name(p.dtype), describe_op(p).c_str()));
    }
    // FLASH_ATTN has no selection tables, so its aux dtype is not a type at all; the Veda operations and the sparse
    // attention read I32 tables.
    if ((p.kind == OpKind::VedaSparseAttn || op_is_veda_tiles(p.kind)) && p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported, strf("the host reference reads I32 selection tables; %s is not one of them (%s)",
                                                dtype_name(p.aux_dtype), describe_op(p).c_str()));
    }
    return {};
  }
  if (!host_ops_dtype_supported(p.dtype)) {
    return make_error(Errc::Unsupported, strf("the host reference stores operation tensors as F32, BF16 or F16; %s is not one of them (%s)",
                                              dtype_name(p.dtype), describe_op(p).c_str()));
  }
  if (op_uses_aux(p.kind, p.flags) && !host_ops_dtype_supported(p.aux_dtype)) {
    return make_error(Errc::Unsupported, strf("the host reference stores operation vectors as F32, BF16 or F16; %s is not one of them (%s)",
                                              dtype_name(p.aux_dtype), describe_op(p).c_str()));
  }
  return {};
}

// The three ABI 1.5 tile-order operations on the host reference: the same element mapping the ABI defines, no
// vectorisation, meant to be read. TRIP_POOL is the only one with arithmetic (its sums are float32, in row order).
Status run_gather_tiles(const OpProblem& p, const OpOperands& o) {
  const TileOrderGeometry& g = p.tiles;
  const auto* perm = static_cast<const std::int32_t*>(o.ptr[0]);
  const auto* x = static_cast<const std::uint16_t*>(o.ptr[1]);
  auto* out = static_cast<std::uint16_t*>(o.ptr[2]);
  const std::int64_t heads = p.heads, d = p.head_dim;
  for (std::int64_t slot = 0; slot < g.slots; ++slot) {
    const std::int32_t row = perm[slot];
    for (std::int64_t h = 0; h < heads; ++h) {
      std::uint16_t* dst = out + slot * g.out_stride + h * d;
      if (row < 0) {
        std::memset(dst, 0, static_cast<std::size_t>(d) * sizeof(std::uint16_t));
        continue;
      }
      const std::uint16_t* src = x + static_cast<std::int64_t>(row) * g.row_stride + (g.head_first + h) * d;
      std::memcpy(dst, src, static_cast<std::size_t>(d) * sizeof(std::uint16_t));
    }
  }
  return {};
}

Status run_scatter_tiles(const OpProblem& p, const OpOperands& o) {
  const TileOrderGeometry& g = p.tiles;
  const auto* perm = static_cast<const std::int32_t*>(o.ptr[0]);
  const auto* tiled = static_cast<const std::uint16_t*>(o.ptr[1]);
  auto* out = static_cast<std::uint16_t*>(o.ptr[2]);
  const std::int64_t heads = p.heads, d = p.head_dim;
  for (std::int64_t slot = 0; slot < g.slots; ++slot) {
    const std::int32_t row = perm[slot];
    const std::int64_t dest = row < 0 ? p.rows : row;  // padding goes to the spare row, rows
    for (std::int64_t h = 0; h < heads; ++h) {
      const std::uint16_t* src = tiled + slot * g.out_stride + h * d;
      std::uint16_t* dst = out + dest * g.row_stride + (g.head_first + h) * d;
      std::memcpy(dst, src, static_cast<std::size_t>(d) * sizeof(std::uint16_t));
    }
  }
  return {};
}

// SCATTER_GATED (ABI 1.8): SCATTER_TILES with VSA's gated coarse branch added to the fine output on the way, in the packed rows
// out[r] = bf16(fma(coarse[tile of the slot], gate[r], fine[slot])): one fused multiply-add in float32 and one rounding to bf16 per
// element, which is all the operation is, so a device kernel can be held to its bits.
Status run_scatter_gated(const OpProblem& p, const OpOperands& o) {
  const TileOrderGeometry& g = p.tiles;
  const auto* perm = static_cast<const std::int32_t*>(o.ptr[0]);
  const auto* tiled = static_cast<const std::uint16_t*>(o.ptr[1]);
  const auto* coarse = static_cast<const float*>(o.ptr[2]);
  const auto* gate = static_cast<const std::uint16_t*>(o.ptr[3]);
  auto* out = static_cast<std::uint16_t*>(o.ptr[4]);
  const std::int64_t heads = p.heads, d = p.head_dim, tiles = g.slots / 128;
  for (std::int64_t slot = 0; slot < g.slots; ++slot) {
    const std::int32_t row = perm[slot];
    const std::int64_t tile = slot / 128;
    // A padding slot goes to the spare row (what it holds is unspecified): its fine rows, as SCATTER_TILES stores them. So does an entry
    // past the packed rows, which the ABI leaves unspecified but never lets reach outside a buffer.
    const bool padding = row < 0 || row >= p.rows;
    for (std::int64_t h = 0; h < heads; ++h) {
      const std::uint16_t* fine = tiled + slot * g.out_stride + h * d;
      if (padding) {
        std::memcpy(out + p.rows * g.row_stride + (g.head_first + h) * d, fine, static_cast<std::size_t>(d) * sizeof(std::uint16_t));
        continue;
      }
      const float* branch = coarse + (h * tiles + tile) * d;
      const std::uint16_t* gates = gate + static_cast<std::int64_t>(row) * g.row_stride + (g.head_first + h) * d;
      std::uint16_t* dst = out + static_cast<std::int64_t>(row) * g.row_stride + (g.head_first + h) * d;
      for (std::int64_t c = 0; c < d; ++c) dst[c] = f32_to_bf16(std::fma(branch[c], bf16_to_f32(gates[c]), bf16_to_f32(fine[c])));
    }
  }
  return {};
}

Status run_trip_pool(const OpProblem& p, const OpOperands& o) {
  const TileOrderGeometry& g = p.tiles;
  const auto* tiles = static_cast<const std::uint16_t*>(o.ptr[0]);
  const auto* valid = static_cast<const std::int32_t*>(o.ptr[1]);
  auto* out = static_cast<float*>(o.ptr[2]);
  const std::int64_t heads = p.heads, d = p.head_dim;
  for (std::int64_t tile = 0; tile < g.video_tiles; ++tile) {
    const std::int64_t real = std::min<std::int64_t>(std::max<std::int64_t>(valid[tile], 0), 128);
    for (std::int64_t h = 0; h < heads; ++h) {
      for (std::int64_t channel = 0; channel < d; ++channel) {
        float sum = 0.0f;
        float high = -std::numeric_limits<float>::infinity();
        float low = std::numeric_limits<float>::infinity();
        for (std::int64_t row = 0; row < real; ++row) {
          const float value = bf16_to_f32(tiles[(tile * 128 + row) * g.out_stride + h * d + channel]);
          sum += value;
          high = std::max(high, value);
          low = std::min(low, value);
        }
        float* base = out + (h * g.video_tiles + tile) * 3 * d;
        if (real == 0) {
          base[channel] = 0.0f;
          base[d + channel] = 0.0f;
          base[2 * d + channel] = 0.0f;
        } else {
          base[channel] = sum / static_cast<float>(real);
          base[d + channel] = high;
          base[2 * d + channel] = low;
        }
      }
    }
  }
  return {};
}

// DEQUANT_INT8 (ABI 1.6): float32(q[r, c]) * scale[r], one float32 product per element, rounded once to the result's type. The
// definition and nothing else, so a device kernel can be held to its bits (and the host decode of a checkpoint to both).
Status run_dequant_int8(const OpProblem& p, const OpOperands& o) {
  const auto* q = static_cast<const std::int8_t*>(o.ptr[0]);
  const auto* scale = static_cast<const float*>(o.ptr[1]);
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    const float s = scale[r];
    const std::int8_t* source = q + r * cols;
    for (std::uint64_t c = 0; c < cols; ++c) row[static_cast<std::size_t>(c)] = static_cast<float>(source[c]) * s;
    store_row(p.dtype, o.ptr[2], r * cols, cols, row.data());
  }
  return {};
}

// DEQUANT_Q6_K (ABI 1.15): the ggml product (d * sc) * (q - 32) in float32, rounded once to the result's type. The
// definition lives in formats/gguf (it is the GGUF reader's own dequantizer), so the host reference, the GGUF file tests
// and a device kernel are all held to the one implementation's bits.
Status run_dequant_q6_k(const OpProblem& p, const OpOperands& o) {
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const auto* blocks = static_cast<const std::byte*>(o.ptr[0]);
  const std::span<const std::byte> input(blocks, static_cast<std::size_t>(rows * (cols / kQ6KBlockElements) * kQ6KBlockBytes));
  const std::size_t elements = static_cast<std::size_t>(rows * cols);
  switch (p.dtype) {
    case DType::F32:
      return dequantize_q6_k(input, std::span<float>(static_cast<float*>(o.ptr[1]), elements));
    case DType::BF16:
      return dequantize_q6_k_bf16(input, std::span<std::uint16_t>(static_cast<std::uint16_t*>(o.ptr[1]), elements));
    case DType::F16:
      return dequantize_q6_k_f16(input, std::span<std::uint16_t>(static_cast<std::uint16_t*>(o.ptr[1]), elements));
    default:
      return make_error(Errc::Unsupported, "DEQUANT_Q6_K writes F32, BF16 or F16");
  }
}

// Q4_K_GEMV (ABI 1.24): the host reference - the Q4_K blocks are decoded with the GGUF reader's own
// dequantizer and dotted with x, accumulating in float32 and rounding once to the result's type.
// The device kernel must agree within an accumulation order, not bit for bit.
Status run_q4_k_gemv(const OpProblem& p, const OpOperands& o) {
  const std::uint32_t rows = static_cast<std::uint32_t>(p.rows), cols = static_cast<std::uint32_t>(p.cols);
  const std::size_t row_bytes = static_cast<std::size_t>(cols / kQ4KBlockElements) * kQ4KBlockBytes;
  const auto* blocks = static_cast<const std::byte*>(o.ptr[0]);
  std::vector<float> x(cols);
  load_row(p.dtype, o.ptr[1], 0, cols, x.data());
  std::vector<float> w(cols);
  const auto store = [&](std::uint32_t r, float sum) {
    if (p.dtype == DType::F32) static_cast<float*>(o.ptr[2])[r] = sum;
    else static_cast<std::uint16_t*>(o.ptr[2])[r] = f32_to_bf16(sum);
  };
  for (std::uint32_t r = 0; r < rows; ++r) {
    Status st = dequantize_q4_k(std::span<const std::byte>(blocks + static_cast<std::size_t>(r) * row_bytes, row_bytes), w);
    if (!st.ok()) return st;
    double sum = 0.0;
    for (std::uint32_t c = 0; c < cols; ++c) sum += static_cast<double>(w[c]) * x[c];
    store(r, static_cast<float>(sum));
  }
  return {};
}

// Q6_K_GEMV (ABI 1.25): the host reference for the Prompt+ output head - the Q6_K blocks are decoded with the
// GGUF reader's own dequantizer and dotted with x, accumulating in float32 and rounding once to the result's type.
// The device kernel must agree within an accumulation order, not bit for bit, exactly as for Q4_K_GEMV.
Status run_q6_k_gemv(const OpProblem& p, const OpOperands& o) {
  const std::uint32_t rows = static_cast<std::uint32_t>(p.rows), cols = static_cast<std::uint32_t>(p.cols);
  const std::size_t row_bytes = static_cast<std::size_t>(cols / kQ6KBlockElements) * kQ6KBlockBytes;
  const auto* blocks = static_cast<const std::byte*>(o.ptr[0]);
  std::vector<float> x(cols);
  load_row(p.dtype, o.ptr[1], 0, cols, x.data());
  std::vector<float> w(cols);
  const auto store = [&](std::uint32_t r, float sum) {
    if (p.dtype == DType::F32) static_cast<float*>(o.ptr[2])[r] = sum;
    else static_cast<std::uint16_t*>(o.ptr[2])[r] = f32_to_bf16(sum);
  };
  for (std::uint32_t r = 0; r < rows; ++r) {
    Status st = dequantize_q6_k(std::span<const std::byte>(blocks + static_cast<std::size_t>(r) * row_bytes, row_bytes), w);
    if (!st.ok()) return st;
    double sum = 0.0;
    for (std::uint32_t c = 0; c < cols; ++c) sum += static_cast<double>(w[c]) * x[c];
    store(r, static_cast<float>(sum));
  }
  return {};
}

// Q4_K_GEMM / Q6_K_GEMM (ABI 1.26): the host reference for the batch matvec - heads is the batch of
// activation rows; each weight row is decoded once and dotted with every activation row, accumulating
// in double and rounding once per output (the same scheme as the matvec references, whose accumulation
// order the device kernel need only match within that order).
Status run_q4_k_gemm(const OpProblem& p, const OpOperands& o) {
  const std::uint32_t rows = static_cast<std::uint32_t>(p.rows), cols = static_cast<std::uint32_t>(p.cols);
  const std::uint32_t batch = static_cast<std::uint32_t>(p.heads);
  const std::size_t row_bytes = static_cast<std::size_t>(cols / kQ4KBlockElements) * kQ4KBlockBytes;
  const auto* blocks = static_cast<const std::byte*>(o.ptr[0]);
  const auto* x = static_cast<const float*>(o.ptr[1]);
  auto* out = static_cast<float*>(o.ptr[2]);
  std::vector<float> w(cols);
  for (std::uint32_t r = 0; r < rows; ++r) {
    Status st = dequantize_q4_k(std::span<const std::byte>(blocks + static_cast<std::size_t>(r) * row_bytes, row_bytes), w);
    if (!st.ok()) return st;
    for (std::uint32_t t = 0; t < batch; ++t) {
      double sum = 0.0;
      const float* xt = x + static_cast<std::size_t>(t) * cols;
      for (std::uint32_t c = 0; c < cols; ++c) sum += static_cast<double>(w[c]) * xt[c];
      out[static_cast<std::size_t>(t) * rows + r] = static_cast<float>(sum);
    }
  }
  return {};
}

Status run_q6_k_gemm(const OpProblem& p, const OpOperands& o) {
  const std::uint32_t rows = static_cast<std::uint32_t>(p.rows), cols = static_cast<std::uint32_t>(p.cols);
  const std::uint32_t batch = static_cast<std::uint32_t>(p.heads);
  const std::size_t row_bytes = static_cast<std::size_t>(cols / kQ6KBlockElements) * kQ6KBlockBytes;
  const auto* blocks = static_cast<const std::byte*>(o.ptr[0]);
  const auto* x = static_cast<const float*>(o.ptr[1]);
  auto* out = static_cast<float*>(o.ptr[2]);
  std::vector<float> w(cols);
  for (std::uint32_t r = 0; r < rows; ++r) {
    Status st = dequantize_q6_k(std::span<const std::byte>(blocks + static_cast<std::size_t>(r) * row_bytes, row_bytes), w);
    if (!st.ok()) return st;
    for (std::uint32_t t = 0; t < batch; ++t) {
      double sum = 0.0;
      const float* xt = x + static_cast<std::size_t>(t) * cols;
      for (std::uint32_t c = 0; c < cols; ++c) sum += static_cast<double>(w[c]) * xt[c];
      out[static_cast<std::size_t>(t) * rows + r] = static_cast<float>(sum);
    }
  }
  return {};
}

// F32_GEMM (ABI 1.26): a dense float32 weight times the batch of vectors in heads, double accumulation
// rounded once per output (the same scheme as the GGUF GEMM references).
Status run_f32_gemm(const OpProblem& p, const OpOperands& o) {
  const std::int64_t rows = p.rows, cols = p.cols, batch = p.heads;
  const auto* w = static_cast<const float*>(o.ptr[0]);
  const auto* x = static_cast<const float*>(o.ptr[1]);
  float* out = static_cast<float*>(o.ptr[2]);
  for (std::int64_t r = 0; r < rows; ++r)
    for (std::int64_t t = 0; t < batch; ++t) {
      double sum = 0.0;
      const float* wr = w + static_cast<std::size_t>(r) * cols;
      const float* xt = x + static_cast<std::size_t>(t) * cols;
      for (std::int64_t c = 0; c < cols; ++c) sum += static_cast<double>(wr[c]) * xt[c];
      out[static_cast<std::size_t>(t) * rows + r] = static_cast<float>(sum);
    }
  return {};
}

// SILU_MUL (ABI 1.26): silu(a) * b elementwise, the products separate float32 rounds (no fusion).
Status run_silu_mul(const OpProblem& p, const OpOperands& o) {
  const std::size_t elements = static_cast<std::size_t>(p.rows * p.cols);
  const auto* a = static_cast<const float*>(o.ptr[0]);
  const auto* b = static_cast<const float*>(o.ptr[1]);
  auto* out = static_cast<float*>(o.ptr[2]);
  for (std::size_t i = 0; i < elements; ++i) {
    const float g = a[i];
    const float s = 1.0f / (1.0f + std::exp(-g));
    out[i] = (g * s) * b[i];
  }
  return {};
}

namespace {
inline float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float host_softplus(float x) { return x > 20.0f ? x : static_cast<float>(std::log1p(std::exp(x))); }
}  // namespace

// QWEN_GDN_CONV (ABI 1.26): the Prompt+ recurrent layer's depthwise causal conv1d (kernel 4) with silu
// over T positions, then the l2 normalization of the q and k head rows (q also scaled by 1/sqrt(dim)).
// This is the host reference the fused device kernel is held to.
Status run_qwen_gdn_conv(const OpProblem& p, const OpOperands& o) {
  const std::int64_t T = p.rows, channels = p.cols, dim = p.head_dim;
  const float eps = p.eps;
  const auto* cw = static_cast<const float*>(o.ptr[1]);
  auto* qkv = static_cast<float*>(o.ptr[0]);
  auto* hist = static_cast<float*>(o.ptr[2]);  // [channels][3] as x(t-3), x(t-2), x(t-1)
  for (std::int64_t c = 0; c < channels; ++c) {
    float h0 = hist[c * 3 + 0], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    const float *w0 = cw + c * 4, w1 = w0[1], w2 = w0[2], w3 = w0[3];
    for (std::int64_t t = 0; t < T; ++t) {
      float* x = qkv + t * channels + c;
      const float acc = w0[0] * h0 + w1 * h1 + w2 * h2 + w3 * (*x);
      h0 = h1; h1 = h2; h2 = *x;
      *x = acc * host_sigmoid(acc);
    }
    hist[c * 3 + 0] = h0; hist[c * 3 + 1] = h1; hist[c * 3 + 2] = h2;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  for (std::int64_t t = 0; t < T; ++t) {
    float* row_q = qkv + t * channels;                       // the q region: rows [0, channels/4)
    float* row_k = row_q + channels / 4;                     // the k region: rows [channels/4, channels/2)
    const std::int64_t groups = channels / 4 / dim;          // the key heads of q (k the same)
    for (std::int64_t g = 0; g < groups; ++g) {
      for (int half = 0; half < 2; ++half) {
        float* row = (half == 0 ? row_q : row_k) + g * dim;
        double ss = 0.0;
        for (std::int64_t i = 0; i < dim; ++i) ss += static_cast<double>(row[i]) * row[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss + eps));
        for (std::int64_t i = 0; i < dim; ++i) row[i] *= (half == 0 ? inv * scale : inv);
      }
    }
  }
  return {};
}

// QWEN_GDN_HEADS (ABI 1.26): the gated-delta recurrence per value head over T positions, the gated
// RMSNorm with the silu(z) gate, and the write in the checkpoint's tiled head order. The state arena is
// read once and written once, exactly as the device kernel does.
Status run_qwen_gdn_heads(const OpProblem& p, const OpOperands& o) {
  const std::int64_t T = p.rows, heads = p.heads, dim = p.head_dim;
  const float eps = p.eps;
  const auto* qkv = static_cast<const float*>(o.ptr[0]);
  const auto* z = static_cast<const float*>(o.ptr[1]);
  const auto* a_in = static_cast<const float*>(o.ptr[2]);
  const auto* b_in = static_cast<const float*>(o.ptr[3]);
  const auto* ssm = static_cast<const float*>(o.ptr[4]);
  const auto* ssn = static_cast<const float*>(o.ptr[5]);
  float* rec = static_cast<float*>(o.ptr[6]);
  float* out = static_cast<float*>(o.ptr[7]);
  const std::int64_t key_dim = (heads / 2) * dim;                 // the q region's width (2048)
  std::vector<float> row_o(static_cast<std::size_t>(dim));
  for (std::int64_t h = 0; h < heads; ++h) {
    const std::int64_t kh = h / 2, th = (h % 2) * 16 + h / 2;
    float* S = rec + static_cast<std::size_t>(h) * dim * dim;
    for (std::int64_t t = 0; t < T; ++t) {
      const float* q = qkv + t * (2 * key_dim + heads * dim) + kh * dim;
      const float* k = q + key_dim;
      const float* v = qkv + t * (2 * key_dim + heads * dim) + key_dim * 2 + th * dim;  // keyed by the tiled head alone, not by q
      const float g = std::exp(ssm[th] * host_softplus(a_in[t * heads + th] + ssm[heads + th]));
      const float beta = host_sigmoid(b_in[t * heads + th]);
      for (std::int64_t i = 0; i < dim; ++i) {
        float* Srow = S + static_cast<std::size_t>(i) * dim;
        double mem = 0.0;
        for (std::int64_t j = 0; j < dim; ++j) {
          Srow[j] *= g;
          mem += static_cast<double>(Srow[j]) * k[j];
        }
        const float delta = beta * (v[i] - static_cast<float>(mem));
        double acc = 0.0;
        for (std::int64_t j = 0; j < dim; ++j) {
          Srow[j] += k[j] * delta;
          acc += static_cast<double>(Srow[j]) * q[j];
        }
        row_o[static_cast<std::size_t>(i)] = static_cast<float>(acc);
      }
      double ss = 0.0;
      for (std::int64_t i = 0; i < dim; ++i) ss += static_cast<double>(row_o[i]) * row_o[i];
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
      const float* zrow = z + t * heads * dim + th * dim;
      float* orow = out + t * heads * dim + th * dim;
      for (std::int64_t i = 0; i < dim; ++i)
        orow[i] = (row_o[i] * inv * ssn[i]) * (zrow[i] * host_sigmoid(zrow[i]));
    }
  }
  return {};
}

// QWEN_ATTN_PREP (ABI 1.26): the QK RMSNorms (weights are the 1 + w deltas), the partial RoPE over the
// first 64 dims (pairs (i, i+32), theta 1e7) of every query head's q half and every key head, and the
// append of the normed-roped k row and the raw v row to the KV arenas at the row's position.
Status run_qwen_attn_prep(const OpProblem& p, const OpOperands& o) {
  const std::int64_t T = p.rows, heads = p.heads, dim = p.head_dim, capacity = p.cols;
  const std::int64_t kv_heads = heads / 4;
  const float eps = p.eps;
  const float* pos_buf = static_cast<const float*>(o.ptr[6]);
  const float p0 = std::floor(pos_buf[0]);  // ABI 1.27: the position buffer
  const bool mrope = p.has(ZETHUS_QWEN_ATTN_MROPE);  // ABI 1.29: each row's (t, h, w) rope position follows the first KV row
  auto* qg = static_cast<float*>(o.ptr[0]);
  auto* k = static_cast<float*>(o.ptr[1]);
  const float* v = static_cast<const float*>(o.ptr[2]);
  const float* qn_w = static_cast<const float*>(o.ptr[3]);
  const float* kn_w = qn_w + dim;
  float* kcache = static_cast<float*>(o.ptr[4]);
  float* vcache = static_cast<float*>(o.ptr[5]);
  const auto rms_norm = [&](float* row, const float* w) {
    double ss = 0.0;
    for (std::int64_t i = 0; i < dim; ++i) ss += static_cast<double>(row[i]) * row[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
    for (std::int64_t i = 0; i < dim; ++i) row[i] = row[i] * inv * w[i];  // the engine applies the stored scale as-is
  };
  const auto rope = [&](float* vec, std::int64_t t) {
    for (std::int64_t i = 0; i < 32; ++i) {
      // ABI 1.29: with ZETHUS_QWEN_ATTN_MROPE pair i reads the row's (t, h, w) triple - H on i % 3 == 1, W on
      // i % 3 == 2, T otherwise (interleaved mrope, mrope_section [11, 11, 10]). Without it the linear row position.
      double pos = static_cast<double>(p0) + static_cast<double>(t);
      if (mrope) {
        const float* trip = pos_buf + 2 + 3 * t;
        pos = static_cast<double>(trip[i % 3 == 1 ? 1 : (i % 3 == 2 ? 2 : 0)]);
      }
      const double freq = pos / std::pow(1.0e7, static_cast<double>(2 * i) / 64.0);
      const float c = static_cast<float>(std::cos(freq)), s = static_cast<float>(std::sin(freq));
      const float a = vec[i], b = vec[i + 32];
      vec[i] = a * c - b * s;
      vec[i + 32] = b * c + a * s;
    }
  };
  for (std::int64_t t = 0; t < T; ++t) {
    for (std::int64_t h = 0; h < heads; ++h) {
      float* qh = qg + t * heads * dim * 2 + h * dim * 2;
      rms_norm(qh, qn_w);
      rope(qh, t);
    }
    for (std::int64_t h = 0; h < kv_heads; ++h) {
      float* kh = k + t * kv_heads * dim + h * dim;
      rms_norm(kh, kn_w);
      rope(kh, t);
      const std::size_t at = (static_cast<std::size_t>(p0 + t) * kv_heads + h) * dim;
      std::memcpy(kcache + at, kh, dim * sizeof(float));
      std::memcpy(vcache + at, v + t * kv_heads * dim + h * dim, dim * sizeof(float));
    }
  }
  (void)capacity;
  return {};
}

// QWEN_ATTN_CORE (ABI 1.26): the causal attention of every query head over the arena rows up to its own
// position, with the sigmoid output gate read from the head's untouched second half.
Status run_qwen_attn_core(const OpProblem& p, const OpOperands& o) {
  const std::int64_t T = p.rows, heads = p.heads, dim = p.head_dim;
  const std::int64_t kv_heads = heads / 4;
  const float p0 = std::floor(static_cast<const float*>(o.ptr[4])[0]);  // ABI 1.27: the position buffer
  const float* qg = static_cast<const float*>(o.ptr[0]);
  const float* kcache = static_cast<const float*>(o.ptr[1]);
  const float* vcache = static_cast<const float*>(o.ptr[2]);
  float* attn = static_cast<float*>(o.ptr[3]);
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  std::vector<float> scores;
  for (std::int64_t t = 0; t < T; ++t) {
    const std::int64_t last = static_cast<std::int64_t>(p0) + t;
    for (std::int64_t h = 0; h < heads; ++h) {
      const std::int64_t kh = h / 4;
      const float* qh = qg + t * heads * dim * 2 + h * dim * 2;
      scores.assign(static_cast<std::size_t>(last + 1), 0.0f);
      for (std::int64_t tp = 0; tp <= last; ++tp) {
        const float* kt = kcache + (static_cast<std::size_t>(tp) * kv_heads + kh) * dim;
        double s = 0.0;
        for (std::int64_t i = 0; i < dim; ++i) s += static_cast<double>(qh[i]) * kt[i];
        scores[static_cast<std::size_t>(tp)] = static_cast<float>(s * scale);
      }
      float mx = scores[0];
      for (float s : scores) mx = std::max(mx, s);
      double denom = 0.0;
      for (float& s : scores) { s = std::exp(s - mx); denom += s; }
      float* out_h = attn + t * heads * dim + h * dim;
      std::fill(out_h, out_h + dim, 0.0f);
      for (std::int64_t tp = 0; tp <= last; ++tp) {
        const float* vt = vcache + (static_cast<std::size_t>(tp) * kv_heads + kh) * dim;
        const float prob = scores[static_cast<std::size_t>(tp)] / static_cast<float>(denom);
        for (std::int64_t i = 0; i < dim; ++i) out_h[i] += prob * vt[i];
      }
      const float* gate = qh + dim;
      for (std::int64_t i = 0; i < dim; ++i) out_h[i] *= host_sigmoid(gate[i]);
    }
  }
  return {};
}

// DEQUANT_NVFP4 (ABI 1.18): value(code) * block scale * tensor scale in float32, rounded once to the result's type. The definition lives in
// formats/nvfp4 (it is the layer reader's own decoder), so the host reference, the checkpoint reader and a device kernel are all held to the one
// implementation's bits.
Status run_dequant_nvfp4(const OpProblem& p, const OpOperands& o) {
  nvfp4::Layer layer;
  layer.out_features = static_cast<std::uint32_t>(p.rows);
  layer.in_features = static_cast<std::uint32_t>(p.cols);
  layer.packed = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(o.ptr[0]), static_cast<std::size_t>(p.rows * (p.cols / 2)));
  layer.scales = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(o.ptr[1]),
                                               static_cast<std::size_t>(nvfp4::scale_storage_bytes(layer.out_features, layer.in_features)));
  layer.tensor_scale = p.scalar;
  nvfp4::Output output;
  switch (p.dtype) {
    case DType::F32: output = nvfp4::Output::F32; break;
    case DType::BF16: output = nvfp4::Output::BF16; break;
    case DType::F16: output = nvfp4::Output::F16; break;
    default: return make_error(Errc::Unsupported, "DEQUANT_NVFP4 writes F32, BF16 or F16");
  }
  return nvfp4::decode_rows(layer, 0, layer.out_features, output, static_cast<std::byte*>(o.ptr[2]));
}

// DEQUANT_W4A8 (ABI 1.20): clamp(rint(codebook[index] * group scale), -127, 127) in int8. The definition lives in formats/w4a8 (it is the layer
// reader's own decoder), so the host reference, the checkpoint reader and a device kernel are all held to the one implementation's bits.
Status run_dequant_w4a8(const OpProblem& p, const OpOperands& o) {
  w4a8::Layer layer;
  layer.out_features = static_cast<std::uint32_t>(p.rows);
  layer.in_features = static_cast<std::uint32_t>(p.cols);
  layer.packed = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(o.ptr[0]), static_cast<std::size_t>(p.rows * (p.cols / 2)));
  layer.scales = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(o.ptr[1]), static_cast<std::size_t>(p.rows * (p.cols / 16)));
  layer.codebook = std::span<const float>(static_cast<const float*>(o.ptr[2]), w4a8::kCodebookSize);
  return w4a8::decode_rows(layer, 0, layer.out_features, static_cast<std::int8_t*>(o.ptr[3]));
}

// QUANT_NVFP4 (ABI 1.19): the activation widened to float32 and quantized by formats/nvfp4's quantize_rows (the definition the header writes),
// the layer's tensor scale folded into alpha with the one float32 multiplication the header gives.
Status run_quant_nvfp4(const OpProblem& p, const OpOperands& o) {
  const std::int64_t rows = p.rows, cols = p.cols;
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  if (p.dtype == DType::F32) {
    std::memcpy(values.data(), o.ptr[0], values.size() * sizeof(float));
  } else if (p.dtype == DType::BF16) {
    const auto* in = static_cast<const std::uint16_t*>(o.ptr[0]);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = bf16_to_f32(in[i]);
  } else {
    return make_error(Errc::Unsupported, "QUANT_NVFP4 reads F32 or BF16");
  }
  const float t = nvfp4::quantize_rows(values.data(), static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
                                       static_cast<std::uint8_t*>(o.ptr[1]), static_cast<std::uint8_t*>(o.ptr[2]));
  const float alpha = t * p.scalar;
  std::memcpy(o.ptr[3], &alpha, sizeof alpha);
  return {};
}

// GEMM_NVFP4 (ABI 1.19): the two operands decoded to float32 values (code value times E4M3 scale, exact), the products summed in double and
// scaled by alpha, rounded once to the result's type. The sums of a matrix unit differ from this in their order only.
Status run_gemm_nvfp4(const OpProblem& p, const OpOperands& o) {
  const std::uint32_t m = static_cast<std::uint32_t>(p.rows), k = static_cast<std::uint32_t>(p.cols), n = static_cast<std::uint32_t>(p.heads);
  const auto decode = [k](const void* codes, const void* scales, std::uint32_t rows) {
    nvfp4::Layer layer;
    layer.out_features = rows;
    layer.in_features = k;
    layer.packed = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(codes), static_cast<std::size_t>(rows) * (k / 2));
    layer.scales = std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(scales),
                                                 static_cast<std::size_t>(nvfp4::scale_storage_bytes(rows, k)));
    layer.tensor_scale = 1.0F;
    std::vector<float> values(static_cast<std::size_t>(rows) * k);
    (void)nvfp4::decode_rows(layer, 0, rows, nvfp4::Output::F32, reinterpret_cast<std::byte*>(values.data()));
    return values;
  };
  const std::vector<float> x = decode(o.ptr[0], o.ptr[1], m);
  const std::vector<float> w = decode(o.ptr[2], o.ptr[3], n);
  float alpha;
  std::memcpy(&alpha, o.ptr[4], sizeof alpha);
  auto* out_f32 = static_cast<float*>(o.ptr[5]);
  auto* out_bf16 = static_cast<std::uint16_t*>(o.ptr[5]);
  for (std::uint32_t row = 0; row < m; ++row) {
    const float* xr = x.data() + static_cast<std::size_t>(row) * k;
    for (std::uint32_t col = 0; col < n; ++col) {
      const float* wr = w.data() + static_cast<std::size_t>(col) * k;
      double sum = 0.0;
      for (std::uint32_t i = 0; i < k; ++i) sum += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
      const float value = static_cast<float>(sum * static_cast<double>(alpha));
      if (p.dtype == DType::F32) {
        out_f32[static_cast<std::size_t>(row) * n + col] = value;
      } else {
        out_bf16[static_cast<std::size_t>(row) * n + col] = f32_to_bf16(value);
      }
    }
  }
  return {};
}

// The ConvRot rotation of one group of 256 values (ABI 1.9, ROTATE_QUANT_INT8), in place: four radix-4 stages over the digits of the
// index in base 4, least significant first, each one the butterfly the header gives, then the exact 1/16. The result is the rotation as
// float32 sums in this association; the caller rounds it to bf16.
void rotate_group_256(float* v) noexcept {
  for (int stride = 1; stride < 256; stride *= 4) {
    for (int base = 0; base < 256; base += 4 * stride) {
      for (int i = 0; i < stride; ++i) {
        float* t = v + base + i;
        const float a = t[0], b = t[stride], c = t[2 * stride], d = t[3 * stride];
        const float p = a + b, m = a - b, u = c + d, w = c - d;
        t[0] = p + w;
        t[stride] = p - w;
        t[2 * stride] = m + u;
        t[3 * stride] = u - m;
      }
    }
  }
  for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}

// ROTATE_QUANT_INT8 (ABI 1.9): the rotation of every group of 256 columns of a row, rounded to bf16; the row's scale from the largest
// rotated magnitude (floored at 1e-10) times 1/127; and the rotated values quantized with the reciprocal of that maximum, to nearest even.
// The definition in the header and nothing else, so a device kernel can be held to its bits (to the bit of the scale, and to the bit of q
// but for an element at a rounding tie of its own reciprocal).
Status run_rotate_quant_int8(const OpProblem& p, const OpOperands& o) {
  const auto* x = static_cast<const std::uint16_t*>(o.ptr[0]);
  auto* q = static_cast<std::int8_t*>(o.ptr[1]);
  auto* scale = static_cast<float*>(o.ptr[2]);
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  if (p.scalar == 0.0f) {
    // ABI 1.28: no rotation. BF16 inputs widen exactly; only the scale and quantization run.
    for (std::uint64_t r = 0; r < rows; ++r) {
      const std::uint16_t* source = x + r * cols;
      std::int8_t* target = q + r * cols;
      float amax = 1e-10f;
      bool has_non_finite = false;
      for (std::uint64_t c = 0; c < cols; ++c) {
        const float v = bf16_to_f32(source[c]);
        if (!std::isfinite(v)) {
          has_non_finite = true;
          break;
        }
        amax = std::max(amax, std::fabs(v));
      }
      if (has_non_finite) {
        scale[r] = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(target, static_cast<std::size_t>(cols), static_cast<std::int8_t>(0));
        continue;
      }
      scale[r] = amax * (1.0f / 127.0f);
      const float inverse = 127.0f * (1.0f / amax);
      for (std::uint64_t c = 0; c < cols; ++c) {
        const float rounded = std::nearbyint(bf16_to_f32(source[c]) * inverse);
        target[c] = static_cast<std::int8_t>(std::min(std::max(rounded, -128.0f), 127.0f));
      }
    }
    return {};
  }
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint16_t* source = x + r * cols;
    float amax = 1e-10f;
    bool has_non_finite = false;
    for (std::uint64_t g = 0; g < cols; g += 256) {
      float* v = row.data() + g;
      for (std::uint64_t i = 0; i < 256; ++i) v[i] = bf16_to_f32(source[g + i]);
      rotate_group_256(v);
      for (std::uint64_t i = 0; i < 256; ++i) {
        v[i] = bf16_to_f32(f32_to_bf16(v[i]));
        if (!std::isfinite(v[i])) {
          has_non_finite = true;
        } else {
          amax = std::max(amax, std::fabs(v[i]));
        }
      }
    }
    std::int8_t* target = q + r * cols;
    if (has_non_finite) {
      scale[r] = std::numeric_limits<float>::quiet_NaN();
      std::fill_n(target, static_cast<std::size_t>(cols), static_cast<std::int8_t>(0));
      continue;
    }
    scale[r] = amax * (1.0f / 127.0f);
    const float inverse = 127.0f * (1.0f / amax);
    for (std::uint64_t c = 0; c < cols; ++c) {
      const float rounded = std::nearbyint(row[static_cast<std::size_t>(c)] * inverse);
      target[c] = static_cast<std::int8_t>(std::min(std::max(rounded, -128.0f), 127.0f));
    }
  }
  return {};
}

// DEQUANT_ACC (ABI 1.9): (float32(acc[r, c]) * row_scale[r]) * col_scale[c], two float32 multiplications in that order, rounded once to the
// result's type. The definition and nothing else, so a device kernel can be held to its bits.
Status run_dequant_acc(const OpProblem& p, const OpOperands& o) {
  const auto* acc = static_cast<const std::int32_t*>(o.ptr[0]);
  const auto* row_scale = static_cast<const float*>(o.ptr[1]);
  const auto* col_scale = static_cast<const float*>(o.ptr[2]);
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    const float s = row_scale[r];
    const std::int32_t* source = acc + r * cols;
    for (std::uint64_t c = 0; c < cols; ++c) {
      const float product = static_cast<float>(source[c]) * s;
      row[static_cast<std::size_t>(c)] = product * col_scale[c];
    }
    store_row(p.dtype, o.ptr[3], r * cols, cols, row.data());
  }
  return {};
}

// SWIGLU_ACC (ABI 1.12): the two DEQUANT_ACC, the SILU of the gate and the multiplication, with the rounding point of each step of the chain it
// replaces (each stored its result in the activation type), so that the chain on this reference and this operation give the same values. The
// sigmoid is the one ROW_NORM's SILU uses.
Status run_swiglu_acc(const OpProblem& p, const OpOperands& o) {
  const auto* gate_acc = static_cast<const std::int32_t*>(o.ptr[0]);
  const auto* value_acc = static_cast<const std::int32_t*>(o.ptr[1]);
  const auto* row_scale = static_cast<const float*>(o.ptr[2]);
  const auto* gate_scale = static_cast<const float*>(o.ptr[3]);
  const auto* value_scale = static_cast<const float*>(o.ptr[4]);
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const DType type = p.dtype;
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    const float s = row_scale[r];
    const std::int32_t* gates = gate_acc + r * cols;
    const std::int32_t* values = value_acc + r * cols;
    for (std::uint64_t c = 0; c < cols; ++c) {
      const float gate = round_to(type, (static_cast<float>(gates[c]) * s) * gate_scale[c]);
      const float value = round_to(type, (static_cast<float>(values[c]) * s) * value_scale[c]);
      float activated = gate;
      activated *= sigmoid(activated);
      row[static_cast<std::size_t>(c)] = round_to(type, activated) * value;
    }
    store_row(type, o.ptr[5], r * cols, cols, row.data());
  }
  return {};
}

// TILE_SCORES (ABI 1.7): the Veda predictor's scores from the pooled features and the bf16 projection weights. The arithmetic is
// ::zethus::veda::predict_scores_bf16, the computation the Veda golden holds to the engine, so the operation has one definition in
// the tree and this is the reference a device kernel is measured against. scalar is the rotation group (validate_op_desc allowed 64
// and 0 only).
Status run_tile_scores(const OpProblem& p, const OpOperands& o) {
  const auto* features_q = static_cast<const float*>(o.ptr[0]);
  const auto* features_k = static_cast<const float*>(o.ptr[1]);
  const auto* wq = static_cast<const std::uint16_t*>(o.ptr[2]);
  const auto* wk = static_cast<const std::uint16_t*>(o.ptr[3]);
  auto* scores = static_cast<float*>(o.ptr[4]);
  Result<::zethus::veda::Prediction> prediction =
      ::zethus::veda::predict_scores_bf16(wq, wk, features_q, features_k, p.heads, p.tiles.video_tiles, p.scalar != 0.0f);
  if (!prediction) return std::move(prediction).take_error();
  const std::vector<float>& result = prediction.value().scores;
  std::memcpy(scores, result.data(), result.size() * sizeof(float));
  return {};
}

// VSA_SELECT (ABI 1.13): for every head and every video query tile, the best `keep` key tiles of each region of the table, ascending by tile,
// into the selection table after the prefix tiles. The order that picks them is the one backend.h defines (a NaN counts as -infinity, an equal
// score goes to the lower tile), a strict total order, so the set is the same whichever way it is found: this is the plain way, a partial sort
// of the region's tile numbers, and the device kernel counts ranks instead. A region is taken on its own: it does not matter to the result
// whether the regions of the table overlap.
Status run_vsa_select(const OpProblem& p, const OpOperands& o) {
  const auto* scores = static_cast<const float*>(o.ptr[0]);
  const auto* regions = static_cast<const std::int32_t*>(o.ptr[1]);
  auto* index = static_cast<std::int32_t*>(o.ptr[2]);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto tiles = static_cast<std::uint64_t>(p.cols);
  const auto video = static_cast<std::uint64_t>(p.tiles.video_tiles);
  const std::uint64_t prefix = tiles - video;
  const float lowest = -std::numeric_limits<float>::infinity();
  std::vector<std::int32_t> ids;
  for (std::uint64_t h = 0; h < heads; ++h) {
    for (std::uint64_t q = prefix; q < tiles; ++q) {
      const float* row_scores = scores + (h * tiles + q) * tiles;
      std::int32_t* out = index + (h * tiles + q) * tiles;
      const auto key = [&](std::int32_t tile) {
        const float s = row_scores[tile];
        return std::isnan(s) ? lowest : s;
      };
      const auto better = [&](std::int32_t a, std::int32_t b) {
        const float ka = key(a), kb = key(b);
        return ka > kb || (ka == kb && a < b);
      };
      std::uint64_t placed = 0;  // the tiles the regions before this one selected
      for (std::uint32_t r = 0; r < ZETHUS_VSA_SELECT_MAX_REGIONS; ++r) {
        const std::int64_t start = regions[3 * r], stop = regions[3 * r + 1], keep = regions[3 * r + 2];
        if (stop <= start || start < static_cast<std::int64_t>(prefix) || stop > static_cast<std::int64_t>(tiles) || keep < 1) continue;
        ids.resize(static_cast<std::size_t>(stop - start));
        std::iota(ids.begin(), ids.end(), static_cast<std::int32_t>(start));
        const std::size_t kept = std::min<std::size_t>(static_cast<std::size_t>(keep), ids.size());
        std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(kept), ids.end(), better);
        std::sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(kept));
        for (std::size_t i = 0; i < kept; ++i) {
          const std::uint64_t slot = prefix + placed + i;
          if (slot < tiles) out[slot] = ids[i];  // a table that keeps more tiles than the video has is cut at the end of the row
        }
        placed += kept;
      }
    }
  }
  return {};
}

// CONVERT_ROWS (ABI 1.14): the source widened to float32 (exact for every type), the affine step when asked for, and one rounding to the type of
// the result (store_row: nearest even, a NaN quieted). x * factor and the addition of shift are two float32 operations, each rounded, as the
// definition in backend.h says and as the engine's own widening computes them, so contraction into a fused multiply-add is off for the function (a
// fused result differs in the last bit; the device kernels switch it off for theirs, which HIP's __fmul_rn and __fadd_rn do not do by themselves).
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
Status run_convert_rows(const OpProblem& p, const OpOperands& o) {
  const auto rows = static_cast<std::uint64_t>(p.rows);
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const bool affine = p.has(ZETHUS_CONVERT_AFFINE);
  const float* factor = affine ? static_cast<const float*>(o.ptr[2]) : nullptr;
  const float* shift = affine ? static_cast<const float*>(o.ptr[3]) : nullptr;
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::uint64_t r = 0; r < rows; ++r) {
    load_row(p.aux_dtype, o.ptr[0], r * cols, cols, row.data());
    if (affine) {
      for (std::size_t c = 0; c < row.size(); ++c) {
        const float scaled = row[c] * factor[c];
        row[c] = scaled + shift[c];
      }
    }
    store_row(p.dtype, o.ptr[1], r * cols, cols, row.data());
  }
  return {};
}
#if defined(_MSC_VER)
#pragma fp_contract(on)
#endif

// HEAD_ROPE (ABI 1.11): the head's weighted RMS norm and the partial rotation, with the rounding points of the chain it replaces
// (ROW_NORM with RMS and WEIGHT, the exchange GEMM, MUL by cos, MUL by sin, ADD: each stores its result in the activation type), so that
// the chain on this reference and this operation give the same values. The squares are summed in double and the mean is rounded to float32,
// as run_row_norm does. A zero comes out positive, as it does in the chain: the exchange product is an exact zero (+0) on the channels it
// does not fill, and x * 1 + 0 * 0 leaves x alone but for the sign of a zero.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
Status run_head_rope(const OpProblem& p, const OpOperands& o) {
  const auto tokens = static_cast<std::uint64_t>(p.rows);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto d = static_cast<std::uint64_t>(p.head_dim);
  const auto pairs = static_cast<std::uint64_t>(p.cols);
  const bool norm = p.has(ZETHUS_HEAD_ROPE_NORM);
  std::size_t at = 2;
  std::vector<float> weight;
  if (norm) weight = load_vector(p.aux_dtype, o.ptr[at++], d);
  const void* cos_table = o.ptr[at++];
  const void* sin_table = o.ptr[at++];
  const DType type = p.dtype;
  std::vector<float> n(static_cast<std::size_t>(d)), out(static_cast<std::size_t>(d));
  std::vector<float> cosv(static_cast<std::size_t>(pairs)), sinv(static_cast<std::size_t>(pairs));
  for (std::uint64_t t = 0; t < tokens; ++t) {
    load_row(type, cos_table, t * pairs, pairs, cosv.data());
    load_row(type, sin_table, t * pairs, pairs, sinv.data());
    for (std::uint64_t h = 0; h < heads; ++h) {
      const std::uint64_t first = (t * heads + h) * d;
      load_row(type, o.ptr[0], first, d, n.data());
      if (norm) {
        double sum = 0.0;
        for (float v : n) sum += static_cast<double>(v) * static_cast<double>(v);
        const float mean = static_cast<float>(sum / static_cast<double>(d));
        const float inv = 1.0f / std::sqrt(mean + p.eps);
        for (std::size_t j = 0; j < n.size(); ++j) {
          const float scaled = n[j] * inv;
          n[j] = round_to(type, scaled * weight[j]);
        }
      }
      for (std::size_t j = 0; j < out.size(); ++j) out[j] = n[j] + 0.0f;
      for (std::uint64_t i = 0; i < pairs; ++i) {
        const float a = n[static_cast<std::size_t>(i)], b = n[static_cast<std::size_t>(i + pairs)];
        const float c = cosv[static_cast<std::size_t>(i)], s = sinv[static_cast<std::size_t>(i)];
        const float first_half = round_to(type, a * c) + round_to(type, ((-b) + 0.0f) * s);
        const float second_half = round_to(type, b * c) + round_to(type, (a + 0.0f) * s);
        out[static_cast<std::size_t>(i)] = first_half;
        out[static_cast<std::size_t>(i + pairs)] = second_half;
      }
      store_row(type, o.ptr[1], first, d, out.data());
    }
  }
  return {};
}
#if defined(_MSC_VER)
#pragma fp_contract(on)
#endif

Status run_attention(const OpProblem& p, const OpOperands& o) {
  const AttnGeometry g = attn_geometry_of(p);
  const AttnTensors t = attn_tensors_of(o);
  const AttnExtents e = attn_extents(g);
  if (p.kind == OpKind::FlashAttn) return host_flash_attn(g, t, e);
  return host_veda_sparse_attn(g, t, e);
}

// The literal divide is a single float32 operation, not a precomputed reciprocal. Precise host builds
// preserve its rounding, signed zeros and gradual underflow (as the independent ABI conformance oracle).
Status run_div_rows(const OpProblem& p, const OpOperands& o) {
  const auto* x = static_cast<const float*>(o.ptr[0]);
  auto* y = static_cast<float*>(o.ptr[1]);
  const auto* divisor = static_cast<const float*>(o.ptr[2]);
  for (std::int64_t r = 0; r < p.rows; ++r) {
    for (std::int64_t c = 0; c < p.cols; ++c) y[r * p.cols + c] = x[r * p.cols + c] / divisor[c];
  }
  return {};
}

Status run_finite_rows(const OpProblem& p, const OpOperands& o) {
  const auto* x = static_cast<const float*>(o.ptr[0]);
  auto* flags = static_cast<std::int32_t*>(o.ptr[1]);
  for (std::int64_t r = 0; r < p.rows; ++r) {
    bool finite = true;
    for (std::int64_t c = 0; c < p.cols; ++c) finite = std::isfinite(x[r * p.cols + c]) && finite;
    flags[r] = finite ? 1 : 0;
  }
  return {};
}

Status host_op_run(const OpProblem& p, const OpOperands& o) {
  if (Status supported = host_ops_supports(p); !supported.ok()) return supported;
  for (std::size_t i = 0; i < o.count; ++i) {
    if (o.ptr[i] == nullptr) return make_error(Errc::InvalidArgument, "the host reference operation was given a null operand");
  }
  switch (p.kind) {
    case OpKind::RowNorm: return run_row_norm(p, o);
    case OpKind::BiasAdd: return run_bias_add(p, o);
    case OpKind::GeluTanh: return run_gelu_tanh(p, o);
    case OpKind::SoftmaxRows: return run_softmax_rows(p, o);
    case OpKind::HeadsSplit: return run_heads_split(p, o);
    case OpKind::HeadsMerge: return run_heads_merge(p, o);
    case OpKind::GatedResidual: return run_gated_residual(p, o);
    case OpKind::Add: return run_add(p, o);
    case OpKind::DepthToSpace: return run_depth_to_space(p, o);
    case OpKind::Conv: return run_conv(p, o);
    case OpKind::ConvTranspose: return run_conv_transpose(p, o);
    case OpKind::Snake: return run_snake(p, o);
    case OpKind::Clamp: return run_clamp(p, o);
    case OpKind::Mul: return run_mul(p, o);
    case OpKind::Sqrt: return run_sqrt(p, o);
    case OpKind::Log: return run_log(p, o);
    case OpKind::FlashAttn: return run_attention(p, o);
    case OpKind::VedaSparseAttn: return run_attention(p, o);
    case OpKind::GatherTiles: return run_gather_tiles(p, o);
    case OpKind::ScatterTiles: return run_scatter_tiles(p, o);
    case OpKind::ScatterGated: return run_scatter_gated(p, o);
    case OpKind::TripPool: return run_trip_pool(p, o);
    case OpKind::DequantInt8: return run_dequant_int8(p, o);
    case OpKind::DequantQ6K: return run_dequant_q6_k(p, o);
    case OpKind::Q4KGemv: return run_q4_k_gemv(p, o);
    case OpKind::Q6KGemv: return run_q6_k_gemv(p, o);
    case OpKind::Q4KGemm: return run_q4_k_gemm(p, o);
    case OpKind::Q6KGemm: return run_q6_k_gemm(p, o);
    case OpKind::SiluMul: return run_silu_mul(p, o);
    case OpKind::QwenGdnConv: return run_qwen_gdn_conv(p, o);
    case OpKind::QwenGdnHeads: return run_qwen_gdn_heads(p, o);
    case OpKind::QwenAttnPrep: return run_qwen_attn_prep(p, o);
    case OpKind::QwenAttnCore: return run_qwen_attn_core(p, o);
    case OpKind::F32Gemm: return run_f32_gemm(p, o);
    case OpKind::Q4KGemvSplit: return run_q4_k_gemv(p, o);  // the same value, formed block-first
    case OpKind::Q6KGemvSplit: return run_q6_k_gemv(p, o);
    case OpKind::DequantNvfp4: return run_dequant_nvfp4(p, o);
    case OpKind::DequantW4a8: return run_dequant_w4a8(p, o);
    case OpKind::QuantNvfp4: return run_quant_nvfp4(p, o);
    case OpKind::GemmNvfp4: return run_gemm_nvfp4(p, o);
    case OpKind::TileScores: return run_tile_scores(p, o);
    case OpKind::RotateQuantInt8: return run_rotate_quant_int8(p, o);
    case OpKind::DequantAcc: return run_dequant_acc(p, o);
    case OpKind::HeadRope: return run_head_rope(p, o);
    case OpKind::SwigluAcc: return run_swiglu_acc(p, o);
    case OpKind::VsaSelect: return run_vsa_select(p, o);
    case OpKind::ConvertRows: return run_convert_rows(p, o);
    case OpKind::DivRows: return run_div_rows(p, o);
    case OpKind::FiniteRows: return run_finite_rows(p, o);
  }
  return make_error(Errc::Unsupported, strf("the host reference has no implementation of %s", describe_op(p).c_str()));
}

}  // namespace zethus::backend
