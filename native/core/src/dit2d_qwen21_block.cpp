// Stage B3-C: the native Qwen-Image-2.1 block pieces H3Block cannot express itself.
// See native/core/include/zethus/core/dit2d_qwen21_block.hpp for the arithmetic contract.
#include "zethus/core/dit2d_qwen21_block.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
using zethus::h3::AttentionCall;
using zethus::h3::AttentionProvider;
using zethus::h3::NormCall;
using zethus::h3::NormProvider;
namespace {

std::uint64_t activation_bytes(DType type) { return type == DType::F32 ? 4u : 2u; }

// A device activation buffer as host float32. The mock and the production backend both use
// F32 or BF16; the caller of a run that uses BF16 has already rounded the projections to BF16.
Result<std::vector<float>> fetch(host::Context& ctx, const host::Buffer& buffer, DType type, std::uint64_t count,
                                 std::uint64_t offset_values) {
  std::vector<float> out(static_cast<std::size_t>(count));
  const std::uint64_t offset = offset_values * activation_bytes(type);
  if (type == DType::F32) {
    if (Status s = ctx.download(buffer, offset,
                                std::span<std::byte>(reinterpret_cast<std::byte*>(out.data()), out.size() * 4));
        !s.ok()) {
      return std::move(s).take_error();
    }
  } else if (type == DType::BF16) {
    std::vector<std::uint16_t> half(out.size());
    if (Status s = ctx.download(buffer, offset,
                                std::span<std::byte>(reinterpret_cast<std::byte*>(half.data()), half.size() * 2));
        !s.ok()) {
      return std::move(s).take_error();
    }
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(half[i]);
  } else {
    return make_error(Errc::Unsupported, "dit2d(Qwen21): the providers run F32 and BF16 activations");
  }
  return out;
}

Status store(host::Context& ctx, const host::Buffer& buffer, DType type, std::uint64_t offset_values,
             const std::vector<float>& values) {
  if (type == DType::F32) {
    return ctx.upload(buffer, offset_values * 4,
                      std::span<const std::byte>(reinterpret_cast<const std::byte*>(values.data()), values.size() * 4));
  }
  if (type == DType::BF16) {
    std::vector<std::uint16_t> half(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) half[i] = f32_to_bf16(values[i]);
    return ctx.upload(buffer, offset_values * 2,
                      std::span<const std::byte>(reinterpret_cast<const std::byte*>(half.data()), half.size() * 2));
  }
  return make_error(Errc::Unsupported, "dit2d(Qwen21): the providers run F32 and BF16 activations");
}

// --------------------------------------------------------------------------- the modulated norm

// img_norm1/img_norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6), then
// x * (1 + scale) + shift. The plugin ABI's ROW_NORM is RMS or none, so this is host float32
// (double sums, one rounding of the inverse, as ltx25_model.cpp's output head forms its norm).
// The provider is given the run's modulation rows and segments, so the prefix (t=0) and target
// (step) regions keep their own scale/shift without rebuilding the block.
class Qwen21NormProviderImpl final : public NormProvider {
 public:
  Status modulate(const NormCall& call) override {
    const std::uint64_t D = call.hidden;
    if (call.src == nullptr || call.dst == nullptr || D == 0) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): a norm call has no buffers");
    }
    const std::uint64_t row_values = static_cast<std::uint64_t>(h3::kAdaChunks) * D;
    for (const h3::Segment& seg : call.segments) {
      const std::uint64_t rows = seg.rows;
      Result<std::vector<float>> in =
          fetch(*call.context, *call.src, call.activation, rows * D, static_cast<std::uint64_t>(seg.first) * D);
      if (!in) return std::move(in).take_error();
      if (call.modulation.size() < (static_cast<std::size_t>(seg.row) + 1) * row_values) {
        return make_error(Errc::InvalidArgument, "dit2d(Qwen21): a segment names a modulation row the run does not have");
      }
      const float* scale = call.modulation.data() + static_cast<std::size_t>(seg.row) * row_values + call.scale_chunk * D;
      const float* shift = call.modulation.data() + static_cast<std::size_t>(seg.row) * row_values + call.shift_chunk * D;
      const double eps = call.eps;
      std::vector<float> out(static_cast<std::size_t>(rows) * D);
      std::vector<double> centered(D);
      for (std::uint64_t r = 0; r < rows; ++r) {
        const float* x = in.value().data() + r * D;
        float* y = out.data() + r * D;
        double sum = 0.0;
        for (std::uint64_t j = 0; j < D; ++j) sum += static_cast<double>(x[j]);
        const double mean = sum / static_cast<double>(D);
        double squares = 0.0;
        for (std::uint64_t j = 0; j < D; ++j) {
          centered[j] = static_cast<double>(x[j]) - mean;
          squares += centered[j] * centered[j];
        }
        const float inverse = static_cast<float>(1.0 / std::sqrt(squares / static_cast<double>(D) + eps));
        for (std::uint64_t j = 0; j < D; ++j) {
          const float unit = static_cast<float>(centered[j]) * inverse;
          y[j] = unit * (1.0F + scale[j]) + shift[j];
        }
      }
      if (Status s = store(*call.context, *call.dst, call.activation, static_cast<std::uint64_t>(seg.first) * D, out); !s.ok()) {
        return s;
      }
    }
    return {};
  }
};

// -------------------------------------------------------------------------------------- the rope

Result<std::vector<float>> rope_table(std::uint32_t text_tokens, std::uint32_t height, std::uint32_t width, double theta) {
  // The worker's positive table holds indices 0..8191 and its negative table -1024..-1 at slots
  // 8192..9215 (neg_index = arange(1024).flip() * -1 - 1). PyTorch's wrap of a negative index p
  // is 9216 + p. The three axes contribute 16/2 + 56/2 + 56/2 = 64 interleaved pairs.
  constexpr std::array<std::uint32_t, 3> kAxes{16, 56, 56};
  constexpr std::int64_t kPositive = 8192, kNegative = 1024, kSlots = kPositive + kNegative;
  constexpr std::uint32_t kPairs = (kAxes[0] + kAxes[1] + kAxes[2]) / 2;
  if (height == 0 || width == 0 || height > kNegative || width > kNegative) {
    return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the image grid does not fit the rope table");
  }
  std::array<std::vector<std::array<float, 2>>, 3> table;
  for (std::size_t a = 0; a < kAxes.size(); ++a) {
    const std::uint32_t dim = kAxes[a];
    std::vector<double> base(dim / 2);
    for (std::uint32_t i = 0; i < dim / 2; ++i) base[i] = 1.0 / std::pow(theta, static_cast<double>(2 * i) / dim);
    table[a].resize(static_cast<std::size_t>(kSlots) * (dim / 2));
    for (std::int64_t idx = 0; idx < kSlots; ++idx) {
      // Index 8192 is -1024, 8193 is -1023, ..., 9215 is -1.
      const std::int64_t position = idx < kPositive ? idx : idx - kSlots;
      for (std::uint32_t i = 0; i < dim / 2; ++i) {
        const double angle = static_cast<double>(position) * base[i];
        table[a][static_cast<std::size_t>(idx) * (dim / 2) + i] =
            std::array<float, 2>{static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
      }
    }
  }
  auto slot = [](std::int64_t index) -> std::uint64_t {
    if (index >= 0 && index < kPositive) return static_cast<std::uint64_t>(index);
    if (index < 0 && index >= -kNegative) return static_cast<std::uint64_t>(kSlots + index);
    return kSlots;  // checked below; never written
  };
  const std::uint64_t tokens = static_cast<std::uint64_t>(text_tokens) + static_cast<std::uint64_t>(height) * width;
  std::vector<float> out(static_cast<std::size_t>(tokens) * kPairs * 2);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    std::int64_t frame, h, w;
    if (t < text_tokens) {
      frame = h = w = static_cast<std::int64_t>(t);
    } else {
      const std::uint64_t r = t - text_tokens;
      frame = static_cast<std::int64_t>(text_tokens);
      h = static_cast<std::int64_t>(-(static_cast<std::int64_t>(height) - height / 2) + r / width);
      w = static_cast<std::int64_t>(-(static_cast<std::int64_t>(width) - width / 2) + r % width);
    }
    const std::array<std::int64_t, 3> index{frame, h, w};
    for (std::size_t a = 0; a < 3; ++a) {
      const std::uint64_t s = slot(index[a]);
      if (s >= kSlots) {
        return make_error(Errc::InvalidArgument, "dit2d(Qwen21): an image-grid index is outside the rope table");
      }
      const std::uint32_t first = a == 0 ? 0 : (a == 1 ? kAxes[0] / 2 : (kAxes[0] + kAxes[1]) / 2);
      for (std::uint32_t i = 0; i < kAxes[a] / 2; ++i) {
        const std::size_t at = (t * kPairs + first + i) * 2;
        out[at] = table[a][s * (kAxes[a] / 2) + i][0];
        out[at + 1] = table[a][s * (kAxes[a] / 2) + i][1];
      }
    }
  }
  return out;
}

// -------------------------------------------------------------------------------------- attention

// The worker's joint attention: the prefix tokens are causal within the prefix, the target tokens
// attend all keys. The interleaved complex rope runs here in float32 (kernels.complex_norm_rope),
// after H3Block's RMS norm of every head; H3Block's own split-half rope stays at zero angle.
class Qwen21AttentionProvider final : public AttentionProvider {
 public:
  explicit Qwen21AttentionProvider(const Qwen21AttentionState& state) : state_(state) {}

  Status attend(const AttentionCall& call) override {
    const std::uint32_t T = call.tokens, H = call.heads, d = call.head_dim;
    const std::uint64_t inn = static_cast<std::uint64_t>(H) * d, pairs = d / 2;
    if (state_.rope == nullptr || state_.tokens != T || state_.prefix > T) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the attention provider has no rope for this sequence");
    }
    if (state_.rope->size() != static_cast<std::size_t>(T) * pairs * 2) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the rope table has the wrong shape");
    }
    Result<std::vector<float>> q = fetch(*call.context, *call.q, call.activation, T * inn, 0);
    if (!q) return std::move(q).take_error();
    Result<std::vector<float>> k = fetch(*call.context, *call.k, call.activation, T * inn, 0);
    if (!k) return std::move(k).take_error();
    Result<std::vector<float>> v = fetch(*call.context, *call.v, call.activation, T * inn, 0);
    if (!v) return std::move(v).take_error();

    // Interleaved (real, imag) pairs: rotate q and k by the per-token complex frequencies.
    for (int which = 0; which < 2; ++which) {
      std::vector<float>& x = which == 0 ? *q : *k;
      for (std::uint32_t t = 0; t < T; ++t) {
        for (std::uint32_t h = 0; h < H; ++h) {
          for (std::uint32_t p = 0; p < pairs; ++p) {
            const std::size_t at = (static_cast<std::size_t>(t) * H + h) * d + 2 * p;
            const std::size_t ri = (static_cast<std::size_t>(t) * pairs + p) * 2;
            const double c = (*state_.rope)[ri], s = (*state_.rope)[ri + 1];
            const double re = x[at], im = x[at + 1];
            x[at] = static_cast<float>(re * c - im * s);
            x[at + 1] = static_cast<float>(re * s + im * c);
          }
        }
      }
    }

    std::vector<float> out(static_cast<std::size_t>(T) * inn, 0.0F);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
    std::vector<double> probs(T);
    for (std::uint32_t h = 0; h < H; ++h) {
      for (std::uint32_t t = 0; t < T; ++t) {
        // Prefix (text) queries see the keys up to and including themselves; target queries see
        // the whole joint sequence. That is the worker's prefix segments + full target attention.
        const std::uint32_t keys = t < state_.prefix ? t + 1 : T;
        double mx = -1e300;
        for (std::uint32_t s = 0; s < keys; ++s) {
          double acc = 0.0;
          for (std::uint32_t j = 0; j < d; ++j) {
            acc += static_cast<double>(q.value()[(static_cast<std::size_t>(t) * H + h) * d + j]) *
                   static_cast<double>(k.value()[(static_cast<std::size_t>(s) * H + h) * d + j]);
          }
          probs[s] = acc * inv_sqrt_d;
          if (probs[s] > mx) mx = probs[s];
        }
        double sum = 0.0;
        for (std::uint32_t s = 0; s < keys; ++s) sum += (probs[s] = std::exp(probs[s] - mx));
        for (std::uint32_t s = 0; s < keys; ++s) {
          const double p = probs[s] / sum;
          for (std::uint32_t j = 0; j < d; ++j) {
            out[(static_cast<std::size_t>(t) * H + h) * d + j] +=
                static_cast<float>(p * static_cast<double>(v.value()[(static_cast<std::size_t>(s) * H + h) * d + j]));
          }
        }
      }
    }
    return store(*call.context, *call.out, call.activation, 0, out);
  }

 private:
  const Qwen21AttentionState& state_;
};

}  // namespace

Status Qwen21NormProvider::modulate(const zethus::h3::NormCall& call) { return Qwen21NormProviderImpl().modulate(call); }

Result<std::vector<float>> qwen21_rope_table(std::uint32_t text_tokens, std::uint32_t height, std::uint32_t width, double theta) {
  return rope_table(text_tokens, height, width, theta);
}

Result<DitBlock> qwen21_turbo_block(host::Context& context, const SafetensorsFile& file, std::uint32_t block_index, DType activation,
                                    const Qwen21AttentionState& attention) {
  Result<DitBlock> block = DitBlock::create(context, file, *block_dims("qwen21"), block_index, activation);
  if (!block) return std::move(block).take_error();
  block.value().set_norm_provider(std::make_unique<Qwen21NormProvider>());
  block.value().set_attention_provider(std::make_unique<Qwen21AttentionProvider>(attention));
  return block;
}

}  // namespace zethus::core::dit2d
