// Stage B3-C: the native Qwen-Image-2.1 block pieces H3Block cannot express itself.
// See native/core/include/zethus/core/dit2d_qwen21_block.hpp for the arithmetic contract.
#include "zethus/core/dit2d_qwen21_block.hpp"

#include "ltx25_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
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

// Context::op takes a span; the blocks' call sites pass brace lists.
inline Status run_op(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
}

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
// x * (1 + scale) + shift, executed directly on the device via ZETHUS_OP_ROW_NORM with
// ZETHUS_ROWNORM_LAYERNORM (zero GPU->CPU->GPU syncs).
class Qwen21NormProviderImpl final : public NormProvider {
 public:
  Status modulate(const NormCall& call) override {
    const std::uint64_t D = call.hidden;
    if (call.src == nullptr || call.dst == nullptr || D == 0) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): a norm call has no buffers");
    }
    const std::uint64_t row_values = static_cast<std::uint64_t>(h3::kAdaChunks) * D;
    const std::uint64_t mod_bytes = static_cast<std::uint64_t>(call.modulation.size()) * sizeof(float);
    if (mod_bytes == 0) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): a norm call has no modulation rows");
    }
    if (!mod_buf_ || mod_ctx_ != call.context || mod_bytes_ < mod_bytes) {
      Result<host::Buffer> b = call.context->allocate(mod_bytes);
      if (!b) return std::move(b).take_error();
      mod_buf_.emplace(std::move(b).value());
      mod_ctx_ = call.context;
      mod_bytes_ = mod_bytes;
      cached_mod_.clear();
    }
    if (cached_mod_.size() != call.modulation.size() ||
        std::memcmp(cached_mod_.data(), call.modulation.data(), mod_bytes) != 0) {
      if (Status s = call.context->upload(*mod_buf_, 0, std::as_bytes(call.modulation)); !s.ok()) return s;
      cached_mod_.assign(call.modulation.begin(), call.modulation.end());
    }
    const std::uint64_t act_bytes = call.activation == DType::F32 ? 4u : 2u;
    const zethus_dtype act_abi = call.activation == DType::BF16 ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32;
    for (const h3::Segment& seg : call.segments) {
      if (call.modulation.size() < (static_cast<std::size_t>(seg.row) + 1) * row_values) {
        return make_error(Errc::InvalidArgument, "dit2d(Qwen21): a segment names a modulation row the run does not have");
      }
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_ROW_NORM;
      d.dtype = act_abi;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.rows = static_cast<std::int64_t>(seg.rows);
      d.cols = static_cast<std::int64_t>(D);
      d.eps = static_cast<float>(call.eps);
      d.flags = ZETHUS_ROWNORM_LAYERNORM | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SHIFT | ZETHUS_ROWNORM_SCALE_PLUS_ONE;
      const std::uint64_t data_off = static_cast<std::uint64_t>(seg.first) * D * act_bytes;
      const std::uint64_t scale_off = (static_cast<std::uint64_t>(seg.row) * row_values + call.scale_chunk * D) * sizeof(float);
      const std::uint64_t shift_off = (static_cast<std::uint64_t>(seg.row) * row_values + call.shift_chunk * D) * sizeof(float);
      if (Status s = run_op(*call.context, d,
                            {{call.src, data_off}, {call.dst, data_off}, {&*mod_buf_, scale_off}, {&*mod_buf_, shift_off}});
          !s.ok()) {
        return s;
      }
    }
    return {};
  }

 private:
  const host::Context* mod_ctx_{nullptr};
  std::uint64_t mod_bytes_{0};
  std::optional<host::Buffer> mod_buf_;
  std::vector<float> cached_mod_;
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

// The worker's joint attention: the prefix (text) rows are causal and the target rows attend
// every key. Only the prefix - a few hundred tokens at most - is handled on the host, with its
// small causal mask; the target tokens never leave the card: their scores, softmax and values are
// the same batched GEMM/ROW_NEXT operations H3Block's Dense attention queues. q and k already carry
// the real interleaved 3-axis rope, applied by RopeTables on the device.
class Qwen21AttentionProvider final : public AttentionProvider {
 public:
  explicit Qwen21AttentionProvider(const Qwen21AttentionState& state) : state_(state) {}

  Status attend(const AttentionCall& call) override {
    using zethus::ltx25::detail::GemmShape;
    using zethus::ltx25::detail::op_desc;
    using zethus::ltx25::detail::run_gemm;
    const std::uint32_t T = call.tokens, H = call.heads, d = call.head_dim;
    const std::uint64_t inn = static_cast<std::uint64_t>(H) * d, a = activation_bytes(call.activation);
    const std::uint32_t prefix = std::min(state_.prefix, T), target = T - prefix;
    if (state_.tokens != T) {
      return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the attention provider has no layout for this sequence");
    }
    if (Status s = ensure_scratch(*call.context, T, target, call.activation, H, d); !s.ok()) return s;

    if (prefix != 0) {
      // The causal prefix, on the host: O(prefix^2) in the few hundred text tokens, not in the
      // thousands of image tokens. q/k/v arrive already rotated, in [token, head, dim] order.
      Result<std::vector<float>> q = fetch(*call.context, *call.q, call.activation, prefix * inn, 0);
      if (!q) return std::move(q).take_error();
      Result<std::vector<float>> k = fetch(*call.context, *call.k, call.activation, prefix * inn, 0);
      if (!k) return std::move(k).take_error();
      Result<std::vector<float>> v = fetch(*call.context, *call.v, call.activation, prefix * inn, 0);
      if (!v) return std::move(v).take_error();
      std::vector<float> out(static_cast<std::size_t>(prefix) * inn, 0.0F);
      const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
      std::vector<double> probs(prefix);
      for (std::uint32_t h = 0; h < H; ++h) {
        for (std::uint32_t t = 0; t < prefix; ++t) {
          double mx = -1e300;
          for (std::uint32_t s = 0; s <= t; ++s) {
            double acc = 0.0;
            for (std::uint32_t j = 0; j < d; ++j) {
              acc += static_cast<double>(q.value()[(static_cast<std::size_t>(t) * H + h) * d + j]) *
                     static_cast<double>(k.value()[(static_cast<std::size_t>(s) * H + h) * d + j]);
            }
            probs[s] = acc * inv_sqrt_d;
            if (probs[s] > mx) mx = probs[s];
          }
          double sum = 0.0;
          for (std::uint32_t s = 0; s <= t; ++s) sum += (probs[s] = std::exp(probs[s] - mx));
          for (std::uint32_t s = 0; s <= t; ++s) {
            const double p = probs[s] / sum;
            for (std::uint32_t j = 0; j < d; ++j) {
              out[(static_cast<std::size_t>(t) * H + h) * d + j] +=
                  static_cast<float>(p * static_cast<double>(v.value()[(static_cast<std::size_t>(s) * H + h) * d + j]));
            }
          }
        }
      }
      if (Status s = store(*call.context, *call.out, call.activation, 0, out); !s.ok()) return s;
    }
    if (target == 0) return {};

    Scratch& sc = scratch_;
    zethus_op_desc split = op_desc(ZETHUS_OP_HEADS_SPLIT, call.activation, T, 0);
    split.heads = H;
    split.head_dim = d;
    if (Status s = run_op(*call.context, split, {{call.q, 0}, {&*sc.qh, 0}}); !s.ok()) return s;
    if (Status s = run_op(*call.context, split, {{call.k, 0}, {&*sc.kh, 0}}); !s.ok()) return s;
    if (Status s = run_op(*call.context, split, {{call.v, 0}, {&*sc.vh, 0}}); !s.ok()) return s;

    const bool narrow = call.activation != DType::F32;
    const host::Buffer& prob_buffer = narrow ? *sc.probs : *sc.scores;
    constexpr std::uint64_t kRows = 64;  // bounded score scratch: H * 64 * T float32
    for (std::uint64_t q0 = 0; q0 < target; q0 += kRows) {
      const std::uint64_t rows = std::min<std::uint64_t>(kRows, target - q0);
      GemmShape scores;
      scores.m = static_cast<std::int64_t>(rows);
      scores.n = static_cast<std::int64_t>(T);
      scores.k = static_cast<std::int64_t>(d);
      scores.batch = H;
      scores.trans_b = true;
      scores.a = scores.b = call.activation;
      scores.c = DType::F32;
      scores.lda = scores.ldb = static_cast<std::int64_t>(d);
      scores.ldc = static_cast<std::int64_t>(T);
      scores.stride_a = scores.stride_b = static_cast<std::int64_t>(T) * d;
      scores.stride_c = static_cast<std::int64_t>(rows * T);
      scores.alpha = 1.0 / std::sqrt(static_cast<double>(d));
      if (Status s = run_gemm(*call.context, "", scores, {&*sc.qh, (prefix + q0) * d * a}, {&*sc.kh, 0},
                              {&*sc.scores, 0});
          !s.ok()) {
        return s;
      }
      zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, H * rows, T);
      if (narrow) {
        softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
        softmax.aux_dtype = zethus::ltx25::detail::code(call.activation);
        if (Status s = run_op(*call.context, softmax, {{&*sc.scores, 0}, {&prob_buffer, 0}}); !s.ok()) return s;
      } else {
        if (Status s = run_op(*call.context, softmax, {{&*sc.scores, 0}, {&*sc.scores, 0}}); !s.ok()) return s;
      }
      GemmShape values;
      values.m = static_cast<std::int64_t>(rows);
      values.n = static_cast<std::int64_t>(d);
      values.k = static_cast<std::int64_t>(T);
      values.batch = H;
      values.a = values.b = values.c = call.activation;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = values.ldc = static_cast<std::int64_t>(d);
      values.stride_a = static_cast<std::int64_t>(rows * T);
      values.stride_b = static_cast<std::int64_t>(T * d);
      values.stride_c = static_cast<std::int64_t>(target * d);
      if (Status s = run_gemm(*call.context, "", values, {&prob_buffer, 0}, {&*sc.vh, 0},
                              {&*sc.ctxh, q0 * d * a});
          !s.ok()) {
        return s;
      }
    }
    zethus_op_desc merge = op_desc(ZETHUS_OP_HEADS_MERGE, call.activation, target, 0);
    merge.heads = H;
    merge.head_dim = d;
    return run_op(*call.context, merge, {{&*sc.ctxh, 0}, {call.out, static_cast<std::uint64_t>(prefix) * inn * a}});
  }

 private:
  struct Scratch {
    std::uint32_t tokens{0}, target{0};
    std::optional<host::Buffer> qh, kh, vh, scores, probs, ctxh;
  };

  Status ensure_scratch(host::Context& ctx, std::uint32_t tokens, std::uint32_t target, DType act, std::uint32_t heads, std::uint32_t dim) {
    if (scratch_.tokens == tokens && scratch_.target == target && heads_ == heads && head_dim_ == dim) return {};
    if (scratch_.qh) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    Scratch fresh;
    fresh.tokens = tokens;
    fresh.target = target;
    heads_ = heads;
    head_dim_ = dim;
    const std::uint64_t H = heads, d = dim, a = activation_bytes(act);
    const std::uint64_t rows = std::min<std::uint64_t>(64, target ? target : 1);
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {{&fresh.qh, H * tokens * d * a},
                          {&fresh.kh, H * tokens * d * a},
                          {&fresh.vh, H * tokens * d * a},
                          {&fresh.scores, H * rows * tokens * 4},
                          {&fresh.probs, act == DType::F32 ? 0 : H * rows * tokens * a},
                          {&fresh.ctxh, H * target * d * a}};
    for (const Item& item : items) {
      if (item.bytes == 0) continue;
      Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    scratch_ = std::move(fresh);
    return {};
  }

  const Qwen21AttentionState& state_;
  Scratch scratch_;
  std::uint32_t heads_{32}, head_dim_{128};
};

}  // namespace

Status Qwen21NormProvider::modulate(const zethus::h3::NormCall& call) { return Qwen21NormProviderImpl().modulate(call); }

std::unique_ptr<AttentionProvider> make_qwen21_attention_provider(const Qwen21AttentionState& state) {
  return std::make_unique<Qwen21AttentionProvider>(state);
}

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
