#include "zethus/core/wan22_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>

#include "ltx25_device.hpp"

namespace zethus::wan22 {
namespace {
using ltx25::detail::GemmShape;
using ltx25::detail::code;
using ltx25::detail::op_desc;
constexpr std::uint64_t kMaxElements = 0x7fffffff;
constexpr std::size_t kUploadBytes = 16ull << 20;
constexpr std::uint64_t kBiasElements = 1ull << 20;  // at most 4 MiB of host position metadata
constexpr std::array<const char*, 8> kStems{
    "attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate.0", "ffn.fc1", "ffn.fc2", "pos_embedding.embedding"};
Error error(Errc c, const std::string& message) { return make_error(c, "Wan UMT5: " + message); }
Status poll(const std::function<bool()>& cancel) {
  if (cancel && cancel()) return error(Errc::Cancelled, "cancelled");
  return {};
}
#define WT_TRY(expr) do { auto wt_status = (expr); if (!wt_status) return std::move(wt_status).take_error(); } while (false)

bool product(std::uint64_t a, std::uint64_t b) { return a && b && a <= kMaxElements / b; }
Status check_config(const Umt5Config& c) {
  if (!c.vocab || c.vocab > 256384 || !c.dim || c.dim > 4096 || c.dim_attn != c.dim ||
      !c.ffn_dim || c.ffn_dim > 10240 || !c.num_heads || c.num_heads > 64 || c.dim % c.num_heads ||
      c.dim / c.num_heads > 64 || !c.num_blocks || c.num_blocks > 24 || c.shared_pos ||
      c.num_buckets < 4 || c.num_buckets > 32 || c.num_buckets % 4 ||
      c.max_distance <= c.num_buckets / 4 || c.max_distance > 128 ||
      !std::isfinite(c.eps) || c.eps <= 0)
    return error(Errc::InvalidArgument, "invalid config (bounded unshared UMT5, dim_attn == dim required)");
  if (!product(c.vocab, c.dim) || !product(c.dim, c.dim) || !product(c.dim, c.ffn_dim))
    return error(Errc::LimitExceeded, "config extent exceeds signed device index bound");
  return {};
}
Status check_options(const Umt5Config& c, const TextOptions& o) {
  WT_TRY(check_config(c));
  if (o.activation != DType::BF16 && o.activation != DType::F32)
    return error(Errc::Unsupported, "activation must be BF16 or F32 (no F16/clamp path)");
  if (!o.tokens || o.tokens > 512 || !o.query_chunk || o.query_chunk > 512 ||
      !product(o.tokens, c.dim) || !product(o.tokens, c.ffn_dim) ||
      o.score_budget_elements < std::uint64_t{c.num_heads} * o.tokens || o.score_budget_elements > kMaxElements)
    return error(Errc::InvalidArgument, "invalid fixed token count, query chunk or score budget");
  return {};
}
std::string prefix(std::uint32_t block) { return "blocks." + std::to_string(block) + "."; }
std::pair<std::uint32_t, std::uint32_t> shape(const Umt5Config& c, std::size_t linear) {
  if (linear == 7) return {c.num_buckets, c.num_heads};
  return {linear == 4 || linear == 5 ? c.ffn_dim : c.dim, linear == 6 ? c.ffn_dim : c.dim};
}
Status tensor(const SafetensorsIndex& index, const std::string& name, DType dtype,
              std::initializer_list<std::uint64_t> dims, const std::function<bool()>& cancel) {
  WT_TRY(poll(cancel));
  const auto* t = index.find(name);
  if (!t) return error(Errc::NotFound, "preflight missing " + name);
  std::uint64_t elements = 1;
  for (const auto d : dims) {
    if (!product(elements, d)) return error(Errc::LimitExceeded, "preflight extent overflow " + name);
    elements *= d;
  }
  const auto bytes = elements * dtype_size(dtype);
  if (t->name != name || t->dtype != dtype || t->rank != dims.size() ||
      !std::equal(dims.begin(), dims.end(), t->dims.begin()) || t->element_count != elements || t->nbytes != bytes ||
      t->data_end < t->data_begin || t->data_end - t->data_begin != bytes ||
      t->data_end > index.data_size || t->file_offset < index.data_offset ||
      t->file_offset - index.data_offset != t->data_begin || t->file_offset > index.file_size ||
      bytes > index.file_size - t->file_offset)
    return error(Errc::Corrupt, "preflight dtype/rank/extent/bytes mismatch " + name);
  return {};
}
float bf16_at(std::span<const std::byte> b, std::size_t at) {
  std::uint16_t bits;
  std::memcpy(&bits, b.data() + 2 * at, 2);
  return bf16_to_f32(bits);
}
float rounded_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }
Result<std::vector<float>> small_vector(const SafetensorsFile& f, const std::string& name, bool scale,
                                       const std::function<bool()>& cancel) {
  WT_TRY(poll(cancel));
  auto b = f.tensor_bytes(*f.index().find(name));
  if (!b) return std::move(b).take_error();
  std::vector<float> values(b->size() / 2);
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i % 1024 == 0) WT_TRY(poll(cancel));
    values[i] = bf16_at(*b, i);
    if (!std::isfinite(values[i]) || (scale && std::abs(values[i]) > 0x1.fep127f / 128.0f))
      return error(Errc::Corrupt, "nonfinite BF16 or row-scale overflow " + name);
  }
  return values;
}
struct QuantWeight {
  std::span<const std::byte> raw;  // aliases retained checkpoint mapping; never host-dense-dequantized
  std::vector<float> scales;
  float input_scale{0}, output_scale{0};  // Quanto scalar metadata, NOT activation multipliers
};
struct BlockMetadata {
  std::array<QuantWeight, 7> linears;
  std::array<std::vector<float>, 2> gamma;
  std::vector<float> relative;  // tiny per-block BF16-materialized table
};
Result<QuantWeight> bind_quant(const SafetensorsFile& f, const std::string& stem,
                               const std::function<bool()>& cancel) {
  QuantWeight w;
  WT_TRY(poll(cancel));
  auto b = f.tensor_bytes(*f.index().find(stem + ".weight._data"));
  if (!b) return std::move(b).take_error();
  w.raw = *b;
  auto scales = small_vector(f, stem + ".weight._scale", true, cancel);
  if (!scales) return std::move(scales).take_error();
  w.scales = std::move(scales).value();
  for (const auto& item : {std::pair{".input_scale", &w.input_scale}, std::pair{".output_scale", &w.output_scale}}) {
    auto scalar = small_vector(f, stem + item.first, false, cancel);
    if (!scalar) return std::move(scalar).take_error();
    *item.second = scalar->front();
  }
  return w;
}
struct Drain {
  host::Context& ctx;
  bool done{false};
  ~Drain() { if (!done) (void)ctx.synchronize(); }
};
}  // namespace

Status validate_umt5_checkpoint(const SafetensorsIndex& index, const Umt5Config& c,
                                const std::function<bool()>& cancel) {
  WT_TRY(poll(cancel));
  WT_TRY(check_config(c));
  WT_TRY(tensor(index, "token_embedding.weight", DType::BF16, {c.vocab, c.dim}, cancel));
  WT_TRY(tensor(index, "norm.weight", DType::BF16, {c.dim}, cancel));
  for (std::uint32_t block = 0; block < c.num_blocks; ++block) {
    const auto p = prefix(block);
    for (const auto* n : {"norm1.weight", "norm2.weight"})
      WT_TRY(tensor(index, p + n, DType::BF16, {c.dim}, cancel));
    for (std::size_t i = 0; i < kStems.size(); ++i) {
      const auto stem = p + kStems[i];
      const auto [out, in] = shape(c, i);
      WT_TRY(tensor(index, stem + ".weight._data", DType::I8, {out, in}, cancel));
      WT_TRY(tensor(index, stem + ".weight._scale", DType::BF16, {out, 1}, cancel));
      WT_TRY(tensor(index, stem + ".input_scale", DType::BF16, {}, cancel));
      WT_TRY(tensor(index, stem + ".output_scale", DType::BF16, {}, cancel));
    }
  }
  return poll(cancel);
}

std::uint32_t umt5_relative_bucket(std::int32_t relative, std::uint32_t buckets,
                                  std::uint32_t max_distance) noexcept {
  if (buckets < 4 || buckets > 32 || buckets % 4 || max_distance <= buckets / 4) return 0;
  const auto half = buckets / 2, exact = half / 2;
  const auto distance = static_cast<std::uint64_t>(relative < 0 ? -static_cast<std::int64_t>(relative) : relative);
  std::uint32_t local;
  if (distance < exact) local = static_cast<std::uint32_t>(distance);
  else {
    // Python's math.log scalar is converted to float32 by torch's tensor division. Do not use a double log ratio.
    const float denominator = static_cast<float>(std::log(static_cast<double>(max_distance) / exact));
    const float logarithm = std::log(static_cast<float>(distance) / static_cast<float>(exact));
    const float ratio = logarithm / denominator;
    const float step = ratio * static_cast<float>(half - exact);
    local = std::min(half - 1, exact + static_cast<std::uint32_t>(step));
  }
  return local + (relative > 0 ? half : 0);
}

struct Wan22TextEncoder::Impl {
  host::Context* ctx;
  Umt5Config config;
  TextOptions options;
  std::shared_ptr<const SafetensorsFile> file;
  std::shared_ptr<const MappedFile> mapping;  // protects aliased spans even if the external mutable owner calls close()
  std::span<const std::byte> embeddings;
  std::vector<float> final_gamma;
  std::vector<BlockMetadata> blocks;
  std::array<std::uint8_t, 1023> position_buckets{};  // one byte per signed distance, NOT an all-layer bias cache
  std::uint32_t chunk_rows{0}, published_rows{0};
  bool ready{false}, busy{false};
  struct DeviceWeight { std::optional<host::Buffer> dense, raw, scales; };
  std::array<DeviceWeight, 7> weights;
  std::array<std::optional<host::Buffer>, 3> gamma;  // current norm1/norm2 and persistent final norm
  std::optional<host::Buffer> bf16_workspace;
  enum Slot : std::size_t { X, Norm, Q, K, V, Qh, Kh, Vh, Ch, Core, Attention, Gate, Value,
                            Scores, Bias, Candidate, Published, EmbeddingBF16, Count };
  std::array<std::optional<host::Buffer>, Count> buffers;

  Impl(host::Context& context, std::shared_ptr<const SafetensorsFile> source, Umt5Config c, TextOptions o)
      : ctx(&context), config(c), options(std::move(o)), file(std::move(source)), mapping(file->mapping()) {
    const auto per_row = std::uint64_t{config.num_heads} * options.tokens;
    chunk_rows = static_cast<std::uint32_t>(std::min({std::uint64_t{options.tokens}, std::uint64_t{options.query_chunk},
                                                   options.score_budget_elements / per_row, kBiasElements / per_row}));
    const auto offset = static_cast<std::int32_t>(options.tokens) - 1;
    for (auto relative = -offset; relative <= offset; ++relative)
      position_buckets[static_cast<std::size_t>(relative + offset)] = static_cast<std::uint8_t>(
          umt5_relative_bucket(relative, config.num_buckets, config.max_distance));
  }
  ~Impl() { (void)ctx->synchronize(); }  // drain BEFORE any buffers, views, or mapping holds are released
  host::Buffer& buf(Slot slot) { return *buffers[slot]; }
  Status open() const {
    if (file->closed() || !mapping) return error(Errc::InvalidHandle, "checkpoint mapping is closed");
    return {};
  }
  Status allocate(std::optional<host::Buffer>& dst, std::uint64_t bytes) {
    auto b = ctx->allocate(std::max<std::uint64_t>(bytes, 16));
    if (!b) return std::move(b).take_error();
    dst.emplace(std::move(b).value());
    return {};
  }
  Status upload(const host::Buffer& dst, std::span<const std::byte> bytes, const std::function<bool()>& cancel) {
    for (std::size_t at = 0; at < bytes.size(); at += kUploadBytes) {
      WT_TRY(poll(cancel));
      WT_TRY(ctx->upload_async(dst, at, bytes.subspan(at, std::min(kUploadBytes, bytes.size() - at))));
    }
    return poll(cancel);
  }
  Status upload_values(const host::Buffer& dst, DType type, std::span<const float> values,
                        const std::function<bool()>& cancel) {
    WT_TRY(poll(cancel));
    // Only small norm vectors use this; never a dense linear weight or activation layer.
    auto bytes = ltx25::detail::encode(type, values);
    return upload(dst, bytes, cancel);
  }
  Status op(zethus_op_desc d, std::initializer_list<host::BufferRef> refs, const std::function<bool()>& cancel) {
    WT_TRY(poll(cancel));
    WT_TRY(ctx->op(d, std::span<const host::BufferRef>(refs.begin(), refs.size())));
    return poll(cancel);
  }
  Status gemm(const GemmShape& g, host::BufferRef a, host::BufferRef b, host::BufferRef out,
               const std::function<bool()>& cancel) {
    WT_TRY(poll(cancel));  // OpGate does NOT observe GEMMs
    WT_TRY(ltx25::detail::run_gemm(*ctx, options.gemm_implementation, g, a, b, out));
    return poll(cancel);
  }
  Status convert(host::BufferRef src, DType from, host::BufferRef dst, DType to, std::uint64_t rows,
                  std::uint64_t cols, const std::function<bool()>& cancel) {
    auto d = op_desc(ZETHUS_OP_CONVERT_ROWS, to, rows, cols);
    d.aux_dtype = code(from);
    return op(d, {src, dst}, cancel);
  }
  Status bind(const std::function<bool()>& cancel) {
    // Caller has already preflighted EVERY binding before this first tensor_bytes call.
    auto e = file->tensor_bytes(*file->index().find("token_embedding.weight"));
    if (!e) return std::move(e).take_error();
    embeddings = *e;  // view only: the 2 GB production table stays mapped
    auto n = small_vector(*file, "norm.weight", false, cancel);
    if (!n) return std::move(n).take_error();
    final_gamma = std::move(n).value();
    blocks.resize(config.num_blocks);
    for (std::uint32_t i = 0; i < config.num_blocks; ++i) {
      WT_TRY(poll(cancel));
      auto& block = blocks[i];
      const auto p = prefix(i);
      for (std::size_t j = 0; j < 2; ++j) {
        auto g = small_vector(*file, p + (j == 0 ? "norm1.weight" : "norm2.weight"), false, cancel);
        if (!g) return std::move(g).take_error();
        block.gamma[j] = std::move(g).value();
      }
      for (std::size_t j = 0; j < kStems.size(); ++j) {
        auto q = bind_quant(*file, p + kStems[j], cancel);
        if (!q) return std::move(q).take_error();
        if (j != 7) block.linears[j] = std::move(q).value();
        else {
          block.relative.resize(std::size_t{config.num_buckets} * config.num_heads);
          for (std::size_t at = 0; at < block.relative.size(); ++at) {
            if (at % 1024 == 0) WT_TRY(poll(cancel));
            std::int8_t raw;
            std::memcpy(&raw, q->raw.data() + at, 1);
            block.relative[at] = rounded_bf16(static_cast<float>(raw) * q->scales[at / config.num_heads]);
          }
        }
      }
    }
    return poll(cancel);
  }
  Status initialize(const std::function<bool()>& cancel) {
    // All small payloads are finite and owned before the first device allocation.
    std::uint64_t largest = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      WT_TRY(poll(cancel));
      const auto [out, in] = shape(config, i);
      const auto elements = std::uint64_t{out} * in;
      largest = std::max(largest, elements);
      WT_TRY(allocate(weights[i].dense, elements * dtype_size(options.activation)));
      WT_TRY(allocate(weights[i].raw, elements));
      WT_TRY(allocate(weights[i].scales, std::uint64_t{out} * sizeof(float)));
    }
    if (options.activation == DType::F32) WT_TRY(allocate(bf16_workspace, largest * 2));
    for (auto& g : gamma) WT_TRY(allocate(g, std::uint64_t{config.dim} * dtype_size(options.activation)));
    WT_TRY(upload_values(*gamma[2], options.activation, final_gamma, cancel));
    const auto T = std::uint64_t{options.tokens}, D = std::uint64_t{config.dim};
    for (std::size_t i = 0; i < Count; ++i) {
      WT_TRY(poll(cancel));
      if (i == EmbeddingBF16 && options.activation == DType::BF16) continue;
      const auto n = i == Gate || i == Value ? T * config.ffn_dim :
                     i == Scores || i == Bias ? std::uint64_t{config.num_heads} * chunk_rows * T : T * D;
      WT_TRY(allocate(buffers[i], n * (i == EmbeddingBF16 ? 2 : dtype_size(options.activation))));
    }
    WT_TRY(ctx->fence_uploads());
    WT_TRY(ctx->synchronize());
    return poll(cancel);
  }
  Status refill(std::uint32_t index, const std::function<bool()>& cancel) {
    ready = false;
    WT_TRY(open());
    WT_TRY(poll(cancel));
    // Serial reuse: the previous layer's readers AND standby decode are finished before either set is overwritten.
    WT_TRY(ctx->synchronize());
    const auto& block = blocks[index];
    for (std::size_t i = 0; i < weights.size(); ++i) {
      WT_TRY(upload(*weights[i].raw, block.linears[i].raw, cancel));
      WT_TRY(upload(*weights[i].scales, std::as_bytes(std::span(block.linears[i].scales)), cancel));
    }
    for (std::size_t i = 0; i < 2; ++i)
      WT_TRY(upload_values(*gamma[i], options.activation, block.gamma[i], cancel));
    WT_TRY(poll(cancel));
    WT_TRY(ctx->fence_uploads());  // no decode may read an incomplete upload
    for (std::size_t i = 0; i < weights.size(); ++i) {
      const auto [out, in] = shape(config, i);
      auto& target = options.activation == DType::F32 ? *bf16_workspace : *weights[i].dense;
      // Bounded decode/conversion polls as well as bounded transfer polls, without host-dense weights.
      const auto rows_per_piece = std::max<std::uint64_t>(1, kUploadBytes / (std::uint64_t{in} * 2));
      for (std::uint64_t row = 0; row < out; row += rows_per_piece) {
        const auto rows = std::min<std::uint64_t>(rows_per_piece, out - row);
        auto d = op_desc(ZETHUS_OP_DEQUANT_INT8, DType::BF16, rows, in);
        d.aux_dtype = code(DType::F32);
        WT_TRY(op(d, {{&*weights[i].raw, row * in}, {&*weights[i].scales, row * 4}, {&target, row * in * 2}}, cancel));
        if (options.activation == DType::F32)
          WT_TRY(convert({&target, row * in * 2}, DType::BF16, {&*weights[i].dense, row * in * 4}, DType::F32, rows, in, cancel));
      }
    }
    WT_TRY(poll(cancel));
    ready = true;  // only a COMPLETE refill can execute
    return {};
  }
  Status norm(const host::Buffer& src, const host::Buffer& dst, const host::Buffer& weight,
               const std::function<bool()>& cancel) {
    auto d = op_desc(ZETHUS_OP_ROW_NORM, options.activation, options.tokens, config.dim);
    d.flags = ZETHUS_ROWNORM_RMS;
    d.eps = config.eps;
    WT_TRY(op(d, {{&src, 0}, {&dst, 0}}, cancel));  // explicit BF16 normalized-value rounding
    d.flags = ZETHUS_ROWNORM_WEIGHT;
    d.eps = 0;
    d.aux_dtype = code(options.activation);
    return op(d, {{&dst, 0}, {&dst, 0}, {&weight, 0}}, cancel);  // separate gamma-product rounding
  }
  Status linear(std::size_t i, Slot src, Slot dst, const std::function<bool()>& cancel) {
    const auto [out, in] = shape(config, i);
    GemmShape g;
    g.m = options.tokens; g.n = out; g.k = in;
    g.a = g.b = g.c = options.activation;
    g.trans_b = true; g.lda = g.ldb = in; g.ldc = out;
    return gemm(g, {&buf(src), 0}, {&*weights[i].dense, 0}, {&buf(dst), 0}, cancel);
  }
  Status binary(zethus_op_kind kind, Slot a, Slot b, Slot dst, std::uint64_t rows, std::uint64_t cols,
                 const std::function<bool()>& cancel) {
    return op(op_desc(kind, options.activation, rows, cols), {{&buf(a), 0}, {&buf(b), 0}, {&buf(dst), 0}}, cancel);
  }
  Status attention(const BlockMetadata& block, std::uint32_t valid, const std::function<bool()>& cancel) {
    const auto T = std::uint64_t{options.tokens}, H = std::uint64_t{config.num_heads};
    const auto HD = config.dim / config.num_heads;
    const auto unit = dtype_size(options.activation);
    for (const auto& pair : {std::pair{Q, Qh}, std::pair{K, Kh}, std::pair{V, Vh}}) {
      auto d = op_desc(ZETHUS_OP_HEADS_SPLIT, options.activation, T, 0);
      d.heads = config.num_heads; d.head_dim = HD;
      WT_TRY(op(d, {{&buf(pair.first), 0}, {&buf(pair.second), 0}}, cancel));
    }
    std::vector<std::byte> bias(static_cast<std::size_t>(H * chunk_rows * T * unit));  // exactly one encoded chunk
    for (std::uint64_t q0 = 0; q0 < T; q0 += chunk_rows) {
      WT_TRY(poll(cancel));
      const auto rows = std::min<std::uint64_t>(chunk_rows, T - q0);
      // This is tiny weight/position preparation, never host activation computation.
      const float minimum = options.activation == DType::BF16 ? -0x1.fep127f : -std::numeric_limits<float>::max();
      for (std::uint64_t h = 0; h < H; ++h) {
        WT_TRY(poll(cancel));
        for (std::uint64_t q = 0; q < rows; ++q) {
          for (std::uint64_t k = 0; k < T; ++k) {
            const auto bucket = position_buckets[static_cast<std::size_t>(k + T - 1 - (q0 + q))];
            const float value = k < valid ? block.relative[bucket * H + h] : minimum;
            const auto at = ((h * rows + q) * T + k) * unit;
            if (options.activation == DType::BF16) {
              const auto bits = f32_to_bf16(value);
              std::memcpy(bias.data() + at, &bits, 2);
            } else std::memcpy(bias.data() + at, &value, 4);
          }
        }
      }
      // Bias scratch was read by the previous chunk; async copies must not race those readers.
      WT_TRY(ctx->synchronize());
      WT_TRY(upload(buf(Bias), std::span(bias).first(static_cast<std::size_t>(H * rows * T * unit)), cancel));
      WT_TRY(ctx->fence_uploads());
      GemmShape score;
      score.m = static_cast<std::int64_t>(rows); score.n = static_cast<std::int64_t>(T); score.k = HD;
      score.batch = static_cast<std::int64_t>(H); score.trans_b = true;
      score.a = score.b = score.c = options.activation;
      score.lda = score.ldb = HD; score.ldc = static_cast<std::int64_t>(T);
      score.stride_a = score.stride_b = static_cast<std::int64_t>(T * HD);
      score.stride_c = static_cast<std::int64_t>(rows * T);
      score.alpha = 1;  // UMT5 is UNscaled (not 1/sqrt(head_dim)); scores round to BF16 in legacy mode
      WT_TRY(gemm(score, {&buf(Qh), q0 * HD * unit}, {&buf(Kh), 0}, {&buf(Scores), 0}, cancel));
      WT_TRY(binary(ZETHUS_OP_ADD, Scores, Bias, Scores, H * rows, T, cancel));
      WT_TRY(op(op_desc(ZETHUS_OP_SOFTMAX_ROWS, options.activation, H * rows, T),
                {{&buf(Scores), 0}, {&buf(Scores), 0}}, cancel));  // F32 arithmetic, result in activation dtype
      GemmShape value;
      value.m = static_cast<std::int64_t>(rows); value.n = HD; value.k = static_cast<std::int64_t>(T);
      value.batch = static_cast<std::int64_t>(H); value.a = value.b = value.c = options.activation;
      value.lda = static_cast<std::int64_t>(T); value.ldb = value.ldc = HD;
      value.stride_a = static_cast<std::int64_t>(rows * T);
      value.stride_b = value.stride_c = static_cast<std::int64_t>(T * HD);
      WT_TRY(gemm(value, {&buf(Scores), 0}, {&buf(Vh), 0}, {&buf(Ch), q0 * HD * unit}, cancel));
    }
    auto d = op_desc(ZETHUS_OP_HEADS_MERGE, options.activation, T, 0);
    d.heads = config.num_heads; d.head_dim = HD;
    WT_TRY(op(d, {{&buf(Ch), 0}, {&buf(Core), 0}}, cancel));
    return linear(3, Core, Attention, cancel);
  }
  Result<std::vector<std::int64_t>> input(std::span<const std::int64_t> ids, std::uint32_t valid,
                                         const std::function<bool()>& cancel) const {
    WT_TRY(open());
    WT_TRY(poll(cancel));
    if (!valid || valid > ids.size() || ids.size() > options.tokens)
      return error(Errc::InvalidArgument, "IDs need a nonempty active prefix within fixed tokens");
    // Check ALL caller IDs before touching even a single embedding payload row.
    for (const auto id : ids)
      if (id < 0 || static_cast<std::uint64_t>(id) >= config.vocab)
        return error(Errc::InvalidArgument, "token ID outside vocabulary (including padded IDs)");
    std::vector<std::int64_t> padded(options.tokens, 0);
    std::copy(ids.begin(), ids.end(), padded.begin());
    return padded;
  }
  Status run(std::span<const std::int64_t> padded, std::uint32_t valid, const std::function<bool()>& cancel) {
    WT_TRY(open());
    const auto D = std::uint64_t{config.dim}, T = std::uint64_t{options.tokens};
    std::vector<std::byte> packed(static_cast<std::size_t>(T * D * 2));
    for (std::uint64_t row = 0; row < T; ++row) {
      WT_TRY(poll(cancel));
      const auto at = static_cast<std::uint64_t>(padded[row]) * D * 2;
      const auto bytes = embeddings.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(D * 2));
      for (std::uint64_t col = 0; col < D; ++col)
        if (!std::isfinite(bf16_at(bytes, static_cast<std::size_t>(col))))
          return error(Errc::Corrupt, "nonfinite requested token_embedding.weight row " + std::to_string(padded[row]));
      std::memcpy(packed.data() + row * D * 2, bytes.data(), bytes.size());
    }
    WT_TRY(ctx->synchronize());
    auto& embedding_dst = options.activation == DType::BF16 ? buf(X) : buf(EmbeddingBF16);
    WT_TRY(upload(embedding_dst, packed, cancel));
    WT_TRY(ctx->fence_uploads());
    if (options.activation == DType::F32)
      WT_TRY(convert({&embedding_dst, 0}, DType::BF16, {&buf(X), 0}, DType::F32, T, D, cancel));
    for (std::uint32_t i = 0; i < config.num_blocks; ++i) {
      WT_TRY(refill(i, cancel));
      if (!ready) return error(Errc::Internal, "attempted forward with partial weights");
      WT_TRY(norm(buf(X), buf(Norm), *gamma[0], cancel));
      WT_TRY(linear(0, Norm, Q, cancel));
      WT_TRY(linear(1, Norm, K, cancel));
      WT_TRY(linear(2, Norm, V, cancel));
      WT_TRY(attention(blocks[i], valid, cancel));
      WT_TRY(binary(ZETHUS_OP_ADD, X, Attention, X, T, D, cancel));
      WT_TRY(norm(buf(X), buf(Norm), *gamma[1], cancel));
      WT_TRY(linear(4, Norm, Gate, cancel));
      WT_TRY(op(op_desc(ZETHUS_OP_GELU_TANH, options.activation, T, config.ffn_dim), {{&buf(Gate), 0}, {&buf(Gate), 0}}, cancel));
      WT_TRY(linear(5, Norm, Value, cancel));
      WT_TRY(binary(ZETHUS_OP_MUL, Value, Gate, Value, T, config.ffn_dim, cancel));
      WT_TRY(linear(6, Value, Attention, cancel));
      WT_TRY(binary(ZETHUS_OP_ADD, X, Attention, X, T, D, cancel));
    }
    // Full fixed padded rows run every layer and final norm; only publication is cropped.
    WT_TRY(norm(buf(X), buf(Candidate), *gamma[2], cancel));
    WT_TRY(ctx->synchronize());
    return poll(cancel);
  }
  TextDeviceView view() const noexcept {
    if (!published_rows) return {};
    return {{&*buffers[Published], 0}, published_rows, config.dim, options.activation};
  }
  void publish(std::uint32_t valid) {
    buffers[Candidate].swap(buffers[Published]);
    published_rows = valid;
  }
  Result<std::vector<float>> download(std::uint32_t valid, const std::function<bool()>& cancel) {
    const auto n = std::size_t{valid} * config.dim, unit = dtype_size(options.activation);
    std::vector<float> out(n);
    std::vector<std::byte> bytes(std::min<std::size_t>(n * unit, kUploadBytes));
    for (std::size_t at = 0; at < n * unit; at += bytes.size()) {
      WT_TRY(poll(cancel));
      const auto count = std::min(bytes.size(), n * unit - at);
      WT_TRY(ctx->download(buf(Candidate), at, std::span(bytes).first(count)));
      ltx25::detail::decode_into(options.activation, std::span(bytes).first(count), std::span(out).subspan(at / unit, count / unit));
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (i % 1024 == 0) WT_TRY(poll(cancel));
      if (!std::isfinite(out[i])) return error(Errc::Device, "nonfinite encoder output");
    }
    return out;
  }
};

Wan22TextEncoder::Wan22TextEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22TextEncoder::Wan22TextEncoder(Wan22TextEncoder&&) noexcept = default;
Wan22TextEncoder& Wan22TextEncoder::operator=(Wan22TextEncoder&&) noexcept = default;
Wan22TextEncoder::~Wan22TextEncoder() = default;
Result<Wan22TextEncoder> Wan22TextEncoder::create(host::Context& ctx, std::shared_ptr<const SafetensorsFile> file,
                                                 Umt5Config config, TextOptions options, const std::function<bool()>& cancel) {
  WT_TRY(poll(cancel));
  WT_TRY(check_options(config, options));
  if (!file || file->closed()) return error(Errc::InvalidHandle, "checkpoint mapping is closed or null");
  WT_TRY(validate_umt5_checkpoint(file->index(), config, cancel));
  auto impl = std::make_unique<Impl>(ctx, std::move(file), config, std::move(options));
  WT_TRY(impl->bind(cancel));
  WT_TRY(impl->initialize(cancel));
  return Wan22TextEncoder(std::move(impl));
}
namespace {
Result<std::uint32_t> mask_length(std::span<const std::int64_t> ids, std::span<const std::uint8_t> mask, std::uint32_t tokens) {
  if (ids.size() != tokens || mask.size() != tokens) return error(Errc::InvalidArgument, "mask form requires full fixed IDs and mask");
  std::uint32_t valid = 0;
  bool ended = false;
  for (const auto m : mask) {
    if (m > 1 || (ended && m)) return error(Errc::InvalidArgument, "mask is not a binary active prefix");
    if (m) ++valid; else ended = true;
  }
  if (!valid) return error(Errc::InvalidArgument, "empty active prefix");
  return valid;
}
struct SerialCall {
  bool& busy;
  explicit SerialCall(bool& b) : busy(b) { busy = true; }
  ~SerialCall() { busy = false; }
};
}  // namespace
Result<TextDeviceView> Wan22TextEncoder::encode_device(std::span<const std::int64_t> ids, std::uint32_t valid,
                                                       const std::function<bool()>& cancel) {
  if (!impl_) return error(Errc::InvalidHandle, "moved-from encoder");
  if (impl_->busy) return error(Errc::InvalidArgument, "encoder calls must be serial");
  SerialCall serial(impl_->busy);
  Drain drain{*impl_->ctx};
  auto padded = impl_->input(ids, valid, cancel);
  if (!padded) return std::move(padded).take_error();
  WT_TRY(impl_->run(*padded, valid, cancel));
  WT_TRY(poll(cancel));  // final check is AFTER synchronization and BEFORE bank swap
  impl_->publish(valid);
  drain.done = true;
  return impl_->view();
}
Result<TextDeviceView> Wan22TextEncoder::encode_device(std::span<const std::int64_t> ids, std::span<const std::uint8_t> mask,
                                                       const std::function<bool()>& cancel) {
  if (!impl_) return error(Errc::InvalidHandle, "moved-from encoder");
  auto valid = mask_length(ids, mask, impl_->options.tokens);
  if (!valid) return std::move(valid).take_error();
  return encode_device(ids, *valid, cancel);
}
Result<std::vector<float>> Wan22TextEncoder::encode(std::span<const std::int64_t> ids, std::uint32_t valid,
                                                   const std::function<bool()>& cancel) {
  if (!impl_) return error(Errc::InvalidHandle, "moved-from encoder");
  if (impl_->busy) return error(Errc::InvalidArgument, "encoder calls must be serial");
  SerialCall serial(impl_->busy);
  Drain drain{*impl_->ctx};
  auto padded = impl_->input(ids, valid, cancel);
  if (!padded) return std::move(padded).take_error();
  WT_TRY(impl_->run(*padded, valid, cancel));
  auto out = impl_->download(valid, cancel);
  if (!out) return std::move(out).take_error();
  WT_TRY(impl_->ctx->synchronize());
  WT_TRY(poll(cancel));
  impl_->publish(valid);
  drain.done = true;
  return out;
}
Result<std::vector<float>> Wan22TextEncoder::encode(std::span<const std::int64_t> ids, std::span<const std::uint8_t> mask,
                                                   const std::function<bool()>& cancel) {
  if (!impl_) return error(Errc::InvalidHandle, "moved-from encoder");
  auto valid = mask_length(ids, mask, impl_->options.tokens);
  if (!valid) return std::move(valid).take_error();
  return encode(ids, *valid, cancel);
}
TextDeviceView Wan22TextEncoder::output() const noexcept { return impl_ ? impl_->view() : TextDeviceView{}; }

#undef WT_TRY
}  // namespace zethus::wan22
