#include "zethus/core/wan22_vae_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace zethus::wan22 {
namespace {
namespace m = models::wan22;
using Ref = host::BufferRef;
constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
constexpr std::uint64_t index_limit = (1ull << 31) - 1;
[[noreturn]] void fail(Errc code, const std::string& text) {
  throw make_error(code, "Wan2.1 device encoder: " + text);
}
void require(bool ok, const char* text) { if (!ok) fail(Errc::InvalidArgument, text); }
void checked(Status s) { if (!s) throw s.error(); }
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
  if (b && a > std::numeric_limits<std::uint64_t>::max() / b) fail(Errc::LimitExceeded, "extent overflow");
  return a * b;
}
std::uint64_t plus(std::uint64_t a, std::uint64_t b) {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) fail(Errc::LimitExceeded, "byte budget overflow");
  return a + b;
}
std::uint64_t rows(m::VaeShape s) { return mul(mul(s.t, s.h), s.w); }
std::uint64_t elements(m::VaeShape s) { return mul(rows(s), s.c); }
void poll(const std::function<bool()>& cancel) { if (cancel && cancel()) fail(Errc::Cancelled, "cancelled"); }
void finite(std::span<const float> v, const std::string& name) {
  for (float x : v) if (!std::isfinite(x)) fail(Errc::Corrupt, "nonfinite " + name);
}
zethus_op_desc op_desc(zethus_op_kind kind, std::uint64_t r = 0, std::uint64_t c = 0) {
  auto d = host::make_op_desc();
  d.kind = kind; d.dtype = ZETHUS_DTYPE_F32;
  d.rows = static_cast<std::int64_t>(r); d.cols = static_cast<std::int64_t>(c);
  return d;
}
zethus_gemm_desc product(std::uint64_t r, std::uint64_t n, std::uint64_t k,
                          bool transpose, std::uint64_t lda, std::uint64_t ldb,
                          std::uint64_t ldc, double alpha = 1) {
  auto d = host::make_gemm_desc();
  d.m = static_cast<std::int64_t>(r); d.n = static_cast<std::int64_t>(n); d.k = static_cast<std::int64_t>(k);
  d.batch = 1; d.trans_b = transpose ? ZETHUS_TRANS_TRANSPOSE : ZETHUS_TRANS_NONE;
  d.a_type = d.b_type = d.c_type = d.compute_type = ZETHUS_DTYPE_F32;
  d.lda = static_cast<std::int64_t>(lda); d.ldb = static_cast<std::int64_t>(ldb); d.ldc = static_cast<std::int64_t>(ldc);
  d.alpha = alpha; d.beta = 0;
  return d;
}
Ref offset(Ref r, std::uint64_t e) { r.offset_bytes = plus(r.offset_bytes, mul(e, sizeof(float))); return r; }
Error exception_error() {
  try { throw; }
  catch (const Error& e) { return e; }
  catch (const std::bad_alloc&) { return make_error(Errc::OutOfMemory, "Wan2.1 encoder host allocation failed"); }
  catch (const std::length_error&) { return make_error(Errc::LimitExceeded, "Wan2.1 encoder host allocation bound"); }
  catch (const std::exception& e) { return make_error(Errc::Internal, std::string("Wan2.1 encoder callback/internal exception: ") + e.what()); }
  catch (...) { return make_error(Errc::Internal, "Wan2.1 encoder callback/internal exception"); }
}
struct Conv {
  const m::VaeConvWeights* source{};  // create only; cleared after upload
  std::string name;
  std::size_t in{}, out{};
  std::array<std::size_t, 3> kernel{};
  std::optional<host::Buffer> weight, bias;
};
struct Norm {
  const m::VaeNormWeights* source{};
  std::string name;
  std::optional<host::Buffer> gamma;
};
struct History {
  std::uint64_t frame_elements{};
  std::size_t capacity{}, valid{};
  std::optional<host::Buffer> buffer;
};
struct Residual { std::size_t norm1{}, norm2{}, conv1{}, conv2{}, shortcut{none}, hist1{}, hist2{}; };
struct Stage { std::vector<Residual> residuals; std::size_t spatial{}, temporal{none}, history{none}; };
struct Tensor {
  m::VaeShape shape;
  std::size_t actual_t{}, slot{none}, born{}, last{};
};
enum class Kind { Concat, Save, Conv, Norm, Add, Attention };
enum class Padding { Causal, SpatialDown, TemporalDown, Plain };
struct Node {
  Kind kind{};
  std::size_t x{none}, y{none}, a{none}, weight{none}, history{none};
  Padding padding{Padding::Plain};
  bool silu{};
};
struct Graph { std::vector<Tensor> tensors; std::vector<Node> nodes; std::size_t output{}; };

zethus_op_desc convolution(const Conv& w, m::VaeShape input, m::VaeShape output, Padding p) {
  auto d = op_desc(ZETHUS_OP_CONV);
  d.aux_dtype = ZETHUS_DTYPE_F32; d.flags = ZETHUS_CONV_BIAS; d.groups = 1;
  d.channels_in = static_cast<std::int64_t>(w.in); d.channels_out = static_cast<std::int64_t>(w.out);
  const std::size_t ext[3]{input.t, input.h, input.w};
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = static_cast<std::int64_t>(ext[a]);
    d.kernel[a] = static_cast<std::int64_t>(w.kernel[a]); d.stride[a] = d.dilation[a] = 1;
  }
  if (p == Padding::Causal) {
    d.pad_before[0] = static_cast<std::int64_t>(w.kernel[0] - 1 - (input.t - output.t));
    d.pad_before[1] = d.pad_after[1] = static_cast<std::int64_t>(w.kernel[1] / 2);
    d.pad_before[2] = d.pad_after[2] = static_cast<std::int64_t>(w.kernel[2] / 2);
  } else if (p == Padding::SpatialDown) {
    d.stride[1] = d.stride[2] = 2; d.pad_after[1] = d.pad_after[2] = 1;
  } else if (p == Padding::TemporalDown) d.stride[0] = 2;
  return d;
}

// Exact leading-axis slabs, including stride-2 resamplers. Interior taps reach real input,
// never independent tile padding. A height cut is contiguous only when input T == 1.
// Same halo arithmetic as VaeKit::cut_conv, generalized to the encoder's strides.
template<class F> void conv_pieces(const zethus_op_desc& d, std::uint32_t wanted, F&& visit) {
  std::array<std::int64_t, 3> out{};
  for (std::size_t a = 0; a < 3; ++a)
    out[a] = (d.extent[a] + d.pad_before[a] + d.pad_after[a] - d.kernel[a]) / d.stride[a] + 1;
  std::size_t axis = 0;
  while (axis < 3 && out[axis] == 1) ++axis;
  bool contiguous = axis < 3;
  for (std::size_t a = 0; a < axis; ++a) contiguous = contiguous && d.extent[a] == 1;
  if (wanted <= 1 || !contiguous) { visit(d, 0ull, 0ull); return; }
  const auto count = std::min<std::int64_t>(wanted, out[axis]);
  std::uint64_t ir = static_cast<std::uint64_t>(d.channels_in), yr = static_cast<std::uint64_t>(d.channels_out);
  for (std::size_t a = axis + 1; a < 3; ++a) { ir = mul(ir, static_cast<std::uint64_t>(d.extent[a])); yr = mul(yr, static_cast<std::uint64_t>(out[a])); }
  for (std::int64_t i = 0; i < count; ++i) {
    const auto begin = i * out[axis] / count, end = (i + 1) * out[axis] / count;
    const auto first = begin * d.stride[axis] - d.pad_before[axis];
    const auto past = (end - 1) * d.stride[axis] - d.pad_before[axis] + d.kernel[axis];
    const auto low = std::max<std::int64_t>(0, first), high = std::min(d.extent[axis], past);
    if (high <= low) fail(Errc::Internal, "empty convolution slab");
    auto piece = d; piece.extent[axis] = high - low;
    piece.pad_before[axis] = low - first; piece.pad_after[axis] = past - high;
    visit(piece, mul(static_cast<std::uint64_t>(low), ir), mul(static_cast<std::uint64_t>(begin), yr));
  }
}
}  // namespace

struct Wan22VaeEncoder::Impl {
  host::Context* ctx;
  Wan22VaeEncoderOptions options;
  m::VaeShape rgb, latent;
  std::vector<Conv> convs;
  std::vector<Norm> norms;
  std::vector<History> histories;
  std::size_t input{}, head{}, posterior{}, head_norm{}, attn_norm{}, qkv{}, projection{};
  std::array<Stage, 4> stages;
  Residual middle1, middle2;
  Graph first, later;
  std::vector<std::uint64_t> slot_elements;
  std::vector<host::Buffer> slots;
  std::optional<host::Buffer> host_input, assembled, posterior_result, split, candidate, published, negative_mean, inverse_std;
  std::uint64_t bytes{};
  bool has_published{}, poisoned{};

  explicit Impl(host::Context& c, Wan22VaeEncoderOptions o, m::VaeShape s, std::size_t z)
      : ctx(&c), options(o), rgb(s), latent{z, 1 + (s.t - 1) / 4, s.h / 8, s.w / 8} {}
  ~Impl() { if (ctx && ctx->raw()) { try { (void)ctx->synchronize(); } catch (...) {} } }
  void bound(std::uint64_t n) const {
    if (!n || n > options.max_tensor_elements || n > index_limit || n > std::numeric_limits<std::size_t>::max() / sizeof(float))
      fail(Errc::LimitExceeded, "per-buffer F32 element bound (whole grid; no approximate tiling)");
  }
  void account(std::uint64_t n) { bound(n); bytes = plus(bytes, mul(n, sizeof(float))); }
  std::size_t add_conv(const m::VaeConvWeights& w, std::string name) {
    convs.push_back(Conv{&w, std::move(name), w.in_channels, w.out_channels, w.kernel, {}, {}});
    return convs.size() - 1;
  }
  std::size_t add_norm(const m::VaeNormWeights& w, std::string name) {
    norms.push_back(Norm{&w, std::move(name), {}}); return norms.size() - 1;
  }
  std::size_t history(std::size_t c, std::size_t h, std::size_t w, std::size_t capacity) {
    histories.push_back(History{mul(mul(c, h), w), capacity, 0, {}}); return histories.size() - 1;
  }
  Residual residual_weights(const m::VaeResidualWeights& w, const std::string& name, std::size_t h, std::size_t v) {
    Residual r;
    r.norm1 = add_norm(w.norm1, name + ".norm1.gamma"); r.norm2 = add_norm(w.norm2, name + ".norm2.gamma");
    r.conv1 = add_conv(w.conv1, name + ".conv1"); r.conv2 = add_conv(w.conv2, name + ".conv2");
    if (!w.shortcut.weight.empty()) r.shortcut = add_conv(w.shortcut, name + ".shortcut");
    const auto keep = std::min<std::size_t>(2, rgb.t);
    r.hist1 = history(w.conv1.in_channels, h, v, keep); r.hist2 = history(w.conv2.in_channels, h, v, keep);
    return r;
  }
  void collect(const m::VaeEncoderWeights& w) {
    input = add_conv(w.input, "encoder.input");
    (void)history(3, rgb.h, rgb.w, std::min<std::size_t>(2, rgb.t)); // input history index 0
    std::size_t h = rgb.h, v = rgb.w;
    for (std::size_t i = 0; i < 4; ++i) {
      const auto name = "encoder.stages." + std::to_string(i);
      for (std::size_t r = 0; r < w.stages[i].residuals.size(); ++r)
        stages[i].residuals.push_back(residual_weights(w.stages[i].residuals[r], name + ".residuals." + std::to_string(r), h, v));
      if (i < 3) {
        const auto& rs = w.stages[i].resample;
        stages[i].spatial = add_conv(rs.spatial, name + ".resample.spatial"); h /= 2; v /= 2;
        if (i > 0) {
          stages[i].temporal = add_conv(rs.temporal, name + ".resample.temporal");
          stages[i].history = history(rs.temporal.in_channels, h, v, 1);
        }
      }
    }
    middle1 = residual_weights(w.middle.first, "encoder.middle.first", h, v);
    attn_norm = add_norm(w.middle.attention.norm, "encoder.middle.attention.norm.gamma");
    qkv = add_conv(w.middle.attention.qkv, "encoder.middle.attention.qkv");
    projection = add_conv(w.middle.attention.projection, "encoder.middle.attention.projection");
    middle2 = residual_weights(w.middle.second, "encoder.middle.second", h, v);
    head_norm = add_norm(w.head_norm, "encoder.head_norm.gamma"); head = add_conv(w.head, "encoder.head");
    posterior = add_conv(w.posterior, "encoder.posterior");
  }
  std::size_t tensor(Graph& g, m::VaeShape s) {
    bound(elements(s)); g.tensors.push_back(Tensor{s, s.t, none, g.nodes.size(), g.nodes.size()}); return g.tensors.size() - 1;
  }
  void node(Graph& g, Node n) { g.nodes.push_back(n); }
  std::size_t plain(Graph& g, std::size_t x, std::size_t w, Padding p, m::VaeShape s) {
    s.c = convs[w].out; auto y = tensor(g, s); node(g, Node{Kind::Conv, x, y, none, w, none, p, false}); return y;
  }
  std::size_t causal(Graph& g, std::size_t x, std::size_t w, std::size_t h) {
    const auto s = g.tensors[x].shape;
    auto source = x;
    if (rgb.t > 1) {
      auto cat = s; cat.t += histories[h].capacity;
      source = tensor(g, cat); node(g, Node{Kind::Concat, x, source, none, none, h});
    }
    // Save the last INPUT frames, including the previous frame if the current chunk has one.
    node(g, Node{Kind::Save, source, none, none, none, h});
    return plain(g, source, w, Padding::Causal, s);
  }
  std::size_t normalize(Graph& g, std::size_t x, std::size_t w, bool silu) {
    const auto y = tensor(g, g.tensors[x].shape); node(g, Node{Kind::Norm, x, y, none, w, none, Padding::Plain, silu}); return y;
  }
  std::size_t add(Graph& g, std::size_t x, std::size_t a) {
    auto y = tensor(g, g.tensors[x].shape); node(g, Node{Kind::Add, x, y, a}); return y;
  }
  std::size_t residual(Graph& g, std::size_t x, const Residual& r) {
    const auto shortcut = r.shortcut == none ? x : plain(g, x, r.shortcut, Padding::Plain, g.tensors[x].shape);
    auto y = normalize(g, x, r.norm1, true); y = causal(g, y, r.conv1, r.hist1);
    y = normalize(g, y, r.norm2, true); y = causal(g, y, r.conv2, r.hist2);
    return add(g, y, shortcut);
  }
  Graph graph(std::size_t t) {
    Graph g; auto x = tensor(g, {3, t, rgb.h, rgb.w}); // external chunk, not an owned scratch slot
    x = causal(g, x, input, 0);
    for (std::size_t i = 0; i < 4; ++i) {
      for (const auto& r : stages[i].residuals) x = residual(g, x, r);
      if (i < 3) {
        auto s = g.tensors[x].shape; s.h /= 2; s.w /= 2;
        x = plain(g, x, stages[i].spatial, Padding::SpatialDown, s);
        if (i > 0) {
          const auto h = stages[i].history;
          if (t == 1) node(g, Node{Kind::Save, x, none, none, none, h});
          else {
            auto cat = g.tensors[x].shape; ++cat.t;
            auto source = tensor(g, cat); node(g, Node{Kind::Concat, x, source, none, none, h});
            node(g, Node{Kind::Save, x, none, none, none, h}); // spatial INPUT, never time-conv output
            auto out = g.tensors[x].shape; out.t /= 2;
            x = plain(g, source, stages[i].temporal, Padding::TemporalDown, out);
          }
        }
      }
    }
    x = residual(g, x, middle1);
    auto q = normalize(g, x, attn_norm, false); q = plain(g, q, qkv, Padding::Plain, g.tensors[q].shape);
    auto s = g.tensors[x].shape;
    const auto area = mul(s.h, s.w), chunk = std::min<std::uint64_t>(options.attention_query_chunk, area);
    auto scores = tensor(g, {static_cast<std::size_t>(area), static_cast<std::size_t>(chunk), 1, 1});
    auto attended = tensor(g, s); node(g, Node{Kind::Attention, q, attended, scores});
    attended = plain(g, attended, projection, Padding::Plain, s); x = add(g, attended, x);
    x = residual(g, x, middle2); x = normalize(g, x, head_norm, true);
    x = causal(g, x, head, head_history());
    require(g.tensors[x].shape.t == 1, "internal chunk temporal geometry"); g.output = x;
    return g;
  }
  std::size_t head_history() const { return histories.size() - 1; }

  // Offline interval colouring. A concatenation's input dies before its convolution, so the
  // normalized activation slot can be reused by the convolution output. No per-layer giant trio,
  // and no transactional history duplicate: all histories are disposable private call state.
  void place(Graph& g) {
    for (std::size_t i = 0; i < g.nodes.size(); ++i) {
      const auto& n = g.nodes[i];
      for (auto id : {n.x, n.y, n.a}) if (id != none) g.tensors[id].last = i;
    }
    g.tensors[g.output].last = g.nodes.size();
    std::vector<std::size_t> busy(slot_elements.size(), none);
    for (std::size_t i = 0; i < g.tensors.size(); ++i) {
      if (i == 0) continue;
      auto& t = g.tensors[i]; const auto count = elements(t.shape);
      std::size_t best = none;
      for (std::size_t j = 0; j < busy.size(); ++j) {
        if (busy[j] != none && g.tensors[busy[j]].last >= t.born) continue;
        if (best == none || (slot_elements[j] >= count && (slot_elements[best] < count || slot_elements[j] < slot_elements[best])) ||
            (slot_elements[j] < count && slot_elements[best] < count && slot_elements[j] > slot_elements[best])) best = j;
      }
      if (best == none) { best = busy.size(); busy.push_back(none); slot_elements.push_back(count); }
      slot_elements[best] = std::max(slot_elements[best], count); t.slot = best; busy[best] = i;
    }
  }
  void check_op(const zethus_op_desc& d) const {
    zethus_error e{}; e.struct_size = sizeof(e);
    auto status = ctx->api().op_check(&d, &e);
    if (status != ZETHUS_OK) throw host::abi_error("Wan encoder preflight op_check", status, e);
  }
  void check_gemm(const zethus_gemm_desc& d) const {
    zethus_error e{}; e.struct_size = sizeof(e);
    auto status = ctx->api().gemm_check(&d, &e);
    if (status != ZETHUS_OK) throw host::abi_error("Wan encoder preflight gemm_check", status, e);
  }
  void check_conv(const zethus_op_desc& d) const {
    check_op(d);
    const auto wanted = ctx->op_gate() ? ctx->op_gate()->slices_wanted(d) : 1;
    conv_pieces(d, wanted, [&](const auto& piece, auto, auto) { check_op(piece); });
  }
  void preflight(Graph& g) {
    for (const auto& n : g.nodes) {
      const auto sx = g.tensors[n.x].shape;
      if (n.kind == Kind::Conv) {
        const auto sy = g.tensors[n.y].shape;
        if (n.padding == Padding::Causal) {
          for (std::size_t valid = 0; valid <= std::min<std::size_t>(2, rgb.t); ++valid) {
            auto s = sx; s.t = sy.t + valid; bound(elements(s)); check_conv(convolution(convs[n.weight], s, sy, n.padding));
          }
        } else check_conv(convolution(convs[n.weight], sx, sy, n.padding));
      } else if (n.kind == Kind::Norm) {
        auto d = op_desc(ZETHUS_OP_ROW_NORM, rows(sx), sx.c); d.aux_dtype = ZETHUS_DTYPE_F32; d.eps = 1e-12;
        d.flags = ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_WEIGHT | (n.silu ? ZETHUS_ROWNORM_SILU : 0); check_op(d);
      } else if (n.kind == Kind::Add) check_op(op_desc(ZETHUS_OP_ADD, rows(sx), sx.c));
      else if (n.kind == Kind::Attention) {
        const auto c = sx.c / 3, area = mul(sx.h, sx.w);
        const auto chunk = std::min<std::uint64_t>(options.attention_query_chunk, area);
        for (std::uint64_t start = 0; start < area; start += chunk) {
          const auto r = std::min(chunk, area - start);
          check_gemm(product(r, area, c, true, 3*c, 3*c, area, 1 / std::sqrt(static_cast<double>(c))));
          check_op(op_desc(ZETHUS_OP_SOFTMAX_ROWS, r, area));
          check_gemm(product(r, c, area, false, area, 3*c, c));
        }
      } else {
        // All copy variants are contiguous F32 rows, including cache and posterior assembly.
        auto d = op_desc(ZETHUS_OP_CONVERT_ROWS, rows(sx), sx.c); d.aux_dtype = ZETHUS_DTYPE_F32; check_op(d);
        if (n.kind == Kind::Concat) {
          const auto& h = histories[n.history];
          for (std::size_t valid = 1; valid <= h.capacity; ++valid) {
            d.rows = static_cast<std::int64_t>(mul(valid, mul(sx.h, sx.w))); check_op(d);
          }
        } else {
          d.rows = static_cast<std::int64_t>(mul(histories[n.history].capacity, mul(sx.h, sx.w))); check_op(d);
        }
      }
    }
  }
  host::Buffer allocate(std::uint64_t n) {
    auto b = ctx->allocate(mul(n, sizeof(float))); if (!b) throw b.error(); return std::move(b).value();
  }
  host::Buffer upload(std::span<const float> data) {
    auto b = allocate(data.size()); checked(ctx->upload(b, 0, std::as_bytes(data))); return b;
  }
  void initialize(const m::VaeEncoderWeights& w, const m::VaeConfig& config, const m::VaeScale& scale) {
    collect(w);
    // Scan named payloads before the host validator, so corrupt typed tensors are identified.
    for (const auto& c : convs) { finite(c.source->weight, c.name + ".weight"); finite(c.source->bias, c.name + ".bias"); }
    for (const auto& n : norms) finite(n.source->gamma, n.name);
    m::VaeOptions validation; validation.max_tensor_elements = static_cast<std::size_t>(options.max_tensor_elements);
    validation.attention_query_chunk = options.attention_query_chunk;
    checked(m::vae_validate_encoder(w, config, validation));
    (void)history(w.head.in_channels, latent.h, latent.w, std::min<std::size_t>(2, rgb.t));
    first = graph(1); if (rgb.t > 1) later = graph(4);
    if (rgb.t > 1) place(later); place(first);
    for (const auto& c : convs) { account(c.source->weight.size()); account(c.source->bias.size()); }
    for (const auto& n : norms) account(n.source->gamma.size());
    for (const auto& h : histories) account(mul(h.capacity, h.frame_elements));
    for (auto n : slot_elements) account(n);
    const auto output_elements = elements(latent), posterior_elements = mul(output_elements, 2);
    account(elements(rgb)); // fixed convenience boundary upload buffer
    account(posterior_elements); account(posterior_elements); account(posterior_elements);
    account(output_elements); account(output_elements); account(latent.c); account(latent.c);
    if (bytes > options.max_device_bytes) fail(Errc::LimitExceeded, "total fixed device memory budget");
    const auto info = ctx->info(); if (!info) throw info.error();
    if (info->free_memory_bytes && bytes > info->free_memory_bytes) fail(Errc::OutOfMemory, "fixed plan exceeds reported free device memory");
    preflight(first); if (rgb.t > 1) preflight(later);
    auto d = convolution(convs[posterior], {2*latent.c, latent.t, latent.h, latent.w},
                          {2*latent.c, latent.t, latent.h, latent.w}, Padding::Plain); check_conv(d);
    d = op_desc(ZETHUS_OP_HEADS_SPLIT, rows(latent)); d.heads = 2; d.head_dim = static_cast<std::int64_t>(latent.c); check_op(d);
    d = op_desc(ZETHUS_OP_CONVERT_ROWS, rows(latent), latent.c); d.aux_dtype = ZETHUS_DTYPE_F32; check_op(d);
    d = op_desc(ZETHUS_OP_CONVERT_ROWS, mul(latent.h, latent.w), 2*latent.c); d.aux_dtype = ZETHUS_DTYPE_F32; check_op(d);
    for (auto flag : {ZETHUS_ROWNORM_SHIFT, ZETHUS_ROWNORM_WEIGHT}) {
      d = op_desc(ZETHUS_OP_ROW_NORM, rows(latent), latent.c); d.flags = flag; d.aux_dtype = ZETHUS_DTYPE_F32; check_op(d);
    }
    // No payload allocation or upload has happened above this line.
    for (auto& c : convs) {
      const auto& source = *c.source; std::vector<float> permuted(source.weight.size());
      const auto taps = mul(mul(c.kernel[0], c.kernel[1]), c.kernel[2]);
      for (std::size_t out = 0; out < c.out; ++out)
        for (std::size_t in = 0; in < c.in; ++in)
          for (std::size_t tap = 0; tap < taps; ++tap)
            permuted[(out*taps + tap)*c.in + in] = source.weight[(out*c.in + in)*taps + tap];
      c.weight = upload(permuted); c.bias = upload(source.bias); c.source = nullptr;
    }
    for (auto& n : norms) { n.gamma = upload(n.source->gamma); n.source = nullptr; }
    for (auto& h : histories) h.buffer = allocate(mul(h.capacity, h.frame_elements));
    slots.reserve(slot_elements.size()); for (auto n : slot_elements) slots.push_back(allocate(n));
    host_input = allocate(elements(rgb)); assembled = allocate(posterior_elements);
    posterior_result = allocate(posterior_elements); split = allocate(posterior_elements);
    candidate = allocate(output_elements); published = allocate(output_elements);
    std::vector<float> neg(scale.mean.size()); for (std::size_t i = 0; i < neg.size(); ++i) neg[i] = -scale.mean[i];
    negative_mean = upload(neg); inverse_std = upload(scale.inverse_std);
    checked(ctx->synchronize());
  }
  Ref ref(Graph& g, std::size_t id, Ref external) const {
    return id == 0 ? external : Ref{&slots[g.tensors[id].slot], 0};
  }
  void op(const zethus_op_desc& d, std::initializer_list<Ref> refs, const std::function<bool()>& cancel) {
    poll(cancel); checked(ctx->op(d, std::span<const Ref>(refs.begin(), refs.size()))); poll(cancel);
  }
  void copy(Ref x, Ref y, std::uint64_t r, std::size_t c, const std::function<bool()>& cancel) {
    if (!r) return;
    auto d = op_desc(ZETHUS_OP_CONVERT_ROWS, r, c); d.aux_dtype = ZETHUS_DTYPE_F32; op(d, {x, y}, cancel);
  }
  void conv(const zethus_op_desc& d, const Conv& w, Ref x, Ref y, const std::function<bool()>& cancel) {
    const auto wanted = ctx->op_gate() ? ctx->op_gate()->slices_wanted(d) : 1;
    conv_pieces(d, wanted, [&](const auto& piece, auto ix, auto iy) {
      op(piece, {offset(x, ix), offset(y, iy), {&*w.weight, 0}, {&*w.bias, 0}}, cancel);
    });
  }
  void gemm(const zethus_gemm_desc& d, Ref a, Ref b, Ref c, const std::function<bool()>& cancel) {
    poll(cancel); auto r = ctx->gemm(d, a, b, c); if (!r) throw r.error(); poll(cancel);
  }
  void run_graph(Graph& g, Ref external, const std::function<bool()>& cancel) {
    for (auto& t : g.tensors) t.actual_t = t.shape.t;
    for (const auto& n : g.nodes) {
      poll(cancel);
      auto sx = g.tensors[n.x].shape; sx.t = g.tensors[n.x].actual_t;
      const auto x = ref(g, n.x, external);
      const auto y = n.y == none ? Ref{} : ref(g, n.y, external);
      if (n.kind == Kind::Concat) {
        auto& h = histories[n.history];
        copy({&*h.buffer, 0}, y, mul(h.valid, mul(sx.h, sx.w)), sx.c, cancel);
        copy(x, offset(y, mul(h.valid, h.frame_elements)), rows(sx), sx.c, cancel);
        g.tensors[n.y].actual_t = sx.t + h.valid;
      } else if (n.kind == Kind::Save) {
        auto& h = histories[n.history]; const auto keep = std::min(sx.t, h.capacity);
        copy(offset(x, mul(sx.t - keep, h.frame_elements)), {&*h.buffer, 0}, mul(keep, mul(sx.h, sx.w)), sx.c, cancel);
        h.valid = keep;
      } else if (n.kind == Kind::Conv) {
        conv(convolution(convs[n.weight], sx, g.tensors[n.y].shape, n.padding), convs[n.weight], x, y, cancel);
      } else if (n.kind == Kind::Norm) {
        auto d = op_desc(ZETHUS_OP_ROW_NORM, rows(sx), sx.c); d.aux_dtype = ZETHUS_DTYPE_F32; d.eps = 1e-12;
        d.flags = ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_WEIGHT | (n.silu ? ZETHUS_ROWNORM_SILU : 0);
        op(d, {x, y, {&*norms[n.weight].gamma, 0}}, cancel);
      } else if (n.kind == Kind::Add) {
        op(op_desc(ZETHUS_OP_ADD, rows(sx), sx.c), {x, ref(g, n.a, external), y}, cancel);
      } else {
        const auto c = sx.c / 3, area = mul(sx.h, sx.w);
        const auto chunk = std::min<std::uint64_t>(options.attention_query_chunk, area);
        const auto score = ref(g, n.a, external);
        for (std::size_t frame = 0; frame < sx.t; ++frame) {
          const auto frame_qkv = offset(x, mul(mul(frame, area), 3*c));
          const auto frame_out = offset(y, mul(mul(frame, area), c));
          for (std::uint64_t start = 0; start < area; start += chunk) {
            const auto count = std::min(chunk, area - start);
            gemm(product(count, area, c, true, 3*c, 3*c, area, 1 / std::sqrt(static_cast<double>(c))),
                 offset(frame_qkv, mul(start, 3*c)), offset(frame_qkv, c), score, cancel);
            op(op_desc(ZETHUS_OP_SOFTMAX_ROWS, count, area), {score, score}, cancel);
            gemm(product(count, c, area, false, area, 3*c, c), score, offset(frame_qkv, 2*c), offset(frame_out, mul(start, c)), cancel);
          }
        }
      }
    }
  }
  void validate_device(Ref input_ref) {
    require(!poisoned, "context drain previously failed; encoder cannot be reused");
    require(ctx->raw() != nullptr, "context is not live");
    require(input_ref.buffer && input_ref.buffer->raw(), "input buffer is not live");
    require(input_ref.offset_bytes % sizeof(float) == 0, "input byte offset is not F32 aligned");
    const auto needed = mul(elements(rgb), sizeof(float));
    require(input_ref.offset_bytes <= input_ref.buffer->size_bytes() && needed <= input_ref.buffer->size_bytes() - input_ref.offset_bytes,
            "input buffer extent does not cover fixed RGB shape");
    (void)plus(plus(input_ref.buffer->base_offset(), input_ref.offset_bytes), needed);
    // Zero-byte transfer asks the backend to validate context membership and the live handle,
    // without reading an activation, allocating, or modifying input bytes.
    checked(ctx->upload(*input_ref.buffer, input_ref.offset_bytes, std::span<const std::byte>{}));
  }
  void run(Ref rgb_ref, const std::function<bool()>& cancel) {
    poll(cancel); validate_device(rgb_ref);
    for (auto& h : histories) h.valid = 0;
    const auto frame_elements = mul(mul(rgb.h, rgb.w), 3);
    for (std::size_t frame = 0; frame < latent.t; ++frame) {
      const auto first_rgb = frame == 0 ? 0 : 1 + 4*(frame - 1);
      auto& g = frame == 0 ? first : later;
      const auto chunk = offset(rgb_ref, mul(first_rgb, frame_elements));
      run_graph(g, chunk, cancel);
      copy(ref(g, g.output, chunk), offset({&*assembled, 0}, mul(frame, mul(mul(latent.h, latent.w), 2*latent.c))),
           mul(latent.h, latent.w), 2*latent.c, cancel);
    }
    auto posterior_shape = latent; posterior_shape.c *= 2;
    conv(convolution(convs[posterior], posterior_shape, posterior_shape, Padding::Plain), convs[posterior],
         {&*assembled, 0}, {&*posterior_result, 0}, cancel);
    auto d = op_desc(ZETHUS_OP_HEADS_SPLIT, rows(latent)); d.heads = 2; d.head_dim = static_cast<std::int64_t>(latent.c);
    op(d, {{&*posterior_result, 0}, {&*split, 0}}, cancel);
    copy({&*split, 0}, {&*candidate, 0}, rows(latent), latent.c, cancel);
    // Separate subtraction and multiplication, with a real F32 rounding between them.
    d = op_desc(ZETHUS_OP_ROW_NORM, rows(latent), latent.c); d.aux_dtype = ZETHUS_DTYPE_F32; d.flags = ZETHUS_ROWNORM_SHIFT;
    op(d, {{&*candidate, 0}, {&*candidate, 0}, {&*negative_mean, 0}}, cancel);
    d.flags = ZETHUS_ROWNORM_WEIGHT;
    op(d, {{&*candidate, 0}, {&*candidate, 0}, {&*inverse_std, 0}}, cancel);
  }
  void ready_to_commit(const std::function<bool()>& cancel) { checked(ctx->synchronize()); poll(cancel); }
  void commit() noexcept { candidate.swap(published); has_published = true; }
  Error abort(Error original) noexcept {
    try {
      if (ctx->raw()) {
        const auto drained = ctx->synchronize();
        if (!drained) { poisoned = true; return drained.error(); }
      } else poisoned = true;
    } catch (...) { poisoned = true; }
    return original;
  }
};

Wan22VaeEncoder::Wan22VaeEncoder(std::unique_ptr<Impl> p) : impl_(std::move(p)) {}
Wan22VaeEncoder::Wan22VaeEncoder(Wan22VaeEncoder&&) noexcept = default;
Wan22VaeEncoder& Wan22VaeEncoder::operator=(Wan22VaeEncoder&&) noexcept = default;
Wan22VaeEncoder::~Wan22VaeEncoder() = default;
Result<Wan22VaeEncoder> Wan22VaeEncoder::create(host::Context& ctx, const m::VaeEncoderWeights& w,
    const m::VaeConfig& c, m::VaeShape s, const m::VaeScale& scale, const Wan22VaeEncoderOptions& o) {
  try {
    require(ctx.raw() != nullptr, "context is not live");
    if (o.activation != DType::F32) fail(Errc::Unsupported, "only F32 is supported; no host fallback");
    require(c.dim >= 2 && c.dim <= 96 && c.dim % 2 == 0 && c.z_dim && c.z_dim <= 16 &&
            c.num_res_blocks && c.num_res_blocks <= 2, "config exceeds Wan2.1 production envelope");
    require(s.c == 3 && s.t && (s.t - 1) % 4 == 0 && s.h && s.w && s.h % 8 == 0 && s.w % 8 == 0,
            "fixed input requires RGB T=1+4*n and positive H/W multiples of 8");
    require(o.max_tensor_elements && o.max_tensor_elements <= index_limit && o.max_device_bytes && o.attention_query_chunk,
            "invalid device allocation/attention bounds");
    require(scale.mean.size() == c.z_dim && scale.inverse_std.size() == c.z_dim, "scale channel count");
    finite(scale.mean, "scale.mean"); finite(scale.inverse_std, "scale.inverse_std");
    for (float v : scale.inverse_std) require(v > 0, "scale.inverse_std must be positive");
    auto p = std::make_unique<Impl>(ctx, o, s, c.z_dim);
    p->bound(elements(s)); p->bound(elements(p->latent));
    p->initialize(w, c, scale);
    return Wan22VaeEncoder(std::move(p));
  } catch (...) { return exception_error(); }
}
Result<host::BufferRef> Wan22VaeEncoder::encode_device(Ref input, const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan2.1 encoder moved from");
  try {
    impl_->run(input, cancel); impl_->ready_to_commit(cancel);
    const Ref result{&*impl_->published, 0}; // address of the stable published Buffer object, not its current payload
    impl_->commit(); // no device operation or cancellation callback after publication
    return result;
  } catch (...) { return impl_->abort(exception_error()); }
}
Result<m::VaeTensor> Wan22VaeEncoder::encode(const m::VaeTensor& x, const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan2.1 encoder moved from");
  try {
    poll(cancel); require(x.shape == impl_->rgb && x.values.size() == elements(x.shape), "host input shape/storage mismatch");
    finite(x.values, "host RGB input");
    const auto r = rows(x.shape);
    std::vector<float> boundary(x.values.size());
    for (std::uint64_t p = 0; p < r; ++p) {
      if (p % 4096 == 0) poll(cancel);
      for (std::size_t c = 0; c < x.shape.c; ++c) boundary[p*x.shape.c + c] = x.values[c*r + p];
    }
    checked(impl_->ctx->upload(*impl_->host_input, 0, std::as_bytes(std::span<const float>(boundary))));
    impl_->run({&*impl_->host_input, 0}, cancel);
    boundary.resize(static_cast<std::size_t>(elements(impl_->latent)));
    checked(impl_->ctx->download(*impl_->candidate, 0, std::as_writable_bytes(std::span<float>(boundary))));
    finite(boundary, "host latent output");
    m::VaeTensor result{impl_->latent, std::vector<float>(boundary.size())};
    const auto out_rows = rows(result.shape);
    for (std::uint64_t p = 0; p < out_rows; ++p) {
      if (p % 4096 == 0) poll(cancel);
      for (std::size_t c = 0; c < result.shape.c; ++c) result.values[c*out_rows + p] = boundary[p*result.shape.c + c];
    }
    impl_->ready_to_commit(cancel); impl_->commit();
    return result;
  } catch (...) { return impl_->abort(exception_error()); }
}
host::BufferRef Wan22VaeEncoder::last_published() const noexcept {
  return impl_ && impl_->has_published ? Ref{&*impl_->published, 0} : Ref{};
}
m::VaeShape Wan22VaeEncoder::input_shape() const noexcept { return impl_ ? impl_->rgb : m::VaeShape{}; }
m::VaeShape Wan22VaeEncoder::output_shape() const noexcept { return impl_ ? impl_->latent : m::VaeShape{}; }
std::uint64_t Wan22VaeEncoder::device_bytes() const noexcept { return impl_ ? impl_->bytes : 0; }

}  // namespace zethus::wan22
