// Stage B3-C: the native Qwen-Image-2.1 DiT forward (docs/NATIVE_DIT2D_PLAN.md).
//
// The DiT-level pieces run on the device, with host vectors only at the input/output/cache
// boundaries (the K2 DiT pattern, dit2d_k2_dit.cpp):
//   txt_in        zero-centre RMSNorm + Linear(4096, 4096) + GELU(tanh) + Linear - batched
//                 over the L text tokens and cached: constant across denoise steps for the
//                 same prompt, so it runs once per distinct text input
//   img_in        Linear(64, 4096) - one batched GEMM over the T image tokens
//   time/modul.   timestep embedder (SiLU MLP) + modulation head, both rows (step, t=0)
//                 as device GEMMs; the host only folds the tanh gates into the [2, 6, D] row
//   norm_out      LayerNorm + (1 + scale) on the target suffix, in place on the device
//   proj_out      Linear(4096, 64) - one batched GEMM
//
// The joint sequence is [text(L), img(T)]: the extra t=0 modulation row modulates the prefix,
// the step's row the target; the blocks carry both rows as Segments. The rope, the causal
// prefix mask and the mean-centred LayerNorm live in the B3-C providers
// (dit2d_qwen21_block.cpp); the seven int8 ConvRot linears per block and the gated residuals
// stay on H3Block's device path.
#include "zethus/core/dit2d_qwen21_dit.hpp"

#include "ltx25_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/dit2d_qwen21_block.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
namespace {

constexpr std::uint32_t kHidden = 4096, kTdim = 256, kPatch = 64, kAdaChunks = 6;

struct Mat {
  std::vector<float> v;
  std::uint32_t rows{0}, cols{0};
};

struct Lin {
  Mat w;
  std::vector<float> b;  // empty when the layer has no bias
  mutable std::optional<host::Buffer> dev_w, dev_b;
};

Result<Mat> read_mat(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || t->rank != 2 || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("dit2d(Qwen21): %s is not a 2-D F32/BF16 tensor", name.c_str()));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  Mat m;
  m.rows = static_cast<std::uint32_t>(t->dims[0]);
  m.cols = static_cast<std::uint32_t>(t->dims[1]);
  m.v.resize(static_cast<std::size_t>(m.rows) * m.cols);
  if (t->dtype == DType::F32) {
    std::memcpy(m.v.data(), bytes.value().data(), m.v.size() * 4);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::size_t i = 0; i < m.v.size(); ++i) m.v[i] = bf16_to_f32(p[i]);
  }
  return m;
}

Result<std::vector<float>> read_vec(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || t->rank != 1 || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("dit2d(Qwen21): %s is not a [n] F32/BF16 vector", name.c_str()));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(t->dims[0]);
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), bytes.value().data(), out.size() * 4);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
  }
  return out;
}

Result<Lin> read_lin(const SafetensorsFile& file, const std::string& name, bool bias) {
  Result<Mat> m = read_mat(file, name + ".weight");
  if (!m) return std::move(m).take_error();
  Lin l{std::move(m).value(), {}};
  if (bias) {
    Result<std::vector<float>> bv = read_vec(file, name + ".bias");
    if (!bv) return std::move(bv).take_error();
    if (bv.value().size() != l.w.rows) {
      return make_error(Errc::Corrupt, strf("dit2d(Qwen21): %s.bias is %zu, want %u", name.c_str(), bv.value().size(), l.w.rows));
    }
    l.b = std::move(bv).value();
  }
  return l;
}

inline Status run_op(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
}

Status ensure_dev_vector(host::Context& ctx, std::span<const float> values, std::optional<host::Buffer>& dev) {
  if (dev) return {};
  Result<host::Buffer> made = ctx.allocate(values.size() * sizeof(float));
  if (!made) return std::move(made).take_error();
  if (Status s = ctx.upload(made.value(), 0, std::as_bytes(values)); !s.ok()) return s;
  dev.emplace(std::move(made).value());
  return {};
}

Status ensure_dev_linear(host::Context& ctx, const Lin& l) {
  if (Status s = ensure_dev_vector(ctx, l.w.v, l.dev_w); !s.ok()) return s;
  return l.b.empty() ? Status{} : ensure_dev_vector(ctx, l.b, l.dev_b);
}

// y = x @ W^T (+ b), entirely on the device. x is [n, cols], y is [n, rows].
Status device_linear(host::Context& ctx, const Lin& l, const host::BufferRef& x, std::uint32_t n,
                      const host::BufferRef& y) {
  if (Status s = ensure_dev_linear(ctx, l); !s.ok()) return s;
  zethus::ltx25::detail::GemmShape g;
  g.m = n;
  g.n = l.w.rows;
  g.k = l.w.cols;
  g.trans_b = true;
  g.lda = g.ldb = l.w.cols;
  g.ldc = l.w.rows;
  if (Status s = zethus::ltx25::detail::run_gemm(ctx, "", g, x, {&*l.dev_w, 0}, y); !s.ok()) return s;
  if (!l.dev_b) return {};
  zethus_op_desc bias = zethus::ltx25::detail::op_desc(ZETHUS_OP_BIAS_ADD, DType::F32, n, l.w.rows);
  bias.aux_dtype = ZETHUS_DTYPE_F32;
  return run_op(ctx, bias, {y, y, {&*l.dev_b, 0}});
}

// Compatibility boundary for the small host-owned time input. Tensor math stays on the device.
Status matvec(host::Context& ctx, const Lin& l, const float* x, std::uint32_t n, float* y) {
  const std::size_t x_count = static_cast<std::size_t>(n) * l.w.cols;
  const std::size_t y_count = static_cast<std::size_t>(n) * l.w.rows;
  Result<host::Buffer> dx = ctx.allocate(x_count * sizeof(float));
  if (!dx) return std::move(dx).take_error();
  Result<host::Buffer> dy = ctx.allocate(y_count * sizeof(float));
  if (!dy) return std::move(dy).take_error();
  if (Status s = ctx.upload(dx.value(), 0, std::as_bytes(std::span<const float>(x, x_count))); !s.ok()) return s;
  if (Status s = device_linear(ctx, l, {&dx.value(), 0}, n, {&dy.value(), 0}); !s.ok()) return s;
  return ctx.download(dy.value(), 0, std::as_writable_bytes(std::span<float>(y, y_count)));
}

Status zero_center_rms_norm(host::Context& ctx, const host::BufferRef& x, const host::BufferRef& y,
                            std::uint64_t rows, std::uint32_t cols, const host::Buffer& scale, float eps) {
  zethus_op_desc d = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, DType::F32, rows, cols);
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE;
  d.eps = eps;
  return run_op(ctx, d, {x, y, {&scale, 0}});
}

float silu(float x) { return x / (1.0F + std::exp(-x)); }

// QwenImage21TemporalTimesteps: cat(cos(t * 1000 * freqs), sin(...)), 256 wide.
std::vector<float> timestep_embedding(double t) {
  const std::uint32_t half = kTdim / 2;
  std::vector<float> out(kTdim);
  for (std::uint32_t i = 0; i < half; ++i) {
    const double freq = std::exp(-std::log(1e4) * static_cast<double>(i) / half);
    const double a = t * 1e3 * freq;
    out[i] = static_cast<float>(std::cos(a));
    out[half + i] = static_cast<float>(std::sin(a));
  }
  return out;
}

// SiLU MLP over the timestep embedding: linear1 -> silu -> linear2, on the device.
Status activated_timestep(host::Context& ctx, const Lin& linear1, const Lin& linear2, double t, float* out) {
  const std::vector<float> e = timestep_embedding(t);
  Result<host::Buffer> de = ctx.allocate(e.size() * sizeof(float));
  if (!de) return std::move(de).take_error();
  if (Status s = ctx.upload(de.value(), 0, std::as_bytes(std::span<const float>(e))); !s.ok()) return s;
  Result<host::Buffer> dh = ctx.allocate(kHidden * sizeof(float));
  if (!dh) return std::move(dh).take_error();
  if (Status s = device_linear(ctx, linear1, {&de.value(), 0}, 1, {&dh.value(), 0}); !s.ok()) return s;
  zethus_op_desc act = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, DType::F32, 1, kHidden);
  act.flags = ZETHUS_ROWNORM_SILU;
  if (Status s = run_op(ctx, act, {{&dh.value(), 0}, {&dh.value(), 0}}); !s.ok()) return s;
  Result<host::Buffer> dout = ctx.allocate(kHidden * sizeof(float));
  if (!dout) return std::move(dout).take_error();
  if (Status s = device_linear(ctx, linear2, {&dh.value(), 0}, 1, {&dout.value(), 0}); !s.ok()) return s;
  return ctx.download(dout.value(), 0, std::as_writable_bytes(std::span<float>(out, kHidden)));
}

// modulation.1: SiLU -> Linear(4096, 16384), chunked (scale1, gate1, scale2, gate2).
// The H3Block row is [shift=0, scale, gate, shift=0, scale, gate]; the worker's gated residual
// applies tanh to its gate first, so the tanh is folded into the row here (H3Block multiplies raw).
// The GEMM runs on the device; the host only rearranges the two returned rows.
std::vector<float> fold_modulation(const float* worker, std::size_t row_words) {
  std::vector<float> row(row_words, 0.0F);
  const float* chunks[4] = {worker, worker + kHidden, worker + 2 * kHidden, worker + 3 * kHidden};
  const std::uint32_t scale_at[2] = {1, 4}, gate_at[2] = {2, 5};
  for (std::uint32_t m = 0; m < 2; ++m) {
    std::memcpy(row.data() + scale_at[m] * kHidden, chunks[2 * m], kHidden * 4);
    for (std::uint32_t j = 0; j < kHidden; ++j) {
      row[gate_at[m] * kHidden + j] = static_cast<float>(std::tanh(static_cast<double>(chunks[2 * m + 1][j])));
    }
  }
  return row;
}

}  // namespace

struct Qwen21DiT::Impl {
  explicit Impl(host::Context& c) : ctx(c) {}

  Lin img_in, txt_in_layer, txt_in_out, time_linear1, time_linear2, modulation, norm_out, proj_out;
  std::vector<float> txt_norm;
  const SafetensorsFile* file{nullptr};
  std::uint32_t block_total{0};
  std::unique_ptr<DitBlock> block;  // holds all resident weight sets on one shared scratch pool when they fit
  bool all_resident{false};
  mutable std::uint32_t loaded_block{0};
  const models::AdapterStack* adapters{nullptr};
  mutable std::uint64_t adapter_applications{0};  // run-loop set_adapters calls (diagnostic, see header)
  mutable std::uint32_t adapters_applied_mask{0};  // resident slots already adapted (blocks <= 32)
  mutable std::optional<host::Buffer> dev_txt_norm;
  mutable std::vector<float> cached_text_in;
  mutable std::vector<float> cached_ctx;  // txt_in output [L, 4096], host copy of the cached projection

  Qwen21AttentionState attention;
  host::Context& ctx;
};

Result<Qwen21DiT> Qwen21DiT::create(host::Context& context, const SafetensorsFile& file, std::uint32_t block_count,
                                        const models::AdapterStack* adapters, std::uint64_t resident_budget_bytes) {
  if (block_count == 0 || block_count > 32) {
    return make_error(Errc::InvalidArgument, strf("dit2d(Qwen21): %u blocks asked, the family has 32", block_count));
  }
  std::unique_ptr<Impl> impl(new Impl(context));
  auto read = [&](const std::string& name, std::uint32_t rows, std::uint32_t cols, Lin& dst) -> Status {
    Result<Lin> l = read_lin(file, name, false);
    if (!l) return std::move(l).take_error();
    if (l.value().w.rows != rows || l.value().w.cols != cols) {
      return make_error(Errc::InvalidArgument, strf("dit2d(Qwen21): %s is %ux%u, want %ux%u", name.c_str(),
                                                    l.value().w.rows, l.value().w.cols, rows, cols));
    }
    dst = std::move(l).value();
    return {};
  };
  if (Status s = read("img_in", kHidden, kPatch, impl->img_in); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txt_in.in_layer", kHidden, kHidden, impl->txt_in_layer); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txt_in.out_layer", kHidden, kHidden, impl->txt_in_out); !s.ok()) return std::move(s).take_error();
  if (Status s = read("time_text_embed.timestep_embedder.linear_1", kHidden, kTdim, impl->time_linear1); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = read("time_text_embed.timestep_embedder.linear_2", kHidden, kHidden, impl->time_linear2); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = read("modulation.1", 4 * kHidden, kHidden, impl->modulation); !s.ok()) return std::move(s).take_error();
  if (Status s = read("norm_out.linear", kHidden, kHidden, impl->norm_out); !s.ok()) return std::move(s).take_error();
  if (Status s = read("proj_out", kPatch, kHidden, impl->proj_out); !s.ok()) return std::move(s).take_error();
  Result<std::vector<float>> tn = read_vec(file, "txt_in.text_norm.weight");
  if (!tn) return std::move(tn).take_error();
  if (tn.value().size() != kHidden) return make_error(Errc::Corrupt, "dit2d(Qwen21): txt_in.text_norm.weight is not [4096]");
  impl->txt_norm = std::move(tn).value();

  // Upload the stitch weights now, at construction, beside the blocks: they are denoise-stage
  // residents (freed with the DiT before VAE decode), so the pipeline's pre-denoise VRAM
  // reading and the job's peak both account for them where they belong. Uploading lazily on
  // first use would inflate the peak after that reading and read as a stage leak.
  for (const Lin* l : {&impl->img_in, &impl->txt_in_layer, &impl->txt_in_out, &impl->time_linear1, &impl->time_linear2,
                       &impl->modulation, &impl->norm_out, &impl->proj_out}) {
    if (Status s = ensure_dev_linear(context, *l); !s.ok()) return std::move(s).take_error();
  }
  if (Status s = ensure_dev_vector(context, impl->txt_norm, impl->dev_txt_norm); !s.ok()) return std::move(s).take_error();

  impl->file = &file;
  impl->block_total = block_count;
  impl->adapters = adapters;
  const std::uint64_t before_b0 = context.allocation_stats().live_bytes;
  Result<DitBlock> b = qwen21_turbo_block(context, file, 0, DType::F32, impl->attention);
  if (!b) return std::move(b).take_error();
  if (adapters != nullptr) {
    if (Status s = b.value().set_adapters(*adapters, 0); !s.ok()) return std::move(s).take_error();
  }
  const std::uint64_t after_b0 = context.allocation_stats().live_bytes;
  const std::uint64_t per_block = after_b0 > before_b0 ? (after_b0 - before_b0) : 0;
  const BlockDims dims = b.value().dims();
  impl->block = std::make_unique<DitBlock>(std::move(b).value());
  impl->loaded_block = 0;
  // All blocks share ONE scratch set via H3Block::make_resident, so only 1x weight size per block is needed.
  if (block_count > 1 && resident_budget_bytes > 0 && per_block > 0 &&
      before_b0 + static_cast<std::uint64_t>(block_count) * per_block <= resident_budget_bytes) {
    Status s = impl->block->make_resident(
        block_count, [&](std::uint32_t idx) { return qwen21_block_source(file, dims, idx); });
    if (s.ok()) {
      impl->all_resident = true;
    } else if (s.error().code != Errc::OutOfMemory) {
      return std::move(s).take_error();
    }
  }
  return Qwen21DiT(std::move(impl));
}

Qwen21DiT::Qwen21DiT(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen21DiT::~Qwen21DiT() = default;
Qwen21DiT::Qwen21DiT(Qwen21DiT&&) noexcept = default;
Qwen21DiT& Qwen21DiT::operator=(Qwen21DiT&&) noexcept = default;

std::uint32_t Qwen21DiT::block_count() const noexcept { return impl_->block_total; }
std::uint32_t Qwen21DiT::resident_block_count() const noexcept { return impl_->all_resident ? impl_->block_total : 1u; }
std::uint64_t Qwen21DiT::adapter_application_count() const noexcept { return impl_->adapter_applications; }

Result<std::vector<float>> Qwen21DiT::run(const std::vector<float>& latent, const std::vector<float>& text, std::uint32_t height,
                                          std::uint32_t width, double t) const {
  Impl& im = *impl_;
  if (latent.empty() || latent.size() % kPatch != 0) {
    return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the latent is not [tokens, 64]");
  }
  if (text.empty() || text.size() % kHidden != 0) {
    return make_error(Errc::InvalidArgument, "dit2d(Qwen21): the text is not [tokens, 4096]");
  }
  const std::uint32_t T = static_cast<std::uint32_t>(latent.size() / kPatch);
  const std::uint32_t L = static_cast<std::uint32_t>(text.size() / kHidden);
  if (static_cast<std::uint64_t>(height) * width != T) {
    return make_error(Errc::InvalidArgument, "dit2d(Qwen21): height * width is not the latent's token count");
  }
  if (L > 8192) return make_error(Errc::InvalidArgument, "dit2d(Qwen21): too many text tokens for the rope table");

  // txt_in: zero-centre RMSNorm, Linear, GELU(tanh), Linear - constant across denoise steps
  // for the same prompt, so cache once and reuse on every later step with the same text.
  if (im.cached_text_in != text) {
    if (Status s = ensure_dev_vector(im.ctx, im.txt_norm, im.dev_txt_norm); !s.ok()) return std::move(s).take_error();
    Result<host::Buffer> dev_text = im.ctx.allocate(text.size() * sizeof(float));
    if (!dev_text) return std::move(dev_text).take_error();
    if (Status s = im.ctx.upload(dev_text.value(), 0, std::as_bytes(std::span<const float>(text))); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer> dev_normed = im.ctx.allocate(text.size() * sizeof(float));
    if (!dev_normed) return std::move(dev_normed).take_error();
    if (Status s = zero_center_rms_norm(im.ctx, {&dev_text.value(), 0}, {&dev_normed.value(), 0}, L, kHidden,
                                        *im.dev_txt_norm, 1e-6F);
        !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer> dev_mid = im.ctx.allocate(text.size() * sizeof(float));
    if (!dev_mid) return std::move(dev_mid).take_error();
    if (Status s = device_linear(im.ctx, im.txt_in_layer, {&dev_normed.value(), 0}, L, {&dev_mid.value(), 0}); !s.ok()) {
      return std::move(s).take_error();
    }
    zethus_op_desc gelu = zethus::ltx25::detail::op_desc(ZETHUS_OP_GELU_TANH, DType::F32, L, kHidden);
    if (Status s = run_op(im.ctx, gelu, {{&dev_mid.value(), 0}, {&dev_mid.value(), 0}}); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer> dev_ctx = im.ctx.allocate(text.size() * sizeof(float));
    if (!dev_ctx) return std::move(dev_ctx).take_error();
    if (Status s = device_linear(im.ctx, im.txt_in_out, {&dev_mid.value(), 0}, L, {&dev_ctx.value(), 0}); !s.ok()) {
      return std::move(s).take_error();
    }
    std::vector<float> encoded(text.size());
    if (Status s = im.ctx.download(dev_ctx.value(), 0, std::as_writable_bytes(std::span<float>(encoded))); !s.ok()) {
      return std::move(s).take_error();
    }
    im.cached_text_in = text;
    im.cached_ctx = std::move(encoded);
  }
  const std::vector<float>& ctx = im.cached_ctx;

  // img_in: Linear(64, 4096) on the device; the joint sequence is [text, image].
  std::vector<float> img(static_cast<std::size_t>(T) * kHidden);
  if (Status s = matvec(im.ctx, im.img_in, latent.data(), T, img.data()); !s.ok()) return std::move(s).take_error();
  const std::uint32_t total = L + T;
  std::vector<float> stream(static_cast<std::size_t>(total) * kHidden);
  std::memcpy(stream.data(), ctx.data(), ctx.size() * 4);
  std::memcpy(stream.data() + static_cast<std::size_t>(L) * kHidden, img.data(), img.size() * 4);

  // time_text_embed + modulation: the worker appends a t=0 row; the prefix uses it. The two
  // timestep embeddings run on the device; the modulation head's GEMM is batched over them.
  std::vector<float> temb_step(kHidden), temb_zero(kHidden);
  if (Status s = activated_timestep(im.ctx, im.time_linear1, im.time_linear2, t, temb_step.data()); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = activated_timestep(im.ctx, im.time_linear1, im.time_linear2, 0.0, temb_zero.data()); !s.ok()) {
    return std::move(s).take_error();
  }
  std::vector<float> modulation(2 * kAdaChunks * kHidden);
  {
    std::vector<float> both(2 * kHidden);
    std::memcpy(both.data(), temb_step.data(), kHidden * 4);
    std::memcpy(both.data() + kHidden, temb_zero.data(), kHidden * 4);
    Result<host::Buffer> dev_temb = im.ctx.allocate(both.size() * sizeof(float));
    if (!dev_temb) return std::move(dev_temb).take_error();
    if (Status s = im.ctx.upload(dev_temb.value(), 0, std::as_bytes(std::span<const float>(both))); !s.ok()) {
      return std::move(s).take_error();
    }
    zethus_op_desc silu_op = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, DType::F32, 2, kHidden);
    silu_op.flags = ZETHUS_ROWNORM_SILU;
    if (Status s = run_op(im.ctx, silu_op, {{&dev_temb.value(), 0}, {&dev_temb.value(), 0}}); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer> dev_worker = im.ctx.allocate(2 * 4 * kHidden * sizeof(float));
    if (!dev_worker) return std::move(dev_worker).take_error();
    if (Status s = device_linear(im.ctx, im.modulation, {&dev_temb.value(), 0}, 2, {&dev_worker.value(), 0}); !s.ok()) {
      return std::move(s).take_error();
    }
    std::vector<float> worker(2 * 4 * kHidden);
    if (Status s = im.ctx.download(dev_worker.value(), 0, std::as_writable_bytes(std::span<float>(worker))); !s.ok()) {
      return std::move(s).take_error();
    }
    std::vector<float> step_row = fold_modulation(worker.data(), kAdaChunks * kHidden);
    std::vector<float> zero_row = fold_modulation(worker.data() + 4 * kHidden, kAdaChunks * kHidden);
    std::memcpy(modulation.data(), step_row.data(), step_row.size() * 4);
    std::memcpy(modulation.data() + step_row.size(), zero_row.data(), zero_row.size() * 4);
  }
  const h3::Segment segments[2] = {{0, L, 1}, {L, T, 0}};

  // The real 3-axis rope is built once per forward and applied by H3Block on the device, through
  // the same GEMM/MUL/ADD composition as every other model (RopeMode::Interleaved changes only
  // the swap matrix and the channels the cos/sin are written to). No q/k ever come to the host.
  Result<std::vector<float>> freqs = qwen21_rope_table(L, height, width);
  if (!freqs) return std::move(freqs).take_error();
  constexpr std::uint32_t kPairs = 64;
  std::vector<float> cos(static_cast<std::size_t>(total) * kPairs), sin(cos.size());
  for (std::uint32_t i = 0; i < total * kPairs; ++i) {
    cos[i] = freqs.value()[static_cast<std::size_t>(i) * 2];
    sin[i] = freqs.value()[static_cast<std::size_t>(i) * 2 + 1];
  }
  h3::BlockDims rope_dims;
  rope_dims.hidden = kHidden;
  rope_dims.heads = 32;
  rope_dims.head_dim = 128;
  rope_dims.ffn = 12288;
  rope_dims.rope_pairs = kPairs;
  Result<h3::RopeTables> rope = h3::RopeTables::create(im.ctx, rope_dims, DType::F32, total, cos, sin, h3::RopeMode::Interleaved);
  if (!rope) return std::move(rope).take_error();
  im.attention.prefix = L;
  im.attention.tokens = total;

  DitBlockIO io;
  io.tokens = total;
  io.modulation = std::span<const float>(modulation);
  io.segments = std::span<const h3::Segment>(segments, 2);
  io.rope = &rope.value();
  Result<host::Buffer> dev_stream = im.ctx.allocate(stream.size() * sizeof(float));
  if (!dev_stream) return std::move(dev_stream).take_error();
  if (Status s = im.ctx.upload(dev_stream.value(), 0, std::as_bytes(std::span<const float>(stream))); !s.ok()) {
    return std::move(s).take_error();
  }
  io.hidden = &dev_stream.value();
  for (std::uint32_t i = 0; i < im.block_total; ++i) {
    if (im.all_resident) {
      if (Status s = im.block->use_resident(i); !s.ok()) return std::move(s).take_error();
      // A resident block's weights never change between steps, so its adapters are folded in once
      // for this object's lifetime; re-applying every step re-uploads every factor per step.
      if (im.adapters != nullptr && !(im.adapters_applied_mask & (1u << i))) {
        im.adapters_applied_mask |= (1u << i);
        ++im.adapter_applications;
        if (Status s = im.block->set_adapters(*im.adapters, i); !s.ok()) return std::move(s).take_error();
      }
    } else if (i != im.loaded_block) {
      if (Status s = im.block->reload(*im.file, i); !s.ok()) return std::move(s).take_error();
      im.loaded_block = i;
      if (im.adapters != nullptr) {
        ++im.adapter_applications;
        if (Status s = im.block->set_adapters(*im.adapters, i); !s.ok()) return std::move(s).take_error();
      }
    }
    Result<DitBlockResult> r = im.block->run(io);
    if (!r) return std::move(r).take_error();
  }

  // norm_out + proj_out on the target suffix, in place on the device: LayerNorm(eps 1e-6) then
  // x * (1 + scale), scale = norm_out.linear(silu(temb_step)); one batched proj_out GEMM.
  std::vector<float> out_scale(kHidden);
  {
    std::vector<float> silu_t(kHidden);
    for (std::size_t i = 0; i < kHidden; ++i) silu_t[i] = silu(temb_step[i]);
    if (Status s = matvec(im.ctx, im.norm_out, silu_t.data(), 1, out_scale.data()); !s.ok()) {
      return std::move(s).take_error();
    }
  }
  const std::uint64_t image_offset = static_cast<std::uint64_t>(L) * kHidden * sizeof(float);
  Result<host::Buffer> dev_ln = im.ctx.allocate(static_cast<std::uint64_t>(T) * kHidden * sizeof(float));
  if (!dev_ln) return std::move(dev_ln).take_error();
  {
    Result<host::Buffer> dev_scale = im.ctx.allocate(kHidden * sizeof(float));
    if (!dev_scale) return std::move(dev_scale).take_error();
    if (Status s = im.ctx.upload(dev_scale.value(), 0, std::as_bytes(std::span<const float>(out_scale))); !s.ok()) {
      return std::move(s).take_error();
    }
    // One ROW_NORM pass: mean-centred LayerNorm, then the per-channel (1 + scale) the worker
    // applies. MUL cannot broadcast a [1, D] scale over [T, D] (both operands are full
    // [rows, cols] extents), while ROW_NORM's SCALE_PLUS_ONE reads the scale per column.
    zethus_op_desc ln = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, DType::F32, T, kHidden);
    ln.flags = ZETHUS_ROWNORM_LAYERNORM | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE;
    ln.aux_dtype = ZETHUS_DTYPE_F32;
    ln.eps = 1e-6F;
    if (Status s = run_op(im.ctx, ln, {{&dev_stream.value(), image_offset}, {&dev_ln.value(), 0}, {&dev_scale.value(), 0}}); !s.ok()) {
      return std::move(s).take_error();
    }
  }
  Result<host::Buffer> dev_result = im.ctx.allocate(static_cast<std::uint64_t>(T) * kPatch * sizeof(float));
  if (!dev_result) return std::move(dev_result).take_error();
  if (Status s = device_linear(im.ctx, im.proj_out, {&dev_ln.value(), 0}, T, {&dev_result.value(), 0}); !s.ok()) {
    return std::move(s).take_error();
  }
  std::vector<float> result(static_cast<std::size_t>(T) * kPatch);
  if (Status s = im.ctx.download(dev_result.value(), 0, std::as_writable_bytes(std::span<float>(result))); !s.ok()) {
    return std::move(s).take_error();
  }
  return result;
}

void Qwen21DiT::release_transient() {
  Impl& im = *impl_;
  (void)im.ctx.synchronize();
  const auto release_lin = [](Lin& l) {
    l.dev_w.reset();
    l.dev_b.reset();
  };
  release_lin(im.img_in); release_lin(im.txt_in_layer); release_lin(im.txt_in_out);
  release_lin(im.time_linear1); release_lin(im.time_linear2); release_lin(im.modulation);
  release_lin(im.norm_out); release_lin(im.proj_out);
  im.dev_txt_norm.reset();
  im.cached_text_in.clear();
  im.cached_text_in.shrink_to_fit();
  im.cached_ctx.clear();
  im.cached_ctx.shrink_to_fit();
  if (im.block) (void)im.block->release_scratch();
}

}  // namespace zethus::core::dit2d
