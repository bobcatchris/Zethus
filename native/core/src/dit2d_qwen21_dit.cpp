// Stage B3-C: the native Qwen-Image-2.1 DiT forward (docs/NATIVE_DIT2D_PLAN.md).
//
// The worker's _prepare/temstep/modulation/norm_out/proj_out are host math over the real BF16
// checkpoint, as in the K2 DiT port (dit2d_k2_dit.cpp). The joint sequence is [text(L), img(T)]:
// the extra t=0 modulation row modulates the prefix, the step's row the target; the blocks carry
// both rows as Segments. The rope, the prefix-causal mask and the mean-centred LayerNorm live in
// the B3-C providers (dit2d_qwen21_block.cpp); the seven int8 ConvRot linears per block and the
// gated residuals stay on H3Block's device path.
#include "zethus/core/dit2d_qwen21_dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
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

// y = x @ W^T; x is [n, W.cols], y is [n, W.rows].
void matvec(const Mat& w, const float* x, std::uint32_t n, float* y) {
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t r = 0; r < w.rows; ++r) {
      float acc = 0.0F;
      const float* wr = w.v.data() + static_cast<std::size_t>(r) * w.cols;
      const float* xr = x + static_cast<std::size_t>(i) * w.cols;
      for (std::uint32_t c = 0; c < w.cols; ++c) acc += xr[c] * wr[c];
      y[static_cast<std::size_t>(i) * w.rows + r] = acc;
    }
  }
}

float silu(float x) { return x / (1.0F + std::exp(-x)); }

float gelu_tanh(float x) {
  const float inner = 0.7978845608028654F * (x + 0.044715F * x * x * x);
  return 0.5F * x * (1.0F + std::tanh(inner));
}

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

std::vector<float> activated_timestep(const Mat& linear1, const Mat& linear2, double t) {
  const std::vector<float> e = timestep_embedding(t);
  std::vector<float> h(kHidden), out(kHidden);
  matvec(linear1, e.data(), 1, h.data());
  for (float& v : h) v = silu(v);
  matvec(linear2, h.data(), 1, out.data());
  return out;
}

// QwenImage21ZeroCenterRMSNorm: x * rsqrt(mean(x^2) + eps) * (weight + 1), eps 1e-6.
void zero_center_rms_norm(const float* x, float* y, const std::vector<float>& weight, std::uint32_t n, float eps) {
  double ss = 0.0;
  for (std::uint32_t j = 0; j < n; ++j) ss += static_cast<double>(x[j]) * x[j];
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
  for (std::uint32_t j = 0; j < n; ++j) y[j] = x[j] * inv * (weight[j] + 1.0F);
}

// nn.LayerNorm(elementwise_affine=False, eps=1e-6): double sums, one rounding of the inverse.
void layer_norm(const float* x, float* y, std::uint32_t n, double eps) {
  double sum = 0.0;
  for (std::uint32_t j = 0; j < n; ++j) sum += static_cast<double>(x[j]);
  const double mean = sum / n;
  double squares = 0.0;
  for (std::uint32_t j = 0; j < n; ++j) {
    const double d = static_cast<double>(x[j]) - mean;
    squares += d * d;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(squares / n + eps));
  for (std::uint32_t j = 0; j < n; ++j) y[j] = (static_cast<float>(static_cast<double>(x[j]) - mean)) * inv;
}

// modulation.1: SiLU -> Linear(4096, 16384), chunked (scale1, gate1, scale2, gate2).
// The H3Block row is [shift=0, scale, gate, shift=0, scale, gate]; the worker's gated residual
// applies tanh to its gate first, so the tanh is folded into the row here (H3Block multiplies raw).
std::vector<float> native_modulation(const Mat& head, const std::vector<float>& temb) {
  std::vector<float> silu_t(temb.size());
  for (std::size_t i = 0; i < temb.size(); ++i) silu_t[i] = silu(temb[i]);
  std::vector<float> worker(4 * kHidden);
  matvec(head, silu_t.data(), 1, worker.data());
  std::vector<float> row(kAdaChunks * kHidden, 0.0F);
  const float* chunks[4] = {worker.data(), worker.data() + kHidden, worker.data() + 2 * kHidden, worker.data() + 3 * kHidden};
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

  Mat img_in, txt_in_layer, txt_in_out, time_linear1, time_linear2, modulation, norm_out, proj_out;
  std::vector<float> txt_norm;
  const SafetensorsFile* file{nullptr};
  std::uint32_t block_total{0};
  std::unique_ptr<DitBlock> block;  // holds all resident weight sets on one shared scratch pool when they fit
  bool all_resident{false};
  mutable std::uint32_t loaded_block{0};
  const models::AdapterStack* adapters{nullptr};

  Qwen21AttentionState attention;
  host::Context& ctx;
};

Result<Qwen21DiT> Qwen21DiT::create(host::Context& context, const SafetensorsFile& file, std::uint32_t block_count,
                                        const models::AdapterStack* adapters, std::uint64_t resident_budget_bytes) {
  if (block_count == 0 || block_count > 32) {
    return make_error(Errc::InvalidArgument, strf("dit2d(Qwen21): %u blocks asked, the family has 32", block_count));
  }
  std::unique_ptr<Impl> impl(new Impl(context));
  auto read = [&](const std::string& name, std::uint32_t rows, std::uint32_t cols, Mat& dst) -> Status {
    Result<Mat> m = read_mat(file, name);
    if (!m) return std::move(m).take_error();
    if (m.value().rows != rows || m.value().cols != cols) {
      return make_error(Errc::InvalidArgument, strf("dit2d(Qwen21): %s is %ux%u, want %ux%u", name.c_str(),
                                                    m.value().rows, m.value().cols, rows, cols));
    }
    dst = std::move(m).value();
    return {};
  };
  if (Status s = read("img_in.weight", kHidden, kPatch, impl->img_in); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txt_in.in_layer.weight", kHidden, kHidden, impl->txt_in_layer); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txt_in.out_layer.weight", kHidden, kHidden, impl->txt_in_out); !s.ok()) return std::move(s).take_error();
  if (Status s = read("time_text_embed.timestep_embedder.linear_1.weight", kHidden, kTdim, impl->time_linear1); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = read("time_text_embed.timestep_embedder.linear_2.weight", kHidden, kHidden, impl->time_linear2); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = read("modulation.1.weight", 4 * kHidden, kHidden, impl->modulation); !s.ok()) return std::move(s).take_error();
  if (Status s = read("norm_out.linear.weight", kHidden, kHidden, impl->norm_out); !s.ok()) return std::move(s).take_error();
  if (Status s = read("proj_out.weight", kPatch, kHidden, impl->proj_out); !s.ok()) return std::move(s).take_error();
  Result<std::vector<float>> tn = read_vec(file, "txt_in.text_norm.weight");
  if (!tn) return std::move(tn).take_error();
  if (tn.value().size() != kHidden) return make_error(Errc::Corrupt, "dit2d(Qwen21): txt_in.text_norm.weight is not [4096]");
  impl->txt_norm = std::move(tn).value();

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

  // txt_in: zero-centre RMSNorm, Linear, GELU(tanh), Linear.
  std::vector<float> ctx(static_cast<std::size_t>(L) * kHidden), normed(kHidden), mid(kHidden);
  for (std::uint32_t l = 0; l < L; ++l) {
    const float* row = text.data() + static_cast<std::size_t>(l) * kHidden;
    zero_center_rms_norm(row, normed.data(), im.txt_norm, kHidden, 1e-6F);
    matvec(im.txt_in_layer, normed.data(), 1, mid.data());
    for (float& v : mid) v = gelu_tanh(v);
    matvec(im.txt_in_out, mid.data(), 1, ctx.data() + static_cast<std::size_t>(l) * kHidden);
  }

  // img_in: Linear(64, 4096). The joint sequence is [text, image].
  std::vector<float> stream(static_cast<std::size_t>(L + T) * kHidden);
  std::memcpy(stream.data(), ctx.data(), ctx.size() * 4);
  matvec(im.img_in, latent.data(), T, stream.data() + static_cast<std::size_t>(L) * kHidden);

  // time_text_embed + modulation: the worker appends a t=0 row; the prefix uses it.
  const std::vector<float> temb_step = activated_timestep(im.time_linear1, im.time_linear2, t);
  const std::vector<float> temb_zero = activated_timestep(im.time_linear1, im.time_linear2, 0.0);
  std::vector<float> modulation(2 * kAdaChunks * kHidden);
  std::vector<float> step_row = native_modulation(im.modulation, temb_step);
  std::vector<float> zero_row = native_modulation(im.modulation, temb_zero);
  std::memcpy(modulation.data(), step_row.data(), step_row.size() * 4);
  std::memcpy(modulation.data() + step_row.size(), zero_row.data(), zero_row.size() * 4);
  const h3::Segment segments[2] = {{0, L, 1}, {L, T, 0}};

  // The real 3-axis rope is built once per forward and applied by H3Block on the device, through
  // the same GEMM/MUL/ADD composition as every other model (RopeMode::Interleaved changes only
  // the swap matrix and the channels the cos/sin are written to). No q/k ever come to the host.
  Result<std::vector<float>> freqs = qwen21_rope_table(L, height, width);
  if (!freqs) return std::move(freqs).take_error();
  constexpr std::uint32_t kPairs = 64;
  const std::uint32_t total = L + T;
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
  io.src = &stream;
  io.tokens = total;
  io.modulation = std::span<const float>(modulation);
  io.segments = std::span<const h3::Segment>(segments, 2);
  io.rope = &rope.value();
  Result<host::Buffer> dev_stream = im.ctx.allocate(stream.size() * sizeof(float));
  if (!dev_stream) return std::move(dev_stream).take_error();
  if (Status s = im.ctx.upload(dev_stream.value(), 0, std::as_bytes(std::span<const float>(stream))); !s.ok()) {
    return std::move(s).take_error();
  }
  io.src = nullptr;
  io.hidden = &dev_stream.value();
  for (std::uint32_t i = 0; i < im.block_total; ++i) {
    if (im.all_resident) {
      if (Status s = im.block->use_resident(i); !s.ok()) return std::move(s).take_error();
      if (im.adapters != nullptr) {
        if (Status s = im.block->set_adapters(*im.adapters, i); !s.ok()) return std::move(s).take_error();
      }
    } else if (i != im.loaded_block) {
      if (Status s = im.block->reload(*im.file, i); !s.ok()) return std::move(s).take_error();
      im.loaded_block = i;
      if (im.adapters != nullptr) {
        if (Status s = im.block->set_adapters(*im.adapters, i); !s.ok()) return std::move(s).take_error();
      }
    }
    Result<DitBlockResult> r = im.block->run(io);
    if (!r) return std::move(r).take_error();
  }
  if (Status s = im.ctx.download(dev_stream.value(), 0, std::as_writable_bytes(std::span<float>(stream))); !s.ok()) {
    return std::move(s).take_error();
  }

  // norm_out + proj_out on the target tokens only: LayerNorm(eps 1e-6) then x * (1 + scale),
  // scale = norm_out.linear(silu(temb_step)).
  std::vector<float> silu_t(temb_step.size()), out_scale(kHidden);
  for (std::size_t i = 0; i < temb_step.size(); ++i) silu_t[i] = silu(temb_step[i]);
  matvec(im.norm_out, silu_t.data(), 1, out_scale.data());
  std::vector<float> result(static_cast<std::size_t>(T) * kPatch), last(kHidden);
  for (std::uint32_t ti = 0; ti < T; ++ti) {
    const float* row = stream.data() + static_cast<std::size_t>(L + ti) * kHidden;
    layer_norm(row, last.data(), kHidden, 1e-6);
    for (std::uint32_t j = 0; j < kHidden; ++j) last[j] *= 1.0F + out_scale[j];
    matvec(im.proj_out, last.data(), 1, result.data() + static_cast<std::size_t>(ti) * kPatch);
  }
  return result;
}

}  // namespace zethus::core::dit2d
