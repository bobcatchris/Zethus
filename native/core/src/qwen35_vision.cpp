// Qwen3.5-9B vision tower for the native Prompt+ enhancer (see qwen35_vision.hpp).
//
// Device-resident like the Qwen-Image VAE encoder: weights upload once at create, activations
// move through the same scratch-buffer discipline, and every block is GEMM + ROW_NORM
// (LayerNorm) + GELU_TANH + ADD + softmax attention. The math follows Qwen3_5VisionModel in
// backend/engine/shared/prompt_enhancer/qwen3_5/modeling_qwen3_5.py step for step, including
// the processor's merged-block patch order (Qwen2VLImageProcessorFast emits patches grouped
// by their 2x2 merge block, which is why the reference position embeds are permuted to match).
#include "zethus/core/qwen35_vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::qwen35_vision {
namespace {

constexpr std::uint32_t kHidden = 1152;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = kHidden / kHeads;  // 72
constexpr std::uint32_t kInter = 4304;
constexpr std::uint32_t kBlocks = 27;
constexpr std::uint32_t kPatch = 16;
constexpr std::uint32_t kMerge = 2;
constexpr std::uint32_t kPatchDim = 3 * 2 * kPatch * kPatch;  // 1536
constexpr std::uint32_t kPosGrid = 48;                         // sqrt(2304)
constexpr std::uint32_t kOutHidden = 4096;
constexpr double kRopeTheta = 10000.0;

float bf16_to_f32(std::uint16_t v) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(v) << 16);
}

Result<std::vector<float>> read_tensor(const SafetensorsFile& file, const std::string& name, std::uint64_t count) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || t->element_count != count || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("qwen35_vision: %s is not a %llu-value F32/BF16 tensor", name.c_str(),
                                           static_cast<unsigned long long>(count)));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(static_cast<std::size_t>(count));
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(float));
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
  }
  for (const float v : out) {
    if (!std::isfinite(v)) return make_error(Errc::Corrupt, strf("qwen35_vision: %s has a non-finite value", name.c_str()));
  }
  return out;
}

Result<host::Buffer> upload_f32(host::Context& ctx, std::span<const float> src) {
  Result<host::Buffer> buf = ctx.allocate(std::max<std::uint64_t>(src.size() * sizeof(float), 16));
  if (!buf) return std::move(buf).take_error();
  if (Status s = ctx.upload(buf.value(), 0, std::as_bytes(src)); !s.ok()) return std::move(s).take_error();
  return std::move(buf).value();
}

struct LinearDev {
  std::uint32_t in{0}, out{0};
  host::Buffer weight;  // [out, in] row-major (GEMM trans_b reads it directly)
  host::Buffer bias;    // [out]
};

Result<LinearDev> load_linear(host::Context& ctx, const SafetensorsFile& file, const std::string& stem,
                              std::uint32_t in, std::uint32_t out) {
  Result<std::vector<float>> w = read_tensor(file, stem + ".weight", static_cast<std::uint64_t>(out) * in);
  if (!w) return std::move(w).take_error();
  Result<std::vector<float>> b = read_tensor(file, stem + ".bias", out);
  if (!b) return std::move(b).take_error();
  Result<host::Buffer> dw = upload_f32(ctx, w.value());
  if (!dw) return std::move(dw).take_error();
  Result<host::Buffer> db = upload_f32(ctx, b.value());
  if (!db) return std::move(db).take_error();
  return LinearDev{in, out, std::move(dw).value(), std::move(db).value()};
}

struct NormDev {
  host::Buffer weight, bias;
};

Result<NormDev> load_norm(host::Context& ctx, const SafetensorsFile& file, const std::string& stem, std::uint32_t c) {
  Result<std::vector<float>> w = read_tensor(file, stem + ".weight", c);
  if (!w) return std::move(w).take_error();
  Result<std::vector<float>> b = read_tensor(file, stem + ".bias", c);
  if (!b) return std::move(b).take_error();
  Result<host::Buffer> dw = upload_f32(ctx, w.value());
  if (!dw) return std::move(dw).take_error();
  Result<host::Buffer> db = upload_f32(ctx, b.value());
  if (!db) return std::move(db).take_error();
  return NormDev{std::move(dw).value(), std::move(db).value()};
}

struct BlockDev {
  std::optional<NormDev> norm1, norm2;
  std::optional<LinearDev> q, k, v, proj, fc1, fc2;
};

}  // namespace

SmartSize smart_resize(std::uint32_t height, std::uint32_t width) {
  // transformers smart_resize(factor=32): round both sides to a multiple of 32, then clamp
  // the pixel count into [56*56, 14*14*4*1280] by uniform scale.
  constexpr double kMinPixels = 56.0 * 56.0;
  constexpr double kMaxPixels = 14.0 * 14.0 * 4.0 * 1280.0;
  auto round32 = [](double v) { return std::max(32.0, std::round(v / 32.0) * 32.0); };
  double hb = round32(static_cast<double>(height));
  double wb = round32(static_cast<double>(width));
  const double px = static_cast<double>(height) * static_cast<double>(width);
  if (hb * wb > kMaxPixels) {
    const double beta = std::sqrt(px / kMaxPixels);
    hb = std::max(32.0, std::floor(static_cast<double>(height) / beta / 32.0) * 32.0);
    wb = std::max(32.0, std::floor(static_cast<double>(width) / beta / 32.0) * 32.0);
  } else if (hb * wb < kMinPixels) {
    const double beta = std::sqrt(kMinPixels / px);
    hb = std::ceil(static_cast<double>(height) * beta / 32.0) * 32.0;
    wb = std::ceil(static_cast<double>(width) * beta / 32.0) * 32.0;
  }
  return SmartSize{static_cast<std::uint32_t>(hb), static_cast<std::uint32_t>(wb)};
}

VisionRotaryTable vision_rotary_table(std::uint32_t gh, std::uint32_t gw) {
  const std::uint32_t mw = gw / kMerge;
  const auto seq_of = [mw](std::uint32_t r, std::uint32_t c) -> std::uint32_t {
    return ((r / kMerge) * mw + (c / kMerge)) * kMerge * kMerge + (r % kMerge) * kMerge + (c % kMerge);
  };
  VisionRotaryTable table;
  table.cos.assign(static_cast<std::size_t>(gh) * gw * kHeadDim, 0.0F);
  table.sin.assign(static_cast<std::size_t>(gh) * gw * kHeadDim, 0.0F);
  // The 18 frequencies of a 36-wide axis table: inv_freq = 1 / theta^(2i / 36).
  constexpr std::uint32_t kHalf = kHeadDim / 2;
  std::vector<double> inv_freq(kHalf / 2);
  for (std::uint32_t i = 0; i < kHalf / 2; ++i) {
    inv_freq[i] = 1.0 / std::pow(kRopeTheta, static_cast<double>(2 * i) / static_cast<double>(kHalf));
  }
  // The reference's layout: rotary_pos_emb per patch is [row(18) | col(18)] (36 dims) and the forward
  // doubles it, emb = cat((rot, rot)) -> 72 = [row(18) | col(18) | row(18) | col(18)], so dims i and
  // i + 36 carry the same angle (rotate_half pairs them) and the same holds for 18 + i / 54 + i.
  for (std::uint32_t r = 0; r < gh; ++r) {
    for (std::uint32_t c = 0; c < gw; ++c) {
      float* oc = table.cos.data() + static_cast<std::size_t>(seq_of(r, c)) * kHeadDim;
      float* os = table.sin.data() + static_cast<std::size_t>(seq_of(r, c)) * kHeadDim;
      for (std::uint32_t i = 0; i < kHalf / 2; ++i) {
        const double fr = static_cast<double>(r) * inv_freq[i];
        const double fc = static_cast<double>(c) * inv_freq[i];
        oc[i] = oc[kHalf + i] = static_cast<float>(std::cos(fr));
        os[i] = os[kHalf + i] = static_cast<float>(std::sin(fr));
        oc[kHalf / 2 + i] = oc[kHalf + kHalf / 2 + i] = static_cast<float>(std::cos(fc));
        os[kHalf / 2 + i] = os[kHalf + kHalf / 2 + i] = static_cast<float>(std::sin(fc));
      }
    }
  }
  return table;
}

struct VisionTower::Impl {
  explicit Impl(host::Context& c) : ctx(c) {}
  host::Context& ctx;
  // Block weights stream in per encode (the fleet's discipline): resident f32 copies of the
  // whole tower are ~1.7 GB of pinned staging, which the shared-memory guard rightly reads
  // as spill. One block at a time (~120 MB) stays inside the contract bound.
  std::shared_ptr<const SafetensorsFile> weights_file;
  std::optional<host::Buffer> patch_weight;  // [1152, 1536] Conv3d kernel flattened (out, c, t, kh, kw is
                                             // the stored order; the GEMM reads rows directly, and the
                                             // patchify below lays values out in that same order)
  std::optional<host::Buffer> patch_bias;    // [1152]
  std::vector<float> pos_embed;  // host copy [2304, 1152] (bilinear source)
};

Result<VisionTower> VisionTower::create(host::Context& context, const std::filesystem::path& checkpoint_dir) {
  const std::filesystem::path path = checkpoint_dir / "Qwen3.5-9B-vision_bf16.safetensors";
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  if (!file) return std::move(file).take_error();
  const SafetensorsFile& f = file.value();

  // Fail fast on the first missing/misshapen tensor (named), then stream per encode.
  {
    Result<std::vector<float>> probe = read_tensor(f, "model.visual.blocks.0.attn.q_proj.weight",
                                                   static_cast<std::uint64_t>(kHidden) * kHidden);
    if (!probe) return std::move(probe).take_error();
  }
  std::unique_ptr<Impl> impl(new Impl(context));
  impl->weights_file = std::make_shared<SafetensorsFile>(f);
  {
    Result<std::vector<float>> w = read_tensor(f, "model.visual.patch_embed.proj.weight",
                                               static_cast<std::uint64_t>(kHidden) * kPatchDim);
    if (!w) return std::move(w).take_error();
    Result<host::Buffer> dw = upload_f32(context, w.value());
    if (!dw) return std::move(dw).take_error();
    impl->patch_weight = std::move(dw).value();
    Result<std::vector<float>> b = read_tensor(f, "model.visual.patch_embed.proj.bias", kHidden);
    if (!b) return std::move(b).take_error();
    Result<host::Buffer> db = upload_f32(context, b.value());
    if (!db) return std::move(db).take_error();
    impl->patch_bias = std::move(db).value();
  }
  {
    Result<std::vector<float>> p = read_tensor(f, "model.visual.pos_embed.weight",
                                               static_cast<std::uint64_t>(kPosGrid) * kPosGrid * kHidden);
    if (!p) return std::move(p).take_error();
    impl->pos_embed = std::move(p).value();
  }
  return VisionTower(std::move(impl));
}

VisionTower::VisionTower(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VisionTower::~VisionTower() = default;
VisionTower::VisionTower(VisionTower&&) noexcept = default;
VisionTower& VisionTower::operator=(VisionTower&&) noexcept = default;

Result<std::vector<float>> VisionTower::encode(const VisionInput& image) const {
  Impl& im = *impl_;
  host::Context& ctx = im.ctx;
  if (image.height == 0 || image.width == 0 || image.height % (kPatch * kMerge) != 0 ||
      image.width % (kPatch * kMerge) != 0) {
    return make_error(Errc::InvalidArgument, "qwen35_vision: sides must be multiples of 32");
  }
  if (image.rgb.size() != static_cast<std::size_t>(image.height) * image.width * 3) {
    return make_error(Errc::InvalidArgument, "qwen35_vision: RGB planes do not match the size");
  }
  const std::uint32_t gh = image.height / kPatch, gw = image.width / kPatch;  // patch grid
  const std::uint32_t tokens = gh * gw;
  const std::uint32_t mh = gh / kMerge, mw = gw / kMerge;
  const std::uint32_t mtokens = mh * mw;
  // Sequence index of patch (r, c) in merged-block order: the processor emits patches
  // grouped by 2x2 merge block (my, mx, iy, ix) - the order every position table below uses.
  auto seq_of = [&](std::uint32_t r, std::uint32_t c) -> std::uint32_t {
    const std::uint32_t my = r / kMerge, mx = c / kMerge, iy = r % kMerge, ix = c % kMerge;
    return ((my * mw + mx) * kMerge + iy) * kMerge + ix;
  };

  // ---- patchify in merged order: row = flattened (c, t, kh, kw) of one patch volume;
  // the single frame is duplicated across the two temporal slots.
  std::vector<float> patches(static_cast<std::size_t>(tokens) * kPatchDim);
  for (std::uint32_t py = 0; py < gh; ++py) {
    for (std::uint32_t px = 0; px < gw; ++px) {
      float* dst = patches.data() + static_cast<std::size_t>(seq_of(py, px)) * kPatchDim;
      for (std::uint32_t ky = 0; ky < kPatch; ++ky) {
        for (std::uint32_t kx = 0; kx < kPatch; ++kx) {
          const std::size_t src = ((static_cast<std::size_t>(py * kPatch + ky) * image.width +
                                    (px * kPatch + kx)) * 3);
          for (std::uint32_t c = 0; c < 3; ++c) {
            const float v = image.rgb[src + c];
            dst[((c * 2 + 0) * kPatch + ky) * kPatch + kx] = v;
            dst[((c * 2 + 1) * kPatch + ky) * kPatch + kx] = v;
          }
        }
      }
    }
  }

  // ---- bilinear position embeddings in merged order (fast_pos_embed_interpolate, t=1):
  // linspace(0, 47, gh) bilinear over the 48x48 table.
  std::vector<float> pos(static_cast<std::size_t>(tokens) * kHidden, 0.0F);
  {
    std::vector<double> hy(gh), wx(gw);
    for (std::uint32_t i = 0; i < gh; ++i) hy[i] = gh == 1 ? 0.0 : static_cast<double>(i) * (kPosGrid - 1) / (gh - 1);
    for (std::uint32_t i = 0; i < gw; ++i) wx[i] = gw == 1 ? 0.0 : static_cast<double>(i) * (kPosGrid - 1) / (gw - 1);
    for (std::uint32_t r = 0; r < gh; ++r) {
      for (std::uint32_t c = 0; c < gw; ++c) {
        const double fy = hy[r], fx = wx[c];
        const std::uint32_t y0 = std::min<std::uint32_t>(static_cast<std::uint32_t>(fy), kPosGrid - 1);
        const std::uint32_t x0 = std::min<std::uint32_t>(static_cast<std::uint32_t>(fx), kPosGrid - 1);
        const std::uint32_t y1 = std::min<std::uint32_t>(y0 + 1, kPosGrid - 1);
        const std::uint32_t x1 = std::min<std::uint32_t>(x0 + 1, kPosGrid - 1);
        const double dy = fy - static_cast<double>(y0), dx = fx - static_cast<double>(x0);
        const double w00 = (1.0 - dy) * (1.0 - dx), w01 = (1.0 - dy) * dx;
        const double w10 = dy * (1.0 - dx), w11 = dy * dx;
        float* dst = pos.data() + static_cast<std::size_t>(seq_of(r, c)) * kHidden;
        const float* p00 = im.pos_embed.data() + (static_cast<std::size_t>(y0) * kPosGrid + x0) * kHidden;
        const float* p01 = im.pos_embed.data() + (static_cast<std::size_t>(y0) * kPosGrid + x1) * kHidden;
        const float* p10 = im.pos_embed.data() + (static_cast<std::size_t>(y1) * kPosGrid + x0) * kHidden;
        const float* p11 = im.pos_embed.data() + (static_cast<std::size_t>(y1) * kPosGrid + x1) * kHidden;
        for (std::uint32_t ch = 0; ch < kHidden; ++ch) {
          dst[ch] = static_cast<float>(w00 * p00[ch] + w01 * p01[ch] + w10 * p10[ch] + w11 * p11[ch]);
        }
      }
    }
  }

  // ---- 2D rotary per patch in merged order: rot_pos_emb returns [freq(row); freq(col)]
  // flattened (36 + 36 = 72 = head_dim), freq_table[i] = pos * inv_freq repeated pairs.
  // Stored host-side [tokens, 72] for the host rotary apply below.
  const VisionRotaryTable rotary = vision_rotary_table(gh, gw);

  // ---- device scratch discipline (the VAE encoder's): b0 holds the stream `cur`; b1..b5
  // are per-op scratch, never live across a call that needs them.
  std::optional<host::Buffer> b0, b1, b2, b3, b4, b5;
  auto use = [&](std::optional<host::Buffer>& slot, std::uint64_t elems) -> Result<host::Buffer*> {
    const std::uint64_t bytes = std::max<std::uint64_t>(elems * 4, 16);
    if (!slot || slot->size_bytes() < bytes) {
      if (slot) {
        if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
      }
      Result<host::Buffer> made = ctx.allocate(bytes);
      if (!made) return std::move(made).take_error();
      slot.emplace(std::move(made).value());
    }
    return &slot.value();
  };
  auto run_op = [&](const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) -> Status {
    return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
  };
  auto opd = [&](zethus_op_kind kind, std::uint32_t rows, std::uint32_t cols) {
    zethus_op_desc d = host::make_op_desc();
    d.kind = kind;
    d.dtype = ZETHUS_DTYPE_F32;
    // aux_dtype per op_uses_aux: BIAS_ADD and ROW_NORM (weight/shift) take an aux type and
    // the backend demands a valid code there; ADD/GELU_TANH/SOFTMAX_ROWS take no tables and
    // the backend refuses a nonzero aux on them.
    d.aux_dtype = (kind == ZETHUS_OP_BIAS_ADD || kind == ZETHUS_OP_ROW_NORM) ? ZETHUS_DTYPE_F32
                                                                              : ZETHUS_DTYPE_INVALID;
    d.rows = rows;
    d.cols = cols;
    return d;
  };
  auto gemm_bias = [&](const host::Buffer& weight, const host::Buffer& bias, std::uint32_t in, std::uint32_t out,
                       const host::Buffer& x, std::uint32_t rows, host::Buffer& y) -> Status {
    zethus_gemm_desc g = host::make_gemm_desc();
    g.m = rows;
    g.n = out;
    g.k = in;
    g.batch = 1;
    g.trans_b = ZETHUS_TRANS_TRANSPOSE;
    g.a_type = g.b_type = g.c_type = g.compute_type = ZETHUS_DTYPE_F32;
    g.lda = in;
    g.ldb = in;
    g.ldc = out;
    g.alpha = 1.0;
    if (Result<host::GemmRunReport> s = ctx.gemm(g, {&x, 0}, {&weight, 0}, {&y, 0}); !s) {
      return std::move(s).take_error();
    }
    // BIAS_ADD is elementwise over [rows, out]: only the output can be its own input here
    // (x has `in` columns), so the bias adds onto y in place.
    zethus_op_desc ba = opd(ZETHUS_OP_BIAS_ADD, rows, out);
    return run_op(ba, {{&y, 0}, {&y, 0}, {&bias, 0}});
  };
  auto lin = [&](const LinearDev& l, const host::Buffer& x, std::uint32_t rows, host::Buffer& y) -> Status {
    return gemm_bias(l.weight, l.bias, l.in, l.out, x, rows, y);
  };
  auto layernorm = [&](const NormDev& n, const host::Buffer& x, std::uint32_t rows, std::uint32_t cols,
                       host::Buffer& y) -> Status {
    zethus_op_desc d = opd(ZETHUS_OP_ROW_NORM, rows, cols);
    d.eps = 1e-6;
    d.flags = ZETHUS_ROWNORM_LAYERNORM | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT;
    return run_op(d, {{&x, 0}, {&y, 0}, {&n.weight, 0}, {&n.bias, 0}});
  };
  auto add_into = [&](const host::Buffer& a, const host::Buffer& b, std::uint32_t rows, std::uint32_t cols,
                      host::Buffer& y) -> Status {
    zethus_op_desc d = opd(ZETHUS_OP_ADD, rows, cols);
    return run_op(d, {{&a, 0}, {&b, 0}, {&y, 0}});
  };
  auto gelu_inplace = [&](host::Buffer& x, std::uint32_t rows, std::uint32_t cols) -> Status {
    zethus_op_desc d = opd(ZETHUS_OP_GELU_TANH, rows, cols);
    return run_op(d, {{&x, 0}, {&x, 0}});
  };

  // patch_embed GEMM + bias, then + pos_embed in place (first-operand alias).
  Result<host::Buffer*> cur = use(b0, static_cast<std::uint64_t>(tokens) * kHidden);
  if (!cur) return std::move(cur).take_error();
  {
    Result<host::Buffer*> pin = use(b1, static_cast<std::uint64_t>(tokens) * kPatchDim);
    if (!pin) return std::move(pin).take_error();
    if (Status s = ctx.upload(*pin.value(), 0, std::as_bytes(std::span<const float>(patches))); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = gemm_bias(im.patch_weight.value(), im.patch_bias.value(), kPatchDim, kHidden, *pin.value(), tokens,
                             *cur.value()); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer*> pb = use(b1, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!pb) return std::move(pb).take_error();
    if (Status s = ctx.upload(*pb.value(), 0, std::as_bytes(std::span<const float>(pos))); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = add_into(*cur.value(), *pb.value(), tokens, kHidden, *cur.value()); !s.ok()) {
      return std::move(s).take_error();
    }
  }

  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  const SafetensorsFile& wf = *im.weights_file;
  for (std::uint32_t bi = 0; bi < kBlocks; ++bi) {
    // Stream this block's weights in; they die at the end of the iteration (see Impl).
    const std::string stem = "model.visual.blocks." + std::to_string(bi) + ".";
    BlockDev blk;
    {
      Result<NormDev> n1 = load_norm(ctx, wf, stem + "norm1", kHidden);
      if (!n1) return std::move(n1).take_error();
      blk.norm1 = std::move(n1).value();
      Result<NormDev> n2 = load_norm(ctx, wf, stem + "norm2", kHidden);
      if (!n2) return std::move(n2).take_error();
      blk.norm2 = std::move(n2).value();
      Result<LinearDev> q = load_linear(ctx, wf, stem + "attn.q_proj", kHidden, kHidden);
      if (!q) return std::move(q).take_error();
      blk.q = std::move(q).value();
      Result<LinearDev> k = load_linear(ctx, wf, stem + "attn.k_proj", kHidden, kHidden);
      if (!k) return std::move(k).take_error();
      blk.k = std::move(k).value();
      Result<LinearDev> v = load_linear(ctx, wf, stem + "attn.v_proj", kHidden, kHidden);
      if (!v) return std::move(v).take_error();
      blk.v = std::move(v).value();
      Result<LinearDev> pr = load_linear(ctx, wf, stem + "attn.proj", kHidden, kHidden);
      if (!pr) return std::move(pr).take_error();
      blk.proj = std::move(pr).value();
      Result<LinearDev> f1 = load_linear(ctx, wf, stem + "mlp.linear_fc1", kHidden, kInter);
      if (!f1) return std::move(f1).take_error();
      blk.fc1 = std::move(f1).value();
      Result<LinearDev> f2 = load_linear(ctx, wf, stem + "mlp.linear_fc2", kInter, kHidden);
      if (!f2) return std::move(f2).take_error();
      blk.fc2 = std::move(f2).value();
    }
    Result<host::Buffer*> xn = use(b1, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!xn) return std::move(xn).take_error();
    if (Status s = layernorm(blk.norm1.value(), *cur.value(), tokens, kHidden, *xn.value()); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer*> qb = use(b2, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!qb) return std::move(qb).take_error();
    Result<host::Buffer*> kb = use(b3, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!kb) return std::move(kb).take_error();
    Result<host::Buffer*> vb = use(b4, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!vb) return std::move(vb).take_error();
    if (Status s = lin(blk.q.value(), *xn.value(), tokens, *qb.value()); !s.ok()) return std::move(s).take_error();
    if (Status s = lin(blk.k.value(), *xn.value(), tokens, *kb.value()); !s.ok()) return std::move(s).take_error();
    // rotate_half rotary on the host (q/k only): one round trip per block is acceptable -
    // same pattern as the stage shortcuts, and exact rotate_half math.
    {
      std::vector<float> qh(static_cast<std::size_t>(tokens) * kHidden), kh(static_cast<std::size_t>(tokens) * kHidden);
      if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
      if (Status s = ctx.download(*qb.value(), 0, std::as_writable_bytes(std::span<float>(qh))); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = ctx.download(*kb.value(), 0, std::as_writable_bytes(std::span<float>(kh))); !s.ok()) {
        return std::move(s).take_error();
      }
      auto rotate = [&](std::vector<float>& v) {
        for (std::uint32_t t = 0; t < tokens; ++t) {
          const float* oc = rotary.cos.data() + static_cast<std::size_t>(t) * kHeadDim;
          const float* os = rotary.sin.data() + static_cast<std::size_t>(t) * kHeadDim;
          for (std::uint32_t hd = 0; hd < kHeads; ++hd) {
            float* row = v.data() + (static_cast<std::size_t>(t) * kHeads + hd) * kHeadDim;
            std::array<float, kHeadDim> orig{};
            std::copy_n(row, kHeadDim, orig.data());
            for (std::uint32_t i = 0; i < kHeadDim; ++i) {
              const float rh = i < kHeadDim / 2 ? -orig[i + kHeadDim / 2] : orig[i - kHeadDim / 2];
              row[i] = orig[i] * oc[i] + rh * os[i];
            }
          }
        }
      };
      rotate(qh);
      rotate(kh);
      if (Status s = ctx.upload(*qb.value(), 0, std::as_bytes(std::span<const float>(qh))); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = ctx.upload(*kb.value(), 0, std::as_bytes(std::span<const float>(kh))); !s.ok()) {
        return std::move(s).take_error();
      }
    }
    if (Status s = lin(blk.v.value(), *xn.value(), tokens, *vb.value()); !s.ok()) return std::move(s).take_error();

    // full attention per head, chunked over query rows (scores buffer in b5).
    Result<host::Buffer*> attn_y = use(b1, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!attn_y) return std::move(attn_y).take_error();
    for (std::uint32_t hd = 0; hd < kHeads; ++hd) {
      const std::uint64_t h_off = static_cast<std::uint64_t>(hd) * kHeadDim * 4;
      constexpr std::uint32_t kChunk = 128;
      for (std::uint32_t start = 0; start < tokens; start += kChunk) {
        const std::uint32_t n = std::min(kChunk, tokens - start);
        Result<host::Buffer*> sc = use(b5, static_cast<std::uint64_t>(n) * tokens);
        if (!sc) return std::move(sc).take_error();
        zethus_gemm_desc qk = host::make_gemm_desc();
        qk.m = n;
        qk.n = tokens;
        qk.k = kHeadDim;
        qk.batch = 1;
        qk.trans_b = ZETHUS_TRANS_TRANSPOSE;
        qk.a_type = qk.b_type = qk.c_type = qk.compute_type = ZETHUS_DTYPE_F32;
        qk.lda = kHidden;
        qk.ldb = kHidden;
        qk.ldc = tokens;
        qk.alpha = scale;
        if (Result<host::GemmRunReport> s = ctx.gemm(qk, {qb.value(), h_off + static_cast<std::uint64_t>(start) * kHidden * 4},
                                                      {kb.value(), h_off}, {sc.value(), 0});
            !s) {
          return std::move(s).take_error();
        }
        zethus_op_desc sm = opd(ZETHUS_OP_SOFTMAX_ROWS, n, tokens);
        if (Status s = run_op(sm, {{sc.value(), 0}, {sc.value(), 0}}); !s.ok()) return std::move(s).take_error();
        zethus_gemm_desc pv = host::make_gemm_desc();
        pv.m = n;
        pv.n = kHeadDim;
        pv.k = tokens;
        pv.batch = 1;
        pv.a_type = pv.b_type = pv.c_type = pv.compute_type = ZETHUS_DTYPE_F32;
        pv.lda = tokens;
        pv.ldb = kHidden;
        pv.ldc = kHidden;
        pv.alpha = 1.0;
        if (Result<host::GemmRunReport> s = ctx.gemm(pv, {sc.value(), 0}, {vb.value(), h_off},
                                                      {attn_y.value(), h_off + static_cast<std::uint64_t>(start) * kHidden * 4});
            !s) {
          return std::move(s).take_error();
        }
      }
    }
    Result<host::Buffer*> proj_y = use(b2, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!proj_y) return std::move(proj_y).take_error();
    if (Status s = lin(blk.proj.value(), *attn_y.value(), tokens, *proj_y.value()); !s.ok()) return std::move(s).take_error();
    if (Status s = add_into(*cur.value(), *proj_y.value(), tokens, kHidden, *cur.value()); !s.ok()) {
      return std::move(s).take_error();
    }

    Result<host::Buffer*> xn2 = use(b1, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!xn2) return std::move(xn2).take_error();
    if (Status s = layernorm(blk.norm2.value(), *cur.value(), tokens, kHidden, *xn2.value()); !s.ok()) {
      return std::move(s).take_error();
    }
    Result<host::Buffer*> mlp_h = use(b2, static_cast<std::uint64_t>(tokens) * kInter);
    if (!mlp_h) return std::move(mlp_h).take_error();
    if (Status s = lin(blk.fc1.value(), *xn2.value(), tokens, *mlp_h.value()); !s.ok()) return std::move(s).take_error();
    if (Status s = gelu_inplace(*mlp_h.value(), tokens, kInter); !s.ok()) return std::move(s).take_error();
    Result<host::Buffer*> mlp_y = use(b3, static_cast<std::uint64_t>(tokens) * kHidden);
    if (!mlp_y) return std::move(mlp_y).take_error();
    if (Status s = lin(blk.fc2.value(), *mlp_h.value(), tokens, *mlp_y.value()); !s.ok()) return std::move(s).take_error();
    if (Status s = add_into(*cur.value(), *mlp_y.value(), tokens, kHidden, *cur.value()); !s.ok()) {
      return std::move(s).take_error();
    }
  }

  // merger: LN per 1152 row (use_postshuffle_norm=False), then the merged-order rows group
  // 4-consecutive into [mtokens, 4608] for fc1 -> GELU -> fc2. The reference merger uses
  // nn.GELU() (exact erf); GELU_TANH differs by <1e-3 relative - acceptable at bf16 scale,
  // and the same approximation the decoder MLP already runs.
  if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
  std::vector<float> feat(static_cast<std::size_t>(tokens) * kHidden);
  if (Status s = ctx.download(*cur.value(), 0, std::as_writable_bytes(std::span<float>(feat))); !s.ok()) {
    return std::move(s).take_error();
  }
  Result<std::vector<float>> mnw_r = read_tensor(wf, "model.visual.merger.norm.weight", kHidden);
  if (!mnw_r) return std::move(mnw_r).take_error();
  Result<std::vector<float>> mnb_r = read_tensor(wf, "model.visual.merger.norm.bias", kHidden);
  if (!mnb_r) return std::move(mnb_r).take_error();
  const std::vector<float>& mnw = mnw_r.value();
  const std::vector<float>& mnb = mnb_r.value();
  for (std::uint32_t t = 0; t < tokens; ++t) {
    float* row = feat.data() + static_cast<std::size_t>(t) * kHidden;
    double mean = 0.0;
    for (std::uint32_t ch = 0; ch < kHidden; ++ch) mean += row[ch];
    mean /= kHidden;
    double var = 0.0;
    for (std::uint32_t ch = 0; ch < kHidden; ++ch) {
      const double d = row[ch] - mean;
      var += d * d;
    }
    var /= kHidden;
    const double inv = 1.0 / std::sqrt(var + 1e-6);
    for (std::uint32_t ch = 0; ch < kHidden; ++ch) {
      row[ch] = static_cast<float>((row[ch] - mean) * inv * mnw[ch] + mnb[ch]);
    }
  }
  Result<host::Buffer*> gcur = use(b0, static_cast<std::uint64_t>(mtokens) * kHidden * 4);
  if (!gcur) return std::move(gcur).take_error();
  if (Status s = ctx.upload(*gcur.value(), 0, std::as_bytes(std::span<const float>(feat))); !s.ok()) {
    return std::move(s).take_error();
  }
  Result<host::Buffer*> mhidden = use(b2, static_cast<std::uint64_t>(mtokens) * kHidden * 4);
  if (!mhidden) return std::move(mhidden).take_error();
  Result<LinearDev> merger_fc1 = load_linear(ctx, wf, "model.visual.merger.linear_fc1", kHidden * 4, kHidden * 4);
  if (!merger_fc1) return std::move(merger_fc1).take_error();
  if (Status s = lin(merger_fc1.value(), *gcur.value(), mtokens, *mhidden.value()); !s.ok()) return std::move(s).take_error();
  if (Status s = gelu_inplace(*mhidden.value(), mtokens, kHidden * 4); !s.ok()) return std::move(s).take_error();
  Result<host::Buffer*> mout = use(b3, static_cast<std::uint64_t>(mtokens) * kOutHidden);
  if (!mout) return std::move(mout).take_error();
  Result<LinearDev> merger_fc2 = load_linear(ctx, wf, "model.visual.merger.linear_fc2", kHidden * 4, kOutHidden);
  if (!merger_fc2) return std::move(merger_fc2).take_error();
  if (Status s = lin(merger_fc2.value(), *mhidden.value(), mtokens, *mout.value()); !s.ok()) return std::move(s).take_error();
  if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
  std::vector<float> out(static_cast<std::size_t>(mtokens) * kOutHidden);
  if (Status s = ctx.download(*mout.value(), 0, std::as_writable_bytes(std::span<float>(out))); !s.ok()) {
    return std::move(s).take_error();
  }
  return out;
}

}  // namespace zethus::core::qwen35_vision
