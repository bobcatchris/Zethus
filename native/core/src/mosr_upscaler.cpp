#include "zethus/core/mosr_upscaler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <thread>
#include <utility>

#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/media/image.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::upscale {
namespace {

constexpr float kLayerNormEps = 1e-6f;
constexpr const char* kModelName = "4xNomos2_hq_mosr";
constexpr const char* kModelAuthor = "Philip Hofmann";
constexpr const char* kModelLicense = "CC BY 4.0";

inline float mish_scalar(float z) noexcept {
  if (z > 20.0f) return z;
  if (z < -20.0f) return z * std::exp(z);
  return z * std::tanh(std::log1p(std::exp(z)));
}

template <typename Fn>
void parallel_range(std::size_t count, Fn&& fn) {
  if (count < 32768) {
    fn(0, count);
    return;
  }
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned workers = std::min<unsigned>(hw > 0 ? hw : 4, 8);
  if (workers <= 1) {
    fn(0, count);
    return;
  }
  const std::size_t chunk = (count + workers - 1) / workers;
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  for (unsigned t = 1; t < workers; ++t) {
    const std::size_t begin = std::min(count, static_cast<std::size_t>(t) * chunk);
    const std::size_t end = std::min(count, begin + chunk);
    if (begin >= end) break;
    threads.emplace_back([&, begin, end] { fn(begin, end); });
  }
  fn(0, std::min(count, chunk));
  for (auto& th : threads) th.join();
}

Result<std::vector<float>> read_tensor_f32(const SafetensorsFile& file, const std::string& name,
                                           std::initializer_list<std::uint64_t> expected_shape) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr) {
    return make_error(Errc::NotFound, "mosr: missing weight tensor '" + name + "'");
  }
  if (t->rank != expected_shape.size()) {
    return make_error(Errc::InvalidArgument, strf("mosr: tensor '%s' rank mismatch", name.c_str()));
  }
  std::size_t idx = 0;
  for (const std::uint64_t dim : expected_shape) {
    if (t->dims[idx++] != dim) {
      return make_error(Errc::InvalidArgument, strf("mosr: tensor '%s' has unexpected shape", name.c_str()));
    }
  }
  if (t->dtype != DType::F32 && t->dtype != DType::BF16 && t->dtype != DType::F16) {
    return make_error(Errc::Unsupported, strf("mosr: tensor '%s' dtype is not F32/BF16/F16", name.c_str()));
  }
  Result<std::span<const std::byte>> raw = file.tensor_bytes(*t);
  if (!raw) return std::move(raw).take_error();
  std::vector<float> out(static_cast<std::size_t>(t->element_count));
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), raw.value().data(), out.size() * sizeof(float));
  } else if (t->dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.value().data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(src[i]);
  } else {
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.value().data());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(src[i]);
  }
  for (const float v : out) {
    if (!std::isfinite(v)) return make_error(Errc::Corrupt, "mosr: non-finite weight in '" + name + "'");
  }
  return out;
}

Result<host::Buffer> upload_f32(host::Context& ctx, std::span<const float> src) {
  Result<host::Buffer> buf = ctx.allocate(std::max<std::uint64_t>(src.size() * sizeof(float), 16));
  if (!buf) return std::move(buf).take_error();
  if (Status s = ctx.upload(buf.value(), 0, std::as_bytes(src)); !s.ok()) return std::move(s).take_error();
  return std::move(buf).value();
}

Result<std::vector<float>> download_f32(host::Context& ctx, const host::Buffer& buf, std::size_t count) {
  std::vector<float> out(count);
  if (Status s = ctx.download(buf, 0, std::as_writable_bytes(std::span<float>(out))); !s.ok()) {
    return std::move(s).take_error();
  }
  return out;
}

Result<MosrModel::ConvLayer> make_conv_layer(host::Context& ctx, std::span<const float> w_oihw,
                                             std::span<const float> bias, std::uint32_t in_ch, std::uint32_t out_ch,
                                             std::uint32_t kh, std::uint32_t kw, std::uint32_t groups) {
  const std::uint32_t cin_g = in_ch / groups;
  const std::size_t taps = static_cast<std::size_t>(kh) * kw;
  // Permute [out, cin/groups, kh, kw] -> [out, kh * kw, cin/groups] for ZETHUS_OP_CONV.
  std::vector<float> ohwi(static_cast<std::size_t>(out_ch) * taps * cin_g);
  for (std::size_t oc = 0; oc < out_ch; ++oc) {
    for (std::size_t tap = 0; tap < taps; ++tap) {
      for (std::size_t ic = 0; ic < cin_g; ++ic) {
        ohwi[(oc * taps + tap) * cin_g + ic] = w_oihw[(oc * cin_g + ic) * taps + tap];
      }
    }
  }
  Result<host::Buffer> dw = upload_f32(ctx, ohwi);
  if (!dw) return std::move(dw).take_error();
  Result<host::Buffer> db = upload_f32(ctx, bias);
  if (!db) return std::move(db).take_error();
  return MosrModel::ConvLayer{in_ch, out_ch, kh, kw, groups, std::move(dw).value(), std::move(db).value()};
}

Result<MosrModel::ConvLayer> load_conv(host::Context& ctx, const SafetensorsFile& file, const std::string& stem,
                                       std::uint32_t in_ch, std::uint32_t out_ch, std::uint32_t kh, std::uint32_t kw,
                                       std::uint32_t groups = 1) {
  const std::uint32_t cin_g = in_ch / groups;
  Result<std::vector<float>> w = read_tensor_f32(file, stem + ".weight", {out_ch, cin_g, kh, kw});
  if (!w) return std::move(w).take_error();
  Result<std::vector<float>> b = read_tensor_f32(file, stem + ".bias", {out_ch});
  if (!b) return std::move(b).take_error();
  return make_conv_layer(ctx, *w, *b, in_ch, out_ch, kh, kw, groups);
}

Status run_op(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
}

Status run_conv(host::Context& ctx, const MosrModel::ConvLayer& cv, const host::Buffer& in, std::uint32_t h,
                std::uint32_t w, const host::Buffer& out) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_CONV;
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.flags = ZETHUS_CONV_BIAS;
  d.channels_in = cv.in_ch;
  d.channels_out = cv.out_ch;
  d.groups = cv.groups;
  d.extent[0] = 1;
  d.extent[1] = h;
  d.extent[2] = w;
  d.kernel[0] = 1;
  d.kernel[1] = cv.kh;
  d.kernel[2] = cv.kw;
  d.stride[0] = d.stride[1] = d.stride[2] = 1;
  d.dilation[0] = d.dilation[1] = d.dilation[2] = 1;
  d.pad_before[1] = d.pad_after[1] = cv.kh / 2;
  d.pad_before[2] = d.pad_after[2] = cv.kw / 2;
  const std::uint32_t wanted = ctx.op_gate() ? std::max<std::uint32_t>(1u, ctx.op_gate()->slices_wanted(d)) : 1u;
  if (wanted < 2 || h < 2) {
    return run_op(ctx, d, {{&in, 0}, {&out, 0}, {&*cv.weight, 0}, {&*cv.bias, 0}});
  }
  const std::uint32_t pieces = std::min<std::uint32_t>(wanted, h);
  const std::uint64_t in_row_bytes = static_cast<std::uint64_t>(w) * cv.in_ch * sizeof(float);
  const std::uint64_t out_row_bytes = static_cast<std::uint64_t>(w) * cv.out_ch * sizeof(float);
  for (std::uint32_t i = 0; i < pieces; ++i) {
    const std::int64_t begin = static_cast<std::int64_t>(h) * i / pieces;
    const std::int64_t end = static_cast<std::int64_t>(h) * (i + 1) / pieces;
    const std::int64_t first = begin - d.pad_before[1];
    const std::int64_t past = end - d.pad_before[1] + d.kernel[1] - 1;
    const std::int64_t low = std::max<std::int64_t>(0, first);
    const std::int64_t high = std::min<std::int64_t>(static_cast<std::int64_t>(h), past);
    zethus_op_desc piece = d;
    piece.extent[1] = high - low;
    piece.pad_before[1] = low - first;
    piece.pad_after[1] = past - high;
    if (Status s = run_op(ctx, piece,
                          {{&in, static_cast<std::uint64_t>(low) * in_row_bytes},
                           {&out, static_cast<std::uint64_t>(begin) * out_row_bytes},
                           {&*cv.weight, 0},
                           {&*cv.bias, 0}});
        !s.ok()) {
      return s;
    }
  }
  return {};
}

// Compute per-pixel LayerNorm over channels [pixels, cols] with eps=1e-6f.
void layernorm_channels(std::span<const float> x, std::span<float> out, std::span<const float> w,
                        std::span<const float> b, std::size_t pixels, std::size_t cols) {
  parallel_range(pixels, [&](std::size_t p_begin, std::size_t p_end) {
    for (std::size_t p = p_begin; p < p_end; ++p) {
      const float* xp = x.data() + p * cols;
      float* yp = out.data() + p * cols;
      double sum = 0.0;
      for (std::size_t c = 0; c < cols; ++c) sum += static_cast<double>(xp[c]);
      const double mean = sum / static_cast<double>(cols);
      double sq = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        const double d = static_cast<double>(xp[c]) - mean;
        sq += d * d;
      }
      const double inv_std = 1.0 / std::sqrt(sq / static_cast<double>(cols) + static_cast<double>(kLayerNormEps));
      for (std::size_t c = 0; c < cols; ++c) {
        const double norm = (static_cast<double>(xp[c]) - mean) * inv_std;
        yp[c] = static_cast<float>(norm * static_cast<double>(w[c]) + static_cast<double>(b[c]));
      }
    }
  });
}

Status run_conv_mish(host::Context& ctx, const MosrModel::ConvLayer& cv, const host::Buffer& in, std::uint32_t h,
                     std::uint32_t w, const host::Buffer& scratch) {
  if (Status s = run_conv(ctx, cv, in, h, w, scratch); !s.ok()) return s;
  const std::size_t elems = static_cast<std::size_t>(h) * w * cv.out_ch;
  Result<std::vector<float>> vals = download_f32(ctx, scratch, elems);
  if (!vals) return std::move(vals).take_error();
  parallel_range(elems, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) vals.value()[i] = mish_scalar(vals.value()[i]);
  });
  return ctx.upload(scratch, 0, std::as_bytes(std::span<const float>(vals.value())));
}

std::uint32_t crc32_ieee(std::span<const std::uint8_t> data) noexcept {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const std::uint8_t b : data) {
    crc ^= b;
    for (int i = 0; i < 8; ++i) crc = (crc & 1u) ? (crc >> 1) ^ 0xEDB88320u : (crc >> 1);
  }
  return crc ^ 0xFFFFFFFFu;
}

}  // namespace

Result<std::vector<TileSpan>> mosr_tile_spans(int length, int tile, int margin) {
  if (length <= 0) return make_error(Errc::InvalidArgument, "the axis has no pixels");
  if (length <= tile) return std::vector<TileSpan>{{0, length, 0, length}};
  const int core = tile - 2 * margin;
  if (core < 1) return make_error(Errc::InvalidArgument, "the tile is too small for its margins");
  const int count = (length + core - 1) / core;
  std::vector<TileSpan> spans;
  spans.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int keep_start = i * length / count;
    const int keep_end = (i + 1) * length / count;
    spans.push_back(TileSpan{
        std::max(0, keep_start - margin),
        std::min(length, keep_end + margin),
        keep_start,
        keep_end,
    });
  }
  return spans;
}

Result<int> mosr_tile_count(int width, int height, int tile, int margin) {
  Result<std::vector<TileSpan>> xs = mosr_tile_spans(width, tile, margin);
  if (!xs) return std::move(xs).take_error();
  Result<std::vector<TileSpan>> ys = mosr_tile_spans(height, tile, margin);
  if (!ys) return std::move(ys).take_error();
  return static_cast<int>(xs->size() * ys->size());
}

Result<Size2D> mosr_fit_scale(int width, int height, double scale, int limit) {
  if (width <= 0 || height <= 0) return make_error(Errc::InvalidArgument, "input picture dimensions must be positive");
  if (!std::isfinite(scale) || scale <= 1.0 || scale > static_cast<double>(kMosrScale)) {
    return make_error(Errc::InvalidArgument, "scale must be above 1 and at most 4");
  }
  const int longest = std::max(width, height);
  const double effective = std::min(scale, static_cast<double>(limit) / static_cast<double>(longest));
  if (effective <= 1.0) {
    return make_error(Errc::InvalidArgument,
                      strf("the picture is already at the size limit (%d px on the longest edge)", limit));
  }
  return Size2D{
      std::max(1, static_cast<int>(std::llround(static_cast<double>(width) * effective))),
      std::max(1, static_cast<int>(std::llround(static_cast<double>(height) * effective))),
  };
}

std::string mosr_credit(double scale) {
  std::ostringstream ss;
  ss << "Upscaled " << scale << "x with " << kModelName << " by " << kModelAuthor << " (" << kModelLicense << ")";
  return ss.str();
}

Result<std::vector<std::uint8_t>> inject_png_comment(std::span<const std::uint8_t> png, std::string_view comment) {
  static constexpr std::array<std::uint8_t, 8> kPngSig{137, 80, 78, 71, 13, 10, 26, 10};
  if (png.size() < 20 || !std::equal(kPngSig.begin(), kPngSig.end(), png.begin())) {
    return make_error(Errc::InvalidArgument, "mosr: invalid PNG bytes for comment injection");
  }
  if (comment.empty()) return std::vector<std::uint8_t>(png.begin(), png.end());

  // Locate IEND chunk near the tail (usually the final 12 bytes).
  const std::size_t insert_at = png.size() >= 12 && png[png.size() - 8] == 'I' && png[png.size() - 7] == 'E' &&
                                        png[png.size() - 6] == 'N' && png[png.size() - 5] == 'D'
                                    ? png.size() - 12
                                    : png.size();

  const std::string keyword = "Comment";
  std::vector<std::uint8_t> chunk_body;
  chunk_body.reserve(4 + keyword.size() + 1 + comment.size());
  chunk_body.push_back('t');
  chunk_body.push_back('E');
  chunk_body.push_back('X');
  chunk_body.push_back('t');
  chunk_body.insert(chunk_body.end(), keyword.begin(), keyword.end());
  chunk_body.push_back(0);
  chunk_body.insert(chunk_body.end(), comment.begin(), comment.end());

  const std::uint32_t data_len = static_cast<std::uint32_t>(chunk_body.size() - 4);
  const std::uint32_t crc = crc32_ieee(chunk_body);
  auto put_be32 = [](std::vector<std::uint8_t>& dst, std::uint32_t v) {
    dst.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    dst.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  };

  std::vector<std::uint8_t> out;
  out.reserve(png.size() + 8 + chunk_body.size());
  out.insert(out.end(), png.begin(), png.begin() + static_cast<std::ptrdiff_t>(insert_at));
  put_be32(out, data_len);
  out.insert(out.end(), chunk_body.begin(), chunk_body.end());
  put_be32(out, crc);
  out.insert(out.end(), png.begin() + static_cast<std::ptrdiff_t>(insert_at), png.end());
  return out;
}

Result<MosrModel> MosrModel::load(host::Context& ctx, const std::filesystem::path& weights_path) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(weights_path);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsFile& sf = opened.value();

  MosrModel m;
  Result<ConvLayer> stem = load_conv(ctx, sf, "gblocks.0", 3, kMosrDim, 3, 3);
  if (!stem) return std::move(stem).take_error();
  m.stem_ = std::move(stem).value();

  m.blocks_.reserve(kMosrBlocks);
  for (std::uint32_t i = 1; i <= kMosrBlocks; ++i) {
    const std::string p = "gblocks." + std::to_string(i);
    GatedBlock b;
    Result<std::vector<float>> nw = read_tensor_f32(sf, p + ".norm.weight", {kMosrDim});
    if (!nw) return std::move(nw).take_error();
    Result<std::vector<float>> nb = read_tensor_f32(sf, p + ".norm.bias", {kMosrDim});
    if (!nb) return std::move(nb).take_error();
    b.norm_w = std::move(nw).value();
    b.norm_b = std::move(nb).value();

    // Split fc1 ([192, 64, 3, 3], bias [192]) into fc1_gt (128: gate[96] + through[32]) and fc1_c (64: conv[64]).
    Result<std::vector<float>> fc1w = read_tensor_f32(sf, p + ".fc1.weight", {kMosrHidden * 2, kMosrDim, 3, 3});
    if (!fc1w) return std::move(fc1w).take_error();
    Result<std::vector<float>> fc1b = read_tensor_f32(sf, p + ".fc1.bias", {kMosrHidden * 2});
    if (!fc1b) return std::move(fc1b).take_error();
    const std::size_t row_w = static_cast<std::size_t>(kMosrDim) * 9;
    const std::uint32_t gt_ch = kMosrHidden + (kMosrHidden - kMosrDim);  // 96 + 32 = 128
    Result<ConvLayer> gt = make_conv_layer(
        ctx, std::span<const float>(fc1w->data(), gt_ch * row_w),
        std::span<const float>(fc1b->data(), gt_ch), kMosrDim, gt_ch, 3, 3, 1);
    if (!gt) return std::move(gt).take_error();
    Result<ConvLayer> c = make_conv_layer(
        ctx, std::span<const float>(fc1w->data() + gt_ch * row_w, kMosrDim * row_w),
        std::span<const float>(fc1b->data() + gt_ch, kMosrDim), kMosrDim, kMosrDim, 3, 3, 1);
    if (!c) return std::move(c).take_error();
    b.fc1_gt = std::move(gt).value();
    b.fc1_c = std::move(c).value();

    Result<ConvLayer> dwc = load_conv(ctx, sf, p + ".conv", kMosrDim, kMosrDim, kMosrKernel, kMosrKernel, kMosrDim);
    if (!dwc) return std::move(dwc).take_error();
    b.conv = std::move(dwc).value();

    Result<ConvLayer> fc2 = load_conv(ctx, sf, p + ".fc2", kMosrHidden, kMosrDim, 3, 3);
    if (!fc2) return std::move(fc2).take_error();
    b.fc2 = std::move(fc2).value();
    m.blocks_.push_back(std::move(b));
  }

  auto take_conv = [&](std::optional<ConvLayer>& dst, const char* stem_name, std::uint32_t in_ch, std::uint32_t out_ch, std::uint32_t k) -> Status {
    Result<ConvLayer> r = load_conv(ctx, sf, stem_name, in_ch, out_ch, k, k);
    if (!r) return std::move(r).take_error();
    dst = std::move(r).value();
    return {};
  };
  if (Status s = take_conv(m.tail_25_, "gblocks.25", kMosrDim, kMosrDim * 2, 3); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.tail_27_, "gblocks.27", kMosrDim * 2, kMosrDim, 3); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.tail_29_, "gblocks.29", kMosrDim, kMosrDim, 1); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.shortcut_0_, "shortcut.block.0", 3, kMosrDim, 3); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.shortcut_2_, "shortcut.block.2", kMosrDim, kMosrDim, 3); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.shortcut_11_, "shortcut.conv11", 3, kMosrDim, 1); !s.ok()) return std::move(s).take_error();
  if (Status s = take_conv(m.upsampler_, "upsampler.0", kMosrDim, 3u * kMosrScale * kMosrScale, 3); !s.ok()) return std::move(s).take_error();

  return m;
}

Result<std::vector<float>> MosrModel::run_tile(host::Context& ctx, std::span<const float> x_rgb, int th, int tw) const {
  const std::uint64_t pixels = static_cast<std::uint64_t>(th) * tw;
  const std::uint32_t uh = static_cast<std::uint32_t>(th);
  const std::uint32_t uw = static_cast<std::uint32_t>(tw);
  const std::uint32_t gt_ch = kMosrHidden + (kMosrHidden - kMosrDim);  // 128

  auto alloc = [&](std::uint64_t floats) -> Result<host::Buffer> {
    return ctx.allocate(std::max<std::uint64_t>(floats * sizeof(float), 16));
  };
  Result<host::Buffer> dev_in3 = alloc(pixels * 3);
  if (!dev_in3) return std::move(dev_in3).take_error();
  Result<host::Buffer> dev_a = alloc(pixels * gt_ch);
  if (!dev_a) return std::move(dev_a).take_error();
  Result<host::Buffer> dev_b = alloc(pixels * kMosrHidden);
  if (!dev_b) return std::move(dev_b).take_error();
  Result<host::Buffer> dev_c = alloc(pixels * kMosrDim);
  if (!dev_c) return std::move(dev_c).take_error();
  Result<host::Buffer> dev_x = alloc(pixels * kMosrDim);
  if (!dev_x) return std::move(dev_x).take_error();

  if (Status s = ctx.upload(*dev_in3, 0, std::as_bytes(x_rgb)); !s.ok()) return std::move(s).take_error();

  // Stem: gblocks.0(x_rgb) -> host_x
  if (Status s = run_conv(ctx, *stem_, *dev_in3, uh, uw, *dev_x); !s.ok()) return std::move(s).take_error();
  Result<std::vector<float>> host_x = download_f32(ctx, *dev_x, pixels * kMosrDim);
  if (!host_x) return std::move(host_x).take_error();

  std::vector<float> normed_x(pixels * kMosrDim);
  std::vector<float> fc2_in(pixels * kMosrHidden);
  for (const GatedBlock& blk : blocks_) {
    layernorm_channels(host_x.value(), normed_x, blk.norm_w, blk.norm_b, pixels, kMosrDim);
    if (Status s = ctx.upload(*dev_c, 0, std::as_bytes(std::span<const float>(normed_x))); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = run_conv(ctx, *blk.fc1_gt, *dev_c, uh, uw, *dev_a); !s.ok()) return std::move(s).take_error();
    if (Status s = run_conv(ctx, *blk.fc1_c, *dev_c, uh, uw, *dev_b); !s.ok()) return std::move(s).take_error();
    if (Status s = run_conv(ctx, *blk.conv, *dev_b, uh, uw, *dev_c); !s.ok()) return std::move(s).take_error();

    Result<std::vector<float>> gt = download_f32(ctx, *dev_a, pixels * gt_ch);
    if (!gt) return std::move(gt).take_error();
    Result<std::vector<float>> c_out = download_f32(ctx, *dev_c, pixels * kMosrDim);
    if (!c_out) return std::move(c_out).take_error();

    parallel_range(pixels, [&](std::size_t p_begin, std::size_t p_end) {
      for (std::size_t p = p_begin; p < p_end; ++p) {
        const float* gtp = gt->data() + p * gt_ch;
        const float* cp = c_out->data() + p * kMosrDim;
        float* outp = fc2_in.data() + p * kMosrHidden;
        for (std::size_t i = 0; i < 32; ++i) outp[i] = mish_scalar(gtp[i]) * gtp[kMosrHidden + i];
        for (std::size_t i = 0; i < 64; ++i) outp[32 + i] = mish_scalar(gtp[32 + i]) * cp[i];
      }
    });

    if (Status s = ctx.upload(*dev_b, 0, std::as_bytes(std::span<const float>(fc2_in))); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = run_conv(ctx, *blk.fc2, *dev_b, uh, uw, *dev_c); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> fc2_out = download_f32(ctx, *dev_c, pixels * kMosrDim);
    if (!fc2_out) return std::move(fc2_out).take_error();

    const std::size_t x_count = pixels * kMosrDim;
    parallel_range(x_count, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        host_x.value()[i] = mish_scalar(fc2_out->at(i)) + (host_x.value()[i] - 0.5f);
      }
    });
  }
  if (Status s = ctx.upload(*dev_x, 0, std::as_bytes(std::span<const float>(host_x.value()))); !s.ok()) {
    return std::move(s).take_error();
  }

  // gblocks tail: conv25 + Mish -> conv27 + Mish -> conv29
  if (Status s = run_conv_mish(ctx, *tail_25_, *dev_x, uh, uw, *dev_a); !s.ok()) return std::move(s).take_error();
  if (Status s = run_conv_mish(ctx, *tail_27_, *dev_a, uh, uw, *dev_b); !s.ok()) return std::move(s).take_error();
  if (Status s = run_conv(ctx, *tail_29_, *dev_b, uh, uw, *dev_x); !s.ok()) return std::move(s).take_error();

  // shortcut(x_rgb) = block(x_rgb) + conv11(x_rgb)
  if (Status s = run_conv_mish(ctx, *shortcut_0_, *dev_in3, uh, uw, *dev_b); !s.ok()) return std::move(s).take_error();
  if (Status s = run_conv_mish(ctx, *shortcut_2_, *dev_b, uh, uw, *dev_c); !s.ok()) return std::move(s).take_error();
  if (Status s = run_conv(ctx, *shortcut_11_, *dev_in3, uh, uw, *dev_b); !s.ok()) return std::move(s).take_error();

  Result<std::vector<float>> gb = download_f32(ctx, *dev_x, pixels * kMosrDim);
  if (!gb) return std::move(gb).take_error();
  Result<std::vector<float>> sb = download_f32(ctx, *dev_c, pixels * kMosrDim);
  if (!sb) return std::move(sb).take_error();
  Result<std::vector<float>> s11 = download_f32(ctx, *dev_b, pixels * kMosrDim);
  if (!s11) return std::move(s11).take_error();

  const std::size_t n_feat = pixels * kMosrDim;
  parallel_range(n_feat, [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) {
      gb.value()[i] = gb.value()[i] + (sb.value()[i] + s11.value()[i] - 0.5f);
    }
  });
  if (Status s = ctx.upload(*dev_x, 0, std::as_bytes(std::span<const float>(gb.value()))); !s.ok()) {
    return std::move(s).take_error();
  }

  // upsampler.0 (64 -> 48) + PixelShuffle(4) -> [4*th, 4*tw, 3]
  if (Status s = run_conv(ctx, *upsampler_, *dev_x, uh, uw, *dev_a); !s.ok()) return std::move(s).take_error();
  Result<host::Buffer> dev_rgb_up = alloc(pixels * 16 * 3);
  if (!dev_rgb_up) return std::move(dev_rgb_up).take_error();
  zethus_op_desc d2s = host::make_op_desc();
  d2s.kind = ZETHUS_OP_DEPTH_TO_SPACE;
  d2s.dtype = ZETHUS_DTYPE_F32;
  d2s.channels_in = 3u * kMosrScale * kMosrScale;
  d2s.channels_out = 3;
  d2s.extent[0] = 1;
  d2s.extent[1] = th;
  d2s.extent[2] = tw;
  d2s.stride[0] = 1;
  d2s.stride[1] = kMosrScale;
  d2s.stride[2] = kMosrScale;
  if (Status s = run_op(ctx, d2s, {{&*dev_a, 0}, {&*dev_rgb_up, 0}}); !s.ok()) return std::move(s).take_error();
  return download_f32(ctx, *dev_rgb_up, pixels * 16 * 3);
}

Result<std::vector<std::uint8_t>> MosrModel::upscale_rgb(
    host::Context& ctx, std::span<const std::uint8_t> rgb, int width, int height, int tile, int margin,
    const std::function<bool()>& cancel, const std::function<void(int, int)>& progress) const {
  if (width <= 0 || height <= 0 || rgb.size() != static_cast<std::size_t>(width) * height * 3) {
    return make_error(Errc::InvalidArgument, "expected an (H, W, 3) uint8 RGB image");
  }
  Result<std::vector<TileSpan>> rows = mosr_tile_spans(height, tile, margin);
  if (!rows) return std::move(rows).take_error();
  Result<std::vector<TileSpan>> cols = mosr_tile_spans(width, tile, margin);
  if (!cols) return std::move(cols).take_error();

  const int out_w = width * kMosrScale;
  const int out_h = height * kMosrScale;
  std::vector<std::uint8_t> result(static_cast<std::size_t>(out_h) * out_w * 3);
  const int total = static_cast<int>(rows->size() * cols->size());
  int done = 0;

  for (const TileSpan& ry : *rows) {
    for (const TileSpan& rx : *cols) {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "upscale cancelled");
      const int th = ry.end - ry.start;
      const int tw = rx.end - rx.start;
      std::vector<float> patch(static_cast<std::size_t>(th) * tw * 3);
      for (int py = 0; py < th; ++py) {
        const std::uint8_t* src_row = rgb.data() + static_cast<std::size_t>((ry.start + py) * width + rx.start) * 3;
        float* dst_row = patch.data() + static_cast<std::size_t>(py * tw) * 3;
        for (int i = 0; i < tw * 3; ++i) dst_row[i] = static_cast<float>(src_row[i]) / 255.0f;
      }
      Result<std::vector<float>> up_patch = run_tile(ctx, patch, th, tw);
      if (!up_patch) return std::move(up_patch).take_error();

      const int keep_y0 = (ry.keep_start - ry.start) * kMosrScale;
      const int keep_y1 = (ry.keep_end - ry.start) * kMosrScale;
      const int keep_x0 = (rx.keep_start - rx.start) * kMosrScale;
      const int keep_x1 = (rx.keep_end - rx.start) * kMosrScale;
      const int up_tw = tw * kMosrScale;
      for (int oy = keep_y0; oy < keep_y1; ++oy) {
        const int dst_y = ry.start * kMosrScale + oy;
        const float* src_row = up_patch->data() + static_cast<std::size_t>(oy * up_tw + keep_x0) * 3;
        std::uint8_t* dst_row = result.data() + static_cast<std::size_t>(dst_y * out_w + rx.keep_start * kMosrScale) * 3;
        const int count = (keep_x1 - keep_x0) * 3;
        for (int i = 0; i < count; ++i) {
          const float clamped = std::clamp(src_row[i], 0.0f, 1.0f);
          dst_row[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(clamped * 255.0f + 0.5f), 0, 255));
        }
      }
      ++done;
      if (progress) progress(done, total);
    }
  }
  return result;
}

namespace {

std::vector<std::uint8_t> rgba_to_rgb(const media::RgbaImage& src, bool* has_partial_alpha = nullptr) {
  const std::size_t n = static_cast<std::size_t>(src.width) * src.height;
  std::vector<std::uint8_t> rgb(n * 3);
  bool partial = false;
  for (std::size_t i = 0; i < n; ++i) {
    rgb[i * 3 + 0] = src.pixels[i * 4 + 0];
    rgb[i * 3 + 1] = src.pixels[i * 4 + 1];
    rgb[i * 3 + 2] = src.pixels[i * 4 + 2];
    if (src.pixels[i * 4 + 3] < 255) partial = true;
  }
  if (has_partial_alpha) *has_partial_alpha = partial;
  return rgb;
}

media::RgbaImage rgb_to_rgba(std::span<const std::uint8_t> rgb, int width, int height) {
  media::RgbaImage out;
  out.width = width;
  out.height = height;
  const std::size_t n = static_cast<std::size_t>(width) * height;
  out.pixels.resize(n * 4);
  for (std::size_t i = 0; i < n; ++i) {
    out.pixels[i * 4 + 0] = rgb[i * 3 + 0];
    out.pixels[i * 4 + 1] = rgb[i * 3 + 1];
    out.pixels[i * 4 + 2] = rgb[i * 3 + 2];
    out.pixels[i * 4 + 3] = 255;
  }
  return out;
}

}  // namespace

Result<MosrModel::StillUpscaled> MosrModel::upscale_still(
    host::Context& ctx, std::span<const std::uint8_t> image_bytes,
    const std::function<bool()>& cancel, const std::function<void(int, int)>& progress) const {
  Result<media::DecodedImage> decoded = media::decode_image_bytes(image_bytes, /*keep_alpha=*/true);
  if (!decoded) return std::move(decoded).take_error();
  const int w = decoded->image.width;
  const int h = decoded->image.height;

  bool partial_alpha = false;
  std::vector<std::uint8_t> rgb = rgba_to_rgb(decoded->image, &partial_alpha);

  Result<std::vector<std::uint8_t>> big_rgb = upscale_rgb(ctx, rgb, w, h, kMosrTile, kMosrMargin, cancel, progress);
  if (!big_rgb) return std::move(big_rgb).take_error();

  StillUpscaled upscaled;
  upscaled.big_rgb = std::move(big_rgb).value();
  upscaled.width = w;
  upscaled.height = h;
  upscaled.keep_alpha = decoded->has_alpha && partial_alpha;
  if (upscaled.keep_alpha) {
    upscaled.alpha.resize(static_cast<std::size_t>(w) * h);
    for (std::size_t i = 0; i < upscaled.alpha.size(); ++i) upscaled.alpha[i] = decoded->image.pixels[i * 4 + 3];
  }
  return upscaled;
}

Result<MosrModel::StillOutcome> mosr_encode_still(const MosrModel::StillUpscaled& upscaled, double scale) {
  const int w = upscaled.width;
  const int h = upscaled.height;
  Result<Size2D> fit = mosr_fit_scale(w, h, scale, kMosrMaxImageEdge);
  if (!fit) return std::move(fit).take_error();

  media::RgbaImage full_rgba = rgb_to_rgba(upscaled.big_rgb, w * kMosrScale, h * kMosrScale);
  Result<media::RgbaImage> out_rgba = media::resize_rgba(full_rgba, fit->width, fit->height, media::ResizeFilter::Lanczos);
  if (!out_rgba) return std::move(out_rgba).take_error();

  if (upscaled.keep_alpha) {
    media::RgbaImage alpha_src;
    alpha_src.width = w;
    alpha_src.height = h;
    alpha_src.pixels.resize(static_cast<std::size_t>(w) * h * 4);
    for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
      const std::uint8_t a = upscaled.alpha[i];
      alpha_src.pixels[i * 4 + 0] = a;
      alpha_src.pixels[i * 4 + 1] = a;
      alpha_src.pixels[i * 4 + 2] = a;
      alpha_src.pixels[i * 4 + 3] = 255;
    }
    Result<media::RgbaImage> alpha_dst = media::resize_rgba(alpha_src, fit->width, fit->height, media::ResizeFilter::Lanczos);
    if (!alpha_dst) return std::move(alpha_dst).take_error();
    for (std::size_t i = 0; i < static_cast<std::size_t>(fit->width) * fit->height; ++i) {
      out_rgba->pixels[i * 4 + 3] = alpha_dst->pixels[i * 4 + 0];
    }
  }

  Result<std::vector<std::uint8_t>> png = media::encode_png(*out_rgba, upscaled.keep_alpha);
  if (!png) return std::move(png).take_error();

  const double applied = std::round(
      static_cast<double>(std::max(fit->width, fit->height)) / static_cast<double>(std::max(w, h)) * 100.0) / 100.0;
  const std::string credit = mosr_credit(applied);
  Result<std::vector<std::uint8_t>> commented = inject_png_comment(*png, credit);
  if (!commented) return std::move(commented).take_error();

  MosrModel::StillOutcome outcome;
  outcome.png_bytes = std::move(commented).value();
  outcome.width = fit->width;
  outcome.height = fit->height;
  outcome.applied_scale = applied;
  outcome.credit = credit;
  return outcome;
}

Result<MosrModel::StillOutcome> MosrModel::upscale_still_bytes(
    host::Context& ctx, std::span<const std::uint8_t> image_bytes, double scale,
    const std::function<bool()>& cancel, const std::function<void(int, int)>& progress) const {
  Result<StillUpscaled> upscaled = upscale_still(ctx, image_bytes, cancel, progress);
  if (!upscaled) return std::move(upscaled).take_error();
  return mosr_encode_still(*upscaled, scale);
}

MosrModel::VideoFrames::VideoFrames(VideoFrames&& other) noexcept
    : scratch_dir(std::move(other.scratch_dir)), raw_path(std::move(other.raw_path)), width(other.width),
      height(other.height), frames(other.frames), fps(other.fps), applied_scale(other.applied_scale),
      codec(std::move(other.codec)), credit(std::move(other.credit)) {
  other.scratch_dir.clear();  // the scratch is the moved-to object's now; this one must not remove it
}

MosrModel::VideoFrames::~VideoFrames() {
  std::error_code ec;
  if (!scratch_dir.empty()) std::filesystem::remove_all(scratch_dir, ec);
}

Result<MosrModel::VideoFrames> MosrModel::upscale_video_frames(
    host::Context& ctx, const std::filesystem::path& input_video, const std::filesystem::path& output_video,
    const std::string& ffmpeg, double scale, double fps, const std::string& codec,
    const std::function<bool()>& cancel, const std::function<void(int, int)>& progress) const {
  if (input_video.empty() || !std::filesystem::is_regular_file(input_video)) {
    return make_error(Errc::NotFound, "input video not found: " + input_video.string());
  }
  const std::string use_ffmpeg = ffmpeg.empty() ? std::string("ffmpeg") : ffmpeg;
  const std::string use_codec = (codec == "prores") ? std::string("prores") : std::string("h264");
  const double safe_fps = (fps > 0.0 && std::isfinite(fps)) ? fps : 24.0;

  std::error_code ec;
  std::filesystem::create_directories(output_video.parent_path(), ec);
  if (ec) return make_error(Errc::Io, "cannot create output directory: " + ec.message());

  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      output_video.parent_path() / (".mosr_tmp_" + output_video.stem().string() + "_" + std::to_string(stamp));
  std::filesystem::create_directories(tmp_dir, ec);
  if (ec) return make_error(Errc::Io, "cannot create scratch directory: " + ec.message());

  // From here the frames object owns the scratch directory: it removes it when it dies, on every way out but the
  // return that hands it to the caller.
  VideoFrames prepared;
  prepared.scratch_dir = tmp_dir;
  prepared.raw_path = tmp_dir / "frames.rgb24";
  prepared.fps = safe_fps;
  prepared.codec = use_codec;

  if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");

  const std::string frame_pattern = (tmp_dir / "in_%06d.png").string();
  const std::vector<std::string> decode_args{
      "-y", "-loglevel", "error", "-i", input_video.string(), "-vsync", "0", "-start_number", "0", frame_pattern,
  };
  if (Status s = ltx25::run_mux_program(use_ffmpeg, decode_args, cancel ? &cancel : nullptr, std::chrono::minutes(10));
      !s.ok()) {
    return std::move(s).take_error();
  }

  std::vector<std::filesystem::path> frame_files;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir, ec)) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      frame_files.push_back(entry.path());
    }
  }
  std::sort(frame_files.begin(), frame_files.end());
  if (frame_files.empty()) {
    return make_error(Errc::InvalidArgument, "no input frames to upscale");
  }

  auto read_png_bytes = [](const std::filesystem::path& p) -> Result<std::vector<std::uint8_t>> {
    std::ifstream in(p, std::ios::binary);
    if (!in) return make_error(Errc::Io, "cannot read extracted frame: " + p.string());
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  };

  Result<std::vector<std::uint8_t>> first_bytes = read_png_bytes(frame_files[0]);
  if (!first_bytes) return std::move(first_bytes).take_error();
  Result<media::DecodedImage> first_img = media::decode_image_bytes(*first_bytes, false);
  if (!first_img) return std::move(first_img).take_error();
  const int in_w = first_img->image.width;
  const int in_h = first_img->image.height;

  Result<Size2D> fit = mosr_fit_scale(in_w, in_h, scale, kMosrMaxVideoEdge);
  if (!fit) return std::move(fit).take_error();
  int out_w = fit->width;
  int out_h = fit->height;
  if (use_codec != "prores") {
    if (out_w % 2 != 0) out_w = std::max(2, out_w - 1);
    if (out_h % 2 != 0) out_h = std::max(2, out_h - 1);
  }
  const double applied = std::round(
      static_cast<double>(std::max(out_w, out_h)) / static_cast<double>(std::max(in_w, in_h)) * 100.0) / 100.0;
  const std::string credit = mosr_credit(applied);

  const std::filesystem::path& raw_path = prepared.raw_path;
  std::ofstream raw_out(raw_path, std::ios::binary | std::ios::trunc);
  if (!raw_out) return make_error(Errc::Io, "cannot create raw video stream: " + raw_path.string());

  const int total_frames = static_cast<int>(frame_files.size());
  for (int idx = 0; idx < total_frames; ++idx) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled");
    media::RgbaImage frame_rgba;
    if (idx == 0) {
      frame_rgba = std::move(first_img->image);
    } else {
      Result<std::vector<std::uint8_t>> bytes = read_png_bytes(frame_files[static_cast<std::size_t>(idx)]);
      if (!bytes) return std::move(bytes).take_error();
      Result<media::DecodedImage> dec = media::decode_image_bytes(*bytes, false);
      if (!dec) return std::move(dec).take_error();
      if (dec->image.width != in_w || dec->image.height != in_h) {
        return make_error(Errc::InvalidArgument, "extracted video frame dimensions changed mid-clip");
      }
      frame_rgba = std::move(dec->image);
    }

    const std::vector<std::uint8_t> rgb = rgba_to_rgb(frame_rgba);
    Result<std::vector<std::uint8_t>> up = upscale_rgb(ctx, rgb, in_w, in_h, kMosrTile, kMosrMargin, cancel);
    if (!up) return std::move(up).take_error();

    std::vector<std::uint8_t> out_rgb;
    if (out_w == in_w * kMosrScale && out_h == in_h * kMosrScale) {
      out_rgb = std::move(up).value();
    } else {
      media::RgbaImage big_rgba = rgb_to_rgba(*up, in_w * kMosrScale, in_h * kMosrScale);
      Result<media::RgbaImage> resized = media::resize_rgba(big_rgba, out_w, out_h, media::ResizeFilter::Lanczos);
      if (!resized) return std::move(resized).take_error();
      out_rgb = rgba_to_rgb(*resized);
    }
    raw_out.write(reinterpret_cast<const char*>(out_rgb.data()), static_cast<std::streamsize>(out_rgb.size()));
    if (!raw_out) return make_error(Errc::Io, "failed writing upscaled frame to raw stream");
    if (progress) progress(idx + 1, total_frames);
  }
  raw_out.flush();
  raw_out.close();

  prepared.width = out_w;
  prepared.height = out_h;
  prepared.frames = total_frames;
  prepared.applied_scale = applied;
  prepared.credit = credit;
  return prepared;
}

Result<MosrModel::VideoOutcome> mosr_encode_video(MosrModel::VideoFrames frames, const std::filesystem::path& input_video,
                                                  const std::filesystem::path& output_video, const std::string& ffmpeg,
                                                  const std::function<bool()>& cancel) {
  const std::string use_ffmpeg = ffmpeg.empty() ? std::string("ffmpeg") : ffmpeg;
  const int out_w = frames.width;
  const int out_h = frames.height;
  const double safe_fps = frames.fps;
  const std::string& credit = frames.credit;

  char fps_buf[32];
  if (safe_fps == std::trunc(safe_fps)) {
    std::snprintf(fps_buf, sizeof(fps_buf), "%lld", static_cast<long long>(safe_fps));
  } else {
    std::snprintf(fps_buf, sizeof(fps_buf), "%.3f", safe_fps);
  }

  std::vector<std::string> enc_args{
      "-y", "-loglevel", "error",
      "-f", "rawvideo", "-pix_fmt", "rgb24",
      "-s", std::to_string(out_w) + "x" + std::to_string(out_h),
      "-r", std::string(fps_buf),
      "-i", frames.raw_path.string(),
      "-i", input_video.string(),
      "-map", "0:v:0", "-map", "1:a?",
  };
  if (frames.codec == "prores") {
    enc_args.insert(enc_args.end(), {"-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le",
                                     "-c:a", "pcm_s16le", "-shortest", "-metadata", "comment=" + credit,
                                     output_video.string()});
  } else {
    enc_args.insert(enc_args.end(), {"-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                                     "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                                     "-metadata", "comment=" + credit, output_video.string()});
  }

  const std::uint64_t total_raw_bytes =
      static_cast<std::uint64_t>(frames.frames) * static_cast<std::uint64_t>(out_w) * static_cast<std::uint64_t>(out_h) * 3ULL;
  std::error_code ec;
  Status enc_s = ltx25::run_mux_program(use_ffmpeg, enc_args, cancel ? &cancel : nullptr,
                                        ltx25::mux_time_limit(total_raw_bytes));
  if (!enc_s.ok()) {
    std::filesystem::remove(output_video, ec);
    return std::move(enc_s).take_error();
  }

  const std::uint64_t size = std::filesystem::file_size(output_video, ec);
  if (ec || size == 0) return make_error(Errc::Io, "upscale encoder produced empty video: " + output_video.string());

  MosrModel::VideoOutcome outcome;
  outcome.output_file = output_video;
  outcome.width = out_w;
  outcome.height = out_h;
  outcome.frames = frames.frames;
  outcome.fps = safe_fps;
  outcome.applied_scale = frames.applied_scale;
  outcome.codec = frames.codec;
  outcome.file_size_bytes = size;
  outcome.credit = credit;
  return outcome;
}  // the by-value frames dies here, and the scratch with it

Result<MosrModel::VideoOutcome> MosrModel::upscale_video_file(
    host::Context& ctx, const std::filesystem::path& input_video, const std::filesystem::path& output_video,
    const std::string& ffmpeg, double scale, double fps, const std::string& codec,
    const std::function<bool()>& cancel, const std::function<void(int, int)>& progress) const {
  Result<VideoFrames> frames = upscale_video_frames(ctx, input_video, output_video, ffmpeg, scale, fps, codec, cancel, progress);
  if (!frames) return std::move(frames).take_error();
  return mosr_encode_video(std::move(frames).value(), input_video, output_video, ffmpeg, cancel);
}

}  // namespace zethus::core::upscale
