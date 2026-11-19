// QUANT_NVFP4 and GEMM_NVFP4 (ABI 1.19) on the card: an activation rounded to NVFP4 and multiplied by an NVFP4 layer on the 4-bit matrix units.
//
// What is held:
//   * QUANT_NVFP4 returns the host reference's bytes exactly (formats/nvfp4's quantize_rows, itself held to a brute-force search and to the
//     definition written again by quant_gemm_nvfp4_test): codes, block scales with the padding of a tile written 0, and alpha, for F32 and BF16
//     activations, at tile-sized, ragged and wide shapes, and on activations built to sit on every tie of the two roundings (E4M3 midpoints and the
//     seven E2M1 thresholds, each with its neighbours in float32), where a conversion that rounded another way would show;
//   * GEMM_NVFP4 returns the product of the two decoded operands within the matrix unit's own summation error (the header does not hold it to the
//     bit), for F32 and BF16 results, at ragged and Eros-sized shapes, against a double-precision reference written from the decoded operands;
//   * the two together are the W4A4 product: the card's chain against the same chain on the host, and against the full-precision product the
//     activation came from (what the 4-bit activation costs, printed);
//   * pointers 16-byte aligned but not 256 work, pointers that are not aligned are Unsupported, and a call over a tile row of the layer gives the
//     rows of the call over all of it;
//   * what a product and a quantization cost at the shapes of an Eros block, printed.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

host::Plugin load_plugin(const char* name) {
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

struct Device {
  host::Plugin plugin;
  host::Context ctx;
  Device() : plugin(load_plugin("cuda")), ctx(make_context(plugin)) {}
  static host::Context make_context(const host::Plugin& plugin) {
    Result<host::Context> created = plugin.create_context(0);
    ZT_REQUIRE_OK(created);
    return std::move(created).value();
  }
};

Device& device() {
  static Device d;
  return d;
}

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

host::Buffer buffer_with(const void* data, std::size_t bytes) {
  host::Buffer b = empty_buffer(bytes);
  ZT_REQUIRE_OK(device().ctx.upload(b, 0, std::span<const std::byte>(static_cast<const std::byte*>(data), bytes)));
  return b;
}

std::vector<std::byte> download_bytes(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<std::byte> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::span<std::byte>(out)));
  return out;
}

zethus_op_desc quant_desc(std::int64_t rows, std::int64_t cols, DType from, float tensor_scale) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_QUANT_NVFP4;
  d.dtype = static_cast<zethus_dtype>(from);
  d.rows = rows;
  d.cols = cols;
  d.scalar = static_cast<double>(tensor_scale);
  return d;
}

zethus_op_desc gemm_desc(std::int64_t m, std::int64_t k, std::int64_t n, DType to) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_GEMM_NVFP4;
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = m;
  d.cols = k;
  d.heads = n;
  return d;
}

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
  float next_value() {  // (-1, 1) over a spread of magnitudes
    const float mantissa = static_cast<float>(next() % 20001) / 10000.0f - 1.0f;
    return mantissa * std::ldexp(1.0f, static_cast<int>(next() % 7) - 3);
  }
};

std::uint64_t tile_scale_bytes(std::int64_t rows, std::int64_t cols) {
  return static_cast<std::uint64_t>((rows + 127) / 128) * static_cast<std::uint64_t>((cols + 63) / 64) * 512u;
}

std::uint32_t bits_of(float v) {
  std::uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

struct Quantized {
  std::vector<std::uint8_t> packed, scales;
  float alpha{0.0f};
};

// The host reference: the activation widened as the card sees it (BF16 rounds first), quantized, alpha = t * tensor_scale.
Quantized host_quant(std::vector<float> x, std::int64_t rows, std::int64_t cols, DType from, float tensor_scale) {
  if (from == DType::BF16) {
    for (float& v : x) v = bf16_to_f32(f32_to_bf16(v));
  }
  Quantized q;
  q.packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  q.scales.resize(static_cast<std::size_t>(tile_scale_bytes(rows, cols)));
  const float t = nvfp4::quantize_rows(x.data(), static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols), q.packed.data(), q.scales.data());
  q.alpha = t * tensor_scale;
  return q;
}

struct Held {
  Quantized q;
  host::Buffer packed, scales, alpha;  // the device buffers the operation wrote, for a product to read
};

// The card's QUANT_NVFP4 over the same values, into buffers whose contents were poisoned first (so a byte the operation does not write shows).
// `at` offsets every operand by that many bytes (a multiple of 16 for the ones the matrix product reads).
Held card_quant(const std::vector<float>& x, std::int64_t rows, std::int64_t cols, DType from, float tensor_scale, std::uint64_t at = 0) {
  std::vector<std::uint16_t> as_bf16;
  const void* source = x.data();
  std::size_t source_bytes = x.size() * sizeof(float);
  if (from == DType::BF16) {
    as_bf16.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) as_bf16[i] = f32_to_bf16(x[i]);
    source = as_bf16.data();
    source_bytes = as_bf16.size() * sizeof(std::uint16_t);
  }
  const std::uint64_t packed_bytes = static_cast<std::uint64_t>(rows * (cols / 2));
  const std::uint64_t scale_bytes = tile_scale_bytes(rows, cols);
  host::Buffer in = buffer_with(source, source_bytes);
  host::Buffer packed = empty_buffer(packed_bytes + at);
  host::Buffer scales = empty_buffer(scale_bytes + at);
  host::Buffer alpha = empty_buffer(16 + at);
  ZT_REQUIRE_OK(device().ctx.upload(packed, 0, std::vector<std::byte>(packed_bytes + at, std::byte{0xC3})));
  ZT_REQUIRE_OK(device().ctx.upload(scales, 0, std::vector<std::byte>(scale_bytes + at, std::byte{0xC3})));
  const BufferRef operands[] = {{&in, 0}, {&packed, at}, {&scales, at}, {&alpha, at}};
  ZT_REQUIRE_OK(device().ctx.op(quant_desc(rows, cols, from, tensor_scale), operands));
  Quantized q;
  const std::vector<std::byte> p = download_bytes(packed, at, static_cast<std::size_t>(packed_bytes));
  const std::vector<std::byte> s = download_bytes(scales, at, static_cast<std::size_t>(scale_bytes));
  const std::vector<std::byte> a = download_bytes(alpha, at, 4);
  q.packed.resize(p.size());
  q.scales.resize(s.size());
  std::memcpy(q.packed.data(), p.data(), p.size());
  std::memcpy(q.scales.data(), s.data(), s.size());
  std::memcpy(&q.alpha, a.data(), 4);
  return Held{std::move(q), std::move(packed), std::move(scales), std::move(alpha)};
}

// How many bytes differ, and where the first does.
void compare_quant(const char* what, const Quantized& got, const Quantized& want, std::int64_t rows, std::int64_t cols, DType from) {
  std::size_t wrong_codes = 0, wrong_scales = 0;
  std::size_t first_code = want.packed.size(), first_scale = want.scales.size();
  for (std::size_t i = 0; i < want.packed.size(); ++i) {
    if (got.packed[i] != want.packed[i]) {
      ++wrong_codes;
      first_code = std::min(first_code, i);
    }
  }
  for (std::size_t i = 0; i < want.scales.size(); ++i) {
    if (got.scales[i] != want.scales[i]) {
      ++wrong_scales;
      first_scale = std::min(first_scale, i);
    }
  }
  if (wrong_codes != 0 || wrong_scales != 0 || bits_of(got.alpha) != bits_of(want.alpha)) {
    std::printf("    [cuda_gemm_nvfp4] %s rows=%lld cols=%lld %s: %zu code bytes differ (first %zu), %zu scale bytes differ (first %zu), alpha %.9g vs %.9g\n", what,
                static_cast<long long>(rows), static_cast<long long>(cols), dtype_name(from), wrong_codes, first_code, wrong_scales, first_scale,
                static_cast<double>(got.alpha), static_cast<double>(want.alpha));
  }
  ZT_CHECK_EQ(wrong_codes, 0u);
  ZT_CHECK_EQ(wrong_scales, 0u);
  ZT_CHECK_EQ(bits_of(got.alpha), bits_of(want.alpha));
}

// A deterministic layer: random codes, scale bytes that are finite E4M3 values of moderate size (so the sums stay finite in bfloat16).
struct Layer {
  std::int64_t rows{0}, cols{0};
  std::vector<std::uint8_t> packed, scales;
};

Layer make_layer(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  Layer layer;
  layer.rows = rows;
  layer.cols = cols;
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  layer.packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  layer.scales.assign(static_cast<std::size_t>(tile_scale_bytes(rows, cols)), 0);
  for (std::uint8_t& b : layer.scales) b = static_cast<std::uint8_t>(0x20 + rng.next() % 32);  // exponent 4 to 7
  return layer;
}

std::vector<float> decode(const std::vector<std::uint8_t>& packed, const std::vector<std::uint8_t>& scales, std::int64_t rows, std::int64_t cols,
                          std::int64_t first_row = 0, std::int64_t last_row = -1) {
  nvfp4::Layer view;
  view.out_features = static_cast<std::uint32_t>(rows);
  view.in_features = static_cast<std::uint32_t>(cols);
  view.packed = packed;
  view.scales = scales;
  view.tensor_scale = 1.0f;
  if (last_row < 0) last_row = rows;
  std::vector<float> values(static_cast<std::size_t>((last_row - first_row) * cols));
  ZT_REQUIRE_OK(nvfp4::decode_rows(view, static_cast<std::uint32_t>(first_row), static_cast<std::uint32_t>(last_row), nvfp4::Output::F32,
                                   reinterpret_cast<std::byte*>(values.data())));
  return values;
}

// The product of two decoded operands in double, scaled by alpha: the reference the card's sums are measured against.
std::vector<double> reference_product(const std::vector<float>& x, const std::vector<float>& w, std::int64_t m, std::int64_t k, std::int64_t n, float alpha) {
  std::vector<double> out(static_cast<std::size_t>(m * n));
  for (std::int64_t r = 0; r < m; ++r) {
    for (std::int64_t c = 0; c < n; ++c) {
      double sum = 0.0;
      for (std::int64_t i = 0; i < k; ++i) sum += static_cast<double>(x[static_cast<std::size_t>(r * k + i)]) * static_cast<double>(w[static_cast<std::size_t>(c * k + i)]);
      out[static_cast<std::size_t>(r * n + c)] = sum * static_cast<double>(alpha);
    }
  }
  return out;
}

// The relative L2 error of `got` against `want`, and the largest error relative to the root mean square of the reference.
struct Diff {
  double l2{0.0};
  double worst{0.0};
};

Diff compare_values(const std::vector<double>& got, const std::vector<double>& want) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    num += (got[i] - want[i]) * (got[i] - want[i]);
    den += want[i] * want[i];
  }
  const double rms = std::sqrt(den / static_cast<double>(want.size()));
  Diff e;
  e.l2 = std::sqrt(num / (den > 0.0 ? den : 1.0));
  for (std::size_t i = 0; i < want.size(); ++i) e.worst = std::max(e.worst, std::fabs(got[i] - want[i]) / (rms > 0.0 ? rms : 1.0));
  return e;
}

std::vector<double> to_doubles(const std::vector<std::byte>& bytes, DType type) {
  std::vector<double> out;
  if (type == DType::F32) {
    out.resize(bytes.size() / 4);
    for (std::size_t i = 0; i < out.size(); ++i) {
      float v;
      std::memcpy(&v, bytes.data() + i * 4, 4);
      out[i] = static_cast<double>(v);
    }
  } else {
    out.resize(bytes.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t v;
      std::memcpy(&v, bytes.data() + i * 2, 2);
      out[i] = static_cast<double>(bf16_to_f32(v));
    }
  }
  return out;
}

// GEMM_NVFP4 on the card: x as quantized (codes, scales, alpha in the buffers `x_*`), the layer's codes and scales uploaded at `at` bytes into their buffers.
Result<std::vector<std::byte>> card_gemm(const host::Buffer& x_packed, const host::Buffer& x_scales, const host::Buffer& alpha, const Layer& layer,
                                         std::int64_t m, DType to, std::uint64_t x_at = 0, std::uint64_t w_at = 0, std::uint64_t out_at = 0) {
  host::Buffer w = empty_buffer(layer.packed.size() + w_at);
  host::Buffer ws = empty_buffer(layer.scales.size() + w_at);
  ZT_REQUIRE_OK(device().ctx.upload(w, w_at, std::as_bytes(std::span<const std::uint8_t>(layer.packed))));
  ZT_REQUIRE_OK(device().ctx.upload(ws, w_at, std::as_bytes(std::span<const std::uint8_t>(layer.scales))));
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(m * layer.rows) * dtype_size(to);
  host::Buffer out = empty_buffer(out_bytes + out_at);
  const BufferRef operands[] = {{&x_packed, x_at}, {&x_scales, x_at}, {&w, w_at}, {&ws, w_at}, {&alpha, x_at}, {&out, out_at}};
  if (Status st = device().ctx.op(gemm_desc(m, layer.cols, layer.rows, to), operands); !st.ok()) return st.error();
  return download_bytes(out, out_at, static_cast<std::size_t>(out_bytes));
}

}  // namespace

ZT_TEST(cuda_gemm_nvfp4, quantization_matches_the_host_reference_to_the_bit) {
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 16}, {5, 64}, {3, 80}, {130, 192}, {33, 128}, {128, 64}, {640, 5376}, {7, 1024}};
  std::uint32_t seed = 100;
  for (const auto shape : shapes) {
    for (const DType from : {DType::F32, DType::BF16}) {
      XorShift rng{++seed * 977ull + 5};
      std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.cols));
      for (float& v : x) v = rng.next_value() * 3.0f;
      x[static_cast<std::size_t>(shape.cols + 1 < static_cast<std::int64_t>(x.size()) ? shape.cols + 1 : 0)] = 300.0f;
      const float tensor_scale = 0.0123f;
      compare_quant("random", card_quant(x, shape.rows, shape.cols, from, tensor_scale).q, host_quant(x, shape.rows, shape.cols, from, tensor_scale), shape.rows,
                    shape.cols, from);
    }
  }
}

ZT_TEST(cuda_gemm_nvfp4, a_zero_activation_and_an_odd_width_of_groups) {
  const std::vector<float> zeros(4 * 64, 0.0f);
  const Quantized q = card_quant(zeros, 4, 64, DType::BF16, 0.5f).q;
  ZT_CHECK_EQ(q.alpha, 0.5f);
  for (const std::uint8_t b : q.packed) ZT_CHECK_EQ(static_cast<unsigned>(b), 0u);
  for (const std::uint8_t b : q.scales) ZT_CHECK_EQ(static_cast<unsigned>(b), 0u);
  // 80 columns are five groups: the second tile of a row has one real group and three of padding, written 0 (and 129 rows leave a second tile row nearly empty).
  XorShift rng{9};
  std::vector<float> x(129 * 80);
  for (float& v : x) v = rng.next_value();
  compare_quant("ragged", card_quant(x, 129, 80, DType::F32, 1.0f).q, host_quant(x, 129, 80, DType::F32, 1.0f), 129, 80, DType::F32);
}

ZT_TEST(cuda_gemm_nvfp4, the_roundings_agree_at_every_tie) {
  // t is 1 when the largest magnitude is 2688 (448 * 6): group 0 holds it. The scale of a group is (b / 6) / t, so a group whose largest value is
  // 6 * mid, with mid halfway between two E4M3 codes, sits on a tie of the scale's rounding; the groups of the next block have b = 6 and so a scale of
  // exactly 1 (u = 1) and values on the thresholds of the code's rounding.
  std::vector<float> values(16, 0.0f);
  values[0] = 2688.0f;
  const auto e4m3 = [](unsigned code) {
    const unsigned exponent = (code >> 3) & 15;
    const unsigned mantissa = code & 7;
    return exponent == 0 ? (mantissa / 8.0) * std::ldexp(1.0, -6) : (1.0 + mantissa / 8.0) * std::ldexp(1.0, static_cast<int>(exponent) - 7);
  };
  static const float thresholds[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  std::vector<float> filler;
  for (const float t : thresholds) {
    for (const float sign : {1.0f, -1.0f}) {
      filler.push_back(sign * t);
      filler.push_back(sign * std::nextafter(t, 0.0f));
      filler.push_back(sign * std::nextafter(t, 10.0f));
    }
  }
  for (const float v : {0.0f, -0.0f, 6.0f, -6.0f, 7.0f, -7.0f}) filler.push_back(v);
  while (filler.size() % 15 != 0) filler.push_back(0.1f);
  for (std::size_t first = 0; first < filler.size(); first += 15) {
    values.push_back(6.0f);
    values.insert(values.end(), filler.begin() + static_cast<std::ptrdiff_t>(first), filler.begin() + static_cast<std::ptrdiff_t>(first) + 15);
  }
  XorShift rng{4242};
  const auto add_group = [&](float b) {
    values.push_back(b);
    for (int i = 0; i < 15; ++i) values.push_back(b * (static_cast<float>(rng.next() % 2001) / 1000.0f - 1.0f));
  };
  for (unsigned code = 0; code < 126; ++code) {
    const float mid = static_cast<float>((e4m3(code) + e4m3(code + 1)) / 2.0);
    add_group(6.0f * mid);
    add_group(6.0f * std::nextafter(mid, 0.0f));
    add_group(6.0f * std::nextafter(mid, 1e9f));
  }
  const std::int64_t cols = static_cast<std::int64_t>(values.size());
  for (const DType from : {DType::F32}) {
    compare_quant("ties", card_quant(values, 1, cols, from, 1.0f).q, host_quant(values, 1, cols, from, 1.0f), 1, cols, from);
  }
  // the same groups as the rows of a tensor, and over the ragged tile boundaries
  std::vector<float> rows3;
  for (int r = 0; r < 3; ++r) {
    rows3.insert(rows3.end(), values.begin(), values.end());
    rows3[static_cast<std::size_t>(r) * values.size()] = 2688.0f;
  }
  compare_quant("ties, three rows", card_quant(rows3, 3, cols, DType::F32, 0.75f).q, host_quant(rows3, 3, cols, DType::F32, 0.75f), 3, cols, DType::F32);
}

ZT_TEST(cuda_gemm_nvfp4, the_product_matches_the_decoded_operands_multiplied) {
  const struct {
    std::int64_t m, k, n;
  } shapes[] = {{128, 256, 256}, {130, 192, 144}, {33, 128, 128}, {5, 64, 48}, {1, 64, 16}, {200, 640, 384}};
  std::uint32_t seed = 400;
  for (const auto shape : shapes) {
    const Layer w = make_layer(shape.n, shape.k, ++seed);
    const Layer x = make_layer(shape.m, shape.k, ++seed);
    const float alpha_value = 0.0071f;
    host::Buffer xp = buffer_with(x.packed.data(), x.packed.size());
    host::Buffer xs = buffer_with(x.scales.data(), x.scales.size());
    host::Buffer alpha = buffer_with(&alpha_value, sizeof alpha_value);
    const std::vector<double> want =
        reference_product(decode(x.packed, x.scales, shape.m, shape.k), decode(w.packed, w.scales, shape.n, shape.k), shape.m, shape.k, shape.n, alpha_value);
    for (const DType to : {DType::BF16, DType::F32}) {
      const auto got = card_gemm(xp, xs, alpha, w, shape.m, to);
      if (!got) {
        std::printf("    [cuda_gemm_nvfp4] M=%lld K=%lld N=%lld %s: %s\n", static_cast<long long>(shape.m), static_cast<long long>(shape.k),
                    static_cast<long long>(shape.n), dtype_name(to), got.error().message.c_str());
      }
      ZT_REQUIRE_OK(got);
      const Diff e = compare_values(to_doubles(got.value(), to), want);
      std::printf("    [cuda_gemm_nvfp4] M=%lld K=%lld N=%lld %s: relative L2 error %.3e, worst element %.3e of the rms\n", static_cast<long long>(shape.m),
                  static_cast<long long>(shape.k), static_cast<long long>(shape.n), dtype_name(to), e.l2, e.worst);
      // bf16 rounds each result to 8 bits of significand (a relative rms of about 1.1e-3); float32 adds only the sums' own order
      ZT_CHECK(e.l2 < (to == DType::BF16 ? 3e-3 : 1e-4));
    }
  }
}

ZT_TEST(cuda_gemm_nvfp4, the_chain_is_the_w4a4_product) {
  // An activation quantized on the card, multiplied by a layer: against the same chain through the host reference, and against the full-precision
  // product the activation came from (the layer's own decode, the activation as it was before the 4-bit rounding).
  const std::int64_t m = 96, k = 512, n = 256;
  const Layer w = make_layer(n, k, 777);
  XorShift rng{31};
  std::vector<float> x(static_cast<std::size_t>(m * k));
  for (float& v : x) v = rng.next_value();
  const float tensor_scale = 0.01f;  // the layer's tensor scale (weight_scale_2)
  const std::vector<float> w_values = decode(w.packed, w.scales, n, k);
  for (const DType from : {DType::BF16, DType::F32}) {
    const Held held = card_quant(x, m, k, from, tensor_scale);
    const Quantized h = host_quant(x, m, k, from, tensor_scale);
    compare_quant("chain", held.q, h, m, k, from);
    const auto got = card_gemm(held.packed, held.scales, held.alpha, w, m, DType::F32);
    ZT_REQUIRE_OK(got);
    const std::vector<double> chain = reference_product(decode(h.packed, h.scales, m, k), w_values, m, k, n, h.alpha);
    const Diff vs_host = compare_values(to_doubles(got.value(), DType::F32), chain);
    // the full-precision product: the activation (as the card read it) times the layer, times the layer's tensor scale
    std::vector<float> xf = x;
    if (from == DType::BF16) {
      for (float& v : xf) v = bf16_to_f32(f32_to_bf16(v));
    }
    const std::vector<double> exact = reference_product(xf, w_values, m, k, n, tensor_scale);
    const Diff vs_exact = compare_values(to_doubles(got.value(), DType::F32), exact);
    std::printf("    [cuda_gemm_nvfp4] %s chain: relative L2 error %.3e against the host's chain, %.3e against the full-precision product\n",
                dtype_name(from), vs_host.l2, vs_exact.l2);
    ZT_CHECK(vs_host.l2 < 1e-4);
    ZT_CHECK(vs_exact.l2 < 0.25);  // what 4-bit activations cost; printed above
  }
}

ZT_TEST(cuda_gemm_nvfp4, sixteen_byte_offsets_work_and_unaligned_ones_are_unsupported) {
  const std::int64_t m = 64, k = 256, n = 128;
  const Layer w = make_layer(n, k, 1);
  XorShift rng{5};
  std::vector<float> x(static_cast<std::size_t>(m * k));
  for (float& v : x) v = rng.next_value();
  const Held h0 = card_quant(x, m, k, DType::BF16, 0.5f);
  const auto base = card_gemm(h0.packed, h0.scales, h0.alpha, w, m, DType::BF16);
  ZT_REQUIRE_OK(base);
  const Held h1 = card_quant(x, m, k, DType::BF16, 0.5f, 16);
  const auto shifted = card_gemm(h1.packed, h1.scales, h1.alpha, w, m, DType::BF16, /*x_at=*/16, /*w_at=*/48, /*out_at=*/32);
  ZT_REQUIRE_OK(shifted);
  ZT_CHECK(base.value() == shifted.value());
  const Held h2 = card_quant(x, m, k, DType::BF16, 0.5f);
  const auto odd = card_gemm(h2.packed, h2.scales, h2.alpha, w, m, DType::BF16, 0, /*w_at=*/4, 0);
  ZT_CHECK_ERR(odd, Errc::Unsupported);
}

ZT_TEST(cuda_gemm_nvfp4, a_call_over_a_tile_row_of_the_layer_gives_those_rows) {
  const std::int64_t m = 40, k = 256, n = 256;
  const Layer w = make_layer(n, k, 21);
  XorShift rng{8};
  std::vector<float> x(static_cast<std::size_t>(m * k));
  for (float& v : x) v = rng.next_value();
  const Held held = card_quant(x, m, k, DType::BF16, 0.25f);
  const auto all = card_gemm(held.packed, held.scales, held.alpha, w, m, DType::F32);
  ZT_REQUIRE_OK(all);
  // the second tile row of the layer: rows 128..255, codes offset by 128 rows, scales by one tile row (k / 64 tiles of 512 bytes)
  Layer part;
  part.rows = 128;
  part.cols = k;
  part.packed.assign(w.packed.begin() + 128 * (k / 2), w.packed.end());
  part.scales.assign(w.scales.begin() + (k / 64) * 512, w.scales.end());
  const auto rows = card_gemm(held.packed, held.scales, held.alpha, part, m, DType::F32);
  ZT_REQUIRE_OK(rows);
  std::vector<double> a = to_doubles(all.value(), DType::F32), b = to_doubles(rows.value(), DType::F32), expected;
  for (std::int64_t r = 0; r < m; ++r) {
    for (std::int64_t c = 0; c < 128; ++c) expected.push_back(a[static_cast<std::size_t>(r * n + 128 + c)]);
  }
  const Diff e = compare_values(b, expected);
  ZT_CHECK(e.l2 < 1e-5);  // another N may choose another algorithm: the same products, summed in another order
}

ZT_TEST(cuda_gemm_nvfp4, what_a_quantization_and_a_product_cost_at_an_eros_block) {
  // M = 2845 tokens (a 22-frame 832x480 clip with its prompt tokens), the qkv projection of an Eros block (N = 16128 is three 5376 parts: one part
  // is timed), the feed-forward in (21504 x 5376) and the feed-forward out (5376 x 21504).
  const std::int64_t m = 2845;
  const struct {
    const char* what;
    std::int64_t k, n;
  } layers[] = {{"qkv part", 5376, 5376}, {"fc1", 5376, 21504}, {"fc2", 21504, 5376}};
  for (const auto& layer : layers) {
    const Layer w = make_layer(layer.n, layer.k, 5);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(m * layer.k), 0x3f80);  // 1.0 in bf16
    for (std::size_t i = 0; i < x.size(); i += 97) x[i] = static_cast<std::uint16_t>(0xbf00 + (i % 128));
    host::Buffer in = buffer_with(x.data(), x.size() * 2);
    host::Buffer packed = empty_buffer(static_cast<std::uint64_t>(m * layer.k / 2));
    host::Buffer scales = empty_buffer(tile_scale_bytes(m, layer.k));
    host::Buffer alpha = empty_buffer(16);
    host::Buffer wp = buffer_with(w.packed.data(), w.packed.size());
    host::Buffer ws = buffer_with(w.scales.data(), w.scales.size());
    host::Buffer out = empty_buffer(static_cast<std::uint64_t>(m * layer.n) * 2);
    const BufferRef quant_operands[] = {{&in, 0}, {&packed, 0}, {&scales, 0}, {&alpha, 0}};
    const BufferRef gemm_operands[] = {{&packed, 0}, {&scales, 0}, {&wp, 0}, {&ws, 0}, {&alpha, 0}, {&out, 0}};
    const zethus_op_desc qd = quant_desc(m, layer.k, DType::BF16, 0.01f);
    const zethus_op_desc gd = gemm_desc(m, layer.k, layer.n, DType::BF16);
    constexpr int kWarmup = 3;
    constexpr int kRuns = 20;
    const auto time = [&](const zethus_op_desc& d, std::span<const BufferRef> operands) {
      for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    };
    const double quant_s = time(qd, quant_operands);
    const double gemm_s = time(gd, gemm_operands);
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(layer.n) * static_cast<double>(layer.k);
    std::printf("    [cuda_gemm_nvfp4] %s: M=%lld K=%lld N=%lld: quantize %.3f ms (%.0f GB/s of bf16 read), product %.3f ms (%.0f TFLOPS)\n", layer.what,
                static_cast<long long>(m), static_cast<long long>(layer.k), static_cast<long long>(layer.n), quant_s * 1e3,
                static_cast<double>(m * layer.k) * 2.0 / quant_s / 1e9, gemm_s * 1e3, flops / gemm_s / 1e12);
    ZT_CHECK(flops / gemm_s / 1e12 > 100.0);  // a sanity floor (bfloat16 reaches about 95 on this card): the 4-bit units are in use
  }
}
