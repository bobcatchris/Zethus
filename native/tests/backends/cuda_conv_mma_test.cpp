// The matrix-core CONV and CONV_TRANSPOSE of the CUDA plugin (zethus_conv_mma_bf16_bf16 and zethus_conv_transpose_mma_bf16_bf16 in
// backend/app/kernels/src/zethus_conv_kernels.cuh): bf16 activations, filter and bias, every group with a multiple of 8 input and output
// channels. The shared operation suite reaches them only through a handful of its layer shapes (the video decoder's) and none of the transposed
// ones, so this file runs the geometries the kernel has to carry against the same double-precision oracle and the same tolerance:
//
//   * the tile edges: positions past a 128 tile, output channels past one (136, 264) and inside the group (a group of 136 channels starts its
//     second tile at column 128 of the group, not of the layer), input channels that are not a multiple of the 32-channel step (24, 40, 96, 136:
//     the last piece of a tap is zero filled);
//   * the geometry of the ABI: strides, dilations, groups, asymmetric padding, replicated and zero padding per axis, padding wider than the input,
//     a kernel of one tap, with and without a bias;
//   * CONV_TRANSPOSE at the shapes of a vocoder's and an upsampler's layers, grouped, dilated, cropped unevenly;
//   * what the runner does with an operand it must not hand to cp.async: an offset of 4 elements (8 bytes) leaves x unaligned to 16 bytes, so the
//     request runs the float32 kernels (the same result, judged the same), and an offset of 8 elements (16 bytes) keeps it on the matrix cores
//     with guard elements on both sides of every operand, which show a stray store or load at once.
//
// And a measurement, printed and gated only loosely: the matrix-core kernels against the float32 ones on the layers of the video decoder (the
// same request run both ways in one process through ZETHUS_CONV_KERNEL), with how far apart the two results are in bf16 ulps. The numbers are
// this machine's (one RTX 5070 Ti shared with the desktop) and say nothing about another part of the 5000 series.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "ops_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

constexpr DType kBf16 = DType::BF16;

OpSpec conv(const Triple& extent, std::int64_t cin, std::int64_t cout, const Triple& kernel, std::uint32_t flags, std::uint64_t seed) {
  return conv_spec(kBf16, kBf16, extent, cin, cout, kernel, flags, seed);
}

OpSpec up(const Triple& extent, std::int64_t cin, std::int64_t cout, const Triple& kernel, const Triple& stride, std::uint32_t flags,
          std::uint64_t seed) {
  return transpose_spec(kBf16, kBf16, extent, cin, cout, kernel, stride, flags, seed);
}

constexpr std::uint32_t kAllReplicate = kConvReplicate0 | kConvReplicate1 | kConvReplicate2;

// ZETHUS_CONV_KERNEL set to `value`, or removed when it is empty. setenv and unsetenv are POSIX; the Windows C runtime's _putenv_s takes an empty value to
// mean the same.
void set_conv_kernel(const char* value) {
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_CONV_KERNEL", value);
#else
  if (*value == '\0') {
    (void)::unsetenv("ZETHUS_CONV_KERNEL");
  } else {
    (void)::setenv("ZETHUS_CONV_KERNEL", value, 1);
  }
#endif
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------ CONV

ZT_TEST(cuda_conv_mma, tile_edges_of_positions_channels_and_steps) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 5000;
  struct Case {
    Triple extent;
    std::int64_t cin, cout;
    Triple kernel;
    std::uint32_t flags;
  };
  const Case cases[] = {
      // 162 positions: one full tile of rows and a partial one; 8 channels in and out (a quarter of one 32-channel step)
      {{{2, 9, 9}}, 8, 8, {{1, 3, 3}}, kConvBias | kConvReplicate0},
      // 24 input channels: a step is 32 deep, the last piece of every tap is zero filled; 136 output channels: a tile and 8
      {{{3, 5, 5}}, 24, 136, {{3, 3, 3}}, kConvBias | kAllReplicate},
      // 96 input channels (three whole steps), 264 output channels (two whole tiles and 8)
      {{{2, 8, 9}}, 96, 264, {{3, 3, 3}}, kConvBias | kConvReplicate0},
      // a line of 300 positions, 40 input channels (a step and 8), 72 out
      {{{1, 1, 300}}, 40, 72, {{1, 1, 3}}, kConvBias},
      // 136 input channels (four steps and 8), a pointwise filter, 8 out
      {{{2, 4, 5}}, 136, 8, {{1, 1, 1}}, kConvBias},
      // no bias, wide in, 160 out
      {{{2, 6, 6}}, 160, 160, {{1, 3, 3}}, 0},
      // 256 channels: eight steps a tap and 27 taps, so the three-stage pipeline wraps many times
      {{{2, 4, 4}}, 256, 192, {{3, 3, 3}}, kConvBias | kConvReplicate0},
      // exactly one tile of rows
      {{{1, 8, 16}}, 32, 64, {{1, 1, 1}}, kConvBias},
  };
  for (const Case& c : cases) {
    OpSpec s = conv(c.extent, c.cin, c.cout, c.kernel, c.flags, ++seed);
    for (int a = 0; a < 3; ++a) s.pad_before[a] = s.pad_after[a] = (c.kernel.v[a] - 1) / 2;
    check_op(f, s);
  }
}

ZT_TEST(cuda_conv_mma, strides_dilations_padding_and_replication) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 5100;
  {  // strides
    OpSpec s = conv({{4, 9, 11}}, 16, 32, {{3, 3, 3}}, kConvBias | kConvReplicate0, ++seed);
    pad_all(s, {{1, 1, 1}});
    s.stride[1] = 2;
    s.stride[2] = 2;
    check_op(f, s);
    s.stride[0] = 2;
    s.seed = ++seed;
    check_op(f, s);
    s.stride[0] = 1;
    s.stride[1] = 3;
    s.stride[2] = 2;
    s.seed = ++seed;
    check_op(f, s);
  }
  {  // dilation
    OpSpec s = conv({{5, 6, 7}}, 16, 24, {{3, 3, 3}}, kConvBias, ++seed);
    s.dilation[0] = 2;
    s.dilation[2] = 3;
    pad_all(s, {{2, 1, 3}});
    check_op(f, s);
  }
  {  // padding that differs on the two sides, replicated on some axes and zero on others
    OpSpec s = conv({{4, 5, 6}}, 8, 16, {{2, 3, 4}}, kConvBias | kConvReplicate0 | kConvReplicate2, ++seed);
    s.pad_before[0] = 1;
    s.pad_after[0] = 0;
    s.pad_before[1] = 0;
    s.pad_after[1] = 2;
    s.pad_before[2] = 2;
    s.pad_after[2] = 1;
    check_op(f, s);
  }
  {  // padding wider than the input, with and without replication: an edge row is read several times
    OpSpec s = conv({{1, 2, 1}}, 8, 8, {{3, 3, 3}}, kConvBias | kAllReplicate, ++seed);
    pad_all(s, {{2, 2, 2}});
    check_op(f, s);
    s.flags = kConvBias;
    s.seed = ++seed;
    check_op(f, s);
    s.flags = kConvBias | kConvReplicate1;
    s.seed = ++seed;
    check_op(f, s);
  }
  {  // valid convolution (no padding): the output shrinks; and a single output position
    OpSpec s = conv({{4, 5, 6}}, 16, 16, {{3, 3, 3}}, kConvBias, ++seed);
    check_op(f, s);
    s = conv({{3, 3, 3}}, 24, 40, {{3, 3, 3}}, kConvBias, ++seed);
    check_op(f, s);
  }
}

ZT_TEST(cuda_conv_mma, groups) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 5200;
  {  // two groups of 16 in, 24 out
    OpSpec s = conv({{2, 5, 6}}, 32, 48, {{3, 3, 3}}, kConvBias, ++seed);
    pad_all(s, {{1, 1, 1}});
    s.groups = 2;
    check_op(f, s);
  }
  {  // four groups of 16 in, 16 out
    OpSpec s = conv({{2, 4, 5}}, 64, 64, {{3, 3, 3}}, kConvBias | kConvReplicate0, ++seed);
    pad_all(s, {{1, 1, 1}});
    s.groups = 4;
    check_op(f, s);
  }
  {  // three groups of 8 and 8: the narrowest the kernel takes
    OpSpec s = conv({{2, 4, 4}}, 24, 24, {{3, 3, 3}}, 0, ++seed);
    pad_all(s, {{1, 1, 1}});
    s.groups = 3;
    check_op(f, s);
  }
  {  // two groups of 136 output channels each: the second tile of a group starts at column 128 of the group, and the group starts at 136
    OpSpec s = conv({{2, 5, 5}}, 32, 272, {{1, 3, 3}}, kConvBias, ++seed);
    pad_all(s, {{0, 1, 1}});
    s.groups = 2;
    check_op(f, s);
  }
}

// ------------------------------------------------------------------------------------------------------------ CONV_TRANSPOSE

ZT_TEST(cuda_conv_mma, transpose_layers_of_a_vocoder_and_an_upsampler) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 5300;
  {  // the first upsampling layer of a vocoder: stride 5, an 11 tap kernel, cropped by (kernel - stride) / 2; wide in and out
    OpSpec s = up({{1, 1, 21}}, 64, 32, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, ++seed);
    s.pad_before[2] = s.pad_after[2] = 3;
    check_op(f, s);
  }
  {  // stride 2 with 4 taps: the output position meets every other tap
    OpSpec s = up({{1, 1, 90}}, 32, 16, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, ++seed);
    s.pad_before[2] = s.pad_after[2] = 1;
    check_op(f, s);
  }
  {  // 136 output channels, and no bias
    OpSpec s = up({{1, 1, 40}}, 24, 136, {{1, 1, 4}}, {{1, 1, 2}}, 0, ++seed);
    s.pad_before[2] = s.pad_after[2] = 1;
    check_op(f, s);
  }
  {  // a 3-D upsample, stride 2 on every axis
    OpSpec s = up({{2, 3, 4}}, 16, 32, {{3, 3, 3}}, {{2, 2, 2}}, kTransposeBias | kTransposeReplicate0, ++seed);
    s.pad_before[0] = s.pad_after[0] = s.pad_before[1] = s.pad_after[1] = s.pad_before[2] = s.pad_after[2] = 1;
    check_op(f, s);
  }
  {  // groups of two, dilated, cropped unevenly
    OpSpec s = up({{2, 3, 5}}, 32, 48, {{1, 2, 3}}, {{1, 1, 3}}, kTransposeBias, ++seed);
    s.groups = 2;
    s.dilation[2] = 2;
    s.pad_before[2] = 2;
    s.pad_after[2] = 0;
    s.pad_before[1] = 1;
    check_op(f, s);
  }
  {  // 200 input channels (six steps and 8), one position in: only the taps that survive the crop land
    OpSpec s = up({{1, 1, 1}}, 200, 24, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, ++seed);
    s.pad_before[2] = s.pad_after[2] = 3;
    check_op(f, s);
  }
  {  // a plane of 300 output positions, so the rows cross a tile
    OpSpec s = up({{1, 6, 25}}, 16, 16, {{1, 3, 3}}, {{1, 2, 2}}, kTransposeBias, ++seed);
    s.pad_before[1] = s.pad_after[1] = s.pad_before[2] = s.pad_after[2] = 1;
    check_op(f, s);
  }
}

// ----------------------------------------------------------------------------------------------- alignment and guard elements

ZT_TEST(cuda_conv_mma, an_operand_off_16_bytes_runs_the_float32_kernels_and_a_16_byte_offset_stays_on_the_matrix_cores) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 5400;
  for (const std::uint64_t offset : {std::uint64_t{4}, std::uint64_t{8}, std::uint64_t{2}}) {
    OpSpec s = conv({{2, 5, 6}}, 24, 40, {{3, 3, 3}}, kConvBias | kConvReplicate0, ++seed);
    pad_all(s, {{1, 1, 1}});
    s.offset = offset;
    s.tail = 8;
    check_op(f, s);
    OpSpec t = up({{1, 1, 30}}, 16, 24, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, ++seed);
    t.pad_before[2] = t.pad_after[2] = 1;
    t.offset = offset;
    t.tail = 8;
    check_op(f, t);
  }
}

// --------------------------------------------------------------------------------------------------------- the measurement

namespace {

using Clock = std::chrono::steady_clock;

float bf16_to_float(std::uint16_t v) {
  const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

// Zero-mean values of ordinary magnitude in bf16, as activations and filters are.
std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint64_t seed, float scale) {
  std::vector<std::uint16_t> out(count);
  std::uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  for (std::size_t i = 0; i < count; ++i) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    const std::uint64_t r = state * 0x2545F4914F6CDD1Dull;
    const float v = (static_cast<float>(r >> 40) / static_cast<float>(1ull << 24) * 2.0f - 1.0f) * scale;
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    out[i] = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  }
  return out;
}

struct Run {
  double seconds{0};
  std::vector<std::uint16_t> y;
};

// Runs the request `spec` describes (bf16 everywhere, with a bias) on the buffers given, as the plugin picks the kernel now, and times it.
Run time_conv(Fixture& f, const OpSpec& s, host::Buffer& x, host::Buffer& y, host::Buffer& w, host::Buffer* bias, std::size_t y_elements) {
  const zethus_op_desc desc = to_op_desc(s);
  std::vector<host::BufferRef> refs{{&x, 0}, {&y, 0}, {&w, 0}};
  if (bias != nullptr) refs.push_back({bias, 0});
  const auto once = [&]() { ZT_REQUIRE_OK(f.ctx().op(desc, refs)); };
  for (int i = 0; i < 3; ++i) once();
  ZT_REQUIRE_OK(f.ctx().synchronize());
  int iters = 1;
  {
    const auto began = Clock::now();
    once();
    ZT_REQUIRE_OK(f.ctx().synchronize());
    const double one = std::chrono::duration<double>(Clock::now() - began).count();
    iters = std::max(3, std::min(400, static_cast<int>(0.3 / std::max(one, 1e-5))));
  }
  Run run;
  run.seconds = 1e30;
  for (int trial = 0; trial < 3; ++trial) {
    const auto began = Clock::now();
    for (int i = 0; i < iters; ++i) once();
    ZT_REQUIRE_OK(f.ctx().synchronize());
    run.seconds = std::min(run.seconds, std::chrono::duration<double>(Clock::now() - began).count() / iters);
  }
  std::vector<std::byte> raw(y_elements * 2);
  ZT_REQUIRE_OK(f.ctx().download(y, 0, raw));
  run.y.resize(y_elements);
  std::memcpy(run.y.data(), raw.data(), raw.size());
  return run;
}

struct Layer {
  const char* label;
  OpSpec spec;
};

}  // namespace

ZT_TEST(cuda_conv_mma, against_the_float32_kernels_on_the_layers_of_the_video_decoder) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  const auto info = f.ctx().info();
  ZT_REQUIRE_OK(info);
  std::printf("  device: %s (%s)\n", info.value().device_name.c_str(), info.value().architecture.c_str());

  // The video decoder at 832x480x65 frames runs 3x3x3 convolutions of 128 to 512 channels at the latent's resolution and at 2x and 4x of it;
  // the sizes here are a slice of those layers (enough positions to fill the card), not the whole tensor.
  std::vector<Layer> layers;
  {
    OpSpec s = conv({{5, 30, 52}}, 512, 512, {{3, 3, 3}}, kConvBias | kConvReplicate0, 1);
    pad_all(s, {{1, 1, 1}});
    layers.push_back({"conv 3x3x3  512 -> 512 at 5x30x52", s});
    s = conv({{9, 60, 104}}, 256, 256, {{3, 3, 3}}, kConvBias | kConvReplicate0, 2);
    pad_all(s, {{1, 1, 1}});
    layers.push_back({"conv 3x3x3  256 -> 256 at 9x60x104", s});
    s = conv({{9, 120, 208}}, 128, 128, {{3, 3, 3}}, kConvBias | kConvReplicate0, 3);
    pad_all(s, {{1, 1, 1}});
    layers.push_back({"conv 3x3x3  128 -> 128 at 9x120x208", s});
    s = conv({{9, 60, 104}}, 128, 512, {{3, 3, 3}}, kConvBias | kConvReplicate0, 4);
    pad_all(s, {{1, 1, 1}});
    layers.push_back({"conv 3x3x3  128 -> 512 at 9x60x104 (before a shuffle)", s});
    s = conv({{9, 120, 208}}, 128, 48, {{3, 3, 3}}, kConvBias | kConvReplicate0, 5);
    pad_all(s, {{1, 1, 1}});
    layers.push_back({"conv 3x3x3  128 -> 48 at 9x120x208 (the output layer)", s});
    s = up({{1, 1, 4000}}, 512, 256, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, 6);
    s.pad_before[2] = s.pad_after[2] = 3;
    layers.push_back({"convT 11 tap stride 5  512 -> 256 at 4000 (a vocoder layer)", s});
    s = up({{3, 30, 52}}, 256, 128, {{3, 3, 3}}, {{1, 1, 1}}, kTransposeBias, 7);
    s.pad_before[0] = s.pad_after[0] = s.pad_before[1] = s.pad_after[1] = s.pad_before[2] = s.pad_after[2] = 1;
    layers.push_back({"convT 3x3x3  256 -> 128 at 3x30x52", s});
  }

  std::printf("  %-66s %10s %10s %8s %9s %9s %12s\n", "layer", "float32 ms", "matrix ms", "speedup", "TFLOPS", "differ", "max ulps");
  double worst_speedup = 1e30;
  double worst_ulps = 0;
  for (const Layer& layer : layers) {
    const OpSpec& s = layer.spec;
    const std::vector<OpOperand> ops = op_operands(s);
    const std::size_t y_index = op_output_index(s);
    std::vector<std::optional<host::Buffer>> buffers(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) {
      auto buffer = f.ctx().allocate(static_cast<std::size_t>(ops[k].elements) * 2);
      ZT_REQUIRE_OK(buffer);
      if (k != y_index) {
        const std::vector<std::uint16_t> data = random_bf16(static_cast<std::size_t>(ops[k].elements), 100 + k, k == 2 ? 0.05f : 1.0f);
        ZT_REQUIRE_OK(f.ctx().upload(buffer.value(), 0, std::as_bytes(std::span<const std::uint16_t>(data))));
      }
      buffers[k].emplace(std::move(buffer).value());
    }
    host::Buffer* bias = ops.size() > 3 ? &*buffers[3] : nullptr;
    const std::size_t y_elements = static_cast<std::size_t>(ops[y_index].elements);

    set_conv_kernel("float32");
    const Run reference = time_conv(f, s, *buffers[0], *buffers[y_index], *buffers[2], bias, y_elements);
    set_conv_kernel("");
    const Run matrix = time_conv(f, s, *buffers[0], *buffers[y_index], *buffers[2], bias, y_elements);

    // How far apart the two results are: elements that differ at all, and the largest difference in bf16 ulps of the float32 kernel's value.
    std::size_t differ = 0;
    double max_ulps = 0;
    double scale = 0;
    for (std::size_t i = 0; i < y_elements; ++i) scale = std::max(scale, static_cast<double>(std::fabs(bf16_to_float(reference.y[i]))));
    for (std::size_t i = 0; i < y_elements; ++i) {
      if (reference.y[i] == matrix.y[i]) continue;
      ++differ;
      const double a = bf16_to_float(reference.y[i]);
      const double b = bf16_to_float(matrix.y[i]);
      if (std::isnan(a) || std::isnan(b)) {
        max_ulps = 1e9;
        continue;
      }
      // measured against the element, and against the layer's scale where the element is a near-cancellation (a few float32 roundings of the
      // sum are all the two orders of addition can disagree by)
      const double step = std::max(ulp_of(DType::BF16, a), ulp_of(DType::BF16, scale) * (1.0 / 64.0));
      max_ulps = std::max(max_ulps, std::fabs(a - b) / step);
    }
    const double macs = static_cast<double>(s.cin / s.groups) * static_cast<double>(s.cout) * static_cast<double>(s.kernel[0] * s.kernel[1] * s.kernel[2]) *
                        static_cast<double>(y_elements / static_cast<std::size_t>(s.cout));
    const double speedup = reference.seconds / matrix.seconds;
    worst_speedup = std::min(worst_speedup, speedup);
    worst_ulps = std::max(worst_ulps, max_ulps);
    std::printf("  %-66s %10.2f %10.2f %7.2fx %9.1f %8.4f%% %12.2f\n", layer.label, reference.seconds * 1e3, matrix.seconds * 1e3, speedup,
                2.0 * macs / matrix.seconds / 1e12, 100.0 * static_cast<double>(differ) / static_cast<double>(y_elements), max_ulps);
  }
  std::printf("  worst speedup %.2fx, worst difference %.2f ulps\n", worst_speedup, worst_ulps);

  // Loose gates: the matrix-core kernel must not be slower than the float32 kernel on layers this size, and two orders of addition may not
  // disagree by more than a couple of bf16 ulps of the sum.
  ZT_CHECK(worst_speedup >= 1.0);
  ZT_CHECK(worst_ulps <= 2.0);
}
