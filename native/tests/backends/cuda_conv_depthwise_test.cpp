// The depthwise CONV and CONV_TRANSPOSE of the CUDA plugin (zethus_conv_depthwise_* and zethus_conv_transpose_depthwise_* in
// backend/app/kernels/src/zethus_conv_kernels.cuh): a request with one input and one output channel to a group, which is what a vocoder's
// anti-aliased activations send about 200 times a clip.
//
// The tiled kernels (the implicit GEMMs) give every group a 64 x 64 tile of which one column is real; the depthwise kernels give an output element
// to a thread. What has to hold, and what this file pins on the card:
//
//   * the result is the tiled kernels' result **to the bit**, not within a tolerance: the same request run both ways (ZETHUS_CONV_DEPTHWISE=off
//     runs the tiled kernels) returns the same bytes, on every geometry the ABI allows a depthwise layer: strides, dilations, asymmetric padding,
//     padding wider than the input, replicated and zero padding per axis, one tap, one channel, more channels than a block, with and without a bias,
//     for every pair of activation and filter type the plugin has kernels for;
//   * it is also right: every geometry goes through the shared operation oracle (double precision, the suite's tolerance) with guard elements around
//     the operands, so a stray read or write shows at once;
//   * it is taken only for a depthwise request: a grouped convolution with a channel multiplier, with fewer output channels than input channels to a
//     group, or with groups of several channels stays on the tiled kernels (the depthwise kernels read one channel and one filter column per output
//     channel, so a wrong pick would show as wrong numbers in the oracle);
//   * it is what the runner picks: on the shapes a vocoder sends, the depthwise request is many times faster than the tiled kernels' run of it (a
//     request that silently stayed on the tiled kernels would still be correct, and this is the only thing that would say so).
//
// The numbers it prints are this machine's (one RTX 5070 Ti shared with the desktop). Skipped (exit 77) unless the lease-gated runner exports
// ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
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

// ZETHUS_CONV_DEPTHWISE for the length of a scope: "off" runs the tiled kernels, anything else (and unset) lets the runner pick the depthwise ones.
class DepthwiseSwitch {
 public:
  explicit DepthwiseSwitch(bool on) { set(on ? "" : "off"); }
  ~DepthwiseSwitch() { set(""); }
  DepthwiseSwitch(const DepthwiseSwitch&) = delete;
  DepthwiseSwitch& operator=(const DepthwiseSwitch&) = delete;

 private:
  // An empty value removes the variable. setenv and unsetenv are POSIX; the Windows C runtime's _putenv_s takes an empty value to mean the same.
  static void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("ZETHUS_CONV_DEPTHWISE", value);
#else
    if (*value == '\0') {
      (void)::unsetenv("ZETHUS_CONV_DEPTHWISE");
    } else {
      (void)::setenv("ZETHUS_CONV_DEPTHWISE", value, 1);
    }
#endif
  }
};

constexpr std::uint32_t kAllReplicate = kConvReplicate0 | kConvReplicate1 | kConvReplicate2;
constexpr std::uint32_t kAllTransposeReplicate = kTransposeReplicate0 | kTransposeReplicate1 | kTransposeReplicate2;

struct Run {
  std::vector<std::byte> y;
  double seconds{1e30};  // the best of the timed runs
};

// The operands of `s` (drawn from its seed, so two calls stage the same bytes), `iters` runs on the card, y's bytes and the best time.
Run run_bytes(Fixture& f, const OpSpec& s, int iters) {
  const std::vector<OpOperand> ops = op_operands(s);
  ZT_REQUIRE(!ops.empty());
  const std::size_t y_at = op_output_index(s);
  Rng rng(s.seed);
  std::vector<std::optional<host::Buffer>> buffers(ops.size());
  for (std::size_t k = 0; k < ops.size(); ++k) {
    std::vector<double> values(as_size(ops[k].elements), 0.0);
    if (!ops[k].output) {
      for (double& v : values) v = round_to(ops[k].type, draw_value(rng, s.magnitude));
    }
    const std::vector<std::byte> bytes = encode(ops[k].type, values);
    auto buffer = f.ctx().allocate(bytes.size());
    ZT_REQUIRE_OK(buffer);
    ZT_REQUIRE_OK(f.ctx().upload(buffer.value(), 0, bytes));
    buffers[k].emplace(std::move(buffer).value());
  }
  const zethus_op_desc desc = to_op_desc(s);
  ZT_REQUIRE_OK(f.plugin.op_check(desc));
  std::vector<host::BufferRef> refs;
  for (std::size_t k = 0; k < ops.size(); ++k) refs.push_back({&*buffers[k], 0});

  Run run;
  using Clock = std::chrono::steady_clock;
  ZT_REQUIRE_OK(f.ctx().op(desc, refs));  // the first call loads the module's function; it is not timed
  ZT_REQUIRE_OK(f.ctx().synchronize());
  for (int i = 0; i < iters; ++i) {
    const auto began = Clock::now();
    ZT_REQUIRE_OK(f.ctx().op(desc, refs));
    ZT_REQUIRE_OK(f.ctx().synchronize());
    run.seconds = std::min(run.seconds, std::chrono::duration<double>(Clock::now() - began).count());
  }
  run.y.resize(as_size(ops[y_at].elements) * dtype_size(ops[y_at].type));
  ZT_REQUIRE_OK(f.ctx().download(*buffers[y_at], 0, run.y));
  return run;
}

// A depthwise CONV: one channel to a group, the same number in and out.
OpSpec dconv(DType act, DType aux, const Triple& extent, std::int64_t channels, const Triple& kernel, std::uint32_t flags, std::uint64_t seed) {
  OpSpec s = conv_spec(act, aux, extent, channels, channels, kernel, flags, seed);
  s.groups = channels;
  return s;
}

// A depthwise CONV_TRANSPOSE.
OpSpec dup(DType act, DType aux, const Triple& extent, std::int64_t channels, const Triple& kernel, const Triple& stride, std::uint32_t flags,
           std::uint64_t seed) {
  OpSpec s = transpose_spec(act, aux, extent, channels, channels, kernel, stride, flags, seed);
  s.groups = channels;
  return s;
}

// The geometries a depthwise layer can have. `act` and `aux` are the activation and the filter and bias type of the request.
std::vector<OpSpec> geometries(DType act, DType aux) {
  std::vector<OpSpec> list;
  std::uint64_t seed = 9000;
  const auto add = [&](OpSpec s) {
    s.seed = ++seed;
    list.push_back(std::move(s));
  };

  // ---- CONV
  {  // the anti-aliasing down filter: 12 taps, stride 2, edges replicated, no bias
    OpSpec s = dconv(act, aux, {{1, 1, 2000}}, 33, {{1, 1, 12}}, kConvReplicate2, 0);
    s.stride[2] = 2;
    s.pad_before[2] = 5;
    s.pad_after[2] = 6;
    add(s);
    s.flags |= kConvBias;
    add(s);
  }
  {  // the same without replication (zero padding), and a stride of 3
    OpSpec s = dconv(act, aux, {{1, 1, 301}}, 17, {{1, 1, 12}}, kConvBias, 0);
    s.stride[2] = 3;
    s.pad_before[2] = 4;
    s.pad_after[2] = 7;
    add(s);
  }
  {  // a three-dimensional filter on every axis, replicated on the time axis only
    OpSpec s = dconv(act, aux, {{3, 6, 7}}, 5, {{3, 3, 3}}, kConvBias | kConvReplicate0, 0);
    s.pad_before[0] = s.pad_after[0] = s.pad_before[1] = s.pad_after[1] = s.pad_before[2] = s.pad_after[2] = 1;
    add(s);
    s.flags = kConvBias | kAllReplicate;
    add(s);
  }
  {  // strided and dilated, padding that differs on the two sides
    OpSpec s = dconv(act, aux, {{2, 9, 11}}, 8, {{1, 3, 3}}, kConvBias, 0);
    s.stride[1] = s.stride[2] = 2;
    s.dilation[1] = s.dilation[2] = 2;
    s.pad_before[1] = 2;
    s.pad_after[1] = 1;
    s.pad_before[2] = 3;
    s.pad_after[2] = 0;
    add(s);
  }
  {  // padding wider than the input: a replicated edge is read several times
    OpSpec s = dconv(act, aux, {{1, 1, 3}}, 4, {{1, 1, 7}}, kConvBias | kConvReplicate2, 0);
    s.pad_before[2] = s.pad_after[2] = 5;
    add(s);
    s.flags = kConvBias;  // and the same with zeros: the taps outside the input add nothing
    add(s);
  }
  // one tap; one channel; one position; more channels than a block of threads, and a count that is not a multiple of a warp
  add(dconv(act, aux, {{1, 1, 40}}, 7, {{1, 1, 1}}, kConvBias, 0));
  add(dconv(act, aux, {{2, 3, 5}}, 1, {{1, 1, 3}}, kConvBias | kConvReplicate2, 0));
  add(dconv(act, aux, {{1, 1, 1}}, 9, {{1, 1, 1}}, kConvBias, 0));
  {
    OpSpec s = dconv(act, aux, {{1, 2, 37}}, 300, {{1, 1, 5}}, kConvBias | kConvReplicate2, 0);
    s.pad_before[2] = s.pad_after[2] = 2;
    add(s);
  }

  // ---- CONV_TRANSPOSE
  {  // the anti-aliasing up filter: 12 taps, stride 2, edges replicated, no crop beyond the composition's
    OpSpec s = dup(act, aux, {{1, 1, 13}}, 7, {{1, 1, 12}}, {{1, 1, 2}}, kTransposeReplicate2, 0);
    s.pad_before[2] = s.pad_after[2] = 5;
    add(s);
    OpSpec longer = dup(act, aux, {{1, 1, 1500}}, 40, {{1, 1, 12}}, {{1, 1, 2}}, kTransposeReplicate2, 0);
    longer.pad_before[2] = longer.pad_after[2] = 5;
    add(longer);
    longer.flags |= kTransposeBias;
    add(longer);
  }
  {  // stride 3 and 5 with kernels that are not a multiple of the stride
    OpSpec s = dup(act, aux, {{1, 1, 41}}, 6, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, 0);
    s.pad_before[2] = s.pad_after[2] = 3;
    add(s);
    OpSpec t = dup(act, aux, {{1, 1, 29}}, 11, {{1, 1, 10}}, {{1, 1, 3}}, kTransposeBias | kTransposeReplicate2, 0);
    t.pad_before[2] = 4;
    t.pad_after[2] = 2;
    add(t);
  }
  {  // dilated, asymmetric crops, a kernel on two axes
    OpSpec s = dup(act, aux, {{2, 3, 5}}, 6, {{1, 2, 3}}, {{1, 1, 3}}, kTransposeBias, 0);
    s.dilation[2] = 2;
    s.pad_before[2] = 2;
    s.pad_after[2] = 0;
    s.pad_before[1] = 1;
    add(s);
  }
  {  // strided on every axis, replicated on every axis
    OpSpec s = dup(act, aux, {{2, 3, 4}}, 5, {{2, 3, 3}}, {{2, 2, 2}}, kTransposeBias | kAllTransposeReplicate, 0);
    s.pad_before[0] = 1;
    s.pad_before[1] = 1;
    s.pad_before[2] = 1;
    add(s);
  }
  {  // one input position: only the taps that survive the crop land; one channel; more channels than a block
    OpSpec s = dup(act, aux, {{1, 1, 1}}, 4, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, 0);
    s.pad_before[2] = s.pad_after[2] = 3;
    add(s);
    add(dup(act, aux, {{1, 1, 9}}, 1, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, 0));
    OpSpec wide = dup(act, aux, {{1, 3, 19}}, 300, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, 0);
    wide.pad_before[2] = wide.pad_after[2] = 1;
    add(wide);
  }
  return list;
}

struct Types {
  DType act, aux;
  const char* label;
};
constexpr Types kTypes[] = {{DType::F32, DType::F32, "f32/f32"}, {DType::F32, DType::BF16, "f32/bf16"},
                            {DType::BF16, DType::F32, "bf16/f32"}, {DType::BF16, DType::BF16, "bf16/bf16"}};

}  // namespace

ZT_TEST(cuda_conv_depthwise, every_geometry_is_right_and_returns_the_tiled_kernels_bytes) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  int specs = 0;
  for (const Types& types : kTypes) {
    for (OpSpec s : geometries(types.act, types.aux)) {
      ++specs;
      const std::string where = "  [" + std::string(types.label) + " " + describe_op_spec(s) + "]";
      // guard elements around every operand: a stray read of NaN or a write outside y shows in the oracle comparison
      s.offset = 8;
      s.tail = 8;
      {
        const DepthwiseSwitch on(true);
        check_op(f, s);
      }
      s.offset = 0;
      s.tail = 0;
      Run depthwise, tiled;
      {
        const DepthwiseSwitch on(true);
        depthwise = run_bytes(f, s, 1);
      }
      {
        const DepthwiseSwitch off(false);
        tiled = run_bytes(f, s, 1);
      }
      ZT_CHECK(depthwise.y.size() == tiled.y.size());
      if (depthwise.y.size() == tiled.y.size() && std::memcmp(depthwise.y.data(), tiled.y.data(), depthwise.y.size()) != 0) {
        std::size_t first = 0;
        while (first < depthwise.y.size() && depthwise.y[first] == tiled.y[first]) ++first;
        ::zt::record_failure(__FILE__, __LINE__,
                             "the depthwise kernel's bytes differ from the tiled kernels' (first at byte " + std::to_string(first) + ")" + where);
      }
    }
  }
  std::printf("  %d depthwise requests (CONV and CONV_TRANSPOSE, four type pairs): oracle-checked with guard elements and byte-compared with the tiled kernels\n",
              specs);
  ZT_CHECK(specs >= 60);
}

// The depthwise kernels read one input channel and one filter column for every output channel, which is right only when the groups are the channels on both
// sides. A request that has a channel multiplier, fewer output channels than input channels per group or groups of several channels must stay on the tiled
// kernels, and the oracle says so: a wrong pick shows as wrong numbers.
ZT_TEST(cuda_conv_depthwise, a_grouped_request_that_is_not_depthwise_stays_on_the_tiled_kernels) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  int specs = 0;
  std::uint64_t seed = 9500;
  for (const Types& types : kTypes) {
    std::vector<OpSpec> list;
    // CONV: two output channels to every input channel (groups = channels in); two input channels to every output channel (groups = channels out);
    // groups of three channels
    {
      OpSpec a = conv_spec(types.act, types.aux, {{1, 1, 40}}, 6, 12, {{1, 1, 5}}, kConvBias | kConvReplicate2, ++seed);
      a.groups = 6;
      a.pad_before[2] = a.pad_after[2] = 2;
      list.push_back(a);
      OpSpec b = conv_spec(types.act, types.aux, {{1, 1, 40}}, 12, 6, {{1, 1, 5}}, kConvBias, ++seed);
      b.groups = 6;
      b.pad_before[2] = b.pad_after[2] = 2;
      list.push_back(b);
      OpSpec c = conv_spec(types.act, types.aux, {{1, 1, 40}}, 6, 6, {{1, 1, 5}}, kConvBias | kConvReplicate2, ++seed);
      c.groups = 2;
      c.pad_before[2] = c.pad_after[2] = 2;
      list.push_back(c);
    }
    // CONV_TRANSPOSE: the same three
    {
      OpSpec a = transpose_spec(types.act, types.aux, {{1, 1, 17}}, 6, 12, {{1, 1, 6}}, {{1, 1, 2}}, kTransposeBias | kTransposeReplicate2, ++seed);
      a.groups = 6;
      a.pad_before[2] = a.pad_after[2] = 2;
      list.push_back(a);
      OpSpec b = transpose_spec(types.act, types.aux, {{1, 1, 17}}, 12, 6, {{1, 1, 6}}, {{1, 1, 2}}, kTransposeBias, ++seed);
      b.groups = 6;
      b.pad_before[2] = b.pad_after[2] = 2;
      list.push_back(b);
      OpSpec c = transpose_spec(types.act, types.aux, {{1, 1, 17}}, 6, 6, {{1, 1, 6}}, {{1, 1, 2}}, kTransposeBias | kTransposeReplicate2, ++seed);
      c.groups = 2;
      c.pad_before[2] = c.pad_after[2] = 2;
      list.push_back(c);
    }
    for (OpSpec s : list) {
      ++specs;
      s.offset = 8;
      s.tail = 8;
      const DepthwiseSwitch on(true);
      check_op(f, s);
    }
  }
  std::printf("  %d grouped requests that are not depthwise, oracle-checked with the depthwise kernels enabled\n", specs);
  ZT_CHECK(specs == 24);
}

ZT_TEST(cuda_conv_depthwise, the_runner_takes_the_depthwise_kernels_on_the_shapes_a_vocoder_sends) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  const auto info = f.ctx().info();
  ZT_REQUIRE_OK(info);
  std::printf("  device: %s (%s)\n", info.value().device_name.c_str(), info.value().architecture.c_str());

  struct Layer {
    const char* label;
    OpSpec spec;
  };
  std::vector<Layer> layers;
  {
    OpSpec s = dup(DType::BF16, DType::BF16, {{1, 1, 30000}}, 256, {{1, 1, 12}}, {{1, 1, 2}}, kTransposeReplicate2, 11);
    s.pad_before[2] = s.pad_after[2] = 5;
    layers.push_back({"convT 12 tap stride 2, 256 channels, 30,000 in (an anti-alias up filter)", s});
    s = dconv(DType::BF16, DType::BF16, {{1, 1, 120000}}, 256, {{1, 1, 12}}, kConvReplicate2, 12);
    s.stride[2] = 2;
    s.pad_before[2] = 5;
    s.pad_after[2] = 6;
    layers.push_back({"conv 12 tap stride 2, 256 channels, 120,000 in (an anti-alias down filter)", s});
    s = dup(DType::BF16, DType::BF16, {{1, 1, 8000}}, 1024, {{1, 1, 12}}, {{1, 1, 2}}, kTransposeReplicate2, 13);
    s.pad_before[2] = s.pad_after[2] = 5;
    layers.push_back({"convT 12 tap stride 2, 1024 channels, 8,000 in", s});
  }

  std::printf("  %-84s %11s %12s %9s\n", "layer", "tiled ms", "depthwise ms", "speedup");
  double worst = 1e30;
  for (const Layer& layer : layers) {
    Run depthwise, tiled;
    {
      const DepthwiseSwitch off(false);
      tiled = run_bytes(f, layer.spec, 3);
    }
    {
      const DepthwiseSwitch on(true);
      depthwise = run_bytes(f, layer.spec, 3);
    }
    ZT_CHECK(depthwise.y == tiled.y);
    const double speedup = tiled.seconds / depthwise.seconds;
    worst = std::min(worst, speedup);
    std::printf("  %-84s %11.3f %12.3f %8.1fx\n", layer.label, tiled.seconds * 1e3, depthwise.seconds * 1e3, speedup);
  }
  std::printf("  worst speedup %.1fx\n", worst);
  // Loose: measured at 50x and more; a request that stayed on the tiled kernels would read 1.0.
  ZT_CHECK(worst >= 5.0);
}
