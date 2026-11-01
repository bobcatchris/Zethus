// Z-279 (plan A.3 H-3), the instrument H-3 needs before it can be decided: what does a bank block's decode cost on
// this card when nothing else is running? The row is gated on Z-277 (H-1) measuring the per-block decode at 3 ms or
// more; this bench measures the *traffic-only* component of that number in isolation - the ops runner's DEQUANT_INT8
// over a block-sized tensor, timed - so a measured d that is far above it names contention rather than the kernel.
//
// A benchmark, not a test: skipped unless ZETHUS_DECODE_BENCH=1 (the same convention as the flash and VSA benches).
//
// Why DEQUANT_INT8 and this shape: a streamed block is ~443 MB of int8 weights with a scale per row (the ConvRot
// layout), decoded to bf16. Reading 443 MB and writing 886 MB of bf16 is 1.33 GB; at the 7900 XTX's ~960 GB/s that is
// ~1.4 ms - which is H-3's own "closes unopened if d <= 1.5 ms" threshold. If this bench reads near 1.4 ms, the rest of
// a larger d is contention (or the compute stream), and a faster kernel cannot reach it.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

namespace {

using zethus::host::Buffer;
using zethus::host::Context;
using zethus::host::Plugin;

std::string plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return env;
  return ZETHUS_BIN_DIR;
}

// DEQUANT_INT8: out[r, c] = float(q[r, c]) * scale[r], the layout the bank's int8 blocks have.
zethus_op_desc dequant_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_INT8;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  return d;
}

// One measured configuration: the whole block in one call, or in the row chunks a layer's weight would be.
void measure(Context& ctx, std::int64_t rows, std::int64_t cols, int iterations) {
  const std::size_t elements = static_cast<std::size_t>(rows * cols);
  std::vector<std::uint8_t> quantized(elements);
  std::vector<float> scales(static_cast<std::size_t>(rows), 0.001f);
  for (std::size_t i = 0; i < elements; ++i) {
    quantized[i] = static_cast<std::uint8_t>((i * 31u) & 0xffu);  // incompressible enough for a bandwidth read
  }

  auto q = ctx.allocate(elements);
  auto scale = ctx.allocate(static_cast<std::uint64_t>(rows) * sizeof(float));
  auto out = ctx.allocate(elements * sizeof(std::uint16_t));
  if (!q || !scale || !out) zt::fatal(__FILE__, __LINE__, "the block's buffers could not be allocated");
  ZT_REQUIRE(ctx.upload(q.value(), 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(quantized.data()), quantized.size())).ok());
  ZT_REQUIRE(ctx.upload(scale.value(), 0, std::span<const std::byte>(reinterpret_cast<const std::byte*>(scales.data()), scales.size() * sizeof(float))).ok());

  const zethus_op_desc desc = dequant_desc(rows, cols);
  auto problem = zethus::backend::validate_op_desc(&desc);
  ZT_REQUIRE_OK(problem);
  const zethus::host::BufferRef operands[] = {{&q.value(), 0}, {&scale.value(), 0}, {&out.value(), 0}};

  // Warm-up: the first call pays module load and kernel selection, which is not what H-3 is about.
  for (int i = 0; i < 3; ++i) ZT_REQUIRE(ctx.op(desc, operands).ok());
  ZT_REQUIRE(ctx.synchronize().ok());

  double best_ms = 1e9;
  for (int i = 0; i < iterations; ++i) {
    const auto began = std::chrono::steady_clock::now();
    ZT_REQUIRE(ctx.op(desc, operands).ok());
    ZT_REQUIRE(ctx.synchronize().ok());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    if (ms < best_ms) best_ms = ms;
  }

  const double read_bytes = static_cast<double>(elements);
  const double write_bytes = static_cast<double>(elements) * 2.0;
  const double gb = (read_bytes + write_bytes) / 1e9;
  std::printf("    [decode] %lld x %lld int8 -> bf16, best of %d: %.3f ms, %.0f GB/s of %.2f GB moved\n",
              static_cast<long long>(rows), static_cast<long long>(cols), iterations, best_ms, gb / (best_ms / 1000.0), gb);
}

}  // namespace

ZT_TEST(hip_decode_bench, what_a_blocks_decode_costs_when_nothing_else_runs) {
  if (std::getenv("ZETHUS_DECODE_BENCH") == nullptr) {
    ZT_SKIP("ZETHUS_DECODE_BENCH is not set: this is a benchmark, not a test");
  }
  zethus::Result<Plugin> plugin = Plugin::load(zethus::host::plugin_path(plugin_dir(), "hip"));
  if (!plugin) ZT_SKIP(std::string("the hip plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  // The block the bank streams: ~443 MB of int8, i.e. 443e6 elements. Two shapes of the same total, because a decode
  // that is traffic-bound pays the same and a decode that is not shows it here: one wide call, and the row chunks a
  // layer would take.
  measure(ctx, 443272, 1000, 20);   // 443.3 M elements in one call: 443 MB in, 886 MB out
  measure(ctx, 4329, 102400, 20);   // the same total in 4,329 rows of 102,400 columns (a wide matrix row)
}
