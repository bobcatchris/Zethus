// Q4_K_GEMV (ABI 1.24) on the card, held to the host reference: one output row per dot of a dense
// vector with a Q4_K weight row whose 144-byte blocks stay in VRAM.
//
// This is the op Prompt+ (qwen9b) runs each token through: the packed blocks of a GGUF Q4_K_M
// checkpoint are uploaded once and dequantized on the fly inside the dot, so the dense bf16 weight
// cache never exists on the host. The host reference (backends/common's run_q4_k_gemv, which decodes
// with formats/gguf's dequantizer) is the definition the ABI holds every backend to.
//
// The two do NOT agree bit for bit by design: the host sums in double and the card accumulates in
// float32, so the check is a relative bound on the difference, loose enough for an accumulation
// order and tight enough that reading the wrong nibbles cannot pass.
//
// What is run: the same blocks and vector through both paths at block, layer and Prompt+ shapes;
// the BF16 result the card does not carry, refused as Unsupported at op_check; the block stride at
// an odd offset with guard bytes around the result; and what one GEMV costs at the widths qwen9b
// asks for, printed so the enhance path has a number to compare against.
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
#include "zethus/backend/host_ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/gguf.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kBlockBytes = 144;  // 2+2 fp16, 12 packed scale/min bytes, 128 nibbles
constexpr std::uint64_t kBlockElements = 256;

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
  Device() : plugin(load_plugin("hip")), ctx(make_context(plugin)) {}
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

host::Buffer empty_buffer_guarded(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, std::span<const std::byte> bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, bytes));
}

void upload_floats(const host::Buffer& buffer, std::uint64_t offset, std::span<const float> values) {
  const std::byte* bytes = reinterpret_cast<const std::byte*>(values.data());
  upload_bytes(buffer, offset, std::span<const std::byte>(bytes, values.size() * sizeof(float)));
}

zethus_op_desc gemv_desc(std::int64_t rows, std::int64_t cols, DType to, std::int32_t kind = ZETHUS_OP_Q4_K_GEMV) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = rows;
  d.cols = cols;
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
};

// Blocks whose scales, mins and nibbles all vary, so a kernel that reads the wrong byte of a block
// cannot be rescued by a zero elsewhere in the row.
std::vector<std::byte> make_blocks(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  std::vector<std::byte> blocks(static_cast<std::size_t>(rows * (cols / kBlockElements) * kBlockBytes));
  XorShift rng{seed | 1u};
  auto* raw = reinterpret_cast<std::uint8_t*>(blocks.data());
  const std::int64_t count = rows * (cols / kBlockElements);
  for (std::int64_t i = 0; i < count; ++i) {
    std::uint8_t* block = raw + static_cast<std::size_t>(i * kBlockBytes);
    const std::uint16_t d = f32_to_f16(0.013f + 0.002f * static_cast<float>(i % 17));
    const std::uint16_t mn = f32_to_f16(0.004f + 0.001f * static_cast<float>(i % 11));
    block[0] = static_cast<std::uint8_t>(d & 0xff);
    block[1] = static_cast<std::uint8_t>(d >> 8);
    block[2] = static_cast<std::uint8_t>(mn & 0xff);
    block[3] = static_cast<std::uint8_t>(mn >> 8);
    for (int k = 4; k < 16; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
    for (int k = 16; k < 144; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
  }
  return blocks;
}

std::vector<float> make_vector(std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed | 1u};
  std::vector<float> x(static_cast<std::size_t>(cols));
  for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 500.0f;  // [-2, 2]
  return x;
}

// The ABI's definition: backends/common's host reference op over the same bytes.
std::vector<float> host_result(const std::vector<std::byte>& blocks, const std::vector<float>& x, std::int64_t rows,
                               std::int64_t cols) {
  std::vector<float> out(static_cast<std::size_t>(rows), -1.0e9f);
  const zethus_op_desc d = gemv_desc(rows, cols, DType::F32);
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  backend::OpOperands operands;
  operands.count = 3;
  operands.ptr[0] = const_cast<std::byte*>(blocks.data());
  operands.ptr[1] = const_cast<float*>(x.data());
  operands.ptr[2] = out.data();
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
  return out;
}

std::vector<float> run_card(std::int64_t rows, std::int64_t cols, const std::vector<std::byte>& blocks,
                            const std::vector<float>& x, std::uint64_t at_blocks = 0, std::uint64_t at_out = 0,
                            std::int32_t kind = ZETHUS_OP_Q4_K_GEMV) {
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(rows) * 4;
  const std::uint64_t x_bytes = static_cast<std::uint64_t>(x.size()) * sizeof(float);
  // The blocks sit where the caller asked (they are bytes, so any offset is legal); the F32 vector
  // behind them must land on a 4-byte boundary for the ABI's operand rule.
  const std::uint64_t at_x = ((kGuard + at_blocks + blocks.size() + 3) / 4) * 4;
  host::Buffer src = empty_buffer_guarded(at_x + x_bytes + 2 * kGuard);
  host::Buffer dst = empty_buffer_guarded(out_bytes + at_out + 2 * kGuard);
  // The guard fill lives to the end of the function: an upload may stage the host pointer and copy
  // it later, so a temporary that dies here hands the device whatever the allocator reused.
  const std::vector<std::byte> src_fill(at_x + x_bytes + 2 * kGuard, std::byte{0xC3});
  const std::vector<std::byte> dst_fill(out_bytes + at_out + 2 * kGuard, std::byte{0xC3});
  upload_bytes(src, 0, src_fill);
  upload_bytes(dst, 0, dst_fill);
  upload_bytes(src, kGuard + at_blocks, blocks);
  upload_floats(src, at_x, x);
  ZT_REQUIRE_OK(device().ctx.synchronize());  // the operands are staged before the op is queued
  const BufferRef operands[] = {
      {&src, kGuard + at_blocks},
      {&src, at_x},
      {&dst, kGuard + at_out},
  };
  ZT_REQUIRE_OK(device().ctx.op(gemv_desc(rows, cols, DType::F32, kind), operands));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  std::vector<std::byte> all(static_cast<std::size_t>(out_bytes + at_out + 2 * kGuard));
  ZT_REQUIRE_OK(device().ctx.download(dst, 0, std::span<std::byte>(all)));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at_out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i)
    touched += all[static_cast<std::size_t>(kGuard + at_out + out_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  std::vector<float> out(static_cast<std::size_t>(rows));
  std::memcpy(out.data(), all.data() + kGuard + at_out, out_bytes);
  return out;
}

// Reports the worst relative miss, so a failure names the shape and the size of the error.
double worst_relative_miss(const std::vector<float>& got, const std::vector<float>& want, std::int64_t rows,
                           std::size_t& first_bad) {
  double worst = 0.0;
  first_bad = static_cast<std::size_t>(-1);
  for (std::int64_t r = 0; r < rows; ++r) {
    const float g = got[static_cast<std::size_t>(r)];
    const float w = want[static_cast<std::size_t>(r)];
    const double scale = std::max<double>(1.0, std::abs(static_cast<double>(w)));
    const double rel = std::abs(static_cast<double>(g) - static_cast<double>(w)) / scale;
    if (rel > worst) {
      worst = rel;
      first_bad = static_cast<std::size_t>(r);
    }
  }
  return worst;
}

}  // namespace

ZT_TEST(hip_q4_k_gemv, the_card_matches_the_host_reference) {
  // cols >= 512 is what makes a multi-block row: a kernel that walks the nibbles with the wrong
  // stride inside a 144-byte block still passes at one block per row and fails here.
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 256}, {1, 512}, {3, 1024}, {7, 2048}, {64, 4096}, {2048, 256}, {1024, 2048}};
  std::uint32_t seed = 7000;
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed);
    const std::vector<float> x = make_vector(shape.cols, seed * 31u + 7u);
    const std::vector<float> want = host_result(blocks, x, shape.rows, shape.cols);
    const std::vector<float> got = run_card(shape.rows, shape.cols, blocks, x);
    std::size_t first_bad = 0;
    const double worst = worst_relative_miss(got, want, shape.rows, first_bad);
    std::printf("    [hip_q4_k_gemv] rows=%lld cols=%lld: worst relative miss %.3e at row %zu\n",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), worst, first_bad);
    ZT_CHECK(worst < 5.0e-4);  // float32 accumulation against the host's double, not a licence to read other bytes
  }
}

ZT_TEST(hip_q4_k_gemv, the_split_form_matches_the_host_reference) {
  // The warp-per-four-rows split kernel against the same host reference: partial last quads
  // (rows % 4 = 1, 2, 3), a multi-wave row (48 blocks), and an odd block offset that forces the
  // byte-copy staging path the aligned dword path must not silently replace.
  const struct { std::int64_t rows, cols; } shapes[] = {
      {1, 256}, {3, 1024}, {6, 2048}, {7, 4096}, {33, 12288}, {64, 4096}, {2048, 256}};
  std::uint32_t seed = 6600;
  for (const auto& shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed);
    std::vector<float> x(static_cast<std::size_t>(shape.cols));
    XorShift rng{seed * 31u | 1u};
    for (auto& v : x) v = (static_cast<float>(rng.next() % 2001u) - 1000.0f) / 1000.0f;
    const std::vector<float> want = host_result(blocks, x, shape.rows, shape.cols);
    const std::vector<float> got = run_card(shape.rows, shape.cols, blocks, x, 0, 0, ZETHUS_OP_Q4_K_GEMV_SPLIT);
    std::size_t first_bad = 0;
    const double worst = worst_relative_miss(got, want, shape.rows, first_bad);
    std::printf("    [hip_q4_k_gemv] split rows=%lld cols=%lld: worst relative miss %.3e\n",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), worst);
    ZT_CHECK(worst < 2.0e-3);
  }
  {  // odd byte offset: the dword staging path must fall back, not read across the boundary
    const std::vector<std::byte> blocks = make_blocks(9, 4096, 424242u);
    std::vector<float> x(4096, 0.25f);
    const std::vector<float> want = host_result(blocks, x, 9, 4096);
    const std::vector<float> got = run_card(9, 4096, blocks, x, 1, 0, ZETHUS_OP_Q4_K_GEMV_SPLIT);
    std::size_t first_bad = 0;
    ZT_CHECK(worst_relative_miss(got, want, 9, first_bad) < 2.0e-3);
  }
}

ZT_TEST(hip_q4_k_gemv, a_unit_vector_selects_the_column) {
  // x = e_c makes the row's single output the weight of column c, so a wrong nibble-to-column
  // mapping shows up as the column it landed in rather than as a small numeric drift.
  const std::int64_t rows = 2, cols = 512;
  const std::vector<std::byte> blocks = make_blocks(rows, cols, 515);
  const std::int64_t checked[] = {0, 1, 31, 32, 63, 64, 96, 127, 128, 255, 256, 383, 384, 511};
  for (const std::int64_t c : checked) {
    std::vector<float> x(static_cast<std::size_t>(cols), 0.0f);
    x[static_cast<std::size_t>(c)] = 1.0f;
    const std::vector<float> want = host_result(blocks, x, rows, cols);
    const std::vector<float> got = run_card(rows, cols, blocks, x);
    for (std::int64_t r = 0; r < rows; ++r) {
      const double w = want[static_cast<std::size_t>(r)];
      const double g = got[static_cast<std::size_t>(r)];
      if (std::abs(g - w) > 1.0e-6 * (1.0 + std::abs(w))) {
        std::printf("    [hip_q4_k_gemv] column %lld, row %lld: card %.6f, host reference %.6f\n",
                    static_cast<long long>(c), static_cast<long long>(r), g, w);
      }
      ZT_CHECK(std::abs(g - w) <= 1.0e-6 * (1.0 + std::abs(w)));
    }
  }
}


ZT_TEST(hip_q4_k_gemv, odd_block_offset_and_guards) {
  // The blocks are bytes, so an odd offset is legal; the F32 operands must sit on a 4-byte boundary
  // (the ABI's operand rule), so the result carries a whole-number offset with guard bytes around it.
  const std::vector<std::byte> blocks = make_blocks(5, 1024, 4243);
  const std::vector<float> x = make_vector(1024, 991u);
  const std::vector<float> want = host_result(blocks, x, 5, 1024);
  const std::vector<float> got = run_card(5, 1024, blocks, x, /*at_blocks=*/1, /*at_out=*/4);
  std::size_t first_bad = 0;
  const double worst = worst_relative_miss(got, want, 5, first_bad);
  std::printf("    [hip_q4_k_gemv] odd offsets: worst relative miss %.3e at row %zu (got %.4f, host %.4f)\n", worst,
              first_bad, got[first_bad], want[first_bad]);
  ZT_CHECK(worst < 5.0e-4);
}

ZT_TEST(hip_q4_k_gemv, the_bf16_result_is_unsupported_on_the_card) {
  // The ABI admits F32 and BF16; the card carries one kernel, named for F32, so it declines BF16.
  ZT_CHECK_ERR(device().plugin.op_check(gemv_desc(2, 256, DType::BF16)), Errc::Unsupported);
  ZT_CHECK_OK(device().plugin.op_check(gemv_desc(2, 256, DType::F32)));
}

ZT_TEST(hip_q4_k_gemv, what_a_prompt_plus_layer_costs) {
  // 2048 rows of 2048 columns is the shape of a qwen9b attention projection; the numbers here are
  // what one token's matvec costs once the blocks are already in VRAM.
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{2048, 2048}, {6144, 2048}, {2048, 6144}};
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, 99);
    const std::vector<float> x = make_vector(shape.cols, 1234u);
    host::Buffer src = empty_buffer_guarded(blocks.size() + x.size() * sizeof(float) + 128);
    host::Buffer dst = empty_buffer_guarded(static_cast<std::uint64_t>(shape.rows) * 4);
    upload_bytes(src, 0, blocks);
    upload_floats(src, blocks.size(), x);
    const BufferRef operands[] = {{&src, 0}, {&src, blocks.size()}, {&dst, 0}};
    const zethus_op_desc d = gemv_desc(shape.rows, shape.cols, DType::F32);
    constexpr int kWarmup = 3;
    constexpr int kRuns = 20;
    for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    const double macs = static_cast<double>(shape.rows) * shape.cols;
    std::printf("    [hip_q4_k_gemv] %lld x %lld: %.3f ms a matvec, %.1f GMAC/s (%.1f MB of blocks read)\n",
                static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), seconds * 1e3, macs / seconds / 1e9,
                static_cast<double>(blocks.size()) / 1e6);
    ZT_CHECK(seconds < 0.1);  // a CPU scalar path is hundreds of ms here; the card must not be that slow
  }
}
