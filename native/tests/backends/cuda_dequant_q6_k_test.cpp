// CUDA port of hip_dequant_q6_k_test.cpp: the same cases, held to the same definitions, against the CUDA plugin. The test drives the plugin through the
// C ABI only (no vendor library, no plugin internals), so what changed from the HIP file is the plugin it loads and the names; nothing was
// loosened (one range-for takes its element by reference, so the file builds under GCC 13 -Werror). A failure here is the CUDA kernel or its
// launch, not the case.
//
// DEQUANT_Q6_K (ABI 1.15) on the card, held to the host reference bit for bit, and timed at the shapes an LTX block streams.
//
// The operation decodes the 210-byte Q6_K blocks of a GGUF weight into the dense bf16 (or float32) matrix the GEMMs read,
// on the device, so the blocks cross PCIe and sit in VRAM at 210 bytes per 256 weights instead of the dense weight's 512.
// The host reference (formats/gguf's dequantizer, run through the host op) is the definition the ABI holds every backend
// to, so the card must return its bytes exactly: the product (d * sc) * (q - 32) in float32, one rounding to the output
// type, no fused multiply-add.
//
// What is run: deterministic pseudo-random blocks at block, layer and LTX-layer shapes, for both result types the card
// carries; tensors at odd offsets with guard bytes around the result; the F16 result the card does not carry, refused as
// Unsupported at op_check; and the cost of decoding one LTX transformer layer's width at both stage widths, printed as
// the bytes moved per second (blocks in, dense out).
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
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
#include "zethus/formats/gguf.hpp"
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

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, std::span<const std::byte> bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, bytes));
}

std::vector<std::byte> download_bytes(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<std::byte> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::span<std::byte>(out)));
  return out;
}

zethus_op_desc q6k_desc(std::int64_t rows, std::int64_t cols, DType to) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_DEQUANT_Q6_K;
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

std::vector<std::byte> make_blocks(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  std::vector<std::byte> blocks(static_cast<std::size_t>(rows * (cols / 256) * 210));
  XorShift rng{seed};
  auto* raw = reinterpret_cast<std::uint8_t*>(blocks.data());
  for (std::int64_t i = 0; i < rows * (cols / 256); ++i) {
    std::uint8_t* block = raw + i * 210;
    for (int k = 0; k < 192; ++k) block[k] = static_cast<std::uint8_t>(rng.next());
    for (int k = 0; k < 16; ++k) block[192 + k] = static_cast<std::uint8_t>(static_cast<std::int8_t>((k * 5 - 37 + i) % 61 - 30));
    const std::uint16_t d = f32_to_f16(0.05f + 0.01f * static_cast<float>(i % 13));
    block[208] = static_cast<std::uint8_t>(d & 0xff);
    block[209] = static_cast<std::uint8_t>(d >> 8);
  }
  return blocks;
}

// The host reference's bytes for the same blocks.
std::vector<std::byte> host_result(const std::vector<std::byte>& blocks, std::int64_t rows, std::int64_t cols, DType to) {
  const std::size_t elements = static_cast<std::size_t>(rows * cols);
  if (to == DType::F32) {
    std::vector<float> out(elements);
    ZT_REQUIRE_OK(dequantize_q6_k(blocks, std::span<float>(out)));
    std::vector<std::byte> bytes(elements * 4);
    std::memcpy(bytes.data(), out.data(), bytes.size());
    return bytes;
  }
  std::vector<std::uint16_t> out(elements);
  ZT_REQUIRE_OK(dequantize_q6_k_bf16(blocks, std::span<std::uint16_t>(out)));
  std::vector<std::byte> bytes(elements * 2);
  std::memcpy(bytes.data(), out.data(), bytes.size());
  return bytes;
}

std::vector<std::byte> run_card(std::int64_t rows, std::int64_t cols, DType to, const std::vector<std::byte>& blocks,
                                std::uint64_t at_blocks = 0, std::uint64_t at_out = 0) {
  constexpr std::uint64_t kGuard = 64;
  const std::uint64_t out_bytes = static_cast<std::uint64_t>(rows * cols) * (to == DType::F32 ? 4 : 2);
  host::Buffer src = empty_buffer(blocks.size() + at_blocks + 2 * kGuard);
  host::Buffer dst = empty_buffer(out_bytes + at_out + 2 * kGuard);
  upload_bytes(src, 0, std::vector<std::byte>(blocks.size() + at_blocks + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(dst, 0, std::vector<std::byte>(out_bytes + at_out + 2 * kGuard, std::byte{0xC3}));
  upload_bytes(src, kGuard + at_blocks, blocks);
  const BufferRef operands[] = {{&src, kGuard + at_blocks}, {&dst, kGuard + at_out}};
  ZT_REQUIRE_OK(device().ctx.op(q6k_desc(rows, cols, to), operands));
  const std::vector<std::byte> all = download_bytes(dst, 0, static_cast<std::size_t>(out_bytes + at_out + 2 * kGuard));
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at_out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[static_cast<std::size_t>(kGuard + at_out + out_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  ZT_CHECK_EQ(touched, 0u);
  return std::vector<std::byte>(all.begin() + static_cast<std::ptrdiff_t>(kGuard + at_out),
                                all.begin() + static_cast<std::ptrdiff_t>(kGuard + at_out + out_bytes));
}

}  // namespace

ZT_TEST(cuda_dequant_q6_k, the_card_matches_the_host_reference_to_the_bit) {
  const struct {
    std::int64_t rows, cols;
  } shapes[] = {{1, 256}, {3, 512}, {7, 1024}, {5, 4096}, {64, 4096}, {4096, 256}};
  std::uint32_t seed = 4000;
  for (const auto shape : shapes) {
    const std::vector<std::byte> blocks = make_blocks(shape.rows, shape.cols, ++seed);
    for (const DType to : {DType::F32, DType::BF16}) {
      const std::vector<std::byte> got = run_card(shape.rows, shape.cols, to, blocks);
      const std::vector<std::byte> want = host_result(blocks, shape.rows, shape.cols, to);
      std::size_t first = 0;
      while (first < want.size() && got[first] == want[first]) ++first;
      if (first < want.size()) {
        std::printf("    [cuda_dequant_q6_k] rows=%lld cols=%lld dtype=%s: first differing byte at %zu of %zu\n",
                    static_cast<long long>(shape.rows), static_cast<long long>(shape.cols), dtype_name(to), first, want.size());
      }
      ZT_CHECK_EQ(first, want.size());
    }
  }
}

ZT_TEST(cuda_dequant_q6_k, odd_offsets_and_guards) {
  const std::vector<std::byte> blocks = make_blocks(4, 512, 4242);
  const std::vector<std::byte> got = run_card(4, 512, DType::BF16, blocks, /*at_blocks=*/1, /*at_out=*/2);
  const std::vector<std::byte> want = host_result(blocks, 4, 512, DType::BF16);
  ZT_CHECK(got == want);
}

ZT_TEST(cuda_dequant_q6_k, the_f16_result_is_unsupported_on_the_card) {
  // The ABI lets a backend decline a type its kernels do not carry; the card carries F32 and BF16.
  const auto answer = device().plugin.op_check(q6k_desc(2, 256, DType::F16));
  ZT_CHECK_ERR(answer, Errc::Unsupported);
  ZT_CHECK_OK(device().plugin.op_check(q6k_desc(2, 256, DType::BF16)));
}

ZT_TEST(cuda_dequant_q6_k, what_decoding_an_ltx_layer_costs) {
  // One wide LTX layer (4096 x 16384) and one block's worth of narrower layers (4096 x 4096), bf16 out:
  // the bytes moved are the Q6_K blocks in and the dense matrix out.
  for (const auto& shape : {std::pair<std::int64_t, std::int64_t>{4096, 4096}, {4096, 16384}}) {
    const std::vector<std::byte> blocks = make_blocks(shape.first, shape.second, 99);
    host::Buffer src = empty_buffer(blocks.size());
    host::Buffer dst = empty_buffer(static_cast<std::uint64_t>(shape.first * shape.second) * 2);
    upload_bytes(src, 0, blocks);
    const BufferRef operands[] = {{&src, 0}, {&dst, 0}};
    const zethus_op_desc d = q6k_desc(shape.first, shape.second, DType::BF16);
    constexpr int kWarmup = 3;
    constexpr int kRuns = 20;
    for (int i = 0; i < kWarmup; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ZT_REQUIRE_OK(device().ctx.op(d, operands));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns;
    const double moved = static_cast<double>(blocks.size()) + static_cast<double>(shape.first * shape.second) * 2.0;
    const double gbps = moved / seconds / 1e9;
    std::printf("    [cuda_dequant_q6_k] %lld x %lld bf16: %.3f ms a decode, %.1f GB/s (blocks in + dense out)\n",
                static_cast<long long>(shape.first), static_cast<long long>(shape.second), seconds * 1e3, gbps);
    ZT_CHECK(gbps > 50.0);  // a sanity floor, not the qualification number
  }
}
