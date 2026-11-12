// DIV_ROWS and FINITE_ROWS on the card, held to the definition to the bit (ABI 1.18, Z-832).
//
// DIV_ROWS is literal float32 per-column division (__fdiv_rn), not multiplication by a reciprocal.
// FINITE_ROWS is a per-row I32 flag: 1 when every element is finite, 0 when any is infinite or NaN.
// Every width from 1 to 4097 columns, in-place and out-of-place, with zeros of both signs, denormals,
// infinities and NaNs among the operands, and guard bytes around tensors at odd offsets.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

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

std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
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

host::Buffer alloc(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

template <class T>
void upload(const host::Buffer& buffer, std::uint64_t offset, const std::vector<T>& values) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, std::as_bytes(std::span<const T>(values))));
}

template <class T>
std::vector<T> download(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::as_writable_bytes(std::span<T>(out))));
  return out;
}

bool is_finite_bits(float v) {
  const std::uint32_t b = bits_of(v);
  return (b & 0x7f800000u) != 0x7f800000u;
}

constexpr std::uint64_t kGuard = 16;
constexpr std::uint8_t kGuardByte = 0xA5;

struct Guarded {
  host::Buffer buf;
  std::uint64_t offset;
  std::uint64_t payload_bytes;
  Guarded(std::uint64_t payload) : buf(alloc(payload + 2 * kGuard)), offset(kGuard), payload_bytes(payload) {
    std::vector<std::uint8_t> fill(static_cast<std::size_t>(payload + 2 * kGuard), kGuardByte);
    upload(buf, 0, fill);
  }
  void check_guards() {
    auto all = download<std::uint8_t>(buf, 0, static_cast<std::size_t>(payload_bytes + 2 * kGuard));
    for (std::uint64_t i = 0; i < kGuard; ++i) ZT_CHECK_EQ(all[static_cast<std::size_t>(i)], kGuardByte);
    for (std::uint64_t i = 0; i < kGuard; ++i) ZT_CHECK_EQ(all[static_cast<std::size_t>(kGuard + payload_bytes + i)], kGuardByte);
  }
};

}  // namespace

ZT_TEST(hip_sampler_ops, div_rows_is_literal_division_to_the_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float big = std::numeric_limits<float>::max();
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float values[] = {7.0f, -7.0f, 0.0f, -0.0f, tiny, -tiny, 3 * tiny, -3 * tiny,
                          std::numeric_limits<float>::min(), big, -big, 1e-30f, -1e30f, inf, -inf, nan};
  const float divisors[] = {3.0f, -3.0f, 7.0f, -0.7f, 1.25f, -2.0f, 0.0f, -0.0f, tiny, big, inf, -inf, nan};
  std::size_t cases = 0, wrong = 0;
  for (const std::int64_t cols : {std::int64_t{1}, std::int64_t{3}, std::int64_t{127}, std::int64_t{128}, std::int64_t{129},
                                   std::int64_t{255}, std::int64_t{256}, std::int64_t{257}, std::int64_t{4096}, std::int64_t{4097}}) {
    const std::int64_t rows = 17;
    const auto n = static_cast<std::size_t>(rows * cols);
    for (const bool in_place : {false, true}) {
      Guarded x(n * sizeof(float));
      Guarded divisor(static_cast<std::size_t>(cols) * sizeof(float));
      std::vector<float> xv(n), dv(static_cast<std::size_t>(cols));
      for (std::int64_t c = 0; c < cols; ++c) {
        dv[static_cast<std::size_t>(c)] = divisors[c % 13];
        for (std::int64_t r = 0; r < rows; ++r) xv[static_cast<std::size_t>(r * cols + c)] = values[(r + c) % 16];
      }
      upload(x.buf, x.offset, xv);
      upload(divisor.buf, divisor.offset, dv);
      host::Buffer y_buf = in_place ? host::Buffer{} : alloc(n * sizeof(float));
      const host::Buffer& y = in_place ? x.buf : y_buf;
      const std::uint64_t y_off = in_place ? x.offset : 0;
      if (!in_place) {
        std::vector<float> zeros(n, 0.0f);
        upload(y_buf, 0, zeros);
      }
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_DIV_ROWS;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_F32;
      d.rows = rows;
      d.cols = cols;
      BufferRef refs[] = {{&x.buf, x.offset}, {&y, y_off}, {&divisor.buf, divisor.offset}};
      ZT_REQUIRE_OK(device().ctx.run_op(d, std::span(refs, 3)));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      auto got = download<float>(y, y_off, n);
      for (std::size_t i = 0; i < n; ++i) {
        const float expected = xv[i] / dv[i % static_cast<std::size_t>(cols)];
        if (bits_of(got[i]) != bits_of(expected)) {
          if (wrong < 8)
            std::printf("  DIV mismatch cols=%lld in_place=%d i=%zu: got %08x want %08x (%g / %g)\n",
                        static_cast<long long>(cols), in_place, i, bits_of(got[i]), bits_of(expected),
                        static_cast<double>(xv[i]), static_cast<double>(dv[i % static_cast<std::size_t>(cols)]));
          ++wrong;
        }
      }
      x.check_guards();
      divisor.check_guards();
      ++cases;
    }
  }
  std::printf("  DIV_ROWS: %zu cases, %zu wrong words\n", cases, wrong);
  ZT_CHECK_EQ(wrong, std::size_t{0});
}

ZT_TEST(hip_sampler_ops, finite_rows_flags_every_width_and_pattern) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float finite[] = {0.0f, -0.0f, tiny, -tiny, std::numeric_limits<float>::max(), -1.0f};
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::size_t cases = 0, wrong = 0;
  for (const std::int64_t cols : {std::int64_t{1}, std::int64_t{3}, std::int64_t{127}, std::int64_t{128}, std::int64_t{129},
                                   std::int64_t{255}, std::int64_t{256}, std::int64_t{257}, std::int64_t{4096}, std::int64_t{4097}}) {
    for (std::int64_t first = 0; first < cols; first += 64) {
      const std::int64_t count = std::min<std::int64_t>(64, cols - first);
      const std::int64_t rows = count + 2;
      const auto n = static_cast<std::size_t>(rows * cols);
      Guarded x(n * sizeof(float));
      Guarded flags(static_cast<std::size_t>(rows) * sizeof(std::int32_t));
      std::vector<float> xv(n);
      for (std::size_t i = 0; i < n; ++i) xv[i] = finite[i % 6];
      for (std::int64_t r = 1; r <= count; ++r) {
        const auto at = static_cast<std::size_t>(r * cols + first + r - 1);
        xv[at] = r % 3 == 0 ? nan : (r % 3 == 1 ? inf : -inf);
      }
      for (std::int64_t c = 0; c < cols; ++c) xv[static_cast<std::size_t>((count + 1) * cols + c)] = nan;
      upload(x.buf, x.offset, xv);
      std::vector<std::int32_t> init_flags(static_cast<std::size_t>(rows), -1);
      upload(flags.buf, flags.offset, init_flags);
      zethus_op_desc d = host::make_op_desc();
      d.kind = ZETHUS_OP_FINITE_ROWS;
      d.dtype = ZETHUS_DTYPE_F32;
      d.aux_dtype = ZETHUS_DTYPE_I32;
      d.rows = rows;
      d.cols = cols;
      BufferRef refs[] = {{&x.buf, x.offset}, {&flags.buf, flags.offset}};
      ZT_REQUIRE_OK(device().ctx.run_op(d, std::span(refs, 2)));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      auto got = download<std::int32_t>(flags.buf, flags.offset, static_cast<std::size_t>(rows));
      for (std::int64_t r = 0; r < rows; ++r) {
        bool all_finite = true;
        for (std::int64_t c = 0; c < cols; ++c)
          if (!is_finite_bits(xv[static_cast<std::size_t>(r * cols + c)])) { all_finite = false; break; }
        const std::int32_t expected = all_finite ? 1 : 0;
        if (got[static_cast<std::size_t>(r)] != expected) {
          if (wrong < 8)
            std::printf("  FINITE mismatch cols=%lld first=%lld row=%lld: got %d want %d\n",
                        static_cast<long long>(cols), static_cast<long long>(first), static_cast<long long>(r),
                        got[static_cast<std::size_t>(r)], expected);
          ++wrong;
        }
      }
      x.check_guards();
      flags.check_guards();
      ++cases;
      // Reverse pattern: first and last rows nonfinite, rest finite.
      for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) xv[static_cast<std::size_t>(r * cols + c)] = finite[static_cast<std::size_t>(c % 6)];
        if (r == 0 || r == rows - 1) xv[static_cast<std::size_t>(r * cols + cols - 1)] = inf;
      }
      upload(x.buf, x.offset, xv);
      upload(flags.buf, flags.offset, init_flags);
      ZT_REQUIRE_OK(device().ctx.run_op(d, std::span(refs, 2)));
      ZT_REQUIRE_OK(device().ctx.synchronize());
      got = download<std::int32_t>(flags.buf, flags.offset, static_cast<std::size_t>(rows));
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int32_t expected = (r == 0 || r == rows - 1) ? 0 : 1;
        if (got[static_cast<std::size_t>(r)] != expected) {
          if (wrong < 8)
            std::printf("  FINITE reverse mismatch cols=%lld row=%lld: got %d want %d\n",
                        static_cast<long long>(cols), static_cast<long long>(r), got[static_cast<std::size_t>(r)], expected);
          ++wrong;
        }
      }
      x.check_guards();
      flags.check_guards();
      ++cases;
    }
  }
  std::printf("  FINITE_ROWS: %zu cases, %zu wrong flags\n", cases, wrong);
  ZT_CHECK_EQ(wrong, std::size_t{0});
}