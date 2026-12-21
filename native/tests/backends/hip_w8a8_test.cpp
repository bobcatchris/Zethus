// ROTATE_QUANT_INT8 and DEQUANT_ACC (ABI 1.9) on the card, and the int8 product between them: the device half of FastH3 Omni's W8A8 linear layer
// (Z-148). The host half is w8a8_ops_test; this one holds the plugin's kernels to the host reference and to what the engine's own kernels
// returned (native/tests/data/h3_w8a8_golden.safetensors, and, when the probe has written it, Temp/golden/h3_w8a8_big.safetensors, 2048 rows
// at each of the three widths), and prints what each costs at the packed length of the baseline job (20,904 rows).
//
// What is held:
//   * the device rotation-and-quantization is the host reference to the bit (every scale and every int8 value), at the three widths FastH3
//     uses and at others, and for rows whose addresses are not 16-byte aligned;
//   * against the engine's own kernel the scales agree on every row, and the int8 values on all but about one in ten thousand: the
//     differences are all at exact rounding ties (a rotated value that is exactly (2k + 1) / 254 of the row's maximum, for instance half of
//     it, so that value * 127 / amax is k + 0.5 exactly), where which side the float32 product falls on is the engine's own arithmetic;
//     the reference and the device agree with each other there and differ from the engine by one int8 step at those elements;
//   * the epilogue is the host reference to the bit and, after an int8 product of rocBLAS or hipBLAS (exact int32 sums), the engine's
//     Argon output to the bit.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. ZETHUS_W8A8_ROWS sets the timing length (default 20904).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/safetensors.hpp"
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

std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

class Xorshift {
 public:
  explicit Xorshift(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  float normal() {
    const double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
  float unit() { return static_cast<float>(static_cast<double>(next() >> 11) / 4503599627370496.0 - 1.0); }

 private:
  std::uint64_t state_;
};

// A safetensors file of goldens, by name.
class Golden {
 public:
  explicit Golden(const fs::path& path) {
    Result<SafetensorsFile> file = SafetensorsFile::open(path);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
  }
  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }
  template <class T>
  std::vector<T> read(const std::string& name, DType want, std::vector<std::int64_t>* shape = nullptr) const {
    const TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    if (info->dtype != want) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' has another type than the test reads");
    Result<std::span<const std::byte>> data = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(data);
    std::vector<T> out(static_cast<std::size_t>(info->element_count));
    ZT_REQUIRE_EQ(data.value().size(), out.size() * sizeof(T));
    std::memcpy(out.data(), data.value().data(), data.value().size());
    if (shape != nullptr) {
      const std::span<const std::uint64_t> dims = info->shape();
      shape->assign(dims.begin(), dims.end());
    }
    return out;
  }

 private:
  std::optional<SafetensorsFile> file_;
};

fs::path repo_file(const char* a, const char* b = nullptr, const char* c = nullptr) {
  fs::path p = fs::path(ZETHUS_REPO_ROOT_DIR) / a;
  if (b != nullptr) p /= b;
  if (c != nullptr) p /= c;
  return p;
}

// One context for the whole file: creating one loads every code object.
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

template <class T>
host::Buffer to_device(const std::vector<T>& values) {
  Result<host::Buffer> b = device().ctx.allocate(values.size() * sizeof(T));
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(device().ctx.upload(b.value(), 0, std::as_bytes(std::span<const T>(values))));
  return std::move(b).value();
}

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

template <class T>
std::vector<T> from_device(const host::Buffer& buffer, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, 0, std::as_writable_bytes(std::span<T>(out))));
  return out;
}

zethus_op_desc rotate_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_ROTATE_QUANT_INT8;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  d.scalar = 256.0;
  return d;
}

zethus_op_desc acc_desc(std::int64_t rows, std::int64_t cols, zethus_dtype out) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_DEQUANT_ACC;
  d.dtype = out;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
  return d;
}

struct Quantized {
  std::vector<std::int8_t> q;
  std::vector<float> scale;
};

Quantized device_rotate(const std::vector<std::uint16_t>& x, std::int64_t rows, std::int64_t cols, double scalar = 256.0) {
  host::Buffer bx = to_device(x);
  host::Buffer bq = empty_buffer(static_cast<std::uint64_t>(rows * cols));
  host::Buffer bs = empty_buffer(static_cast<std::uint64_t>(rows) * 4);
  const BufferRef refs[] = {{&bx, 0}, {&bq, 0}, {&bs, 0}};
  zethus_op_desc desc = rotate_desc(rows, cols);
  desc.scalar = scalar;
  ZT_REQUIRE_OK(device().ctx.op(desc, refs));
  Quantized out;
  out.q = from_device<std::int8_t>(bq, static_cast<std::size_t>(rows * cols));
  out.scale = from_device<float>(bs, static_cast<std::size_t>(rows));
  return out;
}

Quantized host_rotate(const std::vector<std::uint16_t>& x, std::int64_t rows, std::int64_t cols, double scalar = 256.0) {
  Quantized out;
  out.q.assign(static_cast<std::size_t>(rows * cols), 0x55);
  out.scale.assign(static_cast<std::size_t>(rows), -1.0f);
  zethus_op_desc d = rotate_desc(rows, cols);
  d.scalar = scalar;
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  backend::OpOperands operands;
  operands.count = 3;
  operands.ptr[0] = const_cast<std::uint16_t*>(x.data());
  operands.ptr[1] = out.q.data();
  operands.ptr[2] = out.scale.data();
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
  return out;
}

struct Difference {
  std::size_t q_differ{0};
  std::size_t q_off_by_more{0};
  std::size_t scale_differ{0};
};

Difference compare(const Quantized& got, const Quantized& want, std::int64_t rows, std::int64_t cols) {
  Difference diff;
  for (std::int64_t r = 0; r < rows; ++r) {
    if (bits_of(got.scale[static_cast<std::size_t>(r)]) != bits_of(want.scale[static_cast<std::size_t>(r)])) ++diff.scale_differ;
    for (std::int64_t c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r * cols + c);
      const int delta = got.q[i] - want.q[i];
      if (delta != 0) ++diff.q_differ;
      if (std::abs(delta) > 1) ++diff.q_off_by_more;
    }
  }
  return diff;
}

constexpr std::int64_t kWidths[] = {5376, 7168, 14336};

// Activations the way a transformer's look: mostly unit normal, with a few channels far larger (the outliers the rotation exists to spread).
std::vector<std::uint16_t> activations(std::int64_t rows, std::int64_t cols, std::uint64_t seed) {
  Xorshift rng(seed);
  std::vector<std::uint16_t> x(static_cast<std::size_t>(rows * cols));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < cols; ++c) {
      float v = rng.normal();
      if (c % 509 == 7) v *= 40.0f;
      x[static_cast<std::size_t>(r * cols + c)] = f32_to_bf16(v);
    }
  }
  return x;
}

std::int64_t timing_rows() {
  const char* env = std::getenv("ZETHUS_W8A8_ROWS");
  return env != nullptr && *env != '\0' ? std::atoll(env) : 20904;
}

double seconds_per_call(int iterations, const std::function<void()>& call) {
  call();  // first call: code object load, allocation
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) call();
  ZT_REQUIRE_OK(device().ctx.synchronize());
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
}

}  // namespace

ZT_TEST(hip_w8a8, the_plugin_advertises_both_operations) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  ZT_CHECK_OK(plugin.op_check(rotate_desc(4, 5376)));
  ZT_CHECK_OK(plugin.op_check(acc_desc(4, 5376, ZETHUS_DTYPE_BF16)));
  ZT_CHECK_OK(plugin.op_check(acc_desc(4, 5376, ZETHUS_DTYPE_F32)));
  // beyond the largest row the kernels stage in local memory (16,384 columns), the plugin says Unsupported before any buffer exists
  ZT_CHECK_ERR_MSG(plugin.op_check(rotate_desc(4, 16640)), Errc::Unsupported, "ROTATE_QUANT_INT8");
}

ZT_TEST(hip_w8a8, the_device_quantizer_is_the_host_reference_on_activation_like_rows) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  for (const std::int64_t cols : {std::int64_t{256}, std::int64_t{512}, std::int64_t{5376}, std::int64_t{7168}, std::int64_t{14336}}) {
    const std::int64_t rows = cols <= 512 ? 64 : 257;  // an odd count: the grid has no neat edge
    const std::vector<std::uint16_t> x = activations(rows, cols, static_cast<std::uint64_t>(cols));
    const Quantized got = device_rotate(x, rows, cols);
    const Quantized want = host_rotate(x, rows, cols);
    const Difference diff = compare(got, want, rows, cols);
    std::printf("    [hip_w8a8] width %5lld: %zu of %lld q values and %zu of %lld scales differ from the host reference\n", static_cast<long long>(cols),
                diff.q_differ, static_cast<long long>(rows * cols), diff.scale_differ, static_cast<long long>(rows));
    ZT_CHECK_EQ(diff.scale_differ, 0u);
    ZT_CHECK_EQ(diff.q_differ, 0u);
  }
}

ZT_TEST(hip_w8a8, rows_that_are_not_aligned_take_the_scalar_paths) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The kernel loads sixteen bf16 as two 16-byte words and stores four int8 as one word when the addresses allow, and element by element when
  // they do not. A buffer offset of one element (2 bytes of x, 1 byte of q) takes the second route; the answer must be the same.
  const std::int64_t rows = 9, cols = 768;
  const std::vector<std::uint16_t> x = activations(rows, cols, 99);
  const Quantized want = host_rotate(x, rows, cols);

  std::vector<std::uint16_t> shifted(x.size() + 1, 0);
  std::copy(x.begin(), x.end(), shifted.begin() + 1);
  host::Buffer bx = to_device(shifted);
  host::Buffer bq = empty_buffer(static_cast<std::uint64_t>(rows * cols) + 1);
  host::Buffer bs = empty_buffer(static_cast<std::uint64_t>(rows) * 4);
  const BufferRef refs[] = {{&bx, 2}, {&bq, 1}, {&bs, 0}};
  ZT_REQUIRE_OK(device().ctx.op(rotate_desc(rows, cols), refs));
  ZT_REQUIRE_OK(device().ctx.synchronize());
  std::vector<std::int8_t> q_all = from_device<std::int8_t>(bq, static_cast<std::size_t>(rows * cols) + 1);
  const std::vector<float> scale = from_device<float>(bs, static_cast<std::size_t>(rows));
  Quantized got;
  got.q.assign(q_all.begin() + 1, q_all.end());
  got.scale = scale;
  const Difference diff = compare(got, want, rows, cols);
  ZT_CHECK_EQ(diff.scale_differ, 0u);
  ZT_CHECK_EQ(diff.q_differ, 0u);
}

ZT_TEST(hip_w8a8, the_device_quantizer_against_the_engines_kernel_small_golden) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Golden golden(repo_file("native", "tests", "data/h3_w8a8_golden.safetensors"));
  std::size_t total = 0, differ = 0, scales = 0, rows_total = 0, off_by_more = 0;
  for (const std::int64_t width : kWidths) {
    std::vector<std::int64_t> shape;
    const std::vector<std::uint16_t> x = golden.read<std::uint16_t>("x_" + std::to_string(width), DType::BF16, &shape);
    Quantized want;
    want.q = golden.read<std::int8_t>("q_" + std::to_string(width), DType::I8);
    want.scale = golden.read<float>("xs_" + std::to_string(width), DType::F32);
    const std::int64_t rows = shape[0];
    const Difference diff = compare(device_rotate(x, rows, width), want, rows, width);
    differ += diff.q_differ;
    scales += diff.scale_differ;
    off_by_more += diff.q_off_by_more;
    total += static_cast<std::size_t>(rows * width);
    rows_total += static_cast<std::size_t>(rows);
  }
  std::printf("    [hip_w8a8] small golden: %zu of %zu q values and %zu of %zu scales differ from the engine's kernel\n", differ, total, scales, rows_total);
  ZT_CHECK_EQ(off_by_more, 0u);
  ZT_CHECK_EQ(scales, 0u);
  ZT_CHECK(differ * 1000 <= total);
}

ZT_TEST(hip_w8a8, the_device_quantizer_against_the_engines_kernel_big_golden) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const fs::path path = repo_file("Temp", "golden", "h3_w8a8_big.safetensors");
  if (!fs::exists(path)) ZT_SKIP(path.string() + " is absent (committed; its writer, the Python engine's quant probe, is retired)");
  const Golden golden(path);
  std::size_t total = 0, differ = 0, scales = 0, rows_total = 0, off_by_more = 0, host_differ = 0;
  for (const std::int64_t width : kWidths) {
    std::vector<std::int64_t> shape;
    const std::vector<std::uint16_t> x = golden.read<std::uint16_t>("big_x_" + std::to_string(width), DType::BF16, &shape);
    Quantized want;
    want.q = golden.read<std::int8_t>("big_q_" + std::to_string(width), DType::I8);
    want.scale = golden.read<float>("big_xs_" + std::to_string(width), DType::F32);
    const std::int64_t rows = shape[0];
    const Difference diff = compare(device_rotate(x, rows, width), want, rows, width);
    const Difference host_diff = compare(host_rotate(x, rows, width), want, rows, width);
    std::printf("    [hip_w8a8] big golden width %5lld: device differs at %zu of %lld q values (%zu scales), the host reference at %zu (%zu scales)\n",
                static_cast<long long>(width), diff.q_differ, static_cast<long long>(rows * width), diff.scale_differ, host_diff.q_differ,
                host_diff.scale_differ);
    differ += diff.q_differ;
    host_differ += host_diff.q_differ;
    scales += diff.scale_differ;
    off_by_more += diff.q_off_by_more;
    total += static_cast<std::size_t>(rows * width);
    rows_total += static_cast<std::size_t>(rows);
  }
  std::printf("    [hip_w8a8] big golden: device %zu / %zu (%.2e), host reference %zu / %zu (%.2e); %zu of %zu rows have another scale\n", differ, total,
              static_cast<double>(differ) / static_cast<double>(total), host_differ, total, static_cast<double>(host_differ) / static_cast<double>(total),
              scales, rows_total);
  ZT_CHECK_EQ(off_by_more, 0u);
  ZT_CHECK_EQ(scales, 0u);
  ZT_CHECK(differ * 1000 <= total);
}

ZT_TEST(hip_w8a8, the_device_epilogue_is_the_host_reference_bit_for_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Xorshift rng(5);
  for (const std::int64_t cols : {std::int64_t{1}, std::int64_t{5}, std::int64_t{129}, std::int64_t{5376}, std::int64_t{7168}}) {
    const std::int64_t rows = 41;
    std::vector<std::int32_t> acc(static_cast<std::size_t>(rows * cols));
    std::vector<float> rs(static_cast<std::size_t>(rows)), cs(static_cast<std::size_t>(cols));
    for (std::int32_t& a : acc) a = static_cast<std::int32_t>(rng.unit() * 2.0e9f);  // the whole int32 range, past 2^24 where the conversion rounds
    for (float& s : rs) s = (rng.unit() + 1.01f) * 1e-4f;
    for (float& s : cs) s = (rng.unit() + 1.01f) * 3e-3f;
    for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_BF16}) {
      host::Buffer ba = to_device(acc), brs = to_device(rs), bcs = to_device(cs);
      const std::size_t element = type == ZETHUS_DTYPE_F32 ? 4 : 2;
      host::Buffer bo = empty_buffer(static_cast<std::uint64_t>(rows * cols) * element);
      const BufferRef refs[] = {{&ba, 0}, {&brs, 0}, {&bcs, 0}, {&bo, 0}};
      ZT_REQUIRE_OK(device().ctx.op(acc_desc(rows, cols, type), refs));
      std::size_t wrong = 0;
      std::vector<std::uint16_t> want16(static_cast<std::size_t>(rows * cols));
      std::vector<float> want32(static_cast<std::size_t>(rows * cols));
      {
        const zethus_op_desc d = acc_desc(rows, cols, type);
        const auto p = backend::validate_op_desc(&d);
        ZT_REQUIRE_OK(p);
        backend::OpOperands operands;
        operands.count = 4;
        operands.ptr[0] = acc.data();
        operands.ptr[1] = rs.data();
        operands.ptr[2] = cs.data();
        operands.ptr[3] = type == ZETHUS_DTYPE_F32 ? static_cast<void*>(want32.data()) : static_cast<void*>(want16.data());
        ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
      }
      if (type == ZETHUS_DTYPE_F32) {
        const std::vector<float> got = from_device<float>(bo, want32.size());
        for (std::size_t i = 0; i < got.size(); ++i) wrong += bits_of(got[i]) != bits_of(want32[i]) ? 1u : 0u;
      } else {
        const std::vector<std::uint16_t> got = from_device<std::uint16_t>(bo, want16.size());
        for (std::size_t i = 0; i < got.size(); ++i) wrong += got[i] != want16[i] ? 1u : 0u;
      }
      if (wrong != 0) {
        zt::record_failure(__FILE__, __LINE__, "DEQUANT_ACC " + std::string(type == ZETHUS_DTYPE_F32 ? "F32" : "BF16") + " cols=" + std::to_string(cols) + ": " +
                                                   std::to_string(wrong) + " of " + std::to_string(rows * cols) + " outputs differ from the host reference");
      }
    }
  }
}

ZT_TEST(hip_w8a8, an_int8_product_and_the_epilogue_reproduce_the_engines_argon_output) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const Golden golden(repo_file("native", "tests", "data/h3_w8a8_golden.safetensors"));
  const std::int64_t m = 128, n = 128, k = 1024;
  const std::vector<std::int8_t> a = golden.read<std::int8_t>("gemm_q", DType::I8);
  const std::vector<std::int8_t> w = golden.read<std::int8_t>("gemm_w", DType::I8);
  const std::vector<float> xs = golden.read<float>("gemm_xs", DType::F32);
  const std::vector<float> ws = golden.read<float>("gemm_ws", DType::F32);
  const std::vector<std::uint16_t> want = golden.read<std::uint16_t>("gemm_out", DType::BF16);
  std::vector<std::int32_t> exact(static_cast<std::size_t>(m * n));
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      std::int32_t sum = 0;
      for (std::int64_t p = 0; p < k; ++p) sum += static_cast<std::int32_t>(a[static_cast<std::size_t>(i * k + p)]) * static_cast<std::int32_t>(w[static_cast<std::size_t>(j * k + p)]);
      exact[static_cast<std::size_t>(i * n + j)] = sum;
    }
  }
  host::Buffer ba = to_device(a), bw = to_device(w), bxs = to_device(xs), bws = to_device(ws);
  for (const char* implementation : {"rocblas_gemm_ex", "hipblas_gemm_ex"}) {
    host::Buffer bacc = empty_buffer(static_cast<std::uint64_t>(m * n) * 4);
    host::Buffer bout = empty_buffer(static_cast<std::uint64_t>(m * n) * 2);
    zethus_gemm_desc d = host::make_gemm_desc();
    d.m = m;
    d.n = n;
    d.k = k;
    d.batch = 1;
    d.trans_b = ZETHUS_TRANS_TRANSPOSE;
    d.a_type = ZETHUS_DTYPE_I8;
    d.b_type = ZETHUS_DTYPE_I8;
    d.c_type = ZETHUS_DTYPE_I32;
    d.compute_type = ZETHUS_DTYPE_I32;
    d.lda = k;
    d.ldb = k;
    d.ldc = n;
    d.alpha = 1.0;
    d.beta = 0.0;
    d.implementation = implementation;
    const host::Plugin& plugin = device().plugin;
    if (!plugin.gemm_check(d).ok()) {
      std::printf("    [hip_w8a8] %s: no int8 product here, skipped\n", implementation);
      continue;
    }
    ZT_REQUIRE_OK(device().ctx.gemm(d, {&ba, 0}, {&bw, 0}, {&bacc, 0}));
    const std::vector<std::int32_t> acc = from_device<std::int32_t>(bacc, static_cast<std::size_t>(m * n));
    std::size_t wrong_acc = 0;
    for (std::size_t i = 0; i < acc.size(); ++i) wrong_acc += acc[i] != exact[i] ? 1u : 0u;
    ZT_CHECK_EQ(wrong_acc, 0u);

    const BufferRef refs[] = {{&bacc, 0}, {&bxs, 0}, {&bws, 0}, {&bout, 0}};
    ZT_REQUIRE_OK(device().ctx.op(acc_desc(m, n, ZETHUS_DTYPE_BF16), refs));
    const std::vector<std::uint16_t> got = from_device<std::uint16_t>(bout, static_cast<std::size_t>(m * n));
    std::size_t wrong_out = 0;
    for (std::size_t i = 0; i < got.size(); ++i) wrong_out += got[i] != want[i] ? 1u : 0u;
    std::printf("    [hip_w8a8] %s: %zu of %zu int32 sums and %zu of %zu outputs differ from the engine's Argon product\n", implementation, wrong_acc,
                acc.size(), wrong_out, got.size());
    ZT_CHECK_EQ(wrong_out, 0u);
  }
}

ZT_TEST(hip_w8a8, what_the_two_operations_cost_at_the_packed_length_of_the_baseline_job) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = timing_rows();
  std::printf("    rows m = %lld\n", static_cast<long long>(m));
  // FastH3 block: five quantizations of the normed input / the attention core / the FFN activation: n1 once for qkv and the gate (K = 5376), the
  // core for out (K = 7168), n2 for fc1 (K = 5376) and the activated hidden for fc2 (K = 14336).
  const double calls_per_step[] = {100, 50, 50};
  double rotate_step = 0.0;
  for (std::size_t wi = 0; wi < 3; ++wi) {
    const std::int64_t cols = kWidths[wi];
    host::Buffer big = empty_buffer(static_cast<std::uint64_t>(m * cols) * 2);
    host::Buffer bq = empty_buffer(static_cast<std::uint64_t>(m * cols));
    host::Buffer bs = empty_buffer(static_cast<std::uint64_t>(m) * 4);
    // Activation-like rows: a chunk of 64 uploaded over and over (the time does not depend on which rows they are).
    const std::vector<std::uint16_t> chunk = activations(64, cols, 1);
    for (std::int64_t r = 0; r < m; r += 64) {
      const std::int64_t count = std::min<std::int64_t>(64, m - r);
      ZT_REQUIRE_OK(device().ctx.upload(big, static_cast<std::uint64_t>(r * cols) * 2,
                                        std::as_bytes(std::span<const std::uint16_t>(chunk.data(), static_cast<std::size_t>(count * cols)))));
    }
    const BufferRef refs[] = {{&big, 0}, {&bq, 0}, {&bs, 0}};
    const zethus_op_desc d = rotate_desc(m, cols);
    const double seconds = seconds_per_call(5, [&] { ZT_REQUIRE_OK(device().ctx.op(d, refs)); });
    const double bytes = static_cast<double>(m) * static_cast<double>(cols) * 3.0 + static_cast<double>(m) * 4.0;
    std::printf("    ROTATE_QUANT_INT8 K=%5lld   %8.3f ms   %7.1f GB/s\n", static_cast<long long>(cols), seconds * 1e3, bytes / seconds / 1e9);
    rotate_step += seconds * calls_per_step[wi] * (wi == 0 ? 2.0 : 1.0);
  }
  std::printf("    ROTATE_QUANT_INT8 per FastH3 step (four per block over 50 blocks: n1 once, n2 once, core, hidden)  %.3f s\n", rotate_step);

  const std::int64_t outs[] = {7168, 14336, 5376};
  const double acc_calls[] = {200, 100, 100};  // qkv x3 + gate; fc1 x2; out + fc2
  double dequant_step = 0.0;
  for (std::size_t oi = 0; oi < 3; ++oi) {
    const std::int64_t n = outs[oi];
    host::Buffer bacc = empty_buffer(static_cast<std::uint64_t>(m * n) * 4);
    host::Buffer bo = empty_buffer(static_cast<std::uint64_t>(m * n) * 2);
    host::Buffer brs = to_device(std::vector<float>(static_cast<std::size_t>(m), 1e-3f));
    host::Buffer bcs = to_device(std::vector<float>(static_cast<std::size_t>(n), 1e-3f));
    const BufferRef refs[] = {{&bacc, 0}, {&brs, 0}, {&bcs, 0}, {&bo, 0}};
    const zethus_op_desc d = acc_desc(m, n, ZETHUS_DTYPE_BF16);
    const double seconds = seconds_per_call(5, [&] { ZT_REQUIRE_OK(device().ctx.op(d, refs)); });
    const double bytes = static_cast<double>(m) * static_cast<double>(n) * 6.0;
    std::printf("    DEQUANT_ACC       n=%5lld   %8.3f ms   %7.1f GB/s\n", static_cast<long long>(n), seconds * 1e3, bytes / seconds / 1e9);
    dequant_step += seconds * acc_calls[oi];
  }
  std::printf("    DEQUANT_ACC per FastH3 step (qkv x3, gate, fc1 x2, out, fc2 per block over 50 blocks)  %.3f s\n", dequant_step);
}

ZT_TEST(hip_w8a8, identity_quantizer_matches_host) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  for (const std::int64_t cols : {std::int64_t{13}, std::int64_t{257}, std::int64_t{3072}}) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(4 * cols));
    for (std::size_t i = 0; i < x.size(); ++i) {
      const int signed_value = static_cast<int>(i % 23) - 11;
      x[i] = f32_to_bf16(static_cast<float>(signed_value) * (i % 5 == 0 ? 0.001F : 0.75F));
    }
    x[static_cast<std::size_t>(cols + 1)] = 0x7FC0;
    x[static_cast<std::size_t>(2 * cols + 2)] = 0xFF80;
    const Quantized got = device_rotate(x, 4, cols, 0.0);
    for (std::int64_t r = 0; r < 4; ++r) {
      const std::vector<std::uint16_t> row(x.begin() + r * cols, x.begin() + (r + 1) * cols);
      const Quantized want = host_rotate(row, 1, cols, 0.0);
      ZT_CHECK_EQ(bits_of(got.scale[static_cast<std::size_t>(r)]), bits_of(want.scale[0]));
      Quantized actual;
      actual.q.assign(got.q.begin() + r * cols, got.q.begin() + (r + 1) * cols);
      actual.scale.assign(1, got.scale[static_cast<std::size_t>(r)]);
      const Difference diff = compare(actual, want, 1, cols);
      ZT_CHECK_EQ(diff.q_off_by_more, 0u);
      ZT_CHECK(diff.q_differ * 1000 <= static_cast<std::size_t>(cols));
    }
  }
  const std::vector<std::uint16_t> zeros(13, 0);
  const Quantized empty = device_rotate(zeros, 1, 13, 0.0);
  ZT_CHECK_EQ(bits_of(empty.scale[0]), bits_of(1e-10F * (1.0F / 127.0F)));
  for (const std::int8_t q : empty.q) ZT_CHECK_EQ(static_cast<int>(q), 0);
}

ZT_TEST(hip_w8a8, r_nf_nan_and_infinity_device_conformance) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");

  // Row 1a: 2 rows x 256 cols; Row 0 has x[5] = NaN, Row 1 clean.
  {
    std::vector<std::uint16_t> x(2 * 256, 0x3F80);
    x[5] = 0x7FC0;
    const Quantized got = device_rotate(x, 2, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
    ZT_CHECK(!std::isnan(got.scale[1]));
    const Quantized solo = host_rotate(std::vector<std::uint16_t>(x.begin() + 256, x.end()), 1, 256);
    ZT_CHECK_EQ(bits_of(got.scale[1]), bits_of(solo.scale[0]));
    ZT_CHECK_EQ(std::memcmp(got.q.data() + 256, solo.q.data(), 256), 0);
  }

  // Row 1b: 1 row x 512 cols; NaN in group 0 only (x[5] = NaN), group 1 clean.
  {
    std::vector<std::uint16_t> x(512, 0x3F80);
    x[5] = 0x7FC0;
    const Quantized got = device_rotate(x, 1, 512);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 512; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 2a: 2 rows x 256 cols; Row 0 clean, Row 1 has +inf.
  {
    std::vector<std::uint16_t> x(2 * 256, 0x3F80);
    x[256 + 9] = 0x7F80;
    const Quantized got = device_rotate(x, 2, 256);
    ZT_CHECK(!std::isnan(got.scale[0]));
    ZT_CHECK(std::isnan(got.scale[1]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[256 + c]), 0);
  }

  // Row 2b: 1 row x 256 cols; +inf and -inf in one group.
  {
    std::vector<std::uint16_t> x(256, 0x3F80);
    x[5] = 0x7F80;
    x[9] = 0xFF80;
    const Quantized got = device_rotate(x, 1, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 2c: 1 row x 512 cols; group 0 clean, +inf in group 1 only.
  {
    std::vector<std::uint16_t> x(512, 0x3F80);
    x[300] = 0x7F80;
    const Quantized got = device_rotate(x, 1, 512);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 512; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 3: Control with 5 rows: [clean A, NaN row, clean B, +inf row, clean C].
  {
    Xorshift rng(42);
    std::vector<std::uint16_t> x(5 * 256);
    for (std::uint16_t& v : x) v = f32_to_bf16(rng.normal());
    x[1 * 256 + 17] = 0x7FC0;
    x[3 * 256 + 42] = 0x7F80;
    const Quantized got = device_rotate(x, 5, 256);
    ZT_CHECK(std::isnan(got.scale[1]));
    ZT_CHECK(std::isnan(got.scale[3]));
    for (int c = 0; c < 256; ++c) {
      ZT_CHECK_EQ(static_cast<int>(got.q[1 * 256 + c]), 0);
      ZT_CHECK_EQ(static_cast<int>(got.q[3 * 256 + c]), 0);
    }
    for (int r : {0, 2, 4}) {
      const Quantized solo = host_rotate(std::vector<std::uint16_t>(x.begin() + r * 256, x.begin() + (r + 1) * 256), 1, 256);
      ZT_CHECK_EQ(bits_of(got.scale[r]), bits_of(solo.scale[0]));
      ZT_CHECK_EQ(std::memcmp(got.q.data() + r * 256, solo.q.data(), 256), 0);
    }
  }

  // Row 5: Finite-x overflow row: |x| = 1.495e36 with sign0 pattern (intermediate sums overflow 3.4e38).
  {
    std::vector<std::uint16_t> x(256);
    for (int i = 0; i < 256; ++i) {
      constexpr int c[4] = {1, 1, 1, -1};
      int s = 1;
      for (int k = 0; k < 4; ++k) s *= c[(i >> (2 * k)) & 3];
      x[i] = f32_to_bf16(1.495e36f * static_cast<float>(s));
    }
    const Quantized got = device_rotate(x, 1, 256);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (int c = 0; c < 256; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
  }

  // Row 6: Wide kernel test (> 8192 columns, e.g. 10240 cols) to exercise zethus_rotate_quant_int8_bf16_f32_wide.
  {
    const std::int64_t cols = 10240;
    std::vector<std::uint16_t> x(2 * cols, 0x3F80);
    x[2 * 256 + 10] = 0x7FC0;
    const Quantized got = device_rotate(x, 2, cols);
    ZT_CHECK(std::isnan(got.scale[0]));
    for (std::int64_t c = 0; c < cols; ++c) ZT_CHECK_EQ(static_cast<int>(got.q[c]), 0);
    ZT_CHECK(!std::isnan(got.scale[1]));
    const Quantized solo = host_rotate(std::vector<std::uint16_t>(x.begin() + cols, x.end()), 1, cols);
    ZT_CHECK_EQ(bits_of(got.scale[1]), bits_of(solo.scale[0]));
    ZT_CHECK_EQ(std::memcmp(got.q.data() + cols, solo.q.data(), static_cast<std::size_t>(cols)), 0);
  }
}
