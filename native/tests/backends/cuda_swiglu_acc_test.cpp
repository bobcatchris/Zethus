// CUDA port of hip_swiglu_acc_test.cpp: the same cases, held to the same definitions, against the CUDA plugin. The test drives the plugin through the
// C ABI only (no vendor library, no plugin internals), so what changed from the HIP file is the plugin it loads and the names; nothing was
// loosened. A failure here is the CUDA kernel or its launch, not the case.
//
// SWIGLU_ACC (ABI 1.12) on the card, held to the chain it replaces, run on the same card (Z-153, the FastH3 step-time ladder).
//
// The chain is what the H3 block runs for the feed-forward of a W8A8 block when it has no fused operation (h3_block.cpp: int8_product for each
// half of fc1, silu, multiply): a DEQUANT_ACC over the int32 sums of the gate half, one over the value half's, a ROW_NORM with SILU in place on
// the gate, and a MUL of the two, each storing its result in the activation type. SWIGLU_ACC does all of it in one pass over the two sums and
// rounds where the chain rounds, so the two have to agree in every bit of every word: the latents of a FastH3 job stay what the engine made.
// This is the test that says so on the card, with whatever kernels the plugin picks for each of the four (and the card's own exponential in
// both), at widths that take the four-columns-a-thread path and ones that do not, in both storage types, at addresses that are not the buffers'
// own (which turn the wide loads off), and with zeros of both signs, a zero row scale and the extreme sums among the values (where a fused
// kernel that folds the scales into one constant, or evaluates the sigmoid another way, would differ from the chain). The host reference's side
// of the same claim is swiglu_acc_test.
//
// Also prints what the operation costs at a FastH3 step's shape (T = 20,904 tokens, ffn 14,336, called once in each of 50 blocks) next to what
// the chain costs there.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. ZETHUS_SWIGLU_TOKENS sets the token count of the timing case.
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
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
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
  double unit() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }

 private:
  std::uint64_t state_;
};

// One context for the whole file: creating one loads every code object.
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

void upload_bytes(const host::Buffer& buffer, std::uint64_t offset, const std::vector<std::byte>& bytes) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, offset, std::span<const std::byte>(bytes)));
}

std::vector<std::byte> download_bytes(const host::Buffer& buffer, std::uint64_t offset, std::size_t count) {
  std::vector<std::byte> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, offset, std::span<std::byte>(out)));
  return out;
}

std::vector<std::byte> encode_f32(const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * 4);
  if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<std::byte> encode_i32(const std::vector<std::int32_t>& values) {
  std::vector<std::byte> out(values.size() * 4);
  if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

struct Shape {
  std::int64_t rows{4}, cols{16};
  bool bf16{true};  // the type of the result and of the chain's intermediates
};

std::string label(const Shape& s) { return std::string(s.bf16 ? "bf16" : "f32") + " rows=" + std::to_string(s.rows) + " cols=" + std::to_string(s.cols); }

zethus_dtype type_of(bool bf16) { return bf16 ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32; }

zethus_op_desc plain_desc(zethus_op_kind kind, bool bf16, std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = type_of(bf16);
  d.rows = rows;
  d.cols = cols;
  return d;
}

zethus_op_desc swiglu_desc(const Shape& s) {
  zethus_op_desc d = plain_desc(ZETHUS_OP_SWIGLU_ACC, s.bf16, s.rows, s.cols);
  d.aux_dtype = ZETHUS_DTYPE_F32;
  return d;
}

zethus_op_desc dequant_desc(const Shape& s) {
  zethus_op_desc d = plain_desc(ZETHUS_OP_DEQUANT_ACC, s.bf16, s.rows, s.cols);
  d.aux_dtype = ZETHUS_DTYPE_F32;
  return d;
}

struct Inputs {
  std::vector<std::int32_t> gate, value;
  std::vector<float> row, gate_scale, value_scale;
};

// The values of the host test (swiglu_acc_test): the sums of a W8A8 feed-forward with outliers, scales of a few hundredths and thousandths, and with
// `specials` the ones that give a kernel trouble.
Inputs make_inputs(const Shape& s, std::uint64_t seed, bool specials) {
  Xorshift rng(seed);
  Inputs in;
  const std::size_t rows = static_cast<std::size_t>(s.rows), cols = static_cast<std::size_t>(s.cols), n = rows * cols;
  const auto sum = [&rng](std::size_t i, double spread) {
    double v = static_cast<double>(rng.normal()) * spread;
    if (i % 17 == 3) v *= 40.0;
    return static_cast<std::int32_t>(std::clamp(v, -2.0e9, 2.0e9));
  };
  in.gate.resize(n);
  in.value.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    in.gate[i] = sum(i, 4.0e4);
    in.value[i] = sum(i + 5, 3.0e4);
  }
  in.row.resize(rows);
  for (float& r : in.row) r = static_cast<float>(2.0e-3 + 2.0e-2 * rng.unit());
  in.gate_scale.resize(cols);
  in.value_scale.resize(cols);
  for (std::size_t c = 0; c < cols; ++c) {
    in.gate_scale[c] = static_cast<float>(1.0e-4 + 1.0e-2 * rng.unit());
    in.value_scale[c] = static_cast<float>(1.0e-4 + 1.0e-2 * rng.unit());
  }
  if (specials) {
    for (std::size_t i = 0; i < n; i += 11) in.gate[i] = 0;
    for (std::size_t i = 1; i < n; i += 13) in.value[i] = i % 2 == 0 ? 1 : -1;
    for (std::size_t i = 2; i < n; i += 29) in.gate[i] = i % 2 == 0 ? std::numeric_limits<std::int32_t>::max() : std::numeric_limits<std::int32_t>::min();
    for (std::size_t i = 4; i < n; i += 31) in.value[i] = i % 2 == 0 ? std::numeric_limits<std::int32_t>::min() : std::numeric_limits<std::int32_t>::max();
    if (rows > 1) in.row[1] = 0.0f;
    for (std::size_t c = 0; c < cols; c += 7) in.gate_scale[c] = c % 2 == 0 ? 0.0f : -0.0f;
    for (std::size_t c = 3; c < cols; c += 9) in.value_scale[c] = c % 2 == 0 ? -0.0f : 0.0f;
    if (cols > 1) in.gate_scale[1] = -in.gate_scale[1];
    if (rows > 2) in.row[2] = 40.0f;  // the activations of this row are in the thousands: the tails of the sigmoid
  }
  return in;
}

// The chain, on the card: returns the bytes it leaves in the gate half's activations.
std::vector<std::byte> run_chain(const Shape& s, const Inputs& in) {
  const std::size_t width = s.bf16 ? 2 : 4;
  const std::size_t n = in.gate.size();
  host::Buffer gate = empty_buffer(n * 4), value = empty_buffer(n * 4), row = empty_buffer(in.row.size() * 4),
               gate_scale = empty_buffer(in.gate_scale.size() * 4), value_scale = empty_buffer(in.value_scale.size() * 4), g = empty_buffer(n * width),
               u = empty_buffer(n * width);
  upload_bytes(gate, 0, encode_i32(in.gate));
  upload_bytes(value, 0, encode_i32(in.value));
  upload_bytes(row, 0, encode_f32(in.row));
  upload_bytes(gate_scale, 0, encode_f32(in.gate_scale));
  upload_bytes(value_scale, 0, encode_f32(in.value_scale));

  const zethus_op_desc dequant = dequant_desc(s);
  const BufferRef gate_refs[] = {{&gate, 0}, {&row, 0}, {&gate_scale, 0}, {&g, 0}}, value_refs[] = {{&value, 0}, {&row, 0}, {&value_scale, 0}, {&u, 0}};
  ZT_REQUIRE_OK(device().ctx.op(dequant, gate_refs));
  ZT_REQUIRE_OK(device().ctx.op(dequant, value_refs));
  zethus_op_desc silu = plain_desc(ZETHUS_OP_ROW_NORM, s.bf16, s.rows, s.cols);
  silu.flags = ZETHUS_ROWNORM_SILU;
  const BufferRef silu_refs[] = {{&g, 0}, {&g, 0}};
  ZT_REQUIRE_OK(device().ctx.op(silu, silu_refs));
  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, s.bf16, s.rows, s.cols);
  const BufferRef mul_refs[] = {{&g, 0}, {&u, 0}, {&g, 0}};
  ZT_REQUIRE_OK(device().ctx.op(mul, mul_refs));
  return download_bytes(g, 0, n * width);
}

// SWIGLU_ACC on the card; every tensor sits at its own offset (in bytes) into a buffer of its own (the engine passes slices of larger buffers, and
// the wide loads are only for 16-byte aligned addresses), and the bytes before and after are guards. Offsets that are not multiples of 16 turn the
// wide path off.
struct Offsets {
  std::uint64_t gate{0}, value{0}, row{0}, gate_scale{0}, value_scale{0}, out{0};
};

std::vector<std::byte> run_fused(const Shape& s, const Inputs& in, const Offsets& at = {}) {
  const std::size_t width = s.bf16 ? 2 : 4;
  const std::size_t n = in.gate.size();
  constexpr std::uint64_t kGuard = 64;
  const auto padded = [&](std::uint64_t bytes, std::uint64_t offset) {
    host::Buffer b = empty_buffer(bytes + offset + 2 * kGuard);
    upload_bytes(b, 0, std::vector<std::byte>(static_cast<std::size_t>(bytes + offset + 2 * kGuard), std::byte{0xC3}));
    return b;
  };
  host::Buffer gate = padded(n * 4, at.gate), value = padded(n * 4, at.value), row = padded(in.row.size() * 4, at.row),
               gate_scale = padded(in.gate_scale.size() * 4, at.gate_scale), value_scale = padded(in.value_scale.size() * 4, at.value_scale),
               out = padded(n * width, at.out);
  upload_bytes(gate, kGuard + at.gate, encode_i32(in.gate));
  upload_bytes(value, kGuard + at.value, encode_i32(in.value));
  upload_bytes(row, kGuard + at.row, encode_f32(in.row));
  upload_bytes(gate_scale, kGuard + at.gate_scale, encode_f32(in.gate_scale));
  upload_bytes(value_scale, kGuard + at.value_scale, encode_f32(in.value_scale));

  const BufferRef refs[] = {{&gate, kGuard + at.gate},   {&value, kGuard + at.value},          {&row, kGuard + at.row},
                            {&gate_scale, kGuard + at.gate_scale}, {&value_scale, kGuard + at.value_scale}, {&out, kGuard + at.out}};
  ZT_REQUIRE_OK(device().ctx.op(swiglu_desc(s), refs));

  const std::uint64_t result_bytes = n * width;
  const std::vector<std::byte> all = download_bytes(out, 0, static_cast<std::size_t>(result_bytes + at.out + 2 * kGuard));
  // the bytes around the result are untouched
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at.out; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[static_cast<std::size_t>(kGuard + at.out + result_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  if (touched != 0) std::printf("    [cuda_swiglu_acc] %s: %zu guard bytes around the result were written\n", label(s).c_str(), touched);
  ZT_CHECK_EQ(touched, 0u);
  return std::vector<std::byte>(all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.out),
                                all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.out + result_bytes));
}

std::size_t differing_words(const Shape& s, const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t* first = nullptr) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  const std::size_t width = s.bf16 ? 2 : 4;
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < a.size(); i += width) {
    if (std::memcmp(a.data() + i, b.data() + i, width) != 0) {
      if (wrong == 0 && first != nullptr) *first = i / width;
      ++wrong;
    }
  }
  return wrong;
}

float word_value(const Shape& s, const std::vector<std::byte>& bytes, std::size_t index) {
  if (s.bf16) {
    std::uint16_t bits;
    std::memcpy(&bits, bytes.data() + index * 2, 2);
    return bf16_to_f32(bits);
  }
  float v;
  std::memcpy(&v, bytes.data() + index * 4, 4);
  return v;
}

// Compares the operation with the chain; returns how many words differ.
std::size_t compare_with_chain(const Shape& s, const Inputs& in, const Offsets& at = {}) {
  const std::vector<std::byte> want = run_chain(s, in);
  const std::vector<std::byte> got = run_fused(s, in, at);
  std::size_t first = 0;
  const std::size_t wrong = differing_words(s, got, want, &first);
  if (wrong != 0) {
    std::printf("    [cuda_swiglu_acc] %s: %zu of %zu words differ from the chain, the first at %zu (card %08x = %.9g, chain %08x = %.9g)\n", label(s).c_str(),
                wrong, want.size() / (s.bf16 ? 2u : 4u), first, bits_of(word_value(s, got, first)), static_cast<double>(word_value(s, got, first)),
                bits_of(word_value(s, want, first)), static_cast<double>(word_value(s, want, first)));
  }
  return wrong;
}

double seconds_per_call(int iterations, const std::function<void()>& call) {
  call();  // the first call loads the code object and allocates
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) call();
  ZT_REQUIRE_OK(device().ctx.synchronize());
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
}

const Shape kShapes[] = {
    // rows, cols, bf16
    {3, 16, true},       // a multiple of four, the wide path
    {3, 16, false},      // the same in float32
    {5, 7, true},        // a width that is not a multiple of four: one column a thread
    {5, 7, false},       // the same in float32
    {4, 1, true},        // one column
    {1, 64, false},      // one row
    {33, 48, true},      // a few quads a row, a ragged last block
    {257, 64, true},     // more quads than one block of threads
    {64, 4096, true},    // wide rows, many blocks
    {2, 14336, true},    // FastH3's feed-forward width
    {2, 14336, false},   // the same in float32
    {6, 130, true},      // two past a multiple of four
    {129, 1001, true},   // odd, and enough elements for a second wave
};

}  // namespace

ZT_TEST(cuda_swiglu_acc, the_plugin_takes_the_shapes_of_the_model) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  for (const Shape& s : kShapes) ZT_CHECK_OK(plugin.op_check(swiglu_desc(s)));
  // F16 results are not something the kernels produce
  zethus_op_desc d = swiglu_desc({});
  d.dtype = ZETHUS_DTYPE_F16;
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
}

ZT_TEST(cuda_swiglu_acc, every_shape_is_the_chain_to_the_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t cases = 0, wrong_cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const std::size_t wrong = compare_with_chain(s, in);
      ++cases;
      wrong_cases += wrong != 0 ? 1u : 0u;
      wrong_words += wrong;
    }
  }
  std::printf("    [cuda_swiglu_acc] %zu cases (%zu shapes, with and without the awkward values): %zu differ from the chain, %zu words\n", cases,
              std::size(kShapes), wrong_cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_swiglu_acc, tensors_at_odd_offsets_are_the_same_tensors) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The engine hands the operation slices of larger buffers: the base address of a tensor is not the buffer's, and the wide path is only for 16-byte
  // aligned ones. Every combination of one misaligned tensor, and all of them misaligned, takes the narrow path and gives the same words.
  std::size_t wrong_words = 0;
  std::uint64_t seed = 700;
  for (const Shape& s : {kShapes[0], kShapes[1], kShapes[6], kShapes[8], kShapes[9]}) {
    const Inputs in = make_inputs(s, ++seed, true);
    const std::uint64_t unit = s.bf16 ? 2 : 4;
    const Offsets cases[] = {
        {4, 4, 4, 4, 4, unit},       // all of them by one word (and the result by one element)
        {0, 0, 0, 0, 0, unit},       // only the result
        {4, 0, 0, 0, 0, 0},          // only the gate sums
        {0, 4, 0, 0, 0, 0},          // only the value sums
        {0, 0, 4, 0, 0, 0},          // only the row scales (the wide path reads them one by one: this one is not a reason to leave it)
        {0, 0, 0, 4, 0, 0},          // only the gate scales
        {0, 0, 0, 0, 12, 0},         // only the value scales
        {8, 8, 8, 8, 8, 8},          // eight bytes: aligned for the narrow loads, not for the wide ones
        {16, 32, 48, 64, 80, 96},    // aligned, at different distances from the buffers' bases
    };
    for (const Offsets& at : cases) wrong_words += compare_with_chain(s, in, at);
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_swiglu_acc, what_it_costs_at_the_shapes_of_a_fasth3_step) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const char* env = std::getenv("ZETHUS_SWIGLU_TOKENS");
  const std::int64_t tokens = env != nullptr && *env != '\0' ? std::atoll(env) : 20904;
  Shape s;
  s.rows = tokens;
  s.cols = 14336;
  s.bf16 = true;
  const std::uint64_t elements = static_cast<std::uint64_t>(tokens) * 14336u;
  host::Buffer gate = empty_buffer(elements * 4), value = empty_buffer(elements * 4), row = empty_buffer(static_cast<std::uint64_t>(tokens) * 4),
               gate_scale = empty_buffer(14336 * 4), value_scale = empty_buffer(14336 * 4), g = empty_buffer(elements * 2), u = empty_buffer(elements * 2);
  {
    Xorshift rng(5);
    const auto fill_sums = [&](const host::Buffer& buffer, double spread) {
      std::vector<std::int32_t> chunk(1 << 20);
      for (std::int32_t& e : chunk) e = static_cast<std::int32_t>(static_cast<double>(rng.normal()) * spread);
      const std::vector<std::byte> bytes = encode_i32(chunk);
      for (std::uint64_t at = 0; at < elements * 4; at += bytes.size()) {
        const std::uint64_t count = std::min<std::uint64_t>(bytes.size(), elements * 4 - at);
        ZT_REQUIRE_OK(device().ctx.upload(buffer, at, std::span<const std::byte>(bytes.data(), static_cast<std::size_t>(count))));
      }
    };
    fill_sums(gate, 4.0e4);
    fill_sums(value, 3.0e4);
    std::vector<float> rows(static_cast<std::size_t>(tokens)), cols(14336);
    for (float& r : rows) r = static_cast<float>(2.0e-3 + 2.0e-2 * rng.unit());
    for (float& c : cols) c = static_cast<float>(1.0e-4 + 1.0e-2 * rng.unit());
    upload_bytes(row, 0, encode_f32(rows));
    upload_bytes(gate_scale, 0, encode_f32(cols));
    upload_bytes(value_scale, 0, encode_f32(cols));
  }
  const BufferRef fused_refs[] = {{&gate, 0}, {&value, 0}, {&row, 0}, {&gate_scale, 0}, {&value_scale, 0}, {&g, 0}};
  const zethus_op_desc fused_desc = swiglu_desc(s);
  const double fused = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(fused_desc, fused_refs)); });
  const double fused_bytes = static_cast<double>(elements) * (4.0 + 4.0 + 2.0);
  std::printf("    SWIGLU_ACC (two int32 sums in, bf16 out)   %lld tokens x 14336   %8.3f ms   %7.1f GB/s   per FastH3 step (50 calls)  %.3f s\n",
              static_cast<long long>(tokens), fused * 1e3, fused_bytes / fused / 1e9, fused * 50.0);

  // the chain at the same shape: DEQUANT_ACC twice, ROW_NORM with SILU, MUL
  const zethus_op_desc dequant = dequant_desc(s);
  zethus_op_desc silu = plain_desc(ZETHUS_OP_ROW_NORM, true, tokens, 14336);
  silu.flags = ZETHUS_ROWNORM_SILU;
  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, true, tokens, 14336);
  const BufferRef gate_refs[] = {{&gate, 0}, {&row, 0}, {&gate_scale, 0}, {&g, 0}}, value_refs[] = {{&value, 0}, {&row, 0}, {&value_scale, 0}, {&u, 0}},
                  silu_refs[] = {{&g, 0}, {&g, 0}}, mul_refs[] = {{&g, 0}, {&u, 0}, {&g, 0}};
  const auto timed = [&](const char* name, const std::function<void()>& call) {
    const double seconds = seconds_per_call(10, call);
    std::printf("      %-22s %8.3f ms   per FastH3 step (50 calls)  %.3f s\n", name, seconds * 1e3, seconds * 50.0);
    return seconds;
  };
  std::printf("    the chain it replaces, at the same shape:\n");
  double total = 0.0;
  total += timed("DEQUANT_ACC (gate)", [&] { ZT_REQUIRE_OK(device().ctx.op(dequant, gate_refs)); });
  total += timed("DEQUANT_ACC (value)", [&] { ZT_REQUIRE_OK(device().ctx.op(dequant, value_refs)); });
  total += timed("ROW_NORM SILU", [&] { ZT_REQUIRE_OK(device().ctx.op(silu, silu_refs)); });
  total += timed("MUL", [&] { ZT_REQUIRE_OK(device().ctx.op(mul, mul_refs)); });
  std::printf("      %-22s %8.3f ms   per FastH3 step (50 calls)  %.3f s   (SWIGLU_ACC %.1f%% of it)\n", "the four", total * 1e3, total * 50.0,
              100.0 * fused / total);
}
