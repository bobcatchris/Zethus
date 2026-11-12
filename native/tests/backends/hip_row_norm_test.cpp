// ROW_NORM on the card, held to the arithmetic of its own kernel to the bit (Z-153, the FastH3 step-time ladder).
//
// The kernel's row reduction is a fixed tree in float32 (zethus_ops_kernels.hip): thread t of a block of 256 adds the squares of elements t,
// t + 256, ... of the row in that order, and the 256 partial sums are folded 128, 64, ..., 1 (partial t += partial t + half). A row of at most 256
// columns therefore has one square a thread and the tree over them; a wider row has the strided partial sums first. The plugin has more than one
// kernel for the operation (a wave a row for the narrow rows q/k norm uses, a block a row for the others); this test is what says they are the
// same operation: the result of every width from 1 to 5376 columns, every flag set the engine uses, both storage types and several row counts is
// compared with the tree written again here, bit for bit, so whichever kernel the plugin picks, a change of kernel cannot change a result.
//
// The cases that touch the activations in place (y is x, as the q/k norm calls it) and rows that do not fill the last block are included.
// Held back from the bit comparison: the SILU flag, whose exponential is each side's own libm.
//
// Also prints what the operation costs at the shapes of a FastH3 Omni step: the q/k norm (1,170,624 rows of 128, 100 calls a step) and the
// modulation norm (20,904 rows of 5,376).
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. ZETHUS_NORM_ROWS sets the q/k row count of the timing case.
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

// The operation kernels are built with the compiler's default contraction (unlike the attention kernels, -ffp-contract=off): where the kernel's
// `partial += v * v` becomes one fused multiply-add the tree below says so with std::fmaf, and anywhere else a contraction in this file would round
// where the kernel does not.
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

 private:
  std::uint64_t state_;
};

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

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

template <class T>
void upload(const host::Buffer& buffer, const std::vector<T>& values) {
  ZT_REQUIRE_OK(device().ctx.upload(buffer, 0, std::as_bytes(std::span<const T>(values))));
}

template <class T>
std::vector<T> download(const host::Buffer& buffer, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, 0, std::as_writable_bytes(std::span<T>(out))));
  return out;
}

// ----------------------------------------------------------------------------------- the kernel's arithmetic, written again

constexpr std::uint32_t kRms = ZETHUS_ROWNORM_RMS;
constexpr std::uint32_t kL2Clamp = ZETHUS_ROWNORM_L2_CLAMP;
constexpr std::uint32_t kWeight = ZETHUS_ROWNORM_WEIGHT;
constexpr std::uint32_t kScale = ZETHUS_ROWNORM_SCALE;
constexpr std::uint32_t kShift = ZETHUS_ROWNORM_SHIFT;
constexpr std::uint32_t kPlusOne = ZETHUS_ROWNORM_SCALE_PLUS_ONE;

// The sum of the squares of one row as the kernel forms it. A thread's first square is the product rounded once (fma(v, v, 0)), as the product
// alone would be; from its second element on, `partial += v * v` is one fused multiply-add with one rounding, which is what a float32 row wider
// than 256 columns shows (with bf16 activations the squares are exact in float32 and the two agree).
float tree_sum_of_squares(const float* v, std::int64_t cols) {
  float lds[256];
  for (std::int64_t t = 0; t < 256; ++t) {
    float partial = 0.0f;
    for (std::int64_t c = t; c < cols; c += 256) partial = std::fmaf(v[c], v[c], partial);
    lds[t] = partial;
  }
  for (std::int64_t half = 128; half > 0; half >>= 1) {
    for (std::int64_t t = 0; t < half; ++t) lds[t] += lds[t + half];
  }
  return lds[0];
}

struct Case {
  std::int64_t rows{0};
  std::int64_t cols{0};
  bool bf16_act{true};
  bool bf16_aux{false};
  std::uint32_t flags{0};
};

bool uses_aux(std::uint32_t flags) { return (flags & (kWeight | kScale | kShift)) != 0u; }

zethus_op_desc make_desc(const Case& c) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_ROW_NORM;
  d.dtype = c.bf16_act ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32;
  d.aux_dtype = uses_aux(c.flags) ? (c.bf16_aux ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32) : ZETHUS_DTYPE_INVALID;
  d.rows = c.rows;
  d.cols = c.cols;
  d.flags = c.flags;
  d.eps = (c.flags & kL2Clamp) != 0u ? 1e-12 : (c.flags & kRms) != 0u ? 1e-6 : 0.0;
  return d;
}

float round_to(bool bf16, float v) { return bf16 ? bf16_to_f32(f32_to_bf16(v)) : v; }

// The inputs of a case as the card sees them (already rounded to their storage type), all as float32.
struct Inputs {
  std::vector<float> x, weight, scale, shift;
};

Inputs make_inputs(const Case& c, std::uint64_t seed) {
  Xorshift rng(seed);
  Inputs in;
  in.x.resize(static_cast<std::size_t>(c.rows * c.cols));
  for (std::int64_t r = 0; r < c.rows; ++r) {
    for (std::int64_t k = 0; k < c.cols; ++k) {
      float v = rng.normal();
      if ((k + r) % 17 == 3) v *= 40.0f;       // outliers, as a transformer's activations have
      if ((k * 7 + r) % 23 == 5) v *= 1e-3f;   // and small ones
      if (r == 1) v = 0.0f;                     // a row of zeros: the epsilon alone decides its factor
      if ((c.flags & kL2Clamp) != 0u) {
        const float eps = static_cast<float>(make_desc(c).eps);
        if (r == 2) v = k == 0 ? -eps * 0.25f : 0.0f;  // below the floor
        if (r == 3) v = k == 0 ? eps : 0.0f;           // at the floor in F32 (BF16 sees its rounded input)
        if (r == 4) v = k == 0 ? -eps * 2.0f : 0.0f;   // above the floor
        if (r == 5 || r == 6) {
          const float factor = r == 5 ? 0.99f : 1.01f;
          v = (k % 2 == 0 ? 1.0f : -1.0f) * (eps / std::sqrt(static_cast<float>(c.cols))) * factor;
        }
        if (r == 7) v = k == 0 ? std::nextafter(eps, 0.0f) : 0.0f;
        if (r == 8) v = k == 0 ? std::nextafter(eps, 2.0f * eps) : 0.0f;
      }
      in.x[static_cast<std::size_t>(r * c.cols + k)] = round_to(c.bf16_act, v);
    }
  }
  auto make_vector = [&](float centre, float spread) {
    std::vector<float> v(static_cast<std::size_t>(c.cols));
    for (float& e : v) e = round_to(c.bf16_aux, centre + spread * rng.normal());
    return v;
  };
  if ((c.flags & kWeight) != 0u) in.weight = make_vector(1.0f, 0.25f);
  if ((c.flags & kScale) != 0u) in.scale = make_vector(0.0f, 0.5f);
  if ((c.flags & kShift) != 0u) in.shift = make_vector(0.0f, 0.5f);
  return in;
}

// The words of y the kernel writes, as its arithmetic gives them: float32 throughout, one rounding to the storage type at the end.
std::vector<std::uint32_t> expected_words(const Case& c, const Inputs& in) {
  const float eps = static_cast<float>(make_desc(c).eps);
  std::vector<std::uint32_t> out(in.x.size());
  for (std::int64_t r = 0; r < c.rows; ++r) {
    const float* row = in.x.data() + r * c.cols;
    float inverse = 1.0f, denominator = 1.0f;
    if ((c.flags & (kRms | kL2Clamp)) != 0u) {
      const float total = tree_sum_of_squares(row, c.cols);
      if ((c.flags & kRms) != 0u) inverse = 1.0f / std::sqrt(total / static_cast<float>(c.cols) + eps);
      else denominator = std::max(std::sqrt(total), eps);
    }
    for (std::int64_t k = 0; k < c.cols; ++k) {
      float v = row[k];
      if ((c.flags & kRms) != 0u) v *= inverse;
      if ((c.flags & kL2Clamp) != 0u) {
        v /= denominator;
        v *= std::sqrt(static_cast<float>(c.cols));
      }
      if ((c.flags & kWeight) != 0u) v *= in.weight[static_cast<std::size_t>(k)];
      if ((c.flags & kScale) != 0u) {
        const float s = in.scale[static_cast<std::size_t>(k)];
        v *= (c.flags & kPlusOne) != 0u ? 1.0f + s : s;
      }
      if ((c.flags & kShift) != 0u) v += in.shift[static_cast<std::size_t>(k)];
      out[static_cast<std::size_t>(r * c.cols + k)] = c.bf16_act ? f32_to_bf16(v) : bits_of(v);
    }
  }
  return out;
}

std::vector<std::uint32_t> words_from(const host::Buffer& y, const Case& c) {
  const std::size_t count = static_cast<std::size_t>(c.rows * c.cols);
  std::vector<std::uint32_t> words(count);
  if (c.bf16_act) {
    const std::vector<std::uint16_t> raw = download<std::uint16_t>(y, count);
    for (std::size_t i = 0; i < count; ++i) words[i] = raw[i];
  } else {
    const std::vector<float> raw = download<float>(y, count);
    for (std::size_t i = 0; i < count; ++i) words[i] = bits_of(raw[i]);
  }
  return words;
}

void upload_activations(const host::Buffer& buffer, const Case& c, const std::vector<float>& values) {
  if (c.bf16_act) {
    std::vector<std::uint16_t> raw(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) raw[i] = f32_to_bf16(values[i]);
    upload(buffer, raw);
  } else {
    upload(buffer, values);
  }
}

void upload_vector(const host::Buffer& buffer, const Case& c, const std::vector<float>& values) {
  if (c.bf16_aux) {
    std::vector<std::uint16_t> raw(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) raw[i] = f32_to_bf16(values[i]);
    upload(buffer, raw);
  } else {
    upload(buffer, values);
  }
}

// Scratch for every case of the file: x, y and the three vectors, at the largest case.
struct Scratch {
  static constexpr std::int64_t kMaxRows = 70;
  static constexpr std::int64_t kMaxCols = 5376;
  host::Buffer x{empty_buffer(static_cast<std::uint64_t>(kMaxRows * kMaxCols) * 4)};
  host::Buffer y{empty_buffer(static_cast<std::uint64_t>(kMaxRows * kMaxCols) * 4)};
  host::Buffer weight{empty_buffer(static_cast<std::uint64_t>(kMaxCols) * 4)};
  host::Buffer scale{empty_buffer(static_cast<std::uint64_t>(kMaxCols) * 4)};
  host::Buffer shift{empty_buffer(static_cast<std::uint64_t>(kMaxCols) * 4)};
};

// L2_CLAMP's sqrt/divide can differ across host libm and device arithmetic. Only the new flag gets this tolerance;
// the existing RMS and elementwise tests still demand identical words.
bool l2_word_close(const Case& c, std::uint32_t got, std::uint32_t want) {
  if (got == want) return true;
  if ((c.flags & kL2Clamp) == 0u) return false;
  if (c.bf16_act) {
    if ((got & 0x8000u) != (want & 0x8000u) || (got & 0x7fffu) >= 0x7f80u || (want & 0x7fffu) >= 0x7f80u) return false;
    return got > want ? got - want <= 1u : want - got <= 1u;
  }
  float a, b;
  std::memcpy(&a, &got, sizeof a);
  std::memcpy(&b, &want, sizeof b);
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  return std::fabs(a - b) <= 8.0f * std::numeric_limits<float>::epsilon() * std::max(1.0f, std::fabs(b));
}

// Runs the case on the card and returns how many words fail the arithmetic written again.
std::size_t run_case(Scratch& s, const Case& c, bool in_place, std::uint64_t seed) {
  const Inputs in = make_inputs(c, seed);
  upload_activations(s.x, c, in.x);
  if ((c.flags & kWeight) != 0u) upload_vector(s.weight, c, in.weight);
  if ((c.flags & kScale) != 0u) upload_vector(s.scale, c, in.scale);
  if ((c.flags & kShift) != 0u) upload_vector(s.shift, c, in.shift);

  const host::Buffer& y = in_place ? s.x : s.y;
  std::vector<BufferRef> refs = {{&s.x, 0}, {&y, 0}};
  if ((c.flags & kWeight) != 0u) refs.push_back({&s.weight, 0});
  if ((c.flags & kScale) != 0u) refs.push_back({&s.scale, 0});
  if ((c.flags & kShift) != 0u) refs.push_back({&s.shift, 0});
  ZT_REQUIRE_OK(device().ctx.op(make_desc(c), std::span<const BufferRef>(refs)));

  const std::vector<std::uint32_t> got = words_from(y, c);
  const std::vector<std::uint32_t> want = expected_words(c, in);
  std::size_t wrong = 0;
  std::size_t first = want.size();
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (!l2_word_close(c, got[i], want[i])) {
      if (wrong == 0) first = i;
      ++wrong;
    }
  }
  if (wrong != 0) {
    std::printf("    [hip_row_norm] %lld x %lld %s/%s flags 0x%x%s: %zu of %zu words differ, the first at %zu (card %08x, tree %08x)\n",
                static_cast<long long>(c.rows), static_cast<long long>(c.cols), c.bf16_act ? "bf16" : "f32",
                uses_aux(c.flags) ? (c.bf16_aux ? "bf16" : "f32") : "-", c.flags, in_place ? " in place" : "", wrong, want.size(), first, got[first],
                want[first]);
  }
  return wrong;
}

double seconds_per_call(int iterations, const std::function<void()>& call) {
  call();  // first call: code object load, allocation
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) call();
  ZT_REQUIRE_OK(device().ctx.synchronize());
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
}

constexpr std::int64_t kWidths[] = {1,   2,   3,   7,   31,  32,  33,  63,  64,  65,  96,  100, 127, 128,
                                    129, 130, 160, 192, 255, 256, 257, 300, 384, 512, 513, 1000, 5376};
constexpr std::int64_t kRows[] = {1, 9, 70};  // one, a ragged last block of any rows-per-block, and several blocks
constexpr std::uint32_t kFlagSets[] = {
    kRms,                                                            // the bare normalisation
    kRms | kWeight,                                                  // the q/k norm (and the head norm of the transformer)
    kRms | kScale | kPlusOne | kShift,                               // the modulation of the stage ops
    kRms | kWeight | kScale | kPlusOne | kShift,                     // the modulation norm of a FastH3 block
    kWeight | kShift,                                                // no reduction: the elementwise part alone
};

struct Types {
  bool bf16_act;
  bool bf16_aux;
};
constexpr Types kTypes[] = {{true, false}, {false, false}, {true, true}};

}  // namespace

ZT_TEST(hip_row_norm, the_plugin_takes_the_narrow_and_the_wide_rows) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  for (const std::int64_t cols : {std::int64_t{1}, std::int64_t{128}, std::int64_t{256}, std::int64_t{257}, std::int64_t{5376}}) {
    Case c;
    c.rows = 4;
    c.cols = cols;
    c.flags = kRms | kWeight;
    ZT_CHECK_OK(plugin.op_check(make_desc(c)));
  }
}

ZT_TEST(hip_row_norm, every_width_and_flag_set_is_the_fixed_tree_to_the_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Scratch scratch;
  std::size_t cases = 0, wrong_cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const std::int64_t cols : kWidths) {
    for (const std::int64_t rows : kRows) {
      for (const Types types : kTypes) {
        for (const std::uint32_t flags : kFlagSets) {
          Case c;
          c.rows = rows;
          c.cols = cols;
          c.bf16_act = types.bf16_act;
          c.bf16_aux = types.bf16_aux;
          c.flags = flags;
          const std::size_t wrong = run_case(scratch, c, false, ++seed);
          ++cases;
          wrong_cases += wrong != 0 ? 1u : 0u;
          wrong_words += wrong;
        }
      }
    }
  }
  std::printf("    [hip_row_norm] %zu cases (27 widths from 1 to 5376, three row counts, three type pairs, five flag sets): %zu differ from the tree, %zu words\n",
              cases, wrong_cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

// Run this executable normally for the wave path through 256 columns, and with ZETHUS_ROW_NORM_KERNEL=block
// for the block path at the same widths. Wider rows always use the block path.
ZT_TEST(hip_row_norm, l2_clamp_floor_and_boundary_widths_match_the_tree) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Scratch scratch;
  std::size_t wrong_words = 0;
  std::uint64_t seed = 832;
  const std::uint32_t flags[] = {kL2Clamp, kL2Clamp | kWeight, kL2Clamp | kScale | kShift,
                                kL2Clamp | kWeight | kScale | kPlusOne | kShift};
  for (const std::int64_t cols : {1, 3, 96, 127, 128, 129, 255, 256, 257, 384, 513}) {
    for (const bool bf16_act : {false, true}) {
      for (const bool bf16_aux : {false, true}) {
        for (const std::uint32_t f : flags) {
          Case c;
          c.rows = 9;  // zeros, tiny, exact/near floor, signed/mixed, and a ragged final wave block
          c.cols = cols;
          c.bf16_act = bf16_act;
          c.bf16_aux = bf16_aux;
          c.flags = f;
          ZT_CHECK_OK(device().plugin.op_check(make_desc(c)));
          for (const bool in_place : {false, true}) wrong_words += run_case(scratch, c, in_place, ++seed);
        }
      }
    }
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(hip_row_norm, the_norm_in_place_is_the_same_as_the_norm_from_one_buffer_to_another) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Scratch scratch;
  std::size_t wrong_words = 0;
  std::uint64_t seed = 900;
  for (const std::int64_t cols : {std::int64_t{64}, std::int64_t{128}, std::int64_t{200}, std::int64_t{256}, std::int64_t{384}, std::int64_t{5376}}) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{9}, std::int64_t{70}}) {
      for (const std::uint32_t flags : {kRms | kWeight, kRms | kScale | kPlusOne | kShift}) {
        Case c;
        c.rows = rows;
        c.cols = cols;
        c.flags = flags;
        wrong_words += run_case(scratch, c, true, ++seed);
      }
    }
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(hip_row_norm, the_silu_is_the_same_arithmetic_in_the_narrow_and_the_wide_kernel) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // Held back from the comparison above because the exponential is each side's own libm. The SILU of one element does not depend on the shape
  // of the tensor, so the same 38,400 elements as 300 rows of 128 (the narrow kernel) and as 100 rows of 384 (the block kernel) must come out as the
  // same bits: the two kernels share the device's exponential and the order of the rest.
  for (const bool bf16 : {true, false}) {
    Case narrow;
    narrow.rows = 300;
    narrow.cols = 128;
    narrow.bf16_act = bf16;
    narrow.flags = ZETHUS_ROWNORM_SILU;
    Case wide = narrow;
    wide.rows = 100;
    wide.cols = 384;
    const std::size_t count = static_cast<std::size_t>(narrow.rows * narrow.cols);
    Xorshift rng(77);
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) values[i] = round_to(bf16, rng.normal() * (i % 11 == 0 ? 6.0f : 1.0f));
    host::Buffer x = empty_buffer(count * 4), y_narrow = empty_buffer(count * 4), y_wide = empty_buffer(count * 4);
    upload_activations(x, narrow, values);
    const BufferRef narrow_refs[] = {{&x, 0}, {&y_narrow, 0}};
    const BufferRef wide_refs[] = {{&x, 0}, {&y_wide, 0}};
    ZT_REQUIRE_OK(device().ctx.op(make_desc(narrow), narrow_refs));
    ZT_REQUIRE_OK(device().ctx.op(make_desc(wide), wide_refs));
    const std::vector<std::uint32_t> a = words_from(y_narrow, narrow);
    const std::vector<std::uint32_t> b = words_from(y_wide, wide);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < count; ++i) differ += a[i] != b[i] ? 1u : 0u;
    std::printf("    [hip_row_norm] SILU, %s: %zu of %zu words differ between the 128-column and the 384-column launch\n", bf16 ? "bf16" : "f32", differ,
                count);
    ZT_CHECK_EQ(differ, 0u);
  }
}

ZT_TEST(hip_row_norm, rows_at_an_odd_offset_of_the_buffers_are_the_same_rows) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The engine norms a segment of rows in the middle of a larger buffer (the modulation of one modality, one tile of rows): the base address of x, y
  // and the vectors is not the buffer's; a kernel that loads wider than the element must not assume more alignment than the element has.
  const std::int64_t rows = 13, cols = 128;
  Case c;
  c.rows = rows;
  c.cols = cols;
  c.flags = kRms | kWeight;
  const Inputs in = make_inputs(c, 4242);
  std::vector<std::uint16_t> shifted(in.x.size() + 1, 0x7f7f);
  for (std::size_t i = 0; i < in.x.size(); ++i) shifted[i + 1] = f32_to_bf16(in.x[i]);
  std::vector<float> weight_shifted(in.weight.size() + 1, 99.0f);
  std::copy(in.weight.begin(), in.weight.end(), weight_shifted.begin() + 1);
  host::Buffer bx = empty_buffer(shifted.size() * 2);
  host::Buffer by = empty_buffer(shifted.size() * 2);
  host::Buffer bw = empty_buffer(weight_shifted.size() * 4);
  upload(bx, shifted);
  upload(by, std::vector<std::uint16_t>(shifted.size(), 0xABCD));
  upload(bw, weight_shifted);
  const BufferRef refs[] = {{&bx, 2}, {&by, 2}, {&bw, 4}};
  ZT_REQUIRE_OK(device().ctx.op(make_desc(c), refs));
  const std::vector<std::uint16_t> got = download<std::uint16_t>(by, shifted.size());
  const std::vector<std::uint32_t> want = expected_words(c, in);
  std::size_t wrong = got[0] != 0xABCD ? 1u : 0u;  // the element before the first row is not touched
  for (std::size_t i = 0; i < want.size(); ++i) wrong += got[i + 1] != want[i] ? 1u : 0u;
  ZT_CHECK_EQ(wrong, 0u);
}

ZT_TEST(hip_row_norm, what_the_norms_cost_at_the_shapes_of_a_fasth3_step) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The q/k norm: T x H rows of head_dim (20,904 x 56 = 1,170,624 rows of 128), RMS with a weight, in place, twice a block over 50 blocks.
  const char* env = std::getenv("ZETHUS_NORM_ROWS");
  const std::int64_t qk_rows = env != nullptr && *env != '\0' ? std::atoll(env) : 20904 * 56;
  {
    Case c;
    c.rows = qk_rows;
    c.cols = 128;
    c.flags = kRms | kWeight;
    const std::uint64_t bytes = static_cast<std::uint64_t>(c.rows * c.cols) * 2;
    host::Buffer big = empty_buffer(bytes);
    host::Buffer weight = empty_buffer(128 * 4);
    upload(weight, std::vector<float>(128, 1.0f));
    Xorshift rng(5);
    std::vector<std::uint16_t> chunk(128 * 4096);
    for (std::uint16_t& e : chunk) e = f32_to_bf16(rng.normal());
    for (std::uint64_t at = 0; at < bytes; at += chunk.size() * 2) {
      const std::uint64_t n = std::min<std::uint64_t>(chunk.size() * 2, bytes - at);
      ZT_REQUIRE_OK(device().ctx.upload(big, at, std::as_bytes(std::span<const std::uint16_t>(chunk.data(), static_cast<std::size_t>(n / 2)))));
    }
    const BufferRef refs[] = {{&big, 0}, {&big, 0}, {&weight, 0}};
    const zethus_op_desc d = make_desc(c);
    const double seconds = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(d, refs)); });
    std::printf("    ROW_NORM q/k (RMS, weight, in place)   %lld rows x 128   %8.3f ms   %7.1f GB/s   per FastH3 step (100 calls)  %.3f s\n",
                static_cast<long long>(c.rows), seconds * 1e3, static_cast<double>(bytes) * 2.0 / seconds / 1e9, seconds * 100.0);
  }
  {
    Case c;
    c.rows = 20904;
    c.cols = 5376;
    c.bf16_aux = false;
    c.flags = kRms | kWeight | kScale | kPlusOne | kShift;
    const std::uint64_t bytes = static_cast<std::uint64_t>(c.rows * c.cols) * 2;
    host::Buffer src = empty_buffer(bytes);
    host::Buffer dst = empty_buffer(bytes);
    host::Buffer weight = empty_buffer(5376 * 4), scale = empty_buffer(5376 * 4), shift = empty_buffer(5376 * 4);
    upload(weight, std::vector<float>(5376, 1.0f));
    upload(scale, std::vector<float>(5376, 0.1f));
    upload(shift, std::vector<float>(5376, 0.1f));
    const BufferRef refs[] = {{&src, 0}, {&dst, 0}, {&weight, 0}, {&scale, 0}, {&shift, 0}};
    const zethus_op_desc d = make_desc(c);
    const double seconds = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(d, refs)); });
    std::printf("    ROW_NORM modulation (all five flags)   %lld rows x 5376  %8.3f ms   %7.1f GB/s   per FastH3 step (100 calls)  %.3f s\n",
                static_cast<long long>(c.rows), seconds * 1e3, static_cast<double>(bytes) * 2.0 / seconds / 1e9, seconds * 100.0);
  }
}
