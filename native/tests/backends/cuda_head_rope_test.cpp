// CUDA port of hip_head_rope_test.cpp: the same cases, held to the same definitions, against the CUDA plugin. The test drives the plugin through the
// C ABI only (no vendor library, no plugin internals), so what changed from the HIP file is the plugin it loads and the names; nothing was
// loosened. A failure here is the CUDA kernel or its launch, not the case.
//
// HEAD_ROPE (ABI 1.11) on the card, held to the chain it replaces, run on the same card (Z-153, the FastH3 step-time ladder).
//
// The chain is what the H3 block runs for a query or a key head when it has no fused operation (h3_block.cpp: rms_weighted and apply_rope): a
// ROW_NORM with RMS and WEIGHT over tokens * heads rows of head_dim, a GEMM of the same rows against the [head_dim, head_dim] exchange matrix,
// a MUL by the expanded cos, a MUL of the product by the expanded sin, and an ADD, each storing its result in the activation type. HEAD_ROPE
// does all of it in one pass over the tensor and rounds where the chain rounds, so the two have to agree in every bit of every word: the
// latents of a FastH3 job stay what the engine made. This is the test that says so on the card, with whatever kernels the plugin picks for
// each of the five (a wave a row for the narrow rows of the norm, the library's GEMM for the product), at the head widths the model and the
// plugin's limits make interesting, in both storage types, with and without the norm, in place and from one buffer to another, at addresses
// that are not the buffers' own, and with zeros of both signs among the values (where a fused kernel that only computes a * cos - b * sin
// would differ from the chain). The host reference's side of the same claim is head_rope_test.
//
// Also prints what the operation costs at a FastH3 step's shape (T = 20,904 tokens, 56 heads of 128 channels, 48 rotated pairs, called for q
// and for k in each of 50 blocks) next to what the chain costs there.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. ZETHUS_ROPE_TOKENS sets the token count of the timing case.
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

float round_to(bool bf16, float v) { return bf16 ? bf16_to_f32(f32_to_bf16(v)) : v; }

// Tensors as the card sees them: bytes of the storage type, from float32 values that are already exact in it.
std::vector<std::byte> encode(bool bf16, const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * (bf16 ? 2 : 4));
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (bf16) {
      const std::uint16_t bits = f32_to_bf16(values[i]);
      std::memcpy(out.data() + i * 2, &bits, 2);
    } else {
      std::memcpy(out.data() + i * 4, &values[i], 4);
    }
  }
  return out;
}

struct Shape {
  std::int64_t tokens{1}, heads{1}, head_dim{16}, pairs{4};
  bool bf16{true};      // the type of the heads, the tables and the chain's intermediates
  bool aux_bf16{false};  // the type of the norm's weight
  bool norm{true};
  float eps{1e-6f};
};

std::string label(const Shape& s) {
  return std::string(s.bf16 ? "bf16" : "f32") + (s.norm ? (s.aux_bf16 ? "/bf16" : "/f32") : "/-") + " tokens=" + std::to_string(s.tokens) +
         " heads=" + std::to_string(s.heads) + " head_dim=" + std::to_string(s.head_dim) + " pairs=" + std::to_string(s.pairs);
}

zethus_dtype type_of(bool bf16) { return bf16 ? ZETHUS_DTYPE_BF16 : ZETHUS_DTYPE_F32; }

zethus_op_desc rope_desc(const Shape& s) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_HEAD_ROPE;
  d.dtype = type_of(s.bf16);
  d.rows = s.tokens;
  d.cols = s.pairs;
  d.heads = s.heads;
  d.head_dim = s.head_dim;
  if (s.norm) {
    d.flags = ZETHUS_HEAD_ROPE_NORM;
    d.aux_dtype = type_of(s.aux_bf16);
    d.eps = static_cast<double>(s.eps);
  }
  return d;
}

struct Inputs {
  std::vector<float> x, weight, cos, sin;
};

// The values of the host test (head_rope_test): a transformer's heads with outliers and small values, a head of zeros, zeros of both signs in the
// channels the rotation reads and in the ones it leaves alone, angles with an exactly zero cosine or sine, a weight that is zero.
Inputs make_inputs(const Shape& s, std::uint64_t seed, bool specials) {
  Xorshift rng(seed);
  Inputs in;
  const std::int64_t rows = s.tokens * s.heads;
  in.x.resize(static_cast<std::size_t>(rows * s.head_dim));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < s.head_dim; ++c) {
      float v = rng.normal();
      if ((c + r) % 11 == 4) v *= 30.0f;
      if ((c * 5 + r) % 13 == 2) v *= 1e-3f;
      in.x[static_cast<std::size_t>(r * s.head_dim + c)] = round_to(s.bf16, v);
    }
  }
  in.weight.resize(static_cast<std::size_t>(s.head_dim));
  for (float& w : in.weight) w = round_to(s.aux_bf16, 1.0f + 0.25f * rng.normal());
  in.cos.resize(static_cast<std::size_t>(s.tokens * s.pairs));
  in.sin.resize(in.cos.size());
  for (std::size_t i = 0; i < in.cos.size(); ++i) {
    const double angle = rng.unit() * 6.283185307179586;
    in.cos[i] = round_to(s.bf16, static_cast<float>(std::cos(angle)));
    in.sin[i] = round_to(s.bf16, static_cast<float>(std::sin(angle)));
  }
  if (specials) {
    for (std::int64_t r = 0; r < rows; ++r) {
      float* head = in.x.data() + r * s.head_dim;
      head[0] = r % 2 == 0 ? 0.0f : -0.0f;
      head[s.pairs] = r % 3 == 0 ? -0.0f : 0.0f;
      if (s.pairs > 1) head[1] = -0.0f;
      if (s.pairs > 1) head[s.pairs + 1] = 0.0f;
      if (2 * s.pairs < s.head_dim) head[s.head_dim - 1] = r % 2 == 0 ? -0.0f : 0.0f;
    }
    if (rows > 3) std::fill_n(in.x.begin() + 3 * s.head_dim, s.head_dim, 0.0f);
    for (std::size_t i = 0; i < in.cos.size(); i += 5) in.cos[i] = (i / 5) % 2 == 0 ? 0.0f : -0.0f;
    for (std::size_t i = 1; i < in.sin.size(); i += 5) in.sin[i] = (i / 5) % 2 == 0 ? 0.0f : -0.0f;
    in.weight[0] = 0.0f;
    if (s.head_dim > 2) in.weight[2] = -0.0f;
  }
  return in;
}

zethus_op_desc plain_desc(zethus_op_kind kind, bool bf16, std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = type_of(bf16);
  d.rows = rows;
  d.cols = cols;
  return d;
}

// The chain, on the card, over a copy of the heads: returns the bytes it leaves in t.
std::vector<std::byte> run_chain(const Shape& s, const Inputs& in) {
  const std::int64_t rows = s.tokens * s.heads, d = s.head_dim, p = s.pairs, inner = s.heads * d;
  const std::size_t width = s.bf16 ? 2 : 4;
  host::Buffer t = empty_buffer(static_cast<std::uint64_t>(rows * d) * width), sw = empty_buffer(static_cast<std::uint64_t>(rows * d) * width);
  upload_bytes(t, 0, encode(s.bf16, in.x));
  if (s.norm) {
    host::Buffer weight = empty_buffer(static_cast<std::uint64_t>(d) * (s.aux_bf16 ? 2 : 4));
    upload_bytes(weight, 0, encode(s.aux_bf16, in.weight));
    zethus_op_desc norm = plain_desc(ZETHUS_OP_ROW_NORM, s.bf16, rows, d);
    norm.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
    norm.aux_dtype = type_of(s.aux_bf16);
    norm.eps = static_cast<double>(s.eps);
    const BufferRef refs[] = {{&t, 0}, {&t, 0}, {&weight, 0}};
    ZT_REQUIRE_OK(device().ctx.op(norm, refs));
  }

  // the exchange matrix and the expanded tables, as RopeTables::create builds them
  std::vector<float> swap(static_cast<std::size_t>(d * d), 0.0f);
  for (std::int64_t i = 0; i < p; ++i) {
    swap[static_cast<std::size_t>((i + p) * d + i)] = -1.0f;
    swap[static_cast<std::size_t>(i * d + (i + p))] = 1.0f;
  }
  std::vector<float> cos_ext(static_cast<std::size_t>(s.tokens * inner), 1.0f), sin_ext(static_cast<std::size_t>(s.tokens * inner), 0.0f);
  for (std::int64_t token = 0; token < s.tokens; ++token) {
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t i = 0; i < p; ++i) {
        const float c = in.cos[static_cast<std::size_t>(token * p + i)], sn = in.sin[static_cast<std::size_t>(token * p + i)];
        const std::size_t at = static_cast<std::size_t>(token * inner + h * d + i);
        cos_ext[at] = cos_ext[at + static_cast<std::size_t>(p)] = c;
        sin_ext[at] = sin_ext[at + static_cast<std::size_t>(p)] = sn;
      }
    }
  }
  host::Buffer swap_buffer = empty_buffer(static_cast<std::uint64_t>(d * d) * width), cos_buffer = empty_buffer(cos_ext.size() * width),
               sin_buffer = empty_buffer(sin_ext.size() * width);
  upload_bytes(swap_buffer, 0, encode(s.bf16, swap));
  upload_bytes(cos_buffer, 0, encode(s.bf16, cos_ext));
  upload_bytes(sin_buffer, 0, encode(s.bf16, sin_ext));

  zethus_gemm_desc g = host::make_gemm_desc();
  g.m = rows;
  g.n = d;
  g.k = d;
  g.batch = 1;
  g.a_type = g.b_type = g.c_type = type_of(s.bf16);
  g.compute_type = ZETHUS_DTYPE_F32;
  g.lda = g.ldb = g.ldc = d;
  g.alpha = 1.0;
  g.beta = 0.0;
  ZT_REQUIRE_OK(device().ctx.gemm(g, {&t, 0}, {&swap_buffer, 0}, {&sw, 0}));  // sw = t . swap

  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, s.bf16, s.tokens, inner), add = plain_desc(ZETHUS_OP_ADD, s.bf16, s.tokens, inner);
  const BufferRef t_cos[] = {{&t, 0}, {&cos_buffer, 0}, {&t, 0}}, sw_sin[] = {{&sw, 0}, {&sin_buffer, 0}, {&sw, 0}}, t_sw[] = {{&t, 0}, {&sw, 0}, {&t, 0}};
  ZT_REQUIRE_OK(device().ctx.op(mul, t_cos));
  ZT_REQUIRE_OK(device().ctx.op(mul, sw_sin));
  ZT_REQUIRE_OK(device().ctx.op(add, t_sw));
  return download_bytes(t, 0, static_cast<std::size_t>(rows * d) * width);
}

// HEAD_ROPE on the card; the tensors sit `offset` bytes into buffers of their own (the base address of a rope table or a q tensor is not the
// buffer's: the engine passes slices), and the elements before and after are guards.
std::vector<std::byte> run_fused(const Shape& s, const Inputs& in, bool in_place, std::uint64_t offset = 0) {
  const std::size_t width = s.bf16 ? 2 : 4;
  const std::uint64_t head_bytes = static_cast<std::uint64_t>(s.tokens * s.heads * s.head_dim) * width;
  const std::uint64_t guard = 16 + offset;
  const auto padded = [&](std::uint64_t bytes) { return empty_buffer(bytes + 2 * guard); };
  host::Buffer x = padded(head_bytes), y = padded(head_bytes), weight = padded(static_cast<std::uint64_t>(s.head_dim) * (s.aux_bf16 ? 2 : 4)),
               cos = padded(in.cos.size() * width), sin = padded(in.sin.size() * width);
  const auto fill_guard = [&](const host::Buffer& b, std::uint64_t bytes) {
    upload_bytes(b, 0, std::vector<std::byte>(static_cast<std::size_t>(bytes + 2 * guard), std::byte{0xC3}));
  };
  fill_guard(x, head_bytes);
  fill_guard(y, head_bytes);
  fill_guard(weight, static_cast<std::uint64_t>(s.head_dim) * (s.aux_bf16 ? 2 : 4));
  fill_guard(cos, in.cos.size() * width);
  fill_guard(sin, in.sin.size() * width);
  upload_bytes(x, guard, encode(s.bf16, in.x));
  upload_bytes(weight, guard, encode(s.aux_bf16, in.weight));
  upload_bytes(cos, guard, encode(s.bf16, in.cos));
  upload_bytes(sin, guard, encode(s.bf16, in.sin));

  std::vector<BufferRef> refs = {{&x, guard}, {in_place ? &x : &y, guard}};
  if (s.norm) refs.push_back({&weight, guard});
  refs.push_back({&cos, guard});
  refs.push_back({&sin, guard});
  ZT_REQUIRE_OK(device().ctx.op(rope_desc(s), std::span<const BufferRef>(refs)));

  const host::Buffer& out = in_place ? x : y;
  const std::vector<std::byte> all = download_bytes(out, 0, static_cast<std::size_t>(head_bytes + 2 * guard));
  // the guard bytes around the result are untouched
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < guard; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < guard; ++i) touched += all[static_cast<std::size_t>(guard + head_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  if (touched != 0) {
    std::printf("    [cuda_head_rope] %s: %zu guard bytes around the result were written\n", label(s).c_str(), touched);
  }
  ZT_CHECK_EQ(touched, 0u);
  return std::vector<std::byte>(all.begin() + static_cast<std::ptrdiff_t>(guard), all.begin() + static_cast<std::ptrdiff_t>(guard + head_bytes));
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
std::size_t compare_with_chain(const Shape& s, const Inputs& in, bool in_place, std::uint64_t offset = 0) {
  const std::vector<std::byte> want = run_chain(s, in);
  const std::vector<std::byte> got = run_fused(s, in, in_place, offset);
  std::size_t first = 0;
  const std::size_t wrong = differing_words(s, got, want, &first);
  if (wrong != 0) {
    std::printf("    [cuda_head_rope] %s%s: %zu of %zu words differ from the chain, the first at %zu (card %08x = %.9g, chain %08x = %.9g)\n",
                label(s).c_str(), in_place ? " in place" : "", wrong, want.size() / (s.bf16 ? 2u : 4u), first,
                bits_of(word_value(s, got, first)), static_cast<double>(word_value(s, got, first)), bits_of(word_value(s, want, first)),
                static_cast<double>(word_value(s, want, first)));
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
    // tokens, heads, head_dim, pairs, bf16, aux_bf16, norm, eps
    {9, 2, 16, 5, true, false, true, 1e-5f},       // a narrow head, partly rotated
    {9, 2, 16, 8, true, true, true, 1e-6f},        // every channel of the head rotated, a bf16 weight
    {77, 3, 128, 48, true, false, true, 1e-6f},    // FastH3's heads, many blocks and a ragged last one
    {77, 3, 128, 48, false, false, true, 1e-6f},   // FastH3's heads in float32
    {5, 1, 2, 1, true, false, true, 1e-6f},        // the smallest head there is
    {33, 2, 64, 20, true, false, false, 0.0f},     // the rotation alone
    {33, 2, 64, 20, false, false, false, 0.0f},    // the rotation alone, float32
    {13, 3, 100, 33, true, false, true, 1e-6f},    // four slots a lane, the last lane of the head half empty
    {13, 3, 129, 64, true, false, true, 1e-6f},    // one past 128: eight slots a lane
    {7, 2, 200, 70, false, true, true, 1e-6f},     // seven of the eight slots used
    {7, 2, 256, 128, true, false, true, 1e-6f},    // the widest head the plugin takes, all of it rotated
    {23, 1, 96, 1, false, true, true, 1e-6f},      // one pair of 96 channels
};

}  // namespace

ZT_TEST(cuda_head_rope, the_plugin_takes_the_heads_of_the_model_and_refuses_the_wide_ones) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  for (const Shape& s : kShapes) ZT_CHECK_OK(plugin.op_check(rope_desc(s)));
  Shape wide;
  wide.head_dim = 512;
  wide.pairs = 100;
  ZT_CHECK_ERR(plugin.op_check(rope_desc(wide)), Errc::Unsupported);
}

ZT_TEST(cuda_head_rope, every_shape_is_the_chain_to_the_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t cases = 0, wrong_cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const std::size_t wrong = compare_with_chain(s, in, false);
      ++cases;
      wrong_cases += wrong != 0 ? 1u : 0u;
      wrong_words += wrong;
    }
  }
  std::printf("    [cuda_head_rope] %zu cases (%zu shapes, with and without zeros of both signs): %zu differ from the chain, %zu words\n", cases,
              std::size(kShapes), wrong_cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_head_rope, in_place_is_the_same_as_from_one_buffer_to_another) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t wrong_words = 0;
  std::uint64_t seed = 500;
  for (const Shape& s : kShapes) {
    const Inputs in = make_inputs(s, ++seed, true);
    const std::vector<std::byte> apart = run_fused(s, in, false), inplace = run_fused(s, in, true);
    wrong_words += differing_words(s, apart, inplace);
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_head_rope, tensors_at_odd_offsets_are_the_same_tensors) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The engine hands the operation slices of larger buffers: the base address of x, the weight and the tables is not the buffer's, and a kernel
  // that loads wider than the element must not assume more alignment than the element has.
  std::size_t wrong_words = 0;
  std::uint64_t seed = 700;
  for (const Shape& s : {kShapes[0], kShapes[2], kShapes[7], kShapes[9]}) {
    const Inputs in = make_inputs(s, ++seed, true);
    for (const std::uint64_t offset : {std::uint64_t{4}, std::uint64_t{12}, std::uint64_t{20}}) {  // whole words of both types, never 16-byte aligned
      // the chain is always at offset 0: a result that depended on the address would differ from it
      wrong_words += compare_with_chain(s, in, false, offset);
      wrong_words += compare_with_chain(s, in, true, offset);
    }
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_head_rope, what_it_costs_at_the_shapes_of_a_fasth3_step) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const char* env = std::getenv("ZETHUS_ROPE_TOKENS");
  const std::int64_t tokens = env != nullptr && *env != '\0' ? std::atoll(env) : 20904;
  Shape s;
  s.tokens = tokens;
  s.heads = 56;
  s.head_dim = 128;
  s.pairs = 48;
  s.bf16 = true;
  s.aux_bf16 = false;
  s.norm = true;
  const std::int64_t rows = tokens * s.heads, inner = s.heads * s.head_dim;
  const std::uint64_t head_bytes = static_cast<std::uint64_t>(rows * s.head_dim) * 2, table_bytes = static_cast<std::uint64_t>(tokens * s.pairs) * 2;
  host::Buffer t = empty_buffer(head_bytes), weight = empty_buffer(128 * 4), cos = empty_buffer(table_bytes), sin = empty_buffer(table_bytes);
  {
    Xorshift rng(5);
    std::vector<float> chunk(128 * 4096);
    for (float& e : chunk) e = round_to(true, rng.normal());
    const std::vector<std::byte> encoded = encode(true, chunk);
    for (std::uint64_t at = 0; at < head_bytes; at += encoded.size()) {
      const std::uint64_t n = std::min<std::uint64_t>(encoded.size(), head_bytes - at);
      ZT_REQUIRE_OK(device().ctx.upload(t, at, std::span<const std::byte>(encoded.data(), static_cast<std::size_t>(n))));
    }
    upload_bytes(weight, 0, encode(false, std::vector<float>(128, 1.0f)));
    std::vector<float> angles(static_cast<std::size_t>(tokens * s.pairs));
    for (float& a : angles) a = round_to(true, static_cast<float>(rng.unit() * 2.0 - 1.0));
    upload_bytes(cos, 0, encode(true, angles));
    upload_bytes(sin, 0, encode(true, angles));
  }
  const BufferRef fused_refs[] = {{&t, 0}, {&t, 0}, {&weight, 0}, {&cos, 0}, {&sin, 0}};
  const zethus_op_desc fused_desc = rope_desc(s);
  const double fused = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(fused_desc, fused_refs)); });
  std::printf("    HEAD_ROPE q/k (norm, rotation, in place)  %lld tokens x 56 heads x 128   %8.3f ms   %7.1f GB/s   per FastH3 step (100 calls)  %.3f s\n",
              static_cast<long long>(tokens), fused * 1e3, static_cast<double>(head_bytes) * 2.0 / fused / 1e9, fused * 100.0);

  // the chain at the same shape: ROW_NORM, the exchange product, MUL, MUL, ADD
  host::Buffer sw = empty_buffer(head_bytes), swap_buffer = empty_buffer(128 * 128 * 2), cos_ext = empty_buffer(static_cast<std::uint64_t>(tokens * inner) * 2),
               sin_ext = empty_buffer(static_cast<std::uint64_t>(tokens * inner) * 2);
  {
    std::vector<float> swap(128 * 128, 0.0f);
    for (std::int64_t i = 0; i < s.pairs; ++i) {
      swap[static_cast<std::size_t>((i + s.pairs) * 128 + i)] = -1.0f;
      swap[static_cast<std::size_t>(i * 128 + (i + s.pairs))] = 1.0f;
    }
    upload_bytes(swap_buffer, 0, encode(true, swap));
  }
  zethus_op_desc norm = plain_desc(ZETHUS_OP_ROW_NORM, true, rows, 128);
  norm.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
  norm.aux_dtype = ZETHUS_DTYPE_F32;
  norm.eps = 1e-6;
  zethus_gemm_desc g = host::make_gemm_desc();
  g.m = rows;
  g.n = 128;
  g.k = 128;
  g.batch = 1;
  g.a_type = g.b_type = g.c_type = ZETHUS_DTYPE_BF16;
  g.compute_type = ZETHUS_DTYPE_F32;
  g.lda = g.ldb = g.ldc = 128;
  g.alpha = 1.0;
  g.beta = 0.0;
  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, true, tokens, inner), add = plain_desc(ZETHUS_OP_ADD, true, tokens, inner);
  const BufferRef norm_refs[] = {{&t, 0}, {&t, 0}, {&weight, 0}}, t_cos[] = {{&t, 0}, {&cos_ext, 0}, {&t, 0}},
                  sw_sin[] = {{&sw, 0}, {&sin_ext, 0}, {&sw, 0}}, t_sw[] = {{&t, 0}, {&sw, 0}, {&t, 0}};
  const auto timed = [&](const char* name, const std::function<void()>& call) {
    const double seconds = seconds_per_call(10, call);
    std::printf("      %-22s %8.3f ms   per FastH3 step (100 calls)  %.3f s\n", name, seconds * 1e3, seconds * 100.0);
    return seconds;
  };
  std::printf("    the chain it replaces, at the same shape:\n");
  double total = 0.0;
  total += timed("ROW_NORM", [&] { ZT_REQUIRE_OK(device().ctx.op(norm, norm_refs)); });
  total += timed("GEMM, exchange", [&] { ZT_REQUIRE_OK(device().ctx.gemm(g, {&t, 0}, {&swap_buffer, 0}, {&sw, 0})); });
  total += timed("MUL cos", [&] { ZT_REQUIRE_OK(device().ctx.op(mul, t_cos)); });
  total += timed("MUL sin", [&] { ZT_REQUIRE_OK(device().ctx.op(mul, sw_sin)); });
  total += timed("ADD", [&] { ZT_REQUIRE_OK(device().ctx.op(add, t_sw)); });
  std::printf("      %-22s %8.3f ms   per FastH3 step (100 calls)  %.3f s   (HEAD_ROPE %.1f%% of it)\n", "the five", total * 1e3, total * 100.0,
              100.0 * fused / total);
}
