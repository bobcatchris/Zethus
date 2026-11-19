// CUDA port of hip_convert_rows_test.cpp: the same cases, held to the same definitions, against the CUDA plugin. The test drives the plugin through the
// C ABI only (no vendor library, no plugin internals), so what changed from the HIP file is the plugin it loads and the names; nothing was
// loosened (one conditional casts the flag enum, so the file builds under GCC 13 -Werror). A failure here is the CUDA kernel or its
// launch, not the case.
//
// CONVERT_ROWS (ABI 1.14) on the card, held to the definition the host test holds the reference to (Z-153, the FastH3 step-time ladder).
//
// The operation takes a matrix between float32 and bfloat16, with an optional per-column affine step (x * factor + shift: two float32 operations,
// each rounded) on the way. It replaces what the H3 transformer did on the host for the rows that cross between the two types: the embeddings
// (float32 on the card) downloaded, rounded to bf16 on the host and uploaded into the residual stream, and the head's normalised rows (bf16 on the
// card) downloaded, widened and modulated on the host and uploaded again as float32, each of them a stall of the whole card. The test uses the
// inputs and the definition of convert_rows_cases.hpp, which the host reference is held to by convert_rows_test, so card, reference and definition
// agree in every bit of every word (the payload of a NaN that the affine step itself yields excepted: it is the processor's own).
//
// What is run: every pair of storage types with and without the affine step, at widths that take the four-columns-a-thread path and ones that do
// not, over ordinary values and over the ones that give a conversion trouble (zeros and infinities of both signs, NaNs, denormals, the ties of the
// rounding, the largest finite values); tensors at addresses that are not their buffers' own (which turn the wide loads off) with guard bytes around
// the result; and the case where a fused multiply-add would give another answer than the two operations the definition has.
//
// Also prints what the operation costs at the two shapes a FastH3 step converts (T = 20,904 rows of the hidden width 5376) next to what the host
// round trip it replaces cost in a step.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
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

#include "convert_rows_cases.hpp"
#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace convert_rows_cases;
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

zethus_dtype type_of(DType type) { return static_cast<zethus_dtype>(type); }

zethus_op_desc convert_desc(const Shape& s) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_CONVERT_ROWS;
  d.flags = s.affine ? static_cast<std::uint32_t>(ZETHUS_CONVERT_AFFINE) : 0u;
  d.dtype = type_of(s.to);
  d.aux_dtype = type_of(s.from);
  d.rows = s.rows;
  d.cols = s.cols;
  return d;
}

// The operation on the card; every tensor sits at its own offset (in bytes) into a buffer of its own (the engine passes slices of larger buffers, and
// the wide loads are only for 16-byte aligned addresses), and the bytes before and after are guards. Offsets that are not multiples of 16 turn the
// wide path off.
struct Offsets {
  std::uint64_t src{0}, dst{0}, factor{0}, shift{0};
};

std::vector<std::byte> run_card(const Shape& s, const Inputs& in, const Offsets& at = {}) {
  const std::size_t n = static_cast<std::size_t>(s.rows * s.cols);
  constexpr std::uint64_t kGuard = 64;
  const auto padded = [&](std::uint64_t bytes, std::uint64_t offset) {
    host::Buffer b = empty_buffer(bytes + offset + 2 * kGuard);
    upload_bytes(b, 0, std::vector<std::byte>(static_cast<std::size_t>(bytes + offset + 2 * kGuard), std::byte{0xC3}));
    return b;
  };
  host::Buffer src = padded(in.src.size(), at.src), dst = padded(n * word_size(s.to), at.dst);
  upload_bytes(src, kGuard + at.src, in.src);
  host::Buffer factor = padded(s.affine ? in.factor.size() * 4 : 0, at.factor), shift = padded(s.affine ? in.shift.size() * 4 : 0, at.shift);
  if (s.affine) {
    upload_bytes(factor, kGuard + at.factor, encode_f32(in.factor));
    upload_bytes(shift, kGuard + at.shift, encode_f32(in.shift));
  }
  const BufferRef plain[] = {{&src, kGuard + at.src}, {&dst, kGuard + at.dst}};
  const BufferRef affine[] = {{&src, kGuard + at.src}, {&dst, kGuard + at.dst}, {&factor, kGuard + at.factor}, {&shift, kGuard + at.shift}};
  if (s.affine) {
    ZT_REQUIRE_OK(device().ctx.op(convert_desc(s), affine));
  } else {
    ZT_REQUIRE_OK(device().ctx.op(convert_desc(s), plain));
  }

  const std::uint64_t result_bytes = n * word_size(s.to);
  const std::vector<std::byte> all = download_bytes(dst, 0, static_cast<std::size_t>(result_bytes + at.dst + 2 * kGuard));
  // the bytes around the result are untouched
  std::size_t touched = 0;
  for (std::uint64_t i = 0; i < kGuard + at.dst; ++i) touched += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = 0; i < kGuard; ++i) touched += all[static_cast<std::size_t>(kGuard + at.dst + result_bytes + i)] != std::byte{0xC3} ? 1u : 0u;
  if (touched != 0) std::printf("    [cuda_convert_rows] %s: %zu guard bytes around the result were written\n", label(s).c_str(), touched);
  ZT_CHECK_EQ(touched, 0u);
  // and the operands are as they were
  const std::vector<std::byte> source_back = download_bytes(src, kGuard + at.src, in.src.size());
  ZT_CHECK(source_back == in.src);
  return std::vector<std::byte>(all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.dst),
                                all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.dst + result_bytes));
}

// Compares the card with the definition; returns how many words differ.
std::size_t compare_with_definition(const Shape& s, const Inputs& in, const Offsets& at = {}) {
  const Expected want = definition(s, in);
  const std::vector<std::byte> got = run_card(s, in, at);
  std::size_t first = 0;
  const std::size_t wrong = differing_words(s, got, want, &first);
  if (wrong != 0) {
    std::printf("    [cuda_convert_rows] %s: %zu of %zu words differ from the definition, the first at %zu (card %08x, definition %08x)\n", label(s).c_str(),
                wrong, want.bits.size(), first, word_bits(s, got, first), want.bits[first]);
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

}  // namespace

ZT_TEST(cuda_convert_rows, the_plugin_takes_the_shapes_of_the_model) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  for (const Shape& s : shapes()) ZT_CHECK_OK(plugin.op_check(convert_desc(s)));
  // F16 is not something the kernels read or produce, on either side
  zethus_op_desc d = convert_desc({});
  d.dtype = ZETHUS_DTYPE_F16;
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
  d = convert_desc({});
  d.aux_dtype = ZETHUS_DTYPE_F16;
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
}

ZT_TEST(cuda_convert_rows, every_shape_is_the_definition_to_the_bit) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t cases = 0, wrong_cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : shapes()) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const std::size_t wrong = compare_with_definition(s, in);
      ++cases;
      wrong_cases += wrong != 0 ? 1u : 0u;
      wrong_words += wrong;
    }
  }
  std::printf("    [cuda_convert_rows] %zu cases (%zu shapes, with and without the awkward values): %zu differ from the definition, %zu words\n", cases,
              shapes().size(), wrong_cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_convert_rows, a_fused_multiply_add_would_give_another_answer_and_the_card_gives_the_two_roundings) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t wrong_words = 0;
  for (const DType from : {DType::F32, DType::BF16}) {
    for (const DType to : {DType::F32, DType::BF16}) {
      for (const std::int64_t cols : {16, 7, 1001}) {  // the wide path and the narrow one
        Shape s;
        s.rows = 3;
        s.cols = cols;
        s.from = from;
        s.to = to;
        s.affine = true;
        const Inputs in = fused_trap_inputs(s);
        const std::vector<std::byte> got = run_card(s, in);
        for (std::size_t i = 0; i < static_cast<std::size_t>(s.rows * s.cols); ++i) {
          if (word_bits(s, got, i) != 0u) {
            if (wrong_words == 0) {
              std::printf("    [cuda_convert_rows] %s: word %zu is %08x where the two roundings give +0 (a fused multiply-add gives the rounding error)\n",
                          label(s).c_str(), i, word_bits(s, got, i));
            }
            ++wrong_words;
          }
        }
      }
    }
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_convert_rows, tensors_at_odd_offsets_are_the_same_tensors) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The engine hands the operation slices of larger buffers (a video's rows start part way into the residual stream): the base address of a tensor is
  // not the buffer's, and the wide path is only for 16-byte aligned ones. Every combination of one misaligned tensor, and all of them misaligned, takes
  // the narrow path and gives the same words.
  std::size_t wrong_words = 0;
  std::uint64_t seed = 700;
  const std::vector<Shape> all = shapes();
  for (const Shape& s : all) {
    if (s.rows * s.cols > 4000 || s.cols % 4 != 0) continue;  // the ones the wide path would take if the addresses allowed it
    const Inputs in = make_inputs(s, ++seed, true);
    const std::uint64_t unit = word_size(s.from);
    const Offsets cases[] = {
        {unit, word_size(s.to), 4, 4},  // all of them by one element (and the vectors by one word)
        {0, word_size(s.to), 0, 0},     // only the result
        {unit, 0, 0, 0},                // only the source
        {0, 0, 4, 0},                   // only the factors
        {0, 0, 0, 4},                   // only the shifts
        {8, 8, 8, 8},                   // eight bytes: aligned for the narrow loads, not for the wide ones
        {16, 32, 48, 64},               // aligned, at different distances from the buffers' bases
    };
    for (const Offsets& at : cases) wrong_words += compare_with_definition(s, in, at);
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_convert_rows, what_it_costs_at_the_shapes_of_a_fasth3_step) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const char* env = std::getenv("ZETHUS_CONVERT_ROWS_TOKENS");
  const std::int64_t tokens = env != nullptr && *env != '\0' ? std::atoll(env) : 20904;
  constexpr std::int64_t kHidden = 5376;
  const std::uint64_t elements = static_cast<std::uint64_t>(tokens) * kHidden;

  host::Buffer wide = empty_buffer(elements * 4), narrow = empty_buffer(elements * 2), factor = empty_buffer(kHidden * 4), shift = empty_buffer(kHidden * 4);
  {
    Rng rng(5);
    std::vector<float> chunk(1 << 20);
    for (float& e : chunk) e = rng.normal();
    const std::vector<std::byte> bytes = encode_f32(chunk);
    for (std::uint64_t at = 0; at < elements * 4; at += bytes.size()) {
      const std::uint64_t count = std::min<std::uint64_t>(bytes.size(), elements * 4 - at);
      ZT_REQUIRE_OK(device().ctx.upload(wide, at, std::span<const std::byte>(bytes.data(), static_cast<std::size_t>(count))));
    }
    std::vector<float> v(kHidden);
    for (float& e : v) e = 1.0f + 0.3f * rng.normal();
    upload_bytes(factor, 0, encode_f32(v));
    for (float& e : v) e = 0.5f * rng.normal();
    upload_bytes(shift, 0, encode_f32(v));
  }
  // the embeddings into the residual stream: float32 to bf16
  Shape embed;
  embed.rows = tokens;
  embed.cols = kHidden;
  embed.from = DType::F32;
  embed.to = DType::BF16;
  const BufferRef embed_refs[] = {{&wide, 0}, {&narrow, 0}};
  const zethus_op_desc embed_desc = convert_desc(embed);
  const double to_bf16 = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(embed_desc, embed_refs)); });
  std::printf("    CONVERT_ROWS f32 -> bf16            %lld x %lld   %8.3f ms   %7.1f GB/s   (the embeddings, once a step)\n", static_cast<long long>(tokens),
              static_cast<long long>(kHidden), to_bf16 * 1e3, static_cast<double>(elements) * 6.0 / to_bf16 / 1e9);
  // the head's rows into float32 with the modulation: bf16 to float32, affine
  Shape head;
  head.rows = tokens;
  head.cols = kHidden;
  head.from = DType::BF16;
  head.to = DType::F32;
  head.affine = true;
  const BufferRef head_refs[] = {{&narrow, 0}, {&wide, 0}, {&factor, 0}, {&shift, 0}};
  const zethus_op_desc head_desc = convert_desc(head);
  const double to_f32 = seconds_per_call(10, [&] { ZT_REQUIRE_OK(device().ctx.op(head_desc, head_refs)); });
  std::printf("    CONVERT_ROWS bf16 -> f32, affine    %lld x %lld   %8.3f ms   %7.1f GB/s   (the head's rows, once a step)\n", static_cast<long long>(tokens),
              static_cast<long long>(kHidden), to_f32 * 1e3, static_cast<double>(elements) * 6.0 / to_f32 / 1e9);
  std::printf("    the two together: %.3f ms a step (the host round trips they replace were 0.11 to 0.13 s each)\n", (to_bf16 + to_f32) * 1e3);
}
