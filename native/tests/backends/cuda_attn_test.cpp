// FLASH_ATTN and VEDA_SPARSE_ATTN (ABI 1.4) of the CUDA plugin: zethus_flash_fwd_bf16, zethus_flash_fwd_d64_bf16 (heads of 64, ABI 1.17) and
// zethus_veda_fwd_bf16 in zethus_attn_kernels.cu, launched by zethus_attn_cuda.cpp, driven through the C ABI the way the core drives it (a descriptor,
// the buffers in the ABI's order, the output read back).
//
// What is held, and how hard. The ABI leaves the order of accumulation, the rounding of the probabilities to bf16 before the second product and
// exp2's last bit to the backend for FLASH_ATTN, so that kernel is NOT bit-identical to anything else; it is held to two independent yardsticks:
//
//   * the host reference (zethus::backend::host_flash_attn), which models the kernels' arithmetic (bf16 probabilities, float32 sums in the
//     kernels' operation order) and is the definition the ABI points at;
//   * an exact double-precision softmax attention written in this file, with no bf16 probabilities and no blocking at all. A kernel that
//     agrees with the reference only because both share a mistake would not agree with this.
//
// VEDA_SPARSE_ATTN is different: the ABI defines it bit for bit by the engine's Triton kernel, and that claim is cuda_veda_oracle_test's (it launches
// the cubin Triton emits for the card next to the plugin's kernel and compares every byte). The cases here are the same two yardsticks for the sparse
// operation, with no dependence on a generated cubin: they run wherever the card does, and they are what finds a table, a stride or a ragged-tile
// mistake in a machine that has not built the oracle.
//
// The shapes are the ragged ones that find kernel bugs: query rows that are not a tile, keys that are not a block of 64 (the tail is masked),
// one key, a batch with different query and key rows, a row stride wider than the heads (the gap must be neither read nor written), sharply
// peaked softmax (the running maximum grows between blocks), and a buffer that is 16-byte but not 256-byte aligned. A buffer that is not 16-byte
// aligned is refused by name, not computed wrongly. For the sparse operation: tiles of 1, 31, 32, 33, 64, 127 and 0 real rows, lists that are empty,
// a selection table dense and interleaved, entries past a list's count that are not tiles.
//
// The data is synthetic (a fixed xorshift stream): nothing here depends on a golden from another machine. The device cases skip themselves (exit
// 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. The benchmark case also needs ZETHUS_FLASH_BENCH=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/host_attn.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "veda_case.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;

constexpr std::int64_t kHeadDim = backend::kAttnHeadDim;

// The bounds the kernel is held to; the measured values are printed by every case so a drift is visible long before it reaches a bound.
// The probabilities are rounded to bf16 (8 significant bits) before the second product, so the exact answer is out of reach by design: a relative
// L2 error of about 2^-9 / sqrt(keys that matter) is the floor, and the bound sits a factor of a few above what is measured.
constexpr double kHostRelL2 = 3e-3;   // against the host reference, which rounds the probabilities the same way
constexpr double kExactRelL2 = 4e-3;  // against the exact double-precision softmax

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

bool lease_held() { return zt::gpu_lease_held(); }

struct Noise {
  std::uint32_t state;
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  // A value in [-scale, scale] with 2001 distinct steps.
  float value(float scale) { return static_cast<float>(static_cast<std::int32_t>(next() % 2001u) - 1000) / 1000.0f * scale; }
};

host::Buffer allocate(host::Context& ctx, std::uint64_t bytes) {
  Result<host::Buffer> buffer = ctx.allocate(bytes);
  if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
  return std::move(buffer).value();
}

// A device buffer holding `data` starting `offset_bytes` into it (the bytes before the offset hold 0xA5), with a guard of 64 bytes after.
struct Placed {
  host::Buffer buffer;
  std::uint64_t offset{0};
};

Placed place(host::Context& ctx, const void* data, std::size_t size, std::uint64_t offset_bytes) {
  std::vector<std::byte> staged(offset_bytes + size + 64, std::byte{0xA5});
  if (size > 0) std::memcpy(staged.data() + offset_bytes, data, size);
  Placed placed{allocate(ctx, staged.size()), offset_bytes};
  ZT_REQUIRE_OK(ctx.upload(placed.buffer, 0, std::span<const std::byte>(staged)));
  return placed;
}

template <class T>
Placed place(host::Context& ctx, const std::vector<T>& v, std::uint64_t offset_bytes) {
  return place(ctx, v.data(), v.size() * sizeof(T), offset_bytes);
}

template <class T>
std::vector<T> fetch(host::Context& ctx, const Placed& placed, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(ctx.download(placed.buffer, placed.offset, std::span<std::byte>(reinterpret_cast<std::byte*>(out.data()), count * sizeof(T))));
  return out;
}

host::BufferRef ref(Placed& placed) { return host::BufferRef{&placed.buffer, placed.offset}; }

// The descriptor of one dense call: `rows` query rows and `key_rows` key rows per sequence, `batch` sequences.
zethus_op_desc flash_desc(const backend::AttnGeometry& g) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.rows = g.query_rows;
  d.heads = g.heads;
  d.head_dim = g.head_dim;
  d.scalar = static_cast<double>(g.scale_log2e);  // the ABI's double holds a float32 exactly
  d.attn_batch = g.batch;
  d.attn_key_rows = g.key_rows;
  d.attn_row_stride = g.slot_stride;
  d.attn_head_group = 0;  // the backend chooses
  return d;
}

backend::AttnGeometry geometry_of(std::int64_t heads, std::int64_t query_rows, std::int64_t key_rows, std::int64_t batch, std::int64_t row_pad,
                                  std::int64_t head_dim = kHeadDim) {
  backend::AttnGeometry g;
  g.heads = heads;
  g.query_rows = query_rows;
  g.query_tiles = (query_rows + backend::kAttnTile - 1) / backend::kAttnTile;
  g.key_rows = key_rows;
  g.batch = batch;
  g.head_dim = head_dim;
  g.slot_stride = heads * head_dim + row_pad;
  g.scale_log2e = backend::attn_scale_log2e(head_dim);
  g.head_group = 1;
  return g;
}

struct FlashCase {
  const char* name;
  std::int64_t heads;
  std::int64_t query_rows;
  std::int64_t key_rows;
  std::int64_t batch{1};
  std::int64_t row_pad{0};   // elements a row is wider than its heads (a multiple of 8)
  float amplitude{1.0f};     // q, k and v are uniform in [-amplitude, amplitude]: 1 is a soft softmax, 4 a sharply peaked one
  std::uint32_t seed{1};
  std::uint64_t offset_bytes{0};  // where in its buffer each of q, k, v and out starts
  std::int64_t head_dim{kHeadDim};  // 128, or 64 (ABI 1.17)
};

// Exact softmax attention in double precision for one (sequence, head, query row): the 128 channels of its output row, no bf16 probabilities, no blocking.
void exact_row(const backend::AttnGeometry& g, const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& k, const std::vector<std::uint16_t>& v,
               std::int64_t b, std::int64_t h, std::int64_t i, double* out) {
  const std::int64_t stride = g.slot_stride;
  const std::int64_t hd = g.head_dim;
  const std::int64_t key_rows = backend::attn_key_rows(g);
  const double scale = static_cast<double>(g.scale_log2e);
  const std::uint16_t* qrow = q.data() + (b * g.query_rows + i) * stride + h * hd;
  std::vector<double> score(static_cast<std::size_t>(key_rows));
  double maximum = -INFINITY;
  for (std::int64_t j = 0; j < key_rows; ++j) {
    const std::uint16_t* krow = k.data() + (b * key_rows + j) * stride + h * hd;
    double dot = 0.0;
    for (std::int64_t d = 0; d < hd; ++d) dot += static_cast<double>(bf16_to_f32(qrow[d])) * static_cast<double>(bf16_to_f32(krow[d]));
    score[static_cast<std::size_t>(j)] = dot * scale;
    maximum = std::max(maximum, score[static_cast<std::size_t>(j)]);
  }
  double sum = 0.0;
  std::fill(out, out + hd, 0.0);
  for (std::int64_t j = 0; j < key_rows; ++j) {
    const double p = std::exp2(score[static_cast<std::size_t>(j)] - maximum);
    sum += p;
    const std::uint16_t* vrow = v.data() + (b * key_rows + j) * stride + h * hd;
    for (std::int64_t d = 0; d < hd; ++d) out[d] += p * static_cast<double>(bf16_to_f32(vrow[d]));
  }
  for (std::int64_t d = 0; d < hd; ++d) out[d] /= sum;
}

// The whole output, over the layout's own elements. Elements outside the covered channels of a row stay NaN.
std::vector<float> exact_flash(const backend::AttnGeometry& g, const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& k,
                               const std::vector<std::uint16_t>& v) {
  const backend::AttnExtents e = backend::attn_extents(g);
  std::vector<float> out(static_cast<std::size_t>(e.out), std::nanf(""));
  std::vector<double> row(static_cast<std::size_t>(g.head_dim));
  for (std::int64_t b = 0; b < g.batch; ++b) {
    for (std::int64_t h = 0; h < g.heads; ++h) {
      for (std::int64_t i = 0; i < g.query_rows; ++i) {
        exact_row(g, q, k, v, b, h, i, row.data());
        float* orow = out.data() + (b * g.query_rows + i) * g.slot_stride + h * g.head_dim;
        for (std::int64_t d = 0; d < g.head_dim; ++d) orow[d] = static_cast<float>(row[static_cast<std::size_t>(d)]);
      }
    }
  }
  return out;
}

// One call through the ABI: q, k, v and out are placed `offset_bytes` into their buffers (out starts as `sentinel`), the V^T scratch the ABI asks the caller
// for is filled with a NaN pattern (this kernel must not read it), and the whole out tensor is read back.
std::vector<std::uint16_t> device_forward(host::Context& ctx, const host::Plugin& plugin, const backend::AttnGeometry& g, const std::vector<std::uint16_t>& q,
                                          const std::vector<std::uint16_t>& k, const std::vector<std::uint16_t>& v,
                                          const std::vector<std::uint16_t>& sentinel, std::uint64_t offset_bytes) {
  const zethus_op_desc desc = flash_desc(g);
  ZT_REQUIRE_OK(plugin.op_check(desc));
  const std::uint64_t scratch = static_cast<std::uint64_t>(backend::flash_v_transpose_elements(g));
  Placed d_q = place(ctx, q, offset_bytes);
  Placed d_k = place(ctx, k, offset_bytes);
  Placed d_v = place(ctx, v, offset_bytes);
  Placed d_out = place(ctx, sentinel, offset_bytes);
  const std::vector<std::uint16_t> scratch_fill(static_cast<std::size_t>(scratch), 0x7FC0u);
  Placed d_vt = place(ctx, scratch_fill, 0);
  const host::BufferRef refs[] = {ref(d_q), ref(d_k), ref(d_v), ref(d_out), ref(d_vt)};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  return fetch<std::uint16_t>(ctx, d_out, sentinel.size());
}

struct Outcome {
  double host_rel_l2{0.0};
  double exact_rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
  std::size_t covered{0};
  std::size_t disturbed_gap{0};  // elements outside the heads of a row that did not keep the 0xA5A5 the buffer held
  std::size_t non_finite{0};
  std::size_t differing_from_host{0};
};

// One call through the ABI, judged against both yardsticks.
Outcome run_case(host::Context& ctx, const host::Plugin& plugin, const FlashCase& c) {
  const backend::AttnGeometry g = geometry_of(c.heads, c.query_rows, c.key_rows, c.batch, c.row_pad, c.head_dim);
  const backend::AttnExtents e = backend::attn_extents(g);
  Noise noise{c.seed * 2654435761u + 12345u};
  const auto fill = [&](std::uint64_t count) {
    std::vector<std::uint16_t> v(static_cast<std::size_t>(count));
    for (std::uint16_t& x : v) x = f32_to_bf16(noise.value(c.amplitude));
    return v;
  };
  const std::vector<std::uint16_t> q = fill(e.q);
  const std::vector<std::uint16_t> k = fill(e.k);
  const std::vector<std::uint16_t> v = fill(e.v);
  const std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(e.out), 0xA5A5u);

  // The host reference.
  std::vector<std::uint16_t> host_out(sentinel);
  backend::AttnTensors tensors;
  tensors.q = q.data();
  tensors.k = k.data();
  tensors.v = v.data();
  tensors.out = host_out.data();
  ZT_REQUIRE_OK(backend::host_flash_attn(g, tensors, e));
  const std::vector<float> exact = exact_flash(g, q, k, v);

  // The device.
  const std::vector<std::uint16_t> device = device_forward(ctx, plugin, g, q, k, v, sentinel, c.offset_bytes);

  Outcome o;
  double diff_host = 0.0;
  double norm_host = 0.0;
  double diff_exact = 0.0;
  double norm_exact = 0.0;
  const std::int64_t rows = g.batch * g.query_rows;
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t col = 0; col < g.slot_stride; ++col) {
      const std::size_t at = static_cast<std::size_t>(r * g.slot_stride + col);
      if (at >= device.size()) break;
      if (col >= g.heads * g.head_dim) {
        if (device[at] != 0xA5A5u) ++o.disturbed_gap;
        continue;
      }
      const float got = bf16_to_f32(device[at]);
      const float host_value = bf16_to_f32(host_out[at]);
      const float want = exact[at];
      ++o.covered;
      if (!std::isfinite(got)) {
        ++o.non_finite;
        continue;
      }
      if (device[at] != host_out[at]) ++o.differing_from_host;
      diff_host += (static_cast<double>(got) - host_value) * (static_cast<double>(got) - host_value);
      norm_host += static_cast<double>(host_value) * host_value;
      diff_exact += (static_cast<double>(got) - want) * (static_cast<double>(got) - want);
      norm_exact += static_cast<double>(want) * want;
      o.max_abs = std::max(o.max_abs, std::fabs(static_cast<double>(got) - static_cast<double>(want)));
      o.peak = std::max(o.peak, std::fabs(static_cast<double>(want)));
    }
  }
  o.host_rel_l2 = norm_host > 0.0 ? std::sqrt(diff_host / norm_host) : (diff_host > 0.0 ? 1.0 : 0.0);
  o.exact_rel_l2 = norm_exact > 0.0 ? std::sqrt(diff_exact / norm_exact) : (diff_exact > 0.0 ? 1.0 : 0.0);
  return o;
}

void report_and_check(const FlashCase& c, const Outcome& o) {
  std::printf("    [flash d%-3lld %-34s] %lld head(s) x %lld q x %lld k x batch %lld, stride +%lld, amplitude %.1f: %zu outputs, vs host rel L2 %.2e (%zu bf16 differ), "
              "vs exact rel L2 %.2e, max |d| %.2e of peak %.2e, %zu gap elements disturbed, %zu non-finite\n",
              static_cast<long long>(c.head_dim), c.name, static_cast<long long>(c.heads), static_cast<long long>(c.query_rows), static_cast<long long>(c.key_rows),
              static_cast<long long>(c.batch), static_cast<long long>(c.row_pad), static_cast<double>(c.amplitude), o.covered, o.host_rel_l2,
              o.differing_from_host, o.exact_rel_l2, o.max_abs, o.peak, o.disturbed_gap, o.non_finite);
  ZT_CHECK(o.covered > 0);
  ZT_CHECK_EQ(o.non_finite, 0u);
  ZT_CHECK_EQ(o.disturbed_gap, 0u);
  ZT_CHECK(o.host_rel_l2 <= kHostRelL2);
  ZT_CHECK(o.exact_rel_l2 <= kExactRelL2);
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------- on the device

ZT_TEST(cuda_attn_device, the_dense_forward_agrees_with_the_host_reference_and_with_exact_softmax) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // Whole tiles and whole key blocks, then the shapes that are neither.
  const FlashCase cases[] = {
      {"two heads, 256 x 256", 2, 256, 256, 1, 0, 1.0f, 11},
      {"one head, 1 x 1 (the output is v)", 1, 1, 1, 1, 0, 1.0f, 12},
      {"one query, 70 keys", 1, 1, 70, 1, 0, 1.0f, 13},
      {"17 queries, 65 keys (both ragged)", 2, 17, 65, 1, 0, 1.0f, 14},
      {"130 queries, 63 keys", 1, 130, 63, 1, 0, 1.0f, 15},
      {"batch 2, 200 queries, 333 keys", 3, 200, 333, 2, 0, 1.0f, 16},
      {"batch 3, 128 x 64 (no tail at all)", 2, 128, 64, 3, 0, 1.0f, 17},
  };
  for (const FlashCase& c : cases) report_and_check(c, run_case(ctx, plugin, c));
}

ZT_TEST(cuda_attn_device, a_peaked_softmax_survives_the_running_maximum_growing_between_blocks) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // Amplitude 3 and 5: the scaled scores spread over tens of units, so one key outweighs the rest and a later block can overturn the maximum of an
  // earlier one (the output accumulator and the row sum must be rescaled); a naive softmax without the running maximum would overflow or lose it.
  const FlashCase cases[] = {
      {"amplitude 3, 192 x 512", 2, 192, 512, 1, 0, 3.0f, 21},
      {"amplitude 5, 130 x 777, batch 2", 2, 130, 777, 2, 0, 5.0f, 22},
  };
  for (const FlashCase& c : cases) report_and_check(c, run_case(ctx, plugin, c));
}

namespace {

// A long sequence against exact softmax on the rows that matter (the exact answer is too slow for every row): the first and last of a tile, the first and last of
// the sequence, and some in the middle. `sampled` are row numbers below `rows`.
void check_long_sequence(host::Context& ctx, const host::Plugin& plugin, std::int64_t head_dim, std::int64_t heads, std::int64_t rows, std::span<const std::int64_t> sampled,
                         float amplitude, std::uint32_t seed, const char* label) {
  const backend::AttnGeometry g = geometry_of(heads, rows, rows, 1, 0, head_dim);
  const backend::AttnExtents e = backend::attn_extents(g);
  Noise noise{seed};
  const auto fill = [&](std::uint64_t count) {
    std::vector<std::uint16_t> v(static_cast<std::size_t>(count));
    for (std::uint16_t& x : v) x = f32_to_bf16(noise.value(amplitude));
    return v;
  };
  const std::vector<std::uint16_t> q = fill(e.q);
  const std::vector<std::uint16_t> k = fill(e.k);
  const std::vector<std::uint16_t> v = fill(e.v);
  const std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(e.out), 0xA5A5u);
  const std::vector<std::uint16_t> device = device_forward(ctx, plugin, g, q, k, v, sentinel, 0);

  double difference = 0.0;
  double magnitude = 0.0;
  double max_abs = 0.0;
  std::size_t non_finite = 0;
  std::size_t count = 0;
  std::vector<double> row(static_cast<std::size_t>(head_dim));
  for (const std::int64_t i : sampled) {
    for (std::int64_t h = 0; h < g.heads; ++h) {
      exact_row(g, q, k, v, 0, h, i, row.data());
      for (std::int64_t d = 0; d < head_dim; ++d) {
        const float got = bf16_to_f32(device[static_cast<std::size_t>(i * g.slot_stride + h * head_dim + d)]);
        if (!std::isfinite(got)) {
          ++non_finite;
          continue;
        }
        const double want = row[static_cast<std::size_t>(d)];
        difference += (static_cast<double>(got) - want) * (static_cast<double>(got) - want);
        magnitude += want * want;
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got) - want));
        ++count;
      }
    }
  }
  const double rel = magnitude > 0.0 ? std::sqrt(difference / magnitude) : 1.0;
  std::printf("    [flash long d%lld] %s: %lld heads x %lld rows, %zu sampled outputs: vs exact rel L2 %.2e, max |d| %.2e, %zu non-finite\n", static_cast<long long>(head_dim), label,
              static_cast<long long>(heads), static_cast<long long>(rows), count, rel, max_abs, non_finite);
  ZT_CHECK_EQ(non_finite, 0u);
  ZT_CHECK(count > 0);
  ZT_CHECK(rel <= kExactRelL2);
}

}  // namespace

ZT_TEST(cuda_attn_device, a_long_sequence_agrees_with_exact_softmax_on_rows_sampled_across_it) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // The length of a 124-frame FL2VA step (14,884 rows: 233 key blocks, a ragged last tile and a ragged last block): the running sums reach the
  // thousands in float32 and the maximum has 233 chances to move.
  const std::int64_t sampled[] = {0, 1, 63, 64, 127, 128, 129, 7000, 14755, 14756, 14883};
  check_long_sequence(ctx, plugin, 128, 2, 14884, sampled, 1.5f, 777001u, "a 124-frame FL2VA step");
}

// ------------------------------------------------------------------------------------------------------------------- heads of 64 (ABI 1.17)

// The video VAE's attention: 32 heads of 64 channels over the 1,797 tokens of one 256 x 256 pixel tile of a seven-latent window (1,792 cells and 5
// register tokens): 15 query tiles, 29 key blocks, a ragged last tile and a ragged last block. The same two yardsticks as the 128-wide kernel, at the same bounds.
ZT_TEST(cuda_attn_device, the_dense_forward_on_heads_of_64_agrees_with_the_host_reference_and_with_exact_softmax) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  const FlashCase cases[] = {
      {"two heads, 256 x 256", 2, 256, 256, 1, 0, 1.0f, 51, 0, 64},
      {"one head, 1 x 1 (the output is v)", 1, 1, 1, 1, 0, 1.0f, 52, 0, 64},
      {"one query, 70 keys", 1, 1, 70, 1, 0, 1.0f, 53, 0, 64},
      {"17 queries, 65 keys (both ragged)", 2, 17, 65, 1, 0, 1.0f, 54, 0, 64},
      {"130 queries, 63 keys", 1, 130, 63, 1, 0, 1.0f, 55, 0, 64},
      {"batch 2, 200 queries, 333 keys", 3, 200, 333, 2, 0, 1.0f, 56, 0, 64},
      {"batch 3, 128 x 64 (no tail at all)", 2, 128, 64, 3, 0, 1.0f, 57, 0, 64},
      {"the VAE's tile: 4 heads, 1797 x 1797", 4, 1797, 1797, 1, 0, 1.0f, 58, 0, 64},
      {"amplitude 3, 192 x 512 (the maximum moves)", 2, 192, 512, 1, 0, 3.0f, 59, 0, 64},
      {"amplitude 5, 130 x 777, batch 2", 2, 130, 777, 2, 0, 5.0f, 60, 0, 64},
      {"stride + 8", 2, 150, 200, 1, 8, 1.0f, 61, 0, 64},
      {"stride + 64 (a head's worth), batch 2", 2, 96, 130, 2, 64, 1.0f, 62, 0, 64},
      {"stride + 2048", 1, 129, 65, 1, 2048, 1.0f, 63, 0, 64},
      {"every buffer 16 bytes in", 2, 140, 190, 1, 8, 1.0f, 64, 16, 64},
  };
  for (const FlashCase& c : cases) report_and_check(c, run_case(ctx, plugin, c));
}

ZT_TEST(cuda_attn_device, a_long_sequence_on_heads_of_64_agrees_with_exact_softmax_on_rows_sampled_across_it) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // All 32 heads of the VAE over one tile's 1,797 tokens, and a sequence ten times longer: 233 key blocks to move the maximum over.
  const std::int64_t tile[] = {0, 1, 63, 64, 127, 128, 129, 900, 1663, 1664, 1796};
  check_long_sequence(ctx, plugin, 64, 32, 1797, tile, 1.5f, 777002u, "the VAE's tile, all 32 heads");
  const std::int64_t far[] = {0, 1, 63, 64, 127, 128, 129, 7000, 14755, 14756, 14883};
  check_long_sequence(ctx, plugin, 64, 2, 14884, far, 1.5f, 777003u, "a 124-frame step's length");
}

ZT_TEST(cuda_attn_device, a_row_wider_than_its_heads_is_read_and_written_only_where_the_heads_are) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // A packed projection keeps q, k and v (and here out) in rows of more than heads * 128 elements; the gap holds other tensors' data. The stride
  // is a multiple of 8 (the kernel's pieces of 16 bytes), and the sentinel the output's gap holds must come back untouched.
  const FlashCase cases[] = {
      {"stride + 8", 2, 150, 200, 1, 8, 1.0f, 31},
      {"stride + 128 (a head's worth), batch 2", 2, 96, 130, 2, 128, 1.0f, 32},
      {"stride + 2048", 1, 129, 65, 1, 2048, 1.0f, 33},
  };
  for (const FlashCase& c : cases) report_and_check(c, run_case(ctx, plugin, c));
}

ZT_TEST(cuda_attn_device, buffers_at_a_16_byte_offset_are_computed_and_a_2_byte_offset_is_refused_by_name) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  // 16 bytes in (not a multiple of 256, which is where an allocation starts): what the kernel's 16-byte pieces require and no more.
  const FlashCase aligned{"every buffer 16 bytes in", 2, 140, 190, 1, 8, 1.0f, 41, 16};
  report_and_check(aligned, run_case(ctx, plugin, aligned));

  // 2 bytes in: a bf16 element is aligned and a 16-byte piece is not. The ABI promises no more than the element, so the kernel must refuse rather
  // than fault or read the wrong bytes.
  const backend::AttnGeometry g = geometry_of(2, 64, 64, 1, 0);
  const backend::AttnExtents e = backend::attn_extents(g);
  const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(e.q), 0);
  Placed d_q = place(ctx, zeros, 2);
  Placed d_k = place(ctx, zeros, 0);
  Placed d_v = place(ctx, zeros, 0);
  Placed d_out = place(ctx, zeros, 0);
  const std::vector<std::uint16_t> scratch(static_cast<std::size_t>(backend::flash_v_transpose_elements(g)), 0);
  Placed d_vt = place(ctx, scratch, 0);
  const host::BufferRef refs[] = {ref(d_q), ref(d_k), ref(d_v), ref(d_out), ref(d_vt)};
  const Status refused = ctx.op(flash_desc(g), refs);
  ZT_CHECK(!refused.ok());
  if (!refused.ok()) {
    ZT_CHECK_EQ(refused.error().code, Errc::Unsupported);
    std::printf("    [flash 2-byte offset] refused: %s\n", zt::error_text(refused).c_str());
  }
}

// ------------------------------------------------------------------------------------------------------------------- the sparse forward

namespace {

constexpr double kSparseHostRelL2 = 3e-3;   // the same bounds as the dense kernel: the probabilities are rounded to bf16 before the second product
constexpr double kSparseExactRelL2 = 4e-3;

struct SparseOutcome {
  double host_rel_l2{0.0};
  double exact_rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
  std::size_t covered{0};
  std::size_t disturbed_gap{0};
  std::size_t non_finite{0};
  std::size_t differing_from_host{0};
  std::int64_t kept_pairs{0};
  std::int64_t possible_pairs{0};
};

// One call of the sparse operation through the ABI, judged on the real rows (the padding rows of a tile are not an output) against the host reference
// and the exact softmax over the keys the table keeps. q, k, v and out start `offset_bytes` into their buffers; the V^T scratch the ABI asks the
// caller for holds a NaN pattern (this kernel must not read it).
SparseOutcome run_sparse(host::Context& ctx, const host::Plugin& plugin, const veda_case::Case& c, std::uint64_t offset_bytes) {
  const veda_case::Data d = veda_case::make(c);
  const backend::AttnExtents e = backend::attn_extents(d.g);
  const std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(e.out), 0xA5A5u);

  std::vector<std::uint16_t> host_out(sentinel);
  backend::AttnTensors tensors;
  tensors.q = d.q.data();
  tensors.k = d.k.data();
  tensors.v = d.v.data();
  tensors.out = host_out.data();
  tensors.index = d.index.data();
  tensors.count = d.count.data();
  tensors.valid = d.valid.data();
  ZT_REQUIRE_OK(backend::host_veda_sparse_attn(d.g, tensors, e));
  const std::vector<std::uint8_t> keep = backend::attn_output_rows(d.g, d.valid.data());

  const zethus_op_desc desc = veda_case::descriptor(d);
  ZT_REQUIRE_OK(plugin.op_check(desc));
  Placed d_q = place(ctx, d.q, offset_bytes);
  Placed d_k = place(ctx, d.k, offset_bytes);
  Placed d_v = place(ctx, d.v, offset_bytes);
  Placed d_out = place(ctx, sentinel, offset_bytes);
  const std::vector<std::uint16_t> scratch_fill(static_cast<std::size_t>(backend::veda_v_transpose_elements(d.g)), 0x7FC0u);
  Placed d_vt = place(ctx, scratch_fill, 0);
  Placed d_index = place(ctx, d.index, 0);
  Placed d_count = place(ctx, d.count, 0);
  Placed d_valid = place(ctx, d.valid, 0);
  const host::BufferRef refs[] = {ref(d_q), ref(d_k), ref(d_v), ref(d_out), ref(d_vt), ref(d_index), ref(d_count), ref(d_valid)};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<std::uint16_t> device = fetch<std::uint16_t>(ctx, d_out, sentinel.size());

  SparseOutcome o;
  o.kept_pairs = d.kept_pairs;
  o.possible_pairs = d.possible_pairs;
  double diff_host = 0.0;
  double norm_host = 0.0;
  double diff_exact = 0.0;
  double norm_exact = 0.0;
  std::vector<double> exact(static_cast<std::size_t>(kHeadDim));
  for (std::int64_t r = 0; r < d.g.query_rows; ++r) {
    for (std::int64_t h = 0; h < d.g.heads; ++h) {
      const std::size_t first = static_cast<std::size_t>(r * d.g.slot_stride + h * kHeadDim);
      if (keep[first] == 0) continue;  // a padding row of a tile
      veda_case::exact_row(d, h, r, exact.data());
      for (std::int64_t ch = 0; ch < kHeadDim; ++ch) {
        const std::size_t at = first + static_cast<std::size_t>(ch);
        const float got = bf16_to_f32(device[at]);
        ++o.covered;
        if (!std::isfinite(got)) {
          ++o.non_finite;
          continue;
        }
        const double host_value = static_cast<double>(bf16_to_f32(host_out[at]));
        const double want = exact[static_cast<std::size_t>(ch)];
        if (device[at] != host_out[at]) ++o.differing_from_host;
        diff_host += (static_cast<double>(got) - host_value) * (static_cast<double>(got) - host_value);
        norm_host += host_value * host_value;
        diff_exact += (static_cast<double>(got) - want) * (static_cast<double>(got) - want);
        norm_exact += want * want;
        o.max_abs = std::max(o.max_abs, std::fabs(static_cast<double>(got) - want));
        o.peak = std::max(o.peak, std::fabs(want));
      }
    }
    for (std::int64_t col = d.g.heads * kHeadDim; col < d.g.slot_stride; ++col) {
      const std::size_t at = static_cast<std::size_t>(r * d.g.slot_stride + col);
      if (at < device.size() && device[at] != 0xA5A5u) ++o.disturbed_gap;
    }
  }
  o.host_rel_l2 = norm_host > 0.0 ? std::sqrt(diff_host / norm_host) : (diff_host > 0.0 ? 1.0 : 0.0);
  o.exact_rel_l2 = norm_exact > 0.0 ? std::sqrt(diff_exact / norm_exact) : (diff_exact > 0.0 ? 1.0 : 0.0);
  return o;
}

void report_and_check_sparse(const veda_case::Case& c, const SparseOutcome& o) {
  std::printf("    [veda %-44s] %lld head(s) x %lld tile(s), stride +%lld, amplitude %.1f, kept %lld of %lld pairs: %zu outputs, vs host rel L2 %.2e (%zu bf16 differ), "
              "vs exact rel L2 %.2e, max |d| %.2e of peak %.2e, %zu gap elements disturbed, %zu non-finite\n",
              c.name, static_cast<long long>(c.heads), static_cast<long long>(c.tiles), static_cast<long long>(c.row_pad), static_cast<double>(c.amplitude),
              static_cast<long long>(o.kept_pairs), static_cast<long long>(o.possible_pairs), o.covered, o.host_rel_l2, o.differing_from_host, o.exact_rel_l2,
              o.max_abs, o.peak, o.disturbed_gap, o.non_finite);
  ZT_CHECK(o.covered > 0);
  ZT_CHECK_EQ(o.non_finite, 0u);
  ZT_CHECK_EQ(o.disturbed_gap, 0u);
  ZT_CHECK(o.host_rel_l2 <= kSparseHostRelL2);
  ZT_CHECK(o.exact_rel_l2 <= kSparseExactRelL2);
}

}  // namespace

ZT_TEST(cuda_veda_device, the_sparse_forward_agrees_with_the_host_reference_and_with_exact_softmax) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  using veda_case::Case;
  using veda_case::Rows;
  using veda_case::Table;
  const Case cases[] = {
      {"one head, one tile", 1, 1, 0, 1.0f, 201},
      {"two heads, 5 tiles, 35% kept", 2, 5, 0, 1.0f, 202},
      {"every tile kept, 6 tiles", 2, 6, 0, 1.0f, 203, Table::Dense, Rows::Whole, 100},
      {"interleaved table, ragged tiles", 3, 9, 0, 1.0f, 204, Table::Interleaved, Rows::Ragged, 50},
      {"random rows per tile", 3, 8, 0, 1.0f, 205, Table::Dense, Rows::Random, 50},
      {"random rows per tile, empty lists", 3, 8, 0, 1.0f, 206, Table::Dense, Rows::Random, 50, true},
      {"the tail of a clip: 8 tiles, the last of 36 rows", 2, 8, 0, 1.0f, 207, Table::Dense, Rows::Tail, 40},
      {"entries past a list's count are not tiles", 2, 7, 0, 1.0f, 208, Table::Dense, Rows::Whole, 40, false, true},
  };
  for (const Case& c : cases) report_and_check_sparse(c, run_sparse(ctx, plugin, c, 0));
}

ZT_TEST(cuda_veda_device, a_peaked_softmax_survives_the_running_maximum_growing_between_blocks_of_32_keys) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  using veda_case::Case;
  using veda_case::Rows;
  using veda_case::Table;
  // Amplitude 3 and 5: the scaled scores spread over tens of units, so one key outweighs the rest and a later block can overturn the maximum of an
  // earlier one (the accumulator and the row sum are rescaled by alpha).
  const Case cases[] = {
      {"amplitude 3, 8 tiles", 2, 8, 0, 3.0f, 211, Table::Dense, Rows::Whole, 60},
      {"amplitude 5, ragged, 9 tiles", 2, 9, 0, 5.0f, 212, Table::Interleaved, Rows::Ragged, 60},
  };
  for (const Case& c : cases) report_and_check_sparse(c, run_sparse(ctx, plugin, c, 0));
}

ZT_TEST(cuda_veda_device, a_row_wider_than_its_heads_is_read_and_written_only_where_the_heads_are_and_buffers_may_start_16_bytes_in) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  using veda_case::Case;
  using veda_case::Rows;
  using veda_case::Table;
  // A packed projection keeps q, k and v (and here out) in rows of more than heads * 128 elements; the gap holds other tensors' data. The stride is a
  // multiple of 8 (the kernel's pieces of 16 bytes), and the sentinel the output's gap holds must come back untouched.
  const Case cases[] = {
      {"stride + 8", 2, 4, 8, 1.0f, 221, Table::Dense, Rows::Whole, 50},
      {"stride + 24, ragged, interleaved table", 2, 6, 24, 1.0f, 222, Table::Interleaved, Rows::Ragged, 50},
      {"stride + 128 (a head's worth)", 2, 5, 128, 1.0f, 223, Table::Dense, Rows::Random, 50},
  };
  for (const Case& c : cases) report_and_check_sparse(c, run_sparse(ctx, plugin, c, 0));

  // 16 bytes in (not a multiple of 256, which is where an allocation starts): what the kernel's 16-byte pieces require and no more.
  const Case shifted{"every buffer 16 bytes in", 2, 5, 8, 1.0f, 224, Table::Dense, Rows::Ragged, 50};
  report_and_check_sparse(shifted, run_sparse(ctx, plugin, shifted, 16));

  // 2 bytes in: a bf16 element is aligned and a 16-byte piece is not; the kernel must refuse by name, not fault or read the wrong bytes. A selection
  // table that is not aligned to its own int32 element is not the kernel's to judge: the ABI's operation check refuses the offset first (invalid argument).
  const veda_case::Data d = veda_case::make(Case{"alignment", 2, 2, 0, 1.0f, 225});
  const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(backend::attention_query_elements(d.g)), 0);
  const std::vector<std::uint16_t> scratch(static_cast<std::size_t>(backend::veda_v_transpose_elements(d.g)), 0);
  Placed d_q = place(ctx, zeros, 2);
  Placed d_k = place(ctx, zeros, 0);
  Placed d_v = place(ctx, zeros, 0);
  Placed d_out = place(ctx, zeros, 0);
  Placed d_vt = place(ctx, scratch, 0);
  Placed d_index = place(ctx, d.index, 0);
  Placed d_count = place(ctx, d.count, 0);
  Placed d_valid = place(ctx, d.valid, 0);
  const host::BufferRef refs[] = {ref(d_q), ref(d_k), ref(d_v), ref(d_out), ref(d_vt), ref(d_index), ref(d_count), ref(d_valid)};
  const Status refused = ctx.op(veda_case::descriptor(d), refs);
  ZT_CHECK(!refused.ok());
  if (!refused.ok()) {
    ZT_CHECK_EQ(refused.error().code, Errc::Unsupported);
    std::printf("    [veda 2-byte offset] refused: %s\n", zt::error_text(refused).c_str());
  }
  Placed d_q_ok = place(ctx, zeros, 0);
  Placed d_count_odd = place(ctx, d.count, 2);
  const host::BufferRef odd_refs[] = {ref(d_q_ok), ref(d_k), ref(d_v), ref(d_out), ref(d_vt), ref(d_index), ref(d_count_odd), ref(d_valid)};
  const Status odd = ctx.op(veda_case::descriptor(d), odd_refs);
  ZT_CHECK(!odd.ok());
  if (!odd.ok()) {
    ZT_CHECK_EQ(odd.error().code, Errc::InvalidArgument);
    std::printf("    [veda 2-byte table offset] refused: %s\n", zt::error_text(odd).c_str());
  }
}

// ------------------------------------------------------------------------------------------------------------------- benchmark

// The dense kernel at the shape a 124-frame FL2VA step runs: 56 heads over 14,884 rows (117 tiles), one sequence (the HIP lane's bench uses the same
// shape, so the two cards can be read against each other: it measured 72 TFLOP/s on the RX 7900 XTX). Gated because it is a benchmark and it
// allocates about a gigabyte. Only the operation is timed; the buffers are built once.
ZT_TEST(cuda_attn_bench, the_dense_forward_at_a_124_frame_step) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  if (std::getenv("ZETHUS_FLASH_BENCH") == nullptr) ZT_SKIP("ZETHUS_FLASH_BENCH is not set: this is a benchmark, not a test");

  std::int64_t heads = 56;
  std::int64_t rows = 14884;
  std::int64_t head_dim = kHeadDim;
  if (const char* env = std::getenv("ZETHUS_FLASH_BENCH_ROWS"); env != nullptr && *env != '\0') rows = std::atoll(env);
  // ZETHUS_FLASH_BENCH_HEAD_DIM=64 times the 64-wide kernel at the VAE's shape (32 heads) unless the heads and rows are asked for as well
  if (const char* env = std::getenv("ZETHUS_FLASH_BENCH_HEAD_DIM"); env != nullptr && *env != '\0') {
    head_dim = std::atoll(env);
    if (head_dim == 64) {
      heads = 32;
      if (std::getenv("ZETHUS_FLASH_BENCH_ROWS") == nullptr) rows = 1797;
    }
  }
  if (const char* env = std::getenv("ZETHUS_FLASH_BENCH_HEADS"); env != nullptr && *env != '\0') heads = std::atoll(env);
  ZT_REQUIRE(rows >= 1);
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  const backend::AttnGeometry g = geometry_of(heads, rows, rows, 1, 0, head_dim);
  const backend::AttnExtents e = backend::attn_extents(g);
  const zethus_op_desc desc = flash_desc(g);
  ZT_REQUIRE_OK(plugin.op_check(desc));

  // A 1M-element block of noise repeated over each tensor: the timing does not depend on the values, and filling a gigabyte with a generator would
  // take longer than the kernel.
  Noise noise{20261103u};
  std::vector<std::uint16_t> block(1u << 20);
  for (std::uint16_t& x : block) x = f32_to_bf16(noise.value(1.0f));
  const auto tensor = [&](std::uint64_t elements) {
    std::vector<std::uint16_t> v(static_cast<std::size_t>(elements));
    for (std::size_t at = 0; at < v.size(); at += block.size()) {
      std::memcpy(v.data() + at, block.data(), std::min(block.size(), v.size() - at) * sizeof(std::uint16_t));
    }
    return v;
  };
  host::Buffer d_q = allocate(ctx, e.q * 2);
  host::Buffer d_k = allocate(ctx, e.k * 2);
  host::Buffer d_v = allocate(ctx, e.v * 2);
  host::Buffer d_out = allocate(ctx, e.out * 2);
  host::Buffer d_vt = allocate(ctx, static_cast<std::uint64_t>(backend::flash_v_transpose_elements(g)) * 2);
  {
    const std::vector<std::uint16_t> data = tensor(e.q);
    const auto bytes = std::span<const std::byte>(reinterpret_cast<const std::byte*>(data.data()), data.size() * 2);
    ZT_REQUIRE_OK(ctx.upload(d_q, 0, bytes));
    ZT_REQUIRE_OK(ctx.upload(d_k, 0, bytes));
    ZT_REQUIRE_OK(ctx.upload(d_v, 0, bytes));
  }
  const host::BufferRef refs[] = {{&d_q, 0}, {&d_k, 0}, {&d_v, 0}, {&d_out, 0}, {&d_vt, 0}};

  // One pass to load the module and warm the clocks, then five timed.
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<double> times;
  for (int pass = 0; pass < 5; ++pass) {
    const auto started = std::chrono::steady_clock::now();
    ZT_REQUIRE_OK(ctx.op(desc, refs));
    ZT_REQUIRE_OK(ctx.synchronize());
    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
  }
  std::sort(times.begin(), times.end());
  const double best = times.front();
  const double median = times[times.size() / 2];
  // Dense attention is two products of rows^2 * head_dim multiply-adds each (QK^T and P V): four operations per (head, query row, key row, channel).
  const double flops = 4.0 * static_cast<double>(heads) * static_cast<double>(rows) * static_cast<double>(rows) * static_cast<double>(head_dim);
  std::printf("    [flash bench d%lld] %lld heads x %lld rows (%.2f TFLOP of dense attention): best %.2f ms = %.1f TFLOP/s, median %.2f ms = %.1f TFLOP/s\n",
              static_cast<long long>(head_dim), static_cast<long long>(heads), static_cast<long long>(rows), flops / 1e12, best, flops / (best * 1e-3) / 1e12, median,
              flops / (median * 1e-3) / 1e12);
  ZT_CHECK(best > 0.0);
}
