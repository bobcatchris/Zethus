// The Veda tile-order operations of the CUDA plugin (zethus_veda_kernels.cu, launched by zethus_veda_cuda.cpp): GATHER_TILES and SCATTER_TILES
// (ABI 1.5), TRIP_POOL (1.5), TILE_SCORES (1.7) and SCATTER_GATED (1.8), driven through the C ABI and judged against the host reference
// (zethus::backend::host_op_run), which is the definition the ABI points at.
//
// What is held, and how hard:
//
//   * GATHER_TILES and SCATTER_TILES are movement, so every named element must come back identical, and the elements of a packed row outside the
//     covered heads must be left exactly as the caller had them. They are run at every alignment the ABI lets a caller hand over: strides that
//     are not a multiple of 8 elements, a covered head range that starts mid-row, buffers at a 2- and 4-byte offset. A 16-byte vector access on
//     NVIDIA hardware must be 16-byte aligned, so the runner measures the call and picks a copy width; this is where that choice is exercised
//     (and where a misaligned access would show as a device fault).
//   * TRIP_POOL sums the real rows of a tile in row order in float32 and divides by the count, as the host reference does, so the mean is
//     compared to the bit as well as the maximum and minimum.
//   * SCATTER_GATED is one fused multiply-add and one rounding per element: the host reference and the device must agree to the bit.
//   * TILE_SCORES is a bf16 matmul and float32 sums in the kernels' own order: held to 1e-4 relative L2 against the host reference and, where
//     the margin between the last kept score and the next is wider than the tolerance, to the same tiles.
//
// The data is synthetic (a fixed xorshift stream): nothing here depends on the committed H3 goldens, whose tensors came from another machine's
// RNG. The host reference these tests lean on is itself held to those goldens by the CPU cases of the HIP lane's hip_veda_test.
//
// The device cases skip themselves (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;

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

std::vector<std::uint16_t> bf16_noise(std::size_t count, Noise& noise, float scale) {
  std::vector<std::uint16_t> out(count);
  for (std::uint16_t& v : out) v = f32_to_bf16(noise.value(scale));
  return out;
}

host::Buffer allocate(host::Context& ctx, std::uint64_t bytes) {
  Result<host::Buffer> buffer = ctx.allocate(bytes);
  if (!buffer) zt::fatal(__FILE__, __LINE__, std::string("allocate failed: ") + zt::error_text(buffer));
  return std::move(buffer).value();
}

// A device buffer holding `data` starting `offset_bytes` into it (the bytes before the offset hold 0xA5), sized with a guard of 64 bytes after.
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

// Everything in the buffer after the offset, `count` elements of T.
template <class T>
std::vector<T> fetch(host::Context& ctx, const Placed& placed, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(ctx.download(placed.buffer, placed.offset, std::span<std::byte>(reinterpret_cast<std::byte*>(out.data()), count * sizeof(T))));
  return out;
}

host::BufferRef ref(Placed& placed) { return host::BufferRef{&placed.buffer, placed.offset}; }

// An operand of the host reference. OpOperands holds plain void* (the reference may write any of them); an input is only read.
template <class T>
void* operand(const std::vector<T>& v) {
  return const_cast<T*>(v.data());
}

zethus_op_desc tile_desc(zethus_op_kind kind, std::int64_t rows, std::int64_t heads, std::int64_t slots, std::int64_t head_first,
                         std::int64_t row_stride, std::int64_t out_stride) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = rows;
  d.heads = heads;
  d.head_dim = 128;
  d.veda_tile_slots = slots;
  d.veda_head_first = head_first;
  d.veda_row_stride = row_stride;
  d.veda_out_stride = out_stride;
  return d;
}

backend::OpProblem problem_of(const zethus_op_desc& desc) {
  Result<backend::OpProblem> problem = backend::validate_op_desc(&desc);
  ZT_REQUIRE_OK(problem);
  return problem.value();
}

// The permutation the layout would build: a row at most once (a coprime stride), padding (-1) in the slots past the rows.
std::vector<std::int32_t> permutation(std::int64_t rows, std::int64_t slots, std::int64_t step) {
  std::vector<std::int32_t> perm(static_cast<std::size_t>(slots), -1);
  for (std::int64_t slot = 0; slot < rows; ++slot) perm[static_cast<std::size_t>(slot)] = static_cast<std::int32_t>((slot * step + 17) % rows);
  return perm;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
  double difference = 0.0;
  double magnitude = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    difference += d * d;
    magnitude += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return magnitude > 0.0 ? std::sqrt(difference / magnitude) : (difference > 0.0 ? 1.0 : 0.0);
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------- routing, no GPU

// The host decides between the device and its own reference from the plugin's op_check answer alone, so a plugin that carries a kernel has to
// claim the kind, and one that does not must not answer OK for another kind's descriptor.
ZT_TEST(cuda_veda_routing, the_plugin_claims_every_tile_order_kind_and_refuses_a_type_it_does_not_run) {
  const host::Plugin plugin = cuda_plugin();

  const zethus_op_desc gather = tile_desc(ZETHUS_OP_GATHER_TILES, 130, 2, 256, 0, 0, 0);
  ZT_REQUIRE_OK(plugin.op_check(gather));
  ZT_REQUIRE_OK(plugin.op_check(tile_desc(ZETHUS_OP_SCATTER_TILES, 130, 2, 256, 0, 0, 0)));
  ZT_REQUIRE_OK(plugin.op_check(tile_desc(ZETHUS_OP_SCATTER_GATED, 130, 4, 256, 8, 16 * 128, 4 * 128)));
  zethus_op_desc pool = tile_desc(ZETHUS_OP_TRIP_POOL, 0, 2, 256, 0, 0, 0);
  pool.veda_video_tiles = 1;
  ZT_REQUIRE_OK(plugin.op_check(pool));

  // An F32 tensor where the kernels take bf16 is the ABI's well formed question and this plugin's "no".
  zethus_op_desc f32 = gather;
  f32.dtype = ZETHUS_DTYPE_F32;
  ZT_CHECK(!plugin.op_check(f32).ok());
  // A head of 64 is not the 128 the kernels are written for.
  zethus_op_desc narrow = gather;
  narrow.head_dim = 64;
  ZT_CHECK(!plugin.op_check(narrow).ok());

  // TILE_SCORES: rotated (the checkpoint's group of 64) and plain (0) are the plugin's; 32 is nobody's.
  zethus_op_desc scores = host::make_op_desc();
  scores.kind = ZETHUS_OP_TILE_SCORES;
  scores.dtype = ZETHUS_DTYPE_F32;
  scores.cols = 384;
  scores.heads = 2;
  scores.head_dim = 128;
  scores.scalar = 64.0;
  scores.veda_video_tiles = 3;
  ZT_REQUIRE_OK(plugin.op_check(scores));
  zethus_op_desc plain = scores;
  plain.scalar = 0.0;
  ZT_REQUIRE_OK(plugin.op_check(plain));
  zethus_op_desc wrong = scores;
  wrong.scalar = 32.0;
  ZT_CHECK(!plugin.op_check(wrong).ok());
  // A feature width other than the 384 TRIP_POOL writes is a well formed descriptor the kernels do not run.
  zethus_op_desc wide = scores;
  wide.cols = 256;
  ZT_CHECK(!plugin.op_check(wide).ok());
}

// ---------------------------------------------------------------------------------------------------------------- GATHER and SCATTER

namespace {

struct MoveCase {
  const char* name;
  std::int64_t rows;       // packed rows
  std::int64_t slots;      // tile slots, a multiple of 128
  std::int64_t heads;      // covered heads
  std::int64_t head_first;
  std::int64_t row_stride;  // elements, 0 for the dense layout
  std::int64_t out_stride;  // elements, 0 for the dense layout
  std::uint64_t packed_offset;  // byte offset into the packed buffer
  std::uint64_t tiled_offset;   // byte offset into the tiled buffer
};

void run_move_case(host::Context& ctx, const host::Plugin& plugin, const MoveCase& c) {
  const std::int64_t stride = c.row_stride != 0 ? c.row_stride : c.heads * 128;
  const std::int64_t tiled_stride = c.out_stride != 0 ? c.out_stride : c.heads * 128;
  Noise noise{static_cast<std::uint32_t>(0x9e3779b9u + static_cast<std::uint32_t>(c.rows) * 31u + static_cast<std::uint32_t>(c.heads))};
  const std::vector<std::int32_t> perm = permutation(c.rows, c.slots, 61);
  const std::vector<std::uint16_t> packed = bf16_noise(static_cast<std::size_t>(c.rows * stride), noise, 4.0f);

  const zethus_op_desc gather_desc = tile_desc(ZETHUS_OP_GATHER_TILES, c.rows, c.heads, c.slots, c.head_first, c.row_stride, c.out_stride);
  const zethus_op_desc scatter_desc = tile_desc(ZETHUS_OP_SCATTER_TILES, c.rows, c.heads, c.slots, c.head_first, c.row_stride, c.out_stride);
  ZT_REQUIRE_OK(plugin.op_check(gather_desc));
  ZT_REQUIRE_OK(plugin.op_check(scatter_desc));

  // Tiled side: slots rows of tiled_stride elements, filled with a sentinel so unwritten elements are visible.
  const std::uint16_t sentinel = f32_to_bf16(-7.25f);
  const std::vector<std::uint16_t> tiled_start(static_cast<std::size_t>(c.slots * tiled_stride), sentinel);

  Placed d_perm = place(ctx, perm, 0);
  Placed d_packed = place(ctx, packed, c.packed_offset);
  Placed d_tiled = place(ctx, tiled_start, c.tiled_offset);

  const host::BufferRef gather_refs[] = {ref(d_perm), ref(d_packed), ref(d_tiled)};
  ZT_REQUIRE_OK(ctx.op(gather_desc, gather_refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<std::uint16_t> device_tiled = fetch<std::uint16_t>(ctx, d_tiled, tiled_start.size());

  std::vector<std::uint16_t> host_tiled(tiled_start);
  {
    backend::OpOperands operands;
    operands.ptr[0] = operand(perm);
    operands.ptr[1] = operand(packed);
    operands.ptr[2] = operand(host_tiled);
    operands.count = 3;
    ZT_REQUIRE_OK(backend::host_op_run(problem_of(gather_desc), operands));
  }
  std::size_t gather_bad = 0;
  std::size_t gather_untouched_bad = 0;
  for (std::int64_t slot = 0; slot < c.slots; ++slot) {
    for (std::int64_t i = 0; i < tiled_stride; ++i) {
      const std::size_t at = static_cast<std::size_t>(slot * tiled_stride + i);
      if (i < c.heads * 128) {
        if (device_tiled[at] != host_tiled[at]) ++gather_bad;
      } else if (device_tiled[at] != sentinel) {
        ++gather_untouched_bad;  // the tiled row's tail past the covered heads
      }
    }
  }

  // The guard bytes around the buffers (before the offset: 0xA5; after the data: 0xA5) must be as they were.
  std::vector<std::byte> after(64);
  ZT_REQUIRE_OK(ctx.download(d_tiled.buffer, c.tiled_offset + tiled_start.size() * 2, std::span<std::byte>(after)));
  std::size_t guard_bad = 0;
  for (const std::byte b : after) guard_bad += b != std::byte{0xA5};
  if (c.tiled_offset > 0) {
    std::vector<std::byte> before(c.tiled_offset);
    ZT_REQUIRE_OK(ctx.download(d_tiled.buffer, 0, std::span<std::byte>(before)));
    for (const std::byte b : before) guard_bad += b != std::byte{0xA5};
  }

  // SCATTER_TILES back, into a packed buffer prefilled with the sentinel (rows + 1 rows: the spare one takes the padding).
  const std::vector<std::uint16_t> back_start(static_cast<std::size_t>((c.rows + 1) * stride), sentinel);
  Placed d_back = place(ctx, back_start, c.packed_offset);
  const host::BufferRef scatter_refs[] = {ref(d_perm), ref(d_tiled), ref(d_back)};
  ZT_REQUIRE_OK(ctx.op(scatter_desc, scatter_refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<std::uint16_t> device_back = fetch<std::uint16_t>(ctx, d_back, back_start.size());

  std::size_t scatter_bad = 0;
  std::size_t scatter_untouched_bad = 0;
  for (std::int64_t row = 0; row < c.rows; ++row) {
    for (std::int64_t i = 0; i < stride; ++i) {
      const std::size_t at = static_cast<std::size_t>(row * stride + i);
      const bool covered = i >= c.head_first * 128 && i < (c.head_first + c.heads) * 128;
      if (covered) {
        if (device_back[at] != packed[at]) ++scatter_bad;  // the round trip restores every covered element
      } else if (device_back[at] != sentinel) {
        ++scatter_untouched_bad;  // a head outside the covered range, or the row's tail: not this operation's to touch
      }
    }
  }
  std::printf("    [move] %-34s rows %3lld slots %3lld heads %lld first %lld strides %lld/%lld offsets %llu/%llu: gather %zu, scatter %zu, "
              "untouched %zu+%zu, guard %zu\n",
              c.name, static_cast<long long>(c.rows), static_cast<long long>(c.slots), static_cast<long long>(c.heads),
              static_cast<long long>(c.head_first), static_cast<long long>(stride), static_cast<long long>(tiled_stride),
              static_cast<unsigned long long>(c.packed_offset), static_cast<unsigned long long>(c.tiled_offset), gather_bad, scatter_bad,
              gather_untouched_bad, scatter_untouched_bad, guard_bad);
  ZT_CHECK_EQ(gather_bad, 0u);
  ZT_CHECK_EQ(scatter_bad, 0u);
  ZT_CHECK_EQ(gather_untouched_bad, 0u);
  ZT_CHECK_EQ(scatter_untouched_bad, 0u);
  ZT_CHECK_EQ(guard_bad, 0u);
}

}  // namespace

ZT_TEST(cuda_veda_device, gather_and_scatter_are_exact_at_every_alignment_the_abi_allows) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  const MoveCase cases[] = {
      // The dense layout (strides 0): every address 16-byte aligned, the vector path.
      {"dense, 16-byte aligned", 300, 384, 4, 0, 0, 0, 0, 0},
      // A covered range in the middle of a wider row, strides multiples of 8 elements: still the vector path.
      {"middle of a wider row", 261, 384, 3, 5, 10 * 128, 3 * 128 + 8, 0, 0},
      // Strides a multiple of 2 elements but not of 8: the 4-byte path.
      {"row stride + 2 elements", 200, 256, 2, 1, 4 * 128 + 2, 2 * 128 + 2, 0, 0},
      // Strides that are odd: the 2-byte path (a 4-byte access would straddle on every other row).
      {"row stride + 1 element", 200, 256, 2, 1, 4 * 128 + 1, 2 * 128 + 1, 0, 0},
      // The buffers themselves at a 2-byte offset (a bf16 pointer is only promised 2-byte alignment).
      {"buffers at a 2-byte offset", 130, 256, 4, 0, 6 * 128, 4 * 128, 2, 2},
      // ... and at a 4-byte offset.
      {"buffers at a 4-byte offset", 130, 256, 4, 2, 6 * 128, 4 * 128, 4, 4},
      // ... one side only: the packed buffer aligned, the tiled one not.
      {"tiled buffer at a 6-byte offset", 130, 256, 4, 2, 6 * 128, 4 * 128, 0, 6},
      // A single head, a single tile of slots.
      {"one head, one tile", 100, 128, 1, 7, 8 * 128, 128, 0, 0},
      // The production geometry's shape: 56 heads, a stride of the whole row.
      {"56 heads", 130, 256, 56, 0, 0, 0, 0, 0},
  };
  for (const MoveCase& c : cases) run_move_case(ctx, plugin, c);
}

// ---------------------------------------------------------------------------------------------------------------------------- TRIP_POOL

ZT_TEST(cuda_veda_device, trip_pool_matches_the_host_reference_to_the_bit) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  constexpr std::int64_t kHeads = 6;
  constexpr std::int64_t kSlots = 7 * 128;  // seven tiles: five video tiles and two others the pool ignores
  constexpr std::int64_t kVideoTiles = 5;
  Noise noise{424242u};
  const std::vector<std::uint16_t> tiles = bf16_noise(static_cast<std::size_t>(kSlots * kHeads * 128), noise, 3.0f);
  // Full tiles, a partial one, an empty one and one with a single real row (its mean is that row, its extrema too).
  const std::vector<std::int32_t> valid = {128, 77, 128, 0, 1, 128, 128};

  zethus_op_desc desc = tile_desc(ZETHUS_OP_TRIP_POOL, 0, kHeads, kSlots, 0, 0, 0);
  desc.veda_video_tiles = kVideoTiles;
  ZT_REQUIRE_OK(plugin.op_check(desc));

  const std::size_t out_count = static_cast<std::size_t>(kHeads * kVideoTiles * 384);
  const std::vector<float> start(out_count, -123.0f);
  Placed d_tiles = place(ctx, tiles, 0);
  Placed d_valid = place(ctx, valid, 0);
  Placed d_out = place(ctx, start, 0);
  const host::BufferRef refs[] = {ref(d_tiles), ref(d_valid), ref(d_out)};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<float> device = fetch<float>(ctx, d_out, out_count);

  std::vector<float> reference(start);
  backend::OpOperands operands;
  operands.ptr[0] = operand(tiles);
  operands.ptr[1] = operand(valid);
  operands.ptr[2] = operand(reference);
  operands.count = 3;
  ZT_REQUIRE_OK(backend::host_op_run(problem_of(desc), operands));

  std::size_t differing = 0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < out_count; ++i) {
    if (std::memcmp(&device[i], &reference[i], sizeof(float)) != 0) ++differing;
    max_abs = std::max(max_abs, std::fabs(static_cast<double>(device[i]) - static_cast<double>(reference[i])));
  }
  std::printf("    [trip_pool] %lld heads x %lld tiles x 384: %zu of %zu differ from the host reference bitwise, max |d| %.3e, rel L2 %.3e\n",
              static_cast<long long>(kHeads), static_cast<long long>(kVideoTiles), differing, out_count, max_abs, rel_l2(device, reference));
  // The sum is one thread's, in row order, in float32, as the host reference's is; the extrema are exact. A difference here is a real change of
  // the arithmetic, not noise, so the bound is the bit.
  ZT_CHECK_EQ(differing, 0u);
}

// ------------------------------------------------------------------------------------------------------------------ SCATTER_GATED

// ABI 1.8 on the card: VSA's gated return, held to the bit against the host reference. The operation is one fused multiply-add and one rounding
// to bf16 per element, so a kernel that multiplies and then adds disagrees with the reference on cancelling data; every element the operation
// names must come back identical. The heads of `out` outside veda_head_first .. + heads - 1 are not part of it, so they must keep what the
// caller left there. The permutation names every packed row at most once, which the ABI requires; the spare row that padding slots land in is
// unspecified, so it is not compared.
ZT_TEST(cuda_veda_device, the_gated_return_matches_the_host_reference_bit_for_bit) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  constexpr std::int64_t kRows = 130;
  constexpr std::int64_t kSlots = 256;
  constexpr std::int64_t kHeads = 4;
  constexpr std::int64_t kHeadFirst = 8;
  constexpr std::int64_t kRowWidth = 16;
  constexpr std::int64_t kRowStride = kRowWidth * 128;
  constexpr std::int64_t kOutStride = kHeads * 128;
  constexpr std::int64_t kTiles = kSlots / 128;
  const std::uint16_t sentinel = f32_to_bf16(-3.5f);

  Noise noise{20261030u};
  const auto value = [&noise]() { return noise.value(4.0f); };
  const std::vector<std::int32_t> perm = permutation(kRows, kSlots, 61);
  std::vector<std::uint16_t> tiled(static_cast<std::size_t>(kSlots * kOutStride));
  for (std::uint16_t& v : tiled) v = f32_to_bf16(value());
  std::vector<float> coarse(static_cast<std::size_t>(kHeads * kTiles * 128));
  for (float& v : coarse) v = value();
  std::vector<std::uint16_t> gate(static_cast<std::size_t>(kRows * kRowStride));
  for (std::uint16_t& v : gate) v = f32_to_bf16(value());
  const std::vector<std::uint16_t> start(static_cast<std::size_t>((kRows + 1) * kRowStride), sentinel);

  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  zethus_op_desc desc = tile_desc(ZETHUS_OP_SCATTER_GATED, kRows, kHeads, kSlots, kHeadFirst, kRowStride, kOutStride);
  ZT_REQUIRE_OK(plugin.op_check(desc));

  Placed d_perm = place(ctx, perm, 0);
  Placed d_tiled = place(ctx, tiled, 0);
  Placed d_coarse = place(ctx, coarse, 0);
  Placed d_gate = place(ctx, gate, 0);
  Placed d_out = place(ctx, start, 0);
  const host::BufferRef refs[] = {ref(d_perm), ref(d_tiled), ref(d_coarse), ref(d_gate), ref(d_out)};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<std::uint16_t> card = fetch<std::uint16_t>(ctx, d_out, start.size());

  std::vector<std::uint16_t> reference(start);
  backend::OpOperands operands;
  operands.ptr[0] = operand(perm);
  operands.ptr[1] = operand(tiled);
  operands.ptr[2] = operand(coarse);
  operands.ptr[3] = operand(gate);
  operands.ptr[4] = operand(reference);
  operands.count = 5;
  ZT_REQUIRE_OK(backend::host_op_run(problem_of(desc), operands));

  std::size_t differing = 0;
  std::size_t named = 0;
  for (std::int64_t row = 0; row < kRows; ++row) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t d = 0; d < 128; ++d) {
        const std::size_t at = static_cast<std::size_t>(row * kRowStride + (kHeadFirst + h) * 128 + d);
        ++named;
        if (card[at] != reference[at]) ++differing;
      }
    }
  }
  std::size_t untouched_bad = 0;
  for (std::int64_t row = 0; row < kRows; ++row) {
    for (const std::int64_t h : {std::int64_t{0}, kHeadFirst - 1, kHeadFirst + kHeads, kRowWidth - 1}) {
      for (std::int64_t d = 0; d < 128; ++d) {
        if (card[static_cast<std::size_t>(row * kRowStride + h * 128 + d)] != sentinel) ++untouched_bad;
      }
    }
  }
  std::printf("    [scatter_gated] %lld slots x %lld heads: %zu of %zu named elements differ from the host reference (a fused multiply-add and one "
              "rounding, bit for bit), %zu elements outside the chunk changed\n",
              static_cast<long long>(kSlots), static_cast<long long>(kHeads), differing, named, untouched_bad);
  ZT_CHECK_EQ(differing, 0u);
  ZT_CHECK_EQ(untouched_bad, 0u);
}

// ------------------------------------------------------------------------------------------------------------------------ TILE_SCORES

namespace {

// Per row of `tiles` scores of one head, the `keep` largest (by index, ties to the lower index) as a sorted index list, and the margin between the
// last kept and the first dropped score.
struct Kept {
  std::vector<std::int32_t> index;
  double margin{0.0};
};

Kept top_k(const float* scores, std::int64_t tiles, std::int64_t keep) {
  std::vector<std::int32_t> order(static_cast<std::size_t>(tiles));
  for (std::int64_t i = 0; i < tiles; ++i) order[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
  std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) { return scores[a] > scores[b]; });
  Kept kept;
  kept.index.assign(order.begin(), order.begin() + keep);
  std::sort(kept.index.begin(), kept.index.end());
  kept.margin = keep < tiles ? static_cast<double>(scores[order[static_cast<std::size_t>(keep - 1)]]) - static_cast<double>(scores[order[static_cast<std::size_t>(keep)]]) : 1e9;
  return kept;
}

void run_tile_scores(host::Context& ctx, const host::Plugin& plugin, std::int64_t heads, std::int64_t tiles, bool rotate, std::uint64_t weight_offset,
                     std::uint32_t seed) {
  constexpr std::int64_t kFeatures = 384;
  constexpr std::int64_t kHeadDim = 128;
  Noise noise{seed};
  // Pooled features as TRIP_POOL writes them: a mean part and a maximum / minimum pair, float32 values that are bf16 in origin.
  std::vector<float> features_q(static_cast<std::size_t>(heads * tiles * kFeatures));
  std::vector<float> features_k(features_q.size());
  for (float& v : features_q) v = noise.value(2.0f);
  for (float& v : features_k) v = noise.value(2.0f);
  const std::vector<std::uint16_t> wq = bf16_noise(static_cast<std::size_t>(heads * kHeadDim * kFeatures), noise, 0.2f);
  const std::vector<std::uint16_t> wk = bf16_noise(static_cast<std::size_t>(heads * kHeadDim * kFeatures), noise, 0.2f);

  zethus_op_desc desc = host::make_op_desc();
  desc.kind = ZETHUS_OP_TILE_SCORES;
  desc.dtype = ZETHUS_DTYPE_F32;
  desc.cols = kFeatures;
  desc.heads = heads;
  desc.head_dim = kHeadDim;
  desc.scalar = rotate ? 64.0 : 0.0;
  desc.veda_video_tiles = tiles;
  ZT_REQUIRE_OK(plugin.op_check(desc));

  const std::size_t score_count = static_cast<std::size_t>(heads * tiles * tiles);
  const std::vector<float> start(score_count, -9.0f);
  Placed d_fq = place(ctx, features_q, 0);
  Placed d_fk = place(ctx, features_k, 0);
  Placed d_wq = place(ctx, wq, weight_offset);
  Placed d_wk = place(ctx, wk, weight_offset);
  Placed d_scores = place(ctx, start, 0);
  const host::BufferRef refs[] = {ref(d_fq), ref(d_fk), ref(d_wq), ref(d_wk), ref(d_scores)};
  ZT_REQUIRE_OK(ctx.op(desc, refs));
  ZT_REQUIRE_OK(ctx.synchronize());
  const std::vector<float> device = fetch<float>(ctx, d_scores, score_count);

  std::vector<float> reference(start);
  backend::OpOperands operands;
  operands.ptr[0] = operand(features_q);
  operands.ptr[1] = operand(features_k);
  operands.ptr[2] = operand(wq);
  operands.ptr[3] = operand(wk);
  operands.ptr[4] = operand(reference);
  operands.count = 5;
  ZT_REQUIRE_OK(backend::host_op_run(problem_of(desc), operands));

  const double rel = rel_l2(device, reference);
  // The tiles each row keeps (a tenth of them, at least four), compared wherever the reference's own margin is wider than the tolerance.
  const std::int64_t keep = std::max<std::int64_t>(4, tiles / 10);
  std::size_t rows_compared = 0;
  std::size_t rows_differing = 0;
  double scale = 0.0;
  for (const float v : reference) scale = std::max(scale, static_cast<double>(std::fabs(v)));
  for (std::int64_t row = 0; row < heads * tiles; ++row) {
    const Kept want = top_k(reference.data() + row * tiles, tiles, keep);
    if (want.margin < 4e-4 * scale) continue;  // inside the tolerance either choice is right
    const Kept got = top_k(device.data() + row * tiles, tiles, keep);
    ++rows_compared;
    if (got.index != want.index) ++rows_differing;
  }
  std::printf("    [tile_scores] %lld heads x %lld tiles, %s, weights at +%llu bytes: rel L2 %.3e against the host reference; %zu of %zu rows "
              "outside the margin keep different tiles\n",
              static_cast<long long>(heads), static_cast<long long>(tiles), rotate ? "rotated" : "plain",
              static_cast<unsigned long long>(weight_offset), rel, rows_differing, rows_compared);
  ZT_CHECK(rel <= 1.0e-4);
  ZT_CHECK_EQ(rows_differing, 0u);
  ZT_CHECK(rows_compared > 0);
}

}  // namespace

ZT_TEST(cuda_veda_device, the_predictors_scores_agree_with_the_host_reference_and_keep_the_same_tiles) {
  if (!lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin plugin = cuda_plugin();
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context& ctx = created.value();

  run_tile_scores(ctx, plugin, 4, 33, true, 0, 11);    // a layer's head group at the golden's smallest grid
  run_tile_scores(ctx, plugin, 6, 57, true, 0, 12);    // a tile count that is not a multiple of anything the kernels step by
  run_tile_scores(ctx, plugin, 3, 40, false, 0, 13);   // a bundle whose predictor is not rotated
  run_tile_scores(ctx, plugin, 5, 21, true, 2, 14);    // projections that are only 2-byte aligned
  run_tile_scores(ctx, plugin, 56, 120, true, 0, 15);  // the production envelope: 56 heads of 120 video tiles
}
