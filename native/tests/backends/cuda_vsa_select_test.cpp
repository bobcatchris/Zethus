// CUDA port of hip_vsa_select_test.cpp: the same cases, held to the same definitions, against the CUDA plugin. The test drives the plugin through the
// C ABI only (no vendor library, no plugin internals), so what changed from the HIP file is the plugin it loads and the names; nothing was
// loosened. A failure here is the CUDA kernel or its launch, not the case.
//
// VSA_SELECT (ABI 1.13) on the card, held to the host reference (Z-153, the FastH3 step-time ladder).
//
// The operation is a comparison and a copy: the same scores give the same tiles on every backend, so the card has to agree with the host reference in
// every word of the selection table, and there is no tolerance to hold it to. The host reference picks a region's tiles by a partial sort; the card's
// kernel counts, for every tile, how many tiles of the region beat it, and takes the ones fewer than `keep` do (ties to the lower tile, a NaN counting
// as minus infinity: the order in backend.h). This is the test that says the two are the same selection, over the layouts the host test holds the
// reference to the definition with (tables of one region and of eight, regions that keep one tile, every tile or more than there are, entries that are not
// regions, overlapping regions, a table that keeps more than the video has) and the score patterns that give a selection trouble (ties, equal scores, NaNs
// of both signs, infinities, zeros of both signs), plus the shapes the host test is too slow to take through the definition: the tile counts of a FastH3
// job at the head counts it runs, a job of the most tiles the kernel's LDS holds, and tables spread over more heads than the card has compute units.
//
// Also: tensors at odd offsets (the operation takes slices of larger buffers), guard bytes around every buffer (nothing outside the table is written, the
// scores and the regions come back as they went in), several operations in a row on one stream with different region tables (each sees its own), and what
// the operation costs at a FastH3 step's shape: 100 calls of 38 or 18 heads over 214 tiles, next to what the host's selection costs there.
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
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "vsa_select_cases.hpp"
#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace vsa_select_cases;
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

std::vector<std::int32_t> decode_i32(const std::vector<std::byte>& bytes) {
  std::vector<std::int32_t> out(bytes.size() / 4);
  if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * 4);
  return out;
}

zethus_op_desc vsa_desc(const Shape& s) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_VSA_SELECT;
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.heads = s.heads;
  d.cols = s.tiles;
  d.veda_video_tiles = s.video;
  return d;
}

// The host reference's selection, from a table that holds `fill` everywhere.
std::vector<std::int32_t> run_reference(const Shape& s, std::vector<float> scores, std::vector<std::int32_t> regions, std::int32_t fill) {
  const zethus_op_desc d = vsa_desc(s);
  const auto p = backend::validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  std::vector<std::int32_t> table(scores.size(), fill);
  backend::OpOperands operands;
  operands.count = 3;
  operands.ptr[0] = scores.data();
  operands.ptr[1] = regions.data();
  operands.ptr[2] = table.data();
  ZT_REQUIRE_OK(backend::host_op_run(p.value(), operands));
  return table;
}

// Every tensor sits at its own offset (in bytes) into a buffer of its own, with 64 guard bytes before and after.
struct Offsets {
  std::uint64_t scores{0}, regions{0}, index{0};
};

constexpr std::uint64_t kGuard = 64;

host::Buffer padded(std::uint64_t bytes, std::uint64_t offset) {
  host::Buffer b = empty_buffer(bytes + offset + 2 * kGuard);
  upload_bytes(b, 0, std::vector<std::byte>(static_cast<std::size_t>(bytes + offset + 2 * kGuard), std::byte{0xC3}));
  return b;
}

// The number of bytes of `all` outside [kGuard + offset, kGuard + offset + payload) that are not the guard pattern.
std::size_t guard_damage(const std::vector<std::byte>& all, std::uint64_t offset, std::uint64_t payload) {
  std::size_t damaged = 0;
  for (std::uint64_t i = 0; i < kGuard + offset; ++i) damaged += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  for (std::uint64_t i = kGuard + offset + payload; i < all.size(); ++i) damaged += all[static_cast<std::size_t>(i)] != std::byte{0xC3} ? 1u : 0u;
  return damaged;
}

// The operation on the card, from a table that holds `fill` everywhere: returns the table, and checks the guard bytes and that the scores and the
// regions came back as they went in.
std::vector<std::int32_t> run_card(const Shape& s, const std::vector<float>& scores, const std::vector<std::int32_t>& regions, std::int32_t fill,
                                   const Offsets& at = {}) {
  const std::uint64_t score_bytes = scores.size() * 4, region_bytes = regions.size() * 4;
  host::Buffer score_buffer = padded(score_bytes, at.scores), region_buffer = padded(region_bytes, at.regions), index_buffer = padded(score_bytes, at.index);
  upload_bytes(score_buffer, kGuard + at.scores, encode_f32(scores));
  upload_bytes(region_buffer, kGuard + at.regions, encode_i32(regions));
  upload_bytes(index_buffer, kGuard + at.index, encode_i32(std::vector<std::int32_t>(scores.size(), fill)));
  const BufferRef refs[] = {{&score_buffer, kGuard + at.scores}, {&region_buffer, kGuard + at.regions}, {&index_buffer, kGuard + at.index}};
  ZT_REQUIRE_OK(device().ctx.op(vsa_desc(s), refs));

  const std::vector<std::byte> index_all = download_bytes(index_buffer, 0, static_cast<std::size_t>(score_bytes + at.index + 2 * kGuard));
  const std::vector<std::byte> score_all = download_bytes(score_buffer, 0, static_cast<std::size_t>(score_bytes + at.scores + 2 * kGuard));
  const std::vector<std::byte> region_all = download_bytes(region_buffer, 0, static_cast<std::size_t>(region_bytes + at.regions + 2 * kGuard));
  const std::size_t damaged = guard_damage(index_all, at.index, score_bytes) + guard_damage(score_all, at.scores, score_bytes) +
                              guard_damage(region_all, at.regions, region_bytes);
  if (damaged != 0) std::printf("    [cuda_vsa_select] %s: %zu guard bytes around the buffers were written\n", label(s).c_str(), damaged);
  ZT_CHECK_EQ(damaged, 0u);
  const std::vector<std::byte> scores_back(score_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.scores),
                                           score_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.scores + score_bytes));
  const std::vector<std::byte> regions_back(region_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.regions),
                                            region_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.regions + region_bytes));
  ZT_CHECK(scores_back == encode_f32(scores));
  ZT_CHECK(regions_back == encode_i32(regions));
  return decode_i32(std::vector<std::byte>(index_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.index),
                                           index_all.begin() + static_cast<std::ptrdiff_t>(kGuard + at.index + score_bytes)));
}

// Compares the card with the host reference; returns how many entries differ.
std::size_t compare_with_reference(const Shape& s, Pattern pattern, std::uint64_t seed, const Offsets& at = {}) {
  const std::vector<std::int32_t> regions = region_table(s.regions);
  const std::vector<float> scores = make_scores(s, pattern, seed);
  const std::vector<std::int32_t> want = run_reference(s, scores, regions, kUntouched);
  const std::vector<std::int32_t> got = run_card(s, scores, regions, kUntouched, at);
  ZT_REQUIRE_EQ(got.size(), want.size());
  std::size_t wrong = 0, first = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (got[i] != want[i]) {
      if (wrong == 0) first = i;
      ++wrong;
    }
  }
  if (wrong != 0) {
    std::printf("    [cuda_vsa_select] %s, %s scores: %zu of %zu entries differ from the host reference, the first at %zu (card %d, host %d)\n",
                label(s).c_str(), pattern_name(pattern), wrong, want.size(), first, static_cast<int>(got[first]), static_cast<int>(want[first]));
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

// The shapes the host test is too slow to take through the definition (the host reference sorts, so these are quick for it).
std::vector<Shape> big_layouts() {
  return {
      shape(38, 214, 193, {{21, 214, 21}}),                // a FastH3 chunk of the two-chunk layers' larger half
      shape(18, 214, 193, {{21, 214, 21}}),                // and the smaller
      shape(38, 214, 193, {{21, 100, 8}, {100, 214, 13}}), // the same in two regions
      shape(7, 512, 500, {{12, 256, 30}, {256, 512, 30}}), // the sparse kernel's largest job (512 tiles), an odd head count
      shape(1, 1024, 1000, {{24, 1024, 16}}),              // the most tiles the kernel's LDS holds
      shape(1, 1024, 1024, {{0, 1024, 64}}),               // and with no prefix at all
      shape(1, 1024, 1024, {{0, 1024, 1024}}),             // every tile kept
      shape(97, 130, 100, {{30, 130, 12}}),                // far more heads than the card has compute units
  };
}

}  // namespace

ZT_TEST(cuda_vsa_select, the_plugin_takes_the_shapes_of_the_model) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const host::Plugin& plugin = device().plugin;
  for (const Shape& s : layouts()) ZT_CHECK_OK(plugin.op_check(vsa_desc(s)));
  for (const Shape& s : big_layouts()) ZT_CHECK_OK(plugin.op_check(vsa_desc(s)));
  // the scores are float32 and the tables int32, and a block's LDS holds 1024 tiles: anything else is well formed and not done
  zethus_op_desc d = vsa_desc(shape(2, 16, 12, {}));
  d.dtype = ZETHUS_DTYPE_BF16;
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
  d = vsa_desc(shape(2, 16, 12, {}));
  d.aux_dtype = ZETHUS_DTYPE_F32;
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
  d = vsa_desc(shape(1, ZETHUS_VSA_SELECT_MAX_TILES + 1, 1, {}));
  ZT_CHECK_ERR(plugin.op_check(d), Errc::Unsupported);
}

ZT_TEST(cuda_vsa_select, every_layout_is_the_host_reference_to_the_word) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t cases = 0, wrong_cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : layouts()) {
    for (const Pattern pattern : kPatterns) {
      const std::size_t wrong = compare_with_reference(s, pattern, ++seed);
      ++cases;
      wrong_cases += wrong != 0 ? 1u : 0u;
      wrong_words += wrong;
    }
  }
  std::printf("    [cuda_vsa_select] %zu cases (%zu layouts, %zu score patterns): %zu differ from the host reference, %zu entries\n", cases, layouts().size(),
              std::size(kPatterns), wrong_cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_vsa_select, the_big_shapes_are_the_host_reference_to_the_word) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  std::size_t cases = 0, wrong_words = 0;
  std::uint64_t seed = 100;
  for (const Shape& s : big_layouts()) {
    for (const Pattern pattern : kPatterns) {
      wrong_words += compare_with_reference(s, pattern, ++seed);
      ++cases;
    }
  }
  std::printf("    [cuda_vsa_select] %zu cases at the big shapes: %zu entries differ from the host reference\n", cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_vsa_select, tensors_at_odd_offsets_are_the_same_tensors) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The engine hands the operation slices of larger buffers: the base address of a tensor is not the buffer's. The plugin keeps every access to
  // the element size's alignment, so these are the offsets a slice can have.
  const Offsets cases[] = {
      {4, 4, 4},       // all of them by one word
      {0, 4, 0},       // only the region table
      {4, 0, 0},       // only the scores
      {0, 0, 4},       // only the selection table
      {8, 12, 20},     // distances that are not multiples of 16
      {16, 32, 48},    // aligned, at different distances from the buffers' bases
  };
  std::size_t wrong_words = 0;
  std::uint64_t seed = 300;
  for (const Shape& s : {layouts()[3], layouts()[4], layouts()[12], layouts()[13]}) {
    for (const Pattern pattern : {Pattern::Normal, Pattern::Ties, Pattern::Nans}) {
      for (const Offsets& at : cases) wrong_words += compare_with_reference(s, pattern, ++seed, at);
    }
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_vsa_select, calls_in_a_row_on_one_stream_each_see_their_own_regions) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The chunks of one layer run the operation back to back on one stream, over different scores, with the same region table, into the same table
  // buffer's different slices. Here the region table changes between calls too, and nothing is waited for between the launches: the stream orders
  // the uploads and the launches, and every call must see the table it was given.
  const Shape s = shape(5, 90, 70, {});
  const std::vector<std::vector<Region>> tables = {{{20, 90, 6}}, {{20, 55, 3}, {55, 90, 4}}, {{20, 90, 1}}, {{25, 30, 9}, {30, 90, 2}}, {{20, 90, 70}}};
  const std::size_t score_bytes = static_cast<std::size_t>(s.heads * s.tiles * s.tiles) * 4;
  const std::size_t count = tables.size();
  host::Buffer scores = empty_buffer(count * score_bytes), index = empty_buffer(count * score_bytes), regions = empty_buffer(count * 3 * ZETHUS_VSA_SELECT_MAX_REGIONS * 4);
  std::vector<std::vector<float>> all_scores;
  for (std::size_t i = 0; i < count; ++i) {
    all_scores.push_back(make_scores(s, kPatterns[i % std::size(kPatterns)], 900 + i));
    upload_bytes(scores, i * score_bytes, encode_f32(all_scores.back()));
    upload_bytes(regions, i * 3 * ZETHUS_VSA_SELECT_MAX_REGIONS * 4, encode_i32(region_table(tables[i])));
    upload_bytes(index, i * score_bytes, encode_i32(std::vector<std::int32_t>(score_bytes / 4, kUntouched)));
  }
  for (std::size_t i = 0; i < count; ++i) {
    const BufferRef refs[] = {{&scores, i * score_bytes}, {&regions, i * 3 * ZETHUS_VSA_SELECT_MAX_REGIONS * 4}, {&index, i * score_bytes}};
    ZT_REQUIRE_OK(device().ctx.op(vsa_desc(s), refs));
  }
  std::size_t wrong_words = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::vector<std::int32_t> got = decode_i32(download_bytes(index, i * score_bytes, score_bytes));
    const std::vector<std::int32_t> want = run_reference(s, all_scores[i], region_table(tables[i]), kUntouched);
    for (std::size_t e = 0; e < want.size(); ++e) wrong_words += got[e] != want[e] ? 1u : 0u;
  }
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(cuda_vsa_select, what_it_costs_at_the_shapes_of_a_fasth3_step) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // A FastH3 step runs 100 chunks of heads (38 of 50 layers' chunks hold 38 heads, the rest 18: two chunks a layer, 50 layers), each over 214 tiles
  // with 193 of them video tiles in one region that keeps 21.
  for (const std::int64_t heads : {38, 18}) {
    const Shape s = shape(heads, 214, 193, {{21, 214, 21}});
    const std::vector<float> scores = make_scores(s, Pattern::Normal, 11);
    const std::vector<std::int32_t> regions = region_table(s.regions);
    const std::uint64_t score_bytes = scores.size() * 4;
    host::Buffer score_buffer = empty_buffer(score_bytes), region_buffer = empty_buffer(regions.size() * 4), index_buffer = empty_buffer(score_bytes);
    upload_bytes(score_buffer, 0, encode_f32(scores));
    upload_bytes(region_buffer, 0, encode_i32(regions));
    upload_bytes(index_buffer, 0, encode_i32(std::vector<std::int32_t>(scores.size(), 0)));
    const BufferRef refs[] = {{&score_buffer, 0}, {&region_buffer, 0}, {&index_buffer, 0}};
    const zethus_op_desc d = vsa_desc(s);
    const double seconds = seconds_per_call(50, [&] { ZT_REQUIRE_OK(device().ctx.op(d, refs)); });
    // what the host's selection costs on the same scores: the host reference's partial sort, one thread (the core's own select_vsa_tiles uses up to 16)
    const std::vector<std::int32_t> table = run_reference(s, scores, regions, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) (void)run_reference(s, scores, regions, 0);
    const double host_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3.0;
    std::printf("    VSA_SELECT %2lld heads x 214 tiles (193 video, keep 21)   %8.3f ms a call   per FastH3 step (100 chunks of this size)  %.3f s   "
                "(host reference, one thread: %.1f ms a call)\n",
                static_cast<long long>(heads), seconds * 1e3, seconds * 100.0, host_seconds * 1e3);
    ZT_CHECK(!table.empty());
  }
}
