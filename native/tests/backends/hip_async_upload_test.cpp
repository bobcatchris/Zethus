// buffer_upload_async, context_mark and context_fence_uploads (ABI 1.10) on the card: the part of the contract only a real second stream can
// break. The rules the adapter enforces (use after an unfenced upload, overwrite after use, a forgotten mark) and the shape of the calls are
// held by the conformance cases every plugin runs (async_upload_conformance.hpp); what is held here is the device's ordering and what it buys:
//
//   * the copy waits for the work the mark stands for. A weight buffer is read by a chain of int8 products long enough that a copy which began
//     at once would land in the middle of it; the mark is taken after the chain, the new weights go up behind it, and every product of the chain
//     must still be the product of the old weights, bit for bit, while the product after the fence is the new weights' (the reference of each
//     is a synchronous upload into a buffer of its own and the same product);
//   * the pinned staging ring turns over many times (far more bytes than its slots hold) and every byte arrives, at offsets that are not slot
//     boundaries, including a copy that does not fill a slot and one that is split over several;
//   * the copy and the compute overlap: a chain of products, an event taken after it (context_mark, which also hands the queued products to the
//     GPU: the runtime holds a batch of launches until something submits it) and a stream of async copies take the longer of the two, not their
//     sum, and a gigabyte of copies beside a hundred milliseconds of products costs them next to nothing (what the transformer's block streaming
//     is built on). Without the event the same copies are carried out before the products start; that is printed as the finding it is;
//   * the copy counters say what the driver was handed: a request split over the ring's slots is several submissions, a synchronous upload and
//     a download are counted as what they are, and the mark stall is the device's own time between two events, not the microseconds the CPU
//     spent queueing the wait (the two last cases; with ZETHUS_OP_PROFILE off, which drains every copy and changes the counts by design).
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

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

class Xorshift {
 public:
  explicit Xorshift(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }

 private:
  std::uint64_t state_;
};

std::vector<std::int8_t> random_int8(std::size_t count, std::uint64_t seed) {
  Xorshift rng(seed);
  std::vector<std::int8_t> out(count);
  for (std::size_t i = 0; i < count; i += 8) {
    const std::uint64_t word = rng.next();
    for (std::size_t j = 0; j < 8 && i + j < count; ++j) out[i + j] = static_cast<std::int8_t>((word >> (8 * j)) & 0xFF);
  }
  return out;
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

host::Buffer empty_buffer(std::uint64_t bytes) {
  Result<host::Buffer> b = device().ctx.allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

template <class T>
host::Buffer to_device(const std::vector<T>& values) {
  host::Buffer b = empty_buffer(values.size() * sizeof(T));
  ZT_REQUIRE_OK(device().ctx.upload(b, 0, std::as_bytes(std::span<const T>(values))));
  return b;
}

template <class T>
std::vector<T> from_device(const host::Buffer& buffer, std::size_t count) {
  std::vector<T> out(count);
  ZT_REQUIRE_OK(device().ctx.synchronize());
  ZT_REQUIRE_OK(device().ctx.download(buffer, 0, std::as_writable_bytes(std::span<T>(out))));
  return out;
}

// C[m, n] (int32) = A[m, k] x W[n, k]^T, int8 operands: the product of the FastH3 linear layers. "" when this card has no int8 product.
struct Product {
  zethus_gemm_desc desc;
  bool available{false};
};

Product make_product(std::int64_t m, std::int64_t n, std::int64_t k) {
  Product p;
  p.desc = host::make_gemm_desc();
  p.desc.m = m;
  p.desc.n = n;
  p.desc.k = k;
  p.desc.batch = 1;
  p.desc.trans_b = ZETHUS_TRANS_TRANSPOSE;
  p.desc.a_type = ZETHUS_DTYPE_I8;
  p.desc.b_type = ZETHUS_DTYPE_I8;
  p.desc.c_type = ZETHUS_DTYPE_I32;
  p.desc.compute_type = ZETHUS_DTYPE_I32;
  p.desc.lda = k;
  p.desc.ldb = k;
  p.desc.ldc = n;
  p.desc.alpha = 1.0;
  p.desc.beta = 0.0;
  for (const char* implementation : {"rocblas_gemm_ex", "hipblas_gemm_ex"}) {
    p.desc.implementation = implementation;
    if (device().plugin.gemm_check(p.desc).ok()) {
      p.available = true;
      return p;
    }
  }
  p.desc.implementation = nullptr;
  return p;
}

Status run_product(const Product& p, const host::Buffer& a, const host::Buffer& w, const host::Buffer& c) {
  Result<host::GemmRunReport> report = device().ctx.gemm(p.desc, {&a, 0}, {&w, 0}, {&c, 0});
  if (!report) return std::move(report).take_error();
  return {};
}

std::span<const std::byte> bytes_of(const std::vector<std::int8_t>& v) { return std::as_bytes(std::span<const std::int8_t>(v)); }

// ---------------------------------------------------------------------------------------------------------------------------------------

ZT_TEST(hip_async_upload, the_copy_waits_for_the_products_the_mark_stands_for) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = 4096, n = 4096, k = 4096;
  const Product product = make_product(m, n, k);
  if (!product.available) ZT_SKIP("this card has no int8 product to hold the order with");
  const std::size_t weight_bytes = static_cast<std::size_t>(n * k);
  const std::vector<std::int8_t> activations = random_int8(static_cast<std::size_t>(m * k), 1);
  const std::vector<std::int8_t> old_weights = random_int8(weight_bytes, 2);
  const std::vector<std::int8_t> new_weights = random_int8(weight_bytes, 3);
  ZT_REQUIRE(old_weights != new_weights);

  host::Buffer a = to_device(activations);
  host::Buffer w = to_device(old_weights);
  host::Buffer w_old_reference = to_device(old_weights);
  host::Buffer w_new_reference = to_device(new_weights);
  const std::uint64_t c_bytes = static_cast<std::uint64_t>(m * n) * 4;
  host::Buffer reference_old = empty_buffer(c_bytes), reference_new = empty_buffer(c_bytes);
  ZT_REQUIRE_OK(run_product(product, a, w_old_reference, reference_old));
  ZT_REQUIRE_OK(run_product(product, a, w_new_reference, reference_new));
  const std::vector<std::int32_t> want_old = from_device<std::int32_t>(reference_old, static_cast<std::size_t>(m * n));
  const std::vector<std::int32_t> want_new = from_device<std::int32_t>(reference_new, static_cast<std::size_t>(m * n));
  ZT_REQUIRE(want_old != want_new);

  // a few outputs in turn: the products that would see the new weights, were the copy to overtake them, are the last of the chain
  constexpr int kOutputs = 4, kChain = 24;
  std::vector<host::Buffer> outputs;
  for (int i = 0; i < kOutputs; ++i) outputs.push_back(empty_buffer(c_bytes));
  host::Buffer after_fence = empty_buffer(c_bytes);

  for (int round = 0; round < 3; ++round) {
    // each round starts from the old weights, uploaded the ordinary way
    ZT_REQUIRE_OK(device().ctx.upload(w, 0, bytes_of(old_weights)));
    const auto started = Clock::now();
    for (int i = 0; i < kChain; ++i) ZT_REQUIRE_OK(run_product(product, a, w, outputs[static_cast<std::size_t>(i % kOutputs)]));
    Result<std::uint64_t> mark = device().ctx.mark();
    ZT_REQUIRE_OK(mark);
    ZT_REQUIRE_OK(device().ctx.upload_async(w, 0, bytes_of(new_weights), mark.value()));
    const double queued_s = seconds_since(started);
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(run_product(product, a, w, after_fence));
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double total_s = seconds_since(started);
    std::printf("    [hip_async_upload] round %d: the chain of %d products and the copy queued in %.1f ms, all done in %.1f ms\n", round, kChain,
                queued_s * 1e3, total_s * 1e3);
    // the chain returned to the host long before it ended (the work is queued, not waited for): the copy was queued behind it
    ZT_CHECK(queued_s < total_s);

    for (int i = 0; i < kOutputs; ++i) {
      const std::vector<std::int32_t> got = from_device<std::int32_t>(outputs[static_cast<std::size_t>(i)], static_cast<std::size_t>(m * n));
      std::size_t wrong = 0;
      for (std::size_t j = 0; j < got.size(); ++j) wrong += got[j] != want_old[j] ? 1u : 0u;
      if (wrong != 0) {
        zt::record_failure(__FILE__, __LINE__, "round " + std::to_string(round) + ": " + std::to_string(wrong) + " of " + std::to_string(got.size()) +
                                                    " outputs of the chain's output " + std::to_string(i) + " are not the old weights' product: the copy overtook the work it waited for");
      }
    }
    const std::vector<std::int32_t> got_new = from_device<std::int32_t>(after_fence, static_cast<std::size_t>(m * n));
    ZT_CHECK(got_new == want_new);
  }
}

// One wait on a mark covers every copy queued behind it, so a copy that names the mark the copy stream already waited for does not wait
// again, and a copy that names a later mark must. Two chains of products read two weight buffers. The copies under the first mark (two halves
// of one buffer's new weights, the second naming the same mark) go in behind the first chain; the copy under the second mark overwrites the
// buffer the second chain is still reading, a chain that was queued after the first mark had been taken and waited for. Every product of each
// chain must be the old weights' product, bit for bit, and the products after the fence the new weights'.
ZT_TEST(hip_async_upload, a_later_mark_is_waited_for_after_an_earlier_one_was_and_copies_under_one_mark_share_its_wait) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = 4096, n = 4096, k = 4096;
  const Product product = make_product(m, n, k);
  if (!product.available) ZT_SKIP("this card has no int8 product to hold the order with");
  const std::size_t weight_bytes = static_cast<std::size_t>(n * k);
  const std::size_t outputs_count = static_cast<std::size_t>(m * n);
  const std::uint64_t c_bytes = static_cast<std::uint64_t>(outputs_count) * 4;
  const std::vector<std::int8_t> activations = random_int8(static_cast<std::size_t>(m * k), 51);
  const std::vector<std::int8_t> old_1 = random_int8(weight_bytes, 52), new_1 = random_int8(weight_bytes, 53);
  const std::vector<std::int8_t> old_2 = random_int8(weight_bytes, 54), new_2 = random_int8(weight_bytes, 55);
  host::Buffer a = to_device(activations);
  host::Buffer w_1 = to_device(old_1), w_2 = to_device(old_2);
  host::Buffer reference_weights = empty_buffer(weight_bytes), reference_output = empty_buffer(c_bytes);
  const auto product_of = [&](const std::vector<std::int8_t>& weights) {
    ZT_REQUIRE_OK(device().ctx.upload(reference_weights, 0, bytes_of(weights)));
    ZT_REQUIRE_OK(run_product(product, a, reference_weights, reference_output));
    return from_device<std::int32_t>(reference_output, outputs_count);
  };
  const std::vector<std::int32_t> want_old_1 = product_of(old_1), want_new_1 = product_of(new_1);
  const std::vector<std::int32_t> want_old_2 = product_of(old_2), want_new_2 = product_of(new_2);
  ZT_REQUIRE(want_old_1 != want_new_1);
  ZT_REQUIRE(want_old_2 != want_new_2);

  constexpr int kOutputs = 4, kChain = 24;
  std::vector<host::Buffer> chain_1, chain_2;
  for (int i = 0; i < kOutputs; ++i) {
    chain_1.push_back(empty_buffer(c_bytes));
    chain_2.push_back(empty_buffer(c_bytes));
  }
  host::Buffer after_1 = empty_buffer(c_bytes), after_2 = empty_buffer(c_bytes);
  const std::size_t half = weight_bytes / 2;

  for (int round = 0; round < 3; ++round) {
    ZT_REQUIRE_OK(device().ctx.upload(w_1, 0, bytes_of(old_1)));
    ZT_REQUIRE_OK(device().ctx.upload(w_2, 0, bytes_of(old_2)));
    for (int i = 0; i < kChain; ++i) ZT_REQUIRE_OK(run_product(product, a, w_1, chain_1[static_cast<std::size_t>(i % kOutputs)]));
    Result<std::uint64_t> first = device().ctx.mark();
    ZT_REQUIRE_OK(first);
    const std::span<const std::byte> new_1_bytes = bytes_of(new_1);
    ZT_REQUIRE_OK(device().ctx.upload_async(w_1, 0, new_1_bytes.subspan(0, half), first.value()));
    ZT_REQUIRE_OK(device().ctx.upload_async(w_1, half, new_1_bytes.subspan(half), first.value()));
    for (int i = 0; i < kChain; ++i) ZT_REQUIRE_OK(run_product(product, a, w_2, chain_2[static_cast<std::size_t>(i % kOutputs)]));
    Result<std::uint64_t> second = device().ctx.mark();
    ZT_REQUIRE_OK(second);
    ZT_REQUIRE_OK(device().ctx.upload_async(w_2, 0, bytes_of(new_2), second.value()));
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(run_product(product, a, w_1, after_1));
    ZT_REQUIRE_OK(run_product(product, a, w_2, after_2));
    ZT_REQUIRE_OK(device().ctx.synchronize());

    for (int i = 0; i < kOutputs; ++i) {
      ZT_CHECK(from_device<std::int32_t>(chain_1[static_cast<std::size_t>(i)], outputs_count) == want_old_1);
      ZT_CHECK(from_device<std::int32_t>(chain_2[static_cast<std::size_t>(i)], outputs_count) == want_old_2);
    }
    ZT_CHECK(from_device<std::int32_t>(after_1, outputs_count) == want_new_1);
    ZT_CHECK(from_device<std::int32_t>(after_2, outputs_count) == want_new_2);
  }
}

ZT_TEST(hip_async_upload, the_staging_ring_turns_over_and_every_byte_arrives) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // 4 slots of 16 MiB: 200 MiB in pieces of every awkward size goes through them more than three times over
  const std::size_t total = 200ull << 20;
  host::Buffer destination = empty_buffer(total);
  const std::vector<std::int8_t> data = random_int8(total, 11);
  struct Piece {
    std::size_t offset, size;
  };
  std::vector<Piece> pieces;
  std::size_t at = 0;
  const std::size_t sizes[] = {1, 4095, 4096, (16ull << 20) - 1, 16ull << 20, (16ull << 20) + 1, 3ull << 20, 40ull << 20, 77, 24ull << 20};
  for (std::size_t i = 0; at < total; ++i) {
    const std::size_t size = std::min(sizes[i % (sizeof sizes / sizeof sizes[0])], total - at);
    pieces.push_back({at, size});
    at += size;
  }
  ZT_REQUIRE_EQ(at, total);

  const auto started = Clock::now();
  for (const Piece& piece : pieces) {
    ZT_REQUIRE_OK(device().ctx.upload_async(destination, piece.offset, std::as_bytes(std::span<const std::int8_t>(data).subspan(piece.offset, piece.size)), 0));
  }
  ZT_REQUIRE_OK(device().ctx.fence_uploads());
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double seconds = seconds_since(started);
  std::printf("    [hip_async_upload] %zu MiB in %zu pieces through the staging ring in %.1f ms (%.2f GB/s)\n", total >> 20, pieces.size(), seconds * 1e3,
              static_cast<double>(total) / seconds / 1e9);

  const std::vector<std::int8_t> back = from_device<std::int8_t>(destination, total);
  std::size_t first_wrong = total;
  for (std::size_t i = 0; i < total; ++i) {
    if (back[i] != data[i]) {
      first_wrong = i;
      break;
    }
  }
  if (first_wrong != total) zt::record_failure(__FILE__, __LINE__, "the first byte that did not arrive is at " + std::to_string(first_wrong));
}

// The uploads of one streamed block of the LTX 2.5 checkpoint, in the order the layers come: each int8 matrix with its scale and its bias behind
// it (28 layers), the gate layers, and a few tables: 126 copies, 28 of them matrices and the rest a few kilobytes. `matrix_scale` shrinks the
// matrices (1.0 is a block of 443 MB, 0.25 a block of about 110 MB) and leaves the small ones as they are.
std::vector<std::size_t> streamed_block_sizes(double matrix_scale) {
  Xorshift rng(7);
  struct Kind {
    std::size_t matrix_mib;
    int count;
    std::size_t vector_elements;
  };
  const Kind kinds[] = {{16, 12, 4096}, {4, 8, 2048}, {8, 4, 2048}, {64, 1, 16384}, {16, 1, 4096}, {64, 1, 16384}, {16, 1, 4096}};
  std::vector<std::size_t> sizes;
  for (const Kind& kind : kinds) {
    for (int i = 0; i < kind.count; ++i) {
      sizes.push_back(std::max<std::size_t>(4096, static_cast<std::size_t>(static_cast<double>(kind.matrix_mib << 20) * matrix_scale)) + (rng.next() % 3) * 64);
      sizes.push_back(kind.vector_elements * 4);
      sizes.push_back(kind.vector_elements * 2);
    }
  }
  for (int i = 0; i < 12; ++i) sizes.push_back(256 * 1024 + rng.next() % 1024);
  for (int i = 0; i < 30; ++i) sizes.push_back(4096 + rng.next() % (64 * 1024));
  return sizes;
}

// Every copy of a streamed block staged behind the one before it: the ring turns over twenty times and the host overtakes the DMA engine on
// the large copies, so a slot written before its last reader is done shows as a wrong byte somewhere in the destination. The copies of a
// block are at the offsets they would have in a block's standby buffers (each at a multiple of 64), one block after the other.
ZT_TEST(hip_async_upload, copies_staged_behind_each_other_in_a_slot_arrive_exactly_after_the_ring_turned_over_many_times) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::vector<std::size_t> sizes = streamed_block_sizes(0.25);
  std::size_t block_bytes = 0;
  for (const std::size_t size : sizes) block_bytes += (size + 63) / 64 * 64;
  constexpr int kBlocks = 6;
  const std::size_t total = block_bytes * kBlocks;
  host::Buffer destination = empty_buffer(total);
  const std::vector<std::int8_t> data = random_int8(total, 41);

  std::size_t at = 0;
  std::size_t copies = 0;
  const auto started = Clock::now();
  for (int block = 0; block < kBlocks; ++block) {
    for (const std::size_t size : sizes) {
      ZT_REQUIRE_OK(device().ctx.upload_async(destination, at, std::as_bytes(std::span<const std::int8_t>(data).subspan(at, size)), 0));
      at += (size + 63) / 64 * 64;
      ++copies;
    }
  }
  ZT_REQUIRE_EQ(at, total);
  ZT_REQUIRE_OK(device().ctx.fence_uploads());
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double seconds = seconds_since(started);
  std::printf("    [hip_async_upload] %d blocks of %zu copies (%.1f MB each, %.0f MB in all) in %.1f ms (%.2f GB/s)\n", kBlocks, sizes.size(),
              static_cast<double>(block_bytes) / 1e6, static_cast<double>(total) / 1e6, seconds * 1e3, static_cast<double>(total) / seconds / 1e9);
  ZT_REQUIRE_EQ(copies, sizes.size() * kBlocks);

  const std::vector<std::int8_t> back = from_device<std::int8_t>(destination, total);
  // only the bytes the copies wrote count: the padding between them was never written
  std::size_t wrong = 0, first_wrong = total;
  std::size_t offset = 0;
  for (int block = 0; block < kBlocks; ++block) {
    for (const std::size_t size : sizes) {
      for (std::size_t i = 0; i < size; ++i) {
        if (back[offset + i] != data[offset + i]) {
          ++wrong;
          if (first_wrong == total) first_wrong = offset + i;
        }
      }
      offset += (size + 63) / 64 * 64;
    }
  }
  if (wrong != 0) {
    zt::record_failure(__FILE__, __LINE__, std::to_string(wrong) + " bytes did not arrive, the first at " + std::to_string(first_wrong));
  }
}

// What the staging costs a streamed block: the same bytes as 28 matrices alone, and as the block they are in (the matrices with a hundred small
// tensors between them). Each small tensor used to take a slot and an event of its own, so a block moved at about 60% of what its matrices
// alone did; staged behind each other they cost next to nothing. The ratio, not the rate, is what is checked: the rate is the host's memory
// and the card's link.
ZT_TEST(hip_async_upload, the_small_tensors_of_a_streamed_block_cost_its_staging_next_to_nothing) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::vector<std::size_t> sizes = streamed_block_sizes(1.0);
  std::vector<std::size_t> matrices;
  std::size_t block_bytes = 0, matrix_bytes = 0;
  for (const std::size_t size : sizes) {
    block_bytes += size;
    if (size >= (1u << 20)) {
      matrices.push_back(size);
      matrix_bytes += size;
    }
  }
  const std::size_t window = std::size_t{512} << 20;
  ZT_REQUIRE(block_bytes <= window + (std::size_t{64} << 20));
  host::Buffer destination = empty_buffer(window);
  const std::vector<std::int8_t> data = random_int8(window, 43);
  constexpr int kBlocks = 6;

  const auto stream = [&](const std::vector<std::size_t>& pieces) {
    std::size_t at = 0;
    const auto started = Clock::now();
    for (int block = 0; block < kBlocks; ++block) {
      for (const std::size_t size : pieces) {
        if (at + size > window) at = 0;
        ZT_REQUIRE_OK(device().ctx.upload_async(destination, at, std::as_bytes(std::span<const std::int8_t>(data).subspan(at, size)), 0));
        at += size;
      }
    }
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(device().ctx.synchronize());
    return seconds_since(started);
  };
  stream(sizes);  // the ring itself, the copy stream, the first touch of every page
  double matrices_s = 1e30, block_s = 1e30;
  for (int round = 0; round < 3; ++round) {
    matrices_s = std::min(matrices_s, stream(matrices));
    block_s = std::min(block_s, stream(sizes));
  }
  const double matrices_rate = static_cast<double>(matrix_bytes) * kBlocks / matrices_s / 1e9;
  const double block_rate = static_cast<double>(block_bytes) * kBlocks / block_s / 1e9;
  std::printf("    [hip_async_upload] the %zu matrices of a block alone: %.2f GB/s; the block, with its %zu small copies: %.2f GB/s (%.0f%% of the matrices')\n",
              matrices.size(), matrices_rate, sizes.size() - matrices.size(), block_rate, 100.0 * block_rate / matrices_rate);
  ZT_CHECK(block_rate >= 0.75 * matrices_rate);
}

// What the runtime does with launches is the first thing this test found: the products of a chain are queued with the host back in under a
// millisecond, but the HIP runtime of the Windows driver holds them in a batch until something submits it (a wait, a query, an event). A copy
// queued behind them on the other stream is then carried out while the products are still waiting, and they start after it: the two add up. An
// event taken after the products (context_mark, which the weight streaming takes after every block's run) submits the batch, and the same copy
// then runs beside the products and costs them nothing. Both are printed; the second is the contract.
ZT_TEST(hip_async_upload, a_copy_queued_after_a_mark_runs_beside_the_products_and_one_queued_without_it_does_not) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = 4096, n = 4096, k = 4096;
  const Product product = make_product(m, n, k);
  if (!product.available) ZT_SKIP("this card has no int8 product to overlap with");
  host::Buffer a = to_device(random_int8(static_cast<std::size_t>(m * k), 21));
  host::Buffer w = to_device(random_int8(static_cast<std::size_t>(n * k), 22));
  host::Buffer c = empty_buffer(static_cast<std::uint64_t>(m * n) * 4);
  const std::size_t copy_bytes = 256ull << 20;  // about half of a streamed block of the checkpoint
  host::Buffer destination = empty_buffer(copy_bytes);
  const std::vector<std::int8_t> data = random_int8(copy_bytes, 23);
  constexpr int kChain = 24;

  const auto chain = [&]() {
    for (int i = 0; i < kChain; ++i) ZT_REQUIRE_OK(run_product(product, a, w, c));
  };
  const auto copy = [&]() {
    const std::size_t piece = 32ull << 20;  // the size of a layer's rows is another thing; the ring's turnover is what is timed
    for (std::size_t at = 0; at < copy_bytes; at += piece) {
      ZT_REQUIRE_OK(device().ctx.upload_async(destination, at, std::as_bytes(std::span<const std::int8_t>(data).subspan(at, piece)), 0));
    }
  };
  // one of each first: code objects, library handles, the staging ring itself
  chain();
  copy();
  ZT_REQUIRE_OK(device().ctx.fence_uploads());
  ZT_REQUIRE_OK(device().ctx.synchronize());

  double compute_s = 1e30, copy_s = 1e30, marked_s = 1e30, unmarked_s = 1e30, host_copy_marked_s = 0.0;
  for (int round = 0; round < 3; ++round) {
    auto started = Clock::now();
    chain();
    ZT_REQUIRE_OK(device().ctx.synchronize());
    compute_s = std::min(compute_s, seconds_since(started));

    started = Clock::now();
    copy();
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(device().ctx.synchronize());
    copy_s = std::min(copy_s, seconds_since(started));

    started = Clock::now();
    chain();  // queued, the host comes back at once
    copy();   // no event after the products: the runtime still holds them
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(device().ctx.synchronize());
    unmarked_s = std::min(unmarked_s, seconds_since(started));

    started = Clock::now();
    chain();
    Result<std::uint64_t> mark = device().ctx.mark();  // submits the products; the copy below is not ordered after them (after_mark is 0)
    ZT_REQUIRE_OK(mark);
    const auto copying = Clock::now();
    copy();  // the host stages the bytes while the device computes, and the copy stream carries them
    const double host_copy_s = seconds_since(copying);
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(device().ctx.synchronize());
    const double round_s = seconds_since(started);
    if (round_s < marked_s) {
      marked_s = round_s;
      host_copy_marked_s = host_copy_s;
    }
  }
  const double serial_s = compute_s + copy_s;
  std::printf("    [hip_async_upload] %d products %.1f ms, %zu MiB of copies %.1f ms (one after the other: %.1f ms)\n", kChain, compute_s * 1e3,
              copy_bytes >> 20, copy_s * 1e3, serial_s * 1e3);
  std::printf("    [hip_async_upload] queued together without a mark: %.1f ms; with a mark after the products: %.1f ms, the host in the copy calls %.1f ms\n",
              unmarked_s * 1e3, marked_s * 1e3, host_copy_marked_s * 1e3);
  // with the mark the two overlap: no shorter than the longer of them, and nowhere near their sum
  ZT_CHECK(marked_s >= std::max(compute_s, copy_s) * 0.80);
  ZT_CHECK(marked_s <= std::max(compute_s, copy_s) * 1.15);
}

// What a copy adds to the products it runs beside, by size and by how it is spread, always after a mark. Nothing if the copy engine is a unit of
// its own; the copy's whole time if the copy is carried by the compute units. Printed: it is the hardware's answer, and it sizes what streaming
// ahead can win.
ZT_TEST(hip_async_upload, what_a_copy_adds_to_the_products_it_runs_beside_by_size_and_spread) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = 4096, n = 4096, k = 4096;
  const Product product = make_product(m, n, k);
  if (!product.available) ZT_SKIP("this card has no int8 product to run beside");
  host::Buffer a = to_device(random_int8(static_cast<std::size_t>(m * k), 31));
  host::Buffer w = to_device(random_int8(static_cast<std::size_t>(n * k), 32));
  host::Buffer c = empty_buffer(static_cast<std::uint64_t>(m * n) * 4);
  const std::size_t largest = 1024ull << 20;
  host::Buffer destination = empty_buffer(largest);
  const std::vector<std::int8_t> data = random_int8(largest, 33);
  // The test's premise is a chain of products that outlasts the largest copy, so that a copy that costs the compute units nothing disappears under it. 80
  // products were that on the card the test was written on (about 110 ms against a 1 GiB copy of 55 to 70 ms); on the RX 9070 XT they take about 50 ms and
  // the same copy takes longer than they do, so the sum overran the bound whatever the overlap was. The chain is therefore sized on the card: at least 80
  // products, and as many more as make it half as long again as the largest copy measured alone.
  int chain_len = 80;
  const std::size_t piece = 32ull << 20;

  const auto chain = [&]() {
    for (int i = 0; i < chain_len; ++i) ZT_REQUIRE_OK(run_product(product, a, w, c));
    Result<std::uint64_t> mark = device().ctx.mark();
    ZT_REQUIRE_OK(mark);
  };
  const auto copy = [&](std::size_t bytes, int gap_ms) {
    for (std::size_t at = 0; at < bytes; at += piece) {
      ZT_REQUIRE_OK(device().ctx.upload_async(destination, at, std::as_bytes(std::span<const std::int8_t>(data).subspan(at, piece)), 0));
      // a spin, not a sleep: the system's timer is coarser than the gaps
      const auto until = Clock::now() + std::chrono::milliseconds(gap_ms);
      while (gap_ms > 0 && Clock::now() < until) std::this_thread::yield();
    }
  };
  const auto finish = [&]() {
    ZT_REQUIRE_OK(device().ctx.fence_uploads());
    ZT_REQUIRE_OK(device().ctx.synchronize());
  };
  chain();
  copy(largest, 0);
  finish();

  double largest_copy_s = 1e30, eighty_s = 1e30;
  for (int round = 0; round < 3; ++round) {
    auto started = Clock::now();
    copy(largest, 0);
    finish();
    largest_copy_s = std::min(largest_copy_s, seconds_since(started));
    started = Clock::now();
    chain();
    ZT_REQUIRE_OK(device().ctx.synchronize());
    eighty_s = std::min(eighty_s, seconds_since(started));
  }
  const int sized = static_cast<int>(std::ceil(1.5 * largest_copy_s / (eighty_s / chain_len)));
  chain_len = std::min(std::max(chain_len, sized), 4000);
  std::printf("    [hip_async_upload] the largest copy alone takes %.1f ms and 80 products %.1f ms, so the chain is %d products\n", largest_copy_s * 1e3,
              eighty_s * 1e3, chain_len);

  double compute_s = 1e30;
  for (int round = 0; round < 3; ++round) {
    const auto started = Clock::now();
    chain();
    ZT_REQUIRE_OK(device().ctx.synchronize());
    compute_s = std::min(compute_s, seconds_since(started));
  }
  std::printf("    [hip_async_upload] %d products alone: %.1f ms\n", chain_len, compute_s * 1e3);
  double worst_added_s = 0.0;
  for (const std::size_t bytes : {std::size_t{64} << 20, std::size_t{256} << 20, std::size_t{512} << 20, std::size_t{1024} << 20}) {
    double alone_s = 1e30, together_s = 1e30;
    for (int round = 0; round < 3; ++round) {
      auto started = Clock::now();
      copy(bytes, 0);
      finish();
      alone_s = std::min(alone_s, seconds_since(started));

      started = Clock::now();
      chain();
      copy(bytes, 0);
      finish();
      together_s = std::min(together_s, seconds_since(started));
    }
    worst_added_s = std::max(worst_added_s, together_s - compute_s);
    std::printf("    [hip_async_upload] %4zu MiB: copy alone %.1f ms (%.1f GB/s); beside the products %.1f ms, i.e. %+.1f ms over the products\n", bytes >> 20,
                alone_s * 1e3, static_cast<double>(bytes) / alone_s / 1e9, together_s * 1e3, (together_s - compute_s) * 1e3);
  }
  // the same 256 MiB spread over the products, as a block's layers arrive while the block before it computes
  for (const int gap_ms : {0, 5, 12}) {
    double best = 1e30;
    for (int round = 0; round < 3; ++round) {
      const auto started = Clock::now();
      chain();
      copy(256ull << 20, gap_ms);
      finish();
      best = std::min(best, seconds_since(started));
    }
    std::printf("    [hip_async_upload] 256 MiB in pieces of 32 MiB, %d ms apart: %.1f ms, %+.1f ms over the products\n", gap_ms, best * 1e3,
                (best - compute_s) * 1e3);
  }
  // 1 GiB of copies is what a streamed block takes about twice over: it must not cost the products more than a tenth of their time
  ZT_CHECK(worst_added_s <= compute_s * 0.10);
}

// The copy counters say what the driver was handed, not what was asked for. On a context of its own, whose ring no copy has touched, the
// numbers are exact: one request of 40 MiB is one call and three submissions (16 MiB, 16 MiB and 8 MiB through the ring's slots); a
// 100-byte request behind it is one more submission and 156 bytes of padding, the room to the 256-byte boundary the next copy starts on; a
// synchronous upload of 1000 bytes is one of the synchronous ones and a submission too (a resident set's create and reload are synchronous
// uploads), with 24 bytes of padding - it starts on the boundary the small request's padding closed, and 1000 bytes end 232 into their last
// block of 256 - and it is not a call: `calls` and `bytes` are the asynchronous requests alone (zethus/abi/copy_stats.h), so the two read
// two here with a synchronous upload beside them; a download is a download; and the two slots the ring closed are timed on the device.
// `calls` alone read the first two requests as two and said nothing of the five copies the driver ran.
// (First run on the card, 2026-12-21: the plugin counted the synchronous upload as a call as well - three calls for two - and this case
// asked for 280 bytes of padding, which is not what 1000 bytes take.)
ZT_TEST(hip_async_upload, the_copy_counters_count_submissions_at_the_enqueue_and_a_split_as_several) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Result<host::Context> made = device().plugin.create_context(0);
  ZT_REQUIRE_OK(made);
  host::Context ctx = std::move(made).value();
  constexpr std::uint64_t mib = 1ull << 20;
  constexpr std::uint64_t slot_bytes = 16 * mib;  // the ring's slot (hip_context.hpp: kStagingSlotBytes)
  Result<host::Buffer> allocated = ctx.allocate(3 * slot_bytes);
  ZT_REQUIRE_OK(allocated);
  host::Buffer destination = std::move(allocated).value();
  const std::vector<std::int8_t> big = random_int8(static_cast<std::size_t>(40 * mib), 41);
  const std::vector<std::int8_t> small(100, 7);
  const std::vector<std::int8_t> mid(1000, 9);
  std::vector<std::int8_t> back(512);

  const auto before = ctx.copy_stats();
  ZT_REQUIRE_OK(before);
  ZT_REQUIRE_OK(ctx.upload_async(destination, 0, bytes_of(big), 0));
  ZT_REQUIRE_OK(ctx.upload_async(destination, big.size(), bytes_of(small), 0));
  ZT_REQUIRE_OK(ctx.fence_uploads());
  ZT_REQUIRE_OK(ctx.upload(destination, big.size() + small.size(), bytes_of(mid)));
  ZT_REQUIRE_OK(ctx.download(destination, 0, std::as_writable_bytes(std::span<std::int8_t>(back))));
  ZT_REQUIRE_OK(ctx.synchronize());
  const auto after = ctx.copy_stats();
  ZT_REQUIRE_OK(after);
  const host::CopyStats d = host::copy_stats_delta(before.value(), after.value());

  ZT_CHECK_EQ(d.calls, std::uint64_t{2});
  ZT_CHECK_EQ(d.bytes, std::uint64_t{40 * mib + 100});
  ZT_CHECK_EQ(d.submits, std::uint64_t{5});
  ZT_CHECK_EQ(d.submit_bytes, std::uint64_t{40 * mib + 1100});
  ZT_CHECK_EQ(d.sync_uploads, std::uint64_t{1});
  ZT_CHECK_EQ(d.sync_upload_bytes, std::uint64_t{1000});
  ZT_CHECK_EQ(d.pad_bytes, std::uint64_t{156 + 24});
  ZT_CHECK_EQ(d.downloads, std::uint64_t{1});
  ZT_CHECK_EQ(d.download_bytes, std::uint64_t{512});
  ZT_CHECK_EQ(d.slot_opens, std::uint64_t{3});
  ZT_CHECK_EQ(d.ring_waits, std::uint64_t{0});  // three of the four slots: the host never had to wait for one
  ZT_CHECK_EQ(d.syncs, std::uint64_t{1});
  ZT_CHECK_EQ(d.graph_copies, std::uint64_t{0});
  std::printf("    [hip_async_upload] the counters: 5 submissions of %llu bytes for 2 requests and 1 synchronous upload, %llu bytes of padding, "
              "%llu slots of DMA timed at %.2f ms\n",
              static_cast<unsigned long long>(d.submit_bytes), static_cast<unsigned long long>(d.pad_bytes),
              static_cast<unsigned long long>(d.dma_slots), static_cast<double>(d.dma_ns) * 1e-6);
  // The device half: the two slots the ring closed were timed between their events, and the reading is real time.
  ZT_CHECK(d.dma_slots >= 2);
  if (d.dma_slots > 0) ZT_CHECK(d.dma_ns > 0);
  // and what the counters say went up came down again where it was put
  std::size_t first_wrong = back.size();
  for (std::size_t i = 0; i < back.size(); ++i) {
    if (back[i] != big[i]) {
      first_wrong = i;
      break;
    }
  }
  ZT_CHECK_EQ(first_wrong, back.size());
  ZT_REQUIRE_OK(ctx.destroy());
}

// The mark stall is timed on the device, and queueing the wait is the CPU's own, separate cost. The chain of products of the first test stands
// for the mark: the copy stream reaches its wait at once and stands there until the chain is done, which is nearly all of the chain's device
// time. The counter this replaces (mark_wait_ns) read the enqueue: microseconds, whatever the chain cost.
ZT_TEST(hip_async_upload, the_mark_stall_is_timed_on_the_device_and_the_enqueue_time_is_its_own_counter) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  const std::int64_t m = 4096, n = 4096, k = 4096;
  const Product product = make_product(m, n, k);
  if (!product.available) ZT_SKIP("this card has no int8 product to hold the order with");
  const std::vector<std::int8_t> activations = random_int8(static_cast<std::size_t>(m * k), 51);
  const std::vector<std::int8_t> weights = random_int8(static_cast<std::size_t>(n * k), 52);
  const std::vector<std::int8_t> new_weights = random_int8(static_cast<std::size_t>(n * k), 53);
  host::Buffer a = to_device(activations);
  host::Buffer w = to_device(weights);
  host::Buffer out = empty_buffer(static_cast<std::uint64_t>(m * n) * 4);
  ZT_REQUIRE_OK(device().ctx.upload(w, 0, bytes_of(weights)));
  ZT_REQUIRE_OK(device().ctx.synchronize());

  const auto before = device().ctx.copy_stats();
  ZT_REQUIRE_OK(before);
  const auto started = Clock::now();
  for (int i = 0; i < 24; ++i) ZT_REQUIRE_OK(run_product(product, a, w, out));
  Result<std::uint64_t> mark = device().ctx.mark();
  ZT_REQUIRE_OK(mark);
  ZT_REQUIRE_OK(device().ctx.upload_async(w, 0, bytes_of(new_weights), mark.value()));
  const double queued_s = seconds_since(started);
  ZT_REQUIRE_OK(device().ctx.fence_uploads());
  ZT_REQUIRE_OK(device().ctx.synchronize());
  const double total_s = seconds_since(started);
  const auto after = device().ctx.copy_stats();
  ZT_REQUIRE_OK(after);
  const host::CopyStats d = host::copy_stats_delta(before.value(), after.value());

  // one wait behind a mark was queued, and it was timed
  ZT_CHECK_EQ(d.calls, std::uint64_t{1});
  ZT_CHECK_EQ(d.mark_stalls, std::uint64_t{1});
  ZT_CHECK_EQ(d.stall_dropped, std::uint64_t{0});
  const double chain_s = total_s - queued_s;
  std::printf("    [hip_async_upload] the copy stream stood %.2f ms at the mark (queueing the wait cost the CPU %.3f ms); the chain ran %.1f ms "
              "after the wait was queued\n",
              static_cast<double>(d.mark_stall_ns) * 1e-6, static_cast<double>(d.mark_enqueue_ns) * 1e-6, chain_s * 1e3);
  // The chain is long enough to time: it ran for milliseconds after the wait was queued (the first test holds its host to the same chain).
  ZT_CHECK(chain_s >= 1.0e-3);
  // and the stall is that time and not a rounding of it: at least a quarter of it, on the device's clock against the host's.
  ZT_CHECK(static_cast<double>(d.mark_stall_ns) >= 0.25 * chain_s * 1e9);
  // The enqueue is microseconds next to it: the two counters are not one measurement under two names.
  ZT_CHECK(d.mark_enqueue_ns < d.mark_stall_ns);
}

// A Krea 2 block's four norm vectors are 24,576, 24,576, 512 and 512 bytes of float32 (two of the hidden width, two of the head width). The
// block uploads them as four buffers (BlockOptions::vector_upload Separate, its default), or as one range of 50,176 bytes in a host::Arena
// (Packed, h3_block.cpp) whose ends are all multiples of 256: no padding on this ring. By the counter, on a context of its own: four
// synchronous uploads are four submissions, and the range is one, with the same bytes arriving at the four offsets. The two ways are timed
// and printed for the leased record; nothing here says a block is faster for it.
ZT_TEST(hip_async_upload, the_four_norm_vectors_of_a_krea_block_are_one_physical_copy_as_a_range_and_four_as_buffers) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Result<host::Context> made = device().plugin.create_context(0);
  ZT_REQUIRE_OK(made);
  host::Context ctx = std::move(made).value();
  constexpr std::size_t kBig = 6144, kSmall = 128;                  // elements
  constexpr std::uint64_t big = kBig * 4, small = kSmall * 4;       // bytes
  constexpr std::uint64_t range = 2 * big + 2 * small;              // 50,176
  ZT_CHECK_EQ(range % 256, std::uint64_t{0});
  const auto ramp = [](std::size_t n, std::size_t which) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<float>(which) + 0.25F * static_cast<float>(i % 977);
    return v;
  };
  const std::array<std::vector<float>, 4> vectors{ramp(kBig, 0), ramp(kBig, 1), ramp(kSmall, 2), ramp(kSmall, 3)};
  const std::array<std::uint64_t, 4> widths{big, big, small, small};
  const std::array<std::uint64_t, 4> offsets{0, big, 2 * big, 2 * big + small};
  // what came down for vector `i`, compared with what went up
  const auto arrived = [&](const host::Buffer& at, std::size_t i) {
    std::vector<float> back(vectors[i].size());
    ZT_REQUIRE_OK(ctx.download(at, 0, std::as_writable_bytes(std::span<float>(back))));
    return back == vectors[i];
  };

  // four buffers, four synchronous uploads: four submissions
  std::vector<host::Buffer> buffers;
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    Result<host::Buffer> b = ctx.allocate(std::max<std::uint64_t>(widths[i], 16));
    ZT_REQUIRE_OK(b);
    buffers.push_back(std::move(b).value());
  }
  const auto four_begun = ctx.copy_stats();
  ZT_REQUIRE_OK(four_begun);
  for (std::size_t i = 0; i < vectors.size(); ++i) ZT_REQUIRE_OK(ctx.upload(buffers[i], 0, std::as_bytes(std::span<const float>(vectors[i]))));
  const auto four_ended = ctx.copy_stats();
  ZT_REQUIRE_OK(four_ended);
  const host::CopyStats four = host::copy_stats_delta(four_begun.value(), four_ended.value());
  ZT_REQUIRE_OK(ctx.synchronize());
  for (std::size_t i = 0; i < vectors.size(); ++i) ZT_CHECK(arrived(buffers[i], i));
  ZT_CHECK_EQ(four.sync_uploads, std::uint64_t{4});
  ZT_CHECK_EQ(four.submits, std::uint64_t{4});
  ZT_CHECK_EQ(four.sync_upload_bytes, range);
  ZT_CHECK_EQ(four.submit_bytes, range);
  ZT_CHECK_EQ(four.pad_bytes, std::uint64_t{0});

  // one range in an arena, its four views where the block puts them, one synchronous upload: one submission
  Result<host::Arena> made_arena = host::Arena::create(ctx, range);
  ZT_REQUIRE_OK(made_arena);
  host::Arena arena = std::move(made_arena).value();
  std::vector<host::Buffer> views;
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    Result<host::Buffer> v = arena.carve(offsets[i], widths[i]);
    ZT_REQUIRE_OK(v);
    views.push_back(std::move(v).value());
  }
  Result<host::Buffer> whole = arena.carve(0, arena.size_bytes());
  ZT_REQUIRE_OK(whole);
  std::vector<std::byte> packed(static_cast<std::size_t>(range), std::byte{0});  // the block's one pack buffer
  const auto pack = [&]() {
    std::fill(packed.begin(), packed.end(), std::byte{0});
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      std::memcpy(packed.data() + offsets[i], vectors[i].data(), static_cast<std::size_t>(widths[i]));
    }
  };
  pack();
  const auto one_begun = ctx.copy_stats();
  ZT_REQUIRE_OK(one_begun);
  ZT_REQUIRE_OK(ctx.upload(whole.value(), 0, std::span<const std::byte>(packed)));
  const auto one_ended = ctx.copy_stats();
  ZT_REQUIRE_OK(one_ended);
  const host::CopyStats one = host::copy_stats_delta(one_begun.value(), one_ended.value());
  ZT_REQUIRE_OK(ctx.synchronize());
  for (std::size_t i = 0; i < vectors.size(); ++i) ZT_CHECK(arrived(views[i], i));
  ZT_CHECK_EQ(one.sync_uploads, std::uint64_t{1});
  ZT_CHECK_EQ(one.submits, std::uint64_t{1});
  ZT_CHECK_EQ(one.sync_upload_bytes, range);
  ZT_CHECK_EQ(one.submit_bytes, range);
  ZT_CHECK_EQ(one.pad_bytes, std::uint64_t{0});  // the range ends where the next copy would start

  // What each way costs the host, in the upload calls (the staging into the pinned ring and the enqueue) and in the pack: medians over
  // repeated rounds on the buffers made above, after warm-up rounds. Printed for the record, compared with nothing.
  constexpr int kWarm = 32, kRounds = 256;
  const auto median = [](std::vector<double> us) {
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
  };
  std::vector<double> four_us(kRounds), pack_us(kRounds), one_us(kRounds);
  for (int round = -kWarm; round < kRounds; ++round) {
    if (round % 2 == 0) {  // alternate which way goes first, so a warm ring favours neither
      const Clock::time_point a = Clock::now();
      for (std::size_t i = 0; i < vectors.size(); ++i) (void)ctx.upload(buffers[i], 0, std::as_bytes(std::span<const float>(vectors[i])));
      const Clock::time_point b = Clock::now();
      pack();
      const Clock::time_point c = Clock::now();
      (void)ctx.upload(whole.value(), 0, std::span<const std::byte>(packed));
      const Clock::time_point d = Clock::now();
      if (round >= 0) {
        four_us[round] = std::chrono::duration<double, std::micro>(b - a).count();
        pack_us[round] = std::chrono::duration<double, std::micro>(c - b).count();
        one_us[round] = std::chrono::duration<double, std::micro>(d - c).count();
      }
    } else {
      const Clock::time_point a = Clock::now();
      pack();
      const Clock::time_point b = Clock::now();
      (void)ctx.upload(whole.value(), 0, std::span<const std::byte>(packed));
      const Clock::time_point c = Clock::now();
      for (std::size_t i = 0; i < vectors.size(); ++i) (void)ctx.upload(buffers[i], 0, std::as_bytes(std::span<const float>(vectors[i])));
      const Clock::time_point d = Clock::now();
      if (round >= 0) {
        pack_us[round] = std::chrono::duration<double, std::micro>(b - a).count();
        one_us[round] = std::chrono::duration<double, std::micro>(c - b).count();
        four_us[round] = std::chrono::duration<double, std::micro>(d - c).count();
      }
    }
  }
  ZT_REQUIRE_OK(ctx.synchronize());
  std::printf("    [hip_async_upload] a Krea block's four vectors: four uploads %.1f us; the pack %.1f us and one upload %.1f us "
              "(medians of %d rounds)\n",
              median(four_us), median(pack_us), median(one_us), kRounds);
  ZT_REQUIRE_OK(ctx.destroy());
}

}  // namespace
