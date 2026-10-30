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
//     is built on). Without the event the same copies are carried out before the products start; that is printed as the finding it is.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1.
#include <algorithm>
#include <chrono>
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
  constexpr int kChain = 80;  // about 110 ms: longer than the largest copy
  const std::size_t piece = 32ull << 20;

  const auto chain = [&]() {
    for (int i = 0; i < kChain; ++i) ZT_REQUIRE_OK(run_product(product, a, w, c));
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

  double compute_s = 1e30;
  for (int round = 0; round < 3; ++round) {
    const auto started = Clock::now();
    chain();
    ZT_REQUIRE_OK(device().ctx.synchronize());
    compute_s = std::min(compute_s, seconds_since(started));
  }
  std::printf("    [hip_async_upload] %d products alone: %.1f ms\n", kChain, compute_s * 1e3);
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

}  // namespace
