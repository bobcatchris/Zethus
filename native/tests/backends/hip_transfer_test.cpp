// Host-to-device and device-to-host copies through the HIP plugin: exact at every size around the copy pieces, and the
// transfer soak the lease-gated runner watches for shared GPU memory.
//
// Why this exists. The HIP runtime copies a large pageable host range by pinning it first, and Windows books pinned host
// memory as shared GPU memory (AGENTS.md rule 4). The weights of one LTX 2.5 transformer block are uploaded as buffers of up
// to 256 MiB (the head's modulation weight is 576 MiB in float32), and the runner's 100 ms memory timeline of the whole
// transformer run showed the process' shared figure jumping from its 40.5 MB baseline to 296.5 MB, in steps of exactly 32 MiB,
// for a tenth of a second at a time, while those weights went up. The plugin therefore moves large copies in pieces and waits
// for each piece, so the pinned part never exceeds one piece. This binary is the proof in both directions:
//
//   transfers_are_exact_around_the_piece_boundaries   every size that could expose an off-by-one in the splitting, at an
//                                                     unaligned device offset, with guard bytes on both sides
//   bulk_transfers_for_the_memory_timeline            back-to-back copies of 1 MiB up to 576 MiB, each phase long enough
//                                                     for a 100 ms sampler, separated by idle gaps; prints the throughput.
//                                                     Run it through native/tools/run_gpu_gemm_check.ps1 -Test
//                                                     hip_transfer_test: the receipt's memory_verdict is the judgement, and
//                                                     the runner exits 4 when the shared peak is above the 256 MiB floor.
//
// This binary creates a HIP context, so it needs the GPU lease: without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

host::Context hip_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// Deterministic bytes: a xorshift64* stream, a different one for every seed.
void fill(std::span<std::byte> out, std::uint64_t seed) {
  std::uint64_t state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
  std::size_t i = 0;
  while (i + 8 <= out.size()) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    const std::uint64_t word = state * 0x2545F4914F6CDD1DULL;
    std::memcpy(out.data() + i, &word, 8);
    i += 8;
  }
  while (i < out.size()) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    out[i++] = static_cast<std::byte>((state * 0x2545F4914F6CDD1DULL) >> 56);
  }
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Index of the first byte at which a and b differ, or `size` when they are equal.
std::size_t first_difference(std::span<const std::byte> a, std::span<const std::byte> b) {
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  if (std::memcmp(a.data(), b.data(), n) == 0) return n;
  std::size_t lo = 0;
  std::size_t hi = n;
  while (lo + 1 < hi) {  // the range [lo, hi) holds the first difference
    const std::size_t mid = lo + (hi - lo) / 2;
    if (std::memcmp(a.data() + lo, b.data() + lo, mid - lo) == 0) lo = mid; else hi = mid;
  }
  return lo;
}

}  // namespace

ZT_TEST(hip_transfer, transfers_are_exact_around_the_piece_boundaries) {
  host::Context ctx = hip_context();
  const std::uint64_t sizes[] = {1,
                                 4095,
                                 4096,
                                 kMiB + 3,
                                 7 * kMiB + 1,
                                 16 * kMiB - 1,
                                 16 * kMiB,
                                 16 * kMiB + 1,
                                 32 * kMiB,
                                 33 * kMiB + 12345,
                                 64 * kMiB + 5,
                                 100 * kMiB + 7};
  constexpr std::uint64_t kLead = 32;   // an unaligned device offset, and guard bytes before the payload
  constexpr std::uint64_t kTrail = 64;  // guard bytes after it
  std::uint64_t seed = 1;
  for (const std::uint64_t size : sizes) {
    const std::uint64_t total = kLead + size + kTrail;
    Result<host::Buffer> device = ctx.allocate(total);
    ZT_REQUIRE_OK(device);

    // Guards first: the whole buffer holds a known byte before the payload goes in.
    std::vector<std::byte> blank(static_cast<std::size_t>(total), std::byte{0xA5});
    ZT_REQUIRE_OK(ctx.upload(device.value(), 0, blank));

    std::vector<std::byte> payload(static_cast<std::size_t>(size));
    fill(payload, ++seed);
    ZT_REQUIRE_OK(ctx.upload(device.value(), kLead, payload));

    // The whole buffer back: the payload exact, the guards untouched.
    std::vector<std::byte> back(static_cast<std::size_t>(total), std::byte{0});
    ZT_REQUIRE_OK(ctx.download(device.value(), 0, back));
    bool exact = true;
    for (std::uint64_t i = 0; i < kLead && exact; ++i) {
      if (back[static_cast<std::size_t>(i)] != std::byte{0xA5}) {
        zt::record_failure(__FILE__, __LINE__, strf("%llu bytes: the guard byte %llu before the payload changed",
                                                    static_cast<unsigned long long>(size), static_cast<unsigned long long>(i)));
        exact = false;
      }
    }
    for (std::uint64_t i = 0; i < kTrail && exact; ++i) {
      if (back[static_cast<std::size_t>(kLead + size + i)] != std::byte{0xA5}) {
        zt::record_failure(__FILE__, __LINE__, strf("%llu bytes: the guard byte %llu after the payload changed",
                                                    static_cast<unsigned long long>(size), static_cast<unsigned long long>(i)));
        exact = false;
      }
    }
    const std::span<const std::byte> middle(back.data() + kLead, static_cast<std::size_t>(size));
    const std::size_t diff = first_difference(middle, payload);
    if (diff != payload.size()) {
      zt::record_failure(__FILE__, __LINE__, strf("%llu bytes: the payload differs from the upload at byte %zu",
                                                  static_cast<unsigned long long>(size), diff));
      exact = false;
    }

    // Reading a slice that starts inside the payload and ends inside it (an unaligned source offset and a short destination).
    if (size > 3) {
      const std::uint64_t from = size / 3;
      const std::uint64_t count = size - size / 3 - 1;
      std::vector<std::byte> slice(static_cast<std::size_t>(count), std::byte{0});
      ZT_REQUIRE_OK(ctx.download(device.value(), kLead + from, slice));
      const std::size_t slice_diff = first_difference(slice, std::span<const std::byte>(payload).subspan(static_cast<std::size_t>(from)));
      if (slice_diff != slice.size()) {
        zt::record_failure(__FILE__, __LINE__, strf("%llu bytes: the slice read at payload offset %llu differs at byte %zu",
                                                    static_cast<unsigned long long>(size), static_cast<unsigned long long>(from), slice_diff));
        exact = false;
      }
    }
    if (exact) std::printf("  %12llu bytes: exact\n", static_cast<unsigned long long>(size));
  }
}

ZT_TEST(hip_transfer, bulk_transfers_for_the_memory_timeline) {
  host::Context ctx = hip_context();
  const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  const std::uint64_t sizes_mib[] = {1, 8, 16, 32, 64, 256, 576};
  constexpr double kPhaseSeconds = 1.2;
  constexpr int kMinRepeats = 3;
  const auto gap = std::chrono::milliseconds(700);

  std::printf("  bulk transfers (sampled from outside every 100 ms; the pause between phases is %lld ms):\n",
              static_cast<long long>(gap.count()));
  std::this_thread::sleep_for(gap);  // the idle baseline, with the context created
  for (const std::uint64_t mib : sizes_mib) {
    const std::uint64_t size = mib * kMiB;
    Result<host::Buffer> device = ctx.allocate(size);
    ZT_REQUIRE_OK(device);
    std::vector<std::byte> host_data(static_cast<std::size_t>(size));
    fill(host_data, mib);

    // Uploads, back to back.
    const double up_start = seconds_since(t0);
    int ups = 0;
    while (ups < kMinRepeats || seconds_since(t0) - up_start < kPhaseSeconds) {
      ZT_REQUIRE_OK(ctx.upload(device.value(), 0, host_data));
      ++ups;
    }
    const double up_end = seconds_since(t0);
    std::this_thread::sleep_for(gap);

    // The copy that went up is the copy that comes back (checked once per size, outside the timed loops).
    std::vector<std::byte> back(static_cast<std::size_t>(size), std::byte{0});
    ZT_REQUIRE_OK(ctx.download(device.value(), 0, back));
    const std::size_t diff = first_difference(back, host_data);
    if (diff != host_data.size()) {
      zt::record_failure(__FILE__, __LINE__, strf("%llu MiB: the data that came back differs at byte %zu", static_cast<unsigned long long>(mib), diff));
    }

    // Downloads, back to back.
    const double down_start = seconds_since(t0);
    int downs = 0;
    while (downs < kMinRepeats || seconds_since(t0) - down_start < kPhaseSeconds) {
      ZT_REQUIRE_OK(ctx.download(device.value(), 0, back));
      ++downs;
    }
    const double down_end = seconds_since(t0);
    std::this_thread::sleep_for(gap);

    const double up_rate = static_cast<double>(ups) * static_cast<double>(size) / (up_end - up_start) / 1e9;
    const double down_rate = static_cast<double>(downs) * static_cast<double>(size) / (down_end - down_start) / 1e9;
    std::printf("  %4llu MiB  upload %3d x %7.2f GB/s [t %6.2f .. %6.2f s]   download %3d x %7.2f GB/s [t %6.2f .. %6.2f s]\n",
                static_cast<unsigned long long>(mib), ups, up_rate, up_start, up_end, downs, down_rate, down_start, down_end);
  }
}
