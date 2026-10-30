// Host work split across the machine's cores: the part of the LTX 2.5 pipeline that runs on the host (the text head's normalisation, the weight
// decode) is memory-bound and independent per row, so threads give it the bandwidth of the machine instead of one core's. Every split here is
// over whole rows or tokens, each computed by exactly the code the single thread ran and in the same order within the row, so the bytes do not
// depend on the number of threads.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace zethus::ltx25::detail {

// How many threads `elements` values of host work are worth: ZETHUS_DECODE_THREADS pins the count (a diagnostic: the bytes do not depend on it),
// otherwise the hardware's, up to 16; never more than one per ~1M values, so a small piece of work does not pay for threads it cannot use.
inline unsigned worker_count(std::uint64_t elements) {
  static const unsigned configured = [] {
    if (const char* text = std::getenv("ZETHUS_DECODE_THREADS")) {
      char* end = nullptr;
      const unsigned long value = std::strtoul(text, &end, 10);
      if (end != text && value >= 1 && value <= 256) return static_cast<unsigned>(value);
    }
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::clamp(hardware == 0 ? 1u : hardware, 1u, 16u);
  }();
  const std::uint64_t by_size = std::max<std::uint64_t>(elements >> 20, 1);
  return static_cast<unsigned>(std::min<std::uint64_t>(configured, by_size));
}

// Runs fn(begin, end) over [0, count) cut into `workers` consecutive ranges: the first on this thread, the others on helpers that are joined
// before it returns. A helper that cannot be started leaves its range to this thread. fn must not throw.
inline void parallel_ranges(std::size_t count, unsigned workers, const std::function<void(std::size_t, std::size_t)>& fn) {
  if (count == 0) return;
  if (workers <= 1 || count < 2) {
    fn(0, count);
    return;
  }
  const std::size_t per = (count + workers - 1) / workers;
  std::vector<std::thread> helpers;
  helpers.reserve(workers - 1);
  for (unsigned t = 1; t < workers; ++t) {
    const std::size_t begin = std::min(count, static_cast<std::size_t>(t) * per);
    const std::size_t end = std::min(count, begin + per);
    if (begin >= end) break;
    try {
      helpers.emplace_back(fn, begin, end);
    } catch (...) {
      fn(begin, end);
    }
  }
  fn(0, std::min(count, per));
  for (std::thread& helper : helpers) helper.join();
}

}  // namespace zethus::ltx25::detail
