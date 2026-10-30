#include "zethus/runtime/prefault.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace zethus {

namespace {

// What a helper takes from the queue at a time: a thousand pages, about a millisecond of faults, so that the helpers share a long range between
// them and the queue's lock is a tiny part of the work. A multiple of every page size there is.
constexpr std::uint64_t kPieceBytes = std::uint64_t{4} << 20;

unsigned default_threads() noexcept {
  const unsigned hardware = std::thread::hardware_concurrency();  // 0 when the machine will not say
  return std::clamp(hardware / 3U, 2U, 6U);
}

}  // namespace

struct Prefaulter::Impl {
  struct Piece {
    std::shared_ptr<const MappedFile> file;  // the pieces keep the mapping alive until they are read
    std::uint64_t begin;                     // a multiple of the page size
    std::uint64_t end;
  };

  std::mutex mutex;
  std::condition_variable wake;  // work arrived, or the prefaulter is going away
  std::condition_variable idle;  // everything queued has been read
  std::deque<Piece> queue;
  unsigned busy{0};  // helpers on a piece
  bool stopping{false};
  std::vector<std::thread> threads;
  std::atomic<std::uint64_t> pages{0};
  std::atomic<unsigned> sink{0};

  void work() {
#if defined(_WIN32)
    // the reader is the thread that matters: a helper that is late costs nothing it would not have paid, one that is in its way does
    (void)::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    const std::uint64_t page = page_bytes();
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
      wake.wait(lock, [this] { return stopping || !queue.empty(); });
      if (stopping) return;
      Piece piece = std::move(queue.front());
      queue.pop_front();
      ++busy;
      lock.unlock();

      // One byte of each page: the read is the fault, and the page is mapped for every thread that reads the mapping after.
      const volatile unsigned char* bytes = reinterpret_cast<const volatile unsigned char*>(piece.file->bytes().data());
      unsigned seen = 0;
      for (std::uint64_t at = piece.begin; at < piece.end; at += page) seen += bytes[at];
      pages.fetch_add((piece.end - piece.begin + page - 1) / page, std::memory_order_relaxed);
      sink.fetch_xor(seen, std::memory_order_relaxed);
      piece.file.reset();

      lock.lock();
      --busy;
      if (busy == 0 && queue.empty()) idle.notify_all();
    }
  }
};

Prefaulter::Prefaulter(unsigned threads) : impl_(std::make_unique<Impl>()) {
  const unsigned count = threads != 0 ? threads : default_threads();
  Impl* const raw = impl_.get();
  try {
    for (unsigned i = 0; i < count; ++i) impl_->threads.emplace_back([raw] { raw->work(); });
  } catch (...) {
    // out of threads: the ones that started are the helpers, or there are none and queue() is no work at all
  }
}

Prefaulter::~Prefaulter() {
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stopping = true;
    impl_->queue.clear();
  }
  impl_->wake.notify_all();
  for (std::thread& helper : impl_->threads) helper.join();
}

void Prefaulter::queue(const std::shared_ptr<const MappedFile>& file, std::uint64_t offset, std::uint64_t length) noexcept {
  try {
    if (!file || impl_->threads.empty() || length == 0) return;
    const std::uint64_t size = file->size();
    if (offset >= size) return;
    const std::uint64_t end = length > size - offset ? size : offset + length;
    {
      const std::lock_guard<std::mutex> lock(impl_->mutex);
      for (std::uint64_t at = offset - offset % page_bytes(); at < end; at += kPieceBytes) {
        impl_->queue.push_back(Impl::Piece{file, at, std::min(end, at + kPieceBytes)});
      }
    }
    impl_->wake.notify_all();
  } catch (...) {
    // a hint: what could not be queued is read by the reader, a fault at a time
  }
}

void Prefaulter::wait() {
  std::unique_lock<std::mutex> lock(impl_->mutex);
  impl_->idle.wait(lock, [this] { return impl_->queue.empty() && impl_->busy == 0; });
}

unsigned Prefaulter::threads() const noexcept { return static_cast<unsigned>(impl_->threads.size()); }

std::uint64_t Prefaulter::pages_touched() const noexcept { return impl_->pages.load(std::memory_order_relaxed); }

std::uint64_t Prefaulter::page_bytes() noexcept {
  static const std::uint64_t size = [] {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    return static_cast<std::uint64_t>(info.dwPageSize != 0 ? info.dwPageSize : 4096);
#else
    const long value = ::sysconf(_SC_PAGESIZE);
    return static_cast<std::uint64_t>(value > 0 ? value : 4096);
#endif
  }();
  return size;
}

}  // namespace zethus
