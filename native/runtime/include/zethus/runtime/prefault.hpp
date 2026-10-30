// Making the pages of a memory-mapped file ready before the thread that reads them gets there.
//
// A mapped file is paged in as it is read: the first touch of each 4 KiB page of a fresh mapping is a fault the reader waits out, about a
// microsecond when the file is in the system cache and far more when it is not, and one thread pays for every fault in its turn. The H3
// transformer's 31.7 GiB are 8.3 million of them, which is 14 of the 16.6 seconds of a job's first step (the later steps run on pages that are
// already mapped, 1.9 s). Faults on different pages run in parallel, so a few helper threads that touch pages a little ahead of the reader take
// them off it, and the reader finds the pages in place. Measured on that file with a fresh mapping: one thread 3.3 GB/s, four 11.5, eight 17.4.
//
// A hint and nothing more: the reader sees the same bytes whether or not the helpers got there first, and a helper that is late costs the reader
// what it would have cost anyway. The helpers read one byte of each page and keep nothing; a mapping they hold a reference to stays valid until
// they are done with it.
#pragma once

#include <cstdint>
#include <memory>

#include "zethus/runtime/mapped_file.hpp"

namespace zethus {

class Prefaulter {
 public:
  // `threads` helper threads (0 = what the machine suggests: a third of its hardware threads, two to six). Thread creation that fails leaves the
  // helpers that did start, or none, in which case queue() does nothing.
  explicit Prefaulter(unsigned threads = 0);
  // Drops what is still queued and joins the helpers; each finishes the piece it is on, a millisecond's work.
  ~Prefaulter();
  Prefaulter(const Prefaulter&) = delete;
  Prefaulter& operator=(const Prefaulter&) = delete;

  // Queues [offset, offset + length) of the mapping, clamped to its size, to be read by the helpers in order, a piece at a time. Returns at once.
  // The mapping is kept alive until its pieces are done. Never throws.
  void queue(const std::shared_ptr<const MappedFile>& file, std::uint64_t offset, std::uint64_t length) noexcept;

  // Blocks until everything queued so far has been read (a test, or a caller that wants the pages in place before it goes on).
  void wait();

  unsigned threads() const noexcept;
  // The pages read so far, counted once for each time a helper touched one.
  std::uint64_t pages_touched() const noexcept;
  // The size of a page of the operating system's, which is the stride of the touches.
  static std::uint64_t page_bytes() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus
