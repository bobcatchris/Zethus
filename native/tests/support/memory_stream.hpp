// An in-memory duplex byte stream with the semantics ipc::ByteStream promises, for testing the protocol layers on
// every platform without an operating-system object.
//
//   auto [client, server] = zt::memory_stream_pair();
//
// Each end reads what the other wrote. cancel() on one end wakes whoever is blocked in it, fails its later I/O
// with Closed, lets the other end read what was already written and then see the end of the stream, and makes
// the other end's writes fail with Closed. A capacity bounds how much the writer can get ahead of the reader,
// which is what a slow consumer looks like.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>

#include "zethus/core/ipc/stream.hpp"

namespace zt {

namespace detail {

// One direction of the pair.
struct Lane {
  explicit Lane(std::size_t capacity_bytes) : capacity(capacity_bytes) {}

  std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::uint8_t> bytes;
  const std::size_t capacity;  // 0: unbounded
  bool write_closed{false};    // the writer is finished: the reader drains, then sees the end
  bool read_closed{false};     // the reader is gone: the writer's writes fail
  std::uint64_t total_written{0};
};

}  // namespace detail

class MemoryStream final : public zethus::ipc::ByteStream {
 public:
  using Millis = std::chrono::milliseconds;
  using Clock = std::chrono::steady_clock;

  MemoryStream(std::shared_ptr<detail::Lane> in, std::shared_ptr<detail::Lane> out, std::uint64_t peer_pid)
      : in_(std::move(in)), out_(std::move(out)), peer_pid_(peer_pid) {}

  ~MemoryStream() override { cancel(); }

  zethus::ipc::IoResult read_some(std::span<std::uint8_t> dst, Millis timeout) override {
    using zethus::ipc::IoResult;
    using zethus::ipc::IoStatus;
    if (dst.empty()) return {IoStatus::Failed, 0, "read_some needs room for at least one byte"};
    std::unique_lock<std::mutex> lock(in_->mutex);
    const auto ready = [&] { return cancelled_.load() || !in_->bytes.empty() || in_->write_closed; };
    if (timeout.count() < 0) {
      in_->cv.wait(lock, ready);
    } else if (!in_->cv.wait_for(lock, timeout, ready)) {
      return {IoStatus::Timeout, 0, {}};
    }
    if (cancelled_.load()) return {IoStatus::Closed, 0, "the stream was cancelled"};
    if (in_->bytes.empty()) return {IoStatus::Closed, 0, "the peer closed the stream"};
    const std::size_t n = std::min(dst.size(), in_->bytes.size());
    for (std::size_t i = 0; i < n; ++i) {
      dst[i] = in_->bytes.front();
      in_->bytes.pop_front();
    }
    in_->cv.notify_all();  // room for a blocked writer
    return {IoStatus::Ok, n, {}};
  }

  zethus::ipc::IoResult write_all(std::span<const std::uint8_t> src, Millis timeout) override {
    using zethus::ipc::IoResult;
    using zethus::ipc::IoStatus;
    const bool bounded = timeout.count() >= 0;
    const auto deadline = bounded ? Clock::now() + timeout : Clock::time_point{};
    std::unique_lock<std::mutex> lock(out_->mutex);
    std::size_t done = 0;
    while (done < src.size()) {
      if (cancelled_.load() || out_->read_closed) return {IoStatus::Closed, done, "the stream is closed"};
      std::size_t room = src.size() - done;
      if (out_->capacity != 0) {
        room = out_->capacity > out_->bytes.size() ? out_->capacity - out_->bytes.size() : 0;
        if (room == 0) {
          if (bounded) {
            if (out_->cv.wait_until(lock, deadline) == std::cv_status::timeout && out_->capacity <= out_->bytes.size()) {
              return {IoStatus::Timeout, done, "the peer did not read in time"};
            }
          } else {
            out_->cv.wait(lock);
          }
          continue;
        }
        room = std::min(room, src.size() - done);
      }
      for (std::size_t i = 0; i < room; ++i) out_->bytes.push_back(src[done + i]);
      out_->total_written += room;
      done += room;
      out_->cv.notify_all();
    }
    return {IoStatus::Ok, done, {}};
  }

  void cancel() noexcept override {
    cancelled_.store(true);
    {
      const std::lock_guard<std::mutex> lock(out_->mutex);
      out_->write_closed = true;
    }
    out_->cv.notify_all();
    {
      const std::lock_guard<std::mutex> lock(in_->mutex);
      in_->read_closed = true;
    }
    in_->cv.notify_all();
  }

  std::uint64_t peer_process_id() const noexcept override { return peer_pid_; }

  // How many bytes this end has handed to the other so far.
  std::uint64_t bytes_written() const {
    const std::lock_guard<std::mutex> lock(out_->mutex);
    return out_->total_written;
  }

  // Bytes this end wrote that the other end has not read yet.
  std::size_t unread_by_peer() const {
    const std::lock_guard<std::mutex> lock(out_->mutex);
    return out_->bytes.size();
  }

  // Writes without the channel's framing and without waiting: for tests that need to put exact bytes on the wire.
  void put_raw(std::span<const std::uint8_t> bytes) {
    const std::lock_guard<std::mutex> lock(out_->mutex);
    for (const std::uint8_t b : bytes) out_->bytes.push_back(b);
    out_->total_written += bytes.size();
    out_->cv.notify_all();
  }

  // Ends only this end's writing: the peer reads what is queued and then sees the end, while this end can
  // still read.
  void close_writing() {
    {
      const std::lock_guard<std::mutex> lock(out_->mutex);
      out_->write_closed = true;
    }
    out_->cv.notify_all();
  }

 private:
  std::shared_ptr<detail::Lane> in_;
  std::shared_ptr<detail::Lane> out_;
  const std::uint64_t peer_pid_;
  std::atomic<bool> cancelled_{false};
};

struct MemoryPair {
  std::unique_ptr<MemoryStream> a;  // the first end's peer is `b`
  std::unique_ptr<MemoryStream> b;
};

// Two connected ends. `a_pid` is what `b` reports as its peer's process id, and the reverse. `capacity` bounds each
// direction (0: unbounded).
inline MemoryPair memory_stream_pair(std::size_t capacity = 0, std::uint64_t a_pid = 0, std::uint64_t b_pid = 0) {
  auto a_to_b = std::make_shared<detail::Lane>(capacity);
  auto b_to_a = std::make_shared<detail::Lane>(capacity);
  MemoryPair pair;
  pair.a = std::make_unique<MemoryStream>(b_to_a, a_to_b, b_pid);  // a reads b_to_a, writes a_to_b; its peer is b
  pair.b = std::make_unique<MemoryStream>(a_to_b, b_to_a, a_pid);
  return pair;
}

}  // namespace zt
