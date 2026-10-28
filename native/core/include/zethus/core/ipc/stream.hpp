// A connected, ordered, reliable byte stream: what the IPC layer needs from a transport and nothing more.
// The Windows named-pipe implementation lives in pipe.hpp; the tests use an in-memory pair, so every rule
// of the protocol is exercised on every platform and under the sanitizers without touching an operating
// system object.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace zethus::ipc {

enum class IoStatus {
  Ok,
  Timeout,  // nothing happened within the time allowed
  Closed,   // the stream is finished: the peer closed its end (everything it wrote has been read) or cancel() ran
  Failed,   // the transport reported an error; `detail` says which
};

struct IoResult {
  IoStatus status{IoStatus::Ok};
  std::size_t bytes{0};  // read: how many arrived; write: how many were accepted before the call stopped
  std::string detail;
};

class ByteStream {
 public:
  virtual ~ByteStream() = default;

  // Waits up to `timeout` (negative: as long as it takes) for at least one byte, then reads what is there, up
  // to dst.size(). On Ok, `bytes` is at least 1.
  virtual IoResult read_some(std::span<std::uint8_t> dst, std::chrono::milliseconds timeout) = 0;

  // Writes all of `src`. A write that cannot finish within `timeout` fails with Timeout; part of it may be on
  // the wire by then, so the stream cannot carry another frame afterwards.
  virtual IoResult write_all(std::span<const std::uint8_t> src, std::chrono::milliseconds timeout) = 0;

  // Ends the stream: wakes every thread blocked in it, makes all later I/O fail with Closed, and lets the peer
  // read what was already written and then see the end of the stream. Callable from any thread, and again.
  virtual void cancel() noexcept = 0;

  // The process id of the peer, where the transport can tell (a named pipe can). 0 when it cannot.
  virtual std::uint64_t peer_process_id() const noexcept { return 0; }
};

}  // namespace zethus::ipc
