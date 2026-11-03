// The transport of the gateway protocol: Windows named pipes, or unix-domain sockets on POSIX.
//
//   Windows   \\.\pipe\<base>-control          POSIX   <dir>/<base>-control.sock     gateway -> core   HELLO, COMMAND frames
//   Windows   \\.\pipe\<base>-events           POSIX   <dir>/<base>-events.sock      core -> gateway   HELLO_OK, EVENT frames
//
// <base> is `zethus-core` unless ZETHUS_CORE_PIPE_BASE (or `zethus-core serve --pipe-base`) says otherwise. <dir> is
// ZETHUS_CORE_SOCK_DIR, else the directory Python's tempfile.gettempdir() gives the gateway (backend/app/engine/ipc/protocol.py
// computes the same names). A unix-domain socket path is at most 107 bytes; start() and connect_pipe() refuse a longer one by name.
//
// What the listener does, and why (backend/app/engine/ipc/CONFORMANCE.md section 1), as the two transports do it:
//   - byte mode, duplex, and every wait has a time limit and can be cut short, so a blocking read in flight never starves a
//     write on the same stream (Windows: overlapped I/O; POSIX: poll() on the socket and on a self-pipe);
//   - a second core on the same name fails to start instead of silently serving half the clients (Windows:
//     FILE_FLAG_FIRST_PIPE_INSTANCE; POSIX: a lock file held while the listener lives, and a connect probe, so that a socket left by a
//     core that died is replaced and a live server, of any implementation, never is);
//   - a client arriving back to back never finds the name missing (Windows: the next instance exists before the connected one is
//     handed on; POSIX: the kernel's listen backlog);
//   - only this user may connect, not even to read events (Windows: remote clients refused and an access list naming the current user
//     and the system; POSIX: the socket is mode 0600 and the peer's uid, SO_PEERCRED, must be the server's own, checked by the
//     listener on accept and by connect_pipe on the server it reached);
//   - the descriptor or handle is not inheritable.
//
// There is no transport on other platforms yet: start() and connect_pipe() say so. The protocol layers above run there against
// in-memory streams.
#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "zethus/core/ipc/stream.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

struct PipeNames {
  std::string control;
  std::string events;
};

// The two endpoint names for a base name. A base is 1 to 96 characters of letters, digits, '.', '_' and '-'.
Result<PipeNames> pipe_names(std::string_view base);

// True where this build has a transport at all.
bool pipes_supported() noexcept;

class PipeListener {
 public:
  using AcceptFn = std::function<void(std::unique_ptr<ByteStream>)>;

  // Creates the pipe (failing when another process already serves the name) and starts accepting. `on_accept`
  // runs on the listener's thread and must not block: hand the stream to a session thread and return.
  static Result<std::unique_ptr<PipeListener>> start(const std::string& pipe_name, AcceptFn on_accept);

  virtual ~PipeListener() = default;
  // Stops accepting and joins the listener's thread. Streams already handed out belong to their receivers.
  virtual void stop() noexcept = 0;
  virtual const std::string& name() const noexcept = 0;
};

// Opens the client end of a named pipe, waiting up to `timeout` for the server to appear or for a free instance.
Result<std::unique_ptr<ByteStream>> connect_pipe(const std::string& pipe_name, std::chrono::milliseconds timeout);

}  // namespace zethus::ipc
