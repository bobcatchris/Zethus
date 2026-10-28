// The transport of the gateway protocol: Windows named pipes.
//
//   \\.\pipe\<base>-control     gateway -> core   HELLO, COMMAND frames
//   \\.\pipe\<base>-events      core -> gateway   HELLO_OK, EVENT frames
//
// <base> is `zethus-core` unless ZETHUS_CORE_PIPE_BASE (or `zethus-core serve --pipe-base`) says otherwise.
//
// What the listener does, and why (backend/app/engine/ipc/CONFORMANCE.md section 1):
//   - byte mode, duplex, overlapped I/O: a blocking read in flight must not starve a write on the same handle,
//     and every wait has a time limit and can be cut short;
//   - the first instance is created with FILE_FLAG_FIRST_PIPE_INSTANCE, so a second core on the same name fails
//     to start instead of silently serving half the clients;
//   - the next instance exists before the connected one is handed on, so a client arriving back to back never
//     finds the name missing;
//   - remote clients are refused (PIPE_REJECT_REMOTE_CLIENTS), and the access list names the current user and
//     the system only: another account on the machine cannot connect, not even to read events;
//   - the handle is not inheritable.
//
// There is no transport on other platforms yet: start() and connect_pipe() say so. The protocol layers above
// run there against in-memory streams.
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
