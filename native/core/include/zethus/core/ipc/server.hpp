// The session layer of zethus-core's gateway protocol (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 4,
// backend/app/engine/ipc/CONFORMANCE.md): it takes connected byte streams, one per channel, and speaks protocol
// v1.0 on them.
//
//   control channel   gateway -> core: HELLO, then COMMAND frames. The core answers HELLO with HELLO_OK and
//                     answers a frame it refuses with REJECT; everything else a command causes is an EVENT.
//   events channel    core -> gateway: HELLO / HELLO_OK, then EVENT frames. A frame from the gateway on it is a
//                     mistake and is answered with REJECT SCHEMA_UNKNOWN.
//
// The transport is not here: whoever owns the listener (the Windows named-pipe listener, or a test with
// in-memory streams) calls accept() with each connected stream. A session runs on its own thread and ends when
// its peer goes, when its handshake fails, or when the server stops.
//
// WHICH EVENTS CHANNEL CARRIES A JOB'S EVENTS. A client opens a control channel and an events channel; the
// server pairs them. When the second of the two arrives it pairs with the newest unpaired counterpart that
// has the same peer process id (a client in one process is the only thing that can do that on a named pipe).
// A job's events go to the events channel paired with the control channel that sent the command, so two
// clients of the same gateway process never see each other's jobs. A control session whose events channel
// is not there, or has gone, has its events dropped (counted), and the job runs on; it is cancelled when its
// control session ends.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/engine.hpp"
#include "zethus/core/ipc/stream.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

enum class Role { Control, Events };

struct ServerOptions {
  // A HELLO whose auth_token differs is refused with CAPABILITY_MISSING. Empty: no token is required.
  std::string auth_token;
  ChannelLimits limits;
  // A connection that has not said HELLO within this is dropped.
  std::chrono::milliseconds handshake_timeout{10000};
  // How often an idle session looks at the stop flag.
  std::chrono::milliseconds poll_interval{100};
  std::size_t max_sessions_per_role{8};
  // Events waiting for one events channel. Telemetry (step_progress, vram, latent_frame) is dropped oldest
  // first when it is full; a lifecycle event that does not fit ends that channel.
  std::size_t event_queue_limit{4096};
  // On stop, how long queued events get to reach the wire before the streams are cut.
  std::chrono::milliseconds drain_timeout{1500};
  // One line per notable thing (sessions opening and closing, refusals). May be called from any thread.
  std::function<void(std::string_view)> log;
  // A seam for tests; empty in production, where nothing is called. Server::accept calls it once for every session that passes the per-role limit: the session is
  // already in the list and the list's lock is held, and the std::thread that runs it is about to be constructed. A test throws from it to make that start fail where
  // the constructor would (std::system_error). It must not call back into the server: session_count takes the same lock.
  std::function<void()> session_start_seam;
};

struct ServerCounters {
  std::uint64_t events_published{0};
  std::uint64_t events_unrouted{0};  // had no events channel to go to
  std::uint64_t events_dropped{0};   // telemetry displaced from a full queue
  std::uint64_t channels_overflowed{0};
};

class Server final : private EventSink {
 public:
  Server(ServerOptions options, EngineConfig engine);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Prepares the engine (loads the backend plugin) and fixes the capabilities HELLO_OK advertises. Call once,
  // before accept().
  Status start();

  // Takes ownership of a connected stream and serves it on its own thread. A stream arriving while the server
  // is stopping, or past the per-role limit, is closed.
  void accept(Role role, std::unique_ptr<ByteStream> stream);

  // Raised by a SHUTDOWN command. The owner of the listeners reacts by stopping them and then the server.
  bool shutdown_requested() const noexcept { return shutdown_requested_.load(); }
  bool wait_for_shutdown(std::chrono::milliseconds timeout);
  void request_shutdown();

  // Refuses new streams and new jobs, cancels the running job, lets the events it queued drain to the clients, then cuts every stream
  // and joins every session thread. The sessions stay up until the drain is over: a control session that has gone takes the routing
  // of its job's events with it, and a job that answers its cancel at the next step boundary would end in silence.
  // Idempotent. Never call it from a session thread.
  void stop();

  const Capabilities& capabilities() const noexcept { return capabilities_; }
  JobEngine& engine() noexcept { return engine_; }
  std::size_t session_count(Role role) const;
  ServerCounters counters() const;

 private:
  struct Session;
  class Hub;

  void publish(std::uint64_t owner, Event event) override;
  void log(std::string_view line) const;

  void run_session(Session& session);
  void run_control(Session& session);
  void run_events(Session& session);
  bool handshake(Channel& channel, std::string_view role_name);
  bool send_hello_ok(Channel& channel);
  void on_control_frame(Channel& channel, std::uint64_t owner, const Envelope& envelope);
  void reject(Channel& channel, RejectCode code, const std::string& detail, std::uint64_t offending);
  void reap_finished_locked();

  ServerOptions options_;
  // The hub is declared before the engine so the engine, which publishes into it, is destroyed first.
  std::unique_ptr<Hub> hub_;
  JobEngine engine_;
  Capabilities capabilities_;

  std::atomic<bool> stopping_{false};  // stop() has begun: no new stream, no new job
  std::atomic<bool> cut_{false};       // the drain is over and the streams are being cut: the session loops end
  std::atomic<bool> shutdown_requested_{false};
  std::mutex shutdown_mutex_;
  std::condition_variable shutdown_cv_;

  mutable std::mutex sessions_mutex_;
  std::list<std::unique_ptr<Session>> sessions_;
  std::atomic<std::uint64_t> next_session_id_{1};
};

}  // namespace zethus::ipc
