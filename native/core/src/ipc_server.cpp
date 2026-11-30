#include "zethus/core/ipc/server.hpp"

#include <algorithm>
#include <deque>
#include <variant>
#include <vector>

#include "zethus/build_info.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

namespace {

bool is_telemetry(std::string_view name) { return name == "step_progress" || name == "vram" || name == "latent_frame"; }

// A comparison whose time does not depend on where the texts first differ.
bool equal_secret(std::string_view a, std::string_view b) {
  unsigned diff = a.size() == b.size() ? 0u : 1u;
  const std::size_t common = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < common; ++i) {
    diff |= static_cast<unsigned>(static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]));
  }
  return diff == 0u;
}

template <class F>
class ScopeExit {
 public:
  explicit ScopeExit(F f) : f_(std::move(f)) {}
  ~ScopeExit() { f_(); }
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  F f_;
};

// -------------------------------------------------------------------------------------------- queue

// The events waiting for one events channel. One thread writes them out; any thread may add.
class EventQueue {
 public:
  explicit EventQueue(std::size_t limit) : limit_(limit) {}

  enum class Pushed { Queued, DisplacedOld, DroppedNew, Overflow, Closed };

  Pushed push(Event event) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_) return Pushed::Closed;
    Pushed outcome = Pushed::Queued;
    if (queue_.size() >= limit_) {
      const auto victim = std::find_if(queue_.begin(), queue_.end(), [](const Event& e) { return is_telemetry(e.name); });
      if (victim != queue_.end()) {
        queue_.erase(victim);
        ++dropped_;
        outcome = Pushed::DisplacedOld;
      } else if (is_telemetry(event.name)) {
        ++dropped_;
        return Pushed::DroppedNew;
      } else {
        // A lifecycle event with no room and nothing to displace: the reader of this channel is not reading.
        queue_.clear();
        closed_ = true;
        cv_.notify_all();
        return Pushed::Overflow;
      }
    }
    queue_.push_back(std::move(event));
    cv_.notify_all();
    return outcome;
  }

  // Waits for an event. False once the queue is closed and everything in it has been taken.
  bool pop(Event* out) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return !queue_.empty() || closed_; });
    if (queue_.empty()) return false;
    *out = std::move(queue_.front());
    queue_.pop_front();
    busy_ = true;
    return true;
  }

  // The event handed out by pop() has been written (or has failed to be).
  void done() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      busy_ = false;
    }
    cv_.notify_all();
  }

  // No more events are accepted; those already queued are still handed out.
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  // Nothing queued and nothing mid-write, or the queue is closed.
  bool wait_drained(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this] { return (queue_.empty() && !busy_) || closed_; });
  }

  std::uint64_t dropped() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
  }

 private:
  const std::size_t limit_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Event> queue_;
  bool closed_{false};
  bool busy_{false};
  std::uint64_t dropped_{0};
};

}  // namespace

// --------------------------------------------------------------------------------------------- hub

// Which events channel carries which control session's events. See the header for the pairing rule.
class Server::Hub {
 public:
  explicit Hub(std::size_t queue_limit) : queue_limit_(queue_limit) {}

  void attach_control(std::uint64_t id, std::uint64_t pid) {
    std::lock_guard<std::mutex> lock(mutex_);
    ControlEntry entry{id, pid, 0, ++order_};
    if (EventsEntry* mate = newest_unpaired(events_, pid)) {
      entry.partner = mate->id;
      mate->partner = id;
    }
    controls_.push_back(entry);
  }

  void detach_control(std::uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = std::find_if(controls_.begin(), controls_.end(), [id](const ControlEntry& c) { return c.id == id; });
    if (it == controls_.end()) return;
    if (it->partner != 0) {
      for (EventsEntry& e : events_) {
        if (e.id == it->partner) e.partner = 0;
      }
    }
    controls_.erase(it);
  }

  std::shared_ptr<EventQueue> attach_events(std::uint64_t id, std::uint64_t pid) {
    std::lock_guard<std::mutex> lock(mutex_);
    EventsEntry entry{id, pid, 0, ++order_, std::make_shared<EventQueue>(queue_limit_)};
    if (ControlEntry* mate = newest_unpaired(controls_, pid)) {
      entry.partner = mate->id;
      mate->partner = id;
    }
    events_.push_back(entry);
    return entry.queue;
  }

  void detach_events(std::uint64_t id) {
    std::shared_ptr<EventQueue> queue;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = std::find_if(events_.begin(), events_.end(), [id](const EventsEntry& e) { return e.id == id; });
      if (it == events_.end()) return;
      if (it->partner != 0) {
        for (ControlEntry& c : controls_) {
          if (c.id == it->partner) c.partner = 0;
        }
      }
      queue = it->queue;
      retired_dropped_ += queue->dropped();
      events_.erase(it);
    }
    queue->close();
  }

  void publish(std::uint64_t owner, Event event) {
    std::shared_ptr<EventQueue> queue;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++published_;
      for (const ControlEntry& c : controls_) {
        if (c.id != owner || c.partner == 0) continue;
        for (const EventsEntry& e : events_) {
          if (e.id == c.partner) queue = e.queue;
        }
      }
      if (!queue) ++unrouted_;
    }
    if (!queue) return;
    if (queue->push(std::move(event)) == EventQueue::Pushed::Overflow) {
      std::lock_guard<std::mutex> lock(mutex_);
      ++overflowed_;
    }
  }

  // Waits for every events channel's queue to empty, within `timeout` in all.
  void drain(std::chrono::milliseconds timeout) {
    std::vector<std::shared_ptr<EventQueue>> queues;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const EventsEntry& e : events_) queues.push_back(e.queue);
    }
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (const std::shared_ptr<EventQueue>& q : queues) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
      if (left.count() <= 0) return;
      (void)q->wait_drained(left);
    }
  }

  ServerCounters counters() const {
    std::lock_guard<std::mutex> lock(mutex_);
    ServerCounters out;
    out.events_published = published_;
    out.events_unrouted = unrouted_;
    out.channels_overflowed = overflowed_;
    out.events_dropped = retired_dropped_;
    for (const EventsEntry& e : events_) out.events_dropped += e.queue->dropped();
    return out;
  }

 private:
  struct ControlEntry {
    std::uint64_t id;
    std::uint64_t pid;
    std::uint64_t partner;
    std::uint64_t order;
  };
  struct EventsEntry {
    std::uint64_t id;
    std::uint64_t pid;
    std::uint64_t partner;
    std::uint64_t order;
    std::shared_ptr<EventQueue> queue;
  };

  template <class Entry>
  static Entry* newest_unpaired(std::vector<Entry>& entries, std::uint64_t pid) {
    Entry* best = nullptr;
    for (Entry& e : entries) {
      if (e.partner == 0 && e.pid == pid && (best == nullptr || e.order > best->order)) best = &e;
    }
    return best;
  }

  const std::size_t queue_limit_;
  mutable std::mutex mutex_;
  std::vector<ControlEntry> controls_;
  std::vector<EventsEntry> events_;
  std::uint64_t order_{0};
  std::uint64_t published_{0};
  std::uint64_t unrouted_{0};
  std::uint64_t overflowed_{0};
  std::uint64_t retired_dropped_{0};
};

// ------------------------------------------------------------------------------------------- server

struct Server::Session {
  std::uint64_t id{0};
  Role role{Role::Control};
  std::unique_ptr<ByteStream> stream;
  std::thread thread;
  std::atomic<bool> done{false};
};

namespace {

// The engine writes to the server's own line sink, unless the caller gave it one of its own: one place the core's log comes from.
EngineConfig with_log(EngineConfig engine, const ServerOptions& options) {
  if (!engine.log) engine.log = options.log;
  return engine;
}

}  // namespace

Server::Server(ServerOptions options, EngineConfig engine)
    : options_(std::move(options)),
      hub_(std::make_unique<Hub>(options_.event_queue_limit)),
      engine_(with_log(std::move(engine), options_), *this) {}

Server::~Server() { stop(); }

Status Server::start() {
  if (Status prepared = engine_.prepare(); !prepared.ok()) return prepared;
  capabilities_.clear();
  capabilities_.push_back(Capability{"implementation", std::string(kCoreImplementation)});
  capabilities_.push_back(Capability{"engine_kind", "native_core"});
  capabilities_.push_back(Capability{"protocol", strf("%u.%u", kProtocolMajor, kProtocolMinor)});
  capabilities_.push_back(Capability{"version", build_info::version});
  capabilities_.push_back(Capability{"commit", build_info::git_commit});
  for (Capability& capability : engine_.capabilities()) capabilities_.push_back(std::move(capability));
  return {};
}

void Server::log(std::string_view line) const {
  if (options_.log) options_.log(line);
}

void Server::publish(std::uint64_t owner, Event event) { hub_->publish(owner, std::move(event)); }

std::size_t Server::session_count(Role role) const {
  std::lock_guard<std::mutex> lock(sessions_mutex_);
  std::size_t count = 0;
  for (const std::unique_ptr<Session>& s : sessions_) {
    if (s->role == role && !s->done.load()) ++count;
  }
  return count;
}

ServerCounters Server::counters() const { return hub_->counters(); }

void Server::reap_finished_locked() {
  for (auto it = sessions_.begin(); it != sessions_.end();) {
    if ((*it)->done.load()) {
      if ((*it)->thread.joinable()) (*it)->thread.join();
      it = sessions_.erase(it);
    } else {
      ++it;
    }
  }
}

void Server::accept(Role role, std::unique_ptr<ByteStream> stream) {
  if (!stream) return;
  if (stopping_.load()) {
    stream->cancel();
    return;
  }
  const char* role_name = role == Role::Control ? "control" : "events";
  std::lock_guard<std::mutex> lock(sessions_mutex_);
  reap_finished_locked();
  std::size_t same_role = 0;
  for (const std::unique_ptr<Session>& s : sessions_) {
    if (s->role == role) ++same_role;
  }
  if (same_role >= options_.max_sessions_per_role) {
    log(strf("%s connection refused: %zu sessions are already open", role_name, same_role));
    stream->cancel();
    return;
  }
  auto session = std::make_unique<Session>();
  session->id = next_session_id_.fetch_add(1);
  session->role = role;
  session->stream = std::move(stream);
  Session* raw = session.get();
  sessions_.push_back(std::move(session));
  // The entry is in the list before its thread exists, so a session whose thread cannot be started (std::system_error from the constructor, or the test's seam) must not stay there: it would be counted for
  // ever, use up one of max_sessions_per_role and hold a client that is never greeted nor cut. The entry is taken back out (the lock taken above is still held, so `raw` is the last element), the client's
  // stream is cut, and accept returns normally: it runs on the listener's thread, and a session that could not start is that one connection's end, not the listener's.
  try {
    if (options_.session_start_seam) options_.session_start_seam();
    raw->thread = std::thread([this, raw] {
      // A throw out of a session (the log sink, an allocation, a handler) ends THAT session, not the process: its stream is cut so the client is not left waiting, and `done` is set either way, so
      // reap_finished_locked takes the session and session_count stops counting it. The line the handler logs is guarded on its own: the sink is the likeliest thrower.
      try {
        run_session(*raw);
      } catch (...) {
        raw->stream->cancel();
        try {
          log(strf("session %llu ended by an exception; its connection is closed", static_cast<unsigned long long>(raw->id)));
        } catch (...) {
        }
      }
      raw->done.store(true);
    });
  } catch (...) {
    raw->stream->cancel();
    sessions_.pop_back();
    try {
      log(strf("%s connection refused: its session could not be started", role_name));
    } catch (...) {
    }
  }
}

void Server::run_session(Session& session) {
  const char* role_name = session.role == Role::Control ? "control" : "events";
  log(strf("%s session %llu opened (peer process %llu)", role_name, static_cast<unsigned long long>(session.id),
           static_cast<unsigned long long>(session.stream->peer_process_id())));
  if (session.role == Role::Control) {
    run_control(session);
  } else {
    run_events(session);
  }
  session.stream->cancel();
  log(strf("%s session %llu closed", role_name, static_cast<unsigned long long>(session.id)));
}

void Server::reject(Channel& channel, RejectCode code, const std::string& detail, std::uint64_t offending) {
  log(strf("REJECT %s: %s", reject_code_name(static_cast<std::uint32_t>(code)), detail.c_str()));
  (void)channel.send_reject(code, detail, offending);
}

bool Server::handshake(Channel& channel, std::string_view role_name) {
  Received got = channel.receive(options_.handshake_timeout);
  if (got.outcome == Received::Outcome::Refused) {
    reject(channel, static_cast<RejectCode>(got.reject.code), got.reject.detail, got.reject.offending_sequence);
    return false;
  }
  if (got.outcome != Received::Outcome::Frame) {
    log(strf("%.*s handshake did not complete", static_cast<int>(role_name.size()), role_name.data()));
    return false;
  }
  const Envelope& envelope = got.envelope;
  if (envelope.kind != static_cast<std::uint32_t>(MessageKind::Hello)) {
    reject(channel, RejectCode::SchemaUnknown, "the first frame must be HELLO", envelope.sequence);
    return false;
  }
  Result<Hello> hello = decode_hello(envelope.payload);
  if (!hello) {
    reject(channel, RejectCode::SchemaUnknown, hello.error().message, envelope.sequence);
    return false;
  }
  if (hello->major != kProtocolMajor) {
    reject(channel, RejectCode::ProtocolMajorMismatch, strf("protocol major %u != %u", hello->major, kProtocolMajor),
           envelope.sequence);
    return false;
  }
  if (!options_.auth_token.empty() && !equal_secret(hello->auth_token, options_.auth_token)) {
    reject(channel, RejectCode::CapabilityMissing, "auth token rejected", envelope.sequence);
    return false;
  }
  return true;
}

bool Server::send_hello_ok(Channel& channel) {
  HelloOk ok;
  ok.major = kProtocolMajor;
  ok.minor = kProtocolMinor;
  ok.capability_epoch = 1;
  ok.capabilities = capabilities_;
  channel.set_capability_epoch(ok.capability_epoch);
  const std::vector<std::uint8_t> payload = encode_hello_ok(ok);
  return channel.send(MessageKind::HelloOk, payload).ok();
}

// ------------------------------------------------------------------------------------ control session

void Server::run_control(Session& session) {
  Channel channel(*session.stream, options_.limits);
  if (!handshake(channel, "control")) return;
  const std::uint64_t owner = session.id;
  hub_->attach_control(owner, session.stream->peer_process_id());
  ScopeExit leave([this, owner] {
    // A job belongs to the control session that sent it: when that session goes, so does the job.
    engine_.owner_gone(owner);
    hub_->detach_control(owner);
  });
  if (!send_hello_ok(channel)) return;

  while (!cut_.load()) {
    Received got = channel.receive(options_.poll_interval);
    if (got.outcome == Received::Outcome::TimedOut) continue;
    if (got.outcome == Received::Outcome::Refused) {
      reject(channel, static_cast<RejectCode>(got.reject.code), got.reject.detail, got.reject.offending_sequence);
      if (got.fatal) return;
      continue;
    }
    if (got.outcome != Received::Outcome::Frame) {
      if (got.outcome == Received::Outcome::Failed) log("control channel failed: " + got.detail);
      return;
    }
    on_control_frame(channel, owner, got.envelope);
  }
}

void Server::on_control_frame(Channel& channel, std::uint64_t owner, const Envelope& envelope) {
  if (envelope.kind != static_cast<std::uint32_t>(MessageKind::Command)) {
    reject(channel, RejectCode::SchemaUnknown, strf("kind %u is not a command", envelope.kind), envelope.sequence);
    return;
  }
  Result<Command> decoded = decode_command(envelope.payload);
  if (!decoded) {
    reject(channel, RejectCode::SchemaUnknown, decoded.error().message, envelope.sequence);
    return;
  }
  Command& command = decoded.value();

  if (std::holds_alternative<std::monostate>(command.body)) {
    reject(channel, RejectCode::SchemaUnknown, "empty command", envelope.sequence);
  } else if (GenerateSpec* generate = std::get_if<GenerateSpec>(&command.body)) {
    log("GENERATE " + (envelope.job_id.empty() ? std::string("(no job id)") : envelope.job_id) + " model '" + generate->model_id + "'");
    engine_.submit(owner, envelope.job_id, std::move(*generate));
  } else if (UpscaleSpec* upscale = std::get_if<UpscaleSpec>(&command.body)) {
    log("UPSCALE " + (envelope.job_id.empty() ? std::string("(no job id)") : envelope.job_id) + " mode '" + upscale->mode + "'");
    engine_.submit_upscale(owner, envelope.job_id, std::move(*upscale));
  } else if (EnhancePromptSpec* enhance = std::get_if<EnhancePromptSpec>(&command.body)) {
    log("ENHANCE_PROMPT " + (envelope.job_id.empty() ? std::string("(no job id)") : envelope.job_id) + " family '" + enhance->family + "'");
    engine_.submit_enhance_prompt(owner, envelope.job_id, std::move(*enhance));
  } else if (const CancelCmd* cancel = std::get_if<CancelCmd>(&command.body)) {
    engine_.cancel(owner, cancel->job_id.empty() ? envelope.job_id : cancel->job_id, cancel->reason);
  } else if (const SettingsCmd* settings = std::get_if<SettingsCmd>(&command.body)) {
    Result<SettingsRequest> queued =
        engine_.queue_settings(SettingsRequest{settings->memory_profile, settings->attention, settings->resident_budget_mb});
    if (!queued) {
      reject(channel, RejectCode::CapabilityMissing, queued.error().message, envelope.sequence);
      return;
    }
    json::Writer w(false);
    w.begin_object().key("settings").begin_object();
    if (queued->memory_profile != 0) w.key("memory_profile").value(queued->memory_profile);
    if (queued->resident_budget_mb != 0) w.key("resident_budget_mb").value(queued->resident_budget_mb);
    w.end_object().key("applied_at").value("next job start").end_object();
    hub_->publish(owner, make_outcome_event("settings_queued", {}, w.str()));
  } else if (const PingCmd* ping = std::get_if<PingCmd>(&command.body)) {
    json::Writer w(false);
    w.begin_object().key("nonce").value(ping->nonce).key("busy").value(engine_.busy()).end_object();
    hub_->publish(owner, make_generic_event("pong", {}, w.str()));
  } else if (const ShutdownCmd* shutdown = std::get_if<ShutdownCmd>(&command.body)) {
    log(shutdown->graceful ? "SHUTDOWN (graceful)" : "SHUTDOWN");
    engine_.cancel_all("shutdown requested");
    (void)engine_.wait_idle(std::chrono::seconds(5));
    hub_->publish(owner, make_outcome_event("worker_stopped", {}, R"({"reason":"shutdown command"})"));
    request_shutdown();
  } else if (const UnimplementedCommand* other = std::get_if<UnimplementedCommand>(&command.body)) {
    reject(channel, RejectCode::CapabilityMissing, strf("%s is not implemented by this core", command_name(other->field)),
           envelope.sequence);
  }
}

// ------------------------------------------------------------------------------------- events session

void Server::run_events(Session& session) {
  Channel channel(*session.stream, options_.limits);
  if (!handshake(channel, "events")) return;
  // Attached before HELLO_OK goes out, so an event published the instant the client sees it has a place to wait.
  const std::shared_ptr<EventQueue> queue = hub_->attach_events(session.id, session.stream->peer_process_id());
  std::thread writer;
  ScopeExit leave([this, &session, &queue, &writer] {
    hub_->detach_events(session.id);
    queue->close();
    session.stream->cancel();
    if (writer.joinable()) writer.join();
  });
  if (!send_hello_ok(channel)) return;

  writer = std::thread([&channel, &queue, &session] {
    // A throw on this thread (encode_event allocates, and a stream's write can throw) ends THIS session's events, not the process. The handler does what the failed-send branch below does, after saying
    // that the event pop() handed out is done (it will never be written): the stream is cut, so the reader loop below wakes and the client sees the end, and the queue is closed.
    try {
      Event event;
      while (queue->pop(&event)) {
        const std::vector<std::uint8_t> payload = encode_event(event);
        FrameHeader header;
        header.job_id = event.job_id;
        const Status sent = channel.send(MessageKind::Event, payload, header);
        queue->done();
        if (!sent.ok()) {
          session.stream->cancel();  // wakes the reader below
          queue->close();
          return;
        }
      }
    } catch (...) {
      queue->done();
      session.stream->cancel();
      queue->close();
    }
  });

  // The channel only goes one way. The gateway never writes on it, so anything that does is a mistake; the
  // frame is refused, and this loop also notices a peer that has gone.
  while (true) {
    Received got = channel.receive(options_.poll_interval);
    if (got.outcome == Received::Outcome::TimedOut) continue;
    if (got.outcome == Received::Outcome::Refused) {
      reject(channel, static_cast<RejectCode>(got.reject.code), got.reject.detail, got.reject.offending_sequence);
      if (got.fatal) return;
      continue;
    }
    if (got.outcome != Received::Outcome::Frame) return;
    reject(channel, RejectCode::SchemaUnknown, "the event channel is core -> gateway only", got.envelope.sequence);
  }
}

// ----------------------------------------------------------------------------------- lifecycle of all

void Server::request_shutdown() {
  {
    std::lock_guard<std::mutex> lock(shutdown_mutex_);
    shutdown_requested_.store(true);
  }
  shutdown_cv_.notify_all();
}

bool Server::wait_for_shutdown(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(shutdown_mutex_);
  return shutdown_cv_.wait_for(lock, timeout, [this] { return shutdown_requested_.load(); });
}

void Server::stop() {
  bool expected = false;
  if (!stopping_.compare_exchange_strong(expected, true)) return;
  // No new job from here on (a request that arrives while the last one is being cancelled is refused, not started).
  engine_.close();
  engine_.cancel_all("the core is stopping");
  (void)engine_.wait_idle(std::chrono::seconds(5));
  // What the last job and a SHUTDOWN queued (job_cancelled, job_released, worker_stopped) gets to the wire before the streams are
  // cut. The control sessions are still up while this goes on: one that had left would take the routing of its job's events with it
  // (Hub::publish finds no owner), and a job that answers its cancel at the next step boundary, later than a session's poll, would
  // end in silence.
  hub_->drain(options_.drain_timeout);
  cut_.store(true);
  std::list<std::unique_ptr<Session>> taken;
  {
    std::lock_guard<std::mutex> lock(sessions_mutex_);
    for (const std::unique_ptr<Session>& s : sessions_) s->stream->cancel();
    taken.swap(sessions_);
  }
  for (const std::unique_ptr<Session>& s : taken) {
    if (s->thread.joinable()) s->thread.join();
  }
  request_shutdown();
}

}  // namespace zethus::ipc
