// What happens when a thread the core starts for itself ends in an exception: the pipe listener's thread, through the accept callback it
// calls, a session thread, through the log sink it calls, and an events session's writer thread, through the stream it writes to.
//
// An exception that leaves a std::thread function is std::terminate (0xC0000409 on Windows). Both threads call code that the caller of the
// library supplies (PipeListener::AcceptFn, ServerOptions::log) or code that can throw by itself (Server::accept: the allocations at the
// session list, std::thread's constructor), and neither thread function has a catch. The contract these cases hold the threads to: the
// failure of one connection or one session is that connection's or that session's, the process stays up, and the next client is served.
//
// A program of its own, because before the catch exists a failing case ends the whole process: it must be run one case per process
// (the zt binary takes a substring of "suite.name" as its filter). The controls (a callback and a sink that do not throw) pass on any build.
//
// Of the three lines of the fix in the events writer's catch (queue->done(), then the stream's cancel(), then queue->close(): the order of the failed-send branch beside it) only the
// cancel can be seen from outside the process: the client sees its stream end, and the case below checks that. done() and close() cannot be tested from here: the queue's busy_ flag is
// read only by wait_drained, and the unwind closes the queue anyway, which wait_drained answers by itself (closed_ is true), so a catch without them looks the same to every caller.
// done() stays first, in the order Z-810 settles (done(), cancel(), close()), for the next reader of busy_.
// CPU only, the mock backend, no lease, no card.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "ipc_rig.hpp"
#include "memory_stream.hpp"
#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ipc/pipe.hpp"
#include "zethus/core/ipc/server.hpp"
#include "zethus/core/ipc/stream.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;

namespace {

constexpr auto kLong = 20000ms;  // a wait that only a defect would run out
constexpr auto kClose = 5000ms;  // the wait for a stream to be cut by the server: it is immediate when the cut is made, so a defect runs this out

std::string unique_base(const char* tag) {
  static std::atomic<int> counter{0};
  const long long stamp = std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007LL;
  return "zethus-throw-" + std::to_string(stamp) + "-" + std::to_string(counter.fetch_add(1)) + "-" + tag;
}

// ------------------------------------------------------------------------------------------------ the pipe listener

struct AcceptState {
  std::atomic<bool> throw_next{false};  // the next connection's callback throws, once
  std::atomic<int> calls{0};
  std::mutex mutex;
  std::vector<std::unique_ptr<ByteStream>> kept;

  std::size_t kept_count() {
    const std::lock_guard<std::mutex> lock(mutex);
    return kept.size();
  }
};

PipeListener::AcceptFn accept_function(const std::shared_ptr<AcceptState>& state) {
  return [state](std::unique_ptr<ByteStream> stream) {
    state->calls.fetch_add(1);
    if (state->throw_next.exchange(false)) throw std::runtime_error("the accept callback failed");
    const std::lock_guard<std::mutex> lock(state->mutex);
    state->kept.push_back(std::move(stream));
  };
}

bool kept_eventually(AcceptState& state, std::size_t count) {
  const auto deadline = std::chrono::steady_clock::now() + kLong;
  while (std::chrono::steady_clock::now() < deadline) {
    if (state.kept_count() >= count) return true;
    std::this_thread::sleep_for(5ms);
  }
  return state.kept_count() >= count;
}

// ------------------------------------------------------------------------------------------------ the session thread

// The server's end of one channel with a fault in it: once `armed` is true, the next write_all throws (once): a std::runtime_error, or, with
// `not_an_exception`, an int, which no catch of std::exception takes. Everything else is the stream underneath. A real transport can throw from a write (an allocation in the frame buffer, a platform call that reports by exception), and the
// writer thread of an events session has nothing between that write and the end of its function.
class ThrowingWrite final : public ByteStream {
 public:
  ThrowingWrite(std::unique_ptr<ByteStream> inner, std::shared_ptr<std::atomic<bool>> armed, bool not_an_exception)
      : inner_(std::move(inner)), armed_(std::move(armed)), not_an_exception_(not_an_exception) {}
  IoResult read_some(std::span<std::uint8_t> dst, std::chrono::milliseconds timeout) override { return inner_->read_some(dst, timeout); }
  IoResult write_all(std::span<const std::uint8_t> src, std::chrono::milliseconds timeout) override {
    if (armed_->exchange(false)) {
      if (not_an_exception_) throw 42;
      throw std::runtime_error("the stream's write failed");
    }
    return inner_->write_all(src, timeout);
  }
  void cancel() noexcept override { inner_->cancel(); }
  std::uint64_t peer_process_id() const noexcept override { return inner_->peer_process_id(); }

 private:
  std::unique_ptr<ByteStream> inner_;
  std::shared_ptr<std::atomic<bool>> armed_;
  bool not_an_exception_;
};

class Peer {
 public:
  Peer(Server& server, Role role) : Peer(server, role, nullptr) {}
  // `throw_on_write` set: the server's end of this channel is a ThrowingWrite over it, armed by that flag (it throws an int when `not_an_exception`).
  Peer(Server& server, Role role, std::shared_ptr<std::atomic<bool>> throw_on_write, bool not_an_exception = false) {
    zt::MemoryPair pair = zt::memory_stream_pair(0, 100, 0);  // the server's end reports process 100 as its peer's
    stream = std::move(pair.a);
    channel = std::make_unique<Channel>(*stream, ChannelLimits{});
    std::unique_ptr<ByteStream> server_end = std::move(pair.b);
    if (throw_on_write) server_end = std::make_unique<ThrowingWrite>(std::move(server_end), std::move(throw_on_write), not_an_exception);
    server.accept(role, std::move(server_end));
  }
  std::unique_ptr<zt::MemoryStream> stream;
  std::unique_ptr<Channel> channel;
};

// HELLO out; true when HELLO_OK comes back.
bool greeted(Peer& peer) {
  Hello hello;
  hello.implementation = std::string(kGatewayImplementation);
  hello.major = kProtocolMajor;
  hello.minor = kProtocolMinor;
  (void)peer.channel->send(MessageKind::Hello, encode_hello(hello), FrameHeader{});
  const Received got = peer.channel->receive(kLong);
  return got.outcome == Received::Outcome::Frame && got.envelope.kind == static_cast<std::uint32_t>(MessageKind::HelloOk);
}

struct StopOnExit {
  Server& server;
  ~StopOnExit() { server.stop(); }
};

// A PING on the control channel: the core answers it with a "pong" EVENT on the events channel of the same client (nothing on the control channel).
bool ping(Peer& control, std::uint64_t nonce) {
  Command command;
  command.body = PingCmd{nonce};
  return control.channel->send(MessageKind::Command, encode_command(command), FrameHeader{}).ok();
}

// Reads event frames until a "pong" arrives; false when the channel ends or the wait runs out first.
bool pong_arrives(Peer& events) {
  const auto deadline = std::chrono::steady_clock::now() + kLong;
  while (std::chrono::steady_clock::now() < deadline) {
    Received got = events.channel->receive(100ms);
    if (got.outcome == Received::Outcome::TimedOut) continue;
    if (got.outcome != Received::Outcome::Frame || got.envelope.kind != static_cast<std::uint32_t>(MessageKind::Event)) return false;
    Result<Event> event = decode_event(got.envelope.payload);
    if (!event) return false;
    if (std::move(event).value().name == "pong") return true;
  }
  return false;
}

// What ends a channel the server cuts: reads past any event frames still in flight and answers the first thing that is not one (Closed when the
// server cut the stream, TimedOut when it never did within `wait`).
Received::Outcome outcome_after_events(Peer& peer, std::chrono::milliseconds wait) {
  const auto deadline = std::chrono::steady_clock::now() + wait;
  while (true) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left <= 0ms) return Received::Outcome::TimedOut;
    Received got = peer.channel->receive(left);
    if (got.outcome == Received::Outcome::Frame && got.envelope.kind == static_cast<std::uint32_t>(MessageKind::Event)) continue;
    return got.outcome;
  }
}

// True once the server counts no open session of the role.
bool no_open_session(Server& server, Role role) {
  const auto deadline = std::chrono::steady_clock::now() + kLong;
  while (std::chrono::steady_clock::now() < deadline) {
    if (server.session_count(role) == 0) return true;
    std::this_thread::sleep_for(5ms);
  }
  return server.session_count(role) == 0;
}

// A server whose log sink throws once, on the line that says a session opened (the first thing the session thread does), when `armed`.
ServerOptions options_with_log(const std::shared_ptr<std::atomic<bool>>& armed) {
  ServerOptions options;
  options.poll_interval = 20ms;
  options.log = [armed](std::string_view line) {
    if (line.find("session") != std::string_view::npos && line.find("opened") != std::string_view::npos && armed->exchange(false)) {
      throw std::runtime_error("the log sink failed");
    }
  };
  return options;
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------- pipes

// The control: a callback that does not throw is handed the stream.
ZT_TEST(ipc_thread_throw, a_pipe_accept_callback_that_does_not_throw_is_handed_the_stream) {
  if (!pipes_supported()) ZT_SKIP("this build has no byte transport");
  const auto state = std::make_shared<AcceptState>();
  Result<PipeNames> names = pipe_names(unique_base("ok"));
  ZT_REQUIRE_OK(names);
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(names->control, accept_function(state));
  ZT_REQUIRE_OK(started);
  Result<std::unique_ptr<ByteStream>> client = connect_pipe(names->control, 5000ms);
  ZT_REQUIRE_OK(client);
  ZT_CHECK(kept_eventually(*state, 1));
  ZT_CHECK_EQ(state->calls.load(), 1);
}

// The accept callback throws for the first client: the process stays up and the listener serves the second one.
ZT_TEST(ipc_thread_throw, a_pipe_accept_callback_that_throws_leaves_the_process_up_and_the_listener_serving) {
  if (!pipes_supported()) ZT_SKIP("this build has no byte transport");
  const auto state = std::make_shared<AcceptState>();
  Result<PipeNames> names = pipe_names(unique_base("throw"));
  ZT_REQUIRE_OK(names);
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(names->control, accept_function(state));
  ZT_REQUIRE_OK(started);
  state->throw_next.store(true);
  Result<std::unique_ptr<ByteStream>> first = connect_pipe(names->control, 5000ms);
  ZT_REQUIRE_OK(first);
  // on tip C the listener thread throws here and the process ends (std::terminate)
  Result<std::unique_ptr<ByteStream>> second = connect_pipe(names->control, 5000ms);
  ZT_REQUIRE_OK(second);
  ZT_CHECK(kept_eventually(*state, 1));  // the second client's stream, not the first's
  ZT_CHECK_EQ(state->calls.load(), 2);
}

// -------------------------------------------------------------------------------------------------------- sessions

// The control: a log sink that does not throw, and the session is greeted.
ZT_TEST(ipc_thread_throw, a_session_log_that_does_not_throw_greets_the_client) {
  const auto armed = std::make_shared<std::atomic<bool>>(false);
  Server server(options_with_log(armed), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  Peer peer(server, Role::Control);
  ZT_CHECK(greeted(peer));
}

// A session that ended by an exception is not counted afterwards: its thread marks it done on the way out, so session_count stops counting it and ServerOptions::max_sessions_per_role is not used
// up by sessions that are gone (a session that is never marked done stays in the list until the server stops). The count is polled, because the thread marks the session done a moment after it cuts
// the stream, which is the first thing the client sees.
ZT_TEST(ipc_thread_throw, a_session_ended_by_an_exception_is_no_longer_counted) {
  const auto armed = std::make_shared<std::atomic<bool>>(true);
  Server server(options_with_log(armed), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  Peer first(server, Role::Control);
  ZT_CHECK(first.channel->receive(kLong).outcome == Received::Outcome::Closed);
  const auto deadline = std::chrono::steady_clock::now() + 5000ms;  // the thread needs microseconds for it: only a defect runs this out
  while (server.session_count(Role::Control) != 0 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(5ms);
  ZT_CHECK_EQ(server.session_count(Role::Control), 0u);
  Peer second(server, Role::Control);
  ZT_CHECK(greeted(second));
  ZT_CHECK_EQ(server.session_count(Role::Control), 1u);  // the second client's session alone
}

// The log sink throws on the line "control session 1 opened ..." (the session thread's first act): that session ends, its stream is cut so the
// client is not left waiting, the process stays up, and the next client is greeted.
ZT_TEST(ipc_thread_throw, a_session_log_that_throws_ends_that_session_and_leaves_the_server_serving) {
  const auto armed = std::make_shared<std::atomic<bool>>(true);
  Server server(options_with_log(armed), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  {
    Peer first(server, Role::Control);
    // on tip C the session thread throws as soon as it starts and the process ends (std::terminate)
    ZT_CHECK(first.channel->receive(kLong).outcome == Received::Outcome::Closed);
  }
  Peer second(server, Role::Control);
  ZT_CHECK(greeted(second));
}

// ------------------------------------------------------------------------------------------- the events writer

namespace {

// A server whose events sessions write through a stream with a fault in it, and whose drain would take 4 s if anything held it.
ServerOptions options_for_the_writer() {
  ServerOptions options;
  options.poll_interval = 20ms;
  options.drain_timeout = 4000ms;
  return options;
}

}  // namespace

// The control: an events channel whose write does not throw (the flag is never set) carries the pong that a PING on the control channel makes.
ZT_TEST(ipc_thread_throw, an_events_stream_whose_write_does_not_throw_carries_the_pong) {
  Server server(options_for_the_writer(), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  Peer control(server, Role::Control);
  ZT_REQUIRE(greeted(control));
  Peer events(server, Role::Events, std::make_shared<std::atomic<bool>>(false));
  ZT_REQUIRE(greeted(events));
  ZT_REQUIRE(ping(control, 1));
  ZT_CHECK(pong_arrives(events));
}

// The write of the pong throws on the writer thread of the events session (the first write after the handshake). That session ends: its stream
// is cut so the client is not left waiting for events that will never come, the dead session is not left counted, the process stays up, the
// control session still serves, a new events channel of the same client is greeted and carries the next pong, and stop() does not wait out its
// drain (the queue of the dead writer is closed, not left half-written).
ZT_TEST(ipc_thread_throw, an_events_stream_whose_write_throws_ends_that_session_and_leaves_the_server_serving) {
  Server server(options_for_the_writer(), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  Peer control(server, Role::Control);
  ZT_REQUIRE(greeted(control));
  const auto armed = std::make_shared<std::atomic<bool>>(false);
  {
    Peer events(server, Role::Events, armed);
    ZT_REQUIRE(greeted(events));
    armed->store(true);
    ZT_REQUIRE(ping(control, 1));
    // without the fix the writer thread throws out of its function as it writes the pong and the process ends (std::terminate)
    ZT_CHECK(outcome_after_events(events, kClose) == Received::Outcome::Closed);
  }
  ZT_CHECK(no_open_session(server, Role::Events));
  ZT_CHECK_EQ(server.session_count(Role::Control), 1u);  // the control session is the peer's and is still up
  Peer again(server, Role::Events);
  ZT_REQUIRE(greeted(again));
  ZT_REQUIRE(ping(control, 2));
  ZT_CHECK(pong_arrives(again));
  const auto began = std::chrono::steady_clock::now();
  server.stop();
  ZT_CHECK(std::chrono::steady_clock::now() - began < 2000ms);
}

// The same fault, but what the write throws is no std::exception (an int): a catch of std::exception alone lets it leave the thread, and the process ends. The writer's catch takes everything.
ZT_TEST(ipc_thread_throw, an_events_stream_whose_write_throws_something_that_is_no_exception_ends_that_session_and_leaves_the_server_serving) {
  Server server(options_for_the_writer(), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  Peer control(server, Role::Control);
  ZT_REQUIRE(greeted(control));
  const auto armed = std::make_shared<std::atomic<bool>>(false);
  {
    Peer events(server, Role::Events, armed, true);
    ZT_REQUIRE(greeted(events));
    armed->store(true);
    ZT_REQUIRE(ping(control, 1));
    // a catch of std::exception only does not take the int, the writer thread throws out of its function and the process ends (std::terminate)
    ZT_CHECK(outcome_after_events(events, kClose) == Received::Outcome::Closed);
  }
  ZT_CHECK(no_open_session(server, Role::Events));
  ZT_CHECK_EQ(server.session_count(Role::Control), 1u);  // the control session is the peer's and is still up
  Peer again(server, Role::Events);
  ZT_REQUIRE(greeted(again));
  ZT_REQUIRE(ping(control, 2));
  ZT_CHECK(pong_arrives(again));
  const auto began = std::chrono::steady_clock::now();
  server.stop();
  ZT_CHECK(std::chrono::steady_clock::now() - began < 2000ms);
}
