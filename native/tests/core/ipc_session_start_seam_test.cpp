// A session the server could not start. Server::accept puts the session in its list and then constructs the std::thread that runs it; that
// constructor can throw (std::system_error when the process cannot make another thread). Before the fix the entry stays in the list with a thread that
// never started: it is counted by session_count, it takes one of the role's max_sessions_per_role places until honest connections are refused,
// no pass of the reaper ever removes it (it reaps only sessions that are done), and its client is neither greeted nor cut.
//
// THE SEAM THIS FILE ASSUMES (it is written by the fix, not here): ServerOptions::session_start_seam, a std::function<void()>, empty in
// production, called by Server::accept just before the session's thread is constructed (the Session is already in the list at that point). The
// test throws from it, once. Before the fix the member does not exist and this file does not compile: that is the red of this program until the
// seam lands, and the reason it is a program of its own (the cases of ipc_thread_throw_test.cpp keep building before the fix).
//
// The contract: accept RETURNS NORMALLY for a session that could not be started; the failure is not an exception out of
// accept (the Link helper below records one, and the second case checks it did not happen). Afterwards the list is as it was before the
// connection, the connection's stream is closed, the place is free, and the next client is greeted.
// CPU only, the mock backend, no lease, no card.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "ipc_rig.hpp"
#include "memory_stream.hpp"
#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/server.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;

namespace {

constexpr auto kLong = 20000ms;  // a wait that only a defect would run out
constexpr auto kClose = 5000ms;  // the wait for a stream to be cut by the server: it is immediate when the cut is made, so a defect runs this out

struct Seam {
  std::atomic<int> calls{0};
  std::atomic<bool> throw_next{false};
};

// One place per role, so a session left half-registered by a failed start is a refusal for the next client, not just a wrong count.
ServerOptions options_with_seam(const std::shared_ptr<Seam>& seam) {
  ServerOptions options;
  options.poll_interval = 20ms;
  options.max_sessions_per_role = 1;
  options.session_start_seam = [seam] {
    seam->calls.fetch_add(1);
    if (seam->throw_next.exchange(false)) throw std::runtime_error("the session's thread could not be started");
  };
  return options;
}

// The client's end of one control channel; the server's end goes to accept. An exception out of accept is recorded (accept_threw), and each case
// says what it wants of it: the contract is that accept returns normally, so both cases check !accept_threw.
struct Link {
  Link(Server& server, Role role) {
    zt::MemoryPair pair = zt::memory_stream_pair(0, 100, 0);  // the server's end reports process 100 as its peer's
    stream = std::move(pair.a);
    channel = std::make_unique<Channel>(*stream, ChannelLimits{});
    try {
      server.accept(role, std::move(pair.b));
    } catch (...) {
      accept_threw = true;
    }
  }
  std::unique_ptr<zt::MemoryStream> stream;
  std::unique_ptr<Channel> channel;
  bool accept_threw{false};
};

// HELLO out; true when HELLO_OK comes back.
bool greeted(Link& link) {
  Hello hello;
  hello.implementation = std::string(kGatewayImplementation);
  hello.major = kProtocolMajor;
  hello.minor = kProtocolMinor;
  (void)link.channel->send(MessageKind::Hello, encode_hello(hello), FrameHeader{});
  const Received got = link.channel->receive(kLong);
  return got.outcome == Received::Outcome::Frame && got.envelope.kind == static_cast<std::uint32_t>(MessageKind::HelloOk);
}

struct StopOnExit {
  Server& server;
  ~StopOnExit() { server.stop(); }
};

}  // namespace

// The control: a seam that does not throw changes nothing. The session starts, is counted, and the client is greeted.
ZT_TEST(ipc_session_start_seam, a_session_whose_thread_starts_is_counted_and_greets_the_client) {
  const auto seam = std::make_shared<Seam>();
  Server server(options_with_seam(seam), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  Link link(server, Role::Control);
  ZT_CHECK(!link.accept_threw);
  ZT_CHECK(greeted(link));
  ZT_CHECK_EQ(seam->calls.load(), 1);
  ZT_CHECK_EQ(server.session_count(Role::Control), 1u);
}

// The seam throws for the first connection, where the thread constructor would. The entry is taken back out of the list (not counted), the
// client's stream is closed (it is not left waiting), the only place of the role is free, and the second client is greeted and counted.
ZT_TEST(ipc_session_start_seam, a_session_whose_thread_cannot_be_started_is_taken_back_out_of_the_list_and_the_next_client_is_greeted) {
  const auto seam = std::make_shared<Seam>();
  seam->throw_next.store(true);
  Server server(options_with_seam(seam), zt::rig::engine_config());
  ZT_REQUIRE_OK(server.start());
  const StopOnExit stop{server};
  {
    Link first(server, Role::Control);
    ZT_CHECK(!first.accept_threw);                                                   // accept returns normally for a session that could not start
    ZT_CHECK(first.channel->receive(kClose).outcome == Received::Outcome::Closed);  // with only the seam and no fix: never cut, this runs out
    ZT_CHECK_EQ(server.session_count(Role::Control), 0u);                            // and the entry is still counted
  }
  Link second(server, Role::Control);  // refused with "1 sessions are already open" while the half-registered entry holds the place
  ZT_CHECK(!second.accept_threw);
  ZT_CHECK(greeted(second));
  ZT_CHECK_EQ(seam->calls.load(), 2);
  ZT_CHECK_EQ(server.session_count(Role::Control), 1u);
}
