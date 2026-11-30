// The session layer: a server and gateway-side clients joined by in-memory streams, so every rule of protocol v1.1
// that the core applies is exercised on every platform and under the sanitizers, with no pipe and no GPU.
//
// The clients here are written from the protocol (backend/app/engine/ipc/CONFORMANCE.md), not from the server's
// code: each test says what the gateway sends and what it must get back.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "ipc_rig.hpp"
#include "memory_stream.hpp"
#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/server.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;

namespace {

using Bytes = std::vector<std::uint8_t>;
using Millis = std::chrono::milliseconds;

constexpr Millis kLong = 20000ms;  // a wait that only a defect would run out

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

// ------------------------------------------------------------------------------------------- one channel

// The gateway's end of one channel.
class Peer {
 public:
  Peer(Server& server, Role role, std::uint64_t pid, ChannelLimits limits = {}, std::size_t lane_capacity = 0) {
    zt::MemoryPair pair = zt::memory_stream_pair(lane_capacity, pid, 0);  // the server's end reports `pid` as its peer's
    stream_ = std::move(pair.a);
    channel_ = std::make_unique<Channel>(*stream_, limits);
    server.accept(role, std::move(pair.b));
  }

  Channel& channel() { return *channel_; }
  zt::MemoryStream& stream() { return *stream_; }
  Received receive(Millis timeout = kLong) { return channel_->receive(timeout); }
  Status send(MessageKind kind, const Bytes& payload, const FrameHeader& header = {}) { return channel_->send(kind, payload, header); }
  void close() { stream_->cancel(); }

 private:
  std::unique_ptr<zt::MemoryStream> stream_;
  std::unique_ptr<Channel> channel_;
};

Hello make_hello(const std::string& token = {}, std::uint32_t major = kProtocolMajor) {
  Hello hello;
  hello.implementation = std::string(kGatewayImplementation);
  hello.major = major;
  hello.minor = kProtocolMinor;
  hello.auth_token = token;
  return hello;
}

// HELLO out, and the answer back; `ok` is filled when the answer is a HELLO_OK.
Received say_hello(Peer& peer, const Hello& hello, HelloOk* ok = nullptr) {
  (void)peer.send(MessageKind::Hello, encode_hello(hello));
  Received got = peer.receive();
  if (ok != nullptr && got.outcome == Received::Outcome::Frame && got.envelope.kind == static_cast<std::uint32_t>(MessageKind::HelloOk)) {
    Result<HelloOk> decoded = decode_hello_ok(got.envelope.payload);
    if (decoded) *ok = std::move(decoded).value();
  }
  return got;
}

bool is_kind(const Received& got, MessageKind kind) {
  return got.outcome == Received::Outcome::Frame && got.envelope.kind == static_cast<std::uint32_t>(kind);
}

Reject reject_of(const Received& got) {
  if (!is_kind(got, MessageKind::Reject)) return Reject{};
  Result<Reject> decoded = decode_reject(got.envelope.payload);
  return decoded ? std::move(decoded).value() : Reject{};
}

std::uint32_t code_of(RejectCode code) { return static_cast<std::uint32_t>(code); }

// -------------------------------------------------------------------------------------------- commands

Command generate_command(GenerateSpec spec) {
  Command c;
  c.body = std::move(spec);
  return c;
}
Command ping_command(std::uint64_t nonce) {
  Command c;
  c.body = PingCmd{nonce};
  return c;
}
Command cancel_command(std::string job_id, std::string reason = {}) {
  Command c;
  c.body = CancelCmd{std::move(job_id), std::move(reason)};
  return c;
}
Command settings_command(std::uint32_t memory_profile, std::string attention = {}, std::uint32_t resident_budget_mb = 0) {
  Command c;
  c.body = SettingsCmd{memory_profile, std::move(attention), resident_budget_mb};
  return c;
}
Command shutdown_command() {
  Command c;
  c.body = ShutdownCmd{true};
  return c;
}
Command unimplemented_command(std::uint32_t field) {
  Command c;
  c.body = UnimplementedCommand{field};
  return c;
}

// ---------------------------------------------------------------------------------------- a whole client

// A gateway: a control channel and an events channel from one process, both handshaken.
struct Client {
  Peer control;
  Peer events;
  HelloOk control_ok;
  HelloOk events_ok;

  Client(Server& server, std::uint64_t pid = 100, ChannelLimits limits = {}, std::size_t events_lane = 0)
      : control(server, Role::Control, pid, limits), events(server, Role::Events, pid, limits, events_lane) {
    Received a = say_hello(control, make_hello(), &control_ok);
    ZT_REQUIRE(is_kind(a, MessageKind::HelloOk));
    Received b = say_hello(events, make_hello(), &events_ok);
    ZT_REQUIRE(is_kind(b, MessageKind::HelloOk));
  }

  Status send_command(const Command& command, const std::string& job_id = {}) {
    FrameHeader header;
    header.job_id = job_id;
    return control.send(MessageKind::Command, encode_command(command), header);
  }

  // Reads event frames until one has this name (and this job, when one is given). Everything read, in order;
  // the last element is the one that matched unless the wait ran out or the channel ended.
  std::vector<Event> read_until(std::string_view name, std::string_view job_id = {}, Millis timeout = kLong) {
    std::vector<Event> out;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      Received got = events.receive(100ms);
      if (got.outcome == Received::Outcome::TimedOut) continue;
      if (!is_kind(got, MessageKind::Event)) break;
      Result<Event> event = decode_event(got.envelope.payload);
      if (!event) break;
      out.push_back(std::move(event).value());
      if (out.back().name == name && (job_id.empty() || out.back().job_id == job_id)) break;
    }
    return out;
  }
};

std::vector<std::string> names_of(const std::vector<Event>& events) {
  std::vector<std::string> out;
  for (const Event& e : events) out.push_back(e.name);
  return out;
}

std::size_t count_named(const std::vector<Event>& events, std::string_view name) {
  return static_cast<std::size_t>(std::count_if(events.begin(), events.end(), [&](const Event& e) { return e.name == name; }));
}

// ---------------------------------------------------------------------------------------------- server

struct Rig {
  std::unique_ptr<Server> server;

  explicit Rig(EngineConfig engine = zt::rig::engine_config(), ServerOptions options = ServerOptions{}) {
    options.poll_interval = 20ms;
    server = std::make_unique<Server>(std::move(options), std::move(engine));
    ZT_REQUIRE_OK(server->start());
  }
  ~Rig() { server->stop(); }
};

// Waits (without a fixed sleep) until the condition holds.
template <class Condition>
bool eventually(Condition&& condition, Millis timeout = kLong) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (condition()) return true;
    std::this_thread::sleep_for(5ms);
  }
  return condition();
}

}  // namespace

// ----------------------------------------------------------------------------------------- the handshake

ZT_TEST(ipc_server, hello_is_answered_with_hello_ok_and_the_core_says_what_it_is) {
  Rig rig;
  Peer control(*rig.server, Role::Control, 100);
  HelloOk ok;
  Received got = say_hello(control, make_hello(), &ok);
  ZT_REQUIRE(is_kind(got, MessageKind::HelloOk));
  ZT_CHECK_EQ(got.envelope.sequence, 1u);  // each side numbers its own frames from 1
  ZT_CHECK_EQ(got.envelope.capability_epoch, 1u);
  ZT_CHECK_EQ(ok.major, kProtocolMajor);
  ZT_CHECK_EQ(ok.minor, kProtocolMinor);
  ZT_CHECK_EQ(ok.capability_epoch, 1u);

  const auto value = [&](std::string_view key) { return std::string(find_capability(ok.capabilities, key).value_or("<absent>")); };
  ZT_CHECK_EQ(value("implementation"), std::string("zethus-core"));
  ZT_CHECK_EQ(value("engine_kind"), std::string("native_core"));
  ZT_CHECK_EQ(value("protocol"), std::to_string(kProtocolMajor) + "." + std::to_string(kProtocolMinor));  // the constants, not a spelling that goes stale at the next minor
  ZT_CHECK(value("version") != "<absent>");
  ZT_CHECK(value("commit") != "<absent>");
  ZT_CHECK_EQ(value("backend"), std::string("mock"));
  ZT_CHECK_EQ(value("workload"), std::string("protocol_conformance"));
  ZT_CHECK_EQ(value("produces_media"), std::string("false"));
  ZT_CHECK_EQ(value("model.ltx25_distilled"), std::string("build_verified"));
  ZT_CHECK_EQ(value("model.ltx2_5_distilled"), std::string("<absent>"));
}

ZT_TEST(ipc_server, both_channels_are_greeted_the_same_way) {
  Rig rig;
  Client client(*rig.server);
  ZT_CHECK(client.control_ok.capabilities.size() == client.events_ok.capabilities.size());
  ZT_CHECK_EQ(std::string(find_capability(client.events_ok.capabilities, "engine_kind").value_or("")), std::string("native_core"));
  ZT_CHECK_EQ(rig.server->session_count(Role::Control), 1u);
  ZT_CHECK_EQ(rig.server->session_count(Role::Events), 1u);
}

ZT_TEST(ipc_server, a_foreign_major_in_hello_is_rejected_and_the_session_ends) {
  Rig rig;
  Peer control(*rig.server, Role::Control, 100);
  Received got = say_hello(control, make_hello({}, 2));
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::ProtocolMajorMismatch));
  ZT_CHECK(control.receive().outcome == Received::Outcome::Closed);
}

ZT_TEST(ipc_server, a_first_frame_that_is_not_hello_is_rejected) {
  Rig rig;
  Peer control(*rig.server, Role::Control, 100);
  ZT_REQUIRE_OK(control.send(MessageKind::Command, encode_command(ping_command(1))));
  Received got = control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SchemaUnknown));
  ZT_CHECK(contains(reject_of(got).detail, "HELLO"));
  ZT_CHECK(control.receive().outcome == Received::Outcome::Closed);
}

ZT_TEST(ipc_server, a_hello_that_does_not_decode_is_rejected) {
  Rig rig;
  Peer control(*rig.server, Role::Control, 100);
  ZT_REQUIRE_OK(control.send(MessageKind::Hello, Bytes(12, 0xFF)));
  Received got = control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SchemaUnknown));
}

ZT_TEST(ipc_server, the_auth_token_is_checked_when_one_is_set) {
  ServerOptions options;
  options.auth_token = "open sesame";
  Rig rig(zt::rig::engine_config(), std::move(options));
  for (const std::string& wrong : {std::string(), std::string("open sesam"), std::string("open sesame!"), std::string("OPEN SESAME")}) {
    Peer peer(*rig.server, Role::Control, 100);
    Received got = say_hello(peer, make_hello(wrong));
    ZT_REQUIRE(is_kind(got, MessageKind::Reject));
    ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::CapabilityMissing));
    ZT_CHECK(peer.receive().outcome == Received::Outcome::Closed);
  }
  Peer good(*rig.server, Role::Control, 100);
  Received ok = say_hello(good, make_hello("open sesame"));
  ZT_CHECK(is_kind(ok, MessageKind::HelloOk));
}

ZT_TEST(ipc_server, a_connection_that_never_says_hello_is_dropped) {
  ServerOptions options;
  options.handshake_timeout = 100ms;
  Rig rig(zt::rig::engine_config(), std::move(options));
  Peer silent(*rig.server, Role::Control, 100);
  const auto begun = std::chrono::steady_clock::now();
  Received got = silent.receive();
  ZT_CHECK(got.outcome == Received::Outcome::Closed);
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 10s);
}

ZT_TEST(ipc_server, sessions_past_the_limit_are_closed_at_once) {
  ServerOptions options;
  options.max_sessions_per_role = 2;
  Rig rig(zt::rig::engine_config(), std::move(options));
  Peer a(*rig.server, Role::Control, 100);
  Peer b(*rig.server, Role::Control, 100);
  ZT_REQUIRE(is_kind(say_hello(a, make_hello()), MessageKind::HelloOk));
  ZT_REQUIRE(is_kind(say_hello(b, make_hello()), MessageKind::HelloOk));
  Peer c(*rig.server, Role::Control, 100);
  Received refused = c.receive();
  ZT_CHECK(refused.outcome == Received::Outcome::Closed);
  // The other role has its own allowance.
  Peer events(*rig.server, Role::Events, 100);
  ZT_CHECK(is_kind(say_hello(events, make_hello()), MessageKind::HelloOk));
}

// ------------------------------------------------------------------------------------- what is refused

ZT_TEST(ipc_server, a_replayed_sequence_is_rejected_and_the_session_goes_on) {
  Rig rig;
  Client client(*rig.server);
  // Frame 2 goes out through the channel; frame 2 again goes out raw.
  ZT_REQUIRE_OK(client.send_command(ping_command(1)));
  Envelope again;
  again.protocol_major = kProtocolMajor;
  again.kind = static_cast<std::uint32_t>(MessageKind::Command);
  again.schema_revision = kSchemaRevision;
  again.sequence = 2;  // already used (HELLO was 1, the ping above was 2)
  again.payload = encode_command(ping_command(2));
  const Bytes body = encode_envelope(again);
  Bytes frame(4 + body.size());
  frame[0] = static_cast<std::uint8_t>(body.size());
  frame[1] = static_cast<std::uint8_t>(body.size() >> 8);
  std::copy(body.begin(), body.end(), frame.begin() + 4);
  client.control.stream().put_raw(frame);

  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SequenceReplayed));
  ZT_CHECK_EQ(reject_of(got).offending_sequence, 2u);

  // Still a session: a ping with the next number is answered, after the first ping's pong.
  ZT_REQUIRE_OK(client.send_command(ping_command(99)));
  const std::vector<Event> first = client.read_until("pong");
  const std::vector<Event> second = client.read_until("pong");
  ZT_REQUIRE(first.size() == 1 && second.size() == 1);
  ZT_CHECK_EQ(zt::rig::event_json(first.front()).find("nonce")->as_number().u64, 1u);
  ZT_CHECK_EQ(zt::rig::event_json(second.front()).find("nonce")->as_number().u64, 99u);
}

ZT_TEST(ipc_server, a_payload_with_a_bad_checksum_is_rejected_and_the_session_goes_on) {
  Rig rig;
  Client client(*rig.server);
  Envelope bad;
  bad.protocol_major = kProtocolMajor;
  bad.kind = static_cast<std::uint32_t>(MessageKind::Command);
  bad.schema_revision = kSchemaRevision;
  bad.sequence = 2;
  bad.payload = encode_command(ping_command(5));
  Bytes body = encode_envelope(bad);
  body.back() ^= 0x40;  // the payload is the envelope's last field
  Bytes frame(4 + body.size());
  frame[0] = static_cast<std::uint8_t>(body.size());
  std::copy(body.begin(), body.end(), frame.begin() + 4);
  client.control.stream().put_raw(frame);
  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::PayloadCrcMismatch));

  ZT_REQUIRE_OK(client.send_command(ping_command(6)));
  ZT_CHECK(count_named(client.read_until("pong"), "pong") == 1u);
}

ZT_TEST(ipc_server, a_frame_over_the_limit_is_rejected_and_the_control_session_ends) {
  ServerOptions options;
  options.limits.max_frame_bytes = 4096;
  Rig rig(zt::rig::engine_config(), std::move(options));
  Client client(*rig.server);
  client.control.stream().put_raw(Bytes{0x10, 0x27, 0x00, 0x00});  // 10000 bytes announced
  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::FrameTooLarge));
  ZT_CHECK(client.control.receive().outcome == Received::Outcome::Closed);
  ZT_CHECK(eventually([&] { return rig.server->session_count(Role::Control) == 0; }));
}

ZT_TEST(ipc_server, a_command_this_core_does_not_implement_is_rejected_by_name) {
  Rig rig;
  Client client(*rig.server);
  for (const std::uint32_t field : {6u}) {
    ZT_REQUIRE_OK(client.send_command(unimplemented_command(field)));
    Received got = client.control.receive();
    ZT_REQUIRE(is_kind(got, MessageKind::Reject));
    ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::CapabilityMissing));
    ZT_CHECK(contains(reject_of(got).detail, command_name(field)));
  }
  ZT_REQUIRE_OK(client.send_command(ping_command(1)));  // and the session lives
  ZT_CHECK_EQ(count_named(client.read_until("pong"), "pong"), 1u);
}

ZT_TEST(ipc_server, a_command_frame_with_no_command_in_it_is_rejected) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.control.send(MessageKind::Command, Bytes{}));
  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SchemaUnknown));
}

ZT_TEST(ipc_server, a_frame_of_the_wrong_kind_on_the_control_channel_is_rejected) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.control.send(MessageKind::Event, Bytes{}));
  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SchemaUnknown));
}

ZT_TEST(ipc_server, the_events_channel_is_one_way_and_a_frame_sent_up_it_is_rejected) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.events.send(MessageKind::Command, encode_command(ping_command(1))));
  Received got = client.events.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::SchemaUnknown));
  ZT_CHECK(contains(reject_of(got).detail, "core -> gateway"));
  // Events still flow on it afterwards.
  ZT_REQUIRE_OK(client.send_command(ping_command(7)));
  ZT_CHECK_EQ(count_named(client.read_until("pong"), "pong"), 1u);
}

// ------------------------------------------------------------------------------------ ping and settings

ZT_TEST(ipc_server, a_ping_is_answered_with_a_pong_on_the_events_channel_and_not_on_the_control_channel) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(ping_command(4242)));
  const std::vector<Event> events = client.read_until("pong");
  ZT_REQUIRE(events.size() == 1);
  const auto* generic = std::get_if<GenericEvent>(&events.front().body);
  ZT_REQUIRE(generic != nullptr);
  const json::Value body = zt::rig::event_json(events.front());
  const json::Value* nonce = body.find("nonce");
  ZT_REQUIRE(nonce != nullptr && nonce->is_number());
  ZT_CHECK_EQ(nonce->as_number().u64, 4242u);
  const json::Value* busy = body.find("busy");
  ZT_REQUIRE(busy != nullptr && busy->is_bool());
  ZT_CHECK(!busy->as_bool());
  // Silence on the control channel is the acknowledgement.
  ZT_CHECK(client.control.receive(100ms).outcome == Received::Outcome::TimedOut);
}

ZT_TEST(ipc_server, event_frames_carry_the_job_and_count_up_from_the_hello_ok) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 2, 3)), "job-1"));
  std::uint64_t last = 1;  // the HELLO_OK was frame 1 on this channel
  for (int i = 0; i < 6; ++i) {
    Received got = client.events.receive();
    ZT_REQUIRE(is_kind(got, MessageKind::Event));
    ZT_CHECK_EQ(got.envelope.sequence, last + 1);
    last = got.envelope.sequence;
    ZT_CHECK_EQ(got.envelope.job_id, std::string("job-1"));
    ZT_CHECK_EQ(got.envelope.capability_epoch, 1u);
  }
}

ZT_TEST(ipc_server, settings_the_core_does_not_run_are_rejected_and_the_one_it_does_is_queued) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(settings_command(3)));
  Received got = client.control.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Reject));
  ZT_CHECK_EQ(reject_of(got).code, code_of(RejectCode::CapabilityMissing));
  ZT_CHECK(contains(reject_of(got).detail, "not a profile"));

  ZT_REQUIRE_OK(client.send_command(settings_command(0, "sage")));
  Received attention = client.control.receive();
  ZT_REQUIRE(is_kind(attention, MessageKind::Reject));
  ZT_CHECK(contains(reject_of(attention).detail, "attention"));

  ZT_REQUIRE_OK(client.send_command(settings_command(4)));
  const std::vector<Event> events = client.read_until("settings_queued");
  ZT_REQUIRE(!events.empty());
  const json::Value body = zt::rig::event_json(events.back());
  const json::Value* profile = zt::rig::at_path(body, {"settings", "memory_profile"});
  ZT_REQUIRE(profile != nullptr && profile->is_number());
  ZT_CHECK_EQ(profile->as_number().u64, 4u);
  ZT_CHECK_EQ(zt::rig::string_at(body, {"applied_at"}), std::string("next job start"));
}

// The resident bank's budget (SettingsCmd field 3) is queued as it arrived, alone or with the profile, and the acknowledgement says what is queued.
ZT_TEST(ipc_server, a_resident_bank_budget_is_queued_and_acknowledged_with_the_settings) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(settings_command(0, {}, 10500)));
  const std::vector<Event> alone = client.read_until("settings_queued");
  ZT_REQUIRE(!alone.empty());
  const json::Value first = zt::rig::event_json(alone.back());
  const json::Value* budget = zt::rig::at_path(first, {"settings", "resident_budget_mb"});
  ZT_REQUIRE(budget != nullptr && budget->is_number());
  ZT_CHECK_EQ(budget->as_number().u64, 10500u);
  ZT_CHECK(zt::rig::at_path(first, {"settings", "memory_profile"}) == nullptr);  // not asked for, not reported

  ZT_REQUIRE_OK(client.send_command(settings_command(4)));
  const std::vector<Event> both = client.read_until("settings_queued");
  ZT_REQUIRE(!both.empty());
  const json::Value second = zt::rig::event_json(both.back());
  const json::Value* profile = zt::rig::at_path(second, {"settings", "memory_profile"});
  ZT_REQUIRE(profile != nullptr && profile->is_number());
  ZT_CHECK_EQ(profile->as_number().u64, 4u);
  const json::Value* kept = zt::rig::at_path(second, {"settings", "resident_budget_mb"});
  ZT_REQUIRE(kept != nullptr && kept->is_number());
  ZT_CHECK_EQ(kept->as_number().u64, 10500u);  // the profile did not take the budget with it

  // a refused request does not touch what is queued
  ZT_REQUIRE_OK(client.send_command(settings_command(3, {}, 2048)));
  Received refused = client.control.receive();
  ZT_REQUIRE(is_kind(refused, MessageKind::Reject));
  ZT_CHECK(contains(reject_of(refused).detail, "not a profile"));
}

// ---------------------------------------------------------------------------------------------- generate

ZT_TEST(ipc_server, a_generate_streams_its_events_in_order_with_their_typed_fields) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 3, 7)), "bringup"));
  const std::vector<Event> events = client.read_until("job_released", "bringup");
  ZT_CHECK_EQ(names_of(events), (std::vector<std::string>{"job_started", "step_progress", "vram", "step_progress", "step_progress", "job_completed",
                                                          "job_released"}));
  std::uint32_t step = 0;
  for (const Event& e : events) {
    ZT_CHECK_EQ(e.job_id, std::string("bringup"));
    ZT_CHECK_EQ(e.mode, std::string("native"));
    ZT_CHECK(e.ts_unix_ns != 0);
    if (e.name != "step_progress") continue;
    const auto* progress = std::get_if<StepProgress>(&e.body);
    ZT_REQUIRE(progress != nullptr);
    ZT_CHECK_EQ(progress->step, ++step);
    ZT_CHECK_EQ(progress->total_steps, 3u);
    ZT_REQUIRE(progress->vram_shared_mb.has_value());  // a zero must reach the wire as a zero, not vanish
    ZT_CHECK_NEAR(*progress->vram_shared_mb, 0.0, 0.0);
  }
  ZT_CHECK_EQ(step, 3u);
  const auto completed = std::find_if(events.begin(), events.end(), [](const Event& e) { return e.name == "job_completed"; });
  ZT_REQUIRE(completed != events.end());
  const json::Value done = zt::rig::event_json(*completed);
  ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "workload"}), std::string("protocol_conformance"));
  ZT_CHECK_EQ(zt::rig::string_at(done, {"result", "qualification"}), std::string("build_verified"));
  ZT_CHECK(!rig.server->engine().busy());
}

ZT_TEST(ipc_server, a_new_generate_right_after_job_released_finds_the_engine_free) {
  Rig rig;
  Client client(*rig.server);
  for (int i = 0; i < 25; ++i) {
    const std::string id = "job-" + std::to_string(i);
    ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 1, i)), id));
    const std::vector<Event> events = client.read_until("job_released", id);
    if (count_named(events, "job_completed") != 1u || count_named(events, "job_rejected") != 0u) {
      zt::record_failure(__FILE__, __LINE__, "job " + id + " did not complete: " + (names_of(events).empty() ? "no events" : names_of(events).back()));
      break;
    }
  }
}

ZT_TEST(ipc_server, an_unknown_model_is_refused_as_events_and_the_session_stays_clean) {
  Rig rig;
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("wan-2.2", 2, 1)), "nope"));
  const std::vector<Event> events = client.read_until("job_released", "nope");
  ZT_CHECK_EQ(names_of(events), (std::vector<std::string>{"job_rejected", "job_released"}));
  // Not a protocol error, so the control channel got nothing and still works.
  ZT_CHECK(client.control.receive(100ms).outcome == Received::Outcome::TimedOut);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 1, 1)), "next"));
  ZT_CHECK_EQ(count_named(client.read_until("job_released", "next"), "job_completed"), 1u);
}

ZT_TEST(ipc_server, a_cancel_ends_the_running_job_with_its_acknowledgement_first) {
  Rig rig(zt::rig::engine_config(30ms));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 500, 1)), "long"));
  ZT_REQUIRE(!client.read_until("step_progress", "long").empty());
  ZT_REQUIRE_OK(client.send_command(cancel_command("long", "test"), "long"));
  const std::vector<Event> events = client.read_until("job_released", "long");
  const std::vector<std::string> names = names_of(events);
  const auto position = [&](const std::string& name) { return std::find(names.begin(), names.end(), name) - names.begin(); };
  ZT_CHECK(position("cancel_ack") < position("job_cancelled"));
  ZT_CHECK(position("job_cancelled") < position("job_released"));
  ZT_CHECK_EQ(count_named(events, "job_completed"), 0u);
  ZT_CHECK(eventually([&] { return !rig.server->engine().busy(); }));
}

ZT_TEST(ipc_server, a_control_session_that_goes_away_takes_its_job_with_it) {
  Rig rig(zt::rig::engine_config(30ms));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 500, 1)), "orphan"));
  ZT_REQUIRE(!client.read_until("step_progress", "orphan").empty());
  ZT_CHECK(rig.server->engine().busy());
  client.control.close();
  ZT_CHECK(eventually([&] { return !rig.server->engine().busy(); }));
  // Its events had nowhere to go, and that was counted instead of hidden.
  ZT_CHECK(eventually([&] { return rig.server->counters().events_unrouted > 0; }));
}

ZT_TEST(ipc_server, an_events_channel_that_goes_away_does_not_stop_the_job) {
  Rig rig(zt::rig::engine_config(10ms));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 12, 1)), "unwatched"));
  ZT_REQUIRE(!client.read_until("step_progress", "unwatched").empty());
  client.events.close();
  ZT_CHECK(eventually([&] { return !rig.server->engine().busy(); }));
  ZT_CHECK(eventually([&] { return rig.server->session_count(Role::Events) == 0; }));
  ZT_CHECK(rig.server->counters().events_unrouted > 0);
  // The control channel is still a session, and a new events channel from the same process picks up again.
  Peer again(*rig.server, Role::Events, 100);
  ZT_REQUIRE(is_kind(say_hello(again, make_hello()), MessageKind::HelloOk));
  ZT_REQUIRE_OK(client.send_command(ping_command(5)));
  Received got = again.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Event));
  Result<Event> pong = decode_event(got.envelope.payload);
  ZT_REQUIRE_OK(pong);
  ZT_CHECK_EQ(pong->name, std::string("pong"));
}

// ---------------------------------------------------------------------------------------------- pairing

ZT_TEST(ipc_server, two_clients_in_one_process_each_see_only_their_own_job) {
  Rig rig;
  Client a(*rig.server, 100);
  Client b(*rig.server, 100);  // the same process id: the gateway opening a second client
  ZT_REQUIRE_OK(a.send_command(generate_command(zt::rig::generate_spec("mock", 2, 1)), "from-a"));
  const std::vector<Event> a_events = a.read_until("job_released", "from-a");
  ZT_REQUIRE_OK(b.send_command(generate_command(zt::rig::generate_spec("mock", 2, 2)), "from-b"));
  const std::vector<Event> b_events = b.read_until("job_released", "from-b");

  for (const Event& e : a_events) ZT_CHECK_EQ(e.job_id, std::string("from-a"));
  for (const Event& e : b_events) ZT_CHECK_EQ(e.job_id, std::string("from-b"));
  ZT_CHECK_EQ(count_named(a_events, "job_completed"), 1u);
  ZT_CHECK_EQ(count_named(b_events, "job_completed"), 1u);
  // Nothing of the other's is queued behind: the next event on each channel is its own pong.
  ZT_REQUIRE_OK(a.send_command(ping_command(1)));
  ZT_REQUIRE_OK(b.send_command(ping_command(2)));
  const std::vector<Event> pa = a.read_until("pong");
  const std::vector<Event> pb = b.read_until("pong");
  ZT_REQUIRE(pa.size() == 1 && pb.size() == 1);
  ZT_CHECK_EQ(zt::rig::event_json(pa.front()).find("nonce")->as_number().u64, 1u);
  ZT_CHECK_EQ(zt::rig::event_json(pb.front()).find("nonce")->as_number().u64, 2u);
}

ZT_TEST(ipc_server, a_second_clients_refused_job_is_reported_on_its_own_channel_only) {
  Rig rig(zt::rig::engine_config(30ms));
  Client a(*rig.server, 100);
  Client b(*rig.server, 100);
  ZT_REQUIRE_OK(a.send_command(generate_command(zt::rig::generate_spec("mock", 500, 1)), "runs"));
  ZT_REQUIRE(!a.read_until("step_progress", "runs").empty());
  ZT_REQUIRE_OK(b.send_command(generate_command(zt::rig::generate_spec("mock", 1, 1)), "refused"));
  const std::vector<Event> b_events = b.read_until("job_released", "refused");
  ZT_CHECK_EQ(names_of(b_events), (std::vector<std::string>{"job_rejected", "job_released"}));
  // a's channel holds only a's job: progress, never b's refusal.
  ZT_REQUIRE_OK(a.send_command(cancel_command("runs")));
  const std::vector<Event> a_events = a.read_until("job_released", "runs");
  for (const Event& e : a_events) ZT_CHECK_EQ(e.job_id, std::string("runs"));
}

ZT_TEST(ipc_server, an_events_channel_from_another_process_is_not_paired_and_its_events_are_counted_as_unrouted) {
  Rig rig;
  Peer control(*rig.server, Role::Control, 100);
  Peer events(*rig.server, Role::Events, 200);  // another process
  ZT_REQUIRE(is_kind(say_hello(control, make_hello()), MessageKind::HelloOk));
  ZT_REQUIRE(is_kind(say_hello(events, make_hello()), MessageKind::HelloOk));
  FrameHeader header;
  header.job_id = "j";
  ZT_REQUIRE_OK(control.send(MessageKind::Command, encode_command(generate_command(zt::rig::generate_spec("mock", 1, 1))), header));
  ZT_CHECK(eventually([&] { return rig.server->counters().events_unrouted >= 3; }));
  ZT_CHECK(events.receive(100ms).outcome == Received::Outcome::TimedOut);
  ZT_CHECK(eventually([&] { return !rig.server->engine().busy(); }));
}

ZT_TEST(ipc_server, the_events_channel_may_come_first) {
  Rig rig;
  Peer events(*rig.server, Role::Events, 100);
  ZT_REQUIRE(is_kind(say_hello(events, make_hello()), MessageKind::HelloOk));
  Peer control(*rig.server, Role::Control, 100);
  ZT_REQUIRE(is_kind(say_hello(control, make_hello()), MessageKind::HelloOk));
  ZT_REQUIRE_OK(control.send(MessageKind::Command, encode_command(ping_command(77))));
  Received got = events.receive();
  ZT_REQUIRE(is_kind(got, MessageKind::Event));
  Result<Event> pong = decode_event(got.envelope.payload);
  ZT_REQUIRE_OK(pong);
  ZT_CHECK_EQ(pong->name, std::string("pong"));
}

// ------------------------------------------------------------------------------------------- shutdown

ZT_TEST(ipc_server, shutdown_cancels_the_job_says_the_worker_stopped_and_raises_the_flag) {
  Rig rig(zt::rig::engine_config(30ms));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 500, 1)), "long"));
  ZT_REQUIRE(!client.read_until("step_progress", "long").empty());
  ZT_CHECK(!rig.server->shutdown_requested());
  ZT_REQUIRE_OK(client.send_command(shutdown_command()));
  const std::vector<Event> events = client.read_until("worker_stopped");
  const std::vector<std::string> names = names_of(events);
  const auto position = [&](const std::string& name) { return std::find(names.begin(), names.end(), name) - names.begin(); };
  ZT_CHECK(position("job_cancelled") < position("job_released"));
  ZT_CHECK(position("job_released") < position("worker_stopped"));
  ZT_CHECK(rig.server->wait_for_shutdown(kLong));
  ZT_CHECK(rig.server->shutdown_requested());
  ZT_CHECK(!rig.server->engine().busy());
}

ZT_TEST(ipc_server, stop_lets_queued_events_reach_the_client_and_then_closes_every_stream) {
  auto rig = std::make_unique<Rig>();
  Client client(*rig->server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 3, 1)), "last"));
  ZT_REQUIRE(!client.read_until("job_started", "last").empty());
  rig->server->stop();  // the job is cancelled or finished; either way its release is owed to the client
  std::vector<Event> rest;
  for (;;) {
    Received got = client.events.receive(kLong);
    if (!is_kind(got, MessageKind::Event)) {
      ZT_CHECK(got.outcome == Received::Outcome::Closed);
      break;
    }
    Result<Event> e = decode_event(got.envelope.payload);
    ZT_REQUIRE_OK(e);
    rest.push_back(std::move(e).value());
  }
  ZT_REQUIRE(!rest.empty());
  ZT_CHECK_EQ(rest.back().name, std::string("job_released"));
  ZT_CHECK(client.control.receive().outcome == Received::Outcome::Closed);
  ZT_CHECK_EQ(rig->server->session_count(Role::Control), 0u);
  ZT_CHECK_EQ(rig->server->session_count(Role::Events), 0u);
  rig->server->stop();  // and again: nothing happens
}

// A job that is still stepping when stop() is called ends its cancel at its next step boundary, which is later than a control
// session's poll. The sessions must stay up until that job's last events have been handed to the wire: a control session that has
// already left takes the routing of its job's events with it, and the client would see its job end in silence. The job here takes
// 120 ms to answer its cancel (a step that cannot be stopped half way) against a poll of 20 ms.
ZT_TEST(ipc_server, stop_hands_the_cancellation_and_release_of_a_job_still_stepping_to_the_client) {
  EngineConfig config = zt::rig::engine_config(150ms);
  config.cancel_delay = 120ms;
  Rig rig(std::move(config));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 200, 1)), "stepping"));
  ZT_REQUIRE(!client.read_until("step_progress", "stepping").empty());
  ZT_CHECK(rig.server->engine().busy());

  rig.server->stop();
  ZT_CHECK(!rig.server->engine().busy());

  std::vector<Event> rest;
  for (;;) {
    Received got = client.events.receive(kLong);
    if (!is_kind(got, MessageKind::Event)) {
      ZT_CHECK(got.outcome == Received::Outcome::Closed);
      break;
    }
    Result<Event> e = decode_event(got.envelope.payload);
    ZT_REQUIRE_OK(e);
    rest.push_back(std::move(e).value());
  }
  ZT_CHECK_EQ(count_named(rest, "job_cancelled"), 1u);
  ZT_REQUIRE(!rest.empty());
  ZT_CHECK_EQ(rest.back().name, std::string("job_released"));
  ZT_CHECK_EQ(rig.server->counters().events_unrouted, 0u);
  ZT_CHECK(client.control.receive().outcome == Received::Outcome::Closed);
}

// The sessions stay up while stop() waits for the running job, so a request that arrives in that window is answered, and the answer is
// a refusal: nothing may start behind the cancellation.
ZT_TEST(ipc_server, a_job_asked_for_while_the_server_is_stopping_is_refused_not_started) {
  EngineConfig config = zt::rig::engine_config(150ms);
  config.cancel_delay = 600ms;
  Rig rig(std::move(config));
  Client client(*rig.server);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 200, 1)), "first"));
  ZT_REQUIRE(!client.read_until("step_progress", "first").empty());

  std::thread stopper([&rig] { rig.server->stop(); });
  ZT_REQUIRE(eventually([&rig] { return rig.server->engine().closed(); }));
  ZT_CHECK(rig.server->engine().busy());  // the first job has not answered its cancel yet: stop() is still waiting for it
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 1, 1)), "late"));
  const std::vector<Event> late = client.read_until("job_released", "late");
  stopper.join();

  std::vector<Event> rest;
  for (;;) {
    Received got = client.events.receive(kLong);
    if (!is_kind(got, MessageKind::Event)) break;
    Result<Event> e = decode_event(got.envelope.payload);
    ZT_REQUIRE_OK(e);
    rest.push_back(std::move(e).value());
  }
  std::vector<Event> all = late;
  all.insert(all.end(), rest.begin(), rest.end());
  std::vector<std::string> late_names;
  for (const Event& e : all) {
    if (e.job_id == "late") late_names.push_back(e.name);
  }
  ZT_CHECK_EQ(late_names, (std::vector<std::string>{"job_rejected", "job_released"}));
  ZT_CHECK_EQ(count_named(all, "job_started"), 0u);  // the first job's job_started was read before; nothing else started
  ZT_CHECK_EQ(count_named(all, "job_cancelled"), 1u);
  ZT_REQUIRE(!all.empty());
  ZT_CHECK_EQ(all.back().name, std::string("job_released"));
  ZT_CHECK_EQ(all.back().job_id, std::string("first"));
}

ZT_TEST(ipc_server, a_stream_offered_after_stop_is_closed_without_a_session) {
  Rig rig;
  rig.server->stop();
  Peer late(*rig.server, Role::Control, 100);
  ZT_CHECK(late.receive().outcome == Received::Outcome::Closed);
  ZT_CHECK_EQ(rig.server->session_count(Role::Control), 0u);
}

// ------------------------------------------------------------------------------------- slow and noisy

ZT_TEST(ipc_server, a_slow_reader_loses_progress_updates_and_never_a_lifecycle_event) {
  ServerOptions options;
  options.event_queue_limit = 6;
  options.limits.send_timeout = 60000ms;  // the stall below is what is being tested, not a fault to give up on
  Rig rig(zt::rig::engine_config(), std::move(options));
  Client client(*rig.server, 100, {}, /*events_lane=*/2048);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 300, 1)), "busy"));

  // The reader reads nothing until the whole job has run. Its lane holds a dozen frames and the queue behind it
  // six, against some six hundred events: the job must not wait for it, so what does not fit is the telemetry.
  ZT_REQUIRE(eventually([&] { return rig.server->counters().events_published > 0; }));  // the job has begun
  ZT_REQUIRE(eventually([&] { return !rig.server->engine().busy(); }));                 // and now it has ended

  std::vector<Event> events;
  for (;;) {
    Received got = client.events.receive(kLong);
    if (!is_kind(got, MessageKind::Event)) break;
    Result<Event> e = decode_event(got.envelope.payload);
    ZT_REQUIRE_OK(e);
    events.push_back(std::move(e).value());
    if (events.back().name == "job_released") break;
  }
  ZT_REQUIRE(!events.empty());
  ZT_CHECK_EQ(events.front().name, std::string("job_started"));
  ZT_CHECK_EQ(events.back().name, std::string("job_released"));
  ZT_CHECK_EQ(count_named(events, "job_completed"), 1u);
  ZT_CHECK(count_named(events, "step_progress") < 300u);
  ZT_CHECK(rig.server->counters().events_dropped > 0);
  ZT_CHECK_EQ(rig.server->counters().channels_overflowed, 0u);
  // What did arrive is still in the order it was made.
  std::uint32_t last_step = 0;
  for (const Event& e : events) {
    if (const auto* p = std::get_if<StepProgress>(&e.body)) {
      ZT_CHECK(p->step > last_step);
      last_step = p->step;
    }
  }
}

ZT_TEST(ipc_server, a_reader_that_stops_reading_is_disconnected_and_the_job_still_ends) {
  ServerOptions options;
  options.limits.send_timeout = 150ms;
  options.event_queue_limit = 8;
  Rig rig(zt::rig::engine_config(), std::move(options));
  Client client(*rig.server, 100, {}, /*events_lane=*/512);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 50, 1)), "stalled"));
  // The client never reads the events channel. The server gives up on it (which can only happen once the job has
  // produced more than the lane holds), and the job is not held hostage.
  ZT_CHECK(eventually([&] { return rig.server->session_count(Role::Events) == 0; }));
  ZT_CHECK(eventually([&] { return !rig.server->engine().busy(); }));
  ZT_CHECK(rig.server->counters().events_published >= 3);
}

ZT_TEST(ipc_server, many_clients_pinging_at_once_each_get_their_own_answers) {
  Rig rig;
  constexpr int kClients = 4;
  constexpr int kPings = 60;
  std::atomic<int> wrong{0};
  std::atomic<int> answered{0};
  std::vector<std::thread> threads;
  for (int c = 0; c < kClients; ++c) {
    threads.emplace_back([&, c] {
      try {
        Client client(*rig.server, static_cast<std::uint64_t>(1000 + c));
        for (int i = 0; i < kPings; ++i) {
          const std::uint64_t nonce = static_cast<std::uint64_t>(c) * 100000u + static_cast<std::uint64_t>(i);
          if (!client.send_command(ping_command(nonce)).ok()) {
            ++wrong;
            return;
          }
        }
        for (int i = 0; i < kPings; ++i) {
          Received got = client.events.receive(kLong);
          if (!is_kind(got, MessageKind::Event)) {
            ++wrong;
            return;
          }
          Result<Event> e = decode_event(got.envelope.payload);
          const json::Value body = e ? zt::rig::event_json(*e) : json::Value{};
          const json::Value* nonce = body.find("nonce");
          const std::uint64_t want = static_cast<std::uint64_t>(c) * 100000u + static_cast<std::uint64_t>(i);
          if (!e || e->name != "pong" || nonce == nullptr || !nonce->is_number() || nonce->as_number().u64 != want) {
            ++wrong;  // somebody else's pong, or one out of order
          } else {
            ++answered;
          }
        }
      } catch (...) {
        ++wrong;  // a failed handshake throws out of the Client; a thread must not let it escape
      }
    });
  }
  for (std::thread& t : threads) t.join();
  ZT_CHECK_EQ(wrong.load(), 0);
  ZT_CHECK_EQ(answered.load(), kClients * kPings);
}

ZT_TEST(ipc_server, garbage_on_either_channel_ends_that_session_and_nothing_else) {
  Rig rig;
  Client survivor(*rig.server, 100);
  std::mt19937_64 rng(0x5EED);
  for (int round = 0; round < 12; ++round) {
    const Role role = round % 2 == 0 ? Role::Control : Role::Events;
    Peer noisy(*rig.server, role, 300);
    Bytes noise(static_cast<std::size_t>(64 + rng() % 4096));
    for (std::uint8_t& b : noise) b = static_cast<std::uint8_t>(rng());
    noisy.stream().put_raw(noise);
    // Whatever the server answers or does, it ends the session within a bounded time.
    for (int i = 0; i < 200; ++i) {
      Received got = noisy.receive(50ms);
      if (got.outcome == Received::Outcome::Closed || got.outcome == Received::Outcome::Failed) break;
      if (got.outcome == Received::Outcome::TimedOut) {
        noisy.close();
        break;
      }
    }
  }
  // The well-behaved client was not disturbed.
  ZT_REQUIRE_OK(survivor.send_command(ping_command(31337)));
  ZT_CHECK_EQ(count_named(survivor.read_until("pong"), "pong"), 1u);
  ZT_REQUIRE_OK(survivor.send_command(generate_command(zt::rig::generate_spec("mock", 1, 1)), "after-noise"));
  ZT_CHECK_EQ(count_named(survivor.read_until("job_released", "after-noise"), "job_completed"), 1u);
}

ZT_TEST(ipc_server, a_client_that_connects_and_vanishes_leaves_no_session_behind) {
  Rig rig;
  for (int i = 0; i < 20; ++i) {
    Peer a(*rig.server, Role::Control, 100);
    Peer b(*rig.server, Role::Events, 100);
    if (i % 2 == 0) (void)say_hello(a, make_hello());
    a.close();
    b.close();
  }
  ZT_CHECK(eventually([&] { return rig.server->session_count(Role::Control) == 0 && rig.server->session_count(Role::Events) == 0; }));
}

ZT_TEST(ipc_server, upscale_refuses_unsupported_mode_and_missing_input_cleanly) {
  Rig rig;
  Client client(*rig.server);

  UpscaleSpec image2x;
  image2x.mode = "image2x";
  image2x.scale = 2.0;
  Command c1;
  c1.body = image2x;
  ZT_REQUIRE_OK(client.send_command(std::move(c1), "up-img2x"));
  const std::vector<Event> e1 = client.read_until("job_released", "up-img2x");
  ZT_CHECK_EQ(names_of(e1), (std::vector<std::string>{"job_rejected", "job_released"}));

  UpscaleSpec empty_fast4x;
  empty_fast4x.mode = "fast4x";
  empty_fast4x.scale = 4.0;
  Command c2;
  c2.body = empty_fast4x;
  ZT_REQUIRE_OK(client.send_command(std::move(c2), "up-empty"));
  const std::vector<Event> e2 = client.read_until("job_released", "up-empty");
  ZT_CHECK_EQ(names_of(e2), (std::vector<std::string>{"job_rejected", "job_released"}));

  ZT_CHECK(client.control.receive(100ms).outcome == Received::Outcome::TimedOut);
  ZT_REQUIRE_OK(client.send_command(ping_command(99)));
  ZT_CHECK_EQ(count_named(client.read_until("pong"), "pong"), 1u);
}
