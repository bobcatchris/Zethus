// The framed channel: what it sends, and every rule it applies to what arrives. All against in-memory
// streams, so the same test runs on every platform and under every sanitizer.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "memory_stream.hpp"
#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ipc/wire.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr auto kLong = 10000ms;  // a wait that only a defect would run out

Bytes text_bytes(std::string_view text) { return Bytes(text.begin(), text.end()); }

// The 4-byte little-endian length and then the body, as the channel writes it.
Bytes framed(const Bytes& body) {
  Bytes out(4 + body.size());
  const std::uint32_t n = static_cast<std::uint32_t>(body.size());
  out[0] = static_cast<std::uint8_t>(n);
  out[1] = static_cast<std::uint8_t>(n >> 8);
  out[2] = static_cast<std::uint8_t>(n >> 16);
  out[3] = static_cast<std::uint8_t>(n >> 24);
  for (std::size_t i = 0; i < body.size(); ++i) out[4 + i] = body[i];
  return out;
}

Envelope envelope_with(std::uint64_t sequence, const Bytes& payload, MessageKind kind = MessageKind::Command) {
  Envelope e;
  e.protocol_major = kProtocolMajor;
  e.protocol_minor = kProtocolMinor;
  e.kind = static_cast<std::uint32_t>(kind);
  e.schema_revision = kSchemaRevision;
  e.sequence = sequence;
  e.payload = payload;
  return e;
}

Bytes valid_frame(std::uint64_t sequence, const Bytes& payload) { return framed(encode_envelope(envelope_with(sequence, payload))); }

void put(zt::MemoryStream& end, const Bytes& bytes) { end.put_raw(bytes); }

struct Pair {
  zt::MemoryPair streams;
  Channel sender;
  Channel receiver;
  explicit Pair(ChannelLimits limits = {}, std::size_t capacity = 0)
      : streams(zt::memory_stream_pair(capacity)), sender(*streams.a, limits), receiver(*streams.b, limits) {}
};

}  // namespace

ZT_TEST(ipc_channel, frames_arrive_in_order_with_what_the_sender_set) {
  Pair p;
  p.sender.set_capability_epoch(7);
  FrameHeader header;
  header.job_id = "job-1";
  header.request_id = "req-1";
  header.trace_id = "trace-1";
  header.parent_span_id = "span-1";
  ZT_REQUIRE_OK(p.sender.send(MessageKind::Command, text_bytes("abc"), header));
  ZT_REQUIRE_OK(p.sender.send(MessageKind::Hello, text_bytes("second")));

  Received first = p.receiver.receive(kLong);
  ZT_REQUIRE(first.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(first.envelope.sequence, 1u);
  ZT_CHECK_EQ(first.envelope.kind, static_cast<std::uint32_t>(MessageKind::Command));
  ZT_CHECK_EQ(first.envelope.protocol_major, kProtocolMajor);
  ZT_CHECK_EQ(first.envelope.protocol_minor, kProtocolMinor);
  ZT_CHECK_EQ(first.envelope.schema_revision, kSchemaRevision);
  ZT_CHECK_EQ(first.envelope.capability_epoch, 7u);
  ZT_CHECK_EQ(first.envelope.job_id, std::string("job-1"));
  ZT_CHECK_EQ(first.envelope.request_id, std::string("req-1"));
  ZT_CHECK_EQ(first.envelope.trace_id, std::string("trace-1"));
  ZT_CHECK_EQ(first.envelope.parent_span_id, std::string("span-1"));
  ZT_CHECK(first.envelope.payload == text_bytes("abc"));
  ZT_CHECK(first.envelope.monotonic_ns != 0);

  Received second = p.receiver.receive(kLong);
  ZT_REQUIRE(second.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(second.envelope.sequence, 2u);
  ZT_CHECK_EQ(second.envelope.kind, static_cast<std::uint32_t>(MessageKind::Hello));
  ZT_CHECK(second.envelope.payload == text_bytes("second"));
  ZT_CHECK_EQ(p.receiver.last_inbound_sequence(), 2u);
}

ZT_TEST(ipc_channel, an_empty_payload_is_a_frame_too) {
  Pair p;
  ZT_REQUIRE_OK(p.sender.send(MessageKind::Command, {}));
  Received got = p.receiver.receive(kLong);
  ZT_REQUIRE(got.outcome == Received::Outcome::Frame);
  ZT_CHECK(got.envelope.payload.empty());
}

ZT_TEST(ipc_channel, a_frame_that_begins_in_one_read_and_ends_in_another_is_put_together) {
  Pair p;
  const Bytes whole = valid_frame(1, text_bytes("split across two writes"));
  put(*p.streams.a, Bytes(whole.begin(), whole.begin() + 7));
  std::thread late([&] {
    std::this_thread::sleep_for(50ms);
    put(*p.streams.a, Bytes(whole.begin() + 7, whole.end()));
  });
  Received got = p.receiver.receive(kLong);
  late.join();
  ZT_REQUIRE(got.outcome == Received::Outcome::Frame);
  ZT_CHECK(got.envelope.payload == text_bytes("split across two writes"));
}

ZT_TEST(ipc_channel, a_length_above_the_limit_is_refused_before_its_body_is_read) {
  ChannelLimits limits;
  limits.max_frame_bytes = 1024;
  Pair p(limits);
  // The prefix alone: no body follows, and the refusal must not wait for one.
  put(*p.streams.a, Bytes{0xD0, 0x07, 0x00, 0x00});  // 2000
  const auto begun = std::chrono::steady_clock::now();
  Received got = p.receiver.receive(kLong);
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 5s);
  ZT_REQUIRE(got.outcome == Received::Outcome::Refused);
  ZT_CHECK(got.fatal);
  ZT_CHECK_EQ(got.reject.code, static_cast<std::uint32_t>(RejectCode::FrameTooLarge));
}

ZT_TEST(ipc_channel, a_frame_the_sender_could_not_decode_is_refused_and_the_stream_stays_aligned) {
  Pair p;
  put(*p.streams.a, framed(Bytes(10, 0xFF)));  // a varint that never ends
  Received refused = p.receiver.receive(kLong);
  ZT_REQUIRE(refused.outcome == Received::Outcome::Refused);
  ZT_CHECK(!refused.fatal);
  ZT_CHECK_EQ(refused.reject.code, static_cast<std::uint32_t>(RejectCode::SchemaUnknown));

  ZT_REQUIRE_OK(p.sender.send(MessageKind::Command, text_bytes("after")));
  Received next = p.receiver.receive(kLong);
  ZT_REQUIRE(next.outcome == Received::Outcome::Frame);
  ZT_CHECK(next.envelope.payload == text_bytes("after"));
}

ZT_TEST(ipc_channel, a_foreign_protocol_major_is_refused_and_ends_the_session) {
  Pair p;
  Envelope e = envelope_with(4, text_bytes("x"));
  e.protocol_major = 2;
  put(*p.streams.a, framed(encode_envelope(e)));
  Received got = p.receiver.receive(kLong);
  ZT_REQUIRE(got.outcome == Received::Outcome::Refused);
  ZT_CHECK(got.fatal);
  ZT_CHECK_EQ(got.reject.code, static_cast<std::uint32_t>(RejectCode::ProtocolMajorMismatch));
  ZT_CHECK_EQ(got.reject.offending_sequence, 4u);
}

ZT_TEST(ipc_channel, a_payload_with_the_wrong_checksum_is_refused_and_the_next_frame_is_still_read) {
  Pair p;
  Bytes body = encode_envelope(envelope_with(1, text_bytes("payload")));
  body.back() ^= 0x01;  // the payload is the envelope's last field
  put(*p.streams.a, framed(body));
  Received refused = p.receiver.receive(kLong);
  ZT_REQUIRE(refused.outcome == Received::Outcome::Refused);
  ZT_CHECK(!refused.fatal);
  ZT_CHECK_EQ(refused.reject.code, static_cast<std::uint32_t>(RejectCode::PayloadCrcMismatch));
  ZT_CHECK_EQ(refused.reject.offending_sequence, 1u);

  put(*p.streams.a, valid_frame(2, text_bytes("fine")));
  Received next = p.receiver.receive(kLong);
  ZT_REQUIRE(next.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(next.envelope.sequence, 2u);
}

ZT_TEST(ipc_channel, a_payload_length_that_lies_is_refused) {
  Pair p;
  const Bytes payload = text_bytes("12345");
  wire::Writer w;
  w.put_uint(1, kProtocolMajor)
      .put_uint(2, kProtocolMinor)
      .put_uint(3, static_cast<std::uint32_t>(MessageKind::Command))
      .put_uint(4, kSchemaRevision)
      .put_uint(7, 1)
      .put_uint(10, 99)  // says 99 bytes; five follow
      .put_uint(11, wire::crc32(payload))
      .put_bytes(14, payload);
  put(*p.streams.a, framed(std::move(w).take()));
  Received got = p.receiver.receive(kLong);
  ZT_REQUIRE(got.outcome == Received::Outcome::Refused);
  ZT_CHECK(!got.fatal);
  ZT_CHECK_EQ(got.reject.code, static_cast<std::uint32_t>(RejectCode::FrameTooLarge));
}

ZT_TEST(ipc_channel, a_sequence_that_does_not_increase_is_refused) {
  Pair p;
  put(*p.streams.a, valid_frame(5, text_bytes("a")));
  put(*p.streams.a, valid_frame(5, text_bytes("replay")));
  put(*p.streams.a, valid_frame(3, text_bytes("older")));
  put(*p.streams.a, valid_frame(6, text_bytes("b")));

  Received first = p.receiver.receive(kLong);
  ZT_REQUIRE(first.outcome == Received::Outcome::Frame);
  Received replay = p.receiver.receive(kLong);
  ZT_REQUIRE(replay.outcome == Received::Outcome::Refused);
  ZT_CHECK(!replay.fatal);
  ZT_CHECK_EQ(replay.reject.code, static_cast<std::uint32_t>(RejectCode::SequenceReplayed));
  ZT_CHECK_EQ(replay.reject.offending_sequence, 5u);
  Received older = p.receiver.receive(kLong);
  ZT_REQUIRE(older.outcome == Received::Outcome::Refused);
  ZT_CHECK_EQ(older.reject.offending_sequence, 3u);
  Received last = p.receiver.receive(kLong);
  ZT_REQUIRE(last.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(last.envelope.sequence, 6u);
}

ZT_TEST(ipc_channel, a_run_of_refused_frames_in_a_row_ends_the_session) {
  ChannelLimits limits;
  limits.max_consecutive_refusals = 3;
  Pair p(limits);
  for (int i = 0; i < 6; ++i) put(*p.streams.a, framed(Bytes(10, 0xFF)));
  for (int i = 0; i < 3; ++i) {
    Received got = p.receiver.receive(kLong);
    ZT_REQUIRE(got.outcome == Received::Outcome::Refused);
  }
  Received fourth = p.receiver.receive(kLong);
  ZT_CHECK(fourth.outcome == Received::Outcome::Failed);
  ZT_CHECK(fourth.detail.find("3 frames in a row") != std::string::npos);
}

ZT_TEST(ipc_channel, one_good_frame_resets_the_count_of_refusals) {
  ChannelLimits limits;
  limits.max_consecutive_refusals = 2;
  Pair p(limits);
  for (int round = 0; round < 4; ++round) {
    put(*p.streams.a, framed(Bytes(10, 0xFF)));
    put(*p.streams.a, framed(Bytes(10, 0xFF)));
    put(*p.streams.a, valid_frame(static_cast<std::uint64_t>(round) + 1, text_bytes("ok")));
  }
  int frames = 0;
  int refusals = 0;
  for (int i = 0; i < 12; ++i) {
    Received got = p.receiver.receive(kLong);
    ZT_REQUIRE(got.outcome == Received::Outcome::Frame || got.outcome == Received::Outcome::Refused);
    (got.outcome == Received::Outcome::Frame ? frames : refusals) += 1;
  }
  ZT_CHECK_EQ(frames, 4);
  ZT_CHECK_EQ(refusals, 8);
}

ZT_TEST(ipc_channel, a_clean_close_is_closed_and_a_close_inside_a_frame_is_a_failure) {
  {
    Pair p;
    ZT_REQUIRE_OK(p.sender.send(MessageKind::Command, text_bytes("last")));
    p.streams.a->close_writing();
    Received frame = p.receiver.receive(kLong);
    ZT_REQUIRE(frame.outcome == Received::Outcome::Frame);
    Received end = p.receiver.receive(kLong);
    ZT_CHECK(end.outcome == Received::Outcome::Closed);
  }
  {
    Pair p;
    Bytes cut = valid_frame(1, text_bytes("a body that never finishes"));
    cut.resize(cut.size() - 5);
    put(*p.streams.a, cut);
    p.streams.a->close_writing();
    Received got = p.receiver.receive(kLong);
    ZT_CHECK(got.outcome == Received::Outcome::Failed);
    ZT_CHECK(got.detail.find("cut short") != std::string::npos);
  }
  {
    Pair p;
    put(*p.streams.a, Bytes{0x10, 0x00});  // half of a length prefix
    p.streams.a->close_writing();
    Received got = p.receiver.receive(kLong);
    ZT_CHECK(got.outcome == Received::Outcome::Failed);
    ZT_CHECK(got.detail.find("header was cut short") != std::string::npos);
  }
}

ZT_TEST(ipc_channel, a_peer_that_stalls_inside_a_frame_is_given_up_on) {
  ChannelLimits limits;
  limits.frame_timeout = 80ms;
  Pair p(limits);
  Bytes cut = valid_frame(1, text_bytes("announced but not delivered"));
  cut.resize(10);
  put(*p.streams.a, cut);
  const auto begun = std::chrono::steady_clock::now();
  Received got = p.receiver.receive(kLong);
  ZT_CHECK(got.outcome == Received::Outcome::Failed);
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 5s);
}

ZT_TEST(ipc_channel, a_wait_with_no_byte_times_out) {
  Pair p;
  Received got = p.receiver.receive(40ms);
  ZT_CHECK(got.outcome == Received::Outcome::TimedOut);
}

ZT_TEST(ipc_channel, cancelling_the_stream_wakes_a_receive_that_waits_without_limit) {
  Pair p;
  std::atomic<bool> returned{false};
  Received got;
  std::thread waiter([&] {
    got = p.receiver.receive(-1ms);
    returned.store(true);
  });
  std::this_thread::sleep_for(60ms);
  ZT_CHECK(!returned.load());
  p.streams.b->cancel();
  waiter.join();
  ZT_CHECK(got.outcome == Received::Outcome::Closed);
}

ZT_TEST(ipc_channel, a_send_that_cannot_finish_breaks_the_channel_for_good) {
  ChannelLimits limits;
  limits.send_timeout = 60ms;
  Pair p(limits, 64);  // the reader never reads and the lane holds 64 bytes
  const Bytes big(2000, 0x5A);
  Status first = p.sender.send(MessageKind::Command, big);
  ZT_CHECK_ERR(first, Errc::Io);
  ZT_CHECK(p.sender.send_broken());
  Status second = p.sender.send(MessageKind::Command, text_bytes("small"));
  ZT_CHECK_ERR_MSG(second, Errc::Io, "cannot carry another frame");
}

ZT_TEST(ipc_channel, a_frame_over_the_limit_is_not_sent_and_does_not_break_the_channel) {
  ChannelLimits limits;
  limits.max_frame_bytes = 64;
  Pair p(limits);
  Status big = p.sender.send(MessageKind::Command, Bytes(200, 1));
  ZT_CHECK_ERR(big, Errc::LimitExceeded);
  ZT_CHECK(!p.sender.send_broken());
  ZT_REQUIRE_OK(p.sender.send(MessageKind::Command, text_bytes("small")));
  Received got = p.receiver.receive(kLong);
  ZT_REQUIRE(got.outcome == Received::Outcome::Frame);
  ZT_CHECK(got.envelope.payload == text_bytes("small"));
}

ZT_TEST(ipc_channel, a_send_on_a_cancelled_stream_fails_and_says_why) {
  Pair p;
  p.streams.b->cancel();  // the peer is gone
  Status s = p.sender.send(MessageKind::Command, text_bytes("x"));
  ZT_CHECK_ERR(s, Errc::Io);
  ZT_CHECK(p.sender.send_broken());
}

ZT_TEST(ipc_channel, concurrent_senders_write_whole_frames_in_sequence_order) {
  Pair p;
  constexpr int kThreads = 4;
  constexpr int kPerThread = 100;
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&p, t] {
      const Bytes payload(static_cast<std::size_t>(t + 1) * 37, static_cast<std::uint8_t>('A' + t));
      for (int i = 0; i < kPerThread; ++i) {
        if (!p.sender.send(MessageKind::Command, payload).ok()) return;
      }
    });
  }
  std::uint64_t last = 0;
  int counts[kThreads] = {};
  bool all_intact = true;
  bool in_order = true;
  int received = 0;
  for (int i = 0; i < kThreads * kPerThread; ++i) {
    Received got = p.receiver.receive(kLong);
    if (got.outcome != Received::Outcome::Frame) break;
    ++received;
    in_order = in_order && got.envelope.sequence == last + 1;  // each frame is one the sender numbered, in order
    last = got.envelope.sequence;
    const std::size_t size = got.envelope.payload.size();
    const std::size_t t = size / 37 - 1;
    if (size == 0 || size % 37 != 0 || t >= static_cast<std::size_t>(kThreads)) {
      all_intact = false;
      continue;
    }
    for (const std::uint8_t byte : got.envelope.payload) all_intact = all_intact && byte == static_cast<std::uint8_t>('A' + t);
    ++counts[t];
  }
  for (std::thread& t : threads) t.join();
  ZT_CHECK_EQ(received, kThreads * kPerThread);
  ZT_CHECK(in_order);
  ZT_CHECK(all_intact);
  for (int t = 0; t < kThreads; ++t) ZT_CHECK_EQ(counts[t], kPerThread);
}

ZT_TEST(ipc_channel, a_reject_carries_its_code_its_text_and_the_offending_sequence) {
  Pair p;
  ZT_REQUIRE_OK(p.sender.send_reject(RejectCode::CapabilityMissing, "no such thing", 9));
  ZT_REQUIRE_OK(p.sender.send_reject(RejectCode::SchemaUnknown, std::string(2000, 'x'), 10));

  Received first = p.receiver.receive(kLong);
  ZT_REQUIRE(first.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(first.envelope.kind, static_cast<std::uint32_t>(MessageKind::Reject));
  Result<Reject> a = decode_reject(first.envelope.payload);
  ZT_REQUIRE_OK(a);
  ZT_CHECK_EQ(a->code, static_cast<std::uint32_t>(RejectCode::CapabilityMissing));
  ZT_CHECK_EQ(a->detail, std::string("no such thing"));
  ZT_CHECK_EQ(a->offending_sequence, 9u);

  Received second = p.receiver.receive(kLong);
  ZT_REQUIRE(second.outcome == Received::Outcome::Frame);
  Result<Reject> b = decode_reject(second.envelope.payload);
  ZT_REQUIRE_OK(b);
  ZT_CHECK_EQ(b->detail.size(), 512u);  // a detail is bounded
}

ZT_TEST(ipc_channel, a_large_frame_crosses_a_small_lane_in_pieces) {
  Pair p({}, 4096);
  Bytes payload(1u << 20);
  for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::uint8_t>(i * 31u + 7u);
  std::thread writer([&] { (void)p.sender.send(MessageKind::Command, payload); });
  Received got = p.receiver.receive(kLong);
  writer.join();
  ZT_REQUIRE(got.outcome == Received::Outcome::Frame);
  ZT_CHECK(got.envelope.payload == payload);
}
