// One protocol channel over one byte stream: length-prefixed envelope frames in, and out, with every rule
// of docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 4.1 applied to what arrives.
//
// A frame is a 4-byte little-endian length and then exactly one serialized Envelope. On receive the channel
// refuses, before it allocates for or acts on a frame:
//
//   - a length above the frame limit            REJECT FRAME_TOO_LARGE        the stream cannot be resynchronised
//   - an envelope that does not decode          REJECT SCHEMA_UNKNOWN         the stream stays aligned
//   - a protocol major that is not this one     REJECT PROTOCOL_MAJOR_MISMATCH  the stream is closed
//   - payload_length that is not the payload    REJECT FRAME_TOO_LARGE        the stream stays aligned
//   - a payload whose CRC-32 is not the header's  REJECT PAYLOAD_CRC_MISMATCH   the stream stays aligned
//   - a sequence that does not exceed the last  REJECT SEQUENCE_REPLAYED     the stream stays aligned
//
// A refusal of a frame on an aligned stream does not end the session: the caller answers with the REJECT and
// reads on. Sequence numbers are per sender and per channel; this side's outbound numbering starts at 1.
//
// receive() is for one reader thread. send() may be called from any thread: sequence numbers are assigned
// and frames written under one lock, so frames reach the wire in sequence order.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ipc/stream.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

struct ChannelLimits {
  std::uint32_t max_frame_bytes{64u * 1024u * 1024u};
  std::chrono::milliseconds send_timeout{5000};
  // Once the first byte of a frame has arrived, the rest has to follow within this.
  std::chrono::milliseconds frame_timeout{30000};
  // This many refused frames in a row end the session: a peer that only sends garbage is not a client.
  std::uint32_t max_consecutive_refusals{64};
};

struct Received {
  enum class Outcome {
    Frame,     // a valid envelope: `envelope`
    Refused,   // the frame broke a rule: answer with `reject`; `fatal` says the stream cannot go on
    TimedOut,  // no byte arrived within the wait
    Closed,    // the peer closed the stream at a frame boundary, or this side cancelled it
    Failed,    // the transport failed, or a frame was cut short; `detail` says how
  };
  Outcome outcome{Outcome::Closed};
  Envelope envelope;
  Reject reject;
  bool fatal{false};
  std::string detail;
};

// What a frame carries besides its payload.
struct FrameHeader {
  std::string job_id;
  std::string request_id;
  std::string trace_id;
  std::string parent_span_id;
};

class Channel {
 public:
  Channel(ByteStream& stream, ChannelLimits limits);

  // Waits up to `first_byte_timeout` (negative: without limit) for a frame to begin.
  Received receive(std::chrono::milliseconds first_byte_timeout);

  Status send(MessageKind kind, std::span<const std::uint8_t> payload, const FrameHeader& header = {});
  Status send_reject(RejectCode code, std::string_view detail, std::uint64_t offending_sequence);

  // The capability epoch stamped on every frame sent from now on.
  void set_capability_epoch(std::uint32_t epoch) noexcept;

  // True once a send failed: the channel cannot carry another frame.
  bool send_broken() const;

  std::uint64_t last_inbound_sequence() const noexcept { return last_in_; }

 private:
  struct ReadOutcome {
    bool ok{false};
    IoStatus status{IoStatus::Ok};  // when !ok
    std::size_t got{0};
    std::string detail;
  };
  ReadOutcome read_exact(std::uint8_t* dst, std::size_t count, std::chrono::milliseconds first,
                         std::chrono::milliseconds rest);
  Received refuse(RejectCode code, std::string detail, std::uint64_t offending, bool fatal);

  ByteStream& stream_;
  ChannelLimits limits_;

  // receive side: read-ahead buffer, used by the reader thread only
  std::vector<std::uint8_t> rbuf_;
  std::size_t rpos_{0};
  std::size_t rend_{0};
  std::uint64_t last_in_{0};
  std::uint32_t refusal_streak_{0};

  // send side
  mutable std::mutex send_mutex_;
  std::uint64_t next_out_{1};
  std::uint32_t epoch_{0};
  bool send_broken_{false};
  std::string broken_reason_;
};

}  // namespace zethus::ipc
