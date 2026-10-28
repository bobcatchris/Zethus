#include "zethus/core/ipc/channel.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "zethus/core/ipc/wire.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

namespace {

constexpr std::size_t kReadAhead = 64 * 1024;
constexpr std::size_t kBodyChunk = 256 * 1024;

std::uint64_t steady_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::uint32_t load_le32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

void store_le32(std::uint8_t* p, std::uint32_t v) noexcept {
  p[0] = static_cast<std::uint8_t>(v);
  p[1] = static_cast<std::uint8_t>(v >> 8);
  p[2] = static_cast<std::uint8_t>(v >> 16);
  p[3] = static_cast<std::uint8_t>(v >> 24);
}

std::string io_text(const IoResult& io) {
  switch (io.status) {
    case IoStatus::Timeout: return "timed out";
    case IoStatus::Closed: return "the stream is closed";
    case IoStatus::Failed: return io.detail.empty() ? "the transport failed" : io.detail;
    case IoStatus::Ok: break;
  }
  return "ok";
}

}  // namespace

Channel::Channel(ByteStream& stream, ChannelLimits limits) : stream_(stream), limits_(limits), rbuf_(kReadAhead) {}

// ------------------------------------------------------------------------------------------------ receive

Channel::ReadOutcome Channel::read_exact(std::uint8_t* dst, std::size_t count, std::chrono::milliseconds first,
                                         std::chrono::milliseconds rest) {
  ReadOutcome out;
  std::size_t got = 0;
  while (got < count) {
    if (rpos_ == rend_) {
      rpos_ = rend_ = 0;
      const IoResult io = stream_.read_some(std::span<std::uint8_t>(rbuf_), got == 0 ? first : rest);
      if (io.status != IoStatus::Ok || io.bytes == 0) {
        out.status = io.status == IoStatus::Ok ? IoStatus::Failed : io.status;
        out.got = got;
        out.detail = io.status == IoStatus::Ok ? "the transport returned no data" : io_text(io);
        return out;
      }
      rend_ = io.bytes;
    }
    const std::size_t take = std::min(rend_ - rpos_, count - got);
    std::memcpy(dst + got, rbuf_.data() + rpos_, take);
    rpos_ += take;
    got += take;
  }
  out.ok = true;
  out.got = got;
  return out;
}

Received Channel::refuse(RejectCode code, std::string detail, std::uint64_t offending, bool fatal) {
  Received out;
  ++refusal_streak_;
  if (!fatal && refusal_streak_ > limits_.max_consecutive_refusals) {
    out.outcome = Received::Outcome::Failed;
    out.detail = strf("%u frames in a row were refused", refusal_streak_ - 1);
    return out;
  }
  out.outcome = Received::Outcome::Refused;
  out.fatal = fatal;
  out.reject.code = static_cast<std::uint32_t>(code);
  out.reject.detail = std::move(detail);
  out.reject.offending_sequence = offending;
  return out;
}

Received Channel::receive(std::chrono::milliseconds first_byte_timeout) {
  Received out;

  std::array<std::uint8_t, 4> prefix{};
  const ReadOutcome header = read_exact(prefix.data(), prefix.size(), first_byte_timeout, limits_.frame_timeout);
  if (!header.ok) {
    if (header.got == 0 && header.status == IoStatus::Timeout) {
      out.outcome = Received::Outcome::TimedOut;
    } else if (header.got == 0 && header.status == IoStatus::Closed) {
      out.outcome = Received::Outcome::Closed;
      out.detail = "the peer closed the channel";
    } else {
      out.outcome = Received::Outcome::Failed;
      out.detail = "a frame header was cut short: " + header.detail;
    }
    return out;
  }

  // The length is judged before anything is allocated for it.
  const std::uint32_t length = load_le32(prefix.data());
  if (length > limits_.max_frame_bytes) {
    return refuse(RejectCode::FrameTooLarge,
                  strf("frame of %u bytes exceeds the %u byte limit", length, limits_.max_frame_bytes), 0, true);
  }

  // The body grows as bytes arrive, so a peer that announces a large frame and sends nothing holds no memory.
  std::vector<std::uint8_t> body;
  std::size_t remaining = length;
  while (remaining > 0) {
    const std::size_t chunk = std::min(remaining, kBodyChunk);
    const std::size_t at = body.size();
    body.resize(at + chunk);
    const ReadOutcome part = read_exact(body.data() + at, chunk, limits_.frame_timeout, limits_.frame_timeout);
    if (!part.ok) {
      out.outcome = Received::Outcome::Failed;
      out.detail = strf("a frame of %u bytes was cut short after %zu: %s", length, at + part.got, part.detail.c_str());
      return out;
    }
    remaining -= chunk;
  }

  Result<Envelope> decoded = decode_envelope(body);
  if (!decoded) {
    return refuse(RejectCode::SchemaUnknown, "the envelope does not decode: " + decoded.error().message, 0, false);
  }
  Envelope env = std::move(decoded).value();

  if (env.protocol_major != kProtocolMajor) {
    return refuse(RejectCode::ProtocolMajorMismatch,
                  strf("protocol major %u, this core speaks %u", env.protocol_major, kProtocolMajor), env.sequence, true);
  }
  if (env.payload_length != env.payload.size()) {
    return refuse(RejectCode::FrameTooLarge,
                  strf("envelope payload_length %u does not match the %zu bytes carried", env.payload_length,
                       env.payload.size()),
                  env.sequence, false);
  }
  const std::uint32_t crc = wire::crc32(env.payload);
  if (env.payload_crc32 != crc) {
    return refuse(RejectCode::PayloadCrcMismatch,
                  strf("payload crc mismatch: header %#x, actual %#x", env.payload_crc32, crc), env.sequence, false);
  }
  if (env.sequence <= last_in_) {
    return refuse(RejectCode::SequenceReplayed,
                  strf("sequence %llu replays %llu", static_cast<unsigned long long>(env.sequence),
                       static_cast<unsigned long long>(last_in_)),
                  env.sequence, false);
  }

  last_in_ = env.sequence;
  refusal_streak_ = 0;
  out.outcome = Received::Outcome::Frame;
  out.envelope = std::move(env);
  return out;
}

// --------------------------------------------------------------------------------------------------- send

void Channel::set_capability_epoch(std::uint32_t epoch) noexcept {
  const std::lock_guard<std::mutex> lock(send_mutex_);
  epoch_ = epoch;
}

bool Channel::send_broken() const {
  const std::lock_guard<std::mutex> lock(send_mutex_);
  return send_broken_;
}

Status Channel::send(MessageKind kind, std::span<const std::uint8_t> payload, const FrameHeader& header) {
  const std::lock_guard<std::mutex> lock(send_mutex_);
  if (send_broken_) {
    return make_error(Errc::Io, "the channel cannot carry another frame: " + broken_reason_);
  }

  Envelope env;
  env.protocol_major = kProtocolMajor;
  env.protocol_minor = kProtocolMinor;
  env.kind = static_cast<std::uint32_t>(kind);
  env.schema_revision = kSchemaRevision;
  env.request_id = header.request_id;
  env.job_id = header.job_id;
  env.sequence = next_out_++;
  env.monotonic_ns = steady_ns();
  env.capability_epoch = epoch_;
  env.trace_id = header.trace_id;
  env.parent_span_id = header.parent_span_id;
  env.payload.assign(payload.begin(), payload.end());
  const std::vector<std::uint8_t> body = encode_envelope(env);

  if (body.size() > limits_.max_frame_bytes) {
    return make_error(Errc::LimitExceeded, strf("a frame of %zu bytes exceeds the %u byte limit", body.size(),
                                                limits_.max_frame_bytes));
  }

  std::vector<std::uint8_t> frame(4 + body.size());
  store_le32(frame.data(), static_cast<std::uint32_t>(body.size()));
  std::memcpy(frame.data() + 4, body.data(), body.size());

  const IoResult io = stream_.write_all(frame, limits_.send_timeout);
  if (io.status != IoStatus::Ok) {
    send_broken_ = true;
    broken_reason_ = io_text(io);
    return make_error(Errc::Io, "sending a frame failed: " + broken_reason_);
  }
  return {};
}

Status Channel::send_reject(RejectCode code, std::string_view detail, std::uint64_t offending_sequence) {
  Reject reject;
  reject.code = static_cast<std::uint32_t>(code);
  reject.detail = std::string(detail.substr(0, 512));
  reject.offending_sequence = offending_sequence;
  return send(MessageKind::Reject, encode_reject(reject));
}

}  // namespace zethus::ipc
