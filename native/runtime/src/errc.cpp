#include "zethus/runtime/result.hpp"

namespace zethus {

const char* errc_name(Errc code) noexcept {
  switch (code) {
    case Errc::Ok: return "ok";
    case Errc::InvalidArgument: return "invalid_argument";
    case Errc::Unsupported: return "unsupported";
    case Errc::OutOfMemory: return "out_of_memory";
    case Errc::Device: return "device";
    case Errc::Version: return "version";
    case Errc::InvalidHandle: return "invalid_handle";
    case Errc::Cancelled: return "cancelled";
    case Errc::Internal: return "internal";
    case Errc::NotFound: return "not_found";
    case Errc::Io: return "io";
    case Errc::Corrupt: return "corrupt";
    case Errc::LimitExceeded: return "limit_exceeded";
  }
  return "unknown";
}

}  // namespace zethus
