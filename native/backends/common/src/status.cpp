#include "zethus/backend/status.hpp"

#include <cstring>
#include <string>

namespace zethus::backend {

zethus_status to_abi_status(Errc code) noexcept {
  switch (code) {
    case Errc::Ok: return ZETHUS_OK;
    case Errc::InvalidArgument: return ZETHUS_ERROR_INVALID_ARGUMENT;
    case Errc::Unsupported: return ZETHUS_ERROR_UNSUPPORTED;
    case Errc::OutOfMemory: return ZETHUS_ERROR_OUT_OF_MEMORY;
    case Errc::Device: return ZETHUS_ERROR_DEVICE;
    case Errc::Version: return ZETHUS_ERROR_VERSION;
    case Errc::InvalidHandle: return ZETHUS_ERROR_INVALID_HANDLE;
    case Errc::Cancelled: return ZETHUS_ERROR_CANCELLED;
    case Errc::Internal: return ZETHUS_ERROR_INTERNAL;
    case Errc::NotFound: return ZETHUS_ERROR_NOT_FOUND;
    // File-format and OS codes have no business in a device plugin; if one leaks out it is the
    // caller's input that was bad (Corrupt, LimitExceeded) or a defect on our side (Io).
    case Errc::Corrupt:
    case Errc::LimitExceeded: return ZETHUS_ERROR_INVALID_ARGUMENT;
    case Errc::Io: return ZETHUS_ERROR_INTERNAL;
  }
  return ZETHUS_ERROR_INTERNAL;
}

Errc from_abi_status(zethus_status status) noexcept {
  switch (status) {
    case ZETHUS_OK: return Errc::Ok;
    case ZETHUS_ERROR_INVALID_ARGUMENT: return Errc::InvalidArgument;
    case ZETHUS_ERROR_UNSUPPORTED: return Errc::Unsupported;
    case ZETHUS_ERROR_OUT_OF_MEMORY: return Errc::OutOfMemory;
    case ZETHUS_ERROR_DEVICE: return Errc::Device;
    case ZETHUS_ERROR_VERSION: return Errc::Version;
    case ZETHUS_ERROR_INVALID_HANDLE: return Errc::InvalidHandle;
    case ZETHUS_ERROR_CANCELLED: return Errc::Cancelled;
    case ZETHUS_ERROR_INTERNAL: return Errc::Internal;
    case ZETHUS_ERROR_NOT_FOUND: return Errc::NotFound;
    default: return Errc::Internal;  // a status this host does not know is a plugin defect
  }
}

const char* abi_status_name(zethus_status status) noexcept {
  switch (status) {
    case ZETHUS_OK: return "ZETHUS_OK";
    case ZETHUS_ERROR_INVALID_ARGUMENT: return "ZETHUS_ERROR_INVALID_ARGUMENT";
    case ZETHUS_ERROR_UNSUPPORTED: return "ZETHUS_ERROR_UNSUPPORTED";
    case ZETHUS_ERROR_OUT_OF_MEMORY: return "ZETHUS_ERROR_OUT_OF_MEMORY";
    case ZETHUS_ERROR_DEVICE: return "ZETHUS_ERROR_DEVICE";
    case ZETHUS_ERROR_VERSION: return "ZETHUS_ERROR_VERSION";
    case ZETHUS_ERROR_INVALID_HANDLE: return "ZETHUS_ERROR_INVALID_HANDLE";
    case ZETHUS_ERROR_CANCELLED: return "ZETHUS_ERROR_CANCELLED";
    case ZETHUS_ERROR_INTERNAL: return "ZETHUS_ERROR_INTERNAL";
    case ZETHUS_ERROR_NOT_FOUND: return "ZETHUS_ERROR_NOT_FOUND";
    default: return "ZETHUS_ERROR_UNKNOWN";
  }
}

void copy_text(char* dst, std::size_t capacity, std::string_view text) noexcept {
  if (dst == nullptr || capacity == 0) return;
  std::size_t n = text.size() < capacity - 1 ? text.size() : capacity - 1;
  // Do not end the copy inside a UTF-8 sequence: back up over continuation bytes and the lead byte
  // they belong to when the cut would split it.
  if (n < text.size()) {
    std::size_t cut = n;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0u) == 0x80u) --cut;
    n = cut;
  }
  if (n > 0) std::memcpy(dst, text.data(), n);
  dst[n] = '\0';
}

bool error_record_usable(const zethus_error* err) noexcept {
  return err != nullptr && err->struct_size >= sizeof(zethus_error);
}

zethus_status report(zethus_error* err, const Error& error) noexcept {
  const zethus_status status = to_abi_status(error.code);
  if (error_record_usable(err)) {
    err->status = status;
    err->vendor_code = static_cast<std::int64_t>(error.vendor_code);
    copy_text(err->vendor_api, error.vendor_api);
    copy_text(err->message, error.message);
  }
  return status;
}

zethus_status report_fixed(zethus_error* err, Errc code, const char* message, const char* detail) noexcept {
  const zethus_status status = to_abi_status(code);
  if (error_record_usable(err)) {
    err->status = status;
    err->vendor_code = 0;
    err->vendor_api[0] = '\0';
    copy_text(err->message, message != nullptr ? std::string_view(message) : std::string_view());
    if (detail != nullptr) {
      const std::size_t used = std::strlen(err->message);
      copy_text(err->message + used, sizeof(err->message) - used, detail);
    }
  }
  return status;
}

}  // namespace zethus::backend
