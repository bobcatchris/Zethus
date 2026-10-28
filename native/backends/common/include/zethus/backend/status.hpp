// Status plumbing for plugin entry points: Errc <-> zethus_status, bounded error records, and the
// exception barrier every C function of the ABI runs inside.
//
// Nothing here allocates on the failure path of report()/report_fixed(): an out-of-memory condition
// or a thrown exception must still produce a valid, NUL-terminated error record.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <new>
#include <string_view>
#include <utility>

#include "zethus/abi/backend.h"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

zethus_status to_abi_status(Errc code) noexcept;
Errc from_abi_status(zethus_status status) noexcept;
const char* abi_status_name(zethus_status status) noexcept;

// Copies at most capacity - 1 bytes of text and always NUL terminates. A multi-byte UTF-8 sequence is
// never cut in half: the copy stops before it.
void copy_text(char* dst, std::size_t capacity, std::string_view text) noexcept;

template <std::size_t N>
void copy_text(char (&dst)[N], std::string_view text) noexcept {
  copy_text(dst, N, text);
}

// True when the caller supplied a record this plugin can write: not null, and at least as large as the
// 1.0 layout.
bool error_record_usable(const zethus_error* err) noexcept;

// Fills the caller's record from `error` (when it can take one) and returns the matching status.
zethus_status report(zethus_error* err, const Error& error) noexcept;

// The same for a fixed text, with no allocation. Used by the exception barrier.
zethus_status report_fixed(zethus_error* err, Errc code, const char* message, const char* detail = nullptr) noexcept;

// Runs fn() -> Status and turns its outcome into a zethus_status. Nothing escapes: std::bad_alloc becomes
// ZETHUS_ERROR_OUT_OF_MEMORY, any other exception becomes ZETHUS_ERROR_INTERNAL with the exception's text.
template <class Fn>
zethus_status guarded(zethus_error* err, Fn&& fn) noexcept {
  try {
    Status status = fn();
    if (status.ok()) return ZETHUS_OK;
    return report(err, std::move(status).take_error());
  } catch (const std::bad_alloc&) {
    return report_fixed(err, Errc::OutOfMemory, "host memory allocation failed inside the backend plugin");
  } catch (const std::exception& e) {
    return report_fixed(err, Errc::Internal, "C++ exception caught at the plugin boundary: ", e.what());
  } catch (...) {
    return report_fixed(err, Errc::Internal, "unknown C++ exception caught at the plugin boundary");
  }
}

}  // namespace zethus::backend
