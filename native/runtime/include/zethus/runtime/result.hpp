// Error and result types for host code.
//
// Host code does not throw across API boundaries: a function that can fail returns Result<T> (or
// Status for no value), and the failure carries a stable error code and a message that names the
// thing that went wrong. Exceptions are reserved for programming errors and allocation failure, and
// the plugin boundary (kit/adapter.hpp) catches those before they reach C.
#pragma once

#include <cassert>
#include <string>
#include <utility>
#include <variant>

namespace zethus {

enum class Errc : int {
  Ok = 0,
  InvalidArgument = 1,  // a caller-supplied value is malformed or inconsistent
  Unsupported = 2,      // well formed, but not something this build does
  OutOfMemory = 3,
  Device = 4,           // a vendor runtime or library reported a failure
  Version = 5,
  InvalidHandle = 6,
  Cancelled = 7,
  Internal = 8,         // a defect in this code
  NotFound = 9,
  Io = 10,              // the operating system refused or failed an I/O operation
  Corrupt = 11,         // hostile, truncated or malformed input (file formats)
  LimitExceeded = 12,   // a configured bound was hit before the input could be accepted
};

const char* errc_name(Errc code) noexcept;

struct Error {
  Errc code{Errc::Internal};
  std::string message;
  std::string vendor_api;  // the vendor entry point that failed, when there is one
  long long vendor_code{0};
};

inline Error make_error(Errc code, std::string message) {
  Error e;
  e.code = code;
  e.message = std::move(message);
  return e;
}

template <class T>
class [[nodiscard]] Result {
 public:
  // The parameter is not called `value`: for a function-pointer T (every dlsym result) GCC 13's -Wshadow reads
  // it as shadowing the value() accessor, and the build treats warnings as errors.
  Result(T payload) : state_(std::in_place_index<0>, std::move(payload)) {}  // NOLINT: implicit by design
  Result(Error error) : state_(std::in_place_index<1>, std::move(error)) {}  // NOLINT: implicit by design

  bool ok() const noexcept { return state_.index() == 0; }
  explicit operator bool() const noexcept { return ok(); }

  T& value() & {
    assert(ok());
    return std::get<0>(state_);
  }
  const T& value() const& {
    assert(ok());
    return std::get<0>(state_);
  }
  T&& value() && {
    assert(ok());
    return std::get<0>(std::move(state_));
  }
  T* operator->() { return &value(); }
  const T* operator->() const { return &value(); }
  T& operator*() & { return value(); }
  const T& operator*() const& { return value(); }

  const Error& error() const {
    assert(!ok());
    return std::get<1>(state_);
  }
  Error take_error() && {
    assert(!ok());
    return std::get<1>(std::move(state_));
  }

 private:
  std::variant<T, Error> state_;
};

template <>
class [[nodiscard]] Result<void> {
 public:
  Result() = default;
  Result(Error error) : error_(std::move(error)), ok_(false) {}  // NOLINT: implicit by design

  bool ok() const noexcept { return ok_; }
  explicit operator bool() const noexcept { return ok_; }
  const Error& error() const {
    assert(!ok_);
    return error_;
  }
  Error take_error() && {
    assert(!ok_);
    return std::move(error_);
  }

 private:
  Error error_{};
  bool ok_{true};
};

using Status = Result<void>;

}  // namespace zethus
