// Named pipes on Windows. See pipe.hpp for the choices made here and the reasons for them.
#include <windows.h>

#include <sddl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "zethus/core/ipc/pipe.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

namespace {

using Clock = std::chrono::steady_clock;

constexpr DWORD kPipeBuffer = 64 * 1024;
constexpr std::size_t kMaxIo = 1u << 20;  // one ReadFile / WriteFile moves at most this much

// The time left until `deadline` as a Win32 wait: never INFINITE unless the wait is unbounded.
DWORD wait_millis(bool bounded, Clock::time_point deadline) {
  if (!bounded) return INFINITE;
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
  if (left.count() <= 0) return 0;
  return static_cast<DWORD>(std::min<long long>(left.count(), 0x7fffffffLL));
}

bool is_end_of_stream(DWORD error) {
  return error == ERROR_BROKEN_PIPE || error == ERROR_PIPE_NOT_CONNECTED || error == ERROR_NO_DATA ||
         error == ERROR_HANDLE_EOF || error == ERROR_BAD_PIPE;
}

std::string os_text(const char* call, DWORD error) { return std::string(call) + ": " + os_error_text(error); }

// ----------------------------------------------------------------------------------------- the stream

// One end of a connected pipe. read_some and write_all may run at the same time on different threads (they
// use separate OVERLAPPED records and events); two reads, or two writes, take turns. cancel() ends the stream
// from any thread: it wakes the waiters, waits for them to leave, and closes the handle, which is how the peer
// learns the stream is over after it has read what was written.
class WinPipeStream final : public ByteStream {
 public:
  WinPipeStream(HANDLE pipe, std::uint64_t peer_pid) : pipe_(pipe), peer_pid_(peer_pid) {
    read_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    write_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    cancel_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (read_event_ == nullptr || write_event_ == nullptr || cancel_event_ == nullptr) broken_ = true;
  }

  ~WinPipeStream() override {
    cancel();
    for (HANDLE h : {read_event_, write_event_, cancel_event_}) {
      if (h != nullptr) CloseHandle(h);
    }
  }

  WinPipeStream(const WinPipeStream&) = delete;
  WinPipeStream& operator=(const WinPipeStream&) = delete;

  IoResult read_some(std::span<std::uint8_t> dst, std::chrono::milliseconds timeout) override {
    if (dst.empty()) return {IoStatus::Failed, 0, "read_some needs room for at least one byte"};
    std::shared_lock<std::shared_mutex> alive(io_mutex_);
    if (closing_.load() || pipe_ == INVALID_HANDLE_VALUE) return {IoStatus::Closed, 0, "the stream is closed"};
    if (broken_) return {IoStatus::Failed, 0, "an event object could not be created"};
    std::lock_guard<std::mutex> turn(read_mutex_);
    const bool bounded = timeout.count() >= 0;
    const Clock::time_point deadline = bounded ? Clock::now() + timeout : Clock::time_point{};

    for (;;) {
      OVERLAPPED overlapped{};
      overlapped.hEvent = read_event_;
      ResetEvent(read_event_);
      const DWORD want = static_cast<DWORD>(std::min(dst.size(), kMaxIo));
      DWORD got = 0;
      BOOL ok = ReadFile(pipe_, dst.data(), want, &got, &overlapped);
      DWORD error = ok ? ERROR_SUCCESS : GetLastError();
      bool aborted_by_us = false;
      bool timed_out = false;
      if (!ok && error == ERROR_IO_PENDING) {
        const HANDLE waits[2] = {read_event_, cancel_event_};
        const DWORD woke = WaitForMultipleObjects(2, waits, FALSE, wait_millis(bounded, deadline));
        if (woke == WAIT_OBJECT_0) {
          ok = GetOverlappedResult(pipe_, &overlapped, &got, FALSE);
        } else {
          // Timed out or cancelled: abandon the read, but keep what it delivered if it finished in the meantime.
          CancelIoEx(pipe_, &overlapped);
          ok = GetOverlappedResult(pipe_, &overlapped, &got, TRUE);
          aborted_by_us = true;
          timed_out = woke == WAIT_TIMEOUT;
        }
        error = ok ? ERROR_SUCCESS : GetLastError();
      }
      if ((ok || error == ERROR_MORE_DATA) && got > 0) return {IoStatus::Ok, static_cast<std::size_t>(got), {}};
      if (aborted_by_us && (error == ERROR_OPERATION_ABORTED || ok)) {
        return timed_out && !closing_.load() ? IoResult{IoStatus::Timeout, 0, {}} : IoResult{IoStatus::Closed, 0, "the stream was cancelled"};
      }
      if (ok || error == ERROR_MORE_DATA) {
        // A read that moved no bytes and failed no way: ask again, within the time that is left.
        if (bounded && Clock::now() >= deadline) return {IoStatus::Timeout, 0, {}};
        continue;
      }
      if (is_end_of_stream(error)) return {IoStatus::Closed, 0, "the peer closed the pipe"};
      if (error == ERROR_OPERATION_ABORTED && closing_.load()) return {IoStatus::Closed, 0, "the stream was cancelled"};
      return {IoStatus::Failed, 0, os_text("ReadFile", error)};
    }
  }

  IoResult write_all(std::span<const std::uint8_t> src, std::chrono::milliseconds timeout) override {
    std::shared_lock<std::shared_mutex> alive(io_mutex_);
    if (closing_.load() || pipe_ == INVALID_HANDLE_VALUE) return {IoStatus::Closed, 0, "the stream is closed"};
    if (broken_) return {IoStatus::Failed, 0, "an event object could not be created"};
    std::lock_guard<std::mutex> turn(write_mutex_);
    const bool bounded = timeout.count() >= 0;
    const Clock::time_point deadline = bounded ? Clock::now() + timeout : Clock::time_point{};

    std::size_t done = 0;
    while (done < src.size()) {
      OVERLAPPED overlapped{};
      overlapped.hEvent = write_event_;
      ResetEvent(write_event_);
      const DWORD want = static_cast<DWORD>(std::min(src.size() - done, kMaxIo));
      DWORD wrote = 0;
      BOOL ok = WriteFile(pipe_, src.data() + done, want, &wrote, &overlapped);
      DWORD error = ok ? ERROR_SUCCESS : GetLastError();
      bool aborted_by_us = false;
      bool timed_out = false;
      if (!ok && error == ERROR_IO_PENDING) {
        const HANDLE waits[2] = {write_event_, cancel_event_};
        const DWORD woke = WaitForMultipleObjects(2, waits, FALSE, wait_millis(bounded, deadline));
        if (woke == WAIT_OBJECT_0) {
          ok = GetOverlappedResult(pipe_, &overlapped, &wrote, FALSE);
        } else {
          CancelIoEx(pipe_, &overlapped);
          ok = GetOverlappedResult(pipe_, &overlapped, &wrote, TRUE);
          aborted_by_us = true;
          timed_out = woke == WAIT_TIMEOUT;
        }
        error = ok ? ERROR_SUCCESS : GetLastError();
      }
      done += static_cast<std::size_t>(wrote);
      if (ok && !aborted_by_us) continue;
      if (aborted_by_us) {
        // Some of the frame may be on the wire: the caller must not send another on this stream.
        if (timed_out && !closing_.load()) return {IoStatus::Timeout, done, "the peer did not read in time"};
        return {IoStatus::Closed, done, "the stream was cancelled"};
      }
      if (is_end_of_stream(error)) return {IoStatus::Closed, done, "the peer closed the pipe"};
      return {IoStatus::Failed, done, os_text("WriteFile", error)};
    }
    return {IoStatus::Ok, done, {}};
  }

  void cancel() noexcept override {
    try {
      closing_.store(true);
      if (cancel_event_ != nullptr) SetEvent(cancel_event_);
      // The waiters wake on the event and leave; only then is the handle closed, so no thread is ever inside
      // an operation on a handle that has been closed (and possibly reused).
      std::unique_lock<std::shared_mutex> exclusive(io_mutex_);
      if (pipe_ != INVALID_HANDLE_VALUE) {
        CloseHandle(pipe_);
        pipe_ = INVALID_HANDLE_VALUE;
      }
    } catch (...) {
    }
  }

  std::uint64_t peer_process_id() const noexcept override { return peer_pid_; }

 private:
  HANDLE pipe_;
  const std::uint64_t peer_pid_;
  HANDLE read_event_{nullptr};
  HANDLE write_event_{nullptr};
  HANDLE cancel_event_{nullptr};
  bool broken_{false};
  std::atomic<bool> closing_{false};
  std::shared_mutex io_mutex_;  // shared by an operation in flight; exclusive for the close
  std::mutex read_mutex_;
  std::mutex write_mutex_;
};

// -------------------------------------------------------------------------------------- the listener

std::wstring to_wide(const std::string& utf8) { return path_from_utf8(utf8).wstring(); }

// "D:P(A;;GA;;;<user sid>)(A;;GA;;;SY)": the current user and the system, nobody else, and no inherited entries.
std::wstring access_list_text() {
  HANDLE token = nullptr;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return {};
  DWORD size = 0;
  GetTokenInformation(token, TokenUser, nullptr, 0, &size);
  std::vector<std::uint8_t> buffer(size);
  std::wstring text;
  if (size != 0 && GetTokenInformation(token, TokenUser, buffer.data(), size, &size)) {
    const TOKEN_USER* user = reinterpret_cast<const TOKEN_USER*>(buffer.data());
    LPWSTR sid_text = nullptr;
    if (ConvertSidToStringSidW(user->User.Sid, &sid_text)) {
      text = std::wstring(L"D:P(A;;GA;;;") + sid_text + L")(A;;GA;;;SY)";
      LocalFree(sid_text);
    }
  }
  CloseHandle(token);
  return text;
}

class WinListener final : public PipeListener {
 public:
  ~WinListener() override {
    stop();
    if (security_descriptor_ != nullptr) LocalFree(security_descriptor_);
    if (stop_event_ != nullptr) CloseHandle(stop_event_);
  }

  static Result<std::unique_ptr<PipeListener>> create(const std::string& name, AcceptFn on_accept) {
    auto listener = std::unique_ptr<WinListener>(new WinListener(name, std::move(on_accept)));
    if (Status s = listener->open(); !s.ok()) return std::move(s).take_error();
    listener->thread_ = std::thread([raw = listener.get()] { raw->serve(); });
    return std::unique_ptr<PipeListener>(std::move(listener));
  }

  void stop() noexcept override {
    if (stopping_.exchange(true)) {
      if (thread_.joinable() && std::this_thread::get_id() != thread_.get_id()) thread_.join();
      return;
    }
    if (stop_event_ != nullptr) SetEvent(stop_event_);
    if (thread_.joinable() && std::this_thread::get_id() != thread_.get_id()) thread_.join();
  }

  const std::string& name() const noexcept override { return name_; }

 private:
  WinListener(std::string name, AcceptFn on_accept) : name_(std::move(name)), wide_name_(to_wide(name_)), on_accept_(std::move(on_accept)) {}

  Status open() {
    stop_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (stop_event_ == nullptr) return make_error(Errc::Io, os_text("CreateEvent", GetLastError()));
    const std::wstring list = access_list_text();
    if (list.empty() || !ConvertStringSecurityDescriptorToSecurityDescriptorW(list.c_str(), SDDL_REVISION_1, &security_descriptor_, nullptr)) {
      return make_error(Errc::Io, os_text("building the pipe's access list", GetLastError()));
    }
    HANDLE first = make_instance(true);
    if (first == INVALID_HANDLE_VALUE) {
      const DWORD error = GetLastError();
      std::string message = os_text("CreateNamedPipe", error);
      if (error == ERROR_ACCESS_DENIED) message += " (another process already serves this pipe name: is a zethus-core already running?)";
      return make_error(Errc::Io, "cannot serve " + name_ + ": " + message);
    }
    pending_ = first;
    return {};
  }

  HANDLE make_instance(bool first) const {
    SECURITY_ATTRIBUTES attributes{};
    attributes.nLength = sizeof attributes;
    attributes.lpSecurityDescriptor = security_descriptor_;
    attributes.bInheritHandle = FALSE;
    const DWORD open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0);
    const DWORD pipe_mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;
    return CreateNamedPipeW(wide_name_.c_str(), open_mode, pipe_mode, PIPE_UNLIMITED_INSTANCES, kPipeBuffer, kPipeBuffer, 0, &attributes);
  }

  // Waits up to `ms` for the stop request. True when it came.
  bool stop_requested_within(DWORD ms) const { return WaitForSingleObject(stop_event_, ms) == WAIT_OBJECT_0; }

  void serve() {
    HANDLE connect_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (connect_event == nullptr) return;
    HANDLE instance = pending_;
    pending_ = INVALID_HANDLE_VALUE;
    while (!stopping_.load()) {
      if (instance == INVALID_HANDLE_VALUE) {
        instance = make_instance(false);
        if (instance == INVALID_HANDLE_VALUE) {
          if (stop_requested_within(200)) break;
          continue;
        }
      }
      OVERLAPPED overlapped{};
      overlapped.hEvent = connect_event;
      ResetEvent(connect_event);
      bool connected = false;
      // A client can get in, write and leave before this thread asks for it: the instance then reports
      // ERROR_PIPE_CONNECTED (it arrived first) or ERROR_NO_DATA (it arrived and has already gone). Either way
      // the connection happened and what the client wrote is still there to be read, so the stream is handed on
      // and its reader sees the data and then the end.
      const auto client_came = [](DWORD error) { return error == ERROR_PIPE_CONNECTED || error == ERROR_NO_DATA; };
      if (ConnectNamedPipe(instance, &overlapped)) {
        connected = true;
      } else {
        const DWORD error = GetLastError();
        if (client_came(error)) {
          connected = true;
        } else if (error == ERROR_IO_PENDING) {
          const HANDLE waits[2] = {connect_event, stop_event_};
          const DWORD woke = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
          DWORD ignored = 0;
          if (woke == WAIT_OBJECT_0) {
            connected = GetOverlappedResult(instance, &overlapped, &ignored, FALSE) != 0 || client_came(GetLastError());
          } else {
            CancelIoEx(instance, &overlapped);
            GetOverlappedResult(instance, &overlapped, &ignored, TRUE);
            break;
          }
        }
      }
      if (!connected) {
        CloseHandle(instance);
        instance = INVALID_HANDLE_VALUE;
        if (stop_requested_within(50)) break;
        continue;
      }
      ULONG client_pid = 0;
      if (!GetNamedPipeClientProcessId(instance, &client_pid)) client_pid = 0;
      // The next instance first, so the name is never without a free one while the session is set up.
      HANDLE next = make_instance(false);
      std::unique_ptr<WinPipeStream> stream;
      try {
        stream = std::make_unique<WinPipeStream>(instance, static_cast<std::uint64_t>(client_pid));
      } catch (...) {
        // No memory for the stream object: this connection is dropped (closing the connected instance is how its client sees the end) and the next instance, already made, serves the name.
        CloseHandle(instance);
        instance = next;
        continue;
      }
      instance = next;
      try {
        on_accept_(std::move(stream));
      } catch (...) {
        // The accept function failed: that one connection ends (a stream it did not take is destroyed on the way out, which closes the instance) and the loop goes on with the next instance.
      }
    }
    if (instance != INVALID_HANDLE_VALUE) CloseHandle(instance);
    CloseHandle(connect_event);
  }

  const std::string name_;
  const std::wstring wide_name_;
  AcceptFn on_accept_;
  PSECURITY_DESCRIPTOR security_descriptor_{nullptr};
  HANDLE stop_event_{nullptr};
  HANDLE pending_{INVALID_HANDLE_VALUE};
  std::atomic<bool> stopping_{false};
  std::thread thread_;
};

}  // namespace

// ----------------------------------------------------------------------------------------------- API

bool pipes_supported() noexcept { return true; }

Result<PipeNames> pipe_names(std::string_view base) {
  if (base.empty() || base.size() > 96) return make_error(Errc::InvalidArgument, "a pipe base name is 1 to 96 characters");
  for (char c : base) {
    const bool allowed = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    if (!allowed) return make_error(Errc::InvalidArgument, "a pipe base name uses letters, digits, '.', '_' and '-' only");
  }
  const std::string prefix = std::string(R"(\\.\pipe\)") + std::string(base);
  return PipeNames{prefix + "-control", prefix + "-events"};
}

Result<std::unique_ptr<PipeListener>> PipeListener::start(const std::string& pipe_name, AcceptFn on_accept) {
  if (!on_accept) return make_error(Errc::InvalidArgument, "a listener needs an accept function");
  return WinListener::create(pipe_name, std::move(on_accept));
}

Result<std::unique_ptr<ByteStream>> connect_pipe(const std::string& pipe_name, std::chrono::milliseconds timeout) {
  const std::wstring wide = to_wide(pipe_name);
  const Clock::time_point deadline = Clock::now() + timeout;
  DWORD last_error = ERROR_FILE_NOT_FOUND;
  // A name nobody serves yet is reported as 2 (file not found) or, since Windows 11 24H2, sometimes as 3 (path not
  // found); both mean "not there yet" and the gateway's transport treats them alike.
  const auto absent = [](DWORD e) { return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND; };
  for (;;) {
    HANDLE pipe = CreateFileW(wide.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (pipe != INVALID_HANDLE_VALUE) {
      DWORD mode = PIPE_READMODE_BYTE;
      SetNamedPipeHandleState(pipe, &mode, nullptr, nullptr);
      return std::unique_ptr<ByteStream>(std::make_unique<WinPipeStream>(pipe, std::uint64_t{0}));
    }
    last_error = GetLastError();
    if (last_error != ERROR_PIPE_BUSY && !absent(last_error)) break;
    if (Clock::now() >= deadline) break;
    if (last_error == ERROR_PIPE_BUSY) {
      const DWORD left = wait_millis(true, deadline);
      WaitNamedPipeW(wide.c_str(), std::max<DWORD>(1, std::min<DWORD>(left, 250)));
    } else {
      Sleep(20);
    }
  }
  const Errc code = absent(last_error) ? Errc::NotFound : Errc::Io;
  return make_error(code, "cannot connect to " + pipe_name + ": " + os_error_text(last_error));
}

}  // namespace zethus::ipc
