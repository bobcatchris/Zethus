// The transport on POSIX: two unix-domain sockets, one per channel. See pipe.hpp for the choices made here and the reasons for
// them; they are the named pipes' (ipc_pipe_win32.cpp), translated:
//
//   byte mode, duplex, every wait bounded and cut short by cancel()    poll() on the socket and on a self-pipe the stream owns
//   the first instance fails to start instead of serving half the      a lock file next to the socket (flock, held while the
//     clients                                                           listener lives) and a connect probe, so a stale socket
//                                                                       is replaced and a live server, of any implementation, never
//   the access list names the current user and the system only         the socket is mode 0600, and the peer's uid (SO_PEERCRED)
//                                                                       must be the server's own, on both ends of the connection
//   the next instance exists before the connected one is handed on     the kernel's listen backlog: a client that arrives back to
//                                                                       back waits in the queue, never finds the name missing
//   the handle is not inheritable                                      SOCK_CLOEXEC on every descriptor
//
// The names are the gateway's (backend/app/engine/ipc/protocol.py): <dir>/<base>-control.sock and <dir>/<base>-events.sock, where <dir> is
// ZETHUS_CORE_SOCK_DIR, else what Python's tempfile.gettempdir() gives the gateway (the first usable of TMPDIR, TEMP, TMP, /tmp, /var/tmp,
// /usr/tmp). A unix-domain socket path is at most 107 bytes; a longer one is refused by name at start() and connect_pipe(), not here, so that
// pipe_names() stays a pure function of its argument as on Windows.
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <system_error>
#include <thread>

#include "zethus/core/ipc/pipe.hpp"
#include "zethus/runtime/strutil.hpp"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0  // the platforms without it set SO_NOSIGPIPE on the socket instead
#endif

namespace zethus::ipc {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaxIo = 1u << 20;  // one recv / send moves at most this much
constexpr int kBacklog = 128;

std::string os_text(const char* call, int error) { return std::string(call) + ": " + std::generic_category().message(error); }

// The time left until `deadline` as a poll() wait: -1 (forever) only when the wait is unbounded; never negative otherwise.
int wait_millis(bool bounded, Clock::time_point deadline) {
  if (!bounded) return -1;
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
  if (left.count() <= 0) return 0;
  return static_cast<int>(std::min<long long>(left.count(), INT_MAX));
}

void close_fd(int& fd) noexcept {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

// A descriptor that no child process inherits.
void set_close_on_exec(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFD);
  if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

void set_non_blocking(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

int new_socket() noexcept {
#ifdef SOCK_CLOEXEC
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd >= 0) set_close_on_exec(fd);
#endif
#ifdef SO_NOSIGPIPE
  if (fd >= 0) {
    const int on = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
  }
#endif
  return fd;
}

// A pair of connected sockets, both ends non-blocking and close-on-exec: the stream's and the listener's way of being woken. A socket pair, not a
// pipe, because a write to a pipe whose reading end is closed raises SIGPIPE in the whole process, while send() with MSG_NOSIGNAL only fails.
bool make_wake_pair(int (&fds)[2]) noexcept {
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return false;
  for (int fd : fds) {
    set_close_on_exec(fd);
    set_non_blocking(fd);
  }
  return true;
}

void wake(int write_end) noexcept {
  if (write_end < 0) return;
  const char byte = 1;
  // The byte is never read: the read end stays readable, so every waiter, now and later, sees the wake.
  [[maybe_unused]] const ssize_t ignored = ::send(write_end, &byte, 1, MSG_NOSIGNAL | MSG_DONTWAIT);
}

// The user and process id of the peer of a connected socket. False where the platform cannot say.
bool peer_credentials(int fd, uid_t& uid, std::uint64_t& pid) noexcept {
#if defined(SO_PEERCRED)
  struct ucred cred {};
  socklen_t size = sizeof cred;
  if (::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size) != 0) return false;
  uid = cred.uid;
  pid = static_cast<std::uint64_t>(cred.pid);
  return true;
#elif defined(__APPLE__) || defined(__FreeBSD__)
  gid_t gid = 0;
  if (::getpeereid(fd, &uid, &gid) != 0) return false;
  pid = 0;
  return true;
#else
  (void)fd;
  (void)uid;
  (void)pid;
  return false;
#endif
}

// Fills `address` for `path`. False when the path does not fit a unix-domain socket address.
bool make_address(const std::string& path, sockaddr_un& address, socklen_t& length) noexcept {
  std::memset(&address, 0, sizeof address);
  if (path.empty() || path.size() >= sizeof address.sun_path) return false;
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
  length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + path.size() + 1);
  return true;
}

// "cannot serve <path>: <detail>": built from values captured before any call that could change errno.
Error cannot_serve(const std::string& path, const std::string& detail) { return make_error(Errc::Io, "cannot serve " + path + ": " + detail); }

Error path_too_long(const std::string& path) {
  sockaddr_un address;
  return make_error(Errc::InvalidArgument,
                    strf("the socket path '%s' is %zu bytes; a unix-domain socket path is at most %zu. Name a shorter directory with "
                         "ZETHUS_CORE_SOCK_DIR, or a shorter --pipe-base",
                         path.c_str(), path.size(), sizeof address.sun_path - 1));
}

// ----------------------------------------------------------------------------------------- the stream

// One end of a connected socket. read_some and write_all may run at the same time on different threads; two reads, or two writes, take turns.
// cancel() ends the stream from any thread: it wakes the waiters through the self-pipe, waits for them to leave, and closes the socket, which is
// how the peer learns the stream is over after it has read what was written.
class PosixStream final : public ByteStream {
 public:
  PosixStream(int fd, int wake_read, int wake_write, std::uint64_t peer_pid) : fd_(fd), wake_read_(wake_read), wake_write_(wake_write), peer_pid_(peer_pid) {
    set_non_blocking(fd_);
  }

  ~PosixStream() override { cancel(); }

  PosixStream(const PosixStream&) = delete;
  PosixStream& operator=(const PosixStream&) = delete;

  IoResult read_some(std::span<std::uint8_t> dst, std::chrono::milliseconds timeout) override {
    if (dst.empty()) return {IoStatus::Failed, 0, "read_some needs room for at least one byte"};
    std::shared_lock<std::shared_mutex> alive(io_mutex_);
    if (closing_.load() || fd_ < 0) return {IoStatus::Closed, 0, "the stream is closed"};
    std::lock_guard<std::mutex> turn(read_mutex_);
    const bool bounded = timeout.count() >= 0;
    const Clock::time_point deadline = bounded ? Clock::now() + timeout : Clock::time_point{};

    for (;;) {
      pollfd waits[2] = {{fd_, POLLIN, 0}, {wake_read_, POLLIN, 0}};
      const int ready = ::poll(waits, 2, wait_millis(bounded, deadline));
      if (ready < 0) {
        if (errno == EINTR) continue;
        return {IoStatus::Failed, 0, os_text("poll", errno)};
      }
      if (closing_.load() || (waits[1].revents & POLLIN) != 0) return {IoStatus::Closed, 0, "the stream was cancelled"};
      if (ready == 0) return {IoStatus::Timeout, 0, {}};
      const ssize_t got = ::recv(fd_, dst.data(), std::min(dst.size(), kMaxIo), MSG_DONTWAIT);
      if (got > 0) return {IoStatus::Ok, static_cast<std::size_t>(got), {}};
      if (got == 0) return {IoStatus::Closed, 0, "the peer closed the socket"};
      const int error = errno;
      if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR) {
        if (bounded && Clock::now() >= deadline) return {IoStatus::Timeout, 0, {}};
        continue;
      }
      // A peer that went away with data of ours unread in its queue ends the stream with a reset instead of a quiet end: the same end.
      if (error == ECONNRESET || error == EPIPE || error == ENOTCONN) return {IoStatus::Closed, 0, "the peer closed the socket"};
      return {IoStatus::Failed, 0, os_text("recv", error)};
    }
  }

  IoResult write_all(std::span<const std::uint8_t> src, std::chrono::milliseconds timeout) override {
    std::shared_lock<std::shared_mutex> alive(io_mutex_);
    if (closing_.load() || fd_ < 0) return {IoStatus::Closed, 0, "the stream is closed"};
    std::lock_guard<std::mutex> turn(write_mutex_);
    const bool bounded = timeout.count() >= 0;
    const Clock::time_point deadline = bounded ? Clock::now() + timeout : Clock::time_point{};

    std::size_t done = 0;
    while (done < src.size()) {
      pollfd waits[2] = {{fd_, POLLOUT, 0}, {wake_read_, POLLIN, 0}};
      const int ready = ::poll(waits, 2, wait_millis(bounded, deadline));
      if (ready < 0) {
        if (errno == EINTR) continue;
        return {IoStatus::Failed, done, os_text("poll", errno)};
      }
      // Some of the frame may be on the wire: the caller must not send another on this stream.
      if (closing_.load() || (waits[1].revents & POLLIN) != 0) return {IoStatus::Closed, done, "the stream was cancelled"};
      if (ready == 0) return {IoStatus::Timeout, done, "the peer did not read in time"};
      const ssize_t wrote = ::send(fd_, src.data() + done, std::min(src.size() - done, kMaxIo), MSG_NOSIGNAL | MSG_DONTWAIT);
      if (wrote > 0) {
        done += static_cast<std::size_t>(wrote);
        continue;
      }
      const int error = errno;
      if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR) {
        if (bounded && Clock::now() >= deadline) return {IoStatus::Timeout, done, "the peer did not read in time"};
        continue;
      }
      if (error == EPIPE || error == ECONNRESET || error == ENOTCONN) return {IoStatus::Closed, done, "the peer closed the socket"};
      return {IoStatus::Failed, done, os_text("send", error)};
    }
    return {IoStatus::Ok, done, {}};
  }

  void cancel() noexcept override {
    try {
      // One cancel at a time: a second one (the session that saw the hang-up, and the destructor) finds everything closed and leaves. Nothing
      // is written to the wake pair, and no descriptor is closed, outside this lock, so none is ever used after it was closed and handed out again.
      const std::lock_guard<std::mutex> only_one(cancel_mutex_);
      if (closed_) return;
      closing_.store(true);
      wake(wake_write_);
      // The waiters wake on the pair and leave; only then is the socket closed, so no thread is ever inside an operation on a descriptor that
      // has been closed (and possibly reused). What this end wrote before is still delivered: the peer reads it, then sees the end.
      std::unique_lock<std::shared_mutex> exclusive(io_mutex_);
      if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
      close_fd(fd_);
      close_fd(wake_read_);
      close_fd(wake_write_);
      closed_ = true;
    } catch (...) {
    }
  }

  std::uint64_t peer_process_id() const noexcept override { return peer_pid_; }

 private:
  int fd_;
  int wake_read_;
  int wake_write_;
  const std::uint64_t peer_pid_;
  std::atomic<bool> closing_{false};
  std::mutex cancel_mutex_;     // one cancel at a time
  bool closed_{false};          // under cancel_mutex_
  std::shared_mutex io_mutex_;  // shared by an operation in flight; exclusive for the close
  std::mutex read_mutex_;
  std::mutex write_mutex_;
};

// Wraps a connected socket in a stream, or closes it and says why not.
Result<std::unique_ptr<ByteStream>> make_stream(int& fd, bool require_same_user) {
  uid_t uid = 0;
  std::uint64_t pid = 0;
  const bool known = peer_credentials(fd, uid, pid);
  if (require_same_user && known && uid != ::geteuid()) {
    close_fd(fd);
    return make_error(Errc::Io, "the peer of the socket is another user's process; only this user's processes may connect");
  }
  int wake_fds[2] = {-1, -1};
  if (!make_wake_pair(wake_fds)) {
    const int error = errno;
    close_fd(fd);
    return make_error(Errc::Io, os_text("socketpair", error));
  }
  auto stream = std::make_unique<PosixStream>(fd, wake_fds[0], wake_fds[1], pid);
  fd = -1;  // the stream owns it now
  return std::unique_ptr<ByteStream>(std::move(stream));
}

// ---------------------------------------------------------------------------------------- the listener

class PosixListener final : public PipeListener {
 public:
  ~PosixListener() override { stop(); }

  static Result<std::unique_ptr<PipeListener>> create(const std::string& path, AcceptFn on_accept) {
    auto listener = std::unique_ptr<PosixListener>(new PosixListener(path, std::move(on_accept)));
    if (Status s = listener->open(); !s.ok()) return std::move(s).take_error();
    listener->thread_ = std::thread([raw = listener.get()] { raw->serve(); });
    return std::unique_ptr<PipeListener>(std::move(listener));
  }

  void stop() noexcept override {
    // Asked from the accept callback, on the listener's own thread: the loop is told to end, and whoever owns the listener finishes the job
    // (stop() from another thread, or the destructor). Joining oneself would deadlock.
    if (serving_here_ == this) {
      stopping_.store(true);
      wake(wake_write_);
      return;
    }
    try {
      const std::lock_guard<std::mutex> only_one(stop_mutex_);
      if (stopped_) return;
      stopping_.store(true);
      wake(wake_write_);
      if (thread_.joinable()) thread_.join();
      close_fd(listen_fd_);
      // Only a socket that is still ours leaves: a name another process took over in the meantime is not this listener's to remove. The lock is
      // released after the name is free, so a core that starts next finds neither.
      if (bound_) {
        struct stat now {};
        if (::lstat(path_.c_str(), &now) == 0 && S_ISSOCK(now.st_mode) && now.st_dev == bound_dev_ && now.st_ino == bound_ino_) {
          ::unlink(path_.c_str());
        }
        bound_ = false;
      }
      close_fd(lock_fd_);  // releases the flock
      close_fd(wake_read_);
      close_fd(wake_write_);
      stopped_ = true;
    } catch (...) {
    }
  }

  const std::string& name() const noexcept override { return path_; }

 private:
  PosixListener(std::string path, AcceptFn on_accept) : path_(std::move(path)), on_accept_(std::move(on_accept)) {}

  Status open() {
    sockaddr_un address;
    socklen_t length = 0;
    if (!make_address(path_, address, length)) return path_too_long(path_);

    // The directory must be there: the core does not make one (the gateway would not look in it).
    const std::size_t slash = path_.rfind('/');
    const std::string directory = slash == std::string::npos ? std::string(".") : (slash == 0 ? std::string("/") : path_.substr(0, slash));
    struct stat dir_state {};
    if (::stat(directory.c_str(), &dir_state) != 0 || !S_ISDIR(dir_state.st_mode)) {
      return cannot_serve(path_, "'" + directory + "' is not a directory (name one with ZETHUS_CORE_SOCK_DIR)");
    }

    // One server per name. The lock is held for as long as this listener lives and is dropped by the kernel when the process ends, however it
    // ends, so a crashed core never blocks the next one.
    const std::string lock_path = path_ + ".lock";
    lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock_fd_ < 0) {
      const int error = errno;
      return cannot_serve(path_, os_text("open of the lock file", error) + " (" + lock_path + ")");
    }
    struct stat lock_state {};
    if (::fstat(lock_fd_, &lock_state) != 0 || lock_state.st_uid != ::geteuid()) {
      return cannot_serve(path_, "the lock file " + lock_path + " belongs to another user");
    }
    if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
      const int error = errno;
      std::string message = os_text("flock", error);
      if (error == EWOULDBLOCK) message += " (another process already serves this name: is a zethus-core already running?)";
      return cannot_serve(path_, message);
    }

    // What is at the name now is either a socket nobody listens on (a core that died; replaced) or a server of an implementation that holds
    // no lock (the gateway's conformance mock; refused). Anything that is not a socket of this user's is never touched.
    struct stat existing {};
    if (::lstat(path_.c_str(), &existing) == 0) {
      if (!S_ISSOCK(existing.st_mode)) return cannot_serve(path_, "the name is taken by something that is not a socket");
      if (existing.st_uid != ::geteuid()) return cannot_serve(path_, "the socket there belongs to another user");
      const int probe = new_socket();
      if (probe < 0) {
        const int error = errno;
        return cannot_serve(path_, os_text("socket", error));
      }
      const bool alive = ::connect(probe, reinterpret_cast<const sockaddr*>(&address), length) == 0;
      const int probe_error = errno;
      int probe_fd = probe;
      close_fd(probe_fd);
      if (alive) return cannot_serve(path_, "another process already serves this name: is a zethus-core already running?");
      if (probe_error != ECONNREFUSED && probe_error != ENOENT) return cannot_serve(path_, os_text("probing the existing socket", probe_error));
      ::unlink(path_.c_str());
    }

    listen_fd_ = new_socket();
    if (listen_fd_ < 0) {
      const int error = errno;
      return cannot_serve(path_, os_text("socket", error));
    }
    if (::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&address), length) != 0) {
      const int error = errno;
      std::string message = os_text("bind", error);
      if (error == EADDRINUSE) message += " (another process already serves this name)";
      return cannot_serve(path_, message);
    }
    struct stat made {};
    if (::lstat(path_.c_str(), &made) == 0) {
      bound_dev_ = made.st_dev;
      bound_ino_ = made.st_ino;
      bound_ = true;
    }
    // Mode 0600 straight away: connecting to a socket needs write permission on it, so another account cannot get in (the peer's uid is
    // checked as well, on accept).
    if (::chmod(path_.c_str(), 0600) != 0) {
      const int error = errno;
      return cannot_serve(path_, os_text("chmod", error));
    }
    if (::listen(listen_fd_, kBacklog) != 0) {
      const int error = errno;
      return cannot_serve(path_, os_text("listen", error));
    }
    set_non_blocking(listen_fd_);

    int wake_fds[2] = {-1, -1};
    if (!make_wake_pair(wake_fds)) {
      const int error = errno;
      return cannot_serve(path_, os_text("socketpair", error));
    }
    wake_read_ = wake_fds[0];
    wake_write_ = wake_fds[1];
    return {};
  }

  int accept_one() const noexcept {
#if defined(__linux__)
    return ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
#else
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd >= 0) set_close_on_exec(fd);
    return fd;
#endif
  }

  void serve() {
    serving_here_ = this;
    while (!stopping_.load()) {
      pollfd waits[2] = {{listen_fd_, POLLIN, 0}, {wake_read_, POLLIN, 0}};
      const int ready = ::poll(waits, 2, -1);
      if (ready < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (stopping_.load() || (waits[1].revents & POLLIN) != 0) break;
      if ((waits[0].revents & (POLLIN | POLLERR | POLLHUP)) == 0) continue;
      // Everything that is waiting, one after the other: a client that arrives back to back is in the queue, not refused.
      for (;;) {
        int fd = accept_one();
        if (fd < 0) {
          const int error = errno;
          if (error == EINTR || error == ECONNABORTED) continue;
          // EAGAIN: the queue is empty. Anything else (no descriptors left, no memory) leaves the queue readable: pause, so that this
          // loop does not spin, and look again.
          if (error != EAGAIN && error != EWOULDBLOCK) std::this_thread::sleep_for(std::chrono::milliseconds(50));
          break;
        }
        Result<std::unique_ptr<ByteStream>> stream = make_stream(fd, /*require_same_user=*/true);
        if (!stream) continue;  // another user's process, or no descriptors left for it: dropped
        on_accept_(std::move(stream).value());
      }
    }
  }

  const std::string path_;
  AcceptFn on_accept_;
  int listen_fd_{-1};
  int lock_fd_{-1};
  int wake_read_{-1};
  int wake_write_{-1};
  bool bound_{false};
  dev_t bound_dev_{0};
  ino_t bound_ino_{0};
  std::atomic<bool> stopping_{false};
  std::mutex stop_mutex_;  // one stop at a time
  bool stopped_{false};    // under stop_mutex_
  std::thread thread_;
  static thread_local const PosixListener* serving_here_;  // set on the listener's own thread: the one that must not join itself
};

thread_local const PosixListener* PosixListener::serving_here_ = nullptr;

// The directory the sockets are in when nothing says otherwise: what Python's tempfile.gettempdir() gives the gateway.
std::string default_socket_directory() {
  const auto usable = [](const char* dir) {
    struct stat state {};
    return dir != nullptr && *dir != '\0' && ::stat(dir, &state) == 0 && S_ISDIR(state.st_mode) && ::access(dir, W_OK | X_OK) == 0;
  };
  for (const char* variable : {"TMPDIR", "TEMP", "TMP"}) {
    const char* value = std::getenv(variable);
    if (usable(value)) return value;
  }
  for (const char* dir : {"/tmp", "/var/tmp", "/usr/tmp"}) {
    if (usable(dir)) return dir;
  }
  return "/tmp";
}

}  // namespace

// ----------------------------------------------------------------------------------------------- API

bool pipes_supported() noexcept { return true; }

Result<PipeNames> pipe_names(std::string_view base) {
  if (base.empty() || base.size() > 96) return make_error(Errc::InvalidArgument, "a pipe base name is 1 to 96 characters");
  for (char c : base) {
    const bool allowed = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    if (!allowed) return make_error(Errc::InvalidArgument, "a pipe base name uses letters, digits, '.', '_' and '-' only");
  }
  const char* given = std::getenv("ZETHUS_CORE_SOCK_DIR");
  const std::string directory = (given != nullptr && *given != '\0') ? std::string(given) : default_socket_directory();
  const std::string prefix = directory + "/" + std::string(base);
  return PipeNames{prefix + "-control.sock", prefix + "-events.sock"};
}

Result<std::unique_ptr<PipeListener>> PipeListener::start(const std::string& pipe_name, AcceptFn on_accept) {
  if (!on_accept) return make_error(Errc::InvalidArgument, "a listener needs an accept function");
  return PosixListener::create(pipe_name, std::move(on_accept));
}

Result<std::unique_ptr<ByteStream>> connect_pipe(const std::string& pipe_name, std::chrono::milliseconds timeout) {
  sockaddr_un address;
  socklen_t length = 0;
  if (!make_address(pipe_name, address, length)) return path_too_long(pipe_name);
  const Clock::time_point deadline = Clock::now() + timeout;
  int last_error = ENOENT;
  // A name nobody serves yet is a missing file (ENOENT) or a socket file nobody listens on (ECONNREFUSED); both mean "not there yet" and the
  // gateway's transport treats them alike. A full backlog (EAGAIN) is a busy server: wait for a place in the queue.
  const auto absent = [](int e) { return e == ENOENT || e == ECONNREFUSED; };
  for (;;) {
    int fd = new_socket();
    if (fd < 0) {
      const int error = errno;
      return make_error(Errc::Io, "cannot connect to " + pipe_name + ": " + os_text("socket", error));
    }
    set_non_blocking(fd);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) == 0) {
      // Only this user's own server may be talked to: the socket sits in a directory other accounts can write to.
      return make_stream(fd, /*require_same_user=*/true);
    }
    last_error = errno;
    close_fd(fd);
    if (last_error != EAGAIN && last_error != EINTR && !absent(last_error)) break;
    if (Clock::now() >= deadline) break;
    const int left = wait_millis(true, deadline);
    ::poll(nullptr, 0, std::max(1, std::min(left, 20)));
  }
  const Errc code = absent(last_error) ? Errc::NotFound : Errc::Io;
  return make_error(code, "cannot connect to " + pipe_name + ": " + os_text("connect", last_error));
}

}  // namespace zethus::ipc
