// The transport and the command that uses it. The names and the command-line checks run everywhere; where there is
// no byte transport at all it says so. Where there is one - named pipes on Windows, unix-domain sockets on POSIX - it is
// exercised end to end, by the same tests: the listener, the stream (timeouts, cancel, the end of the stream), and the
// whole core behind it, both through the server directly and through `zethus-core serve`. The POSIX transport has a few
// tests of its own at the end of the transport section (the socket file's mode, a socket left by a dead core, a name
// that is not a socket, a name too long for one).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include "ipc_rig.hpp"
#include "zethus/core/cli.hpp"
#include "zethus/core/ipc/channel.hpp"
#include "zethus/core/ipc/pipe.hpp"
#include "zethus/core/ipc/server.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace std::chrono_literals;

// Where the core has a byte transport. Elsewhere the transport says so, and only that is tested.
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
#define ZT_HAS_TRANSPORT 1
#else
#define ZT_HAS_TRANSPORT 0
#endif

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr auto kLong = 20000ms;

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

int run_cli(const std::vector<std::string>& args, std::string* out_text = nullptr, std::string* err_text = nullptr) {
  std::ostringstream out;
  std::ostringstream err;
  const int code = cli::run(args, out, err);
  if (out_text != nullptr) *out_text = out.str();
  if (err_text != nullptr) *err_text = err.str();
  return code;
}

}  // namespace

// ----------------------------------------------------------------------------------------------- names

ZT_TEST(ipc_pipe, the_endpoints_follow_the_gateways_scheme) {
  Result<PipeNames> names = pipe_names("zethus-core");
  ZT_REQUIRE_OK(names);
#if defined(_WIN32)
  ZT_CHECK_EQ(names->control, std::string(R"(\\.\pipe\zethus-core-control)"));
  ZT_CHECK_EQ(names->events, std::string(R"(\\.\pipe\zethus-core-events)"));
#else
  ZT_CHECK(ends_with(names->control, "zethus-core-control.sock"));
  ZT_CHECK(ends_with(names->events, "zethus-core-events.sock"));
#endif
  ZT_CHECK(names->control != names->events);
}

ZT_TEST(ipc_pipe, a_base_name_that_could_not_be_a_pipe_name_is_refused) {
  for (const std::string& bad : {std::string(), std::string("has space"), std::string("back\\slash"), std::string("sl/ash"),
                                 std::string("pipe?name"), std::string("caf\xC3\xA9"), std::string(97, 'a')}) {
    Result<PipeNames> names = pipe_names(bad);
    ZT_CHECK_ERR(names, Errc::InvalidArgument);
  }
  for (const std::string& good : {std::string("zethus-core"), std::string("a.b_c-1"), std::string("X"), std::string(96, 'z')}) {
    ZT_CHECK_OK(pipe_names(good));
  }
}

#if !ZT_HAS_TRANSPORT
ZT_TEST(ipc_pipe, where_there_is_no_transport_the_transport_says_so) {
  ZT_CHECK(!pipes_supported());
  auto listener = PipeListener::start("/tmp/never", [](std::unique_ptr<ByteStream>) {});
  ZT_CHECK_ERR(listener, Errc::Unsupported);
  auto stream = connect_pipe("/tmp/never", 10ms);
  ZT_CHECK_ERR(stream, Errc::Unsupported);
}

ZT_TEST(ipc_pipe, serve_without_a_transport_fails_naming_the_reason) {
  std::string err;
  const int code = run_cli({"serve", "--pipe-base", "zethus-test-unsupported"}, nullptr, &err);
  ZT_CHECK_EQ(code, cli::kExitFailure);
  ZT_CHECK(contains(err, "Windows"));
}
#endif

// -------------------------------------------------------------------------------------- the command line

ZT_TEST(ipc_pipe, serve_checks_its_command_line_before_it_does_anything) {
  std::string err;
  ZT_CHECK_EQ(run_cli({"serve", "--pipe-base", "bad name"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK(contains(err, "pipe base"));
  ZT_CHECK_EQ(run_cli({"serve", "--step-delay-ms", "soon"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK(contains(err, "--step-delay-ms"));
  ZT_CHECK_EQ(run_cli({"serve", "--step-delay-ms", "60001"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "--max-sessions", "0"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "--max-frame-mb", "0"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "--max-frame-mb", "1025"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "--bogus"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "stray"}, nullptr, &err), cli::kExitUsage);
  ZT_CHECK_EQ(run_cli({"serve", "--backend"}, nullptr, &err), cli::kExitUsage);  // needs a value
}

ZT_TEST(ipc_pipe, help_lists_serve_and_what_it_does_not_do) {
  std::string out;
  ZT_CHECK_EQ(run_cli({"help"}, &out), cli::kExitOk);
  ZT_CHECK(contains(out, "serve"));
  ZT_CHECK(contains(out, "no media"));
  ZT_CHECK(contains(out, "GPU"));
}

#if ZT_HAS_TRANSPORT

namespace {

#if !defined(_WIN32)
// A directory of this run's own for the sockets, as short as a unix-domain socket path needs it (107 bytes in all, which the build tree's
// scratch directory would exceed), and removed with the run so that nothing is left in a shared temp directory. ZETHUS_CORE_SOCK_DIR points
// at it for as long as the run lasts, which is how pipe_names() finds it.
class SocketDirectory {
 public:
  SocketDirectory() {
    const char* given = std::getenv("TMPDIR");
    const std::string parent = (given != nullptr && std::strlen(given) > 0 && std::strlen(given) < 40) ? std::string(given) : std::string("/tmp");
    std::string pattern = parent + "/zt-sock-XXXXXX";
    if (::mkdtemp(pattern.data()) == nullptr) zt::fatal(__FILE__, __LINE__, "cannot make a socket directory under " + parent);
    path_ = pattern;
    const char* before = std::getenv("ZETHUS_CORE_SOCK_DIR");
    if (before != nullptr) previous_ = before;
    had_previous_ = before != nullptr;
    ::setenv("ZETHUS_CORE_SOCK_DIR", path_.c_str(), 1);
  }
  ~SocketDirectory() {
    if (had_previous_) {
      ::setenv("ZETHUS_CORE_SOCK_DIR", previous_.c_str(), 1);
    } else {
      ::unsetenv("ZETHUS_CORE_SOCK_DIR");
    }
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  std::string previous_;
  bool had_previous_{false};
};

const SocketDirectory& socket_directory() {
  static const SocketDirectory directory;
  return directory;
}
#endif

std::string unique_base(const char* tag) {
#if !defined(_WIN32)
  socket_directory();  // before the first name is made
#endif
  static std::atomic<int> counter{0};
  return strf("zethus-test-%lu-%d-%s", current_process_id(), counter.fetch_add(1), tag);
}

// The base name that pipe_names() turned into `control_name`: the inverse, for the tests that start the command on a name already served.
std::string base_of(const std::string& control_name) {
#if defined(_WIN32)
  const std::string prefix = R"(\\.\pipe\)";
  return control_name.substr(prefix.size(), control_name.size() - prefix.size() - std::string("-control").size());
#else
  const std::string file = control_name.substr(control_name.rfind('/') + 1);
  return file.substr(0, file.size() - std::string("-control.sock").size());
#endif
}

// Collects the streams a listener hands over.
class Acceptor {
 public:
  PipeListener::AcceptFn function() {
    return [this](std::unique_ptr<ByteStream> stream) {
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        streams_.push_back(std::move(stream));
      }
      cv_.notify_all();
    };
  }

  std::unique_ptr<ByteStream> take(std::chrono::milliseconds timeout = kLong) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!cv_.wait_for(lock, timeout, [this] { return !streams_.empty(); })) return nullptr;
    std::unique_ptr<ByteStream> out = std::move(streams_.front());
    streams_.erase(streams_.begin());
    return out;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::unique_ptr<ByteStream>> streams_;
};

Bytes text(std::string_view s) { return Bytes(s.begin(), s.end()); }

// Reads exactly `count` bytes (or as many as arrive before the stream ends or the wait runs out).
Bytes read_all(ByteStream& stream, std::size_t count, std::chrono::milliseconds timeout = kLong) {
  Bytes out;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::vector<std::uint8_t> buffer(64 * 1024);
  while (out.size() < count && std::chrono::steady_clock::now() < deadline) {
    const std::size_t want = std::min(buffer.size(), count - out.size());
    const IoResult io = stream.read_some(std::span<std::uint8_t>(buffer.data(), want), 200ms);
    if (io.status == IoStatus::Timeout) continue;
    if (io.status != IoStatus::Ok) break;
    out.insert(out.end(), buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(io.bytes));
  }
  return out;
}

struct Listening {
  std::string name;
  Acceptor acceptor;
  std::unique_ptr<PipeListener> listener;

  explicit Listening(const char* tag) {
    Result<PipeNames> names = pipe_names(unique_base(tag));
    ZT_REQUIRE_OK(names);
    name = names->control;
    Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, acceptor.function());
    ZT_REQUIRE_OK(started);
    listener = std::move(started).value();
  }
};

// A connected pair: the client's stream and the one the listener handed over.
struct Connected {
  std::unique_ptr<ByteStream> client;
  std::unique_ptr<ByteStream> server;
};

Connected connect_to(Listening& l) {
  Result<std::unique_ptr<ByteStream>> client = connect_pipe(l.name, 5000ms);
  ZT_REQUIRE_OK(client);
  Connected c;
  c.client = std::move(client).value();
  c.server = l.acceptor.take();
  ZT_REQUIRE(c.server != nullptr);
  return c;
}

}  // namespace

// ----------------------------------------------------------------------------------------------- pipes

ZT_TEST(ipc_pipe, bytes_flow_both_ways_and_the_server_knows_the_clients_process) {
  Listening l("flow");
  Connected c = connect_to(l);
  ZT_CHECK_EQ(c.server->peer_process_id(), static_cast<std::uint64_t>(current_process_id()));

  ZT_REQUIRE(c.server->write_all(text("hello client"), 2000ms).status == IoStatus::Ok);
  ZT_CHECK(read_all(*c.client, 12) == text("hello client"));
  ZT_REQUIRE(c.client->write_all(text("hello server"), 2000ms).status == IoStatus::Ok);
  ZT_CHECK(read_all(*c.server, 12) == text("hello server"));
}

ZT_TEST(ipc_pipe, a_read_with_no_data_times_out_and_the_stream_keeps_working) {
  Listening l("timeout");
  Connected c = connect_to(l);
  std::vector<std::uint8_t> buffer(16);
  const auto begun = std::chrono::steady_clock::now();
  IoResult none = c.client->read_some(buffer, 60ms);
  ZT_CHECK(none.status == IoStatus::Timeout);
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 5s);
  ZT_REQUIRE(c.server->write_all(text("late"), 2000ms).status == IoStatus::Ok);
  IoResult got = c.client->read_some(buffer, kLong);
  ZT_REQUIRE(got.status == IoStatus::Ok);
  ZT_CHECK_EQ(got.bytes, 4u);
}

ZT_TEST(ipc_pipe, cancel_wakes_a_reader_that_waits_without_limit) {
  Listening l("cancel");
  Connected c = connect_to(l);
  std::atomic<bool> returned{false};
  IoResult result;
  std::thread reader([&] {
    std::vector<std::uint8_t> buffer(16);
    result = c.client->read_some(buffer, -1ms);
    returned.store(true);
  });
  std::this_thread::sleep_for(80ms);
  ZT_CHECK(!returned.load());
  c.client->cancel();
  reader.join();
  ZT_CHECK(result.status == IoStatus::Closed);
  // Later I/O on a cancelled stream fails the same way, and cancelling again is harmless.
  std::vector<std::uint8_t> buffer(4);
  ZT_CHECK(c.client->read_some(buffer, 10ms).status == IoStatus::Closed);
  ZT_CHECK(c.client->write_all(text("x"), 10ms).status == IoStatus::Closed);
  c.client->cancel();
}

ZT_TEST(ipc_pipe, the_peer_reads_what_was_written_and_then_sees_the_end) {
  Listening l("end");
  Connected c = connect_to(l);
  ZT_REQUIRE(c.server->write_all(text("last words"), 2000ms).status == IoStatus::Ok);
  c.server->cancel();  // the server hangs up straight after writing
  Bytes got = read_all(*c.client, 10);
  ZT_CHECK(got == text("last words"));
  std::vector<std::uint8_t> buffer(8);
  ZT_CHECK(c.client->read_some(buffer, kLong).status == IoStatus::Closed);
}

ZT_TEST(ipc_pipe, a_client_that_hangs_up_ends_the_servers_read) {
  Listening l("hangup");
  Connected c = connect_to(l);
  ZT_REQUIRE(c.client->write_all(text("bye"), 2000ms).status == IoStatus::Ok);
  c.client->cancel();
  ZT_CHECK(read_all(*c.server, 3) == text("bye"));
  std::vector<std::uint8_t> buffer(8);
  ZT_CHECK(c.server->read_some(buffer, kLong).status == IoStatus::Closed);
  // Writing to a hung-up peer fails instead of hanging.
  ZT_CHECK(c.server->write_all(text("anyone?"), 1000ms).status != IoStatus::Ok);
}

ZT_TEST(ipc_pipe, a_write_to_a_peer_that_does_not_read_times_out) {
  Listening l("full");
  Connected c = connect_to(l);
  const Bytes big(8u << 20, 0xAB);  // far more than the pipe buffers hold
  const auto begun = std::chrono::steady_clock::now();
  IoResult io = c.server->write_all(big, 200ms);
  ZT_CHECK(io.status == IoStatus::Timeout);
  ZT_CHECK(io.bytes < big.size());
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 10s);
}

ZT_TEST(ipc_pipe, a_large_transfer_arrives_whole_in_both_directions_at_once) {
  Listening l("bulk");
  Connected c = connect_to(l);
  constexpr std::size_t kSize = 8u << 20;
  const auto pattern = [](std::size_t salt) {
    Bytes data(kSize);
    std::uint64_t x = 0x9E3779B97F4A7C15ull ^ salt;
    for (std::uint8_t& b : data) {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      b = static_cast<std::uint8_t>(x);
    }
    return data;
  };
  const Bytes down = pattern(1);
  const Bytes up = pattern(2);
  Bytes got_down;
  Bytes got_up;
  IoResult wrote_down;
  IoResult wrote_up;
  std::thread a([&] { wrote_down = c.server->write_all(down, kLong); });
  std::thread b([&] { wrote_up = c.client->write_all(up, kLong); });
  std::thread r1([&] { got_down = read_all(*c.client, kSize); });
  std::thread r2([&] { got_up = read_all(*c.server, kSize); });
  a.join();
  b.join();
  r1.join();
  r2.join();
  ZT_CHECK(wrote_down.status == IoStatus::Ok);
  ZT_CHECK(wrote_up.status == IoStatus::Ok);
  ZT_CHECK(got_down == down);
  ZT_CHECK(got_up == up);
}

ZT_TEST(ipc_pipe, a_reader_and_a_writer_may_use_one_stream_at_the_same_time) {
  Listening l("duplex");
  Connected c = connect_to(l);
  std::atomic<bool> reader_done{false};
  std::thread reader([&] {
    std::vector<std::uint8_t> buffer(8);
    const IoResult io = c.client->read_some(buffer, kLong);
    reader_done.store(io.status == IoStatus::Ok && io.bytes == 5);
  });
  std::this_thread::sleep_for(50ms);  // the reader is waiting now; a write from this thread must not wait on it
  ZT_CHECK(c.client->write_all(text("hello"), 2000ms).status == IoStatus::Ok);
  ZT_CHECK(read_all(*c.server, 5) == text("hello"));
  ZT_CHECK(c.server->write_all(text("world"), 2000ms).status == IoStatus::Ok);
  reader.join();
  ZT_CHECK(reader_done.load());
}

ZT_TEST(ipc_pipe, one_listener_serves_client_after_client) {
  Listening l("many");
  std::vector<Connected> all;
  for (int i = 0; i < 6; ++i) all.push_back(connect_to(l));
  for (std::size_t i = 0; i < all.size(); ++i) {
    const std::string line = "client " + std::to_string(i);
    ZT_REQUIRE(all[i].client->write_all(text(line), 2000ms).status == IoStatus::Ok);
    ZT_CHECK(read_all(*all[i].server, line.size()) == text(line));  // each pairs with its own server end
  }
}

ZT_TEST(ipc_pipe, clients_may_arrive_together) {
  Listening l("together");
  constexpr int kClients = 8;
  std::vector<std::thread> threads;
  std::atomic<int> connected{0};
  for (int i = 0; i < kClients; ++i) {
    threads.emplace_back([&] {
      Result<std::unique_ptr<ByteStream>> client = connect_pipe(l.name, 10000ms);
      if (client.ok()) ++connected;
    });
  }
  int accepted = 0;
  std::vector<std::unique_ptr<ByteStream>> held;
  for (int i = 0; i < kClients; ++i) {
    std::unique_ptr<ByteStream> s = l.acceptor.take();
    if (s) {
      ++accepted;
      held.push_back(std::move(s));
    }
  }
  for (std::thread& t : threads) t.join();
  ZT_CHECK_EQ(connected.load(), kClients);
  ZT_CHECK_EQ(accepted, kClients);
}

ZT_TEST(ipc_pipe, a_second_listener_on_a_served_name_is_refused) {
  Listening l("twice");
  Acceptor other;
  Result<std::unique_ptr<PipeListener>> second = PipeListener::start(l.name, other.function());
  ZT_CHECK_ERR_MSG(second, Errc::Io, "already");
}

ZT_TEST(ipc_pipe, connecting_to_a_name_nobody_serves_fails_within_the_time_given) {
  const auto begun = std::chrono::steady_clock::now();
  Result<std::unique_ptr<ByteStream>> stream = connect_pipe(pipe_names(unique_base("nobody"))->control, 150ms);
  ZT_CHECK_ERR(stream, Errc::NotFound);
  ZT_CHECK(std::chrono::steady_clock::now() - begun < 5s);
}

ZT_TEST(ipc_pipe, a_listener_stops_at_once_and_frees_its_name) {
  Result<PipeNames> names = pipe_names(unique_base("stop"));
  ZT_REQUIRE_OK(names);
  {
    Acceptor a;
    Result<std::unique_ptr<PipeListener>> first = PipeListener::start(names->control, a.function());
    ZT_REQUIRE_OK(first);
    const auto begun = std::chrono::steady_clock::now();
    (*first)->stop();
    ZT_CHECK(std::chrono::steady_clock::now() - begun < 5s);
    (*first)->stop();  // again: nothing happens
    ZT_CHECK_ERR(connect_pipe(names->control, 100ms), Errc::NotFound);
  }
  Acceptor b;
  Result<std::unique_ptr<PipeListener>> again = PipeListener::start(names->control, b.function());
  ZT_CHECK_OK(again);
}

// ------------------------------------------------------------------------- unix-domain sockets, as such

#if !defined(_WIN32)

namespace {

// A plain unix-domain socket bound at `path`, by something that is not this core's listener: it takes no lock. Without `listening` it is the
// file a dead server leaves behind; with it, a live server of some other implementation.
class PlainSocket {
 public:
  PlainSocket(const std::string& path, bool listening) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    ZT_REQUIRE(fd_ >= 0);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    ZT_REQUIRE(path.size() < sizeof address.sun_path);
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    ZT_REQUIRE(::bind(fd_, reinterpret_cast<const sockaddr*>(&address), sizeof address) == 0);
    if (listening) ZT_REQUIRE(::listen(fd_, 4) == 0);
  }
  ~PlainSocket() {
    if (fd_ >= 0) ::close(fd_);
  }
  PlainSocket(const PlainSocket&) = delete;
  PlainSocket& operator=(const PlainSocket&) = delete;

 private:
  int fd_{-1};
};

bool is_socket(const std::string& path) {
  struct stat state {};
  return ::lstat(path.c_str(), &state) == 0 && S_ISSOCK(state.st_mode);
}

bool exists(const std::string& path) {
  struct stat state {};
  return ::lstat(path.c_str(), &state) == 0;
}

std::string names_control(const char* tag) {
  Result<PipeNames> names = pipe_names(unique_base(tag));
  ZT_REQUIRE_OK(names);
  return names->control;
}

}  // namespace

ZT_TEST(ipc_pipe, the_socket_is_private_to_the_user_and_leaves_with_the_listener) {
  Listening l("mode");
  struct stat state {};
  ZT_REQUIRE(::lstat(l.name.c_str(), &state) == 0);
  ZT_CHECK(S_ISSOCK(state.st_mode));
  ZT_CHECK_EQ(static_cast<unsigned>(state.st_mode & 0777), 0600u);  // no other account can connect, whatever the umask was
  ZT_CHECK_EQ(static_cast<unsigned>(state.st_uid), static_cast<unsigned>(::geteuid()));
  l.listener->stop();
  ZT_CHECK(!exists(l.name));
}

ZT_TEST(ipc_pipe, a_socket_left_by_a_core_that_died_is_replaced) {
  const std::string name = names_control("stale");
  {
    PlainSocket dead(name, /*listening=*/false);
  }  // closed without being unlinked: what a core that is killed leaves
  ZT_REQUIRE(is_socket(name));
  ZT_CHECK_ERR(connect_pipe(name, 100ms), Errc::NotFound);  // nobody answers there
  Acceptor a;
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, a.function());
  ZT_REQUIRE_OK(started);
  Result<std::unique_ptr<ByteStream>> client = connect_pipe(name, 5000ms);
  ZT_REQUIRE_OK(client);
  std::unique_ptr<ByteStream> server = a.take();
  ZT_REQUIRE(server != nullptr);
  ZT_REQUIRE((*client)->write_all(text("alive"), 2000ms).status == IoStatus::Ok);
  ZT_CHECK(read_all(*server, 5) == text("alive"));
  (*started)->stop();
  ZT_CHECK(!exists(name));
}

ZT_TEST(ipc_pipe, a_name_taken_by_something_that_is_not_a_socket_is_refused_and_left_alone) {
  const std::string name = names_control("notasocket");
  const std::string content = "this is somebody's file";
  zt::write_file(name, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(content.data()), content.size()));
  Acceptor a;
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, a.function());
  ZT_CHECK_ERR_MSG(started, Errc::Io, "not a socket");
  ZT_CHECK(exists(name));
  ZT_CHECK(!is_socket(name));
  std::error_code ec;
  std::filesystem::remove(name, ec);
  std::filesystem::remove(name + ".lock", ec);
}

ZT_TEST(ipc_pipe, a_live_server_that_holds_no_lock_is_never_replaced) {
  // Another implementation of the core's side (the gateway's conformance mock is one) serves the name without taking this core's lock. The core
  // finds out by connecting, refuses to start, and leaves the other server's socket where it is and answering.
  const std::string name = names_control("foreign");
  PlainSocket foreign(name, /*listening=*/true);
  Acceptor a;
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, a.function());
  ZT_CHECK_ERR_MSG(started, Errc::Io, "already");
  ZT_CHECK(is_socket(name));
  Result<std::unique_ptr<ByteStream>> still_there = connect_pipe(name, 2000ms);
  ZT_CHECK_OK(still_there);  // the foreign server's backlog takes the connection; nothing reads it
  std::error_code ec;
  std::filesystem::remove(name, ec);
  std::filesystem::remove(name + ".lock", ec);
}

ZT_TEST(ipc_pipe, a_name_too_long_for_a_socket_is_refused_by_name) {
  const std::string name = socket_directory().path() + "/" + std::string(120, 'a') + "-control.sock";  // pipe_names() allows 96 characters; the path adds to them
  Acceptor a;
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, a.function());
  ZT_CHECK_ERR_MSG(started, Errc::InvalidArgument, "ZETHUS_CORE_SOCK_DIR");
  ZT_CHECK_ERR_MSG(connect_pipe(name, 50ms), Errc::InvalidArgument, "bytes");
  ZT_CHECK(!exists(name));
}

ZT_TEST(ipc_pipe, a_listener_in_a_directory_that_is_not_there_says_which) {
  const std::string name = socket_directory().path() + "/no-such-directory/zethus-control.sock";
  Acceptor a;
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(name, a.function());
  ZT_CHECK_ERR_MSG(started, Errc::Io, "not a directory");
  ZT_CHECK_ERR(connect_pipe(name, 50ms), Errc::NotFound);
}

ZT_TEST(ipc_pipe, the_directory_comes_from_ZETHUS_CORE_SOCK_DIR_as_the_gateways_does) {
  const std::string saved = socket_directory().path();  // what the variable holds for the run; put back below
  ::setenv("ZETHUS_CORE_SOCK_DIR", "/run/zethus-test-dir", 1);
  Result<PipeNames> names = pipe_names("base1");
  ::setenv("ZETHUS_CORE_SOCK_DIR", saved.c_str(), 1);
  ZT_REQUIRE_OK(names);
  ZT_CHECK_EQ(names->control, std::string("/run/zethus-test-dir/base1-control.sock"));
  ZT_CHECK_EQ(names->events, std::string("/run/zethus-test-dir/base1-events.sock"));
  // Without it: where the gateway's temp directory is (TMPDIR, TEMP, TMP, then /tmp, /var/tmp, /usr/tmp).
  ::unsetenv("ZETHUS_CORE_SOCK_DIR");
  const char* tmpdir_before = std::getenv("TMPDIR");
  const std::string tmpdir_saved = tmpdir_before != nullptr ? tmpdir_before : "";
  ::setenv("TMPDIR", socket_directory().path().c_str(), 1);
  Result<PipeNames> from_temp = pipe_names("base2");
  if (tmpdir_before != nullptr) {
    ::setenv("TMPDIR", tmpdir_saved.c_str(), 1);
  } else {
    ::unsetenv("TMPDIR");
  }
  ::setenv("ZETHUS_CORE_SOCK_DIR", saved.c_str(), 1);
  ZT_REQUIRE_OK(from_temp);
  ZT_CHECK_EQ(from_temp->control, socket_directory().path() + "/base2-control.sock");
}

ZT_TEST(ipc_pipe, a_client_that_connects_writes_and_leaves_before_it_is_accepted_is_still_heard) {
  Listening l("gone");
  {
    Result<std::unique_ptr<ByteStream>> client = connect_pipe(l.name, 5000ms);
    ZT_REQUIRE_OK(client);
    ZT_REQUIRE((*client)->write_all(text("in and out"), 2000ms).status == IoStatus::Ok);
  }  // the stream is dropped: the client has gone
  std::unique_ptr<ByteStream> server = l.acceptor.take();
  ZT_REQUIRE(server != nullptr);
  ZT_CHECK(read_all(*server, 10) == text("in and out"));  // what it wrote is there to be read, then the end
  std::vector<std::uint8_t> buffer(8);
  ZT_CHECK(server->read_some(buffer, kLong).status == IoStatus::Closed);
}

ZT_TEST(ipc_pipe, the_listener_keeps_serving_after_a_client_is_refused_or_gone) {
  Listening l("steady");
  for (int i = 0; i < 20; ++i) {
    Result<std::unique_ptr<ByteStream>> flash = connect_pipe(l.name, 2000ms);
    ZT_REQUIRE_OK(flash);  // connected and dropped at once, twenty times over
  }
  for (int i = 0; i < 20; ++i) ZT_REQUIRE(l.acceptor.take() != nullptr);  // each of the twenty was accepted and handed on
  Connected c = connect_to(l);  // and the listener is still there for a client that stays
  ZT_REQUIRE(c.server->write_all(text("ok"), 2000ms).status == IoStatus::Ok);
  ZT_CHECK(read_all(*c.client, 2) == text("ok"));
}

ZT_TEST(ipc_pipe, cancel_from_many_threads_at_once_is_harmless_and_wakes_everyone) {
  // A reader and a writer wait without limit (nobody reads what the writer sends), and eight threads cancel the stream together: the way a session
  // that saw the hang-up and the destructor of the stream both do. Every waiter leaves with "closed", no descriptor is touched after it was closed,
  // and the process is still here (a write to a closed wake channel once ended it with SIGPIPE).
  Listening l("cancels");
  Connected c = connect_to(l);
  std::atomic<int> woke{0};
  std::thread reader([&] {
    std::vector<std::uint8_t> buffer(16);
    if (c.client->read_some(buffer, -1ms).status == IoStatus::Closed) ++woke;
  });
  std::thread writer([&] {
    const Bytes big(16u << 20, 0x5A);
    if (c.client->write_all(big, -1ms).status == IoStatus::Closed) ++woke;
  });
  std::this_thread::sleep_for(100ms);
  std::vector<std::thread> cancellers;
  for (int i = 0; i < 8; ++i) cancellers.emplace_back([&] { c.client->cancel(); });
  for (std::thread& t : cancellers) t.join();
  reader.join();
  writer.join();
  ZT_CHECK_EQ(woke.load(), 2);
  ZT_CHECK(c.client->read_some(std::span<std::uint8_t>(), 10ms).status != IoStatus::Ok);
}

ZT_TEST(ipc_pipe, a_listener_may_be_stopped_from_many_threads_and_from_its_own_accept_callback) {
  Result<PipeNames> names = pipe_names(unique_base("stops"));
  ZT_REQUIRE_OK(names);
  std::atomic<PipeListener*> self{nullptr};
  std::atomic<int> accepted{0};
  Result<std::unique_ptr<PipeListener>> started = PipeListener::start(names->control, [&](std::unique_ptr<ByteStream>) {
    ++accepted;
    if (PipeListener* listener = self.load()) listener->stop();  // on the listener's own thread: it only asks the loop to end
  });
  ZT_REQUIRE_OK(started);
  self.store(started->get());
  {
    Result<std::unique_ptr<ByteStream>> client = connect_pipe(names->control, 5000ms);
    ZT_REQUIRE_OK(client);
    const auto until = std::chrono::steady_clock::now() + kLong;
    while (accepted.load() == 0 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(5ms);
    ZT_CHECK_EQ(accepted.load(), 1);
  }
  std::vector<std::thread> stoppers;
  for (int i = 0; i < 6; ++i) stoppers.emplace_back([&] { (*started)->stop(); });
  for (std::thread& t : stoppers) t.join();
  ZT_CHECK_ERR(connect_pipe(names->control, 100ms), Errc::NotFound);
  ZT_CHECK(!exists(names->control));
  Acceptor again;  // and the name is free for the next listener
  ZT_CHECK_OK(PipeListener::start(names->control, again.function()));
}

#endif  // !_WIN32

// ------------------------------------------------------------------------- the whole core behind pipes

namespace {

// The server and its two listeners, on a base name of this test's own.
struct CoreOnPipes {
  PipeNames names;
  std::unique_ptr<Server> server;
  std::unique_ptr<PipeListener> control;
  std::unique_ptr<PipeListener> events;

  explicit CoreOnPipes(const char* tag, EngineConfig engine = zt::rig::engine_config(), ServerOptions options = ServerOptions{}) {
    Result<PipeNames> n = pipe_names(unique_base(tag));
    ZT_REQUIRE_OK(n);
    names = *n;
    server = std::make_unique<Server>(std::move(options), std::move(engine));
    ZT_REQUIRE_OK(server->start());
    Server* raw = server.get();
    auto c = PipeListener::start(names.control, [raw](std::unique_ptr<ByteStream> s) { raw->accept(Role::Control, std::move(s)); });
    ZT_REQUIRE_OK(c);
    control = std::move(c).value();
    auto e = PipeListener::start(names.events, [raw](std::unique_ptr<ByteStream> s) { raw->accept(Role::Events, std::move(s)); });
    ZT_REQUIRE_OK(e);
    events = std::move(e).value();
  }
  ~CoreOnPipes() {
    if (control) control->stop();
    if (events) events->stop();
    if (server) server->stop();
  }
};

// A gateway-shaped client over real pipes.
struct PipeClient {
  std::unique_ptr<ByteStream> control_stream;
  std::unique_ptr<ByteStream> events_stream;
  std::unique_ptr<Channel> control;
  std::unique_ptr<Channel> events;

  explicit PipeClient(const PipeNames& names) {
    auto c = connect_pipe(names.control, 5000ms);
    ZT_REQUIRE_OK(c);
    control_stream = std::move(c).value();
    control = std::make_unique<Channel>(*control_stream, ChannelLimits{});
    greet(*control, "control");
    auto e = connect_pipe(names.events, 5000ms);
    ZT_REQUIRE_OK(e);
    events_stream = std::move(e).value();
    events = std::make_unique<Channel>(*events_stream, ChannelLimits{});
    greet(*events, "events");
  }

  static void greet(Channel& channel, const char* what) {
    Hello hello;
    hello.implementation = std::string(kGatewayImplementation);
    hello.major = kProtocolMajor;
    hello.minor = kProtocolMinor;
    ZT_REQUIRE_OK(channel.send(MessageKind::Hello, encode_hello(hello)));
    Received got = channel.receive(kLong);
    if (got.outcome != Received::Outcome::Frame || got.envelope.kind != static_cast<std::uint32_t>(MessageKind::HelloOk)) {
      zt::fatal(__FILE__, __LINE__, std::string("no HELLO_OK on the ") + what + " channel");
    }
    Result<HelloOk> ok = decode_hello_ok(got.envelope.payload);
    ZT_REQUIRE_OK(ok);
    ZT_CHECK_EQ(std::string(find_capability(ok->capabilities, "engine_kind").value_or("")), std::string("native_core"));
  }

  Status send_command(const Command& command, const std::string& job_id = {}) {
    FrameHeader header;
    header.job_id = job_id;
    return control->send(MessageKind::Command, encode_command(command), header);
  }

  std::vector<Event> read_until(std::string_view name, std::string_view job_id = {}) {
    std::vector<Event> out;
    const auto deadline = std::chrono::steady_clock::now() + kLong;
    while (std::chrono::steady_clock::now() < deadline) {
      Received got = events->receive(200ms);
      if (got.outcome == Received::Outcome::TimedOut) continue;
      if (got.outcome != Received::Outcome::Frame || got.envelope.kind != static_cast<std::uint32_t>(MessageKind::Event)) break;
      Result<Event> e = decode_event(got.envelope.payload);
      if (!e) break;
      out.push_back(std::move(e).value());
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

Command generate_command(GenerateSpec spec) {
  Command c;
  c.body = std::move(spec);
  return c;
}

}  // namespace

ZT_TEST(ipc_pipe, a_generate_runs_through_the_core_over_real_pipes) {
  CoreOnPipes core("e2e");
  PipeClient client(core.names);
  ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 3, 7)), "bringup"));
  const std::vector<Event> events = client.read_until("job_released", "bringup");
  ZT_CHECK_EQ(names_of(events), (std::vector<std::string>{"job_started", "step_progress", "vram", "step_progress", "step_progress", "job_completed",
                                                          "job_released"}));
}

ZT_TEST(ipc_pipe, two_clients_of_one_process_over_real_pipes_stay_apart) {
  CoreOnPipes core("pair");
  PipeClient a(core.names);
  PipeClient b(core.names);  // the same process again, as the gateway's second client is
  ZT_REQUIRE_OK(a.send_command(generate_command(zt::rig::generate_spec("mock", 2, 1)), "from-a"));
  const std::vector<Event> a_events = a.read_until("job_released", "from-a");
  ZT_REQUIRE_OK(b.send_command(generate_command(zt::rig::generate_spec("mock", 2, 2)), "from-b"));
  const std::vector<Event> b_events = b.read_until("job_released", "from-b");
  for (const Event& e : a_events) ZT_CHECK_EQ(e.job_id, std::string("from-a"));
  for (const Event& e : b_events) ZT_CHECK_EQ(e.job_id, std::string("from-b"));
  ZT_CHECK(!a_events.empty() && !b_events.empty());
}

ZT_TEST(ipc_pipe, a_rejection_is_still_readable_after_the_server_hangs_up) {
  CoreOnPipes core("reject");
  auto stream = connect_pipe(core.names.control, 5000ms);
  ZT_REQUIRE_OK(stream);
  Channel channel(**stream, ChannelLimits{});
  Hello hello;
  hello.implementation = std::string(kGatewayImplementation);
  hello.major = 2;  // a protocol this core does not speak
  ZT_REQUIRE_OK(channel.send(MessageKind::Hello, encode_hello(hello)));
  Received got = channel.receive(kLong);
  ZT_REQUIRE(got.outcome == Received::Outcome::Frame);
  ZT_CHECK_EQ(got.envelope.kind, static_cast<std::uint32_t>(MessageKind::Reject));
  Result<Reject> reject = decode_reject(got.envelope.payload);
  ZT_REQUIRE_OK(reject);
  ZT_CHECK_EQ(reject->code, static_cast<std::uint32_t>(RejectCode::ProtocolMajorMismatch));
  ZT_CHECK(channel.receive(kLong).outcome == Received::Outcome::Closed);
}

ZT_TEST(ipc_pipe, a_client_that_drops_its_pipes_mid_job_cancels_the_job) {
  CoreOnPipes core("drop", zt::rig::engine_config(30ms));
  {
    PipeClient client(core.names);
    ZT_REQUIRE_OK(client.send_command(generate_command(zt::rig::generate_spec("mock", 500, 1)), "dropped"));
    ZT_REQUIRE(!client.read_until("step_progress", "dropped").empty());
    ZT_CHECK(core.server->engine().busy());
  }  // both pipes closed here
  const auto deadline = std::chrono::steady_clock::now() + kLong;
  while (core.server->engine().busy() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(10ms);
  ZT_CHECK(!core.server->engine().busy());
}

ZT_TEST(ipc_pipe, a_shutdown_command_over_real_pipes_raises_the_flag) {
  CoreOnPipes core("shutdown");
  PipeClient client(core.names);
  Command shutdown;
  shutdown.body = ShutdownCmd{true};
  ZT_REQUIRE_OK(client.send_command(shutdown));
  ZT_CHECK(!client.read_until("worker_stopped").empty());
  ZT_CHECK(core.server->wait_for_shutdown(kLong));
}

// ------------------------------------------------------------------------------------------ the command

ZT_TEST(ipc_pipe, serve_hosts_the_pipes_prints_one_ready_line_and_stops_on_shutdown) {
  // The family manifests, written where this test can name them.
  const std::filesystem::path manifest_dir = zt::scratch_dir() / "manifests";
  std::error_code ec;
  std::filesystem::create_directories(manifest_dir, ec);
  const std::string manifest_text = models::manifest_to_json(zt::rig::test_manifest());
  zt::write_file(manifest_dir / "ltx2_5_distilled.json",
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(manifest_text.data()), manifest_text.size()));

  const std::string base = unique_base("serve");
  std::ostringstream out;
  std::ostringstream err;
  std::atomic<int> code{-1};
  std::thread server([&] {
    code.store(cli::run({"serve", "--pipe-base", base, "--manifests", path_to_utf8(manifest_dir), "--step-delay-ms", "1"}, out, err));
  });

  Result<PipeNames> names = pipe_names(base);
  ZT_REQUIRE_OK(names);
  bool shut_down = false;
  {
    // The pipe exists once the core is serving; stop looking if the command has already given up.
    bool serving = false;
    const auto until = std::chrono::steady_clock::now() + kLong;
    while (!serving && code.load() < 0 && std::chrono::steady_clock::now() < until) {
      serving = connect_pipe(names->control, 100ms).ok();  // the probe connection is closed again at once
    }
    if (serving) {
      PipeClient client(*names);
      Command shutdown;
      shutdown.body = ShutdownCmd{true};
      shut_down = client.send_command(shutdown).ok() && !client.read_until("worker_stopped").empty();
    }
  }
  server.join();
  if (!shut_down) zt::record_failure(__FILE__, __LINE__, "serve exited " + std::to_string(code.load()) + "; it said: " + err.str());
  ZT_REQUIRE(shut_down);
  ZT_CHECK_EQ(code.load(), cli::kExitOk);

  // Exactly one line on stdout: the ready line, as the gateway's launcher reads it.
  const std::string line = out.str();
  ZT_REQUIRE(!line.empty() && line.back() == '\n');
  ZT_CHECK_EQ(std::count(line.begin(), line.end(), '\n'), 1);
  Result<json::Value> ready = json::parse(line);
  ZT_REQUIRE_OK(ready);
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"event"}), std::string("core_ready"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"engine_kind"}), std::string("native_core"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"protocol"}), strf("%u.%u", kProtocolMajor, kProtocolMinor));
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"backend"}), std::string("mock"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"workload"}), std::string("protocol_conformance"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"control"}), names->control);
  ZT_CHECK_EQ(zt::rig::string_at(*ready, {"events"}), names->events);
  const json::Value* produces = ready->find("produces_media");
  ZT_REQUIRE(produces != nullptr && produces->is_bool());
  ZT_CHECK(!produces->as_bool());
  const json::Value* pid = ready->find("pid");
  ZT_REQUIRE(pid != nullptr && pid->is_number());
  ZT_CHECK_EQ(pid->as_number().u64, static_cast<std::uint64_t>(current_process_id()));
  const json::Value* families = ready->find("families");
  ZT_REQUIRE(families != nullptr && families->is_array() && families->as_array().size() == 1);
  ZT_CHECK_EQ(families->as_array().front().as_string(), std::string("ltx25_distilled"));
  // The pipes are gone with the command.
  ZT_CHECK_ERR(connect_pipe(names->control, 100ms), Errc::NotFound);
}

namespace {

// A `serve` the test expects to refuse (the exit code and the words it says are the test's). A `serve` that does not refuse serves, and cli::run then never returns, so this runs it
// on a thread: when it has not returned within kRefusal it is asked to shut down, as serve_and_stop does, and the call records a failure and returns -1. A core that wrongly accepts
// what a test says it refuses therefore FAILS that test; before this, it hung it (found by a deliberate bug that made `serve` accept a stage claim it must refuse).
constexpr auto kRefusal = 5000ms;   // a refusal is made before anything is served: seconds are far more than it needs

std::string pipe_base_of(const std::vector<std::string>& args) {
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] == "--pipe-base") return args[i + 1];
  }
  return {};
}

int run_cli_refusing(const std::vector<std::string>& args, std::string* out_text = nullptr, std::string* err_text = nullptr) {
  std::ostringstream out;
  std::ostringstream err;
  std::atomic<int> code{-1};
  std::thread server([&] { code.store(cli::run(args, out, err)); });
  const auto until = std::chrono::steady_clock::now() + kRefusal;
  while (code.load() < 0 && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(10ms);
  if (code.load() < 0) {
    // It did not refuse: it is serving. Stop it so that the thread can end, then say so.
    Result<PipeNames> names = pipe_names(pipe_base_of(args));
    bool stopped = false;
    if (names.ok()) {
      const auto wait_until = std::chrono::steady_clock::now() + kLong;
      while (code.load() < 0 && !stopped && std::chrono::steady_clock::now() < wait_until) {
        if (connect_pipe(names->control, 100ms).ok()) {
          PipeClient client(*names);
          Command shutdown;
          shutdown.body = ShutdownCmd{true};
          stopped = client.send_command(shutdown).ok() && !client.read_until("worker_stopped").empty();
        }
      }
    }
    server.join();
    zt::record_failure(__FILE__, __LINE__, std::string("serve did not refuse (it ") + (stopped ? "served until it was told to stop" : "never answered") + "); it said: " + out.str());
    if (err_text != nullptr) *err_text = err.str();
    if (out_text != nullptr) *out_text = out.str();
    return -1;
  }
  server.join();
  if (out_text != nullptr) *out_text = out.str();
  if (err_text != nullptr) *err_text = err.str();
  return code.load();
}

}  // namespace

ZT_TEST(ipc_pipe, serve_refuses_a_name_that_is_already_served) {
  Listening taken("taken");
  const std::string base = base_of(taken.name);
  std::string err;
  const int code = run_cli({"serve", "--pipe-base", base}, nullptr, &err);
  ZT_CHECK_EQ(code, cli::kExitFailure);
  ZT_CHECK(contains(err, "already"));
}

ZT_TEST(ipc_pipe, serve_refuses_two_manifests_that_name_one_family_in_two_spellings) {
  const std::filesystem::path manifest_dir = zt::scratch_dir() / "manifests_twice";
  std::error_code ec;
  std::filesystem::remove_all(manifest_dir, ec);
  std::filesystem::create_directories(manifest_dir, ec);
  models::Manifest older = zt::rig::test_manifest();
  older.family = "ltx2_5_distilled";  // the spelling used before the key was settled
  const models::Manifest settled = zt::rig::test_manifest();
  const std::string older_text = models::manifest_to_json(older);
  const std::string settled_text = models::manifest_to_json(settled);
  zt::write_file(manifest_dir / "a_older.json",
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(older_text.data()), older_text.size()));
  zt::write_file(manifest_dir / "b_settled.json",
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(settled_text.data()), settled_text.size()));
  std::string err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("twice"), "--manifests", path_to_utf8(manifest_dir)}, nullptr, &err),
              cli::kExitFailure);
  ZT_CHECK(contains(err, "two manifests"));
  ZT_CHECK(contains(err, "ltx25_distilled"));
}

ZT_TEST(ipc_pipe, serve_names_a_backend_it_cannot_load_and_a_directory_that_is_not_one) {
  std::string err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("badbackend"), "--backend", "nonesuch"}, nullptr, &err), cli::kExitFailure);
  ZT_CHECK(contains(err, "nonesuch"));
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("baddir"), "--plugin-dir", "Z:/there/is/no/such/directory"}, nullptr, &err),
              cli::kExitFailure);
  ZT_CHECK(contains(err, "not a directory"));
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("badmanifests"), "--manifests", "Z:/there/is/no/such/directory"}, nullptr, &err),
              cli::kExitFailure);
}

// ------------------------------------------------------------------------------------ what the core claims

namespace {

void write_text_file(const std::filesystem::path& path, const std::string& text) {
  zt::write_file(path, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

struct ServeDirs {
  std::filesystem::path manifests;
  std::filesystem::path qualifications;
};

// A manifests directory holding the test family, and a directory of claims holding `claims` (file name, text; a name may carry a directory).
ServeDirs serve_dirs(const std::string& tag, const std::vector<std::pair<std::string, std::string>>& claims) {
  const std::filesystem::path root = zt::scratch_dir() / ("claims_" + tag);
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root / "manifests", ec);
  std::filesystem::create_directories(root / "claims", ec);
  write_text_file(root / "manifests" / "ltx2_5_distilled.json", models::manifest_to_json(zt::rig::test_manifest()));
  for (const auto& [name, text] : claims) {
    const std::filesystem::path file = root / "claims" / name;  // a name may carry a directory: "stages/t.json"
    std::filesystem::create_directories(file.parent_path(), ec);
    write_text_file(file, text);
  }
  return {root / "manifests", root / "claims"};
}

std::string claim_text(const std::string& family, const std::string& state, const std::string& backend) {
  std::string text = R"({"schema": "zethus.qualification/1", "family": ")" + family + R"(", "state": ")" + state +
                     R"(", "backend": ")" + backend + R"(")";
  if (state != "build_verified") text += R"(, "cell": "test+cell", "receipts": ["outputs/receipts/example.json"])";
  return text + "}";
}

// Runs `serve` with `args`, waits until it serves, asks it to shut down, and returns the one line it printed ("" when it
// never served).
std::string serve_and_stop(const std::vector<std::string>& args, const std::string& base) {
  std::ostringstream out;
  std::ostringstream err;
  std::atomic<int> code{-1};
  std::thread server([&] { code.store(cli::run(args, out, err)); });
  Result<PipeNames> names = pipe_names(base);
  ZT_REQUIRE_OK(names);
  bool shut_down = false;
  {
    bool serving = false;
    const auto until = std::chrono::steady_clock::now() + kLong;
    while (!serving && code.load() < 0 && std::chrono::steady_clock::now() < until) {
      serving = connect_pipe(names->control, 100ms).ok();
    }
    if (serving) {
      PipeClient client(*names);
      Command shutdown;
      shutdown.body = ShutdownCmd{true};
      shut_down = client.send_command(shutdown).ok() && !client.read_until("worker_stopped").empty();
    }
  }
  server.join();
  if (!shut_down) zt::record_failure(__FILE__, __LINE__, "serve exited " + std::to_string(code.load()) + "; it said: " + err.str());
  return shut_down ? out.str() : std::string();
}

}  // namespace

ZT_TEST(ipc_pipe, serve_refuses_a_claim_it_cannot_load_or_one_for_a_family_it_does_not_carry) {
  const ServeDirs unknown = serve_dirs("unknown", {{"x.json", claim_text("no_such_family", "build_verified", "mock")}});
  std::string unknown_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("claimunknown"), "--manifests", path_to_utf8(unknown.manifests),
                       "--qualifications", path_to_utf8(unknown.qualifications)},
                      nullptr, &unknown_err),
              cli::kExitFailure);
  ZT_CHECK(contains(unknown_err, "no_such_family"));
  ZT_CHECK(contains(unknown_err, "no manifest here carries"));

  // A state outside the ladder: the core does not start, and the file is named.
  const ServeDirs broken = serve_dirs("broken", {{"bad.json", claim_text("ltx25_distilled", "e2e_verifed", "mock")}});
  std::string broken_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("claimbroken"), "--manifests", path_to_utf8(broken.manifests),
                       "--qualifications", path_to_utf8(broken.qualifications)},
                      nullptr, &broken_err),
              cli::kExitFailure);
  ZT_CHECK(contains(broken_err, "bad.json"));
  ZT_CHECK(contains(broken_err, "is not one of"));

  std::string missing_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("claimnodir"), "--manifests", path_to_utf8(unknown.manifests),
                       "--qualifications", "Z:/there/is/no/such/directory"},
                      nullptr, &missing_err),
              cli::kExitFailure);
  ZT_CHECK(contains(missing_err, "not a directory"));
}

ZT_TEST(ipc_pipe, serve_says_in_its_ready_line_what_it_claims_and_claims_only_on_the_backend_named) {
  struct Case {
    const char* tag;
    const char* claim_backend;
    const char* advertised;
  };
  for (const Case c : {Case{"here", "mock", "e2e_verified"}, Case{"elsewhere", "hip", "build_verified"}}) {
    const ServeDirs dirs = serve_dirs(c.tag, {{"a.json", claim_text("ltx25_distilled", "e2e_verified", c.claim_backend)}});
    const std::string base = unique_base(c.tag);
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(dirs.manifests),
                                             "--qualifications", path_to_utf8(dirs.qualifications), "--step-delay-ms", "1"},
                                            base);
    ZT_REQUIRE(!line.empty());
    Result<json::Value> ready = json::parse(line);
    ZT_REQUIRE_OK(ready);
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"backend"}), std::string("mock"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx25_distilled"}), std::string(c.advertised));
  }
}

ZT_TEST(ipc_pipe, serve_takes_a_claim_for_the_text_stage_and_says_its_state_beside_the_families) {
  // IPC 1.4: the core's own Gemma 4 stage is claimed under its capability's name, "text.gemma4", by a file of the claims directory's `stages` directory. A core
  // that carries a family with the stage takes the claim and says its state in the ready line (beside the families', which a claim for the stage does not
  // lift); a claim earned on another backend does not hold; with no claim it says build_verified.
  struct Case {
    const char* tag;
    const char* claim_backend;
    const char* advertised;
  };
  for (const Case c : {Case{"stagehere", "mock", "e2e_verified"}, Case{"stageelsewhere", "hip", "build_verified"}}) {
    const ServeDirs dirs = serve_dirs(c.tag, {{"stages/t.json", claim_text("text.gemma4", "e2e_verified", c.claim_backend)}});
    const std::string base = unique_base(c.tag);
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(dirs.manifests),
                                             "--qualifications", path_to_utf8(dirs.qualifications), "--step-delay-ms", "1"},
                                            base);
    ZT_REQUIRE(!line.empty());
    Result<json::Value> ready = json::parse(line);
    ZT_REQUIRE_OK(ready);
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "text.gemma4"}), std::string(c.advertised));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));
  }
  // A family's claim beside the stage's: each is read from its own directory, and neither lifts the other.
  const ServeDirs both = serve_dirs("stageboth", {{"a.json", claim_text("ltx25_distilled", "e2e_verified", "mock")},
                                                  {"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")}});
  const std::string base_both = unique_base("stageboth");
  const std::string line_both = serve_and_stop({"serve", "--pipe-base", base_both, "--manifests", path_to_utf8(both.manifests),
                                                "--qualifications", path_to_utf8(both.qualifications), "--step-delay-ms", "1"},
                                               base_both);
  ZT_REQUIRE(!line_both.empty());
  Result<json::Value> ready_both = json::parse(line_both);
  ZT_REQUIRE_OK(ready_both);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_both, {"qualifications", "text.gemma4"}), std::string("e2e_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_both, {"qualifications", "ltx25_distilled"}), std::string("e2e_verified"));

  const ServeDirs none = serve_dirs("stagenone", {});
  const std::string base_none = unique_base("stagenone");
  const std::string line_none = serve_and_stop({"serve", "--pipe-base", base_none, "--manifests", path_to_utf8(none.manifests),
                                                "--qualifications", path_to_utf8(none.qualifications), "--step-delay-ms", "1"},
                                               base_none);
  ZT_REQUIRE(!line_none.empty());
  Result<json::Value> ready_none = json::parse(line_none);
  ZT_REQUIRE_OK(ready_none);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_none, {"qualifications", "text.gemma4"}), std::string("build_verified"));
}

ZT_TEST(ipc_pipe, serve_takes_a_claim_for_the_first_frame_stage_and_says_its_state_beside_the_text_stage_and_the_families) {
  // The core's first-frame conditioning is claimed under its capability's name, "ltx.first_frame", by a file of the same `stages` directory, the way the
  // text stage is. The two stages are claimed apart: neither lifts the other, nor the families'. A claim earned on another backend does not hold, and with
  // none the stage says build_verified.
  struct Case {
    const char* tag;
    const char* claim_backend;
    const char* advertised;
  };
  for (const Case c : {Case{"ffhere", "mock", "e2e_verified"}, Case{"ffelsewhere", "hip", "build_verified"}}) {
    const ServeDirs dirs = serve_dirs(c.tag, {{"stages/f.json", claim_text("ltx.first_frame", "e2e_verified", c.claim_backend)}});
    const std::string base = unique_base(c.tag);
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(dirs.manifests),
                                             "--qualifications", path_to_utf8(dirs.qualifications), "--step-delay-ms", "1"},
                                            base);
    ZT_REQUIRE(!line.empty());
    Result<json::Value> ready = json::parse(line);
    ZT_REQUIRE_OK(ready);
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.first_frame"}), std::string(c.advertised));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "text.gemma4"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));
  }
  // Both stages' claims and the family's, each from its own file: each says its own state.
  const ServeDirs all = serve_dirs("ffall", {{"a.json", claim_text("ltx25_distilled", "build_verified", "mock")},
                                             {"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")},
                                             {"stages/f.json", claim_text("ltx.first_frame", "operator_verified", "mock")}});
  const std::string base_all = unique_base("ffall");
  const std::string line_all = serve_and_stop({"serve", "--pipe-base", base_all, "--manifests", path_to_utf8(all.manifests),
                                               "--qualifications", path_to_utf8(all.qualifications), "--step-delay-ms", "1"},
                                              base_all);
  ZT_REQUIRE(!line_all.empty());
  Result<json::Value> ready_all = json::parse(line_all);
  ZT_REQUIRE_OK(ready_all);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "text.gemma4"}), std::string("e2e_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.first_frame"}), std::string("operator_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));

  const ServeDirs none = serve_dirs("ffnone", {});
  const std::string base_none = unique_base("ffnone");
  const std::string line_none = serve_and_stop({"serve", "--pipe-base", base_none, "--manifests", path_to_utf8(none.manifests),
                                                "--qualifications", path_to_utf8(none.qualifications), "--step-delay-ms", "1"},
                                               base_none);
  ZT_REQUIRE(!line_none.empty());
  Result<json::Value> ready_none = json::parse(line_none);
  ZT_REQUIRE_OK(ready_none);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_none, {"qualifications", "ltx.first_frame"}), std::string("build_verified"));

  // Among the families' claims it is a claim for a family no manifest carries; and where no family carried has the stage, it is refused by name.
  const ServeDirs among = serve_dirs("ffamong", {{"f.json", claim_text("ltx.first_frame", "e2e_verified", "mock")}});
  std::string among_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("ffamong"), "--manifests", path_to_utf8(among.manifests), "--qualifications",
                       path_to_utf8(among.qualifications)},
                      nullptr, &among_err),
              cli::kExitFailure);
  ZT_CHECK(contains(among_err, "ltx.first_frame"));
  ZT_CHECK(contains(among_err, "no manifest here carries"));
  const ServeDirs nostage = serve_dirs("ffnostage", {{"stages/f.json", claim_text("ltx.first_frame", "e2e_verified", "mock")}});
  models::Manifest other_family = zt::rig::test_manifest();
  other_family.family = "h3_fl2va";
  std::filesystem::remove(nostage.manifests / "ltx2_5_distilled.json");
  write_text_file(nostage.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string nostage_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("ffnostage"), "--manifests", path_to_utf8(nostage.manifests), "--qualifications",
                       path_to_utf8(nostage.qualifications)},
                      nullptr, &nostage_err),
              cli::kExitFailure);
  ZT_CHECK(contains(nostage_err, "ltx.first_frame"));
  ZT_CHECK(contains(nostage_err, "names a first-frame stage that no family carried here has"));
  // and a text stage's claim in the same place is still the text stage's own refusal, not this one's
  const ServeDirs text_only = serve_dirs("fftextonly", {{"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")}});
  std::filesystem::remove(text_only.manifests / "ltx2_5_distilled.json");
  write_text_file(text_only.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string text_only_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("fftextonly"), "--manifests", path_to_utf8(text_only.manifests), "--qualifications",
                       path_to_utf8(text_only.qualifications)},
                      nullptr, &text_only_err),
              cli::kExitFailure);
  ZT_CHECK(contains(text_only_err, "names a text stage that no family carried here has"));
  ZT_CHECK(!contains(text_only_err, "first-frame stage"));
}

ZT_TEST(ipc_pipe, serve_takes_a_claim_for_the_last_frame_stage_and_says_its_state_apart_from_the_first_frame_the_text_stage_and_the_families) {
  // The core's last-frame conditioning is claimed under its capability's name, "ltx.last_frame", by a file of the same `stages` directory. It is claimed apart
  // from the first frame's, the text stage's and the families': none lifts it and it lifts none. A claim earned on another backend does not hold, and with none
  // the stage says build_verified.
  struct Case {
    const char* tag;
    const char* claim_backend;
    const char* advertised;
  };
  for (const Case c : {Case{"lfhere", "mock", "e2e_verified"}, Case{"lfelsewhere", "hip", "build_verified"}}) {
    const ServeDirs dirs = serve_dirs(c.tag, {{"stages/l.json", claim_text("ltx.last_frame", "e2e_verified", c.claim_backend)}});
    const std::string base = unique_base(c.tag);
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(dirs.manifests),
                                             "--qualifications", path_to_utf8(dirs.qualifications), "--step-delay-ms", "1"},
                                            base);
    ZT_REQUIRE(!line.empty());
    Result<json::Value> ready = json::parse(line);
    ZT_REQUIRE_OK(ready);
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.last_frame"}), std::string(c.advertised));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.first_frame"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "text.gemma4"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));
  }
  // All three stages' claims and the family's, each from its own file: each says its own state.
  const ServeDirs all = serve_dirs("lfall", {{"a.json", claim_text("ltx25_distilled", "build_verified", "mock")},
                                             {"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")},
                                             {"stages/f.json", claim_text("ltx.first_frame", "operator_verified", "mock")},
                                             {"stages/l.json", claim_text("ltx.last_frame", "graph_verified", "mock")}});
  const std::string base_all = unique_base("lfall");
  const std::string line_all = serve_and_stop({"serve", "--pipe-base", base_all, "--manifests", path_to_utf8(all.manifests),
                                               "--qualifications", path_to_utf8(all.qualifications), "--step-delay-ms", "1"},
                                              base_all);
  ZT_REQUIRE(!line_all.empty());
  Result<json::Value> ready_all = json::parse(line_all);
  ZT_REQUIRE_OK(ready_all);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "text.gemma4"}), std::string("e2e_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.first_frame"}), std::string("operator_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.last_frame"}), std::string("graph_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));

  const ServeDirs none = serve_dirs("lfnone", {});
  const std::string base_none = unique_base("lfnone");
  const std::string line_none = serve_and_stop({"serve", "--pipe-base", base_none, "--manifests", path_to_utf8(none.manifests),
                                                "--qualifications", path_to_utf8(none.qualifications), "--step-delay-ms", "1"},
                                               base_none);
  ZT_REQUIRE(!line_none.empty());
  Result<json::Value> ready_none = json::parse(line_none);
  ZT_REQUIRE_OK(ready_none);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_none, {"qualifications", "ltx.last_frame"}), std::string("build_verified"));

  // Among the families' claims it is a claim for a family no manifest carries; and where no family carried has the stage, it is refused by name.
  const ServeDirs among = serve_dirs("lfamong", {{"l.json", claim_text("ltx.last_frame", "e2e_verified", "mock")}});
  std::string among_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("lfamong"), "--manifests", path_to_utf8(among.manifests), "--qualifications",
                       path_to_utf8(among.qualifications)},
                      nullptr, &among_err),
              cli::kExitFailure);
  ZT_CHECK(contains(among_err, "ltx.last_frame"));
  ZT_CHECK(contains(among_err, "no manifest here carries"));
  const ServeDirs nostage = serve_dirs("lfnostage", {{"stages/l.json", claim_text("ltx.last_frame", "e2e_verified", "mock")}});
  models::Manifest other_family = zt::rig::test_manifest();
  other_family.family = "h3_fl2va";
  std::filesystem::remove(nostage.manifests / "ltx2_5_distilled.json");
  write_text_file(nostage.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string nostage_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("lfnostage"), "--manifests", path_to_utf8(nostage.manifests), "--qualifications",
                       path_to_utf8(nostage.qualifications)},
                      nullptr, &nostage_err),
              cli::kExitFailure);
  ZT_CHECK(contains(nostage_err, "ltx.last_frame"));
  ZT_CHECK(contains(nostage_err, "names a last-frame stage that no family carried here has"));
  // and the first frame's claim in the same place is the first frame's own refusal, not this one's
  const ServeDirs first_only = serve_dirs("lffirstonly", {{"stages/f.json", claim_text("ltx.first_frame", "e2e_verified", "mock")}});
  std::filesystem::remove(first_only.manifests / "ltx2_5_distilled.json");
  write_text_file(first_only.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string first_only_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("lffirstonly"), "--manifests", path_to_utf8(first_only.manifests), "--qualifications",
                       path_to_utf8(first_only.qualifications)},
                      nullptr, &first_only_err),
              cli::kExitFailure);
  ZT_CHECK(contains(first_only_err, "names a first-frame stage that no family carried here has"));
  ZT_CHECK(!contains(first_only_err, "last-frame stage"));
}

ZT_TEST(ipc_pipe, serve_takes_a_claim_for_the_picture_stage_and_says_its_state_apart_from_the_other_stages_and_the_families) {
  // The core's own picture encoder (IPC 1.7) is claimed under its capability's name, "ltx.picture_encode", by a file of the same `stages` directory. It is claimed
  // apart from the first frame's, the last frame's, the text stage's and the families': none lifts it and it lifts none. A claim earned on another backend does not
  // hold, and with none the stage says build_verified.
  struct Case {
    const char* tag;
    const char* claim_backend;
    const char* advertised;
  };
  for (const Case c : {Case{"pehere", "mock", "e2e_verified"}, Case{"peelsewhere", "hip", "build_verified"}}) {
    const ServeDirs dirs = serve_dirs(c.tag, {{"stages/p.json", claim_text("ltx.picture_encode", "e2e_verified", c.claim_backend)}});
    const std::string base = unique_base(c.tag);
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(dirs.manifests),
                                             "--qualifications", path_to_utf8(dirs.qualifications), "--step-delay-ms", "1"},
                                            base);
    ZT_REQUIRE(!line.empty());
    Result<json::Value> ready = json::parse(line);
    ZT_REQUIRE_OK(ready);
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.picture_encode"}), std::string(c.advertised));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.first_frame"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx.last_frame"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "text.gemma4"}), std::string("build_verified"));
    ZT_CHECK_EQ(zt::rig::string_at(*ready, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));
  }
  // All four stages' claims and the family's, each from its own file: each says its own state.
  const ServeDirs all = serve_dirs("peall", {{"a.json", claim_text("ltx25_distilled", "build_verified", "mock")},
                                             {"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")},
                                             {"stages/f.json", claim_text("ltx.first_frame", "operator_verified", "mock")},
                                             {"stages/l.json", claim_text("ltx.last_frame", "graph_verified", "mock")},
                                             {"stages/p.json", claim_text("ltx.picture_encode", "operator_verified", "mock")}});
  const std::string base_all = unique_base("peall");
  const std::string line_all = serve_and_stop({"serve", "--pipe-base", base_all, "--manifests", path_to_utf8(all.manifests),
                                               "--qualifications", path_to_utf8(all.qualifications), "--step-delay-ms", "1"},
                                              base_all);
  ZT_REQUIRE(!line_all.empty());
  Result<json::Value> ready_all = json::parse(line_all);
  ZT_REQUIRE_OK(ready_all);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "text.gemma4"}), std::string("e2e_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.first_frame"}), std::string("operator_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.last_frame"}), std::string("graph_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx.picture_encode"}), std::string("operator_verified"));
  ZT_CHECK_EQ(zt::rig::string_at(*ready_all, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));

  const ServeDirs none = serve_dirs("penone", {});
  const std::string base_none = unique_base("penone");
  const std::string line_none = serve_and_stop({"serve", "--pipe-base", base_none, "--manifests", path_to_utf8(none.manifests),
                                                "--qualifications", path_to_utf8(none.qualifications), "--step-delay-ms", "1"},
                                               base_none);
  ZT_REQUIRE(!line_none.empty());
  Result<json::Value> ready_none = json::parse(line_none);
  ZT_REQUIRE_OK(ready_none);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_none, {"qualifications", "ltx.picture_encode"}), std::string("build_verified"));

  // Among the families' claims it is a claim for a family no manifest carries; and where no family carried has the stage, it is refused by name.
  const ServeDirs among = serve_dirs("peamong", {{"p.json", claim_text("ltx.picture_encode", "e2e_verified", "mock")}});
  std::string among_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("peamong"), "--manifests", path_to_utf8(among.manifests), "--qualifications",
                       path_to_utf8(among.qualifications)},
                      nullptr, &among_err),
              cli::kExitFailure);
  ZT_CHECK(contains(among_err, "ltx.picture_encode"));
  ZT_CHECK(contains(among_err, "no manifest here carries"));
  const ServeDirs nostage = serve_dirs("penostage", {{"stages/p.json", claim_text("ltx.picture_encode", "e2e_verified", "mock")}});
  models::Manifest other_family = zt::rig::test_manifest();
  other_family.family = "h3_fl2va";
  std::filesystem::remove(nostage.manifests / "ltx2_5_distilled.json");
  write_text_file(nostage.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string nostage_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("penostage"), "--manifests", path_to_utf8(nostage.manifests), "--qualifications",
                       path_to_utf8(nostage.qualifications)},
                      nullptr, &nostage_err),
              cli::kExitFailure);
  ZT_CHECK(contains(nostage_err, "ltx.picture_encode"));
  ZT_CHECK(contains(nostage_err, "names a picture-encoder stage that no family carried here has"));
  // and the last frame's claim in the same place is the last frame's own refusal, not this one's
  const ServeDirs last_only = serve_dirs("pelastonly", {{"stages/l.json", claim_text("ltx.last_frame", "e2e_verified", "mock")}});
  std::filesystem::remove(last_only.manifests / "ltx2_5_distilled.json");
  write_text_file(last_only.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string last_only_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("pelastonly"), "--manifests", path_to_utf8(last_only.manifests), "--qualifications",
                       path_to_utf8(last_only.qualifications)},
                      nullptr, &last_only_err),
              cli::kExitFailure);
  ZT_CHECK(contains(last_only_err, "names a last-frame stage that no family carried here has"));
  ZT_CHECK(!contains(last_only_err, "picture-encoder stage"));
}

ZT_TEST(ipc_pipe, serve_refuses_a_stage_claim_it_cannot_place_and_a_stage_claim_that_sits_among_the_families) {
  // The stage's claim sitting among the families' is a claim for a family no manifest carries: that is the loader's old word, which is why a core built
  // before the stages (which reads that directory and no other) is never given a stage's claim there.
  const ServeDirs among = serve_dirs("stageamong", {{"t.json", claim_text("text.gemma4", "e2e_verified", "mock")}});
  std::string among_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("stageamong"), "--manifests", path_to_utf8(among.manifests), "--qualifications",
                       path_to_utf8(among.qualifications)},
                      nullptr, &among_err),
              cli::kExitFailure);
  ZT_CHECK(contains(among_err, "text.gemma4"));
  ZT_CHECK(contains(among_err, "no manifest here carries"));

  // A stage this core does not have, in the stages directory: refused by name.
  const ServeDirs other = serve_dirs("stageother", {{"stages/x.json", claim_text("text.no_such_stage", "build_verified", "mock")}});
  std::string other_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("stageother"), "--manifests", path_to_utf8(other.manifests), "--qualifications",
                       path_to_utf8(other.qualifications)},
                      nullptr, &other_err),
              cli::kExitFailure);
  ZT_CHECK(contains(other_err, "text.no_such_stage"));
  ZT_CHECK(contains(other_err, "stage this core does not have"));

  // A stage claim that does not load stops the core, and the file is named, as a family's does.
  const ServeDirs broken = serve_dirs("stagebroken", {{"stages/t.json", claim_text("text.gemma4", "e2e_verifed", "mock")}});
  std::string broken_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("stagebroken"), "--manifests", path_to_utf8(broken.manifests), "--qualifications",
                       path_to_utf8(broken.qualifications)},
                      nullptr, &broken_err),
              cli::kExitFailure);
  ZT_CHECK(contains(broken_err, "t.json"));
  ZT_CHECK(contains(broken_err, "is not one of"));

  // The text stage's claim where no family carried has the stage: a manifests directory that holds only a family without it.
  const ServeDirs nostage = serve_dirs("stagenone2", {{"stages/t.json", claim_text("text.gemma4", "e2e_verified", "mock")}});
  models::Manifest other_family = zt::rig::test_manifest();
  other_family.family = "h3_fl2va";
  std::filesystem::remove(nostage.manifests / "ltx2_5_distilled.json");
  write_text_file(nostage.manifests / "h3_fl2va.json", models::manifest_to_json(other_family));
  std::string nostage_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("stagenone2"), "--manifests", path_to_utf8(nostage.manifests), "--qualifications",
                       path_to_utf8(nostage.qualifications)},
                      nullptr, &nostage_err),
              cli::kExitFailure);
  ZT_CHECK(contains(nostage_err, "text.gemma4"));
  ZT_CHECK(contains(nostage_err, "no family carried here has"));
}

ZT_TEST(ipc_pipe, serve_finds_the_claims_beside_the_manifests_and_says_build_verified_without_any) {
  // No claims anywhere: every carried family is claimed at the baseline.
  const ServeDirs none = serve_dirs("none", {});
  std::filesystem::remove_all(none.qualifications);
  const std::string base_none = unique_base("none");
  const std::string line_none = serve_and_stop({"serve", "--pipe-base", base_none, "--manifests", path_to_utf8(none.manifests)}, base_none);
  ZT_REQUIRE(!line_none.empty());
  Result<json::Value> ready_none = json::parse(line_none);
  ZT_REQUIRE_OK(ready_none);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_none, {"qualifications", "ltx25_distilled"}), std::string("build_verified"));

  // A `qualification` directory beside the manifests directory is found without being named.
  const std::filesystem::path root = zt::scratch_dir() / "claims_beside";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root / "manifests", ec);
  std::filesystem::create_directories(root / "qualification", ec);
  write_text_file(root / "manifests" / "ltx2_5_distilled.json", models::manifest_to_json(zt::rig::test_manifest()));
  write_text_file(root / "qualification" / "a.json", claim_text("ltx25_distilled", "e2e_verified", "mock"));
  const std::string base_beside = unique_base("beside");
  const std::string line_beside =
      serve_and_stop({"serve", "--pipe-base", base_beside, "--manifests", path_to_utf8(root / "manifests")}, base_beside);
  ZT_REQUIRE(!line_beside.empty());
  Result<json::Value> ready_beside = json::parse(line_beside);
  ZT_REQUIRE_OK(ready_beside);
  ZT_CHECK_EQ(zt::rig::string_at(*ready_beside, {"qualifications", "ltx25_distilled"}), std::string("e2e_verified"));
}

// ------------------------------------------------------------------------- what the families declare for adapters

namespace {

std::string adapter_declaration_text(const std::string& family, bool compatible) {
  return std::string(R"({"schema": "zethus.native.adapters/1", "family": ")") + family + R"(", "lora_compatible": )" +
         (compatible ? R"(true, "supported_ranks": [8, 16, 32, 64])" : "false") + "}";
}

// A manifests directory holding the test family, with an `adapters` directory inside it holding `declarations` (file name, text).
// The directory is made only when there is something to put in it.
std::filesystem::path adapter_manifests(const std::string& tag, const std::vector<std::pair<std::string, std::string>>& declarations) {
  const std::filesystem::path root = zt::scratch_dir() / ("adapters_" + tag);
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root / "manifests", ec);
  write_text_file(root / "manifests" / "ltx2_5_distilled.json", models::manifest_to_json(zt::rig::test_manifest()));
  if (!declarations.empty()) std::filesystem::create_directories(root / "manifests" / "adapters", ec);
  for (const auto& [name, text] : declarations) write_text_file(root / "manifests" / "adapters" / name, text);
  return root / "manifests";
}

// The families the ready line lists as declaring adapter support.
std::vector<std::string> adapter_families_of(const std::string& line) {
  Result<json::Value> ready = json::parse(line);
  ZT_REQUIRE_OK(ready);
  const json::Value* list = ready->find("adapter_families");
  ZT_REQUIRE(list != nullptr && list->is_array());
  std::vector<std::string> out;
  for (const json::Value& family : list->as_array()) out.push_back(family.as_string());
  return out;
}

}  // namespace

ZT_TEST(ipc_pipe, serve_lists_in_its_ready_line_the_families_that_declare_adapter_support) {
  // A declaration beside the manifests, under the older spelling of the family: the settled key is what is listed.
  {
    const std::filesystem::path manifests = adapter_manifests("yes", {{"ltx25_distilled.json", adapter_declaration_text("ltx2_5_distilled", true)}});
    const std::string base = unique_base("adyes");
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(manifests)}, base);
    ZT_REQUIRE(!line.empty());
    ZT_CHECK_EQ(adapter_families_of(line), (std::vector<std::string>{"ltx25_distilled"}));
  }
  // A family that declares itself incompatible is declared, and not listed.
  {
    const std::filesystem::path manifests = adapter_manifests("no", {{"ltx25_distilled.json", adapter_declaration_text("ltx25_distilled", false)}});
    const std::string base = unique_base("adno");
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(manifests)}, base);
    ZT_REQUIRE(!line.empty());
    ZT_CHECK(adapter_families_of(line).empty());
  }
  // No `adapters` directory at all is not an error: no family declares adapter support.
  {
    const std::filesystem::path manifests = adapter_manifests("none", {});
    const std::string base = unique_base("adnone");
    const std::string line = serve_and_stop({"serve", "--pipe-base", base, "--manifests", path_to_utf8(manifests)}, base);
    ZT_REQUIRE(!line.empty());
    ZT_CHECK(adapter_families_of(line).empty());
  }
}

ZT_TEST(ipc_pipe, serve_refuses_an_adapter_declaration_it_cannot_load_or_one_for_a_family_it_does_not_carry) {
  const std::filesystem::path unknown = adapter_manifests("unknown", {{"x.json", adapter_declaration_text("no_such_family", true)}});
  std::string unknown_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("adunknown"), "--manifests", path_to_utf8(unknown)}, nullptr, &unknown_err),
              cli::kExitFailure);
  ZT_CHECK(contains(unknown_err, "no_such_family"));
  ZT_CHECK(contains(unknown_err, "no manifest here carries"));

  // A key the schema does not have: the core does not start, and the file is named.
  const std::filesystem::path broken = adapter_manifests(
      "broken", {{"bad.json", R"({"schema": "zethus.native.adapters/1", "family": "ltx25_distilled", "lora_compatible": true, "ranks": [8]})"}});
  std::string broken_err;
  ZT_CHECK_EQ(run_cli_refusing({"serve", "--pipe-base", unique_base("adbroken"), "--manifests", path_to_utf8(broken)}, nullptr, &broken_err),
              cli::kExitFailure);
  ZT_CHECK(contains(broken_err, "bad.json"));
  ZT_CHECK(contains(broken_err, "unknown field 'ranks'"));
}

#endif  // ZT_HAS_TRANSPORT
