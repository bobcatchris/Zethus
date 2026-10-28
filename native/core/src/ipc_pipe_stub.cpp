// The transport on platforms without named pipes: it says so, and nothing else. The protocol layers run here
// all the same, against in-memory streams, so every rule of the protocol is tested on every platform.
#include <cstdlib>
#include <string>

#include "zethus/core/ipc/pipe.hpp"

namespace zethus::ipc {

namespace {

Error unsupported() {
  return make_error(Errc::Unsupported,
                    "named pipes exist only on Windows, and the core has no other transport yet: it cannot serve the "
                    "gateway on this platform");
}

}  // namespace

bool pipes_supported() noexcept { return false; }

Result<PipeNames> pipe_names(std::string_view base) {
  if (base.empty() || base.size() > 96) return make_error(Errc::InvalidArgument, "a pipe base name is 1 to 96 characters");
  for (char c : base) {
    const bool allowed = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    if (!allowed) return make_error(Errc::InvalidArgument, "a pipe base name uses letters, digits, '.', '_' and '-' only");
  }
  // The names the gateway's own transport would use here (a unix-domain socket per channel); nothing listens on
  // them, and the core does not serve there.
  const char* dir = std::getenv("ZETHUS_CORE_SOCK_DIR");
  if (dir == nullptr || *dir == '\0') dir = std::getenv("TMPDIR");
  if (dir == nullptr || *dir == '\0') dir = "/tmp";
  const std::string prefix = std::string(dir) + "/" + std::string(base);
  return PipeNames{prefix + "-control.sock", prefix + "-events.sock"};
}

Result<std::unique_ptr<PipeListener>> PipeListener::start(const std::string& /*pipe_name*/, AcceptFn /*on_accept*/) {
  return unsupported();
}

Result<std::unique_ptr<ByteStream>> connect_pipe(const std::string& /*pipe_name*/, std::chrono::milliseconds /*timeout*/) {
  return unsupported();
}

}  // namespace zethus::ipc
