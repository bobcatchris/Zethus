// The zethus-core command line: inspection and verification of checkpoint files and of the manifest
// that pins them. It is a thin layer over the libraries so the same code paths run under test.
//
//   zethus-core version
//   zethus-core inspect <file.safetensors> [--tensors] [--json]
//   zethus-core bind <file.safetensors> --component <id> [--list]
//   zethus-core hash <file>
//   zethus-core manifest seed [--ckpts <dir>] [--out <file>] [--file-digest]
//   zethus-core manifest verify [--manifest <file>] [--ckpts <dir>] [--file-digest]
//   zethus-core components
//   zethus-core backends [--plugin-dir <dir>] [--json]
//   zethus-core serve [--pipe-base <name>] [--backend <name>] [--plugin-dir <dir>] [--manifests <dir>] ...
//   zethus-core generate --model <id> [--prompt <text>] [--backend <name>] [--plugin-dir <dir>] ...
//
// Exit status: 0 success, 1 the operation failed or found a difference, 2 the command line is wrong, 70 the terminate path.
// Only `serve` and `generate` create a backend context. A backend that runs on an accelerator is refused there unless the GPU
// lease is held (ZETHUS_GPU_LEASE_HELD=1); every other command touches no GPU and loads no vendor runtime.
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace zethus::cli {

inline constexpr int kExitOk = 0;
inline constexpr int kExitFailure = 1;
inline constexpr int kExitUsage = 2;
// Z-810: the terminate path's declared exit. A core that ends through its own terminate handler (an
// uncaught exception or an abort it could not turn into a job failure) reports this status, so the
// gateway's exit words (backend/app/engine/ipc/native_client.py, CORE_EXIT_WORDS) can name the number.
inline constexpr int kExitTerminate = 70;

// The last word of the process (Z-810). Once installed, a process that ends through std::terminate or abort() puts one line on stderr (the core's log) and ends with kExitTerminate, on whatever thread it ends: the line names the exception that
// is current on the aborted thread, or says that none is. It is ONE process-wide route, SIGABRT, installed once: std::set_terminate keeps its handler per thread on this runtime, so a handler installed in main would not speak for a std::thread. Without it the process
// ends with the runtime's own status (0xC0000409) and no word. It takes none of the core's locks and starts no thread, because it runs wherever the process was aborted. main installs it first thing; a test installs it in a child.
void install_terminate_report() noexcept;

// args excludes the program name and is UTF-8.
int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace zethus::cli
