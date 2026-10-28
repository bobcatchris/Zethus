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
//
// Exit status: 0 success, 1 the operation failed or found a difference, 2 the command line is wrong.
// Nothing here touches a GPU or loads a vendor runtime.
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace zethus::cli {

inline constexpr int kExitOk = 0;
inline constexpr int kExitFailure = 1;
inline constexpr int kExitUsage = 2;

// args excludes the program name and is UTF-8.
int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace zethus::cli
