// zethus-core: command-line entry point. All behaviour lives in cli.cpp so tests can drive it.
#include <iostream>
#include <string>
#include <vector>

#include "zethus/core/cli.hpp"
#include "zethus/runtime/paths.hpp"

#if defined(_WIN32)
#include <windows.h>

// Arguments arrive as UTF-16 and are handed on as UTF-8, so a path with non-ASCII characters is not
// mangled by the process's ANSI code page.
int wmain(int argc, wchar_t** argv) {
  zethus::cli::install_terminate_report();
  SetConsoleOutputCP(CP_UTF8);
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.push_back(zethus::path_to_utf8(std::filesystem::path(argv[i])));
  return zethus::cli::run(args, std::cout, std::cerr);
}
#else
int main(int argc, char** argv) {
  zethus::cli::install_terminate_report();
  std::vector<std::string> args(argv + 1, argv + argc);
  return zethus::cli::run(args, std::cout, std::cerr);
}
#endif
