// The core's last word (cli::install_terminate_report). A process that ends through std::terminate or abort() says why on stderr, in the core's log, and ends with cli::kExitTerminate, on whatever thread it ends; without the handler
// it ends with the build's own status and no word. The two child cases run this program again as a child (the environment variable tells the two apart), with the handler installed in the child's main thread and the end on ANOTHER thread, and
// read what the child wrote and the status it ended with. CPU only: no engine, no backend, no plugin.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "zethus/core/cli.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

namespace {

constexpr const char* kChildVariable = "ZETHUS_TEST_TERMINATE_CHILD";

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

void set_variable(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value);  // an empty value removes the variable
#else
  if (*value != '\0') {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

// A child that has no handler (a build without the fix) must leave no crash dialog and no report behind. These lines do not take the signal away: abort() raises SIGABRT whenever a handler is installed, whatever the abort
// behaviour says, so a child that has the handler still reaches it.
void keep_the_crash_quiet() {
#if defined(_WIN32)
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
  _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
}

std::string read_all(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct ChildRun {
  int status{-1};
  std::string text;  // what the child wrote to stdout and stderr
};

// Runs this program again, filtered to the one case whose name holds `filter`, with the child variable set for the run only (the other cases of this process must not see it).
ChildRun run_child(const std::string& filter) {
  const std::filesystem::path report = std::filesystem::temp_directory_path() / ("zethus_terminate_report_" + filter + ".txt");
  std::error_code ignored;
  std::filesystem::remove(report, ignored);
  std::string command = "\"" + zethus::path_to_utf8(zethus::executable_path()) + "\" terminate_report." + filter + " > \"" + zethus::path_to_utf8(report) + "\" 2>&1";
#if defined(_WIN32)
  command = "\"" + command + "\"";  // cmd /c drops one pair of outer quotes, so the quoted program path survives
#endif
  ChildRun run;
  set_variable(kChildVariable, "1");
  run.status = std::system(command.c_str());
  set_variable(kChildVariable, "");
  run.text = read_all(report);
  return run;
}

}  // namespace

// An exception that leaves a std::thread where nothing catches it: the handler was installed by the child's main thread, and the end is on another thread, which has no terminate handler of its own on this runtime.
ZT_TEST(terminate_report, a_throw_on_a_thread_that_nothing_catches_is_reported_and_ends_the_process_with_the_terminate_status) {
  if (std::getenv(kChildVariable) != nullptr) {
    keep_the_crash_quiet();
    zethus::cli::install_terminate_report();
    std::thread([] { throw std::runtime_error("the child threw where nothing catches"); }).join();
    return;
  }
  const ChildRun child = run_child("a_throw_on_a_thread");
  ZT_CHECK_EQ(child.status, zethus::cli::kExitTerminate);                    // its own status: not 3, not the fast-fail status, not a failure
  ZT_CHECK(contains(child.text, "[core] terminate:"));                      // it spoke first, in the core's log style
  ZT_CHECK(contains(child.text, "the child threw where nothing catches"));  // naming the exception
  ZT_CHECK(contains(child.text, "the core ends here"));
}

// An abort on a thread, with no exception thrown: the same route, the same status, and the line says that no exception is current. It does not depend on the exception being readable inside the handler.
ZT_TEST(terminate_report, an_abort_on_a_thread_is_reported_with_no_exception_and_ends_the_process_with_the_terminate_status) {
  if (std::getenv(kChildVariable) != nullptr) {
    keep_the_crash_quiet();
    zethus::cli::install_terminate_report();
    std::thread([] { std::abort(); }).join();
    return;
  }
  const ChildRun child = run_child("an_abort_on_a_thread");
  ZT_CHECK_EQ(child.status, zethus::cli::kExitTerminate);
  ZT_CHECK(contains(child.text, "[core] terminate:"));
  ZT_CHECK(contains(child.text, "no exception is current"));
}

// The status is a status of its own: none of the codes the process already ends with.
ZT_TEST(terminate_report, the_terminate_status_is_none_of_the_statuses_the_process_already_ends_with) {
  // The statuses are read out of an array so that no condition below is a constant one (the build warns on those, as an error).
  const unsigned int taken[] = {
      static_cast<unsigned int>(zethus::cli::kExitOk),
      static_cast<unsigned int>(zethus::cli::kExitFailure),
      static_cast<unsigned int>(zethus::cli::kExitUsage),
      3u,            // what the C runtime's abort ends with when it is not asked to report a fault
      77u,           // the status the test programs end with when they skip
      0xC0000409u};  // the fast-fail status of an unhandled terminate on Windows
  for (const unsigned int status : taken) {
    ZT_CHECK(static_cast<unsigned int>(zethus::cli::kExitTerminate) != status);
  }
}
