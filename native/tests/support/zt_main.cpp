#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "zt_test.hpp"

namespace zt {

namespace {

int g_failures_in_case = 0;
const char* g_current_case = "";
bool g_needs_gpu_lease = false;

}  // namespace

std::vector<TestCase>& registry() {
  static std::vector<TestCase> cases;
  return cases;
}

std::string format_double(double v) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

void record_failure(const char* file, int line, const std::string& message) {
  ++g_failures_in_case;
  std::fprintf(stderr, "    %s:%d: %s\n", file, line, message.c_str());
}

void fatal(const char* file, int line, const std::string& message) {
  record_failure(file, line, message);
  throw FatalFailure{};
}

void require_gpu_lease() { g_needs_gpu_lease = true; }

bool gpu_lease_held() {
  const char* v = std::getenv("ZETHUS_GPU_LEASE_HELD");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

}  // namespace zt

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // a GPU run that dies keeps every line it printed (Ruling 929 bisect discipline)
  std::string filter;
  bool list_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--list") {
      list_only = true;
    } else if (arg == "--help" || arg == "-h") {
      std::printf("usage: %s [--list] [substring of suite.name]\n", argv[0]);
      return 0;
    } else {
      filter = arg;
    }
  }

  auto& cases = zt::registry();
  if (list_only) {
    for (const auto& c : cases) std::printf("%s.%s\n", c.suite, c.name);
    return 0;
  }

  if (zt::g_needs_gpu_lease && !zt::gpu_lease_held()) {
    std::printf("SKIPPED: this binary touches a GPU and no lease is held (ZETHUS_GPU_LEASE_HELD != 1). "
                "Run it through native/tools/run_gpu_gemm_check.ps1.\n");
    return 77;
  }

  int run = 0;
  int failed = 0;
  int skipped = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto& c : cases) {
    const std::string full = std::string(c.suite) + "." + c.name;
    if (!filter.empty() && full.find(filter) == std::string::npos) continue;
    ++run;
    zt::g_current_case = c.name;
    zt::g_failures_in_case = 0;
    std::printf("[ RUN    ] %s\n", full.c_str());
    std::fflush(stdout);
    bool was_skipped = false;
    try {
      c.fn();
    } catch (const zt::FatalFailure&) {
      // already recorded
    } catch (const zt::SkipTest& s) {
      was_skipped = true;
      std::printf("[ SKIPPED] %s (%s)\n", full.c_str(), s.reason.c_str());
    } catch (const std::exception& e) {
      zt::record_failure(__FILE__, __LINE__, std::string("unexpected exception: ") + e.what());
    } catch (...) {
      zt::record_failure(__FILE__, __LINE__, "unexpected non-standard exception");
    }
    if (was_skipped && zt::g_failures_in_case == 0) {
      ++skipped;
    } else if (zt::g_failures_in_case == 0) {
      std::printf("[     OK ] %s\n", full.c_str());
    } else {
      ++failed;
      std::printf("[ FAILED ] %s (%d failed check%s)\n", full.c_str(), zt::g_failures_in_case,
                  zt::g_failures_in_case == 1 ? "" : "s");
    }
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  if (run == 0) {
    std::printf("no test matched '%s'\n", filter.c_str());
    return 1;
  }
  std::printf("%d test%s run, %d failed, %d skipped (%.2f s)\n", run, run == 1 ? "" : "s", failed, skipped, secs);
  if (failed != 0) return 1;
  return skipped == run ? 77 : 0;
}
