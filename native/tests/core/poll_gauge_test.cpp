// The poll gauge (host::PollGauge, poll_gauge.hpp) by itself, with callbacks the test owns, so that what each job's file says is worked out here rather than
// read back from a pipeline: it is inert without ZETHUS_POLL_GAUGE; a file it is told to write is written over when the job ends; a directory it is told to
// write gives every job a file of its own, numbered in the order the jobs began (Z-267: a cell's four legs run through one core, and a single file keeps only
// the last of them); the file says how many asks each phase made, where the longest stretch between two asks lay, and where a cancel was seen; and the gauge
// asks nothing of its own and changes nothing the job is told.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "zethus/core/poll_gauge.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/formats/json.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::host;

namespace {

// An environment variable for the length of a scope (an empty value removes it).
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) { set(value); }
  ~ScopedEnv() { set(""); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

// The three callbacks both pipelines hand the gauge, in the shapes they have there.
struct Callbacks {
  std::function<void(const char* phase)> phase;
  std::function<void(std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double step_seconds)> step;
  std::function<bool()> cancelled;
};

// A fresh directory under the test's scratch, empty.
std::filesystem::path fresh_dir(const char* name) {
  const std::filesystem::path dir = zt::scratch_dir() / "poll_gauge" / name;
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  return dir;
}

json::Value read_gauge(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  ZT_REQUIRE(doc->is_object());
  return std::move(doc).value();
}

// The files of a directory, by name.
std::vector<std::filesystem::path> files_of(const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) files.push_back(entry.path());
  std::sort(files.begin(), files.end());
  return files;
}

// The number in "poll_gauge_0007.json" (-1 for a name that is not of that form).
int number_of(const std::filesystem::path& file) {
  const std::string name = file.filename().string();
  const std::string head = "poll_gauge_";
  const std::string tail = ".json";
  if (name.size() != head.size() + 4 + tail.size() || name.compare(0, head.size(), head) != 0 || name.compare(name.size() - tail.size(), tail.size(), tail) != 0) {
    return -1;
  }
  int value = 0;
  for (std::size_t i = head.size(); i < head.size() + 4; ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
    value = value * 10 + (name[i] - '0');
  }
  return value;
}

// One job's worth of asks: `asks` asks of `cancelled`, each from a place of its own name, the gauge between the job and its callbacks.
void run_job(PollGauge& gauge, Callbacks& callbacks, std::uint32_t asks, const char* phase_name = "denoise") {
  gauge.watch(callbacks);
  callbacks.phase(phase_name);
  for (std::uint32_t i = 0; i < asks; ++i) (void)ask_cancel(&callbacks.cancelled, "the top of a block");
}

std::uint64_t polls_of(const json::Value& doc) {
  const json::Value* polls = doc.find("polls");
  ZT_REQUIRE(polls != nullptr && polls->is_number());
  return polls->as_number().u64;
}

}  // namespace

// Without the variable a gauge is not active, watches nothing, and writes nothing anywhere.
ZT_TEST(poll_gauge, without_the_variable_it_is_inert_and_writes_nothing) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("inert");
  {
    PollGauge gauge;
    ZT_CHECK(!gauge.active());
    std::uint32_t told = 0;
    Callbacks callbacks;
    callbacks.cancelled = [&told] {
      ++told;
      return false;
    };
    run_job(gauge, callbacks, 3);
    ZT_CHECK_EQ(told, 3U);  // the asks still reach the job's own predicate
  }
  ZT_CHECK(files_of(dir).empty());
  {
    const ScopedEnv empty("ZETHUS_POLL_GAUGE", "");  // an empty value is no value
    const PollGauge gauge;
    ZT_CHECK(!gauge.active());
  }
}

// A file is what the variable says, written over by each job that ends: the second job's figures replace the first's, which is the single-file mode's last-job rule.
ZT_TEST(poll_gauge, a_file_is_written_when_the_job_ends_over_whatever_was_there) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("file");
  const std::filesystem::path file = dir / "gauge.json";
  {
    std::ofstream stale(file, std::ios::binary);
    stale << "this is not the gauge's";
  }
  const ScopedEnv env("ZETHUS_POLL_GAUGE", file.string());
  {
    PollGauge gauge;
    ZT_CHECK(gauge.active());
    Callbacks callbacks;
    run_job(gauge, callbacks, 3);
    std::ifstream before(file, std::ios::binary);  // the file is written when the job ends, not while it runs
    const std::string held((std::istreambuf_iterator<char>(before)), std::istreambuf_iterator<char>());
    ZT_CHECK_EQ(held, std::string("this is not the gauge's"));
  }
  const json::Value first = read_gauge(file);
  ZT_CHECK_EQ(polls_of(first), 3U);
  for (const char* key : {"job_ms", "max_gap_ms", "by_phase", "between_places", "longest"}) ZT_CHECK(first.find(key) != nullptr);
  ZT_CHECK(first.find("cancel") == nullptr);  // nobody said yes
  {
    PollGauge gauge;
    Callbacks callbacks;
    run_job(gauge, callbacks, 5);
  }
  ZT_CHECK_EQ(polls_of(read_gauge(file)), 5U);
  ZT_CHECK_EQ(files_of(dir).size(), std::size_t{1});  // the same file, no numbered ones beside it
}

// A directory gives each job a file of its own, "poll_gauge_NNNN.json", counting up in the order the jobs began, and the files hold each job's own asks.
ZT_TEST(poll_gauge, a_directory_gives_each_job_a_file_of_its_own_in_the_order_the_jobs_began) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("directory");
  const ScopedEnv env("ZETHUS_POLL_GAUGE", dir.string());
  for (const std::uint32_t asks : {1U, 2U, 3U}) {
    PollGauge gauge;
    ZT_CHECK(gauge.active());
    Callbacks callbacks;
    run_job(gauge, callbacks, asks);
  }
  const std::vector<std::filesystem::path> files = files_of(dir);
  ZT_REQUIRE_EQ(files.size(), std::size_t{3});
  for (const auto& file : files) ZT_CHECK(number_of(file) >= 1);
  ZT_CHECK_EQ(number_of(files[1]), number_of(files[0]) + 1);
  ZT_CHECK_EQ(number_of(files[2]), number_of(files[1]) + 1);
  ZT_CHECK_EQ(polls_of(read_gauge(files[0])), 1U);  // the first job's file is the first job's, not overwritten by the next
  ZT_CHECK_EQ(polls_of(read_gauge(files[1])), 2U);
  ZT_CHECK_EQ(polls_of(read_gauge(files[2])), 3U);
}

// The number is taken when the job begins: two jobs alive at once each keep their own file whichever ends first, and a gauge that is made and never used still
// takes its number, because the jobs are counted as they begin.
ZT_TEST(poll_gauge, the_file_is_taken_when_a_job_begins_not_when_it_ends) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("overlap");
  const ScopedEnv env("ZETHUS_POLL_GAUGE", dir.string());
  {
    PollGauge outer;
    Callbacks outer_callbacks;
    run_job(outer, outer_callbacks, 4);
    {
      PollGauge inner;
      Callbacks inner_callbacks;
      run_job(inner, inner_callbacks, 2);
    }  // the inner job ends first and is written first
  }
  const std::vector<std::filesystem::path> files = files_of(dir);
  ZT_REQUIRE_EQ(files.size(), std::size_t{2});
  ZT_CHECK_EQ(number_of(files[1]), number_of(files[0]) + 1);
  ZT_CHECK_EQ(polls_of(read_gauge(files[0])), 4U);  // began first, so the lower number, though it ended last
  ZT_CHECK_EQ(polls_of(read_gauge(files[1])), 2U);
}

// What the variable names that is not a directory that exists is a file, as it always was: a path that does not exist yet is created (its directory is not),
// and a diagnostic never fails the job, so a path that cannot be written is only not written.
ZT_TEST(poll_gauge, a_name_that_is_no_directory_is_a_file_and_a_path_that_cannot_be_written_is_not_the_jobs_failure) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("names");
  const std::filesystem::path made = dir / "not_yet.json";
  {
    const ScopedEnv env("ZETHUS_POLL_GAUGE", made.string());
    PollGauge gauge;
    Callbacks callbacks;
    run_job(gauge, callbacks, 2);
  }
  ZT_CHECK_EQ(polls_of(read_gauge(made)), 2U);
  ZT_CHECK_EQ(files_of(dir).size(), std::size_t{1});

  const std::filesystem::path missing = dir / "no_such_directory" / "gauge.json";
  {
    const ScopedEnv env("ZETHUS_POLL_GAUGE", missing.string());
    PollGauge gauge;
    ZT_CHECK(gauge.active());
    bool said = false;
    Callbacks callbacks;
    callbacks.cancelled = [&said] { return said = true; };
    run_job(gauge, callbacks, 1);
    ZT_CHECK(said);  // the job's own answer came through
  }
  ZT_CHECK(!std::filesystem::exists(missing));
  ZT_CHECK_EQ(files_of(dir).size(), std::size_t{1});
}

// The gauge sits between the job and its callbacks and is invisible to both: the predicate is asked once per ask, with the answers the job gives, the phase and
// step callbacks it is wrapped around still run, and a job with no predicate of its own is told no.
ZT_TEST(poll_gauge, it_asks_nothing_of_its_own_and_returns_what_the_job_says) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("transparent");
  const ScopedEnv env("ZETHUS_POLL_GAUGE", (dir / "gauge.json").string());
  {
    PollGauge gauge;
    std::vector<bool> answers{false, false, true, true};
    std::size_t asked = 0;
    std::vector<std::string> phases;
    std::uint32_t steps = 0;
    Callbacks callbacks;
    callbacks.cancelled = [&] { return asked < answers.size() ? answers[asked++] : false; };
    callbacks.phase = [&phases](const char* name) { phases.emplace_back(name); };
    callbacks.step = [&steps](std::uint32_t step, std::uint32_t, std::uint32_t, double) { steps = step; };
    gauge.watch(callbacks);
    callbacks.phase("cold_load");
    callbacks.phase("denoise");
    callbacks.step(2, 8, 1, 0.5);
    std::vector<bool> told;
    for (int i = 0; i < 4; ++i) told.push_back(ask_cancel(&callbacks.cancelled, "the top of a block"));
    ZT_CHECK(told == answers);
    ZT_CHECK_EQ(asked, std::size_t{4});  // one of the job's own asks for each of the gauge's
    ZT_CHECK_EQ(phases.size(), std::size_t{2});
    ZT_CHECK_EQ(steps, 2U);
  }
  const json::Value doc = read_gauge(dir / "gauge.json");
  ZT_CHECK_EQ(polls_of(doc), 4U);

  PollGauge gauge;
  Callbacks bare;  // no predicate, no phase callback, no step callback
  gauge.watch(bare);
  bare.phase("denoise");
  bare.step(1, 2, 1, 0.1);
  ZT_CHECK(!ask_cancel(&bare.cancelled, "the top of a block"));
}

// The longest stretch is the longest wait between two asks, and the file names the two places it lay between, the phase and the step the job was in. The waits are
// sleeps, so each is at least as long as it was asked to be (a timer may be coarse, so the checks leave a margin below it, none above).
ZT_TEST(poll_gauge, the_longest_stretch_names_the_two_places_it_lay_between_and_the_phase_it_was_in) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("longest");
  const ScopedEnv env("ZETHUS_POLL_GAUGE", (dir / "gauge.json").string());
  {
    PollGauge gauge;
    Callbacks callbacks;
    gauge.watch(callbacks);
    callbacks.phase("denoise");
    callbacks.step(3, 8, 1, 0.5);
    (void)ask_cancel(&callbacks.cancelled, "the top of a block");
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    (void)ask_cancel(&callbacks.cancelled, "between the sampler's steps");
    (void)ask_cancel(&callbacks.cancelled, "the top of a block");
    callbacks.phase("vae_decode");
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    (void)ask_cancel(&callbacks.cancelled, "before an operation");
  }
  const json::Value doc = read_gauge(dir / "gauge.json");
  ZT_CHECK_EQ(polls_of(doc), 4U);
  const json::Value* max_gap = doc.find("max_gap_ms");
  ZT_REQUIRE(max_gap != nullptr && max_gap->is_number());
  ZT_CHECK(max_gap->as_number().f64 >= 50.0);

  const json::Value* longest = doc.find("longest");
  ZT_REQUIRE(longest != nullptr && longest->is_array());
  ZT_REQUIRE(longest->as_array().size() >= 2);
  const json::Value& first = longest->as_array()[0];  // the sixty-millisecond wait, listed first
  ZT_CHECK(first.find("gap_ms")->as_number().f64 >= 50.0);
  ZT_CHECK_EQ(first.find("from")->as_string(), std::string("the top of a block"));
  ZT_CHECK_EQ(first.find("to")->as_string(), std::string("between the sampler's steps"));
  ZT_CHECK_EQ(first.find("phase")->as_string(), std::string("denoise"));
  ZT_CHECK_EQ(first.find("steps_done")->as_number().u64, std::uint64_t{3});
  const json::Value& second = longest->as_array()[1];  // the twenty-five-millisecond one, which began in the next phase
  ZT_CHECK(second.find("gap_ms")->as_number().f64 >= 15.0);
  ZT_CHECK_EQ(second.find("phase")->as_string(), std::string("vae_decode"));
  ZT_CHECK_EQ(second.find("to")->as_string(), std::string("before an operation"));

  const json::Value* by_phase = doc.find("by_phase");
  ZT_REQUIRE(by_phase != nullptr && by_phase->is_object());
  ZT_CHECK_EQ(by_phase->find("denoise")->find("polls")->as_number().u64, std::uint64_t{3});
  ZT_CHECK_EQ(by_phase->find("vae_decode")->find("polls")->as_number().u64, std::uint64_t{1});
  // each phase has the longest stretch that ended at one of its asks: the sixty-millisecond wait in the denoise, the twenty-five-millisecond one in the decode
  ZT_CHECK(by_phase->find("denoise")->find("max_gap_ms")->as_number().f64 >= 50.0);
  ZT_CHECK(by_phase->find("vae_decode")->find("max_gap_ms")->as_number().f64 >= 15.0);
  ZT_CHECK(by_phase->find("vae_decode")->find("max_gap_ms")->as_number().f64 < by_phase->find("denoise")->find("max_gap_ms")->as_number().f64);
}

// The first ask that says yes is where the cancel was seen, and what the job does after it is the teardown; a later yes does not move it.
ZT_TEST(poll_gauge, the_first_yes_is_where_the_cancel_was_seen_and_the_rest_of_the_job_is_the_teardown) {
  ZT_REQUIRE(std::getenv("ZETHUS_POLL_GAUGE") == nullptr);
  const std::filesystem::path dir = fresh_dir("seen");
  const ScopedEnv env("ZETHUS_POLL_GAUGE", (dir / "gauge.json").string());
  {
    PollGauge gauge;
    int asks = 0;
    Callbacks callbacks;
    callbacks.cancelled = [&asks] { return ++asks >= 2; };  // no at the first, yes from the second on
    gauge.watch(callbacks);
    callbacks.phase("vae_decode");
    ZT_CHECK(!ask_cancel(&callbacks.cancelled, "before an operation"));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));  // the job runs on before it is cancelled
    ZT_CHECK(ask_cancel(&callbacks.cancelled, "between the tiles"));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));  // the unwinding
    ZT_CHECK(ask_cancel(&callbacks.cancelled, "while a weight loads"));
  }
  const json::Value doc = read_gauge(dir / "gauge.json");
  const json::Value* seen = doc.find("cancel");
  ZT_REQUIRE(seen != nullptr && seen->is_object());
  ZT_CHECK_EQ(seen->find("site")->as_string(), std::string("between the tiles"));
  const double seen_at = seen->find("seen_at_ms")->as_number().f64;
  const double teardown = seen->find("teardown_ms")->as_number().f64;
  ZT_CHECK(seen_at >= 30.0);   // the job had run for the forty milliseconds before the ask that said yes
  ZT_CHECK(teardown >= 20.0);  // and went on for the thirty after it
  // the job is the time before the cancel was seen and the teardown after it, whatever the machine's timer: both are read within microseconds of one another
  ZT_CHECK_NEAR(doc.find("job_ms")->as_number().f64, seen_at + teardown, 15.0);
  ZT_CHECK_EQ(polls_of(doc), 3U);
}
