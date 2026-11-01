// The two lines a family job writes to the core's log (ipc/trace.hpp, Z-267 and Z-268): how its exit was spent, and what the plugin held on the device,
// held with times the test chose to the grammar a reader of the log parses. Host code only; no backend, no job.
#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "zethus/core/ipc/trace.hpp"
#include "zethus/formats/json.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;

namespace {

using Clock = JobTrace::Clock;
using std::chrono::microseconds;
using std::chrono::milliseconds;

// The `key=value` words of an exit line after its "job <id> exit" prefix.
std::map<std::string, std::string> fields_of(const std::string& line) {
  std::map<std::string, std::string> out;
  std::size_t at = line.find(" exit ");
  if (at == std::string::npos) return out;
  at += 6;
  while (at < line.size()) {
    std::size_t end = line.find(' ', at);
    if (end == std::string::npos) end = line.size();
    const std::string word = line.substr(at, end - at);
    const std::size_t eq = word.find('=');
    if (eq != std::string::npos) out[word.substr(0, eq)] = word.substr(eq + 1);
    at = end + 1;
  }
  return out;
}

ltx25::PipelineExit an_exit() {
  ltx25::PipelineExit e;
  e.model_free_ms = 301.0;
  e.model_frees = 1832;
  e.model_freed_mb = 15310.5;
  return e;
}

ltx25::DeviceMemorySample a_sample(double t_s, const char* phase, std::uint32_t step, double live_mb, double peak_mb) {
  ltx25::DeviceMemorySample s;
  s.t_s = t_s;
  s.phase = phase;
  s.step = step;
  s.live_mb = live_mb;
  s.peak_mb = peak_mb;
  return s;
}

}  // namespace

ZT_TEST(ipc_trace, a_cancelled_job_says_how_its_exit_was_spent) {
  const Clock::time_point flagged = Clock::now();
  JobTrace trace("abc123");
  trace.cancel_seen(flagged + milliseconds(12));
  trace.cancel_seen(flagged + milliseconds(200));  // only the first poll that said yes counts
  trace.exited(an_exit());
  const std::string line = trace.exit_line("cancelled", flagged + milliseconds(520), flagged);

  ZT_CHECK(line.rfind("job abc123 exit kind=cancelled", 0) == 0);
  const auto fields = fields_of(line);
  ZT_CHECK_EQ(fields.at("kind"), std::string("cancelled"));
  ZT_CHECK_EQ(fields.at("flag_to_seen_ms"), std::string("12.0"));
  ZT_CHECK_EQ(fields.at("seen_to_returned_ms"), std::string("508.0"));
  ZT_CHECK_EQ(fields.at("flag_to_returned_ms"), std::string("520.0"));
  ZT_CHECK_EQ(fields.at("model_free_ms"), std::string("301.0"));
  ZT_CHECK_EQ(fields.at("model_frees"), std::string("1832"));
  ZT_CHECK_EQ(fields.at("model_freed_mb"), std::string("15310.5"));
  ZT_CHECK(fields.find("marker_to_returned_ms") == fields.end());  // a cancelled job never reached the end marker
}

ZT_TEST(ipc_trace, a_completed_job_says_how_long_its_tail_was) {
  const Clock::time_point start = Clock::now();
  JobTrace trace("done01");
  trace.phase("denoise", start + milliseconds(50));  // only the end_to_end marker starts the tail
  trace.phase("end_to_end", start + milliseconds(100));
  trace.exited(an_exit());
  const std::string line = trace.exit_line("completed", start + milliseconds(400), std::nullopt);

  const auto fields = fields_of(line);
  ZT_CHECK_EQ(fields.at("kind"), std::string("completed"));
  ZT_CHECK_EQ(fields.at("marker_to_returned_ms"), std::string("300.0"));
  ZT_CHECK_EQ(fields.at("model_free_ms"), std::string("301.0"));
  ZT_CHECK(fields.find("flag_to_seen_ms") == fields.end());
  ZT_CHECK(fields.find("seen_to_returned_ms") == fields.end());
  ZT_CHECK(fields.find("flag_to_returned_ms") == fields.end());
}

ZT_TEST(ipc_trace, a_fact_the_job_did_not_produce_is_left_out_not_written_as_zero) {
  const Clock::time_point start = Clock::now();
  {
    // A job that failed before anything ran: nothing but the kind.
    JobTrace trace("early");
    ZT_CHECK_EQ(trace.exit_line("failed", start + milliseconds(5), std::nullopt), std::string("job early exit kind=failed"));
  }
  {
    // A cancelled job whose poll the trace never saw (the flag was raised and the job ended on another path): the total is real, the split is not.
    JobTrace trace("unseen");
    const auto fields = fields_of(trace.exit_line("cancelled", start + milliseconds(40), start));
    ZT_CHECK_EQ(fields.at("flag_to_returned_ms"), std::string("40.0"));
    ZT_CHECK(fields.find("flag_to_seen_ms") == fields.end());
    ZT_CHECK(fields.find("seen_to_returned_ms") == fields.end());
    ZT_CHECK(fields.find("model_free_ms") == fields.end());
  }
  {
    // A phase marker that is not the end marker starts no tail.
    JobTrace trace("phase");
    trace.phase("export", start);
    const auto fields = fields_of(trace.exit_line("completed", start + milliseconds(9), std::nullopt));
    ZT_CHECK(fields.find("marker_to_returned_ms") == fields.end());
  }
}

ZT_TEST(ipc_trace, two_clocks_read_a_few_nanoseconds_apart_never_print_a_negative_time) {
  const Clock::time_point flagged = Clock::now();
  JobTrace trace("cross");
  trace.cancel_seen(flagged - microseconds(3));  // the poll's clock read before the flag's
  const auto fields = fields_of(trace.exit_line("cancelled", flagged - microseconds(1), flagged));
  ZT_CHECK_EQ(fields.at("flag_to_seen_ms"), std::string("0.0"));
  ZT_CHECK_EQ(fields.at("seen_to_returned_ms"), std::string("0.0"));
  ZT_CHECK_EQ(fields.at("flag_to_returned_ms"), std::string("0.0"));
}

ZT_TEST(ipc_trace, the_device_line_is_json_a_reader_can_parse) {
  JobTrace trace("mem001");
  trace.device_sample(a_sample(0.0, "setup", 0, 0.0, 0.0));
  trace.device_sample(a_sample(1.7346, "cold_load", 0, 412.34, 412.34));
  trace.device_sample(a_sample(12.5, "denoise", 3, 17000.0, 17110.5));
  trace.device_sample(a_sample(40.25, "vae_decode", 11, 17800.0, 17890.2));
  ZT_CHECK_EQ(trace.samples(), std::size_t{4});

  const std::string line = trace.device_line();
  const std::string prefix = "job mem001 device_memory ";
  ZT_REQUIRE(line.rfind(prefix, 0) == 0);
  Result<json::Value> parsed = json::parse(std::string_view(line).substr(prefix.size()));
  ZT_REQUIRE_OK(parsed);
  const json::Value& v = parsed.value();
  ZT_REQUIRE(v.is_object());
  ZT_REQUIRE(v.find("counted") != nullptr && v.find("counted")->is_bool());
  ZT_CHECK(v.find("counted")->as_bool());
  ZT_CHECK_EQ(v.find("samples")->as_number().u64, std::uint64_t{4});
  ZT_CHECK_NEAR(v.find("peak_mb")->as_number().f64, 17890.2, 0.05);  // the plugin's own peak: the largest the samples carry

  const json::Value* timeline = v.find("timeline");
  ZT_REQUIRE(timeline != nullptr && timeline->is_array());
  ZT_REQUIRE_EQ(timeline->as_array().size(), std::size_t{4});
  const auto& third = timeline->as_array()[2].as_array();
  ZT_REQUIRE_EQ(third.size(), std::size_t{4});  // [t_s, phase, step, live_mb]
  ZT_CHECK_NEAR(third[0].as_number().f64, 12.5, 1e-9);
  ZT_CHECK_EQ(third[1].as_string(), std::string("denoise"));
  ZT_CHECK_EQ(third[2].as_number().u64, std::uint64_t{3});
  ZT_CHECK_NEAR(third[3].as_number().f64, 17000.0, 1e-9);
  const auto& second = timeline->as_array()[1].as_array();
  ZT_CHECK_NEAR(second[0].as_number().f64, 1.735, 1e-9);  // seconds to the millisecond
  ZT_CHECK_NEAR(second[3].as_number().f64, 412.3, 1e-9);  // megabytes to a tenth
}

ZT_TEST(ipc_trace, a_plugin_that_does_not_count_says_so_and_the_timeline_is_not_faked) {
  JobTrace trace("none01");
  ZT_CHECK_EQ(trace.samples(), std::size_t{0});
  ZT_CHECK_EQ(trace.device_line(), std::string("job none01 device_memory {\"counted\":false}"));
}

// ---- the operating system's reading beside the plugin's (ipc/os_gpu_memory.hpp)

namespace {

OsGpuMemory an_os(double local_mb, double budget_mb, double shared_mb) {
  OsGpuMemory m;
  m.local_mb = local_mb;
  m.local_budget_mb = budget_mb;
  m.shared_mb = shared_mb;
  return m;
}

json::Value parse_device_line(const std::string& line, const std::string& job_id) {
  const std::string prefix = "job " + job_id + " device_memory ";
  ZT_REQUIRE(line.rfind(prefix, 0) == 0);
  Result<json::Value> parsed = json::parse(std::string_view(line).substr(prefix.size()));
  ZT_REQUIRE_OK(parsed);
  return parsed.value();
}

}  // namespace

ZT_TEST(ipc_trace, the_operating_systems_reading_rides_in_the_same_row_as_the_plugins) {
  JobTrace trace("os0001");
  trace.adapter("AMD Radeon RX 7900 XTX");
  trace.device_sample(a_sample(0.0, "setup", 0, 0.0, 0.0), an_os(640.2, 22800.0, 43.6));
  trace.device_sample(a_sample(12.5, "denoise", 3, 17000.0, 17110.5), an_os(17512.4, 22700.5, 700.0));
  trace.device_sample(a_sample(14.0, "denoise", 4, 17000.0, 17110.5));  // the system did not answer this once

  const json::Value v = parse_device_line(trace.device_line(), "os0001");
  ZT_REQUIRE(v.is_object());
  ZT_REQUIRE(v.find("os") != nullptr && v.find("os")->is_bool());
  ZT_CHECK(v.find("os")->as_bool());
  ZT_REQUIRE(v.find("adapter") != nullptr);
  ZT_CHECK_EQ(v.find("adapter")->as_string(), std::string("AMD Radeon RX 7900 XTX"));
  const auto& rows = v.find("timeline")->as_array();
  ZT_REQUIRE_EQ(rows.size(), std::size_t{3});
  const auto& second = rows[1].as_array();
  ZT_REQUIRE_EQ(second.size(), std::size_t{7});  // [t_s, phase, step, live_mb, os_local_mb, os_budget_mb, os_shared_mb]
  ZT_CHECK_NEAR(second[3].as_number().f64, 17000.0, 1e-9);  // the plugin's count
  ZT_CHECK_NEAR(second[4].as_number().f64, 17512.4, 1e-9);  // what the process holds on the card
  ZT_CHECK_NEAR(second[5].as_number().f64, 22700.5, 1e-9);  // the budget the system grants it there
  ZT_CHECK_NEAR(second[6].as_number().f64, 700.0, 1e-9);    // its shared GPU memory
  ZT_CHECK_EQ(rows[0].as_array().size(), std::size_t{7});
  ZT_CHECK_EQ(rows[2].as_array().size(), std::size_t{4});  // a row without a reading carries the plugin's count alone, not zeros
}

ZT_TEST(ipc_trace, a_trace_with_no_reading_from_the_system_says_so) {
  JobTrace trace("os0002");
  trace.device_sample(a_sample(0.0, "setup", 0, 0.0, 0.0));
  trace.device_sample(a_sample(1.0, "cold_load", 0, 400.0, 400.0));
  const json::Value v = parse_device_line(trace.device_line(), "os0002");
  ZT_REQUIRE(v.find("os") != nullptr && v.find("os")->is_bool());
  ZT_CHECK(!v.find("os")->as_bool());
  ZT_CHECK(v.find("adapter") == nullptr);
  for (const auto& row : v.find("timeline")->as_array()) ZT_CHECK_EQ(row.as_array().size(), std::size_t{4});
}

ZT_TEST(ipc_trace, the_exit_line_carries_what_the_system_holds_once_the_model_is_freed) {
  const Clock::time_point start = Clock::now();
  JobTrace with("os0003");
  with.exited(an_exit(), an_os(1210.5, 22000.0, 1180.3));
  const auto fields = fields_of(with.exit_line("completed", start, std::nullopt));
  ZT_CHECK_EQ(fields.at("os_local_after_free_mb"), std::string("1210.5"));
  ZT_CHECK_EQ(fields.at("os_shared_after_free_mb"), std::string("1180.3"));

  JobTrace without("os0004");
  without.exited(an_exit());
  const auto bare = fields_of(without.exit_line("completed", start, std::nullopt));
  ZT_CHECK(bare.find("os_local_after_free_mb") == bare.end());
  ZT_CHECK(bare.find("os_shared_after_free_mb") == bare.end());
}

ZT_TEST(ipc_trace, a_negative_figure_from_the_system_is_never_written) {
  // The system's figures are unsigned byte counts turned into megabytes, so a negative one is a fault elsewhere; the line must not carry it to a reader that takes it at its word.
  const Clock::time_point start = Clock::now();
  JobTrace trace("os0005");
  trace.exited(an_exit(), an_os(-1.0, -2.0, -3.0));
  trace.device_sample(a_sample(0.0, "setup", 0, 0.0, 0.0), an_os(-4.0, -5.0, -6.0));
  const auto fields = fields_of(trace.exit_line("completed", start, std::nullopt));
  ZT_CHECK_EQ(fields.at("os_local_after_free_mb"), std::string("0.0"));
  ZT_CHECK_EQ(fields.at("os_shared_after_free_mb"), std::string("0.0"));
  const json::Value v = parse_device_line(trace.device_line(), "os0005");
  const auto& row = v.find("timeline")->as_array()[0].as_array();
  ZT_REQUIRE_EQ(row.size(), std::size_t{7});
  ZT_CHECK_NEAR(row[4].as_number().f64, 0.0, 1e-9);
  ZT_CHECK_NEAR(row[5].as_number().f64, 0.0, 1e-9);
  ZT_CHECK_NEAR(row[6].as_number().f64, 0.0, 1e-9);
}

// ---- the grammar, spelled out once. native/tools/gateway_session/cell_check.py's self-test reads these two literals from this file and parses them with the
// reader the session uses, so a change to the lines that the reader does not follow fails one of the two tests.
ZT_TEST(ipc_trace, the_lines_have_the_exact_grammar_the_session_check_reads) {
  const Clock::time_point flagged = Clock::now();
  JobTrace trace("abc123");
  trace.adapter("AMD Radeon RX 7900 XTX");
  trace.cancel_seen(flagged + milliseconds(12));
  trace.exited(an_exit(), an_os(1210.5, 22000.0, 1180.3));
  trace.device_sample(a_sample(0.0, "setup", 0, 0.0, 0.0), an_os(640.2, 22800.0, 43.6));
  trace.device_sample(a_sample(12.5, "denoise", 3, 17000.0, 17110.5), an_os(17512.4, 22700.5, 700.0));
  trace.device_sample(a_sample(40.25, "vae_decode", 11, 17800.0, 17890.2), an_os(17600.0, 22600.0, 1252.3));

  constexpr const char* kGoldenExit = "job abc123 exit kind=cancelled flag_to_seen_ms=12.0 seen_to_returned_ms=508.0 flag_to_returned_ms=520.0 model_free_ms=301.0 model_frees=1832 model_freed_mb=15310.5 os_local_after_free_mb=1210.5 os_shared_after_free_mb=1180.3";
  constexpr const char* kGoldenDevice = "job abc123 device_memory {\"counted\":true,\"samples\":3,\"peak_mb\":17890.2,\"os\":true,\"adapter\":\"AMD Radeon RX 7900 XTX\",\"timeline\":[[0,\"setup\",0,0,640.2,22800,43.6],[12.5,\"denoise\",3,17000,17512.4,22700.5,700],[40.25,\"vae_decode\",11,17800,17600,22600,1252.3]]}";
  ZT_CHECK_EQ(trace.exit_line("cancelled", flagged + milliseconds(520), flagged), std::string(kGoldenExit));
  ZT_CHECK_EQ(trace.device_line(), std::string(kGoldenDevice));
}