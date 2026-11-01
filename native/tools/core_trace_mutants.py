"""Mutation check of the core's per-job instruments (Z-267 the exit line, Z-268 the device-memory line and the operating system's reading beside it).

Each mutant is ONE edit of the core's source (a sample dropped, a clock never read, a figure written as zero, two columns swapped, a clamp removed, a unit changed).
It is built (the test that guards that piece) and run, and it must FAIL that test. A mutant that does not build is not a kill; a mutant whose find string is no
longer in its file is reported (so the table cannot silently rot). Every file is restored byte for byte after each mutant (the hash is verified) and the build
tree is left consistent with the real source.

    python native/tools/core_trace_mutants.py            # every mutant
    python native/tools/core_trace_mutants.py T8 O1 ...  # only these (the first word of the name)

Exit 0 when every mutant was killed. The files are edited in place while this runs: run it on a tree nobody else builds from (a lane). If it is interrupted,
`git diff` shows what was left. The build goes through tools/ops/gpu_yield.py (CPU-heavy work yields to a GPU job). Windows host build: the preset is windows-msvc-release.

What no mutant here can reach: the wiring in ipc_engine.cpp / cli.cpp (it needs a core that runs a family job, so it is read in a leased session by
native/tools/gateway_session/cell_check.py), and which DXGI segment group the reader asks (it needs a process that holds GPU memory - the first leased window checks
the figure against the runner's own sampled counter)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[2]
BUILD = LANE / "native" / "tools" / "build.ps1"
YIELD = LANE / "tools" / "ops" / "gpu_yield.py"
BIN = LANE / "Temp" / "build" / "windows-msvc-release" / "bin"
CORE_SRC = LANE / "native" / "core" / "src"
PIPE_SRC = CORE_SRC / "ltx25_pipeline.cpp"
TRACE_SRC = CORE_SRC / "ipc_trace.cpp"
OS_SRC = CORE_SRC / "os_gpu_memory.cpp"
TARGETS = ("ltx25_pipeline_test", "ipc_trace_test", "os_gpu_memory_test")

PIPE_EXIT_START = "  void start() {\n    before_ = context_.allocation_stats();\n    begun_ = Clock::now();\n    started_ = true;\n  }\n"

# (name, file, find, replace, test target) - the find string is LF; a CRLF file is edited in its own line endings
MUTANTS = [
    # ---- the pipeline's two read-only instruments: the device-memory samples and the exit stamps
    ("N1 no sample at a phase boundary", PIPE_SRC, "    if (callbacks.phase) callbacks.phase(name);\n    sample_device();\n", "    if (callbacks.phase) callbacks.phase(name);\n", "ltx25_pipeline_test"),
    ("N2 no sample after a step", PIPE_SRC, "      if (callbacks.step) callbacks.step(steps_done, total_steps, pass_no, seconds);\n      sample_device();\n",
     "      if (callbacks.step) callbacks.step(steps_done, total_steps, pass_no, seconds);\n", "ltx25_pipeline_test"),
    ("N3 the phase label is never updated", PIPE_SRC, "    current_phase = name;\n    if (callbacks.phase)", "    if (callbacks.phase)", "ltx25_pipeline_test"),
    ("N4 the step count is stuck at zero", PIPE_SRC, "      steps_done = step_base + info.index + 1;\n", "      steps_done = (step_base + info.index + 1) * 0;\n", "ltx25_pipeline_test"),
    ("N5 the peak reports what is held now", PIPE_SRC, "sample.peak_mb = static_cast<double>(held->peak_bytes) / (1024.0 * 1024.0);", "sample.peak_mb = sample.live_mb;", "ltx25_pipeline_test"),
    ("N6 the clock is never read", PIPE_SRC, "    sample.t_s = ms_between(begun, Clock::now()) / 1000.0;\n", "    sample.t_s = 0.0;\n", "ltx25_pipeline_test"),
    ("N7 the mark is never made", PIPE_SRC, "  const ExitMark exit_mark(exit_stamp);  // destroyed before the model: the clock starts here\n", "", "ltx25_pipeline_test"),
    ("N8 the frees are not counted", PIPE_SRC, "      out.model_frees = after.frees >= before_.frees ? after.frees - before_.frees : 0;\n", "      out.model_frees = 0;\n", "ltx25_pipeline_test"),
    ("N9 the freed bytes are not counted", PIPE_SRC,
     "      out.model_freed_mb = before_.live_bytes >= after.live_bytes\n                               ? static_cast<double>(before_.live_bytes - after.live_bytes) / (1024.0 * 1024.0)\n                               : 0.0;\n",
     "      out.model_freed_mb = 0.0;\n", "ltx25_pipeline_test"),
    ("N10 the exit is told before the free (the books are read at once)", PIPE_SRC, PIPE_EXIT_START,
     "  void start() {\n    before_ = context_.allocation_stats();\n    begun_ = Clock::now();\n    started_ = true;\n    if (callbacks_.exit) callbacks_.exit(PipelineExit{});\n  }\n", "ltx25_pipeline_test"),
    ("N11 a plugin that does not count gets a zero sample", PIPE_SRC, "    Result<host::DeviceMemory> held = context_.device_memory();\n    if (!held) return;\n",
     "    Result<host::DeviceMemory> held = context_.device_memory();\n    if (!held) {\n      DeviceMemorySample zero;\n      zero.phase = current_phase;\n      callbacks.device_memory(zero);\n      return;\n    }\n", "ltx25_pipeline_test"),
    # ---- the two lines the core writes: how the exit was spent, what the plugin held on the device
    ("T1 the first cancel poll is not the one that counts", TRACE_SRC, "  std::int64_t expected = kUnset;\n  seen_ns_.compare_exchange_strong(expected, ticks_of(at));\n",
     "  seen_ns_.store(ticks_of(at));\n", "ipc_trace_test"),
    ("T2 a negative time is printed", TRACE_SRC, "  line += strf(\" %s=%.1f\", key, std::max(ms, 0.0));\n", "  line += strf(\" %s=%.1f\", key, ms);\n", "ipc_trace_test"),
    ("T3 any phase starts the tail", TRACE_SRC, "  if (name == \"end_to_end\") end_marker_ = at;\n", "  if (!name.empty()) end_marker_ = at;\n", "ipc_trace_test"),
    ("T4 a missing fact is written as zero", TRACE_SRC, "  if (end_marker_) put_ms(line, \"marker_to_returned_ms\", ms_between(*end_marker_, returned));\n",
     "  put_ms(line, \"marker_to_returned_ms\", end_marker_ ? ms_between(*end_marker_, returned) : 0.0);\n", "ipc_trace_test"),
    ("T5 an uncounted plugin is written as a timeline", TRACE_SRC, "  if (timeline_.empty()) {\n    w.key(\"counted\").value(false);\n  } else {",
     "  if (false) {\n    w.key(\"counted\").value(false);\n  } else {", "ipc_trace_test"),
    ("T6 the peak is the last sample's count, not the largest", TRACE_SRC, "      peak = std::max(peak, s.peak_mb);\n", "      peak = s.live_mb;\n", "ipc_trace_test"),
    ("T7 the split is not reported", TRACE_SRC, "    put_ms(line, \"seen_to_returned_ms\", ms_between(seen, returned));\n", "", "ipc_trace_test"),
    ("T8 the system's reading is never flagged", TRACE_SRC, '    w.key("os").value(any_os);\n', '    w.key("os").value(false);\n', "ipc_trace_test"),
    ("T9 the adapter is never written", TRACE_SRC, '    if (!adapter_.empty()) w.key("adapter").value(adapter_);\n', "", "ipc_trace_test"),
    ("T10 a row's budget and shared figure change places", TRACE_SRC,
     "        w.raw(json_number(rounded(std::max(s.os->local_budget_mb, 0.0), 10.0)));\n        w.raw(json_number(rounded(std::max(s.os->shared_mb, 0.0), 10.0)));\n",
     "        w.raw(json_number(rounded(std::max(s.os->shared_mb, 0.0), 10.0)));\n        w.raw(json_number(rounded(std::max(s.os->local_budget_mb, 0.0), 10.0)));\n", "ipc_trace_test"),
    ("T11 the figures after the free change places", TRACE_SRC,
     '    line += strf(" os_local_after_free_mb=%.1f", std::max(os_after_free_->local_mb, 0.0));\n    line += strf(" os_shared_after_free_mb=%.1f", std::max(os_after_free_->shared_mb, 0.0));\n',
     '    line += strf(" os_local_after_free_mb=%.1f", std::max(os_after_free_->shared_mb, 0.0));\n    line += strf(" os_shared_after_free_mb=%.1f", std::max(os_after_free_->local_mb, 0.0));\n', "ipc_trace_test"),
    ("T12 a row's shared figure may print negative", TRACE_SRC, "        w.raw(json_number(rounded(std::max(s.os->shared_mb, 0.0), 10.0)));\n", "        w.raw(json_number(rounded(s.os->shared_mb, 10.0)));\n", "ipc_trace_test"),
    ("T13 the reading after the free is dropped", TRACE_SRC, "  exit_ = exit;\n  os_after_free_ = os;\n", "  exit_ = exit;\n  os_after_free_.reset();\n  static_cast<void>(os);\n", "ipc_trace_test"),
    ("T14 a sample's reading is dropped", TRACE_SRC, "  s.os = os;\n", "  static_cast<void>(os);\n", "ipc_trace_test"),
    ("T15 the last sample decides whether the timeline carries the system's reading", TRACE_SRC, "      any_os = any_os || s.os.has_value();\n", "      any_os = s.os.has_value();\n", "ipc_trace_test"),
    ("T16 a row's local figure prints negative", TRACE_SRC, "        w.raw(json_number(rounded(std::max(s.os->local_mb, 0.0), 10.0)));\n", "        w.raw(json_number(rounded(s.os->local_mb, 10.0)));\n", "ipc_trace_test"),
    ("T17 a row's budget prints negative", TRACE_SRC, "        w.raw(json_number(rounded(std::max(s.os->local_budget_mb, 0.0), 10.0)));\n", "        w.raw(json_number(rounded(s.os->local_budget_mb, 10.0)));\n", "ipc_trace_test"),
    ("T18 the local figure after the free prints negative", TRACE_SRC,
     '    line += strf(" os_local_after_free_mb=%.1f", std::max(os_after_free_->local_mb, 0.0));\n', '    line += strf(" os_local_after_free_mb=%.1f", os_after_free_->local_mb);\n', "ipc_trace_test"),
    ("T19 the shared figure after the free prints negative", TRACE_SRC,
     '    line += strf(" os_shared_after_free_mb=%.1f", std::max(os_after_free_->shared_mb, 0.0));\n', '    line += strf(" os_shared_after_free_mb=%.1f", os_after_free_->shared_mb);\n', "ipc_trace_test"),
    # ---- the reader's unit conversion (bytes the system reports -> megabytes the line carries)
    ("O1 the local figure and the budget change places", OS_SRC,
     "  memory.local_mb = static_cast<double>(local_bytes) / kMiB;\n  memory.local_budget_mb = static_cast<double>(local_budget_bytes) / kMiB;\n",
     "  memory.local_mb = static_cast<double>(local_budget_bytes) / kMiB;\n  memory.local_budget_mb = static_cast<double>(local_bytes) / kMiB;\n", "os_gpu_memory_test"),
    ("O2 the budget and the shared figure change places", OS_SRC,
     "  memory.local_budget_mb = static_cast<double>(local_budget_bytes) / kMiB;\n  memory.shared_mb = static_cast<double>(shared_bytes) / kMiB;\n",
     "  memory.local_budget_mb = static_cast<double>(shared_bytes) / kMiB;\n  memory.shared_mb = static_cast<double>(local_budget_bytes) / kMiB;\n", "os_gpu_memory_test"),
    ("O3 the local figure and the shared figure change places", OS_SRC,
     "  memory.local_mb = static_cast<double>(local_bytes) / kMiB;\n  memory.local_budget_mb = static_cast<double>(local_budget_bytes) / kMiB;\n  memory.shared_mb = static_cast<double>(shared_bytes) / kMiB;\n",
     "  memory.local_mb = static_cast<double>(shared_bytes) / kMiB;\n  memory.local_budget_mb = static_cast<double>(local_budget_bytes) / kMiB;\n  memory.shared_mb = static_cast<double>(local_bytes) / kMiB;\n", "os_gpu_memory_test"),
    ("O4 a megabyte is a million bytes", OS_SRC, "constexpr double kMiB = 1024.0 * 1024.0;", "constexpr double kMiB = 1000.0 * 1000.0;", "os_gpu_memory_test"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(target: str) -> bool:
    cmd = [sys.executable, str(YIELD), "--poll", "1", "--", "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(BUILD), "-Preset", "windows-msvc-release", "-Target", target]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(LANE)).returncode == 0


def run(target: str) -> tuple[int, str]:
    r = subprocess.run([str(BIN / f"{target}.exe")], capture_output=True, text=True, cwd=str(LANE))
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    only = set(sys.argv[1:])
    files = sorted({m[1] for m in MUTANTS}, key=str)
    baseline = {p: sha(p) for p in files}
    survivors: list[str] = []
    ran = killed = 0
    for name, path, find, replace, target in MUTANTS:
        if only and name.split()[0] not in only:
            continue
        raw = path.read_bytes().decode("utf-8")
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        count = text.count(find)
        if count != 1:
            print(f"[SKIP ] {name}: the find string occurs {count} times", flush=True)
            survivors.append(name + " (did not apply)")
            continue
        mutated = text.replace(find, replace)
        path.write_bytes((mutated.replace("\n", "\r\n") if crlf else mutated).encode("utf-8"))
        try:
            if not build(target):
                print(f"[BUILD] {name}: the mutant does not build (not a kill)", flush=True)
                survivors.append(name + " (did not build)")
                continue
            code, out = run(target)
        finally:
            path.write_bytes(raw.encode("utf-8"))
        ran += 1
        failed = [ln for ln in out.splitlines() if "FAILED" in ln or "CHECK failed" in ln or "REQUIRE failed" in ln]
        if code != 0:
            killed += 1
            print(f"[KILL ] {name}: {failed[0].strip()[:150] if failed else 'exit ' + str(code)}", flush=True)
        else:
            print(f"[LIVES] {name}", flush=True)
            survivors.append(name)
    for path, digest in baseline.items():
        if sha(path) != digest:
            print(f"[WARN ] {path.name} was not restored byte for byte")
            return 2
    for target in TARGETS:
        build(target)                      # leave the build tree consistent with the real source
    print(f"mutants run: {ran}, killed: {killed}, survivors: {len(survivors)}")
    for s in survivors:
        print("  " + s)
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
