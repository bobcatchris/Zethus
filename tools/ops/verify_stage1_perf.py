"""Judge a Stage 1 (LTX 2.5 uncensored GGUF Q6_K 22B) performance run from its two receipts.

A Stage 1 speed claim needs two documents that are written by different programs, and neither one alone
proves the invariant:

  * the perf set receipt, written by `ltx25_uncensored_pipeline_test` through ZETHUS_GGUF_RECEIPT - the three
    warmups and five measured runs of one job in one process, their denoise times, their coefficient of
    variation, the peak the pipeline reported and the stage latents' digests;
  * the run receipt, written by native/tools/run_gpu_gemm_check.ps1 under the hardware lease - what binary
    ran (sha256), whether the tree it was built from was the commit it claims, the process' dedicated and
    shared GPU memory sampled while it ran, and the exit code.

The gates, in the order they matter:

  1. the run was a real leased run, not a dry run, and the test passed (exit 0, verdict PASS);
  2. the binary is attributable: `native_sources_modified_since_commit` is false, so the number belongs to
     the commit the receipt names and not to whatever was in the tree at build time;
  3. shared spill is zero above the 256 MiB floor (AGENTS.md rule 4): `memory_verdict` is `within_floor`
     and `shared_over_floor_mb` is 0;
  4. dedicated memory is inside the Profile 4 budget, by the runner's independent sampling and by the
     pipeline's own peak;
  5. the set is the shape the claim is made on: 3 warmups, 5 measured, CV <= 3%, mean below the frozen
     legacy baseline, and the stage latents byte-identical across every measured run;
  6. the two receipts belong together (Z-231). `--perf` and `--run` are two unrelated files to the command line,
     and the test writes its set to ONE fixed path that every rerun overwrites, so a run receipt can be read beside
     another run's set (the `_006` receipt beside `_009`'s set read QUALIFIED 13/13 until this gate). Four ties; any
     applicable one that fails turns the gate red, and it only adds refusals - no bar above moves:
       - the run receipt keeps the last 2,000 characters of the test's stdout, whose last line is the test's own
         summary of the set (`warmup denoise: ...; measured denoise mean X s (CV Y%) ...`): the set must carry
         those figures, to the printed precision;
       - once the receipt lists `job_outputs_preserved` (the daemon's copy of the job's own output, Z-226), `--perf`
         must be byte-equal to one of those copies;
       - a receipt that lists the set under `job_outputs_stale` is saying the job did not write it;
       - when neither of the first two applies, the set must have been written inside the run's window (the
         receipt's `started` to `started` + `timing.wall_s`, with 30 s of slack).
     A receipt that offers none of these cannot show it, and the gate says so (SKIP).

A red gate is reported with the number that failed, never as a rounded verdict. Exit codes: 0 every gate
passed; 1 a gate failed; 2 a receipt is missing or unreadable.

A receipt the command line did not name is chosen as the newest file of its kind, independently of the
other, so the pairing a bare run judges is one nobody picked: run bare beside two unrelated receipts it
printed NOT QUALIFIED over a claim that is qualified on its own pair (Z-289, found in the Z-288 audit).
A defaulted receipt is therefore announced as `[default]` before the gates and noted beside the verdict,
and the no-pair exit names the patterns it searched - a defaulted verdict never reads as the judgement
of a named pair.

    python tools/ops/verify_stage1_perf.py                       # newest pair under outputs/receipts, announced as [default]
    python tools/ops/verify_stage1_perf.py --perf <path> --run <path>   # the pair a claim is made on
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECEIPTS = os.path.join(ROOT, "outputs", "receipts")

# config.VRAM_BUDGET_MB / the worker cap this project runs under (AGENTS.md rule 4 and Profile 4).
DEDICATED_CAP_MB = 20876.0
SHARED_FLOOR_MB = 256.0
CV_MAX = 0.03
LEGACY_WARM_DENOISE_S = 46.9
MEASURED_RUNS = 5
# Three warmups, per msg-044's ruling and msg-045's dark-lane fallback grant to ZCode-2: the
# binary has run three warmups since Stage 1 (a third lets the card settle after a cold first
# warmup produced the 3.20% CV figure), and msg-040 names the three-warmup protocol as the
# specification this gate verifies. Warmups never enter the CV statistic; no bar moves.
WARMUP_RUNS = 3
# How far the first warmup may sit above the measured mean before the set is called a cold ramp (see the gate's comment).
STEADY_MARGIN = 1.15
# How often the runner sampled the card (Z-258). The peak and any zero-spill claim come from the sampler, so a coarse
# sampler can miss a transient: the Z-153 _009 pair sampled every 2.5 s against a 0.1 s target (69 samples). At or below
# this bound the reading is fine; above it the claim names the interval and what it could have missed on its verdict line;
# a receipt that records no interval at all is refused, because it cannot name its blind window.
SAMPLE_INTERVAL_MAX_S = 0.25
# Gate 6 (Z-231). The test prints its summary with %.2f and writes the set with six significant digits, so a printed figure ties to the
# set's when the two agree to half a unit of the printed digit (plus the rounding of the written one).
PRINTED_TOLERANCE = 0.0051
# The set is written while the test runs: the run's window is the receipt's `started` to `started` + timing.wall_s. The receipt's start is
# read a little before the process starts and the set is written a few seconds before the process exits, so a slack on both sides.
WINDOW_SLACK_S = 30.0
# The summary line of native/tests/core/ltx25_uncensored_pipeline_test.cpp as its printf format renders it; probe_perf_contract.py renders
# the real format string and parses it with this expression, so a change to the line fails the probe instead of silencing the gate.
SUMMARY_LINE = re.compile(
    r"warmup denoise:\s*(?P<warm>[0-9.]+ s(?:, [0-9.]+ s)*);\s*measured denoise mean\s*(?P<mean>[0-9.]+) s\s*"
    r"\(CV\s*(?P<cv>[0-9.]+)%\),\s*wall mean\s*(?P<wall>[0-9.]+) s;\s*legacy warm denoise\s*(?P<legacy>[0-9.]+) s\s*->\s*"
    r"(?P<speedup>[0-9.]+)x")


def newest(pattern: str) -> str | None:
    paths = sorted(glob.glob(os.path.join(RECEIPTS, pattern)), key=os.path.getmtime)
    return paths[-1] if paths else None


def die(message: str) -> None:
    """A receipt that is missing or unreadable is exit 2, the code the docstring promises; sys.exit(<text>) is 1, the code of a failed gate."""
    print(message, file=sys.stderr)
    sys.exit(2)


def load(path: str, what: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        die(f"cannot read the {what} receipt {path}: {error}")
    except ValueError as error:
        die(f"the {what} receipt {path} is not JSON: {error}")


def printed_summary(run: dict) -> dict | None:
    """The test's last summary line in the run receipt's stdout tail as numbers, or None when the receipt carries none."""
    tail = run.get("stdout_tail")
    text = "\n".join(str(row) for row in tail) if isinstance(tail, list) else (tail if isinstance(tail, str) else "")
    last = None
    for last in SUMMARY_LINE.finditer(text):
        pass
    if last is None:
        return None
    return {"warmups": [float(x) for x in re.findall(r"([0-9]+\.[0-9]+) s", last.group("warm"))],
            "mean": float(last.group("mean")), "cv_pct": float(last.group("cv")), "wall_mean": float(last.group("wall")),
            "speedup": float(last.group("speedup"))}


def figures_off(perf: dict, printed: dict) -> list[str]:
    """Every figure of the set that the run's own printed summary does not carry, worded with both numbers."""
    off: list[str] = []
    warmups = perf.get("warmup_denoise_s") or []
    if len(warmups) != len(printed["warmups"]):
        off.append(f"{len(warmups)} warmups in the set, {len(printed['warmups'])} printed")
    else:
        for index, (written, shown) in enumerate(zip(warmups, printed["warmups"]), 1):
            if not (isinstance(written, (int, float)) and abs(written - shown) <= PRINTED_TOLERANCE):
                off.append(f"warmup {index}: set {written}, printed {shown:.2f} s")
    for label, key, scale, shown, unit in (("mean", "denoise_mean_s", 1.0, printed["mean"], "s"),
                                           ("CV", "denoise_cv", 100.0, printed["cv_pct"], "%"),
                                           ("wall mean", "wall_mean_s", 1.0, printed["wall_mean"], "s"),
                                           ("speedup", "speedup_vs_legacy_denoise", 1.0, printed["speedup"], "x")):
        written = perf.get(key)
        if not (isinstance(written, (int, float)) and abs(written * scale - shown) <= PRINTED_TOLERANCE):
            off.append(f"{label}: set {round(written * scale, 4) if isinstance(written, (int, float)) else written}, printed {shown:.2f} {unit}")
    return off


def run_window(run: dict) -> tuple[float, float] | None:
    """The run's window as epoch seconds (local clock, as the receipt writes it), or None when the receipt does not carry one."""
    started = run.get("started")
    wall = (run.get("timing") or {}).get("wall_s")
    if not isinstance(started, str) or isinstance(wall, bool) or not isinstance(wall, (int, float)):
        return None
    try:
        begin = datetime.fromisoformat(started).timestamp()
    except ValueError:
        return None
    return begin - WINDOW_SLACK_S, begin + float(wall) + WINDOW_SLACK_S


def preserved_copies(run: dict) -> list[str]:
    """The files the run receipt lists as the job's preserved outputs that exist on disk (a relative path is the repository's)."""
    listed = run.get("job_outputs_preserved")
    found = []
    for entry in listed if isinstance(listed, list) else []:
        path = str(entry) if os.path.isabs(str(entry)) else os.path.join(ROOT, str(entry))
        if os.path.isfile(path):
            found.append(path)
    return found


def named_stale(run: dict, perf_path: str) -> bool:
    """True when the run receipt lists the set under job_outputs_stale: an env-named file the job did not write."""
    listed = run.get("job_outputs_stale")
    base = os.path.basename(perf_path)
    for entry in listed if isinstance(listed, list) else []:
        name = entry.get("path") if isinstance(entry, dict) else entry
        if isinstance(name, str) and os.path.basename(name.replace("\\", "/")) == base:
            return True
    return False


def same_bytes(first: str, second: str) -> bool:
    with open(first, "rb") as one, open(second, "rb") as two:
        return one.read() == two.read()


def clock(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%H:%M:%S")


def tie_to_run(perf: dict, perf_path: str, run: dict) -> tuple[bool | None, str]:
    """Gate 6: (True the set is this run's, False it is not, None the receipt cannot show it) and the words for it."""
    held: list[str] = []
    broken: list[str] = []
    printed = printed_summary(run)
    copies = preserved_copies(run)
    window = run_window(run)
    written_at = os.path.getmtime(perf_path)
    inside = None if window is None else window[0] <= written_at <= window[1]
    if named_stale(run, perf_path):
        broken.append("the run receipt lists this file under job_outputs_stale: the job did not write it")
    if printed is not None:
        off = figures_off(perf, printed)
        if off:
            broken.append("the run's own printed summary does not carry the set's figures - " + "; ".join(off[:4]))
        else:
            held.append(f"the run's own printed summary equals the set ({len(printed['warmups'])} warmups, mean, CV, wall mean, speedup)")
    if copies:
        if any(same_bytes(perf_path, copy) for copy in copies):
            held.append("byte-equal to the copy the run preserved")
        else:
            broken.append(f"not byte-equal to any of the {len(copies)} file(s) the run preserved as the job's output")
    if printed is None and not copies and window is not None:
        (held if inside else broken).append(
            "no printed summary or preserved copy in the run receipt; written inside the run's window" if inside else
            "no printed summary or preserved copy in the run receipt, and the set was not written while the run ran")
    where = ""
    if window is not None:
        where = (f"; the set was written {clock(written_at)}, the run's window is {clock(window[0] + WINDOW_SLACK_S)} to "
                 f"{clock(window[1] - WINDOW_SLACK_S)} (+/- {WINDOW_SLACK_S:.0f} s)")
        if inside is False and not broken:
            where += "; outside it, so this file is a copy of that set"
    if broken:
        return False, "; ".join(broken) + " - this is not this run's set" + where
    if held:
        return True, "; ".join(held) + where
    return None, ("the run receipt carries no summary line (stdout_tail), no preserved copy and no start and wall time, so it cannot show "
                  "that the set is its own")


class Gates:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool | None, str]] = []

    def check(self, name: str, ok: bool, detail: str) -> bool:
        self.rows.append((name, bool(ok), detail))
        return bool(ok)

    def skip(self, name: str, detail: str) -> None:
        self.rows.append((name, None, detail))

    def report(self) -> int:
        width = max(len(name) for name, _, _ in self.rows)
        failed = 0
        for name, ok, detail in self.rows:
            mark = "PASS" if ok else ("SKIP" if ok is None else "FAIL")
            if ok is False:
                failed += 1
            print(f"  [{mark}] {name.ljust(width)}  {detail}")
        return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--perf", help="perf set receipt (default: newest *gguf*perf*.json, announced as [default])")
    parser.add_argument("--run", help="leased run receipt (default: newest native_gpu_gemm_check_*.json, announced as [default])")
    args = parser.parse_args()

    # Each default picks the newest file of its own kind, so a defaulted pairing is one nobody chose:
    # announced before the gates and noted beside the verdict, or the run is not read as judging a pair (Z-289).
    defaulted = []
    perf_path = args.perf
    if perf_path is None:
        perf_path = newest("*gguf*perf*.json")
        defaulted.append(("--perf", "*gguf*perf*.json", perf_path))
    run_path = args.run
    if run_path is None:
        run_path = newest("native_gpu_gemm_check_*.json")
        defaulted.append(("--run", "native_gpu_gemm_check_*.json", run_path))
    if perf_path is None or run_path is None:
        searched = "; ".join(f"{flag}: no file matching {pattern} under outputs/receipts"
                             for flag, pattern, path in defaulted if path is None)
        die(f"no receipt pair found ({searched}): pass --perf and --run to judge a named pair")

    perf = load(perf_path, "perf set")
    run = load(run_path, "run")
    gates = Gates()

    for flag, pattern, path in defaulted:
        print(f"[default] {flag} not given: judging the newest {pattern} = {os.path.relpath(path, ROOT)}"
              " - pass --perf and --run to judge a named pair")
    print(f"perf set : {os.path.relpath(perf_path, ROOT)}")
    print(f"leased run: {os.path.relpath(run_path, ROOT)}")
    print()

    # 1. the run itself
    gates.check("leased run", run.get("dry_run") is False, f"dry_run={run.get('dry_run')}")
    gates.check("run verdict", run.get("verdict") == "PASS", f"verdict={run.get('verdict')!r} exit={run.get('exit_code')}")
    gates.check("test binary", run.get("test") == "ltx25_uncensored_pipeline_test", f"test={run.get('test')!r}")

    # 2. attributable to a commit. Two distinct ways a receipt can fail this, and the runner records them separately
    # (51bc2b8): the tree was dirty when the run happened, or the binary was older than the newest tracked source - a
    # stale binary reads a clean tree as soon as anyone commits it, which is why the second flag exists.
    dirty = run.get("native_sources_modified_since_commit")
    stale = run.get("native_binary_older_than_sources")
    newest_src = run.get("attribution_newest_source") or {}
    gates.check("clean tree", dirty is False,
                f"native_sources_modified_since_commit={dirty} commit={str(run.get('commit', ''))[:7]}"
                + ("" if dirty is False else " - the tree was dirty at run time, so the number is not the commit's"))
    if stale is None:
        gates.skip("fresh binary", "the receipt predates the binary-vs-sources check (51bc2b8), so it cannot show it")
    else:
        plugin_stale = run.get("native_plugin_older_than_sources")
        stale_any = stale is True or plugin_stale is True
        what = []
        if stale is True:
            what.append("the test binary")
        if plugin_stale is True:
            what.append("the plugin")
        gates.check("fresh binary", not stale_any,
                    f"native_binary_older_than_sources={stale} native_plugin_older_than_sources={plugin_stale}"
                    + (f" - {' and '.join(what)} older than {newest_src.get('path')} ({newest_src.get('mtime_utc')}), so the run"
                       " measured something other than the sources it is being credited to" if stale_any else ""))

    # 3. shared spill (AGENTS.md rule 4)
    memory = run.get("gpu_memory_of_test_process") or {}
    over = memory.get("shared_over_floor_mb")
    gates.check("shared spill", memory.get("memory_verdict") == "within_floor" and over == 0,
                f"memory_verdict={memory.get('memory_verdict')!r} peak_shared={memory.get('peak_shared_mb')} MB "
                f"over_floor={over} MB in {memory.get('samples_above_floor')} of {memory.get('samples')} samples")

    # 4. dedicated budget, two independent readings
    run_peak = memory.get("peak_dedicated_mb")
    gates.check("dedicated (sampled)", isinstance(run_peak, (int, float)) and run_peak < DEDICATED_CAP_MB,
                f"{run_peak} MB < {DEDICATED_CAP_MB:.0f} MB")
    peaks = [row.get("peak_mb") for row in perf.get("measured", []) if isinstance(row.get("peak_mb"), (int, float))]
    gates.check("dedicated (pipeline)", bool(peaks) and max(peaks) < DEDICATED_CAP_MB,
                f"worst of {len(peaks)} measured {max(peaks) if peaks else None} MB < {DEDICATED_CAP_MB:.0f} MB")

    # 4b. how often the card was sampled (Z-258). The peak and the zero-spill claim above come from the runner's sampler,
    # and a sampler coarser than the transient it needs to see can miss it entirely: the Z-153 _009 pair sampled every
    # 2.5 s against its own 0.1 s target and still read a 93.7 MB shared peak. The rule is fail-honest, not silent: an
    # interval above the bound is named here and beside the verdict; a receipt that records no interval is refused.
    coarse = None
    vram_block = run.get("vram") or {}
    interval = vram_block.get("sample_interval_s")
    target = vram_block.get("sample_interval_s_target")
    if interval is None:
        gates.check("sampling interval", False,
                    "the run receipt records no vram.sample_interval_s: the sampled peak's blind window cannot be named, so the reading is refused")
    elif not isinstance(interval, (int, float)) or interval <= 0:
        gates.check("sampling interval", False, f"vram.sample_interval_s={interval!r} is not a positive number")
    elif interval <= SAMPLE_INTERVAL_MAX_S:
        gates.check("sampling interval", True, f"sampled every {interval} s (target {target} s), at or below the {SAMPLE_INTERVAL_MAX_S} s bound")
    else:
        coarse = (interval, target)
        gates.check("sampling interval", True,
                    f"sampled every {interval} s against a {target} s target: a transient shorter than {interval} s could have been missed, and this verdict names it")

    # 5. the set the claim is made on
    warmups = perf.get("warmup_denoise_s") or []
    measured = perf.get("measured") or []
    gates.check("set shape", len(warmups) == WARMUP_RUNS and len(measured) == MEASURED_RUNS,
                f"{len(warmups)} warmup, {len(measured)} measured (want {WARMUP_RUNS} and {MEASURED_RUNS})")
    # A set that began before the card reached steady state measures the ramp, not the job: measured on this machine, a
    # cold first warmup is 33.25 s against a 12.98 s steady step, and the five runs after it still decay (14.07 -> 12.87),
    # which alone put the CV at 3.20% with nothing wrong with the code. The same binary, started warm, gives 13.56 s and
    # 0.72%. The warmups only precondition the card when the first of them does not start from cold, so the receipt has to
    # show it: the first warmup must be within STEADY_MARGIN of the measured mean, or the set is refused as unsteady.
    first_warmup = warmups[0] if warmups else None
    mean_for_start = perf.get("denoise_mean_s")
    if isinstance(first_warmup, (int, float)) and isinstance(mean_for_start, (int, float)) and mean_for_start > 0:
        ratio = first_warmup / mean_for_start
        gates.check("steady at start", ratio <= STEADY_MARGIN,
                    f"first warmup {first_warmup:.2f} s is {ratio:.2f}x the measured mean {mean_for_start:.2f} s "
                    f"(<= {STEADY_MARGIN:.2f}x); above it the set measured the cold ramp, not the steady job")
    else:
        gates.skip("steady at start", "no warmup_denoise_s[0] or denoise_mean_s to compare")
    cv = perf.get("denoise_cv")
    gates.check("steady CV", isinstance(cv, (int, float)) and cv <= CV_MAX,
                f"{100.0 * cv:.2f}% <= {100.0 * CV_MAX:.0f}%" if isinstance(cv, (int, float)) else "no denoise_cv")
    mean = perf.get("denoise_mean_s")
    gates.check("faster than legacy", isinstance(mean, (int, float)) and mean < LEGACY_WARM_DENOISE_S,
                f"{mean} s < {LEGACY_WARM_DENOISE_S} s (legacy warm denoise)"
                + (f", {LEGACY_WARM_DENOISE_S / mean:.2f}x" if isinstance(mean, (int, float)) and mean else ""))
    digests = [tuple(r.get("latent_sha256") or []) for r in measured]
    identical = bool(digests) and all(d == digests[0] for d in digests) and all(digests[0])
    gates.check("latents converge", identical and perf.get("latents_identical_across_measured") is not False,
                f"{len(set(digests))} distinct digest set(s) across {len(digests)} measured runs")

    # 6. the two receipts belong together (Z-231)
    belongs, why = tie_to_run(perf, perf_path, run)
    if belongs is None:
        gates.skip("set is this run's", why)
    else:
        gates.check("set is this run's", belongs, why)

    print()
    verdict = gates.report()
    print()
    if verdict == 0:
        print("Stage 1 perf: QUALIFIED - every gate above holds on these two receipts.")
    else:
        print("Stage 1 perf: NOT QUALIFIED - a speed claim cannot be made from this pair as it stands.")
    if defaulted:
        print("note: this verdict used a defaulted receipt (see [default] above) and names no intended pair.")
    if coarse:
        print(f"note: the card was sampled every {coarse[0]} s (target {coarse[1]} s), so a transient shorter than {coarse[0]} s "
              "could have been missed by the sampled peak and by any zero-spill reading (Z-258).")
    return verdict


if __name__ == "__main__":
    sys.exit(main())
