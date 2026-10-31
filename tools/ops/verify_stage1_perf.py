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
     legacy baseline, and the stage latents byte-identical across every measured run.

A red gate is reported with the number that failed, never as a rounded verdict. Exit codes: 0 every gate
passed; 1 a gate failed; 2 a receipt is missing or unreadable.

    python tools/ops/verify_stage1_perf.py                       # newest pair under outputs/receipts
    python tools/ops/verify_stage1_perf.py --perf <path> --run <path>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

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


def newest(pattern: str) -> str | None:
    paths = sorted(glob.glob(os.path.join(RECEIPTS, pattern)), key=os.path.getmtime)
    return paths[-1] if paths else None


def load(path: str, what: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as error:
        sys.exit(f"cannot read the {what} receipt {path}: {error}")
    except ValueError as error:
        sys.exit(f"the {what} receipt {path} is not JSON: {error}")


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
    parser.add_argument("--perf", help="perf set receipt (default: newest *gguf*perf*.json)")
    parser.add_argument("--run", help="leased run receipt (default: newest native_gpu_gemm_check_*.json)")
    args = parser.parse_args()

    perf_path = args.perf or newest("*gguf*perf*.json")
    run_path = args.run or newest("native_gpu_gemm_check_*.json")
    if perf_path is None or run_path is None:
        sys.exit("no receipt pair found: pass --perf and --run")

    perf = load(perf_path, "perf set")
    run = load(run_path, "run")
    gates = Gates()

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
    newest = run.get("attribution_newest_source") or {}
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
                    + (f" - {' and '.join(what)} older than {newest.get('path')} ({newest.get('mtime_utc')}), so the run"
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

    print()
    verdict = gates.report()
    print()
    if verdict == 0:
        print("Stage 1 perf: QUALIFIED - every gate above holds on these two receipts.")
    else:
        print("Stage 1 perf: NOT QUALIFIED - a speed claim cannot be made from this pair as it stands.")
    return verdict


if __name__ == "__main__":
    sys.exit(main())
