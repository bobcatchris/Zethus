#!/usr/bin/env python
"""CPU-only probe for the Phase 5 statistical suite (tools/ops/stat_suite.py). No card, no lease, no gateway.

Three jobs, in this order:

  1. **Differential**: the pure functions against hand-computed values, including the one comparison this project has
     already decided - the CV is the population standard deviation over the mean, and at n=5 a sample-sd CV is 12 %
     larger. A borderline set (population CV 2.9 %, sample CV 3.2 %) is run through the real definition and through the
     sample one, so the difference is a number and not a hope.
  2. **Sensitivity (mutants)**: each mutant replaces one judgement with a plausible wrong one, and the probe states what
     changes. A judgement whose wrong version changes nothing is not a test, in this project's own words, so every
     mutant is listed with its effect and a survivor fails the probe. The mutants are in-process (save/set/restore), so
     the file under test is never edited.
  3. **The real tree**: the plan validates, every baseline pin matches the file on disk, the plan's rows are the same
     four workloads the soak freezes, the readings agree with what the board rows already say, and nothing here has
     touched the card.

    python tools/ops/probe_stat_suite.py
    python tools/ops/probe_stat_suite.py --verbose

Exit codes: 0 every check passed; 1 a check failed (a surviving mutant is a failure, not a note).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stat_suite as S                                                    # noqa: E402

ROOT = S.ROOT
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive
FAILURES: list[str] = []
ROWS: list[tuple[str, bool, str]] = []
VERBOSE = False


def check(name: str, ok: bool, detail: str = "") -> None:
    ROWS.append((name, bool(ok), detail))
    if not ok:
        FAILURES.append(f"{name}: {detail}")
    if VERBOSE or not ok:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def near(a: float | None, b: float, tol: float = 1e-9) -> bool:
    return a is not None and abs(a - b) <= tol


def nested_get(obj, *path):
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


# ======================================================================================== fakes (the self-test's, reused)

def fake_receipt(denoise: float, spill: float = 0.0, raw: float = 120.0, digests: tuple[str, str] = ("a" * 64, "b" * 64),
                 stamp: bool = True, mode: str = "hybrid", e2e: float = 80.0) -> dict:
    receipt = {
        "receipt": "zethus.generation-proof/v1", "job_id": "zethus_job_probe", "outcome": "job_completed", "verdict": "PASS",
        "execution_mode": mode,
        "request": {"model_id": "m", "prompt": "p", "steps": 8, "resolution": "640x384", "seed": 1, "frames": 17},
        "timing": {"denoise_ms": denoise, "steady_step_ms": denoise / 20.0, "end_to_end_s": e2e},
        "component_routes": {"transformer": "native", "text_encoder": "python_compatibility"},
        "kernel_ids": ["hip.gemm"], "vram_shared_mb": round(spill, 1), "phases": ["cold_load", "denoise", "end_to_end"],
        "vram": {"peak_shared_spill_mb": spill, "peak_shared_process_mb": raw, "peak_pinned_held_mb": 176.0,
                 "peak_shared_allowance_mb": 432.0, "shared_floor_mb": 256.0, "shared_accounting": "pinned",
                 "samples": 22, "peak_dedicated_mb": 15000.0, "peak_shared_unaccounted_mb": max(0.0, raw - 176.0),
                 "shared_timeline": [[0.0, 15000.0, spill, raw, 176.0, max(0.0, raw - 176.0)]],
                 "phases": [[0.0, "cold_load", "cold_load"], [1.0, "denoise", "denoise"]]},
        "latents": {"stage1": {"sha256": digests[0], "finite": True}, "stage2": {"sha256": digests[1], "finite": True}},
        "core_vram": {"peak_shared_mb": 60.0, "peak_dedicated_mb": 15000.0, "samples": 7,
                      "timeline": [[0.0, 1000.0, 40.0]], "pid": 1234},
    }
    if stamp:
        receipt["conditions"] = {"cpu_load": {"schema": "zethus.cpu_load/1", "samples": 85,
                                              "windows": {"during_job": {"mean_pct": 22.0, "max_pct": 40.0}}}}
    return receipt


class Clock:
    def __init__(self):
        self.t = 1_700_000_000.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds

    def iso(self, epoch=None):
        from datetime import datetime
        return datetime.fromtimestamp(self.t if epoch is None else epoch).astimezone().isoformat(timespec="seconds")


class Host:
    def __init__(self, pending=0):
        self._pending = pending

    def free_ram_mb(self):
        return 32_000.0

    def free_disk_mb(self):
        return 200_000.0

    def staging_dirs(self):
        return 0

    def pending_jobs(self):
        return self._pending

    def lease_holder(self):
        return {"agent": "gpu-daemon"}


class Stack:
    def __init__(self, device: dict | None = None):
        self.stopped = 0
        self.device = device or {}

    def device_memory(self):
        return self.device

    def preflight(self):
        return True, "probe port free"

    def core_info(self):
        return {"built_from": "probe", "fresh": True, "reason": "probe"}

    def health(self):
        return {"status": "ok", "limits": {"memory_profile": 4}}

    def start(self):
        return True, "probe stack up"

    def stop(self):
        self.stopped += 1


class Runner:
    """Writes a receipt per run on the fake clock, so gate 14's window check has a real file to read."""

    def __init__(self, tmp: Path, series: list[float], spill: float = 0.0, stamp: bool = True, raw: float = 120.0,
                 identical: bool = True, mode: str = "hybrid"):
        self.tmp, self.series, self.spill, self.stamp, self.raw = tmp, list(series), spill, stamp, raw
        self.identical, self.mode, self.calls = identical, mode, 0
        self.clock = Clock()
        self.tmp.mkdir(parents=True, exist_ok=True)

    def run(self, row, tag, timeout_s):
        index = self.calls
        self.calls += 1
        denoise = self.series[min(index, len(self.series) - 1)]
        digest = ("a" * 64, "b" * 64) if self.identical else ("a" * 63 + str(index % 10), "b" * 64)
        receipt = fake_receipt(denoise, spill=self.spill, raw=self.raw, stamp=self.stamp, mode=self.mode, digests=digest)
        path = self.tmp / f"{tag}.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        written = self.clock.now()
        self.clock.t += 60.0
        text = (f"[dispatch] job {receipt['job_id']}: {row['id']}\n  end-to-end {receipt['timing']['end_to_end_s']:.2f} s\n"
                f"  receipt: {path}\n[VERDICT: PASS]\n")
        os.utime(path, (written, written))
        return S.RunResult(0, str(path), receipt, text, str(self.tmp / f"{tag}.log"))


def make_env(tmp: Path, runner: Runner, host: Host | None = None, stack: Stack | None = None) -> S.Env:
    return S.Env(runner.clock, host or Host(), stack or Stack(), runner, root=tmp)


def build_tree(tmp: Path) -> tuple[dict, dict]:
    """A miniature tree the harness can run against: a baseline, a config, and a route table."""
    (tmp / "backend" / "app" / "engine" / "ipc").mkdir(parents=True, exist_ok=True)
    (tmp / "backend" / "app" / "config.py").write_text(
        "MEMORY_PROFILE_IMAGE_DEFAULT = 1\nMEMORY_PROFILE_VIDEO_DEFAULT = 4\nVRAM_SHARED_LIMIT_MB = 0.0\n", encoding="utf-8")
    (tmp / "backend" / "app" / "engine" / "ipc" / "native_routes.json").write_text(json.dumps(
        {"minimum_qualification": "e2e_verified",
         "routes": [{"family": "ltx25_distilled", "qualification": "e2e_verified", "mode": "hybrid"}]}), encoding="utf-8")
    baseline = {"claim": {"warmup_runs": 2, "measured_runs_min": 5, "cv_max_percent": 3.0}, "tolerances": {"provisional": False}}
    (tmp / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    plan = {
        "schema": S.SCHEMA_PLAN, "distribution_id": "probe", "warmups": 2, "runs": 5, "max_extra_runs": 2,
        "metrics": {"primary": "timing.denoise_ms", "secondary": "timing.steady_step_ms", "cv_definition": "population sd / mean"},
        "bars": {"cv_max_pct": 3.0, "judged_spill_mb_max": 0.0, "shared_floor_mb": 256.0, "dedicated_peak_mb_max": 20876.0,
                 "steady_first_warmup_ratio_max": 1.15, "min_measured_runs": 5, "warmups_exact": 2},
        "conditions": {"require_queue_empty": True, "require_one_holder": True, "ram_floor_mb": 4096, "disk_floor_mb": 20480},
        "workloads": [{"id": "fake-short", "state": "frozen", "family": "ltx25_distilled", "baseline": "baseline.json",
                       "baseline_sha256": S.sha256_file(tmp / "baseline.json"), "timeout_s": 60, "expect_identical_latents": True,
                       "request": {"model_id": "m", "prompt": "p", "resolution": "640x384", "frames": 17, "steps": 8, "seed": 1,
                                   "expect_engine": "hybrid"}}],
        "environment": {"allowed": ["ZETHUS_GPU_LEASE_HELD"]},
        "production_defaults": {"image_profile": 1, "video_profile": 4, "vram_shared_limit_mb": 0.0},
        "submission": {"lane": "supervisor", "tickets": "Z-250 Z-252"},
    }
    return plan, plan["workloads"][0]


def wrap_one_unquotable(runner: Runner) -> Runner:
    """The runner's fifth measured run loses its load stamp; everything else is untouched."""
    inner = runner.run

    def run_(row, tag, timeout_s):
        result = inner(row, tag, timeout_s)
        if tag.endswith("measured5"):
            result.receipt.pop("conditions", None)
        return result
    runner.run = run_
    return runner


def run_set(tmp: Path, plan: dict, row: dict, series: list[float], **runner_kw) -> dict:
    runner = Runner(tmp / "runs", series, **runner_kw)
    suite = S.StatSuite(plan, make_env(tmp, runner), tmp / "out", receipts_root=tmp, write=False)
    return suite.run_set(row)


def verdict_of(tmp: Path, plan: dict, row: dict, series: list[float], **runner_kw) -> str:
    return run_set(tmp, plan, row, series, **runner_kw)["verdict"]


def fresh(tmp: Path) -> Path:
    sub = tmp / f"case{len(ROWS)}"
    sub.mkdir(parents=True, exist_ok=True)
    return sub


def env_with_lease() -> str | None:
    saved = os.environ.get("ZETHUS_GPU_LEASE_HELD")
    os.environ["ZETHUS_GPU_LEASE_HELD"] = "1"
    return saved


def restore_lease(saved: str | None) -> None:
    if saved is None:
        os.environ.pop("ZETHUS_GPU_LEASE_HELD", None)
    else:
        os.environ["ZETHUS_GPU_LEASE_HELD"] = saved


# ==================================================================================================== 1. differential

def differential(tmp: Path) -> None:
    # The CV definition, at the boundary that matters: this is the comparison the project already decided.
    series = [96.0, 100.0, 100.0, 104.0, 100.0]           # population sd 2.5298, mean 100 -> 2.53 %
    pop = S.cv_pct(series)
    n = len(series)
    m = sum(series) / n
    sample = (sum((x - m) ** 2 for x in series) / (n - 1)) ** 0.5 / m * 100.0
    check("CV is the population sd over the mean (2.53 % on a set whose sample CV is 2.83 %)",
          near(pop, 2.5298221281347035, 1e-9) and sample > pop, f"population {pop:.4f} %, sample {sample:.4f} %")
    borderline = [96.0, 98.5, 100.0, 101.5, 104.0]        # population 2.70 %, sample 3.02 %: either side of the 3 % bar
    bm = sum(borderline) / 5
    pop_b = S.cv_pct(borderline)
    sample_b = (sum((x - bm) ** 2 for x in borderline) / 4) ** 0.5 / bm * 100.0
    check("a borderline set's two CV definitions land either side of the 3 % bar at n=5",
          pop_b < 3.0 < sample_b, f"population {pop_b:.4f} %, sample {sample_b:.4f} %")

    check("one value has no CV", S.cv_pct([5.0]) is None)
    check("the mean of an empty series is None", S.mean([]) is None)

    # The plan hash is the file's content, never the local path a caller hung on the dict.
    plan = {"schema": S.SCHEMA_PLAN, "distribution_id": "hash", "a": 1}
    check("the plan hash ignores a path hung on the dict", S.plan_hash(plan) == S.plan_hash({**plan, "path": r"S:\somewhere\x.json"}))
    check("the plan hash still moves when the plan moves", S.plan_hash(plan) != S.plan_hash({**plan, "a": 2}))

    # Spill: the judged figure is the engine's, and the raw one is named beside it.
    receipt = fake_receipt(1000.0, spill=0.0, raw=900.0)
    spill = S.spill_of(receipt)
    check("the judged spill is the receipt's spill figure, not the raw shared figure",
          spill["judged_mb"] == 0.0 and spill["raw_process_mb"] == 900.0 and spill["complete"] is True,
          f"judged {spill['judged_mb']} raw {spill['raw_process_mb']}")
    no_raw = fake_receipt(1000.0)
    no_raw["vram"].pop("peak_shared_process_mb")
    check("a receipt with no raw figure cannot support the judgement", S.spill_of(no_raw)["complete"] is False)
    no_samples = fake_receipt(1000.0)
    no_samples["vram"]["samples"] = 0
    check("a receipt with no VRAM sample cannot support the judgement (Z-211/E14)", S.spill_of(no_samples)["complete"] is False)

    # gate 14's parsers read the two programs' own words.
    text = "[dispatch] job zethus_job_abc: x\n  end-to-end 79.43 s\n  receipt: S:\\Zethus\\outputs\\receipts\\x.json\n"
    check("the dispatch line's job id is read", S.printed_job_id(text) == "zethus_job_abc")
    check("the printed end-to-end is read", S.printed_end_to_end(text) == 79.43)
    check("the printed receipt path is read", (S.printed_receipt_path(text) or "").endswith("x.json"))
    check("a dispatch line with no job id is not invented", S.printed_job_id("nothing here") is None)

    # The machine's load is a measurement condition, not decoration: its numbers go into the record beside the CV.
    load = S.cpu_load_of(fake_receipt(1000.0))
    check("the machine-load numbers are read off the receipt's own stamp",
          load["during_mean_pct"] == 22.0 and load["during_max_pct"] == 40.0 and load["samples"] == 85, json.dumps(load))
    empty_load = S.cpu_load_of({"receipt": "x"})
    check("a receipt with no stamp yields no load numbers, not zeros",
          empty_load["during_mean_pct"] is None and empty_load["during_max_pct"] is None, json.dumps(empty_load))

    # The request identity: the negative prompt is excluded for a stated reason, the fields both carry are judged.
    row = {"request": {"model_id": "m", "prompt": "p", "resolution": "640x384", "steps": 8, "seed": 1, "frames": 17}}
    checks = S.request_identity(fake_receipt(1.0), row)
    check("the request identity judges the fields the receipt carries", all(c.ok is True for c in checks),
          str([(c.name, c.ok) for c in checks]))
    wrong = fake_receipt(1.0)
    wrong["request"]["seed"] = 999
    mismatch = [c for c in S.request_identity(wrong, row) if c.ok is False]
    check("a run on a different seed is not the frozen workload", len(mismatch) == 1 and "seed" in mismatch[0].name,
          mismatch[0].detail if mismatch else "not caught")
    missing = fake_receipt(1.0)
    missing["request"].pop("frames")
    check("a field the route does not carry is SKIP, not PASS and not FAIL",
          any(c.ok is None and "frames" in c.name for c in S.request_identity(missing, row)))


# ==================================================================================================== 2. mutants

def mutants(tmp: Path) -> None:
    """Each mutant replaces one judgement with a plausible wrong one; the probe states what changed.

    A mutant that changes nothing means the judgement it replaces was not load-bearing. Each case is saved, applied,
    observed and restored in the same run, so the tree under test is never edited.
    """
    saved = env_with_lease()
    try:
        sub = fresh(tmp)
        plan, row = build_tree(sub)
        base_series = [55_000.0, 55_000.0] + [50_000.0, 50_500.0, 49_800.0, 50_200.0, 50_100.0]

        # M1: the judged spill read as the raw figure minus the floor (the daemon's own per-process formula), which is
        # the mistake AGENTS.md rule 4 exists against: Profile 4 books its pinned staging as shared by design.
        clean = verdict_of(sub, plan, row, base_series, raw=1_200.0)               # judged 0.0, raw 1200 -> pinned 1024+
        real_spill = S.spill_of
        try:
            S.spill_of = lambda r: {**real_spill(r), "judged_mb": max(0.0, (r.get("vram") or {}).get("peak_shared_process_mb") or 0.0) - 256.0}
            mutant = verdict_of(sub, plan, row, base_series, raw=1_200.0)
        finally:
            S.spill_of = real_spill
        check("M1 (judged spill read as raw minus floor) is caught: a clean run with 1,200 MB raw becomes FAILED",
              clean == "QUALIFIED" and mutant == "FAILED", f"real {clean}, mutant {mutant}")

        # M2: the CV as a fraction instead of a percent (the most plausible off-by-a-hundred in this judgement).
        real_cv = S.cv_pct
        loose = [44_000.0, 56_000.0, 45_000.0, 55_000.0, 50_000.0]
        tight = verdict_of(sub, plan, row, [55_000.0, 55_000.0] + loose)
        try:
            S.cv_pct = lambda values: (lambda v: v / 100.0 if v is not None else None)(real_cv(values))
            as_fraction = verdict_of(sub, plan, row, [55_000.0, 55_000.0] + loose)
        finally:
            S.cv_pct = real_cv
        check("M2 (CV as a fraction of 1 instead of a percent) is caught: a 9.88 % set passes only under the mutant",
              tight == "FAILED" and as_fraction == "QUALIFIED", f"real {tight}, mutant {as_fraction}")

        # M3: the sample standard deviation instead of the population one, on a set built to sit between them.
        between = [55_000.0, 55_000.0, 96_000.0, 98_500.0, 100_000.0, 101_500.0, 104_000.0]
        real = verdict_of(sub, plan, row, between)
        try:
            def sample_cv(values):
                if len(values) < 2:
                    return None
                m = sum(values) / len(values)
                sd = (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5
                return 100.0 * sd / m
            S.cv_pct = sample_cv
            mutated = verdict_of(sub, plan, row, between)
        finally:
            S.cv_pct = real_cv
        check("M3 (sample sd instead of population sd) changes the verdict on a set between the two definitions",
              real == "QUALIFIED" and mutated == "FAILED",
              f"population {S.cv_pct([96_000.0, 98_500.0, 100_000.0, 101_500.0, 104_000.0]):.2f} % -> {real}, "
              f"sample -> {mutated}")

        # M4: gate 14 with its uniqueness rule dropped: one receipt file serving two runs. The reused copy is stamped
        # inside the second run's window on purpose - that is the case the window cannot tell apart (Z-231 one level down),
        # so the uniqueness rule is the only thing that refuses it.
        real_tie = S.gate14_tie
        runner = Runner(sub / "m4", [55_000.0] * 2 + [50_000.0] * 5)
        inner = runner.run

        def reuse(row_, tag, timeout_s):
            result = inner(row_, tag, timeout_s)
            if tag.endswith("measured2"):
                first = sorted((sub / "m4").glob("*_measured1.json"))[0]
                result.receipt_path = str(first)
                result.receipt = json.loads(first.read_text(encoding="utf-8"))
                os.utime(first, (runner.clock.now() - 1, runner.clock.now() - 1))   # written "just before" this run
            return result
        runner.run = reuse
        suite = S.StatSuite(plan, make_env(sub, runner), sub / "out_m4", receipts_root=sub, write=False)
        real_set = suite.run_set(row)
        refusals = [r["tie"] for r in real_set["runs"] if r["tie"]["held"] is False]

        def tie_without_uniqueness(receipt, receipt_path, started, finished, stdout_text, claimed, stale_names=(), preserved=()):
            return real_tie(receipt, receipt_path, started, finished, stdout_text, [], stale_names, preserved)
        try:
            S.gate14_tie = tie_without_uniqueness
            runner2 = Runner(sub / "m4b", [55_000.0] * 2 + [50_000.0] * 5)
            inner2 = runner2.run

            def reuse2(row_, tag, timeout_s):
                result = inner2(row_, tag, timeout_s)
                if tag.endswith("measured2"):
                    first = sorted((sub / "m4b").glob("*_measured1.json"))[0]
                    result.receipt_path = str(first)
                    result.receipt = json.loads(first.read_text(encoding="utf-8"))
                    os.utime(first, (runner2.clock.now() - 1, runner2.clock.now() - 1))
                return result
            runner2.run = reuse2
            suite2 = S.StatSuite(plan, make_env(sub, runner2), sub / "out_m4b", receipts_root=sub, write=False)
            mutated_set = suite2.run_set(row)
        finally:
            S.gate14_tie = real_tie
        check("M4 (gate 14 without its uniqueness rule) is caught: the reused file is refused only by the real rule",
              bool(refusals) and any("already served another run" in (t["detail"] or "") for t in refusals)
              and not any(r["tie"]["held"] is False for r in mutated_set["runs"]),
              f"real refusals {len(refusals)}, mutant refusals "
              f"{len([r for r in mutated_set['runs'] if r['tie']['held'] is False])}")

        # M5: quotability ignored (every run counted whatever its load stamp says).
        real_quote = S.cpu_quotable
        try:
            S.cpu_quotable = lambda receipt: (True, "mutant: the stamp is assumed present")
            unquotable = run_set(sub, plan, row, [55_000.0] * 2 + [50_000.0] * 5, stamp=False)
        finally:
            S.cpu_quotable = real_quote
        honest = run_set(sub, plan, row, [55_000.0] * 2 + [50_000.0] * 5, stamp=False)
        check("M5 (quotability ignored) is caught: a set with no load stamps is refused, and only because of the stamp",
              honest["verdict"] == "FAILED" and unquotable["verdict"] == "QUALIFIED"
              and any("machine-load stamp" in r for r in honest["reasons"]),
              f"real {honest['verdict']}, mutant {unquotable['verdict']}")

        # M6: the steady-at-start gate dropped (the cold-ramp refusal).
        real_margin = S.STEADY_MARGIN
        cold = [72_000.0, 60_000.0] + [50_000.0] * 5
        honest = verdict_of(sub, plan, row, cold)
        try:
            S.STEADY_MARGIN = 99.0
            slack = verdict_of(sub, plan, row, cold)
        finally:
            S.STEADY_MARGIN = real_margin
        check("M6 (a 99x steady margin) is caught: the cold-ramp set passes only under the mutant",
              honest == "FAILED" and slack == "QUALIFIED", f"real {honest}, mutant {slack}")

        # M7: digest identity not judged: the digest reader returns one constant for every receipt.
        real_digests = S.digests_of
        differing = [55_000.0] * 2 + [50_000.0] * 5
        honest = verdict_of(sub, plan, row, differing, identical=False)
        try:
            S.digests_of = lambda receipt: {"stage1": "a" * 64, "stage2": "b" * 64}
            mutant = verdict_of(sub, plan, row, differing, identical=False)
        finally:
            S.digests_of = real_digests
        check("M7 (the digest reader made constant) is caught: differing latents pass only under the mutant",
              honest == "FAILED" and mutant == "QUALIFIED", f"real {honest}, mutant {mutant}")

        # M8: the run-count bar and the frozen claim that pins it. With four quotable measured runs and no spare left,
        # the shipped bar (five, pinned to the baselines' own claim) refuses; only when the bar AND its baseline claim
        # are both moved to four does the same set qualify - which is why the plan may not carry its own bar.
        plan_short = json.loads(json.dumps(plan))
        plan_short["max_extra_runs"] = 0
        runner = wrap_one_unquotable(Runner(sub / "m8", [55_000.0] * 2 + [50_000.0] * 5))
        suite = S.StatSuite(plan_short, make_env(sub, runner), sub / "out_m8", receipts_root=sub, write=False)
        honest = suite.run_set(row)["verdict"]
        baseline4 = {**json.loads((sub / "baseline.json").read_text(encoding="utf-8")),
                     "claim": {"warmup_runs": 2, "measured_runs_min": 4, "cv_max_percent": 3.0}}
        (sub / "baseline4.json").write_text(json.dumps(baseline4), encoding="utf-8")
        row4 = {**row, "baseline": "baseline4.json", "baseline_sha256": S.sha256_file(sub / "baseline4.json")}
        plan4 = json.loads(json.dumps(plan_short))
        plan4["bars"]["min_measured_runs"] = 4
        runner4 = wrap_one_unquotable(Runner(sub / "m8b", [55_000.0] * 2 + [50_000.0] * 5))
        suite4 = S.StatSuite(plan4, make_env(sub, runner4), sub / "out_m8b", receipts_root=sub, write=False)
        mutant = suite4.run_set(row4)["verdict"]
        check("M8 (the run-count bar and its baseline claim moved to four) is caught: four quotable runs pass only then",
              honest in ("FAILED", "INCOMPLETE") and mutant == "QUALIFIED", f"shipped bar {honest}, moved bar {mutant}")

        # M9: the plan's bar no longer checked against the frozen baseline's own claim.
        loose_plan = json.loads(json.dumps(plan))
        loose_plan["bars"]["cv_max_pct"] = 3.0
        baseline_claim_mismatch = [c for c in S.judge_set(
            {**loose_plan, "bars": {**loose_plan["bars"], "warmups_exact": 3}}, row,
            {"claim": {"warmup_runs": 2, "measured_runs_min": 5, "cv_max_percent": 3.0}, "tolerances": {"provisional": False}},
            [], {})["checks"] if "baseline's own bar" in c.name]
        check("M9 (a plan bar that is not the baseline's own) is caught by the cross-check",
              bool(baseline_claim_mismatch) and baseline_claim_mismatch[0].ok is False,
              baseline_claim_mismatch[0].detail if baseline_claim_mismatch else "no cross-check row")

        # M10: a missing route table read as "nothing to check" rather than a refusal.
        plan_route = json.loads(json.dumps(plan))
        empty_routes = {"minimum_qualification": "e2e_verified", "routes": []}
        suite = S.StatSuite(plan_route, make_env(sub, Runner(sub / "m10", base_series)), sub / "out_m10", receipts_root=sub, write=False)
        checks = suite.preflight(row, native_routes=empty_routes)
        route_row = [c for c in checks if "route entry for" in c.name]
        check("M10 (an empty route table) is refused, not skipped",
              bool(route_row) and route_row[0].ok is False and "no route entry" in route_row[0].detail,
              route_row[0].detail if route_row else "no route row")
        below = {"minimum_qualification": "e2e_verified",
                 "routes": [{"family": "ltx25_distilled", "qualification": "build_verified", "mode": "hybrid"}]}
        checks = suite.preflight(row, native_routes=below)
        route_row = [c for c in checks if "route entry for" in c.name]
        check("M10b (a route below the router's minimum) is refused",
              bool(route_row) and route_row[0].ok is False, route_row[0].detail if route_row else "no route row")

        # M12: the cell's route split ignored - a "hybrid" run whose transformer fell back to the Python worker.
        real_routes = S.component_route_checks

        def routes_ignored(receipt, route_entry):
            return [S.check("component routes ignored", True, "mutant")]

        def fallback_runner(tmpdir: Path, series: list[float]) -> Runner:
            run = Runner(tmpdir, series)
            inner = run.run

            def with_fallback(row_, tag, timeout_s):
                result = inner(row_, tag, timeout_s)
                result.receipt["component_routes"] = {"transformer": "python_compatibility", "text_encoder": "python_compatibility"}
                Path(str(result.receipt_path)).write_text(json.dumps(result.receipt), encoding="utf-8")
                os.utime(str(result.receipt_path), (run.clock.now() - 1, run.clock.now() - 1))
                return result
            run.run = with_fallback
            return run
        honest = run_set(sub, plan, row, base_series, identical=True)["verdict"]
        try:
            S.component_route_checks = routes_ignored
            mutant = run_set(sub, plan, row, base_series)["verdict"]
        finally:
            S.component_route_checks = real_routes
        fallback = fallback_runner(sub / "m12", base_series)
        suite12 = S.StatSuite(plan, make_env(sub, fallback), sub / "out_m12", receipts_root=sub, write=False)
        refused = suite12.run_set(row)
        check("M12 (the route split ignored) is caught: a transformer served by the worker is refused by name, and passes "
              "only when the judgement is replaced",
              refused["verdict"] == "FAILED" and any("transformer" in r for r in refused["reasons"]) and mutant == "QUALIFIED",
              f"real {refused['verdict']}, mutant {mutant}")

        # M13: the claim's receipt fields not judged - the record could cite a run that never published kernel_ids.
        real_fields = S.claim_field_checks
        try:
            S.claim_field_checks = lambda receipt, claim: [S.check("claim fields ignored", True, "mutant")]

            def thin_runner(tmpdir: Path) -> Runner:
                run = Runner(tmpdir, base_series)
                inner = run.run

                def without_fields(row_, tag, timeout_s):
                    result = inner(row_, tag, timeout_s)
                    for field in ("kernel_ids", "vram_shared_mb", "phases"):
                        result.receipt.pop(field, None)
                    Path(str(result.receipt_path)).write_text(json.dumps(result.receipt), encoding="utf-8")
                    os.utime(str(result.receipt_path), (run.clock.now() - 1, run.clock.now() - 1))
                    return result
                run.run = without_fields
                return run
            thin = thin_runner(sub / "m13")
            suite13 = S.StatSuite(plan, make_env(sub, thin), sub / "out_m13", receipts_root=sub, write=False)
            mutant = suite13.run_set(row)["verdict"]
        finally:
            S.claim_field_checks = real_fields
        thin2 = thin_runner(sub / "m13b")
        suite13b = S.StatSuite(plan, make_env(sub, thin2), sub / "out_m13b", receipts_root=sub, write=False)
        honest = suite13b.run_set(row)
        check("M13 (the claim's receipt fields not judged) is caught: a run without kernel_ids is refused only by the real check",
              honest["verdict"] == "FAILED" and any("frozen claim names" in r for r in honest["reasons"]) and mutant == "QUALIFIED",
              f"real {honest['verdict']}, mutant {mutant}")

        # M14: the re-judge trusts the record instead of the files - an altered receipt still reads as its own.
        plan_j, row_j = build_tree(sub)
        runner_j = Runner(sub / "m14", base_series)
        suite_j = S.StatSuite(plan_j, make_env(sub, runner_j), sub / "out_m14", receipts_root=sub, write=True)
        written = suite_j.run_set(row_j)
        set_path = sub / "out_m14" / row_j["id"] / "set.json"
        verdict_ok, _checks_ok = S.rejudge(plan_j, set_path, receipts_root=sub)
        altered = json.loads(Path(written["runs"][0]["receipt_path"]).read_text(encoding="utf-8"))
        Path(written["runs"][0]["receipt_path"]).write_text(
            json.dumps({**altered, "timing": {**altered["timing"], "denoise_ms": 1.0}}), encoding="utf-8")
        verdict_bad, checks_bad = S.rejudge(plan_j, set_path, receipts_root=sub)
        check("M14 (an altered receipt) is caught by the re-judge: the copy on disk no longer matches the record",
              bool(verdict_ok) and verdict_ok["recorded"] == verdict_ok["recomputed"]
              and not verdict_bad and any("byte-for-byte" in c.name for c in checks_bad),
              f"clean re-judge {verdict_ok.get('recomputed')}, tampered {verdict_bad.get('recomputed') or 'refused'}")

        # M15: the route table moved after the set was judged (an entry promoted, a rollback) and the re-judge did not
        # notice: the record would then describe a cell state that no longer exists.
        table = sub / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
        before = json.loads(set_path.read_text(encoding="utf-8")).get("route", {}).get("sha256")
        moved = json.loads(table.read_text(encoding="utf-8"))
        moved["routes"][0]["qualification"] = "production_enabled"
        table.write_text(json.dumps(moved), encoding="utf-8")
        verdict_moved, checks_moved = S.rejudge(plan_j, set_path, receipts_root=sub)
        table.write_text(json.dumps({**moved, "routes": [{"family": moved["routes"][0]["family"],
                                                          "qualification": "e2e_verified", "mode": "hybrid"}]}), encoding="utf-8")
        check("M15 (a route table that moved after the set) stops the re-judge instead of re-judging a different cell",
              bool(before) and not verdict_moved and any("route table is still the one" in c.name and c.ok is False
                                                         for c in checks_moved),
              next((c.detail[:150] for c in checks_moved if c.ok is False), "not caught"))

        # M16: the memory trace not judged - a receipt with no timeline and no phases could still be cited as a
        # "Profile 4 trace".
        real_trace = S.memory_trace_checks

        def untraced_runner(tmpdir: Path) -> Runner:
            run = Runner(tmpdir, base_series)
            inner = run.run

            def without_trace(row_, tag, timeout_s):
                result = inner(row_, tag, timeout_s)
                for field in ("shared_timeline", "phases"):
                    result.receipt["vram"].pop(field, None)
                Path(str(result.receipt_path)).write_text(json.dumps(result.receipt), encoding="utf-8")
                os.utime(str(result.receipt_path), (run.clock.now() - 1, run.clock.now() - 1))
                return result
            run.run = without_trace
            return run
        suite16 = S.StatSuite(plan, make_env(sub, untraced_runner(sub / "m16")), sub / "out_m16", receipts_root=sub, write=False)
        honest = suite16.run_set(row)
        try:
            S.memory_trace_checks = lambda receipt: [S.check("trace ignored", True, "mutant")]
            suite16b = S.StatSuite(plan, make_env(sub, untraced_runner(sub / "m16b")), sub / "out_m16b", receipts_root=sub, write=False)
            mutant = suite16b.run_set(row)["verdict"]
        finally:
            S.memory_trace_checks = real_trace
        check("M16 (the memory-trace judgement removed) is caught: an untraced run is refused only by the real check",
              honest["verdict"] == "FAILED" and any("memory trace" in r for r in honest["reasons"]) and mutant == "QUALIFIED",
              f"real {honest['verdict']}, mutant {mutant}")

        # M17: the applied profile not judged - a set run on a gateway reporting Profile 2 would still claim Profile 4.
        real_profile = S.applied_profile_check

        class Profile2(Stack):
            def health(self):
                return {"status": "ok", "limits": {"memory_profile": 2}}

        suite17 = S.StatSuite(plan, S.Env(Runner(sub / "m17", base_series).clock, Host(), Profile2(),
                                           Runner(sub / "m17b", base_series), root=sub),
                              sub / "out_m17", receipts_root=sub, write=False)
        # the same clock must drive the runner the suite uses, or the ties fail for an unrelated reason
        runner17 = Runner(sub / "m17c", base_series)
        suite17 = S.StatSuite(plan, S.Env(runner17.clock, Host(), Profile2(), runner17, root=sub),
                              sub / "out_m17", receipts_root=sub, write=False)
        honest = suite17.run_set(row)
        try:
            S.applied_profile_check = lambda reported, wanted, kind: S.check("profile ignored", True, "mutant")
            runner17b = Runner(sub / "m17d", base_series)
            suite17b = S.StatSuite(plan, S.Env(runner17b.clock, Host(), Profile2(), runner17b, root=sub),
                                   sub / "out_m17b", receipts_root=sub, write=False)
            mutant = suite17b.run_set(row)["verdict"]
        finally:
            S.applied_profile_check = real_profile
        check("M17 (the applied profile not judged) is caught: a Profile 2 gateway is refused only by the real check",
              honest["verdict"] == "FAILED" and any("applied memory profile" in r for r in honest["reasons"])
              and mutant == "QUALIFIED",
              f"real {honest['verdict']}, mutant {mutant}")

        # M18: the speed metric falling back to the span (Z-262's shape): a receipt with no denoise phase total is
        # then measured on denoise_span_s. Z-263 makes that span phase-true (first to last denoising step, not
        # "the first text layer to the last VAE tile" as it read before), which is what makes the fallback a
        # legitimate metric rather than a measure of the whole job; this check still judges the FALLBACK, not the span.
        real_metric = S.denoise_metric

        def span_runner(tmpdir: Path) -> Runner:
            run = Runner(tmpdir, base_series)
            inner = run.run

            def no_phase_total(row_, tag, timeout_s):
                result = inner(row_, tag, timeout_s)
                result.receipt["timing"].pop("denoise_ms", None)
                result.receipt["timing"]["denoise_span_s"] = 44.11
                Path(str(result.receipt_path)).write_text(json.dumps(result.receipt), encoding="utf-8")
                os.utime(str(result.receipt_path), (run.clock.now() - 1, run.clock.now() - 1))
                return result
            run.run = no_phase_total
            return run
        suite18 = S.StatSuite(plan, make_env(sub, span_runner(sub / "m18")), sub / "out_m18", receipts_root=sub, write=False)
        honest = suite18.run_set(row)
        try:
            S.denoise_metric = lambda receipt: (float(nested_get(receipt, "timing", "denoise_span_s") or 0.0) or None,
                                                "mutant: the span")
            suite18b = S.StatSuite(plan, make_env(sub, span_runner(sub / "m18b")), sub / "out_m18b", receipts_root=sub, write=False)
            mutant = suite18b.run_set(row)["verdict"]
        finally:
            S.denoise_metric = real_metric
        check("M18 (the span standing in for the denoise phase total) is caught: a span-only set qualifies only under the mutant",
              honest["verdict"] == "FAILED" and any("denoise_span_s" in r for r in honest["reasons"]) and mutant == "QUALIFIED",
              f"real {honest['verdict']}, mutant {mutant}")

        # M19: the second GPU process ignored - a hybrid set whose core holds the Z-251 quantity of shared memory would
        # qualify on the worker's 0.0 alone, which is exactly the reading Z-268 filed as a red.
        real_core = S.core_memory_checks

        def heavy_core_runner(tmpdir: Path) -> Runner:
            run = Runner(tmpdir, base_series)
            inner = run.run

            def with_heavy_core(row_, tag, timeout_s):
                result = inner(row_, tag, timeout_s)
                result.receipt["core_vram"]["peak_shared_mb"] = 1252.4
                Path(str(result.receipt_path)).write_text(json.dumps(result.receipt), encoding="utf-8")
                os.utime(str(result.receipt_path), (run.clock.now() - 1, run.clock.now() - 1))
                return result
            run.run = with_heavy_core
            return run
        suite19 = S.StatSuite(plan, make_env(sub, heavy_core_runner(sub / "m19")), sub / "out_m19", receipts_root=sub, write=False)
        honest = suite19.run_set(row)
        try:
            S.core_memory_checks = lambda receipt, row_, record_=None: [S.check("core memory ignored", True, "mutant")]
            suite19b = S.StatSuite(plan, make_env(sub, heavy_core_runner(sub / "m19b")), sub / "out_m19b", receipts_root=sub, write=False)
            mutant = suite19b.run_set(row)["verdict"]
        finally:
            S.core_memory_checks = real_core
        check("M19 (the core's shared memory ignored) is caught: the Z-251 reading is a red only in the real check",
              honest["verdict"] == "FAILED" and any("916.4" in r for r in honest["reasons"]) and mutant == "QUALIFIED",
              f"real {honest['verdict']}, mutant {mutant}")

        # M20: the core judged on its own figure (msg-096 section 4) - a core whose own count is above the cap must red
        # the set, and only the check that reads its own line can catch it.
        real_device = S.core_device_checks
        capped_stack = Stack({"zethus_job_probe": {"counted": True, "samples": 18, "peak_mb": 22000.0, "os": True,
                                                   "timeline": [[1.0, "cold_load", 0, 0, 160.9, 23748.9, 7.1]]}})
        suite20 = S.StatSuite(plan, make_env(sub, Runner(sub / "m20", base_series), stack=capped_stack),
                              sub / "out_m20", receipts_root=sub, write=False)
        honest = suite20.run_set(row)
        try:
            S.core_device_checks = lambda *args, **kwargs: [S.check("core device ignored", True, "mutant")]
            suite20b = S.StatSuite(plan, make_env(sub, Runner(sub / "m20b", base_series), stack=capped_stack),
                                   sub / "out_m20b", receipts_root=sub, write=False)
            mutant = suite20b.run_set(row)["verdict"]
        finally:
            S.core_device_checks = real_device
        check("M20 (the core's own device peak ignored) is caught: 22,000 MB passes the cap only in the mutant",
              honest["verdict"] == "FAILED" and any("22000" in r and "cap" in r for r in honest["reasons"])
              and mutant == "QUALIFIED", f"real {honest['verdict']}, mutant {mutant}")

        # M11: the set's verdict returned without reading the runs (a verdict that cannot fail).
        real_judge_set = S.judge_set
        loose_series = [55_000.0] * 2 + [44_000.0, 56_000.0, 45_000.0, 55_000.0, 50_000.0]
        honest = verdict_of(sub, plan, row, loose_series)

        def always_qualified(*args, **kwargs):
            out = real_judge_set(*args, **kwargs)
            out["verdict"] = "QUALIFIED"
            out["reasons"] = []
            return out
        try:
            S.judge_set = always_qualified
            mutant = verdict_of(sub, plan, row, loose_series)
        finally:
            S.judge_set = real_judge_set
        check("M11 (a judge that always says QUALIFIED) is caught: the CV breach is invisible only under the mutant",
              honest == "FAILED" and mutant == "QUALIFIED", f"real {honest}, mutant {mutant}")
    finally:
        restore_lease(saved)


# ==================================================================================================== 3. the real tree

def real_tree() -> None:
    scratch = Path(tempfile.mkdtemp(prefix="probe_real_tree_", dir=str(ROOT / "Temp")))
    plan_path = ROOT / "tools" / "baselines" / "stat_suite_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    problems = S.validate_plan(plan)
    check("the shipped plan validates", not problems, "; ".join(problems)[:200])
    check("the shipped plan's distribution id is the one the letters name", plan.get("distribution_id") == "p5stat_20261031",
          str(plan.get("distribution_id")))
    pins = {row["id"]: (S.sha256_file(ROOT / row["baseline"]) == row["baseline_sha256"]) for row in plan["workloads"]}
    check("every baseline pin in the shipped plan matches the file on disk", all(pins.values()),
          str([wid for wid, ok_ in pins.items() if not ok_]))
    check("the plan carries the four workloads, none invented",
          [row["id"] for row in plan["workloads"]] == ["ltx25-short", "h3-short", "ltx25-uncensored-short", "h3-fasth3-omni-short"],
          str([row["id"] for row in plan["workloads"]]))
    check("the two cells whose statistics are claimed here are frozen rows",
          {row["state"] for row in plan["workloads"] if row["id"] in ("ltx25-short", "h3-short")} == {"frozen"},
          str([(row["id"], row["state"]) for row in plan["workloads"]]))
    # The drain's act, applied with the soak plan's freeze: the session that passed is frozen, the cell that failed its
    # cancel is dropped with its ticket named, and its numbers stay in the file (the plan's own frozen_rule).
    drained = {row["id"]: row for row in plan["workloads"] if row["id"] in ("ltx25-uncensored-short", "h3-fasth3-omni-short")}
    check("the drain's act is on the plan: the passed row frozen, the failed row dropped with its ticket",
          drained["h3-fasth3-omni-short"]["state"] == "frozen"
          and drained["ltx25-uncensored-short"]["state"] == "dropped"
          and drained["ltx25-uncensored-short"].get("dropped_by") == ["Z-251", "msg-111"],
          str([(wid, row.get("state"), row.get("dropped_by")) for wid, row in drained.items()]))

    # The bars must be the baselines' own bars, not something the suite invented. The two cells whose statistics are
    # claimed here carry a `claim` block; the uncensored baseline carries none, which the suite refuses rather than
    # inventing - that is a finding for Z-251, not a pass.
    claims = {row["id"]: (json.loads((ROOT / row["baseline"]).read_text(encoding="utf-8")).get("claim") or {})
              for row in plan["workloads"]}
    frozen_ok = all(claims[wid].get("cv_max_percent") == plan["bars"]["cv_max_pct"]
                    and claims[wid].get("warmup_runs") == plan["warmups"]
                    and claims[wid].get("measured_runs_min") == plan["runs"]
                    for wid in ("ltx25-short", "h3-short"))
    check("the plan's runs and CV are the two claimed cells' baselines' own claim", frozen_ok,
          str({wid: (c.get("warmup_runs"), c.get("measured_runs_min"), c.get("cv_max_percent")) for wid, c in claims.items()}))
    check("the uncensored baseline carries no claim block, so the suite refuses that row instead of inventing a bar",
          not claims["ltx25-uncensored-short"], str(claims["ltx25-uncensored-short"]))
    uncensored = next(row for row in plan["workloads"] if row["id"] == "ltx25-uncensored-short")
    unc_checks = S.judge_set(plan, uncensored,
                             json.loads((ROOT / uncensored["baseline"]).read_text(encoding="utf-8")), [], {})["checks"]
    claim_row = [c for c in unc_checks if "baseline's own bar" in c.name]
    check("and it says so in words when the claim block is missing",
          bool(claim_row) and claim_row[0].ok is False and "no claim block" in claim_row[0].detail,
          claim_row[0].detail[:160] if claim_row else "no cross-check row")

    # The same frozen workload must be the same job in both harnesses, or the suite's numbers describe a different
    # request than the soak endured. This is the cross-check that catches a plan drifting from the soak's own request.
    soak_path = ROOT / "tools" / "baselines" / "soak_plan.json"
    soak = json.loads(soak_path.read_text(encoding="utf-8")) if soak_path.is_file() else {}
    soak_rows = {row["id"]: row for row in soak.get("workloads", [])}
    drift = {}
    for row in plan["workloads"]:
        mine = row["request"]
        theirs = (soak_rows.get(row["id"]) or {}).get("request")
        if theirs is None:
            drift[row["id"]] = "not in the soak plan"
        elif mine != theirs:
            # The whole request, not a chosen list of fields: an extra key the suite sends is a different job from the
            # one the soak ran, and a field list would have missed exactly that (this check's own first version did).
            drift[row["id"]] = {k: (mine.get(k), theirs.get(k)) for k in sorted(set(mine) | set(theirs))
                                if mine.get(k) != theirs.get(k)}
    check("every row's request is the soak plan's own request for the same frozen workload", not drift, json.dumps(drift)[:300])

    # And the request must agree with the baseline's frozen block (prompt, seed, steps, frames, geometry).
    off = {}
    for row in plan["workloads"]:
        frozen = (json.loads((ROOT / row["baseline"]).read_text(encoding="utf-8")) or {}).get("frozen") or {}
        req = row["request"]
        geometry = f"{frozen.get('width')}x{frozen.get('height')}"
        for name, mine, theirs in (("prompt", req.get("prompt"), frozen.get("prompt")),
                                   ("seed", req.get("seed"), frozen.get("seed")),
                                   ("steps", req.get("steps"), frozen.get("steps")),
                                   ("frames", req.get("frames"), frozen.get("frames")),
                                   ("resolution", req.get("resolution"), geometry),
                                   ("negative", req.get("negative"), frozen.get("negative_prompt"))):
            if theirs is None:
                continue
            if str(mine) != str(theirs):
                off.setdefault(row["id"], {})[name] = (mine, theirs)
    check("every row's request agrees with its baseline's frozen block", not off, json.dumps(off)[:300])

    # The route table the plan's rows rely on, read as the harness reads it.
    routes = S.read_native_routes(ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
    check("the route table reads, with the router's minimum", bool(routes.get("routes")) and bool(routes.get("minimum_qualification")),
          f"{len(routes.get('routes') or [])} routes, minimum {routes.get('minimum_qualification')!r}")
    cell_rows = {row["id"]: row for row in plan["workloads"]}
    for wid, want in (("ltx25-short", "e2e_verified"), ("h3-short", "e2e_verified")):
        fam = cell_rows[wid]["family"]
        entry = next((e for e in routes.get("routes", []) if e.get("family") == fam), None)
        check(f"{wid}'s route entry is at least {want} today", bool(entry) and entry.get("qualification") == want,
              f"{fam}: {(entry or {}).get('qualification')!r}")

    # The frozen baselines still say provisional; the suite must therefore refuse to make a speed claim, and it must say
    # so rather than quietly promoting. This is the state the board rows already carry as a loose end.
    provisional = {row["id"]: bool((json.loads((ROOT / row["baseline"]).read_text(encoding="utf-8")).get("tolerances") or {}).get("provisional"))
                   for row in plan["workloads"]}
    checks = S.judge_set(plan, plan["workloads"][0], json.loads((ROOT / plan["workloads"][0]["baseline"]).read_text(encoding="utf-8")),
                         [], {})
    ratified = [c for c in checks["checks"] if "tolerances are ratified" in c.name]
    check("while the baselines are provisional the ratification row is SKIP (not PASS), so no speed claim is made",
          bool(ratified) and ratified[0].ok is None, f"provisional: {provisional}; " +
          (ratified[0].detail[:120] if ratified else "no ratification row"))

    # The runner is another lane's file, and this suite depends on two things in it: the flags it sends and the three
    # lines gate 14 parses. Both are checked against the real file, and the check is proven to fire on a rename.
    contract = S.runner_contract(ROOT / "tools" / "ops" / "run_generation_test.py")
    contract_checks = S.runner_contract_checks(ROOT, plan["workloads"])
    check("the runner still offers every flag the suite sends and still prints gate 14's three lines",
          not contract["error"] and all(c.ok is True for c in contract_checks),
          "; ".join(c.detail for c in contract_checks if c.ok is not True)[:220] or f"{len(contract['flags'])} flags")

    # a renamed flag and a reworded print, in a throwaway tree: both must be caught
    fake_runner = Path(tempfile.mkdtemp(prefix="runner_contract_", dir=str(ROOT / "Temp"))) / "tools" / "ops"
    fake_runner.mkdir(parents=True)
    (fake_runner / "run_generation_test.py").write_text(
        "import argparse\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--base', default='')\n"
        "ap.add_argument('--model', default='')\n"
        "ap.add_argument('--prompt', default='')\n"
        "ap.add_argument('--negative-prompt', default='')\n"
        "ap.add_argument('--resolution', default='')\n"
        "print('done')\n", encoding="utf-8")
    drifted = S.runner_contract_checks(fake_runner.parent.parent, plan["workloads"])
    failed = [c for c in drifted if c.ok is False]
    check("a renamed flag and a reworded print in the runner are caught, not assumed",
          len(failed) >= 2 and any("flag" in c.name for c in failed) and any("gate 14" in c.name for c in failed),
          "; ".join(c.detail[:80] for c in failed))

    # The shipped plan files one job per workload, so sets 2..4 start with their siblings still pending: with that plan
    # a busy queue must be recorded, never refused, or the suite refuses itself. The lease row is the one-holder proof.
    suite_q = S.StatSuite(plan, S.Env(Clock(), Host(pending=3), Stack(), None, root=ROOT), scratch / "pq",
                          receipts_root=ROOT, write=False)
    q_checks = suite_q.preflight(next(r for r in plan["workloads"] if r["id"] == "ltx25-short"))
    queue_row = [c for c in q_checks if "queue" in c.name]
    check("with the shipped plan a busy queue is recorded (SKIP), not refused - the lease is the one-holder proof",
          bool(queue_row) and queue_row[0].ok is None and "3 job(s) pending" in queue_row[0].detail,
          queue_row[0].detail[:160] if queue_row else "no queue row")

    # The jobs this suite will file must pass the daemon's own validator, not just my reading of its schema: a job it
    # refuses at the window is card time lost. The rehearsal writes to a throwaway queue, never the real one.
    rehearsal = scratch / "queue"
    rehearsal.mkdir(parents=True, exist_ok=True)
    S.submit(plan, ROOT / "tools" / "baselines" / "stat_suite_plan.json", sys.executable, Path("C:/zethus-core-bin"),
             "http://127.0.0.1:31100", None, queue_dir=rehearsal)
    filed = sorted(rehearsal.glob("*.json"))
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    import gpu_job_daemon as daemon                                     # noqa: E402 - the daemon's schema, not mine
    verdicts = [daemon.validate(json.loads(path.read_text(encoding="utf-8"))) for path in filed]
    check("every filed job passes the daemon's own validator", bool(filed) and all(v.get("ok") for v in verdicts),
          f"{len(filed)} job(s): " + "; ".join(str(v.get("reason")) for v in verdicts if not v.get("ok"))[:220])
    frozen_ids = [row["id"] for row in plan["workloads"] if row["state"] == "frozen"]
    dropped_ids = [row["id"] for row in plan["workloads"] if row["state"] == "dropped"]
    check("one job per frozen workload (3), and no job for the dropped row",
          len(filed) == len(frozen_ids) == 3
          and all(any(wid in path.name for wid in frozen_ids) for path in filed)
          and not any("ltx25-uncensored" in path.name for path in filed),
          f"{len(filed)} filed, frozen {frozen_ids}, dropped {dropped_ids}")
    check("the rehearsal never touched the real queue",
          not list((ROOT / "Temp" / "gpu_jobs" / "pending").glob("stat_*.json")) if (ROOT / "Temp" / "gpu_jobs" / "pending").is_dir() else True,
          "0 stat jobs in Temp/gpu_jobs/pending")

    # The stack interpreter: the check requires HIP, not merely torch - a CPU build measures a different engine. Three
    # shapes by hand, then one real read of whichever interpreter this probe runs under (and the verdict must agree).
    check("a CPU build of torch is refused as a stack interpreter (torch 2.13.0+cpu, HIP None)",
          S.stack_interpreter_check({"path": "x", "torch": "2.13.0+cpu", "hip": None, "error": None}).ok is False
          and "CPU build" in S.stack_interpreter_check({"path": "x", "torch": "2.13.0+cpu", "hip": None, "error": None}).detail,
          S.stack_interpreter_check({"path": "x", "torch": "2.13.0+cpu", "hip": None, "error": None}).detail[:140])
    check("a ROCm build is accepted and both versions are on the record",
          S.stack_interpreter_check({"path": "x", "torch": "2.12.0a0+rocm7.13", "hip": "7.2.0"}).ok is True,
          S.stack_interpreter_check({"path": "x", "torch": "2.12.0a0+rocm7.13", "hip": "7.2.0"}).detail)
    check("an interpreter that does not exist is refused by name",
          S.stack_interpreter_check({"path": "x", "error": "no such interpreter"}).ok is False,
          "named")
    real_interp = S.stack_interpreter_info(sys.executable)
    real_verdict = S.stack_interpreter_check(real_interp)
    check("the real read of this probe's interpreter agrees with its own verdict",
          real_verdict.ok is bool(real_interp.get("torch") and real_interp.get("hip")) if not real_interp.get("error") else real_verdict.ok is False,
          f"{real_interp.get('torch')} / HIP {real_interp.get('hip')} -> {'accepted' if real_verdict.ok else 'refused'}")

    # The suite must never take the lease itself: the daemon grants it, the suite only reads the flag (msg-035).
    source = (ROOT / "tools" / "ops" / "stat_suite.py").read_text(encoding="utf-8")
    check("the suite never takes a lease of its own (no gpu_lease call, no acquire)",
          "gpu_lease.py" not in source and "gpu_lease\" " not in source and "acquire" not in source,
          "stat_suite.py mentions neither gpu_lease.py nor acquire")
    check("the suite refuses a stack without the daemon's lease flag",
          "ZETHUS_GPU_LEASE_HELD" in source and "is not 1" in source, "the child_env guard is present")
    pending = ROOT / "Temp" / "gpu_jobs" / "pending"
    check("the probe filed nothing into the daemon's queue", not (pending.is_dir() and list(pending.glob("stat_*.json"))),
          f"{len(list(pending.glob('stat_*.json'))) if pending.is_dir() else 0} stat job(s) pending")


def main() -> int:
    global VERBOSE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true", help="print every check, not only the failures")
    args = parser.parse_args()
    VERBOSE = args.verbose

    with tempfile.TemporaryDirectory(prefix="probe_stat_suite_", dir=str(ROOT / "Temp")) as tmpdir:
        tmp = Path(tmpdir)
        saved_env = {k: v for k, v in os.environ.items() if k.upper().startswith("ZETHUS_")}
        for key in saved_env:
            os.environ.pop(key, None)
        try:
            differential(tmp)
            mutants(tmp)
            real_tree()
        finally:
            for key in list(os.environ):
                if key.upper().startswith("ZETHUS_"):
                    os.environ.pop(key, None)
            os.environ.update(saved_env)

    passed = sum(1 for _name, ok, _detail in ROWS if ok)
    print(f"\n{passed} PASS / {len(FAILURES)} FAIL  ({len(ROWS)} checks)")
    if FAILURES:
        print("\nfailures:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("the stat suite's judgements are load-bearing: every mutant changed a verdict, and the plan on disk is the "
          "plan this file reads.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
