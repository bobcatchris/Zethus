#!/usr/bin/env python3
"""linux_perf_check.py - the judge of a speed claim on the Linux / NVIDIA cell (linux+sm120+single).

A cell's ``performance_qualified`` state rests on its frozen workload run as a **distribution** on a quiet card, not on one number
(the Windows cell's tools/ops/stat_suite.py says so). This is the same bar for the Linux cell, read from two result files of the bench
harness (one stack on the C++ core route, one on the Python worker route, the same job every time) and from the family's own judged
session receipts:

  1. the inputs      the baseline (tools/baselines/<family>_sm120_perf.json) names the family and the cell; each result file is one route
                     of one workload with the warm-ups and runs the baseline asks for, and was made at this tree's commit on a clean tree
  2. the jobs        every job completed; every job is the baseline's job (model, resolution, frames, seed, the prompt's digest); the core's
                     jobs ran on zethus-core (execution mode native, backend cuda), the worker's did not
  3. the core        the measured runs (the warm-ups are dropped, never hidden): the mean of the engine's own denoise time and its coefficient of
                     variation (population standard deviation over the mean, the definition the AMD cell used) under the bar
  4. the worker      the measured runs of the job's wall clock (the worker's result carries no phase timings, so the two routes are compared on
                     what the client saw). The wall clock is polled at 1.5 s, so two readings one poll apart are one tick and not noise: the
                     worker's spread is a reading, and the bar is that none of its runs was as fast as the core's slowest
  5. the speed       the core's mean wall clock is under the worker's by at least the baseline's ratio
  6. the output      every core job left the same latents (both stages) and the same clip, byte for byte
  7. the memory rule the Linux rule of docs/NVIDIA_LINUX_CELL.md section 6, which is what stands in for the shared-GPU-memory counter this
                     platform does not have: the family's cited judged sessions passed and their memory group (every job under the cap, no
                     violation event, the plugin free of calls that put a device buffer in host memory, the card given back after a cancel)
                     was all green, and every job of this distribution peaked under the same cap
  8. the record      both files end, the host's memory was never braked, the tree is the commit the files name

``memory_rule: linux`` in the receipt is the stamp: it says which rule judged the memory, so a reader never mistakes it for the Windows
counter. Read, not judged: the core's phases (text, cold load, denoise, decode, export), the worker's wall, the ratio of the denoise.

    python native/tools/gateway_session/linux_perf_check.py --baseline tools/baselines/ltx25_uncensored_sm120_perf.json \\
        --core Temp/bench/unc17perf_core.json --legacy Temp/bench/unc17perf_legacy.json
    python native/tools/gateway_session/linux_perf_check.py --self-test      # plants faults, each must turn its own check red

CPU only: it reads files and starts nothing.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_BASELINE = "zethus.linux_perf_baseline/1"
SCHEMA_RECEIPT = "zethus.linux_perf_check/1"


class Verdict:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, group: int, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"group": group, "name": name, "ok": bool(ok), "detail": str(detail)[:300]})

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["ok"]]


def cv_pct(values: list[float]) -> float:
    """Population standard deviation over the mean, in percent (the AMD cell's definition: the sample estimate at n=5 is 12% larger)."""
    mean = sum(values) / len(values)
    return 100.0 * math.sqrt(sum((x - mean) ** 2 for x in values) / len(values)) / mean if mean else float("inf")


def sha256_file(path: str) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def clip_digest(record: dict) -> str | None:
    return record.get("clip_sha256") or sha256_file(record.get("clip") or "")


def measured(records: list[dict], warm: int) -> list[dict]:
    return sorted(records, key=lambda r: r.get("i", 0))[warm:]


def judge(baseline: dict, core: dict, legacy: dict, head: str | None, tree_clean: bool, receipts: dict[str, dict]) -> Verdict:
    v = Verdict()
    bars = baseline.get("bars") or {}
    work = baseline.get("workload") or {}
    warm = int(bars.get("warmups") or 0)
    runs_min = int(bars.get("runs_min") or 0)
    key = work.get("key")

    # -- 1 the inputs -------------------------------------------------------------------------------------------
    v.add(1, "the baseline is this checker's version and names a family, a cell and a workload",
          baseline.get("schema") == SCHEMA_BASELINE and bool(baseline.get("family")) and baseline.get("cell") == "linux+sm120+single" and bool(key),
          f"{baseline.get('schema')} {baseline.get('family')} {baseline.get('cell')} {key}")
    v.add(1, "the bars are set (warm-ups, runs, a CV bar, a speed ratio)",
          warm >= 3 and runs_min >= 5 and 0 < float(bars.get("cv_pct_max") or 0) <= 3.0 and float(bars.get("speedup_min") or 0) >= 1.0,
          json.dumps(bars))
    for label, doc, route in (("core", core, "core"), ("worker", legacy, "legacy")):
        meta = doc.get("meta") or {}
        recs = doc.get("records") or []
        v.add(1, f"the {label} file is one route of one workload with the baseline's warm-ups and enough runs",
              meta.get("route") == route and meta.get("workloads") == [key] and int(meta.get("warm") or -1) == warm
              and len(recs) - warm >= runs_min and all(r.get("workload") == key for r in recs),
              f"route {meta.get('route')}, workloads {meta.get('workloads')}, warm {meta.get('warm')}, {len(recs)} jobs")
        v.add(1, f"the {label} file was made at this tree's commit",
              bool(head) and str(meta.get("head") or "")[:12] == str(head)[:12], f"{meta.get('head')} against {str(head)[:12]}")
    v.add(1, "the tree is clean", tree_clean, "clean" if tree_clean else "tracked files differ from the commit")

    # -- 2 the jobs ---------------------------------------------------------------------------------------------
    prompt_sha = work.get("prompt_sha256")
    for label, doc in (("core", core), ("worker", legacy)):
        recs = doc.get("records") or []
        v.add(2, f"{label}: every job completed", bool(recs) and all(r.get("status") == "completed" for r in recs),
              ", ".join(str(r.get("status")) for r in recs))
        same = bool(recs)
        for r in recs:
            req = r.get("request") or {}
            same = same and (req.get("model_id") == work.get("model_id") and req.get("resolution") == work.get("resolution")
                             and req.get("frames") == work.get("frames") and r.get("seed") == work.get("seed")
                             and hashlib.sha256(str(req.get("prompt") or "").encode()).hexdigest() == prompt_sha)
        v.add(2, f"{label}: every job is the baseline's job (model, resolution, frames, seed, prompt digest)", same)
    crecs = core.get("records") or []
    v.add(2, "core: every job ran on zethus-core, native, on the CUDA backend",
          bool(crecs) and all(r.get("execution_mode") == "native" and r.get("engine") == "zethus-core"
                              and ((r.get("result") or {}).get("backend") or {}).get("name") == "cuda" for r in crecs),
          ", ".join(f"{r.get('execution_mode')}/{r.get('engine')}" for r in crecs[:3]))
    lrecs = legacy.get("records") or []
    v.add(2, "worker: no job ran on the core", bool(lrecs) and all(r.get("execution_mode") != "native" and r.get("engine") != "zethus-core" for r in lrecs),
          ", ".join(f"{r.get('execution_mode')}/{r.get('engine')}" for r in lrecs[:3]))

    # -- 3 the core ---------------------------------------------------------------------------------------------
    cm = measured(crecs, warm)
    denoise = [float(((r.get("result") or {}).get("timing") or {}).get("denoise_ms") or 0) / 1000.0 for r in cm]
    walls = [float(r.get("wall_s") or 0) for r in cm]
    v.add(3, f"core: at least {runs_min} measured runs, each with the engine's own denoise time", len(cm) >= runs_min and all(d > 0 for d in denoise),
          f"{len(cm)} runs")
    d_mean = sum(denoise) / len(denoise) if denoise else 0.0
    d_cv = cv_pct(denoise) if denoise and all(d > 0 for d in denoise) else float("inf")
    v.add(3, "core: the denoise time's coefficient of variation is under the bar", d_cv <= float(bars.get("cv_pct_max") or 0),
          f"{d_cv:.2f}% against {bars.get('cv_pct_max')}% (mean {d_mean:.3f} s over {len(denoise)} runs)")
    w_mean = sum(walls) / len(walls) if walls else 0.0
    w_cv = cv_pct(walls) if walls and all(w > 0 for w in walls) else float("inf")
    v.add(3, "core: the wall clock's coefficient of variation is under the bar", w_cv <= float(bars.get("cv_pct_max") or 0),
          f"{w_cv:.2f}% (mean {w_mean:.2f} s)")

    # -- 4 the worker -------------------------------------------------------------------------------------------
    lm = measured(lrecs, warm)
    lwalls = [float(r.get("wall_s") or 0) for r in lm]
    v.add(4, f"worker: at least {runs_min} measured runs", len(lm) >= runs_min and all(w > 0 for w in lwalls), f"{len(lm)} runs")
    l_mean = sum(lwalls) / len(lwalls) if lwalls else 0.0
    l_cv = cv_pct(lwalls) if lwalls and all(w > 0 for w in lwalls) else float("inf")
    v.add(4, "worker: none of the measured runs was as fast as the core's slowest (the two routes do not overlap)",
          bool(lwalls) and bool(walls) and min(lwalls) > max(walls),
          f"worker {min(lwalls) if lwalls else 0:.2f} to {max(lwalls) if lwalls else 0:.2f} s, core {min(walls) if walls else 0:.2f} to {max(walls) if walls else 0:.2f} s "
          f"(worker spread {l_cv:.2f}%, a reading: the wall clock is polled at 1.5 s)")

    # -- 5 the speed --------------------------------------------------------------------------------------------
    ratio = (l_mean / w_mean) if w_mean else 0.0
    v.add(5, "the core's mean wall clock is under the worker's by at least the baseline's ratio", ratio >= float(bars.get("speedup_min") or 0) and ratio > 1.0,
          f"worker {l_mean:.2f} s / core {w_mean:.2f} s = {ratio:.3f}x (bar {bars.get('speedup_min')}x, strictly faster)")

    # -- 6 the output -------------------------------------------------------------------------------------------
    stage_digests: dict[str, set] = {}
    for r in crecs:
        for stage, info in (((r.get("result") or {}).get("latents")) or {}).items():
            stage_digests.setdefault(stage, set()).add((info or {}).get("sha256"))
    v.add(6, "core: every job left the same latents in both stages, byte for byte",
          len(stage_digests) >= 2 and all(len(s) == 1 and None not in s for s in stage_digests.values()) and
          all(len([1 for r in crecs if stage in (((r.get('result') or {}).get('latents')) or {})]) == len(crecs) for stage in stage_digests),
          ", ".join(f"{k}: {len(s)} digest(s)" for k, s in stage_digests.items()) or "no latents recorded")
    clips = {clip_digest(r) for r in crecs}
    v.add(6, "core: every job left the same clip, byte for byte", len(clips) == 1 and None not in clips, f"{len(clips)} digest(s)")

    # -- 7 the memory rule --------------------------------------------------------------------------------------
    rule = baseline.get("memory_rule") or {}
    caps = []
    for name in rule.get("receipts") or []:
        rec = receipts.get(name) or {}
        group7 = [c for c in ((rec.get("checks") or {}).get("all") or rec.get("checks") or []) if isinstance(c, dict) and c.get("group") == 7]
        has_scan = any("no managed-memory" in str(c.get("name")) for c in group7)
        ok = (rec.get("verdict") == "PASS" and rec.get("family") == baseline.get("family") and rec.get("cell") == baseline.get("cell")
              and bool(group7) and all(c.get("ok") for c in group7) and has_scan)
        v.add(7, f"the cited session {name} passed, for this family and cell, with its whole memory group green (the plugin scan included)", ok,
              f"verdict {rec.get('verdict')}, {len(group7)} memory checks, {sum(1 for c in group7 if not c.get('ok'))} red")
        cap = (rec.get("readings") or {}).get("cap_mb")
        if isinstance(cap, (int, float)):
            caps.append(float(cap))
    v.add(7, "at least one judged session of the family is cited", bool(rule.get("receipts")), str(rule.get("receipts")))
    cap_mb = min(caps) if caps else 0.0
    peaks = [float(((r.get("result") or {}).get("vram_dedicated_peak_mb")) or 0) for r in crecs]
    v.add(7, "every core job (warm-ups included) peaked under the card's cap", bool(peaks) and cap_mb > 0 and all(0 < p <= cap_mb for p in peaks),
          f"peak {max(peaks) if peaks else 0:.0f} MB against the cap {cap_mb:.0f} MB")

    # -- 8 the record -------------------------------------------------------------------------------------------
    for label, doc in (("core", core), ("worker", legacy)):
        meta = doc.get("meta") or {}
        hm = meta.get("host_memory") or {}
        v.add(8, f"{label}: the run ended and the host's memory was never braked", bool(meta.get("ended")) and not hm.get("braked"),
              f"ended {meta.get('ended')}, braked {hm.get('braked')}")
    v.readings = {  # type: ignore[attr-defined]
        "core": {"runs": len(cm), "denoise_mean_s": round(d_mean, 3), "denoise_cv_pct": round(d_cv, 3) if math.isfinite(d_cv) else None,
                 "wall_mean_s": round(w_mean, 3), "wall_cv_pct": round(w_cv, 3) if math.isfinite(w_cv) else None,
                 "peak_mb_max": max(peaks) if peaks else None, "phases_ms_median": _phase_medians(cm)},
        "worker": {"runs": len(lm), "wall_mean_s": round(l_mean, 3), "wall_cv_pct": round(l_cv, 3) if math.isfinite(l_cv) else None},
        "ratio_wall": round(ratio, 4), "cap_mb": cap_mb, "memory_rule": "linux",
    }
    return v


def _phase_medians(recs: list[dict]) -> dict:
    out: dict[str, float] = {}
    keys: set[str] = set()
    for r in recs:
        keys.update(((r.get("result") or {}).get("phase_ms") or {}).keys())
    for k in sorted(keys):
        vals = sorted(float(((r.get("result") or {}).get("phase_ms") or {}).get(k) or 0) for r in recs)
        if vals:
            out[k] = round(vals[len(vals) // 2], 1)
    return out


# ---------------------------------------------------------------------------------------------------------------
def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def load_receipts(names: list[str]) -> dict[str, dict]:
    out = {}
    for name in names:
        path = ROOT / name
        try:
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out[name] = {}
    return out


def run(args: argparse.Namespace) -> int:
    baseline = json.loads((ROOT / args.baseline).read_text(encoding="utf-8"))
    core = json.loads(Path(args.core).read_text(encoding="utf-8"))
    legacy = json.loads(Path(args.legacy).read_text(encoding="utf-8"))
    head = git("rev-parse", "HEAD")
    clean = git("status", "--porcelain", "--untracked-files=no") == ""
    receipts = load_receipts((baseline.get("memory_rule") or {}).get("receipts") or [])
    v = judge(baseline, core, legacy, head, clean, receipts)
    groups: dict[int, list[dict]] = {}
    for row in v.rows:
        groups.setdefault(row["group"], []).append(row)
    for g in sorted(groups):
        print(f"\n[{g}]")
        for row in groups[g]:
            print(f"  {'ok  ' if row['ok'] else 'FAIL'} {row['name']}" + (f"  -- {row['detail']}" if row["detail"] else ""))
    readings = v.readings  # type: ignore[attr-defined]
    print("\nReadings (not judged): " + json.dumps(readings))
    verdict = "PASS" if not v.failed else "FAIL"
    print(f"\n{verdict}: {len(v.rows)} checks, {len(v.failed)} failed")
    if not args.no_receipt:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        doc = {"schema": SCHEMA_RECEIPT, "stamp": stamp, "agent": args.agent, "verdict": verdict, "family": baseline.get("family"),
               "cell": baseline.get("cell"), "backend": baseline.get("backend"), "baseline": args.baseline,
               "code": {"commit": head, "tree_dirty": not clean},
               "inputs": {"core": {"path": args.core, "sha256": sha256_file(args.core)}, "legacy": {"path": args.legacy, "sha256": sha256_file(args.legacy)}},
               "checks": {"all": v.rows}, "readings": readings, "memory_rule": "linux"}
        out = ROOT / "outputs" / "receipts" / f"{stamp}_nvtp1_linux_perf_check_{verdict.lower()}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"receipt {out.relative_to(ROOT)}")
    return 0 if verdict == "PASS" else 1


# ---------------------------------------------------------------------------------------------------------------
def self_test() -> int:
    prompt = "a red bicycle"
    baseline = {"schema": SCHEMA_BASELINE, "family": "fam", "cell": "linux+sm120+single", "backend": "cuda",
                "workload": {"key": "w", "model_id": "m", "resolution": "832x480", "frames": 17, "seed": 1234,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()},
                "bars": {"warmups": 3, "runs_min": 5, "cv_pct_max": 3.0, "speedup_min": 1.0},
                "memory_rule": {"receipts": ["r1"]}}

    def rec(i: int, route: str) -> dict:
        core = route == "core"
        return {"workload": "w", "i": i, "seed": 1234, "status": "completed", "wall_s": 18.0 + (0.05 * (i % 2) if core else 0.1 * (i % 2)) + (0 if core else 3.0),
                "request": {"model_id": "m", "prompt": prompt, "resolution": "832x480", "frames": 17},
                "execution_mode": "native" if core else "legacy", "engine": "zethus-core" if core else None, "clip_sha256": "aa",
                "result": {"backend": {"name": "cuda"}, "timing": {"denoise_ms": 10900.0 + 20.0 * (i % 3)}, "phase_ms": {"denoise": 10900.0},
                           "latents": {"stage1": {"sha256": "s1"}, "stage2": {"sha256": "s2"}}, "vram_dedicated_peak_mb": 8800.0}}

    def doc(route: str) -> dict:
        return {"meta": {"route": route, "workloads": ["w"], "warm": 3, "runs": 5, "head": "abcdef0123456789", "ended": "x", "host_memory": {"braked": False}},
                "records": [rec(i, route) for i in range(1, 9)]}

    good_receipt = {"verdict": "PASS", "family": "fam", "cell": "linux+sm120+single", "readings": {"cap_mb": 13458.0},
                    "checks": {"all": [{"group": 7, "name": "the plugin calls no managed-memory, host-registration or host-mapping API", "ok": True},
                                       {"group": 7, "name": "c1: the core's counted peak is under the cap", "ok": True}]}}
    failures = 0

    def run_case(label: str, expect: str | None, mutate=None) -> None:
        nonlocal failures
        b, c, lg, rc = copy.deepcopy(baseline), doc("core"), doc("legacy"), {"r1": copy.deepcopy(good_receipt)}
        head, clean = "abcdef0123456789", True
        if mutate:
            out = mutate(b, c, lg, rc, head, clean)
            if isinstance(out, tuple) and len(out) == 2:
                head, clean = out
        verdict = judge(b, c, lg, head, clean, rc)
        red = [r["name"] for r in verdict.failed]
        ok = (not red) if expect is None else any(expect in name for name in red)
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + ("" if ok else f"   (expected red: {expect!r}; red: {red[:3]})"))

    run_case("a clean distribution passes every check", None)
    run_case("a core file from another commit goes red", "made at this tree's commit", lambda b, c, lg, rc, h, cl: (c["meta"].__setitem__("head", "0000000000000000"), (h, cl))[1])
    run_case("a dirty tree goes red", "the tree is clean", lambda b, c, lg, rc, h, cl: (h, False))
    run_case("a failed job goes red", "every job completed", lambda b, c, lg, rc, h, cl: c["records"][4].__setitem__("status", "failed"))
    run_case("a job with another seed goes red", "every job is the baseline's job", lambda b, c, lg, rc, h, cl: lg["records"][6].__setitem__("seed", 7))
    run_case("a core job that ran on the worker goes red", "every job ran on zethus-core", lambda b, c, lg, rc, h, cl: c["records"][2].__setitem__("execution_mode", "legacy"))
    run_case("a worker job that ran on the core goes red", "no job ran on the core", lambda b, c, lg, rc, h, cl: lg["records"][5].update(execution_mode="native", engine="zethus-core"))
    run_case("a noisy core denoise time goes red", "denoise time's coefficient of variation",
             lambda b, c, lg, rc, h, cl: [r["result"]["timing"].__setitem__("denoise_ms", 9000.0 + 900.0 * (r["i"] % 3)) for r in c["records"]])
    run_case("a slower core goes red", "mean wall clock is under the worker's",
             lambda b, c, lg, rc, h, cl: [r.__setitem__("wall_s", 25.0 + 0.05 * (r["i"] % 2)) for r in c["records"]])
    run_case("a worker run as fast as the core's slowest goes red", "do not overlap",
             lambda b, c, lg, rc, h, cl: lg["records"][5].__setitem__("wall_s", 18.05))
    run_case("two different latents go red", "same latents", lambda b, c, lg, rc, h, cl: c["records"][6]["result"]["latents"]["stage2"].__setitem__("sha256", "other"))
    run_case("two different clips go red", "same clip", lambda b, c, lg, rc, h, cl: c["records"][7].__setitem__("clip_sha256", "bb"))
    run_case("a job over the cap goes red", "peaked under the card's cap", lambda b, c, lg, rc, h, cl: c["records"][0]["result"].__setitem__("vram_dedicated_peak_mb", 14000.0))
    run_case("a cited session that failed goes red", "passed, for this family and cell",
             lambda b, c, lg, rc, h, cl: rc["r1"].__setitem__("verdict", "FAIL"))
    run_case("a cited session with a red memory check goes red", "passed, for this family and cell",
             lambda b, c, lg, rc, h, cl: rc["r1"]["checks"]["all"][1].__setitem__("ok", False))
    run_case("a cited session without the plugin scan goes red", "passed, for this family and cell",
             lambda b, c, lg, rc, h, cl: rc["r1"]["checks"]["all"].pop(0))
    run_case("a cited session of another family goes red", "passed, for this family and cell", lambda b, c, lg, rc, h, cl: rc["r1"].__setitem__("family", "other"))
    run_case("no cited session goes red", "at least one judged session", lambda b, c, lg, rc, h, cl: b["memory_rule"].__setitem__("receipts", []))
    run_case("too few warm-ups go red", "bars are set", lambda b, c, lg, rc, h, cl: b["bars"].__setitem__("warmups", 1))
    run_case("a braked host goes red", "never braked", lambda b, c, lg, rc, h, cl: lg["meta"]["host_memory"].__setitem__("braked", True))
    run_case("too few runs go red", "enough runs", lambda b, c, lg, rc, h, cl: c["records"].__delitem__(slice(6, 8)))
    print(f"\nself-test: {failures} failure(s)")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline")
    ap.add_argument("--core")
    ap.add_argument("--legacy")
    ap.add_argument("--agent", default="Agent-Nvidia-TP1")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.baseline and args.core and args.legacy):
        ap.error("--baseline, --core and --legacy are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
