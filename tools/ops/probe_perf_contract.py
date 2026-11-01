#!/usr/bin/env python
"""CPU-only probe for the Stage 1 speed gate, tools/ops/verify_stage1_perf.py (Z-227 the contract, Z-231 the tie to the run).

The gate judges two files that two different programs write: the perf set (the C++ test `ltx25_uncensored_pipeline_test`, through
ZETHUS_GGUF_RECEIPT) and the run receipt (the GPU job daemon). Nothing tied it to either of them: its constants were copied by hand from the
test, and it never asked whether the set belonged to the run (the `_006` receipt read QUALIFIED 13/13 beside `_009`'s perf bytes). Every case
runs the REAL verifier as a subprocess on receipts written here in the shapes the test and the daemon write; nothing touches the card, the
queue or the lease.

Groups
  A  the contract with the test: the verifier's constants equal the ones the C++ source judges with (kWarmups, kMeasuredRuns, the dedicated
     bound, the CV bar, the legacy figure), its shared floor equals config.VRAM_SHARED_FLOOR_MB, every key it reads is a key the test writes,
     and the summary line the test PRINTS (the real printf format, rendered here) parses with the verifier's expression and ties to a set
  B  a good pair qualifies (14 of 14) and one mutation of each field turns exactly its own gate red
  C  the tie to the run (Z-231): every printed figure altered alone, the tolerance both sides of its edge, the last summary line wins, a
     copy with another mtime, the window when there is no summary line, a legacy receipt (SKIP), the preserved copy by bytes, a set the
     receipt lists as stale
  D  the real pairs on this machine (skipped when the files are not there): `_009` green, the `_006` receipt beside `_009`'s set red on
     exactly the tie
  E  the command line: the no-argument form does not crash, a missing or unreadable receipt exits 2 (the documented code), not 1,
     and a defaulted receipt is announced as such - the bare form pairs the newest files of two kinds, a pairing nobody chose, so
     it must say so before the gates and beside the verdict, or exit 2 naming the patterns it searched (Z-289)

    python tools/ops/probe_perf_contract.py [--verifier PATH] [--keep] [--no-receipt] [--only ABCDE]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH_BASE = ROOT / "Temp" / "qa_scratch" / "perf_contract"
VERIFIER: Path = ROOT / "tools" / "ops" / "verify_stage1_perf.py"
CPP = ROOT / "native" / "tests" / "core" / "ltx25_uncensored_pipeline_test.cpp"
CONFIG = ROOT / "backend" / "app" / "config.py"
PY = sys.executable

GATES = ["leased run", "run verdict", "test binary", "clean tree", "fresh binary", "shared spill", "dedicated (sampled)",
         "dedicated (pipeline)", "set shape", "steady at start", "steady CV", "faster than legacy", "latents converge", "set is this run's"]
TIE = "set is this run's"

results: list[dict] = []
NOTES: list[dict] = []


def check(cid: str, text: str, ok: bool, detail: str = "") -> bool:
    results.append({"id": cid, "text": text, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {text}" + (f" - {detail}" if detail and not ok else ""), flush=True)
    return bool(ok)


def skip(cid: str, text: str, why: str) -> None:
    results.append({"id": cid, "text": text, "ok": True, "skipped": why})
    print(f"[SKIP] {cid} {text} - {why}", flush=True)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def shared_root() -> Path:
    """The checkout that holds outputs/ and Temp/ (a linked worktree has neither): the parent of the git common dir."""
    try:
        out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True,
                             text=True, timeout=30).stdout.strip()
        return Path(out).parent if out else ROOT
    except Exception:                                             # noqa: BLE001
        return ROOT


# ---------------------------------------------------------------- the test's own printf format, read from its source
def cpp_text() -> str:
    return CPP.read_text(encoding="utf-8")


def cpp_summary_format() -> str:
    """The format string of the test's summary printf: adjacent string literals from `"  warmup denoise:` on, joined."""
    text = cpp_text()
    pos = text.index('"  warmup denoise:')
    literal = re.compile(r'\s*"((?:[^"\\]|\\.)*)"')
    fmt = ""
    while True:
        m = literal.match(text, pos)
        if not m:
            break
        fmt += m.group(1)
        pos = m.end()
    return fmt.replace("\\n", "\n")


def render_summary(perf: dict, **override) -> str:
    """The line the test prints for this set, by the test's own format; an override replaces one printed value."""
    measured = perf["measured"]
    mean = override.get("mean", perf["denoise_mean_s"])
    warm = override.get("warm", perf["warmup_denoise_s"])
    cv_pct = override.get("cv_pct", perf["denoise_cv"] * 100.0)
    wall = override.get("wall", perf["wall_mean_s"])
    speedup = override.get("speedup", 46.9 / perf["denoise_mean_s"])
    warm_text = ", ".join("%.2f s" % w for w in warm)
    del measured
    return cpp_summary_format() % (warm_text, mean, cv_pct, wall, speedup)


# ---------------------------------------------------------------- fixtures in the shapes the test and the daemon write
def six(x: float) -> float:
    return float("%.6g" % x)                                      # the test writes its doubles with six significant digits


def good_perf() -> dict:
    runs = [(12.6472, 20.84), (12.8113, 20.91), (12.9488, 20.95), (12.7541, 20.88), (12.8386, 20.92)]
    digests = ["e965644dc768577ef37ca34f324dacdd3210bd5fc2fc76d625f0253284e46147",
               "32dad2b698068d36a3b6e59dc3ef9dd8d00f16af4941fca5cc4cb631e4da1be5"]
    measured = [{"wall_s": six(w), "denoise_s": six(d), "peak_mb": 17418.0, "latent_sha256": list(digests)} for d, w in runs]
    return finish({"task": "gguf-uncensored-perf", "family": "ltx25_uncensored",
                   "workload": {"width": 832, "height_requested": 480, "height_effective": 512, "frames": 17, "seed": 1234,
                                "stage_1_sigmas": 9, "stage_2_sigmas": 4},
                   "warmup_denoise_s": [six(13.1046), six(12.6164), six(12.6991)], "measured": measured,
                   "legacy_warm_denoise_s": 46.9, "latents_identical_across_measured": True})


def finish(perf: dict) -> dict:
    """The summary fields of a set, derived from its measured runs the way the test derives them (population CV)."""
    denoise = [r["denoise_s"] for r in perf["measured"]]
    mean = sum(denoise) / len(denoise)
    cv = math.sqrt(sum((d - mean) ** 2 for d in denoise) / len(denoise)) / mean
    perf["denoise_mean_s"] = six(mean)
    perf["denoise_cv"] = six(cv)
    perf["wall_mean_s"] = six(sum(r["wall_s"] for r in perf["measured"]) / len(perf["measured"]))
    perf["speedup_vs_legacy_denoise"] = six(46.9 / mean)
    return perf


def good_run(perf: dict, started: str = "2026-10-31T07:19:42", wall_s: float = 174.58) -> dict:
    tail = ("[ RUN    ] ltx25_uncensored_pipeline.the_gguf_family_perf_qualification\n" + render_summary(perf)
            + "[       OK ] ltx25_uncensored_pipeline.the_gguf_family_perf_qualification (174000 ms)\n")
    return {"schema": "zethus.gpu-job-receipt/1", "job_id": "probe_z231_001", "lane": "qa", "ticket": "Z-231", "started": started,
            "timing": {"wall_s": wall_s, "killed_on_timeout": False}, "exit_code": 0, "stdout_tail": tail, "dry_run": False,
            "verdict": "PASS", "test": "ltx25_uncensored_pipeline_test", "commit": "abc1234",
            "native_sources_modified_since_commit": False, "native_binary_older_than_sources": False,
            "native_plugin_older_than_sources": False,
            "attribution_newest_source": {"path": "native/core/src/ipc_engine.cpp", "mtime_utc": "2026-10-31T12:01:46"},
            "gpu_memory_of_test_process": {"peak_dedicated_mb": 18651.1, "peak_shared_mb": 93.7, "shared_over_floor_mb": 0.0, "samples": 69,
                                           "samples_above_floor": 0, "memory_verdict": "within_floor"},
            # Z-258: the runner records how often it sampled, beside the target it aimed for. 0.1 s is the fine case.
            "vram": {"peak_dedicated_mb": 18651.1, "peak_shared_mb": 93.7, "samples": 69,
                     "sample_interval_s": 0.1, "sample_interval_s_target": 0.1},
            "outcome": "pass"}


class Lab:
    def __init__(self, base: Path):
        self.base = base
        self.count = 0

    def pair(self, name: str, perf: dict | None = None, run: dict | None = None, *, write_at: float | None = None,
             offset_s: float = 0.0) -> tuple[Path, Path, dict, dict]:
        """Write a perf set and a run receipt; the set's mtime lands `offset_s` after the middle of the run's window unless write_at is given."""
        self.count += 1
        folder = self.base / f"{self.count:03d}_{name}"
        folder.mkdir(parents=True)
        perf = perf if perf is not None else good_perf()
        run = run if run is not None else good_run(perf)
        perf_path, run_path = folder / "perf.json", folder / "run.json"
        perf_path.write_text(json.dumps(perf, indent=2) + "\n", encoding="utf-8")
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        begin = datetime.fromisoformat(run["started"]).timestamp() if isinstance(run.get("started"), str) and re.match(r"\d{4}-", run["started"]) else time.time()
        wall = (run.get("timing") or {}).get("wall_s")
        when = write_at if write_at is not None else begin + (float(wall) / 2.0 if isinstance(wall, (int, float)) else 60.0) + offset_s
        os.utime(perf_path, (when, when))
        return perf_path, run_path, perf, run


def judge(perf_path: Path, run_path: Path | str, *extra: str) -> dict:
    """Run the real verifier; the rows by gate name, the exit code and the text."""
    # cwd is the fixture's own folder: a repository-relative path in a receipt must resolve from the verifier's root, not from where it is run
    proc = subprocess.run([PY, str(VERIFIER), "--perf", str(perf_path), "--run", str(run_path), *extra], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120, cwd=str(Path(perf_path).resolve().parent))
    rows: dict[str, tuple[str, str]] = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"\s+\[(PASS|FAIL|SKIP)\] (.*)", line)
        if not m:
            continue
        status, rest = m.group(1), m.group(2)
        for name in GATES:
            if rest.startswith(name):
                rows[name] = (status, rest[len(name):].strip())
                break
    return {"code": proc.returncode, "rows": rows, "out": proc.stdout, "err": proc.stderr,
            "red": [n for n, (s, _) in rows.items() if s == "FAIL"], "qualified": "QUALIFIED -" in proc.stdout and "NOT QUALIFIED" not in proc.stdout}


def only_red(r: dict, gate: str) -> bool:
    return r["code"] == 1 and r["red"] == [gate] and len(r["rows"]) == len(GATES)


def all_green(r: dict) -> bool:
    return r["code"] == 0 and r["qualified"] and not r["red"] and len(r["rows"]) == len(GATES) and all(s == "PASS" for s, _ in r["rows"].values())


# ============================================================================================ A
def group_a(verifier) -> None:
    text = cpp_text()

    def constant(pattern: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    warm_cpp = constant(r"constexpr int kWarmups = (\d+);")
    measured_cpp = constant(r"constexpr int kMeasuredRuns = (\d+);")
    cv_cpp = constant(r"ZT_CHECK\(cv <= ([0-9.]+)\)")
    check("A1", "the verifier's WARMUP_RUNS is the test's kWarmups", warm_cpp == float(verifier.WARMUP_RUNS),
          f"test {warm_cpp}, verifier {verifier.WARMUP_RUNS}")
    check("A2", "the verifier's MEASURED_RUNS is the test's kMeasuredRuns", measured_cpp == float(verifier.MEASURED_RUNS),
          f"test {measured_cpp}, verifier {verifier.MEASURED_RUNS}")
    bounds = [float(x) for x in re.findall(r"peak_mb < ([0-9.]+)\)", text)] + [float(x) for x in re.findall(r"vram_peak[^;]*< ([0-9.]+)\)", text)]
    check("A3", "the verifier's DEDICATED_CAP_MB is the dedicated bound every ZT_CHECK of the test uses",
          bool(bounds) and all(b == verifier.DEDICATED_CAP_MB for b in bounds), f"test {sorted(set(bounds))}, verifier {verifier.DEDICATED_CAP_MB}")
    check("A4", "the verifier's CV_MAX is the test's CV bar", cv_cpp == verifier.CV_MAX, f"test {cv_cpp}, verifier {verifier.CV_MAX}")
    legacy = [float(x) for x in re.findall(r"denoise_mean < ([0-9.]+)\)", text)] + [float(x) for x in re.findall(r'"legacy_warm_denoise_s\\": ([0-9.]+)', text)]
    check("A5", "the verifier's LEGACY_WARM_DENOISE_S is the legacy figure the test compares against and writes",
          bool(legacy) and all(x == verifier.LEGACY_WARM_DENOISE_S for x in legacy), f"test {sorted(set(legacy))}, verifier {verifier.LEGACY_WARM_DENOISE_S}")
    try:
        config = load_module(CONFIG, "zethus_config_probe")
        floor = getattr(config, "VRAM_SHARED_FLOOR_MB", None)
    except Exception as exc:                                       # noqa: BLE001
        floor = f"{type(exc).__name__}: {exc}"
    check("A6", "the verifier's SHARED_FLOOR_MB is config.VRAM_SHARED_FLOOR_MB (the floor the spill guard judges over)",
          floor == verifier.SHARED_FLOOR_MB, f"config {floor}, verifier {verifier.SHARED_FLOOR_MB}")
    read_keys = ["warmup_denoise_s", "measured", "peak_mb", "latent_sha256", "denoise_mean_s", "denoise_cv", "wall_mean_s",
                 "speedup_vs_legacy_denoise", "latents_identical_across_measured"]
    missing = [k for k in read_keys if f'\\"{k}\\"' not in text]
    check("A7", "every key the verifier reads from the set is a key the test writes", not missing, f"not in the test's writer: {missing}")

    perf = good_perf()
    line = render_summary(perf)
    m = verifier.SUMMARY_LINE.search(line)
    check("A8", "the line the test prints (its real printf format, rendered here) matches the verifier's SUMMARY_LINE", m is not None, repr(line[:140]))
    parsed = verifier.printed_summary({"stdout_tail": "noise\n" + line + "more noise\n"})
    ok = bool(parsed) and parsed["warmups"] == [round(w, 2) for w in perf["warmup_denoise_s"]] and abs(parsed["mean"] - perf["denoise_mean_s"]) <= 0.005 \
        and abs(parsed["cv_pct"] - perf["denoise_cv"] * 100.0) <= 0.005 and abs(parsed["wall_mean"] - perf["wall_mean_s"]) <= 0.005 \
        and abs(parsed["speedup"] - perf["speedup_vs_legacy_denoise"]) <= 0.005
    check("A9", "the printed figures parse back to the set's figures at the printed precision (warmups, mean, CV, wall mean, speedup)", ok, str(parsed))
    check("A10", "the test renders the warmups as `x.xx s` joined by `, ` (the list the verifier reads back)",
          re.search(r'snprintf\(buffer, sizeof buffer, "%s%\.2f s", warmup_text\.empty\(\) \? "" : ", ", run\.denoise_s\)', text) is not None)


# ============================================================================================ B
MUTATIONS = [
    # (id, text, gate expected red, mutate(perf, run) in place)
    ("B2", "a dry run", "leased run", lambda p, r: r.update(dry_run=True)),
    ("B3", "a failed run verdict", "run verdict", lambda p, r: r.update(verdict="FAIL")),
    ("B4", "another test binary", "test binary", lambda p, r: r.update(test="ltx25_pipeline_test")),
    ("B5", "a dirty tree", "clean tree", lambda p, r: r.update(native_sources_modified_since_commit=True)),
    ("B6", "a binary older than the sources", "fresh binary", lambda p, r: r.update(native_binary_older_than_sources=True)),
    ("B7", "a plugin older than the sources", "fresh binary", lambda p, r: r.update(native_plugin_older_than_sources=True)),
    ("B8", "a memory verdict that is not within_floor", "shared spill", lambda p, r: r["gpu_memory_of_test_process"].update(memory_verdict="spill")),
    ("B9", "12 MB over the shared floor", "shared spill", lambda p, r: r["gpu_memory_of_test_process"].update(shared_over_floor_mb=12.0)),
    ("B10", "a sampled dedicated peak over the cap", "dedicated (sampled)", lambda p, r: r["gpu_memory_of_test_process"].update(peak_dedicated_mb=21000.0)),
    ("B11", "one measured run's pipeline peak over the cap", "dedicated (pipeline)", lambda p, r: p["measured"][2].update(peak_mb=21000.0)),
    ("B12", "two warmups", "set shape", lambda p, r: p["warmup_denoise_s"].pop()),
    ("B13", "four measured runs", "set shape", lambda p, r: (p["measured"].pop(), finish(p))),
    ("B14", "a cold first warmup (30 s against a 12.8 s mean)", "steady at start", lambda p, r: p["warmup_denoise_s"].__setitem__(0, 30.0)),
    ("B15", "a CV of 4 %", "steady CV", lambda p, r: p.update(denoise_cv=0.04)),
    ("B16", "a mean slower than the legacy figure", "faster than legacy", lambda p, r: p.update(denoise_mean_s=50.0, speedup_vs_legacy_denoise=46.9 / 50.0)),
    ("B17", "one measured run with different latents", "latents converge", lambda p, r: p["measured"][3].update(latent_sha256=["0" * 64, "1" * 64])),
    ("B18", "latents_identical_across_measured false", "latents converge", lambda p, r: p.update(latents_identical_across_measured=False)),
]


def group_b(lab: Lab) -> None:
    perf_path, run_path, _, _ = lab.pair("good")
    r = judge(perf_path, run_path)
    check("B1", "a good pair qualifies: 14 gates, all PASS, exit 0", all_green(r), f"code {r['code']}, rows {len(r['rows'])}, red {r['red']}")
    for cid, text, gate, mutate in MUTATIONS:
        perf = good_perf()
        run = good_run(perf)
        mutate(perf, run)
        run["stdout_tail"] = good_run(perf)["stdout_tail"]         # the printed summary follows the mutated set: only the field's own gate may move
        perf_path, run_path, _, _ = lab.pair(f"b_{cid}", perf, run)
        r = judge(perf_path, run_path)
        check(cid, f"{text} turns exactly '{gate}' red", only_red(r, gate), f"code {r['code']}, red {r['red']}")


# ============================================================================================ C
def group_c(lab: Lab, verifier) -> None:
    perf_path, run_path, perf, run = lab.pair("c_good")
    r = judge(perf_path, run_path)
    status, detail = r["rows"].get(TIE, ("?", ""))
    check("C1", "a good pair: the tie row passes and names what it compared and where the set was written",
          status == "PASS" and "printed summary equals the set" in detail and "window is" in detail, detail[:160])

    base = good_perf()
    alterations = [
        ("C2", "the first warmup", {"warm": [base["warmup_denoise_s"][0] + 0.5] + base["warmup_denoise_s"][1:]}, "warmup 1"),
        ("C3", "the second warmup", {"warm": [base["warmup_denoise_s"][0], base["warmup_denoise_s"][1] + 0.5, base["warmup_denoise_s"][2]]}, "warmup 2"),
        ("C4", "the third warmup", {"warm": base["warmup_denoise_s"][:2] + [base["warmup_denoise_s"][2] + 0.5]}, "warmup 3"),
        ("C5", "the measured mean", {"mean": base["denoise_mean_s"] + 0.5}, "mean"),
        ("C6", "the CV", {"cv_pct": base["denoise_cv"] * 100.0 + 0.5}, "CV"),
        ("C7", "the wall mean", {"wall": base["wall_mean_s"] + 0.5}, "wall mean"),
        ("C8", "the speedup", {"speedup": 46.9 / base["denoise_mean_s"] + 0.5}, "speedup"),
    ]
    for cid, text, override, word in alterations:
        perf = good_perf()
        run = good_run(perf)
        run["stdout_tail"] = "[ RUN ]\n" + render_summary(perf, **override) + "[ OK ]\n"
        perf_path, run_path, _, _ = lab.pair(f"c_{cid}", perf, run)
        r = judge(perf_path, run_path)
        detail = r["rows"].get(TIE, ("", ""))[1]
        check(cid, f"the run printed another {text}: exactly the tie turns red and names the figure", only_red(r, TIE) and word in detail,
              f"code {r['code']}, red {r['red']}, {detail[:140]}")

    for cid, text, warm in (("C32", "one warmup more than the set has", base["warmup_denoise_s"] + [12.7]),
                            ("C33", "one warmup fewer than the set has", base["warmup_denoise_s"][:2])):
        perf = good_perf()
        run = good_run(perf)
        run["stdout_tail"] = "[ RUN ]\n" + render_summary(perf, warm=warm) + "[ OK ]\n"
        perf_path, run_path, _, _ = lab.pair(f"c_{cid}", perf, run)
        r = judge(perf_path, run_path)
        detail = r["rows"].get(TIE, ("", ""))[1]
        check(cid, f"the run printed {text}: red, and the verdict counts them", only_red(r, TIE) and "warmups in the set" in detail,
              f"code {r['code']}, red {r['red']}, {detail[:120]}")

    # the printed precision: the written figure is rounded to two places by the test's printf; a difference inside half a unit is rounding
    perf = good_perf()
    run = good_run(perf)
    run["stdout_tail"] = "[ RUN ]\n" + render_summary(perf, mean=perf["denoise_mean_s"] + 0.0049) + "[ OK ]\n"
    perf_path, run_path, _, _ = lab.pair("c_tol_in", perf, run)
    r = judge(perf_path, run_path)
    check("C9", "a printed mean 0.0049 off the written one (rounding) still ties", all_green(r), f"red {r['red']}")
    perf = good_perf()
    run = good_run(perf)
    run["stdout_tail"] = "[ RUN ]\n" + render_summary(perf, mean=perf["denoise_mean_s"] + 0.0106) + "[ OK ]\n"
    perf_path, run_path, _, _ = lab.pair("c_tol_out", perf, run)
    r = judge(perf_path, run_path)
    check("C10", "a printed mean 0.0106 off (beyond one printed digit) does not", only_red(r, TIE), f"red {r['red']}")

    # the last summary line is the run's: an earlier line of another run in the tail does not count
    perf = good_perf()
    other = good_perf()
    other["warmup_denoise_s"] = [13.6, 13.14, 13.16]
    other["measured"][0]["denoise_s"] = 13.5
    finish(other)
    run = good_run(perf)
    run["stdout_tail"] = render_summary(other) + render_summary(perf)
    perf_path, run_path, _, _ = lab.pair("c_last_good", perf, run)
    check("C11", "two summary lines in the tail, the last one the set's: ties", all_green(judge(perf_path, run_path)))
    run["stdout_tail"] = render_summary(perf) + render_summary(other)
    perf_path, run_path, _, _ = lab.pair("c_last_bad", perf, run)
    check("C12", "two summary lines in the tail, the last one another run's: red", only_red(judge(perf_path, run_path), TIE))
    run = good_run(perf)
    run["stdout_tail"] = run["stdout_tail"].split("\n")
    perf_path, run_path, _, _ = lab.pair("c_list_tail", perf, run)
    r = judge(perf_path, run_path)
    check("C13", "a stdout_tail kept as a list of lines is read the same way (the printed summary is what ties it)",
          all_green(r) and "printed summary equals" in r["rows"][TIE][1], r["rows"].get(TIE, ("", ""))[1][:120])

    # the window: a copy keeps its figures but not its mtime; with no summary line the window is all there is
    perf_path, run_path, _, _ = lab.pair("c_copy", offset_s=7200.0)
    r = judge(perf_path, run_path)
    detail = r["rows"].get(TIE, ("", ""))[1]
    check("C14", "figures tie but the file was written two hours after the run (a copy): passes, and says it is a copy",
          all_green(r) and "copy" in detail, detail[-120:])
    perf = good_perf()
    run = good_run(perf)
    run["stdout_tail"] = "[ RUN ] nothing printed here\n"
    perf_path, run_path, _, _ = lab.pair("c_win_in", perf, run)
    r = judge(perf_path, run_path)
    check("C15", "no summary line, set written inside the run's window: passes, by the window alone",
          all_green(r) and "inside the run's window" in r["rows"][TIE][1], r["rows"].get(TIE, ("", ""))[1][:120])
    perf_path, run_path, _, _ = lab.pair("c_win_out", perf, run, offset_s=7200.0)
    check("C16", "no summary line, set written two hours after the run: red", only_red(judge(perf_path, run_path), TIE))
    perf_path, run_path, _, _ = lab.pair("c_win_before", perf, run, offset_s=-7200.0)
    check("C17", "no summary line, set written two hours BEFORE the run: red", only_red(judge(perf_path, run_path), TIE))
    begin = datetime.fromisoformat(good_run(perf)["started"]).timestamp()
    end = begin + good_run(perf)["timing"]["wall_s"]
    for cid, text, when, expect_pass in (("C28", "10 s after the run's end (inside the 30 s of slack)", end + 10.0, True),
                                         ("C29", "60 s after the run's end (outside it)", end + 60.0, False),
                                         ("C30", "10 s before the run's start (inside the slack)", begin - 10.0, True),
                                         ("C31", "60 s before the run's start (outside it)", begin - 60.0, False)):
        perf_path, run_path, _, _ = lab.pair(f"c_{cid}", perf, run, write_at=when)
        r = judge(perf_path, run_path)
        check(cid, f"no summary line, set written {text}: {'passes' if expect_pass else 'red'}",
              all_green(r) if expect_pass else only_red(r, TIE), f"code {r['code']}, red {r['red']}")
    legacy_run = good_run(perf)
    for key in ("started", "timing", "stdout_tail"):
        legacy_run.pop(key, None)
    perf_path, run_path, _, _ = lab.pair("c_legacy", perf, legacy_run)
    r = judge(perf_path, run_path)
    status, detail = r["rows"].get(TIE, ("?", ""))
    check("C18", "a receipt with no summary, no preserved copy and no start (the pre-daemon shape) cannot show the tie: SKIP, not a pass, not a red",
          status == "SKIP" and r["code"] == 0 and not r["red"], f"{status}, code {r['code']}")
    run = good_run(perf)
    run["started"] = "yesterday evening"
    run["timing"] = {"wall_s": "long"}
    perf_path, run_path, _, _ = lab.pair("c_bad_clock", perf, run)
    check("C19", "an unreadable start or wall time is no window (the printed summary still ties)", all_green(judge(perf_path, run_path)))

    # the preserved copy (Z-226): byte-equal once the receipt lists one
    perf = good_perf()
    run = good_run(perf)
    perf_path, run_path, _, _ = lab.pair("c_copy_equal", perf, run)
    copy_path = perf_path.parent / "20261031-071942_probe_z231_001_perf.json"
    shutil.copy2(perf_path, copy_path)
    run["job_outputs_preserved"] = [str(copy_path)]
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    r = judge(perf_path, run_path)
    check("C20", "the receipt lists a preserved copy equal to the set byte for byte: passes and says so",
          all_green(r) and "byte-equal" in r["rows"][TIE][1], r["rows"].get(TIE, ("", ""))[1][:140])
    verifier_root = Path(verifier.ROOT)
    try:
        run["job_outputs_preserved"] = [os.path.relpath(copy_path, verifier_root).replace("\\", "/")]
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        r = judge(perf_path, run_path)
        check("C21", "the same copy named by a repository-relative path (the daemon's form) is found", all_green(r) and "byte-equal" in r["rows"][TIE][1])
    except ValueError:
        skip("C21", "a repository-relative preserved path", "the fixtures and the verifier are on different drives")
    perf2 = json.loads(perf_path.read_text(encoding="utf-8"))
    perf2["measured"][0]["denoise_s"] = 12.6473                          # one digit of another run's set
    copy_path.write_text(json.dumps(perf2, indent=2) + "\n", encoding="utf-8")
    run["job_outputs_preserved"] = [str(copy_path)]
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    r = judge(perf_path, run_path)
    check("C22", "a preserved copy that differs by one digit: red on the tie, naming the bytes", only_red(r, TIE) and "byte-equal" in r["rows"][TIE][1],
          f"{r['red']}, {r['rows'].get(TIE, ('', ''))[1][:120]}")
    run["job_outputs_preserved"] = [str(perf_path.parent / "no_such_copy.json")]
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    check("C23", "a preserved copy that is listed but not on disk is not a tie either way (the printed summary decides)", all_green(judge(perf_path, run_path)))
    other_perf = good_perf()
    other_perf["warmup_denoise_s"][0] = 13.3
    finish(other_perf)
    other_copy = perf_path.parent / "20261031-065946_other_job_perf.json"
    other_copy.write_text(json.dumps(other_perf, indent=2) + "\n", encoding="utf-8")
    run["job_outputs_preserved"] = [str(other_copy)]
    run["stdout_tail"] = "[ RUN ] nothing printed here\n"
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    r = judge(perf_path, run_path)
    check("C24", "a preserved copy of another run's set, no printed summary: red (the copy rules where the window would pass)", only_red(r, TIE),
          f"{r['red']}, {r['rows'].get(TIE, ('', ''))[1][:120]}")

    # a set the receipt itself calls stale (the daemon names an env-named file the job did not write)
    perf = good_perf()
    for cid, text, form in (("C25", "a path", lambda p: str(p)), ("C26", "a record with a path", lambda p: {"path": str(p), "age_s": 3600})):
        run = good_run(perf)
        perf_path, run_path, _, _ = lab.pair(f"c_{cid}", perf, run)
        run["job_outputs_stale"] = [form(perf_path)]
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        r = judge(perf_path, run_path)
        check(cid, f"the receipt lists the set under job_outputs_stale as {text}: red even though the figures tie",
              only_red(r, TIE) and "job_outputs_stale" in r["rows"][TIE][1], f"{r['red']}, {r['rows'].get(TIE, ('', ''))[1][:120]}")
    run["job_outputs_stale"] = [str(perf_path.parent / "some_other_file.json")]
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    check("C27", "a stale entry for another file does not touch this set", all_green(judge(perf_path, run_path)))


# ============================================================================================ D
def group_d() -> None:
    shared = shared_root()
    perf9 = shared / "outputs" / "receipts" / "20261031-072237_z153_s1_gguf_perf_009.json"
    run9 = shared / "Temp" / "gpu_jobs" / "receipts" / "20261031-072237_supervisor_Z-153-s1-rerun_009.json"
    fixed = shared / "outputs" / "receipts" / "20261031-053900_z153_s1_gguf_perf.json"
    run6 = shared / "Temp" / "gpu_jobs" / "receipts" / "20261031-064141_supervisor_Z-153-s1-rerun_006.json"
    if perf9.is_file() and run9.is_file():
        r = judge(perf9, run9)
        check("D1", "the real `_009` pair (the set its own run wrote) reads QUALIFIED, 14 of 14", all_green(r), f"code {r['code']}, red {r['red']}")
    else:
        skip("D1", "the real `_009` pair", f"not on this machine under {shared}")
    if fixed.is_file() and run6.is_file() and perf9.is_file() and fixed.read_bytes() == perf9.read_bytes():
        r = judge(fixed, run6)
        check("D2", "the real `_006` receipt beside the fixed path's set (which is `_009`'s, byte for byte) is red on exactly the tie",
              only_red(r, TIE), f"code {r['code']}, red {r['red']}")
    else:
        skip("D2", "the real `_006` receipt beside `_009`'s set", "the files are not there, or the fixed path no longer holds `_009`'s set")


# ============================================================================================ E
def group_e(lab: Lab) -> None:
    proc = subprocess.run([PY, str(VERIFIER)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(lab.base), timeout=120)
    check("E1", "the no-argument form (the one its docstring advertises) does not crash: no traceback, an exit code of 0, 1 or 2",
          "Traceback" not in proc.stderr and proc.returncode in (0, 1, 2), f"code {proc.returncode}, stderr {proc.stderr.strip()[-160:]!r}")
    perf_path, run_path, _, _ = lab.pair("e_good")
    missing = lab.base / "does_not_exist.json"
    r = judge(missing, run_path)
    check("E2", "a missing perf set exits 2 (the documented code for a missing receipt) and names the file",
          r["code"] == 2 and "does_not_exist.json" in r["err"], f"code {r['code']}, stderr {r['err'].strip()[-120:]!r}")
    r = judge(perf_path, missing)
    check("E3", "a missing run receipt exits 2", r["code"] == 2 and "does_not_exist.json" in r["err"], f"code {r['code']}")
    junk = lab.base / "junk.json"
    junk.write_text("{ not json", encoding="utf-8")
    r = judge(junk, run_path)
    check("E4", "a perf set that is not JSON exits 2 and says so", r["code"] == 2 and "not JSON" in r["err"], f"code {r['code']}, stderr {r['err'].strip()[-120:]!r}")
    # Z-289: the defaults each pick the newest file of a different kind, so a bare run judges a pairing nobody chose. It must
    # announce that - [default] lines before the gates and the note beside the verdict - or, where no receipts exist to default
    # to, exit 2 naming both patterns it searched. Which branch applies depends on the tree the verifier sits in, so both pass.
    bare = subprocess.run([PY, str(VERIFIER)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(lab.base), timeout=120)
    if bare.returncode == 2:
        e5_ok = "*gguf*perf*.json" in bare.stderr and "native_gpu_gemm_check_*.json" in bare.stderr
        e5_detail = f"exit 2 naming both searched patterns, stderr {bare.stderr.strip()[-160:]!r}"
    else:
        banner = any(line.startswith("[default]") for line in bare.stdout.splitlines())  # the note quotes "[default]" too; only a line of its own is the banner
        e5_ok = bare.returncode in (0, 1) and banner and "names no intended pair" in bare.stdout
        e5_detail = f"code {bare.returncode}, banner {banner}, note {'names no intended pair' in bare.stdout}"
    check("E5", "a run on defaulted receipts announces them: [default] before the gates and the note beside the verdict, "
                "or exit 2 naming both patterns searched (Z-289)", e5_ok, e5_detail)
    r = judge(perf_path, run_path)
    check("E6", "a named pair prints no [default] announcement and no default-pairing note (Z-289)",
          "[default]" not in r["out"] and "names no intended pair" not in r["out"], f"code {r['code']}")


def group_f(lab: Lab) -> None:
    """Z-258: the sampling interval rides in the run receipt, and the gate refuses or names it - never silently."""
    perf_path, run_path, _, run = lab.pair("f_fine")
    r = judge(perf_path, run_path)
    check("F1", "a 0.1 s sampler (the runner's own target) is accepted without a blind-window note",
          r["code"] == 0 and "could have been missed" not in r["out"], f"code {r['code']}")

    coarse = json.loads(json.dumps(run))
    coarse["vram"] = dict(coarse.get("vram") or {}, sample_interval_s=2.5, sample_interval_s_target=0.1)
    perf_path2, run_path2, _, _ = lab.pair("f_coarse", run=coarse)
    r = judge(perf_path2, run_path2)
    check("F2", "a 2.5 s sampler against a 0.1 s target passes but names the interval on its verdict line (Z-258)",
          r["code"] == 0 and "could have been missed" in r["out"] and "2.5" in r["out"], f"code {r['code']}")

    blind = json.loads(json.dumps(run))
    blind.pop("vram", None)
    perf_path3, run_path3, _, _ = lab.pair("f_blind", run=blind)
    r = judge(perf_path3, run_path3)
    check("F3", "a run receipt that records no sampling interval is refused, not passed silently (Z-258)",
          r["code"] == 1 and "sample_interval_s" in r["out"], f"code {r['code']}")


def main() -> int:
    global VERIFIER
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifier", default=None, help="run against this copy of verify_stage1_perf.py (the mutation harness)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--only", default="", help="groups to run, e.g. BC")
    args = ap.parse_args()
    if args.verifier:
        VERIFIER = Path(args.verifier).resolve()
    started = time.monotonic()
    base = SCRATCH_BASE / time.strftime("%Y%m%d-%H%M%S") / f"p{os.getpid()}"
    base.mkdir(parents=True)
    lab = Lab(base)
    verifier = load_module(VERIFIER, "verify_stage1_perf_under_probe")
    only = set(args.only.upper())
    steps = (("A", lambda: group_a(verifier)), ("B", lambda: group_b(lab)), ("C", lambda: group_c(lab, verifier)), ("D", group_d),
             ("E", lambda: group_e(lab)), ("F", lambda: group_f(lab)))
    for tag, fn in steps:
        if only and tag not in only:
            continue
        try:
            fn()
        except Exception as exc:                                    # noqa: BLE001
            check(f"{tag}-setup", f"group {tag} ran to the end", False, f"{type(exc).__name__}: {exc}")
    passed = sum(1 for r in results if r["ok"] and not r.get("skipped"))
    skipped = sum(1 for r in results if r.get("skipped"))
    failed = [r["id"] for r in results if not r["ok"]]
    print(f"\n{passed} PASS / {len(failed)} FAIL / {skipped} SKIP  ({time.monotonic() - started:.0f} s)  verifier={VERIFIER}")
    if failed:
        print("failed:", ", ".join(failed))
    if not args.no_receipt:
        out = shared_root() / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:                                           # noqa: BLE001
            rev = "unknown"
        path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_perf_contract_probe.json"
        path.write_text(json.dumps({"probe": "tools/ops/probe_perf_contract.py", "tasks": ["Z-227", "Z-231"], "tree": rev,
                                    "verifier": str(VERIFIER), "seconds": round(time.monotonic() - started, 1), "passed": passed,
                                    "failed": len(failed), "skipped": skipped, "results": results, "notes": NOTES}, indent=2) + "\n",
                        encoding="utf-8")
        print("receipt:", path)
    if not failed and not args.keep:
        shutil.rmtree(base, ignore_errors=True)
    else:
        print("scratch kept:", base)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
