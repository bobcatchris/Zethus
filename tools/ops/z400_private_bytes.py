"""Z-400: the worker's private bytes after a job, after a family switch and after an unload, in one receipt. Read only, CPU only.

Z-400's first clause (`BOARD.md`): "the worker's private bytes after a job, after a family switch and after an unload are in one receipt". The data
exists in three places and no file joins them: the process sampler's `Temp/proof/process_tree.tsv` (one line per process every 5 s: RSS and PRIVATE
MB, the worker is the `child` that the gateway spawned), the run receipts' own `created` / `timing.end_to_end_s` / `result.family` /
`conditions.host_ram`, and Cursor's labelled readings `Temp/proof/ram_z400.jsonl` (`after_unload`, `after_job`, `after_legacy_cancel`: RSS, private
and USS per process, taken by hand). This reads all three and writes one receipt:

  * `after_job`:         per job receipt in the sampler's window, the worker's private and RSS MB at the last tick before the job started, at the
                          first tick after it ended and 30 s later, the peak inside it, the receipt's own host RAM before and after, and whether the
                          same worker process lived through it
  * `family_switch`:      the consecutive pairs of those jobs in which the family changed on the SAME worker process (the memory manager's own
                          in-process release), with the private and RSS figures at the end of the first and the start of the second
  * `worker_recycle`:     the pairs in which the worker process changed (a release in full), with the new process's first figure
  * `after_unload`:       Cursor's hand readings whose label says unload, each beside the reading before it
  * `missing`:            every one of the three moments with no row, named, so the receipt says what it did not see

The two clocks are the machine's local time (the receipts' `created` and the sampler's `ts` are both naive local); no timezone is applied.

Run: `backend\\.venv\\Scripts\\python.exe tools/ops/z400_private_bytes.py [--tsv P] [--jsonl P] [--receipts DIR] [--out P]`; `--self-test` runs the
built-in cases (synthetic data) with their mutants.
"""
from __future__ import annotations

import argparse
import bisect
import json
import statistics
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TSV = ROOT / "Temp" / "proof" / "process_tree.tsv"
DEFAULT_JSONL = ROOT / "Temp" / "proof" / "ram_z400.jsonl"
DEFAULT_RECEIPTS = ROOT / "outputs" / "receipts"
DEFAULT_OUT = ROOT / "Temp" / "proof" / "z400_private_bytes.json"
AFTER_S = 30.0


def parse_ts(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text).strip().replace(" ", "T"))
    except ValueError:
        return None


def read_worker_series(tsv: Path) -> list[dict]:
    """One row per tick: the worker's pid, RSS and private MB. The worker is the `child` of the gateway that was started by multiprocessing's
    spawn (the resource tracker and the short Get-Counter children are other lines); with two candidates the larger private figure wins."""
    ticks: dict[int, dict] = {}
    for line in tsv.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 12 or cols[2] != "child" or "spawn_main(parent_pid=" not in cols[11] or "resource_tracker" in cols[11]:
            continue
        ts = parse_ts(cols[0])
        try:
            tick, pid, rss, private = int(cols[1]), int(cols[3]), float(cols[5]), float(cols[6])
        except ValueError:
            continue
        if ts is None:
            continue
        row = {"ts": ts, "pid": pid, "rss_mb": rss, "private_mb": private}
        if tick not in ticks or private > ticks[tick]["private_mb"]:
            ticks[tick] = row
    return [ticks[k] for k in sorted(ticks)]


def at_or_before(series: list[dict], times: list[datetime], t: datetime) -> dict | None:
    i = bisect.bisect_right(times, t) - 1
    return series[i] if i >= 0 else None


def at_or_after(series: list[dict], times: list[datetime], t: datetime) -> dict | None:
    i = bisect.bisect_left(times, t)
    return series[i] if i < len(series) else None


def fig(row: dict | None) -> dict | None:
    return None if row is None else {"ts": row["ts"].isoformat(timespec="seconds"), "pid": row["pid"], "rss_mb": row["rss_mb"], "private_mb": row["private_mb"]}


def read_jobs(receipts: Path, lo: datetime, hi: datetime) -> list[dict]:
    jobs = []
    for path in sorted(receipts.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("job_id") or not isinstance(data.get("timing"), dict):
            continue
        end = parse_ts(data.get("created"))
        seconds = data["timing"].get("end_to_end_s")
        if end is None or not isinstance(seconds, (int, float)) or not (lo <= end <= hi):
            continue
        result = data.get("result") if isinstance(data.get("result"), dict) else {}
        ram = (data.get("conditions") or {}).get("host_ram") or {}
        jobs.append({"receipt": path.name, "job_id": data["job_id"], "end": end, "start": end - timedelta(seconds=float(seconds)),
                     "family": result.get("family") or "unknown", "route": data.get("execution_mode") or result.get("execution_mode"),
                     "verdict": data.get("verdict"),
                     "host_ram_available_before_mb": (ram.get("before_dispatch") or {}).get("available_mb"),
                     "host_ram_available_after_mb": (ram.get("after_job") or {}).get("available_mb")})
    jobs.sort(key=lambda j: j["end"])
    return jobs


def build(tsv: Path, jsonl: Path | None, receipts: Path) -> dict:
    series = read_worker_series(tsv)
    if not series:
        return {"schema": "zethus.private-bytes/1", "error": f"no worker rows in {tsv}", "missing": ["after_job", "family_switch", "after_unload"]}
    times = [r["ts"] for r in series]
    jobs = read_jobs(receipts, times[0], times[-1])
    after_job = []
    for j in jobs:
        before = at_or_before(series, times, j["start"])
        after = at_or_after(series, times, j["end"])
        later = at_or_after(series, times, j["end"] + timedelta(seconds=AFTER_S))
        inside = [r for r in series if j["start"] <= r["ts"] <= j["end"]]
        j["_before"], j["_after"] = before, after
        after_job.append({
            "receipt": j["receipt"], "job_id": j["job_id"], "family": j["family"], "route": j["route"], "verdict": j["verdict"],
            "started": j["start"].isoformat(timespec="seconds"), "ended": j["end"].isoformat(timespec="seconds"),
            "worker_before": fig(before), "worker_after": fig(after), "worker_after_30s": fig(later),
            "worker_peak_private_mb": max((r["private_mb"] for r in inside), default=None),
            "worker_peak_rss_mb": max((r["rss_mb"] for r in inside), default=None),
            "same_worker_process": bool(before and after and before["pid"] == after["pid"]),
            "host_ram_available_before_mb": j["host_ram_available_before_mb"], "host_ram_available_after_mb": j["host_ram_available_after_mb"]})
    switches, recycles = [], []
    for prev, nxt in zip(jobs, jobs[1:]):
        a, b = prev["_after"], nxt["_before"]
        if a is None or b is None:
            continue
        if a["pid"] != b["pid"]:
            recycles.append({"after_receipt": prev["receipt"], "before_receipt": nxt["receipt"], "family_from": prev["family"], "family_to": nxt["family"],
                             "worker_at_end_of_first": fig(a), "worker_at_start_of_second": fig(b),
                             "private_mb_returned": round(a["private_mb"] - b["private_mb"], 1)})
        elif prev["family"] != nxt["family"]:
            switches.append({"after_receipt": prev["receipt"], "before_receipt": nxt["receipt"], "family_from": prev["family"], "family_to": nxt["family"],
                             "worker_at_end_of_first": fig(a), "worker_at_start_of_second": fig(b),
                             "private_mb_returned": round(a["private_mb"] - b["private_mb"], 1),
                             "rss_mb_returned": round(a["rss_mb"] - b["rss_mb"], 1)})
    unloads = []
    if jsonl is not None and jsonl.exists():
        previous = None
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            worker = (d.get("processes") or {}).get("worker") or {}
            reading = {"t": d.get("t"), "label": d.get("label"), "available_mb": d.get("available_mb"), "worker_pid": worker.get("pid"),
                       "worker_rss_mb": worker.get("rss_mb"), "worker_private_mb": worker.get("private_mb"), "worker_uss_mb": worker.get("uss_mb")}
            if "unload" in str(d.get("label", "")) and worker:
                unloads.append({"reading": reading, "before": previous,
                                "same_worker_process": bool(previous and previous.get("worker_pid") == reading["worker_pid"]),
                                "rss_mb_returned": (round(previous["worker_rss_mb"] - reading["worker_rss_mb"], 1)
                                                    if previous and previous.get("worker_rss_mb") is not None and reading["worker_rss_mb"] is not None else None),
                                "host_ram_available_gained_mb": (round(reading["available_mb"] - previous["available_mb"], 1)
                                                                 if previous and previous.get("available_mb") is not None and reading["available_mb"] is not None else None)})
            previous = reading
    missing = [name for name, rows in (("after_job", after_job), ("family_switch", switches), ("after_unload", unloads)) if not rows]

    def med(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return round(statistics.median(values), 1) if values else None

    return {
        "schema": "zethus.private-bytes/1", "created": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"tsv": str(tsv), "jsonl": str(jsonl) if jsonl else None, "receipts": str(receipts),
                   "window": [times[0].isoformat(timespec="seconds"), times[-1].isoformat(timespec="seconds")], "worker_ticks": len(series)},
        "summary": {"jobs": len(after_job), "median_worker_private_mb_after_job": med([r["worker_after"]["private_mb"] for r in after_job if r["worker_after"]]),
                    "max_worker_private_mb_after_job": max((r["worker_after"]["private_mb"] for r in after_job if r["worker_after"]), default=None),
                    "family_switches_in_process": len(switches), "median_private_mb_returned_at_switch": med([s["private_mb_returned"] for s in switches]),
                    "worker_recycles_between_jobs": len(recycles), "unload_readings": len(unloads), "missing": missing},
        "after_job": after_job, "family_switch": switches, "worker_recycle": recycles, "after_unload": unloads, "missing": missing,
        "note": "private_mb is the process's committed memory; rss_mb counts mapped, file-backed pages (the legacy GGUF weights), which is why a legacy job moves RSS "
                "by 30 GB while private stays near 4 to 5 GB (Z-400, msg-244).",
    }


# ---------------------------------------------------------------------------------------- the self-test
def self_test() -> int:
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    def make(work: Path, *, tracker=True, unload=True):
        tsv = work / "tree.tsv"
        lines = ["# columns", "# sampler start"]
        t0 = datetime(2026, 11, 3, 10, 0, 0)
        # worker 100 from 10:00:00; jobs: A (ltx, 10:00:20 to 10:01:00), B (wan, 10:01:20 to 10:02:00, same worker: the memory manager releases between
        # them), then worker 200 from 10:06:40 for C (wan, 10:06:50 to 10:07:30): a recycle
        plan = {}
        for i in range(0, 100):
            if i < 5:
                plan[i] = (100, 900.0, 4200.0)
            elif i < 16:
                plan[i] = (100, 31000.0, 4800.0)                                           # grows at job A, held after it
            elif i < 80:
                plan[i] = (100, 9000.0, 4300.0)                                            # released in-process before B starts
            else:
                plan[i] = (200, 700.0, 1000.0)                                             # a fresh worker
        for i, (pid, rss, private) in plan.items():
            ts = (t0 + timedelta(seconds=5 * i)).isoformat(timespec="seconds")
            lines.append(f"{ts}\t{i + 1}\tworker_not_child\t9\t1\t1\t1\t0\t1\t1\t1\tx")
            lines.append(f"{ts}\t{i + 1}\tchild\t{pid}\t50\t{rss}\t{private}\t0\t1\t1\t1\tpython -c from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=50, pipe_handle=2)")
            if tracker:
                lines.append(f"{ts}\t{i + 1}\tchild\t{pid + 1}\t50\t5\t99999\t0\t1\t1\t1\tpython -c from multiprocessing.resource_tracker import main; spawn_main(parent_pid=50)")
        tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        rec = work / "receipts"
        rec.mkdir()

        def receipt(name, end, secs, family, jid):
            (rec / name).write_text(json.dumps({"job_id": jid, "created": end, "timing": {"end_to_end_s": secs}, "result": {"family": family},
                                                "execution_mode": "legacy", "verdict": "PASS",
                                                "conditions": {"host_ram": {"before_dispatch": {"available_mb": 40000.0}, "after_job": {"available_mb": 8000.0}}}}), encoding="utf-8")
        receipt("a.json", "2026-11-03T10:01:00", 40, "ltx", "ja")
        receipt("b.json", "2026-11-03T10:02:00", 40, "wan", "jb")
        receipt("c.json", "2026-11-03T10:07:30", 40, "wan", "jc")
        receipt("d.json", "2026-11-03T10:03:40", 40, "wan", "jd")      # wan again on the same worker: no family switch
        (rec / "lease.json").write_text(json.dumps({"receipt": "gpu_lease"}), encoding="utf-8")
        jl = work / "ram.jsonl"
        rows = [{"t": "2026-11-03 04:00:00", "label": "after_job", "available_mb": 9000.0, "processes": {"worker": {"pid": 5, "rss_mb": 30000.0, "private_mb": 5000.0, "uss_mb": 100.0}}}]
        if unload:
            rows.append({"t": "2026-11-03 04:00:10", "label": "after_unload", "available_mb": 38000.0, "processes": {"worker": {"pid": 5, "rss_mb": 2400.0, "private_mb": 3200.0, "uss_mb": 100.0}}})
        jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return tsv, jl, rec

    (ROOT / "Temp").mkdir(exist_ok=True)                    # a fresh worktree has no Temp/ (it is gitignored)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as d:
        work = Path(d)
        tsv, jl, rec = make(work)
        out = build(tsv, jl, rec)
        jobs = {j["job_id"]: j for j in out["after_job"]}
        check("A. the worker is the spawned child, not the tracker or another role: 100 ticks of the 100 and 200 pids",
              out["inputs"]["worker_ticks"] == 100 and {r["worker_after"]["pid"] for r in jobs.values() if r["worker_after"]} <= {100, 200}, str(out["inputs"]["worker_ticks"]))
        check("B. a lease receipt is not a job; the four job receipts inside the window are",
              sorted(jobs) == ["ja", "jb", "jc", "jd"], str(sorted(jobs)))
        check("C. a job's figures are the worker's: before 900/4,200, after 31,000/4,800 and the receipt's own host RAM beside them",
              jobs["ja"]["worker_before"]["rss_mb"] == 900.0 and jobs["ja"]["worker_after"]["private_mb"] == 4800.0
              and jobs["ja"]["host_ram_available_after_mb"] == 8000.0 and jobs["ja"]["same_worker_process"] is True, str(jobs["ja"]["worker_after"]))
        check("D. a family change on the same process is a family_switch with the private MB returned (4,800 to 4,300 = 500)",
              len(out["family_switch"]) == 1 and out["family_switch"][0]["family_from"] == "ltx" and out["family_switch"][0]["private_mb_returned"] == 500.0,
              str(out["family_switch"])[:160])
        check("E. a unload-labelled hand reading is paired with the reading before it: RSS 30,000 to 2,400, host RAM +29,000",
              len(out["after_unload"]) == 1 and out["after_unload"][0]["rss_mb_returned"] == 27600.0 and out["after_unload"][0]["host_ram_available_gained_mb"] == 29000.0,
              str(out["after_unload"])[:160])
        check("F. nothing missing when all three moments exist", out["missing"] == [], str(out["missing"]))
        second = work / "no_unload"
        second.mkdir()
        tsv2, jl2, rec2 = make(second, unload=False)
        out2 = build(tsv2, jl2, rec2)
        check("G. an absent unload reading is named in `missing`, not left out silently", out2["missing"] == ["after_unload"], str(out2["missing"]))
        # mutants: the parts of the reader this relies on, each broken in turn
        src = Path(__file__).read_text(encoding="utf-8")

        code_part = src[:src.index("def self_test")]          # the reader itself: the test's own literals are not part of what a mutant edits
        tail_part = src[len(code_part):]

        def mutant(old: str, new: str):
            assert code_part.count(old) == 1, old[:50]
            ns: dict = {"__name__": "z400_mutant", "__file__": __file__}
            exec(compile(code_part.replace(old, new) + tail_part, __file__, "exec"), ns)
            return ns

        m1 = mutant(' or "resource_tracker" in cols[11]:', ":")
        check("H. MUTANT [the resource tracker counted as a worker candidate; its private figure is the larger one here] reads 99,999 MB, not the worker's 4,800",
              m1["build"](tsv, jl, rec)["after_job"][0]["worker_after"]["private_mb"] != 4800.0 and jobs["ja"]["worker_after"]["private_mb"] == 4800.0)
        m2 = mutant('elif prev["family"] != nxt["family"]:', "elif True:")
        check("I. MUTANT [every pair on one process called a family switch] turns D red (ltx to wan on one process is one; wan to wan on it, job b to job d, is not)",
              len(m2["build"](tsv, jl, rec)["family_switch"]) != 1)
        m3 = mutant('"unload" in str(d.get("label", ""))', "True")
        check("J. MUTANT [every hand reading called an unload] turns E red",
              len(m3["build"](tsv, jl, rec)["after_unload"]) != 1)
        m4 = mutant('missing = [name for name, rows in (("after_job", after_job), ("family_switch", switches), ("after_unload", unloads)) if not rows]', "missing = []")
        check("K. MUTANT [missing never filled] turns G red", m4["build"](tsv2, jl2, rec2)["missing"] != ["after_unload"])
        m5 = mutant('a["pid"] != b["pid"]', "False")
        check("M. a worker process that changed between two jobs is a worker_recycle with the private MB returned (4,300 to 1,000 = 3,300)",
              len(out["worker_recycle"]) == 1 and out["worker_recycle"][0]["private_mb_returned"] == 3300.0 and out["worker_recycle"][0]["family_from"] == "wan",
              str(out["worker_recycle"])[:160])
        check("L. MUTANT [a recycle never told from a switch] turns M red", len(m5["build"](tsv, jl, rec)["worker_recycle"]) != 1)
    print("ALL PASS" if not failures else f"{failures} FAILED")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--receipts", type=Path, default=DEFAULT_RECEIPTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    out = build(args.tsv, args.jsonl, args.receipts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out.get("summary") or out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
