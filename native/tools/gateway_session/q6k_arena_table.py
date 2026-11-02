"""What the core's Q6_K cache arenas cost in a cell session, read out of core_stderr.log (Z-299): a table per session, and the sessions side by side.

The core writes these lines to stderr when it is started with ZETHUS_Q6K_ARENA_STATS=1 (cell_session.ps1 does that unless -NoArenaStats): one for each arena it
opens, one when a refusal ends a placement, and one for each stage after a forward whose cache moved (native/core/src/ltx25_stage_ops.cpp: q6k_cache_place and
q6k_cache_report; the self-test below spells one literal of each kind in the core's own format). The log also holds the core's two lines per job (native/core/include/
zethus/core/ipc/trace.hpp: "[core] job <id> exit ..." and "[core] job <id> device_memory ..."), written as the job ends, so a job owns the [q6k] lines written since the
job before it ended, and its exit line says how it ended and what the model's free cost. This reads both and judges nothing: it is the table a window's letter quotes,
and what the arms did differently is for the reader.

    python q6k_arena_table.py SESSION [SESSION ...] [--json OUT]    # SESSION: a session folder (Temp/gateway_session/<tag>) or a core_stderr.log
    python q6k_arena_table.py --self-test

Columns, per job in the order the log first names them: arenas (opened), refused (placements the device ended), halv (asks repeated at half the size), alloc_ms (time
inside the allocate calls for arenas, the refused asks included), got_mb (arena bytes granted); then the stage lines' last reading of the job, summed over the video,
audio and cross-attention stages (reserved_mb, placed_mb, slack_mb; "-" when the job moved no cache); then the exit line's free_ms (model_free_ms), frees
(model_frees) and unwind_ms (flag_to_returned_ms for a cancel, marker_to_returned_ms for a completion). A job whose model stayed resident from the job before it
opens no arena and says nothing. With two or more sessions the table ends with each later session's per-job difference from the first. Exit 0 when a [q6k] line was
read, 1 when none was in any log (the core was not asked, or it did not get to a placement), 2 when a log is missing."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TOKEN = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
JOB_LINE = re.compile(r"^\[core\] job (?P<job>\S+) (?P<what>exit|device_memory)(?: (?P<rest>.*))?$")
REFUSED = re.compile(r"\srefused\s")
UNWIND_KEYS = ("flag_to_returned_ms", "marker_to_returned_ms")


def fields_of(line: str) -> dict[str, str]:
    """key=value and key="a quoted value" words of a line."""
    out: dict[str, str] = {}
    for m in TOKEN.finditer(line):
        out[m.group(1)] = m.group(2) if m.group(2) is not None else m.group(3)
    return out


def num(fields: dict, key: str):
    try:
        return float(fields[key])
    except (KeyError, TypeError, ValueError):
        return None


def classify(line: str):
    """('arena' | 'refused' | 'stage', fields) for one of the core's [q6k] lines, (None, {}) for any other line."""
    if line.startswith("[q6k] arena "):
        return ("refused" if REFUSED.search(line) else "arena"), fields_of(line)
    if line.startswith("[q6k] stage="):
        return "stage", fields_of(line)
    return None, {}


def exit_fields(rest: str) -> dict:
    """The exit line's words the way cell_check.parse_core_log reads them: kind as text, every other word as a number (None when it is not one)."""
    out: dict = {}
    for word in rest.split():
        key, eq, value = word.partition("=")
        if not eq:
            continue
        if key == "kind":
            out[key] = value
            continue
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = None
    return out


def new_job(name: str) -> dict:
    return {"job": name, "exit": {}, "arenas": [], "refused": [], "stages": {}}


def parse_log(text: str) -> list[dict]:
    """The log's jobs in the order their lines first appear, each {job, exit, arenas, refused, stages}. The [q6k] lines written since the previous job's lines belong to
    the job whose lines come next; any after the last job's go to a job named '(after the last job)'. A stage's entry is its last line."""
    jobs: list[dict] = []
    by_id: dict[str, dict] = {}
    pending: list[tuple[str, dict]] = []

    def hand_over(job: dict) -> None:
        for kind, fields in pending:
            if kind == "stage":
                job["stages"][fields.get("stage", "?")] = fields
            else:
                job["arenas" if kind == "arena" else "refused"].append(fields)
        pending.clear()

    for raw in text.splitlines():
        line = raw.strip()
        kind, fields = classify(line)
        if kind:
            pending.append((kind, fields))
            continue
        m = JOB_LINE.match(line)
        if not m:
            continue
        job = by_id.get(m.group("job"))
        if job is None:
            job = by_id[m.group("job")] = new_job(m.group("job"))
            jobs.append(job)
        hand_over(job)
        if m.group("what") == "exit":
            job["exit"] = exit_fields(m.group("rest") or "")
    if pending:
        tail = new_job("(after the last job)")
        hand_over(tail)
        jobs.append(tail)
    return jobs


def stage_total(stages: dict, key: str):
    values = [v for v in (num(s, key) for s in stages.values()) if v is not None]
    return round(sum(values), 1) if values else None


def job_row(job: dict) -> dict:
    opened, refused, stages, ex = job["arenas"], job["refused"], job["stages"], job["exit"]
    asked = opened + refused
    configured = [num(s, "arena_cfg_mb") for s in stages.values() if num(s, "arena_cfg_mb") is not None]
    return {
        "job": job["job"],
        "kind": ex.get("kind"),
        "arenas": len(opened),
        "refused": len(refused),
        "halvings": int(sum(num(a, "halvings") or 0 for a in asked)),
        "alloc_ms": round(sum(num(a, "alloc_ms") or 0 for a in asked), 3),
        "got_mb": round(sum(num(a, "got_mb") or 0 for a in opened), 1),
        "stages": sorted(stages),
        "arena_cfg_mb": configured[0] if configured else None,
        "reserved_mb": stage_total(stages, "reserved_mb"),
        "placed_mb": stage_total(stages, "placed_mb"),
        "slack_mb": stage_total(stages, "slack_mb"),
        "model_free_ms": ex.get("model_free_ms"),
        "model_frees": ex.get("model_frees"),
        "unwind_ms": next((ex.get(k) for k in UNWIND_KEYS if ex.get(k) is not None), None),
    }


def summarize(text: str) -> tuple[list[dict], int]:
    """(one row per job, how many [q6k] lines the log held)."""
    jobs = parse_log(text)
    lines = sum(len(j["arenas"]) + len(j["refused"]) + len(j["stages"]) for j in jobs)
    return [job_row(j) for j in jobs], lines


def fmt(value, places: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{places}f}"
    return str(value)


def signed(value, places: int = 1) -> str:
    return "-" if value is None else f"{value:+.{places}f}"


def render(label: str, rows: list[dict]) -> list[str]:
    head = (f"{'#':>2} {'job':<12} {'kind':<10} {'arenas':>6} {'refused':>7} {'halv':>5} {'alloc_ms':>9} {'got_mb':>9} {'reserved_mb':>11} {'placed_mb':>10} "
            f"{'slack_mb':>8} {'free_ms':>8} {'frees':>6} {'unwind_ms':>9}")
    out = [f"== {label}", head]
    for i, r in enumerate(rows, 1):
        out.append(f"{i:>2} {str(r['job'])[-12:]:<12} {str(r['kind'] or '-'):<10} {r['arenas']:>6} {r['refused']:>7} {r['halvings']:>5} {fmt(r['alloc_ms'], 3):>9} "
                   f"{fmt(r['got_mb']):>9} {fmt(r['reserved_mb']):>11} {fmt(r['placed_mb']):>10} {fmt(r['slack_mb']):>8} {fmt(r['model_free_ms']):>8} "
                   f"{fmt(r['model_frees'], 0):>6} {fmt(r['unwind_ms']):>9}")
    configured = [r["arena_cfg_mb"] for r in rows if r["arena_cfg_mb"] is not None]
    if configured:
        out.append(f"   arena_cfg_mb {fmt(configured[0], 0)}" + (" (the baseline arm: 64 MiB slabs, first fit, no plan)" if configured[0] == 0 else ""))
    else:
        out.append("   no stage line: the core did not say what its arenas hold")
    return out


def compare(names: list[str], tables: list[list[dict]]) -> list[str]:
    """Each later session minus the first, job by job in log order."""
    out: list[str] = []
    base = tables[0]
    for name, rows in zip(names[1:], tables[1:]):
        out.append(f"== {name} minus {names[0]}, job by job in log order")
        for i, (a, b) in enumerate(zip(base, rows), 1):
            def diff(key: str):
                x, y = a.get(key), b.get(key)
                return None if x is None or y is None else y - x
            out.append(f"{i:>2} arenas {b['arenas'] - a['arenas']:+d}  alloc_ms {signed(diff('alloc_ms'), 3)}  got_mb {signed(diff('got_mb'))}  "
                       f"reserved_mb {signed(diff('reserved_mb'))}  slack_mb {signed(diff('slack_mb'))}  unwind_ms {signed(diff('unwind_ms'))}")
        if len(rows) != len(base):
            out.append(f"   the logs name {len(base)} and {len(rows)} jobs: the difference covers the first {min(len(base), len(rows))}")
    return out


# ---------------------------------------------------------------------------------------------------- self-test
# One literal of each kind of line, in the core's own format (native/core/src/ltx25_stage_ops.cpp), with numbers made up for the test. The log is CRLF, as the
# session's redirected stderr is on Windows. Job aaaa1111bbbb is a completion that opened three arenas (one of them after a halving) in two stages; job bbbb2222cccc
# a cancel whose one placement the device refused; a stage line after the last job's lines belongs to nobody.
SYNTHETIC = "\r\n".join([
    "[core] core_ready",
    '[q6k] arena label="LTX 2.5 block" inner=4096 index=0 asked_mb=1024.0 got_mb=1024.0 halvings=0 alloc_ms=3.250 reserved_mb=1024.0 placed_mb=210.0 planned_mb=2048.0',
    '[q6k] arena label="LTX 2.5 block" inner=4096 index=1 asked_mb=1024.0 got_mb=512.0 halvings=1 alloc_ms=9.000 reserved_mb=1536.0 placed_mb=1100.0 planned_mb=2048.0',
    '[q6k] arena label="LTX 2.5 block" inner=2048 index=0 asked_mb=512.0 got_mb=512.0 halvings=0 alloc_ms=2.000 reserved_mb=512.0 placed_mb=100.0 planned_mb=512.0',
    '[q6k] stage="video" label="LTX 2.5 block" inner=4096 entries=24 arenas=2 arena_cfg_mb=1024 reserved_mb=1536.0 placed_mb=1500.0 slack_mb=36.0 planned_mb=2048.0 '
    "cache_used_mb=1500.0 budget_mb=18000.0 asks=3 halvings=1 alloc_ms=12.250",
    '[q6k] stage="audio" label="LTX 2.5 block" inner=2048 entries=24 arenas=1 arena_cfg_mb=1024 reserved_mb=512.0 placed_mb=480.0 slack_mb=32.0 planned_mb=512.0 '
    "cache_used_mb=480.0 budget_mb=18000.0 asks=1 halvings=0 alloc_ms=2.000",
    "[core] job aaaa1111bbbb exit kind=completion marker_to_returned_ms=3.0 model_free_ms=4.5 model_frees=2 model_freed_mb=1500.0",
    '[core] job aaaa1111bbbb device_memory {"counted": true, "samples": 6, "peak_mb": 100.0, "os": false, "timeline": []}',
    '[q6k] arena label="LTX 2.5 cross attention" inner=4096 refused asked_mb=1024.0 last_mb=64.0 halvings=4 alloc_ms=20.000 reserved_mb=0.0 error_code=3',
    "[core] job bbbb2222cccc exit kind=cancel flag_to_seen_ms=1.0 seen_to_returned_ms=120.0 flag_to_returned_ms=121.0 model_free_ms=100.0 model_frees=3 model_freed_mb=1500.0",
    '[core] job bbbb2222cccc device_memory {"counted": true, "samples": 6, "peak_mb": 100.0, "os": false, "timeline": []}',
    '[q6k] stage="cross attention" label="LTX 2.5 cross attention" inner=4096 entries=1 arenas=1 arena_cfg_mb=0 reserved_mb=64.0 placed_mb=10.0 slack_mb=54.0 planned_mb=0.0 '
    "cache_used_mb=10.0 budget_mb=18000.0 asks=1 halvings=0 alloc_ms=1.000",
    "",
])


def self_test() -> int:
    failures = 0

    def verdict(what: str, good: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good or not detail else f"  -- {detail}"))
        failures += 0 if good else 1

    rows, lines = summarize(SYNTHETIC)
    first, second, tail = (rows + [{}, {}, {}])[:3]
    verdict("three jobs come out of the log (two named by their lines, one for the stage line after the last of them), and the [q6k] lines are counted",
            len(rows) == 3 and lines == 7 and [r["job"] for r in rows] == ["aaaa1111bbbb", "bbbb2222cccc", "(after the last job)"], f"{len(rows)} rows, {lines} lines: {rows}")
    verdict("a job owns the arena lines written before its exit line: three arenas, one halving, 14.25 ms in the allocate calls, 2048 MB granted",
            first.get("arenas") == 3 and first.get("refused") == 0 and first.get("halvings") == 1 and first.get("alloc_ms") == 14.25 and first.get("got_mb") == 2048.0, str(first))
    verdict("its stage lines are summed over the stages (reserved 2048, placed 1980, slack 68), the configured arena is read off them, and the exit line's kind and figures ride along",
            first.get("reserved_mb") == 2048.0 and first.get("placed_mb") == 1980.0 and first.get("slack_mb") == 68.0 and first.get("arena_cfg_mb") == 1024.0
            and first.get("kind") == "completion" and first.get("model_free_ms") == 4.5 and first.get("model_frees") == 2.0 and first.get("unwind_ms") == 3.0
            and first.get("stages") == ["audio", "video"], str(first))
    verdict("a refused placement is counted apart from the arenas, adds its halvings and its time, and a cancel's unwind is its flag_to_returned_ms",
            second.get("arenas") == 0 and second.get("refused") == 1 and second.get("halvings") == 4 and second.get("alloc_ms") == 20.0 and second.get("kind") == "cancel"
            and second.get("unwind_ms") == 121.0 and second.get("reserved_mb") is None, str(second))
    verdict("a stage line after the last job's lines is kept, under a name that says it belongs to no job, and the baseline arm reads as arena_cfg_mb 0",
            tail.get("job") == "(after the last job)" and tail.get("stages") == ["cross attention"] and tail.get("arena_cfg_mb") == 0.0 and tail.get("kind") is None, str(tail))
    log_lines = SYNTHETIC.splitlines()
    refused_line = next((ln for ln in log_lines if " refused " in ln), "")
    arena_line = next((ln for ln in log_lines if ln.startswith("[q6k] arena ") and " refused " not in ln), "")
    kind, fields = classify(refused_line)
    verdict("a quoted value keeps its spaces and a bare word like 'refused' is what tells the two arena lines apart",
            kind == "refused" and fields.get("label") == "LTX 2.5 cross attention" and classify(arena_line)[0] == "arena"
            and classify("[core] job x exit kind=cancel") == (None, {}), f"{kind} {fields}")
    empty_rows, empty_lines = summarize("[core] core_ready\r\nnot a q6k line\r\n")
    verdict("a log with no [q6k] line has no rows and says so (the exit code is 1)", empty_rows == [] and empty_lines == 0, f"{empty_rows} {empty_lines}")
    again = summarize(SYNTHETIC.replace("alloc_ms=9.000", "alloc_ms=29.000"))[0]
    table = compare(["a", "b"], [rows, again])
    verdict("two sessions are compared job by job: the same log is +0 everywhere, a slower allocation shows as its difference",
            table[0] == "== b minus a, job by job in log order" and "arenas +0  alloc_ms +20.000" in table[1] and "arenas +0  alloc_ms +0.000" in table[2], "\n".join(table[:3]))
    rendered = render("synthetic", rows)
    verdict("the table has a header and a row per job, and says which arm the stage lines name", len(rendered) == 6 and "arena_cfg_mb 1024" in rendered[-1], "\n".join(rendered))
    print(f"self-test: {'all passed' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read the core's Q6_K arena lines (Z-299) out of one or more cell sessions' core_stderr.log and tabulate them.")
    ap.add_argument("sessions", nargs="*", type=Path, help="a session folder (Temp/gateway_session/<tag>) or a core_stderr.log, one per arm")
    ap.add_argument("--json", type=Path, help="also write every session's rows here")
    ap.add_argument("--self-test", action="store_true", help="run the reader on a synthetic log and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.sessions:
        ap.error("name a session folder or a core_stderr.log, or --self-test")
    names: list[str] = []
    tables: list[list[dict]] = []
    seen = 0
    for path in args.sessions:
        log = path / "core_stderr.log" if path.is_dir() else path
        if not log.is_file():
            print(f"no log at {log}")
            return 2
        rows, lines = summarize(log.read_text(encoding="utf-8", errors="replace"))
        names.append(str(path))
        tables.append(rows)
        seen += lines
        print("\n".join(render(str(path), rows)))
    if len(tables) > 1:
        print("\n".join(compare(names, tables)))
    if args.json:
        args.json.write_text(json.dumps([{"session": n, "jobs": t} for n, t in zip(names, tables)], indent=2), encoding="utf-8")
    if not seen:
        print("no [q6k] line in any log: the core was not started with ZETHUS_Q6K_ARENA_STATS=1, or it did not get to a placement")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
