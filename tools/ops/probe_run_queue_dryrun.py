"""Probe (Z-460): a `run_queue.py --dry-run` receipt cannot be taken for a window.

Before: `run()` counted every job of a dry run as done and ended on "every job finished", and `main()` always wrote the receipt into
`outputs/receipts/` beside the judged ones (two such files, 20261103-072353 and 073309 `_train_proof_w4.json`, read 29 of 29 jobs done with
nothing run). Now a dry run says `"dry_run": true`, counts the jobs it read as `jobs_walked` (never `jobs_done`), ends on the dry-run reason,
and its file goes under `Temp/proof/dryrun/` with `dryrun` in its name; a window's receipt says `"dry_run": false` and stays in
`outputs/receipts/`.

What this proves (CPU, nothing started; `main()` runs against a scratch root under this tree's `Temp/proof/`, never the real `outputs/`):
  A  `run(..., dry_run=True)` reads dry_run true, jobs_done 0, jobs_walked = the manifest's jobs, a stop reason that is not "every job finished"
  B  a window run on fakes reads dry_run false, jobs_done = the jobs, "every job finished", and no jobs_walked key
  C  `main(["--manifest", ..., "--dry-run"])` writes ONE file under <root>/Temp/proof/dryrun/, its body says dry_run true, and writes nothing
     under <root>/outputs/receipts/
  D  a window's receipt is written under <root>/outputs/receipts/ with dry_run false, even if the dict arrived saying true (the file and its
     folder cannot disagree)
  E  the real outputs/receipts folder of this tree has the same files before and after the probe
  F  mutants turn it red: the flag dropped (A, B), a dry run counted as done (A), the dry run's file sent to outputs/receipts (C), the
     directory chosen from the receipt's own flag instead of the run's (D)

Run with any Python 3.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_queue as R  # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    global failures
    if not quiet:
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


MANIFEST = {
    "manifest": "probe_dry",
    "stop_rules": {"judged_spill_mb_above": 0.0, "peak_dedicated_mb_above": 20876, "wall_budget_s_default": 60},
    "deadline_utc": None,
    "jobs": [{"id": "j1", "ticket": "Z-1", "request": {"model_id": "x"}, "budget_s": 60},
             {"id": "j2", "ticket": "Z-2", "request": {"model_id": "x"}, "budget_s": 60},
             {"id": "j3", "ticket": "Z-3", "request": {"model_id": "x"}, "budget_s": 60}],
}


def manifest():
    return json.loads(json.dumps(MANIFEST))


def explode(*_a, **_k):
    raise AssertionError("a seam was called during --dry-run")


def dry_receipt():
    return R.run(manifest(), start_stack=explode, take_lease=explode, submit=explode, poll=lambda _id: True,
                 state_of=lambda s: s, dry_run=True)


def live_receipt():
    sent = []

    def submit(request):
        sent.append(request)
        return f"job_{len(sent)}"

    return R.run(manifest(), start_stack=lambda m: None, take_lease=lambda a: None, submit=submit, poll=lambda _id: True,
                 state_of=lambda s: s, sleep=lambda _s: None, now=lambda: 1000.0)


def section_a(quiet=False) -> bool:
    r = dry_receipt()
    ok = check(r.get("dry_run") is True, "A. a dry run's receipt says dry_run true", str(r.get("dry_run")), quiet)
    ok &= check(r.get("jobs_done") == 0 and r.get("jobs_walked") == 3,
                "A. it counts the jobs it read as jobs_walked (3) and none as jobs_done", f"done {r.get('jobs_done')}, walked {r.get('jobs_walked')}", quiet)
    ok &= check(r.get("stop_reason") == R.DRY_RUN_STOP_REASON and r.get("stop_reason") != "every job finished",
                "A. it does not end on 'every job finished'", str(r.get("stop_reason"))[:70], quiet)
    return bool(ok)


def section_b(quiet=False) -> bool:
    r = live_receipt()
    ok = check(r.get("dry_run") is False, "B. a window's receipt says dry_run false", str(r.get("dry_run")), quiet)
    ok &= check(r.get("jobs_done") == 3 and r.get("stop_reason") == "every job finished" and "jobs_walked" not in r,
                "B. a window counts its jobs as done and ends on 'every job finished', with no jobs_walked", f"done {r.get('jobs_done')}", quiet)
    return bool(ok)


def run_main(scratch: Path, dry: bool) -> int:
    saved_root, saved_load = R.ROOT, R.load_manifest
    R.ROOT = scratch
    R.load_manifest = lambda _path: manifest()
    try:
        return R.main(["--manifest", "unused.json"] + (["--dry-run"] if dry else []))
    finally:
        R.ROOT, R.load_manifest = saved_root, saved_load


def files_under(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else []


def section_c(scratch: Path, quiet=False) -> bool:
    sink = scratch / "c"
    sink.mkdir(parents=True, exist_ok=True)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        run_main(sink, True)
    dry_files = files_under(sink / "Temp" / "proof" / "dryrun")
    real_files = files_under(sink / "outputs" / "receipts")
    ok = check(len(dry_files) == 1 and "dryrun" in dry_files[0].name, "C. a dry run writes ONE file under Temp/proof/dryrun/ with dryrun in its name",
               ", ".join(p.name for p in dry_files), quiet)
    body = json.loads(dry_files[0].read_text(encoding="utf-8")) if dry_files else {}
    ok &= check(body.get("dry_run") is True and body.get("jobs_done") == 0, "C. the file's own body says dry_run true and jobs_done 0", "", quiet)
    ok &= check(real_files == [], "C. a dry run writes nothing under outputs/receipts/", ", ".join(p.name for p in real_files), quiet)
    return bool(ok)


def section_d(scratch: Path, quiet=False) -> bool:
    sink = scratch / "d"
    sink.mkdir(parents=True, exist_ok=True)
    liar = live_receipt()
    liar["dry_run"] = True                              # a dict that arrives claiming to be a dry run
    path = R.write_receipt(liar, root=sink, dry_run=False, stamp="20261103-000000")
    body = json.loads(path.read_text(encoding="utf-8"))
    ok = check(path.parent == sink / "outputs" / "receipts" and path.name == "20261103-000000_train_probe_dry.json",
               "D. a window's receipt is written under outputs/receipts/ with its old name", str(path.relative_to(sink)), quiet)
    ok &= check(body.get("dry_run") is False, "D. the file says dry_run false whatever the dict said when it arrived", str(body.get("dry_run")), quiet)
    ok &= check(files_under(sink / "Temp" / "proof" / "dryrun") == [], "D. nothing of a window lands under Temp/proof/dryrun/", "", quiet)
    return bool(ok)


real_dir = ROOT / "outputs" / "receipts"
before = [p.name for p in files_under(real_dir)] if real_dir.is_dir() else []

scratch_parent = ROOT / "Temp" / "proof"
scratch_parent.mkdir(parents=True, exist_ok=True)
scratch = Path(tempfile.mkdtemp(prefix="z460_", dir=str(scratch_parent)))
try:
    print("== Z-460: a dry run's receipt cannot be taken for a window ==")
    section_a()
    section_b()
    section_c(scratch)
    section_d(scratch)

    # -- F ------------------------------------------------------------------------------------------------
    print("-- mutants: each must turn its section red --")
    real_window_receipt = R.window_receipt

    def flag_dropped(manifest_, state, stop_reason, yield_reason="", *, dry_run=False):
        out = real_window_receipt(manifest_, state, stop_reason, yield_reason, dry_run=dry_run)
        out.pop("dry_run", None)
        return out

    R.window_receipt = flag_dropped
    try:
        check(not section_a(quiet=True), "F. MUTANT [the dry_run flag dropped] turns A red")
        check(not section_b(quiet=True), "F. MUTANT [the dry_run flag dropped] turns B red")
    finally:
        R.window_receipt = real_window_receipt

    def counted_as_done(manifest_, state, stop_reason, yield_reason="", *, dry_run=False):
        state.jobs_done += state.jobs_walked
        return real_window_receipt(manifest_, state, stop_reason, yield_reason, dry_run=dry_run)

    R.window_receipt = counted_as_done
    try:
        check(not section_a(quiet=True), "F. MUTANT [a dry run counted as jobs_done] turns A red")
    finally:
        R.window_receipt = real_window_receipt

    real_path = R.receipt_path
    R.receipt_path = lambda root, dry_run, name, stamp: real_path(root, False, name, stamp)
    try:
        check(not section_c(scratch, quiet=True), "F. MUTANT [the dry run's file sent to outputs/receipts] turns C red")
    finally:
        R.receipt_path = real_path

    real_write = R.write_receipt

    def flag_from_dict(receipt, *, root, dry_run, stamp=None):
        return real_write(receipt, root=root, dry_run=bool(receipt.get("dry_run")), stamp=stamp)

    R.write_receipt = flag_from_dict
    try:
        check(not section_d(scratch, quiet=True), "F. MUTANT [the folder chosen from the receipt's own flag, not the run's] turns D red")
    finally:
        R.write_receipt = real_write
finally:
    shutil.rmtree(scratch, ignore_errors=True)
    if scratch_parent.is_dir() and not any(scratch_parent.iterdir()):
        scratch_parent.rmdir()

after = [p.name for p in files_under(real_dir)] if real_dir.is_dir() else []
check(before == after, "E. this tree's real outputs/receipts has the same files before and after the probe", f"{len(before)} -> {len(after)}")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
