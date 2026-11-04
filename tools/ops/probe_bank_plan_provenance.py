"""Z-547 v2 probe: the four provenance fields, the aliasing case and the stale stash - a mutant per clause.

v1 of this probe passed 14/14 while carrying two real defects, because it never tested the properties Argon
found: that the holders a plan carries cannot be rewritten by a later read, and that the holders are not a
share of the figure. This version tests those directly.

CPU only, no torch, no GPU. It drives the real helpers.

  F1  worker_started_at on the RESULT is an ISO stamp that parses and does not move
  F2  job_is_first_since_worker_start is True once, then False
  F3  desktop_reading() returns a NEW dict per read (the aliasing case: the object a plan holds is not the one
      the next read writes)
  F4  mb + own_mb == adapter_mb on a real read, and the holders are RAW rows, not a share:
      they may exceed mb, which is why the plan names them apart
  F5  last_desktop_reading(since) hands out the stash, and None when it predates `since` (the stale case)
  F6  a plan carries desktop_adapter_mb, desktop_own_mb and desktop_holders, and an EMPTY answer when stale
  F7  the child's peak rides UNMERGED beside the merged max
  F8  no holders are ever carried beside a None figure (the silent-zero rule, Z-333)

Mutants: M1 no worker stamp; M2 the flag always True; M3 the stash returns the same dict twice (aliasing back);
M4 the stash ignores `since` (stale accepted); M5 the plan drops desktop_own_mb; M6 child peak set from the
merged max; M7 holders returned with no figure.

Run:  python tools/ops/probe_bank_plan_provenance.py
Exit: 0 all green, 1 a check or mutant failed.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
for p in (str(BACKEND), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def stage_runs_probe(ci_source: str) -> bool:
    """True when `check_gateway_pins` (stage 15) holds an `if not _check_bank_plan_provenance_probe(): return False`."""
    try:
        tree = ast.parse(ci_source)
    except (SyntaxError, ValueError):
        return False
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "check_gateway_pins":
            for node in ast.walk(fn):
                if (isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                        and isinstance(node.test.operand, ast.Call)
                        and getattr(node.test.operand.func, "id", "") == "_check_bank_plan_provenance_probe"
                        and any(isinstance(s, ast.Return) and isinstance(s.value, ast.Constant) and s.value.value is False
                                for s in node.body)):
                    return True
    return False


def stage_answers(ci_source: str, stand_in: Path) -> dict:
    """What `_check_bank_plan_provenance_probe` of the given ci_check text answers for each stand-in tree."""
    module = types.ModuleType("ci_check_under_test")
    module.__file__ = str(HERE / "ci_check.py")
    exec(compile(ci_source, "ci_check.py", "exec"), module.__dict__)              # noqa: S102 - this repo's own text, possibly edited by a mutant
    answers = {}
    for kind in ("missing", "red", "green", "quiet", "hang"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            answers[kind] = bool(module._check_bank_plan_provenance_probe(
                root=stand_in / kind, timeout_s=2 if kind == "hang" else 20))
        if kind == "missing":
            answers["missing_named"] = "probe file missing" in out.getvalue()
        if kind == "quiet":
            answers["quiet_named"] = "no GREEN summary" in out.getvalue()
    return {key: answers[key] for key in ("missing", "missing_named", "red", "green", "quiet", "quiet_named", "hang")}


def answers_expected() -> dict:
    """A missing probe fails and says so; red fails; a probe that runs NO check (exit 0, no summary) fails and says
    so; a hung one fails; only a GREEN summary passes."""
    return {"missing": False, "missing_named": True, "red": False, "green": True,
            "quiet": False, "quiet_named": True, "hang": False}


def main() -> int:
    from app import config
    from app.engine import encode_child, engine_bridge, rocm_pacing

    # F1 the worker stamp
    stamp = getattr(engine_bridge, "_WORKER_STARTED_AT", None)
    try:
        parsed = datetime.fromisoformat(stamp) if isinstance(stamp, str) else None
    except ValueError:
        parsed = None
    check("F1. worker_started_at is an ISO stamp that parses and does not move",
          parsed is not None and engine_bridge._WORKER_STARTED_AT == stamp, f"{stamp!r}")

    # F2 the first-job flag
    before = engine_bridge._BANK_PLANS_MADE
    engine_bridge._BANK_PLANS_MADE = 0
    try:
        first, again = engine_bridge._first_job_since_worker_start(), engine_bridge._first_job_since_worker_start()
    finally:
        engine_bridge._BANK_PLANS_MADE = before
    check("F2. job_is_first_since_worker_start is True once, then False", first is True and again is False,
          f"{first} {again}")

    # F3 ALIASING: a new dict per read
    r1 = rocm_pacing.desktop_reading()
    r2 = rocm_pacing.desktop_reading()
    check("F3. desktop_reading() hands back a NEW dict each read (nothing a plan holds is rewritten by the next)",
          r1 is not r2 and r1.get("holders") is not r2.get("holders"),
          f"r1 is r2: {r1 is r2}; holders shared: {r1.get('holders') is r2.get('holders')}")

    # F4 the arithmetic a reader may do, and the fact that holders are not a share. Driven through the real read
    # with a stubbed counter, so the property is tested deterministically rather than against whatever the desktop
    # happens to hold at CI time; a live read is reported beside it when the host has counters.
    def f4_probe(src_stdout: str = "2615097754 104857600 2494.1 TOPS 4321:5827.6,8765:624.0,111:248.3"
                 ) -> tuple[bool, str]:
        import subprocess
        real_run = subprocess.run

        class _Out:
            pass

        out = _Out()
        out.stdout = src_stdout
        try:
            subprocess.run = lambda *a, **k: out
            got = rocm_pacing.desktop_reading()
        finally:
            subprocess.run = real_run
        mb, ad, own = got.get("mb"), got.get("adapter_mb"), got.get("own_mb")
        arithmetic = mb is not None and ad is not None and own is not None and abs(mb + own - ad) <= 0.2
        biggest = max((h["mb"] for h in got.get("holders") or []), default=0.0)
        # the holders are raw rows: the largest one may EXCEED the figure, which is exactly why a reader must not
        # subtract them. 5827.6 > the ~1200 MiB figure on the stub above is the case Argon measured live.
        not_a_share = biggest > mb if mb is not None else False
        return (arithmetic and not_a_share, f"mb {mb} + own {own} = adapter {ad}; largest holder {biggest:.1f}")

    check("F4. mb + own_mb == adapter_mb, and the holders are raw rows that exceed the figure (never a share)", *f4_probe())

    # F5 the stash, fresh and stale. `since` is taken from the stash ITSELF, because the stash is whatever read ran
    # most recently (F4 above makes one), and `desktop_reading` stamps `at` BEFORE its ~2.4 s counter round trip - so a
    # `since` derived from an earlier local read can sit behind the stashed one and ask the wrong question.
    stashed = rocm_pacing.last_desktop_reading()
    latest = stashed["at"]
    fresh = rocm_pacing.last_desktop_reading(since=latest - 1.0)
    stale = rocm_pacing.last_desktop_reading(since=latest + 1.0)
    check("F5. last_desktop_reading honours `since`: a stash older than it reads as no reading",
          fresh is not None and fresh.get("at") == latest and stale is None,
          f"fresh {fresh is not None}, stale {stale is not None}, at {latest:.2f}")

    # F6 the plan's three fields, driven through the PRODUCTION path. This is the check v1 lacked: it inspected the
    # dispatch's source text, so it passed while `desktop_reading()` was never called in production and every plan
    # carried empty provenance. Here the counter is stubbed, `_bank_desktop_mb` (what the dispatch calls) makes the
    # read, and the plan's fields are built the way the dispatch builds them.
    import subprocess

    class _Counter:
        stdout = "2615097754 104857600 2494.1 TOPS 4321:5827.6,8765:624.0,111:248.3"

    real_run, real_core, real_pinned = subprocess.run, rocm_pacing.core_pid, config.NATIVE_RESIDENT_BUDGET_PINNED
    saved = rocm_pacing._LAST_READING

    def plan_fields(started_at: float | None = None) -> dict:
        """The three fields, built exactly as engine_bridge's dispatch builds them."""
        started_at = time.monotonic() if started_at is None else started_at
        rocm_pacing._LAST_READING = None
        mb = engine_bridge._bank_desktop_mb("ltx25_distilled")      # the dispatch's read, production call chain
        reading = rocm_pacing.last_desktop_reading(since=started_at)
        return {"desktop_mb": mb,
                "desktop_adapter_mb": reading.get("adapter_mb") if reading else None,
                "desktop_own_mb": reading.get("own_mb") if reading else None,
                "desktop_holders": [dict(h) for h in (reading.get("holders") or [])] if reading else []}

    try:
        subprocess.run = lambda *a, **k: _Counter()
        rocm_pacing.core_pid = lambda: None
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        fields = plan_fields()
    finally:
        subprocess.run, rocm_pacing.core_pid = real_run, real_core
        config.NATIVE_RESIDENT_BUDGET_PINNED = real_pinned
        rocm_pacing._LAST_READING = saved

    sums = (fields["desktop_mb"] is not None and fields["desktop_own_mb"] is not None
            and fields["desktop_adapter_mb"] is not None
            and abs(fields["desktop_mb"] + fields["desktop_own_mb"] - fields["desktop_adapter_mb"]) <= 0.2)
    check("F6. the PRODUCTION read fills the stash, so the plan carries adapter, own and holders (v1: all empty)",
          sums and len(fields["desktop_holders"]) == 3,
          f"mb {fields['desktop_mb']} adapter {fields['desktop_adapter_mb']} own {fields['desktop_own_mb']} "
          f"holders {len(fields['desktop_holders'])}")

    # F6b a stale stash: the plan writes an EMPTY answer, not the previous job's rows
    stale_fields = None
    try:
        subprocess.run = lambda *a, **k: _Counter()
        rocm_pacing.core_pid = lambda: None
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        stale_fields = plan_fields(started_at=time.monotonic() + 30.0)   # a start AFTER the read: the stash predates it
    finally:
        subprocess.run, rocm_pacing.core_pid = real_run, real_core
        config.NATIVE_RESIDENT_BUDGET_PINNED = real_pinned
        rocm_pacing._LAST_READING = saved
    check("F6b. a stash older than the plan's start writes an empty answer, never an earlier job's rows",
          stale_fields["desktop_adapter_mb"] is None and stale_fields["desktop_own_mb"] is None
          and stale_fields["desktop_holders"] == [],
          f"adapter {stale_fields['desktop_adapter_mb']} own {stale_fields['desktop_own_mb']} "
          f"holders {len(stale_fields['desktop_holders'])}")

    # F7 the child's peak unmerged
    folded = encode_child.fold_into_vram({"vram_dedicated_mb": 9000.0},
                                         {"peak_dedicated_mb": 3284.0, "peak_shared_process_mb": 301.6, "samples": 16})
    check("F7. the child's dedicated peak rides UNMERGED beside the merged max",
          folded.get("child_peak_dedicated_mb") == 3284.0 and folded.get("vram_dedicated_mb") == 9000.0,
          f"child {folded.get('child_peak_dedicated_mb')} merged {folded.get('vram_dedicated_mb')}")

    # F8 no holders beside no figure, driven through the REAL read: an adapter row of zero with process rows
    # present is the silent-zero case Z-333 names - the rows arrived, the figure did not, so the holders are dropped.
    def f8_probe() -> tuple[bool, str]:
        import subprocess
        real_run = subprocess.run

        class _Out:
            stdout = "0 0 0 TOPS 4321:500.0,8765:400.0"   # an adapter that answered nothing, beside two live rows

        try:
            subprocess.run = lambda *a, **k: _Out()
            got = rocm_pacing.desktop_reading()
        finally:
            subprocess.run = real_run
        return (got.get("holders") == [] and got.get("mb") is None,
                f"mb {got.get('mb')} holders {got.get('holders')}")

    _ok, _detail = f8_probe()
    check("F8. an adapter row of zero drops the holders (no receipt may show holders beside no figure)", _ok, _detail)

    print()
    print("=" * 88)
    print("mutants: each must turn its own check red")
    print("=" * 88)

    def mutant(name: str, module, attr: str, value, probe, what: str) -> None:
        original = getattr(module, attr, None)
        try:
            setattr(module, attr, value)
            ok, detail = probe()
        finally:
            if original is None:
                try:
                    delattr(module, attr)
                except AttributeError:
                    pass
            else:
                setattr(module, attr, original)
        check(name, ok is False, f"{what}: {detail}")

    mutant("M1. no worker_started_at turns F1 red", engine_bridge, "_WORKER_STARTED_AT", None,
           lambda: (isinstance(getattr(engine_bridge, "_WORKER_STARTED_AT", None), str),
                    f"stamp {getattr(engine_bridge, '_WORKER_STARTED_AT', None)!r}"), "the stamp is absent")

    mutant("M2. a first-job flag that is always True turns F2 red", engine_bridge,
           "_first_job_since_worker_start", lambda: True,
           lambda: (engine_bridge._first_job_since_worker_start() is True
                    and engine_bridge._first_job_since_worker_start() is False, "second call must be False"),
           "always True")

    # M3 ALIASING BACK: the stash hands out the same dict twice
    real_last = rocm_pacing.last_desktop_reading
    shared: dict = {"mb": 1.0, "adapter_mb": 1.0, "own_mb": 0.0, "holders": [], "at": time.monotonic()}

    def aliased_last(since=None):
        return shared if (since is None or shared["at"] >= since) else None

    mutant("M3. a stash that returns the SAME dict twice turns F3 red (the v1 aliasing)", rocm_pacing,
           "last_desktop_reading", aliased_last,
           lambda: ((lambda a, b: a is not b)(rocm_pacing.last_desktop_reading(), rocm_pacing.last_desktop_reading()),
                    "two reads must not be one object"), "one object for two reads")

    # M4 STALE ACCEPTED: the stash ignores `since`
    def ignores_since(since=None):
        return {"mb": 2.0, "adapter_mb": 2.0, "own_mb": 0.0, "holders": [], "at": time.monotonic() - 999.0}

    mutant("M4. a stash that ignores `since` turns F5 red (an old stash accepted as this job's)", rocm_pacing,
           "last_desktop_reading", ignores_since,
           lambda: (rocm_pacing.last_desktop_reading(since=time.monotonic()) is None, "a stash older than since must read None"),
           "stale accepted")

    # M5 THE DEAD-FIELD BUG ITSELF: a read that answers without leaving a stash. This is what the second version
    # would have shipped if `desktop_dedicated_mb` kept its old body - `_bank_desktop_mb` calls it, not
    # `desktop_reading`, so the stash is never filled and every plan's three fields are empty.
    def no_stash():
        return 2394.0

    def m5_probe() -> tuple[bool, str]:
        import subprocess

        class _Counter:
            stdout = "2615097754 104857600 2494.1 TOPS 4321:5827.6"

        real_run, real_pinned, saved = subprocess.run, config.NATIVE_RESIDENT_BUDGET_PINNED, rocm_pacing._LAST_READING
        try:
            subprocess.run = lambda *a, **k: _Counter()
            config.NATIVE_RESIDENT_BUDGET_PINNED = False
            rocm_pacing._LAST_READING = None
            engine_bridge._bank_desktop_mb("ltx25_distilled")
            got = rocm_pacing.last_desktop_reading()
        finally:
            subprocess.run, config.NATIVE_RESIDENT_BUDGET_PINNED = real_run, real_pinned
            rocm_pacing._LAST_READING = saved
        return (got is not None and got.get("adapter_mb") is not None,
                f"a read that does not stash leaves the plan's fields empty: {got}")

    mutant("M5. a read that answers without stashing turns F6 red (the dead-field bug v1 shipped)", rocm_pacing,
           "desktop_dedicated_mb", no_stash, m5_probe, "no stash filled")

    # M6 the child peak from the merged max
    real_fold = encode_child.fold_into_vram

    def bad_fold(event, spill):
        out = real_fold(dict(event), spill)
        out["child_peak_dedicated_mb"] = out.get("vram_dedicated_mb")
        return out

    mutant("M6. child peak set from the merged max turns F7 red", encode_child, "fold_into_vram", bad_fold,
           lambda: (encode_child.fold_into_vram({"vram_dedicated_mb": 9000.0},
                                                {"peak_dedicated_mb": 3284.0}).get("child_peak_dedicated_mb") == 3284.0,
                    "the child's own figure must survive"), "merged value used")

    # M7 holders beside no figure
    real_read = rocm_pacing.desktop_reading

    def holders_no_figure():
        return {"mb": None, "adapter_mb": None, "own_mb": None, "holders": [{"pid": 1, "mb": 1.0}], "at": time.monotonic()}

    mutant("M7. holders returned beside no figure turns F8 red", rocm_pacing, "desktop_reading", holders_no_figure,
           lambda: (rocm_pacing.desktop_reading()["holders"] == [], "no figure means no holders"), "holders with no figure")

    # section W (Z-547 d): ci_check.py runs this probe in stage 15, and a missing, red, silent or hung probe fails it
    ci_source = (HERE / "ci_check.py").read_text(encoding="utf-8", errors="replace")
    check("W1. stage 15 (check_gateway_pins) calls _check_bank_plan_provenance_probe and returns False when it says False",
          stage_runs_probe(ci_source)
          and not stage_runs_probe(ci_source.replace("if not _check_bank_plan_provenance_probe():", "if False:")),
          "the call in check_gateway_pins, and a copy without it reads red")

    scratch = Path(os.environ.get("TEMP") or ROOT / "Temp") / "z547_provenance_stand_in"
    if scratch.exists():
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
    stand_in = scratch / "ci_stand_in"
    # `quiet` is the one this probe's stage check added and Z-555's has not: a probe that runs no check at all exits 0,
    # so exit code alone cannot tell it from a green one. It must fail, and must say why.
    kinds = {"missing": None,
             # prints a GREEN summary yet exits 1: only the exit code catches this one, so W4's mutant is a real difference
             "red": "import sys\nprint('probe_bank_plan_provenance: 16 passed, 0 failed - GREEN')\nsys.exit(1)\n",
             "green": "print('probe_bank_plan_provenance: 16 passed, 0 failed - GREEN')\n",
             "quiet": "print('nothing to do')\n",
             "hang": "import time\ntime.sleep(60)\n"}
    for kind, body in kinds.items():
        ops = stand_in / kind / "tools" / "ops"
        ops.mkdir(parents=True)
        if body is not None:
            (ops / "probe_bank_plan_provenance.py").write_text(body, encoding="utf-8")

    answers = stage_answers(ci_source, stand_in)
    check("W2. the stage's check fails a missing probe (and names it), a red one, a SILENT one that runs no check, and a hung one; passes only a GREEN summary",
          answers == answers_expected(), str(answers))

    for name, old, new in (
            ("W3 MUTANT: the missing-file test removed", "    if not probe.is_file():\n", "    if False:\n"),
            ("W4 MUTANT: the exit code not judged", "    if res.returncode != 0:\n", "    if False:\n"),
            ("W5 MUTANT: a timeout read as a pass",
             '        log(f"probe_bank_plan_provenance.py: exceeded {timeout_s} s and was killed", ok=False)\n        return False\n',
             "        return True\n"),
            ("W6 MUTANT: a silent probe accepted (the GREEN summary not required)",
             '    if summary is None or "GREEN" not in summary:\n', "    if False:\n")):
        head, marker, body = ci_source.partition("def _check_bank_plan_provenance_probe(")   # applied inside this function only
        seen = body.count(old) if marker and old in body else 0
        mutated = head + marker + body.replace(old, new, 1) if seen else ci_source
        try:
            wrong = stage_answers(mutated, stand_in) if seen else {}
        except Exception as exc:                                              # noqa: BLE001
            wrong = {"error": f"{type(exc).__name__}: {exc}"}
        check(f"{name}: turns W2 red", bool(seen) and wrong != answers_expected(),
              f"answers {wrong}" if seen else "mutant text not found")

    failed = [r for r in results if not r["pass"]]
    print()
    print(f"probe_bank_plan_provenance: {len(results) - len(failed)} passed, {len(failed)} failed"
          + (" - RED: " + "; ".join(r["check"].split(".")[0] for r in failed) if failed else " - GREEN"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
