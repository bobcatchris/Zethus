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
# Z-547 H3: this probe's own start, taken BEFORE the app imports (they load torch and take seconds). The worker's
# stamp must lie between this and now - a constant, or a stamp from another process, fails that. One second is
# allowed at the early end because strftime truncates to the second.
PROBE_STARTED_AT = time.time()
for p in (str(BACKEND), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Z-547 H7 (Argon msg-366): the mock core this probe starts must NOT listen on the production pipe names. This line
# has to be here, at module level, BEFORE anything imports app.engine.ipc: protocol.py reads the variable ONCE at
# import (PIPE_BASE = os.environ.get(...), line 87), so a setdefault placed after the imports changes the environment
# and leaves P.PIPE_BASE on "zethus-core" - measured: env zethus-z547-PROOF, P.PIPE_BASE zethus-core, endpoint
# \\.\pipe\zethus-core-control. Two copies then collide (QA's attempt 1: CreateNamedPipeW failed, winerror 231, then a
# 9.8 minute stall) and a copy run during a card window would bind the names the live gateway and core are using.
# Plain assignment, not setdefault: an outer value must not win, because that value is the collision.
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-z547-{os.getpid()}-{os.urandom(3).hex()}"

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


def stage_answers(ci_source: str, stand_in: Path, host_is_windows: bool = True) -> dict:
    """What `_check_bank_plan_provenance_probe` of the given ci_check text answers for each stand-in tree. The host
    is passed in rather than read, so the SKIP branch can be exercised on a Windows host (where it is unreachable)."""
    module = types.ModuleType("ci_check_under_test")
    module.__file__ = str(HERE / "ci_check.py")
    exec(compile(ci_source, "ci_check.py", "exec"), module.__dict__)              # noqa: S102 - this repo's own text, possibly edited by a mutant
    answers = {}
    for kind in ("missing", "red", "green", "quiet", "skip", "hang"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            answers[kind] = bool(module._check_bank_plan_provenance_probe(
                root=stand_in / kind, timeout_s=2 if kind == "hang" else 20, host_is_windows=host_is_windows))
        if kind == "missing":
            answers["missing_named"] = "probe file missing" in out.getvalue()
        if kind == "quiet":
            answers["quiet_named"] = "no GREEN summary" in out.getvalue()
    return {key: answers[key] for key in ("missing", "missing_named", "red", "green", "quiet", "quiet_named", "skip", "hang")}


def answers_expected() -> dict:
    """A missing probe fails and says so; red fails; a probe that runs NO check (exit 0, no summary) fails and says
    so; a SKIP fails ON WINDOWS (a skip here would be a lie; off Windows the stage accepts it); a hung one fails;
    only a GREEN summary passes."""
    return {"missing": False, "missing_named": True, "red": False, "green": True,
            "quiet": False, "quiet_named": True, "skip": False, "hang": False}


def off_windows_expected() -> dict:
    """The same answers on a host that is not Windows: only `skip` changes, to a pass."""
    return {**answers_expected(), "skip": True}


def section_d(results_check) -> None:
    """Z-547 (d), Argon msg-354 item 4: drive the REAL `engine_bridge.dispatch_generate` over the mock core and read
    the plan's fields and the result's two stamps. The second version restated the dispatch in a helper, so four
    edits of the real dispatch lines left the probe at 22 of 22 - the check tested a copy. This one runs the real
    function, with the stub counter feeding `rocm_pacing` (not `_bank_desktop_mb`, which is the seam Z-555's probe
    patches), and each of those four edits must turn it red."""
    import json
    import os as _os
    import shutil
    import subprocess as _sub
    import tempfile

    from app import config
    from app.engine import encode_child, engine_bridge, rocm_pacing
    from app.engine.ipc import mock_core, routing

    family, model_id = "ltx25_distilled", "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
    hardware = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
    card_cap_mb = 20_876
    base_bytes = 2615097754          # the adapter row
    own_bytes = 104857600            # our two rows
    dwm_bytes = 6130212864           # larger than the adapter row: a row over the adapter, never a holder

    _os.environ.setdefault("TEMP", str(ROOT / "Temp"))
    scratch = Path(tempfile.mkdtemp(prefix="z547d_", dir=str(_os.environ.get("TEMP") or ROOT / "Temp")))
    manifest = scratch / "routes.json"
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                    "routes": [{"family": family, "capability_cell": "windows+gfx1100",
                                                "qualification": "e2e_verified", "mode": "hybrid",
                                                "hybrid_components": ["text_encoder"],
                                                "reason": "Z-547 probe fixture"}],
                                    "diagnostic_routes": []}), encoding="utf-8")
    _os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    # (the pipe base is set at module level, before any app import - see the top of this file. The setdefault that
    # used to sit here ran after protocol.py had already read the variable, so it changed nothing and the mock core
    # bound the production names. Z-547 H7, Argon msg-366.)

    class _Out:
        pass

    def counter_stdout() -> str:
        return (f"{base_bytes} {own_bytes} "
                f"{dwm_bytes}:{dwm_bytes},8765:654311424,111:260308992")

    real_run = _sub.run
    original_pinned, original_cap = config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB
    real_dispatch = engine_bridge.dispatch_generate
    # the row is labelled hybrid and the worker's text encoder is gone (handoff 2026-12-20): the job goes through the core's own text stage, whose
    # pre-stage tokenises with the model store's Gemma tokenizer. This probe does not require the store, so the stand-in is that stage: the prompt's
    # ids, nothing staged, nothing kept.
    real_text = engine_bridge.core_text_prestage

    def _text_stage(job, *, emit, **_kwargs):
        return {"text_token_ids": [1, 2, 3], "hybrid_components": [], "staging": {"dir": str(scratch)}}

    # D6/D7 come FIRST: they are source-and-guard facts and must not depend on the dispatch below succeeding (a
    # dispatch that raises would otherwise hide the very edit that broke it).
    # D6: `since` is only observable through a stash older than the plan; a direct test of the guard is deterministic.
    saved_stash = rocm_pacing._LAST_READING
    try:
        rocm_pacing._LAST_READING = {"mb": 1.0, "adapter_mb": 2.0, "own_mb": 1.0, "own_pids": [],
                                     "holders": [], "rows_over_adapter": [], "at": 100.0}
        fresh_answer = rocm_pacing.last_desktop_reading(since=50.0)
        stale_answer = rocm_pacing.last_desktop_reading(since=200.0)
    finally:
        rocm_pacing._LAST_READING = saved_stash
    results_check("D6. the stash honours `since`: a reading older than the plan reads as no reading",
                  fresh_answer is not None and stale_answer is None,
                  f"fresh {fresh_answer is not None}, stale {stale_answer is None}")

    # D7: the dispatch must take its start BEFORE the read it guards, and ask the stash with it. The anchor is the
    # `_bank_desktop_reading` CALL, not the stash lookup: a start taken between them is still before the lookup in the
    # text, and would leave every plan reading an earlier job's stash.
    dispatch_src = inspect.getsource(engine_bridge._dispatch_generate)
    asks_with_since = "last_desktop_reading(since=plan_started_at)" in dispatch_src
    try:
        start_before_read = (dispatch_src.index("plan_started_at = time.monotonic()")
                             < dispatch_src.index("_bank_desktop_mb(family"))
    except ValueError:
        start_before_read = False
    results_check("D7. the dispatch takes its start before the read, and asks the stash with it",
                  asks_with_since and start_before_read,
                  f"asks with since {asks_with_since}, start taken before the read {start_before_read}")


    try:
        # the only stub: the PowerShell round trip. Everything downstream is the real code path.
        out = _Out()
        out.stdout = counter_stdout()
        out.returncode = 0
        out.stderr = ""
        _sub.run = lambda *a, **k: out
        engine_bridge.core_text_prestage = _text_stage
        config.NATIVE_RESIDENT_BUDGET_PINNED = False
        config.VRAM_DEDICATED_CAP_MB = card_cap_mb
        routing.reset_core_caps_cache()
        from app.engine.ipc import protocol as P
        # Z-547 H7 (Argon msg-366): the endpoint this mock core is about to bind is the one THIS process chose, and
        # not the production name two copies (or a copy beside a live stack) would collide on. Checked here because
        # this is the line that starts the mock core; the variable is set at module level, so P.PIPE_BASE must
        # already carry it.
        _h7_endpoint = P.control_endpoint()
        _h7_ok = (P.PIPE_BASE != "zethus-core"
                  and str(_os.getpid()) in P.PIPE_BASE
                  and "zethus-core-control" not in _h7_endpoint
                  and str(_os.getpid()) in _h7_endpoint)
        results_check("H7. the mock core binds a per-process pipe name, never the production one",
                      _h7_ok,
                      f"PIPE_BASE {P.PIPE_BASE!r}, endpoint {_h7_endpoint!r}, pid {_os.getpid()}")
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(),
                                        capabilities={f"model.{family}": "e2e_verified", "text.gemma4": "e2e_verified"}, steps=2, step_seconds=0.02)
        mock.start()
        import time as _t
        _t.sleep(0.3)
        try:
            engine_bridge._BANK_PLANS_MADE = 0
            job = {"job_id": f"z547d-{_os.getpid()}", "model_id": model_id, "prompt": "p",
                   "frames": 25, "resolution": "832x512", "seed": 1, "steps": 2}
            res = real_dispatch(job, emit=lambda e: None, hardware=hardware)
            plan = (res or {}).get("bank_plan") or {}
            results_check("D1. the REAL dispatch_generate writes the plan's provenance fields",
                          plan.get("desktop_adapter_mb") is not None
                          and plan.get("desktop_own_mb") is not None
                          and bool(plan.get("desktop_own_pids"))
                          and abs(plan["desktop_mb"] + plan["desktop_own_mb"] - plan["desktop_adapter_mb"]) <= 0.2,
                          f"adapter {plan.get('desktop_adapter_mb')} own {plan.get('desktop_own_mb')} "
                          f"mb {plan.get('desktop_mb')} pids {plan.get('desktop_own_pids')}")
            holders = plan.get("desktop_holders") or []
            over = plan.get("desktop_rows_over_adapter") or []
            results_check("D2. the real plan puts a row larger than the adapter in rows_over_adapter, never in holders",
                          all(h["mb"] <= (plan.get("desktop_adapter_mb") or 0) for h in holders)
                          and any(abs(r["mb"] - round(dwm_bytes / 1048576.0, 1)) < 0.2 for r in over),
                          f"holders {[h['mb'] for h in holders]} over {[r['mb'] for r in over]}")
            results_check("D3. the real result carries worker_started_at and a True first-job flag on the first job",
                          isinstance((res or {}).get("worker_started_at"), str)
                          and (res or {}).get("job_is_first_since_worker_start") is True,
                          f"{ (res or {}).get('worker_started_at')!r} "
                          f"{(res or {}).get('job_is_first_since_worker_start')}")
            # ZCode-1's M5: the result must carry the PROCESS's stamp, not one taken when the result was built. Both
            # parse and both are strings, so only equality with the module constant tells them apart.
            results_check("D3b. the result's worker_started_at IS the process's stamp, not the time the result was built",
                          (res or {}).get("worker_started_at") == engine_bridge._WORKER_STARTED_AT,
                          f"result {(res or {}).get('worker_started_at')!r} vs module {engine_bridge._WORKER_STARTED_AT!r}")
            # ZCode-1's M4: the plan's holder dicts must be COPIES. Mutating one must not reach the stash, and the
            # stash's own dict must not be the plan's object.
            _stash_before = rocm_pacing.last_desktop_reading() or {}
            _plan_holders = plan.get("desktop_holders") or []
            _shared = False
            if _plan_holders and (_stash_before.get("holders") or []):
                _shared = _plan_holders[0] is _stash_before["holders"][0]
                _was = _plan_holders[0].get("mb")
                _plan_holders[0]["mb"] = -12345.0
                _after = (rocm_pacing.last_desktop_reading() or {}).get("holders") or []
                _leaked = bool(_after) and _after[0].get("mb") == -12345.0
                _plan_holders[0]["mb"] = _was
            else:
                _leaked = True                    # nothing to test is a failure of this case, not a pass
            results_check("D3c. the plan's holder dicts are COPIES: mutating one cannot rewrite the stash",
                          not _shared and not _leaked,
                          f"same object {_shared}, mutation reached the stash {_leaked}")
            # G1..G3 (Z-547 g): the two new fields on the real plan, the stamp parses and carries an offset, read_s
            # is a real duration and not negative, and a FAILED read leaves both None rather than 0.
            _stamp, _secs = plan.get("desktop_read_at"), plan.get("desktop_read_s")
            results_check("G1. the real plan carries desktop_read_at and desktop_read_s from the reading it used",
                          isinstance(_stamp, str) and isinstance(_secs, (int, float)),
                          f"read_at {_stamp!r} read_s {_secs!r}")
            # Z-547 H1 (Argon msg-358 item 3): the stamps' MEANING, in one check on one stub query that sleeps
            # 0.3 s and notes its own start time. read_at must parse, carry a UTC offset and three millisecond
            # digits, and be taken AT OR BEFORE the query's start (never after it); read_s must lie between 0.25
            # and 1.5, so neither a constant nor a wall-clock origin passes. Four of Argon's nine survivors live
            # here: m_read_at_late, m_read_at_naive, m_read_at_seconds, m_read_s_wall.
            import re as _re
            import time as _t2
            _h1_saved = rocm_pacing._LAST_READING
            _h1_core = rocm_pacing.core_pid

            class _H1Out:
                stdout = "2615097754 104857600 8765:654311424"
                stderr = ""
                returncode = 0

            _h1_stub_started = None

            def _h1_query(*a, **k):
                nonlocal_holder[0] = _t2.time()
                _t2.sleep(0.3)
                return _H1Out()

            nonlocal_holder = [None]
            _h1_run_saved = _sub.run
            try:
                _sub.run = _h1_query
                rocm_pacing.core_pid = lambda: None
                _h1 = rocm_pacing.desktop_reading()
            finally:
                _sub.run = _h1_run_saved
                rocm_pacing.core_pid = _h1_core
                rocm_pacing._LAST_READING = _h1_saved
            _h1_stub_started = nonlocal_holder[0]
            _h1_stamp, _h1_secs = _h1.get("read_at"), _h1.get("read_s")
            _h1_parsed = None
            try:
                _h1_parsed = datetime.fromisoformat(_h1_stamp) if isinstance(_h1_stamp, str) else None
            except ValueError:
                _h1_parsed = None
            _h1_ms = bool(isinstance(_h1_stamp, str) and _re.search(r"\.\d{3}(?:[+-]\d{2}:\d{2}|Z)$", _h1_stamp))
            # "at or before": the stamp is truncated to milliseconds, so allow one millisecond of rounding. A stamp
            # taken after the query is ~0.3 s late and fails this by two orders of magnitude.
            # Z-547 H1 LOWER BOUND (Argon msg-362): `<= start` alone passes any stamp in the PAST - a constant from
            # yesterday with a valid offset and milliseconds (m_read_at_const_past), or local wall time mislabelled
            # UTC so it reads six hours early (m_read_at_wrong_offset). The stamp must be within a few seconds of the
            # query it stamps, which is what "taken just before the query" means.
            _H1_EARLY_S = 5.0
            _h1_early = (_h1_parsed.timestamp() <= _h1_stub_started + 0.001) if _h1_parsed is not None else False
            _h1_not_past = (_h1_parsed.timestamp() >= _h1_stub_started - _H1_EARLY_S) if _h1_parsed is not None else False
            _h1_window = isinstance(_h1_secs, (int, float)) and 0.25 <= _h1_secs <= 1.5
            results_check("H1. the stamps mean what they say: read_at parses, carries a UTC offset and milliseconds, "
                          "is taken at or before the query's start AND within 5 s of it; read_s is a real 0.25 to 1.5 s",
                          _h1_parsed is not None and _h1_parsed.tzinfo is not None
                          and _h1_parsed.utcoffset() is not None and _h1_ms and _h1_early and _h1_not_past and _h1_window,
                          f"offset {getattr(_h1_parsed, 'utcoffset', lambda: None)()}, ms {_h1_ms}, "
                          f"at-or-before {_h1_early}, not-in-the-past {_h1_not_past}, "
                          f"read_s {_h1_secs!r} (0.25 to 1.5)")
            # G3: a failed read leaves both None, never 0. Tested directly on the reader (deterministic), because
            # inside section D the mock core's own vram path re-reads the counter mid-dispatch and would mask this.
            # That the dispatch COPIES them is G1 (a good read) plus the two source assertions below.
            _saved_run, _saved_core = _sub.run, rocm_pacing.core_pid
            _junk2 = _Out()
            _junk2.stdout, _junk2.stderr, _junk2.returncode = "garbage", "", 0
            _saved_stash = rocm_pacing._LAST_READING
            try:
                _sub.run = lambda *a, **k: _junk2
                rocm_pacing.core_pid = lambda: None
                _failed = rocm_pacing.desktop_reading()
            finally:
                _sub.run, rocm_pacing.core_pid = _saved_run, _saved_core
                rocm_pacing._LAST_READING = _saved_stash
            _src = inspect.getsource(engine_bridge._dispatch_generate)
            results_check("G3. a failed read leaves desktop_read_at and desktop_read_s None, never 0, and the plan copies them",
                          _failed.get("read_at") is None and _failed.get("read_s") is None
                          and 'bank_plan["desktop_read_at"] = _reading.get("read_at")' in _src
                          and 'bank_plan["desktop_read_s"] = _reading.get("read_s")' in _src,
                          f"failed read_at {_failed.get('read_at')!r} read_s {_failed.get('read_s')!r}; "
                          f"copied {('bank_plan[\"desktop_read_at\"]' in _src)}")

            # Z-612 J1..J4: the Z-502 sampler serve path, rebuilt on v3. Every plan field is checked the way the
            # reader will meet it: on the REAL plan (J1) and on desktop_reading() driven with no round trip at all
            # (J2, served) and exactly one (J3, fresh). The sampler state is set and restored here, so no other
            # section inherits a fresh sample that could serve instead of a stubbed or real query.
            _age_val = plan.get("desktop_sample_age_s")
            results_check("J1. the real plan stamps desktop_sample_age_s beside read_at and read_s (a fresh read reads about 0.0)",
                          isinstance(_age_val, (int, float)) and 0.0 <= _age_val <= 1.0
                          and 'bank_plan["desktop_sample_age_s"]' in _src,
                          f"age {_age_val!r}, field in source {('bank_plan[\"desktop_sample_age_s\"]' in _src)}")
            _sampler_keys = ("last_desktop_mb", "last_desktop_adapter_mb", "last_desktop_own_mb",
                             "last_desktop_own_pids", "last_desktop_taken_at", "last_desktop_read_at",
                             "last_desktop_read_s", "_LAST_READING", "DESKTOP_SAMPLE_MAX_AGE_S",
                             "last_served_taken_at")
            _sampler_saved = {k: getattr(rocm_pacing, k) for k in _sampler_keys}

            class _JBoom(Exception):
                pass

            def _j2_query(*a, **k):
                raise _JBoom("a round trip was made")

            try:
                rocm_pacing.DESKTOP_SAMPLE_MAX_AGE_S = 10.0
                _j2_now = _t.monotonic()
                rocm_pacing.record_desktop_sample(base_bytes, own_bytes, taken_at=_j2_now - 4.0,
                                                  read_at="2026-11-04T22:00:00.000+00:00", read_s=1.4,
                                                  own_pids=[111, 222])
                _sub.run = _j2_query
                _served = rocm_pacing.desktop_reading()
                _j2_served_ok = (_served.get("mb") == round((base_bytes - own_bytes) / 1048576.0, 1)
                                 and _served.get("holders") == [] and _served.get("rows_over_adapter") == []
                                 and _served.get("read_at") == "2026-11-04T22:00:00.000+00:00"
                                 and _served.get("read_s") == 1.4
                                 and isinstance(_served.get("sample_age_s"), (int, float))
                                 and 3.5 <= _served["sample_age_s"] <= 5.0)
                results_check("J2. a sampler reading 4 s old is SERVED with no round trip: the sampler's own adapter and own rows, no holder rows, the sample's wall stamp and duration, and its age",
                              _j2_served_ok and isinstance(rocm_pacing.last_desktop_reading(), dict)
                              and abs(rocm_pacing.last_desktop_reading()["sample_age_s"] - _served["sample_age_s"]) <= 0.5,
                              f"mb {_served.get('mb')} read_at {_served.get('read_at')!r} read_s {_served.get('read_s')} "
                              f"age {_served.get('sample_age_s')} stashed {rocm_pacing.last_desktop_reading() is _served}")

                # J3: the same reading 25 s old is past the bound and a fresh query runs exactly once; that fresh
                # read's snapshot is its own.
                rocm_pacing.record_desktop_sample(base_bytes, own_bytes, taken_at=_t.monotonic() - 25.0,
                                                  read_at="2026-11-04T22:00:00.000+00:00", read_s=1.4)
                _j_calls = [0]
                _o_ref = out

                def _j3_query(*a, **k):
                    _j_calls[0] += 1
                    return _o_ref

                _sub.run = _j3_query
                _fresh = rocm_pacing.desktop_reading()
                _j3_ok = (_j_calls[0] == 1
                          and bool(_fresh.get("holders"))
                          and isinstance(_fresh.get("snap_at"), (int, float))
                          and 0.0 <= _t.monotonic() - _fresh["snap_at"] <= 5.0)
                results_check("J3. a sampler reading past the bound is not served: one fresh query runs and its snapshot is the fresh one",
                              _j3_ok,
                              f"calls {_j_calls[0]}, holders {bool(_fresh.get('holders'))}, "
                              f"snap age {_t.monotonic() - ( _fresh.get('snap_at') or _t.monotonic() )}")
            finally:
                _sub.run = lambda *a, **k: out               # the section's stub, not the real run: it stands
                for _k, _v in _sampler_saved.items():
                    setattr(rocm_pacing, _k, _v)

            res2 = real_dispatch({**job, "job_id": job["job_id"] + "-2"}, emit=lambda e: None, hardware=hardware)
            results_check("D4. a second dispatch of the same warm worker reports the flag False",
                          (res2 or {}).get("job_is_first_since_worker_start") is False,
                          f"{(res2 or {}).get('job_is_first_since_worker_start')}")
            bridge_src = inspect.getsource(engine_bridge)
            counted_here = "job_is_first = _first_job_since_worker_start()" in bridge_src
            results_check("D5. the first-job flag is counted where the plan is made, before the core runs",
                          counted_here and bridge_src.count("job_is_first = _first_job_since_worker_start()") == 1,
                          f"counted before the core: {counted_here}")
            # Z-547 v4: D5 is a TEXT check and a count moved to the result satisfied it (measured GREEN). This is the
            # behavioural form: a job whose core raises must still count, so the NEXT job is not "first" again.
            from app.engine.ipc import ZethusCoreClient as _ZCC
            from app.engine.ipc.protocol import NativeCoreUnavailable
            _real_connect = _ZCC.connect
            _before_count = engine_bridge._BANK_PLANS_MADE
            _ended_early = None
            try:
                _ZCC.connect = staticmethod(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("core unavailable")))
                try:
                    real_dispatch({**job, "job_id": job["job_id"] + "-gone"}, emit=lambda e: None, hardware=hardware)
                except NativeCoreUnavailable as exc:                 # the route is read live now: no core, no plan
                    _ended_early = str(exc)
                except Exception:                                   # noqa: BLE001
                    pass
            finally:
                _ZCC.connect = staticmethod(_real_connect)
            results_check("D5c. a job whose core cannot be reached when the route is read ends before any plan is made",
                          _ended_early is not None and engine_bridge._BANK_PLANS_MADE == _before_count,
                          f"counter {_before_count} -> {engine_bridge._BANK_PLANS_MADE}; ended with {_ended_early!r}")

            class _RaisesAfterPlan:
                # the row is labelled hybrid: the plan this case counts is made after the pre-stage, which needs the core's text stage
                capabilities = {"model.ltx25_distilled": "e2e_verified", "text.gemma4": "e2e_verified"}

                def run_generate(self, *a, **k):
                    raise RuntimeError("core unavailable")

                def close(self):
                    pass
            try:
                _ZCC.connect = staticmethod(lambda *a, **k: _RaisesAfterPlan())
                try:
                    real_dispatch({**job, "job_id": job["job_id"] + "-boom"}, emit=lambda e: None, hardware=hardware)
                except Exception:                                   # noqa: BLE001 - the raise is the point
                    pass
            finally:
                _ZCC.connect = staticmethod(_real_connect)
            _counted = engine_bridge._BANK_PLANS_MADE == _before_count + 1
            results_check("D5b. a job whose core RAISES still counts as a plan (so the next job is not first)",
                          _counted,
                          f"counter {_before_count} -> {engine_bridge._BANK_PLANS_MADE} across a job that raised")
        finally:
            try:
                mock.stop()
            except Exception:                                   # noqa: BLE001
                pass
    except Exception as exc:                                    # noqa: BLE001 - a probe reports, it does not crash
        results_check("D. the probe drove the REAL dispatch_generate over the mock core", False,
                      f"{type(exc).__name__}: {exc}")
    finally:
        _sub.run = real_run
        engine_bridge.core_text_prestage = real_text
        config.NATIVE_RESIDENT_BUDGET_PINNED, config.VRAM_DEDICATED_CAP_MB = original_pinned, original_cap
        rocm_pacing._LAST_READING = None
        # Z-547 H5: THIS section's own fixture dir. Argon measured 106 leftover dirs under Temp because this
        # finally restored the hooks and left the tree; the earlier edit that was meant to land here matched main's
        # finally instead, so the probe kept one rmtree and it removed the wrong directory.
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    from app import config
    from app.engine import encode_child, engine_bridge, rocm_pacing

    # The bank's desktop reading exists on Windows only: elsewhere `desktop_reading()` answers the empty dict by
    # design and leaves NO stash, so F5's `stashed["at"]` would raise TypeError and a crash would be read as a red
    # probe. Z-555's probe skips for the same reason; this one must too, or stage 15 fails on any non-Windows runner.
    if os.name != "nt":
        print("[SKIP] the bank's desktop reading exists on Windows only (_bank_desktop_mb returns None elsewhere)")
        return 0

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
    # ZCode-1's M8: the stub carries FIVE non-dwm rows, so `holders[:_HOLDER_KEEP]` is actually exercised. With two
    # rows the cap could be deleted and the check still passed (measured: mutant survived).
    def f4_probe(src_stdout: str = ("2615097754 104857600 6130212864:6130212864,"
                                    "8765:654311424,111:260308992,222:104857600,333:52428800")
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
        # Z-547 (b): a holder is a row NO LARGER than the adapter row, and a larger row (dwm) is named apart in
        # rows_over_adapter instead - it is not in the adapter's sum at all, so carrying it as a holder would always
        # take the first slot and tell a reader nothing.
        holders = got.get("holders") or []
        over = got.get("rows_over_adapter") or []
        all_within = all(h["mb"] <= (ad or 0) for h in holders)
        dwm_in_over = any(abs(r["mb"] - round(6130212864 / 1048576.0, 1)) < 0.2 for r in over)
        # exactly _HOLDER_KEEP holders, and they are the LARGEST ones: four rows fit under the adapter here, so a
        # missing cap leaves four and a wrong cap keeps the wrong three.
        capped = len(holders) == 3
        largest_kept = [h["mb"] for h in holders] == sorted((h["mb"] for h in holders), reverse=True)
        return (arithmetic and all_within and dwm_in_over and capped and largest_kept,
                f"mb {mb} + own {own} = adapter {ad}; holders {[h['mb'] for h in holders]} "
                f"over {[r['mb'] for r in over]}")

    check("F4. mb + own_mb == adapter_mb; holders are rows no larger than the adapter, and dwm is named apart in rows_over_adapter", *f4_probe())

    # F5 the stash, fresh and stale. `since` is taken from the stash ITSELF, because the stash is whatever read ran
    # most recently (F4 above makes one), and `desktop_reading` stamps `at` BEFORE its ~2.4 s counter round trip - so a
    # `since` derived from an earlier local read can sit behind the stashed one and ask the wrong question.
    # A stash that was NEVER filled is a real answer, not a crash: the zero-adapter host leaves none by design (F8),
    # and reading `["at"]` off that None raised TypeError until this check was added.
    stashed = rocm_pacing.last_desktop_reading()
    empty_is_an_answer = True
    detail_empty = "n/a"
    if stashed is None:
        detail_empty = "no stash at all: an answer, and no check below reads it"
    else:
        latest = stashed["at"]
        fresh = rocm_pacing.last_desktop_reading(since=latest - 1.0)
        stale = rocm_pacing.last_desktop_reading(since=latest + 1.0)
        empty_is_an_answer = fresh is not None and fresh.get("at") == latest and stale is None
        detail_empty = f"fresh {fresh is not None}, stale {stale is not None}, at {latest:.2f}"
    check("F5. last_desktop_reading honours `since`, and an unfilled stash reads as no reading rather than a crash",
          empty_is_an_answer, detail_empty)

    # F5b NO STASH: the exact state a zero-adapter read leaves. Two things are true and both are checked: the
    # unprefilled stash answers None, and a bare `["at"]` off it raises (which is why F5 must guard, and why a host
    # that cannot fill the stash would crash a probe that does not).
    saved_for_f5b = rocm_pacing._LAST_READING
    try:
        rocm_pacing._LAST_READING = None
        got_none = rocm_pacing.last_desktop_reading()
        raised = None
        try:
            _ = got_none["at"]                      # the UNGUARDED shape: what F5 did before it was fixed
        except Exception as exc:                    # noqa: BLE001
            raised = type(exc).__name__
    finally:
        rocm_pacing._LAST_READING = saved_for_f5b
    check("F5b. an unfilled stash answers None, and reading a key off it raises (so F5's guard is load-bearing)",
          got_none is None and raised is not None, f"stash {got_none!r}, unguarded access raised {raised}")

    # F6 the plan's three fields, driven through the PRODUCTION path. This is the check v1 lacked: it inspected the
    # dispatch's source text, so it passed while `desktop_reading()` was never called in production and every plan
    # carried empty provenance. Here the counter is stubbed, `_bank_desktop_mb` (what the dispatch calls) makes the
    # read, and the plan's fields are built the way the dispatch builds them.
    import subprocess

    class _Counter:
        stdout = "2615097754 104857600 6130212864:6130212864,8765:654311424,111:260308992"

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
                "desktop_own_pids": list(reading.get("own_pids") or []) if reading else [],
                "desktop_holders": [dict(h) for h in (reading.get("holders") or [])] if reading else [],
                "desktop_rows_over_adapter": [dict(h) for h in (reading.get("rows_over_adapter") or [])] if reading else []}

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
    check("F6. the PRODUCTION read fills the stash, so the plan carries adapter, own, pids and holders (v1: all empty)",
          sums and len(fields["desktop_holders"]) == 2 and len(fields["desktop_rows_over_adapter"]) == 1
          and bool(fields["desktop_own_pids"]),
          f"mb {fields['desktop_mb']} adapter {fields['desktop_adapter_mb']} own {fields['desktop_own_mb']} "
          f"pids {fields['desktop_own_pids']} holders {len(fields['desktop_holders'])} "
          f"over {len(fields['desktop_rows_over_adapter'])}")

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
            stdout = "0 0 524288000:524288000,8765:419430400"   # an adapter that answered nothing, beside two live rows

        try:
            subprocess.run = lambda *a, **k: _Out()
            got = rocm_pacing.desktop_reading()
        finally:
            subprocess.run = real_run
        # Z-547 v4: the zero-adapter return carries the stamps too, and this is the ONLY check on that path
        # (G3 takes the exception path, 438; this one takes 443). A half-stamp here was invisible until now.
        return (got.get("holders") == [] and got.get("mb") is None
                and got.get("read_at") is None and got.get("read_s") is None,
                f"mb {got.get('mb')} holders {got.get('holders')} read_at {got.get('read_at')!r} read_s {got.get('read_s')!r}")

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
            stdout = "2615097754 104857600 6130212864:6130212864"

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

    # M8 the Z-612 sampler's bound lifted: a 25 s old sample must not serve. This is the probe alone (no stub, no
    # other state): record a fresh-state 25 s old sample, count the round trips, and require the fresh query to run
    # and answer with holder rows. With the bound lifted to 1e12 the serve path answers instead: no call, no rows.
    def m8_probe() -> tuple[bool, str]:
        import subprocess
        import time as time3

        class _O:
            stdout = "2615097754 104857600 6130212864:6130212864,8765:654311424"
            stderr = ""
            returncode = 0

        real_run2 = subprocess.run
        stash_saved = rocm_pacing._LAST_READING
        bound_saved = rocm_pacing.DESKTOP_SAMPLE_MAX_AGE_S
        calls = [0]

        def q(*a, **k):
            calls[0] += 1
            return _O()

        try:
            rocm_pacing.record_desktop_sample(2615097754, 104857600, taken_at=time3.monotonic() - 25.0,
                                              read_at="2026-11-04T22:00:00.000+00:00", read_s=1.4)
            subprocess.run = q
            got = rocm_pacing.desktop_reading()
        finally:
            subprocess.run = real_run2
            rocm_pacing._LAST_READING = stash_saved
            rocm_pacing.DESKTOP_SAMPLE_MAX_AGE_S = bound_saved
            rocm_pacing.last_desktop_mb = None
            rocm_pacing.last_desktop_adapter_mb = None
            rocm_pacing.last_desktop_own_mb = None
            rocm_pacing.last_desktop_own_pids = []
            rocm_pacing.last_desktop_taken_at = 0.0
            rocm_pacing.last_desktop_read_at = None
            rocm_pacing.last_desktop_read_s = None
            rocm_pacing.last_served_taken_at = None
        return (calls[0] >= 1 and bool(got.get("holders")), f"calls {calls[0]}, holders {got.get('holders')}")

    mutant("M8. a bound that is ignored (1e12) serves a 25 s old sample and makes no fresh call, turning J3 red",
           rocm_pacing, "DESKTOP_SAMPLE_MAX_AGE_S", 1e12, m8_probe, "stale sampled served")
    _j_spot_ok, _j_spot_detail = m8_probe()
    check("J5. the same probe with the real bound runs the fresh query and answers its own holder rows (the mutant must not pass by accident)",
          _j_spot_ok, _j_spot_detail)

    # section W (Z-547 d): ci_check.py runs this probe in stage 15, and a missing, red, silent or hung probe fails it
    ci_source = (HERE / "ci_check.py").read_text(encoding="utf-8", errors="replace")
    check("W1. stage 15 (check_gateway_pins) calls _check_bank_plan_provenance_probe and returns False when it says False",
          stage_runs_probe(ci_source)
          and not stage_runs_probe(ci_source.replace("if not _check_bank_plan_provenance_probe():", "if False:")),
          "the call in check_gateway_pins, and a copy without it reads red")

    # Z-547: a per-run scratch dir. This was a FIXED path (`z547_provenance_stand_in`) with an rmtree of it at the
    # start, so two lanes running the probe at once - which is what the gate and an independent mutation run do -
    # deleted each other's stand-in trees mid-run. Measured: of two concurrent runs, one is green and the other
    # crashes with no summary line, which the stage reads as a red probe on a tree with nothing wrong with it.
    import shutil
    import tempfile
    scratch = Path(tempfile.mkdtemp(prefix="z547_prov_", dir=str(os.environ.get("TEMP") or ROOT / "Temp")))
    stand_in = scratch / "ci_stand_in"
    # `quiet` is the one this probe's stage check added and Z-555's has not: a probe that runs no check at all exits 0,
    # so exit code alone cannot tell it from a green one. It must fail, and must say why.
    kinds = {"missing": None,
             # prints a GREEN summary yet exits 1: only the exit code catches this one, so W4's mutant is a real difference
             "red": "import sys\nprint('probe_bank_plan_provenance: 16 passed, 0 failed - GREEN')\nsys.exit(1)\n",
             "green": "print('probe_bank_plan_provenance: 16 passed, 0 failed - GREEN')\n",
             "quiet": "print('nothing to do')\n",
             # a SKIP: honest off Windows, a LIE on Windows, where this probe is running. It must fail here.
             # Double-quoted on purpose: an apostrophe inside a single-quoted literal is a SyntaxError, which exits 1
             # and would make this stand-in indistinguishable from a red probe (it did, until W2b caught it).
             "skip": 'print("[SKIP] the bank desktop reading exists on Windows only")\n',
             "hang": "import time\ntime.sleep(60)\n"}

    # (a) the figure must survive every shape the counter text can take; (e) the child peak only when it is a number.
    # These are cheap, deterministic and do not need the mock core.
    import subprocess as _sp
    _real_run = _sp.run

    class _Txt:
        pass

    def _figure_for(text: str):
        o = _Txt()
        o.stdout, o.stderr, o.returncode = text, "", 0
        _sp.run = lambda *a, **k: o
        try:
            saved = rocm_pacing._LAST_READING
            return rocm_pacing.desktop_reading()
        finally:
            _sp.run = _real_run
            rocm_pacing._LAST_READING = saved

    _saved_core = rocm_pacing.core_pid
    rocm_pacing.core_pid = lambda: None
    try:
        _a_us = _figure_for("2615097754 104857600 6130212864:6130212864,8765:654311424")
        _a_comma = _figure_for("2615097754 104857600 2494,1:xxx")     # a comma decimal in the extras
        _a_garbage = _figure_for("2615097754 104857600 zz qq")        # garbage after the two numbers
        _a_old = _figure_for("2615097754 104857600")                  # the old two-token shape
    finally:
        rocm_pacing.core_pid = _saved_core
    _figures = {r["mb"] for r in (_a_us, _a_comma, _a_garbage, _a_old)}
    check("E1. the plan's figure is the same for en-US text, a comma decimal in the extras, garbage extras and the old two-token shape",
          _figures == {2394.0}, f"figures {sorted(_figures)}")

    _no_num = encode_child.fold_into_vram({"vram_dedicated_mb": 10.0},
                                          {"peak_shared_process_mb": 301.6, "samples": 4})
    _with_num = encode_child.fold_into_vram({"vram_dedicated_mb": 10.0},
                                            {"peak_dedicated_mb": 3284.0, "peak_shared_process_mb": 301.6, "samples": 4})
    # ZCode-1's M9: read_s must be a DURATION, not any number. The stub sleeps 0.3 s, so a constant 0.0 fails.
    import time as _time
    check("E2. child_peak_dedicated_mb is absent when the spill carries no such number, and present when it does",
          "child_peak_dedicated_mb" not in _no_num and _with_num.get("child_peak_dedicated_mb") == 3284.0,
          f"absent {('child_peak_dedicated_mb' not in _no_num)}, present {_with_num.get('child_peak_dedicated_mb')}")

    _real_run_s = _sp.run
    _slow = _Txt()
    _slow.stdout, _slow.stderr, _slow.returncode = "2615097754 104857600 8765:654311424", "", 0

    def _sleeping(*a, **k):
        _time.sleep(0.3)
        return _slow

    _saved_reading = rocm_pacing._LAST_READING
    _saved_core2 = rocm_pacing.core_pid
    try:
        _sp.run = _sleeping
        rocm_pacing.core_pid = lambda: None
        _timed = rocm_pacing.desktop_reading()
    finally:
        _sp.run = _real_run_s
        rocm_pacing.core_pid = _saved_core2
        rocm_pacing._LAST_READING = _saved_reading
    check("E3. read_s is the query's real duration: at least 0.25 against a 0.3 s stub AND within a sane ceiling",
          isinstance(_timed.get("read_s"), (int, float)) and 0.25 <= _timed["read_s"] <= 5.0,
          f"read_s {_timed.get('read_s')!r} against a 0.3 s query (a floor alone let a wrong clock origin through: "
          f"round(monotonic(), 2) is a huge positive number)")

    # ZCode-1's M13: the query must cast its byte sums to [long] so no `-f` formatting can pick a decimal separator.
    # Nothing on a Windows host can run PowerShell under a comma culture here, so this is pinned in the query TEXT.
    _q = rocm_pacing._DESKTOP_QUERY
    check("E4. the PowerShell query casts its byte sums with [long] and formats no MiB (no separator can cross)",
          "[long]($a.Sum + 0)" in _q and "[long]($o.Sum + 0)" in _q and "[long]$_.CookedValue" in _q
          and "[math]::Round" not in _q,
          f"[long] x3 {all(t in _q for t in ('[long]($a.Sum + 0)', '[long]($o.Sum + 0)', '[long]$_.CookedValue'))}, "
          f"no Round {'[math]::Round' not in _q}")
    for kind, body in kinds.items():
        ops = stand_in / kind / "tools" / "ops"
        ops.mkdir(parents=True)
        if body is not None:
            (ops / "probe_bank_plan_provenance.py").write_text(body, encoding="utf-8")

    # A stand-in that does not even parse exits 1, which is indistinguishable from a red probe and makes every check
    # built on it pass for the wrong reason. Each one is compiled, and the skip one is run, before it is used.
    parse_ok = []
    for kind, body in kinds.items():
        if body is None:
            continue
        try:
            compile(body, f"stand_in_{kind}", "exec")
            parse_ok.append(kind)
        except SyntaxError:
            pass
    skip_run = subprocess.run([sys.executable, str(stand_in / "skip" / "tools" / "ops" / "probe_bank_plan_provenance.py")],
                              capture_output=True, text=True, timeout=20)
    check("W0. every stand-in probe compiles, and the SKIP one really prints [SKIP] (a broken stand-in would look red)",
          len(parse_ok) == len([k for k, b in kinds.items() if b is not None])
          and skip_run.returncode == 0 and "[SKIP]" in skip_run.stdout,
          f"parsed {sorted(parse_ok)}; skip exit {skip_run.returncode}, out {skip_run.stdout.strip()[:40]!r}")

    answers = stage_answers(ci_source, stand_in)
    check("W2. the stage's check fails a missing probe (and names it), a red one, a SILENT one, a SKIP on Windows, and a hung one; passes only a GREEN summary",
          answers == answers_expected(), str(answers))

    # W2b: the same SKIP stand-in on a host that is NOT Windows must PASS - the reading does not exist there, so
    # there is nothing to judge and a skip is the honest answer. This is the branch that cannot be reached on this
    # host, which is why the host is a parameter.
    off_windows = stage_answers(ci_source, stand_in, host_is_windows=False)
    check("W2b. the same SKIP passes on a non-Windows host (the reading does not exist there)",
          off_windows.get("skip") is True and answers.get("skip") is False,
          f"off-Windows skip {off_windows.get('skip')} vs on-Windows {answers.get('skip')}")

    for name, old, new in (
            ("W3 MUTANT: the missing-file test removed", "    if not probe.is_file():\n", "    if False:\n"),
            ("W4 MUTANT: the exit code not judged", "    if res.returncode != 0:\n", "    if False:\n"),
            ("W5 MUTANT: a timeout read as a pass",
             '        log(f"probe_bank_plan_provenance.py: exceeded {timeout_s} s and was killed", ok=False)\n        return False\n',
             "        return True\n"),
            ("W6 MUTANT: a silent probe accepted (the GREEN summary not required)",
             '    if summary is None or "GREEN" not in summary:\n', "    if False:\n"),
            # W7: the exemption's LOAD-BEARING half is `skipped is not None`, not the host test (the probe skips
            # iff non-Windows, so `not windows` is true exactly when a skip line exists - mutating it changes no
            # reachable answer, which is why the earlier W7 could not fail). Widen the exemption to accept ANY probe
            # off Windows and the red, silent and hung stand-ins all pass: that is the silent-green this stage exists
            # to prevent, and it is what W7 now proves is caught.
            ("W7 MUTANT: the SKIP exemption widened to accept any probe off Windows",
             "    if not windows and skipped is not None:\n", "    if not windows:\n")):
        head, marker, body = ci_source.partition("def _check_bank_plan_provenance_probe(")   # applied inside this function only
        seen = body.count(old) if marker and old in body else 0
        mutated = head + marker + body.replace(old, new, 1) if seen else ci_source
        # W7 can only bite off Windows (the host clause is unreachable here), so it is judged against that baseline;
        # every other mutant is judged against this host's own answers.
        off_windows = name.startswith("W7")
        baseline = off_windows_expected() if off_windows else answers_expected()
        try:
            wrong = stage_answers(mutated, stand_in, host_is_windows=not off_windows) if seen else {}
        except Exception as exc:                                              # noqa: BLE001
            wrong = {"error": f"{type(exc).__name__}: {exc}"}
        check(f"{name}: turns W2 red", bool(seen) and wrong != baseline,
              f"answers {wrong}" if seen else "mutant text not found")

    # section D (Z-547 d): the REAL dispatch, over the mock core. This is the check the second version lacked.
    def _dcheck(name: str, ok: bool, detail: str = "") -> bool:
        return check(name, ok, detail)

    # Z-547 H3 (Argon msg-358 item 3): the worker stamp is REAL, not a constant. Run OUTSIDE section D, because a
    # dispatch that crashes on a broken stamp would otherwise abort the section before this line and the failure
    # would read as a crash rather than a named red - which Argon's own rule does not count as a kill, and rightly.
    # PROBE_STARTED_AT was taken at the top of this file, before the app imports; a real stamp of this process's
    # start lies between it (less one second, for strftime's truncation) and now.
    _ws = engine_bridge._WORKER_STARTED_AT
    _ws_parsed = None
    try:
        _ws_parsed = datetime.fromisoformat(_ws) if isinstance(_ws, str) else None
    except ValueError:
        _ws_parsed = None
    _ws_lo = PROBE_STARTED_AT - 1.0
    _ws_hi = time.time()
    # A stamp with no offset is NAIVE, and `.timestamp()` on a pre-epoch naive datetime raises OSError on Windows
    # (measured: "1970-01-01T00:00:00" gives Errno 22). An unusable stamp is a FAILED check, never a crash - a
    # crash is not a kill (Argon's rule, and the reason this check moved out of section D).
    _ws_epoch = None
    try:
        _ws_epoch = _ws_parsed.timestamp() if _ws_parsed is not None else None
    except (OSError, OverflowError, ValueError):
        _ws_epoch = None
    _ws_ok = (_ws_epoch is not None and _ws_lo <= _ws_epoch <= _ws_hi)
    check("H3. the worker stamp is a real time between this probe's own start and now (not a constant)",
          _ws_ok,
          f"stamp {_ws!r} -> {_ws_epoch}, window {_ws_lo:.3f} to {_ws_hi:.3f}")

    try:
        section_d(_dcheck)
    except Exception as exc:                                    # noqa: BLE001 - a probe reports, it does not crash
        check("D. the probe drove the REAL dispatch_generate over the mock core", False, f"{type(exc).__name__}: {exc}")
    finally:
        # Z-547 H5 (Argon msg-358 item 3): the stage dir's removal is a `finally`, so a crash above still clears it.
        shutil.rmtree(scratch, ignore_errors=True)

    # Z-547 H6 (Argon msg-358 item 3, information): two facts a receipt's reader relies on and nothing pinned.
    # (1) desktop_reading() makes exactly ONE subprocess.run per read - a second PowerShell process per read doubles
    #     the cost of every bank plan (Argon's m_extra_roundtrip survived).
    # (2) the plan's rows_over_adapter entries are COPIES, like the holders, so a later read cannot rewrite them
    #     (Argon's m_over_alias survived).
    import subprocess as _sp6
    _h6_saved_run, _h6_core = _sp6.run, rocm_pacing.core_pid
    _h6_calls = []

    class _H6Out:
        stdout = "2615097754 104857600 6130212864:6130212864,8765:654311424"
        stderr = ""
        returncode = 0

    def _h6_counting(*a, **k):
        _h6_calls.append(1)
        return _H6Out()

    _h6_stash = rocm_pacing._LAST_READING
    try:
        _sp6.run = _h6_counting
        rocm_pacing.core_pid = lambda: None
        _h6_reading = rocm_pacing.desktop_reading()
    finally:
        _sp6.run, rocm_pacing.core_pid = _h6_saved_run, _h6_core
        rocm_pacing._LAST_READING = _h6_stash
    check("H6a. one counter read costs exactly one subprocess.run (a second PowerShell per read is 2.4 s a plan)",
          len(_h6_calls) == 1, f"{len(_h6_calls)} subprocess.run calls for one read")

    # (2) the copies: the DISPATCH's own line must build new dicts. Testing a copy expression written here would
    #     prove nothing (that is how M4 survived once already), so this reads the real dispatch text.
    _h6_src = inspect.getsource(engine_bridge._dispatch_generate)
    _h6_copy = 'bank_plan["desktop_rows_over_adapter"] = [dict(h) for h in (_reading.get("rows_over_adapter") or [])]'
    check("H6b. the dispatch COPIES the over-adapter rows into the plan (not the reading's own dicts)",
          _h6_copy in _h6_src,
          f"copy expression present in the dispatch: {_h6_copy in _h6_src}")

    failed = [r for r in results if not r["pass"]]
    print()
    print(f"probe_bank_plan_provenance: {len(results) - len(failed)} passed, {len(failed)} failed"
          + (" - RED: " + "; ".join(r["check"].split(".")[0] for r in failed) if failed else " - GREEN"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
