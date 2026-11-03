"""Z-415 probe: POST /api/v1/generate refuses a model id that names nothing, before a job exists.

Until Z-415 an id that was neither a catalogue file nor matched by the family table was queued, the
worker took its synthetic stand-in branch and the job completed with no render - two W2 receipts
read as completed jobs that tested nothing. The door now answers 422 with the id in the message.

What this proves (hygiene only: the gateway's door, a stand-in worker handshake, no engine, no card):
  A  an unknown id is refused 422, the message names the id, and nothing was queued: no command on
     the worker queue, no active job, no worker started, no event on the event queue
  B  the stand-in names ("auto", the Studio's unselected value, and the empty string) are refused too
  C  everything the worker would run still gets through: a catalogue id, and an id the catalogue does
     not list but IS one of the family's own ids (Z-419: exact, not a substring; a family key is no id)
  C2 Z-419: an id that merely contains a family id (`<id>_typo`, `x_<id>`) is refused 422 naming the id: the
     worker would have rendered the family's checkpoint under a name that is no model; a catalogue file of
     role raw that its family loads stays accepted (the Wan low expert, the older LTX distil: probe_model_list.py);
     one it does not load is Z-422's refusal (probe_raw_stray_refusal.py)
  D  parity: over a table of ids the door lets through exactly the catalogue's checkpoints and the exact
     family ids
  E  three mutants turn it red: the refusal removed (A would fail), the refusal that forgets the family
     table (C would fail), and the substring rule of Z-415 (C2 would fail)
  F  the gateway stays torch-free

Run with backend\\.venv\\Scripts\\python.exe.
"""
import json
import queue
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    print("== Z-415: an unknown model id is refused before a job is queued ==")
    from fastapi.testclient import TestClient
    from app import main as gateway
    from app.engine import engine_bridge

    state = gateway.state
    entry = {"model_id": "probe_catalogue_model", "runnable": True, "kind": "video",
             "engine_family": None, "role": "checkpoint"}
    family_token = next(iter(engine_bridge.FAMILY_SPECS.values()))["matches"][0]
    raw_id = f"{family_token}_raw_part"                     # a file the family table claims, role raw
    first_spec = next(iter(engine_bridge.FAMILY_SPECS.values()))
    claimed_file = Path(next(iter(first_spec["files"].values()))).name         # Z-422: a raw file is accepted only when its family loads it
    raw_entry = {"model_id": raw_id, "file": claimed_file, "runnable": True, "kind": "video", "engine_family": None, "role": "raw"}
    # the worktree has no ckpts: the catalogue is a fixture, the worker handshake a stand-in
    gateway._discover_models = lambda: [entry, raw_entry]
    state.cmd_q = queue.Queue()
    state.evt_q = queue.Queue()
    spawned: list[int] = []

    async def fake_worker(timeout: float = 25.0) -> bool:
        spawned.append(1)
        return True

    state.ensure_worker = fake_worker
    client = TestClient(gateway.app)        # not entered: no lifespan, no real worker

    def post(model_id: str):
        state.active_job_id = None
        while not state.cmd_q.empty():
            state.cmd_q.get_nowait()
        return client.post("/api/v1/generate", json={"model_id": model_id, "prompt": "p",
                                                      "resolution": "640x384"})

    family_only_id = family_token                           # exact family id, not in the fixture catalogue
    suffixed_id = f"{family_token}_typo"
    assert engine_bridge.resolve_family(suffixed_id) is not None     # the worker's substring rule would run it

    def section_a_b_c(label: str) -> dict:
        out = {}
        unknown = post("zzz_no_such_model")
        out["unknown"] = unknown.status_code
        check(f"{label}A. an unknown id is refused 422 and the message names the id",
              unknown.status_code == 422 and "zzz_no_such_model" in unknown.text,
              f"{unknown.status_code} {unknown.text[:140]}")
        check(f"{label}A. ...nothing was queued: no command, no active job, no events, no worker asked for",
              state.cmd_q.empty() and state.active_job_id is None and state.evt_q.empty() and not spawned,
              f"cmd_q empty={state.cmd_q.empty()} active={state.active_job_id!r} evt_q empty={state.evt_q.empty()} "
              f"worker asked={len(spawned)}")
        auto = post("auto")
        blank = post("")
        out["auto"], out["blank"] = auto.status_code, blank.status_code
        check(f"{label}B. 'auto' and the empty id are refused 422, naming what was sent",
              auto.status_code == 422 and "'auto'" in auto.text
              and blank.status_code == 422 and "(empty)" in blank.text,
              f"{auto.status_code} / {blank.status_code}")
        known = post("probe_catalogue_model")
        out["known"] = known.status_code
        queued = state.cmd_q.qsize()
        check(f"{label}C. a catalogue id is accepted and queued",
              known.status_code == 200 and known.json().get("status") == "queued" and queued == 1,
              f"{known.status_code} {known.text[:100]} queued={queued}")
        family_only = post(family_only_id)
        out["family"] = family_only.status_code
        check(f"{label}C. an id the catalogue does not list but that IS a family id still goes to the worker",
              family_only.status_code == 200 and state.cmd_q.qsize() == 1,
              f"{family_only.status_code} {family_only.text[:100]}")
        by_case = post(family_token.upper())
        check(f"{label}C. ...in any case",
              by_case.status_code == 200 and state.cmd_q.qsize() == 1, f"{by_case.status_code}")
        key_id = next(iter(engine_bridge.FAMILY_SPECS))
        by_key = post(key_id)
        check(f"{label}C. ...but a family KEY is no id: the worker's family rule does not match it, so it is refused",
              engine_bridge.resolve_family(key_id) is None and by_key.status_code == 422 and state.cmd_q.empty(),
              f"{by_key.status_code}")
        typo = post(suffixed_id)
        prefixed = post(f"x_{family_token}")
        out["typo"] = typo.status_code
        check(f"{label}C2. an id that contains a family id (suffixed, prefixed) is refused 422 naming the id, nothing queued",
              typo.status_code == 422 and suffixed_id in typo.text and prefixed.status_code == 422
              and state.cmd_q.empty(), f"{typo.status_code} / {prefixed.status_code} queued={state.cmd_q.qsize()}")
        raw = post(raw_id)
        check(f"{label}C2. a catalogue file of role raw that its family loads is accepted as before (queued)",
              raw.status_code == 200 and not state.cmd_q.empty(), f"{raw.status_code} {raw.text[:120]}")
        while not state.cmd_q.empty():
            state.cmd_q.get_nowait()
        return out

    section_a_b_c("")

    # D. parity with the worker's rule, over a table
    table = ["probe_catalogue_model", family_only_id, suffixed_id, raw_id, "zzz_no_such_model", "auto",
             "", "x", "Krea2Turbo_quanto_bf16_int8"]
    exact = {tok.lower() for spec in engine_bridge.FAMILY_SPECS.values() for tok in spec["matches"]}
    disagree = []
    for mid in table:
        should_run = mid in ("probe_catalogue_model", raw_id) or mid.lower() in exact
        door_lets_through = post(mid).status_code == 200
        if should_run != door_lets_through:
            disagree.append(mid)
    check("D. the door lets through exactly the catalogue's ids and the exact family ids", not disagree,
          json.dumps(disagree) if disagree else f"{len(table)} ids agree")

    # E. mutants
    original = gateway._refuse_unknown_model
    gateway._refuse_unknown_model = lambda model_id, entry_: None
    removed = post("zzz_no_such_model")
    check("E. MUTANT: the refusal removed - the unknown id is queued (A's check would go red)",
          removed.status_code == 200 and state.cmd_q.qsize() == 1, f"{removed.status_code}")

    def forgets_family(model_id, entry_):
        if entry_ is None:
            raise gateway.HTTPException(status_code=422, detail=f"model_id '{model_id}' names nothing")

    gateway._refuse_unknown_model = forgets_family
    wrong = post(family_only_id)
    check("E. MUTANT: a refusal that forgets the family table turns a runnable id away (C's check would go red)",
          wrong.status_code == 422, f"{wrong.status_code}")

    def substring_rule(model_id, entry_):                       # Z-415's rule: any id that contains a family id passes
        if entry_ is None and engine_bridge.resolve_family(model_id) is None:
            raise gateway.HTTPException(status_code=422, detail=f"model_id '{model_id}' names nothing")

    gateway._refuse_unknown_model = substring_rule
    loose = post(suffixed_id)
    check("E. MUTANT: the substring rule of Z-415 lets the suffixed id through (C2's check would go red)",
          loose.status_code == 200, f"{loose.status_code}")
    gateway._refuse_unknown_model = original

    check("F. the gateway door imported without torch", "torch" not in sys.modules, "")
    passed = sum(results)
    print(f"\n{'ALL PASS' if passed == len(results) else 'FAILED'}  {passed}/{len(results)}  "
          "(hygiene only: the door's decision, not an engine run)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
