"""Z-813: a worker replaced under a claimed job is RECORDED failed, not only broadcast.

``GatewayState._fresh_queues`` (backend/app/main.py, Z-425) runs on every worker spawn after the first. It gives the replacement its own queues and,
when a job's claim is held and no pre-job recycle is under way, fails that job: the claim is released and a ``job_failed`` goes to the sockets. It goes
out through ``hub.broadcast_json`` only, so nothing that READS the job afterwards hears of it:

  - ``GET /api/v1/jobs/{id}`` (``job_detail``) answers from ``hub.job_status``, which only ``hub.ingest`` writes: the record still says ``running``
    (or, for a job the worker never reported, the id is a 404);
  - a reconnecting socket's snapshot (``hub.connect``) lists that same record: ``running``, with an ``elapsed_s`` that keeps growing;
  - the durable record (``job_records``) keeps the ``running`` marker: a gateway restart answers ``interrupted`` ("the gateway restarted"), which is not
    what happened;
  - a Prompt+ call waiting on the job (``pending_enhancements``) is released only by ``on_event``, which only ``ingest`` calls: it sits out its idle bound.

``watch_worker``, a few lines below, does it right since Z-462 (``await self.hub.ingest(failed)``, the broadcast only as the fallback).

This probe drives the REAL ``_fresh_queues``: its text is read from backend/app/main.py with ``ast``, compiled in a copy of the live module's globals and
bound to a stand-in state (the real ``GatewayState`` and ``TelemetryHub``, a stand-in queue pair and context, no worker process, nothing reads a queue).
One event loop; it then reads the job the way the endpoints do: the real ``job_detail``, the snapshot a late socket is sent, the durable record, what a
live socket heard, the claim and a waiting future.

  a  the record: GET /api/v1/jobs/{id} reads the job ``failed``, event ``job_failed``, with the words; the snapshot says the same and ticks no elapsed_s
  b  the durable record: a restart can still read ``failed`` (and says so, instead of ``interrupted``)
  c  controls that hold today: ONE job_failed with the same words reaches a connected socket; the claim is released
  d  a Prompt+ waiter on the job is released with the words
  e  a claim whose worker never reported anything reads ``failed`` too (it is a 404 today)
  f  controls: a pre-job recycle fails nothing and keeps its claim; with no claim nothing is broadcast and no record appears
  g  a bookkeeping error in the hub's ingest does not keep the socket from hearing the failure (the fallback ``watch_worker`` has)
  h  mutants of the text (nothing is written): each must turn its named check red; an anchor that does not occur exactly once is reported
     ``MUTANT NOT BUILT`` and counts against the run

    python tools/ops/probe_z813_replaced_worker_record.py

Exit 0 when every check passes and every mutant is caught, 1 otherwise. CPU only: no torch, no GPU, no worker, no network. The durable record goes to a
throwaway folder under ``<workspace>/Temp``, never to ``Temp/job_records``, and is removed at the end.
"""
from __future__ import annotations

import ast
import asyncio
import json
import shutil
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import job_records  # noqa: E402
from app import main as gateway  # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

MAIN_SRC = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
WORDS = "engine worker was replaced before the job finished"
JOB = "zethus_job_z813"
FAMILY = "ltx25_distilled"

_parent = Path(job_records.STORE_DIR).parent
_parent.mkdir(parents=True, exist_ok=True)
STORE = Path(tempfile.mkdtemp(prefix="z813_job_records_", dir=str(_parent)))
job_records.STORE_DIR = STORE                       # the durable record of this probe, never Temp/job_records

CHECKS = (
    "a_job_record_reads_failed_with_the_words",
    "a_snapshot_reads_the_same_and_ticks_nothing",
    "b_durable_record_reads_failed",
    "c_one_job_failed_reaches_the_socket_with_the_words",
    "c_the_claim_is_released",
    "d_a_waiting_prompt_plus_call_is_released_with_the_words",
    "e_a_claim_the_worker_never_reported_reads_failed",
    "f_a_pre_job_recycle_fails_nothing_and_keeps_its_claim",
    "f_no_claim_no_event_no_record",
    "g_a_bookkeeping_error_still_reaches_the_socket",
)

# name, anchor (must occur exactly once in the patched text), replacement, the check that must turn red
MUTANTS = (
    ("broadcast_only_as_today",
     "            try:\n                await self.hub.ingest(failed)\n            except Exception:\n                await self.hub.broadcast_json(failed)\n",
     "            await self.hub.broadcast_json(failed)\n",
     "a_job_record_reads_failed_with_the_words"),
    ("recorded_as_cancelled_not_failed",
     'failed = {"event": "job_failed", "job_id": job_id, "ts": time.time(),',
     'failed = {"event": "job_cancelled", "job_id": job_id, "ts": time.time(),',
     "a_snapshot_reads_the_same_and_ticks_nothing"),
    ("a_pre_job_recycle_is_failed_too",
     "if self.active_job_id and not self.recycling:",
     "if self.active_job_id:",
     "f_a_pre_job_recycle_fails_nothing_and_keeps_its_claim"),
    ("the_words_are_dropped",
     '"error": "engine worker was replaced before the job finished"}',
     '"error": ""}',
     "c_one_job_failed_reaches_the_socket_with_the_words"),
    ("no_fallback_when_the_hub_breaks",
     "            except Exception:\n                await self.hub.broadcast_json(failed)\n",
     "            except Exception:\n                pass\n",
     "g_a_bookkeeping_error_still_reaches_the_socket"),
    ("broadcast_kept_beside_the_ingest",
     "            try:\n                await self.hub.ingest(failed)\n",
     "            await self.hub.broadcast_json(failed)\n            try:\n                await self.hub.ingest(failed)\n",
     "c_one_job_failed_reaches_the_socket_with_the_words"),
)


class StandInQueue:
    """Nobody reads or writes it: it only has to survive close() and cancel_join_thread()."""

    def close(self):
        pass

    def cancel_join_thread(self):
        pass

    def put(self, item):
        pass


class StandInContext:
    def Queue(self):  # noqa: N802 - the multiprocessing name
        return StandInQueue()


class StandInSocket:
    """What TelemetryHub.connect needs of a WebSocket: accept() and send_text(); the snapshot lands in .sent."""

    def __init__(self):
        self.sent = []

    async def accept(self):
        pass

    async def send_text(self, text):
        self.sent.append(json.loads(text))


async def standin_pump(*_args, **_kwargs):
    return None


def method_text(src: str, name: str) -> str:
    """``GatewayState.<name>`` from the given text of main.py, dedented to a top-level function."""
    lines = src.splitlines()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "GatewayState")
    fn = next(n for n in cls.body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef)) and n.name == name)
    return textwrap.dedent("\n".join(lines[fn.lineno - 1:fn.end_lineno]))


def build(src: str):
    ns = dict(vars(gateway))
    exec(compile(method_text(src, "_fresh_queues"), "main(z813)", "exec"), ns)
    return ns["_fresh_queues"]


def make_state():
    st = gateway.GatewayState()
    st.ctx = StandInContext()
    st.cmd_q, st.evt_q = StandInQueue(), StandInQueue()
    st.hub.pump = standin_pump                       # nothing reads a queue
    st.hub.event_tap = st.on_event                   # wired as the module wires its own state
    return st


def clear_store():
    for item in STORE.glob("*"):
        item.unlink(missing_ok=True)


async def scenario(fresh, *, claim=True, started=True, recycling=False, waiter=False, ingest_breaks=False) -> dict:
    """One replacement of the worker under (or without) a claimed job, then every reading the endpoints make of the job."""
    clear_store()
    st = make_state()
    st.active_job_id = JOB if claim else None
    st.recycling = recycling
    live = StandInSocket()
    live_q = await st.hub.connect(live)              # a socket that was connected the whole time
    if started:
        await st.hub.ingest({"event": "job_started", "job_id": JOB, "family": FAMILY, "ts": time.time()})
        await st.hub.ingest({"event": "step_progress", "job_id": JOB, "step": 3, "total_steps": 8, "stage": "denoise", "ts": time.time()})
    while not live_q.empty():
        live_q.get_nowait()                          # what it heard of the start is not the question
    pending = None
    if waiter:
        pending = asyncio.get_running_loop().create_future()
        st.pending_enhancements[JOB] = pending

    if ingest_breaks:
        async def broken(_evt):
            raise RuntimeError("z813 stand-in: the hub's bookkeeping failed")
        st.hub.ingest = broken

    keep, gateway.state = gateway.state, st          # job_detail reads the module's own `state`
    try:
        await types.MethodType(fresh, st)()
        try:
            record = await gateway.job_detail(JOB)
        except gateway.HTTPException as exc:
            record = {"http": exc.status_code}
        late = StandInSocket()
        await st.hub.connect(late)                   # the reattach: a socket that comes after the replacement
    finally:
        gateway.state = keep

    snapshot = next((m for m in late.sent if m.get("event") == "snapshot"), {})
    heard = []
    while not live_q.empty():
        kind, payload = live_q.get_nowait()
        if kind == "text" and isinstance(payload, dict):
            heard.append(payload)
    waited = None
    if pending is not None:
        err = pending.exception() if pending.done() and not pending.cancelled() else None
        waited = {"done": pending.done(), "error": None if err is None else str(err)}
    return {
        "record": record,
        "in_snapshot": next((j for j in snapshot.get("jobs", []) if j.get("job_id") == JOB), None),
        "durable": job_records.recall(JOB),
        "restart_says": (job_records.recall_interrupted(JOB) or {}).get("status"),
        "failed_events": [e for e in heard if e.get("event") == "job_failed" and e.get("job_id") == JOB],
        "claim": st.active_job_id,
        "waiter": waited,
    }


async def evaluate_async(src: str) -> dict:
    fresh = build(src)
    main_run = await scenario(fresh, waiter=True)
    unreported = await scenario(fresh, started=False)
    recycle = await scenario(fresh, recycling=True, waiter=True)
    nobody = await scenario(fresh, claim=False, started=False)
    broken = await scenario(fresh, ingest_breaks=True)

    out = {}

    def put(name, ok, detail):
        out[name] = (bool(ok), detail)

    def words(value):
        return repr(value if value is None else str(value)[:60])

    rec = main_run["record"]
    snap = main_run["in_snapshot"] or {}
    dur = main_run["durable"] or {}
    put("a_job_record_reads_failed_with_the_words",
        rec.get("status") == "failed" and rec.get("event") == "job_failed" and rec.get("error") == WORDS,
        f"GET /api/v1/jobs/{{id}}: status {rec.get('status')!r}, event {rec.get('event')!r}, error {words(rec.get('error'))}")
    put("a_snapshot_reads_the_same_and_ticks_nothing",
        snap.get("status") == "failed" and snap.get("error") == WORDS and "elapsed_s" not in snap,
        f"reattach snapshot: status {snap.get('status')!r}, error {words(snap.get('error'))}, elapsed_s {snap.get('elapsed_s')!r}")
    put("b_durable_record_reads_failed",
        dur.get("status") == "failed" and dur.get("error") == WORDS,
        f"job_records.recall: {dur.get('status')!r}; a restarted gateway answers {main_run['restart_says'] or ('failed' if dur else None)!r}")
    ev = main_run["failed_events"]
    put("c_one_job_failed_reaches_the_socket_with_the_words",
        len(ev) == 1 and ev[0].get("error") == WORDS,
        f"{len(ev)} job_failed event(s) on the live socket, error {words(ev[0].get('error') if ev else None)}")
    put("c_the_claim_is_released", main_run["claim"] is None, f"active_job_id {main_run['claim']!r}")
    waited = main_run["waiter"] or {}
    put("d_a_waiting_prompt_plus_call_is_released_with_the_words",
        waited.get("done") and waited.get("error") == WORDS,
        f"waiter done {waited.get('done')!r}, error {words(waited.get('error'))}")
    rec_u = unreported["record"]
    put("e_a_claim_the_worker_never_reported_reads_failed",
        rec_u.get("status") == "failed" and rec_u.get("error") == WORDS,
        f"GET /api/v1/jobs/{{id}}: {('HTTP ' + str(rec_u['http'])) if 'http' in rec_u else 'status ' + repr(rec_u.get('status'))}")
    put("f_a_pre_job_recycle_fails_nothing_and_keeps_its_claim",
        recycle["claim"] == JOB and not recycle["failed_events"] and recycle["record"].get("status") == "running"
        and not (recycle["waiter"] or {}).get("done"),
        f"claim {recycle['claim']!r}, {len(recycle['failed_events'])} job_failed event(s), record {recycle['record'].get('status')!r}, "
        f"waiter done {(recycle['waiter'] or {}).get('done')!r}")
    put("f_no_claim_no_event_no_record",
        not nobody["failed_events"] and nobody["claim"] is None and nobody["record"].get("http") == 404 and nobody["durable"] is None,
        f"{len(nobody['failed_events'])} job_failed event(s), claim {nobody['claim']!r}, record {nobody['record']!r}")
    put("g_a_bookkeeping_error_still_reaches_the_socket",
        len(broken["failed_events"]) == 1 and broken["claim"] is None,
        f"{len(broken['failed_events'])} job_failed event(s) on the live socket, claim {broken['claim']!r}")
    return out


def run_checks(src: str):
    """(results, None), or (every check failed, the reason) when the text does not run at all."""
    try:
        return asyncio.run(evaluate_async(src)), None
    except Exception as exc:  # a mutant that does not run is reported, it does not stop the probe
        why = f"{type(exc).__name__}: {exc}"
        return {name: (False, "did not run: " + why) for name in CHECKS}, why


def main() -> int:
    try:
        passed = failed = 0
        results, why = run_checks(MAIN_SRC)
        for name in CHECKS:
            ok, detail = results[name]
            passed, failed = passed + ok, failed + (not ok)
            print(f"[{'PASS' if ok else 'FAIL'}] {name}  -- {detail}")
        print(f"[{passed} PASS / {failed} FAIL]")

        survived = 0
        for name, anchor, replacement, trips in MUTANTS:
            n = MAIN_SRC.count(anchor)
            if n != 1:
                print(f"[MUTANT NOT BUILT] {name}: its anchor occurs {n} times in main.py, not once")
                survived += 1
                continue
            got, why = run_checks(MAIN_SRC.replace(anchor, replacement))
            if why is not None:
                print(f"[MUTANT NOT BUILT] {name}: the mutated text does not run ({why})")
                survived += 1
            elif got[trips][0]:
                print(f"[MUTANT SURVIVED] {name}: {trips} stayed green")
                survived += 1
            else:
                print(f"[MUTANT caught] {name} -> {trips}")
        print(f"[{len(MUTANTS) - survived} of {len(MUTANTS)} mutants caught]")
        return 1 if failed or survived else 0
    finally:
        shutil.rmtree(STORE, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
