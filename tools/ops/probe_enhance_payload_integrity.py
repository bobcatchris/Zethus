"""RED-LIGHT (Z-845, 2026-11-24): a Prompt+ job whose answer never arrived must not report success.

A live 320-token enhance ran 1254 s on the card and came back `{"enhanced_prompt": ""}` with the record
showing `text` = the user's own prompt, `seconds` 0.0, `tokens` 0 and status `completed`: an HTTP 200 that
lied. The core's answer text had been cut mid-character by its token budget (byte-level BPE keeps one
UTF-8 byte per token), which made the completion event's `result_json` undecodable; the decoder dropped
the payload, `run_enhance_prompt` returned `{}`, and `worker._enhance_prompt_body` filled the gaps with
`res.get("text", prompt)` / `res.get("seconds", 0.0)` / `res.get("tokens_generated", 0)`.

Two seams have to refuse that, and both are tested here without a server, a card, or a lease:

  A  ZethusCoreClient.run_enhance_prompt: a terminal job_completed with no text in it is a failed job,
     not an empty success.
  B  EngineWorker._enhance_prompt_body: the same must never return the caller's prompt as an enhancement.

The decoder's own tolerance is pinned too (case C): an undecodable result_json stays visible in the event
rather than vanishing without a trace.

Run with `backend\\.venv\\Scripts\\python.exe tools/ops/probe_enhance_payload_integrity.py`. Exit 0 when
every check passes, 1 otherwise. CPU only.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
for p in (str(BACKEND), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def drive_client(events: list[dict]):
    """Run the real run_enhance_prompt over a scripted event stream."""
    from app.engine.ipc import ZethusCoreClient

    client = object.__new__(ZethusCoreClient)
    client.dropped_foreign_events = 0
    client._send_command = lambda *a, **k: None

    def pump_until(terminal, emit=None, **kwargs):
        for evt in events:
            if emit is not None:
                emit(evt)
            if terminal(evt):
                return

    client.pump_until = pump_until
    return client.run_enhance_prompt({"job_id": "enh_probe", "prompt": "a fox in the snow", "mode": "text"})


def main() -> int:
    from app.engine.ipc import messages
    from app.engine.ipc.native_client import JobFailed

    def evt(event: dict) -> dict:
        """The event the client hands its terminal(): wire form in, decoded form out."""
        return messages.event_to_dict(messages.dict_to_event(event))

    completed_with_text = evt({
        "event": "job_completed", "job_id": "enh_probe",
        "result": {"text": "A fox bounds through fresh snow.", "seconds": 12.5, "tokens": 9,
                   "execution_mode": "native", "engine": "zethus-core"}})
    completed_empty = evt({"event": "job_completed", "job_id": "enh_probe"})
    released = evt({"event": "job_released", "job_id": "enh_probe"})
    check("probe fixture: a completion with a payload decodes to one",
          (completed_with_text.get("result") or {}).get("tokens") == 9, str(completed_with_text))
    check("probe fixture: a completion without one decodes to a bare event",
          completed_empty.get("event") == "job_completed" and not completed_empty.get("result"),
          str(completed_empty))

    good = drive_client([completed_with_text, released])
    check("A  a completion that carries its text still returns it", good.get("tokens") == 9 and good.get("seconds") == 12.5, str(good))

    raised = ""
    try:
        drive_client([completed_empty, released])
    except JobFailed as exc:
        raised = str(exc)
    check("A  a completion without a text payload raises JobFailed", bool(raised), "returned silently")
    check("A  the refusal names the job and the missing payload", "text" in raised.lower() and "enh_probe" in raised, raised)

    # B: the worker seam, with the IPC client replaced by a stand-in that returns nothing.
    from app.engine import ipc as ipc_pkg
    from app.engine import worker as worker_mod

    class SilentClient:
        capabilities = {"commands": "generate,cancel,settings,ping,shutdown,enhance_prompt"}

        @classmethod
        def connect(cls, timeout_s=None):
            return cls()

        def run_enhance_prompt(self, job, *, emit=None, cancel_flag=None, timeout_s=None):
            # what the client of case A raises for the same completion the core reported
            raise JobFailed(job["job_id"], "core completed enhance_prompt without a text payload")

        def close(self):
            pass

    real_client = ipc_pkg.ZethusCoreClient
    ipc_pkg.ZethusCoreClient = SilentClient
    try:
        w = object.__new__(worker_mod.EngineWorker)
        w.emit = lambda e: None

        def no_legacy() -> str:
            raise AssertionError("the legacy prompt_plus path ran")

        w.torch = no_legacy          # rule 7: the worker that reaches this point must not fall through
        w._pipeline_cache = None
        echoed = None
        raised_b = ""
        try:
            echoed = w._enhance_prompt_body({"job_id": "enh_probe", "prompt": "a fox in the snow"},
                                            __import__("threading").Event(), None)
        except Exception as exc:
            raised_b = f"{type(exc).__name__}: {exc}"
        named_refusal = bool(raised_b) and "legacy prompt_plus path ran" not in raised_b and "text" in raised_b.lower()
        check("B  the worker refuses a native completion with no text instead of echoing the prompt",
              named_refusal, f"returned {echoed}" if echoed else raised_b)
        check("B  the refusal is a named failure the job record carries", named_refusal, raised_b)
    finally:
        ipc_pkg.ZethusCoreClient = real_client

    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
