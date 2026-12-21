"""RED-LIGHT (handoff Section 5, 2026-12-21): a Prompt+ seed of 0 is a seed on every hop between Studio and the core.

A seed of 0 is valid: the core's sampler seeds its generator with it. Every hop wrote ``seed or 42`` (Python's ``or`` reads 0 as
"none"), so a job that asked for 0 ran with 42 - on the standalone route (``main.py``), the inline stage (``engine_bridge.py``) and
the client's spec (``native_client.py``). Three one-line habits, three hops, one wrong seed.

  A  the client's spec (``ZethusCoreClient.run_enhance_prompt`` over a scripted event stream): seed 0 is sent as 0, no seed as 42,
     any other seed as itself.
  B  the standalone route (``main.py``'s ``enhance_prompt_endpoint``, driven with a stand-in state): the job the worker is handed
     carries the seed as it came.
  C  the inline stage (``engine_bridge.prompt_plus_job``): the enhance job built for a generate job carries the job's seed.

Run with ``backend\\.venv\\Scripts\\python.exe tools/ops/probe_prompt_plus_control.py``. Exit 0 when every check passes. CPU only;
no core, no card.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


def drive_client(events: list[dict], job: dict, capabilities: dict[str, str] | None = None):
    """Run the real run_enhance_prompt over a scripted event stream; returns (captured spec, result or the exception raised)."""
    from app.engine.ipc import messages
    from app.engine.ipc.native_client import ZethusCoreClient

    client = object.__new__(ZethusCoreClient)
    client.dropped_foreign_events = 0
    client.capabilities = dict(capabilities or {})
    sent: list[dict] = []
    client._send_command = lambda name, spec, job_id="": sent.append({"command": name, **spec})

    def pump_until(terminal, emit=None, **kwargs):
        for evt in events:
            if emit is not None:
                emit(evt)
            if terminal(evt):
                return

    client.pump_until = pump_until
    try:
        result = client.run_enhance_prompt(dict(job))
    except Exception as exc:  # the refusal the case asks about
        return (sent[0] if sent else None), exc
    return (sent[0] if sent else None), result


def wire(event: dict) -> dict:
    from app.engine.ipc import messages

    return messages.event_to_dict(messages.dict_to_event(event))


def completed(text: str = "A fox bounds through fresh snow.", **extra) -> list[dict]:
    result = {"text": text, "seconds": 1.5, "tokens_generated": 9, "execution_mode": "native", "engine": "zethus-core", **extra}
    return [wire({"event": "job_completed", "job_id": "enh_probe", "result": result}),
            wire({"event": "job_released", "job_id": "enh_probe"})]


def case_a() -> None:
    spec, res = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox", "seed": 0})
    check("A  the client sends a seed of 0 as 0", spec is not None and spec.get("seed") == 0, str(spec))
    spec, _ = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox"})
    check("A  ...and a job without a seed as 42", spec is not None and spec.get("seed") == 42, str(spec))
    spec, _ = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox", "seed": 7})
    check("A  ...and any other seed as itself", spec is not None and spec.get("seed") == 7, str(spec))


def case_b() -> None:
    from fastapi import Response

    from app import main as gateway

    class Hub:
        def __init__(self) -> None:
            self.result = {"text": "A fox bounds through fresh snow.", "seconds": 1.5}

        async def ingest(self, evt: dict) -> None:
            return None

        async def await_progress(self, job_id, fut, idle_s=None, ceiling_s=None):
            return self.result

        def job_progress(self, job_id):
            return {}

        def job_stages(self, job_id):
            return []

    real_state = gateway.state
    queued: list[dict] = []
    state = SimpleNamespace(active_job_id=None, unloading=False, pending_enhancements={}, hub=Hub(),
                            cmd_q=SimpleNamespace(put=queued.append))

    async def ensure_worker() -> bool:
        return True

    state.ensure_worker = ensure_worker
    gateway.state = state
    try:
        for seed, want in ((0, 0), (None, 42), (7, 7)):
            req = gateway.EnhanceRequest(prompt="a fox in the snow", **({} if seed is None else {"seed": seed}))
            asyncio.run(gateway.enhance_prompt_endpoint(req, Response()))
            job = queued[-1]
            check(f"B  the standalone route queues the job with seed {seed!r} as {want}", job.get("seed") == want, str(job.get("seed")))
    finally:
        gateway.state = real_state


def case_c() -> None:
    from app.engine.engine_bridge import prompt_plus_job

    for seed, want in ((0, 0), (None, 42), (7, 7)):
        job = {"job_id": "gen_probe", "prompt": "a fox", "family": "krea2_turbo"}
        if seed is not None:
            job["seed"] = seed
        built = prompt_plus_job(job, "krea2_turbo")
        check(f"C  the inline stage builds the enhance job with seed {seed!r} as {want}", built.get("seed") == want, str(built))


CASES = {"A": case_a, "B": case_b, "C": case_c}

# Each hop reading a 0 as "none" again. Applied to the file, the probe re-run in a subprocess, the file restored.
MUTANTS = {
    "client: a seed of 0 read as none": (
        "app/engine/ipc/native_client.py", '"seed": 42 if job.get("seed") is None else int(job["seed"]),',
        '"seed": int(job.get("seed") or 42),', "A"),
    "standalone route: a seed of 0 read as none": (
        "app/main.py", '"seed": 42 if req.seed is None else req.seed,', '"seed": req.seed or 42,', "B"),
    "inline stage: a seed of 0 read as none": (
        "app/engine/engine_bridge.py", '"seed": 42 if job.get("seed") is None else job["seed"],',
        '"seed": job.get("seed") or 42,', "C"),
}


def run_cases(which: str) -> int:
    for letter in which:
        try:
            CASES[letter]()
        except Exception as exc:  # a seam that is not there yet is a red check, not a crashed probe
            check(f"{letter}  the seam runs", False, f"{type(exc).__name__}: {exc}")
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


def run_mutants() -> int:
    for name, (rel, old, new, case) in MUTANTS.items():
        path = BACKEND / rel
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        if text.count(old) != 1:
            check(f"M. MUTANT [{name}] is still a change the source offers", False, f"{rel}: {text.count(old)} anchors")
            continue
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--only", case],
                                  capture_output=True, text=True, timeout=600)
        finally:
            path.write_bytes(raw)
        reds = [ln for ln in proc.stdout.splitlines() if ln.startswith("FAIL")]
        check(f"M. MUTANT [{name}] turns case {case} red", proc.returncode == 1 and bool(reds), proc.stdout[-300:])
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--only" and argv[1] in CASES:
        return run_cases(argv[1])
    if argv == ["--mutants"]:
        return run_mutants()
    return run_cases("ABC")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
