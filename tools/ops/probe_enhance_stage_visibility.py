"""Z-416 clause 4, the read: can anyone SEE that a cold Prompt+ load was named, on a call that answered 200?

Z-416's done-when ends: "W4's cold Prompt+ leg ... returns a prompt with the load named in `last_stage`". The three hand receipts of the cold
leg (`20261103-075129`, `080852`, `085330_w4_prompt_cold_fresh2.json`) are HTTP 200 and carry no `last_stage` and no stage text (their body is cut
at 500 characters), and no events file on disk holds the words "loading prompt enhancer". This probe reads why, from the gateway's own code,
without a card: it drives the real `TelemetryHub` (`backend/app/ws/telemetry.py`) with the events the enhance job emits (`worker.py`
`_enhance_prompt_body`: `stage_changed` notes, the heartbeat's `stage_changed` beats, `step_progress` token titles) and reads what a client and
the 200's `last_stage` (`main.py`, built from `hub.job_progress`) could see.

  [PIN]      what the gateway does today, asserted, so a change is a decision and the mutants turn it red
  [FINDING]  what clause 4 (and the Studio's stage line, `frontend/src/lib/enhanceProgress.ts`) needs and the gateway does not give;
             printed, not failed; `--strict` fails on each, so it is red today and green when the gateway gives them

  A  the hub's progress record follows the last event of the job (the idle clock and the 504's "last stage" depend on it)
  B  a client connected to the socket receives `step_progress` of the job (control) and does NOT receive `enhance_started` or `stage_changed`
  C  after a load followed by token progress, the stage the 200 would name is the token stage, not the load

Run with `backend\\.venv\\Scripts\\python.exe tools/ops/probe_enhance_stage_visibility.py [--strict]`. CPU only.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

PINS: list[tuple[str, bool]] = []
FINDINGS: list[tuple[str, bool]] = []
LOAD = "Prompt+: loading prompt enhancer"
HEARTBEAT = f"{LOAD} (still working, 10 s)"
TOKENS = "Prompt+: writing"


def pin(name: str, ok: bool, detail: str = "") -> bool:
    PINS.append((name, bool(ok)))
    print(f"[{'PIN ' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def finding(name: str, given: bool, detail: str = "") -> bool:
    FINDINGS.append((name, bool(given)))
    print(f"[{'OK  ' if given else 'FIND'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return given


def load_hub_class(edit: tuple[str, str] | None):
    import app.ws  # noqa: F401
    path = BACKEND / "app" / "ws" / "telemetry.py"
    text = path.read_text(encoding="utf-8")
    if edit:
        assert text.count(edit[0]) == 1, edit[0][:60]
        text = text.replace(*edit)
    spec = importlib.util.spec_from_loader("app.ws.telemetry_probe", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__, module.__package__ = str(path), "app.ws"
    exec(compile(text, str(path), "exec"), module.__dict__)
    return module.TelemetryHub


MUTANTS = {
    "progress not kept": (('        stage = evt.get("stage") or evt.get("title") or evt.get("event") or ""', '        stage = ""'), "A", "the hub forgets each event's stage"),
    "stage events forwarded": (('"step_progress", "vram", "vram_violation",', '"step_progress", "stage_changed", "enhance_started", "vram", "vram_violation",'), "B",
                               "stage_changed and enhance_started added to the forwarded set"),
}


async def run(edit) -> None:
    Hub = load_hub_class(edit)
    hub = Hub()
    client = object()
    inbox: asyncio.Queue = asyncio.Queue()
    hub._clients[client] = inbox
    job = "zethus_job_enh_probe"
    await hub.ingest({"event": "enhance_started", "job_id": job, "stage": "queued"})
    await hub.ingest({"event": "stage_changed", "job_id": job, "stage": LOAD})
    await hub.ingest({"event": "stage_changed", "job_id": job, "heartbeat": True, "stage": HEARTBEAT})
    seen_before_tokens = [p for kind, p in list(inbox._queue) if kind == "text"]
    await hub.ingest({"event": "step_progress", "job_id": job, "step": 1, "total_steps": 40, "unit": "tokens", "stage": TOKENS})
    got = [p for kind, p in list(inbox._queue) if kind == "text"]
    seen_kinds = [p.get("event") for p in got]
    progress = hub.job_progress(job)
    pin("A. the hub's progress record is the job's LAST event: after the load and a beat and a token step it reads the token stage",
        progress.get("stage") == TOKENS, f"{progress.get('stage')!r}")
    pin("B. a connected client receives the job's `step_progress` (control)", "step_progress" in seen_kinds, str(seen_kinds))
    pin("B. ...and receives neither `enhance_started` nor `stage_changed`: nothing of the load or its beats is on the socket",
        "enhance_started" not in seen_kinds and "stage_changed" not in seen_kinds and not seen_before_tokens, str(seen_kinds))
    finding("clause 4. the stage the 200 names (`last_stage`, from `hub.job_progress`) still names the load once tokens have started",
            "load" in str(progress.get("stage")).lower(), f"last_stage would read {progress.get('stage')!r}")
    finding("clause 4. a client can follow the job during the wait: the id announcement `enhance_started` reaches the socket "
            "(`main.py` says it does; it is not in `_TELEMETRY_EVENTS`)", "enhance_started" in seen_kinds, str(seen_kinds))
    finding("clause 4. the load's stage and the heartbeat's beats reach the socket (`frontend/src/lib/enhanceProgress.ts` waits for them)",
            "stage_changed" in seen_kinds, str(seen_kinds))
    src = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
    call = src.index("result = await state.hub.await_progress(job_id, fut")
    answer = src[call:src.index("except (RuntimeError, asyncio.TimeoutError)", call)]
    pin("A. the 200's body builds `last_stage` from the hub's last stage and from nothing longer",
        '"last_stage": (state.hub.job_progress(job_id) or {}).get("stage", "")' in answer, "")
    finding("clause 4. the 200 carries the stages the job went through (a trail), so a load that was followed by tokens is still named",
            any(k in answer for k in ('"stages"', '"stage_trail"', "job_stages(")), "no trail key in the answer")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--mutant", default=None)
    ap.add_argument("--no-mutants", action="store_true")
    args = ap.parse_args()
    asyncio.run(run(MUTANTS[args.mutant][0] if args.mutant else None))
    red = [n for n, ok in PINS if not ok]
    open_findings = [n for n, given in FINDINGS if not given]
    print(f"\npins: {len(PINS) - len(red)} of {len(PINS)} hold; findings: {len(open_findings)} of {len(FINDINGS)} not yet given")
    if args.mutant:
        print("RED: " + ",".join(sorted({n.split('.')[0] for n in red})))
        return 1 if red else 0
    if not args.no_mutants:
        print("\n-- mutants")
        for name, (_, case, why) in MUTANTS.items():
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name], capture_output=True, text=True, timeout=120)
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RED:")), "RED: ")
            reds = set(filter(None, line.split(":", 1)[1].strip().split(",")))
            pin(f"M. MUTANT [{name}: {why}] turns case {case} red", proc.returncode == 1 and case in reds, f"red {sorted(reds)}")
        red = [n for n, ok in PINS if not ok]
    print("ALL PINS HOLD" if not red else f"{len(red)} PIN(S) RED")
    if red:
        return 1
    return 1 if (args.strict and open_findings) else 0


if __name__ == "__main__":
    sys.exit(main())
