"""Z-416 clause 4, the read: can anyone SEE that a cold Prompt+ load was named, on a call that answered 200?

Z-416's done-when ends: "W4's cold Prompt+ leg ... returns a prompt with the load named in `last_stage`". The three hand receipts of the cold
leg (`20261103-075129`, `080852`, `085330_w4_prompt_cold_fresh2.json`) are HTTP 200 and carry no `last_stage` and no stage text (their body is cut
at 500 characters), and no events file on disk holds the words "loading prompt enhancer". This probe reads why, from the gateway's own code,
without a card: it drives the real `TelemetryHub` (`backend/app/ws/telemetry.py`) with the events the enhance job emits (`worker.py`
`_enhance_prompt_body`: `stage_changed` notes, the heartbeat's `stage_changed` beats, `step_progress` token titles) and reads what a client and
the 200's `last_stage` (`main.py`, built from `hub.job_progress`) could see.

  [PIN]      what the gateway does today, asserted, so a change is a decision and the mutants turn it red
  [FINDING]  (none left since Z-463: the four findings of the first version are pins below)  what clause 4 needs and the gateway does not give;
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
    "stage events not forwarded": (('    "stage_changed", "enhance_started",\n', ''), "B", "stage_changed and enhance_started left out of the forwarded set"),
    "beat not folded": (('_BEAT_SUFFIX.sub("", str(named))', 'str(named)'), "C", "a heartbeat counted as a new stage"),
    "no cap": (('len(trail) < STAGES_KEPT', 'True'), "C", "the trail grows without a bound"),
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
    late = asyncio.Queue()                                    # a client that connects after every event above
    hub._clients[object()] = late
    late_seen = [p for kind, p in list(late._queue) if kind == "text"]
    late_kinds = [p.get("event") for p in late_seen]
    pin("A. the hub's progress record is the job's LAST event: after the load and a beat and a token step it reads the token stage",
        progress.get("stage") == TOKENS, f"{progress.get('stage')!r}")
    pin("B. a connected client receives the job's `step_progress` (control)", "step_progress" in seen_kinds, str(seen_kinds))
    pin("B. Z-463: the id announcement `enhance_started` and the load's `stage_changed` and its beat reach the socket, in order, before the tokens",
        seen_kinds == ["enhance_started", "stage_changed", "stage_changed", "step_progress"], str(seen_kinds))
    pin("B. ...each carrying the job's id and its stage text (`frontend/src/lib/enhanceProgress.ts` lines 15 to 18 wait for exactly that)",
        all(p.get("job_id") == job for p in got) and [p.get("stage") for p in got if p.get("event") == "stage_changed"] == [LOAD, HEARTBEAT],
        str([p.get("stage") for p in got]))
    pin("B. a socket that connects AFTER those events replays none of them: no stale stage reaches a late client (the hub keeps job records, "
        "not stages, for a snapshot)", late_seen == [] and "stage_changed" not in late_kinds and "enhance_started" not in late_kinds,
        f"late client got {late_kinds}")
    pin("C. the trail is the distinct stages in the order named, the beat folded into its stage: queued, the load, the tokens",
        hub.job_stages(job) == ["queued", LOAD, TOKENS], str(hub.job_stages(job)))
    finding("clause 4. the load is still named once tokens have started (the 200's `stages` holds it; `last_stage` is the last stage, unchanged)",
            LOAD in hub.job_stages(job) and "load" not in str(progress.get("stage")).lower(), f"stages {hub.job_stages(job)}")
    for i in range(20):
        await hub.ingest({"event": "stage_changed", "job_id": "cap", "stage": f"stage {i}"})
    await hub.ingest({"event": "vram", "job_id": "cap", "vram_dedicated_mb": 1.0})
    pin("C. the trail is capped at 8 stages and an event with no stage text (a vram reading) adds none",
        hub.job_stages("cap") == [f"stage {i}" for i in range(8)], str(hub.job_stages("cap")))
    pin("C. a job that named no stage has an empty trail (never a made-up one)", hub.job_stages("nobody") == [], "")
    src = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
    call = src.index("result = await state.hub.await_progress(job_id, fut")
    answer = src[call:src.index("except (RuntimeError, asyncio.TimeoutError)", call)]
    pin("A. the 200's body builds `last_stage` from the hub's last stage and from nothing longer",
        '"last_stage": (state.hub.job_progress(job_id) or {}).get("stage", "")' in answer, "")
    pin("C. the 200 carries the trail (`stages`) beside `last_stage`", '"stages": state.hub.job_stages(job_id)' in answer, "")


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
