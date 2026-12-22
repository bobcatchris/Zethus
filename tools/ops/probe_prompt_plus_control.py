"""RED-LIGHT (handoff Section 5, 2026-12-21): a Prompt+ seed of 0 is a seed on every hop, and the Studio's thinking choice
reaches the core as it was chosen - or is refused by name.

A seed of 0 is valid: the core's sampler seeds its generator with it. Every hop wrote ``seed or 42`` (Python's ``or`` reads 0 as
"none"), so a job that asked for 0 ran with 42 - on the standalone route (``main.py``), the inline stage (``engine_bridge.py``) and
the client's spec (``native_client.py``). Three one-line habits, three hops, one wrong seed.

The thinking allowance is the newer traveller, and it is presence-aware: omitted means "the family's default", 0 means "no
thinking", and the two must never meet on the way (a ``None`` that becomes a 0, or a 0 that an ``or`` turns into a default). A core
that never heard of the field cannot be handed one in silence: the client reads the capability first and refuses by name.

  A  the client's spec (``ZethusCoreClient.run_enhance_prompt`` over a scripted event stream): seed 0 is sent as 0 and no seed as
     42; the thinking override is sent when the job names one (0 included) and left out when it does not; an override handed to a
     core without the capability is refused by name, as is one over what the core takes, and no override asks nothing of any core.
  B  the standalone route (``main.py``'s ``enhance_prompt_endpoint``, driven with a stand-in state): the job the worker is handed
     carries the seed and the thinking allowance as they came, and the 200 carries what the core said about the rewrite.
  C  the inline stage (``engine_bridge.prompt_plus_job``): the enhance job built for a generate job carries the job's seed and its
     thinking choice the same way, and the picture: an attached start image, or a Krea reference job's first krea reference
     (never the pose map, which is a skeleton).
  D  the worker's hop (``EngineWorker._enhance_prompt_body``): the job reaches the client as it was queued, and what the core
     answered about the rewrite is carried on to the gateway's record.
  E  the wire (``messages.REGISTRY`` and the codec): ``EnhancePromptSpec`` has the field at number 7; 0 travels as a value and an
     unnamed allowance leaves the frame. ``ipc_wire_test``'s ``enhance_prompt`` case holds the core's end.

Run with ``backend\\.venv\\Scripts\\python.exe tools/ops/probe_prompt_plus_control.py`` (``--mutants`` for the teeth, ``--only A``
for one case). Exit 0 when every check passes. CPU only; no core, no card.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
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

# The capability a core advertises when it takes a thinking allowance: its value is the most it takes.
THINKING_CAP = "prompt.enhancer.thinking"
NEW_CORE = {"commands": "generate,cancel,settings,ping,shutdown,enhance_prompt", THINKING_CAP: "512"}
OLD_CORE = {"commands": "generate,cancel,settings,ping,shutdown,enhance_prompt"}


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def drive_client(events: list[dict], job: dict, capabilities: dict[str, str] | None = None):
    """Run the real run_enhance_prompt over a scripted event stream; returns (captured spec, result or the exception raised)."""
    from app.engine.ipc.native_client import ZethusCoreClient

    client = object.__new__(ZethusCoreClient)
    client.dropped_foreign_events = 0
    client.capabilities = dict(capabilities if capabilities is not None else NEW_CORE)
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


def refused(spec, raised, word: str) -> bool:
    """A refusal by name: nothing was sent, and the exception says what was wrong."""
    from app.engine.ipc.native_client import JobRejected

    return isinstance(raised, JobRejected) and word in str(raised) and spec is None


def case_a() -> None:
    spec, res = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox", "seed": 0})
    check("A  the client sends a seed of 0 as 0", spec is not None and spec.get("seed") == 0, str(spec))
    spec, _ = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox"})
    check("A  ...and a job without a seed as 42", spec is not None and spec.get("seed") == 42, str(spec))
    spec, _ = drive_client(completed(), {"job_id": "enh_probe", "prompt": "a fox", "seed": 7})
    check("A  ...and any other seed as itself", spec is not None and spec.get("seed") == 7, str(spec))

    # the thinking allowance: present when named, 0 included; absent otherwise
    job = {"job_id": "enh_probe", "prompt": "a fox"}
    spec, _ = drive_client(completed(), {**job, "thinking_tokens": 0})
    check("A  a job that names no thinking (0) sends thinking_tokens 0", spec is not None and spec.get("thinking_tokens") == 0, str(spec))
    spec, _ = drive_client(completed(), {**job, "thinking_tokens": 64})
    check("A  ...and one of 64 sends 64", spec is not None and spec.get("thinking_tokens") == 64, str(spec))
    spec, _ = drive_client(completed(), job)
    check("A  a job that names none sends no thinking field at all", spec is not None and "thinking_tokens" not in spec, str(spec))
    # a core that cannot take it is not handed one in silence
    spec, raised = drive_client(completed(), {**job, "thinking_tokens": 0}, OLD_CORE)
    check("A  a choice handed to a core that does not take one is refused by name, and nothing is sent", refused(spec, raised, "thinking"),
          f"sent={spec} raised={raised!r}")
    spec, raised = drive_client(completed(), {**job, "thinking_tokens": 128}, {**NEW_CORE, THINKING_CAP: "64"})
    check("A  an allowance over what the core takes is refused by name", refused(spec, raised, "outside"), f"sent={spec} raised={raised!r}")
    spec, _ = drive_client(completed(), job, OLD_CORE)
    check("A  a job that names none asks nothing of an older core", spec is not None and "thinking_tokens" not in spec, str(spec))
    # what the core says about the rewrite is carried on, counts and never a thought
    _, res = drive_client(completed(rewritten=False, thinking_tokens=17, answer_tokens=0, thinking_end="capped", decoder="device"), job)
    check("A  the core's facts about the rewrite reach the caller",
          isinstance(res, dict) and res.get("rewritten") is False and res.get("thinking_tokens") == 17
          and res.get("thinking_end") == "capped" and res.get("decoder") == "device", str(res))


def case_b() -> None:
    from fastapi import Response

    from app import main as gateway

    class Hub:
        def __init__(self) -> None:
            self.result = {"text": "A fox bounds through fresh snow.", "seconds": 1.5, "rewritten": True,
                           "thinking_tokens": 3, "answer_tokens": 9, "thinking_end": "natural", "decoder": "device"}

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
    answers: list[dict] = []
    state = SimpleNamespace(active_job_id=None, unloading=False, pending_enhancements={}, hub=Hub(),
                            cmd_q=SimpleNamespace(put=queued.append))

    async def ensure_worker() -> bool:
        return True

    state.ensure_worker = ensure_worker
    gateway.state = state
    try:
        for seed, want in ((0, 0), (None, 42), (7, 7)):
            req = gateway.EnhanceRequest(prompt="a fox in the snow", **({} if seed is None else {"seed": seed}))
            answers.append(asyncio.run(gateway.enhance_prompt_endpoint(req, Response())))
            job = queued[-1]
            check(f"B  the standalone route queues the job with seed {seed!r} as {want}", job.get("seed") == want, str(job.get("seed")))
        for thinking in (0, 64, None):
            req = gateway.EnhanceRequest(prompt="a fox in the snow", **({} if thinking is None else {"thinking_tokens": thinking}))
            asyncio.run(gateway.enhance_prompt_endpoint(req, Response()))
            job = queued[-1]
            named = "thinking_tokens" in job
            check(f"B  the standalone route queues thinking_tokens {thinking!r} only when named (0 is named)",
                  named == (thinking is not None) and job.get("thinking_tokens") == thinking, str(job.get("thinking_tokens")))
        for bad in (-1, 513):
            queued_before = len(queued)
            try:
                asyncio.run(gateway.enhance_prompt_endpoint(gateway.EnhanceRequest(prompt="a fox", thinking_tokens=bad), Response()))
                check(f"B  the standalone route refuses thinking_tokens {bad} before anything is queued", False, "it was accepted")
            except Exception as exc:  # pydantic's validation error (the route answers 422)
                check(f"B  the standalone route refuses thinking_tokens {bad} before anything is queued",
                      type(exc).__name__ == "ValidationError" and len(queued) == queued_before, repr(exc)[:200])
        answer = answers[0]
        check("B  the 200 carries what the core said about the rewrite",
              answer.get("rewritten") is True and answer.get("thinking_tokens") == 3 and answer.get("answer_tokens") == 9
              and answer.get("thinking_end") == "natural" and answer.get("decoder") == "device", str(answer))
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
    for thinking in (0, 64, None):
        job = {"job_id": "gen_probe", "prompt": "a fox", "family": "krea2_turbo"}
        if thinking is not None:
            job["thinking_tokens"] = thinking
        built = prompt_plus_job(job, "krea2_turbo")
        named = "thinking_tokens" in built
        check(f"C  the inline stage carries thinking_tokens {thinking!r} only when named (0 is named)",
              named == (thinking is not None) and built.get("thinking_tokens") == thinking, str(built))
    # Krea 2 Edit / Style Reference jobs carry their picture in krea_ref_images (not image_b64 / image_path): the inline
    # writer reads the first reference, like the standalone route's control picture. The pose map is a rendered OpenPose
    # skeleton, not the subject, and is not handed to the writer.
    job = {"job_id": "gen_probe", "prompt": "make her wear a red scarf", "family": "krea_noct",
           "krea_ref_images": ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"], "krea_ref_mode": "KI"}
    built = prompt_plus_job(job, "krea_noct")
    check("C  the inline stage hands the first Krea reference to the writer as the image (text_image)",
          built.get("mode") == "text_image" and built.get("image") == "data:image/png;base64,AAAA", str(built))
    job = {"job_id": "gen_probe", "prompt": "a fox", "family": "krea2_turbo",
           "image_path": "/outputs/images/start.png", "krea_ref_images": ["/outputs/images/ref.png"]}
    built = prompt_plus_job(job, "krea2_turbo")
    check("C  an explicit start image stays the writer's picture over the Krea reference",
          built.get("mode") == "text_image" and built.get("image") == "/outputs/images/start.png", str(built))
    job = {"job_id": "gen_probe", "prompt": "a fox", "family": "krea_noct",
           "krea_pose_image": "data:image/png;base64,PPPP", "krea_pose_mode": "V"}
    built = prompt_plus_job(job, "krea_noct")
    check("C  the Krea pose map is not handed to the writer (a skeleton, not the subject)",
          built.get("mode") == "text" and built.get("image") is None, str(built))
    job = {"job_id": "gen_probe", "prompt": "a fox", "family": "krea_noct", "krea_ref_images": []}
    built = prompt_plus_job(job, "krea_noct")
    check("C  no reference: a text-only rewrite", built.get("mode") == "text" and built.get("image") is None, str(built))


def case_d() -> None:
    from app.engine import ipc as ipc_pkg
    from app.engine import worker as worker_mod

    seen: list[dict] = []

    class Core:
        capabilities = dict(NEW_CORE)

        @classmethod
        def connect(cls, timeout_s=None):
            return cls()

        def run_enhance_prompt(self, job, *, emit=None, cancel_flag=None, timeout_s=None):
            seen.append(dict(job))
            return {"text": "a fox in the snow", "seconds": 0.0, "rewritten": False, "thinking_tokens": 0, "answer_tokens": 0,
                    "thinking_end": "none", "decoder": "scalar", "execution_mode": "native", "engine": "zethus-core"}

        def close(self):
            pass

    real_client = ipc_pkg.ZethusCoreClient
    ipc_pkg.ZethusCoreClient = Core
    try:
        w = object.__new__(worker_mod.EngineWorker)
        w.emit = lambda e: None
        job = {"job_id": "enh_probe", "prompt": "a fox in the snow", "mode": "text", "seed": 0, "thinking_tokens": 0}
        record = w._enhance_prompt_body(job, threading.Event(), None)
    finally:
        ipc_pkg.ZethusCoreClient = real_client
    check("D  the worker hands the client the job as it was queued (seed 0, thinking 0)",
          seen and seen[0].get("seed") == 0 and seen[0].get("thinking_tokens") == 0, str(seen))
    check("D  the job record carries what the core said: not a rewrite, the counts, how it ended, which decode",
          record.get("rewritten") is False and record.get("thinking_tokens") == 0 and record.get("answer_tokens") == 0
          and record.get("thinking_end") == "none" and record.get("decoder") == "scalar", str(record))
    check("D  ...and no thought: the record holds the answer's text and counts only",
          set(record) <= {"text", "seconds", "tokens", "execution_mode", "engine", "load_seconds", "rewritten", "thinking_tokens",
                          "answer_tokens", "thinking_end", "decoder"}, str(sorted(record)))


def case_e() -> None:
    from app.engine.ipc import messages, wire

    fields = messages.REGISTRY["EnhancePromptSpec"]
    # "I" is the codec's integer with explicit presence (the twin of the vram fields' "D"): a named 0 is written, where a plain "i"
    # leaves a zero out like a default - which would turn "no thinking" back into "the family's own" between the queue and the core
    check("E  EnhancePromptSpec has thinking_tokens at number 7, written with explicit presence", fields.get(7) == ("thinking_tokens", "I"),
          str(fields))
    base = {"prompt": "a fox", "mode": "text", "seed": 0, "family": "krea2_turbo", "generation_kind": "image"}
    plain = wire.encode_message(messages.REGISTRY, "Command", {"enhance_prompt": base})
    named = wire.encode_message(messages.REGISTRY, "Command", {"enhance_prompt": {**base, "thinking_tokens": 0}})
    back = wire.decode_message(messages.REGISTRY, "Command", named)["enhance_prompt"]
    check("E  0 travels as a value and reads back as 0", back.get("thinking_tokens") == 0, str(back))
    # the seed beside it is a plain integer: its 0 is left out like a default, and the core reads an absent seed as 0, so it needs
    # no explicit presence of its own (the difference between "no thinking" and "not named" is what the thinking field carries)
    check("E  ...while a seed of 0 rides as the default (the core reads an absent seed as 0)", "seed" not in back, str(back))
    check("E  ...and the frame is longer than the one of a request that names none", len(named) > len(plain), f"{len(named)} vs {len(plain)}")
    check("E  a request that names none reads back with no thinking field",
          "thinking_tokens" not in wire.decode_message(messages.REGISTRY, "Command", plain)["enhance_prompt"])


CASES = {"A": case_a, "B": case_b, "C": case_c, "D": case_d, "E": case_e}

# Each hop reading a 0 as "none" again, or inventing a thinking field. Applied to the file, the probe re-run in a subprocess, the
# file restored.
MUTANTS = {
    "client: a seed of 0 read as none": (
        "app/engine/ipc/native_client.py", '"seed": 42 if job.get("seed") is None else int(job["seed"]),',
        '"seed": int(job.get("seed") or 42),', "A"),
    "client: the thinking choice dropped": (
        "app/engine/ipc/native_client.py", '            spec["thinking_tokens"] = thinking\n', '', "A"),
    "client: a thinking choice sent to a core that cannot take it": (
        "app/engine/ipc/native_client.py", '            if not most.isdigit():\n', '            if False:\n', "A"),
    "client: a seed of 0 on a job that names none": (
        "app/engine/ipc/native_client.py", '"seed": 42 if job.get("seed") is None else int(job["seed"]),',
        '"seed": int(job.get("seed") or 0),', "A"),
    "standalone route: a seed of 0 read as none": (
        "app/main.py", '"seed": 42 if req.seed is None else req.seed,', '"seed": req.seed or 42,', "B"),
    "standalone route: the thinking choice dropped": (
        "app/main.py", '        **({"thinking_tokens": req.thinking_tokens} if req.thinking_tokens is not None else {}),\n', '', "B"),
    "standalone route: a thinking field on a request that names none": (
        "app/main.py", '        **({"thinking_tokens": req.thinking_tokens} if req.thinking_tokens is not None else {}),\n',
        '        "thinking_tokens": 0,\n', "B"),
    "inline stage: a seed of 0 read as none": (
        "app/engine/engine_bridge.py", '"seed": 42 if job.get("seed") is None else job["seed"],',
        '"seed": job.get("seed") or 42,', "C"),
    "inline stage: the thinking choice dropped": (
        "app/engine/engine_bridge.py", '        enhance["thinking_tokens"] = int(job["thinking_tokens"])\n', '', "C"),
    "inline stage: a thinking field on a job that names none": (
        "app/engine/engine_bridge.py", '    if job.get("thinking_tokens") is not None:\n        enhance["thinking_tokens"]',
        '    if True:\n        enhance["thinking_tokens"]', "C"),
    "inline stage: the Krea reference dropped": (
        "app/engine/engine_bridge.py", '            image = refs[0]\n', '', "C"),
    "inline stage: the Krea reference beats an explicit start image": (
        "app/engine/engine_bridge.py", '    if not image:\n', '    if True:\n', "C"),
    "worker: the core's facts about the rewrite dropped": (
        "app/engine/worker.py", '        for key in ("rewritten", "thinking_tokens", "answer_tokens", "thinking_end", "decoder"):\n',
        '        for key in ():\n', "D"),
    "wire: the thinking field at the wrong number": (
        "app/engine/ipc/messages.py", '        7: ("thinking_tokens", "I"),', '        8: ("thinking_tokens", "I"),', "E"),
    "wire: the thinking field as a plain integer (a named 0 left out like a default)": (
        "app/engine/ipc/messages.py", '        7: ("thinking_tokens", "I"),', '        7: ("thinking_tokens", "i"),', "E"),
    "wire codec: an explicit integer written only when it is nonzero": (
        "app/engine/ipc/wire.py", "        out += _tag(number, _WT_VARINT) + encode_varint(int(value) & _U64)",
        "        if int(value):\n            out += _tag(number, _WT_VARINT) + encode_varint(int(value) & _U64)", "E"),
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
    # A mutant is a same-size edit of a source file, put back a moment later. Python's bytecode cache judges a .pyc by the source's
    # size and its mtime to the second, so a mutant cached by its own run, or a source restored within the same second, can leave a
    # stale .pyc behind: the file on disk reads right and every later import reads the mutant (seen once on 2026-12-21). So the
    # mutant's process writes no bytecode, and the source is put back only once the clock has left the second it was changed in.
    import os
    import time
    mutant_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name, (rel, old, new, case) in MUTANTS.items():
        path = BACKEND / rel
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        crlf = "\r\n" in text
        flat = text.replace("\r\n", "\n")
        if flat.count(old) != 1:
            check(f"M. MUTANT [{name}] is still a change the source offers", False, f"{rel}: {flat.count(old)} anchors")
            continue
        changed = flat.replace(old, new)
        changed_at = time.time()
        try:
            path.write_bytes((changed.replace("\n", "\r\n") if crlf else changed).encode("utf-8"))
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--only", case],
                                  capture_output=True, text=True, timeout=600, env=mutant_env)
        finally:
            while time.time() < changed_at + 1.05:  # a different second than the change: no cache of the mutant can match
                time.sleep(0.02)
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
    return run_cases("ABCDE")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
