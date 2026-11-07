"""CPU probe (hygiene only): Z-672, the prompt enhancer reads the catalogue's kind, not a key no catalogue entry carries.

No worker, no lease, no GPU. The real enhance endpoint runs under asyncio with the gateway's state replaced by a fake that
captures the command it queues. The catalogue entries are what engine_bridge.describe_model returns for real checkpoint ids,
so the probe sees the shape the gateway sees.

  A  the catalogue shape: describe_model on real ids names "kind" and carries no "generation_kind" (the premise of the fix)
  B  the endpoint: each real entry queues the kind its family has ("video" for a video family, "image" for an image family),
     with its engine family, and the worker's key generation_kind carries it
  C  fallbacks: a caller's entry that names only generation_kind still reaches "video"; an unknown checkpoint, a LoRA entry and
     no model id all stay "image"
  D  source pins: main.py reads the catalogue kind and no longer reads the wrong key alone; the worker still reads
     job["generation_kind"], so the queued key must stay

    python tools/ops/probe_z672_enhance_kind.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app import main                                   # noqa: E402
from app.engine import engine_bridge                   # noqa: E402

MAIN_SRC = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
WORKER_SRC = (BACKEND / "app" / "engine" / "worker.py").read_text(encoding="utf-8")

FAILS = 0
PASSES = 0


def show(label, ok, detail=""):
    global FAILS, PASSES
    if ok:
        PASSES += 1
    else:
        FAILS += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# the checkpoint each family's loader reads (engine_bridge._main_checkpoint), with the folder it sits in
REAL = {
    "ltx25_distilled": ("ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "ltx_video", "video"),
    "wan22": ("wan2.2_image2video_14b_high_quanto_mbf16_int8", "wan_2_2", "video"),
    "qwen21_noctq": ("noctq_v4_int8_convrot", "qwen_2_1", "image"),
}


def catalogue_entry(model_id: str, folder: str) -> dict:
    """The row _discover_models builds for a file: describe_model spread into it, as main.py does."""
    return {"model_id": model_id, "file": model_id + ".safetensors", "relative_path": f"{folder}/{model_id}.safetensors",
            "family": folder, "quant": None, "size_gb": 0.0, **engine_bridge.describe_model(model_id, folder)}


class _Queue:
    def __init__(self):
        self.sent: list[dict] = []

    def put(self, cmd):
        self.sent.append(cmd)


class _Hub:
    async def ingest(self, event):
        return None

    async def await_progress(self, job_id, fut, idle_s, ceiling_s):
        return {"text": "an enhanced prompt", "seconds": 0.0}

    def job_progress(self, job_id):
        return {"stage": "done"}

    def job_stages(self, job_id):
        return ["done"]


class _State:
    def __init__(self):
        self.active_job_id = None
        self.unloading = False
        self.pending_enhancements: dict = {}
        self.cmd_q = _Queue()
        self.hub = _Hub()

    async def ensure_worker(self):
        return True

    def unavailable_detail(self):
        return "unavailable"


class _Response:
    def __init__(self):
        self.headers: dict = {}


def queued_command(model_id: str | None, entry: dict | None) -> dict:
    """The command the endpoint queues for a request naming model_id, with the catalogue given as entry."""
    state = _State()
    saved_state, saved_discover = main.state, main._discover_models
    main.state = state
    main._discover_models = lambda: [entry] if entry is not None else []
    try:
        req = main.EnhanceRequest(prompt="a cat on a roof", model_id=model_id)
        asyncio.run(main.enhance_prompt_endpoint(req, _Response()))
    finally:
        main.state, main._discover_models = saved_state, saved_discover
    assert len(state.cmd_q.sent) == 1, state.cmd_q.sent
    return state.cmd_q.sent[0]


print("# A. the catalogue shape (describe_model on real ids)")
entries = {}
for key, (mid, folder, want) in REAL.items():
    entry = catalogue_entry(mid, folder)
    entries[key] = entry
    show(f"{key}: describe_model names kind {want!r}", entry.get("kind") == want, f"kind={entry.get('kind')!r}")
    show(f"{key}: the runnable loader exists, so the enhancer is reached", entry.get("runnable") is True,
         f"runnable={entry.get('runnable')!r} engine_family={entry.get('engine_family')!r}")
    show(f"{key}: the catalogue entry carries no generation_kind (the premise)", "generation_kind" not in entry)

print("\n# B. the endpoint queues the kind the family has")
for key, (mid, folder, want) in REAL.items():
    entry = entries[key]
    cmd = queued_command(mid, entry)
    show(f"{key}: the worker's generation_kind is {want!r}", cmd.get("generation_kind") == want,
         f"generation_kind={cmd.get('generation_kind')!r}")
    show(f"{key}: the queued family is the engine family", cmd.get("family") == entry["engine_family"],
         f"family={cmd.get('family')!r}")
    show(f"{key}: the command is an enhance_prompt job", cmd.get("cmd") == "enhance_prompt" and cmd.get("kind") == "enhance_prompt")

print("\n# C. fallbacks: the old key still reaches video; the rest stays image")
legacy = {"model_id": "legacy_clip", "runnable": True, "engine_family": "ltx25_distilled", "generation_kind": "video"}
cmd = queued_command("legacy_clip", legacy)
show("a caller entry that names only generation_kind='video' still reaches video", cmd.get("generation_kind") == "video",
     f"generation_kind={cmd.get('generation_kind')!r}")

unknown = catalogue_entry("some_unlisted_stem", "general")
cmd = queued_command("some_unlisted_stem", unknown)
show("an unknown checkpoint (kind None) stays image", cmd.get("generation_kind") == "image",
     f"kind={unknown.get('kind')!r} -> generation_kind={cmd.get('generation_kind')!r}")

lora = catalogue_entry("some_lora_file", "loras")
cmd = queued_command("some_lora_file", lora)
show("a LoRA entry (kind 'lora') stays image, not a third kind on the wire", cmd.get("generation_kind") == "image",
     f"kind={lora.get('kind')!r} -> generation_kind={cmd.get('generation_kind')!r}")

cmd = queued_command(None, None)
show("no model id: image, with the default family", cmd.get("generation_kind") == "image"
     and cmd.get("family") == "qwen21_turbo", f"generation_kind={cmd.get('generation_kind')!r} family={cmd.get('family')!r}")

print("\n# D. source pins")
show("main.py reads the catalogue kind, with generation_kind as the fallback",
     'entry_kind = entry.get("kind") or entry.get("generation_kind")' in MAIN_SRC)
show("main.py no longer reads generation_kind alone in the enhancer",
     'kind = entry.get("generation_kind") or kind' not in MAIN_SRC)
show("the worker still reads job['generation_kind'], so the queued key must stay",
     'job.get("generation_kind", "image")' in WORKER_SRC)

print(f"\n({PASSES} passed, {FAILS} failed)")
sys.exit(1 if FAILS else 0)
