"""CPU-only: does the native core's door admit the job the gateway really builds? (no GPU, no lease)

The job is made the way backend/app/main.py makes it (GenerateRequest's own defaults, the same key mapping as its
cmd_q.put at the /api/v1/generate handler), plus what engine_bridge.hybrid_prestage adds (the staged-text path),
then turned into the wire spec by the repo's own ZethusCoreClient._generate_spec and sent to a host-backend core
on its own pipe base. Only the first verdict is read: job_rejected (with its reason) or job_started. The core is
then left to the caller to kill; nothing heavy is waited for. This is the check that found the three door and
relay defects of 2026-10-29 (denoising_strength 1.0, camera_motion "static", the path-carrying latent_frame event)
before any GPU time was spent.

usage: door_check.py [--camera MOVE] [--strength X] [--lora ID[:WEIGHT] ...] [--watch S] [--staged PATH]
       (run while a core serves pipe base zethus-door; door.ps1 does that for a list of cases)

--lora (Z-205) names an adapter in ckpts/loras the way the Studio's `loras` list does (a plain file name, weight -1.0 to
2.0, default 1.0; repeat for up to three). The request then goes the whole way a gateway job goes: GenerateRequest
validates it, the client's resolver turns the name into the absolute file the descriptor carries, and the core's door
judges the descriptor. A name the store does not hold is refused by the gateway's own resolver before the core is
asked (the verdict says so); one the door refuses comes back as the core's own sentence."""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
from app.engine.ipc import native_client as nc  # noqa: E402
from app.main import GenerateRequest  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--camera", default=None, help="override camera_motion (default: the request model's own)")
ap.add_argument("--strength", type=float, default=None, help="override denoising_strength (default: the request model's)")
ap.add_argument("--lora", action="append", default=[], metavar="ID[:WEIGHT]",
                help="an adapter from ckpts/loras, as the Studio names it (repeat for up to three); default weight 1.0")
ap.add_argument("--watch", type=float, default=0.0, help="after admission keep reading events this many seconds (no cancel)")
ap.add_argument("--staged", default=None,
                help="the staged-text safetensors path to hand over (default: the newest one under Temp/ipc_staging or the text cache, "
                     "else a placeholder: the door reads only that the path is named, the file is read after admission)")
args = ap.parse_args()

MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
PROMPT = ("a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, "
          "warm rim light, fine dust in the air")


def staged_path() -> str:
    if args.staged:
        return args.staged
    # a finished job's staging directory is removed since Z-241, so the text cache holds the staged files that last
    candidates = [*(ROOT / "Temp" / "ipc_staging").glob("*/text_hidden_states.safetensors"),
                  *(ROOT / "Temp" / "ipc_text_cache").glob("*/*/text_hidden_states.safetensors")]
    found = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    return str(found[0]) if found else str(ROOT / "Temp" / "ipc_staging" / "door-check" / "text_hidden_states.safetensors")


fields = dict(model_id=MODEL, prompt=PROMPT, resolution="640x384", frames=17, steps=8, seed=424242)
if args.camera is not None:
    fields["camera_motion"] = args.camera
if args.strength is not None:
    fields["denoising_strength"] = args.strength
if args.lora:
    fields["loras"] = []
    for text in args.lora:                      # ID[:WEIGHT], the runner's own spelling (run_generation_test.parse_lora)
        name, sep, tail = text.strip().rpartition(":")
        if not sep:
            name, tail = text.strip(), None
        fields["loras"].append({"id": name, "weight": 1.0 if tail is None else float(tail)})
req = GenerateRequest(**fields)

# the mapping of backend/app/main.py (the generate handler's cmd_q.put), key for key
job = {"cmd": "generate", "job_id": "door-check", "model_id": req.model_id, "prompt": req.prompt,
       "negative_prompt": req.negative_prompt, "steps": req.steps, "resolution": req.resolution, "seed": req.seed,
       "cfg": req.cfg, "denoising_strength": req.denoising_strength, "teacache": req.teacache,
       "scratch_mb": req.scratch_mb, "frames": req.frames, "format": req.format,
       "image_b64": req.image_b64, "image_path": req.image_path, "mask_png": req.mask_png,
       "base_image_url": req.base_image_url, "prompt_enhancer": req.prompt_enhancer, "rgba": req.rgba,
       "image_end_b64": req.image_end_b64, "image_end_path": req.image_end_path,
       "guide_frames": req.guide_frames, "guide_mode": req.guide_mode, "camera_motion": req.camera_motion,
       "loras": [lora.model_dump() for lora in req.loras] if req.loras else None}
job["text_hidden_states_path"] = staged_path()   # what hybrid_prestage adds
job["hybrid_components"] = ["text_encoder"]

base = os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-door")
client = nc.ZethusCoreClient.connect(control_endpoint=rf"\\.\pipe\{base}-control", event_endpoint=rf"\\.\pipe\{base}-events",
                                     timeout_s=8.0)
try:
    spec = client._generate_spec(job)
except Exception as exc:  # noqa: BLE001 - the gateway's own resolver refusing an adapter (LoraRefused) never reaches the core
    print(f"DOOR: REFUSED before the core was asked, by the gateway's own spec builder: {type(exc).__name__}: {exc}")
    sys.stdout.flush()
    os._exit(1)
print("spec sent:", json.dumps({k: v for k, v in spec.items() if k != "loras"}, default=str)[:700])
if args.lora:
    print("spec loras:", json.dumps(spec.get("loras"), default=str))

seen: list[str] = []
outcome: dict = {}
cancel = threading.Event()
trace: list[str] = []
t0 = time.time()


def emit(event: dict) -> None:
    seen.append(str(event.get("event")))
    if event.get("event") not in ("vram", "latent_frame"):
        brief = {k: event.get(k) for k in ("event", "status", "phase", "step", "total_steps", "error", "reason") if event.get(k) is not None}
        trace.append(f"t+{time.time() - t0:5.1f}s {brief}")
    if event.get("event") == "job_started":
        outcome.setdefault("verdict", "ADMITTED (job_started)")
        if args.watch <= 0:
            cancel.set()


def run() -> None:
    try:
        nc.ZethusCoreClient.run_generate(client, job, emit=emit, cancel_flag=cancel)
    except nc.JobRejected as exc:
        outcome["verdict"] = f"REFUSED: {exc}"
    except nc.JobCancelled:
        outcome.setdefault("verdict", "ADMITTED (then cancelled by this check)")
    except Exception as exc:  # noqa: BLE001
        outcome.setdefault("verdict", f"ERROR {type(exc).__name__}: {exc}")


worker = threading.Thread(target=run, daemon=True)
worker.start()
deadline = time.time() + 40
while time.time() < deadline and "verdict" not in outcome:
    time.sleep(0.2)
if args.watch > 0 and str(outcome.get("verdict", "")).startswith("ADMITTED"):
    stop_at = time.time() + args.watch
    while time.time() < stop_at and worker.is_alive():
        time.sleep(0.2)
    cancel.set()
    time.sleep(1.0)
    print("--- what the job did after admission:")
    print("\n".join(trace[:40]))
print("events seen:", seen[:12])
print("DOOR:", outcome.get("verdict", "no verdict within 40 s"))
sys.stdout.flush()
os._exit(0 if str(outcome.get("verdict", "")).startswith("ADMITTED") else 1)
