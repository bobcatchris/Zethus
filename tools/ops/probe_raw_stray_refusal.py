"""Z-422 probe: POST /api/v1/generate refuses a raw catalogue file that its family never loads, naming the checkpoint it would render with.

Z-422's read (the table of the catalogue's raw and runnable ids): `krea2_turbo_openpose_controlnet` resolves to the family `krea_noct`,
whose files table lists no ControlNet, so a job naming it rendered a plain Krea Noct image and the receipt named the ControlNet. The id never
selects a file; the worker loads the family's own `files`. The door now answers 422 for such a file and names what the family renders with.

What this proves (hygiene only: the gateway's door, a stand-in worker handshake, a fixture catalogue, no engine, no card):
  A  the stray control net is refused 422: the message names the id, the family and the checkpoint the family renders with, and nothing was
     queued (no command, no active job, no worker asked for)
  B  what a family claims is still accepted: the Wan low expert (it is in the wan22 files table) and the older LTX 2.3 distil (the one named
     exemption), and probe_model_list.py's expectation of both stands
  C  every family's checkpoint id is accepted (role checkpoint is never touched), and the Z-415 refusals read as before (an id that names nothing)
  D  an exemption is the family's own: the older distil's id attached to another family is refused
  E  five mutants turn it red: the refusal removed (A), the Wan low expert refused (B), every role refused (C), the exemption not tied to its
     family (D), the message naming the stray instead of the checkpoint (A)
  F  the gateway stays torch-free

Run with backend\\.venv\\Scripts\\python.exe.
"""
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

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "", quiet: bool = False) -> bool:
    if not quiet:
        results.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def main() -> int:
    print("== Z-422: a raw file its family never loads is refused, naming what the family renders with ==")
    from fastapi.testclient import TestClient
    from app import main as gateway
    from app.engine import engine_bridge

    state = gateway.state
    specs = engine_bridge.FAMILY_SPECS

    def raw(model_id: str, family: str, file: str | None = None) -> dict:
        return {"model_id": model_id, "file": file or f"{model_id}.safetensors", "runnable": True, "kind": "video",
                "engine_family": family, "role": "raw"}

    stray = raw("krea2_turbo_openpose_controlnet", "krea_noct")
    older_distil = raw("ltx-2.3-22b-distilled_diffusion_model_quanto_int8", "ltx23_distilled")
    wan_low = raw("wan2.2_image2video_14B_low_quanto_mbf16_int8", "wan22")
    misattached = raw("ltx-2.3-22b-distilled_diffusion_model_quanto_int8", "wan22")      # the exemption belongs to ltx23_distilled
    checkpoints = [{"model_id": Path(engine_bridge.main_checkpoint_file(key)).stem, "file": engine_bridge.main_checkpoint_file(key),
                    "runnable": True, "kind": "video", "engine_family": key, "role": "checkpoint"} for key in specs]
    catalogue = [stray, older_distil, wan_low, *checkpoints]
    gateway._discover_models = lambda: list(catalogue)
    state.cmd_q = queue.Queue()
    state.evt_q = queue.Queue()
    spawned: list[int] = []

    async def fake_worker(timeout: float = 25.0) -> bool:
        spawned.append(1)
        return True

    state.ensure_worker = fake_worker
    client = TestClient(gateway.app)

    def post(model_id: str):
        state.active_job_id = None
        while not state.cmd_q.empty():
            state.cmd_q.get_nowait()
        spawned.clear()
        return client.post("/api/v1/generate", json={"model_id": model_id, "prompt": "p", "resolution": "640x384"})

    def sections(label: str = "", quiet: bool = False) -> bool:
        ok = True
        gateway._discover_models = lambda: list(catalogue)
        r = post(stray["model_id"])
        renders_with = Path(engine_bridge.main_checkpoint_file("krea_noct")).stem
        ok &= check(f"{label}A. the stray control net is refused 422 naming the id, the family and the checkpoint it would render with",
                    r.status_code == 422 and stray["model_id"] in r.text and "krea_noct" in r.text and renders_with in r.text
                    and r.text.count(renders_with) >= 1 and f"use '{renders_with}'" in r.text,
                    f"{r.status_code} {r.text[:230]}", quiet)
        ok &= check(f"{label}A. ...and nothing was queued: no command, no active job, no worker asked for",
                    state.cmd_q.empty() and state.active_job_id is None and not spawned,
                    f"cmd_q empty={state.cmd_q.empty()} active={state.active_job_id!r} worker asked={len(spawned)}", quiet)
        for entry in (wan_low, older_distil):
            r = post(entry["model_id"])
            ok &= check(f"{label}B. {entry['model_id']}: a raw file its family claims is accepted and queued",
                        r.status_code == 200 and state.cmd_q.qsize() == 1, f"{r.status_code} {r.text[:100]}", quiet)
        refused = [c["model_id"] for c in checkpoints if post(c["model_id"]).status_code != 200]
        ok &= check(f"{label}C. every family's checkpoint id is accepted ({len(checkpoints)} of {len(checkpoints)})", not refused, str(refused[:3]), quiet)
        unknown = post("zzz_no_such_model")
        ok &= check(f"{label}C. an id that names nothing keeps its Z-415 refusal", unknown.status_code == 422 and "zzz_no_such_model" in unknown.text,
                    f"{unknown.status_code}", quiet)
        gateway._discover_models = lambda: [misattached, *checkpoints]
        r = post(misattached["model_id"])
        ok &= check(f"{label}D. the older distil's exemption is its family's own: attached to wan22 it is refused 422",
                    r.status_code == 422 and "wan22" in r.text, f"{r.status_code} {r.text[:140]}", quiet)
        gateway._discover_models = lambda: list(catalogue)
        return bool(ok)

    sections()
    check("F. the gateway stays torch-free", "torch" not in sys.modules)

    print("-- mutants: each must turn its section red --")
    real = gateway._refuse_stray_raw
    real_accepts = dict(gateway._RAW_FILES_A_FAMILY_ACCEPTS)
    gateway._refuse_stray_raw = lambda model_id, entry: None
    check("E. MUTANT [the refusal removed] turns A red", not sections(quiet=True))
    from fastapi import HTTPException

    def refuse_wan_low_too(model_id, entry):
        if entry.get("role") == "raw" and "low" in model_id:
            raise HTTPException(status_code=422, detail="refused")
        real(model_id, entry)

    gateway._refuse_stray_raw = refuse_wan_low_too
    check("E. MUTANT [the Wan low expert refused] turns B red", not sections(quiet=True))

    def refuse_every_role(model_id, entry):
        raise HTTPException(status_code=422, detail=f"{model_id} refused")

    gateway._refuse_stray_raw = refuse_every_role
    check("E. MUTANT [every role refused] turns C red", not sections(quiet=True))
    gateway._refuse_stray_raw = real
    gateway._RAW_FILES_A_FAMILY_ACCEPTS = {"ltx-2.3-22b-distilled_diffusion_model_quanto_int8": None}
    check("E. MUTANT [the exemption removed] turns B red", not sections(quiet=True))
    gateway._RAW_FILES_A_FAMILY_ACCEPTS = real_accepts

    def exemption_for_any_family(model_id, entry):
        if model_id in real_accepts:
            return
        real(model_id, entry)

    gateway._refuse_stray_raw = exemption_for_any_family
    check("E. MUTANT [the exemption not tied to its family] turns D red", not sections(quiet=True))

    def names_the_stray(model_id, entry):
        try:
            real(model_id, entry)
        except HTTPException as exc:
            raise HTTPException(status_code=422, detail=f"model_id '{model_id}' is a raw weights file; use '{model_id}'") from exc

    gateway._refuse_stray_raw = names_the_stray
    check("E. MUTANT [the message names the stray instead of the checkpoint] turns A red", not sections(quiet=True))
    gateway._refuse_stray_raw = real

    bad = [name for name, ok in results if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
