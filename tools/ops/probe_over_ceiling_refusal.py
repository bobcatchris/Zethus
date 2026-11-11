"""Probe: POST /api/v1/generate refuses a clip longer than the longest one with a receipt at its geometry, before a job exists.

Until now ``generate()`` had no frame check: W4's 729-frame POST at 832x512 (20261103-095506_w4_over_ceiling.json) was accepted, HTTP 200,
queued and cancelled by hand, while ``GET /api/v1/limits`` said the core refuses beyond 721 there. The door now answers 422 naming the
ceiling and its receipt, from the same table the readout uses (``_MEASURED_AVAILABLE``).

What this proves (hygiene only: the gateway's door with a stand-in worker handshake, no engine, no card, no receipts needed on disk):
  A  at 832x512 on the LTX family 721 frames is accepted and queued; 722 and 729 are refused 422 naming the frame count, the ceiling,
     the geometry and the receipt, says only what was measured (no longer clip has a receipt at the size; it does not claim the core
     refuses), and nothing was queued (no command, no active job, no worker asked for)
  B  the refusal is only where a receipt is cited: another geometry (832x480), a frames value of 0 or none, and a family that renders
     a single image are not refused; with an empty table (receipts absent in this tree) nothing is refused
  C  parity: GET /api/v1/limits at 832x512 answers the same ceiling and names the same receipt as the 422, and its reason says only what was
     measured ("no longer clip has a receipt at this size", no claim about the core)
  D  nine mutants turn it red (the last two on the readout's words): the refusal removed (A fails), an off-by-one refusal that turns 721 away (A fails), a refusal that
     ignores the geometry (B fails), a text that claims the core refuses (A fails), a text that cites no receipt (A fails), a refusal that drops the frames
     comparison (A fails), a refusal that stands without a receipt in the table (B fails)
  E  the gateway stays torch-free

Run with backend/.venv/Scripts/python.exe.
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

RECEIPT = "20261102-235235_smokeB_clip_pass.json"
TABLE = {("ltx25", 832, 512): (721, RECEIPT)}
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "", quiet: bool = False) -> bool:
    if not quiet:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    if not ok and not quiet:                    # a quiet check is a mutant run: its red is the point, not a failure
        fails.append(name)
    return ok


def main() -> int:
    from fastapi.testclient import TestClient
    from app import main as gateway
    from app.engine import engine_bridge

    state = gateway.state
    ltx = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
    still_family = next(k for k in engine_bridge.FAMILY_SPECS if engine_bridge.clip_spec(k) is None)
    still_id = engine_bridge.FAMILY_SPECS[still_family]["matches"][0]
    entries = [{"model_id": ltx, "runnable": True, "kind": "video", "engine_family": None, "role": "checkpoint"},
               {"model_id": still_id, "runnable": True, "kind": "image", "engine_family": None, "role": "checkpoint"}]
    gateway._discover_models = lambda: entries
    state.cmd_q, state.evt_q = queue.Queue(), queue.Queue()
    spawned: list[int] = []

    async def fake_worker(timeout: float = 25.0) -> bool:
        spawned.append(1)
        return True

    state.ensure_worker = fake_worker

    async def no_gate(job, entry):
        return None

    gateway._prejob_recycle_gate = no_gate           # the pre-job recycle is Z-412's, not this door's
    client = TestClient(gateway.app)
    real_table = gateway._MEASURED_AVAILABLE
    real_refuse = gateway._refuse_over_ceiling

    def post(model_id, resolution, frames):
        state.active_job_id = None
        while not state.cmd_q.empty():
            state.cmd_q.get_nowait()
        spawned.clear()
        body = {"model_id": model_id, "prompt": "p", "resolution": resolution}
        if frames is not None:
            body["frames"] = frames
        return client.post("/api/v1/generate", json=body)

    def section_a(label: str, quiet: bool = False) -> bool:
        gateway._MEASURED_AVAILABLE = dict(TABLE)
        ok = True
        r = post(ltx, "832x512", 721)
        ok &= check(f"{label}A. 721 frames at 832x512 is accepted and queued", r.status_code == 200 and state.cmd_q.qsize() == 1,
                    f"{r.status_code} {r.text[:80]} queued={state.cmd_q.qsize()}", quiet)
        for n in (722, 729):
            r = post(ltx, "832x512", n)
            ok &= check(f"{label}A. {n} frames is refused 422 naming the count, the ceiling, the size and the receipt",
                        r.status_code == 422 and str(n) in r.text and "721" in r.text and "832x512" in r.text and RECEIPT in r.text
                        and "no longer clip has a receipt" in r.text and "core" not in r.text,
                        f"{r.status_code} {r.text[:170]}", quiet)
            ok &= check(f"{label}A. ...and nothing was queued: no command, no active job, no worker asked for",
                        state.cmd_q.empty() and state.active_job_id is None and not spawned,
                        f"cmd_q empty={state.cmd_q.empty()} active={state.active_job_id!r} worker asked={len(spawned)}", quiet)
        return bool(ok)

    def section_b(label: str, quiet: bool = False) -> bool:
        gateway._MEASURED_AVAILABLE = dict(TABLE)
        ok = True
        r = post(ltx, "832x480", 729)
        ok &= check(f"{label}B. another geometry (832x480) is left to the core: 729 frames accepted", r.status_code == 200, f"{r.status_code} {r.text[:100]}", quiet)
        r1, r2 = post(ltx, "832x512", 0), post(ltx, "832x512", None)
        ok &= check(f"{label}B. frames 0 and frames absent are not refused", r1.status_code == 200 and r2.status_code == 200, f"{r1.status_code} / {r2.status_code}", quiet)
        r = post(still_id, "832x512", 729)
        ok &= check(f"{label}B. a family that renders a single image is not refused ({still_family})", r.status_code == 200, f"{r.status_code} {r.text[:100]}", quiet)
        gateway._MEASURED_AVAILABLE = {}
        r = post(ltx, "832x512", 729)
        ok &= check(f"{label}B. with the table empty (receipts absent in this tree) nothing is refused", r.status_code == 200, f"{r.status_code} {r.text[:100]}", quiet)
        return bool(ok)

    def section_h(label: str, quiet: bool = False) -> bool:
        """The gate's ceiling is the Studio's OWN maximum: the longest clip the Length chips offer is not refused."""
        ok = True
        spec = engine_bridge.clip_spec("ltx25_distilled")
        off, step, fps = spec["frame_offset"], spec["frame_step"], spec["fps"]
        studio_max = off + step * round((30 * fps - off) / step)          # clipLength.ts: LTX envelope 5 to 30 s
        ok &= check(f"{label}H. the Studio's own maximum (30 s on its grid, 8n + 1 at 24 fps) is 721 frames",
                    studio_max == 721, f"{studio_max}", quiet)
        # the DECLARED table, not _MEASURED_AVAILABLE: a worktree has no outputs/receipts, so the citable
        # table is empty there while the number and its receipt are the same source of truth
        ceiling, receipt = gateway._MEASURED_CLIP_CEILINGS[("ltx25", 832, 512)]
        ok &= check(f"{label}H. the ceiling the door refuses past IS that number and names the same receipt",
                    ceiling == studio_max and receipt == RECEIPT,
                    f"table {ceiling} vs studio {studio_max}; receipt {receipt}; citable here={('ltx25', 832, 512) in real_table}",
                    quiet)
        gateway._MEASURED_AVAILABLE = dict(TABLE)
        r = post(ltx, "832x512", studio_max)
        ok &= check(f"{label}H. the Studio's longest clip (721) is admitted, so the chips cannot name a refused one",
                    r.status_code == 200, f"{r.status_code} {r.text[:90]}", quiet)
        r = post(ltx, "832x512", studio_max + 8)                          # one grid step past the Studio's own maximum
        ok &= check(f"{label}H. one grid step past it (729) is refused, so the bound is the ceiling and not a rounded one",
                    r.status_code == 422 and "729" in r.text, f"{r.status_code} {r.text[:110]}", quiet)
        return bool(ok)

    print("== over-ceiling refusal: the door answers 422 above the longest clip with a receipt ==")
    section_a("")
    section_b("")
    section_h("")

    gateway._MEASURED_AVAILABLE = dict(TABLE)
    lim = client.get("/api/v1/limits", params={"model_id": ltx, "width": 832, "height": 512}).json()
    r = post(ltx, "832x512", 729)

    def readout_in_measured_words(reason: str) -> bool:
        return "no longer clip has a receipt at this size" in reason and "core" not in reason

    check("C. the /api/v1/limits readout says only what was measured (the same words as the 422, no claim about the core)",
          readout_in_measured_words(lim.get("reason", "")), lim.get("reason", ""))
    check("C. /api/v1/limits and the 422 name the same ceiling and the same receipt",
          lim.get("max_frames") == 721 and RECEIPT in lim.get("reason", "") and r.status_code == 422 and RECEIPT in r.text and "721" in r.text,
          f"limits max_frames={lim.get('max_frames')} source={lim.get('source')}; 422 text {r.text[:120]}")

    print("-- mutants: each must turn a section red --")

    def mutant(name, fn, section, why):
        gateway._refuse_over_ceiling = fn
        ok = section("mutant: ", quiet=True)
        gateway._refuse_over_ceiling = real_refuse
        check(f"D. MUTANT [{name}] turns section {section.__name__[-1].upper()} red ({why})", not ok)

    mutant("refusal removed", lambda *a, **k: None, section_a, "729 is accepted")

    def off_by_one(model_id, entry, resolution, frames):
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and int(frames) >= ceiling and resolution == f"{w}x{h}":
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} {ceiling} {receipt} {resolution}")

    mutant("off by one (>=)", off_by_one, section_a, "721 is refused")

    def ignores_geometry(model_id, entry, resolution, frames):
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and int(frames) > ceiling:
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} {ceiling} {receipt}")

    mutant("ignores the geometry", ignores_geometry, section_b, "832x480 is refused")

    def claims_core(model_id, entry, resolution, frames):
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and int(frames) > ceiling and resolution == f"{w}x{h}":
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} is above the longest clip with a receipt at {w}x{h} "
                                                                    f"({ceiling} frames, {receipt}); beyond it the decode is refused by the core")

    mutant("text claims the core refuses", claims_core, section_a, "the 422 says what was not measured")

    def cites_no_receipt(model_id, entry, resolution, frames):
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and int(frames) > ceiling and resolution == f"{w}x{h}":
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} is above the longest clip at {w}x{h} ({ceiling} frames); "
                                                                    "no longer clip has a receipt at this size")

    mutant("text cites no receipt", cites_no_receipt, section_a, "the 422 names no receipt")

    def drops_frames_comparison(model_id, entry, resolution, frames):
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and resolution == f"{w}x{h}":
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} is above the longest clip with a receipt at {w}x{h} "
                                                                    f"({ceiling} frames, {receipt}); no longer clip has a receipt at this size")

    mutant("drops the frames comparison", drops_frames_comparison, section_a, "721 is refused")

    def refuses_without_receipt(model_id, entry, resolution, frames):
        # the ceiling held in the code, so the refusal stands when the table (and so the receipt) is absent in this tree
        if frames and int(frames) > 721 and resolution == "832x512":
            raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} is above 721 at 832x512")

    mutant("refuses when the receipt is missing", refuses_without_receipt, section_b, "the empty table still refuses 729")

    def ceiling_one_step_low(model_id, entry, resolution, frames):
        # the ceiling held in the code, one grid step under the Studio's own maximum: the chips' longest clip is refused
        for (prefix, w, h), (ceiling, receipt) in gateway._MEASURED_AVAILABLE.items():
            if frames and int(frames) > ceiling - 8 and resolution == f"{w}x{h}":
                raise gateway.HTTPException(status_code=422, detail=f"frames: {frames} is above {ceiling - 8} "
                                                                    f"at {w}x{h} ({receipt})")

    mutant("ceiling one grid step low", ceiling_one_step_low, section_h, "the Studio's own longest clip is refused")

    old_readout = ("the largest clip with a receipt at 832x512 is 721 frames (" + RECEIPT + "); beyond it the decode is refused by the core")
    check("D. MUTANT [the readout still claims the core refuses] turns the C readout check red", not readout_in_measured_words(old_readout))
    check("D. MUTANT [the readout drops the measured sentence] turns the C readout check red",
          not readout_in_measured_words("the largest clip with a receipt at 832x512 is 721 frames (" + RECEIPT + ")"))
    gateway._MEASURED_AVAILABLE = real_table

    check("E. the gateway stayed torch-free", "torch" not in sys.modules, "torch in sys.modules" if "torch" in sys.modules else "")
    print("ALL PASS" if not fails else f"FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
