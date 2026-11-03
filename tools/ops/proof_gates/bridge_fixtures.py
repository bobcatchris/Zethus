"""Z-423 (ZCode-1): synthetic receipt worlds for the G3, G4, G6 and G10 fixtures. No gate id, so the registry skips it.

A world is a W4-shaped set of receipt items for ``make_context``: the manifest (as a receipt-shaped item), a census
receipt, one generation receipt per planned leg and the small clips and images those receipts name (written once
under ``Temp/proof_gate_fixtures``, gitignored). Every fixture of a gate is a world with one change:

  green          the world as built
  red            one field flipped outside its bar
  absent         the leg's receipt removed
  stale          the leg's receipt written before the freeze
  fail_named_ok  a FAIL receipt (outcome job_failed, verdict FAIL) whose file name says pass
"""
from __future__ import annotations

import copy
from pathlib import Path

FREEZE = "2026-11-03T07:15:00Z"
AFTER = "2026-11-03T08:00:00Z"
BEFORE = "2026-11-03T05:00:00Z"
CAP = 20876.0
ROOT = Path(__file__).resolve().parents[3]
FIX_DIR = ROOT / "Temp" / "proof_gate_fixtures"


def _clips():
    """Write the fixture media once; returns {name: path}. Needs numpy and av (the backend venv has both)."""
    import av
    import numpy as np
    from PIL import Image
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 3) % 256, (yy * 4) % 256, ((xx + yy) * 2) % 256], axis=-1).astype("uint8")   # smooth ramps
    Image.fromarray(base).save(FIX_DIR / "cond.png")
    other = np.stack([(255 - xx * 4) % 256, (yy * 2) % 256, (xx * yy) % 256], axis=-1).astype("uint8")
    Image.fromarray(other).save(FIX_DIR / "cond_other.png")
    Image.fromarray(base).save(FIX_DIR / "cond_end.png")

    def write(name, frames_fn, n):
        p = FIX_DIR / name
        if p.is_file() and p.stat().st_size > 0:
            return p
        c = av.open(str(p), "w")
        s = c.add_stream("mpeg4", rate=24)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.bit_rate = 20_000_000          # near lossless, so a first frame keeps its picture for the similarity bars
        for i in range(n):
            fr = av.VideoFrame.from_ndarray(frames_fn(i), format="rgb24")
            for pkt in s.encode(fr):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
        c.close()
        return p

    out["good"] = write("good.mp4", lambda i: np.roll(base, i * 2, axis=1), 12)
    out["blank"] = write("blank.mp4", lambda i: np.full((h, w, 3), 7, dtype="uint8"), 12)
    out["other"] = write("other.mp4", lambda i: np.roll(other, i * 2, axis=1), 12)
    out["cond"], out["cond_other"], out["cond_end"] = FIX_DIR / "cond.png", FIX_DIR / "cond_other.png", FIX_DIR / "cond_end.png"
    return out


def sha12(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def manifest(jobs, by_hand=None):
    return {"filename": "proof_w4_manifest.json", "schema": "zethus.proof-manifest/1", "created": BEFORE,
            "manifest": "proof_w4", "jobs": jobs, "by_hand": by_hand or []}


def census(families):
    models = [{"model_id": f"{f}_ckpt", "runnable": True, "role": "checkpoint", "engine_family": f} for f in families]
    models.append({"model_id": "an_encoder", "runnable": False, "role": "raw", "engine_family": None})
    # The real one (outputs/receipts/20261103-075543_w4_g2_census.json, big bodies stripped): the NAME is the leg's label
    # ('w4_g2_census', as w1b1_census and w3d_limits), never 'census'; the models sit at responses['/api/v1/models'].body.models.
    return {"filename": "20261103-075543_w4_g2_census.json", "schema": "zethus.census-receipt/1", "tag": "w4", "name": "w4_g2_census",
            "taken": "2026-11-03T07:55:43-06:00", "tree_sha": "135a665b9e6cd73b6b95fde1696d799954d5b9ab", "proof_final": "56a6bc96",
            "product_diff_vs_proof_final": [],
            "responses": {"/api/v1/models": {"status": 200, "body": {"models": models}},
                          "/api/v1/families": {"status": 200, "body": {"families": [{"family": f} for f in families]}}}}


def launch(created="2026-11-03T07:53:42Z", tree_sha="135a665b9e6cd73b6b95fde1696d799954d5b9ab", diff=()):
    """outputs/receipts/20261103-075342_w4_g1_launch.json with its big bodies stripped: the HEAD at the launch (tree_sha), the frozen
    proof_final and the product diff against it (empty: the product tree is the proven one)."""
    return {"filename": "20261103-075342_w4_g1_launch.json", "schema": "zethus.g1-launch/1", "tag": "w4", "created": created,
            "tree": "S:/Zethus", "tree_sha": tree_sha, "proof_final": "56a6bc96", "product_diff_vs_proof_final": list(diff),
            "head_at_taken": tree_sha, "ready_s": 41.2, "close_was_simulated": True}


def settings_put(job_id, created="2026-11-03T07:57:16-06:00", profile=2):
    """outputs/receipts/20261103-075722_w4_settings_put.json: a PUT /api/v1/settings and the job it was followed by."""
    return {"filename": "20261103-075722_w4_settings_put.json", "receipt": "zethus.settings-put/1", "created": created,
            "put": {"memory_profile": profile}, "http_status": 200, "followed_by_job_id": job_id}


def job(job_id, family, gate, frames=12, res="64x48", steps=8, tier=1, image=False, image_end=False, guide=False, **extra):
    rq = {"model_id": f"{family}_ckpt", "prompt": "p", "resolution": res, "frames": frames, "steps": steps, "seed": 424242}
    if image:
        rq["image_path"] = "cond.png"
    if image_end:
        rq["image_end_path"] = "cond_end.png"
    if guide:
        rq["guide_mode"] = "V"
    j = {"id": job_id, "family": family, "gate": gate, "tier": tier, "request": rq}
    j.update(extra)
    return j


def gen(j, clips, stamp="2026-11-03T08:10:00Z", name=None, wall=30.0, steps_s=None, spill=0.0, peak=15000.0, fps=24.0,
        audio=True, mode="hybrid", clip="good", blank_still=False, verdict="PASS", outcome="job_completed", error=None,
        cond_image="cond", tree_sha="a" * 40, attention="flash", profile=4, job_id=None, **over):
    rq0 = j["request"]
    frames, w, h = rq0["frames"], int(rq0["resolution"].split("x")[0]), int(rq0["resolution"].split("x")[1])
    still = frames == 1
    rq = {"model_id": rq0["model_id"], "prompt": "p", "steps": rq0["steps"], "resolution": rq0["resolution"], "seed": 424242,
          "format": "h264", "frames": frames}
    if "image_path" in rq0:
        rq["image_b64"] = f"<cond.png: 1 bytes, sha256 {sha12(clips[cond_image])}>"
    if "image_end_path" in rq0:
        rq["image_end_b64"] = f"<cond_end.png: 1 bytes, sha256 {sha12(clips['cond_end'])}>"
    if "guide_mode" in rq0:
        rq["guide_mode"] = rq0["guide_mode"]
    media = ({"format": "PNG", "mode": "RGB", "width": w, "height": h, "mean_luma": 90.0, "std_luma": 0.0 if blank_still else 70.0}
             if still else
             {"video": {"codec": "h264", "width": w, "height": h, "fps": fps, "pix_fmt": "yuv420p"},
              "audio": {"codec": "aac", "sample_rate": 48000, "layout": "stereo"} if audio else None,
              "duration_s": round(frames / fps, 3), "frames_decoded": frames, "decode_errors": []})
    st = steps_s or [20.0, 5.0, 4.0, 3.0, 2.9, 2.8, 2.7, 2.6]
    d = {"receipt": "zethus.generation-proof/v1", "created": stamp, "job_id": job_id or f"zethus_job_{j['id']}", "request": rq, "outcome": outcome, "error": error,
         "timing": {"end_to_end_s": wall, "denoise_step_times_s": st, "step_times_s": st},
         "vram": {"cap_mb": CAP, "shared_limit_mb": 0.0, "peak_shared_spill_mb": spill, "worker_peak_shared_spill_mb": spill,
                  "peak_dedicated_mb": 3000.0},
         "core_vram": {"peak_dedicated_mb": peak, "peak_shared_mb": 90.0},
         "core_guard": {"ticks": 50, "max_judged_excess_mb": 0.0},
         "result": {"family": j["family"], "execution_mode": mode, "frames": frames, "width": w, "height": h,
                    "output_file": str(clips[clip]) if not still else None, "attention_resolved": attention,
                    "memory_profile": profile, "geometry": {"served": f"{w}x{h}"}},
         "execution_mode": mode, "media": media, "tree_sha": tree_sha, "verdict": verdict}
    for k, v in over.items():
        cur = d
        parts = k.split("__")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return {"filename": name or f"{stamp[:4]}{stamp[5:7]}{stamp[8:10]}-{stamp[11:13]}{stamp[14:16]}{stamp[17:19]}_proof_w4_{j['id']}_pass.json",
            "data": d}


def variant(items, kind, leg_id=None):
    """The one change a fixture makes to a world. ``items`` is a list of receipt dicts (flat) or {filename,data}."""
    out = copy.deepcopy(items)
    return out


def console_log(name, lines, encoding="utf-16"):
    """Write a gateway-console-shaped log under the fixture directory; returns its path. ``utf-16`` writes a byte-order mark."""
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    p = FIX_DIR / name
    p.write_bytes("\r\n".join(lines).encode(encoding) + ("\r\n".encode(encoding)))
    return p


def freeze(console=None):
    return {"filename": "freeze.json", "data": {"tag": "proof-final", "console_log": str(console) if console else None}}


def write_video(name, frames_fn, n, w=64, h=48):
    """One fixture clip under FIX_DIR (written once); ``frames_fn(i)`` returns an (h, w, 3) uint8 array."""
    import av
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    p = FIX_DIR / name
    if p.is_file() and p.stat().st_size > 0:
        return p
    c = av.open(str(p), "w")
    st = c.add_stream("mpeg4", rate=24)
    st.width, st.height, st.pix_fmt = w, h, "yuv420p"
    st.bit_rate = 20_000_000
    for i in range(n):
        for pkt in st.encode(av.VideoFrame.from_ndarray(frames_fn(i), format="rgb24")):
            c.mux(pkt)
    for pkt in st.encode():
        c.mux(pkt)
    c.close()
    return p
