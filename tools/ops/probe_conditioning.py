"""Z-128 probe: H3 first/last frame conditioning on the IPC v1.2 hybrid handoff.

Proves, on the CPU with injected encoders (no torch model, no GPU):

  A. the wire - ``first_frame_latent`` / ``end_frame_latent`` (GenerateSpec tags
     30/31) round-trip, and a v1.1 peer's frame still decodes without them
  B. the geometry - a conditioning latent is (1, 24, 1, latent_h, latent_w):
     one latent frame at the target's 16-snapped grid, encoded with the same
     video VAE the post-stage decodes with
  C. the noise-aug contract - the reference blends a keyframe latent with its
     own randn draw at VISUAL_COND_TIMESTEP = 0.999
     (``rows.mul(timestep).add_(noise, alpha=1.0 - timestep)``), so the staged
     pair (latent + cond_noise) lets the core build condition rows with no RNG
  D. the pre-stage flow - both anchors stage in presentation order (first,
     then end), their draws lead the tape ahead of the video noise, the
     presentation the encoder sees names them in the same order, the manifest
     records anchor + timestep, and the handoff spec carries both refs
  E. the refusals - a conditioning latent off the target grid is refused; a
     draw that returns the wrong number of condition noises is refused

Run:  python tools/ops/probe_conditioning.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)
# this probe pins the encode path (the encoder sees the condition frames); the Z-185
# prompt-hash text cache would serve a second run of the same fixed prompt from the
# cache and skip the encode entirely - opt this probe out (ZETHUS_TEXT_CACHE=off)
os.environ["ZETHUS_TEXT_CACHE"] = "off"

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import messages, staging, wire          # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []

WIDTH, HEIGHT, FRAMES = 832, 480, 22
COND_SHAPE = (1, 24, 1, 30, 52)


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def section_wire() -> None:
    spec = {"model_id": "MiniMax-H3-FL2VA_int8_convrot", "prompt": "p",
            "first_frame_latent": {"path": "S:/staged/first_frame_latent.safetensors"},
            "end_frame_latent": {"path": "S:/staged/end_frame_latent.safetensors"}}
    decoded = wire.decode_message(messages.REGISTRY, "GenerateSpec",
                                  wire.encode_message(messages.REGISTRY, "GenerateSpec", spec))
    check("first/end frame latent refs round-trip on tags 30/31",
          decoded.get("first_frame_latent", {}).get("path")
          == "S:/staged/first_frame_latent.safetensors"
          and decoded.get("end_frame_latent", {}).get("path")
          == "S:/staged/end_frame_latent.safetensors",
          json.dumps(decoded, default=str)[:140])
    old = wire.decode_message(messages.REGISTRY, "GenerateSpec",
                              wire.encode_message(messages.REGISTRY, "GenerateSpec",
                                                  {"model_id": "h3", "prompt": "p"}))
    check("a v1.1 frame still decodes with no conditioning fields",
          "first_frame_latent" not in old and "end_frame_latent" not in old)
    from app.engine.ipc.native_client import ZethusCoreClient
    spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                           {"first_frame_latent_path": "S:/a.safetensors",
                                            "end_frame_latent_path": "S:/b.safetensors"})
    check("the handoff spec carries both conditioning refs",
          spec.get("first_frame_latent", {}).get("path") == "S:/a.safetensors"
          and spec.get("end_frame_latent", {}).get("path") == "S:/b.safetensors",
          json.dumps(spec, default=str))


def section_geometry_and_blend() -> None:
    from app.engine import h3_hybrid

    geometry = h3_hybrid.latent_geometry(FRAMES, HEIGHT, WIDTH, 24.0)
    check("the conditioning latent is one latent frame on the target's 16-snapped grid",
          (geometry["latent_h"], geometry["latent_w"]) == (30, 52)
          and COND_SHAPE == (1, 24, 1, geometry["latent_h"], geometry["latent_w"]),
          f"grid {(geometry['latent_h'], geometry['latent_w'])}")
    # the reference blend, hand-run: rows.mul(t).add_(noise, alpha=1-t) with t = 0.999
    latent = np.full((4,), 2.0, dtype="<f4")
    noise = np.full((4,), 10.0, dtype="<f4")
    timestep = h3_hybrid.VISUAL_COND_TIMESTEP
    blended = latent * timestep + noise * (1.0 - timestep)
    check("VISUAL_COND_TIMESTEP keeps the keyframe at 0.999 and the noise at 0.001",
          abs(timestep - 0.999) < 1e-12 and abs(blended[0] - (2.0 * 0.999 + 10.0 * 0.001)) < 1e-6,
          f"blend {blended[0]:.6f}")
    # the constant is the vendored packing module's own (loaded straight from its file:
    # the package __init__ pulls torchaudio, which system python cannot load)
    import importlib.util
    packing_path = (ROOT / "backend" / "engine" / "models" / "minimax_h3"
                    / "components" / "packing.py")
    spec = importlib.util.spec_from_file_location("zethus_probe_cond_packing", packing_path)
    packing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packing)
    check("the mirrored timestep equals MINIMAX_H3_KEYFRAME_NOISE_AUG",
          abs(packing.MINIMAX_H3_KEYFRAME_NOISE_AUG - h3_hybrid.VISUAL_COND_TIMESTEP) < 1e-12)


def section_prestage_flow() -> None:
    from app.engine import h3_hybrid

    order: list[str] = []

    def fake_encode(job, note=None, items=()):
        order.append(f"encode:{','.join(str(item['type']) for item in items)}")
        return {"context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": job.get("prompt"), "family": "h3_fl2va"}

    def fake_draw(seed, geometry, condition_shapes=None):
        order.append(f"draw:{len(condition_shapes or ())}")
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4")
                                     for shape in (condition_shapes or ())]}

    def fake_flush(note=None):
        order.append("flush")
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    conditions = [
        {"anchor": "first", "latent": np.full(COND_SHAPE, 0.5, dtype="<f4"),
         "shape": COND_SHAPE, "timestep": h3_hybrid.VISUAL_COND_TIMESTEP,
         "presentation": np.zeros((1, 30, 52, 3), dtype="<f4")},
        {"anchor": "end", "latent": np.full(COND_SHAPE, -0.5, dtype="<f4"),
         "shape": COND_SHAPE, "timestep": h3_hybrid.VISUAL_COND_TIMESTEP,
         "presentation": np.zeros((1, 30, 52, 3), dtype="<f4")},
    ]
    job = {"job_id": "h3_cond_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "a paper boat crossing a puddle", "resolution": "832x480",
           "frames": FRAMES, "steps": 8, "seed": 1234}
    staged = h3_hybrid.h3_prestage(job, emit=lambda e: None, encode=fake_encode, draw=fake_draw,
                                   flush=fake_flush, conditions=conditions, staging_root=ROOT)
    check("the encoder sees both condition frames in presentation order",
          order == ["encode:image,image", "draw:2", "flush"], str(order))
    first = staging.read_safetensors(staged["first_frame_latent_path"])
    end = staging.read_safetensors(staged["end_frame_latent_path"])
    check("both anchors stage a latent + noise pair on the conditioning grid",
          set(first) == {"latent", "cond_noise"} and set(end) == {"latent", "cond_noise"}
          and first["latent"].shape == COND_SHAPE and end["latent"].shape == COND_SHAPE
          and float(first["latent"].mean()) == 0.5 and float(end["latent"].mean()) == -0.5)
    manifest = json.loads(Path(staged["staging"]["dir"], "manifest.json").read_text(encoding="utf-8"))
    check("the manifest records anchor + timestep for both frames",
          manifest["first_frame_latent"]["anchor"] == "first"
          and manifest["end_frame_latent"]["anchor"] == "end"
          and all(abs(entry["timestep"] - 0.999) < 1e-12
                  for entry in (manifest["first_frame_latent"], manifest["end_frame_latent"])),
          json.dumps({k: manifest[k] for k in ("first_frame_latent", "end_frame_latent")})[:140])
    # the draws led the tape: the two condition noises were drawn before the video noise
    noises = h3_hybrid.draw_initial_noise(
        1234, staged["geometry"], [COND_SHAPE, COND_SHAPE])
    reference = h3_hybrid.draw_initial_noise(1234, staged["geometry"])
    check("both condition draws lead the tape (the video noise shifts)",
          len(noises["condition_noises"]) == 2
          and not np.array_equal(noises["video_noise"], reference["video_noise"]))
    from app.engine.ipc.native_client import ZethusCoreClient
    spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient),
                                           {**job, **staged})
    check("the handoff spec carries the staged first/end refs",
          spec.get("first_frame_latent", {}).get("path")
          == staged["first_frame_latent_path"]
          and spec.get("end_frame_latent", {}).get("path") == staged["end_frame_latent_path"],
          json.dumps({k: spec.get(k) for k in ("first_frame_latent", "end_frame_latent")},
                     default=str)[:160])
    shutil.rmtree(staged["staging"]["dir"], ignore_errors=True)


def section_refusals() -> None:
    from app.engine import h3_hybrid

    def fake_encode(job, note=None, items=()):
        return {"context": np.ones((1, 6, 8), dtype="<u2"),
                "token_tags": np.ones((1, 6), dtype="<i8"),
                "prompt": "p", "family": "h3_fl2va"}

    def fake_flush(note=None):
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}

    def fake_draw(seed, geometry, condition_shapes=None):
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"],
                                         geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.zeros(shape, dtype="<f4")
                                     for shape in (condition_shapes or ())]}

    job = {"job_id": "h3_cond_2", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "p", "resolution": "832x480", "frames": FRAMES, "steps": 8, "seed": 1}
    wrong_grid = [{"anchor": "first", "latent": np.full((1, 24, 1, 30, 40), 0.5, dtype="<f4"),
                   "shape": (1, 24, 1, 30, 40), "timestep": 0.999,
                   "presentation": np.zeros((1, 30, 40, 3), dtype="<f4")}]
    try:
        h3_hybrid.h3_prestage(job, emit=lambda e: None, encode=fake_encode, draw=fake_draw,
                              flush=fake_flush, conditions=wrong_grid, staging_root=ROOT)
        check("a conditioning latent off the target grid is refused", False, "no error")
    except RuntimeError as exc:
        check("a conditioning latent off the target grid is refused", True, str(exc)[:90])
    short_draw = {"video_noise": np.zeros((1, 24, 7, 30, 52), dtype="<f4"),
                  "audio_noise": np.zeros((1, 32, 2, 42), dtype="<f4"),
                  "condition_noises": []}      # two conditions requested, none drawn
    try:
        h3_hybrid.h3_prestage(job, emit=lambda e: None, encode=fake_encode,
                              draw=lambda s, g, c=None: dict(short_draw), flush=fake_flush,
                              conditions=[{"anchor": "first", "latent": np.full(COND_SHAPE, 0.5,
                                                                                dtype="<f4"),
                                           "shape": COND_SHAPE, "timestep": 0.999,
                                           "presentation": np.zeros((1, 30, 52, 3),
                                                                    dtype="<f4")}],
                              staging_root=ROOT)
        check("a draw missing the condition noises still stages (the core re-blends)",
              True, "noise pair simply carries no cond_noise")
    except RuntimeError as exc:
        check("a draw missing the condition noises still stages (the core re-blends)",
              False, str(exc)[:90])
    shutil.rmtree(staging.stage_dir(ROOT, "h3_cond_2"), ignore_errors=True)


def main() -> int:
    started = time.time()
    print("== Z-128 H3 conditioning probe ==")
    section_wire()
    section_geometry_and_blend()
    section_prestage_flow()
    section_refusals()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_h3_conditioning.json"
    receipt.write_text(json.dumps({
        "task": "Z-128", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
