"""Z-128 probe: H3 first/last frame conditioning on the IPC handoff, on the CPU (no torch model, no GPU).

Since 2026-12-20 nothing on this side makes a job's keyframe latents: the worker's conditioning encode is gone and the core's picture stage (IPC 1.6,
``pictures.h3``) encodes the job's pictures itself from raw pixels. What this probe holds:

  A. the wire - ``first_frame_latent`` / ``end_frame_latent`` (GenerateSpec tags
     30/31) round-trip, and a v1.1 peer's frame still decodes without them
  B. the geometry - a conditioning latent is (1, 24, 1, latent_h, latent_w):
     one latent frame at the target's 16-snapped grid, the grid the core's
     picture stage encodes at and its decode reads
  C. the noise-aug contract - the reference blends a keyframe latent with its
     own randn draw at VISUAL_COND_TIMESTEP = 0.999
     (``rows.mul(timestep).add_(noise, alpha=1.0 - timestep)``)
  D. the pre-stage flow - both anchors go as pixel files in presentation order
     (first, then end), nothing is encoded or drawn here, no latent or noise
     file is staged, the ids carry one placeholder per picture, the manifest
     names the core's picture stage, and the handoff spec carries the two
     pictures and no conditioning ref
  E. the refusals - the pre-stage takes no conditioning hook (a latent cannot
     reach it from here), and a picture job at a size the core's stage does not
     take is refused by name with nothing staged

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


def _picture() -> str:
    """A small PNG as plain base64: a job's first or last picture."""
    import base64
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 200, 30)).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def _core_with_every_h3_stage() -> dict:
    """A connected core that claims text.qwen3vl, pictures.h3 and decode.h3 at the route table's minimum."""
    from app.engine import engine_bridge

    return {engine_bridge.CORE_H3_TEXT_CAPABILITY: "e2e_verified", engine_bridge.CORE_H3_PICTURES_CAPABILITY: "e2e_verified",
            engine_bridge.CORE_H3_DECODE_CAPABILITY: "e2e_verified"}


def _stub_ids():
    """Tokenisers that need no checkpoint (two ids for the prompt, one placeholder per picture before them); returns what to restore."""
    from app.engine import qwen_tokens

    saved = qwen_tokens.prompt_token_ids, qwen_tokens.prompt_token_ids_with_pictures
    qwen_tokens.prompt_token_ids = lambda encoder, prompt: [7, 8]
    qwen_tokens.prompt_token_ids_with_pictures = lambda encoder, prompt, pictures: [qwen_tokens.IMAGE_PAD] * pictures + [7, 8]
    return saved


def _draw_into(order: list):
    def fake_draw(seed, geometry, condition_shapes=None):
        order.append(f"draw:{len(condition_shapes or ())}")
        return {"video_noise": np.zeros((1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"]), dtype="<f4"),
                "audio_noise": np.zeros((1, 32, 2, geometry["audio_t"]), dtype="<f4"),
                "condition_noises": [np.full(shape, 0.25, dtype="<f4") for shape in (condition_shapes or ())]}
    return fake_draw


def _flush_into(order: list):
    def fake_flush(note=None):
        order.append("flush")
        return {"pipelines_released": 0, "gc_collected": True, "cache_emptied": False}
    return fake_flush


def section_prestage_flow() -> None:
    from app.engine import h3_hybrid, qwen_tokens
    from app.engine.ipc.native_client import ZethusCoreClient

    order: list[str] = []
    saved_ids, tape_word = _stub_ids(), os.environ.pop("ZETHUS_H3_CORE_TAPE", None)
    picture = _picture()
    job = {"job_id": "h3_cond_1", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "a paper boat crossing a puddle", "resolution": "832x480",
           "frames": FRAMES, "steps": 8, "seed": 1234,
           "image_b64": picture, "image_end_b64": picture}
    try:
        staged = h3_hybrid.h3_prestage(job, emit=lambda e: None, draw=_draw_into(order), flush=_flush_into(order),
                                       staging_root=ROOT, encoder_file="enc.safetensors", core_capabilities=_core_with_every_h3_stage())
        check("nothing is encoded or drawn for a pictured job: the core makes the keyframe latents from the pictures itself",
              order == ["flush"], str(order))
        check("no conditioning latent is staged: the job carries the two pictures as pixel files and no latent or noise file",
              not any(key in staged for key in ("first_frame_latent_path", "end_frame_latent_path", "initial_video_noise_path", "initial_audio_noise_path"))
              and Path(staged["first_picture_rgb_path"]).name == "first_picture.rgb" and Path(staged["last_picture_rgb_path"]).name == "last_picture.rgb",
              str(sorted(staged)))
        check("the ids carry one placeholder per picture (the core repeats each for its picture's rows)",
              staged["text_token_ids"].count(qwen_tokens.IMAGE_PAD) == 2, str(staged["text_token_ids"]))
        manifest = json.loads(Path(staged["staging"]["dir"], "manifest.json").read_text(encoding="utf-8"))
        check("the manifest names the core's picture stage and both anchors in presentation order, and no conditioning latent",
              manifest.get("picture_stage") == "core" and [entry["anchor"] for entry in manifest["pictures"]] == ["first", "end"]
              and "first_frame_latent" not in manifest and "end_frame_latent" not in manifest,
              json.dumps({key: manifest.get(key) for key in ("picture_stage", "pictures")})[:160])
        # the reference's own draw: the two condition noises are drawn before the video noise (the core's picture stage draws a pictured job's tape this way)
        noises = h3_hybrid.draw_initial_noise(1234, staged["geometry"], [COND_SHAPE, COND_SHAPE])
        reference = h3_hybrid.draw_initial_noise(1234, staged["geometry"])
        check("both condition draws lead the tape (the video noise shifts)",
              len(noises["condition_noises"]) == 2
              and not np.array_equal(noises["video_noise"], reference["video_noise"]))
        spec = ZethusCoreClient._generate_spec(ZethusCoreClient.__new__(ZethusCoreClient), {**job, **staged})
        check("the handoff spec carries the two pictures as pixels and no conditioning ref",
              spec.get("first_picture_rgb", {}).get("path") == staged["first_picture_rgb_path"]
              and spec.get("last_picture_rgb", {}).get("path") == staged["last_picture_rgb_path"]
              and "first_frame_latent" not in spec and "end_frame_latent" not in spec,
              json.dumps({key: spec.get(key) for key in ("first_picture_rgb", "last_picture_rgb", "first_frame_latent", "end_frame_latent")})[:200])
    finally:
        qwen_tokens.prompt_token_ids, qwen_tokens.prompt_token_ids_with_pictures = saved_ids
        if tape_word is not None:
            os.environ["ZETHUS_H3_CORE_TAPE"] = tape_word
        shutil.rmtree(staging.stage_dir(ROOT, "h3_cond_1"), ignore_errors=True)


def section_refusals() -> None:
    import inspect

    from app.engine import h3_hybrid

    parameters = inspect.signature(h3_hybrid.h3_prestage).parameters
    check("the pre-stage takes no conditioning hook: a latent can no longer reach it from this side",
          not ({"conditions", "encode"} & set(parameters)), str(sorted(parameters)))
    job = {"job_id": "h3_cond_2", "model_id": "MiniMax-H3-FL2VA_int8_convrot",
           "prompt": "p", "resolution": "840x480", "frames": FRAMES, "steps": 8, "seed": 1,
           "image_b64": _picture()}
    try:
        h3_hybrid.h3_prestage(job, emit=lambda e: None, draw=_draw_into([]), flush=_flush_into([]),
                              staging_root=ROOT, encoder_file="enc.safetensors", core_capabilities=_core_with_every_h3_stage())
        check("a picture job at a size the core's picture stage does not take is refused by name", False, "no error")
    except RuntimeError as exc:
        check("a picture job at a size the core's picture stage does not take is refused by name",
              "multiple of 16" in str(exc) and "840x480" in str(exc), str(exc)[:120])
    check("...and nothing was staged for it", not staging.stage_dir(ROOT, "h3_cond_2").exists())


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
