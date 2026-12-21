"""Probe Krea 2 Edit / Style / Pose Control: the gateway's 422 validation and the IPC routing gate (CPU-only, no torch).

The Python execution wiring this probe also ran (the LoRA lists handed to each family's pipeline, and the Edit / Style / Pose
pictures and the DWPose pose map passed to ``_generate_family``) is deleted with the Python engine (handoff 2026-12-20). The
core takes a Krea job's conditioning pictures itself; what stays here is the door: which requests the gateway refuses by name
and what the route carries.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from fastapi import HTTPException
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import main
from app.engine import engine_bridge
from app.engine.ipc import routing


def _png_data_url(width: int = 128, height: int = 128, *, draw_person: bool = False) -> str:
    img = Image.new("RGB", (width, height), (32, 48, 64))
    if draw_person:
        d = ImageDraw.Draw(img)
        # Simple silhouette for DWPose smoke input
        d.ellipse([54, 14, 74, 34], fill=(220, 190, 170))
        d.rectangle([50, 36, 78, 84], fill=(200, 80, 80))
        d.line([50, 40, 34, 76], fill=(220, 190, 170), width=6)
        d.line([78, 40, 94, 76], fill=(220, 190, 170), width=6)
        d.line([56, 84, 52, 120], fill=(70, 90, 180), width=8)
        d.line([72, 84, 76, 120], fill=(70, 90, 180), width=8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")



def test_krea_validation_and_routing() -> None:
    png1 = _png_data_url()
    png2 = _png_data_url()
    png3 = _png_data_url()

    # Non-Krea family -> 422
    req = main.GenerateRequest(
        model_id="qwen21_base", prompt="hi", krea_ref_images=[png1], krea_ref_mode="KI"
    )
    try:
        main.check_krea_conditioning(req, {"engine_family": "qwen21_base"})
        raise AssertionError("expected 422 for non-Krea family")
    except HTTPException as exc:
        assert exc.status_code == 422

    # > 2 refs -> 422
    req = main.GenerateRequest(
        model_id="krea_noct", prompt="hi", krea_ref_images=[png1, png2, png3], krea_ref_mode="I"
    )
    try:
        main.check_krea_conditioning(req, {"engine_family": "krea_noct"})
        raise AssertionError("expected 422 for > 2 ref images")
    except HTTPException as exc:
        assert exc.status_code == 422

    # Valid for all Krea families: a rendered pose map (V). PV (extracting a skeleton from a photo) was the Python DWPose
    # detector's; it is deleted and PV is refused by name on every path (handoff 2026-12-20).
    def pose_request(fam: str, mode: str) -> main.GenerateRequest:
        return main.GenerateRequest(
            model_id=fam,
            prompt="edit this",
            krea_ref_images=[png1, png2],
            krea_ref_mode="I",
            krea_pose_image=png1,
            krea_pose_mode=mode,
        )

    for fam in ("krea_noct", "krea2_turbo", "krea2_raw"):
        main.check_krea_conditioning(pose_request(fam, "V"), {"engine_family": fam})
        try:
            main.check_krea_conditioning(pose_request(fam, "PV"), {"engine_family": fam})
            raise AssertionError(f"{fam}: a PV pose request was accepted")
        except HTTPException as exc:
            assert exc.status_code == 422 and exc.detail == engine_bridge.KREA_POSE_PV_UNAVAILABLE, (exc.status_code, str(exc.detail)[:120])

    # Routing gate: a route of another kind refuses Krea conditioning by name; the dit2d route (the Krea families') takes it,
    # because the core encodes the conditioning pictures itself. The still job asks for png (a video's h264 is refused by
    # the still routes for its own reason, whatever it carries)
    inputs = routing.job_inputs({"krea_ref_images": [png1], "krea_ref_mode": "KI", "format": "png"})
    assert inputs is not None and inputs["krea_conditioning"] is True and inputs["format"] == "png"
    refused = routing._refused_input({"family": "ltx25_distilled", "accepts": {"kind": "two_stage"}}, inputs)
    assert refused is not None and refused[0] == "krea_conditioning", refused
    assert routing._refused_input({"family": "krea_noct", "accepts": {"kind": "dit2d"}}, inputs) is None

    print("[PASS] Krea gateway 422 validation & IPC routing gate")


if __name__ == "__main__":
    test_krea_validation_and_routing()
    print("ALL PROBES PASSED")
