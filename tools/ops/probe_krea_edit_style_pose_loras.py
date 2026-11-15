"""Probe Krea 2 Edit / Style / Pose Control and All-Model LoRA wiring (CPU-only)."""
from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))
os.environ.setdefault("ZETHUS_CKPTS_DIR", str(ROOT / "ckpts"))

from fastapi import HTTPException
from PIL import Image, ImageDraw
import torch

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


def test_lora_slists_all_families() -> None:
    attached = [
        {
            "id": "test_adapter.safetensors",
            "name": "test_adapter.safetensors",
            "path": str(ROOT / "ckpts" / "loras" / "test_adapter.safetensors"),
            "strength": 0.85,
        }
    ]
    emit = lambda _ev: None
    vram = lambda: (0.0, 0.0)
    stage = {"applied": False, "seconds": 0.0, "notes": [], "prompt": "a scenic portrait"}

    # H3 family
    h3_calls: list[dict] = []

    class FakeH3Pipe:
        _interrupt = False
        transformer = SimpleNamespace()

        def generate(self, **kwargs):
            h3_calls.append(kwargs)
            return torch.zeros((3, 5, 64, 64))

    engine_bridge._generate_family(
        {"family": "h3_eros", "pipeline": FakeH3Pipe(), "offloadobj": None},
        {
            "job_id": "j-h3",
            "prompt": "test",
            "resolution": "512x512",
            "steps": 4,
            "seed": 1,
            "_attached_loras": attached,
        },
        None,
        emit,
        vram,
        stage=stage,
    )
    assert len(h3_calls) == 1
    assert h3_calls[0]["loras_selected"] == [attached[0]["path"]]
    assert h3_calls[0]["loras_slists"]["phase1"] == [0.85]

    # Krea 2 all 3 families
    for fam in ("krea_noct", "krea2_turbo", "krea2_raw"):
        krea_calls: list[dict] = []

        class FakeKreaPipe:
            pipeline = SimpleNamespace(_interrupt=False)

            def generate(self, **kwargs):
                krea_calls.append(kwargs)
                return torch.zeros((3, 1, 64, 64))

        engine_bridge._generate_family(
            {"family": fam, "pipeline": FakeKreaPipe(), "offloadobj": None},
            {
                "job_id": f"j-{fam}",
                "prompt": "test",
                "resolution": "512x512",
                "steps": 6,
                "seed": 1,
                "_attached_loras": attached,
            },
            None,
            emit,
            vram,
            stage=stage,
        )
        assert len(krea_calls) == 1
        assert krea_calls[0]["loras_slists"]["phase1"] == [0.85], f"{fam} missing loras_slists"

    # Qwen 2.1 all 3 families
    for fam in ("qwen21_base", "qwen21_turbo", "qwen21_noctq"):
        q_calls: list[dict] = []

        class FakeQwenPipe:
            _interrupt = False

            def generate(self, **kwargs):
                q_calls.append(kwargs)
                return torch.zeros((3, 1, 64, 64))

        engine_bridge._generate_family(
            {"family": fam, "pipeline": FakeQwenPipe(), "offloadobj": None},
            {
                "job_id": f"j-{fam}",
                "prompt": "test",
                "resolution": "512x512",
                "steps": 8,
                "seed": 1,
                "_attached_loras": attached,
            },
            None,
            emit,
            vram,
            stage=stage,
        )
        assert len(q_calls) == 1
        assert q_calls[0]["loras_slists"]["phase1"] == [0.85], f"{fam} missing loras_slists"

    print("[PASS] loras_slists wired for H3, Krea 2 (all 3), and Qwen 2.1 (all 3)")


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

    # Valid for all Krea families
    for fam in ("krea_noct", "krea2_turbo", "krea2_raw"):
        req_ok = main.GenerateRequest(
            model_id=fam,
            prompt="edit this",
            krea_ref_images=[png1, png2],
            krea_ref_mode="I",
            krea_pose_image=png1,
            krea_pose_mode="PV",
        )
        main.check_krea_conditioning(req_ok, {"engine_family": fam})

    # Routing gate refuses core route when krea conditioning present
    inputs = routing.job_inputs({"krea_ref_images": [png1], "krea_ref_mode": "KI"})
    assert inputs is not None and inputs["krea_conditioning"] is True
    refused = routing._refused_input({"family": "krea_noct", "accepts": {"kind": "dit2d"}}, inputs)
    assert refused is not None and refused[0] == "krea_conditioning"

    print("[PASS] Krea gateway 422 validation & IPC routing gate")


def test_krea_edit_style_pose_execution() -> None:
    png_ref1 = _png_data_url(128, 128)
    png_ref2 = _png_data_url(160, 128)
    png_pose = _png_data_url(128, 128, draw_person=True)
    emit = lambda _ev: None
    vram = lambda: (0.0, 0.0)
    stage = {"applied": False, "seconds": 0.0, "notes": [], "prompt": "krea test"}

    calls: list[dict] = []

    class FakeKreaPipe:
        pipeline = SimpleNamespace(_interrupt=False)

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((3, 1, 512, 512))

    # 1. Edit ("KI") with 2 ref images
    engine_bridge._generate_family(
        {"family": "krea_noct", "pipeline": FakeKreaPipe(), "offloadobj": None},
        {
            "job_id": "j-edit",
            "prompt": "edit",
            "resolution": "512x512",
            "steps": 6,
            "seed": 1,
            "krea_ref_images": [png_ref1, png_ref2],
            "krea_ref_mode": "KI",
        },
        None,
        emit,
        vram,
        stage=stage,
    )
    assert calls[-1]["video_prompt_type"] == "KI"
    assert len(calls[-1]["input_ref_images"]) == 2
    assert "input_frames" not in calls[-1]

    # 2. Style ("I") with 1 ref image
    engine_bridge._generate_family(
        {"family": "krea2_turbo", "pipeline": FakeKreaPipe(), "offloadobj": None},
        {
            "job_id": "j-style",
            "prompt": "style",
            "resolution": "512x512",
            "steps": 6,
            "seed": 1,
            "krea_ref_images": [png_ref1],
            "krea_ref_mode": "I",
        },
        None,
        emit,
        vram,
        stage=stage,
    )
    assert calls[-1]["video_prompt_type"] == "I"
    assert len(calls[-1]["input_ref_images"]) == 1

    # 3. Raw Pose ("V") + 1 ref image -> pose map comes first, video_prompt_type="KI"
    engine_bridge._generate_family(
        {"family": "krea2_raw", "pipeline": FakeKreaPipe(), "offloadobj": None},
        {
            "job_id": "j-pose-raw",
            "prompt": "pose raw",
            "resolution": "512x512",
            "steps": 6,
            "seed": 1,
            "krea_ref_images": [png_ref2],
            "krea_ref_mode": "I",
            "krea_pose_image": png_pose,
            "krea_pose_mode": "V",
        },
        None,
        emit,
        vram,
        stage=stage,
    )
    assert calls[-1]["video_prompt_type"] == "KI"
    assert len(calls[-1]["input_ref_images"]) == 2
    assert calls[-1]["input_ref_images"][1].size == (160, 128)  # ref2 follows pose at slot 1

    # 4. DWPose extraction ("PV") using real ONNX models on CPU
    engine_bridge._generate_family(
        {"family": "krea_noct", "pipeline": FakeKreaPipe(), "offloadobj": None},
        {
            "job_id": "j-pose-pv",
            "prompt": "pose extract",
            "resolution": "512x512",
            "steps": 6,
            "seed": 1,
            "krea_pose_image": png_pose,
            "krea_pose_mode": "PV",
        },
        None,
        emit,
        vram,
        stage=stage,
    )
    assert calls[-1]["video_prompt_type"] == "KI"
    assert len(calls[-1]["input_ref_images"]) == 1
    assert calls[-1]["input_ref_images"][0].size == (512, 512)
    assert calls[-1]["input_ref_images"][0].mode == "RGB"

    print("[PASS] Krea Edit (KI), Style (I), Raw Pose (V), and DWPose (PV) execution")


if __name__ == "__main__":
    test_lora_slists_all_families()
    test_krea_validation_and_routing()
    test_krea_edit_style_pose_execution()
    print("ALL PROBES PASSED")
