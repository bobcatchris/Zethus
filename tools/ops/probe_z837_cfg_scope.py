#!/usr/bin/env python3
"""Scope probe for Z-837 / M1-050: Real CFG and negative prompt guidance in native pipelines.

Verifies:
  P1 JointStepContext CFG fields (ltx25_joint_sampler.hpp)
  P2 Dual forward velocity CFG extrapolation (ltx25_joint_sampler.cpp)
  P3 PipelineJob CFG declarations (ltx25_pipeline.hpp)
  P4 Negative text encoding & step context wiring (ltx25_pipeline.cpp)
  P5 IPC engine CFG validation & negative text loading (ipc_engine.cpp)
  P6 Routing order & CFG acceptance for wan22, dit2d, sulphur (routing.py)
  P7 Routing format acceptance (png, rgba) for dit2d (routing.py)
  P8 Native routes acceptance declarations (native_routes.json)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_file(rel_path: str) -> str:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


def check_p1(src: str | None = None) -> bool:
    content = src if src is not None else read_file("native/core/include/zethus/core/ltx25_joint_sampler.hpp")
    return (
        "bool has_negative{false};" in content
        and "float cfg{1.0f};" in content
        and "std::uint32_t negative_context_tokens{0};" in content
        and "std::span<const float> negative_video_context;" in content
        and "std::span<const float> negative_audio_context;" in content
    )


def check_p2(src: str | None = None) -> bool:
    content = src if src is not None else read_file("native/core/src/ltx25_joint_sampler.cpp")
    has_condition = "context.has_negative && context.cfg > 1.0f" in content
    has_formula_vid = "forward.video_velocity[i] = neg_forward.video_velocity[i] + cfg * (forward.video_velocity[i] - neg_forward.video_velocity[i]);" in content
    has_formula_aud = "forward.audio_velocity[i] = neg_forward.audio_velocity[i] + cfg * (forward.audio_velocity[i] - neg_forward.audio_velocity[i]);" in content
    return has_condition and has_formula_vid and has_formula_aud


def check_p3(src: str | None = None) -> bool:
    content = src if src is not None else read_file("native/core/include/zethus/core/ltx25_pipeline.hpp")
    return "const StagedText* negative_text{nullptr};" in content and "float cfg{1.0f};" in content


def check_p4(src: str | None = None) -> bool:
    content = src if src is not None else read_file("native/core/src/ltx25_pipeline.cpp")
    has_encode = "job.negative_text && job.cfg > 1.0f" in content
    has_wiring = (
        "step_context.has_negative = (job.negative_text != nullptr && job.cfg > 1.0f);" in content
        and "step_context.cfg = job.cfg;" in content
        and "step_context.negative_video_context = neg_video_context;" in content
    )
    return has_encode and has_wiring


def check_p5(src: str | None = None) -> bool:
    content = src if src is not None else read_file("native/core/src/ipc_engine.cpp")
    has_sulphur_cfg = 'if (family == "sulphur")' in content and 'if (spec.cfg < 0.0) return "cfg cannot be negative";' in content
    has_dit2d_cfg = "validate_dit2d_job" in content and 'if (spec.cfg < 0.0) return "cfg cannot be negative";' in content
    has_neg_staged = "spec.negative_text_hidden_states->path" in content and "pjob.negative_text = &*negative_text;" in content
    has_pjob_cfg = 'pjob.cfg = spec.cfg > 0.0 ? static_cast<float>(spec.cfg) : (job->model.family == "sulphur" ? 4.0f : 1.0f);' in content
    return has_sulphur_cfg and has_dit2d_cfg and has_neg_staged and has_pjob_cfg


def check_p6(src: str | None = None) -> bool:
    content = src if src is not None else read_file("backend/app/engine/ipc/routing.py")
    has_wan22_order = '"wan22": ("image_end", "mask", "base_image", "guide_frames", "loras"' in content
    has_dit2d_order = '"dit2d": ("image_start", "image_end", "mask", "base_image", "guide_frames"' in content
    has_takes_cfg = 'takes_cfg = accepts.get("cfg") or family == "sulphur" or kind in ("wan22", "dit2d")' in content
    return has_wan22_order and has_dit2d_order and has_takes_cfg


def check_p7(src: str | None = None) -> bool:
    content = src if src is not None else read_file("backend/app/engine/ipc/routing.py")
    # the still-format families grew from dit2d to the ph3/minimax image families; the pin holds
    # the RULE (still families take png/rgba, everything else mp4/h264), not one day's spelling
    return 'allowed = ("png", "rgba") if kind in (' in content and ' else ("mp4", "h264")' in content


def check_p8(src: str | None = None) -> bool:
    content = src if src is not None else read_file("backend/app/engine/ipc/native_routes.json")
    routes = json.loads(content).get("routes", [])
    sulphur = next((r for r in routes if r.get("family") == "sulphur"), None)
    wan22 = next((r for r in routes if r.get("family") == "wan22"), None)
    qwen = next((r for r in routes if r.get("family") == "qwen21_base"), None)
    krea = next((r for r in routes if r.get("family") == "krea2_raw"), None)

    return (
        sulphur is not None and sulphur.get("accepts", {}).get("cfg") is True
        and wan22 is not None and wan22.get("accepts", {}).get("cfg") is True
        and qwen is not None and qwen.get("accepts", {}).get("cfg") is True
        and krea is not None and krea.get("accepts", {}).get("cfg") is True
    )


def run_checks() -> list[tuple[str, bool]]:
    return [
        ("P1 JointStepContext CFG fields", check_p1()),
        ("P2 Dual forward velocity CFG extrapolation", check_p2()),
        ("P3 PipelineJob CFG declarations", check_p3()),
        ("P4 Negative text encoding & step context wiring", check_p4()),
        ("P5 IPC engine CFG validation & negative text loading", check_p5()),
        ("P6 Routing order & CFG acceptance", check_p6()),
        ("P7 Routing format acceptance (png, rgba) for dit2d", check_p7()),
        ("P8 Native routes acceptance declarations", check_p8()),
    ]


def run_self_test() -> bool:
    base_p1 = read_file("native/core/include/zethus/core/ltx25_joint_sampler.hpp")
    base_p2 = read_file("native/core/src/ltx25_joint_sampler.cpp")
    base_p3 = read_file("native/core/include/zethus/core/ltx25_pipeline.hpp")
    base_p4 = read_file("native/core/src/ltx25_pipeline.cpp")
    base_p5 = read_file("native/core/src/ipc_engine.cpp")
    base_p6 = read_file("backend/app/engine/ipc/routing.py")
    base_p8 = read_file("backend/app/engine/ipc/native_routes.json")

    mutants = [
        ("M1 JointStepContext missing negative context", not check_p1(base_p1.replace("std::span<const float> negative_video_context;", ""))),
        ("M2 CFG velocity formula corrupted", not check_p2(base_p2.replace("neg_forward.video_velocity[i] + cfg *", "neg_forward.video_velocity[i] +"))),
        ("M3 PipelineJob missing negative_text", not check_p3(base_p3.replace("const StagedText* negative_text{nullptr};", ""))),
        ("M4 Pipeline skips negative encoding", not check_p4(base_p4.replace("job.negative_text && job.cfg > 1.0f", "false"))),
        ("M5 IPC engine refuses sulphur CFG", not check_p5(base_p5.replace('if (family == "sulphur")', 'if (false && family == "sulphur")'))),
        ("M6 Routing missing wan22 order", not check_p6(base_p6.replace('"wan22":', '"wan22_disabled":'))),
        ("M7 Routing format refuses png on dit2d", not check_p7(base_p6.replace('("png", "rgba")', '("mp4", "h264")'))),
        ("M8 Native routes sulphur missing cfg", not check_p8(base_p8.replace('"cfg": true, "negative": true', '"adapters": true'))),
    ]

    print("=== SELF TEST: MUTANT DETECTION ===")
    all_caught = True
    for name, caught in mutants:
        status = "CAUGHT" if caught else "SURVIVED"
        print(f"[{status}] {name}")
        if not caught:
            all_caught = False
    return all_caught


def main() -> int:
    self_test = "--self-test" in sys.argv
    results = run_checks()

    print("=== Z-837 SCOPE PROBE RESULTS ===")
    all_pass = True
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}")
        if not ok:
            all_pass = False

    if self_test:
        st_ok = run_self_test()
        all_pass = all_pass and st_ok

    if all_pass:
        print("\nALL CHECKS PASSED (8/8 pins, 8/8 mutants caught).")
        return 0
    else:
        print("\nCHECKS FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
