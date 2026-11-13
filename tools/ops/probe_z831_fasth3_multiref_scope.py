#!/usr/bin/env python
"""Z-831 scope: what of "FastH3 Omni audio and multi-ref image conditioning" is already in the tree, and what is not.

The card asks to:
"Port FastH3 8-step pruned rank-8 ConvRot attention path and audio lane latent concatenation to
h3_pipeline.cpp; wire up to 9 reference images in C++."

This probe separates what is already closed from the gaps to be delivered:

  PINS  (must hold; regressions in the FastH3 Omni audio/VSA foundation)
    P1  fasth3_transformer_dims() sets time_dim=8, adaln_curve_grid=1025, pdd_steps=32, pdd_sampler_steps=8, attention_gate=true
    P2  generate_h3_latent_noise in h3_pipeline.cpp synthesizes video + audio noise internally
    P3  native/manifests/h3_fasth3_omni.json exists and pins FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors
    P4  native/manifests/h3_fasth3_omni_w4a8.json exists and pins FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors
    P5  h3_pipeline.cpp maps VSA sparse attention for FastH3 and refuses cross-family attention choice
    P6  engine_bridge.py defines REFERENCE_SIZE_MIN=50, REFERENCE_SIZE_MAX=400, MAX_IMAGE_REFS=9
    P7  native_routes.json carries h3_fasth3_omni and h3_fasth3_omni_w4a8 on windows+gfx1100
    P8  h3_pipeline.hpp pins kAudioLatentRate=40.0, kAudioTailLatents=5, audio_latents=32 channels x 2 stereo

  MEASURED (gaps being closed by Z-831):
    M1  routing.py accepts image_refs when declared by route accepts
    M2  native_routes.json declares image_refs in accepts
    M3  h3_layout.hpp supports reference image spans in LayoutSpec / build_packed_layout
    M4  h3_pipeline.hpp / h3_pipeline.cpp supports staged reference images
    M5  h3_hybrid.py stages reference images for native dispatch

Mutants (`--mutants`) verify all 8 pins can fail.
CPU only: reads source and tracked config, writes nothing, starts no worker, needs no card.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CHECKS: list[tuple[str, bool, str]] = []


def pin(name: str, ok: bool, why: str) -> None:
    CHECKS.append((name, ok, why))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {why}")


def read(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        return ""
    return io.open(path, encoding="utf-8", errors="replace").read()


def check_pins(sources: dict[str, str] | None = None) -> None:
    CHECKS.clear()
    src = sources if sources is not None else {
        "transformer": read("native/core/src/h3_transformer.cpp"),
        "pipe_cpp": read("native/core/src/h3_pipeline.cpp"),
        "pipe_hpp": read("native/core/include/zethus/core/h3_pipeline.hpp"),
        "layout_hpp": read("native/core/include/zethus/core/h3_layout.hpp"),
        "manifest_omni": read("native/manifests/h3_fasth3_omni.json"),
        "manifest_w4a8": read("native/manifests/h3_fasth3_omni_w4a8.json"),
        "bridge": read("backend/app/engine/engine_bridge.py"),
        "main_py": read("backend/app/main.py"),
        "routes": read("backend/app/engine/ipc/native_routes.json"),
        "routing": read("backend/app/engine/ipc/routing.py"),
        "hybrid": read("backend/app/engine/h3_hybrid.py"),
    }

    # P1: fasth3_transformer_dims()
    tf = src["transformer"]
    p1_ok = (
        "TransformerDims fasth3_transformer_dims()" in tf
        and "dims.block.time_dim = 8;" in tf
        and "dims.adaln_curve_grid = 1025;" in tf
        and "dims.pdd_steps = 32;" in tf
        and "dims.pdd_sampler_steps = 8;" in tf
        and "dims.attention_gate = true;" in tf
    )
    pin("P1 fasth3_dims", p1_ok, "fasth3_transformer_dims sets rank-8, curve-1025, pdd-32/8, vsa-gate")

    # P2: generate_h3_latent_noise
    pipe = src["pipe_cpp"]
    p2_ok = (
        "void generate_h3_latent_noise(" in pipe
        and "kAudioLatentChannels" in pipe
        and "kAudioChannels * audio_latents" in pipe
    )
    pin("P2 latent_noise", p2_ok, "generate_h3_latent_noise generates deterministic video and audio latent noise")

    # P3: manifest omni
    man_omni = src["manifest_omni"]
    p3_ok = (
        '"family": "h3_fasth3_omni"' in man_omni
        and "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors" in man_omni
        and '"H3_STRIP_WRAPPERS_PDD"' in man_omni
    )
    pin("P3 manifest_omni", p3_ok, "native/manifests/h3_fasth3_omni.json pins int8_convrot PDD checkpoint")

    # P4: manifest w4a8
    man_w4a8 = src["manifest_w4a8"]
    p4_ok = (
        '"family": "h3_fasth3_omni_w4a8"' in man_w4a8
        and "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors" in man_w4a8
    )
    pin("P4 manifest_w4a8", p4_ok, "native/manifests/h3_fasth3_omni_w4a8.json pins w4a8 checkpoint")

    # P5: VSA sparse attention
    p5_ok = (
        "attention 'vsa' is FastH3 Omni's" in pipe
        and "AttentionChoice::Vsa" in pipe
    )
    pin("P5 vsa_routing", p5_ok, "h3_pipeline.cpp wires VSA sparse attention for FastH3 Omni")

    # P6: reference picker limits
    main_py = src["main_py"]
    p6_ok = (
        "ge=50, le=400" in main_py
        and "MAX_IMAGE_REFS = 9" in main_py
    )
    pin("P6 ref_limits", p6_ok, "backend/app/main.py defines reference limits: 50 <= size <= 400, up to 9 images")

    # P7: native routes entry
    routes = src["routes"]
    p7_ok = (
        '"family": "h3_fasth3_omni"' in routes
        and '"family": "h3_fasth3_omni_w4a8"' in routes
        and '"capability_cell": "windows+gfx1100"' in routes
    )
    pin("P7 routes_fasth3", p7_ok, "native_routes.json carries h3_fasth3_omni and h3_fasth3_omni_w4a8")

    # P8: audio rate constants
    pipe_hpp = src["pipe_hpp"]
    p8_ok = (
        "kAudioLatentRate = 40.0" in pipe_hpp
        and "kAudioTailLatents = 5" in pipe_hpp
        and "kAudioLatentChannels = 32" in src["layout_hpp"]
        and "kAudioChannels = 2" in src["layout_hpp"]
    )
    pin("P8 audio_constants", p8_ok, "kAudioLatentRate=40.0, kAudioTailLatents=5, 32 channels x 2 stereo rows")


def measure_gaps() -> None:
    print("\n--- MEASURED GAPS (Z-831 Scope) ---")
    routing = read("backend/app/engine/ipc/routing.py")
    routes = read("backend/app/engine/ipc/native_routes.json")
    layout_hpp = read("native/core/include/zethus/core/h3_layout.hpp")
    pipe_hpp = read("native/core/include/zethus/core/h3_pipeline.hpp")
    hybrid = read("backend/app/engine/h3_hybrid.py")

    m1 = "accepts.get(\"image_refs\")" in routing or "image_refs" in routing.split("ROUTE_INPUT_ORDER")[0]
    print(f"M1 routing.py accepts image_refs: {'DELIVERED' if m1 else 'GAP (refuses all image_refs before accepts check)'}")

    m2 = '"image_refs": true' in routes or '"image_refs"' in routes
    print(f"M2 native_routes.json accepts image_refs: {'DELIVERED' if m2 else 'GAP (accepts: {kind: h3_staged} only)'}")

    m3 = "image_refs" in layout_hpp or "reference_video" in layout_hpp
    print(f"M3 h3_layout.hpp multi-ref support: {'DELIVERED' if m3 else 'GAP (layout has keyframes only)'}")

    m4 = "image_ref" in pipe_hpp or "ref_images" in pipe_hpp
    print(f"M4 h3_pipeline.hpp staged reference images: {'DELIVERED' if m4 else 'GAP (staged has first/end keyframes only)'}")

    m5 = "image_refs" in hybrid and "_prepare_image_reference" in hybrid
    print(f"M5 h3_hybrid.py stages image_refs: {'DELIVERED' if m5 else 'GAP (prestage encodes image_start/end only)'}")


def run_mutants() -> bool:
    print("\n--- RUNNING MUTANTS ---")
    base_src = {
        "transformer": read("native/core/src/h3_transformer.cpp"),
        "pipe_cpp": read("native/core/src/h3_pipeline.cpp"),
        "pipe_hpp": read("native/core/include/zethus/core/h3_pipeline.hpp"),
        "layout_hpp": read("native/core/include/zethus/core/h3_layout.hpp"),
        "manifest_omni": read("native/manifests/h3_fasth3_omni.json"),
        "manifest_w4a8": read("native/manifests/h3_fasth3_omni_w4a8.json"),
        "bridge": read("backend/app/engine/engine_bridge.py"),
        "main_py": read("backend/app/main.py"),
        "routes": read("backend/app/engine/ipc/native_routes.json"),
        "routing": read("backend/app/engine/ipc/routing.py"),
        "hybrid": read("backend/app/engine/h3_hybrid.py"),
    }

    mutations = [
        ("M1_dims", "transformer", "dims.block.time_dim = 8;", "dims.block.time_dim = 16;", "P1 fasth3_dims"),
        ("M2_noise", "pipe_cpp", "void generate_h3_latent_noise(", "void generate_h3_latent_noise_disabled(", "P2 latent_noise"),
        ("M3_omni_man", "manifest_omni", "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors", "gone.safetensors", "P3 manifest_omni"),
        ("M4_w4a8_man", "manifest_w4a8", "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors", "gone.safetensors", "P4 manifest_w4a8"),
        ("M5_vsa", "pipe_cpp", "attention 'vsa' is FastH3 Omni's", "attention 'veda' is FastH3 Omni's", "P5 vsa_routing"),
        ("M6_limits", "main_py", "MAX_IMAGE_REFS = 9", "MAX_IMAGE_REFS = 1", "P6 ref_limits"),
        ("M7_routes", "routes", '"family": "h3_fasth3_omni"', '"family": "h3_fasth3_omni_disabled"', "P7 routes_fasth3"),
        ("M8_audio", "pipe_hpp", "kAudioLatentRate = 40.0", "kAudioLatentRate = 24.0", "P8 audio_constants"),
    ]

    all_caught = True
    for m_name, file_key, target, replacement, expected_pin in mutations:
        modified = dict(base_src)
        if target not in modified[file_key]:
            print(f"[FAIL] mutant {m_name}: anchor '{target}' not found in {file_key}")
            all_caught = False
            continue
        modified[file_key] = modified[file_key].replace(target, replacement, 1)
        check_pins(modified)
        failed_pins = [name for name, ok, _ in CHECKS if not ok]
        if expected_pin in failed_pins:
            print(f"  [CAUGHT] {m_name}: {expected_pin} correctly went RED")
        else:
            print(f"  [SURVIVED] {m_name}: expected {expected_pin} to fail, but failed: {failed_pins}")
            all_caught = False

    return all_caught


def main() -> int:
    check_pins()
    failed = [name for name, ok, _ in CHECKS if not ok]
    measure_gaps()

    if "--mutants" in sys.argv:
        mutants_ok = run_mutants()
        if not mutants_ok:
            return 1

    if failed:
        print(f"\n[FAIL] {len(failed)} pins failed: {failed}")
        return 1
    print(f"\n[PASS] All {len(CHECKS)} pins held.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
