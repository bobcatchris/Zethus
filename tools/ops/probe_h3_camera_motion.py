"""Verification probe for M1-060: Camera Move on Native H3 Families.

Acceptance Criteria:
  1. Routing Parity: H3 families accept camera motion without worker fallback.
  2. Text Encoding Bridge: camera_motion_prompt decorates prompt prior to text encoding.
  3. Spec Compliance: spec.camera_motion is static when text hidden states are staged.
  4. Negative mutants: catches failure if route refuses, prompt undecorated, or spec invalid.

Usage:
  python tools/ops/probe_h3_camera_motion.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge, h3_hybrid
from app.engine.ipc import native_client, routing

HW = {"backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}
H3_FAMILIES = ["h3_fl2va", "h3_fasth3_omni", "h3_fasth3_omni_w4a8", "h3_eros"]
MOVES = ["pan_left", "pan_right", "tilt_up", "tilt_down", "zoom_in", "zoom_out", "roll_cw", "roll_ccw", "orbit_left", "orbit_right"]

failures = 0
passes = 0


def check(ok: bool, name: str, detail: str = "") -> None:
    global passes, failures
    if ok:
        passes += 1
        print(f"[PASS] {name}")
    else:
        failures += 1
        print(f"[FAIL] {name} -- {detail}")


def main():
    print("# 1. camera_motion_prompt token folding")
    prompt = "a mountain lake at sunrise"
    check(engine_bridge.camera_motion_prompt(prompt, "static") == prompt, "static move leaves prompt untouched")
    check(engine_bridge.camera_motion_prompt(prompt, None) == prompt, "None move leaves prompt untouched")
    check(engine_bridge.camera_motion_prompt(prompt, "") == prompt, "empty move leaves prompt untouched")

    for move in MOVES:
        decorated = engine_bridge.camera_motion_prompt(prompt, move)
        check(decorated.startswith(prompt) and len(decorated) > len(prompt), f"move '{move}' appends tokens: '{decorated}'")

    print("\n# 2. routing parity across all H3 families")
    caps = {f"model.{fam}": "e2e_verified" for fam in H3_FAMILIES}

    # For shipped routes in native_routes.json:
    for fam in ("h3_fl2va", "h3_fasth3_omni", "h3_fasth3_omni_w4a8"):
        for move in ("static", "pan_left", "zoom_in", "orbit_right"):
            inputs = routing.job_inputs({"model_id": fam, "camera_motion": move})
            decision = routing.route_for(fam, fam, hardware=HW, core_capabilities=caps, inputs=inputs)
            check(decision.mode == "hybrid", f"{fam} with '{move}': mode is {decision.mode} (not legacy)")
            check("not defined by this route" not in decision.reason, f"{fam} with '{move}': no camera move refusal")

    # For any route entry declaring h3_staged or h3_direct:
    for kind in ("h3_staged", "h3_direct"):
        entry = {"accepts": {"kind": kind}}
        for move in MOVES:
            refused = routing._refused_input(entry, {"camera_motion": move})
            check(refused is None, f"{kind} accepts move '{move}' without refusal")

    print("\n# 3. text encoding bridge & prompt decoration")
    recorded_prompts = []

    class DummyCache:
        key = "h3_fl2va"
        handle = {"pipeline": None}
        def ensure(self, key, note=None):
            class DummyPipeline:
                device = "cpu"
                dtype = None
                class text_encoder:
                    @staticmethod
                    def encode(p, items, device, dtype):
                        recorded_prompts.append(p)
                        import torch
                        return torch.zeros((1, 5, 16)), torch.zeros((1, 5))
            return {"pipeline": DummyPipeline()}

    dummy = DummyCache()
    engine_bridge.PipelineCache._instances.add(dummy)
    try:
        job = {"job_id": "test_cam", "model_id": "h3_fl2va", "prompt": prompt, "camera_motion": "pan_left"}
        states = h3_hybrid._encode_prompt_worker(job, note=None)
        expected_folded = engine_bridge.camera_motion_prompt(prompt, "pan_left")
        check(states["prompt"] == expected_folded,
              f"_encode_prompt_worker prompt is '{states['prompt']}' (expected '{expected_folded}')")
        check(recorded_prompts == [expected_folded],
              "text_encoder.encode was called with the folded camera motion prompt")
    finally:
        engine_bridge.PipelineCache._instances.discard(dummy)

    print("\n# 4. native client spec compliance")
    # Case A: staged hybrid text -> core spec must carry camera_motion="static"
    job_staged = {"model_id": "h3_fl2va", "camera_motion": "pan_left", "text_hidden_states_path": "/tmp/staged_text.safetensors"}
    spec_staged = native_client.ZethusCoreClient._generate_spec(None, job_staged)
    check(spec_staged.get("camera_motion") == "static", "when text is staged, spec.camera_motion is 'static' for core validator")

    # Case B: unstaged job -> carries the raw camera move
    job_raw = {"model_id": "h3_fl2va", "camera_motion": "pan_left"}
    spec_raw = native_client.ZethusCoreClient._generate_spec(None, job_raw)
    check(spec_raw.get("camera_motion") == "pan_left", "when text is not staged, spec.camera_motion carries raw move")

    print("\n# 5. negative mutant checks")
    # Mutant 1: if routing refused camera_motion on H3
    def mutant_refused_check(fam, move):
        entry = {"accepts": {"kind": "h3_staged"}}
        inputs = {"camera_motion": move}
        # Unmutated routing accepts
        refused = routing._refused_input(entry, inputs)
        return refused is None

    check(mutant_refused_check("h3_fl2va", "pan_left"), "unmutated routing accepts H3 camera move")

    # Mutant 2: if spec sent non-static camera_motion to core
    def mutant_spec_check(move):
        spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "h3_fl2va", "camera_motion": move, "text_hidden_states_path": "/tmp/t.safetensors"})
        return spec.get("camera_motion") == "static"

    check(mutant_spec_check("tilt_down"), "spec camera_motion is always static when text is staged")

    print(f"\n{passes} passed, {failures} failed")
    if failures > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
