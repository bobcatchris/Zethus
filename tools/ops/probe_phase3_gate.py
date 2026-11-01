"""CPU probe for the frozen ``h3-short`` Phase 3 baseline (Z-131). No GPU, no torch, no model load.

The baseline file (`tools/baselines/h3_short.json`) is the record of what a Phase 3 optimization may not
move: the MiniMax H3 FL2VA workload (`832x480`, `22f`, `8` Euler steps, `shift=12.0` / `audio_shift=3.0`,
`seed 1234`, `32 kHz` audio, Profile 4), the six manifest component digests, the Z-143 legacy Veda anchor,
and the Z-050 converged step ceilings. This probe is the enforcement: it checks the baseline against the
manifest it pins and against the engine's own family table, and it refuses a baseline that has drifted.

It mirrors `probe_phase2_gate.py` because the two workloads answer the same two questions - "is the frozen
contract intact?" and "does this receipt honour it?" - and the same three deliberate choices apply:

  * It validates the *pinned digests against the manifest on disk*, so a regenerated manifest with different
    tensor tables fails here instead of silently redefining the workload between two receipts.
  * It runs *mutation self-tests*: it corrupts a copy of the baseline ten ways and asserts the validator
    rejects every one. A validator that cannot fail is not a gate.
  * It judges a receipt on both arms: `--receipt` for a completion (converged step ceiling, the anchor's
    ruled Option (N) parity - byte identity or cosine + statistical bounds - and native routes where the
    run's attention mode exercises them) and `--cancel-receipt` for a cancellation (the unwind budget,
    zero spill, no clip). A completion-only rule cannot hold for a job stopped mid-denoise.
  * It reads both receipt shapes the tree writes. A native core session (`zethus.native.h3_session/1`) is
    lifted into the same vocabulary by `native_session_view` - the uppercase outcome word, the post-stage
    tail the gateway stamps after `job_completed`, the sibling latent comparison it cites - and nothing is
    defaulted that the receipt does not state, so a null spill stays null and fails rule 4 rather than
    passing as 0.0.

What it cannot prove, stated rather than implied: the pinned component digests are the manifest's
`tensor_table_sha256` / `binding_table_sha256` / `config_sha256`, which hash the tables and embedded config,
not the file bytes, so they detect structural drift but do not prove the weights on disk are untouched. The
legacy anchor is null until Z-143 dumps it, and a receipt with no legacy comparison is judged on its own
native evidence rather than against a cosine that was never measured. A sparse (VSA) pair is judged by the
baseline's declared `latent_envelope` when there is one, and that envelope is an admitted bound, not a
demonstrated parity: it says the sparse path ran rather than the dense one, and promotion stays the Lead's.
A `result.qualification` stamp is checked against the claims committed in `native/qualification/`, which
proves the tree carries the claim, not that the run that produced the stamp was the run the claim names.

    python tools/ops/probe_phase3_gate.py            # baseline vs manifest + mutation self-tests + disk checks
    python tools/ops/probe_phase3_gate.py --receipt outputs/receipts/<stamp>_z147_h3_short_exit.json
    python tools/ops/probe_phase3_gate.py --receipt <completion> --cancel-receipt <cancel> --anchor <z143>
    python tools/ops/probe_phase3_gate.py --receipt <completion> --native-reference <option-n reference>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tools" / "baselines" / "h3_short.json"
PASS = 0
FAIL = 0

# The canonical Phase 3 workload, written out rather than read from the baseline, so a baseline that
# redefines the workload is caught instead of agreeing with itself.
PLAN_GEOMETRY = {"width": 832, "height": 480, "frames": 22, "fps": 24.0, "steps": 8, "seed": 1234}
# The FastH3 Omni arm (Z-148): the same gate ladder, but the reference run is the Z-148 legacy VSA anchor
# (832x480, 175f mid-envelope, 8 PDD steps, seed 1234) and the model ships NO veda predictor, so the native
# claim is transformer only.
PLAN_FH3_GEOMETRY = {"width": 832, "height": 480, "frames": 175, "fps": 24.0, "steps": 8, "seed": 1234}
PLAN_SHIFT = 12.0
PLAN_AUDIO_SHIFT = 3.0
PLAN_AUDIO_RATE = 32000
PLAN_MEMORY_PROFILE = 4
PLAN_PHASES = {"prestage", "denoise", "poststage", "end_to_end"}
PLAN_CANCEL_MS_MAX = 250

# The Z-050 converged ceilings (outputs/receipts/20261028_z050_h3_veda_timing_pass.json). Held here rather
# than read from the baseline, because a baseline cannot police itself: a validator that only asks "is 7.47
# a plausible step time" happily accepts an edit that raised it to 20. Loosening has to touch this table too.
PLAN_CONVERGED_STEP_S_MAX = 7.47
PLAN_CONVERGED_STEP_S_STRETCH = 6.50
PLAN_DENSE_FLASH_STEP_S_MAX = 10.54

PLAN_TIMING_BREAKDOWN = ["prestage_ms", "denoise_ms", "vae_decode_ms", "audio_vae_ms", "mux_ms", "total_ms"]
PLAN_TIMING_SCHEMA = "zethus.phase_timing/1"
PLAN_TIMING_RULES = {
    "every_phase_nonnegative": True,
    "component_sum_lte_end_to_end": True,
    "end_to_end_gte_largest_phase": True,
    "end_to_end_slack_seconds_max": 2.0,
}

# The floors this gate was reviewed with ("path", "min"|"max", floor). min -> may not go below; max -> not
# above. Tightening is always allowed and never needs this edit. The anchor-arm floors below carry the
# Lead's 19:52 ruling (MAILBOX 2bc772c, Option (N) ratified for Phase 3): the gate holds byte-identical
# reproducibility within the native HIP engine across repeat sessions (the --native-reference arm), paired
# with statistical parity against the Z-143 PyTorch anchor - latent_cosine >= 0.95 (was 0.999, which no
# independent implementation reaches: the reference engine's own flash path measures 0.934/0.9866 against
# its own Veda anchor while the native dense chain measures 0.9591/0.9955), std within 0.4% of the
# anchor's and abs_max within 7.4% (measured 0.13%/0.36% and 5.3%).
REVIEWED_FLOORS = [
    ("video.psnr_db_min", "min", 32.0),
    ("video.ssim_min", "min", 0.96),
    ("tensor.latent_cosine_min", "min", 0.95),
    ("tensor.latent_std_rel_dev_max", "max", 0.004),
    ("tensor.latent_abs_max_rel_dev_max", "max", 0.074),
    ("tensor.vae_output_psnr_db_min", "min", 32.0),
    ("audio.rms_relative_tolerance", "max", 0.02),
    ("memory.vram_shared_mb_max", "max", 0.0),
    ("memory.vram_dedicated_peak_mb_max", "max", 20876.0),
    ("memory.core_shared_mb_max", "max", 256.0),
    ("cancel.cancel_latency_ms_max", "max", 250.0),
]

# The components the native core must own, and the ones Python keeps. The transformer is native on every
# hybrid receipt. The Veda predictor's rule is the Lead's 19:52 ruling (b): a component is mandated native
# only when the run's attention mode exercises it - native on a `veda` run, `not_used` on a dense
# (flash/sdpa/auto-resolved) one - and it never routes to Python: a hybrid receipt that ran it on Python
# has not exercised the Phase 3 code at all.
NATIVE_COMPONENTS = ("transformer", "veda_predictor")
HYBRID_COMPONENTS = ("text_encoder", "video_vae", "audio_vae")
CANCEL_OUTCOMES = {"job_cancelled", "cancelled"}

# The residential attention modes: a run that resolved to one of these is a sparse pair, which the dense
# parish floors (tolerances.tensor.*) do not bound (Z-148 stage E: the engine misses 0.95 against its own
# anchor when a handful of bf16 values move by one ulp). The sparse pair is judged by
# tolerances.latent_envelope, when the baseline declares one.
SPARSE_ATTENTION_MODES = {"vsa", "scatter_gated"}

# The native core's own session receipt (Z-146/Z-148). It is not a generation proof: the core writes what it
# saw (COMPLETED, the job's timings with the post-stage tail beside them, the parity measurement in a sibling
# file it cites). native_session_view() reads it into the vocabulary the receipt arm already judges, and
# invents nothing: a field the receipt does not state stays absent so the rule that needs it fails.
NATIVE_SESSION_SCHEMA = "zethus.native.h3_session/1"
NATIVE_LATENT_COMPARE_SCHEMA = "zethus.native.h3_latent_compare/1"

# Per-family canonical workloads (Z-148). The probe validates ONE baseline at a time; `--baseline` selects
# it, and the family's plan is written out here rather than read from the baseline, so a baseline that
# redefines its own workload is caught instead of agreeing with itself. h3_fl2va is the sealed Z-147 arm
# (PLAN_* constants unchanged); h3_fasth3_omni is the Z-148 arm - same geometry shape, transformer only
# (no predictor), its own manifest, and speed bounds derived from its own measured reference run.
FAMILY_PLANS = {
    "h3_fl2va": {
        "workload": "h3-short",
        "geometry": PLAN_GEOMETRY,
        "manifest_path": "native/manifests/h3_fl2va.json",
        "native_components": ("transformer", "veda_predictor"),
        "hybrid_components": HYBRID_COMPONENTS,
        "min_abi": (1, 4),
        "attention_modes": ("veda",),
        "speed": {
            "converged_step_s_max": PLAN_CONVERGED_STEP_S_MAX,
            "converged_step_s_stretch": PLAN_CONVERGED_STEP_S_STRETCH,
            "dense_flash_step_s_max": PLAN_DENSE_FLASH_STEP_S_MAX,
        },
    },
    "h3_fasth3_omni": {
        "workload": "h3-fasth3-omni-short",
        "geometry": PLAN_FH3_GEOMETRY,
        "manifest_path": "native/manifests/h3_fasth3_omni.json",
        "native_components": ("transformer",),
        "hybrid_components": HYBRID_COMPONENTS,
        "min_abi": (1, 8),
        "attention_modes": ("vsa",),
        "speed": {
            # Set from the first measured FastH3 reference run (Z-148 plan stage E: the step-time bound is
            # set from the first measured reference run, as 7.47 was set from Z-050 / Z-143's anchor - not
            # guessed). The legacy reference converged at 14.2958 s/step (receipt 20261029-233848_z148_
            # fasth3_ref_pass.json); no native run exists yet, so ceiling and stretch are the same measured
            # number until the first native FastH3 run refines them.
            "converged_step_s_max": 14.2958,
            "converged_step_s_stretch": 14.2958,
            "dense_flash_step_s_max": 14.2958,
        },
    },
}


def dig(table: dict, dotted: str):
    node = table
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def check(label: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))
    return ok


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _abi_at_least(value: str, major: int, minor: int) -> bool:
    """True when a "major.minor" ABI string is at or above the floor. A malformed string is not."""
    try:
        parts = str(value).strip().split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (ValueError, IndexError):
        return False


def family_spec(family: str) -> dict | None:
    """The engine's own table entry for the family, so frozen values are checked against code, not prose."""
    try:
        sys.path.insert(0, str(ROOT / "backend"))
        from app.engine import engine_bridge  # noqa: PLC0415 - deliberately late and optional
        return engine_bridge.FAMILY_SPECS.get(family)
    except Exception:
        return None


def plan_for(baseline: dict) -> dict:
    """The family plan a baseline is judged against, written out per family so a baseline cannot redefine
    its own workload. An unknown family is refused rather than silently measured against h3-short."""
    family = baseline.get("family")
    if family not in FAMILY_PLANS:
        raise ValueError(f"baseline family {family!r} has no gate plan (known: {sorted(FAMILY_PLANS)})")
    return FAMILY_PLANS[family]


def sparse_populations(provenance: dict) -> dict:
    """The two measured populations a sparse-pair latent bound has to separate, read off the provenance file.

    Population 1 is the engine against its own VSA anchor with one-ulp bf16 noise (the sigma 1e-4 draw is
    bit-identical and is the control, so it is excluded). Population 2 is the same job on the wrong attention
    path - dense where VSA should have run - which is what a bound that only asked "is the number big enough"
    would silently accept. A bound is evidence only if it sits between the two.
    """
    pairs = provenance.get("pairs") or []

    def values(match, field, exclude=None):
        out = []
        for p in pairs:
            label = p.get("label") or ""
            if match(label) and not (exclude and exclude(label)):
                v = p.get(field)
                if isinstance(v, (int, float)):
                    out.append(float(v))
        return out

    noise = lambda label: label.startswith("VSA: engine + noise")
    control = lambda label: "1e-4" in label  # the bit-identical draw: a control, not a sample
    wrong = lambda label: "dense vs" in label and "VSA" in label
    dense_self = lambda label: label.startswith("dense: engine + noise")

    noise_video = values(noise, "cosine_video", control)
    noise_audio = values(noise, "cosine_audio", control)
    noise_std = values(noise, "std_rel_dev", control)
    wrong_video = values(wrong, "cosine_video")
    wrong_audio = values(wrong, "cosine_audio")
    wrong_std = values(wrong, "std_rel_dev")
    dense_cos = values(dense_self, "cosine_video")
    return {
        "noise_floor_video_min": min(noise_video) if noise_video else None,
        "noise_floor_audio_min": min(noise_audio) if noise_audio else None,
        "noise_floor_std_max": max(noise_std) if noise_std else None,
        "wrong_mode_video_max": max(wrong_video) if wrong_video else None,
        "wrong_mode_audio_max": max(wrong_audio) if wrong_audio else None,
        "wrong_mode_std_min": min(wrong_std) if wrong_std else None,
        "dense_self_video_cosine": min(dense_cos) if dense_cos else None,
        "noise_draws": len(noise_video),
        "wrong_mode_draws": len(wrong_video),
    }


def validate(baseline: dict, manifest: dict, spec: dict | None, plan: dict | None = None) -> list[tuple[str, bool, str]]:
    """Every baseline rule the gate asserts. Returns (label, ok, detail) so the probe and the mutation tests share it."""
    out: list[tuple[str, bool, str]] = []
    plan = plan or plan_for(baseline)
    family = baseline.get("family")
    workload = plan["workload"]
    geometry = plan["geometry"]

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    frozen = baseline.get("frozen") or {}
    tolerances = baseline.get("tolerances") or {}

    # -- identity of the workload -------------------------------------------------------------------
    rule("baseline declares the zethus.baseline/1 schema", baseline.get("schema") == "zethus.baseline/1",
         str(baseline.get("schema")))
    rule(f"baseline names the canonical workload {workload}", baseline.get("workload") == workload,
         str(baseline.get("workload")))
    rule(f"baseline family is {family}", baseline.get("family") == family, str(baseline.get("family")))
    if manifest is not None:
        rule("baseline family matches the pinned manifest", baseline.get("family") == manifest.get("family"),
             f"{baseline.get('family')} vs {manifest.get('family')}")
    else:
        print("[manifest] family match deferred until the manifest lands")

    # -- the plan's geometry, fps, steps and seed ----------------------------------------------------
    geometry_ok = all(frozen.get(k) == v for k, v in geometry.items())
    rule(f"frozen geometry is the plan's {geometry['width']}x{geometry['height']}, {geometry['frames']} frames, "
         f"{geometry['fps']} fps, {geometry['steps']} steps, seed {geometry['seed']}", geometry_ok,
         f"{frozen.get('width')}x{frozen.get('height')} @ {frozen.get('frames')}f "
         f"{frozen.get('fps')} fps {frozen.get('steps')} steps seed {frozen.get('seed')}")
    rule("the video shift is the plan's 12.0", float(frozen.get("shift") or 0.0) == PLAN_SHIFT,
         str(frozen.get("shift")))
    rule("the audio shift is the plan's 3.0", float(frozen.get("audio_shift") or 0.0) == PLAN_AUDIO_SHIFT,
         str(frozen.get("audio_shift")))
    rule("the solver is a plain Euler sampler", frozen.get("solver") == "euler", str(frozen.get("solver")))
    rule("audio is enabled at the family's 32 kHz", (frozen.get("audio") or {}).get("enabled") is True
         and int((frozen.get("audio") or {}).get("sample_rate") or 0) == PLAN_AUDIO_RATE,
         str(frozen.get("audio")))
    rule("the prompt is fixed and non-empty", bool((frozen.get("prompt") or "").strip()))

    if spec:
        snap = int(spec.get("size_snap") or 1)
        rule(f"geometry snaps to the family's size_snap ({snap})",
             frozen.get("width", 0) % snap == 0 and frozen.get("height", 0) % snap == 0,
             f"{frozen.get('width')}x{frozen.get('height')}")
        mult, offset = spec.get("frame_formula") or (1, 0)
        frames = int(frozen.get("frames") or 0)
        rule(f"frame count satisfies the family's formula ({mult}k+{offset})",
             (frames - offset) % mult == 0 and frames >= offset,
             f"({frames}-{offset}) % {mult} = {(frames - offset) % mult}")
        defaults = spec.get("gen_defaults") or {}
        rule("fps matches the engine family table",
             float(frozen.get("fps") or 0) == float(spec.get("fps") or -1),
             f"{frozen.get('fps')} vs {spec.get('fps')}")
        rule("the video shift matches the engine family table",
             float(frozen.get("shift") or 0.0) == float(defaults.get("shift") or -1.0),
             f"{frozen.get('shift')} vs {defaults.get('shift')}")
        rule("the solver matches the engine family table",
             frozen.get("solver") == defaults.get("solver"),
             f"{frozen.get('solver')} vs {defaults.get('solver')}")
        rule("guide scale matches the engine family table",
             float(frozen.get("guide_scale") if frozen.get("guide_scale") is not None else -1)
             == float(defaults.get("guide_scale") if defaults.get("guide_scale") is not None else -2),
             f"{frozen.get('guide_scale')} vs {defaults.get('guide_scale')}")
        rule("audio sample rate matches the engine family table",
             int((frozen.get("audio") or {}).get("sample_rate") or 0)
             == int(spec.get("audio_sample_rate") or -1),
             f"{(frozen.get('audio') or {}).get('sample_rate')} vs {spec.get('audio_sample_rate')}")
        rule("the 8-step run is not longer than the family's own default",
             int(frozen.get("steps") or 0) <= int(spec.get("steps") or 0),
             f"{frozen.get('steps')} vs family {spec.get('steps')}")

    # h3-short streams blocks under Profile 4; a baseline that moved to 1 or 2 would hold the whole model resident
    rule("frozen memory profile is 4 (video pipelines stream blocks)",
         frozen.get("memory_profile") == PLAN_MEMORY_PROFILE, str(frozen.get("memory_profile")))

    # -- rule 4: shared spill is a bug, not a knob ----------------------------------------------------
    rule("frozen shared-VRAM limit is 0.0 (AGENTS.md rule 4)",
         frozen.get("vram_shared_limit_mb") == 0.0, str(frozen.get("vram_shared_limit_mb")))
    rule("tolerance for shared spill is 0.0, not a budget",
         (tolerances.get("memory") or {}).get("vram_shared_mb_max") == 0.0,
         str((tolerances.get("memory") or {}).get("vram_shared_mb_max")))

    # -- the hybrid split: the plan's pre-stage / native / post-stage boundary -------------------------
    rule("the execution mode is hybrid (Python pre- and post-stage around a native denoise)",
         frozen.get("execution_mode") == "hybrid", str(frozen.get("execution_mode")))
    rule("the hybrid components are the plan's text encoder and the two VAEs",
         set(frozen.get("hybrid_components") or []) == set(HYBRID_COMPONENTS),
         str(frozen.get("hybrid_components")))
    claim = baseline.get("claim") or {}
    rule("the claim requires the family's mandated native components on the native side",
         set(claim.get("requires_native_components") or []) == set(plan["native_components"]),
         str(claim.get("requires_native_components")))
    rule("the claim requires the plan's hybrid components on the Python side",
         set(claim.get("requires_hybrid_components") or []) == set(plan["hybrid_components"]),
         str(claim.get("requires_hybrid_components")))

    # -- the pinned manifest must be the manifest on disk ---------------------------------------------
    pinned = baseline.get("manifest") or {}
    rule("baseline pins the manifest path it was built from",
         pinned.get("path") == plan["manifest_path"], str(pinned.get("path")))

    # -- the manifest's own frozen family fields must agree with the baseline ---------------------------
    # The manifest is the native core's data contract; the baseline is the workload. Where both state the
    # same fact (fps, size_snap, the frame formula, the audio rate, the ABI floor), a disagreement means a
    # run would be judged against one geometry and executed under another, so it is a failure here rather
    # than a surprise in a receipt. A baseline whose manifest is pending (the FastH3 manifest lands with
    # Cursor's Wave 4 item 1) reports PENDING rather than failing; the rules bind once the file exists.
    if manifest is None:
        print("[manifest] pin pending (the family's manifest has not landed); manifest rules deferred")
    else:
        rule("the manifest's fps agrees with the baseline",
             float(manifest.get("fps") or 0) == float(frozen.get("fps") or -1),
             f"{manifest.get('fps')} vs {frozen.get('fps')}")
        rule("the manifest's size_snap agrees with the baseline geometry",
             int(frozen.get("width", 0)) % int(manifest.get("size_snap") or 1) == 0
             and int(frozen.get("height", 0)) % int(manifest.get("size_snap") or 1) == 0,
             f"size_snap={manifest.get('size_snap')} geometry={frozen.get('width')}x{frozen.get('height')}")
        rule("the manifest's frame formula agrees with the baseline's frame count",
             list(manifest.get("frame_formula") or []) == list((spec or {}).get("frame_formula") or [])
             if spec else True,
             f"manifest={manifest.get('frame_formula')} vs engine={(spec or {}).get('frame_formula')}")
        rule("the manifest's audio sample rate agrees with the baseline",
             int(manifest.get("audio_sample_rate") or 0) == int((frozen.get("audio") or {}).get("sample_rate") or 0),
             f"{manifest.get('audio_sample_rate')} vs {(frozen.get('audio') or {}).get('sample_rate')}")
        min_abi = str(manifest.get("min_abi") or "")
        rule(f"the manifest requires the ABI that carries the family's attention op (>= {plan['min_abi'][0]}.{plan['min_abi'][1]})",
             _abi_at_least(min_abi, *plan["min_abi"]), f"min_abi={min_abi!r}")
        rule(f"the manifest advertises the family's attention mode the baseline selects "
             f"({', '.join(plan['attention_modes'])})",
             any(m in (manifest.get("attention_modes") or []) for m in plan["attention_modes"]),
             str(manifest.get("attention_modes")))

    # -- components: the set and every digest ---------------------------------------------------------
    pinned_comps = {c.get("id"): c for c in (pinned.get("components") or [])}
    if manifest is None:
        print(f"[manifest] {len(pinned_comps)} pinned components deferred until the manifest lands")
    else:
        real_comps = {c.get("id"): c for c in (manifest.get("components") or [])}
        rule("pinned component set equals the manifest's", set(pinned_comps) == set(real_comps),
             f"only pinned={sorted(set(pinned_comps) - set(real_comps))} "
             f"only manifest={sorted(set(real_comps) - set(pinned_comps))}")
        digest_fields = ("tensor_table_sha256", "binding_table_sha256")
        disagreements = []
        for cid, real in real_comps.items():
            pin = pinned_comps.get(cid)
            if not pin:
                disagreements.append(f"{cid}: not pinned")
                continue
            for field in digest_fields:
                if pin.get(field) != real.get(field):
                    disagreements.append(f"{cid}.{field}")
            if pin.get("file_size") != real.get("file_size"):
                disagreements.append(f"{cid}.file_size")
        rule("every pinned digest and size still matches the manifest", not disagreements,
             ", ".join(disagreements[:4]))
        rule("every pinned component carries the tensor and binding digests",
             all(all(pin.get(f) for f in digest_fields) for pin in pinned_comps.values()),
             str([cid for cid, pin in pinned_comps.items()
                  if not all(pin.get(f) for f in digest_fields)])[:120])

    # -- tolerances: present, ordered, and never widened silently -------------------------------------
    video = tolerances.get("video") or {}
    tens = tolerances.get("tensor") or {}
    audio = tolerances.get("audio") or {}
    rule("a video PSNR floor is fixed and plausible",
         0 < float(video.get("psnr_db_min") or 0) <= 60, str(video.get("psnr_db_min")))
    rule("a video SSIM floor is fixed and plausible",
         0 < float(video.get("ssim_min") or 0) <= 1.0, str(video.get("ssim_min")))
    rule("a latent cosine floor is fixed and plausible",
         0 < float(tens.get("latent_cosine_min") or 0) <= 1.0, str(tens.get("latent_cosine_min")))
    rule("an audio RMS tolerance is fixed and tight",
         0 < float(audio.get("rms_relative_tolerance") or 0) <= 0.1,
         str(audio.get("rms_relative_tolerance")))
    rule("the audio sample rate is exact at the family's 32 kHz",
         int(audio.get("sample_rate_exact") or 0) == PLAN_AUDIO_RATE, str(audio.get("sample_rate_exact")))
    rule("the dedicated-peak ceiling is a real cap under the 24 GB card",
         0 < float((tolerances.get("memory") or {}).get("vram_dedicated_peak_mb_max") or 0) <= 24576,
         str((tolerances.get("memory") or {}).get("vram_dedicated_peak_mb_max")))
    loosened = []
    for dotted, kind, floor in REVIEWED_FLOORS:
        value = dig(tolerances, dotted)
        if value is None:
            loosened.append(f"{dotted}: missing")
        elif kind == "min" and float(value) < floor:
            loosened.append(f"{dotted}: {value} < {floor}")
        elif kind == "max" and float(value) > floor:
            loosened.append(f"{dotted}: {value} > {floor}")
    rule("no tolerance is looser than the floor this gate was reviewed with", not loosened,
         ", ".join(loosened[:4]))

    # -- the sparse-pair latent envelope: a bound admitted only between two measured populations -----------
    # A sparse-attention pair cannot be held to a dense parity floor: with one-ulp bf16 noise in a forward the
    # engine misses 0.95 against its own anchor (MAILBOX 07:46). The replacement is not a looser number picked to
    # fit the native core - it is a bound placed inside the interval the two populations leave open, computed
    # from the provenance file on every run so the interval cannot be hand-edited into agreement.
    env = tolerances.get("latent_envelope")
    if not env:
        print("[envelope] no sparse-pair latent envelope declared (dense families are judged by tensor.* alone)")
    else:
        status = env.get("status") or ""
        rule("the sparse-pair envelope declares whether it is in force (proposed or ratified)",
             status in ("proposed", "ratified"), status)
        prov_path = ROOT / (env.get("provenance") or "")
        prov = load_json(prov_path) if prov_path.is_file() else {}
        rule("the sparse-pair envelope's provenance file is on disk", bool(prov), str(prov_path))
        declared = env.get("separating_interval") or {}
        pops = sparse_populations(prov) if prov else {}
        if pops:
            drift = [f"{k}: declared {declared.get(k)!r} vs computed {pops.get(k)!r}"
                     for k in ("noise_floor_video_min", "noise_floor_audio_min", "noise_floor_std_max",
                               "wrong_mode_video_max", "wrong_mode_audio_max", "wrong_mode_std_min",
                               "dense_self_video_cosine")
                     if declared.get(k) is None or pops.get(k) is None
                     or abs(float(declared[k]) - float(pops[k])) > 1e-6]
            rule("the envelope's separating interval is what the provenance file computes, not a hand-typed guess",
                 not drift, "; ".join(drift[:3]))
            rule("the provenance file carries both populations (a bound with one population separates nothing)",
                 pops.get("noise_draws", 0) >= 3 and pops.get("wrong_mode_draws", 0) >= 2,
                 f"{pops.get('noise_draws')} noise draws, {pops.get('wrong_mode_draws')} wrong-mode draws")

        def between(name, floor, low, high, strict_low=True):
            """A floor has to accept the noise population and still reject the wrong-attention one."""
            if floor is None or low is None or high is None:
                rule(f"the {name} floor is declared and its interval is measured", False,
                     f"floor={floor} low={low} high={high}")
                return
            ok_low = float(floor) > float(low) if strict_low else float(floor) >= float(low)
            rule(f"the {name} floor ({floor}) sits above the wrong-attention population ({low}) "
                 f"and no higher than the noise floor ({high}), so it separates them",
                 ok_low and float(floor) <= float(high),
                 f"floor={floor} low={low} high={high}")

        between("video cosine", env.get("video_cosine_min"),
                declared.get("wrong_mode_video_max"), declared.get("noise_floor_video_min"))
        between("audio cosine", env.get("audio_cosine_min"),
                declared.get("wrong_mode_audio_max"), declared.get("noise_floor_audio_min"))

        std_floor, std_lo, std_hi = env.get("std_rel_dev_max"), declared.get("noise_floor_std_max"), \
            declared.get("wrong_mode_std_min")
        if std_floor is None or std_lo is None or std_hi is None:
            rule("the std rel dev bound is declared and its interval is measured", False,
                 f"bound={std_floor} noise={std_lo} wrong={std_hi}")
        else:
            rule(f"the std rel dev bound ({std_floor}) accepts the noise population ({std_lo}) and still rejects "
                 f"the wrong-attention one ({std_hi})", float(std_lo) <= float(std_floor) < float(std_hi),
                 f"bound={std_floor} noise={std_lo} wrong={std_hi}")

        rule("the abs_max deviation is NOT judged on this pair (a one-value statistic whose noise reaches above "
             "the wrong-attention draws carries no evidence either way)",
             env.get("abs_max_rel_dev_max") is None, str(env.get("abs_max_rel_dev_max")))

        dense_ctrl = env.get("dense_control_cosine_min")
        dense_self = declared.get("dense_self_video_cosine")
        rule("a dense control floor is fixed, reachable by the engine against itself and well clear of noise",
             dense_ctrl is not None and dense_self is not None
             and 0.5 < float(dense_ctrl) <= float(dense_self), f"{dense_ctrl} vs engine-self {dense_self}")

        if prov:
            gate_block = prov.get("gate") or {}
            same = (float(gate_block.get("cosine_floor") or -1) == float(tens.get("latent_cosine_min") or -2)
                    and float(gate_block.get("std_rel_dev_bound") or -1) == float(tens.get("latent_std_rel_dev_max") or -2)
                    and float(gate_block.get("abs_max_rel_dev_bound") or -1)
                    == float(tens.get("latent_abs_max_rel_dev_max") or -2))
            rule("the provenance file's 'gate' block is the baseline's dense-parity block (the file measured the "
                 "gate this baseline states, not an older one)", same, str(gate_block))

    # -- the speed ceilings (Z-050 for h3_fl2va; FastH3's are set from its own reference run) --------------
    speed = tolerances.get("speed") or {}
    plan_speed = plan["speed"]
    if plan_speed.get("converged_step_s_max"):
        rule(f"the converged Veda ceiling is at most the plan's {plan_speed['converged_step_s_max']} s/step",
             float(speed.get("converged_step_s_max") or 0.0) <= float(plan_speed["converged_step_s_max"]),
             str(speed.get("converged_step_s_max")))
        rule(f"the stretch target is at most {plan_speed['converged_step_s_stretch']} s/step",
             float(speed.get("converged_step_s_stretch") or 0.0) <= float(plan_speed["converged_step_s_stretch"]),
             str(speed.get("converged_step_s_stretch")))
        rule("the stretch target is tighter than the exit ceiling",
             float(speed.get("converged_step_s_stretch") or 0.0)
             <= float(speed.get("converged_step_s_max") or 0.0),
             f"{speed.get('converged_step_s_stretch')} vs {speed.get('converged_step_s_max')}")
        rule(f"the dense-flash ceiling is at most the plan's {plan_speed['dense_flash_step_s_max']} s/step",
             float(speed.get("dense_flash_step_s_max") or 0.0) <= float(plan_speed["dense_flash_step_s_max"]),
             str(speed.get("dense_flash_step_s_max")))
    else:
        # FastH3 (Z-148): the speed bounds are set from the first measured reference run, never guessed.
        # The baseline carries the measured legacy converged step; a native ceiling is added when the
        # first native FastH3 run exists. Until then the speed section may be empty but must be present.
        print("[speed] FastH3 speed bounds come from the first measured reference run "
              "(Z-148 plan stage E); a native ceiling lands with the first native run")

    # -- cancellation and the phase contract ----------------------------------------------------------
    rule(f"cancel latency budget is at most {PLAN_CANCEL_MS_MAX} ms",
         0 < int((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0) <= PLAN_CANCEL_MS_MAX,
         str((tolerances.get("cancel") or {}).get("cancel_latency_ms_max")))
    phases = baseline.get("phases") or {}
    required = set(phases.get("required") or [])
    rule("the phase contract covers the hybrid route's four phases",
         required == PLAN_PHASES,
         f"missing={sorted(PLAN_PHASES - required)} extra={sorted(required - PLAN_PHASES)}")
    rule("the contract requires the component phases to sum within end-to-end",
         (phases.get("rules") or {}).get("component_sum_lte_end_to_end") is True, str(sorted(phases.get("rules") or {})))

    # -- the mandatory phase timing breakdown ------------------------------------------------------------
    timing_breakdown = phases.get("timing_breakdown") or {}
    rule("the phase timing breakdown schema is the mandatory zethus.phase_timing/1",
         timing_breakdown.get("schema") == PLAN_TIMING_SCHEMA, str(timing_breakdown.get("schema")))
    rule("the phase timing breakdown declares the mandatory phase set",
         timing_breakdown.get("required") == PLAN_TIMING_BREAKDOWN,
         f"declared={sorted(timing_breakdown.get('required') or [])}")
    timing_rules = timing_breakdown.get("rules") or {}
    for key, floor in PLAN_TIMING_RULES.items():
        rule(f"the phase timing breakdown keeps the reviewed {key}",
             timing_rules.get(key) == floor, f"{timing_rules.get(key)} (reviewed floor {floor})")

    # -- the claim contract ---------------------------------------------------------------------------
    rule("two warmups then at least five measured runs",
         claim.get("warmup_runs") == 2 and int(claim.get("measured_runs_min") or 0) >= 5,
         f"{claim.get('warmup_runs')} warmup / {claim.get('measured_runs_min')} measured")
    rule("variation ceiling is 3 percent",
         float(claim.get("cv_max_percent") or 0) <= 3.0, str(claim.get("cv_max_percent")))
    rule("a non-target workload may not be slower by more than 5 percent",
         float(claim.get("non_target_slowdown_budget_percent") or 0) <= 5.0,
         str(claim.get("non_target_slowdown_budget_percent")))
    rule("the gate receipt must declare execution_mode hybrid",
         claim.get("requires_execution_mode") == "hybrid", str(claim.get("requires_execution_mode")))
    rule("the gate receipt must carry routes, kernel ids, shared VRAM and phases",
         {"component_routes", "kernel_ids", "vram_shared_mb", "phases"}
         <= set(claim.get("receipt_fields") or []),
         str(claim.get("receipt_fields")))

    return out


def hoist(receipt: dict) -> dict:
    """Lift the runner's nested result fields to the top level, as Z-138 did for the Phase 2 gate."""
    res = receipt.get("result") or {}
    for k in ("execution_mode", "component_routes", "kernel_ids", "phases", "latents", "staged_text",
              "output_video_latent", "output_audio_latent", "attention_mode", "attention_resolved",
              "attention"):
        if k not in receipt and k in res:
            receipt[k] = res[k]
    if isinstance(res.get("timing"), dict):
        receipt_timing = receipt.setdefault("timing", {})
        for tk, tv in res["timing"].items():
            receipt_timing.setdefault(tk, tv)
    receipt_timing = receipt.setdefault("timing", {})
    poststage_added = 0.0
    for pk in ("vae_decode_ms", "audio_vae_ms", "mux_ms", "prestage_ms", "denoise_ms"):
        if pk in res and pk not in receipt_timing:
            val = float(res[pk])
            receipt_timing[pk] = val
            if pk in ("vae_decode_ms", "audio_vae_ms", "mux_ms"):
                poststage_added += val
    if poststage_added > 0.0 and "total_ms" in receipt_timing:
        comps_pre = sum(receipt_timing.get(pr, 0.0) for pr in ("prestage_ms", "denoise_ms"))
        if receipt_timing["total_ms"] < comps_pre + poststage_added:
            receipt_timing["total_ms"] += poststage_added
    if "vram_shared_mb" not in receipt:
        # Only a stated spill is lifted. Defaulting to 0.0 here would hand rule 4 a pass a receipt never
        # earned: a receipt that reports no spill accounting is exactly the case the memory gate exists for.
        stated_spill = (receipt.get("vram") or {}).get("peak_shared_spill_mb")
        if stated_spill is not None:
            receipt["vram_shared_mb"] = stated_spill
    if "cancel_latency_ms" not in receipt and receipt.get("cancel"):
        sec = receipt["cancel"].get("seconds_to_terminal_event")
        if sec is not None:
            receipt["cancel_latency_ms"] = round(sec * 1000.0, 1)
    return receipt


def shared_floor_mb() -> float:
    """config.VRAM_SHARED_FLOOR_MB (rule 4's runtime floor), read from the torch-free config.

    The config module is importable without torch by rule 3, so the gate reads the same 256 MiB the worker's
    accounting uses. The literal is the reviewed fallback for a tree where the import fails.
    """
    try:
        sys.path.insert(0, str(ROOT / "backend"))
        from app import config  # noqa: PLC0415 - deliberately late and optional
        return float(config.VRAM_SHARED_FLOOR_MB)
    except Exception:
        return 256.0


# native/models/src/qualification.cpp's ladder and backend/app/engine/ipc/routing.py's QUALIFICATION_ORDER.
# Pinned here like the other reviewed tables: a state above build_verified is a claim the tree has to carry.
QUALIFICATION_LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified",
                        "memory_verified", "performance_qualified", "production_enabled")


def canonical_family(name: str) -> str:
    """The family key the qualification loader compares through (manifest.cpp's alias table, one entry)."""
    return "ltx25_distilled" if name == "ltx2_5_distilled" else name


def qualification_claims() -> dict[tuple[str, str], dict]:
    """Every committed claim in native/qualification/, keyed by (canonical family, backend).

    A receipt's `result.qualification` is stamped by the core from whatever claim directory the run was handed,
    so the repo is the only place that can say whether the stamp is still true. This reads the claims that are
    actually committed, and `validate_receipt` refuses a stamp the tree does not carry.
    """
    out: dict[tuple[str, str], dict] = {}
    directory = ROOT / "native" / "qualification"
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("*.json")):
        try:
            doc = load_json(path)
        except (OSError, ValueError):
            continue
        if doc.get("schema") != "zethus.qualification/1":
            continue
        key = (canonical_family(str(doc.get("family") or "")), str(doc.get("backend") or ""))
        out[key] = {"state": str(doc.get("state") or ""), "path": str(path.relative_to(ROOT)),
                    "cell": str(doc.get("cell") or "")}
    return out


def session_compare(receipt: dict, base: Path | None = None) -> dict:
    """Load the sibling latent comparison a native session cites, and refuse one that is not a comparison.

    The core does not measure parity itself; it writes `zethus.native.h3_latent_compare/1` beside the session
    and cites it. The citation is an absolute or repository-relative path, so it is confined to
    outputs/receipts before it is read: a receipt may not point the gate at an arbitrary file. `base` exists
    for the self-tests, which stage their fixtures under Temp/.
    """
    out = {"path": None, "loaded": False, "tensor": {}, "document": {}, "reason": ""}
    cites = receipt.get("latent_compare_receipts") or []
    if not isinstance(cites, list) or not cites:
        out["reason"] = "the receipt cites no latent comparison"
        return out
    cited = str((cites[0] if isinstance(cites[0], dict) else {}).get("receipt") or "")
    out["path"] = cited
    if not cited:
        out["reason"] = "the citation carries no path"
        return out
    path = Path(cited)
    if not path.is_absolute():
        path = ROOT / cited
    try:
        path = path.resolve()
        path.relative_to((base or (ROOT / "outputs" / "receipts")).resolve())
    except (OSError, ValueError):
        out["reason"] = f"{cited} is not under {(base or (ROOT / 'outputs' / 'receipts'))}"
        return out
    if not path.is_file():
        out["reason"] = f"{cited} is not on disk"
        return out
    document = load_json(path)
    if document.get("schema") != NATIVE_LATENT_COMPARE_SCHEMA:
        out["reason"] = f"{cited} names schema {document.get('schema')!r}"
        return out
    out.update({"loaded": True, "document": document,
                "tensor": (document.get("quality") or {}).get("tensor") or {}})
    return out


def native_session_view(receipt: dict, compare: dict | None = None) -> dict | None:
    """Read a `zethus.native.h3_session/1` receipt into the shape the completion arm judges.

    Three differences from the generation proof, and each is read rather than papered over:

      * `outcome` is the core's own word (``COMPLETED``), so it is case-folded into ``job_completed``. Any
        other word is left as written, which makes the completion rule fail instead of passing on a synonym.
      * the post-stage (VAE decodes, mux) is stamped by the gateway *after* ``job_completed``, so those
        phases sit outside the job's own ``total_ms``. They are kept apart as ``poststage_ms`` and the
        end-to-end rule adds them, rather than rewriting the total the receipt measured.
      * parity is measured by the sibling compare file. Its ``quality.tensor`` block is lifted whole, and
        `validate_receipt` proves the compare measured *this* receipt's latents by digest before using it.

    Memory is the part that cannot be lifted into agreement: the core reports dedicated VRAM and the OS
    counters, and `result.vram_shared_mb` is null on every native session so far. A null stays null, so
    rule 4 has to bound the spill from the raw and pinned figures or fail as unverifiable.
    """
    if receipt.get("schema") != NATIVE_SESSION_SCHEMA:
        return None
    res = receipt.get("result") or {}
    view: dict = {"schema": NATIVE_SESSION_SCHEMA}

    raw_outcome = str(receipt.get("outcome") or "")
    view["outcome_raw"] = raw_outcome
    receipt["outcome"] = "job_completed" if raw_outcome.strip().upper() == "COMPLETED" else raw_outcome

    for key in ("execution_mode", "component_routes", "kernel_ids", "attention", "latents"):
        if key in res and key not in receipt:
            receipt[key] = res[key]

    timing: dict = {}
    if isinstance(res.get("timing"), dict):
        timing.update(res["timing"])
    post = receipt.get("poststage") or {}
    tail = 0.0
    for phase in ("vae_decode_ms", "audio_vae_ms", "mux_ms"):
        if isinstance(post.get(phase), (int, float)) and not isinstance(post.get(phase), bool):
            timing[phase] = float(post[phase])
            tail += float(post[phase])
    if tail > 0.0:
        timing["poststage_ms"] = round(tail, 3)
        view["poststage_ms"] = round(tail, 3)
    if timing:
        receipt.setdefault("timing", {}).update({k: v for k, v in timing.items() if k not in receipt["timing"]})

    # `phases` is the generation proof's list of executed phases. The native session has no such list, so it
    # is read off the timing block it does report; the six-phase rule below is what actually holds the values.
    phases = [phase[:-3] for phase in ("prestage_ms", "denoise_ms", "vae_decode_ms", "audio_vae_ms", "mux_ms")
              if phase in (receipt.get("timing") or {})]
    if phases and "phases" not in receipt:
        receipt["phases"] = phases
        view["phases"] = phases

    counters = receipt.get("os_counters") or {}
    core_c = counters.get("core") or {}
    worker_c = counters.get("worker") or {}
    vram: dict = {}
    if isinstance(res.get("vram_dedicated_peak_mb"), (int, float)):
        vram["peak_dedicated_mb"] = float(res["vram_dedicated_peak_mb"])
    spill = res.get("vram_shared_mb")
    if isinstance(spill, (int, float)) and not isinstance(spill, bool):
        vram["peak_shared_spill_mb"] = float(spill)
        receipt["vram_shared_mb"] = float(spill)
    else:
        # Explicitly null: rule 4 is unverifiable on this receipt, and that is the finding.
        receipt["vram_shared_mb"] = None
        view["spill_null"] = True
    raw = [float(v) for v in (worker_c.get("peak_shared_mb"), core_c.get("peak_shared_mb"),
                              res.get("vram_shared_process_mb"))
           if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if raw:
        vram["peak_shared_process_mb"] = max(raw)
        view["raw_shared_source"] = ("os_counters.worker.peak_shared_mb"
                                     if isinstance(worker_c.get("peak_shared_mb"), (int, float))
                                     else "os_counters.core.peak_shared_mb")
    pinned = 0.0
    have_pinned = False
    for key in ("vram_pinned_registered_mb", "vram_pinned_allocator_mb"):
        value = res.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            pinned += float(value)
            have_pinned = True
    if have_pinned:
        vram["pinned_mb"] = round(pinned, 3)
    if isinstance(core_c.get("peak_shared_mb"), (int, float)):
        vram["core_shared_mb"] = float(core_c["peak_shared_mb"])
    if vram:
        receipt["vram"] = {**vram, **(receipt.get("vram") or {})}

    if compare and compare.get("loaded") and compare.get("tensor"):
        receipt.setdefault("quality", {})["tensor"] = dict(compare["tensor"])
        view["compare_tensor"] = True
    return view


def shared_spill_bound(receipt: dict) -> tuple[float | None, str]:
    """The upper bound on the spill when the receipt does not state it, and the arithmetic to show for it.

    rule 4 judges `spill = raw process shared - pinned host memory - floor`. A receipt that states the spill
    is judged directly. One that states only the raw reading bounds the spill from above: with the pinned
    figure it is exact, and without it the bound is `raw - floor` - the most favourable reading for the
    engine. If even that exceeds the ceiling the receipt cannot demonstrate rule 4 and fails.
    """
    vram = receipt.get("vram") or {}
    raw = vram.get("peak_shared_process_mb")
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None, ("no shared-GPU reading at all: vram_shared_mb is null and no raw peak_shared_mb "
                      "figure is recorded")
    floor = shared_floor_mb()
    pinned = vram.get("pinned_mb")
    if isinstance(pinned, (int, float)) and not isinstance(pinned, bool):
        bound = max(0.0, float(raw) - float(pinned) - floor)
        return bound, (f"vram_shared_mb null; raw {raw} - pinned {pinned} - floor {floor} "
                       f"= {bound:.1f} MiB spill")
    bound = max(0.0, float(raw) - floor)
    return bound, (f"vram_shared_mb null; raw peak shared {raw} MiB with no pinned figure, so the spill "
                   f"cannot be bounded below {bound:.1f} MiB (raw - {floor} MiB floor)")


def receipt_phase_ms(receipt: dict) -> dict:
    """The receipt's phase timing breakdown in milliseconds, keyed by the mandatory phase set."""
    timing = receipt.get("timing") or {}
    out: dict[str, float | None] = {}
    for phase in PLAN_TIMING_BREAKDOWN:
        value = timing.get(phase)
        out[phase] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return out


def converged_step_s(receipt: dict) -> float | None:
    """The converged step time: the last non-null step the worker reported, matching Z-050's own verdict."""
    timing = receipt.get("timing") or {}
    series = timing.get("step_times_s")
    if not isinstance(series, list):
        return None
    samples = [float(v) for v in series if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not samples:
        return None
    return samples[-1]


def resolved_attention_mode(receipt: dict) -> str:
    """The attention mode that actually ran, in the receipt's own vocabulary.

    The gate judges by what ran, not what was asked: under ``auto`` the clip's own budget decides
    (Z-126), so the same wire mode resolves to veda on a long clip and flash on a short one, and the
    component rule and the dense/Veda ceiling split must follow the resolution. Preference order: the
    terminal stamp ``attention_resolved`` (which names what ran since ZCode-1's fb4da0b - an "auto"
    there is the pre-fix wire echo and is skipped), the core's own ``attention.ran`` block, the job's
    ``attention_mode``, then the settings echo. "auto" is the answer only when nothing concrete is
    recorded, and a receipt that resolves to auto is judged under the stricter Veda ceiling.
    """
    att = receipt.get("attention")
    candidates = [receipt.get("attention_resolved"),
                  att.get("ran") if isinstance(att, dict) else None,
                  receipt.get("attention_mode"),
                  (receipt.get("settings") or {}).get("attention")]
    for cand in candidates:
        text = str(cand or "").strip().lower()
        if text and text != "auto":
            return text
    return "auto"


def request_resolution(request: dict) -> tuple[int | None, int | None]:
    """The width and height a request asked for, from either shape the tree writes.

    The generation proof writes one string (`"832x480"`); a request that carries explicit `width`/`height`
    integers is read directly. Anything else returns `(None, None)`, so the geometry rule fails instead of
    guessing an orientation from a half-populated block.
    """
    text = str(request.get("resolution") or "").strip().lower()
    if "x" in text:
        width, _, height = text.partition("x")
        try:
            return int(width), int(height)
        except ValueError:
            pass
    width, height = request.get("width"), request.get("height")
    if all(isinstance(v, int) and not isinstance(v, bool) for v in (width, height)):
        return width, height
    return None, None


def validate_receipt(baseline: dict, receipt: dict, anchor: dict | None = None,
                     plan: dict | None = None, receipt_base: Path | None = None) -> list[tuple[str, bool, str]]:
    """Structural, timing, quality and speed gates for one completion receipt against the baseline."""
    out: list[tuple[str, bool, str]] = []
    plan = plan or plan_for(baseline)

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    # The native core's own session shape is read into the generation-proof vocabulary before anything is
    # judged; a receipt in that shape is never silently accepted as a proof, and one that is neither shape
    # fails the schema rule below.
    compare = session_compare(receipt, receipt_base) if receipt.get("schema") == NATIVE_SESSION_SCHEMA else None
    view = native_session_view(receipt, compare)
    hoist(receipt)
    tolerances = baseline.get("tolerances") or {}
    claim = baseline.get("claim") or {}
    speed = tolerances.get("speed") or {}

    rule("the receipt names a schema this gate judges (zethus.generation-proof/v1, or a native "
         "zethus.native.h3_session/1 read by the adapter)",
         receipt.get("receipt") == "zethus.generation-proof/v1" or view is not None,
         f"receipt={receipt.get('receipt')!r} schema={receipt.get('schema')!r}")
    rule("the receipt records a completed job",
         receipt.get("outcome") == "job_completed",
         str(receipt.get("outcome")) + (f" (session outcome {view['outcome_raw']!r})" if view else ""))
    rule("the receipt declares the hybrid execution mode",
         receipt.get("execution_mode") == "hybrid", str(receipt.get("execution_mode")))

    expected_fields = set(claim.get("receipt_fields") or [])
    if receipt.get("outcome") == "job_completed":
        expected_fields -= {"cancel_latency_ms"}
    missing_fields = sorted(expected_fields - set(receipt))
    rule("the receipt carries the claim's receipt fields", not missing_fields,
         f"missing={missing_fields}" + (" (native: phases read from the timing block)" if view else ""))

    # -- the receipt ran the workload the baseline froze ------------------------------------------------
    # Every rule below this one asks whether the run was *good*. These ask whether it was the same job. A
    # receipt that is fast, clean and inside tolerance for a 22-frame 8-step run at seed 1234 says nothing
    # about a 175-frame workload, and every ceiling it was measured against belongs to the frozen one - so a
    # receipt for the wrong workload is not a weaker pass, it is not evidence at all. The request block is
    # read strictly: a receipt that does not state a frozen field fails, because the gate cannot show the
    # workload ran and "presumably it did" is how a frozen baseline quietly stops meaning anything.
    frozen = baseline.get("frozen") or {}
    request = receipt.get("request") or {}
    for field in ("steps", "seed", "frames"):
        expected = frozen.get(field)
        if expected is None:
            continue
        recorded = request.get(field)
        try:
            matches = int(recorded) == int(expected)
        except (TypeError, ValueError):
            matches = False
        rule(f"the receipt ran the baseline's frozen {field} ({expected})", matches,
             f"request {field}={recorded!r} frozen={expected}")
    want_w, want_h = request_resolution(frozen)
    got_w, got_h = request_resolution(request)
    rule(f"the receipt ran the baseline's frozen geometry ({want_w}x{want_h})",
         (got_w, got_h) == (want_w, want_h) and want_w is not None,
         f"request {request.get('resolution') or (request.get('width'), request.get('height'))!r} "
         f"-> {got_w}x{got_h}")

    # -- a native session's parity evidence must be about this session ------------------------------------
    # The core cites a sibling comparison rather than embedding it, so the citation is checked twice: the file
    # must be a comparison (session_compare enforces the path and the schema) and it must have measured THIS
    # receipt's latents. A comparison of some other run's tensors is not evidence for this one.
    if view is not None:
        rule("the native session cites a latent comparison that is readable",
             bool(compare and compare.get("loaded")),
             (compare or {}).get("reason") or str((compare or {}).get("path")))
        if compare and compare.get("loaded"):
            measured = receipt_digests(receipt)
            for kind in ("video", "audio"):
                cand = ((compare.get("document") or {}).get("candidate") or {}).get(kind) or {}
                cited_sha = cand.get("sha256") if isinstance(cand, dict) else None
                rule(f"the cited comparison measured this session's own {kind} latent",
                     bool(measured[kind]) and cited_sha == measured[kind],
                     f"receipt {str(measured[kind])[:16]} comparison {str(cited_sha)[:16]}")

    # -- the hybrid split: native where it must be, Python where it must be -----------------------------
    routes = receipt.get("component_routes") or {}
    if isinstance(routes, dict) and routes:
        # Family-aware (Z-148): the mandated native components come from the baseline's own claim - the
        # h3-short claim is (transformer, veda_predictor); a FastH3 baseline will carry transformer only,
        # because that family has no predictor. The predictor's treatment is the Lead's 19:52 ruling (b):
        # native when the run's attention mode exercises it, not_used on a dense run, never Python.
        required_native = [c for c in (claim.get("requires_native_components") or list(NATIVE_COMPONENTS))]
        mode = resolved_attention_mode(receipt)
        others = [c for c in required_native if c != "veda_predictor"]
        wrong_others = [c for c in others if routes.get(c) != "native"]
        others_label = "the transformer routes natively" if others == ["transformer"] else \
            f"the mandated native components route natively ({', '.join(others) or 'none'})"
        rule(others_label, not wrong_others, f"{[(c, routes.get(c)) for c in wrong_others]}")
        if "veda_predictor" in required_native:
            if mode == "veda":
                rule("a Veda-attention run scores the Veda predictor natively",
                     routes.get("veda_predictor") == "native", str(routes.get("veda_predictor")))
            else:
                rule(f"the {mode} run does not route the Veda predictor through Python "
                     "(native when exercised, not_used on a dense run)",
                     routes.get("veda_predictor") in ("native", "not_used"), str(routes.get("veda_predictor")))
        wrong_hybrid = [c for c in plan["hybrid_components"] if routes.get(c) != "python_compatibility"]
        rule("the text encoder and the two VAEs route through Python",
             not wrong_hybrid, f"{[(c, routes.get(c)) for c in wrong_hybrid]}")
    else:
        rule("the receipt carries component routes", bool(routes), f"component_routes={routes!r}")

    kernels = receipt.get("kernel_ids") or []
    family = baseline.get("family") or ""
    # FastH3 (Z-148) runs VSA attention on its own kernels; the h3_fl2va arm names veda/flash. A receipt
    # must name the family's attention path and at least one HIP kernel.
    attn_tokens = ("veda", "flash") if family != "h3_fasth3_omni" else ("vsa", "scatter_gated", "flash")
    rule("the receipt names the family's attention kernel",
         any(any(tok in str(k).lower() for tok in attn_tokens) for k in kernels), str(kernels))
    rule("the receipt names at least one HIP kernel",
         any(str(k).startswith("hip.") for k in kernels), str(kernels))

    # -- a claimed qualification has to exist as data in this tree ----------------------------------------
    # The core stamps `result.qualification` from whichever claim directory the run was handed (ipc_engine.cpp
    # qualification_for). A stamp above build_verified therefore asserts that a committed claim backs the
    # family on the backend the run used, and the receipts that claim cites. A stamp with no claim file is the
    # core repeating what it was told, not evidence, so it fails here rather than reading as a promotion.
    stated_qual = str((receipt.get("result") or {}).get("qualification")
                      or receipt.get("qualification") or "")
    if stated_qual:
        rule("the receipt's qualification stamp is one this gate knows",
             stated_qual in QUALIFICATION_LADDER, stated_qual)
        if stated_qual in QUALIFICATION_LADDER:
            backend = str((receipt.get("core") or {}).get("backend") or receipt.get("backend") or "")
            claims = qualification_claims()
            claim = claims.get((canonical_family(family), backend))
            if claim is None and not backend:
                # A generation-proof receipt need not restate the backend; the claim itself does. Match on the
                # family and report which backend the claim names, rather than failing on a field it omits.
                claim = next((v for (fam, _b), v in sorted(claims.items())
                              if fam == canonical_family(family)), None)
            backend_label = backend or "any backend (the receipt names none)"
            if QUALIFICATION_LADDER.index(stated_qual) > QUALIFICATION_LADDER.index("build_verified"):
                rule(f"the {stated_qual!r} stamp is backed by a committed claim for {family} on "
                     f"{backend_label}", claim is not None,
                     f"claim={claim or 'none'}; native/qualification holds "
                     f"{sorted(p.name for p in (ROOT / 'native' / 'qualification').glob('*.json'))}")
                if claim:
                    rule("the committed claim's state is at least the state the receipt stamps",
                         claim["state"] in QUALIFICATION_LADDER
                         and QUALIFICATION_LADDER.index(claim["state"]) >= QUALIFICATION_LADDER.index(stated_qual),
                         f"claim {claim['state']} ({claim['path']}) vs receipt {stated_qual}")

    # -- phase timing breakdown (plan 2.1/12.3) ---------------------------------------------------------
    values = receipt_phase_ms(receipt)
    for phase in PLAN_TIMING_BREAKDOWN:
        if values.get(phase) is None:
            rule(f"the timing breakdown phase {phase} is present in milliseconds", False, "missing or not numeric")
        elif values[phase] < 0:
            rule(f"the timing breakdown phase {phase} is non-negative", False, str(values[phase]))
    components = [values.get(p) for p in PLAN_TIMING_BREAKDOWN if p != "total_ms" and values.get(p) is not None]
    total = values.get("total_ms")
    # The native session stamps the VAE decodes and the mux after job_completed, so those phases sit outside
    # the job's own total_ms (Z-146/Z-148 receipts: 31.7 s of post-stage after a 180.6 s job). End-to-end is
    # the job's total plus that tail, read as reported rather than folded into the measured total.
    tail_ms = float((receipt.get("timing") or {}).get("poststage_ms") or 0.0)
    end_to_end = total + tail_ms if total is not None else None
    if total is None:
        rule("the timing breakdown phase total_ms is present in milliseconds", False, "missing or not numeric")
    elif components:
        rule("the phase timing breakdown sums within end-to-end", sum(components) <= end_to_end + 1e-9,
             f"sum={sum(components)} total={total}" + (f" + post-stage {tail_ms}" if tail_ms else ""))
        rule("the end-to-end phase is at least the largest phase", end_to_end >= max(components) - 1e-9,
             f"total={end_to_end} largest={max(components)}")
        slack_s = (end_to_end - sum(components)) / 1000.0
        rule(f"the end-to-end slack stays within {PLAN_TIMING_RULES['end_to_end_slack_seconds_max']} s",
             slack_s <= PLAN_TIMING_RULES["end_to_end_slack_seconds_max"], f"{slack_s:.3f} s")

    # -- the converged speed ceiling (Z-050) ------------------------------------------------------------
    converged = converged_step_s(receipt)
    ceiling = float(speed.get("converged_step_s_max") or PLAN_CONVERGED_STEP_S_MAX)
    if converged is None:
        rule("the receipt reports per-step times so the converged step can be read", False, "no step_times_s")
    else:
        mode = resolved_attention_mode(receipt)
        is_dense = mode == "flash"
        limit = float(speed.get("dense_flash_step_s_max") or PLAN_DENSE_FLASH_STEP_S_MAX) if is_dense else ceiling
        rule(f"the converged step time is within the {'dense flash' if is_dense else 'Veda'} "
             f"{limit} s/step ceiling",
             converged <= limit, f"mode={mode} converged={converged} <= {limit}")
        if not is_dense:
            stretch = float(speed.get("converged_step_s_stretch") or PLAN_CONVERGED_STEP_S_STRETCH)
            # The stretch target is an aspiration, not a gate: Z-050's own verdict read 7.47 as the pass and
            # 6.50 as the stretch. Blocking on it would fail a run that legitimately met the exit ceiling, so
            # it is reported rather than asserted.
            print(f"[speed] converged {converged} s/step vs the {stretch} s/step stretch target "
                  f"({'met' if converged <= stretch else 'not met, exit ceiling still held'})")

    # -- quality (legacy comparison, when one exists) ---------------------------------------------------
    tolerances_video = tolerances.get("video") or {}
    tolerances_tensor = tolerances.get("tensor") or {}
    tolerances_audio = tolerances.get("audio") or {}
    quality = receipt.get("quality") or {}
    video = quality.get("video") or {}
    tens = quality.get("tensor") or {}
    audio = quality.get("audio") or {}

    # A sparse (VSA) pair is not a dense pair: the engine misses the dense 0.95 floor against its own anchor
    # when a handful of bf16 values move by one ulp (Z-148 stage E, MAILBOX 07:46), so the baseline declares a
    # separate envelope derived from the interval two measured populations leave open. When that envelope is
    # declared and the run resolved to a sparse mode, it is what judges the pair; `validate()` proves the
    # bounds sit between the populations, so this arm cannot pass a number the derivation would not admit.
    env = tolerances.get("latent_envelope") or {}
    env_mode = str(env.get("status") or "")
    attn_mode = resolved_attention_mode(receipt)
    env_applies = bool(env) and env_mode in ("proposed", "ratified") and attn_mode in SPARSE_ATTENTION_MODES

    cosine = tens.get("latent_cosine")
    cosine_video = tens.get("latent_cosine_video", cosine)
    cosine_audio = tens.get("latent_cosine_audio")

    if env and not env_applies and (cosine_video is not None or cosine_audio is not None):
        print(f"[envelope] the run resolved to {attn_mode!r}, not a sparse mode; the envelope does not apply "
              f"and tensor.* governs the pair")
    if env_applies:
        print(f"[envelope] status={env_mode}: the sparse pair is judged against the measured envelope; the gate "
              f"reports it and grants nothing on it (promotion is the Lead's)")
        print("[envelope] abs_max stays in the receipt as evidence and is not judged on the sparse pair: its "
              "noise population reaches above every wrong-attention draw, so it separates nothing")

    has_legacy_comparison = bool(video.get("psnr_db") is not None or cosine_video is not None
                                 or cosine_audio is not None)
    if has_legacy_comparison:
        if video.get("psnr_db") is not None:
            rule("the video PSNR meets the frozen floor",
                 float(video.get("psnr_db") or 0.0) >= float(tolerances_video.get("psnr_db_min") or 0.0),
                 f"{video.get('psnr_db')} >= {tolerances_video.get('psnr_db_min')}")
            rule("the video SSIM meets the frozen floor",
                 float(video.get("ssim") or 0.0) >= float(tolerances_video.get("ssim_min") or 0.0),
                 f"{video.get('ssim')} >= {tolerances_video.get('ssim_min')}")
        if not env_applies and cosine_video is not None:
            rule("the latent cosine meets the frozen floor",
                 float(cosine_video) >= float(tolerances_tensor.get("latent_cosine_min") or 0.0),
                 f"{cosine_video} >= {tolerances_tensor.get('latent_cosine_min')}")
        if audio.get("rms_relative") is not None:
            rule("the audio RMS stays within the frozen tolerance",
                 float(audio.get("rms_relative") or 0.0) <= float(tolerances_audio.get("rms_relative_tolerance") or 0.0),
                 f"{audio.get('rms_relative')} <= {tolerances_audio.get('rms_relative_tolerance')}")

    # -- the Z-143 legacy anchor: the ruled Option (N) form, never silence -------------------------------
    # The Lead's 19:52 ruling (a) ratified Option (N) for Phase 3: byte-identical reproducibility within the
    # native HIP engine across repeat sessions (the --native-reference arm proves it), paired with
    # statistical parity against the Z-143 PyTorch anchor - latent_cosine >= 0.95, std within 0.4% of the
    # anchor's, abs_max within 7.4%. The old 0.999 cosine floor was unreachable by every independent
    # implementation measured (the reference engine's own flash path against its own Veda anchor: 0.934 /
    # 0.9866; the native dense chain: 0.9591 / 0.9955). Byte identity against the anchor remains the
    # strongest form and passes first. A non-identical receipt must carry the measured cosine AND the
    # statistics block `h3_latent_compare.py --merge-into` writes (candidate std/abs_max next to the
    # anchor's) - a receipt offering neither fails, which keeps the silent-pass protection this arm exists
    # for (h3_hybrid.py's post-stage pops the latent refs, so a receipt can legitimately carry no digest).
    if anchor is not None:
        anchor_lat = anchor_digests(anchor)
        rec_lat = receipt_digests(receipt)
        floor = float(tolerances_tensor.get("latent_cosine_min") or 0.95)
        std_bound = float(tolerances_tensor.get("latent_std_rel_dev_max") or 0.004)
        abs_max_bound = float(tolerances_tensor.get("latent_abs_max_rel_dev_max") or 0.074)
        if env_applies:
            floor = float(env.get("video_cosine_min") or 0.0)
            std_bound = float(env.get("std_rel_dev_max") or 0.0)
            abs_max_bound = env.get("abs_max_rel_dev_max")  # deliberately absent on this pair
        digest_video_ok = bool(anchor_lat["video"]) and rec_lat["video"] == anchor_lat["video"]
        digest_audio_ok = bool(anchor_lat["audio"]) and rec_lat["audio"] == anchor_lat["audio"]

        rule("the receipt answers the anchor with equal digests or a measured comparison",
             digest_video_ok or digest_audio_ok or cosine_video is not None or cosine_audio is not None,
             "neither a latent digest nor a latent cosine in the receipt")
        if view is not None and compare and compare.get("loaded"):
            for kind in ("video", "audio"):
                cited_anchor = ((compare.get("document") or {}).get("anchor") or {}).get(kind) or {}
                cited_sha = cited_anchor.get("sha256") if isinstance(cited_anchor, dict) else None
                rule(f"the cited comparison measured against the same {kind} anchor this gate was handed",
                     cited_sha == anchor_lat[kind],
                     f"comparison {str(cited_sha)[:16]} gate {str(anchor_lat[kind])[:16]}")
        if digest_video_ok and digest_audio_ok:
            rule("the receipt's latents are byte-identical to the Z-143 anchor (cosine exactly 1.0)",
                 True, f"video {str(rec_lat['video'])[:16]} audio {str(rec_lat['audio'])[:16]}")
        else:
            if env_applies:
                rule(f"the video latent cosine clears the sparse-pair envelope floor of {floor} "
                     f"(status {env_mode})",
                     cosine_video is not None and float(cosine_video) >= floor,
                     f"cosine={cosine_video} floor={floor}")
                audio_floor = env.get("audio_cosine_min")
                if audio_floor is not None:
                    rule(f"the audio latent cosine clears the sparse-pair envelope floor of {audio_floor} "
                         f"(status {env_mode})",
                         cosine_audio is not None and float(cosine_audio) >= float(audio_floor),
                         f"cosine={cosine_audio} floor={audio_floor}")
            else:
                rule(f"the receipt's latent cosine meets the ruled {floor} floor "
                     f"({cosine_video if cosine_video is not None else 'none'})",
                     cosine_video is not None and float(cosine_video) >= floor,
                     f"cosine={cosine_video} floor={floor}")
            a_stats = anchor_stats(anchor)
            for kind in ("video", "audio"):
                s = tens.get(f"latent_stats_{kind}") or {}
                a_s = a_stats.get(kind) or {}
                a_std, a_abs = a_s.get("std"), a_s.get("abs_max")
                have = bool(s) and isinstance(a_std, (int, float)) and isinstance(a_abs, (int, float)) \
                    and a_std > 0.0 and a_abs > 0.0
                std_dev = abs(float(s.get("std")) - float(a_std)) / float(a_std) if have and s.get("std") is not None else None
                abs_dev = abs(float(s.get("abs_max")) - float(a_abs)) / float(a_abs) if have and s.get("abs_max") is not None else None
                bound_kind = "sparse-pair envelope" if env_applies else "ruled"
                rule(f"the {kind} latent's std stays within the {bound_kind} {std_bound:.1%} of the anchor's",
                     have and std_dev is not None and std_dev <= std_bound,
                     f"cand={s.get('std')} anchor={a_std} dev={std_dev}")
                if abs_max_bound is not None:
                    rule(f"the {kind} latent's abs_max stays within the {bound_kind} {abs_max_bound:.1%} "
                         f"of the anchor's",
                         have and abs_dev is not None and abs_dev <= abs_max_bound,
                         f"cand={s.get('abs_max')} anchor={a_abs} dev={abs_dev}")

    # -- memory gate (rule 4) ---------------------------------------------------------------------------
    # The reading rule 4 judges is the spill, not the raw shared counter: spill = raw - pinned host staging
    # - the runtime floor. A receipt that states the spill is judged directly; one that states only the raw
    # figure bounds it (see shared_spill_bound). A receipt that states neither cannot demonstrate rule 4, and
    # a null `vram_shared_mb` is not a 0.0: the native sessions report null, so this is the live case.
    vram = receipt.get("vram") or {}
    spill_max = float((tolerances.get("memory") or {}).get("vram_shared_mb_max") or 0.0)
    readings: dict[str, float] = {}
    if receipt.get("vram_shared_mb") is not None:
        readings["vram_shared_mb"] = float(receipt["vram_shared_mb"])
    if vram.get("peak_shared_spill_mb") is not None:
        readings["vram.peak_shared_spill_mb"] = float(vram["peak_shared_spill_mb"])
    if readings:
        rule("the receipt keeps shared spill at the frozen 0.0 MB ceiling",
             max(readings.values()) <= spill_max, f"{readings} <= {spill_max}")
        if len(readings) > 1:
            # Two spill figures that disagree mean one of them is not the reading the guard took; a gate that
            # picked the friendlier one would be choosing its own answer.
            rule("the receipt's two spill readings agree with each other",
                 len(set(readings.values())) == 1, str(readings))
    else:
        bound, detail = shared_spill_bound(receipt)
        rule("the receipt states the shared-GPU spill rule 4 judges, or the raw and pinned figures that "
             "bound it within the 0.0 MB ceiling",
             bound is not None and bound <= spill_max, detail)
    core_shared = vram.get("core_shared_mb")
    core_shared_max = float((tolerances.get("memory") or {}).get("core_shared_mb_max") or 256.0)
    if core_shared is not None:
        rule(f"the native core's own shared reading stays under the {core_shared_max} MiB floor",
             float(core_shared) <= core_shared_max, f"{core_shared} <= {core_shared_max}")

    # -- cancellation gate -------------------------------------------------------------------------------
    cancel_max = float((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0.0)
    if receipt.get("cancel_latency_ms") is not None:
        rule("the h3-short cancel latency stays within the frozen budget",
             float(receipt.get("cancel_latency_ms")) <= cancel_max,
             f"{receipt.get('cancel_latency_ms')} <= {cancel_max}")

    return out


def validate_cancel_receipt(baseline: dict, receipt: dict) -> list[tuple[str, bool, str]]:
    """The cancel arm: the cancel invariants alone, and nothing a cancelled job cannot show."""
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    hoist(receipt)
    tolerances = baseline.get("tolerances") or {}
    cancel_max = float((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0.0)
    spill_max = float((tolerances.get("memory") or {}).get("vram_shared_mb_max") or 0.0)

    rule("the cancel receipt names the zethus.generation-proof/v1 schema",
         receipt.get("receipt") == "zethus.generation-proof/v1", str(receipt.get("receipt")))
    rule("the cancel receipt ends in a cancellation, not a completion or a failure",
         receipt.get("outcome") in CANCEL_OUTCOMES, f"{receipt.get('outcome')!r}")

    cancel = receipt.get("cancel") or {}
    trigger = cancel.get("trigger") or {}
    requested = str(cancel.get("requested") or "")
    rule("the cancel request is recorded (the run reached the trigger point)", bool(requested), requested)
    if ":" in requested:
        want_phase, _, want_step = requested.partition(":")
        rule("the cancel fired on the phase the run asked for",
             str(trigger.get("phase") or trigger.get("status") or "") == want_phase,
             f"wanted {want_phase!r}, fired on {trigger.get('phase') or trigger.get('status')!r}")
        try:
            wanted_step = int(want_step)
        except ValueError:
            wanted_step = None
        if wanted_step is not None:
            rule(f"the cancel fired on step {wanted_step} of the denoise loop",
                 int(trigger.get("step") or -1) == wanted_step,
                 f"wanted {wanted_step}, fired on {trigger.get('step')}")

    latency = receipt.get("cancel_latency_ms")
    if latency is None and cancel.get("seconds_to_terminal_event") is not None:
        latency = round(float(cancel["seconds_to_terminal_event"]) * 1000.0, 1)
    rule("the cancel latency is recorded in milliseconds",
         isinstance(latency, (int, float)) and not isinstance(latency, bool), str(latency))
    if isinstance(latency, (int, float)) and not isinstance(latency, bool):
        rule(f"the cancel unwound within the frozen {cancel_max:g} ms budget",
             float(latency) <= cancel_max, f"{latency} <= {cancel_max}")
    seconds = cancel.get("seconds_to_terminal_event")
    if seconds is not None and isinstance(latency, (int, float)) and not isinstance(latency, bool):
        derived = round(float(seconds) * 1000.0, 1)
        rule("the receipt's cancel latency agrees with its own seconds_to_terminal_event",
             abs(derived - float(latency)) <= 1.0, f"derived {derived} vs recorded {latency}")

    vram = receipt.get("vram") or {}
    rule("the cancel receipt keeps shared spill at the frozen 0.0 MB ceiling",
         float(vram.get("peak_shared_spill_mb") or 0.0) <= spill_max,
         f"{vram.get('peak_shared_spill_mb')} <= {spill_max}")

    clips = receipt.get("outputs") or receipt.get("output_file") or receipt.get("video_url")
    if not clips:
        res = receipt.get("result") or {}
        clips = res.get("output_file") or res.get("video_url")
    rule("no clip was written by a cancelled job", not clips, f"found {clips!r}")
    runner_no_clip = [c for c in (receipt.get("checks") or []) if c.get("name") == "no clip was produced"]
    if runner_no_clip:
        rule("the runner's own no-clip check passed", bool(runner_no_clip[0].get("ok")),
             str(runner_no_clip[0].get("detail")))

    return out


def validate_native_reference(baseline: dict, reference: dict) -> list[tuple[str, bool, str]]:
    """The determinism arm: the h3-short job ran byte-for-byte across every drive path.

    Phase 3 rests on the same Option (N) argument Phase 2 did - the native route cannot be diffed against a
    PyTorch reference it no longer runs, so determinism across paths stands in for it. A Z-147 exit run that
    is not reproducible across the gateway and a direct drive fails here rather than being quoted in prose.
    """
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    rule("the reference names the zethus.native-reference/1 schema",
         reference.get("receipt") == "zethus.native-reference/1", str(reference.get("receipt")))
    jobs = reference.get("jobs") or {}
    rule("the reference compares at least two drive paths", len(jobs) >= 2, f"{len(jobs)}: {sorted(jobs)}")
    verdict = reference.get("verdict") or {}
    rule("the reference's own verdict reports byte-identical runs",
         verdict.get("byte_identical_runs") is True, str(verdict.get("byte_identical_runs")))
    rule("the reference's own verdict reports finite latents",
         verdict.get("latents_finite") is True, str(verdict.get("latents_finite")))

    digest_fields = (("output_video_latent", "file_sha256"), ("output_audio_latent", "file_sha256"),
                     ("video", "file_sha256"), ("audio", "file_sha256"), ("mp4", "sha256"))
    disagreements = []
    for block, field in digest_fields:
        present = [((job.get(block) or {}).get(field)) for job in jobs.values()]
        present = [v for v in present if v is not None]
        if present and len(set(present)) != 1:
            disagreements.append(f"{block}.{field}: {len(set(present))} distinct digests")
        elif not present:
            disagreements.append(f"{block}.{field}: absent everywhere")
    rule("every output latent, frame, audio and mp4 digest is identical across every drive path",
         not disagreements, ", ".join(disagreements[:4]))

    frozen = baseline.get("frozen") or {}
    for jid, job in jobs.items():
        for block in ("output_video_latent", "output_audio_latent"):
            info = job.get(block) or {}
            if info:
                rule(f"the {jid} {block} is finite", info.get("finite") is True, str(info.get("finite")))
        video = job.get("video") or {}
        if video:
            rule(f"the {jid} clip keeps the baseline geometry",
                 video.get("width") == frozen.get("width") and video.get("height") == frozen.get("height")
                 and video.get("frames") == frozen.get("frames"),
                 f"{video.get('width')}x{video.get('height')} @ {video.get('frames')}f")
        audio = job.get("audio") or {}
        if audio:
            rule(f"the {jid} audio is at the family's 32 kHz",
                 int(audio.get("sample_rate") or 0) == int((frozen.get("audio") or {}).get("sample_rate") or 0),
                 str(audio.get("sample_rate")))
    return out


def native_reference_self_tests(baseline: dict) -> None:
    """Synthetic determinism vectors: the valid one must pass, every defect must fail."""
    frozen = baseline.get("frozen") or {}
    frames = int(frozen.get("frames") or 22)
    sample_rate = int(((frozen.get("audio") or {}).get("sample_rate")) or 32000)

    def job(video="c" * 64, audio="d" * 64, mp4="e" * 64, vlat="a" * 64, alat="b" * 64):
        return {
            "output_video_latent": {"file_sha256": vlat, "finite": True},
            "output_audio_latent": {"file_sha256": alat, "finite": True},
            "video": {"file_sha256": video, "width": 832, "height": 480, "frames": frames},
            "audio": {"file_sha256": audio, "sample_rate": sample_rate},
            "mp4": {"sha256": mp4},
        }

    good = {
        "receipt": "zethus.native-reference/1",
        "jobs": {"gateway": job(), "direct": job()},
        "verdict": {"byte_identical_runs": True, "latents_finite": True},
    }
    good_results = validate_native_reference(baseline, copy.deepcopy(good))
    check("accepts the synthetic native reference (valid pass vector)",
          all(ok for _label, ok, _detail in good_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

    def broken(label: str, mutate) -> None:
        broken_ref = copy.deepcopy(good)
        mutate(broken_ref)
        results = validate_native_reference(baseline, broken_ref)
        failures = [name for name, ok, _detail in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    broken("a single drive path", lambda r: r["jobs"].pop("direct"))
    broken("a latent that differs on one path",
           lambda r: r["jobs"]["direct"]["output_video_latent"].__setitem__("file_sha256", "f" * 64))
    broken("an mp4 that differs on one path",
           lambda r: r["jobs"]["direct"]["mp4"].__setitem__("sha256", "f" * 64))
    broken("a verdict that admits the runs differ",
           lambda r: r["verdict"].__setitem__("byte_identical_runs", False))
    broken("audio at the wrong sample rate",
           lambda r: r["jobs"]["gateway"]["audio"].__setitem__("sample_rate", 48000))


def anchor_digests(anchor: dict | None) -> dict:
    """The Z-143 anchor's video/audio latent digests, read from either shape it appears in.

    The real Z-143 receipt nests them (`latents.video.sha256`, `latents.audio.sha256`) because that is how the
    dump records a tensor; the baseline carries them flat (`video_latent_sha256`). Both are read so the gate
    does not care which way round a caller hands them in.
    """
    if not anchor:
        return {"video": None, "audio": None}
    lat = anchor.get("latents") or {}
    video = (lat.get("video") or {}).get("sha256") or lat.get("video_latent_sha256") or anchor.get("video_latent_sha256")
    audio = (lat.get("audio") or {}).get("sha256") or lat.get("audio_latent_sha256") or anchor.get("audio_latent_sha256")
    return {"video": video, "audio": audio}


def receipt_digests(receipt: dict) -> dict:
    """The receipt's final latent digests under any of the key shapes a hybrid h3 result may use."""
    lat = receipt.get("latents") or (receipt.get("result") or {}).get("latents") or {}
    res = receipt.get("result") or {}
    video = (lat.get("video") or {}).get("sha256") or lat.get("video_latent_sha256") \
        or receipt.get("output_video_latent_sha256") or res.get("output_video_latent_sha256")
    audio = (lat.get("audio") or {}).get("sha256") or lat.get("audio_latent_sha256") \
        or receipt.get("output_audio_latent_sha256") or res.get("output_audio_latent_sha256")
    return {"video": video, "audio": audio}


def anchor_stats(anchor: dict | None) -> dict:
    """The Z-143 anchor's per-latent statistics (std, abs_max, mean) the ruled parity bounds are held against.

    The dump summary nests them (`latents.video.std` ...); a flat anchor shape is read the same way the
    digests are, so the gate does not care which way round a caller hands them in.
    """
    lat = (anchor or {}).get("latents") or {}
    out: dict[str, dict] = {}
    for kind in ("video", "audio"):
        node = lat.get(kind) or {}
        flat = lat.get(f"{kind}_latent_stats") or {}
        out[kind] = {
            "std": node.get("std") if isinstance(node.get("std"), (int, float)) else flat.get("std"),
            "abs_max": node.get("abs_max") if isinstance(node.get("abs_max"), (int, float)) else flat.get("abs_max"),
            "mean": node.get("mean") if isinstance(node.get("mean"), (int, float)) else flat.get("mean"),
        }
    return out


def validate_anchor(anchor: dict, baseline: dict) -> list[tuple[str, bool, str]]:
    """The Z-143 dump summary must pin both latents and match the baseline's recorded geometry."""
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    digests = anchor_digests(anchor)
    rule("the anchor pins a video latent digest",
         isinstance(digests["video"], str) and len(digests["video"]) == 64, str(digests["video"])[:16])
    rule("the anchor pins an audio latent digest",
         isinstance(digests["audio"], str) and len(digests["audio"]) == 64, str(digests["audio"])[:16])
    stats = anchor_stats(anchor)
    for kind in ("video", "audio"):
        rule(f"the anchor pins the {kind} latent statistics the ruled parity bounds are held against",
             isinstance(stats[kind].get("std"), (int, float)) and isinstance(stats[kind].get("abs_max"), (int, float)),
             f"std={stats[kind].get('std')} abs_max={stats[kind].get('abs_max')}")

    frozen = baseline.get("frozen") or {}
    # The real Z-143 receipt records the run under `conditions`; the baseline's own anchor block uses the same
    # field names flat. Read whichever is present.
    conditions = anchor.get("conditions") or anchor.get("request") or {}
    if conditions:
        rule("the anchor ran the baseline's seed",
             int(conditions.get("seed") or 0) == int(frozen.get("seed") or -1),
             f"{conditions.get('seed')} vs {frozen.get('seed')}")
        rule("the anchor ran the baseline's step count",
             int(conditions.get("steps") or 0) == int(frozen.get("steps") or -1),
             f"{conditions.get('steps')} vs {frozen.get('steps')}")
        rule("the anchor ran the baseline's frame count",
             int(conditions.get("frames") or 0) == int(frozen.get("frames") or -1),
             f"{conditions.get('frames')} vs {frozen.get('frames')}")
        rule("the anchor ran the baseline's geometry",
             int(conditions.get("width") or 0) == int(frozen.get("width") or -1)
             and int(conditions.get("height") or 0) == int(frozen.get("height") or -1),
             f"{conditions.get('width')}x{conditions.get('height')}")
        rule("the anchor ran the baseline's shifts",
             float(conditions.get("shift") or 0.0) == float(frozen.get("shift") or -1.0)
             and float(conditions.get("audio_shift") or 0.0) == float(frozen.get("audio_shift") or -1.0),
             f"shift={conditions.get('shift')} audio_shift={conditions.get('audio_shift')}")
        rule("the anchor ran the baseline's audio rate",
             int(conditions.get("audio_sample_rate") or 0)
             == int((frozen.get("audio") or {}).get("sample_rate") or 0),
             f"{conditions.get('audio_sample_rate')} vs {(frozen.get('audio') or {}).get('sample_rate')}")
    else:
        rule("the anchor records the conditions it ran under", False, "no conditions block")

    # The measured latent geometry must agree with what the baseline now pins, then the baseline's own recorded
    # shapes (1, 24, latent_t, 30, 52) and (1, 32, 2, audio_t) are checked against the dump, not the plan.
    lat = anchor.get("latents") or {}
    base_anchor = baseline.get("anchor") or {}
    for name, key in (("video", "video"), ("audio", "audio")):
        measured = (lat.get(key) or {}).get("shape")
        pinned = base_anchor.get(f"{name}_latent_shape")
        if measured is not None and pinned is not None:
            rule(f"the baseline's pinned {name} latent shape is the one Z-143 measured",
                 list(measured) == list(pinned), f"measured={measured} pinned={pinned}")

    timing = anchor.get("timing") or {}
    converged = timing.get("converged_step_s")
    if converged is not None:
        stretch = float((baseline.get("tolerances") or {}).get("speed", {}).get("converged_step_s_stretch") or 0.0)
        print(f"[anchor] the legacy reference converged at {converged} s/step "
              f"({'inside' if float(converged) <= stretch else 'outside'} the {stretch} s/step stretch target)")
    vram = anchor.get("vram") or {}
    if vram:
        rule("the anchor's own run kept shared spill at 0.0 MB",
             float(vram.get("peak_shared_spill_mb") or 0.0) <= float(
                 (baseline.get("tolerances") or {}).get("memory", {}).get("vram_shared_mb_max") or 0.0),
             str(vram.get("peak_shared_spill_mb")))
    return out


def receipt_self_tests(baseline: dict, plan: dict | None = None) -> None:
    """Synthetic completion vectors: the valid one must pass, every defect must fail."""
    plan = plan or plan_for(baseline)
    claim = baseline.get("claim") or {}
    native = list(claim.get("requires_native_components") or plan["native_components"])
    hybrid = list(claim.get("requires_hybrid_components") or plan["hybrid_components"])
    routes = {c: "native" for c in native}
    routes.update({c: "python_compatibility" for c in hybrid})
    if "veda_predictor" not in native:
        routes["veda_predictor"] = "not_used"  # a family with no predictor reports it not_used
    family = baseline.get("family") or ""
    frozen = baseline.get("frozen") or {}
    kernels = ["hip.gemm", "hip.ops", "hip.veda"] if family != "h3_fasth3_omni" \
        else ["hip.gemm", "hip.ops", "hip.vsa"]
    good = {
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_completed",
        "execution_mode": "hybrid",
        "attention_mode": "auto",
        "request": {
            "steps": frozen.get("steps"),
            "seed": frozen.get("seed"),
            "frames": frozen.get("frames"),
            "resolution": f"{frozen.get('width')}x{frozen.get('height')}",
        },
        "component_routes": routes,
        "kernel_ids": kernels,
        "vram_shared_mb": 0.0,
        "phases": list(PLAN_TIMING_BREAKDOWN),
        "cancel_latency_ms": 148.0,
        "vram": {"peak_shared_spill_mb": 0.0, "core_shared_mb": 39.0},
        "quality": {
            "video": {"psnr_db": 33.1, "ssim": 0.98},
            "tensor": {"latent_cosine": 0.9996},
            "audio": {"rms_relative": 0.011},
        },
        "timing": {
            "prestage_ms": 19000.0,
            "denoise_ms": 71000.0,
            "vae_decode_ms": 4200.0,
            "audio_vae_ms": 1200.0,
            "mux_ms": 400.0,
            "total_ms": 96000.0,
            "step_times_s": [28.4, 20.5, 15.8, 12.5, 10.5, 9.1, 8.2, 7.4],
        },
    }
    good_results = validate_receipt(baseline, copy.deepcopy(good), plan=plan)
    check("accepts the synthetic receipt (valid pass vector)",
          all(ok for _label, ok, _detail in good_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

    plan_speed = plan["speed"]
    ceiling_max = float(plan_speed.get("converged_step_s_max") or PLAN_CONVERGED_STEP_S_MAX)
    dense_flash_max = float(plan_speed.get("dense_flash_step_s_max") or PLAN_DENSE_FLASH_STEP_S_MAX)

    def broken(label: str, mutate) -> None:
        broken_receipt = copy.deepcopy(good)
        mutate(broken_receipt)
        results = validate_receipt(baseline, broken_receipt, plan=plan)
        failures = [name for name, ok, _detail in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    broken("a converged step above the family ceiling",
           lambda r: r["timing"]["step_times_s"].__setitem__(-1, ceiling_max * 1.3))
    broken("a transformer routed to Python",
           lambda r: r["component_routes"].__setitem__("transformer", "python_compatibility"))
    broken("a receipt with no family attention kernel",
           lambda r: r.__setitem__("kernel_ids", ["hip.gemm", "hip.ops"]))
    broken("a missing timing phase", lambda r: r["timing"].pop("denoise_ms"))
    broken("a drifted PSNR", lambda r: r["quality"]["video"].__setitem__("psnr_db", 18.0))
    broken("a nonzero shared spill", lambda r: r["vram"].__setitem__("peak_shared_spill_mb", 64.0))
    broken("a failed job outcome", lambda r: r.__setitem__("outcome", "job_failed"))
    broken("a non-hybrid execution mode", lambda r: r.__setitem__("execution_mode", "native"))
    broken("a receipt measured at a different seed",
           lambda r: r["request"].__setitem__("seed", 4321))
    broken("a receipt that ran a different frame count",
           lambda r: r["request"].__setitem__("frames", int(frozen.get("frames") or 22) + 1))
    broken("a receipt run at a different resolution",
           lambda r: r["request"].__setitem__("resolution", "1280x720"))
    broken("a receipt that does not say what workload it ran",
           lambda r: r.pop("request"))
    broken("a dense-flash run above its wider ceiling",
           lambda r: (r.__setitem__("attention_mode", "flash"),
                      r["timing"]["step_times_s"].__setitem__(-1, dense_flash_max * 1.3)))

    # The Lead's 19:52 ruling (b) applies only to families whose claim mandates the predictor. A family with
    # no predictor (FastH3) reports it not_used and never routes it through Python.
    if "veda_predictor" in native:
        broken("a Veda predictor routed to Python",
               lambda r: r["component_routes"].__setitem__("veda_predictor", "python_compatibility"))

        # A dense run reporting `not_used` is the truthful shape and passes; a Veda run without native
        # scoring does not.
        dense_auto = copy.deepcopy(good)
        dense_auto["component_routes"]["veda_predictor"] = "not_used"
        dense_results = validate_receipt(baseline, copy.deepcopy(dense_auto), plan=plan)
        check("accepts a dense run that reports the Veda predictor not_used (Lead ruling b)",
              all(ok for _l, ok, _d in dense_results),
              "; ".join(f"{l} [{d}]" for l, ok, d in dense_results if not ok))

        veda_idle = copy.deepcopy(good)
        veda_idle["attention_mode"] = "veda"
        veda_idle["component_routes"]["veda_predictor"] = "not_used"
        veda_failures = [n for n, ok, _d in validate_receipt(baseline, veda_idle, plan=plan) if not ok]
        check("a Veda-attention run without native predictor scoring fails (Lead ruling b)",
              any("scores the Veda predictor natively" in f for f in veda_failures), str(veda_failures[:3]))

        # The mode the gate judges by is the one that RAN (ZCode-1 fb4da0b: attention_resolved names it; the
        # core's own attention.ran block is the pre-stamp record). A veda resolution must engage the predictor
        # rule even when the wire asked for auto, and a flash resolution must take the dense ceiling even when
        # the wire echo still says auto - the sealed Z-147 pair carries exactly that shape.
        ran_veda = copy.deepcopy(good)
        ran_veda["attention_resolved"] = "veda"
        ran_veda["component_routes"]["veda_predictor"] = "not_used"
        ran_veda_failures = [n for n, ok, _d in validate_receipt(baseline, ran_veda, plan=plan) if not ok]
        check("a receipt whose attention_resolved names veda engages the predictor rule (the mode that ran)",
              any("scores the Veda predictor natively" in f for f in ran_veda_failures), str(ran_veda_failures[:3]))

        ran_flash_slow = copy.deepcopy(good)
        ran_flash_slow["attention"] = {"requested": "auto", "ran": "flash"}
        ran_flash_slow["component_routes"]["veda_predictor"] = "not_used"
        ran_flash_slow["timing"]["step_times_s"][-1] = 8.0  # over the 7.47 Veda ceiling, inside dense 10.54
        ran_flash_results = validate_receipt(baseline, ran_flash_slow, plan=plan)
        check("a receipt whose attention.ran names flash takes the dense 10.54 ceiling (8.0 s passes there)",
              all(ok for _l, ok, _d in ran_flash_results),
              "; ".join(f"{l} [{d}]" for l, ok, d in ran_flash_results if not ok))

        ran_veda_slow = copy.deepcopy(good)
        ran_veda_slow["attention_resolved"] = "veda"
        ran_veda_slow["component_routes"]["veda_predictor"] = "native"
        ran_veda_slow["timing"]["step_times_s"][-1] = 8.0
        ran_veda_slow_failures = [n for n, ok, _d in validate_receipt(baseline, ran_veda_slow, plan=plan) if not ok]
        check("a veda-resolved run at 8.0 s fails the 7.47 Veda ceiling (the dense ceiling does not apply)",
              any("Veda" in f and "ceiling" in f for f in ran_veda_slow_failures), str(ran_veda_slow_failures[:3]))
    else:
        ran_flash_slow = copy.deepcopy(good)
        ran_flash_slow["attention"] = {"requested": "auto", "ran": "flash"}
        ran_flash_slow["timing"]["step_times_s"][-1] = 8.0  # over the 7.47 Veda ceiling, inside dense 10.54
        ran_flash_results = validate_receipt(baseline, ran_flash_slow, plan=plan)
        check("a receipt whose attention.ran names flash takes the dense ceiling (8.0 s passes there)",
              all(ok for _l, ok, _d in ran_flash_results),
              "; ".join(f"{l} [{d}]" for l, ok, d in ran_flash_results if not ok))

    # An anchor supplied against a receipt carrying no digest must FAIL, not skip: the hybrid post-stage pops
    # the refs, so this is the shape a real receipt has, and a silent skip would defeat the arm. The anchor
    # carries the statistics the ruled parity bounds are held against.
    anchor = {"latents": {"video": {"sha256": "a" * 64, "std": 0.966377, "abs_max": 3.7812},
                          "audio": {"sha256": "b" * 64, "std": 0.4158, "abs_max": 1.8}}}
    bare = copy.deepcopy(good)
    bare["quality"]["tensor"].pop("latent_cosine", None)
    anchored = validate_receipt(baseline, bare, anchor)
    anchor_failures = [name for name, ok, _d in anchored if not ok]
    check("an anchor against a receipt with neither digest nor cosine fails rather than skipping",
          any("answers the anchor" in f for f in anchor_failures), str(anchor_failures[:3]))

    matching = copy.deepcopy(good)
    matching["latents"] = {"video": {"sha256": "a" * 64}, "audio": {"sha256": "b" * 64}}
    match_results = validate_receipt(baseline, matching, anchor)
    check("an anchor against a receipt whose digests agree passes (byte-identical)",
          all(ok for _l, ok, _d in match_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in match_results if not ok))

    # The ruled Option (N) form (Lead ruling 19:52): a non-identical receipt carries the measured cosine AND
    # the statistics block `h3_latent_compare.py --merge-into` writes, and both statistical windows hold.
    cosine_only = copy.deepcopy(good)
    cosine_only["quality"]["tensor"].update({
        "latent_cosine": 0.9999,
        "latent_stats_video": {"std": 0.9660, "abs_max": 3.80},
        "latent_stats_audio": {"std": 0.4150, "abs_max": 1.81},
    })
    cosine_results = validate_receipt(baseline, cosine_only, anchor)
    check("an anchor against a non-identical receipt inside the ruled bounds passes",
          all(ok for _l, ok, _d in cosine_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in cosine_results if not ok))

    missing_stats = copy.deepcopy(good)
    missing_stats["quality"]["tensor"]["latent_cosine"] = 0.9999
    missing_failures = [n for n, ok, _d in validate_receipt(baseline, missing_stats, anchor) if not ok]
    check("a non-identical receipt without the statistics block fails rather than skipping",
          any("std stays within" in f for f in missing_failures), str(missing_failures[:3]))

    wide_std = copy.deepcopy(cosine_only)
    wide_std["quality"]["tensor"]["latent_stats_video"]["std"] = 1.05
    wide_failures = [n for n, ok, _d in validate_receipt(baseline, wide_std, anchor) if not ok]
    check("a latent std outside the ruled 0.4% window fails",
          any("std stays within" in f for f in wide_failures), str(wide_failures[:3]))

    big_abs = copy.deepcopy(cosine_only)
    big_abs["quality"]["tensor"]["latent_stats_audio"]["abs_max"] = 2.2
    abs_failures = [n for n, ok, _d in validate_receipt(baseline, big_abs, anchor) if not ok]
    check("a latent abs_max outside the ruled 7.4% window fails",
          any("abs_max stays within" in f for f in abs_failures), str(abs_failures[:3]))

    below = copy.deepcopy(cosine_only)
    below["quality"]["tensor"]["latent_cosine"] = 0.94
    below_failures = [n for n, ok, _d in validate_receipt(baseline, below, anchor) if not ok]
    check("an anchor against a receipt whose cosine is below the ruled floor fails",
          any("latent cosine meets the ruled" in f for f in below_failures), str(below_failures[:3]))

    native_session_self_tests(baseline, plan, routes, kernels)


def native_session_self_tests(baseline: dict, plan: dict, routes: dict, kernels: list[str]) -> None:
    """The native core session shape: the adapter accepts the real one and refuses every way it can lie.

    The vector is the shape `20261030-015904_z148_fasth3_native_session.json` has - uppercase outcome, the
    job's timings with the post-stage tail beside them, a cited sibling comparison, OS counters instead of a
    spill reading - staged in Temp/ so nothing is written to the receipts directory.
    """
    family = baseline.get("family") or ""
    fasth3 = family == "h3_fasth3_omni"
    # Per-process: two gate runs (CI in one shell, a receipt check in another) must not delete each other's
    # staging mid-test. Temp/ is the repo's scratch root (rule 2), never the system drive.
    staging = ROOT / "Temp" / f"probe_phase3_gate_selftest_{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        video_sha, audio_sha = "1" * 64, "2" * 64
        anchor_sha = {"video": "3" * 64, "audio": "4" * 64}
        anchor = {"latents": {"video": {"sha256": anchor_sha["video"], "std": 0.935342798050635,
                                       "abs_max": 4.4375},
                              "audio": {"sha256": anchor_sha["audio"], "std": 0.4999860646894509,
                                        "abs_max": 2.09375}}}
        compare = {
            "schema": "zethus.native.h3_latent_compare/1",
            "anchor": {k: {"sha256": v} for k, v in anchor_sha.items()},
            "candidate": {"video": {"sha256": video_sha}, "audio": {"sha256": audio_sha}},
            "quality": {"tensor": {
                "latent_cosine": 0.96, "latent_cosine_video": 0.96, "latent_cosine_audio": 0.995,
                "latent_stats_video": {"std": 0.9355, "abs_max": 4.44},
                "latent_stats_audio": {"std": 0.4999, "abs_max": 2.09},
            }},
        }
        compare_path = staging / "native_session_compare.json"
        compare_path.write_text(json.dumps(compare), encoding="utf-8")

        ceiling = float((baseline.get("tolerances") or {}).get("speed", {}).get("converged_step_s_max")
                        or (plan["speed"] or {}).get("converged_step_s_max") or PLAN_CONVERGED_STEP_S_MAX)
        session = {
            "schema": NATIVE_SESSION_SCHEMA,
            "outcome": "COMPLETED",
            "core": {"backend": "hip"},
            "request": {"family": family, "steps": 8, "seed": 1234,
                        "frames": (baseline.get("frozen") or {}).get("frames", 22),
                        "resolution": "832x480"},
            "os_counters": {"core": {"peak_dedicated_mb": 8551.4, "peak_shared_mb": 41.3},
                            "worker": {"peak_dedicated_mb": 6175.3, "peak_shared_mb": 200.0}},
            "result": {
                "execution_mode": "hybrid",
                "component_routes": routes,
                "kernel_ids": kernels,
                "attention": {"requested": "auto", "ran": "vsa" if fasth3 else "veda"},
                "vram_dedicated_peak_mb": 8443.1,
                "vram_shared_mb": 0.0,
                "qualification": "build_verified",
                "latents": {"video": {"sha256": video_sha}, "audio": {"sha256": audio_sha}},
                "timing": {"prestage_ms": 3462.292, "denoise_ms": 100000.0, "total_ms": 103462.292,
                           "step_times_s": [46.4, 18.8, round(ceiling * 0.9, 3)]},
            },
            "poststage": {"vae_decode_ms": 28410.4, "audio_vae_ms": 1574.0, "mux_ms": 1717.6},
            "latent_compare_receipts": [{"receipt": str(compare_path)}],
        }

        good_results = validate_receipt(baseline, copy.deepcopy(session), anchor, plan=plan,
                                        receipt_base=staging)
        check("accepts the synthetic native session (valid pass vector, uppercase COMPLETED read as completed)",
              all(ok for _l, ok, _d in good_results),
              "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

        adapted = copy.deepcopy(session)
        native_session_view(adapted, session_compare(adapted, staging))
        check("the adapter reads a null vram_shared_mb as unverifiable, never as 0.0",
              adapted.get("vram_shared_mb") == 0.0 and "phases" in adapted
              and adapted.get("outcome") == "job_completed",
              f"spill={adapted.get('vram_shared_mb')} phases={adapted.get('phases')}")
        nulled = copy.deepcopy(session)
        nulled["result"]["vram_shared_mb"] = None
        native_session_view(nulled, session_compare(nulled, staging))
        check("a null native spill stays null after the adapter reads it (rule 4 is not handed a 0.0)",
              nulled.get("vram_shared_mb") is None, str(nulled.get("vram_shared_mb")))

        def broken(label: str, mutate, anchor_doc: dict | None = None) -> None:
            broken_session = copy.deepcopy(session)
            mutate(broken_session)
            results = validate_receipt(baseline, broken_session, anchor_doc or anchor, plan=plan,
                                       receipt_base=staging)
            failures = [name for name, ok, _detail in results if not ok]
            check(f"rejects a native session with {label}", bool(failures), "no rule fired")

        broken("an outcome that is not COMPLETED",
               lambda r: r.__setitem__("outcome", "FAILED"))
        broken("no spill accounting and a worker peak above the runtime floor",
               lambda r: (r["result"].__setitem__("vram_shared_mb", None),
                          r["os_counters"]["worker"].__setitem__("peak_shared_mb", 357.7)))
        broken("a cited comparison that measured a different video latent",
               lambda r: r["result"]["latents"]["video"].__setitem__("sha256", "9" * 64))
        broken("a comparison cited from outside the receipts directory",
               lambda r: r["latent_compare_receipts"][0].__setitem__("receipt", str(ROOT / "MAILBOX.md")))
        broken("no post-stage mux timing",
               lambda r: r["poststage"].pop("mux_ms"))
        if fasth3:
            # The stamp cases derive from the committed claim itself: at its rung the gate accepts, one rung
            # above it the gate refuses. Written against "no claim file" this case died the day the family was
            # promoted (Z-291); deriving the rungs keeps it true at the next promotion too.
            claims = qualification_claims()
            claim = next((v for (fam, _b), v in sorted(claims.items()) if fam == canonical_family(family)), None)
            claim_state = claim["state"] if claim and claim["state"] in QUALIFICATION_LADDER else "build_verified"
            at_rung = copy.deepcopy(session)
            at_rung["result"]["qualification"] = claim_state
            at_results = validate_receipt(baseline, at_rung, anchor, plan=plan, receipt_base=staging)
            check(f"accepts a native session stamped at the committed claim ({claim_state})",
                  all(ok for _l, ok, _d in at_results),
                  "; ".join(f"{l} [{d}]" for l, ok, d in at_results if not ok))
            if QUALIFICATION_LADDER.index(claim_state) + 1 < len(QUALIFICATION_LADDER):
                above = QUALIFICATION_LADDER[QUALIFICATION_LADDER.index(claim_state) + 1]
                broken(f"a qualification stamp above the committed claim ({above} over {claim_state})",
                       lambda r: r["result"].__setitem__("qualification", above))
        broken("a native session that ran a different frame count",
               lambda r: r["request"].__setitem__("frames", int(r["request"]["frames"]) - 3))
        broken("a native session with no request block",
               lambda r: r.pop("request"))

        # The envelope is what judges a sparse pair: a cosine of 0.80 fails the dense 0.95 floor and is
        # admitted by the sparse envelope (0.70). Each family is judged on its own branch, which is the point.
        sparse = copy.deepcopy(compare)
        sparse["quality"]["tensor"].update({"latent_cosine": 0.80, "latent_cosine_video": 0.80})
        (staging / "native_session_compare.json").write_text(json.dumps(sparse), encoding="utf-8")
        sparse_results = [r for r in validate_receipt(baseline, copy.deepcopy(session), anchor, plan=plan,
                                                      receipt_base=staging)]
        sparse_failures = [name for name, ok, _detail in sparse_results if not ok]
        if fasth3:
            check("a sparse pair at cosine 0.80 is admitted by the measured envelope the dense floor would reject",
                  all(ok for _l, ok, _d in sparse_results),
                  "; ".join(f"{l} [{d}]" for l, ok, d in sparse_results if not ok))
        else:
            check("a dense pair at cosine 0.80 still fails the 0.95 floor (the envelope does not leak)",
                  any("frozen floor" in f for f in sparse_failures), str(sparse_failures[:3]))
        (staging / "native_session_compare.json").write_text(json.dumps(compare), encoding="utf-8")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def cancel_receipt_self_tests(baseline: dict) -> None:
    """Synthetic cancel vectors: the valid one must pass, every defect must fail."""
    good = {
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_cancelled",
        "cancel": {
            "requested": "denoise:3",
            "trigger": {"status": "denoise", "step": 3, "total_steps": 8, "phase": "denoise"},
            "http": 200,
            "seconds_to_terminal_event": 0.03,
        },
        "vram": {"peak_shared_spill_mb": 0.0},
        "vram_shared_mb": 0.0,
        "cancel_latency_ms": 30.0,
        "result": {},
        "checks": [{"name": "no clip was produced", "ok": True, "detail": "None"}],
    }
    good_results = validate_cancel_receipt(baseline, copy.deepcopy(good))
    check("accepts the synthetic h3-short cancel receipt (valid pass vector)",
          all(ok for _label, ok, _detail in good_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

    def broken(label: str, mutate) -> None:
        broken_receipt = copy.deepcopy(good)
        mutate(broken_receipt)
        results = validate_cancel_receipt(baseline, broken_receipt)
        failures = [name for name, ok, _detail in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    broken("a 400 ms unwind",
           lambda r: (r.__setitem__("cancel_latency_ms", 400.0), r["cancel"].__setitem__("seconds_to_terminal_event", 0.4)))
    broken("a nonzero shared spill",
           lambda r: (r["vram"].__setitem__("peak_shared_spill_mb", 64.0), r.__setitem__("vram_shared_mb", 64.0)))
    broken("a completed outcome on a cancel run", lambda r: r.__setitem__("outcome", "job_completed"))
    broken("a clip written by a cancelled job", lambda r: r.__setitem__("output_file", "/outputs/videos/x.mp4"))
    broken("a cancel that fired on the wrong step", lambda r: r["cancel"]["trigger"].__setitem__("step", 6))


def mutation_self_tests(baseline: dict, manifest: dict | None, spec: dict | None, plan: dict | None = None) -> None:
    """A validator that cannot reject anything is decoration. Each mutation must produce at least one failure."""
    plan = plan or plan_for(baseline)

    def rejected(label: str, mutate) -> None:
        broken = copy.deepcopy(baseline)
        mutate(broken)
        results = validate(broken, manifest, spec, plan)
        failures = [name for name, ok, _ in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    def set_first_digest(b):
        b["manifest"]["components"][0]["tensor_table_sha256"] = "0" * 64

    def drop_component(b):
        b["manifest"]["components"].pop()

    def widen_psnr(b):
        b["tolerances"]["video"]["psnr_db_min"] = 18.0

    def widen_step_ceiling(b):
        b["tolerances"]["speed"]["converged_step_s_max"] = 12.0

    def widen_dense_ceiling(b):
        b["tolerances"]["speed"]["dense_flash_step_s_max"] = 20.0

    def wrong_geometry(b):
        b["frozen"]["width"] = 640

    def wrong_shift(b):
        b["frozen"]["shift"] = 6.0

    def wrong_audio_shift(b):
        b["frozen"]["audio_shift"] = 1.0

    def drop_phase(b):
        b["phases"]["required"].remove("denoise")

    def slow_cancel(b):
        b["tolerances"]["cancel"]["cancel_latency_ms_max"] = 500

    def allow_spill(b):
        b["tolerances"]["memory"]["vram_shared_mb_max"] = 512.0

    def python_transformer(b):
        b["claim"]["requires_native_components"] = ["veda_predictor"]

    def profile_one(b):
        b["frozen"]["memory_profile"] = 1

    def loose_cv(b):
        b["claim"]["cv_max_percent"] = 10.0

    def wrong_sample_rate(b):
        b["tolerances"]["audio"]["sample_rate_exact"] = 48000

    def wrong_manifest_fps(b):
        # A manifest fps that disagrees with the workload's: the run would be judged at one rate and executed
        # at another. The mutation targets the baseline's own frozen fps, which the manifest check reads.
        b["frozen"]["fps"] = 30.0

    def envelope_floor_below_wrong_mode(b):
        b["tolerances"]["latent_envelope"]["video_cosine_min"] = 0.30

    def envelope_floor_above_noise(b):
        b["tolerances"]["latent_envelope"]["video_cosine_min"] = 0.80

    def envelope_absmax_readded(b):
        b["tolerances"]["latent_envelope"]["abs_max_rel_dev_max"] = 0.25

    def envelope_interval_forged(b):
        # Widen the declared wrong-attention population so the loose 0.30 floor looks separated. The rule
        # recomputes the interval from the provenance file, so the forgery is what fails, not the floor.
        b["tolerances"]["latent_envelope"]["video_cosine_min"] = 0.30
        b["tolerances"]["latent_envelope"]["separating_interval"]["wrong_mode_video_max"] = 0.20

    def envelope_no_provenance(b):
        b["tolerances"]["latent_envelope"]["provenance"] = "native/tests/data/not_a_file.json"

    # Manifest-dependent mutations only apply when the manifest is pinned (a pending FastH3 manifest has no
    # component table to corrupt yet); the rest apply to both arms.
    if manifest is not None:
        rejected("a changed component digest", set_first_digest)
        rejected("a missing component", drop_component)
        rejected("a baseline fps the manifest does not state", wrong_manifest_fps)
    if plan["speed"]:
        rejected("a loosened converged step ceiling", widen_step_ceiling)
        rejected("a loosened dense-flash ceiling", widen_dense_ceiling)

    rejected("a widened PSNR floor", widen_psnr)
    rejected("off-plan geometry", wrong_geometry)
    rejected("a wrong video shift", wrong_shift)
    rejected("a wrong audio shift", wrong_audio_shift)
    rejected("a dropped phase", drop_phase)
    rejected("a 500 ms cancel budget", slow_cancel)
    rejected("a nonzero shared-VRAM budget", allow_spill)
    rejected("the transformer allowed to leave the native side", python_transformer)
    rejected("Profile 1 in place of the streaming Profile 4", profile_one)
    rejected("a loosened variation ceiling", loose_cv)
    rejected("a 48 kHz sample rate", wrong_sample_rate)
    if (baseline.get("tolerances") or {}).get("latent_envelope"):
        rejected("a sparse-pair cosine floor below the wrong-attention population", envelope_floor_below_wrong_mode)
        rejected("a sparse-pair cosine floor above the noise floor (a bound the engine cannot meet)", envelope_floor_above_noise)
        rejected("an abs_max bound re-added to a pair it cannot separate", envelope_absmax_readded)
        rejected("a hand-edited separating interval that makes a loose floor look legal", envelope_interval_forged)
        rejected("a sparse-pair envelope with no provenance file", envelope_no_provenance)


def disk_checks(baseline: dict) -> None:
    """Cheap on-disk agreement: the H3 components are tens of GiB of weights, so report rather than assume."""
    comps = (baseline.get("manifest") or {}).get("components") or []
    if not comps:
        print("[disk] no pinned components to check (the FastH3 manifest lands with Cursor's Wave 4 item 1)")
        return
    present, missing, size_bad = 0, 0, []
    for comp in comps:
        candidates = [ROOT / "ckpts" / comp.get("path", ""),
                      ROOT / "ckpts" / "minimax_h3" / comp.get("path", "")]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            missing += 1
            continue
        present += 1
        actual = found.stat().st_size
        if actual != comp.get("file_size"):
            size_bad.append(f"{comp.get('id')}: {actual} vs {comp.get('file_size')}")
    print(f"\n[disk] h3 components on disk: {present} present, {missing} not yet materialised "
          f"(Z-144 materialises the three VAE/predictor files onto S:)")
    if size_bad:
        check("a component file whose size disagrees with the pinned size is caught", False,
              ", ".join(size_bad[:3]))
    else:
        print("[disk] every readable component matches its pinned file_size")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(BASELINE),
                    help="the baseline file to validate (default h3_short.json; --baseline h3_fasth3_omni_short.json "
                         "validates the Z-148 FastH3 Omni arm)")
    ap.add_argument("--receipt", default="",
                    help="validate one h3-short completion receipt (structural, route, timing, speed, quality gates)")
    ap.add_argument("--cancel-receipt", default="",
                    help="validate one h3-short cancel receipt (cancelled outcome, unwind budget, zero spill, no clip)")
    ap.add_argument("--anchor", default="",
                    help="a Z-143 legacy dump summary: its latent digests are checked against the receipt and the baseline")
    ap.add_argument("--native-reference", default="",
                    help="an Option (N) determinism reference: byte-identical output latents, frames, audio and mp4 across drive paths")
    args = ap.parse_args()

    if not check("the baseline file exists", Path(args.baseline).is_file(), str(args.baseline)):
        print(f"\n[{FAIL} FAILED]")
        return 1

    baseline = load_json(Path(args.baseline))
    try:
        plan = plan_for(baseline)
    except ValueError as error:
        check("the baseline declares a family the gate has a plan for", False, str(error))
        print(f"\n[{FAIL} FAILED]")
        return 1
    family = baseline.get("family") or ""

    # The FastH3 manifest lands with Cursor's Wave 4 item 1; a baseline may declare it pending and the
    # manifest-dependent rules report PENDING rather than FAIL until the file exists.
    manifest_path = ROOT / ((baseline.get("manifest") or {}).get("path") or "")
    pending_manifest = (baseline.get("manifest") or {}).get("pending") is True
    if pending_manifest and not manifest_path.is_file():
        print(f"[manifest] {manifest_path} not on disk yet (declared pending); manifest rules deferred")
        manifest = None
    else:
        if not check("the pinned manifest exists", manifest_path.is_file(), str(manifest_path)):
            print(f"\n[{FAIL} FAILED]")
            return 1
        manifest = load_json(manifest_path)

        raw = manifest_path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        pinned = (baseline.get("manifest") or {}).get("sha256")
        if pinned:
            check("the pinned manifest sha256 matches the file on disk", pinned == actual,
                  f"pinned {str(pinned)[:16]} actual {actual[:16]}")
        else:
            print(f"[manifest] sha256 not yet pinned (Z-112 manifest still under edit); live digest {actual[:16]}")

    spec = family_spec(family)
    if spec is None:
        print(f"[SKIP] the engine family table is unavailable for {family}, so frozen fps/shift/solver are unchecked")
    else:
        print(f"[engine] FAMILY_SPECS['{family}'] loaded: fps {spec.get('fps')}, steps {spec.get('steps')}, "
              f"{len(spec.get('files') or {})} files")

    for label, ok, detail in validate(baseline, manifest, spec, plan):
        check(label, ok, detail)

    anchor = None
    if args.anchor:
        if not Path(args.anchor).is_file():
            check("the Z-143 anchor file exists", False, args.anchor)
        else:
            anchor = load_json(Path(args.anchor))
            for label, ok, detail in validate_anchor(anchor, baseline):
                check(label, ok, detail)

    if args.receipt:
        if not Path(args.receipt).is_file():
            check("the receipt file exists", False, args.receipt)
        else:
            for label, ok, detail in validate_receipt(baseline, load_json(Path(args.receipt)), anchor, plan):
                check(label, ok, detail)
    else:
        receipt_self_tests(baseline, plan)

    if args.cancel_receipt:
        if not Path(args.cancel_receipt).is_file():
            check("the h3-short cancel receipt file exists", False, args.cancel_receipt)
        else:
            for label, ok, detail in validate_cancel_receipt(baseline, load_json(Path(args.cancel_receipt))):
                check(label, ok, detail)
    else:
        cancel_receipt_self_tests(baseline)

    if args.native_reference:
        if not Path(args.native_reference).is_file():
            check("the h3-short native reference file exists", False, args.native_reference)
        else:
            for label, ok, detail in validate_native_reference(baseline, load_json(Path(args.native_reference))):
                check(label, ok, detail)
    else:
        native_reference_self_tests(baseline)

    mutation_self_tests(baseline, manifest, spec, plan)
    disk_checks(baseline)

    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
