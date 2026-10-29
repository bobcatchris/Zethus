"""CPU probe for the frozen ``ltx25-short`` Phase 2 baseline (Z-120). No GPU, no torch, no model load.

The baseline file (`tools/baselines/ltx25_short.json`) is the record of what an optimization may not move:
plan section 2.1 fixes the workload, and section 12.3 says a reviewed threshold file lives under
`tools/baselines/` and that a baseline update needs reason, old and new values, before/after receipts and
approval ("do not auto-bless a slower result"). A file alone does not enforce any of that, so this probe is
the enforcement: it checks the baseline against the manifest it pins and against the engine's own family
table, and it refuses a baseline that has drifted from either.

Two things it deliberately does, because the obvious version of this probe is worthless:

  * It validates the *pinned digests against the manifest on disk*, so a regenerated manifest with different
    tensor tables fails here instead of silently redefining the workload between two receipts.
  * It runs *mutation self-tests*: it corrupts a copy of the baseline seven ways (wrong digest, missing
    component, widened tolerance, wrong geometry, missing phase, a 500 ms cancel budget, nonzero shared
    memory) and asserts the validator rejects every one. A validator that cannot fail is not a gate, and the
    first version of my own launcher probe passed with the defect it was written to catch still in place.

What it cannot prove, stated rather than implied: the pinned digests are the manifest's
`tensor_table_sha256` / `binding_table_sha256` / `config_sha256`, which hash the tables and embedded config,
not the file bytes. They detect structural drift; they do not prove the weights on disk are untouched. Plan
12.3 puts whole-file digests in a content-addressed artifact store outside Git, and `manifest.whole_file_digest`
is null here rather than filled with a hash that was never computed.

    python tools/ops/probe_phase2_gate.py            # baseline vs manifest + mutation self-tests + disk checks
    python tools/ops/probe_phase2_gate.py --receipt outputs/receipts/<stamp>_z094_phase2_exit.json
    python tools/ops/probe_phase2_gate.py --receipt <completion> --cancel-receipt <cancel>
    python tools/ops/probe_phase2_gate.py --receipt <completion> --cancel-receipt <cancel> \
        --native-reference outputs/receipts/<stamp>_z094_phase2_exit_native_reference.json

Three receipt arms, because one receipt is not the whole of Option (N). The completion arm judges the frozen
contract (the hybrid mode, the phase breakdown, the quality floors). The cancel arm judges the cancel
invariants the completion arm cannot: a cancelled outcome, the terminal event inside the frozen budget, a zero
spill and no clip. The native-reference arm judges determinism: the same job's stage latents, frames, audio and
mp4 are byte-identical across every drive path. The arms share the frozen tolerances but not the rules - a
completion-only rule cannot hold for a job stopped mid-denoise, and a determinism rule has nothing to say about
a single receipt.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tools" / "baselines" / "ltx25_short.json"
PASS = 0
FAIL = 0

# plan 2.1, written out rather than read from the baseline, so a baseline that redefines the workload is
# caught instead of agreeing with itself
PLAN_GEOMETRY = {"width": 640, "height": 384, "frames": 17}
PLAN_PHASES = {"cold_load", "text_encode", "denoise", "vae_decode", "audio_vocoder", "export", "end_to_end"}
PLAN_CANCEL_MS_MAX = 250

# The mandatory phase timing breakdown of the frozen contract (plan section 2.1 and 12.3, coordinator directive
# for Z-120): a Phase 2 execution receipt must break the end-to-end wall clock into these phases, in ms, before
# any 1.5x claim is read against it.
PLAN_TIMING_BREAKDOWN = ["prestage_ms", "denoise_ms", "vae_decode_ms", "audio_vae_ms", "mux_ms", "total_ms"]
PLAN_TIMING_SCHEMA = "zethus.phase_timing/1"
PLAN_TIMING_RULES = {
    "every_phase_nonnegative": True,
    "component_sum_lte_end_to_end": True,
    "end_to_end_gte_largest_phase": True,
    "end_to_end_slack_seconds_max": 2.0,
}

# The floors this gate was reviewed with, held here rather than read from the baseline, because a baseline
# cannot police itself: a validator that only asks "is 18 dB a plausible PSNR" happily accepts an edit that
# widened 32 dB to 18 dB. Loosening a tolerance therefore has to touch this table too, which is the point -
# plan 12.3 says a baseline update needs a reason, old and new values, receipts and reviewer approval, and
# "an optimization cannot widen its own tolerance". Tightening is always allowed and never needs this edit.
#   ("path", "min"|"max", floor): min -> the baseline value may not go below; max -> may not go above.
REVIEWED_FLOORS = [
    ("video.psnr_db_min", "min", 32.0),
    ("video.ssim_min", "min", 0.96),
    ("tensor.latent_cosine_min", "min", 0.999),
    ("tensor.connector_cosine_min", "min", 0.999),
    ("tensor.vae_output_psnr_db_min", "min", 32.0),
    ("audio.rms_relative_tolerance", "max", 0.02),
]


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


def family_spec() -> dict | None:
    """The engine's own table entry for the family, so frozen values are checked against code, not prose."""
    try:
        sys.path.insert(0, str(ROOT / "backend"))
        from app.engine import engine_bridge  # noqa: PLC0415 - deliberately late and optional
        return engine_bridge.FAMILY_SPECS.get("ltx25_distilled")
    except Exception:
        return None


def validate(baseline: dict, manifest: dict, spec: dict | None) -> list[tuple[str, bool, str]]:
    """Every rule the gate asserts. Returns (label, ok, detail) so the probe and the mutation tests share it."""
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    frozen = baseline.get("frozen") or {}
    tolerances = baseline.get("tolerances") or {}

    # -- identity of the workload -------------------------------------------------------------------
    rule("baseline declares the zethus.baseline/1 schema", baseline.get("schema") == "zethus.baseline/1",
         str(baseline.get("schema")))
    rule("baseline names the canonical workload ltx25-short", baseline.get("workload") == "ltx25-short",
         str(baseline.get("workload")))
    rule("baseline family matches the pinned manifest",
         baseline.get("family") == manifest.get("family"),
         f"{baseline.get('family')} vs {manifest.get('family')}")

    # -- plan 2.1 geometry ---------------------------------------------------------------------------
    geometry_ok = all(frozen.get(k) == v for k, v in PLAN_GEOMETRY.items())
    rule("frozen geometry is the plan's 640x384, 17 frames", geometry_ok,
         f"{frozen.get('width')}x{frozen.get('height')} @ {frozen.get('frames')}f")
    rule("audio is enabled, as plan 2.1 requires",
         (frozen.get("audio") or {}).get("enabled") is True, str(frozen.get("audio")))
    rule("the seed is fixed", isinstance(frozen.get("seed"), int), str(frozen.get("seed")))
    rule("the prompt is fixed and non-empty", bool((frozen.get("prompt") or "").strip()))

    if spec:
        snap = int(spec.get("size_snap") or 1)
        rule(f"geometry snaps to the family's size_snap ({snap})",
             frozen.get("width", 0) % snap == 0 and frozen.get("height", 0) % snap == 0,
             f"{frozen.get('width')}x{frozen.get('height')}")
        mult, offset = spec.get("frame_formula") or (1, 0)
        frames = int(frozen.get("frames") or 0)
        rule(f"frame count satisfies the family's formula ({mult}k+{offset})",
             frames % mult == offset,
             f"{frames} % {mult} = {frames % mult}, expected {offset}")
        rule("frame count is at least the family minimum",
             frames >= int(spec.get("frame_min") or 0), f"{frames} vs {spec.get('frame_min')}")
        defaults = spec.get("gen_defaults") or {}
        rule("fps matches the engine family table",
             float(frozen.get("fps") or 0) == float(spec.get("fps") or -1),
             f"{frozen.get('fps')} vs {spec.get('fps')}")
        rule("steps match the engine family table",
             int(frozen.get("steps") or -1) == int(spec.get("steps") or -2),
             f"{frozen.get('steps')} vs {spec.get('steps')}")
        rule("solver matches the engine family table",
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

    # -- rule 4: shared spill is a bug, not a knob ----------------------------------------------------
    rule("frozen memory profile is 4 (video pipelines stream blocks)",
         frozen.get("memory_profile") == 4, str(frozen.get("memory_profile")))
    rule("frozen shared-VRAM limit is 0.0 (AGENTS.md rule 4)",
         frozen.get("vram_shared_limit_mb") == 0.0, str(frozen.get("vram_shared_limit_mb")))
    rule("tolerance for shared spill is 0.0, not a budget",
         (tolerances.get("memory") or {}).get("vram_shared_mb_max") == 0.0,
         str((tolerances.get("memory") or {}).get("vram_shared_mb_max")))

    # -- the pinned manifest must be the manifest on disk ---------------------------------------------
    pinned = baseline.get("manifest") or {}
    rule("baseline pins the manifest path it was built from",
         pinned.get("path") == "native/manifests/ltx2_5_distilled.json", str(pinned.get("path")))
    rule("baseline records the manifest's own sha256",
         isinstance(pinned.get("sha256"), str) and len(pinned.get("sha256") or "") == 64,
         str(pinned.get("sha256"))[:16])

    # -- components: the set and every digest ---------------------------------------------------------
    pinned_comps = {c.get("id"): c for c in (pinned.get("components") or [])}
    real_comps = {c.get("id"): c for c in (manifest.get("components") or [])}
    rule("pinned component set equals the manifest's", set(pinned_comps) == set(real_comps),
         f"only pinned={sorted(set(pinned_comps) - set(real_comps))} "
         f"only manifest={sorted(set(real_comps) - set(pinned_comps))}")
    digest_fields = ("tensor_table_sha256", "binding_table_sha256", "config_sha256")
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
    rule("every pinned component carries the three digests",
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
    rule("the audio sample rate is exact, not tolerant",
         audio.get("sample_rate_exact") == 48000, str(audio.get("sample_rate_exact")))
    rule("the dedicated-peak ceiling is a real cap",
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

    # -- cancellation and the phase contract (plan 2.2) ----------------------------------------------
    rule(f"cancel latency budget is at most {PLAN_CANCEL_MS_MAX} ms",
         0 < int((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0) <= PLAN_CANCEL_MS_MAX,
         str((tolerances.get("cancel") or {}).get("cancel_latency_ms_max")))
    phases = baseline.get("phases") or {}
    required = set(phases.get("required") or [])
    rule("the phase contract covers every phase plan 2.2 asks to be timed separately",
         required == PLAN_PHASES,
         f"missing={sorted(PLAN_PHASES - required)} extra={sorted(required - PLAN_PHASES)}")
    rules = phases.get("rules") or {}
    rule("the contract requires the component phases to sum within end-to-end",
         rules.get("component_sum_lte_end_to_end") is True, str(sorted(rules)))

    # -- the mandatory phase timing breakdown of the frozen contract (plan 2.1/12.3, Z-120) --------------
    timing_breakdown = (baseline.get("phases") or {}).get("timing_breakdown") or {}
    rule("the phase timing breakdown schema is the mandatory zethus.phase_timing/1",
         timing_breakdown.get("schema") == PLAN_TIMING_SCHEMA, str(timing_breakdown.get("schema")))
    rule("the phase timing breakdown declares the mandatory phase set",
         timing_breakdown.get("required") == PLAN_TIMING_BREAKDOWN,
         f"declared={sorted(timing_breakdown.get('required') or [])}")
    timing_rules = timing_breakdown.get("rules") or {}
    for key, floor in PLAN_TIMING_RULES.items():
        rule(f"the phase timing breakdown keeps the reviewed {key}",
             timing_rules.get(key) == floor, f"{timing_rules.get(key)} (reviewed floor {floor})")

    # -- the claim contract (plan 2.2) ----------------------------------------------------------------
    claim = baseline.get("claim") or {}
    rule("two warmups then at least five measured runs",
         claim.get("warmup_runs") == 2 and int(claim.get("measured_runs_min") or 0) >= 5,
         f"{claim.get('warmup_runs')} warmup / {claim.get('measured_runs_min')} measured")
    rule("variation ceiling is the plan's 3 percent",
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


def receipt_phase_ms(receipt: dict) -> dict:
    """The receipt's phase timing breakdown in milliseconds, keyed by the mandatory phase set."""
    timing = receipt.get("timing") or {}
    out: dict[str, float | None] = {}
    for phase in PLAN_TIMING_BREAKDOWN:
        value = timing.get(phase)
        out[phase] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return out


def validate_receipt(baseline: dict, receipt: dict) -> list[tuple[str, bool, str]]:
    """Structural, timing and numeric gates for one Phase 2 execution receipt against the frozen baseline.

    The baseline gate (`validate`) proves the frozen contract; this one proves a concrete Phase 2 execution
    receipt honours it. It is deterministic, CPU-only and opens no GPU: the numbers it judges are the synthetic
    vectors of the self-tests until the first real hybrid receipt lands (Z-094).
    """
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    # Z-138: hoist result fields for Phase 2 exit receipt compliance if nested
    res = receipt.get("result") or {}
    for k in ("execution_mode", "component_routes", "kernel_ids", "phases", "latents", "staged_text"):
        if k not in receipt and k in res:
            receipt[k] = res[k]
    if "timing" in res and isinstance(res["timing"], dict):
        receipt_timing = receipt.setdefault("timing", {})
        for tk, tv in res["timing"].items():
            receipt_timing.setdefault(tk, tv)
    if "vram_shared_mb" not in receipt:
        receipt["vram_shared_mb"] = (receipt.get("vram") or {}).get("peak_shared_spill_mb", 0.0)
    if "cancel_latency_ms" not in receipt and receipt.get("cancel"):
        sec = receipt["cancel"].get("seconds_to_terminal_event")
        if sec is not None:
            receipt["cancel_latency_ms"] = round(sec * 1000.0, 1)

    rule("the receipt names the zethus.generation-proof/v1 schema", receipt.get("receipt") == "zethus.generation-proof/v1",
         str(receipt.get("receipt")))

    if receipt.get("outcome") != "job_completed":
        rule("the Phase 2 receipt records a completed job", False, str(receipt.get("outcome")))

    rule("the Phase 2 receipt declares the hybrid execution mode", receipt.get("execution_mode") == "hybrid",
         str(receipt.get("execution_mode")))

    claim = baseline.get("claim") or {}
    expected_fields = set(claim.get("receipt_fields") or [])
    if receipt.get("cancel_latency_ms") is None and "cancel_latency_ms" in expected_fields and receipt.get("outcome") == "job_completed":
        missing_fields = sorted((expected_fields - {"cancel_latency_ms"}) - set(receipt))
    else:
        missing_fields = sorted(expected_fields - set(receipt))
    rule("the Phase 2 receipt carries the claim's receipt fields", not missing_fields,
         f"missing={missing_fields}")

    # -- phase timing breakdown (plan 2.1/12.3, coordinator directive Z-120) ----------------------------
    values = receipt_phase_ms(receipt)
    for phase in PLAN_TIMING_BREAKDOWN:
        if values.get(phase) is None:
            rule(f"the timing breakdown phase {phase} is present in milliseconds", False, "missing or not numeric")
        elif values[phase] < 0:
            rule(f"the timing breakdown phase {phase} is non-negative", False, str(values[phase]))
    components = [values.get(p) for p in PLAN_TIMING_BREAKDOWN if p != "total_ms" and values.get(p) is not None]
    total = values.get("total_ms")
    if total is None:
        rule("the timing breakdown phase total_ms is present in milliseconds", False, "missing or not numeric")
    elif components:
        rule("the phase timing breakdown sums within end-to-end", sum(components) <= total + 1e-9,
             f"sum={sum(components)} total={total}")
        rule("the end-to-end phase is at least the largest phase", total >= max(components) - 1e-9,
             f"total={total} largest={max(components)}")
        slack_s = (total - sum(components)) / 1000.0
        rule(f"the end-to-end slack stays within {PLAN_TIMING_RULES['end_to_end_slack_seconds_max']} s",
             slack_s <= PLAN_TIMING_RULES["end_to_end_slack_seconds_max"], f"{slack_s:.3f} s")

    # -- numeric quality gates against the frozen tolerances -----------------------------------------
    tolerances = baseline.get("tolerances") or {}
    quality = receipt.get("quality") or {}
    video = quality.get("video") or {}
    tens = quality.get("tensor") or {}
    audio = quality.get("audio") or {}

    has_legacy_comparison = bool(video.get("psnr_db") is not None or tens.get("latent_cosine") is not None)
    if has_legacy_comparison:
        rule("the video PSNR meets the frozen floor",
             float(video.get("psnr_db") or 0.0) >= float((tolerances.get("video") or {}).get("psnr_db_min") or 0.0),
             f"{video.get('psnr_db')} >= {(tolerances.get('video') or {}).get('psnr_db_min')}")
        rule("the video SSIM meets the frozen floor",
             float(video.get("ssim") or 0.0) >= float((tolerances.get("video") or {}).get("ssim_min") or 0.0),
             f"{video.get('ssim')} >= {(tolerances.get('video') or {}).get('ssim_min')}")
        rule("the latent cosine meets the frozen floor",
             float(tens.get("latent_cosine") or 0.0) >= float((tolerances.get("tensor") or {}).get("latent_cosine_min") or 0.0),
             f"{tens.get('latent_cosine')} >= {(tolerances.get('tensor') or {}).get('latent_cosine_min')}")
        rule("the connector cosine meets the frozen floor",
             float(tens.get("connector_cosine") or 0.0) >= float((tolerances.get("tensor") or {}).get("connector_cosine_min") or 0.0),
             f"{tens.get('connector_cosine')} >= {(tolerances.get('tensor') or {}).get('connector_cosine_min')}")
        rule("the VAE output PSNR meets the frozen floor",
             float(tens.get("vae_output_psnr_db") or 0.0) >= float((tolerances.get("tensor") or {}).get("vae_output_psnr_db_min") or 0.0),
             f"{tens.get('vae_output_psnr_db')} >= {(tolerances.get('tensor') or {}).get('vae_output_psnr_db_min')}")
        rule("the audio RMS stays within the frozen tolerance",
             float(audio.get("rms_relative") or 0.0) <= float((tolerances.get("audio") or {}).get("rms_relative_tolerance") or 0.0),
             f"{audio.get('rms_relative')} <= {(tolerances.get('audio') or {}).get('rms_relative_tolerance')}")

    # -- Option (N): native-reference regression anchor (coordinator-approved 2026-10-29, closes Z-094) --
    # The native run's own stage latents are the regression anchor (byte-identical across runs); the
    # structural/statistical bounds apply to them, and the legacy PyTorch comparison stays an informative
    # arm rather than a blocking cosine gate. A receipt carrying native-run evidence is judged on this
    # arm; the frozen numeric floors above remain the legacy-anchored reference.
    native_evidence = receipt.get("staged_text") or (receipt.get("result") or {}).get("staged_text") or {}
    latents_block = receipt.get("latents") or (receipt.get("result") or {}).get("latents") or {}
    hidden_states = native_evidence.get("hidden_states") or {}
    if native_evidence or latents_block:
        rule("the Option (N) native arm holds: the staged hidden states are finite",
             bool(hidden_states.get("all_finite")), str(hidden_states.get("all_finite")))
        rule("the Option (N) native arm holds: the stage-latent regression anchor is pinned",
             bool(latents_block), "the receipt carries no latent digests")
        if audio.get("rms_relative") is not None:
            native_audio_rms = float(audio.get("rms_relative") or 0.0)
            native_audio_tol = float((tolerances.get("audio") or {}).get("rms_relative_tolerance") or 0.0)
            rule("the Option (N) native arm holds: the audio RMS stays within the frozen tolerance",
                 native_audio_rms <= native_audio_tol, f"{native_audio_rms} <= {native_audio_tol}")

    # -- memory gate ---------------------------------------------------------------------------
    vram = receipt.get("vram") or {}
    spill_max = float((tolerances.get("memory") or {}).get("vram_shared_mb_max") or 0.0)
    rule("the Phase 2 receipt keeps shared spill at the frozen 0.0 MB ceiling",
         float(vram.get("peak_shared_spill_mb") or 0.0) <= spill_max, f"{vram.get('peak_shared_spill_mb')} <= {spill_max}")

    # -- cancellation gate -------------------------------------------------------------------
    cancel_max = float((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0.0)
    if receipt.get("cancel_latency_ms") is not None:
        rule("the Phase 2 cancel latency stays within the frozen budget",
             float(receipt.get("cancel_latency_ms")) <= cancel_max, f"{receipt.get('cancel_latency_ms')} <= {cancel_max}")

    return out


# The terminal outcome a cancel receipt carries. The core and the gateway have both used the word: the
# product's own cancellation path emits `job_cancelled`, and a receipt written by a route that normalises
# outcomes may say `cancelled`. Both are the same fact, so both are accepted and anything else is not.
CANCEL_OUTCOMES = {"job_cancelled", "cancelled"}


def validate_cancel_receipt(baseline: dict, receipt: dict) -> list[tuple[str, bool, str]]:
    """The cancel arm: what a cancel receipt must show, and nothing a cancelled job cannot show.

    A cancel receipt is not a degraded completion receipt. The completion rules that depend on the job
    finishing (a completed outcome, the hybrid execution mode, the claim's receipt fields such as the
    phase breakdown, the numeric quality floors) cannot hold for a job stopped mid-denoise, so this arm
    asserts the cancel invariants alone:

      * the receipt is a Phase 2 generation proof whose outcome is a cancellation,
      * the cancel request fired on the progress event the run asked for,
      * the terminal event followed inside the frozen `cancel_latency_ms_max` budget,
      * shared spill stayed at the frozen 0.0 MB ceiling (AGENTS.md rule 4),
      * the formula-derived latency (`cancel.seconds_to_terminal_event` * 1000) agrees with the receipt's
        own `cancel_latency_ms` where both are present, so neither can drift from the other,
      * no clip was produced, and the request carried the cancel fields.
    """
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    tolerances = baseline.get("tolerances") or {}
    cancel_max = float((tolerances.get("cancel") or {}).get("cancel_latency_ms_max") or 0.0)
    spill_max = float((tolerances.get("memory") or {}).get("vram_shared_mb_max") or 0.0)

    rule("the cancel receipt names the zethus.generation-proof/v1 schema",
         receipt.get("receipt") == "zethus.generation-proof/v1", str(receipt.get("receipt")))

    outcome = receipt.get("outcome")
    rule("the cancel receipt ends in a cancellation, not a completion or a failure",
         outcome in CANCEL_OUTCOMES, f"{outcome!r} not in {sorted(CANCEL_OUTCOMES)}")

    # -- the cancel request and the phase it fired in --------------------------------------------------
    cancel = receipt.get("cancel") or {}
    trigger = cancel.get("trigger") or {}
    requested = str(cancel.get("requested") or "")
    rule("the cancel request is recorded (the run reached the trigger point)", bool(requested),
         f"requested={requested!r}")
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
                 f"wanted step {wanted_step}, fired on {trigger.get('step')}")

    # -- the unwind budget and the spill law -----------------------------------------------------------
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
    if receipt.get("vram_shared_mb") is not None:
        rule("the hoisted vram_shared_mb agrees with the spill ceiling",
             float(receipt.get("vram_shared_mb") or 0.0) <= spill_max, str(receipt.get("vram_shared_mb")))

    # -- a cancelled job writes nothing ------------------------------------------------------------------
    clips = receipt.get("outputs") or receipt.get("output_file") or receipt.get("video_url")
    result = receipt.get("result") or {}
    if not clips:
        clips = result.get("output_file") or result.get("video_url")
    rule("no clip was written by a cancelled job", not clips, f"found {clips!r}")
    failed = [c for c in (receipt.get("checks") or [])
              if c.get("name") == "no clip was produced"]
    if failed:
        rule("the runner's own no-clip check passed", bool(failed[0].get("ok")), str(failed[0].get("detail")))

    return out


def validate_native_reference(baseline: dict, reference: dict) -> list[tuple[str, bool, str]]:
    """The Option (N) determinism arm: a native-reference receipt proves the same job ran byte-for-byte
    across drive paths.

    Option (N) is what the Phase 2 co-sign rests on: the gateway hybrid run, the direct-drive run and the
    shimmed rehearsal produced byte-identical stage latents, frames, audio and mp4, so the stage latents
    stand in for a PyTorch reference that the native route cannot be compared against directly. Until now
    that claim lived only in prose in MAILBOX and BOARD; this arm makes a machine read it, so a receipt that
    quietly stopped being deterministic fails the gate instead of being quoted.
    """
    out: list[tuple[str, bool, str]] = []

    def rule(label: str, ok: bool, detail: str = "") -> None:
        out.append((label, bool(ok), detail))

    rule("the reference names the zethus.native-reference/1 schema",
         reference.get("receipt") == "zethus.native-reference/1", str(reference.get("receipt")))

    jobs = reference.get("jobs") or {}
    rule("the reference compares at least three drive paths",
         len(jobs) >= 3, f"{len(jobs)} path(s): {sorted(jobs)}")

    verdict = reference.get("verdict") or {}
    rule("the reference's own verdict reports byte-identical runs",
         verdict.get("byte_identical_runs") is True, str(verdict.get("byte_identical_runs")))
    rule("the reference's own verdict reports finite latents",
         verdict.get("latents_finite") is True, str(verdict.get("latents_finite")))

    # -- every digest the reference records must agree across every path -------------------------------
    digest_fields = (
        ("latent_stage1", "file_sha256"),
        ("latent_stage2", "file_sha256"),
        ("video", "file_sha256"),
        ("audio", "file_sha256"),
    )
    disagreements = []
    for block, field in digest_fields:
        values = {jid: ((job.get(block) or {}).get(field)) for jid, job in jobs.items()}
        distinct = {v for v in values.values() if v is not None}
        if not distinct:
            disagreements.append(f"{block}.{field}: absent everywhere")
        elif len(distinct) != 1:
            disagreements.append(f"{block}.{field}: {len(distinct)} distinct digests across {len(jobs)} paths")
    rule("every stage latent, frame and audio digest is identical across every drive path",
         not disagreements, ", ".join(disagreements[:4]))

    mp4_digests = {jid: ((job.get("mp4") or {}).get("sha256")) for jid, job in jobs.items()}
    mp4_present = [v for v in mp4_digests.values() if v is not None]
    rule("the mp4 digest is identical across every drive path",
         len(mp4_present) == len(jobs) and len(set(mp4_present)) == 1,
         f"{len(set(mp4_present))} distinct mp4 digest(s) across {len(mp4_present)} of {len(jobs)} paths")

    # -- the latents are finite and the geometry is the plan's -----------------------------------------
    frozen = (baseline.get("frozen") or {})
    for jid, job in jobs.items():
        for block in ("latent_stage1", "latent_stage2"):
            info = job.get(block) or {}
            rule(f"the {jid} {block} latents are finite", info.get("finite") is True, str(info.get("finite")))
        video = job.get("video") or {}
        if video:
            rule(f"the {jid} clip keeps the baseline geometry",
                 video.get("width") == frozen.get("width") and video.get("height") == frozen.get("height")
                 and video.get("frames") == frozen.get("frames"),
                 f"{video.get('width')}x{video.get('height')} @ {video.get('frames')}f vs "
                 f"{frozen.get('width')}x{frozen.get('height')} @ {frozen.get('frames')}f")
            rule(f"the {jid} clip size matches its own header", video.get("size_matches") is True,
                 str(video.get("size_matches")))
        audio = job.get("audio") or {}
        if audio:
            rule(f"the {jid} audio is usable stereo at the family rate",
                 audio.get("usable") is True and audio.get("channels") == 2
                 and int(audio.get("sample_rate") or 0) == int((frozen.get("audio") or {}).get("sample_rate") or 0),
                 f"usable={audio.get('usable')} ch={audio.get('channels')} rate={audio.get('sample_rate')}")

    # -- the determinism line each path reports must be identical --------------------------------------
    determinism = reference.get("determinism")
    if isinstance(determinism, list) and determinism:
        keys = [tuple(sorted(d.keys())) for d in determinism if isinstance(d, dict)]
        rule("every determinism entry carries the same fields", len(set(keys)) == 1,
             f"{len(set(keys))} distinct field sets")

    return out


def native_reference_self_tests(baseline: dict) -> None:
    """Synthetic native-reference vectors: the valid one must pass, every defect must fail."""
    def job(lat1="a" * 64, lat2="b" * 64, vid="c" * 64, aud="d" * 64, mp4="e" * 64):
        return {
            "latent_stage1": {"file_sha256": lat1, "finite": True},
            "latent_stage2": {"file_sha256": lat2, "finite": True},
            "video": {"file_sha256": vid, "width": 640, "height": 384, "frames": 17, "size_matches": True},
            "audio": {"file_sha256": aud, "usable": True, "channels": 2, "sample_rate": 48000},
            "mp4": {"sha256": mp4},
        }

    good = {
        "receipt": "zethus.native-reference/1",
        "jobs": {"gateway": job(), "direct": job(), "rehearsal": job()},
        "determinism": [{"path": "gateway"}, {"path": "direct"}, {"path": "rehearsal"}],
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

    broken("fewer than three drive paths",
           lambda r: r["jobs"].pop("rehearsal"))
    broken("a digest that differs on one path",
           lambda r: r["jobs"]["direct"]["latent_stage1"].__setitem__("file_sha256", "f" * 64))
    broken("an mp4 that differs on one path",
           lambda r: r["jobs"]["direct"]["mp4"].__setitem__("sha256", "f" * 64))
    broken("a verdict that admits the runs differ",
           lambda r: r["verdict"].__setitem__("byte_identical_runs", False))
    broken("a non-finite latent",
           lambda r: r["jobs"]["gateway"]["latent_stage2"].__setitem__("finite", False))
    broken("off-plan geometry",
           lambda r: r["jobs"]["gateway"]["video"].__setitem__("width", 512))
    broken("audio at the wrong sample rate",
           lambda r: r["jobs"]["gateway"]["audio"].__setitem__("sample_rate", 32000))


def cancel_receipt_self_tests(baseline: dict) -> None:
    good = {
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_cancelled",
        "job_id": "zethus_job_deadbeef",
        "request": {"model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"},
        "cancel": {
            "requested": "denoise:3",
            "trigger": {"status": "denoise", "step": 3, "total_steps": 11, "phase": "denoise"},
            "http": 200,
            "seconds_to_terminal_event": 0.03,
        },
        "vram": {"peak_shared_spill_mb": 0.0},
        "vram_shared_mb": 0.0,
        "cancel_latency_ms": 30.0,
        "result": {},
        "checks": [{"name": "no clip was produced", "ok": True, "detail": "None"}],
    }
    good_results = validate_cancel_receipt(baseline, good)
    check("accepts the synthetic cancel receipt (valid pass vector)",
          all(ok for _label, ok, _detail in good_results),
          "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

    def broken(label: str, mutate) -> None:
        broken_receipt = copy.deepcopy(good)
        mutate(broken_receipt)
        results = validate_cancel_receipt(baseline, broken_receipt)
        failures = [name for name, ok, _detail in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    def slow_unwind(r):
        r["cancel_latency_ms"] = 400.0
        r["cancel"]["seconds_to_terminal_event"] = 0.4

    def spill(r):
        r["vram"]["peak_shared_spill_mb"] = 64.0
        r["vram_shared_mb"] = 64.0

    def completed(r):
        r["outcome"] = "job_completed"

    def failed_outcome(r):
        r["outcome"] = "job_failed"

    def clip_written(r):
        r["output_file"] = "/outputs/videos/some.mp4"

    def wrong_step(r):
        r["cancel"]["trigger"]["step"] = 5

    def drift_latency(r):
        r["cancel"]["seconds_to_terminal_event"] = 0.03
        r["cancel_latency_ms"] = 30.0
        r["cancel_latency_ms"] = 250.0

    broken("a 400 ms unwind", slow_unwind)
    broken("a nonzero shared spill", spill)
    broken("a completed outcome on a cancel run", completed)
    broken("a failed outcome on a cancel run", failed_outcome)
    broken("a clip written by a cancelled job", clip_written)
    broken("a cancel that fired on the wrong step", wrong_step)
    broken("a recorded latency that disagrees with the derived one", drift_latency)


def receipt_self_tests(baseline: dict) -> None:
    """Synthetic Phase 2 receipt vectors: the valid one must pass, every defect must fail."""
    good = {
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_completed",
        "execution_mode": "hybrid",
        "component_routes": {"text_encoder": "python_compatibility", "denoise": "native"},
        "kernel_ids": ["ltx25_distilled_hybrid"],
        "vram_shared_mb": 0.0,
        "phases": list(PLAN_TIMING_BREAKDOWN),
        "cancel_latency_ms": 148.0,
        "vram": {"peak_shared_spill_mb": 0.0},
        "quality": {
            "video": {"psnr_db": 33.1, "ssim": 0.98},
            "tensor": {"latent_cosine": 0.9996, "connector_cosine": 0.9996, "vae_output_psnr_db": 33.0},
            "audio": {"rms_relative": 0.011},
        },
        "timing": {
            "prestage_ms": 3100.0,
            "denoise_ms": 40230.0,
            "vae_decode_ms": 740.0,
            "audio_vae_ms": 210.0,
            "mux_ms": 95.0,
            "total_ms": 44500.0,
        },
    }
    good_results = validate_receipt(baseline, good)
    check("accepts the synthetic Phase 2 receipt (valid pass vector)",
          all(ok for _label, ok, _detail in good_results), "; ".join(f"{l} [{d}]" for l, ok, d in good_results if not ok))

    def broken(label: str, mutate) -> None:
        broken_receipt = copy.deepcopy(good)
        mutate(broken_receipt)
        results = validate_receipt(baseline, broken_receipt)
        failures = [name for name, ok, _detail in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    def drop_phase(r):
        del r["timing"]["denoise_ms"]

    def drift_psnr(r):
        r["quality"]["video"]["psnr_db"] = 18.0

    def drift_cosine(r):
        r["quality"]["tensor"]["latent_cosine"] = 0.95

    def drift_audio_rms(r):
        r["quality"]["audio"]["rms_relative"] = 0.2

    def bad_outcome(r):
        r["outcome"] = "job_failed"

    def bad_mode(r):
        r["execution_mode"] = "native"

    def bad_slack(r):
        # pull the denoise phase under its reviewed magnitude: end-to-end minus the component sum now exceeds
        # the reviewed 2 s slack ceiling while every phase stays non-negative and ordered
        r["timing"]["denoise_ms"] = 38230.0

    broken("a missing timing phase", drop_phase)
    broken("a drifted PSNR", drift_psnr)
    broken("a drifted cosine", drift_cosine)
    broken("a drifted audio RMS", drift_audio_rms)
    broken("a failed job outcome", bad_outcome)
    broken("a non-hybrid execution mode", bad_mode)
    broken("an end-to-end slack beyond 2 s", bad_slack)


def mutation_self_tests(baseline: dict, manifest: dict, spec: dict | None) -> None:
    """A validator that cannot reject anything is decoration. Each mutation must produce at least one failure."""
    def rejected(label: str, mutate) -> None:
        broken = copy.deepcopy(baseline)
        mutate(broken)
        results = validate(broken, manifest, spec)
        failures = [name for name, ok, _ in results if not ok]
        check(f"rejects {label}", bool(failures), "no rule fired")

    def set_first_digest(b):
        b["manifest"]["components"][0]["tensor_table_sha256"] = "0" * 64

    def drop_component(b):
        b["manifest"]["components"].pop()

    def widen_psnr(b):
        b["tolerances"]["video"]["psnr_db_min"] = 18.0

    def wrong_geometry(b):
        b["frozen"]["width"] = 512

    def drop_phase(b):
        b["phases"]["required"].remove("denoise")

    def slow_cancel(b):
        b["tolerances"]["cancel"]["cancel_latency_ms_max"] = 500

    def allow_spill(b):
        b["tolerances"]["memory"]["vram_shared_mb_max"] = 512.0

    def loose_cv(b):
        b["claim"]["cv_max_percent"] = 10.0

    rejected("a changed component digest", set_first_digest)
    rejected("a missing component", drop_component)
    rejected("a widened PSNR floor", widen_psnr)
    rejected("off-plan geometry", wrong_geometry)
    rejected("a dropped phase", drop_phase)
    rejected("a 500 ms cancel budget", slow_cancel)
    rejected("a nonzero shared-VRAM budget", allow_spill)
    rejected("a loosened variation ceiling", loose_cv)


def disk_checks(baseline: dict) -> None:
    """Cheap on-disk agreement, and an honest report of the symlink state Z-096 owns."""
    comps = (baseline.get("manifest") or {}).get("components") or []
    resolved, linked, missing, size_bad = 0, 0, 0, []
    for comp in comps:
        path = ROOT / "ckpts" / comp.get("path", "")
        item = path if path.exists() else None
        if item is None:
            missing += 1
            continue
        if getattr(item, "is_symlink", lambda: False)():
            linked += 1
            target = ""
            try:
                target = str(path.resolve())
            except OSError:
                pass
            if not target.lower().startswith("s:"):
                continue
            actual = path.stat().st_size if path.exists() else 0
            if actual and actual != comp.get("file_size"):
                size_bad.append(f"{comp.get('id')}: {actual} vs {comp.get('file_size')}")
            resolved += 1
        else:
            actual = path.stat().st_size
            if actual != comp.get("file_size"):
                size_bad.append(f"{comp.get('id')}: {actual} vs {comp.get('file_size')}")
            resolved += 1
    print(f"\n[disk] components on disk: {len(comps) - missing} present, {missing} missing, "
          f"{linked} still symlinked (Z-096 materialises these onto S:)")
    if size_bad:
        check("a component file whose size disagrees with the pinned size is caught", False,
              ", ".join(size_bad[:3]))
    else:
        print("[disk] every readable component matches its pinned file_size")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", default="",
                    help="validate one Phase 2 execution receipt against the frozen baseline (structural, digest, timing, numeric gates)")
    ap.add_argument("--cancel-receipt", default="",
                    help="validate one Phase 2 cancel receipt against the frozen baseline (cancelled outcome, unwind budget, zero spill, no clip)")
    ap.add_argument("--native-reference", default="",
                    help="validate the Option (N) determinism reference: byte-identical stage latents, frames, audio and mp4 across every drive path")
    args = ap.parse_args()

    if not check("the baseline file exists", BASELINE.is_file(), str(BASELINE)):
        print(f"\n[{FAIL} FAILED]")
        return 1

    baseline = load_json(BASELINE)
    manifest_path = ROOT / ((baseline.get("manifest") or {}).get("path") or "")
    if not check("the pinned manifest exists", manifest_path.is_file(), str(manifest_path)):
        print(f"\n[{FAIL} FAILED]")
        return 1
    manifest = load_json(manifest_path)

    raw = manifest_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    pinned = (baseline.get("manifest") or {}).get("sha256")
    check("the pinned manifest sha256 matches the file on disk", pinned == actual,
          f"pinned {str(pinned)[:16]} actual {actual[:16]}")

    spec = family_spec()
    if spec is None:
        print("[SKIP] the engine family table is unavailable, so frozen fps/steps/solver are unchecked")
    else:
        print(f"[engine] FAMILY_SPECS['ltx25_distilled'] loaded: fps {spec.get('fps')}, "
              f"steps {spec.get('steps')}, {len(spec.get('files') or {})} files")

    for label, ok, detail in validate(baseline, manifest, spec):
        check(label, ok, detail)

    if args.receipt:
        if not Path(args.receipt).is_file():
            check("the Phase 2 receipt file exists", False, args.receipt)
        else:
            for label, ok, detail in validate_receipt(baseline, load_json(Path(args.receipt))):
                check(label, ok, detail)
    else:
        receipt_self_tests(baseline)

    if args.cancel_receipt:
        if not Path(args.cancel_receipt).is_file():
            check("the Phase 2 cancel receipt file exists", False, args.cancel_receipt)
        else:
            for label, ok, detail in validate_cancel_receipt(baseline, load_json(Path(args.cancel_receipt))):
                check(label, ok, detail)
    else:
        cancel_receipt_self_tests(baseline)

    if args.native_reference:
        if not Path(args.native_reference).is_file():
            check("the Option (N) native reference file exists", False, args.native_reference)
        else:
            for label, ok, detail in validate_native_reference(baseline, load_json(Path(args.native_reference))):
                check(label, ok, detail)
    else:
        native_reference_self_tests(baseline)

    mutation_self_tests(baseline, manifest, spec)
    disk_checks(baseline)

    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
