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

    python tools/ops/probe_phase2_gate.py
"""
from __future__ import annotations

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

    mutation_self_tests(baseline, manifest, spec)
    disk_checks(baseline)

    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
