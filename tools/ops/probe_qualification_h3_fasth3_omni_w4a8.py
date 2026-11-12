"""Z-687/Z-730: the h3_fasth3_omni_w4a8 x w4a8 x hybrid x windows+gfx1100 cell, judged from the receipts it cites.

Why this exists. The cell's route entry and its claim file both read `build_verified`, and the receipts that prove the
model actually ran on this card sat in a scratch tree where nothing in git named them. `backend/app/engine/ipc/routing.py`
fixes the ladder - build_verified, operator_verified, graph_verified, e2e_verified, memory_verified,
performance_qualified, production_enabled - and docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 2.3 says what each
rung means, so a promotion has to name a rung and be held to it. This file holds the e2e rung to the three native jobs:
a fixed-seed output completed on the gates the receipts themselves carry.

What it checks (CPU only: no card, no lease, no core, no process; and since Z-730 the tree's own judge is the rung's last
word, so it is read from this tree and its verdict is check I):
  A  the claim: schema, family against its own file name, backend, cell, a state on the ladder, not below the floor.
  B  the route entry: present for the family and cell, hybrid, every hybrid_component in the pre- or post-stage group,
     the h3_staged kind, and a `qualification` reading exactly the claim's state.
  C  the receipts: every cited path exists and parses, there are at least three of them (one run is not a cell), and
     each carries the blocks the checks below read.
  D  the run itself: verdict PASS with no failing check, the family and the all-core split (native execution mode, the
     native engine, transformer, text encoder and both VAEs native, veda_predictor not_used), the core's own text stage
     (staged_text.source and staging.text_stage core_qwen3vl, no text_hidden_states), no worker (no worker_ready event,
     no encode time in the prestage), the core's decode, a clip on disk with the frames it reports, and the gateway
     serving it (GET 200, Range 206).
  E  the memory bar: on every receipt the 20,876 MB cap, the peak dedicated and the core's own peak under it, judged
     shared spill exactly 0.0 MB under pinned accounting, at least 40 samples, and memory profile 4.
  F  the frozen workload and the cancel discipline: 832x480, 22 frames, 8 steps, seed 1234, VSA attention, the 8-step
     pdd scheduler the manifest names; and because this family's session ran c1 only, no receipt may claim a cancel and
     the claim has to say so in words rather than leave the gap silent.
  G  the manifest: the transformer quantisation the family is named for, the four companion quantisations, VSA as the
     only attention mode, `none` cache, five components with structural digests, and the transformer file and its byte
     size equal to what every receipt reports it ran.
  H  reproducibility and the absence of an invented bar: the three receipts must agree on the whole workload identity
     (same transformer bytes, size, frames, steps, seed), and the frozen baseline file may be absent - the soak plan
     carries this cell as a proposed row - but if it is absent the claim may not name it, and if it is present its
     manifest pin must equal the file in the tree and its frozen block must equal the receipts' workload.
  I  the judge, read from this tree (tools/ops/native_receipt_judge.py), must rule CORE MODELS, GATEWAY STAGED on every
     cited receipt with no reason attached. That is the memory rung's own test - the gateway staged the text and the tape
     and every neural network ran in the core - and it is what Z-730's C2(d) widening is for.

Then six mutants (temp copies only; the tree is never edited), each of which must be caught:
  M01 the state set to an off-ladder name ("qualified")        -> A
  M02 the route promoted past the claim                        -> B
  M03 one cited receipt deleted                               -> C
  M04 a receipt's judged spill raised to 12.5 MB              -> E
  M05 a receipt's poststage.produced_media raised to True     -> I (the judge refuses a core decode that says it made the clip)
  M06 a receipt's staging given text_hidden_states            -> I (the worker text encoder's own output is refused)

On the judge, plainly: at 47a7bd0b (the Z-712 C2(d) all-core rule) it read NOT NATIVE on these receipts for two shape
reasons - `result.staging contains disallowed key(s)` for the gateway's own metadata (dir, prompt, family, seed,
geometry, noise_tape, decode_stage, attention_mode, attention_requested, encoder_checkpoint) and
`result.poststage.produced_media is None`. Every key the rule was written to test was present (text_stage, tokens,
token_ids_sha256, text_cache) and no worker started, and the int8 family's own Z-253 receipts carry the same shape, so
the rule refused the tree's accepted evidence rather than a job. Z-730 widened the allowlist to those envelope keys and
admitted an absent produced_media (the core writes the clip itself and does not always stamp the field), while keeping
text_hidden_states and every key the gateway did not write refused. The judge now rules CORE MODELS, GATEWAY STAGED on
all three, and I is the check that holds it there.

    python tools/ops/probe_qualification_h3_fasth3_omni_w4a8.py                 checks, then the mutants
    python tools/ops/probe_qualification_h3_fasth3_omni_w4a8.py --selftest      the same, named explicitly
    python tools/ops/probe_qualification_h3_fasth3_omni_w4a8.py --no-mutants
    python tools/ops/probe_qualification_h3_fasth3_omni_w4a8.py --state memory_verified   exit 0 only at that rung
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "h3_fasth3_omni_w4a8"
CLAIM = ROOT / "native" / "qualification" / f"{FAMILY}_hip_windows_gfx1100.json"
ROUTES = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
MANIFEST = ROOT / "native" / "manifests" / f"{FAMILY}.json"
BASELINE = ROOT / "tools" / "baselines" / f"{FAMILY}_short.json"

CAP_MB = 20876.0
SHARED_LIMIT_MB = 0.0
CANCEL_LAW_S = 0.250
CELL = "windows+gfx1100"
STATE = "memory_verified"
MIN_SAMPLES = 40
MIN_RECEIPTS = 3
JUDGE = ROOT / "tools" / "ops" / "native_receipt_judge.py"
JUDGE_VERDICT = "CORE MODELS, GATEWAY STAGED"
TRANSFORMER_FILE = "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors"
TRANSFORMER_BYTES = 14641727808
FROZEN = {"width": 832, "height": 480, "frames": 22, "steps": 8, "seed": 1234,
          "attention": "vsa", "memory_profile": 4}
LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled")
PRESTAGE = ("text_encoder",)
POSTSTAGE = ("video_vae", "audio_vae")
NATIVE_COMPONENTS = ("transformer", "text_encoder", "video_vae", "audio_vae")
QUANT = {"transformer": "w4a8", "text_encoder": "nvfp4_awq", "video_vae": "int8_convrot",
         "audio_vae": "fp32", "latent_upscaler": "bf16"}


def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def receipt_shape(receipt: dict) -> list[str]:
    problems = []
    for block in ("result", "vram", "request"):
        if not isinstance(receipt.get(block), dict):
            problems.append(f"no {block} block")
    if not isinstance(receipt.get("checks"), list):
        problems.append("no checks list")
    return problems


def run_ok(name: str, receipt: dict) -> list[str]:
    problems: list[str] = []
    verdict = receipt.get("verdict")
    if isinstance(verdict, str) and verdict != "PASS":
        problems.append(f"verdict {verdict!r}")
    if isinstance(verdict, dict):
        if verdict.get("latents_finite") is False:
            problems.append("latents_finite is False")
        for flag in ("latents_byte_identical", "audio_byte_identical"):
            if flag in verdict and verdict[flag] is not True:
                problems.append(f"{flag} is {verdict[flag]!r}")
    for check in receipt.get("checks") or []:
        if isinstance(check, dict) and check.get("ok") is False:
            problems.append(f"check not ok: {check.get('name') or check.get('check')}")

    res = receipt.get("result") or {}
    if res.get("family") != FAMILY:
        problems.append(f"result.family {res.get('family')!r}")
    if res.get("execution_mode") != "native":
        problems.append(f"result.execution_mode {res.get('execution_mode')!r}, not 'native'")
    if res.get("engine") != "zethus-core":
        problems.append(f"result.engine {res.get('engine')!r}, not 'zethus-core'")
    routes = res.get("component_routes") or {}
    for comp in NATIVE_COMPONENTS:
        if routes.get(comp) != "native":
            problems.append(f"component_routes[{comp!r}] {routes.get(comp)!r}, not 'native'")
    for comp, route in routes.items():
        text = str(route).lower()
        if "worker" in text or "python" in text:
            problems.append(f"component_routes[{comp!r}] is {route!r}: a worker ran")

    staged = res.get("staged_text") or {}
    if staged.get("source") != "core_qwen3vl":
        problems.append(f"staged_text.source {staged.get('source')!r}, not 'core_qwen3vl'")
    staging = res.get("staging") or {}
    if staging.get("text_stage") != "core_qwen3vl":
        problems.append(f"staging.text_stage {staging.get('text_stage')!r}, not 'core_qwen3vl'")
    if "text_hidden_states" in staging:
        problems.append("staging carries text_hidden_states (a worker text encoder)")
    if not staging.get("token_ids_sha256"):
        problems.append("staging carries no token_ids_sha256")

    counts = receipt.get("event_counts") or {}
    if counts.get("worker_ready"):
        problems.append(f"event_counts.worker_ready {counts['worker_ready']}: a worker started")
    pre = res.get("prestage_breakdown") or {}
    for field in ("encode_ms", "encoder_load_ms"):
        value = pre.get(field)
        if num(value) and value > 0:
            problems.append(f"prestage_breakdown.{field} {value}: the worker encoded the text")

    post = res.get("poststage") or {}
    if post.get("source") != "core":
        problems.append(f"poststage.source {post.get('source')!r}, not 'core'")
    if not num(post.get("frames_decoded")) or post["frames_decoded"] <= 0:
        problems.append(f"poststage.frames_decoded {post.get('frames_decoded')!r}")

    if res.get("transformer_file") != TRANSFORMER_FILE:
        problems.append(f"transformer_file {res.get('transformer_file')!r}")
    if res.get("transformer_bytes") != TRANSFORMER_BYTES:
        problems.append(f"transformer_bytes {res.get('transformer_bytes')!r}, not {TRANSFORMER_BYTES}")

    media = receipt.get("media") or {}
    video = media.get("video") or {}
    if video.get("codec") != "h264":
        problems.append(f"media.video.codec {video.get('codec')!r}, not 'h264'")
    if media.get("decode_errors"):
        problems.append(f"media.decode_errors {media['decode_errors']!r}")
    if not num(media.get("frames_decoded")) or media["frames_decoded"] != res.get("frames"):
        problems.append(f"media decoded {media.get('frames_decoded')!r} frames, result reports {res.get('frames')!r}")
    http = (receipt.get("http") or {}).get("gateway") or {}
    if http.get("get") != 200:
        problems.append(f"gateway GET {http.get('get')!r}")
    if http.get("range") != 206:
        problems.append(f"gateway Range {http.get('range')!r}")
    return problems


def memory_ok(name: str, receipt: dict) -> list[str]:
    vram = receipt.get("vram") or {}
    problems: list[str] = []
    cap, peak, spill = vram.get("cap_mb"), vram.get("peak_dedicated_mb"), vram.get("peak_shared_spill_mb")
    if cap != CAP_MB:
        problems.append(f"cap_mb {cap!r}, not {CAP_MB}")
    if not num(peak) or peak > CAP_MB:
        problems.append(f"peak_dedicated_mb {peak!r} over the {CAP_MB} MB cap")
    if spill != SHARED_LIMIT_MB:
        problems.append(f"judged shared spill {spill!r} MB, not {SHARED_LIMIT_MB}")
    if vram.get("shared_accounting") != "pinned":
        problems.append(f"shared_accounting {vram.get('shared_accounting')!r}, not 'pinned'")
    samples = vram.get("samples")
    if not isinstance(samples, int) or samples < MIN_SAMPLES:
        problems.append(f"{samples!r} vram samples, fewer than the {MIN_SAMPLES} this cell's readings need")
    core = receipt.get("core_vram") or {}
    core_peak = core.get("peak_dedicated_mb")
    if num(core_peak) and core_peak > CAP_MB:
        problems.append(f"the core's own peak {core_peak} MB is over the {CAP_MB} MB cap")
    profile = (receipt.get("result") or {}).get("memory_profile")
    if profile != FROZEN["memory_profile"]:
        problems.append(f"memory_profile {profile!r}, not {FROZEN['memory_profile']}")
    return problems


def workload_ok(name: str, receipt: dict) -> list[str]:
    req = receipt.get("request") or {}
    res = receipt.get("result") or {}
    problems: list[str] = []
    if req.get("frames") != FROZEN["frames"]:
        problems.append(f"request.frames {req.get('frames')!r}, not {FROZEN['frames']}")
    if req.get("steps") != FROZEN["steps"]:
        problems.append(f"request.steps {req.get('steps')!r}, not {FROZEN['steps']}")
    if req.get("seed") != FROZEN["seed"]:
        problems.append(f"request.seed {req.get('seed')!r}, not {FROZEN['seed']}")
    if req.get("resolution") != f"{FROZEN['width']}x{FROZEN['height']}":
        problems.append(f"request.resolution {req.get('resolution')!r}")
    for field in ("width", "height"):
        if res.get(field) != FROZEN[field]:
            problems.append(f"result.{field} {res.get(field)!r}, not {FROZEN[field]}")
    attention = (res.get("attention") or {}).get("ran")
    if attention != FROZEN["attention"]:
        problems.append(f"attention.ran {attention!r}, not {FROZEN['attention']!r}")
    if res.get("workload") != "pdd_shifted_flow_8_steps_euler":
        problems.append(f"result.workload {res.get('workload')!r}, not the 8-step pdd scheduler")
    if res.get("pdd_plans") != FROZEN["steps"]:
        problems.append(f"result.pdd_plans {res.get('pdd_plans')!r}, not {FROZEN['steps']}")
    return problems


def judge_gate(receipts: dict[str, dict]) -> list[str]:
    """I: the tree's own judge, read from this tree, has to grant the rung on every receipt it is given."""
    if not JUDGE.is_file():
        return [f"I the judge {JUDGE.relative_to(ROOT)} is not in the tree"]
    spec = importlib.util.spec_from_file_location("_zethus_native_receipt_judge", JUDGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    problems: list[str] = []
    for name, receipt in receipts.items():
        out = module.judge_receipt(receipt, expect_family=FAMILY, expect_transformer_file=TRANSFORMER_FILE,
                                   expect_transformer_bytes=TRANSFORMER_BYTES)
        if out.get("verdict") != JUDGE_VERDICT:
            problems.append(f"I {name}: the judge reads {out.get('verdict')!r}, not {JUDGE_VERDICT!r} "
                            f"({'; '.join(out.get('reasons') or [])[:300]})")
        elif out.get("reasons"):
            problems.append(f"I {name}: the judge grants the rung with reasons attached: {out['reasons'][:3]}")
    return problems


def validate(claim: dict, routes: dict, manifest: dict, claim_path: Path, receipts: dict[str, dict],
             missing: list[str], baseline: dict | None, manifest_sha: str) -> list[str]:
    problems: list[str] = []
    note = str(claim.get("note") or "")

    # A - the claim
    if claim.get("schema") != "zethus.qualification/1":
        problems.append(f"A schema {claim.get('schema')!r}")
    stem = claim_path.stem
    # this cell's file is named for the family and its cell (<family>_hip_windows_gfx1100.json), where the per-family
    # claims are native/qualification/<family>.json: either way the family has to name the file it lives in
    family = str(claim.get("family") or "")
    if not family or not (stem == family or stem.startswith(family + "_")):
        problems.append(f"A family {claim.get('family')!r} but the file is {claim_path.name}")
    if claim.get("family") != FAMILY:
        problems.append(f"A family {claim.get('family')!r}, not {FAMILY!r}")
    if claim.get("backend") not in ("hip", "rocm"):
        problems.append(f"A backend {claim.get('backend')!r}")
    if claim.get("cell") != CELL:
        problems.append(f"A cell {claim.get('cell')!r}, not {CELL!r}")
    state = claim.get("state")
    if rank(state) < 0:
        problems.append(f"A state {state!r} is not on the ladder ({', '.join(LADDER)})")
    minimum = routes.get("minimum_qualification")
    if rank(state) >= 0 and rank(minimum) >= 0 and rank(state) < rank(minimum):
        problems.append(f"A state {state!r} is below the table's minimum {minimum!r}")

    # B - the route entry
    entry = next((r for r in routes.get("routes") or []
                  if isinstance(r, dict) and r.get("family") == FAMILY and r.get("capability_cell") == CELL), None)
    if entry is None:
        problems.append(f"B no route entry for {FAMILY} on {CELL}")
    else:
        if entry.get("mode") != "hybrid":
            problems.append(f"B mode {entry.get('mode')!r}, not 'hybrid'")
        comps = entry.get("hybrid_components")
        if not isinstance(comps, list) or not comps:
            problems.append("B no hybrid_components")
        else:
            outside = [c for c in comps if c not in PRESTAGE + POSTSTAGE]
            if outside:
                problems.append(f"B hybrid_component(s) in neither stage group: {outside}")
        if (entry.get("accepts") or {}).get("kind") != "h3_staged":
            problems.append(f"B accepts.kind {(entry.get('accepts') or {}).get('kind')!r}, not 'h3_staged'")
        if entry.get("qualification") != state:
            problems.append(f"B route reads {entry.get('qualification')!r} while the claim reads {state!r}")

    # C - receipts present, enough of them, and shaped
    if missing:
        problems.append("C missing receipt(s): " + ", ".join(missing))
    if len(receipts) < MIN_RECEIPTS:
        problems.append(f"C {len(receipts)} receipt(s) parsed, fewer than the {MIN_RECEIPTS} a cell needs")
    for name, receipt in receipts.items():
        for problem in receipt_shape(receipt):
            problems.append(f"C {name}: {problem}")

    # D, E and F
    for name, receipt in receipts.items():
        for problem in run_ok(name, receipt):
            problems.append(f"D {name}: {problem}")
        for problem in memory_ok(name, receipt):
            problems.append(f"E {name}: {problem}")
        for problem in workload_ok(name, receipt):
            problems.append(f"F {name}: {problem}")

    # I - the tree's judge grants the rung (guarded on the count so a missing receipt reads as C, not as a judge failure)
    if len(receipts) >= MIN_RECEIPTS:
        problems.extend(judge_gate(receipts))

    cancel_seen = False
    for name, receipt in receipts.items():
        cancel = receipt.get("cancel")
        if not isinstance(cancel, dict):
            continue
        cancel_seen = True
        lag = cancel.get("seconds_to_terminal_event")
        if num(lag) and lag > CANCEL_LAW_S:
            problems.append(f"F {name}: cancel unwind {lag} s over the {CANCEL_LAW_S} s law")
        if cancel.get("lag_source") not in (None, "ws_event"):
            problems.append(f"F {name}: lag_source {cancel.get('lag_source')!r}, not 'ws_event'")
    if not cancel_seen and "cancel" not in note.lower():
        problems.append("F no receipt carries a cancel and the claim does not say so: the gap has to be named")

    # G - the manifest and the file every receipt says it ran
    if manifest.get("family") != FAMILY:
        problems.append(f"G manifest family {manifest.get('family')!r}")
    quant = manifest.get("quant") or {}
    for comp, want in QUANT.items():
        if quant.get(comp) != want:
            problems.append(f"G quant[{comp!r}] {quant.get(comp)!r}, not {want!r}")
    if manifest.get("attention_modes") != ["vsa"]:
        problems.append(f"G attention_modes {manifest.get('attention_modes')!r}, not ['vsa']")
    if manifest.get("cache_modes") != ["none"]:
        problems.append(f"G cache_modes {manifest.get('cache_modes')!r}, not ['none']")
    components = manifest.get("components") or []
    if len(components) != 5:
        problems.append(f"G {len(components)} manifest component(s), not 5")
    undigested = [c.get("id") for c in components
                  if not c.get("tensor_table_sha256") or not c.get("binding_table_sha256")]
    if undigested:
        problems.append(f"G component(s) without structural digests: {undigested}")
    transformer = next((c for c in components if c.get("id") == "transformer"), None)
    if transformer is None:
        problems.append("G the manifest names no transformer component")
    else:
        if transformer.get("path") != TRANSFORMER_FILE:
            problems.append(f"G manifest transformer path {transformer.get('path')!r}")
        if transformer.get("file_size") != TRANSFORMER_BYTES:
            problems.append(f"G manifest transformer file_size {transformer.get('file_size')!r}")

    # H - reproducibility, and no bar that is not there
    identities = set()
    for receipt in receipts.values():
        res = receipt.get("result") or {}
        req = receipt.get("request") or {}
        identities.add((res.get("transformer_file"), res.get("transformer_bytes"), req.get("frames"),
                        req.get("steps"), req.get("seed"), req.get("resolution")))
    if len(identities) > 1:
        problems.append(f"H the receipts do not share one workload: {sorted(map(str, identities))}")
    if baseline is None:
        if BASELINE.name in note:
            problems.append(f"H the claim names {BASELINE.name} but no such baseline file exists")
    else:
        if baseline.get("family") != FAMILY:
            problems.append(f"H baseline family {baseline.get('family')!r}")
        pin = baseline.get("manifest") or {}
        if pin.get("sha256") != manifest_sha:
            problems.append(f"H the baseline pins manifest sha256 {pin.get('sha256')!r}, the tree hashes to {manifest_sha!r}")
        frozen = baseline.get("frozen") or {}
        for field, want in FROZEN.items():
            if frozen.get(field) != want:
                problems.append(f"H baseline frozen.{field} {frozen.get(field)!r}, not {want!r}")
        tol = baseline.get("tolerances") or {}
        ceiling = (tol.get("memory") or {}).get("vram_dedicated_peak_mb_max")
        if not num(ceiling) or ceiling < CAP_MB:
            problems.append(f"H baseline dedicated ceiling {ceiling!r} is tighter than the runtime cap {CAP_MB}")
        if (tol.get("cancel") or {}).get("cancel_latency_ms_max") != 250:
            problems.append(f"H baseline cancel tolerance {(tol.get('cancel') or {}).get('cancel_latency_ms_max')!r}, not 250 ms")
    return problems


def read_tree():
    claim = load(CLAIM)
    routes = load(ROUTES)
    manifest = load(MANIFEST)
    baseline = load(BASELINE) if BASELINE.is_file() else None
    receipts: dict[str, dict] = {}
    missing: list[str] = []
    for rel in claim.get("receipts") or []:
        path = ROOT / rel
        if not path.is_file():
            missing.append(rel)
            continue
        try:
            receipts[Path(rel).name] = load(path)
        except ValueError as exc:
            missing.append(f"{rel} (unparseable: {exc})")
    return claim, routes, manifest, receipts, missing, baseline, sha256(MANIFEST)


def run_mutants(claim, routes, manifest, receipts, missing, baseline, manifest_sha):
    out: list[tuple[str, bool, str]] = []

    def caught(name: str, claim_edit=None, routes_edit=None, receipts_edit=None) -> None:
        c, r = json.loads(json.dumps(claim)), json.loads(json.dumps(routes))
        rr, miss = dict(receipts), list(missing)
        if claim_edit:
            claim_edit(c)
        if routes_edit:
            routes_edit(r)
        if receipts_edit:
            rr, miss = receipts_edit(rr, miss)
        problems = validate(c, r, manifest, CLAIM, rr, miss, baseline, manifest_sha)
        out.append((name, bool(problems), problems[0] if problems else "no check went red"))

    caught("M01 the state set to an off-ladder name ('qualified')",
           claim_edit=lambda c: c.__setitem__("state", "qualified"))
    caught("M02 the route promoted past the claim",
           routes_edit=lambda r: [e.__setitem__("qualification", "performance_qualified")
                                  for e in r.get("routes") or [] if e.get("family") == FAMILY],
           claim_edit=lambda c: c.__setitem__("state", STATE))
    caught("M03 one cited receipt deleted",
           receipts_edit=lambda rr, mm: (dict(list(rr.items())[1:]), mm + ["outputs/receipts/20261110-054801_W4A8-1_pass.json"]))

    def spill(rr, mm):
        edited = {}
        for name, receipt in rr.items():
            copy = json.loads(json.dumps(receipt))
            if isinstance(copy.get("vram"), dict):
                copy["vram"]["peak_shared_spill_mb"] = 12.5
            edited[name] = copy
        return edited, mm
    caught("M04 a receipt's judged spill raised to 12.5 MB", receipts_edit=spill)

    def produced_media(rr, mm):
        edited = {}
        for name, receipt in rr.items():
            copy = json.loads(json.dumps(receipt))
            copy.setdefault("result", {}).setdefault("poststage", {})["produced_media"] = True
            edited[name] = copy
        return edited, mm
    caught("M05 a receipt's poststage.produced_media raised to True", receipts_edit=produced_media)

    def hidden_states(rr, mm):
        edited = {}
        for name, receipt in rr.items():
            copy = json.loads(json.dumps(receipt))
            copy.setdefault("result", {}).setdefault("staging", {})["text_hidden_states"] = "ckpts/hidden.pt"
            edited[name] = copy
        return edited, mm
    caught("M06 a receipt's staging given text_hidden_states", receipts_edit=hidden_states)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Z-687: judge the h3_fasth3_omni_w4a8 cell against the receipts it cites.")
    ap.add_argument("--state", default=None, help="the rung the cell must read")
    ap.add_argument("--selftest", action="store_true", help="run the checks and the four claim mutants (the default)")
    ap.add_argument("--no-mutants", action="store_true", help="skip the four claim mutants")
    args = ap.parse_args(argv)

    claim, routes, manifest, receipts, missing, baseline, manifest_sha = read_tree()
    problems = validate(claim, routes, manifest, CLAIM, receipts, missing, baseline, manifest_sha)
    state = claim.get("state")
    route_state = next((r.get("qualification") for r in routes.get("routes") or []
                        if isinstance(r, dict) and r.get("family") == FAMILY), None)
    print(f"claim: {CLAIM.relative_to(ROOT)}  state {state!r} (ladder rank {rank(state)} of {len(LADDER) - 1})")
    print(f"route: {FAMILY} on {CELL} -> {route_state!r}")
    print(f"receipts: {len(receipts)} parsed, {len(missing)} missing/unparseable")
    print(f"baseline: {BASELINE.name if baseline is not None else 'absent (a proposed row in the soak plan)'}")
    print(f"manifest sha256: {manifest_sha}")
    for problem in problems:
        print(f"  [FAIL] {problem}")
    print(f"checks A-I: {'PASS' if not problems else 'RED'} ({len(problems)} problem(s))")
    if args.state is not None and state != args.state:
        print(f"  [FAIL] the cell reads {state!r}, not the {args.state!r} the caller requires")
        problems = problems + ["state"]

    mutants = [] if args.no_mutants else run_mutants(claim, routes, manifest, receipts, missing, baseline, manifest_sha)
    failed = bool(problems) + sum(1 for _n, ok, _d in mutants if not ok)
    print()
    for name, ok, detail in mutants:
        print(f"  [{'CAUGHT' if ok else 'SURVIVED'}] {name}: {detail}")
    if mutants:
        caught = sum(1 for _n, ok, _d in mutants if ok)
        print(f"mutants: {len(mutants)}, caught: {caught}, survived: {len(mutants) - caught}")
    print(f"Z-730 qualification self-test: {'GREEN' if not failed else 'RED'} "
          f"({len(problems)} problem(s), {sum(1 for _n, ok, _d in mutants if not ok)} surviving mutant(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
