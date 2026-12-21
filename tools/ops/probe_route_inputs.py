"""CPU probe (hygiene only, no GPU, no torch): a native route makes a request carrying an input the core would refuse NOT RUNNABLE,
with the reason naming it (the dispatch fails the job; nothing runs on a Python worker any more), and leaves every request the route
does take untouched (Z-411).

W2 found the default distilled route failing an image-to-video job AFTER routing: the core answered
"conditioning inputs (images, guides, mask) are not defined by this route" once the text pre-stage had been paid.

  A  `job_inputs` reads the request where `ZethusCoreClient._generate_spec` reads it: for every Studio request field,
     the field is "carried" exactly when the spec the core would be sent carries it
  B  the core's own refusals are read from native/core/src/ipc_engine.cpp (validate_two_stage_job and validate_h3_job):
     which conditioning inputs each route refuses, in which order it checks them, and the strings it answers with
  C  every shipped route entry against every request field and value: the gateway's decision equals what the core
     would do (granted where the core takes it, legacy-with-reason naming the input where it would refuse), for all four
     entries; a request with nothing the route refuses is decided exactly as before
  D  the first refused input named is the first the core would name (cfg before the first frame on the two-stage
     route, the mask before cfg on the H3 route)
  E  an entry that declares nothing takes no input; a call with no inputs is granted as before
  F  mutants: the gate removed, the H3 first frame refused, the distilled adapters refused, and the order swapped each
     turn C or D red
  G  the silent-drop check (QA landing order, section 1.5) for teacache: the core decodes it and no path reads it, so a native or
     hybrid decision with teacache on routes to legacy with a reason saying the core would DROP it; teacache off is
     decided exactly as before; an input the core checks first still names first; removing it from job_inputs or the
     order turns G red

    python tools/ops/probe_route_inputs.py
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_ROUTES", None)

from app.engine.ipc import native_client, routing           # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

HW = {"backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}
failures = 0
B64 = base64.b64encode(b"\x89PNG-probe").decode()


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# ---------------------------------------------------------------------------------------------------------------
# The request fields, as the Studio sends them (native_client._generate_spec reads exactly these)
# ---------------------------------------------------------------------------------------------------------------
FIELD_CASES = [
    # (input name, label, job fragment, the spec key the core is sent)
    ("image_start", "image_b64", {"image_b64": B64}, "image_start"),
    ("image_start", "image_path", {"image_path": "/store/first.png"}, "image_start"),
    ("image_end", "image_end_b64", {"image_end_b64": B64}, "image_end"),
    ("image_end", "image_end_path", {"image_end_path": "/store/last.png"}, "image_end"),
    ("mask", "mask_png", {"mask_png": B64}, "mask"),
    ("base_image", "base_image_url data", {"base_image_url": "data:image/png;base64," + B64}, "base_image"),
    ("base_image", "base_image_url path", {"base_image_url": "/outputs/x.png"}, "base_image"),
    ("guide_frames", "guide_frames", {"guide_frames": [B64]}, "guide_frames"),
]
VALUE_CASES = [
    ("cfg", "cfg 3.5", {"cfg": 3.5}), ("cfg", "cfg 1.0", {"cfg": 1.0}), ("cfg", "cfg 0", {"cfg": 0}),
    ("denoising_strength", "denoising 0.5", {"denoising_strength": 0.5}),
    ("denoising_strength", "denoising 1.0", {"denoising_strength": 1.0}),
    ("denoising_strength", "denoising 0", {"denoising_strength": 0.0}),
    ("camera_motion", "camera pan_left", {"camera_motion": "pan_left"}),
    ("camera_motion", "camera static", {"camera_motion": "static"}),
    ("camera_motion", "camera ' Static '", {"camera_motion": " Static "}),
    ("camera_motion", "camera empty", {"camera_motion": ""}),
    ("format", "format webm", {"format": "webm"}), ("format", "format mp4", {"format": "mp4"}),
    ("format", "format h264", {"format": "h264"}), ("format", "format empty", {"format": ""}),
]
LORA_CASE = ("loras", "loras", {"loras": [{"id": "style", "weight": 0.8}]})

# -- A ---------------------------------------------------------------------------------------------------------
carried_ok = True
detail = []
for name, label, fragment, spec_key in FIELD_CASES:
    spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "m", **fragment})
    inputs = routing.job_inputs({"model_id": "m", **fragment})
    if bool(inputs[name]) != (spec_key in spec):
        carried_ok = False
        detail.append(f"{label}: inputs {inputs[name]} spec {spec_key in spec}")
none_spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "m"})
none_inputs = routing.job_inputs({"model_id": "m"})
carried_ok = carried_ok and not any(none_inputs[n] for n in ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras"))
carried_ok = carried_ok and not any(k in none_spec for k in ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras"))
spec_values = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "m", "cfg": 3.5, "denoising_strength": 0.5,
                                                                    "camera_motion": "pan_left", "format": "webm"})
vals = routing.job_inputs({"cfg": 3.5, "denoising_strength": 0.5, "camera_motion": "pan_left", "format": "webm"})
carried_ok = carried_ok and (vals["cfg"], vals["denoising_strength"], vals["camera_motion"], vals["format"]) == (
    spec_values["cfg"], spec_values["denoising_strength"], spec_values["camera_motion"], spec_values["format"])
carried_ok = carried_ok and routing.job_inputs({"model_id": "m"})["format"] == none_spec["format"] == "h264"
for flag in (True, False):
    on_spec = native_client.ZethusCoreClient._generate_spec(None, {"model_id": "m", "teacache": flag})
    on_inputs = routing.job_inputs({"model_id": "m", "teacache": flag})
    carried_ok = carried_ok and on_inputs["teacache"] == bool(on_spec["teacache"]) == flag
carried_ok = carried_ok and routing.job_inputs({"model_id": "m"})["teacache"] is False
check(carried_ok, "A: job_inputs agrees with the spec the core is sent, field by field (and a bare job carries nothing)", "; ".join(detail))
check(routing.job_inputs(None) is None, "A: no job, no inputs")

# -- B ---------------------------------------------------------------------------------------------------------
source = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8", errors="replace")
two = source[source.index("std::string validate_two_stage_job"):source.index("std::string validate_h3_job")]
h3 = source[source.index("std::string validate_h3_job"):source.index("std::string JobEngine::validate")]


def refused_set(region: str) -> set[str]:
    """The conditioning inputs a validator refuses in the one condition that names them (not the staged-latent pairs)."""
    for match in re.finditer(r"if \(([^{]*?)\) \{\s*return[^;]*?not defined by this route", region, re.S):
        cond = match.group(1)
        if "spec.mask" in cond:
            names = {"image_start": "spec.image_start", "image_end": "spec.image_end", "mask": "spec.mask",
                     "guide_frames": "spec.guide_frames", "loras": "spec.loras"}
            return {n for n, token in names.items() if token in cond}
    return set()


core_refuses = {"two_stage": refused_set(two), "h3_staged": refused_set(h3)}
check(core_refuses["two_stage"] == {"image_start", "image_end", "mask", "guide_frames", "loras"}
      and core_refuses["h3_staged"] == {"mask", "guide_frames", "loras"},
      "B: the core refuses the conditioning inputs this probe's tables assume (two-stage: frames, mask, guides, LoRAs; H3: mask, guides, LoRAs)",
      str({k: sorted(v) for k, v in core_refuses.items()}))
check("takes_adapters" in two and "adapter_naming_known" in two and re.search(r'adapter_naming_known\(family\)', two) is not None,
      "B: the two-stage route takes LoRAs only for a family whose adapter naming is ported")
fam_src = (ROOT / "native" / "models" / "src" / "adapter_binding.cpp").read_text(encoding="utf-8", errors="replace")
check(('canonical_family(family) == "ltx25_distilled"' in fam_src or 'key == "ltx25_distilled"' in fam_src),
      "B: that family is ltx25_distilled and no other (so ltx25_uncensored refuses LoRAs)")
check("image_start && !staged_by_path(spec.first_frame_latent)" in h3 and "image_end && !staged_by_path(spec.end_frame_latent)" in h3,
      "B: the H3 route takes the first and last frame through their staged latents (a request frame is its own input there)")


def order_of(region: str, markers: dict[str, str]) -> list[str]:
    at = {name: region.index(token) for name, token in markers.items() if token in region}
    return [name for name, _ in sorted(at.items(), key=lambda item: item[1])]


MARK = {"negative": "spec.negative_text_hidden_states",                 # Z-665 (msg-512): the H3 validator's first check of the text
        "cfg": "spec.cfg != 0.0", "denoising_strength": "spec.denoising_strength != 0.0",
        "conditioning": "spec.mask ||", "camera_motion": "folded_move_id(spec.camera_motion)", "format": 'spec.format != "mp4"'}
two_order, h3_order = order_of(two, MARK), order_of(h3, MARK)


def collapse(order: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for name in order:
        if name in routing.GATEWAY_ONLY_INPUTS:
            continue                                            # the core has no marker for these (G pins them)
        name = "conditioning" if name in ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras") else name
        if name not in out:
            out.append(name)
    return out


check(collapse(routing.ROUTE_INPUT_ORDER["two_stage"]) == two_order and collapse(routing.ROUTE_INPUT_ORDER["h3_staged"]) == h3_order,
      "B: the gateway names the first refused input in the order each core validator checks them",
      f"two-stage {two_order}; H3 {h3_order}")
check(all(tuple(order[-4:]) == ("teacache", "step_cache", "continue_video", "continue_truncate") and set(order[:-4]).isdisjoint(routing.GATEWAY_ONLY_INPUTS)
          for order in routing.ROUTE_INPUT_ORDER.values()),
      "B: the gateway-only inputs (teacache, then step_cache, Z-642, then the two continuation inputs, Z-646) are checked last on both routes, after every input the core checks")
for fragment, region, where in [
    ("conditioning inputs (images, guides, mask) are not defined by this route", two, "two-stage"),
    ("conditioning inputs (images, guides, mask, LoRAs) are not defined by this route", two, "two-stage"),
    ("conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route", h3, "H3"),
    ("cfg must be 1.0 for the distilled route", two, "two-stage"), ("cfg must be 1.0 for this route", h3, "H3"),
    ("denoising_strength is not defined by the text-to-video route", two, "two-stage"),
    ("denoising_strength is not defined by this route", h3, "H3"),
    ("' is not defined by this route (only 'static'", two, "two-stage"), ("' is not defined by this route (only 'static'", h3, "H3"),
    ("the route produces mp4 (h264) only, not '", two, "two-stage"), ("the route produces mp4 (h264) only, not '", h3, "H3"),
]:
    check(fragment in region, f"B: the core's {where} string is in the source: {fragment[:62]}")

# -- C, D, E ---------------------------------------------------------------------------------------------------
shipped = json.loads((ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json").read_text(encoding="utf-8"))
work = Path(tempfile.mkdtemp(prefix="route_inputs_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None))


def manifest_with(routes: list[dict], name: str) -> str:
    doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": routes}
    path = work / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


SHIPPED_FOUR = ("ltx25_distilled", "ltx25_uncensored", "h3_fl2va", "h3_eros")
ENTRIES = []
for entry in shipped["routes"]:
    if entry.get("family") in SHIPPED_FOUR:
        copy = dict(entry)
        copy["qualification"] = "e2e_verified"                 # the uncensored entry waits on its promotion; the gate is judged on all four
        ENTRIES.append(copy)
PATH = manifest_with(ENTRIES, "four.json")
FAMILIES = [e["family"] for e in ENTRIES]
CAPS = {f"model.{f}": "e2e_verified" for f in FAMILIES}
KIND = {e["family"]: (e.get("accepts") or {}).get("kind") for e in ENTRIES}
ADAPTERS = {e["family"]: bool((e.get("accepts") or {}).get("adapters")) for e in ENTRIES}


def core_would_refuse(family: str, name: str, value) -> bool:
    """The core's verdict for one input, restated from the source (the probe's own oracle, not the gateway's table)."""
    kind = KIND[family] if KIND[family] in core_refuses else "two_stage"
    if name in ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras"):
        if not value:
            return False
        if name == "loras" and ADAPTERS[family]:
            return False
        if kind == "h3_staged" and name in ("image_start", "image_end"):
            return False
        return name in core_refuses[kind]
    if name == "cfg":
        return value is not None and value != 0 and abs(float(value) - 1.0) > 1e-9
    if name == "denoising_strength":
        # Z-838: two_stage and h3_staged admit partial denoising_strength [0.0, 1.0]
        return value is not None and (float(value) < 0.0 or float(value) > 1.0)
    if name == "camera_motion":
        if kind in ("h3_staged", "h3_direct"):
            return False
        return value.strip().lower() not in ("", "static")
    if name == "format":
        return (value or "h264") not in ("mp4", "h264")
    return False


def decide(family: str, job: dict | None, path: str = PATH):
    return routing.route_for(family, family, hardware=HW, core_capabilities=CAPS, manifest_path=path,
                             inputs=None if job is None else routing.job_inputs(job))


def matrix(label: str) -> list[str]:
    bad: list[str] = []
    for family in FAMILIES:
        base = decide(family, {})
        if base.mode not in ("hybrid", "native"):
            bad.append(f"{family}: a bare request is {base.mode}: {base.reason[:80]}")
        for name, case, fragment, _ in FIELD_CASES:
            got = decide(family, fragment)
            want = core_would_refuse(family, name, True)
            if (got.mode == "legacy") != want:
                bad.append(f"{family} {case}: gateway {got.mode}, core refuses {want}")
            elif want and not (INPUT_LABEL(name) in got.reason and "the core would refuse it" in got.reason):
                bad.append(f"{family} {case}: reason does not name the input: {got.reason[:90]}")
            elif not want and got.mode in ("hybrid", "native") and got.reason != base.reason:
                bad.append(f"{family} {case}: an accepted input changed the decision's reason")
        for name, case, fragment in [*VALUE_CASES, LORA_CASE]:
            value = fragment[name] if name != "loras" else True
            if name == "denoising_strength" and fragment[name] is None:
                value = None
            got = decide(family, fragment)
            want = core_would_refuse(family, name, value)
            if (got.mode == "legacy") != want:
                bad.append(f"{family} {case}: gateway {got.mode}, core refuses {want}")
    return bad


def INPUT_LABEL(name: str) -> str:
    return {"image_start": "first frame", "image_end": "last frame", "mask": "mask", "base_image": "base image",
            "guide_frames": "guide frames"}[name]


bad = matrix("shipped")
check(not bad, f"C: all four shipped entries x {len(FIELD_CASES) + len(VALUE_CASES) + 1} request cases: the gateway decides as the core would",
      "; ".join(bad[:4]))
distilled_i2v = decide("ltx25_distilled", {"image_b64": B64})
check(distilled_i2v.mode == "legacy" and "first frame" in distilled_i2v.reason and "ltx25_distilled" in distilled_i2v.reason,
      "C: the W2 failure, an image-to-video job on the distilled route, now routes legacy with the reason", distilled_i2v.reason[:170])
check(decide("h3_fl2va", {"image_b64": B64, "image_end_b64": B64}).mode in ("hybrid", "native"),
      "C: an H3 job with a first and last frame keeps the native route (its staged keyframes)")
check(decide("h3_fl2va", {"camera_motion": "pan_left"}).mode in ("hybrid", "native"),
      "C: an H3 job with a camera move keeps the native route (prompt-folded move)")
check(decide("ltx25_distilled", {"loras": [{"id": "a", "weight": 1}]}).mode in ("hybrid", "native")
      and decide("ltx25_uncensored", {"loras": [{"id": "a", "weight": 1}]}).mode in ("hybrid", "native"),
      "C: LoRAs stay native on both LTX routes (6263580e4 ported uncensored binding; the pre-0162 expectation that it routes legacy is retired)")
plain = {"prompt": "p", "resolution": "832x512", "frames": 121, "cfg": 1.0, "denoising_strength": 1.0, "camera_motion": "static", "format": "h264"}
check(decide("ltx25_distilled", plain).mode in ("hybrid", "native") and decide("ltx25_distilled", plain).reason == decide("ltx25_distilled", None).reason,
      "C: a Studio text-to-video request (cfg 1.0, denoising 1.0, static camera, h264) is decided exactly as before")

both = {"image_b64": B64, "cfg": 3.5}
check("cfg" in decide("ltx25_distilled", both).reason and "first frame" not in decide("ltx25_distilled", both).reason,
      "D: with a cfg and a first frame, the two-stage route names the cfg (the core checks it first)", decide("ltx25_distilled", both).reason[:130])
both_h3 = {"mask_png": B64, "cfg": 3.5}
check("mask" in decide("h3_fl2va", both_h3).reason and "cfg" not in decide("h3_fl2va", both_h3).reason,
      "D: with a mask and a cfg, the H3 route names the mask (the core checks it first)", decide("h3_fl2va", both_h3).reason[:130])

bare_path = manifest_with([{"family": "ltx25_distilled", "capability_cell": "windows+gfx1100", "mode": "native",
                            "qualification": "e2e_verified", "reason": "no declaration"}], "bare.json")
check(decide("ltx25_distilled", {"image_b64": B64}, bare_path).mode == "legacy" and decide("ltx25_distilled", {}, bare_path).mode in ("hybrid", "native"),
      "E: an entry that declares nothing takes no input, and still takes a bare request")
check(decide("ltx25_distilled", None).mode in ("hybrid", "native"), "E: a call that passes no inputs (health, the catalogue) is granted as before")

# -- G silent-drop check: teacache (the core decodes it and no path reads it) ----------------------------------
core_hits = sorted({p.name for p in (ROOT / "native" / "core").rglob("*")
                    if p.suffix in (".cpp", ".hpp", ".h") and "teacache" in p.read_text(encoding="utf-8", errors="replace")})
check(core_hits == ["ipc_engine.cpp", "ipc_messages.cpp", "messages.hpp"],
      "G: the core's only teacache references are its wire encode and decode (no engine reads it): a new reader turns G red",
      str(core_hits))
g_bad: list[str] = []
for family in FAMILIES:
    base = decide(family, {})
    on = decide(family, {"teacache": True})
    off = decide(family, {"teacache": False})
    if on.mode != "legacy" or "a step cache (teacache)" not in on.reason or "would drop it without a trace" not in on.reason:
        g_bad.append(f"{family}: teacache on is {on.mode}: {on.reason[:90]}")
    if (off.mode, off.reason) != (base.mode, base.reason):
        g_bad.append(f"{family}: teacache off changed the decision")
check(not g_bad, "G: all four shipped entries: a teacache request routes legacy with a reason naming it and the core dropping it; "
      "teacache off is decided exactly as before", "; ".join(g_bad[:4]))
first_frame_first = decide("ltx25_distilled", {"image_b64": B64, "teacache": True}).reason
mask_first = decide("h3_fl2va", {"mask_png": B64, "teacache": True}).reason
check("first frame" in first_frame_first and "teacache" not in first_frame_first
      and "mask" in mask_first and "teacache" not in mask_first,
      "G: an input the core checks first still names first when teacache rides along (teacache is checked last)",
      f"{first_frame_first[:70]} | {mask_first[:70]}")

original_job_inputs = routing.job_inputs
routing.job_inputs = lambda job: None if job is None else {k: v for k, v in original_job_inputs(job).items() if k != "teacache"}
no_field = decide("ltx25_distilled", {"teacache": True}).mode
routing.job_inputs = original_job_inputs
check(no_field in ("hybrid", "native"), "G: MUTANT: job_inputs without teacache lets it reach the core as hybrid (G's teacache check goes red)")

saved_teacache_order = {k: v for k, v in routing.ROUTE_INPUT_ORDER.items()}
for kind in list(routing.ROUTE_INPUT_ORDER):
    routing.ROUTE_INPUT_ORDER[kind] = tuple(n for n in routing.ROUTE_INPUT_ORDER[kind] if n != "teacache")
no_order = decide("h3_fl2va", {"teacache": True}).mode
routing.ROUTE_INPUT_ORDER.update(saved_teacache_order)
check(no_order in ("hybrid", "native"), "G: MUTANT: teacache out of the refusal order lets it reach the core as hybrid (G goes red)")

# -- F mutants -------------------------------------------------------------------------------------------------
original_refused = routing._refused_input
routing._refused_input = lambda entry, inputs, first_frame=False, last_frame=False: None
gate_removed = matrix("gate removed")
routing._refused_input = original_refused
check(bool(gate_removed), "F: MUTANT: the gate removed, the matrix reads red", f"{len(gate_removed)} cases; first: {gate_removed[0][:80] if gate_removed else ''}")

saved_order = {k: v for k, v in routing.ROUTE_INPUT_ORDER.items()}
routing.ROUTE_INPUT_ORDER["h3_staged"] = ("cfg", "mask", "base_image", "guide_frames", "loras", "denoising_strength", "camera_motion", "format")
swapped = decide("h3_fl2va", both_h3).reason
routing.ROUTE_INPUT_ORDER.update(saved_order)
check("cfg" in swapped, "F: MUTANT: the H3 order swapped names the cfg first (D's check would go red)")

h3_as_two_stage = [dict(e, accepts={"kind": "two_stage", "adapters": False}) if e["family"] == "h3_fl2va" else e for e in ENTRIES]
over = decide("h3_fl2va", {"image_b64": B64}, manifest_with(h3_as_two_stage, "h3mut.json")).mode
check(over == "legacy", "F: MUTANT: an H3 entry declared as two-stage refuses the first frame its staged latent carries (C's check would go red)")

for entry in ENTRIES:
    if entry["family"] == "ltx25_distilled":
        entry["accepts"] = {"kind": "two_stage", "adapters": False}
mut_path = manifest_with(ENTRIES, "mut.json")
over_lora = decide("ltx25_distilled", {"loras": [{"id": "a", "weight": 1}]}, mut_path).mode
check(over_lora == "legacy", "F: MUTANT: the distilled entry declared without adapters refuses LoRAs the core takes (C's check would go red)")

# H (Z-665, msg-512): a styled negative. Every shipped style appends an avoidance clause, so a styled job on the H3 route carries
# a non-empty negative; the H3 validator refuses it (ipc_engine.cpp:541), so the gateway must make that job not runnable, naming it.
styled = decide("h3_fl2va", {"negative_prompt": "blurry, low quality, watermark"})
check(styled.mode == "legacy" and "negative conditioning" in (styled.reason or ""),
      "H: a styled negative on the H3 route is not runnable, naming the negative", f"{styled.mode}: {styled.reason}")
check(decide("h3_fl2va", {"negative_prompt": ""}).mode in ("hybrid", "native"), "H: an empty negative on the H3 route is decided as before (hybrid)")
check(decide("ltx25_distilled", {"negative_prompt": "blurry, low quality"}).mode in ("hybrid", "native"),
      "H: the two-stage validator refuses no negative, so the distilled route keeps a styled one (hybrid)")
saved_h3 = routing.ROUTE_INPUT_ORDER["h3_staged"]
routing.ROUTE_INPUT_ORDER["h3_staged"] = tuple(n for n in saved_h3 if n != "negative")
neg_over = decide("h3_fl2va", {"negative_prompt": "blurry, low quality"}).mode
routing.ROUTE_INPUT_ORDER["h3_staged"] = saved_h3
check(neg_over in ("hybrid", "native"), "H: MUTANT: the negative left out of the H3 order lets a styled negative reach the core (H goes red)")

# -- I the route record says whether it takes reference pictures ------------------------------------------------------------------
# The Studio's reference picker said every route sent the pictures to the Python worker. The record is the one thing the page can read, so
# it carries the answer the decision already uses: an entry that declares ``accepts.image_refs``, or a dit2d kind (there the pictures are
# the Krea conditioning pictures the core encodes itself). Published only when true, like ``first_frame`` and ``camera_motion``.
REFS = [
    {"family": "h3_fasth3_omni", "capability_cell": "windows+gfx1100", "mode": "native", "qualification": "e2e_verified",
     "reason": "declares them", "accepts": {"kind": "h3_staged", "image_refs": True}},
    {"family": "h3_fasth3_omni_w4a8", "capability_cell": "windows+gfx1100", "mode": "hybrid", "qualification": "e2e_verified",
     "reason": "declares nothing", "accepts": {"kind": "h3_staged"}},
    {"family": "krea2_turbo", "capability_cell": "windows+gfx1100", "mode": "native", "qualification": "e2e_verified",
     "reason": "dit2d", "accepts": {"kind": "dit2d"}},
]
refs_path = manifest_with(REFS, "refs.json")
refs_caps = {f"model.{e['family']}": "e2e_verified" for e in REFS}


def refs_decision(family: str, job: dict | None):
    return routing.route_for(family, family, hardware=HW, core_capabilities=refs_caps, manifest_path=refs_path,
                             inputs=None if job is None else routing.job_inputs(job))


with_refs = {"image_refs": ["data:image/jpeg;base64,/9j/AA=="]}
takes, declares_none = (refs_decision(f, with_refs) for f in ("h3_fasth3_omni", "h3_fasth3_omni_w4a8"))
dit2d = refs_decision("krea2_turbo", {"format": "png", **with_refs})        # a still route produces png; the format is checked first
check(takes.mode == "native" and takes.as_dict().get("image_refs") is True
      and refs_decision("h3_fasth3_omni", None).as_dict().get("image_refs") is True,
      "I: an entry that declares image_refs takes a job with reference pictures, and its record says so (with a job or without one)",
      f"{takes.mode}: {json.dumps(takes.as_dict())[:150]}")
check(declares_none.mode == "legacy" and "reference pictures" in declares_none.reason and "image_refs" not in declares_none.as_dict(),
      "I: an entry that declares none makes the job not runnable, naming the pictures; its record carries no flag",
      f"{declares_none.mode}: {declares_none.reason[:140]}")
check(dit2d.mode == "native" and dit2d.as_dict().get("image_refs") is True,
      "I: a dit2d kind takes them as the Krea conditioning pictures, and its record says so", f"{dit2d.mode}: {json.dumps(dit2d.as_dict())[:150]}")
original_as_dict = routing.RouteDecision.as_dict
routing.RouteDecision.as_dict = lambda self: {k: v for k, v in original_as_dict(self).items() if k != "image_refs"}
unflagged = routing.RouteDecision.as_dict(refs_decision("h3_fasth3_omni", None)).get("image_refs")
routing.RouteDecision.as_dict = original_as_dict
check(unflagged is None, "I: MUTANT: a record without the flag reads as a route that does not take the pictures (I's first check goes red)")

import shutil                                                  # noqa: E402
shutil.rmtree(work, ignore_errors=True)
print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}  (hygiene only: this proves the gateway's decision against the core's source text, not a card job)")
sys.exit(1 if failures else 0)
