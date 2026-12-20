"""CPU probe (no GPU, no torch): the catalogue says what a job really leaves on the Python worker, not what the route table's entry was written with.

Owner msg-54 (2026-11-09): "all models say hybrid, i thought they should be native implements especially for w4a8?". Every H3 and LTX entry of the route table
is ``mode: hybrid`` (the text encoder, and for H3 the two VAEs, stay on the worker), because they were written before the core carried those stages. The dispatch
drops each component whose stage the core takes, so a default family ran whole in the core and its receipt said "native" while the page, which read the entry,
showed HYBRID on every model. ``engine_bridge.effective_route`` is the catalogue's reading of the same rules the dispatch asks.

  A  an H3 family the owner made a stage default of (Eros, FL2VA W4A8, FastH3 Omni W4A8, Ref2VA W4A8), on a core that advertises the three stages
     (``text.qwen3vl``, ``pictures.h3``, ``decode.h3``): native, no component left, and the reason says the core runs it all.
  B  the other H3 families (FL2VA 8-bit, FastH3 Omni 8-bit) keep their stages opt-in: the summary is the entry's own, hybrid with all three components.
  C  a stage the core does not advertise, or the owner turned off (``ZETHUS_QWEN_CORE=0`` and its two siblings), leaves exactly that component on the
     worker: no decode stage leaves the two VAEs, no text or no pictures stage leaves the text encoder (a job with a picture needs the pictures stage,
     a job without one the text stage), and the reason names what is left.
  D  an LTX 2.5 family: native when the core's text stage is taken (a route that takes pictures took them through the core's picture stage already:
     nothing on the gateway encodes a picture, so there is no worker-side picture encode to show); with no text stage it is the entry's own hybrid; a
     route that takes no picture needs only the text stage.
  E  no core connected, a route that is not hybrid, and a summary nothing changes come back as they are, and the call never edits the dict it was given.
  F  the decision a JOB gets is not touched: ``route_for`` still says hybrid with the entry's components (the dispatch is what drops them), for the
     families A calls native, on a manifest that names the host's own cell.
  G  the shipped manifest, when it has entries for this host's cell: the same reading, with the real entries and a core that advertises the stages.

    python tools/ops/probe_route_effective.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

for name in ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_QWEN_CORE", "ZETHUS_H3_CORE_DECODE", "ZETHUS_H3_CORE_PICTURES", "ZETHUS_GEMMA_CORE", "ZETHUS_PICTURE_CORE"):
    os.environ.pop(name, None)

from app.engine import engine_bridge as eb                  # noqa: E402
from app.engine.ipc import routing                          # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

HW_NV = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "vram_cap_mb": 13458, "total_vram_mb": 16303, "world_size": 1}
HW_AMD = {"backend": "rocm", "device": "AMD Radeon RX 9070 XT gfx1201", "arch": "gfx1201", "vram_cap_mb": 13858, "total_vram_mb": 16304}
H3_PARTS = ["text_encoder", "video_vae", "audio_vae"]
DEFAULT_H3 = ("h3_eros", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")
OPT_IN_H3 = ("h3_fl2va", "h3_fasth3_omni")
ALL_H3 = DEFAULT_H3 + OPT_IN_H3
LTX = ("ltx25_distilled", "ltx25_uncensored")
STAGES = (eb.CORE_H3_TEXT_CAPABILITY, eb.CORE_H3_PICTURES_CAPABILITY, eb.CORE_H3_DECODE_CAPABILITY)
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def core(*, stages: tuple[str, ...] = STAGES, gemma: bool = True, pictures: bool = False, families: tuple[str, ...] = ALL_H3 + LTX) -> dict:
    """A capability map as a connected core's handshake carries it: the families at their claimed state, the stages at a state below the manifest's minimum
    (the H3 stages have no claim of their own: measured, not judged), the LTX text stage judged, the LTX picture stage on request."""
    caps = {f"model.{family}": "e2e_verified" for family in families}
    caps.update({stage: "operator_verified" for stage in stages})
    if gemma:
        caps[eb.CORE_TEXT_CAPABILITY] = "e2e_verified"
    if pictures:
        caps[routing.PICTURE_ENCODE_CAPABILITY] = "e2e_verified"
    return caps


def hybrid_summary(family: str, parts: list[str], **extra) -> dict:
    stayed = ", ".join(f"{c} ({'post' if c in ('video_vae', 'audio_vae') else 'pre'}-stage)" for c in parts)
    return {"mode": "hybrid", "reason": f"{family} is e2e_verified on the cell (hybrid: {stayed} stays on the Python worker)", "forced": False,
            "family": family, "cell": "linux+sm120+single", "qualification": "e2e_verified", "hybrid_components": list(parts), **extra}


def eff(family: str, caps: dict | None, parts: list[str] | None = None, **extra) -> dict:
    return eb.effective_route(hybrid_summary(family, parts or (H3_PARTS if family.startswith("h3") else ["text_encoder"]), **extra), family, caps)


# -- A. the default H3 families are native on a core that carries the three stages --------------------------------
for family in DEFAULT_H3:
    got = eff(family, core())
    check(got["mode"] == "native" and "hybrid_components" not in got, f"{family}: native, nothing left on the worker", json.dumps(got)[:160])
    check("the core runs the text, the pictures and the clip decode itself" in got["reason"] and "(hybrid:" not in got["reason"],
          f"{family}: the reason says the core runs it all and the hybrid clause is gone", got["reason"][-130:])
    check(got["family"] == family and got["qualification"] == "e2e_verified" and got["forced"] is False, f"{family}: the rest of the summary is the entry's own")

# -- B. the others keep their stages opt-in ------------------------------------------------------------------------------
for family in OPT_IN_H3:
    got = eff(family, core())
    check(got["mode"] == "hybrid" and got["hybrid_components"] == H3_PARTS and got == hybrid_summary(family, H3_PARTS),
          f"{family}: an unjudged stage is an opt-in, so the entry's own hybrid stands")
for family in OPT_IN_H3:
    os.environ["ZETHUS_QWEN_CORE"] = os.environ["ZETHUS_H3_CORE_DECODE"] = os.environ["ZETHUS_H3_CORE_PICTURES"] = "1"
    try:
        got = eff(family, core())
    finally:
        for name in ("ZETHUS_QWEN_CORE", "ZETHUS_H3_CORE_DECODE", "ZETHUS_H3_CORE_PICTURES"):
            os.environ.pop(name, None)
    check(got["mode"] == "native", f"{family}: the owner's word (the three stages on) makes it native too")

# -- C. a stage that is missing or turned off leaves exactly its component ---------------------------------------------------
no_decode = eff("h3_fl2va_w4a8", core(stages=(eb.CORE_H3_TEXT_CAPABILITY, eb.CORE_H3_PICTURES_CAPABILITY)))
check(no_decode["mode"] == "hybrid" and no_decode["hybrid_components"] == ["video_vae", "audio_vae"]
      and "(hybrid: video_vae (post-stage), audio_vae (post-stage) stays on the Python worker)" in no_decode["reason"], "no decode stage: the two VAEs stay on the worker", json.dumps(no_decode)[:170])
no_text = eff("h3_fl2va_w4a8", core(stages=(eb.CORE_H3_PICTURES_CAPABILITY, eb.CORE_H3_DECODE_CAPABILITY)))
check(no_text["mode"] == "hybrid" and no_text["hybrid_components"] == ["text_encoder"], "no text stage: the text encoder stays (a job without a picture needs it)", json.dumps(no_text)[:170])
no_pictures = eff("h3_fl2va_w4a8", core(stages=(eb.CORE_H3_TEXT_CAPABILITY, eb.CORE_H3_DECODE_CAPABILITY)))
check(no_pictures["mode"] == "hybrid" and no_pictures["hybrid_components"] == ["text_encoder"], "no pictures stage: the text encoder stays (a job with a picture needs it)", json.dumps(no_pictures)[:170])
no_stage = eff("h3_fl2va_w4a8", core(stages=()))
check(no_stage == hybrid_summary("h3_fl2va_w4a8", H3_PARTS), "a core that advertises none of the three stages: the entry's own hybrid, word for word")
for variable, left in (("ZETHUS_QWEN_CORE", ["text_encoder"]), ("ZETHUS_H3_CORE_PICTURES", ["text_encoder"]), ("ZETHUS_H3_CORE_DECODE", ["video_vae", "audio_vae"])):
    os.environ[variable] = "0"
    try:
        got = eff("h3_eros", core())
    finally:
        os.environ.pop(variable, None)
    check(got["mode"] == "hybrid" and got["hybrid_components"] == left, f"{variable}=0 keeps {', '.join(left)} on the worker, and the badge says so", json.dumps(got)[:150])

# -- D. LTX 2.5 ---------------------------------------------------------------------------------------------------------------
for family in LTX:
    both = eff(family, core(pictures=True), first_frame=True, last_frame=True)
    check(both["mode"] == "native" and "hybrid_components" not in both and "the core runs the text and the pictures itself" in both["reason"],
          f"{family}: the text stage and the picture stage in the core: native", both["reason"][-110:])
    # a summary whose first/last flags are set is only ever decided on a core whose picture stage is taken (the route takes a picture through that
    # stage and nothing else, commit 1B): the flags say the core took the pictures, so with the text stage taken nothing is left on the worker
    flags_set = eff(family, core(pictures=False), first_frame=True, last_frame=True)
    check(flags_set["mode"] == "native" and "hybrid_components" not in flags_set and "picture_encode" not in json.dumps(flags_set)
          and flags_set.get("first_frame") is True and flags_set.get("last_frame") is True,
          f"{family}: a summary that takes pictures reads native once the text stage is taken: no worker-side picture encode exists any more, and the first/last flags stay",
          json.dumps(flags_set)[:170])
    no_pictures_route = eff(family, core(pictures=False))
    check(no_pictures_route["mode"] == "native", f"{family}: a route that takes no picture needs only the text stage")
    plain = eff(family, core(gemma=False, pictures=True), first_frame=True, last_frame=True)
    check(plain == hybrid_summary(family, ["text_encoder"], first_frame=True, last_frame=True), f"{family}: no text stage: the entry's own hybrid, word for word")
os.environ["ZETHUS_GEMMA_CORE"] = "0"
try:
    off = eff("ltx25_distilled", core(pictures=True), first_frame=True, last_frame=True)
finally:
    os.environ.pop("ZETHUS_GEMMA_CORE", None)
check(off["mode"] == "hybrid" and off["hybrid_components"] == ["text_encoder"], "ZETHUS_GEMMA_CORE=0 keeps the text encoder on the worker, and the badge says so")

# -- E. what comes back untouched ------------------------------------------------------------------------------------------------
given = hybrid_summary("h3_eros", H3_PARTS)
before = copy.deepcopy(given)
eb.effective_route(given, "h3_eros", core())
check(given == before, "the dict the caller passed in is not edited")
check(eb.effective_route(given, "h3_eros", None) is given and eb.effective_route(given, "h3_eros", {}) is given, "no core connected: the summary as it is")
legacy = {"mode": "legacy", "reason": "no connected core advertises it", "forced": False, "family": "h3_eros"}
native = {"mode": "native", "reason": "x", "forced": False, "family": "h3_eros"}
check(eb.effective_route(legacy, "h3_eros", core()) is legacy and eb.effective_route(native, "h3_eros", core()) is native, "a legacy or a native route is not touched")
other = hybrid_summary("wan22", ["text_encoder"])
check(eb.effective_route(other, "wan22", core()) is other, "a family with no core stage (neither H3 nor LTX 2.5) is not touched")

# -- F. the decision a job gets is not touched -----------------------------------------------------------------------------------
def temp_manifest(hw: dict, families: tuple[str, ...]) -> str:
    cell = routing.capability_cell(hw)
    routes = [{"family": family, "capability_cell": cell, "mode": "hybrid", "hybrid_components": list(H3_PARTS if family.startswith("h3") else ["text_encoder"]),
               "accepts": {"kind": "h3_staged", "adapters": False}, "qualification": "e2e_verified", "reason": f"{family} probe entry"} for family in families]
    fd, path = tempfile.mkstemp(suffix=".json", prefix="routes_effective_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"version": 1, "minimum_qualification": "e2e_verified", "routes": routes}, fh)
    return path


for hw, label in ((HW_NV, "5070 Ti"), (HW_AMD, "9070 XT")):
    path = temp_manifest(hw, ALL_H3)
    try:
        caps = core()
        for family in DEFAULT_H3:
            decision = routing.route_for(family, family, hardware=hw, core_capabilities=caps, manifest_path=path)
            check(decision.mode == "hybrid" and list(decision.hybrid_components) == H3_PARTS,
                  f"{label} {family}: the job's own decision is still hybrid with the entry's three components (the dispatch drops them)", f"{decision.mode} {decision.hybrid_components}")
            shown = eb.effective_route(decision.as_dict(), family, caps)
            check(shown["mode"] == "native" and decision.as_dict()["mode"] == "hybrid", f"{label} {family}: the catalogue reads it native, the decision object is unchanged")
        for family in OPT_IN_H3:
            decision = routing.route_for(family, family, hardware=hw, core_capabilities=caps, manifest_path=path)
            check(eb.effective_route(decision.as_dict(), family, caps) == decision.as_dict(), f"{label} {family}: the catalogue and the decision agree (hybrid)")
    finally:
        os.unlink(path)

# -- G. the shipped manifest ---------------------------------------------------------------------------------------------------
for hw, label in ((HW_NV, "5070 Ti"), (HW_AMD, "9070 XT")):
    shipped = [r for r in routing.load_manifest(routing.manifest_target())["routes"] if r.get("capability_cell") == routing.capability_cell(hw)]
    if not shipped:
        print(f"[NOTE] {label}: the shipped manifest has no entry for this host's cell ({routing.capability_cell(hw)}); the shipped reading is not run here")
        continue
    caps = core(pictures=True)
    seen = {}
    for family in ALL_H3 + LTX:
        decision = routing.route_for(family, family, hardware=hw, core_capabilities=caps)
        if decision.mode != "hybrid":
            continue
        seen[family] = eb.effective_route(decision.as_dict(), family, caps)["mode"]
    want = {family: "native" for family in DEFAULT_H3 if family in seen}
    want.update({family: "hybrid" for family in OPT_IN_H3 if family in seen})
    want.update({family: "native" for family in LTX if family in seen})
    check(len(seen) >= 4 and seen == want, f"{label}: the shipped entries read as the owner's defaults say (default H3 and LTX native, the 8-bit H3 hybrid)", json.dumps(seen))

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
