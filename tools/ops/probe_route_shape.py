"""CPU probe (hygiene only, no GPU, no torch): a route entry may name a ceiling in stage-2 tokens, and a clip over it
runs on the Python worker with the numbers in the reason (Z-251, Z-388 04:30 ruling).

  A  ``stage2_tokens`` reproduces the receipts' arithmetic: 832x512 at 145 frames is 7,904 tokens, at 241 frames
     12,896, and a size that is not a multiple of 64 rounds up per side.
  B  an entry with ``max_stage2_tokens`` grants a clip at the ceiling, refuses one frame-step over it (legacy, the
     reason names the clip, its tokens and the ceiling), and grants a call that passes no shape.
  C  an entry without the key behaves as before for every shape (the shipped ``ltx25_distilled`` entry has none).
  D  the shipped manifest carries the ceiling (6,656 tokens: 832x512 at 121 frames is inside, 129 frames is over)
     together with the ``ltx25_uncensored`` promotion, and ``ltx25_distilled`` still routes hybrid at 721 frames.
  E  ``_job_shape`` reads a job's size and snaps its frames to the family's grid, and answers None for a job that has
     no readable size (an image job) so no shape rule applies to it.
  F  mutants: a ceiling one token below the clip's count turns the grant into legacy, and a ceiling the clip fits
     under keeps it hybrid, so B's checks are the ones that would go red.
  G  the same rule for the H3 families (NVIDIA TP1 lane, linux+sm120+single): ``h3_tokens`` is the staged tape's own
     arithmetic (832x480 at 175 frames is 52 x 15 x 26 + 2 x 297 = 20,874, and 30 prompt tokens make the core's 20,904),
     an entry with ``max_h3_tokens`` grants a clip at the ceiling, sends one frame step over it to the worker with the
     numbers in the reason, and grants a call that passes no shape; an entry without the key grants every shape; the
     shipped sm120 entry carries the ceiling its baseline names and the AMD cell's entry carries none; mutants as in F.
     G runs on any host (its manifests name the cell this host's NVIDIA card reads as); A to F were written for the
     Windows AMD host and read ``windows+gfx1100``.
  K  the FL2VA entry of the same cell: its baseline's frozen clip (22 frames at 832x480 = 2,814 tokens, 2,844 with the
     prompt's 30) is the entry's ceiling, its memory model is the one measured point at that ceiling, the shipped manifest
     grants the clip on the core on a 16 GB and an 8 GB-class card, sends 39 frames, a 1280x720 picture and a 4 GB part to
     the worker (the reason names the clip, its tokens and the cap), and two mutants (a ceiling a token under the clip, a
     model that claims 1 GB) turn the grant and the refusal around, so those checks are the ones that would go red.

  L  the card rule reads a job's LoRA, and the limit readout is the rule itself (M1-038): ``core_peak_mb`` adds an entry's ``adapter_mb`` for a
     job that carries a LoRA and nothing otherwise (a model with no figure is unchanged), a clip that fits the card without an adapter is
     sent to the worker with one and the reason names the LoRA's megabytes, ``native_clip_limit`` finds the longest clip of the family's grid by asking
     ``route_for``'s own function (so ``route_for`` grants its answer and refuses the next frame step, for a job with a LoRA and one without),
     says what stopped it (the token ceiling, the card, or nothing), and the shipped entries read as their baselines say (FastH3 stops at its 192-frame
     ceiling on a 16 GB card, the 8 GB-class card stops it earlier on the card's cap).

    python tools/ops/probe_route_shape.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_ROUTES", None)

from app.engine import engine_bridge as eb                  # noqa: E402
from app.engine.ipc import routing                          # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

HW = {"backend": "rocm", "device": "AMD Radeon RX 7900 XTX", "gpu": "AMD Radeon RX 7900 XTX", "arch": "gfx1100"}
CAPS = {"model.ltx25_uncensored": "e2e_verified", "model.ltx25_distilled": "e2e_verified"}
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def manifest(cap: int | None) -> str:
    entry = {"family": "ltx25_uncensored", "capability_cell": "windows+gfx1100", "mode": "hybrid",
             "hybrid_components": ["text_encoder"], "qualification": "e2e_verified", "reason": "probe entry"}
    if cap is not None:
        entry["max_stage2_tokens"] = cap
    doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [entry]}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="routes_shape_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


def decide(path: str, shape: dict | None):
    return routing.route_for("ltx25_uncensored", "ltx25_uncensored", hardware=HW, core_capabilities=CAPS,
                             manifest_path=path, shape=shape)


# -- A ----------------------------------------------------------------------------------------------------
check(routing.stage2_tokens(832, 512, 145) == 7904, "A: 832x512 x 145 is 7,904 tokens", str(routing.stage2_tokens(832, 512, 145)))
check(routing.stage2_tokens(832, 512, 241) == 12896, "A: 832x512 x 241 is 12,896 tokens", str(routing.stage2_tokens(832, 512, 241)))
check(routing.stage2_tokens(850, 500, 17) == 3 * 28 * 16, "A: sizes round up to 64 per side", str(routing.stage2_tokens(850, 500, 17)))

paths: list[str] = []
try:
    # -- B ------------------------------------------------------------------------------------------------
    p = manifest(12896)
    paths.append(p)
    at = decide(p, {"width": 832, "height": 512, "frames": 241})
    over = decide(p, {"width": 832, "height": 512, "frames": 249})
    none = decide(p, None)
    check(at.mode == "hybrid", "B: a clip at the ceiling is granted", at.reason[:90])
    check(over.mode == "legacy", "B: a clip one frame step over the ceiling runs on the worker", over.reason[:120])
    check("832x512" in over.reason and "249 frames" in over.reason and "13,312" in over.reason and "12,896" in over.reason,
          "B: the reason names the clip, its tokens and the ceiling", over.reason)
    check(none.mode == "hybrid", "B: a call with no shape is granted (the catalogue asks about a family)", none.reason[:90])

    # -- C ------------------------------------------------------------------------------------------------
    q = manifest(None)
    paths.append(q)
    check(all(decide(q, {"width": 832, "height": 512, "frames": f}).mode == "hybrid" for f in (17, 241, 481, 721)),
          "C: an entry with no ceiling grants every shape")

    # -- D ------------------------------------------------------------------------------------------------
    def shipped_unc(frames: int):
        return routing.route_for("ltx25_uncensored", "ltx25_uncensored", hardware=HW, core_capabilities=CAPS,
                                 shape={"width": 832, "height": 512, "frames": frames})

    dist = routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=HW, core_capabilities=CAPS,
                             shape={"width": 832, "height": 512, "frames": 721})
    shipped = json.loads(Path(routing.MANIFEST_PATH).read_text(encoding="utf-8"))
    # the AMD cell's entries: the NVIDIA cell's own (linux+sm120+single) carry their own ceilings, which G pins
    ceilings = {r["family"]: r["max_stage2_tokens"] for r in shipped["routes"]
                if r.get("capability_cell") == "windows+gfx1100" and "max_stage2_tokens" in r}
    unc_entry = next(r for r in shipped["routes"] if r["family"] == "ltx25_uncensored")
    check(ceilings == {"ltx25_uncensored": 6656}, "D: the shipped manifest carries one ceiling on windows+gfx1100, 6,656 tokens on ltx25_uncensored", str(ceilings))
    check(unc_entry["qualification"] == "e2e_verified" and unc_entry.get("ceiling_reason"),
          "D: the ceiling and the promotion are one entry (the key and the qualification go in together)", str(unc_entry.get("qualification")))
    check(routing.stage2_tokens(832, 512, 121) == 6656 and routing.stage2_tokens(832, 512, 129) == 7072,
          "D: 121 frames at 832x512 is exactly the ceiling, 129 frames is 7,072 tokens")
    check(all(shipped_unc(f).mode == "hybrid" for f in (17, 121)), "D: the shipped uncensored entry routes 17 and 121 frames hybrid")
    over129, over481 = shipped_unc(129), shipped_unc(481)
    check(over129.mode == "legacy" and over481.mode == "legacy" and "6,656" in over129.reason and "7,072" in over129.reason,
          "D: 129 and 481 frames run on the worker, the reason names the clip, its tokens and the ceiling", over129.reason[:130])
    check(routing.route_for("ltx25_uncensored", "ltx25_uncensored", hardware=HW, core_capabilities=CAPS).mode == "hybrid",
          "D: a call with no shape (the catalogue) is granted")
    check(dist.mode == "hybrid", "D: the shipped distilled entry still routes hybrid at 721 frames", dist.reason[:70])

    # -- F (mutants) --------------------------------------------------------------------------------------
    tight = manifest(12895)
    paths.append(tight)
    check(decide(tight, {"width": 832, "height": 512, "frames": 241}).mode == "legacy",
          "F: a ceiling one token below the clip's count refuses it (a loose check would go green here)")
    roomy = manifest(20000)
    paths.append(roomy)
    check(decide(roomy, {"width": 832, "height": 512, "frames": 241}).mode == "hybrid",
          "F: a ceiling the clip fits under keeps it hybrid")
finally:
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass

# -- E ----------------------------------------------------------------------------------------------------
shape = eb._job_shape({"resolution": "832x512", "frames": 240}, "ltx25_uncensored")
check(shape == {"width": 832, "height": 512, "frames": eb.snap_frames("ltx25_uncensored", 240)},
      "E: a job's size is read and its frames snapped to the family's grid", str(shape))
check(eb._job_shape({"resolution": "", "frames": 1}, "qwen21_turbo") is None, "E: a job with no readable size has no shape")
check(eb._job_shape({"resolution": "832x512"}, "ltx25_uncensored") is None, "E: a job with no frame count has no shape")

# -- G ----------------------------------------------------------------------------------------------------
HW_NV = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120"}
NV_CELL = routing.capability_cell(HW_NV)                    # linux+sm120+single here, windows+sm120+single on a Windows host
H3_CAPS = {"model.h3_fasth3_omni": "e2e_verified"}
H3_SPLIT = ["text_encoder", "video_vae", "audio_vae"]
FROZEN = {"width": 832, "height": 480, "frames": 175}
FROZEN_TOKENS = 52 * 15 * 26 + 2 * 297                      # latent frames x patched rows x patched columns + the audio latents, twice
# FROZEN is the synthetic fixture of sections G and H (the clip the first FastH3 session qualified); the shipped entry's clip is the one its baseline names, lengthened to
# 192 frames on 2026-11-08 (M1-038): SHIPPED_* is what the shipped entry, its baseline and its curve are read against
SHIPPED_FRAMES = 192
SHIPPED_TOKENS = 57 * 15 * 26 + 2 * 325


def h3_manifest(cap: int | None) -> str:
    entry = {"family": "h3_fasth3_omni", "capability_cell": NV_CELL, "mode": "hybrid", "hybrid_components": H3_SPLIT,
             "accepts": {"kind": "h3_staged"}, "qualification": "e2e_verified", "reason": "probe entry"}
    if cap is not None:
        entry["max_h3_tokens"] = cap
    doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [entry]}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="routes_h3_shape_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


def decide_h3(path: str, shape: dict | None):
    return routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=HW_NV, core_capabilities=H3_CAPS, manifest_path=path, shape=shape)


baseline = json.loads((ROOT / "tools" / "baselines" / "h3_fasth3_omni_sm120.json").read_text(encoding="utf-8"))
served = baseline["workloads"]["frozen"]["served"]
check(routing.h3_tokens(832, 480, 175) == FROZEN_TOKENS == 20874,
      "G: 832x480 at 175 frames is 52 x 15 x 26 + 2 x 297 = 20,874 tokens", str(routing.h3_tokens(832, 480, 175)))
check(routing.h3_tokens(832, 480, SHIPPED_FRAMES) == SHIPPED_TOKENS == 22880 and routing.h3_tokens(832, 480, SHIPPED_FRAMES) + served["text_tokens"] == served["packed_tokens"] == 22910,
      "G: the baseline's clip is 192 frames, 57 x 15 x 26 + 2 x 325 = 22,880 tokens, and its count plus its prompt's tokens is the core's own staged packed_tokens (22,910)",
      f"{routing.h3_tokens(832, 480, SHIPPED_FRAMES)} + {served['text_tokens']} against {served['packed_tokens']}")
check(routing.h3_tokens(832, 480, 22) == 7 * 15 * 26 + 2 * 42 and routing.h3_tokens(832, 480, 362) == 107 * 15 * 26 + 2 * 608,
      "G: 22 frames is 2,814 tokens and 362 frames (15 s) 42,946", f"{routing.h3_tokens(832, 480, 22)}, {routing.h3_tokens(832, 480, 362)}")
check(routing.h3_tokens(850, 500, 22) == 7 * 16 * 27 + 2 * 42 and routing.h3_tokens(1280, 720, 175) == 52 * 23 * 40 + 2 * 297,
      "G: a size rounds up to the latent grid (16 pixels) and the patch (2 cells) per side", f"{routing.h3_tokens(850, 500, 22)}, {routing.h3_tokens(1280, 720, 175)}")
check(routing.h3_tokens(832, 480, 170) == routing.h3_tokens(832, 480, 175) and routing.h3_tokens(832, 480, 176) == routing.h3_tokens(832, 480, 192),
      "G: frames snap up onto the family's 5 + 17k ladder (170 is 175, 176 is 192)")

h3_paths: list[str] = []
try:
    cap_path = h3_manifest(FROZEN_TOKENS)
    h3_paths.append(cap_path)
    at = decide_h3(cap_path, FROZEN)
    over = decide_h3(cap_path, {"width": 832, "height": 480, "frames": 192})
    none = decide_h3(cap_path, None)
    check(at.mode == "hybrid", "G: a clip at the ceiling is granted", at.reason[:90])
    check(over.mode == "legacy", "G: a clip one frame step over the ceiling runs on the worker", over.reason[:140])
    check("832x480" in over.reason and "192 frames" in over.reason and f"{routing.h3_tokens(832, 480, 192):,}" in over.reason
          and "20,874" in over.reason and "Python worker" in over.reason,
          "G: the reason names the clip, its tokens and the ceiling", over.reason)
    check(none.mode == "hybrid", "G: a call with no shape is granted (the catalogue asks about a family)", none.reason[:90])
    check(decide_h3(cap_path, {"width": 1280, "height": 720, "frames": 22}).mode == "hybrid"
          and decide_h3(cap_path, {"width": 1280, "height": 720, "frames": 175}).mode == "legacy",
          "G: the ceiling is in tokens, so a short clip at a bigger size is granted and the long one is not")

    open_path = h3_manifest(None)
    h3_paths.append(open_path)
    check(all(decide_h3(open_path, {"width": 832, "height": 480, "frames": f}).mode == "hybrid" for f in (22, 175, 362)),
          "G: an entry with no ceiling grants every shape")

    tight = h3_manifest(FROZEN_TOKENS - 1)
    h3_paths.append(tight)
    check(decide_h3(tight, FROZEN).mode == "legacy",
          "G: a ceiling one token below the clip's count refuses it (a loose check would go green here)")
    roomy = h3_manifest(50000)
    h3_paths.append(roomy)
    check(decide_h3(roomy, {"width": 832, "height": 480, "frames": 362}).mode == "hybrid", "G: a ceiling the clip fits under keeps it hybrid")
finally:
    for path in h3_paths:
        try:
            os.unlink(path)
        except OSError:
            pass

shipped_routes = json.loads(Path(routing.MANIFEST_PATH).read_text(encoding="utf-8"))["routes"]
nv_entry = next((r for r in shipped_routes if r["family"] == "h3_fasth3_omni" and r.get("capability_cell") == "linux+sm120+single"), None)
amd_entry = next((r for r in shipped_routes if r["family"] == "h3_fasth3_omni" and r.get("capability_cell") == "windows+gfx1100"), None)
check(nv_entry is not None and nv_entry.get("max_h3_tokens") == baseline["bounds"]["h3_tokens_ceiling"] == SHIPPED_TOKENS and nv_entry.get("ceiling_reason"),
      "G: the shipped linux+sm120+single entry carries the ceiling its baseline names, the frozen workload's own count, and the reason",
      str((nv_entry or {}).get("max_h3_tokens")))
check(nv_entry is not None and nv_entry.get("qualification") == "e2e_verified" and (nv_entry.get("accepts") or {}).get("kind") == "h3_staged"
      and nv_entry.get("hybrid_components") == H3_SPLIT,
      "G: the ceiling and the promotion are one entry (e2e_verified, the staged job, the AMD cell's split)")
check(amd_entry is not None and "max_h3_tokens" not in amd_entry, "G: the AMD cell's entry carries no H3 ceiling (its behaviour is as before)")
if NV_CELL == "linux+sm120+single":
    shipped_at = decide_h3(str(routing.MANIFEST_PATH), {"width": 832, "height": 480, "frames": SHIPPED_FRAMES})
    shipped_over = decide_h3(str(routing.MANIFEST_PATH), {"width": 832, "height": 480, "frames": 209})
    check(shipped_at.mode == "hybrid" and shipped_over.mode == "legacy" and "22,880" in shipped_over.reason,
          "G: the shipped manifest routes the frozen workload hybrid on this host and one frame step over it to the worker", shipped_over.reason[:150])
else:
    print(f"[SKIP] G: the shipped linux+sm120+single decision needs a Linux host (this one reads {NV_CELL})")

shape = eb._job_shape({"resolution": "832x480", "frames": 174}, "h3_fasth3_omni")
check(shape == {"width": 832, "height": 480, "frames": 175}, "G: an H3 job's frames snap onto the 5 + 17k ladder before the ceiling reads them", str(shape))

# -- H: a card smaller than the one the ceiling was measured on --------------------------------------------
# An entry's ``memory_model`` says what the core's own peak counters read at the token counts it was measured at; a clip whose expected peak is
# over THIS card's cap runs on the worker with both numbers in the reason, and the board the ceiling was measured on is granted exactly as before.
MODEL = {"tokens": "h3_tokens", "core_peak_mb": [[2814, 3100], [14854, 8870], [20874, 11278]], "margin": 1.05}
CARD_16 = {**HW_NV, "total_vram_mb": 16303.0, "vram_cap_mb": 13458}          # the RTX 5070 Ti the receipts were made on
CARD_12 = {**HW_NV, "total_vram_mb": 12227.0}                                 # a 12 GB part: the cap comes from the installed memory
CARD_8 = {**HW_NV, "total_vram_mb": 8151.0, "vram_cap_mb": 6103}              # an 8 GB part (the figure the capacity sweeps pin)


def memory_manifest(model: dict | None, cap: int | None = FROZEN_TOKENS) -> str:
    entry = {"family": "h3_fasth3_omni", "capability_cell": NV_CELL, "mode": "hybrid", "hybrid_components": H3_SPLIT,
             "accepts": {"kind": "h3_staged"}, "qualification": "e2e_verified", "reason": "probe entry"}
    if cap is not None:
        entry["max_h3_tokens"] = cap
    if model is not None:
        entry["memory_model"] = model
    doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [entry]}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="routes_h3_memory_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


def decide_on(path: str, hardware: dict | None, frames: int, width: int = 832, height: int = 480):
    return routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=hardware, core_capabilities=H3_CAPS, manifest_path=path,
                             shape={"width": width, "height": height, "frames": frames})


check(routing.card_cap_mb(CARD_16) == 13458 and routing.card_cap_mb(CARD_8) == 6103,
      "H: the cap is the one the worker reports (ZETHUS_VRAM_CAP_MB pins it there)", f"{routing.card_cap_mb(CARD_16)}, {routing.card_cap_mb(CARD_8)}")
check(routing.card_cap_mb(CARD_12) == 10179.0 and routing.card_cap_mb({"total_vram_mb": 32607}) == 27715.0,
      "H: with no reported cap it is config.vram_cap_for(installed): 2 GB left to the desktop, never above 85 % (12,227 MB -> 10,179; 32,607 -> 27,715)",
      f"{routing.card_cap_mb(CARD_12)}, {routing.card_cap_mb({'total_vram_mb': 32607})}")
check(routing.card_cap_mb(None) is None and routing.card_cap_mb({"backend": "cuda"}) is None and routing.card_cap_mb({"vram_cap_mb": "x"}) is None,
      "H: hardware that names no card memory has no cap (the memory rule then does not apply)")
check(routing.core_peak_mb(MODEL, 1000) == 3100 * 1.05 and routing.core_peak_mb(MODEL, 2814) == 3100 * 1.05,
      "H: the curve is flat below its first measured point", str(routing.core_peak_mb(MODEL, 1000)))
mid = routing.core_peak_mb(MODEL, 8834)                                     # 64 frames, between the 22 and 124 frame measurements
check(3100 * 1.05 < mid < 8870 * 1.05 and abs(mid - (3100 + (8870 - 3100) * (8834 - 2814) / (14854 - 2814)) * 1.05) < 1e-6,
      "H: between two measurements it is the straight line through them", f"{mid:.0f}")
check(routing.core_peak_mb(MODEL, 20874) == 11278 * 1.05, "H: at the last measurement it is that measurement (times the margin)")
beyond = routing.core_peak_mb(MODEL, 28900)                                 # 243 frames
check(beyond > 11278 * 1.05 and abs(beyond - (11278 + (11278 - 8870) / (20874 - 14854) * (28900 - 20874)) * 1.05) < 1e-6,
      "H: past the last measurement it continues with the last segment's slope (never cheaper than measured)", f"{beyond:.0f}")
check(routing.core_peak_mb({"core_peak_mb": "no"}, 100) is None and routing.core_peak_mb({"core_peak_mb": []}, 100) is None
      and routing.core_peak_mb({"core_peak_mb": [[1, 2]], "margin": 0}, 100) is None,
      "H: a model that is not a curve reads as no rule instead of raising")

memory_paths: list[str] = []
try:
    with_model = memory_manifest(MODEL)
    memory_paths.append(with_model)
    on16 = decide_on(with_model, CARD_16, 175)
    check(on16.mode == "hybrid", "H: the board the ceiling was measured on is granted the frozen clip, exactly as before", on16.reason[:90])
    on8_short = decide_on(with_model, CARD_8, 22)
    on8_long = decide_on(with_model, CARD_8, 124)
    check(on8_short.mode == "hybrid", "H: an 8 GB-class cap is granted a clip whose expected peak fits (22 frames, 2,814 tokens)", on8_short.reason[:90])
    check(on8_long.mode == "legacy", "H: the same cap sends 124 frames to the worker", on8_long.reason[:150])
    check("832x480" in on8_long.reason and "124 frames" in on8_long.reason and "14,854 tokens" in on8_long.reason and "9,314 MB" in on8_long.reason
          and "6,103 MB cap" in on8_long.reason and "Python worker" in on8_long.reason and "5 % margin" in on8_long.reason,
          "H: the reason names the clip, its tokens, the expected peak, the card's cap and the margin", on8_long.reason)
    on12 = (decide_on(with_model, CARD_12, 85), decide_on(with_model, CARD_12, 175))
    check(on12[0].mode == "hybrid" and on12[1].mode == "legacy",
          "H: a 12 GB part (cap 10,179 MB from its installed memory) runs 85 frames on the core and 175 on the worker",
          f"{on12[0].mode}, {on12[1].mode}: {on12[1].reason[:100]}")
    check(decide_on(with_model, HW_NV, 124).mode == "hybrid" and decide_on(with_model, {**HW_NV, "vram_cap_mb": 0}, 175).mode == "hybrid",
          "H: hardware that names the card but no memory is granted as before (the worker has not reported its card yet)")
    shapeless = routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=CARD_8, core_capabilities=H3_CAPS, manifest_path=with_model)
    check(shapeless.mode == "hybrid", "H: a call that passes no shape is granted (the memory rule reads a clip)", shapeless.reason[:90])
    check(decide_on(with_model, CARD_8, 192).mode == "legacy" and "token ceiling" not in decide_on(with_model, CARD_8, 192).reason
          and "over this route's ceiling" in decide_on(with_model, CARD_8, 192).reason,
          "H: a clip over the token ceiling is still refused for the ceiling first, whatever the card")

    plain = memory_manifest(None)
    memory_paths.append(plain)
    check(all(decide_on(plain, CARD_8, f).mode == "hybrid" for f in (22, 124, 175)),
          "H: an entry with no memory_model behaves as before on every card (the AMD cell's entries carry none)")

    # mutants: the checks above are the ones that would go red
    loose = memory_manifest({**MODEL, "core_peak_mb": [[2814, 1000], [14854, 1000], [20874, 1000]]})
    memory_paths.append(loose)
    check(decide_on(loose, CARD_8, 124).mode == "hybrid", "H: a model that claims the core needs 1 GB keeps the 8 GB cap granted (so the 124-frame refusal above is the model's)")
    tight = memory_manifest({**MODEL, "margin": 1.2})
    memory_paths.append(tight)
    check(decide_on(tight, CARD_16, 175).mode == "legacy",
          "H: a margin that puts the frozen clip over even the 16 GB cap (11,278 x 1.2 = 13,534 against 13,458) refuses it")
    typo = memory_manifest({**MODEL, "tokens": "stage3_tokens"})
    memory_paths.append(typo)
    check(decide_on(typo, CARD_8, 124).mode == "hybrid", "H: a token measure the router does not know reads as no rule (and the shipped model is pinned below)")
finally:
    for path in memory_paths:
        try:
            os.unlink(path)
        except OSError:
            pass

# -- J: the shipped linux+sm120+single entry's memory model --------------------------------------------------
# The curve is what one run per point measured on the 16 GB board (bench curve1, 22 to 175 frames at 832x480): pinned here as data, so an edit that
# breaks its shape, drops the ceiling from its range or lets it contradict the entry's own ceiling goes red, and the decisions it makes on the card
# sizes the project serves are the ones the owner was told.
model = (nv_entry or {}).get("memory_model") or {}
points = model.get("core_peak_mb") or []
check(bool(nv_entry) and model.get("tokens") == "h3_tokens" and len(points) >= 5 and float(model.get("margin") or 0) >= 1.0 and model.get("measured"),
      "J: the shipped linux+sm120+single entry carries a memory model (h3_tokens, at least 5 measured points, a margin of 1 or more, and where it was measured)",
      str(sorted(model)))
check(all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(points, points[1:])),
      "J: the measured points rise with the tokens (a clip is never read as cheaper than a shorter one)")
check(bool(points) and points[-1][0] == (nv_entry or {}).get("max_h3_tokens") == SHIPPED_TOKENS,
      "J: the curve ends at the entry's ceiling (it covers the range the entry qualifies, and nothing past it is read from it)", str(points[-1:] if points else None))
at_ceiling = routing.core_peak_mb(model, SHIPPED_TOKENS) if model else None
check(at_ceiling is not None and at_ceiling <= CARD_16["vram_cap_mb"],
      "J: at the ceiling the model's peak (with its margin) fits the cap of the 16 GB board it was measured on, so the qualified clip is granted there",
      f"{at_ceiling}")
check("memory_model" not in (amd_entry or {}), "J: the AMD cell's entry carries no memory model (its behaviour is as before)")
if NV_CELL == "linux+sm120+single":
    shipped = str(routing.MANIFEST_PATH)
    sixteen = decide_on(shipped, CARD_16, SHIPPED_FRAMES)
    eight = (decide_on(shipped, CARD_8, 22), decide_on(shipped, CARD_8, 56), decide_on(shipped, CARD_8, 124))
    twelve = (decide_on(shipped, CARD_12, 124), decide_on(shipped, CARD_12, 175))
    check(sixteen.mode == "hybrid", "J: the shipped manifest grants the baseline's 192-frame clip on the 16 GB board", sixteen.reason[:100])
    check(twelve[0].mode == "hybrid" and twelve[1].mode == "legacy",
          "J: a 12 GB part (cap 10,179 MB) runs 124 frames on the core and 175 on the worker", f"{twelve[0].mode}, {twelve[1].mode}")
    check(eight[0].mode == "hybrid" and eight[1].mode == "hybrid" and eight[2].mode == "legacy",
          "J: an 8 GB-class cap (6,103 MB) runs 22 and 56 frames on the core and sends 124 to the worker", ", ".join(d.mode for d in eight))
    check("MB cap" in eight[2].reason and "Python worker" in eight[2].reason and "14,854 tokens" in eight[2].reason,
          "J: the worker's reason names the clip's tokens, the expected peak and the cap", eight[2].reason[:200])
else:
    print(f"[SKIP] J: the shipped decisions need a Linux host (this one reads {NV_CELL})")

# -- K: the FL2VA entry of the same cell: the dense family, one qualified clip --------------------------------------------------------------------
# Its baseline qualifies the 192-frame clip (8.0 s, 22,880 video and audio tokens; the 22-frame clip until M1-038 lengthened it) and the entry carries that
# count as its ceiling, with a memory model whose points are what the board read (the rule reads between them and nothing above the ceiling is granted).
# The decisions below are the ones the claim states: the qualified clip on the core, anything longer or larger on the Python worker, and a card too small
# for it on the worker (a short clip still fits a small card, which is what the model's first point is for).
FL2VA_CAPS = {"model.h3_fl2va": "e2e_verified"}
FL2VA_FRAMES = 192
FL2VA_TOKENS = 57 * 15 * 26 + 2 * 325                       # 57 latent frames x 15 x 26 patched cells + the audio latents, twice
CARD_4 = {**HW_NV, "total_vram_mb": 4096.0}                 # a 4 GB part: the cap comes from the installed memory (2,048 MB)
fl2va_baseline = json.loads((ROOT / "tools" / "baselines" / "h3_fl2va_sm120.json").read_text(encoding="utf-8"))
fl2va_served = fl2va_baseline["workloads"]["frozen"]["served"]
fl2va_entry = next((r for r in shipped_routes if r["family"] == "h3_fl2va" and r.get("capability_cell") == "linux+sm120+single"), None)
fl2va_model = (fl2va_entry or {}).get("memory_model") or {}
fl2va_points = fl2va_model.get("core_peak_mb") or []


def decide_fl2va(path: str, hardware: dict | None, frames: int, width: int = 832, height: int = 480):
    return routing.route_for("h3_fl2va", "h3_fl2va", hardware=hardware, core_capabilities=FL2VA_CAPS, manifest_path=path,
                             shape={"width": width, "height": height, "frames": frames})


check(routing.h3_tokens(832, 480, FL2VA_FRAMES) == FL2VA_TOKENS == 22880
      and routing.h3_tokens(832, 480, FL2VA_FRAMES) + fl2va_served["text_tokens"] == fl2va_served["packed_tokens"] == 22910,
      "K: the FL2VA baseline's frozen clip is 192 frames at 832x480 = 22,880 tokens, and its 30 prompt tokens make the core's own 22,910",
      f"{routing.h3_tokens(832, 480, FL2VA_FRAMES)} + {fl2va_served['text_tokens']} against {fl2va_served['packed_tokens']}")
check(fl2va_entry is not None and fl2va_entry.get("max_h3_tokens") == fl2va_baseline["bounds"]["h3_tokens_ceiling"] == FL2VA_TOKENS
      and fl2va_entry.get("ceiling_reason"),
      "K: the shipped linux+sm120+single FL2VA entry carries the ceiling its baseline names, the frozen clip's own count, and the reason",
      str((fl2va_entry or {}).get("max_h3_tokens")))
check(fl2va_entry is not None and fl2va_entry.get("qualification") == "e2e_verified" and (fl2va_entry.get("accepts") or {}).get("kind") == "h3_staged"
      and fl2va_entry.get("hybrid_components") == H3_SPLIT and fl2va_entry.get("mode") == "hybrid",
      "K: the ceiling and the promotion are one entry (e2e_verified, hybrid, the staged job, the AMD cell's split)")
check(fl2va_model.get("tokens") == "h3_tokens" and len(fl2va_points) >= 2 and fl2va_points == sorted(fl2va_points) and fl2va_points[0][0] == 2814
      and fl2va_points[-1][0] >= FL2VA_TOKENS and float(fl2va_model.get("margin") or 0) >= 1.0 and fl2va_model.get("measured"),
      "K: the FL2VA memory model reads the measured points from the 22-frame clip up to the ceiling (h3_tokens, a margin of 1 or more, and where they were measured)",
      str(fl2va_points))
fl2va_need = routing.core_peak_mb(fl2va_model, FL2VA_TOKENS) if fl2va_model else None
check(fl2va_need is not None and fl2va_need <= CARD_16["vram_cap_mb"],
      "K: at the ceiling the model's peak (with its margin) fits the 16 GB board's cap, so the qualified clip is granted there", f"{fl2va_need}")
if NV_CELL == "linux+sm120+single":
    shipped_path = str(routing.MANIFEST_PATH)
    on16 = (decide_fl2va(shipped_path, CARD_16, FL2VA_FRAMES), decide_fl2va(shipped_path, CARD_16, FL2VA_FRAMES + 17))
    check(on16[0].mode == "hybrid" and on16[1].mode == "legacy",
          "K: the shipped manifest grants the frozen 192-frame clip on the 16 GB board and sends 209 frames to the worker", f"{on16[0].mode}, {on16[1].mode}")
    check("832x480" in on16[1].reason and "209 frames" in on16[1].reason and "22,880" in on16[1].reason and "Python worker" in on16[1].reason,
          "K: the reason names the clip, its tokens and the ceiling", on16[1].reason[:200])
    check(decide_fl2va(shipped_path, CARD_16, FL2VA_FRAMES, 1280, 720).mode == "legacy" and decide_fl2va(shipped_path, CARD_8, 22).mode == "hybrid"
          and decide_fl2va(shipped_path, CARD_8, FL2VA_FRAMES).mode == "legacy",
          "K: a bigger picture is over the token ceiling (1280x720 at 192 frames goes to the worker), an 8 GB-class cap (6,103 MB) is granted the short 22-frame clip and not the 192-frame one")
    on4 = decide_fl2va(shipped_path, CARD_4, FL2VA_FRAMES)
    check(on4.mode == "legacy" and "MB cap" in on4.reason and "Python worker" in on4.reason and decide_fl2va(shipped_path, CARD_4, 22).mode == "legacy",
          "K: a 4 GB part (cap 2,048 MB) cannot hold the clip's expected peak (nor the 22-frame clip's) and runs it on the worker", on4.reason[:200])
    # mutants: the entry with its ceiling one token under the clip refuses it, and with a peak of 1 GB the 4 GB part is granted (so the refusal above is the model's)
    k_paths: list[str] = []
    try:
        for label, change in (("ceiling", {"max_h3_tokens": FL2VA_TOKENS - 1}),
                              ("model", {"memory_model": {**fl2va_model, "core_peak_mb": [[FL2VA_TOKENS, 1000.0]]}})):
            doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [{**fl2va_entry, **change}]}
            fd, k_path = tempfile.mkstemp(suffix=".json", prefix="routes_fl2va_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            k_paths.append(k_path)
            if label == "ceiling":
                check(decide_fl2va(k_path, CARD_16, FL2VA_FRAMES).mode == "legacy",
                      "K: MUTANT: a ceiling one token below the clip refuses it (a loose check would go green here)")
            else:
                check(decide_fl2va(k_path, CARD_4, FL2VA_FRAMES).mode == "hybrid",
                      "K: MUTANT: a model that claims the clip needs 1 GB grants the 4 GB part (so the refusal above is the model's)")
    finally:
        for k_path in k_paths:
            try:
                os.unlink(k_path)
            except OSError:
                pass
else:
    print(f"[SKIP] K: the shipped FL2VA decisions need a Linux host (this one reads {NV_CELL})")

# -- M: the two W4A8 entries and the Eros entry of the same cell: one qualified clip each, a measured memory model -----------------------------------------------------
# The 4-bit exports run through the staged H3 job like their int8 siblings; each baseline qualifies the one clip its entry carries as the ceiling, and the
# entry's memory model is the one point the board read at that clip (the larger of the two sessions' readings: the rule is flat below the point and nothing
# above the ceiling is granted). The decisions are the ones the claims state: the qualified clip on the core, a longer or larger one on the Python worker,
# and a card whose cap is under the clip's expected peak (with the margin) on the worker too.
W4A8_FAMILIES = {
    "h3_fasth3_omni_w4a8": {"frames": 192, "latent_frames": 57, "audio_latents": 325, "baseline": "h3_fasth3_omni_w4a8_sm120.json", "points": [[20874, 11210.0], [22880, 11970.1]]},
    "h3_fl2va_w4a8": {"frames": 226, "latent_frames": 67, "audio_latents": 382, "baseline": "h3_fl2va_w4a8_sm120.json",
                      "points": [[2814, 8628.0], [24886, 11314.9], [26894, 12068.0], [28900, 12851.3]]},
    "h3_ref2va_w4a8": {"frames": 226, "latent_frames": 67, "audio_latents": 382, "baseline": "h3_ref2va_w4a8_sm120.json",
                       "points": [[2814, 8623.3], [24886, 11637.3], [26894, 12458.9], [28900, 13159.3]]},
    "h3_eros": {"frames": 277, "latent_frames": 82, "audio_latents": 467, "baseline": "h3_eros_sm120.json",
               "points": [[24886, 9866.0], [28900, 11069.0], [32914, 12218.0], [36926, 13388.0]]},
}


def decide_w4a8(family: str, path: str, hardware: dict | None, frames: int, width: int = 832, height: int = 480):
    return routing.route_for(family, family, hardware=hardware, core_capabilities={f"model.{family}": "e2e_verified"}, manifest_path=path,
                             shape={"width": width, "height": height, "frames": frames})


m_mutant_paths: list[str] = []
for m_family, m_spec in W4A8_FAMILIES.items():
    m_tokens = m_spec["latent_frames"] * 15 * 26 + 2 * m_spec["audio_latents"]
    m_baseline = json.loads((ROOT / "tools" / "baselines" / m_spec["baseline"]).read_text(encoding="utf-8"))
    m_served = m_baseline["workloads"]["frozen"]["served"]
    m_entry = next((r for r in shipped_routes if r["family"] == m_family and r.get("capability_cell") == "linux+sm120+single"), None)
    m_model = (m_entry or {}).get("memory_model") or {}
    m_points = m_model.get("core_peak_mb") or []
    check(routing.h3_tokens(832, 480, m_spec["frames"]) == m_tokens and m_tokens + m_served["text_tokens"] == m_served["packed_tokens"],
          f"M: the {m_family} baseline's frozen clip is {m_spec['frames']} frames at 832x480 = {m_tokens:,} tokens, and its prompt's {m_served['text_tokens']} make the core's own {m_served['packed_tokens']:,}",
          f"{routing.h3_tokens(832, 480, m_spec['frames'])} + {m_served['text_tokens']} against {m_served['packed_tokens']}")
    check(m_entry is not None and m_entry.get("max_h3_tokens") == m_baseline["bounds"]["h3_tokens_ceiling"] == m_tokens and m_entry.get("ceiling_reason"),
          f"M: the shipped linux+sm120+single {m_family} entry carries the ceiling its baseline names, the frozen clip's own count, and the reason", str((m_entry or {}).get("max_h3_tokens")))
    check(m_entry is not None and m_entry.get("qualification") == "e2e_verified" and (m_entry.get("accepts") or {}).get("kind") == "h3_staged"
          and m_entry.get("hybrid_components") == H3_SPLIT and m_entry.get("mode") == "hybrid",
          f"M: the {m_family} ceiling and promotion are one entry (e2e_verified, hybrid, the staged job, the split the sibling's entry has)")
    check(m_model.get("tokens") == "h3_tokens" and m_points == m_spec["points"] and m_points[-1][0] >= m_tokens
          and float(m_model.get("margin") or 0) >= 1.0 and m_model.get("measured"),
          f"M: the {m_family} memory model is the measured points {m_spec['points']} (h3_tokens, a margin of 1 or more, and where they were measured), the last at or above the ceiling", str(m_points))
    m_need = routing.core_peak_mb(m_model, m_tokens) if m_model else None
    check(m_need is not None and m_need <= CARD_16["vram_cap_mb"],
          f"M: at the ceiling the {m_family} model's peak (with its margin) fits the 16 GB board's cap, so the qualified clip is granted there", f"{m_need}")
    if NV_CELL == "linux+sm120+single":
        m_shipped = str(routing.MANIFEST_PATH)
        m_on16 = (decide_w4a8(m_family, m_shipped, CARD_16, m_spec["frames"]), decide_w4a8(m_family, m_shipped, CARD_16, m_spec["frames"] + 17))
        check(m_on16[0].mode == "hybrid" and m_on16[1].mode == "legacy",
              f"M: the shipped manifest grants {m_family}'s frozen {m_spec['frames']}-frame clip on the 16 GB board and sends {m_spec['frames'] + 17} frames to the worker", f"{m_on16[0].mode}, {m_on16[1].mode}")
        check(f"{m_tokens:,}" in m_on16[1].reason and "Python worker" in m_on16[1].reason and f"{m_spec['frames'] + 17} frames" in m_on16[1].reason,
              f"M: the {m_family} reason names the clip, its tokens and the ceiling", m_on16[1].reason[:200])
        check(decide_w4a8(m_family, m_shipped, CARD_16, m_spec["frames"], 1280, 720).mode == "legacy",
              f"M: a bigger picture is over {m_family}'s token ceiling (1280x720 at {m_spec['frames']} frames goes to the worker)")
        check(decide_w4a8(m_family, m_shipped, CARD_4, m_spec["frames"]).mode == "legacy" and decide_w4a8(m_family, m_shipped, CARD_8, m_spec["frames"]).mode == "legacy",
              f"M: a 4 GB part and an 8 GB-class cap (6,103 MB) cannot hold {m_family}'s clip and run it on the worker")
        m_on12 = decide_w4a8(m_family, m_shipped, CARD_12, m_spec["frames"])
        check(m_on12.mode == ("hybrid" if m_need is not None and m_need <= routing.card_cap_mb(CARD_12) else "legacy"),
              f"M: a 12 GB part (cap 10,179 MB) is decided by the model's peak for {m_family} ({m_need} MB expected)", m_on12.mode)
        for m_label, m_change in (("ceiling", {"max_h3_tokens": m_tokens - 1}), ("model", {"memory_model": {**m_model, "core_peak_mb": [[m_tokens, 1000.0]]}})):
            m_doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [{**m_entry, **m_change}]}
            m_fd, m_path = tempfile.mkstemp(suffix=".json", prefix="routes_w4a8_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
            with os.fdopen(m_fd, "w", encoding="utf-8") as m_fh:
                json.dump(m_doc, m_fh)
            m_mutant_paths.append(m_path)
            if m_label == "ceiling":
                check(decide_w4a8(m_family, m_path, CARD_16, m_spec["frames"]).mode == "legacy",
                      f"M: MUTANT: {m_family} with a ceiling one token below the clip refuses it (a loose check would go green here)")
            else:
                check(decide_w4a8(m_family, m_path, CARD_4, m_spec["frames"]).mode == "hybrid",
                      f"M: MUTANT: {m_family} with a model that claims the clip needs 1 GB grants the 4 GB part (so the refusal above is the model's)")
    else:
        print(f"[SKIP] M: the shipped {m_family} decisions need a Linux host (this one reads {NV_CELL})")
for m_path in m_mutant_paths:
    try:
        os.unlink(m_path)
    except OSError:
        pass

# -- N: the AMD cell's H3 entries (linux+gfx1201): one qualified clip each, pinned to their baselines ---------------------------------------------------------
# The cell's entries carry the ceiling their baseline names; where an entry has no memory model, that ceiling is the only gate it applies. The decisions are the claims':
# the qualified clip on the core, a longer or larger one on the Python worker.
HW_AMD = {"backend": "rocm", "device": "AMD Radeon RX 9070 XT", "gpu": "AMD Radeon RX 9070 XT", "arch": "gfx1201"}
AMD_CELL = routing.capability_cell(HW_AMD)                 # linux+gfx1201 here, windows+gfx1201 on a Windows host
CARD_AMD16 = {**HW_AMD, "total_vram_mb": 16304.0, "vram_cap_mb": 13858}   # the Radeon RX 9070 XT the receipts were made on
AMD_H3_FAMILIES = {
    "h3_fasth3_omni": {"frames": 192, "latent_frames": 57, "audio_latents": 325, "baseline": "h3_fasth3_omni_gfx1201.json",
                      "points": [[20874, 11756.0], [22880, 12526.0]]},
    "h3_fasth3_omni_w4a8": {"frames": 209, "latent_frames": 62, "audio_latents": 353, "baseline": "h3_fasth3_omni_w4a8_gfx1201.json",
                      "points": [[20874, 11184.0], [24886, 12720.0]]},
    "h3_fl2va_w4a8": {"frames": 243, "latent_frames": 72, "audio_latents": 410, "baseline": "h3_fl2va_w4a8_gfx1201.json",
                      "points": [[2814, 9030.0], [24886, 11300.0], [26894, 12072.0], [28900, 12822.0]]},
    "h3_ref2va_w4a8": {"frames": 243, "latent_frames": 72, "audio_latents": 410, "baseline": "h3_ref2va_w4a8_gfx1201.json",
                      "points": [[2814, 9030.0], [24886, 11300.0], [26894, 12072.0], [28900, 12822.0]]},
    "h3_eros": {"frames": 311, "latent_frames": 92, "audio_latents": 523, "baseline": "h3_eros_gfx1201.json",
                      "points": [[2814, 9306.0], [28900, 10456.0], [32914, 11594.0], [36926, 12730.0]]},
    "h3_fl2va": {"frames": 192, "latent_frames": 57, "audio_latents": 325, "baseline": "h3_fl2va_gfx1201.json",
                      "points": [[2814, 4474.0], [18866, 11012.0], [20874, 11822.0], [22880, 12646.0]]},
}


CARD_AMD8 = {**HW_AMD, "total_vram_mb": 8192.0, "vram_cap_mb": 6103}      # an 8 GB-class part with the cap the capacity sweeps pin for 8 GB


def decide_amd(family: str, path: str, frames: int, width: int = 832, height: int = 480, hardware: dict | None = None):
    return routing.route_for(family, family, hardware=hardware or CARD_AMD16, core_capabilities={f"model.{family}": "e2e_verified"}, manifest_path=path,
                             shape={"width": width, "height": height, "frames": frames})


n_mutant_paths: list[str] = []
for n_family, n_spec in AMD_H3_FAMILIES.items():
    n_tokens = n_spec["latent_frames"] * 15 * 26 + 2 * n_spec["audio_latents"]
    n_baseline = json.loads((ROOT / "tools" / "baselines" / n_spec["baseline"]).read_text(encoding="utf-8"))
    n_served = n_baseline["workloads"]["frozen"]["served"]
    n_entry = next((r for r in shipped_routes if r["family"] == n_family and r.get("capability_cell") == "linux+gfx1201"), None)
    check(routing.h3_tokens(832, 480, n_spec["frames"]) == n_tokens and n_tokens + n_served["text_tokens"] == n_served["packed_tokens"],
          f"N: the {n_family} baseline's frozen clip is {n_spec['frames']} frames at 832x480 = {n_tokens:,} tokens, and its prompt's {n_served['text_tokens']} make the core's own {n_served['packed_tokens']:,}",
          f"{routing.h3_tokens(832, 480, n_spec['frames'])} + {n_served['text_tokens']} against {n_served['packed_tokens']}")
    check(n_baseline["cell"] == "linux+gfx1201" and n_baseline["backend"] == "hip" and n_baseline["bounds"]["latent_envelope"]["status"] == "ratified",
          f"N: the {n_family} baseline is the gfx1201 cell's and its envelope is ratified")
    check(n_entry is not None and n_entry.get("max_h3_tokens") == n_baseline["bounds"]["h3_tokens_ceiling"] == n_tokens and n_entry.get("ceiling_reason"),
          f"N: the shipped linux+gfx1201 {n_family} entry carries the ceiling its baseline names, the frozen clip's own count, and the reason", str((n_entry or {}).get("max_h3_tokens")))
    check(n_entry is not None and n_entry.get("qualification") == "e2e_verified" and (n_entry.get("accepts") or {}).get("kind") == "h3_staged"
          and n_entry.get("hybrid_components") == H3_SPLIT and n_entry.get("mode") == "hybrid",
          f"N: the {n_family} ceiling and promotion are one entry (e2e_verified, hybrid, the staged job, the split the sibling's entry has)")
    n_model = (n_entry or {}).get("memory_model") or {}
    n_need = None
    if n_spec.get("points"):
        n_points = n_model.get("core_peak_mb") or []
        check(n_model.get("tokens") == "h3_tokens" and n_points == n_spec["points"] and n_points[-1][0] >= n_tokens and float(n_model.get("margin") or 0) >= 1.0 and n_model.get("measured"),
              f"N: the {n_family} memory model is the measured points {n_spec['points']} (h3_tokens, a margin of 1 or more, and where they were measured), the last at or above the ceiling", str(n_points))
        n_need = routing.core_peak_mb(n_model, n_tokens)
        check(n_need is not None and n_need <= CARD_AMD16["vram_cap_mb"],
              f"N: at the ceiling the {n_family} model's peak (with its margin) fits the 9070 XT's cap, so the qualified clip is granted there", f"{n_need}")
    else:
        check("memory_model" not in (n_entry or {}), f"N: the {n_family} entry carries no memory model (its ceiling is the only gate it applies)")
    if AMD_CELL == "linux+gfx1201":
        n_shipped = str(routing.MANIFEST_PATH)
        n_on = (decide_amd(n_family, n_shipped, n_spec["frames"]), decide_amd(n_family, n_shipped, n_spec["frames"] + 17))
        check(n_on[0].mode == "hybrid" and n_on[1].mode == "legacy",
              f"N: the shipped manifest grants {n_family}'s frozen {n_spec['frames']}-frame clip on the 9070 XT and sends {n_spec['frames'] + 17} frames to the worker", f"{n_on[0].mode}, {n_on[1].mode}")
        check(f"{n_tokens:,}" in n_on[1].reason and "Python worker" in n_on[1].reason and f"{n_spec['frames'] + 17} frames" in n_on[1].reason,
              f"N: the {n_family} reason names the clip, its tokens and the ceiling", n_on[1].reason[:200])
        check(decide_amd(n_family, n_shipped, n_spec["frames"], 1280, 720).mode == "legacy",
              f"N: a bigger picture is over {n_family}'s token ceiling (1280x720 at {n_spec['frames']} frames goes to the worker)")
        if n_spec.get("points"):
            n_tight = {**CARD_AMD16, "vram_cap_mb": int(n_need) - 1}               # one MB under what the model expects at the ceiling
            check(decide_amd(n_family, n_shipped, n_spec["frames"], hardware=n_tight).mode == "legacy"
                  and decide_amd(n_family, n_shipped, n_spec["frames"], hardware={**CARD_AMD16, "vram_cap_mb": int(n_need) + 1}).mode == "hybrid",
                  f"N: the {n_family} model decides at its own boundary: a cap one MB under its expected peak ({n_need:,.1f} MB with the margin) sends the clip to the worker, one over grants it")
            check(decide_amd(n_family, n_shipped, n_spec["frames"], hardware=CARD_AMD8).mode == "legacy",
                  f"N: an 8 GB-class AMD part (cap 6,103 MB) cannot hold {n_family}'s clip and runs it on the worker")
        n_cases = [("ceiling", {"max_h3_tokens": n_tokens - 1})] + ([("model", {"memory_model": {**n_model, "core_peak_mb": [[n_tokens, 1000.0]]}})] if n_spec.get("points") else [])
        for n_label, n_change in n_cases:
            n_doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [{**n_entry, **n_change}]}
            n_fd, n_path = tempfile.mkstemp(suffix=".json", prefix="routes_amd_h3_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
            with os.fdopen(n_fd, "w", encoding="utf-8") as n_fh:
                json.dump(n_doc, n_fh)
            n_mutant_paths.append(n_path)
            if n_label == "ceiling":
                check(decide_amd(n_family, n_path, n_spec["frames"]).mode == "legacy",
                      f"N: MUTANT: {n_family} with a ceiling one token below the clip refuses it (a loose check would go green here)")
            else:
                check(decide_amd(n_family, n_path, n_spec["frames"], hardware=CARD_AMD8).mode == "hybrid",
                      f"N: MUTANT: {n_family} with a model that claims the clip needs 1 GB grants the 8 GB-class part (so the refusal above is the model's)")
    else:
        print(f"[SKIP] N: the shipped {n_family} decisions need a Linux host (this one reads {AMD_CELL})")
for n_path in n_mutant_paths:
    try:
        os.unlink(n_path)
    except OSError:
        pass

# ---- L: the card rule reads a job's LoRA; the limit readout asks the rule itself (M1-038) ------------------------------------------------
# A synthetic LTX-style entry (stage-2 tokens, a measured curve, 10 % margin, 400 MB for a LoRA) on a card whose cap is 12,300 MB: the clip of 19,136 tokens
# (832x512 at 361 frames) needs 12,100 MB without an adapter (fits) and 12,540 MB with one (does not). The readout must agree with the rule at the
# boundary for both, frame step by frame step.
L_CAPS = {"model.ltx25_distilled": "e2e_verified"}
L_CARD = {**HW_NV, "total_vram_mb": 16303.0, "vram_cap_mb": 12300}
L_CURVE = [[3744, 8600.0], [6656, 8900.0], [19136, 11000.0]]
L_LORA = routing.job_inputs({"loras": [{"id": "some-adapter.safetensors", "weight": 1.0}]})        # a job that names one adapter, as the router reads it
L_CLIP = eb.clip_spec("ltx25_distilled")


def l_entry(model: dict | None, **extra) -> dict:
    entry = {"family": "ltx25_distilled", "capability_cell": NV_CELL, "mode": "hybrid", "hybrid_components": ["text_encoder"],
             "accepts": {"kind": "two_stage", "adapters": True}, "qualification": "e2e_verified", "reason": "probe entry", **extra}
    if model is not None:
        entry["memory_model"] = model
    return entry


def l_manifest(entry: dict) -> str:
    doc = {"version": 1, "minimum_qualification": "e2e_verified", "routes": [entry]}
    fd, path = tempfile.mkstemp(suffix=".json", prefix="routes_limit_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


def l_decide(path: str, frames: int, inputs: dict | None = None):
    return routing.route_for("ltx25_distilled", "ltx25_distilled", hardware=L_CARD, core_capabilities=L_CAPS, manifest_path=path,
                             shape={"width": 832, "height": 512, "frames": frames}, inputs=inputs)


l_model = {"tokens": "stage2_tokens", "margin": 1.1, "core_peak_mb": L_CURVE, "adapter_mb": 400.0}
check(abs(routing.core_peak_mb(l_model, 6656) - 8900.0 * 1.1) < 1e-6 and abs(routing.core_peak_mb(l_model, 6656, True) - 9300.0 * 1.1) < 1e-6,
      "L: a job's LoRA adds the entry's adapter allowance to the curve before the margin, and a job without one reads the curve as before",
      f"{routing.core_peak_mb(l_model, 6656)}, {routing.core_peak_mb(l_model, 6656, True)}")
check(routing.core_peak_mb({**l_model, "adapter_mb": None}, 6656, True) == routing.core_peak_mb(l_model, 6656)
      and routing.core_peak_mb({k: v for k, v in l_model.items() if k != "adapter_mb"}, 6656, True) == routing.core_peak_mb(l_model, 6656)
      and routing.adapter_allowance_mb({**l_model, "adapter_mb": "many"}, True) == 0.0 and routing.adapter_allowance_mb({**l_model, "adapter_mb": -5}, True) == 0.0,
      "L: a model with no allowance, an allowance that is not a number or a negative one reads as none (the shipped entries carry no figure until one is measured)")
check(routing.core_peak_mb(l_model, 30000, True) > routing.core_peak_mb(l_model, 30000) + 400.0 * 1.1 - 1e-6,
      "L: past the last measured point the curve keeps its slope and the allowance is added once",
      f"{routing.core_peak_mb(l_model, 30000)}, {routing.core_peak_mb(l_model, 30000, True)}")
l_adapter_curve = [[3744, 8700.0], [19136, 11000.0], [27456, 13000.0]]
l_model_own = {**l_model, "core_peak_mb_adapters": l_adapter_curve}
check(abs(routing.core_peak_mb(l_model_own, 19136, True) - 11000.0 * 1.1) < 1e-6 and routing.core_peak_mb(l_model_own, 19136) == routing.core_peak_mb(l_model, 19136)
      and abs(routing.core_peak_mb(l_model_own, 23296, True) - (11000.0 + (13000.0 - 11000.0) * (23296 - 19136) / (27456 - 19136)) * 1.1) < 1e-6,
      "L: an entry's own LoRA curve (measured with a LoRA) replaces the curve plus the allowance for a job with a LoRA, and a job without one reads the base curve as before",
      f"{routing.core_peak_mb(l_model_own, 19136, True)}, {routing.core_peak_mb(l_model_own, 23296, True)}")
check(routing.core_peak_mb({**l_model, "core_peak_mb_adapters": "no"}, 6656, True) is None
      and routing.core_peak_mb({**l_model, "core_peak_mb_adapters": []}, 6656, True) == routing.core_peak_mb(l_model, 6656, True),
      "L: a LoRA curve that is not a usable curve reads as no rule, and an empty one falls back to the curve plus the allowance")
l_path = l_manifest(l_entry(l_model))
l_paths = [l_path]
try:
    plain, with_lora = l_decide(l_path, 361), l_decide(l_path, 361, L_LORA)
    check(plain.mode == "hybrid" and with_lora.mode == "legacy" and "plus 400 MB for the job's LoRA" in with_lora.reason and "12,540 MB" in with_lora.reason
          and "12,300 MB cap" in with_lora.reason,
          "L: 361 frames fit the 12,300 MB card without an adapter (12,100 MB) and go to the worker with one (12,540 MB), and the reason names the LoRA's 400 MB",
          f"{plain.mode}, {with_lora.mode}: {with_lora.reason[:220]}")
    limit = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=l_path)
    limit_lora = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, adapters=True, manifest_path=l_path)
    check(limit is not None and limit_lora is not None and limit["max_frames"] == 377 and limit_lora["max_frames"] == 329 and limit["limited_by"] == limit_lora["limited_by"] == "card",
          "L: the readout finds 377 frames without an adapter and 329 with one on that card, and says the card stopped it (not a ceiling)",
          f"{(limit or {}).get('max_frames')} / {(limit_lora or {}).get('max_frames')}, {(limit or {}).get('limited_by')}")
    check(limit is not None and limit["max_seconds"] == round(377 / 24.0, 2) and limit["cap_mb"] == 12300 and limit.get("tokens") == routing.stage2_tokens(832, 512, 377)
          and limit_lora is not None and limit_lora["expected_peak_mb"] <= 12300 and limit["expected_peak_mb"] <= 12300,
          "L: the readout carries the seconds, the cap, the tokens and the expected peak at its answer (under the cap, for the job with a LoRA too)",
          json.dumps({k: (limit or {}).get(k) for k in ("max_seconds", "cap_mb", "tokens", "expected_peak_mb")}))
    boundary = []
    for label, found, lora_inputs in (("without", limit, None), ("with", limit_lora, L_LORA)):
        at, over = l_decide(l_path, found["max_frames"], lora_inputs), l_decide(l_path, found["max_frames"] + L_CLIP["frame_step"], lora_inputs)
        boundary.append((label, at.mode, over.mode))
    check(all(at == "hybrid" and over == "legacy" for _label, at, over in boundary),
          "L: route_for grants the readout's answer and refuses the next frame step, for a job without a LoRA and for one with a LoRA (one rule, two readers)",
          str(boundary))
    check(limit_lora["max_frames"] < limit["max_frames"] and limit["next_refusal"] and "MB cap" in limit["next_refusal"],
          "L: a LoRA shortens the clip the card can take, and the readout keeps the sentence that stopped the next frame step")
    # the entry with a token ceiling under the card's reach: the ceiling stops it, and the readout says so
    ceil_path = l_manifest(l_entry(l_model, max_stage2_tokens=routing.stage2_tokens(832, 512, 121)))
    l_paths.append(ceil_path)
    ceiled = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=ceil_path)
    check(ceiled is not None and ceiled["max_frames"] == 121 and ceiled["limited_by"] == "ceiling",
          "L: an entry whose token ceiling is lower than the card's reach is stopped by the ceiling, and the readout says ceiling", json.dumps(ceiled)[:200])
    # an entry with neither: nothing limits it, the answer is the search's own upper bound and says none
    free_path = l_manifest(l_entry(None))
    l_paths.append(free_path)
    free = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=free_path, upper_frames=481)
    check(free is not None and free["limited_by"] == "none" and free["max_frames"] == 481 and free["next_refusal"] is None,
          "L: an entry with no ceiling and no model is limited by nothing (the readout stops at its own bound and says none)", json.dumps(free)[:200])
    # no entry on this cell, an entry below the minimum, and a family with no clip grid: nothing native to measure
    other_cell = l_manifest(l_entry(l_model, capability_cell="windows+gfx1100" if NV_CELL != "windows+gfx1100" else "linux+sm120+single"))
    low = l_manifest(l_entry(l_model, qualification="build_verified"))
    l_paths += [other_cell, low]
    check(routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=other_cell) is None
          and routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=low) is None
          and routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, None, manifest_path=l_path) is None,
          "L: no entry on this cell, an entry below the table's minimum or a family with no clip grid answers None (nothing native to read a limit from)")
    # a job whose LoRA the route does not take at all: the entry accepts no adapters, or the job pairs a LoRA with a held last picture
    no_adapters = l_manifest(l_entry(l_model, accepts={"kind": "two_stage", "adapters": False}))
    pair = l_manifest(l_entry(l_model, accepts={"kind": "two_stage", "adapters": True, "last_frame": True}))
    l_paths += [no_adapters, pair]
    refused = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, adapters=True, manifest_path=no_adapters)
    paired = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, adapters=True, last_frame=True, manifest_path=pair)
    last_only = routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, last_frame=True, manifest_path=pair)
    check(refused is not None and refused["max_frames"] is None and refused["limited_by"] == "adapters" and "does not take a LoRA" in refused["next_refusal"]
          and paired is not None and paired["max_frames"] is None and paired["limited_by"] == "adapters" and "first or last picture" in paired["next_refusal"]
          and last_only is not None and last_only["limited_by"] == "card" and last_only["last_frame"] is True and 0 < last_only["max_frames"] < 377
          and l_decide(no_adapters, 41, L_LORA).mode == "legacy",
          "L: a LoRA the route does not take (the entry accepts none, or it comes with a last picture) reads as no clip, limited by adapters; a last picture alone still reads a limit, shorter by its guide",
          json.dumps({"refused": (refused or {}).get("limited_by"), "paired": (paired or {}).get("limited_by"), "last_only": (last_only or {}).get("max_frames")}))
    # mutants: the rule that ignores the job's LoRA grants the 361-frame clip the card cannot hold, and a model whose allowance is zero finds one limit for both
    no_lora = l_manifest(l_entry({**l_model, "adapter_mb": 0.0}))
    l_paths.append(no_lora)
    same = (routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, manifest_path=no_lora),
            routing.native_clip_limit("ltx25_distilled", L_CARD, 832, 512, L_CLIP, adapters=True, manifest_path=no_lora))
    check(l_decide(no_lora, 361, L_LORA).mode == "hybrid" and same[0]["max_frames"] == same[1]["max_frames"] == 377,
          "L: MUTANT: an allowance of zero grants the LoRA job the clip and finds one limit for both (so the refusal above is the allowance's)")
finally:
    for l_p in l_paths:
        try:
            os.unlink(l_p)
        except OSError:
            pass
if NV_CELL == "linux+sm120+single":
    shipped_path = str(routing.MANIFEST_PATH)
    fast = routing.native_clip_limit("h3_fasth3_omni", CARD_16, 832, 480, eb.clip_spec("h3_fasth3_omni"), manifest_path=shipped_path)
    fast_8 = routing.native_clip_limit("h3_fasth3_omni", CARD_8, 832, 480, eb.clip_spec("h3_fasth3_omni"), manifest_path=shipped_path)
    ltx = routing.native_clip_limit("ltx25_distilled", CARD_16, 832, 512, eb.clip_spec("ltx25_distilled"), manifest_path=shipped_path)
    check(fast is not None and fast["max_frames"] == 192 and fast["limited_by"] == "ceiling" and ltx is not None and ltx["max_frames"] == 481 and ltx["limited_by"] == "ceiling",
          "L: the shipped entries read as their baselines say: FastH3 stops at 192 frames (8.0 s) and the distilled LTX at 481 (20 s), both on the token ceiling of a 16 GB card",
          f"{(fast or {}).get('max_frames')} {(fast or {}).get('limited_by')}, {(ltx or {}).get('max_frames')} {(ltx or {}).get('limited_by')}")
    check(fast_8 is not None and fast_8["max_frames"] < 192 and fast_8["limited_by"] == "card",
          "L: on an 8 GB-class card the same FastH3 entry is stopped earlier, by the card's cap", f"{(fast_8 or {}).get('max_frames')} {(fast_8 or {}).get('limited_by')}")
    check(routing.native_clip_limit("wan22", CARD_16, 832, 480, eb.clip_spec("wan22"), manifest_path=shipped_path) is None,
          "L: a family with no native entry answers None")
    fast_lora = routing.native_clip_limit("h3_fasth3_omni", CARD_16, 832, 480, eb.clip_spec("h3_fasth3_omni"), adapters=True, manifest_path=shipped_path)
    ltx_lora = routing.native_clip_limit("ltx25_distilled", CARD_16, 832, 512, eb.clip_spec("ltx25_distilled"), adapters=True, manifest_path=shipped_path)
    check(fast_lora is not None and fast_lora["limited_by"] == "adapters" and fast_lora["max_frames"] is None
          and ltx_lora is not None and ltx_lora["max_frames"] == 481 and ltx_lora["limited_by"] == "ceiling",
          "L: shipped, the engine takes no LoRA on FastH3 (reads as no clip) and the distilled LTX with a LoRA still reads its 481 frame ceiling",
          f"{(fast_lora or {}).get('limited_by')}, {(ltx_lora or {}).get('max_frames')} {(ltx_lora or {}).get('limited_by')}")
else:
    print(f"[SKIP] L: the shipped limits need a Linux host (this one reads {NV_CELL})")

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)
