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
check(routing.h3_tokens(832, 480, 175) + served["text_tokens"] == served["packed_tokens"] == 20904,
      "G: the frozen workload's count plus its prompt's tokens is the core's own staged packed_tokens (20,904, the baseline's receipt)",
      f"{routing.h3_tokens(832, 480, 175)} + {served['text_tokens']} against {served['packed_tokens']}")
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
check(nv_entry is not None and nv_entry.get("max_h3_tokens") == baseline["bounds"]["h3_tokens_ceiling"] == FROZEN_TOKENS and nv_entry.get("ceiling_reason"),
      "G: the shipped linux+sm120+single entry carries the ceiling its baseline names, the frozen workload's own count, and the reason",
      str((nv_entry or {}).get("max_h3_tokens")))
check(nv_entry is not None and nv_entry.get("qualification") == "e2e_verified" and (nv_entry.get("accepts") or {}).get("kind") == "h3_staged"
      and nv_entry.get("hybrid_components") == H3_SPLIT,
      "G: the ceiling and the promotion are one entry (e2e_verified, the staged job, the AMD cell's split)")
check(amd_entry is not None and "max_h3_tokens" not in amd_entry, "G: the AMD cell's entry carries no H3 ceiling (its behaviour is as before)")
if NV_CELL == "linux+sm120+single":
    shipped_at = decide_h3(str(routing.MANIFEST_PATH), FROZEN)
    shipped_over = decide_h3(str(routing.MANIFEST_PATH), {"width": 832, "height": 480, "frames": 192})
    check(shipped_at.mode == "hybrid" and shipped_over.mode == "legacy" and "20,874" in shipped_over.reason,
          "G: the shipped manifest routes the frozen workload hybrid on this host and one frame step over it to the worker", shipped_over.reason[:150])
else:
    print(f"[SKIP] G: the shipped linux+sm120+single decision needs a Linux host (this one reads {NV_CELL})")

shape = eb._job_shape({"resolution": "832x480", "frames": 174}, "h3_fasth3_omni")
check(shape == {"width": 832, "height": 480, "frames": 175}, "G: an H3 job's frames snap onto the 5 + 17k ladder before the ceiling reads them", str(shape))

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)
