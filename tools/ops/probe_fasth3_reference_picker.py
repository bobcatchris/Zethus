"""Z-668: the FastH3 reference picker reaches the core as reference pictures, and no other family can take them.

Argon msg-528/530: FastH3 is the one family that takes reference pictures. The studio's picker sends ``image_refs``
(image data URLs, at most 9) and ``image_refs_relative_size`` (50 to 400; the studio sends 100 on every FastH3 job).
The gateway refuses either field on any other family (422). The pictures used to be handed to the Python Ref2VA
pipeline's ``input_ref_images``; that pipeline is deleted (handoff 2026-12-20) and the FastH3 core route declares
``accepts.image_refs`` and stages them itself (Z-831).

  Section 1 (gateway, ``app.main``; no torch):
  A  FastH3 with two data-URL pictures and the size 100 passes; the size alone (no pictures) passes too
  B  h3_eros, h3_fl2va and wan22 with pictures, or with a size, are a 422: the picker is FastH3 only
  C  ten pictures are a 422 and nine pass; a picture that is not an image data URL is a 422
  D  a size outside 50..400 is refused by the request model; 50 and 400 pass
  E  a payload with no pictures and no size passes on every family (nothing to refuse)
  Section 3 (source pins, read as text):
  K  the gateway calls check_image_refs once, and the job dict carries image_refs and image_refs_relative_size
  L  the request model bounds image_refs_relative_size at 50 and 400
  Section 4 (studio source pins; the behaviour of referenceFields is in probe_engine_settings.mjs):
  N  the studio's reference family, the size bounds and referenceFields match the gateway's limits
  O  InspectorDeck spreads referenceFields at both run sites, outside the rack ternary (a run with pictures and no rack still sends them)
  P  gateway.ts puts image_refs and image_refs_relative_size on the body, once each
  Q  the rack mounts the picker, and the picker is gated to the reference families with a 50-to-400 slider in steps of 1
  R  the rack store starts with no pictures at size 100 and clear() resets both
  Section 5 (ipc routing, torch-free):
  S  a job with pictures passes a FastH3 route that declares accepts.image_refs and is refused by one that does not, which names
     image_refs; a job without pictures keeps either route

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_fasth3_reference_picker.py
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from PIL import Image                           # noqa: E402
from fastapi import HTTPException               # noqa: E402

from app import main as gateway                 # noqa: E402

FAILS: list[str] = []
FASTH3 = {"engine_family": "h3_fasth3_omni"}
EROS = {"engine_family": "h3_eros"}
FL2VA = {"engine_family": "h3_fl2va"}
WAN = {"engine_family": "wan22"}


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def picture_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 40, 40)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def request(**fields):
    return gateway.GenerateRequest(model_id="fasth3_omni", prompt="p", **fields)


def passes(fn) -> bool:
    try:
        fn()
    except Exception:
        return False
    return True


def refused(fn) -> bool:
    try:
        fn()
    except HTTPException as exc:
        return exc.status_code == 422
    except Exception:
        return False
    return False


def section_1() -> None:
    print("section 1: the gateway refuses what the pipeline cannot take (torch-free)")
    url = picture_url()
    check(passes(lambda: gateway.check_image_refs(request(image_refs=[url, url], image_refs_relative_size=100), FASTH3))
          and passes(lambda: gateway.check_image_refs(request(image_refs_relative_size=100), FASTH3)),
          "A FastH3 takes two pictures at size 100, and the size alone")
    check(all(refused(lambda e=entry: gateway.check_image_refs(request(image_refs=[url], image_refs_relative_size=100), e))
              for entry in (EROS, FL2VA, WAN))
          and all(refused(lambda e=entry: gateway.check_image_refs(request(image_refs_relative_size=100), e))
                  for entry in (EROS, FL2VA, WAN)),
          "B h3_eros, h3_fl2va and wan22 are a 422 for pictures and for a size (FastH3 only)")
    check(refused(lambda: gateway.check_image_refs(request(image_refs=[url] * 10, image_refs_relative_size=100), FASTH3))
          and passes(lambda: gateway.check_image_refs(request(image_refs=[url] * 9, image_refs_relative_size=100), FASTH3)),
          "C ten pictures are a 422 and nine pass")
    check(refused(lambda: gateway.check_image_refs(request(image_refs=["https://example.com/a.png"]), FASTH3))
          and refused(lambda: gateway.check_image_refs(request(image_refs=["data:text/plain;base64,AAAA"]), FASTH3)),
          "C a picture that is not an image data URL is a 422")
    check(not passes(lambda: request(image_refs_relative_size=49))
          and not passes(lambda: request(image_refs_relative_size=401))
          and passes(lambda: request(image_refs_relative_size=50))
          and passes(lambda: request(image_refs_relative_size=400)),
          "D the size is refused below 50 and above 400 by the request model; 50 and 400 pass")
    check(all(passes(lambda e=entry: gateway.check_image_refs(request(), e)) for entry in (FASTH3, EROS, WAN)),
          "E a payload with no pictures and no size passes on every family")


def section_3() -> None:
    print("section 3: source pins")
    bridge = (ROOT / "backend/app/engine/engine_bridge.py").read_text(encoding="utf-8")
    main = (ROOT / "backend/app/main.py").read_text(encoding="utf-8")

    check(main.count("check_image_refs(req, entry)") == 1
          and '"image_refs": req.image_refs' in main
          and '"image_refs_relative_size": req.image_refs_relative_size' in main,
          "K the gateway calls check_image_refs once, and the job dict carries both picker fields")
    check("image_refs_relative_size: int | None = Field(None, ge=50, le=400" in main,
          "L the request model bounds image_refs_relative_size at 50 and 400")


def section_4() -> None:
    print("section 4: the studio sends what the gateway takes (source pins)")
    conditioning = (ROOT / "frontend/src/lib/conditioning.ts").read_text(encoding="utf-8")
    deck = (ROOT / "frontend/src/components/inspector/InspectorDeck.tsx").read_text(encoding="utf-8")
    gw = (ROOT / "frontend/src/lib/gateway.ts").read_text(encoding="utf-8")
    picker = (ROOT / "frontend/src/components/inspector/ReferencePicker.tsx").read_text(encoding="utf-8")
    rack = (ROOT / "frontend/src/components/inspector/ConditioningRack.tsx").read_text(encoding="utf-8")
    store = (ROOT / "frontend/src/store/useRackStore.ts").read_text(encoding="utf-8")

    check('new Set(["h3_fasth3_omni"])' in conditioning and "export function referenceFields(" in conditioning
          and "REFERENCE_SIZE_MIN = 50" in conditioning and "REFERENCE_SIZE_MAX = 400" in conditioning
          and "MAX_IMAGE_REFS = 9" in conditioning,
          "N the studio's reference family, size bounds and picture cap match the gateway's limits")
    check(deck.count("...referenceFields(") == 2
          and "referenceFields(selectedModel?.engine_family ?? null, rackRefs, rackRefSize, imagesRefused)" in deck
          and "referenceFields(runModel?.engine_family ?? null, rackRefs, rackRefSize, runImagesRefused)" in deck,
          "O InspectorDeck spreads referenceFields at both run sites, outside the rack ternary")
    check(gw.count("body.image_refs = call.imageRefs") == 1
          and gw.count("body.image_refs_relative_size = call.imageRefsRelativeSize") == 1,
          "P gateway.ts puts image_refs and image_refs_relative_size on the body, once each")
    check(rack.count("<ReferencePicker family={family} disabled={imagesRefused} />") == 1
          and "if (!takesReferencePictures(family)) return null;" in picker
          and 'type="range"' in picker and "min={REFERENCE_SIZE_MIN}" in picker and "max={REFERENCE_SIZE_MAX}" in picker
          and "step={1}" in picker,
          "Q the rack mounts the picker, which shows for the reference families only, with a 50-to-400 slider in steps of 1")
    check(store.count("refImages: []") == 2 and store.count("refSize: 100") == 2,
          "R the rack store starts with no pictures at size 100, and clear() resets both")


def section_5() -> None:
    print("section 5: a job with pictures runs on a FastH3 core route that declares the pictures (ipc routing)")
    from app.engine.ipc import routing as rt
    carried = rt.job_inputs({"model_id": "fasth3_omni", "image_refs": [picture_url()]})
    check(carried is not None and carried["image_refs"] is True, "S job_inputs carries image_refs as a flag")
    taking = rt._refused_input({"accepts": {"kind": "h3_staged", "image_refs": True}}, carried)
    check(taking is None, f"S a FastH3 route that declares accepts.image_refs takes the job with pictures (got {taking})")
    named = rt._refused_input({"accepts": {"kind": "h3_staged"}}, carried)
    check(named is not None and named[0] == "image_refs" and "image_refs" in named[2],
          f"S a route without the declaration is refused and names image_refs (got {named})")
    check("image_refs" in rt.GATEWAY_ONLY_INPUTS,
          "S image_refs is gateway-only, so the reason says the core would drop it without a trace")
    plain = rt.job_inputs({"model_id": "fasth3_omni"})
    check(plain["image_refs"] is False and rt._refused_input({"accepts": {"kind": "h3_staged"}}, plain) is None,
          "S a FastH3 job without pictures keeps either route (no regression)")


def main() -> int:
    print("Z-668 FastH3 reference picker probe")
    section_1()
    section_3()
    section_4()
    section_5()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
