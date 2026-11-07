"""Z-668: the FastH3 reference picker reaches the Ref2VA pipeline as reference pictures, and no other family can take them.

Argon msg-528/530: FastH3 is the one family whose handler loads reference_mode=True. The studio's picker sends
``image_refs`` (image data URLs, at most 9) and ``image_refs_relative_size`` (50 to 400; the studio sends 100 on every
FastH3 job). The gateway refuses either field on any other family (422). The bridge hands the decoded pictures to the
pipeline's ``input_ref_images``, never to ``input_frames``, and every other family's call keeps the pipeline defaults
(None, 100).

  Section 1 (gateway, ``app.main``; no torch):
  A  FastH3 with two data-URL pictures and the size 100 passes; the size alone (no pictures) passes too
  B  h3_eros, h3_fl2va and wan22 with pictures, or with a size, are a 422: the picker is FastH3 only
  C  ten pictures are a 422 and nine pass; a picture that is not an image data URL is a 422
  D  a size outside 50..400 is refused by the request model; 50 and 400 pass
  E  a payload with no pictures and no size passes on every family (nothing to refuse)
  Section 2 (bridge, ``app.engine.engine_bridge``):
  F  a FastH3 job with two pictures and size 150 gives two PIL pictures and the size 150
  G  a FastH3 job with pictures and no size gives the size 100
  H  a FastH3 job with no pictures gives (None, 100)
  I  an h3_eros job that carries pictures gives (None, 100): other families never see the pictures
  Section 3 (source pins, read as text):
  J  the H3 branch calls _h3_reference_inputs once and passes input_ref_images and image_refs_relative_size to the
     pipeline.generate call of that branch; input_frames still carries the control clip
  K  the gateway calls check_image_refs once, and the job dict carries image_refs and image_refs_relative_size
  L  the request model bounds image_refs_relative_size at 50 and 400
  M  the pipeline's generate takes input_ref_images=None and image_refs_relative_size=100 (the defaults the other families get)
  Section 4 (studio source pins; the behaviour of referenceFields is in probe_engine_settings.mjs):
  N  the studio's reference family, the size bounds and referenceFields match the gateway's limits
  O  InspectorDeck spreads referenceFields at both run sites, outside the rack ternary (a run with pictures and no rack still sends them)
  P  gateway.ts puts image_refs and image_refs_relative_size on the body, once each
  Q  the rack mounts the picker, and the picker is gated to the reference families with a 50-to-400 slider in steps of 1
  R  the rack store starts with no pictures at size 100 and clear() resets both
  Section 5 (ipc routing, torch-free):
  S  a job with pictures is refused by the FastH3 hybrid route, which names image_refs, so the worker runs it; a job without keeps its route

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
from app.engine import engine_bridge as eb      # noqa: E402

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


def section_2() -> None:
    print("section 2: the bridge hands the pictures to the pipeline")
    url = picture_url()
    pictures, size = eb._h3_reference_inputs({"image_refs": [url, url], "image_refs_relative_size": 150}, "h3_fasth3_omni")
    check(isinstance(pictures, list) and len(pictures) == 2 and all(isinstance(p, Image.Image) for p in pictures) and size == 150,
          f"F two pictures and size 150 (got {len(pictures or [])} pictures, size {size})")
    _, size = eb._h3_reference_inputs({"image_refs": [url]}, "h3_fasth3_omni")
    check(size == 100, f"G pictures and no size give 100 (got {size})")
    none_pictures, size = eb._h3_reference_inputs({}, "h3_fasth3_omni")
    check(none_pictures is None and size == 100, f"H no pictures give (None, 100) (got {none_pictures}, {size})")
    eros_pictures, size = eb._h3_reference_inputs({"image_refs": [url], "image_refs_relative_size": 150}, "h3_eros")
    check(eros_pictures is None and size == 100, f"I h3_eros never sees the pictures (got {eros_pictures}, {size})")


def section_3() -> None:
    print("section 3: source pins")
    bridge = (ROOT / "backend/app/engine/engine_bridge.py").read_text(encoding="utf-8")
    main = (ROOT / "backend/app/main.py").read_text(encoding="utf-8")
    pipeline = (ROOT / "backend/engine/models/minimax_h3/pipeline.py").read_text(encoding="utf-8")

    check(bridge.count("ref_images, ref_size = _h3_reference_inputs(job, family)") == 1,
          "J the H3 branch calls _h3_reference_inputs exactly once")
    at = bridge.find("input_ref_images=ref_images, image_refs_relative_size=ref_size")
    call = bridge[bridge.rfind("pipeline.generate(", 0, at):at] if at >= 0 else ""
    check(bridge.count("input_ref_images=ref_images, image_refs_relative_size=ref_size") == 1
          and "input_frames=control" in call and "image_end=end" in call,
          "J the H3 pipeline.generate passes the references once, and input_frames still carries the control clip")
    check(main.count("check_image_refs(req, entry)") == 1
          and '"image_refs": req.image_refs' in main
          and '"image_refs_relative_size": req.image_refs_relative_size' in main,
          "K the gateway calls check_image_refs once, and the job dict carries both picker fields")
    check("image_refs_relative_size: int | None = Field(None, ge=50, le=400" in main,
          "L the request model bounds image_refs_relative_size at 50 and 400")
    check("input_ref_images=None," in pipeline and "image_refs_relative_size=100," in pipeline,
          "M the pipeline's generate defaults are input_ref_images=None and image_refs_relative_size=100")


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
    print("section 5: a job with pictures never runs on a core route (ipc routing)")
    from app.engine.ipc import routing as rt
    fasth3_entry = {"accepts": {"kind": "h3_staged"}}
    carried = rt.job_inputs({"model_id": "fasth3_omni", "image_refs": [picture_url()]})
    check(carried is not None and carried["image_refs"] is True, "S job_inputs carries image_refs as a flag")
    named = rt._refused_input(fasth3_entry, carried)
    check(named is not None and named[0] == "image_refs" and "image_refs" in named[2],
          f"S the FastH3 hybrid route refuses a job with pictures and names image_refs, so the job goes to the worker (got {named})")
    check("image_refs" in rt.GATEWAY_ONLY_INPUTS,
          "S image_refs is gateway-only, so the reason says the core would drop it without a trace")
    plain = rt.job_inputs({"model_id": "fasth3_omni"})
    check(plain["image_refs"] is False and rt._refused_input(fasth3_entry, plain) is None,
          "S a FastH3 job without pictures keeps its route (no regression)")


def main() -> int:
    print("Z-668 FastH3 reference picker probe")
    section_1()
    section_2()
    section_3()
    section_4()
    section_5()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
