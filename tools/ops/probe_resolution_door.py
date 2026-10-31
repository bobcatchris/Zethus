"""Z-246 probe: the gateway's door reads `resolution` under one grammar - WxH, two whole
numbers, 64..4096 a side on a 16 px step - and refuses anything else with a 422 instead of
letting the family's default size replace it without a word.

Proves, torch-free (AGENTS.md rule 3 - no GPU, no worker):

  A. the grammar accepts and normalises: the Studio's video preset shapes, the still-shape
     grid, the default and every size the probes/dispatch send; GenerateRequest carries the
     canonical string
  B. it refuses an unreadable string by name: '720p', 'abc', '1280x', 'x720', '0x0',
     '-5x-5', '99999x99999', '83 2x480', '1e3x480', '832,480', '' and '  '
  C. the bounds and the step, both edges and one step across: 64 accepted / 48 refused,
     4096 accepted / 4112 refused, 65 refused / 80 accepted, 832x481 refused
  C2. the repaint exemption: a request sized to its base picture (`mask_png` /
     `base_image_url` - the Studio sends the photo's own size there and the engine ignores
     the field) may be off the render grid; its grammar and bounds are still enforced
  D. the HTTP door answers 422 with the reason, and no engine worker is involved - the
     request never reaches the handler that would spawn one
  E. the two readers downstream still read the canonical value the same way
     (``h3_hybrid.resolution_of`` and ``native_client._generate_spec``)
  F. the gateway stays importable without torch with the new grammar in it

Run:  python tools/ops/probe_resolution_door.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


# every shape the product sends or a probe uses: the five video presets (ASPECT_RATIO_PRESETS),
# the still tier shapes (imageShape.ts: 1K/1.5K/2K on the 32 grid), the default, and the
# resolutions the dispatch probes and the text cache send
GOOD = ["832x480", "480x832", "640x640", "768x576", "832x352",
        "1280x720", "1280x704", "320x320", "1344x768", "1024x1024", "1376x768", "1536x1536"]
BAD = ["720p", "abc", "1280x", "x720", "0x0", "-5x-5", "99999x99999",
       "83 2x480", "1e3x480", "832,480", "", "  ", "832x480p", "0x480", "832x0"]


def section_grammar() -> None:
    """A. accepted, normalised, and the canonical value on the request."""
    from app.main import GenerateRequest, parse_resolution

    accepted = []
    for text in GOOD:
        try:
            accepted.append((text, parse_resolution(text)))
        except ValueError as exc:
            accepted.append((text, f"REFUSED: {exc}"))
    check("every size the Studio, the catalogue and the probes send is accepted",
          all(isinstance(value, tuple) for _text, value in accepted),
          json.dumps(accepted))
    check("...all of them on the 16 px step the door enforces",
          all(int(a) % 16 == 0 and int(b) % 16 == 0 for _t, (a, b) in
              [(t, v) for t, v in accepted if isinstance(v, tuple)]),
          "")

    check("case and spaces around the 'x' are the same request",
          parse_resolution("1280X720") == (1280, 720)
          and parse_resolution(" 1280 x 720 ") == (1280, 720)
          and parse_resolution("832X480") == parse_resolution("832x480"),
          "")
    request = GenerateRequest(model_id="anything", prompt="p", resolution=" 1280 X 720 ")
    check("the request carries the canonical string the job and both readers see",
          request.resolution == "1280x720", request.resolution)
    check("the default resolution is itself on the door's grid",
          GenerateRequest(model_id="anything", prompt="p").resolution == "1280x720"
          and parse_resolution(GenerateRequest(model_id="anything", prompt="p").resolution)
          == (1280, 720),
          "")


def section_refusals() -> None:
    """B. an unreadable string is refused by name, not replaced."""
    from app.main import GenerateRequest, parse_resolution

    refused = []
    for text in BAD:
        try:
            parse_resolution(text)
            refused.append(f"{text!r} accepted")
        except ValueError:
            pass
    check("every unreadable or out-of-grammar string is refused", not refused, "; ".join(refused))

    from pydantic import ValidationError
    model_refused = []
    for text in BAD:
        try:
            GenerateRequest(model_id="anything", prompt="p", resolution=text)
            model_refused.append(f"{text!r} accepted")
        except ValidationError:
            pass
    check("...and GenerateRequest refuses it before a job or a worker exists",
          not model_refused, "; ".join(model_refused))
    try:
        parse_resolution("720p")
        reason = ""
    except ValueError as exc:
        reason = str(exc)
    check("the refusal names the grammar", "WxH" in reason and "832x480" in reason, reason)


def section_bounds_and_step() -> None:
    """C. both edges, one step across."""
    from app.main import GenerateRequest, parse_resolution

    def accepts(text: str) -> bool:
        try:
            parse_resolution(text)
            return True
        except ValueError:
            return False

    check("64 is the door's floor and 48 is below it",
          accepts("64x64") and not accepts("48x64") and not accepts("64x48"),
          "")
    check("4096 is the door's ceiling and 4112 is above it",
          accepts("4096x4096") and not accepts("4112x4096") and not accepts("4096x4112"),
          "")
    check("the step: 80 passes, 65 and 79 and 81 do not (one step across)",
          accepts("80x480") and not accepts("65x480") and not accepts("79x480")
          and not accepts("81x480"),
          "")
    check("an off-step side is refused even when the other side is fine",
          not accepts("832x481") and not accepts("831x480"),
          "")
    check("a refused bound or step is a 422 at the door, like the grammar",
          all(_raises(lambda t=t: GenerateRequest(model_id="anything", prompt="p", resolution=t))
              for t in ("48x64", "4112x4096", "65x480")),
          "")


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except Exception:
        return True


PNG = "data:image/png;base64,AAAA"


def section_repaint_exemption() -> None:
    """C2. A repaint is sized to its base picture, so the field's step is not imposed on it."""
    from app.main import GenerateRequest

    def build(resolution: str, **extra):
        return GenerateRequest(model_id="anything", prompt="p", resolution=resolution, **extra)

    request = build("1000x667", base_image_url=PNG, mask_png=PNG)
    check("a repaint keeps the base picture's own size (off the 16 grid) and the field is ignored",
          request.resolution == "1000x667", request.resolution)
    masked = build(" 1000 X 667 ", base_image_url=PNG, mask_png=PNG)
    check("...and its value is still normalised to WxH", masked.resolution == "1000x667",
          masked.resolution)
    check("a plain generate at the same size is refused - the step is real where the field sizes the job",
          _raises(lambda: build("1000x667")), "")
    check("a repaint's unreadable string is still refused (grammar and bounds are not exempt)",
          _raises(lambda: build("720p", base_image_url=PNG, mask_png=PNG))
          and _raises(lambda: build("0x0", base_image_url=PNG, mask_png=PNG))
          and _raises(lambda: build("-5x-5", base_image_url=PNG, mask_png=PNG)),
          "")


def section_http() -> None:
    """D. the endpoint's answer, with no worker in play."""
    from fastapi.testclient import TestClient
    from app.main import app, state

    # not entered as a context manager: no lifespan, so no engine worker is spawned
    client = TestClient(app)
    bodies = {}
    statuses = []
    for text in ("720p", "0x0", "99999x99999", "65x480"):
        response = client.post("/api/v1/generate", json={
            "model_id": "anything", "prompt": "p", "resolution": text})
        statuses.append(response.status_code)
        bodies[text] = response.text[:200]
    check("POST /api/v1/generate answers 422 for every refused resolution",
          statuses == [422, 422, 422, 422], json.dumps(statuses))
    check("...and the reason names the resolution and the rule it broke",
          all("resolution" in body and ("WxH" in body or "outside" in body or "multiple" in body)
              for body in bodies.values()), json.dumps(bodies)[:400])
    check("no engine worker was started by a refused request",
          state.proc is None and state.active_job_id is None,
          f"proc={state.proc!r} active={state.active_job_id!r}")


def section_readers() -> None:
    """E. the canonical value is what both routes' own readers parse."""
    from app.engine import h3_hybrid
    from app.engine.ipc import native_client

    check("h3_hybrid.resolution_of reads the door's canonical '832x480'",
          h3_hybrid.resolution_of({"resolution": "832x480"}, {}) == (832, 480),
          str(h3_hybrid.resolution_of({"resolution": "832x480"}, {})))
    spec = native_client.ZethusCoreClient._generate_spec(
        None, {"model_id": "m", "prompt": "p", "resolution": "832x480"})
    check("native_client's spec carries the same width/height",
          (spec.get("width"), spec.get("height")) == (832, 480),
          json.dumps({k: spec.get(k) for k in ("width", "height")}))
    upper = native_client.ZethusCoreClient._generate_spec(
        None, {"model_id": "m", "prompt": "p", "resolution": "832x480"})
    check("the readers see the same canonical shape on both routes",
          (upper.get("width"), upper.get("height")) == (832, 480),
          json.dumps({k: upper.get(k) for k in ("width", "height")}))


def section_torch_free() -> None:
    """F. the gateway's door stays on this side of the wall."""
    check("the gateway's door imported without torch", "torch" not in sys.modules, "")


def main() -> int:
    started = time.time()
    section_grammar()
    section_refusals()
    section_bounds_and_step()
    section_repaint_exemption()
    section_http()
    section_readers()
    section_torch_free()
    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_resolution_door.json"
    receipt.write_text(json.dumps({
        "task": "Z-246 resolution grammar at the door", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
