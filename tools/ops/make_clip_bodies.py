"""Z-349: the four 30-second clip request bodies, built and validated offline (no server).

The long window's four clips are 832x512, 512x832, 640x640 and 768x576, each 721 frames - LTX's 30 s
at 24 fps. Nothing built those bodies, so the first job would have been submitted by hand.

**Two of the row's five facts are not request fields, and the bodies say so rather than pretend:**
- **Profile 4** is chosen server-side by `config.set_profile_for_kind` (video -> Profile 4,
  AGENTS.md rule 6); `GenerateRequest` has no field for it, so the run's profile is checked from the
  **receipt**, not from the body.
- **24 fps** is the family's native rate (`engine_bridge.clip_spec`), also not a request field.

So the bodies carry what the model has: the size, 721 frames, one cold prompt (job 1 is the first
time the cache sees it; jobs 2 to 4 reuse the same text), a fixed seed, and the model id.

Validation is offline and strict in both directions: every key must be a real `GenerateRequest`
field (an invented key is caught, because pydantic would otherwise ignore it), and then the whole
body must validate.

    python tools/ops/make_clip_bodies.py            # writes Temp/legg/clips/*.json and validates
    python tools/ops/make_clip_bodies.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "Temp" / "legg" / "clips"

# the four clips of the long window, in the order the session runs them
SIZES = ("832x512", "512x832", "640x640", "768x576")
FRAMES = 721
SEED = 424242
# the prompt is cold for job 1 and reused by 2 to 4 on purpose: the same text is what makes the
# second job a warm-cache run, which is the case Z-343's residue showed up in
PROMPT = ("a single red rubber ball resting on a weathered wooden table, soft window light from the "
          "left, dust motes in the air, the camera holds still and the ball does not move")


def body_for(size: str, model_id: str) -> dict:
    width, height = (int(part) for part in size.lower().split("x"))
    return {
        "model_id": model_id,
        "prompt": PROMPT,
        "negative_prompt": "",          # the LTX route runs guidance 1.0, where a negative is ignored
        "resolution": f"{width}x{height}",
        "frames": FRAMES,
        "seed": SEED,
        "format": "h264",
        "camera_motion": "static",
    }


def validate(bodies: dict[str, dict]) -> list[str]:
    """Problems with the four bodies: an invented key, or a body the model refuses."""
    from app.main import GenerateRequest

    fields = set(GenerateRequest.model_fields)
    problems: list[str] = []
    for size, body in bodies.items():
        unknown = sorted(set(body) - fields)
        if unknown:
            problems.append(f"{size}: keys that are not GenerateRequest fields: {unknown}")
        try:
            req = GenerateRequest.model_validate(body)
        except Exception as exc:                      # pydantic's sentence names the field and rule
            problems.append(f"{size}: the model refused the body: {exc}")
            continue
        if req.frames != FRAMES:
            problems.append(f"{size}: frames came back as {req.frames}, not {FRAMES}")
        if req.resolution != size:
            problems.append(f"{size}: resolution came back as {req.resolution!r}")
    return problems


def _self_test() -> int:
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f" -- {detail}"))
        failures += 0 if ok else 1

    good = {size: body_for(size, "ltx-2.5-22b-distilled_diffusion_model_int8_convrot") for size in SIZES}
    check("the four real bodies validate", validate(good) == [], str(validate(good))[:160])

    mutant = dict(good)
    mutant["832x512"] = {**good["832x512"], "memory_profile": 4}
    check("MUTANT: an invented key (memory_profile) is caught rather than ignored",
          any("not GenerateRequest fields" in p for p in validate(mutant)), str(validate(mutant))[:140])

    mutant2 = dict(good)
    mutant2["512x832"] = {**good["512x832"], "frames": 4096}
    check("MUTANT: a frame count over the bound is refused by the model",
          any("refused the body" in p for p in validate(mutant2)), str(validate(mutant2))[:140])

    mutant3 = dict(good)
    mutant3["640x640"] = {**good["640x640"], "resolution": "640by640"}
    check("MUTANT: a resolution the model does not parse is refused",
          any("640by640" in p or "refused" in p for p in validate(mutant3)), str(validate(mutant3))[:140])

    print(f"\n[self-test] {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-349: the four clip request bodies, validated offline")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-id", default="ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
                    help="the native-qualified LTX id the clip session runs")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()

    bodies = {size: body_for(size, args.model_id) for size in SIZES}
    problems = validate(bodies)
    OUT.mkdir(parents=True, exist_ok=True)
    for size, body in bodies.items():
        name = f"clip_{size.replace('x', '_')}_{FRAMES}.json"
        (OUT / name).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    print(f"Z-349: {len(bodies)} bodies for {', '.join(SIZES)} at {FRAMES} frames, seed {SEED}")
    print(f"  written to {OUT} (one file per size)")
    print(f"  model_id {args.model_id}")
    print("  Profile 4 and 24 fps are NOT request fields: the profile is chosen server-side "
          "(video -> Profile 4) and 24 fps is the family's rate, so both are read from the receipt")
    for problem in problems:
        print(f"[FAIL] {problem}")
    if not problems:
        print("[PASS] every body validates as GenerateRequest with no invented keys")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
