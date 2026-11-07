"""Z-671 receipt key (Argon msg-568): the FastH3 result names the cleaned reference pictures the pipeline was handed.

The receipt named only the uploaded bytes (``conditioning_inputs.image_refs``), and the removal left no mark in the result.
Now ``_h3_reference_inputs`` records on the job the count and a sha256 of each cleaned picture's RGB pixel bytes, the H3
result carries them, and ``feature_outcome`` copies them into ``features``. The removal itself is stubbed here, so the probe
needs no rembg session and no card.

    A  FastH3 with two uploads: the record names two hashes, each the sha256 of the cleaned picture, and no upload's hash
    B  the hashes come in the order the pictures reach the pipeline
    C  FastH3 with no reference: count 0 and an empty list, and the removal does not run
    D  another H3 family with a reference: no record on the job, (None, 100), and no removal
    E  feature_outcome copies both keys from a result that has them and adds nothing when it has not
    F  source pins: the record is set once in _h3_reference_inputs, the H3 result spreads it once, the copy list names both keys

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_fasth3_removal_receipt.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from PIL import Image  # noqa: E402

from app.engine import engine_bridge as eb  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def rgb_sha(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def solid(color, size=(64, 48)) -> Image.Image:
    return Image.new("RGB", size, color)


def main() -> int:
    bridge_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    real_remove = eb._remove_reference_backgrounds
    upload_a, upload_b = solid((200, 10, 10)), solid((10, 10, 200))
    cleaned_a, cleaned_b = solid((255, 255, 255)), solid((30, 160, 40))     # what the removal hands back, distinct per picture
    refs = {"image_refs": [b64(upload_a), b64(upload_b)]}

    def fake_remove(pictures):
        return [cleaned_a, cleaned_b][: len(pictures)]

    def boom(pictures):
        raise AssertionError("the removal must not run here")

    try:
        print("A FastH3, two uploads")
        eb._remove_reference_backgrounds = fake_remove
        job = dict(refs)
        pictures, size = eb._h3_reference_inputs(job, "h3_fasth3_omni")
        rec = job.get("_reference_record")
        check(rec == {"reference_removal_count": 2, "reference_cleaned_sha256": [rgb_sha(cleaned_a), rgb_sha(cleaned_b)]},
              "A the record names two hashes, each the sha256 of the cleaned picture's RGB bytes")
        check(rec is not None and rgb_sha(upload_a) not in rec["reference_cleaned_sha256"]
              and rgb_sha(upload_b) not in rec["reference_cleaned_sha256"],
              "A the record names no upload: neither upload's hash appears")
        check(pictures is not None and len(pictures) == 2 and pictures[0] is cleaned_a and pictures[1] is cleaned_b and size == 100,
              "A the pipeline is still handed the cleaned pictures and the default rescale 100")

        print("B order")
        check(rec is not None and [rgb_sha(p) for p in pictures] == rec["reference_cleaned_sha256"],
              "B the hashes come in the order the pictures reach the pipeline")

        print("C no reference")
        eb._remove_reference_backgrounds = boom
        job = {}
        got = eb._h3_reference_inputs(job, "h3_fasth3_omni")
        check(got == (None, 100) and job.get("_reference_record") == {"reference_removal_count": 0, "reference_cleaned_sha256": []},
              "C no reference: (None, 100), count 0, an empty list, and the removal does not run")

        print("D other family")
        job = dict(refs)
        got = eb._h3_reference_inputs(job, "h3_eros")
        check(got == (None, 100) and "_reference_record" not in job,
              "D h3_eros with a reference: (None, 100), no record on the job, and no removal")

        print("E feature_outcome")
        out = eb.feature_outcome("h3_fasth3_omni", {}, {"reference_removal_count": 2,
                                                        "reference_cleaned_sha256": ["a" * 64, "b" * 64]})
        check(out.get("reference_removal_count") == 2 and out.get("reference_cleaned_sha256") == ["a" * 64, "b" * 64],
              "E feature_outcome copies both keys from a result that has them")
        out = eb.feature_outcome("h3_eros", {}, {"prompt_enhancer_applied": False})
        check("reference_removal_count" not in out and "reference_cleaned_sha256" not in out,
              "E a result without the keys gets none")

        print("F source pins")
        check(bridge_src.count('job["_reference_record"] = _reference_record(pictures)') == 1,
              "F the record is set once, in _h3_reference_inputs")
        check(bridge_src.count('**(job.get("_reference_record") or {})') == 1,
              "F the H3 result spreads the record once")
        # the two keys sit next to each other inside feature_outcome's body; what follows them (Z-677's skip_stage_2)
        # does not matter, so the pin no longer anchors on the closing "):" of the copy list
        fo_start = bridge_src.find("def feature_outcome(")
        fo_end = bridge_src.find("\ndef ", fo_start + 1) if fo_start != -1 else -1
        fo_body = bridge_src[fo_start:fo_end if fo_end != -1 else None] if fo_start != -1 else ""
        check(fo_start != -1 and '"reference_removal_count", "reference_cleaned_sha256"' in fo_body,
              "F the feature_outcome copy list names both keys, adjacent, inside the function")
    finally:
        eb._remove_reference_backgrounds = real_remove

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for name in FAILS:
            print("  -", name)
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
