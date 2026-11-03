#!/usr/bin/env python
"""CPU probe for the still-image facts in tools/ops/run_generation_test.py (Z-385): a missing numpy is a failed check that says so.

The 2026-11-02 smoke ran the runner with the PATH interpreter, which has no numpy. probe_image left std_luma out of the facts and the
"image has tonal content" check read facts["std_luma"], so the runner died with a KeyError in the middle of a judged job instead of
reporting that the spread was not measured. No gateway, no GPU, no model.

    python tools/ops/probe_runner_image_facts.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import run_generation_test as R  # noqa: E402

PASS = 0
FAIL = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def main() -> int:
    verdict = R.tonal_content_verdict
    check("a measured spread above 3 passes and is reported", verdict({"std_luma": 12.5}) == (True, "luma std 12.5"))
    check("a flat still fails with its spread", verdict({"std_luma": 1.0}) == (False, "luma std 1.0"))
    try:
        ok, detail = verdict({"numpy_missing": True})
        check("no numpy: a failed check that says why (no KeyError), naming the project's interpreter",
              ok is False and "numpy is not importable" in detail and "backend" in detail and "python.exe" in detail, detail)
    except Exception as exc:                                    # noqa: BLE001
        check("no numpy: a failed check that says why (no KeyError)", False, f"{type(exc).__name__}: {exc}")

    # the mutant is the old line: it indexes the key probe_image leaves out, so the case above has to see a KeyError from it
    old = lambda facts: (facts["std_luma"] > 3.0, f"luma std {facts['std_luma']}")           # noqa: E731
    try:
        old({"numpy_missing": True})
        bites = False
    except KeyError:
        bites = True
    check("mutant (the old facts[\"std_luma\"] read) raises on the no-numpy facts, so the case bites", bites)

    try:
        from PIL import Image
    except ImportError:
        print("SKIP  probe_image on a real file: Pillow is not importable in this interpreter")
        print(f"\n[{PASS} PASS / {FAIL} FAIL]")
        return 0 if FAIL == 0 else 1
    scratch_root = ROOT / "Temp"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root) as tmp:
        png = Path(tmp) / "still.png"
        image = Image.new("RGB", (16, 16))
        image.putdata([((x * 16) % 256, (x * 7) % 256, 40) for x in range(256)])
        image.save(png)
        real = sys.modules.get("numpy", "absent")
        sys.modules["numpy"] = None                            # an import of numpy now raises ImportError, as in an interpreter without it
        try:
            facts = R.probe_image(png)
        finally:
            if real == "absent":
                del sys.modules["numpy"]
            else:
                sys.modules["numpy"] = real
        check("probe_image without numpy still reports the file's own facts and marks the spread as unmeasured",
              facts.get("format") == "PNG" and facts.get("width") == 16 and "std_luma" not in facts and facts.get("numpy_missing") is True,
              str(facts))
        check("the verdict on those facts is the failed check, end to end", verdict(facts)[0] is False and "numpy" in verdict(facts)[1])
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("SKIP  probe_image with numpy: numpy is not importable in this interpreter")
        else:
            facts = R.probe_image(png)
            check("probe_image with numpy measures the spread and does not mark it missing",
                  "std_luma" in facts and "numpy_missing" not in facts and verdict(facts)[0] is True, str(facts))
    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
