"""Z-677 (Argon msg-570): the LTX stage route a job took is named in its receipt.

The single-pass route (stage 2 skipped, ``skip_stage_2 = guide_phases <= 1``) was decided inside the engine and never
returned, so a Z-670 receipt could only name the route by inference. Now the engine's LTX result carries
``skip_stage_2``, ``_stage_route_record`` carries it into the bridge's LTX result, and ``feature_outcome`` copies it into
``features``. A result that does not report it gets no key; a reported False is kept.

The engine module imports torch, so the engine side is read as text here; the bridge side is run.

    A  the engine sets ``result["skip_stage_2"] = bool(skip_stage_2)`` once, after the result dict and before the HDR block
    B  the engine's decision is unchanged: ``skip_stage_2 = guide_phases <= 1`` once
    C  _stage_route_record: True -> True; False -> False (kept); missing, None, other keys -> {}; 1 -> True
    D  the LTX branch's return spreads the record once, inside the LTX branch
    E  feature_outcome copies the key from a result that has it (True and False), and adds nothing when it does not
    F  source pin: the copy list names skip_stage_2

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_ltx_stage_route.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from app.engine import engine_bridge as eb  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def main() -> int:
    bridge_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    ltx_src = (ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx2.py").read_text(encoding="utf-8")

    print("A engine sets the flag")
    line = '        result["skip_stage_2"] = bool(skip_stage_2)'
    check(ltx_src.count(line) == 1, "A the engine sets result[\"skip_stage_2\"] = bool(skip_stage_2) exactly once")
    if ltx_src.count(line) == 1:
        at = ltx_src.index(line)
        after_dict = ltx_src.index('"audio_sampling_rate": output_audio_sampling_rate,\n        }', 0)
        before_hdr = ltx_src.index("        if hdr_enabled:\n            result[\"hdr\"] = True", at)
        check(after_dict < at < before_hdr,
              "A the flag follows the result dict and comes before the HDR block")

    print("B the decision is unchanged")
    check(ltx_src.count("skip_stage_2 = guide_phases <= 1") == 1,
          "B skip_stage_2 = guide_phases <= 1 appears once, unchanged")

    print("C the helper")
    rec = eb._stage_route_record
    check(rec({"skip_stage_2": True}) == {"skip_stage_2": True}, "C True is reported as True")
    check(rec({"skip_stage_2": False}) == {"skip_stage_2": False}, "C a reported False is kept, not dropped")
    check(rec({}) == {}, "C an empty result gets no key")
    check(rec(None) == {}, "C no result gets no key")
    check(rec({"x": 1, "audio": None}) == {}, "C a result without the key gets no key")
    check(rec({"skip_stage_2": 1}) == {"skip_stage_2": True}, "C a truthy value is read as True")

    print("D the LTX return")
    ltx_at = bridge_src.index('if family.startswith("ltx") or family == "sulphur":')
    krea_at = bridge_src.index('if family in ("krea_noct", "krea2_turbo", "krea2_raw"):', ltx_at)
    spread = "**_stage_route_record(result)})"
    check(bridge_src.count(spread) == 1, "D the LTX return spreads the record once")
    check(ltx_at < bridge_src.index(spread) < krea_at, "D the spread sits inside the LTX branch")

    print("E feature_outcome")
    out = eb.feature_outcome("ltx25_distilled", {}, {"skip_stage_2": True})
    check(out.get("skip_stage_2") is True, "E feature_outcome copies True")
    out = eb.feature_outcome("ltx25_distilled", {}, {"skip_stage_2": False})
    check(out.get("skip_stage_2") is False, "E feature_outcome copies False")
    out = eb.feature_outcome("ltx25_distilled", {}, {"prompt_enhancer_applied": False})
    check("skip_stage_2" not in out, "E a result without the key gets none in features")
    out = eb.feature_outcome("h3_fasth3_omni", {}, {"reference_removal_count": 0, "reference_cleaned_sha256": []})
    check("skip_stage_2" not in out, "E other families get none in features")

    print("F the copy list")
    check('"reference_cleaned_sha256", "skip_stage_2"):' in bridge_src,
          "F the feature_outcome copy list names skip_stage_2")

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
