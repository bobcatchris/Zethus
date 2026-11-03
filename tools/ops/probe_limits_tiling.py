"""Z-374: the length readout in both decode-tiling states, from the gateway's own answers - no server, no core, no card.

``GET /api/v1/limits`` answers "how many frames at this size, and why". With decode tiling ON (the default, Z-319) the 832x512 LTX clip is
721 frames, 30.04 s at 24 fps. With ``ZETHUS_DECODE_TILED=0`` the core decodes whole and refuses (Z-318) what its decoder cannot hold, so the
number is the longest clip with a WHOLE-decode receipt (601 frames, 25.04 s) and the reason names the refusal the core gave at 721.

The gateway cites, it never computes (the core's element count is its decoder block walk), so every number here is a table entry with a receipt
that is checked to exist. This probe injects the two tables (a worktree has no outputs/receipts) and reads the route as a function, exactly as
``probe_limits_route.py`` does; it also writes the two answers to ``Temp/probe_limits_tiling/answers.json`` for ``probe_limits_tiling_ui.mjs``,
which renders them through the Studio's own ``limits.ts``.

    python tools/ops/probe_limits_tiling.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

OUT = ROOT / "Temp" / "probe_limits_tiling"
TILED_TABLE = {("ltx25", 832, 512): (721, "20261102-235235_smokeB_clip_pass.json"),
               ("ltx25", 512, 832): (721, "20261102-214751_clip_512x832_pass.json")}
LTX_CHECKPOINT = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"       # a checkpoint id the door resolves to the ltx25 family
WHOLE_TABLE = {("ltx25", 832, 512): (601, "20261102-104155_z320_w7_1016_off_601_pass.json", 721, 2457075712)}

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "", quiet: bool = False) -> bool:
    if not quiet:
        results.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
    return bool(ok)


def answer(gateway, tiling: str | None, model="ltx25_distilled", width=832, height=512) -> dict:
    """The route's answer with ZETHUS_DECODE_TILED set as the core would be started with it ('' or None = unset)."""
    if tiling is None:
        os.environ.pop("ZETHUS_DECODE_TILED", None)
    else:
        os.environ["ZETHUS_DECODE_TILED"] = tiling
    try:
        return gateway.api_limits(model, width, height)
    finally:
        os.environ.pop("ZETHUS_DECODE_TILED", None)


def sections(gateway, quiet: bool = False) -> bool:
    ok = True
    on = answer(gateway, None)
    ok &= check("A. tiling on (unset): 832x512 is 721 frames, measured, tiling enabled",
                on["max_frames"] == 721 and on["source"] == "measured" and on["tiling"] == {"enabled": True, "max_frames_tiled": 721},
                f"{on['max_frames']} {on['source']} {on['tiling']}", quiet)
    ok &= check("A. tiling on: the reason names the receipt and claims nothing about the core",
                "smokeB_clip_pass" in on["reason"] and "refuse" not in on["reason"] and "ZETHUS_DECODE_TILED" not in on["reason"], on["reason"][:110], quiet)
    for value in ("", "1", "true"):
        got = answer(gateway, value)
        ok &= check(f"A. tiling on: ZETHUS_DECODE_TILED={value!r} reads as on, as the core reads it",
                    got["max_frames"] == 721 and got["tiling"]["enabled"] is True, f"{got['max_frames']} {got['tiling']}", quiet)
    off = answer(gateway, "0")
    ok &= check("B. tiling off (ZETHUS_DECODE_TILED=0): 832x512 is 601 frames, measured, tiling not enabled, the tiled figure kept beside it",
                off["max_frames"] == 601 and off["source"] == "measured" and off["tiling"] == {"enabled": False, "max_frames_tiled": 721},
                f"{off['max_frames']} {off['source']} {off['tiling']}", quiet)
    ok &= check("B. tiling off: the reason names the whole-decode receipt, the refused 721 clip and its figures, and the switch",
                all(part in off["reason"] for part in ("20261102-104155_z320_w7_1016_off_601_pass.json", "721-frame", "2457075712", "2147483647", "ZETHUS_DECODE_TILED=0", "Z-318")),
                off["reason"][:150], quiet)
    ok &= check("B. tiling off: no 'floor' and no claim that a clip between 601 and 721 is impossible",
                "floor" not in off["reason"] and "no clip between has a receipt" in off["reason"], "", quiet)
    other = answer(gateway, "0", width=1280, height=720)
    ok &= check("C. tiling off at a size with no whole-decode receipt: NO number (max_frames null), source none, the switch and Z-318 named",
                other["max_frames"] is None and other["source"] == "none" and "ZETHUS_DECODE_TILED=0" in other["reason"] and "Z-318" in other["reason"],
                f"{other['max_frames']!r} {other['source']}", quiet)
    tiled_other = answer(gateway, "0", width=512, height=832)
    ok &= check("C. tiling off at 512x832 (tiled receipt, no whole-decode receipt): null, never the tiled 721 and never a floor",
                tiled_other["max_frames"] is None and tiled_other["tiling"] == {"enabled": False, "max_frames_tiled": 721},
                f"{tiled_other['max_frames']!r} {tiled_other['tiling']}", quiet)
    unknown = answer(gateway, None, width=1280, height=720)
    ok &= check("C. tiling on at a size with no receipt: unchanged ('none', null) and tiling reads enabled",
                unknown["max_frames"] is None and unknown["source"] == "none" and unknown["tiling"]["enabled"] is True, str(unknown["tiling"]), quiet)
    ok &= check("D. the same fields in every answer", all(set(a) == set(on) for a in (off, other, tiled_other, unknown)), "", quiet)
    # the refusal reads the tiled table whichever state the core is in: 722 is refused naming the receipt, 700 passes the door
    refusal_ok = True
    for state in (None, "0"):
        if state is None:
            os.environ.pop("ZETHUS_DECODE_TILED", None)
        else:
            os.environ["ZETHUS_DECODE_TILED"] = state
        try:
            gateway._refuse_over_ceiling(LTX_CHECKPOINT, None, "832x512", 700)
            try:
                gateway._refuse_over_ceiling(LTX_CHECKPOINT, None, "832x512", 722)
                refusal_ok = False
            except Exception as exc:                                     # HTTPException
                refusal_ok &= getattr(exc, "status_code", None) == 422 and "smokeB_clip_pass" in str(getattr(exc, "detail", ""))
        finally:
            os.environ.pop("ZETHUS_DECODE_TILED", None)
    ok &= check("E. the refusal reads the tiled table in both states (700 passes the door, 722 is a 422 naming the receipt)", refusal_ok, "", quiet)
    return bool(ok)


def main() -> int:
    from app import config
    from app import main as gateway

    real = (gateway._MEASURED_AVAILABLE, gateway._WHOLE_DECODE_AVAILABLE)
    gateway._MEASURED_AVAILABLE = dict(TILED_TABLE)
    gateway._WHOLE_DECODE_AVAILABLE = dict(WHOLE_TABLE)
    print("== Z-374: the length readout in both decode-tiling states ==")
    sections(gateway)
    print(f"   the two answers the Studio will render: tiling on {answer(gateway, None)['max_frames']} frames, off {answer(gateway, '0')['max_frames']} frames")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "answers.json").write_text(json.dumps({"on": answer(gateway, None), "off": answer(gateway, "0"), "off_other_size": answer(gateway, "0", width=1280, height=720)}, indent=2), encoding="utf-8")

    check("F. the gateway side stays torch-free", "torch" not in sys.modules, "")
    # H. every receipt the real tables cite exists, where a receipts directory is to be found (a worktree has none: then it is said, not passed)
    here = ROOT
    receipts_dir = None
    cited = sorted({v[1] for v in gateway._MEASURED_WHOLE_DECODE_CEILINGS.values()} | {v[1] for v in gateway._MEASURED_CLIP_CEILINGS.values()})
    for parent in [here, *here.parents]:                  # the first receipts directory that holds any cited file (a worktree's own may be empty)
        if any((parent / "outputs" / "receipts" / n).is_file() for n in cited):
            receipts_dir = parent / "outputs" / "receipts"
            break
    if receipts_dir is None:
        print(f"   H. not checked: no outputs/receipts above {ROOT} (the {len(cited)} cited receipts were not looked for)")
    else:
        missing = [n for n in cited if not (receipts_dir / n).is_file()]
        check("H. every receipt the two real tables cite exists in " + str(receipts_dir), not missing, f"missing={missing}")
    print("-- mutants: each must turn its section red --")
    real_enabled = config.decode_tiled_enabled
    config.decode_tiled_enabled = lambda: True
    check("G. MUTANT [the switch ignored: always the tiled answer] turns B red", not sections(gateway, quiet=True))
    config.decode_tiled_enabled = lambda: False
    check("G. MUTANT [always off] turns A red", not sections(gateway, quiet=True))
    config.decode_tiled_enabled = real_enabled
    gateway._WHOLE_DECODE_AVAILABLE = {("ltx25", 832, 512): (630, WHOLE_TABLE[("ltx25", 832, 512)][1], 721, 2457075712)}
    check("G. MUTANT [a derived 630 in place of the receipt's 601] turns B red", not sections(gateway, quiet=True))
    gateway._WHOLE_DECODE_AVAILABLE = {("ltx25", 832, 512): (601, "20261102-104155_z320_w7_1016_off_601_pass.json", 721, 2457075713)}
    check("G. MUTANT [the refused figure altered] turns B red", not sections(gateway, quiet=True))
    gateway._WHOLE_DECODE_AVAILABLE = {}
    check("G. MUTANT [no whole-decode receipt kept] turns B red", not sections(gateway, quiet=True))
    gateway._WHOLE_DECODE_AVAILABLE = {**WHOLE_TABLE, ("ltx25", 512, 832): (601, "x.json", 721, 2457075712)}
    check("G. MUTANT [a whole-decode number invented for a size with only a tiled receipt] turns C red", not sections(gateway, quiet=True))
    gateway._WHOLE_DECODE_AVAILABLE = dict(WHOLE_TABLE)
    original = gateway._refuse_over_ceiling
    gateway._refuse_over_ceiling = lambda *a, **k: None
    check("G. MUTANT [no refusal] turns E red", not sections(gateway, quiet=True))
    gateway._refuse_over_ceiling = original
    gateway._MEASURED_AVAILABLE, gateway._WHOLE_DECODE_AVAILABLE = real

    bad = [name for name, ok in results if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
