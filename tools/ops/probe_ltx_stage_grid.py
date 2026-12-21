"""Z-433: an LTX job is served a size on the core's 64 grid, the same size the gateway admits.

``engine_bridge.served_size`` rounds an LTX family's size up to a multiple of 64 (``LTX_STAGE_GRID``), never below the request's
own 32-snap: the core serves multiples of 64 only. The rule was found on the legacy worker, whose two Python stages disagreed on
832x480 (stage 1 at half size: 13x7 doubled 26x14 against 26x15; first-frame SSIM 0.9020 at 832x480, 0.9969 at 640x384). That
worker and its latent shapes are deleted (handoff 2026-12-20), so the stage arithmetic is not re-run here; the served-size rule is.

  A  every LTX family, every size on the 32-px grid from 256 to 1920 on both sides: the served size is a multiple of 64 and never
     smaller than the request's own 32-snap
  B  the Studio's video presets (832x480, 480x832, 640x640, 768x576, 832x352) and the shapes the proof pack runs, as a table
  C  one request, one picture: for the native families (ltx25_distilled, ltx25_uncensored) the dispatch's served size equals the
     gateway's ``core_geometry(..., 64)`` served size
  D  a family that is not LTX is served exactly as before (its own size_snap, down)
  D2 the native dispatch sizes its jobs through served_size
  E  mutants: the old rule (snap down to 32 only) fails A; a rule that rounds DOWN to 64 passes the 64 check but fails the
     'never smaller' check

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_ltx_stage_grid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.engine import engine_bridge as eb                                   # noqa: E402

LTX = ("ltx25_uncensored", "ltx25_distilled", "ltx23_uncensored", "ltx23_distilled", "sulphur")
PRESETS = ((832, 480), (480, 832), (640, 640), (768, 576), (832, 352), (1280, 720), (640, 384), (1280, 704))
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def old_rule(fam: str, w: int, h: int) -> tuple[int, int]:
    m = eb.FAMILY_SPECS[fam]["size_snap"]
    return eb._snap(w, m, m), eb._snap(h, m, m)


def down64_rule(fam: str, w: int, h: int) -> tuple[int, int]:
    w, h = old_rule(fam, w, h)
    return max(64, w // 64 * 64), max(64, h // 64 * 64)


def sweep(rule) -> tuple[list[str], list[str]]:
    bad_grid, bad_small = [], []
    for fam in LTX:
        for w in range(256, 1921, 32):
            for h in range(256, 1921, 32):
                sw, sh = rule(fam, w, h)
                if sw % 64 or sh % 64:
                    bad_grid.append(f"{fam} {w}x{h}->{sw}x{sh}")
                ow, oh = old_rule(fam, w, h)
                if sw < ow or sh < oh:
                    bad_small.append(f"{fam} {w}x{h}->{sw}x{sh}")
    return bad_grid, bad_small


def main() -> int:
    print("A. every LTX family, 256..1920 on the 32 grid")
    bad, small = sweep(eb.served_size)
    n = len(LTX) * len(range(256, 1921, 32)) ** 2
    check(f"sides are multiples of 64, the size the core serves ({n} sizes)", not bad, bad[0] if bad else "")
    check("never smaller than the old 32-snap", not small, small[0] if small else "")

    print("B. Studio presets and proof shapes (ltx25_uncensored)")
    for w, h in PRESETS:
        sw, sh = eb.served_size("ltx25_uncensored", w, h)
        print(f"       {w}x{h} -> {sw}x{sh}  (old rule {old_rule('ltx25_uncensored', w, h)})")
    check("832x480 is served 832x512", eb.served_size("ltx25_uncensored", 832, 480) == (832, 512))
    check("640x384 (the healthy reading) is unchanged", eb.served_size("ltx25_distilled", 640, 384) == (640, 384))
    check("1280x704 is unchanged", eb.served_size("ltx25_distilled", 1280, 704) == (1280, 704))

    print("C. one request, one picture: the dispatch and the gateway serve the same size")
    diff = []
    for fam in ("ltx25_distilled", "ltx25_uncensored"):
        for w in range(256, 1921, 32):
            for h in range(256, 1921, 32):
                rec = eb.core_geometry(f"{w}x{h}", eb.CORE_SIZE_SNAP[fam])
                got = "x".join(str(v) for v in eb.served_size(fam, w, h))
                if rec["served"] != got:
                    diff.append(f"{fam} {w}x{h}: gateway {rec['served']} dispatch {got}")
    check("the dispatch's served size equals the gateway's core_geometry served size (every size on the 32 grid)", not diff, diff[0] if diff else "")
    # The door admits any multiple of 16 (main.py RESOLUTION_STEP). Off the 32 grid the dispatch snaps DOWN to 32 first while the gateway
    # rounds UP to 64, so a few requests are served differently; reported, no bar.
    off = []
    for fam in ("ltx25_distilled", "ltx25_uncensored"):
        for w in range(256, 1921, 16):
            for h in range(256, 1921, 16):
                if w % 32 == 0 and h % 32 == 0:
                    continue
                rec = eb.core_geometry(f"{w}x{h}", eb.CORE_SIZE_SNAP[fam])
                if rec["served"] != "x".join(str(v) for v in eb.served_size(fam, w, h)):
                    off.append((w, h))
    print(f"       reported: {len(set(off))} of the sizes off the 32 grid (on the door's 16 grid) are served differently by the two, e.g. {sorted(set(off))[:3]}")

    print("D. a family that is not LTX is served as before")
    # the three H3 families are the other rule (a 32 px size_grid, rounded up: probe_engine_helpers section 9); every remaining family is unmoved
    others = [f for f in eb.FAMILY_SPECS if f not in LTX and eb.FAMILY_SPECS[f].get("size_snap") and not eb.FAMILY_SPECS[f].get("size_grid")]
    moved = [f for f in others for (w, h) in ((832, 480), (1024, 1024), (1280, 720)) if eb.served_size(f, w, h) != old_rule(f, w, h)]
    check(f"{len(others)} other families unchanged", not moved, moved[0] if moved else "")

    print("D2. the native dispatch sizes the job through it")
    src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    check("the dispatch's LTX geometry sizes the job through served_size(family, ...) (its one caller: the outpaint adapter that had the other went with it)",
          "served_width, served_height = served_size(family, width, height)" in src
          and src.count("served_size(family,") == 1)

    print("E. mutants")
    old_grid, _ = sweep(old_rule)
    check("the old rule (32-snap only) fails A", bool(old_grid), f"{len(old_grid)} sizes, e.g. {old_grid[0] if old_grid else ''}")
    d_grid, d_small = sweep(down64_rule)
    check("rounding DOWN to 64 passes the 64 check but is caught by 'never smaller'", not d_grid and bool(d_small),
          f"{len(d_small)} sizes, e.g. {d_small[0] if d_small else ''}")

    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + '; '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
