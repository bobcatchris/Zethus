"""Z-433: the legacy LTX worker serves a size on which its two stages agree, and the same size the native route serves.

Static (no card, no weights, no worker): the repo's own ``VideoLatentShape.from_pixel_shape`` is run on the sizes
``engine_bridge.served_size`` produces. The LTX pipelines run stage 1 at half size (ltx_pipelines/distilled.py lines 764, 765) and
count latent rows as ``pixels // 32`` (ltx_core/types.py line 74); the two stages agree only when each side's stage-1 grid doubled
equals its stage-2 grid. 832x480 does not (13x7 doubled 26x14 against 26x15), which put the first frame's conditioning one row off
the picture's grid: first-frame SSIM 0.9020 (ltx25_uncensored) and 0.9022 (sulphur) at 832x480, 0.9969 at 640x384.

  A  every LTX family, every size on the 32-px grid from 256 to 1920 on both sides: the served size's two stages agree, it is a
     multiple of 64, and it is never smaller than the request's own 32-snap
  B  the Studio's video presets (832x480, 480x832, 640x640, 768x576, 832x352) and the shapes the proof pack runs, as a table
  C  one request, one picture: for the native families (ltx25_distilled, ltx25_uncensored) the legacy served size equals the gateway's
     ``core_geometry(..., 64)`` served size
  D  a family that is not LTX is served exactly as before (its own size_snap, down)
  E  mutants: the old rule (snap down to 32 only) fails A at 832x480 (the probe sees the defect); a rule that rounds DOWN to 64
     passes A but fails the 'never smaller' check at 832x480

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_ltx_stage_grid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from app.engine import engine_bridge as eb                                   # noqa: E402
from models.ltx2.ltx_core.types import VideoLatentShape, VideoPixelShape     # noqa: E402

LTX = ("ltx25_uncensored", "ltx25_distilled", "ltx23_uncensored", "ltx23_distilled", "sulphur")
PRESETS = ((832, 480), (480, 832), (640, 640), (768, 576), (832, 352), (1280, 720), (640, 384), (1280, 704))
FAILS: list[str] = []


def stages_agree(w: int, h: int) -> bool:
    s1 = VideoLatentShape.from_pixel_shape(VideoPixelShape(batch=1, frames=17, width=w // 2, height=h // 2, fps=24.0))
    s2 = VideoLatentShape.from_pixel_shape(VideoPixelShape(batch=1, frames=17, width=w, height=h, fps=24.0))
    return s1.width * 2 == s2.width and s1.height * 2 == s2.height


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
    bad_agree, bad_small = [], []
    for fam in LTX:
        for w in range(256, 1921, 32):
            for h in range(256, 1921, 32):
                sw, sh = rule(fam, w, h)
                if not stages_agree(sw, sh) or sw % 64 or sh % 64:
                    bad_agree.append(f"{fam} {w}x{h}->{sw}x{sh}")
                ow, oh = old_rule(fam, w, h)
                if sw < ow or sh < oh:
                    bad_small.append(f"{fam} {w}x{h}->{sw}x{sh}")
    return bad_agree, bad_small


def main() -> int:
    print("A. every LTX family, 256..1920 on the 32 grid")
    bad, small = sweep(eb.served_size)
    n = len(LTX) * len(range(256, 1921, 32)) ** 2
    check(f"stages agree and sides are multiples of 64 ({n} sizes)", not bad, bad[0] if bad else "")
    check("never smaller than the old 32-snap", not small, small[0] if small else "")

    print("B. Studio presets and proof shapes (ltx25_uncensored)")
    for w, h in PRESETS:
        sw, sh = eb.served_size("ltx25_uncensored", w, h)
        print(f"       {w}x{h} -> {sw}x{sh}  stages agree {stages_agree(sw, sh)}  (old rule {old_rule('ltx25_uncensored', w, h)} agree {stages_agree(*old_rule('ltx25_uncensored', w, h))})")
    check("832x480 is served 832x512", eb.served_size("ltx25_uncensored", 832, 480) == (832, 512))
    check("640x384 (the healthy reading) is unchanged", eb.served_size("ltx25_distilled", 640, 384) == (640, 384))
    check("1280x704 is unchanged", eb.served_size("ltx25_distilled", 1280, 704) == (1280, 704))

    print("C. one request, one picture on both routes")
    diff = []
    for fam in ("ltx25_distilled", "ltx25_uncensored"):
        for w in range(256, 1921, 32):
            for h in range(256, 1921, 32):
                rec = eb.core_geometry(f"{w}x{h}", eb.CORE_SIZE_SNAP[fam])
                got = "x".join(str(v) for v in eb.served_size(fam, w, h))
                if rec["served"] != got:
                    diff.append(f"{fam} {w}x{h}: gateway {rec['served']} legacy {got}")
    check("legacy served size equals the gateway's core_geometry served size (every size on the 32 grid)", not diff, diff[0] if diff else "")
    # The door admits any multiple of 16 (main.py RESOLUTION_STEP). Off the 32 grid the legacy worker snaps DOWN to 32 first (its own
    # size_snap, unchanged by Z-433) while the gateway rounds UP to 64, so a few requests are served differently; reported, no bar.
    off = []
    for fam in ("ltx25_distilled", "ltx25_uncensored"):
        for w in range(256, 1921, 16):
            for h in range(256, 1921, 16):
                if w % 32 == 0 and h % 32 == 0:
                    continue
                rec = eb.core_geometry(f"{w}x{h}", eb.CORE_SIZE_SNAP[fam])
                if rec["served"] != "x".join(str(v) for v in eb.served_size(fam, w, h)):
                    off.append((w, h))
    print(f"       reported: {len(set(off))} of the sizes off the 32 grid (on the door's 16 grid) are served differently by the two routes, e.g. {sorted(set(off))[:3]}; each still has agreeing stages on the legacy side")

    print("D. a family that is not LTX is served as before")
    # the three H3 families are the other rule (a 32 px size_grid, rounded up: probe_engine_helpers section 9); every remaining family is unmoved
    others = [f for f in eb.FAMILY_SPECS if f not in LTX and eb.FAMILY_SPECS[f].get("size_snap") and not eb.FAMILY_SPECS[f].get("size_grid")]
    moved = [f for f in others for (w, h) in ((832, 480), (1024, 1024), (1280, 720)) if eb.served_size(f, w, h) != old_rule(f, w, h)]
    check(f"{len(others)} other families unchanged", not moved, moved[0] if moved else "")

    print("D2. the worker's generation call uses it")
    import inspect
    src = inspect.getsource(eb._generate_family)
    check("_generate_family sizes the job through served_size(handle['family'], ...)", 'served_size(handle["family"], width, height)' in src)
    check("_generate_family no longer snaps width and height by size_snap alone", '_snap(width, spec["size_snap"]' not in src)

    print("E. mutants")
    old_agree, _ = sweep(old_rule)
    check("the old rule (32-snap only) fails A", bool(old_agree), f"{len(old_agree)} sizes, e.g. {old_agree[0] if old_agree else ''}")
    d_agree, d_small = sweep(down64_rule)
    check("rounding DOWN to 64 passes the stage check but is caught by 'never smaller'", not d_agree and bool(d_small),
          f"{len(d_small)} sizes, e.g. {d_small[0] if d_small else ''}")

    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + '; '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
