"""Z-665: a control clip reaches the LTX video encoder with 1 + 8k pictures, in order, and the cut is recorded.

The proof's control-clip jobs (receipts 20261107-034948 and 20261107-035115) died in ``video_vae.encode_video`` with
"Invalid number of frames: Encode input must have 1 + 8 * x frames": the Studio sends 64 pictures and 64 is not legal.
``engine_bridge._conditioning_tensors(..., guide_stride=8)`` cuts the clip to the largest 1 + 8k pictures, picked evenly
(first and last included, in order); the LTX branch passes ``guide_stride`` and records the cut on the job.

  Section 1 (torch-free, ``app.engine.guide_clip``):
  A  for every sent count 1..200 the snapped count is legal (1 + 8k), not above the sent count, and the largest such
  B  for every sent count 1..200 the kept indices are as many as the count, strictly increasing, inside the clip; with two
     or more kept, the first is 0 and the last is sent - 1
  C  the record of 64 sent pictures: 64 sent, 57 used, 57 indices; 1 to 8 sent keep one picture; a zero count is refused
  Section 2 (torch, ``engine_bridge._conditioning_tensors``):
  D  64 pictures with guide_stride 8 come out as (3, 57, H, W) and frame t is picture indices[t] (colour checked per frame)
  E  9 pictures stay 9 (the order is kept); 1 stays 1; 65 stays 65 (every legal count is left alone)
  F  with no guide_stride (the Wan and H3 call sites) 64 pictures stay 64: the old behaviour is untouched
  Section 3 (source pins, read as text):
  G  the LTX branch calls with guide_stride=_guide_clip.LTX_STRIDE exactly once and records guide_plan once; the Wan and H3
     call sites keep the old four-argument call (two of them); the LTX return dict carries the record
  H  guide_clip.py imports nothing and names no torch
  I  the index is built on the guide's device (Z-665 device fix, msg-532/533): a source pin, and under a non-CPU default
     device every index_select index sits on its guide's device (a CPU run cannot raise the worker's error, so the spy checks the device)

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_guide_clip_count.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import guide_clip as gc   # noqa: E402  (torch-free)

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def legal(n: int) -> bool:
    return n >= 1 and (n - 1) % 8 == 0


def section_1() -> None:
    print("section 1: the count and the indices (torch-free)")
    bad_snap = [s for s in range(1, 201)
                if not (legal(gc.snap_guide_count(s)) and gc.snap_guide_count(s) <= s and gc.snap_guide_count(s) + 8 > s)]
    check(not bad_snap, f"A snapped count is legal, not above the sent count, and the largest such (sent 1..200; bad {bad_snap[:5]})")
    bad_idx = []
    for s in range(1, 201):
        keep = gc.snap_guide_count(s)
        idx = gc.guide_indices(s, keep)
        ok = len(idx) == keep and all(0 <= i < s for i in idx) and all(b > a for a, b in zip(idx, idx[1:]))
        if keep >= 2:
            ok = ok and idx[0] == 0 and idx[-1] == s - 1
        if not ok:
            bad_idx.append(s)
    check(not bad_idx, f"B indices: as many as kept, in range, strictly increasing, first 0 and last sent-1 when 2+ kept (bad {bad_idx[:5]})")
    plan = gc.guide_plan(64, 8)
    check(plan["guide_frames_sent"] == 64 and plan["guide_frames_used"] == 57 and len(plan["guide_indices"]) == 57,
          f"C plan(64): sent 64, used 57, 57 indices (got {plan['guide_frames_sent']}, {plan['guide_frames_used']}, {len(plan['guide_indices'])})")
    check(all(gc.snap_guide_count(s) == 1 for s in range(1, 9)) and gc.guide_indices(8, 1) == [0],
          "C 1 to 8 sent pictures keep one picture (the first)")
    refused = True
    try:
        gc.snap_guide_count(0)
        refused = False
    except ValueError:
        pass
    check(refused, "C a zero-picture clip is refused, not padded")


def section_2_and_3() -> None:
    print("section 2: the tensors (torch, engine_bridge)")
    try:
        import torch  # noqa: F401
        from PIL import Image
        from app.engine import engine_bridge as eb
    except Exception as exc:   # the probe cannot run without torch: report it, do not pass silently
        check(False, f"D torch and engine_bridge import ({exc})")
        return

    def pictures(n: int):
        # picture k is a solid red at 3 + 3k (distinct for every k below 64), so each frame names its picture
        return [Image.new("RGB", (64, 40), (3 + 3 * k, 0, 0)) for k in range(n)]

    def red_at(guide, t: int) -> float:
        return float(guide[0, t, 0, 0])

    def expect(k: int) -> float:
        return (3 + 3 * k) / 127.5 - 1.0

    _, g64 = eb._conditioning_tensors(None, pictures(64), 64, 40, guide_stride=8)
    picked = gc.guide_indices(64, 57)
    ok = tuple(g64.shape) == (3, 57, 40, 64) and all(abs(red_at(g64, t) - expect(picked[t])) < 1e-4 for t in range(57))
    check(ok, f"D 64 pictures, guide_stride 8: shape {tuple(g64.shape)} and frame t is picture indices[t]")

    _, g9 = eb._conditioning_tensors(None, pictures(9), 64, 40, guide_stride=8)
    check(tuple(g9.shape) == (3, 9, 40, 64) and all(abs(red_at(g9, t) - expect(t)) < 1e-4 for t in range(9)),
          f"E 9 pictures stay 9 in order (shape {tuple(g9.shape)})")
    _, g1 = eb._conditioning_tensors(None, pictures(1), 64, 40, guide_stride=8)
    check(tuple(g1.shape) == (3, 1, 40, 64), f"E 1 picture stays 1 (shape {tuple(g1.shape)})")
    _, g65 = eb._conditioning_tensors(None, pictures(65), 64, 40, guide_stride=8)
    check(tuple(g65.shape) == (3, 65, 40, 64), f"E 65 pictures stay 65 (shape {tuple(g65.shape)})")

    _, gold = eb._conditioning_tensors(None, pictures(64), 64, 40)
    check(tuple(gold.shape) == (3, 64, 40, 64), f"F no guide_stride: 64 pictures stay 64 (shape {tuple(gold.shape)})")


def section_3() -> None:
    print("section 3: the source pins (text)")
    src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    gc_src = (ROOT / "backend" / "app" / "engine" / "guide_clip.py").read_text(encoding="utf-8")
    check(src.count("guide_stride=_guide_clip.LTX_STRIDE") == 1,
          f"G the LTX branch passes guide_stride once (found {src.count('guide_stride=_guide_clip.LTX_STRIDE')})")
    check(src.count("guide_record = _guide_clip.guide_plan(") == 1, "G the LTX branch records guide_plan once")
    check(src.count("cont_record = {**(cont_record or {}), **guide_record}") == 1, "G the LTX job record carries the cut (once)")
    check(src.count("**(cont_record or {})})") == 3, "G the return tails are as on main (three; the continuation probe pins them)")
    old_call = "_conditioning_tensors(end_image, guide_frames, width, height)"
    check(src.count(old_call) == 1, f"G the Wan call site keeps the old call (found {src.count(old_call)}, want 1)")
    h3_call = "_conditioning_tensors(end_image, guide_frames, width, height, placement=placement)"
    check(src.count(h3_call) == 1,
          f"G the H3 call site takes the Z-669 outpainting placement (found {src.count(h3_call)}, want 1); this pin moved with it")
    imported = [m for m in re.findall(r"^\s*(?:import|from)\s+(\S+)", gc_src, re.M) if m != "__future__"]
    check(not imported, f"H guide_clip.py imports nothing but __future__ (found {imported})")


def section_4() -> None:
    print("section 4: the index's device (Z-665 device fix, msg-532/533)")
    src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    fixed = "torch.tensor(picked, dtype=torch.long, device=guide.device)"
    check(src.count(fixed) == 1, f"I the index is built on the guide's device (found {src.count(fixed)}, want 1)")
    every = src.count("torch.tensor(picked")
    check(every == 1 and src.count(fixed) == 1,
          f"I every torch.tensor(picked ...) is the device-placed one (calls {every}, device-placed {src.count(fixed)}, want 1 and 1)")
    try:
        import torch
        from PIL import Image
        from app.engine import engine_bridge as eb
    except Exception as exc:   # report it, do not pass silently
        check(False, f"I torch and engine_bridge import for the device case ({exc})")
        return

    seen: list[tuple[str, str]] = []
    real_index_select = torch.Tensor.index_select

    def spy(self, dim, index, *args, **kwargs):
        seen.append((str(self.device), str(index.device)))
        return real_index_select(self, dim, index, *args, **kwargs)

    pictures = [Image.new("RGB", (64, 40), (3 + 3 * k, 0, 0)) for k in range(64)]
    error = None
    torch.Tensor.index_select = spy
    torch.set_default_device("meta")   # a non-CPU default, the state the worker's cuda default puts the index in; no card is touched
    try:
        eb._conditioning_tensors(None, pictures, 64, 40, guide_stride=8)
    except Exception as exc:
        error = exc
    finally:
        torch.set_default_device(None)
        torch.Tensor.index_select = real_index_select
    same = bool(seen) and all(g == i for g, i in seen)
    check(error is None and same,
          f"I under a non-CPU default device each index_select index sits on its guide's device (calls {seen}, error {error})")


def main() -> int:
    print("Z-665 guide clip count probe")
    section_1()
    section_2_and_3()
    section_3()
    section_4()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
