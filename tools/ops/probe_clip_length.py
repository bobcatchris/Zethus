"""CPU probe: the Composer's Length chip and the engine agree on which clip lengths exist. No GPU, no torch.

  A  ``clip_spec`` / ``snap_frames`` (engine_bridge): every video family states its frame grid and rate, a
     request is rounded up onto the grid (the smallest valid count at or above it, never below the minimum),
     nothing asked for means the shortest clip, and stills carry no grid.
  B  the model catalogue the gateway serves (GET /api/v1/models): every checkpoint the engine can run as a
     video carries its family's grid, everything else carries ``clip: null``.
  C  the request: ``frames`` goes through POST /api/v1/generate to the worker queue unchanged.
  D  the Composer side, frontend/src/lib/clipLength.ts, bundled with the frontend's own esbuild and run under
     node (probe_clip_length.mjs): the same grids give the same frame counts as A for 1..400 requested
     frames, and the rows the Length chip lists are on the grid, ascending and without duplicates.

    python tools/ops/probe_clip_length.py
"""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as gateway                         # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


REQUESTED = list(range(1, 401))
videos = {k: s for k, s in eb.FAMILY_SPECS.items() if s["kind"] == "video"}
stills = {k: s for k, s in eb.FAMILY_SPECS.items() if s["kind"] != "video"}

# -- A. the grids and the rounding --------------------------------------------------------------------
expected_grids = {                      # what the owner-facing documentation says: frames = step * k + offset
    "wan22": (4, 1, 5, 16.0),
    "h3_eros": (17, 5, 22, 24.0),
    "h3_fl2va": (17, 5, 22, 24.0),
    "h3_fasth3_omni": (17, 5, 22, 24.0),   # the same 8-step H3 family, pruned transformer
    "ltx25_distilled": (8, 1, 17, 24.0),
    "ltx25_uncensored": (8, 1, 17, 24.0),  # the same 2.5 family, Q6_K transformer
    "ltx23_distilled": (8, 1, 17, 24.0),
    "ltx23_uncensored": (8, 1, 17, 24.0),  # the same 2.3 family, Q6_K transformer
    "sulphur": (8, 1, 17, 24.0),
}
check(set(videos) == set(expected_grids), "the video families are the nine the Composer knows", str(sorted(videos)))
snaps: dict[str, dict[str, int]] = {}
for family in sorted(videos):
    clip = eb.clip_spec(family)
    step, offset, minimum, fps = expected_grids[family]
    check(clip == {"fps": fps, "frame_step": step, "frame_offset": offset, "min_frames": minimum},
          f"{family}: grid {step}k + {offset}, minimum {minimum} frames, {fps:g} fps", str(clip))
    good = True
    smallest = True
    table = {}
    for requested in REQUESTED:
        got = eb.snap_frames(family, requested)
        table[str(requested)] = got
        on_grid = got >= minimum and (got - offset) % step == 0
        # the smallest valid count at or above the request: the grid step below it falls short
        good = good and on_grid and got >= requested
        smallest = smallest and (got - step) < max(requested, minimum)
    snaps[family] = table
    check(good, f"{family}: 1..400 requested frames all land on the grid at or above the request")
    check(smallest, f"{family}: and on the smallest such count (it rounds up by less than one grid step)")
    check(eb.snap_frames(family, None) == minimum, f"{family}: nothing asked for = the shortest clip", str(eb.snap_frames(family, None)))
    check(eb.snap_frames(family, 0) == minimum and eb.snap_frames(family, -7) == minimum,
          f"{family}: zero or negative falls back to the minimum")
for family in sorted(stills):
    check(eb.clip_spec(family) is None and eb.snap_frames(family, 33) == 1, f"{family}: a still has no clip grid (one frame)")

# the durations the chip offers, turned into frames on each family's own grid (nearest count, not rounded up)
CHIP_SECONDS = (1, 2, 3, 4, 5)


def chip_frames(family: str, seconds: float) -> int:
    clip = eb.clip_spec(family)
    steps = max(0, math.floor((seconds * clip["fps"] - clip["frame_offset"]) / clip["frame_step"] + 0.5))
    return max(clip["min_frames"], clip["frame_offset"] + clip["frame_step"] * steps)


rows = {family: sorted({chip_frames(family, s) for s in CHIP_SECONDS}) for family in sorted(videos)}
check(rows["wan22"] == [17, 33, 49, 65, 81],
      "Wan 2.2 (16 fps, 4k + 1): 1-5 s is 17 / 33 / 49 / 65 / 81 frames", str(rows["wan22"]))
check(rows["ltx25_distilled"] == [25, 49, 73, 97, 121],
      "LTX 2.5 (24 fps, 8k + 1): 1-5 s is 25 / 49 / 73 / 97 / 121 frames", str(rows["ltx25_distilled"]))
# the 17k + 5 grid cannot land on a whole second at 24 fps: 5 s is 124 frames (5.2 s), not 141 (5.9 s),
# which is what rounding up would have given
check(rows["h3_eros"] == [22, 56, 73, 90, 124],
      "MiniMax H3 (24 fps, 17k + 5): 1-5 s is 22 / 56 / 73 / 90 / 124 frames", str(rows["h3_eros"]))
for family in ("h3_fasth3_omni",):
    check(rows[family] == rows["h3_eros"],
          f"{family} shares the H3 grid, so it offers the same rows", str(rows[family]))
for family in ("ltx25_uncensored", "ltx23_uncensored"):
    check(rows[family] == rows["ltx25_distilled"],
          f"{family} shares the LTX grid, so it offers the same rows", str(rows[family]))

# -- B. the catalogue ---------------------------------------------------------------------------------
models = gateway._discover_models()
runnable_videos = [m for m in models if m["kind"] == "video" and m["runnable"]]
of_video_family = [m for m in models if m["engine_family"] in videos]
check(len(models) > 0, "the catalogue lists checkpoints", f"{len(models)} files under {gateway.config.CKPTS_DIR}")
check(len(runnable_videos) > 0 and all(m["clip"] == eb.clip_spec(m["engine_family"]) is not None for m in of_video_family),
      "every checkpoint of a video family carries that family's grid", f"{len(of_video_family)} checkpoints")
check(all(m["clip"] is None for m in models if m["engine_family"] not in videos),
      "stills, helper files and checkpoints the engine does not know carry clip: null")
check(all("clip" in m for m in models), "the field is always present, so the UI can tell 'no grid' from an older gateway")
for family, expected in sorted(rows.items()):
    named = [m["model_id"] for m in runnable_videos if m["engine_family"] == family]
    print(f"       {family:<16} on disk: {', '.join(named) if named else '(none)'}  -> rows {expected}")

# -- C. the request -----------------------------------------------------------------------------------
class FakeQueue:
    def __init__(self):
        self.items: list[dict] = []

    def put(self, item):
        self.items.append(item)


async def worker_up() -> bool:
    return True


state = gateway.state
saved = (state.cmd_q, state.ensure_worker, state.active_job_id)
fake = FakeQueue()
state.cmd_q, state.ensure_worker = fake, worker_up      # the endpoint runs for real; only the worker is faked
try:
    target = runnable_videos[0]["model_id"] if runnable_videos else None
    if target is None:
        check(False, "a runnable video checkpoint exists to send a request for")
    else:
        for frames in (33, None):
            state.active_job_id = None
            request = gateway.GenerateRequest(model_id=target, prompt="probe", resolution="832x480", frames=frames)
            reply = asyncio.run(gateway.generate(request))
            sent = fake.items[-1] if fake.items else {}
            check(reply.get("status") == "queued" and sent.get("frames") == frames,
                  f"POST /api/v1/generate frames={frames} reaches the worker as {frames}", f"{reply} / {sent.get('frames')!r}")
finally:
    state.cmd_q, state.ensure_worker, state.active_job_id = saved

# -- D. the Composer side -----------------------------------------------------------------------------
node = shutil.which("node")
if node is None:
    check(False, "node is on PATH to run the Composer's clipLength.ts")
else:
    handoff = ROOT / "Temp" / "clip_length_expected.json"
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_text(json.dumps({
        "requested": REQUESTED,
        "presets": list(CHIP_SECONDS),
        "families": {family: {"clip": eb.clip_spec(family), "snaps": snaps[family], "rows": rows[family]} for family in sorted(videos)},
    }), encoding="utf-8")
    run = subprocess.run([node, str(ROOT / "tools" / "ops" / "probe_clip_length.mjs"), str(handoff)],
                         cwd=str(ROOT), capture_output=True, text=True)
    sys.stdout.write(run.stdout)
    if run.stderr.strip():
        sys.stdout.write(run.stderr)
    check(run.returncode == 0, "the Composer's clipLength.ts agrees with the engine (node probe exit code)", str(run.returncode))

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
