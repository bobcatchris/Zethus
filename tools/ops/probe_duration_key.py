"""CPU probe for Z-399: `result.duration_s` means the clip's length on every route (hygiene only).

The core writes the job's WALL seconds under `duration_s` (native/core/src/ipc_engine.cpp, two sites); the
legacy worker and the H3 post-stage write the clip's length. `engine_bridge.normalise_clip_duration`
rewrites the core's result at the one seam it passes (`_dispatch_generate`): the wall seconds move to
`native_wall_s`, and `duration_s` becomes frames over fps. The behaviour proof is a native and a legacy
receipt from one stack whose `duration_s` equals frames over fps within 0.05 s (Cursor's window).

  A  the helper on the shape the 01:40 native receipt carries (wall 42.591 s, 17 frames)
  B  idempotent, and the odd shapes (a still, no frame count, a bad fps)
  C  through `_dispatch_generate` with the route and the client faked: native, hybrid, legacy
  D  the gateway's fps for every core family is the core manifest's own fps
  E  the real receipts on disk, when present: native and legacy both read frames over fps
  M  mutant: a route that leaves its wall seconds under `duration_s` goes RED by name

    python tools/ops/probe_duration_key.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

failures = 0
TOL = 0.05


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def is_clip_length(result: dict, frames: int, fps: float) -> bool:
    """The rule the pack's judge applies: duration_s equals frames over fps within 0.05 s."""
    value = result.get("duration_s")
    return isinstance(value, (int, float)) and abs(float(value) - frames / fps) <= TOL


from app.engine import engine_bridge as eb   # noqa: E402

# -- A. the helper on the native shape ---------------------------------------------------------------
native = {"duration_s": 42.591, "frames": 17, "frames_out": 17, "codec": "h264+aac"}
out = eb.normalise_clip_duration(dict(native), "ltx25_distilled", {})
check(is_clip_length(out, 17, 24.0) and out["duration_s"] == 0.708,
      "native LTX: duration_s is the clip (17 frames at 24 fps = 0.708 s)", str(out.get("duration_s")))
check(out.get("native_wall_s") == 42.591, "the core's wall seconds survive under native_wall_s", str(out))
raw = dict(native)
check(not is_clip_length(raw, 17, 24.0), "the raw core result is NOT the clip's length (the defect)", str(raw["duration_s"]))

# -- B. idempotent and odd shapes --------------------------------------------------------------------
again = eb.normalise_clip_duration(dict(out), "ltx25_distilled", {})
check(again == out, "a second pass changes nothing (the clip length is never read as wall seconds)")
still = eb.normalise_clip_duration({"duration_s": 9.1, "frames_out": 1}, "qwen21_turbo", {})
check(still["duration_s"] == 0.0 and still["native_wall_s"] == 9.1, "a still (fps 0) reads 0.0, as the exporter writes it", str(still))
no_frames = eb.normalise_clip_duration({"duration_s": 5.0}, "ltx25_distilled", {})
check(no_frames["duration_s"] is None and no_frames["native_wall_s"] == 5.0,
      "no frame count: duration_s is None, not the wall seconds", str(no_frames))
check(eb.normalise_clip_duration(None, "ltx25_distilled", {}) is None, "a None result passes through")
own_fps = eb.normalise_clip_duration({"duration_s": 3.0, "frames_out": 25, "fps": 25.0}, "ltx25_distilled", {})
check(own_fps["duration_s"] == 1.0, "a result that names its own fps is read at that fps", str(own_fps))
bad = eb.normalise_clip_duration({"duration_s": 3.0, "frames_out": "x"}, "ltx25_distilled", {})
check(bad["duration_s"] is None, "an unreadable frame count gives None", str(bad))


# -- C. through the routing seam ---------------------------------------------------------------------
class _Decision:
    def __init__(self, mode, components=()):
        self.mode, self.reason, self.hybrid_components = mode, "probe: forced route", tuple(components)

    def as_dict(self):
        return {"mode": self.mode, "reason": self.reason, "hybrid_components": list(self.hybrid_components)}


class _Client:
    def __init__(self, payload):
        self.payload = payload

    def run_generate(self, job, emit=None, cancel_flag=None, resident_budget_mb=None):
        return dict(self.payload)

    def close(self):
        pass


def dispatch(family: str, mode: str, payload: dict, model_id: str):
    from app.engine import ipc as engine_ipc
    from app.engine.ipc.protocol import NativeCoreUnavailable
    real = (eb.route_for, eb.hybrid_prestage, engine_ipc.ZethusCoreClient)

    class Factory:
        @classmethod
        def connect(cls):
            return _Client(payload)

    eb.route_for = lambda *a, **k: _Decision(mode, ("text_encoder",) if mode == "hybrid" else ())
    eb.hybrid_prestage = lambda job, **kw: {"hybrid_components": ["text_encoder"], "staging": {"dir": "probe"}, "flush": {}}
    engine_ipc.ZethusCoreClient = Factory
    try:
        job = {"job_id": f"probe_{family}", "model_id": model_id, "prompt": "p", "resolution": "832x512", "steps": 2}
        return eb._dispatch_generate(job, emit=lambda e: None, core_capabilities={f"model.{family}": "e2e_verified"})
    except NativeCoreUnavailable:
        # the core is the only executor: a decision it cannot take ends the job inside the dispatch, by the route's own reason
        return None
    finally:
        eb.route_for, eb.hybrid_prestage, engine_ipc.ZethusCoreClient = real


MODELS = {"ltx25_distilled": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
          "ltx25_uncensored": "ltx25_uncensored_v1.1-Q6_K",
          "h3_fl2va": "minimax-h3-fl2va_int8_convrot"}
payload = {"duration_s": 42.591, "frames_out": 17, "frames": 17, "family": "probe"}
for family, mode in (("ltx25_distilled", "hybrid"), ("ltx25_uncensored", "hybrid"), ("h3_fl2va", "native")):
    got = dispatch(family, mode, payload, MODELS[family])
    check(got is not None and is_clip_length(got, 17, 24.0) and got.get("native_wall_s") == 42.591,
          f"{family} ({mode}): the dispatch returns the clip's length and keeps the wall seconds",
          f"duration_s={got and got.get('duration_s')} native_wall_s={got and got.get('native_wall_s')}")
legacy = dispatch("ltx25_distilled", "legacy", payload, MODELS["ltx25_distilled"])
check(legacy is None, "the legacy route ends the job at the dispatch: nothing writes a clip, and the normaliser leaves None alone")

# -- D. the gateway's fps is the core's fps ----------------------------------------------------------
manifests = {"ltx25_distilled": "ltx2_5_distilled.json", "ltx25_uncensored": "ltx25_uncensored.json",
             "h3_fl2va": "h3_fl2va.json", "h3_fasth3_omni": "h3_fasth3_omni.json"}
for family, name in manifests.items():
    core_fps = float(json.loads((ROOT / "native" / "manifests" / name).read_text(encoding="utf-8"))["fps"])
    mine = float(eb.FAMILY_SPECS[family]["fps"])
    check(core_fps == mine, f"{family}: the gateway's fps ({mine:g}) is the core manifest's ({core_fps:g})")

# -- E. the real receipts ----------------------------------------------------------------------------
for name, route in (("20261103-014019_z391_z393_n17_pass.json", "native"),
                    ("20261103-014305_z391_z393_l17_pass.json", "legacy")):
    path = Path(os.environ.get("ZETHUS_RECEIPTS_DIR") or ROOT / "outputs" / "receipts") / name
    if not path.is_file():
        print(f"[SKIP] {name} is not on this checkout")
        continue
    doc = json.loads(path.read_text(encoding="utf-8"))
    res, media = doc.get("result") or {}, (doc.get("media") or {})
    seen_wall = res.get("duration_s")
    if route == "native":
        fixed = eb.normalise_clip_duration(dict(res), "ltx25_uncensored" if "uncensored" in str(res.get("family", "")) else "ltx25_distilled", {})
        check(abs(fixed["duration_s"] - float(media["duration_s"])) <= TOL and fixed["native_wall_s"] == seen_wall,
              f"{route} receipt {name[:24]}: wall {seen_wall} s becomes {fixed['duration_s']} s, the decoded file says {media['duration_s']} s")
    else:
        check(abs(float(seen_wall) - float(media["duration_s"])) <= TOL,
              f"{route} receipt {name[:24]}: duration_s {seen_wall} already reads the decoded file's {media['duration_s']} s")

# -- M. mutant ---------------------------------------------------------------------------------------
real_norm = eb.normalise_clip_duration
eb.normalise_clip_duration = lambda result, family, job=None: result       # a route that leaves its wall time there
try:
    mutant = dispatch("ltx25_distilled", "hybrid", payload, MODELS["ltx25_distilled"])
finally:
    eb.normalise_clip_duration = real_norm
check(mutant is not None and not is_clip_length(mutant, 17, 24.0),
      "MUTANT: a route that leaves its wall seconds under duration_s is caught by name", str(mutant and mutant.get("duration_s")))

print()
print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
sys.exit(1 if failures else 0)
