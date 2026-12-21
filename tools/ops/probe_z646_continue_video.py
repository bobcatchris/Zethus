"""CPU probe (hygiene only): M458 Z-646, Continue Video and Continue Last Video, on the rulings of Argon msg-469.

No card, no worker, no native core, no lease. The gateway's answers run through the real GenerateRequest and check_continuation with
the outputs folder pointed at a scratch tree. The bridge's tail runs on a lossless ffv1 fixture written to a scratch folder, and its
frames are checked against frames decoded from that fixture, so the codec does not decide the expectation.

  A  the plan (torch-free continuation.py): truncated_span; prefix_indices at no truncation, positive, negative, 30 to 24 fps and
     24 to 30 fps; the empty cases; the newest video by mtime over mp4, mov and mkv; outputs_relative; torch-free import
  B  the gateway (check_continuation): the 422s (two sources, a truncation with no source, an image family, a family without a
     continuation leg, H3 with a start image by upload or by path, Continue Last with an empty folder, a path outside the outputs
     tree, a missing file) and the answers (upload, path, /outputs URL, last, none)
  C  routing: job_inputs carries the source and the truncation; _refused_input refuses both on the two route kinds the core takes
     (two_stage, h3_staged); a job without continuation is not refused for it; both inputs are gateway-only
  D  the engine bridge's text pins: both video legs read the prefix and pass it as input_video with its frame count; LTX holds the
     conditioning at 1.0 with a prefix; feature_outcome copies the four record keys
  E  the bridge's continuation_prefix on the lossless fixture: h3_fl2va and ltx25_distilled (24 fps, no resample) at two truncations
     each; the frames are the tail of the truncated source; an upload gives the same tensor as a path; a 30 fps source resampled to
     24 fps gives the nearest-index tail; a truncation that leaves nothing raises
  J  mutants: each seeded defect is applied to a copy and must be caught by the check that judges it

    python tools/ops/probe_z646_continue_video.py
"""
from __future__ import annotations

import ast
import base64
import importlib
import os
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app import config                                       # noqa: E402

ENGINE = BACKEND / "app" / "engine"
CONT_PATH = ENGINE / "continuation.py"
ROUTING_PATH = ENGINE / "ipc" / "routing.py"
MAIN_PATH = BACKEND / "app" / "main.py"
BRIDGE_PATH = ENGINE / "engine_bridge.py"
CONT_SRC = CONT_PATH.read_text(encoding="utf-8")
ROUTING_SRC = ROUTING_PATH.read_text(encoding="utf-8")
MAIN_SRC = MAIN_PATH.read_text(encoding="utf-8")
BRIDGE_SRC = BRIDGE_PATH.read_text(encoding="utf-8")
BASE = config.WORKSPACE_ROOT / "Temp" / "z646_continue_probe"
BASE.mkdir(parents=True, exist_ok=True)
_ids = iter(range(100_000))
EPS = 1e-9


def show(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def scratch_dir(tag: str) -> Path:
    d = BASE / f"{tag}_{os.getpid()}_{next(_ids)}"
    d.mkdir(parents=True, exist_ok=False)
    return d


class Patch:
    """Set attributes on a module for the body of a with-block, and put them back."""

    def __init__(self, obj, **attrs):
        self.obj, self.attrs, self.saved = obj, attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.saved[k] = getattr(self.obj, k)
            setattr(self.obj, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.obj, k, v)
        return False


def load_module(src: str, name: str, package: str, path: Path):
    """A copy of a module from its mutated source. It is registered in sys.modules first: dataclasses look the module up by name."""
    mod = types.ModuleType(name)
    mod.__package__ = package
    mod.__file__ = str(path)
    sys.modules[name] = mod
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def function_from(src: str, name: str, ns: dict):
    """The one function ``name`` from ``src``, compiled alone against the namespace ``ns`` (a copy of the gateway's globals)."""
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"<{name}>", "exec"), ns)
    return ns[name]


# -- A: the plan -------------------------------------------------------------------------------------------------------
def a_checks(c) -> list[tuple[str, bool, str]]:
    out = []
    ts, pi = c.truncated_span, c.prefix_indices
    for args, want in (((40, 0), (0, 40)), ((40, 30), (0, 30)), ((40, 100), (0, 40)), ((40, -10), (0, 30)),
                       ((40, -40), (0, 0)), ((40, -50), (0, 0)), ((0, 0), (0, 0)), ((40, -1), (0, 39))):
        got = ts(*args)
        out.append((f"A1 truncated_span{args} = {want}", got == want, str(got)))
    got = pi(40, 0, 24, 24)
    out.append(("A2 no truncation, same fps: the last 17 of 40 are 23..39", got == list(range(23, 40)), str(got)))
    got = pi(40, 30, 24, 24)
    out.append(("A3 a positive N keeps the first N and takes that span's tail: 30 gives 13..29, not the head 0..16",
                got == list(range(13, 30)), str(got)))
    got = pi(40, -10, 24, 24)
    out.append(("A4 a negative N drops the last |N|: -10 gives 13..29", got == list(range(13, 30)), str(got)))
    out.append(("A5 a truncation that leaves no frames gives none", pi(40, -40, 24, 24) == [] and pi(0, 0, 24, 24) == [],
                f"{pi(40, -40, 24, 24)} {pi(0, 0, 24, 24)}"))
    out.append(("A6 a prefix of 0 gives none", pi(40, 0, 24, 24, 0) == [], str(pi(40, 0, 24, 24, 0))))
    out.append(("A7 a 17-frame source gives its own 17 frames", pi(17, 0, 24, 24) == list(range(17)), str(pi(17, 0, 24, 24))))
    got = pi(60, 0, 30, 24)
    inc = len(got) == 17 and all(a < b for a, b in zip(got, got[1:]))
    near = all(abs(g - 1.25 * i) <= 0.5 + EPS for g, i in zip(got, range(31, 48)))
    out.append(("A8 30 to 24 fps: 17 increasing frames, each the nearest source frame of its output frame (31..47 to 1.25 i), the last 59",
                inc and near and got[-1] == 59, str(got)))
    got = pi(48, 0, 24, 30)
    inc = len(got) == 17 and all(a <= b for a, b in zip(got, got[1:]))
    near = all(abs(g - 0.8 * i) <= 0.5 + EPS for g, i in zip(got, range(43, 60)))
    out.append(("A9 24 to 30 fps: 17 non-decreasing frames (upsampling repeats a frame), each the nearest source frame of its output frame (43..59 to 0.8 i), the last 47",
                inc and near and got[-1] == 47, str(got)))
    d = scratch_dir("newest")
    t0 = time.time()
    for name, dt in (("a.mp4", 0), ("b.mov", 10), ("c.mkv", 20), ("d.txt", 30)):
        f = d / name
        f.write_bytes(b"x")
        os.utime(f, (t0 + dt, t0 + dt))
    got = c.resolve_newest_video(d)
    out.append(("A10 the newest mp4, mov or mkv wins; a newer non-video is ignored", got is not None and got.name == "c.mkv",
                str(got and got.name)))
    out.append(("A11 an empty or missing folder has no newest video",
                c.resolve_newest_video(scratch_dir("empty")) is None and c.resolve_newest_video(d / "nope") is None, ""))
    root = scratch_dir("rel")
    inside = (root / "videos" / "x.mp4").resolve()
    outside = (root.parent / "x.mp4").resolve()
    traversal = (root / ".." / "x.mp4").resolve()
    out.append(("A12 outputs_relative: a file under the root is inside; a sibling and a ../ escape are not",
                c.outputs_relative(inside, root.resolve()) and not c.outputs_relative(outside, root.resolve())
                and not c.outputs_relative(traversal, root.resolve()), ""))
    code = (f"import sys; sys.path.insert(0, r'{BACKEND}'); import app.engine.continuation; "
            "print('torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
    out.append(("A13 continuation.py imports without torch (AGENTS rule 3)", r.returncode == 0 and r.stdout.strip() == "False",
                (r.stdout + r.stderr).strip()[-160:]))
    return out


# -- B: the gateway ----------------------------------------------------------------------------------------------------
def b_checks(check, gw) -> list[tuple[str, bool, str]]:
    from fastapi import HTTPException
    out = []
    root = scratch_dir("outputs")
    vids = root / "videos"
    vids.mkdir()
    old, clip, note = vids / "old.mp4", vids / "clip.mp4", vids / "note.txt"
    for f in (old, clip, note):
        f.write_bytes(b"v")
    now = time.time()
    os.utime(old, (now - 100, now - 100))
    os.utime(clip, (now - 10, now - 10))
    os.utime(note, (now + 50, now + 50))
    outside = scratch_dir("elsewhere") / "x.mp4"
    outside.write_bytes(b"x")
    H3 = {"generation_kind": "video", "engine_family": "h3_fl2va"}
    LTX = {"generation_kind": "video", "engine_family": "ltx25_distilled"}
    WAN = {"generation_kind": "video", "engine_family": "wan22"}
    SUL = {"generation_kind": "video", "engine_family": "sulphur"}
    UNW = {"generation_kind": "video", "engine_family": "unwired_video"}
    IMG = {"generation_kind": "image", "engine_family": "krea2_turbo"}
    # Z-665 (the start job's 422): the entry the gateway really reads is engine_bridge.describe_model's return, which
    # carries "kind" and no "generation_kind". These fixtures carry that real shape, so the gate is judged on it.
    REAL_LTX = {"kind": "video", "engine_family": "ltx25_distilled", "runnable": True}
    REAL_UNC = {"kind": "video", "engine_family": "ltx25_uncensored", "runnable": True}
    REAL_H3 = {"kind": "video", "engine_family": "h3_fl2va", "runnable": True}
    REAL_IMG = {"kind": "image", "engine_family": "krea2_turbo", "runnable": True}

    def req(**kw):
        return gw.GenerateRequest(model_id="probe_model", **kw)

    def run(r, entry):
        try:
            return ("answer", check(r, entry))
        except HTTPException as exc:
            return ("422", exc.status_code)

    with Patch(gw.config, OUTPUTS_ROOT=root, OUTPUTS_DIR=vids):
        refused = [
            ("B1 two continuation sources at once: 422", req(continue_video_b64="AAAA", continue_last_video=True), H3),
            ("B2 a truncation with no source: 422", req(continue_truncate=-5), H3),
            ("B3 an image family has no video to continue: 422", req(continue_video_b64="AAAA"), IMG),
            ("B17a the real catalogue shape of an image family (kind image): 422", req(continue_video_b64="AAAA"), REAL_IMG),
            ("B4 a video family with no continuation leg (unwired_video): 422", req(continue_video_b64="AAAA"), UNW),
            ("B4f wan22 with a start picture by upload: 422 (picture and continuation share input_video)",
             req(continue_video_b64="AAAA", image_b64="AAAA"), WAN),
            ("B4g wan22 with a start picture by path: 422", req(continue_last_video=True, image_path="x.png"), WAN),
            ("B16a wan22 continuation with an end picture by upload: 422", req(continue_video_b64="AAAA", image_end_b64="AAAA"), WAN),
            ("B16b H3 continuation with an end picture by path: 422", req(continue_last_video=True, image_end_path="x.png"), H3),
            ("B16c LTX continuation with an end picture by path: 422", req(continue_video_path=str(clip), image_end_b64="AAAA"), LTX),
            ("B16d sulphur continuation with an end picture: 422", req(continue_video_b64="AAAA", image_end_b64="AAAA"), SUL),
            ("B5 H3 with a start image by upload: 422", req(continue_video_b64="AAAA", image_b64="AAAA"), H3),
            ("B6 H3 with a start image by path: 422", req(continue_last_video=True, image_path="x.png"), H3),
            ("B8 a path outside the outputs tree: 422", req(continue_video_path=str(outside)), LTX),
            ("B9 a missing file under the outputs tree: 422", req(continue_video_path=str(vids / "missing.mp4")), LTX),
        ]
        detail = None
        try:
            check(req(continue_video_b64="AAAA", image_b64="AAAA"), WAN)
        except HTTPException as exc:
            detail = str(exc.detail)
        named = detail is not None and all(f in detail for f in ("image_b64", "continue_video_b64", "continue_video_path", "continue_last_video"))
        out.append(("B4h the wan22 422 names the picture and the continuation fields", named, str(detail)[:160]))
        end_detail = None
        try:
            check(req(continue_video_b64="AAAA", image_end_b64="AAAA"), LTX)
        except HTTPException as exc:
            end_detail = str(exc.detail)
        end_named = end_detail is not None and all(f in end_detail for f in ("image_end_b64", "image_end_path", "continue_video_b64", "continue_last_video"))
        out.append(("B16e the end-picture 422 names the end and the continuation fields", end_named, str(end_detail)[:160]))
        # B17e: the key the gate reads is the key the catalogue writes (a source pin, so a rename on either side is red)
        bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
        out.append(("B17e describe_model writes 'kind' (the key check_continuation reads)",
                    '{"kind": spec["kind"], "engine_family": key' in bridge_src, "describe_model return shape"))
        for label, r, entry in refused:
            got = run(r, entry)
            out.append((label, got == ("422", 422), str(got)))
        with Patch(gw.config, OUTPUTS_DIR=scratch_dir("empty_videos")):
            got = run(req(continue_last_video=True), H3)
        out.append(("B7 Continue Last with no video in the outputs folder: 422", got == ("422", 422), str(got)))
        valid = [
            ("B10 an upload answers ('upload', None)", req(continue_video_b64="AAAA", continue_truncate=-10), LTX, ("upload", None)),
            ("B11 a path under the outputs tree answers ('path', that file)", req(continue_video_path=str(clip)), LTX, ("path", clip)),
            ("B12 a /outputs URL answers ('path', that file)", req(continue_video_path="/outputs/videos/clip.mp4"), H3, ("path", clip)),
            ("B13 Continue Last answers ('last', the newest video; the .txt is ignored)", req(continue_last_video=True), H3,
             ("last", clip)),
            ("B17b the real catalogue shape: an LTX continuation answers ('upload', None)", req(continue_video_b64="AAAA"), REAL_LTX, ("upload", None)),
            ("B17c the real catalogue shape: the uncensored LTX continuation answers ('upload', None)", req(continue_video_b64="AAAA"), REAL_UNC, ("upload", None)),
            ("B17d the real catalogue shape: an H3 continuation by path answers ('path', that file)", req(continue_video_path=str(clip)), REAL_H3, ("path", clip)),
            ("B4a wan22 with a continuation and no picture: wired, answers ('upload', None)", req(continue_video_b64="AAAA"), WAN, ("upload", None)),
            ("B4b wan22 with a path continuation: wired, answers ('path', that file)", req(continue_video_path=str(clip)), WAN, ("path", clip)),
            ("B4c sulphur with a continuation: wired, answers ('upload', None)", req(continue_video_b64="AAAA"), SUL, ("upload", None)),
            ("B4d sulphur with a start picture and a continuation: no refusal (its picture rides image_start)",
             req(continue_video_b64="AAAA", image_b64="AAAA"), SUL, ("upload", None)),
            ("B15f an end picture with no continuation on LTX: no refusal", req(image_end_b64="AAAA"), LTX, (None, None)),
            ("B14 no source and no truncation: no continuation", req(), H3, (None, None)),
            # B15: the new 422s never touch a request that carries no continuation field, on any family the Studio sends
            ("B15a no continuation field on wan22: no refusal", req(), WAN, (None, None)),
            ("B15b no continuation field on LTX: no refusal", req(), LTX, (None, None)),
            ("B15c no continuation field on an image family: no refusal", req(), IMG, (None, None)),
            ("B15d explicit empty continuation fields on LTX: no refusal",
             req(continue_video_b64="", continue_video_path="", continue_last_video=False, continue_truncate=0), LTX, (None, None)),
            ("B15e an explicit truncate of 0 with no source on H3: no refusal", req(continue_truncate=0), H3, (None, None)),
        ]
        for label, r, entry, want in valid:
            got = run(r, entry)
            ok = False
            if got[0] == "answer":
                kind, value = got[1]
                ok = kind == want[0] and (value is None if want[1] is None else Path(value).resolve() == want[1].resolve())
            out.append((label, ok, str(got)))
    return out


# -- C: routing --------------------------------------------------------------------------------------------------------
def c_checks(rt) -> list[tuple[str, bool, str]]:
    out = []
    none = rt.job_inputs({})
    out.append(("C1 a job with no continuation carries no source and a truncation of 0",
                none["continue_video"] is False and none["continue_truncate"] == 0, str(none)))
    up = rt.job_inputs({"continue_source": "upload", "continue_truncate": -10})
    out.append(("C1 the source and the truncation are carried into the route's inputs",
                up["continue_video"] is True and up["continue_truncate"] == -10, str(up)))
    for kind in ("two_stage", "h3_staged"):
        entry = {"accepts": {"kind": kind}}
        ref = rt._refused_input(entry, up)
        out.append((f"C2 {kind}: a continuation is refused by name (the core has no field for it)",
                    ref is not None and ref[0] == "continue_video" and "drop the source video" in ref[2], str(ref)))
        ref_t = rt._refused_input(entry, rt.job_inputs({"continue_truncate": -5}))
        out.append((f"C2 {kind}: a truncation with no source is refused by name",
                    ref_t is not None and ref_t[0] == "continue_truncate", str(ref_t)))
        ref_none = rt._refused_input(entry, none)
        out.append((f"C3 {kind}: a job without continuation is not refused for it",
                    ref_none is None or ref_none[0] not in ("continue_video", "continue_truncate"), str(ref_none)))
    out.append(("C4 both continuation inputs are gateway-only (the core never reads them)",
                {"continue_video", "continue_truncate"} <= set(rt.GATEWAY_ONLY_INPUTS), ""))
    return out


# -- D: the bridge's text pins -----------------------------------------------------------------------------------------
def d_checks(src: str) -> list[tuple[str, bool, str]]:
    out = []
    n = src.count("cont, cont_record = continuation_prefix(job, family, width, height)")
    out.append(("D1 all three video legs (H3, LTX and wan22) read the prefix before generate", n == 3, f"{n} sites"))
    n = src.count('input_video=cont, prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),')
    out.append(("D2 both legs pass the prefix as input_video with its frame count", n == 2, f"{n} sites"))
    out.append(("D3 LTX holds full conditioning with a prefix: input_video_strength is 1.0 when there is one",
                "input_video_strength=(1.0 if cont is not None else denoise_strength_val)," in src, ""))
    out.append(("D5 the wan22 leg passes input_video (the continuation, else the picture) with its frame count",
                "input_video=cont if cont is not None else start," in src
                and src.count('prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),') == 3, ""))
    out.append(("D6 the wan22 leg refuses a picture with a continuation (both ride input_video)",
                "if cont is not None and start is not None:" in src
                and 'raise ValueError("wan22 takes a start picture or a continuation, not both: both ride input_video")' in src, ""))
    # 77f4a91b (Z-671) moved the H3 and LTX leg endings to '**(cont_record or {}),' (the reference record follows them);
    # the three leg endings are counted in both forms. read_text gives '\n' line ends.
    n = src.count("**(cont_record or {})})\n") + src.count("**(cont_record or {}),\n")
    out.append(("D7 the wan22 record carries the continuation keys (three legs end in **(cont_record or {})})",
                n == 3, f"{n} legs"))
    out.append(("D8 the wan22 black-first-frame fill is skipped with a continuation (its first frame is footage)",
                "if image is None and cont is None:" in src, ""))
    out.append(("D4 feature_outcome copies the four continuation record keys",
                '"continue_source", "continue_truncate", "continue_source_frames", "continue_prefix_frames"' in src, ""))
    return out


# -- E: the bridge's tail, on a lossless fixture -----------------------------------------------------------------------
def e_checks(eb, ex) -> list[tuple[str, bool, str]]:
    import numpy as np
    import torch
    from PIL import Image
    out = []
    ff = ex.find_ffmpeg()
    d = scratch_dir("bridge")

    def clip(name: str, n: int, fps: float) -> Path:
        path = d / name
        raw = b"".join(np.full((64, 64, 3), 4 * i, np.uint8).tobytes() for i in range(n))
        subprocess.run([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", str(fps),
                        "-i", "-", "-c:v", "ffv1", str(path)], input=raw, check=True, timeout=180, capture_output=True)
        return path

    def frames_of(path: Path) -> list:
        return [np.array(f, copy=True) for f in ex.decode_video_frames(path)]

    def tensor_of(frame) -> torch.Tensor:
        # the Python engine's _image_tensor arithmetic, kept here for the frame comparison
        return (torch.from_numpy(np.array(Image.fromarray(frame).resize((64, 64)))).float() / 127.5 - 1.0).permute(2, 0, 1)

    src24 = clip("src24.mkv", 60, 24)
    frames24 = frames_of(src24)
    out.append(("E0 the fixture decodes to 60 frames at 24 fps", len(frames24) == 60, str(len(frames24))))

    def tail_check(label, family, path, truncate, expect):
        job = {"continue_source": "path", "continue_video_path": str(path), "continue_truncate": truncate}
        t, rec = eb.continuation_prefix(job, family, 64, 64)
        want = torch.stack([tensor_of(frames24[i]) for i in expect], dim=1)
        ok = (t is not None and tuple(t.shape) == (3, len(expect), 64, 64) and torch.equal(t, want)
              and rec is not None and rec["continue_prefix_frames"] == len(expect) and rec["continue_source_frames"] == 60
              and rec["continue_truncate"] == truncate and rec["continue_source"] == "path")
        out.append((label, ok, f"frames {expect[0]}..{expect[-1]}" if expect else "none"))
        return t

    tail_check("E1 h3_fl2va, no truncation: the last 17 source frames (43..59), not the head", "h3_fl2va", src24, 0, list(range(43, 60)))
    tail_check("E2 h3_fl2va, -10: the last 17 of the first 50 (33..49)", "h3_fl2va", src24, -10, list(range(33, 50)))
    tail_check("E3 ltx25_distilled, no truncation: the last 17 (43..59)", "ltx25_distilled", src24, 0, list(range(43, 60)))
    tail_check("E4 ltx25_distilled, +20: the last 17 of the first 20 (3..19)", "ltx25_distilled", src24, 20, list(range(3, 20)))
    from app.engine import continuation as cp_mod
    wan_expect = list(cp_mod.prefix_indices(60, 0, 24.0, 16.0))     # wan22 runs at 16 fps: the 24 fps tail on that grid
    tail_check("E9 wan22 at 16 fps: the 24 fps source's tail on the 16 fps grid", "wan22", src24, 0, wan_expect)

    h3_tail = eb.continuation_prefix({"continue_source": "path", "continue_video_path": str(src24), "continue_truncate": 0},
                                     "h3_fl2va", 64, 64)[0]
    payload = base64.b64encode(src24.read_bytes()).decode("ascii")
    up_t, up_rec = eb.continuation_prefix({"continue_source": "upload", "continue_video_b64": "data:video/x-matroska;base64," + payload,
                                           "continue_truncate": 0}, "h3_fl2va", 64, 64)
    out.append(("E5 an upload (a data URL) gives the same tensor as the path: the tail of the same source",
                h3_tail is not None and up_t is not None and torch.equal(up_t, h3_tail) and up_rec["continue_source"] == "upload",
                str(None if up_rec is None else up_rec.get("continue_source"))))

    src30 = clip("src30.mkv", 60, 30)
    frames30 = frames_of(src30)
    out.append(("E6 the 30 fps fixture decodes to 60 frames", len(frames30) == 60, str(len(frames30))))
    t30, rec30 = eb.continuation_prefix({"continue_source": "path", "continue_video_path": str(src30), "continue_truncate": 0},
                                        "h3_fl2va", 64, 64)
    tensors30 = [tensor_of(f) for f in frames30]
    found = []
    for k in range(t30.shape[1]):
        col = t30[:, k]
        found.append(next((j for j, tt in enumerate(tensors30) if torch.equal(col, tt)), None))
    near = all(j is not None and abs(j - 1.25 * i) <= 0.5 + EPS for j, i in zip(found, range(31, 48)))
    out.append(("E7 30 fps source to h3_fl2va at 24 fps: the 17 nearest source frames of the output tail (31..47 to 1.25 i), the last 59",
                t30.shape[1] == 17 and None not in found and all(a < b for a, b in zip(found, found[1:])) and near
                and found[-1] == 59 and rec30["continue_source_fps"] == 30.0, str(found)))

    try:
        eb.continuation_prefix({"continue_source": "path", "continue_video_path": str(src24), "continue_truncate": -60},
                               "h3_fl2va", 64, 64)
        out.append(("E8 a truncation that leaves no frames raises", False, "it returned"))
    except ValueError as exc:
        out.append(("E8 a truncation that leaves no frames raises", "leaves none" in str(exc), str(exc)[:120]))
    return out


# -- mutants -----------------------------------------------------------------------------------------------------------
MUTANTS = [
    ("J1 the tail taken as the head (prefix_indices keeps the first 17)", "continuation",
     "    return indices[-int(prefix):] if int(prefix) > 0 else []", "    return indices[:int(prefix)] if int(prefix) > 0 else []"),
    ("J2 the truncation sign flipped (a negative N keeps the first |N|)", "continuation",
     "        return 0, max(0, count + truncate)", "        return 0, min(count, -truncate)"),
    ("J3 the native refusal of a continuation removed", "routing",
     '            if value:\n                return name, INPUT_LABELS[name], "the native core has no continuation field, so it would drop the source video"',
     '            if False:\n                return name, INPUT_LABELS[name], "the native core has no continuation field, so it would drop the source video"'),
    ("J4 the H3 start-image refusal removed", "main",
     '    if family.startswith("h3_") and (req.image_b64 or req.image_path):', "    if False:"),
    ("J5 the LTX strength not held at 1.0 with a prefix", "bridge",
     "input_video_strength=(1.0 if cont is not None else denoise_strength_val),", "input_video_strength=denoise_strength_val,"),
    ("J6 two continuation sources accepted", "main", "    if sum(named) > 1:", "    if False:"),
    ("J8 the wan22 leg does not pass the continuation (the picture or nothing)", "bridge",
     "                input_video=cont if cont is not None else start,", "                input_video=start,"),
    ("J9 the wan22 picture-plus-continuation guard removed", "bridge",
     "            if cont is not None and start is not None:", "            if False:"),
    ("J10 the wan22 gateway refusal removed", "main",
     '    if family.startswith("wan22") and (req.image_b64 or req.image_path):', "    if False:"),
    ("J11 the wired-family test removed (an unwired video family continues)", "main",
     "    if not family.startswith(CONTINUE_WIRED_FAMILIES):", "    if False:"),
    ("J12 the wan22 fill applied over a continuation's first frame", "bridge",
     "            if image is None and cont is None:", "            if image is None:"),
    ("J13 the end-picture refusal removed (a continuation with an end picture is accepted)", "main",
     "    if req.image_end_b64 or req.image_end_path:", "    if False:"),
    ("J7 the H3 leg does not pass the prefix", "bridge",
     '                attention_sparsity=attention_sparsity_val,\n                input_video=cont, prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),',
     "                attention_sparsity=attention_sparsity_val,"),
    ("J14 the LTX stage leg loses its continuation record (D7 counts three leg endings)", "bridge",
     "                    **(cont_record or {}),\n                    **_stage_route_record(result)})",
     "                    **_stage_route_record(result)})"),
]


def show_all(results, prefix=""):
    passed = failures = 0
    for label, ok, detail in results:
        show(prefix + label, ok, detail)
        passed += bool(ok)
        failures += not ok
    return passed, failures


def main() -> int:
    cp = importlib.import_module("app.engine.continuation")
    rt = importlib.import_module("app.engine.ipc.routing")
    eb = importlib.import_module("app.engine.engine_bridge")
    ex = importlib.import_module("app.engine.exporter")
    gw = importlib.import_module("app.main")

    passed = failures = 0
    for results in (a_checks(cp), b_checks(gw.check_continuation, gw), c_checks(rt), d_checks(BRIDGE_SRC), e_checks(eb, ex)):
        p, f = show_all(results)
        passed += p
        failures += f

    caught = total = 0
    for label, target, old, new in MUTANTS:
        total += 1
        src = {"continuation": CONT_SRC, "routing": ROUTING_SRC, "main": MAIN_SRC, "bridge": BRIDGE_SRC}[target]
        if src.count(old) != 1:
            show(f"J {label}: mutant not applied (anchor count {src.count(old)})", False)
            failures += 1
            continue
        mutated = src.replace(old, new, 1)
        try:
            if target == "continuation":
                res = a_checks(load_module(mutated, "app.engine.continuation_mut", "app.engine", CONT_PATH))
            elif target == "routing":
                res = c_checks(load_module(mutated, "app.engine.ipc.routing_mut", "app.engine.ipc", ROUTING_PATH))
            elif target == "main":
                check = function_from(mutated, "check_continuation", dict(gw.__dict__))
                res = b_checks(check, gw)
            else:
                res = d_checks(mutated)
        except Exception as exc:                                      # noqa: BLE001 - a raised check is a caught mutant
            res = [("mutant raised", False, f"{type(exc).__name__}: {str(exc)[:120]}")]
        bad = [lbl for lbl, ok, _ in res if not ok]
        show(f"J {label}: caught", bool(bad), (bad[0] if bad else "NOT CAUGHT"))
        caught += bool(bad)
        failures += not bad

    print()
    print(f"{passed} of {passed + failures} hold, {failures} failing; mutants caught {caught} of {total}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
