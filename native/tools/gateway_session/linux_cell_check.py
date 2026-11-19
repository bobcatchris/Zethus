#!/usr/bin/env python3
"""CPU-only: the record of a Linux cell's first gateway session (NVIDIA CUDA, or AMD HIP on the 9070 XT), held to what the qualification claim for that cell has to say.

linux_cell_session.py ran the plan of tools/baselines/ltx25_distilled_sm120.json through the product's own gateway, its Python worker's text
pre-stage and the CUDA core, on one card; this file reads what it recorded (legs.json, the core's own log beside it, the files the jobs left on
disk) and decides whether that record is the proof the claim names. It does not promote the family and does not edit the route table or the claim:
that is the owner's edit after the receipt passes. It prints the readings (never judged) after the verdict.

One judge for both lanes: the baseline's "backend" (cuda or hip) picks a profile (PROFILES: the vendor strings, the plugin's hash key, the one host allocation, the claim
files' names, the receipt's tag). The AMD cell adds one rule to group 7, the spill rule (amd-evicted-vram): the VRAM amdgpu says it moved out of the card, read from each
process's own fdinfo during the session, must be 0.0 for the core and for every other process of the session, and the gateway's own guard (the one that cancels a job on a
spill) must have judged that same figure live: its health names the rule, every job's one-second vram events carry the figure and a reading, and the guard's verdict on the
core was clean, never over, breach or unmeasured. The NVIDIA verdicts are held in place by the NVIDIA faults of --self-test, which this file keeps as they were; the AMD
faults are a separate block (self_test_amd).

The plan (c1 .. c5, the baseline's): a cold completion (the worker's text pre-stage encodes), a text-cache hit, the long workload (the largest
clip the route claims), a cancel at denoise step 3, a completion after the cancel.

Judged (a red makes the session FAIL; each is a way the claim would not be what it says):

    1. provenance: the record names the commit, the tracked tree under backend/, native/ and tools/ was clean before and after and the commit did
       not move, the core binary says it was built from clean sources at that commit, and the core's own core_ready line agrees (cuda backend)
    2. the route and the claim: the gateway read either the repository's own table and claims (--use-repo-tables) or a session copy that differs
       from them in the one entry and the one claim under test and in nothing else; the repository's table did not change while the session ran
       (and, for a session on the repository's own tables, is still the file the session ran under, and its entry for the cell sets the baseline's
       stage-2 ceiling and takes adapters or not as the baseline says: bounds.adapters); the core loaded a claim for this family at or above the route's minimum for the CUDA backend
    3. the plan ran: exactly the baseline's plan (the whole of it), each job the baseline's frozen request for its workload, accepted, ended as
       planned, one core process for all of them, the core and the gateway both alive at the end, no recorded error, no process of the session left
       after the teardown
    4. the hybrid route on the CUDA core: every completion ran on the zethus core for this family (execution_mode hybrid, backend cuda / nvidia /
       device), the text encoder in the worker and every other component native, stamped at or above the minimum, the clip the baseline's geometry,
       codec and audio, its file the size the result says; the cell the gateway's own function derives from the worker's hardware report is this cell (linux+sm120+single) and a core stayed connected
    5. the worker's own text pre-stage: c1 missed the text cache and timed a real encode, c2 hit the entry c1 made, the staged states are finite and
       the same bytes in every job of the prompt, the job's staging directory is gone, and (against the reference) they are the bytes the direct
       drive was given
    6. the results: every completion of a workload left byte-identical stage latents and a byte-identical clip (before and after the cancel), the
       files are on disk, match their digests, are F32, finite and not all zero, and are the direct-drive reference's bytes for that workload
    7. the memory bar: every job's own peak (the core's counted peak) under the card's cap, the board's rise inside the cap, no violation event and no
       failed job, the worker's shared limit 0.0, the plugin free of calls that put a device buffer in host memory, and the card back at its
       starting level after the session. (Shared GPU memory is a Windows notion: this platform has no counter for it, the events say so, and this file
       says so; a pass here is not memory_verified.)
    8. the cancel: c4 ended cancelled on the requested step with no clip, the gateway's own figure and the core's own figure (its log's
       flag_to_returned) both inside the bound, the core freed memory, and the next job (c5) started from a card that had given it back
    9. the core's own log: for every job the GENERATE line, an exit line and a device-memory timeline (counted, ordered, spanning the phases)
   10. the record's own health: the schema, the lease, a zero exit, no timeout, both process groups torn down, the references read
   11. the pictures (a baseline whose workloads declare "pictures": image to video; its "stage_claims" name the core's picture stages, ltx.first_frame and
       ltx.last_frame): the files the session sent are the declared ones by digest; each completion says the core held the first frame at latent frame 0 and
       guided the clip with the last at its last pixel frame, both at strength 1, and that the picture stage staged exactly that picture (digest, served size,
       both stage sizes, the cache entry on disk the digest of the file it names, a miss and an encode the first time a picture is used and a hit on the same key
       after); the direct-drive reference was given the same staged latents (the digests it printed) and held them at the same frame and strength; the first
       frame's latent in each stage's output is the staged latent (within bfloat16 rounding) and the decoded first and last frames of the clip are the pictures
       within the baseline's bars (PSNR), the right way round; the picture cache holds the entries the jobs used and no other
   12. the numerics (a baseline that declares "numerics": {"ltx_linear": "w8a8"}): the stack's environment did not name a form (ZETHUS_LTX_LINEAR,
       ZETHUS_LTX_ATTENTION unset), every completion says in its result (ltx_layers) that the stages held their linears as the checkpoint's int8 rows (or, for
       "w8a16", none of them), and so does the direct-drive reference's log, from a clean tree

   13. the adapters (a baseline whose workloads declare "loras", each with an "adapter_role" and the adapter-less workload it is "against"): the baseline pins each
       adapter file by size and digest and the file the engine named is that file; the control (every weight 0) leaves the adapter-less job's bytes (stage latents
       and clip) and the engine's account says the adapter was opened and applied to no layer; an adapter at weight 1 leaves other bytes in both stages and its own clip, finite
       and not all zero, and the same bytes every time (and after a cancel of an adapter job); the engine's account (result.adapters, features.loras_applied) names
       the file, its weight and every one of its layers, none skipped; an adapter-less job after the adapter jobs is still the direct-drive reference's bytes;
       the plan holds a control, an adapter job twice, a cancel of one and an adapter job at the route's ceiling

Read, not judged: per job the wall, cold load, pre-stage and its encode, denoise, steady step, the core's and the board's peaks, the bank plan;
the versions of the gateway's interpreter and its libraries; the card and its link.

    python linux_cell_check.py --legs legs.json [--reference WORKLOAD=RECEIPT ...] [--reference-clip WORKLOAD=FILE ...] [--no-receipt]
    python linux_cell_check.py --self-test        # a synthetic clean session passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_<nvtp1|amdtp1>_linux_cell_check_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from array import array
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LADDER = ["unsupported", "build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled"]
LEGS_SCHEMA = "zethus.linux_cell_legs/1"
HOST_SIDE_COMPONENTS = {"text_encoder"}
ENCODER_WEIGHT_FLOOR_BYTES = 100 * (1 << 20)   # the core's video VAE encoder holds about 608 MiB of weights (bfloat16); a stage that reports far less did not load them

# What differs between the two backends this judge reads, keyed by the baseline's "backend": the word the checks use for it, the vendor string the core's result
# carries, what the worker's hardware report says, the key the record hashes the plugin under, the one host allocation the plugin may make (the pinned staging ring
# of the copy path: default flags), whether the lane reads amdgpu's per-process counters (the spill rule of the AMD cell: the core's evicted VRAM must read 0.0) and
# the lane's name in a receipt. A claim file's name carries the backend and, off CUDA, the cell too (a second hip claim, for another platform, must not collide
# with the Windows one): ltx25_distilled_cuda.json, ltx25_distilled_hip_linux_gfx1201.json.
PROFILES = {
    "cuda": {"label": "CUDA", "vendor": "nvidia", "hardware_vendor": "NVIDIA", "hardware_backend": "cuda", "card_words": "an NVIDIA CUDA card",
             "plugin_key": "cuda_plugin_sha256", "plugin_name": "cuda plugin", "host_site_flag": "cudaHostAllocDefault", "host_site_file": "src/cuda_context.cpp",
             "has_fdinfo": False, "receipt_tag": "nvtp1"},
    "hip": {"label": "HIP", "vendor": "amd", "hardware_vendor": "AMD", "hardware_backend": "rocm", "card_words": "an AMD ROCm card",
            "plugin_key": "hip_plugin_sha256", "plugin_name": "hip plugin", "host_site_flag": "hipHostMallocDefault", "host_site_file": "src/hip_context.cpp",
            "has_fdinfo": True, "receipt_tag": "amdtp1"},
}


def profile_of(backend, cell) -> dict:
    """The profile of a baseline's backend (an unknown one reads as CUDA's, and a check says that it is not one this judge knows), with the claim files' tag."""
    out = dict(PROFILES.get(backend) or PROFILES["cuda"])
    out["known"] = backend in PROFILES
    out["claim_tag"] = "cuda" if backend == "cuda" else f"{backend}_{str(cell).replace('+', '_')}"
    return out


# ------------------------------------------------------------------------------------------------ small readers

def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def dig(obj, path: str, default=None):
    cur = obj
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def stage2_tokens_of(res) -> int | None:
    """The stage-2 video token count a completion ran with. The gateway's bank plan carries it for a family with a demand curve (the distilled one);
    a family without one (the uncensored one) gets a flat plan with no count, so the core's own reading stands in: the latent it decoded
    (decode_tiling.latent: frames x height x width, the stage-2 latent in the pipeline's own units)."""
    planned = dig(res, "bank_plan.tokens")
    if planned is not None:
        return planned
    latent = dig(res, "decode_tiling.latent")
    if isinstance(latent, dict) and all(isinstance(latent.get(k), int) for k in ("frames", "height", "width")):
        return latent["frames"] * latent["height"] * latent["width"]
    return None


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_latent(path: Path) -> dict:
    """The one F32 'latent' tensor of a safetensors file: its extents, whether every value is finite, whether any is not zero."""
    with path.open("rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
        info = header.get("latent")
        if info is None:
            return {"error": "no 'latent' tensor"}
        begin, end = info["data_offsets"]
        handle.seek(8 + header_len + begin)
        raw = handle.read(end - begin)
    out = {"dtype": info.get("dtype"), "shape": info.get("shape")}
    if info.get("dtype") != "F32":
        out["error"] = f"dtype {info.get('dtype')}"
        return out
    values = array("f")
    values.frombytes(raw)
    out["finite"] = all(math.isfinite(v) for v in values)
    out["nonzero"] = any(v != 0.0 for v in values)
    out["count"] = len(values)
    return out


CORE_SESSION = re.compile(r"^\[core\] (control|events) session (\d+) (opened|closed)")
CORE_GENERATE = re.compile(r"^\[core\] GENERATE (\S+) model '([^']*)'")
CORE_EXIT = re.compile(r"^\[core\] job (\S+) exit kind=(\w+)(.*)$")
CORE_MEM = re.compile(r"^\[core\] job (\S+) device_memory (\{.*\})\s*$")
CORE_TEXT = re.compile(r"^\[core\] job (\S+) core_text tokens=(\d+) ids_sha256=([0-9a-f]{64}) layers_s=([\d.]+) load_s=([\d.]+) total_s=([\d.]+)\s*$")
# the core's own picture stage (IPC 1.7): one line a job that carried its pictures as pixels (ipc_engine.cpp, run_family)
CORE_PICTURES = re.compile(r"^\[core\] job (\S+) core_pictures pictures=(\d+) activation=(f32|bf16) weight_bytes=(\d+) made_s=([\d.]+) total_s=([\d.]+)\s*$")
KV = re.compile(r"(\w+)=([-+\d.eE]+)")


def parse_core_log(path: Path) -> dict:
    out = {"ready": [], "generate": {}, "exit": {}, "memory": {}, "core_text": {}, "core_pictures": {}, "lines": 0, "max_open_control": 0, "open_control_at_end": 0, "refused": 0}
    if not path.is_file():
        return out
    open_control: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        out["lines"] += 1
        m = CORE_SESSION.match(line)
        if m:
            if m.group(1) == "control":
                (open_control.add if m.group(3) == "opened" else open_control.discard)(m.group(2))
                out["max_open_control"] = max(out["max_open_control"], len(open_control))
            continue
        if "connection refused" in line:
            out["refused"] += 1
            continue
        if line.startswith("{") and "core_ready" in line:
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict) and record.get("event") == "core_ready":
                out["ready"].append(record)
            continue
        m = CORE_GENERATE.match(line)
        if m:
            out["generate"][m.group(1)] = m.group(2)
            continue
        m = CORE_EXIT.match(line)
        if m:
            out["exit"][m.group(1)] = {"kind": m.group(2), **{k: float(v) for k, v in KV.findall(m.group(3))}}
            continue
        m = CORE_MEM.match(line)
        if m:
            try:
                out["memory"][m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            continue
        m = CORE_TEXT.match(line)
        if m:   # the core's own text stage (IPC 1.4): one line a job, the ids' digest and the stage's seconds
            out["core_text"][m.group(1)] = {"tokens": int(m.group(2)), "ids_sha256": m.group(3), "layers_s": float(m.group(4)), "load_s": float(m.group(5)), "total_s": float(m.group(6))}
            continue
        m = CORE_PICTURES.match(line)
        if m:   # the core's own picture stage (IPC 1.7): one line a job, how many pictures it encoded, in which type, at what weight, and the stage's seconds
            out["core_pictures"][m.group(1)] = {"pictures": int(m.group(2)), "activation": m.group(3), "weight_bytes": int(m.group(4)), "made_s": float(m.group(5)),
                                                "total_s": float(m.group(6))}
    out["open_control_at_end"] = len(open_control)
    return out


def derive_cell(hardware: dict | None, recorded_platform: str | None) -> str:
    """The cell the gateway's own capability_cell() derives from the worker's hardware report (the repository's function, torch-free)."""
    if not (recorded_platform or "").startswith("linux") or not sys.platform.startswith("linux"):
        return f"not derivable here (recorded on {recorded_platform}, checked on {sys.platform}): this check judges a Linux cell"
    backend_dir = str(REPO / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.engine.ipc import routing  # noqa: E402 - the gateway's own code, imported where it is needed
    return routing.capability_cell(hardware)


RUN_STAGE = re.compile(r"run (\d+): stage(\d): (\d+) bytes, sha256 ([0-9a-f]{64})")
TEXT_FILE = re.compile(r"text conditioning file: (\d+) bytes, sha256 ([0-9a-f]{64})")
TEXT_IDS = re.compile(r"text conditioning ids: (\d+) ids, sha256 ([0-9a-f]{64})")   # a direct drive whose conditioning is the core's own encode (ZETHUS_TEST_LTX_GEMMA_IDS)
RUN_LAYERS = re.compile(r"run (\d+): stage layers: int8 rows (\d+), decoded (\d+)")   # the form the run's linears were held in (the job result's ltx_layers)
REF_FIRST_FILE = re.compile(r"first frame latent file: (\d+) bytes, sha256 ([0-9a-f]{64})")   # a direct drive given staged picture latents (ZETHUS_TEST_LTX_FIRST_FRAME_LATENT)
REF_LAST_FILE = re.compile(r"last frame latent file: (\d+) bytes, sha256 ([0-9a-f]{64})")
REF_FIRST_PIXELS = re.compile(r"first frame pixels file: (\d+) bytes, sha256 ([0-9a-f]{64})")   # a direct drive given prepared pixels (ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS, IPC 1.7)
REF_LAST_PIXELS = re.compile(r"last frame pixels file: (\d+) bytes, sha256 ([0-9a-f]{64})")
REF_CORE_PICTURES = re.compile(r"core pictures: (\d+) picture\(s\) encoded by the core's own video VAE encoder \((\w+) activations\), weights (\d+) MiB")
REF_FIRST_HELD = re.compile(r"first frame: held at latent frame (\d+), strength ([-+\d.eE]+)")
REF_LAST_GUIDED = re.compile(r"last frame: guided at pixel frame (\d+), strength ([-+\d.eE]+)")


def read_reference(receipt_ref: str, repo: Path) -> dict:
    """The digests a direct-drive run left (cuda_ltx25_distilled_run_test): read from the log its receipt names, with the receipt's own verdict and commit."""
    path = Path(receipt_ref)
    if not path.is_absolute():
        path = repo / path
    out: dict = {"receipt": str(receipt_ref), "ok": False}
    if not path.is_file():
        out["error"] = "receipt not found"
        return out
    receipt = json.loads(path.read_text(encoding="utf-8"))
    out["verdict"] = receipt.get("verdict")
    out["commit"] = dig(receipt, "code.commit")
    out["tree_dirty"] = dig(receipt, "code.tree_dirty")
    out["test"] = dig(receipt, "what_ran.test")
    log_path = repo / str(dig(receipt, "log.path", ""))
    if not log_path.is_file():
        out["error"] = f"log {dig(receipt, 'log.path')} not found"
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stages: dict[str, set] = {"1": set(), "2": set()}
    for _, stage, _, digest in RUN_STAGE.findall(text):
        stages[stage].add(digest)
    runs = len({r for r, *_ in RUN_STAGE.findall(text)})
    text_match = TEXT_FILE.search(text)
    ids_match = TEXT_IDS.search(text)
    first_file, last_file = REF_FIRST_FILE.search(text), REF_LAST_FILE.search(text)
    first_pixels, last_pixels, core_pictures = REF_FIRST_PIXELS.search(text), REF_LAST_PIXELS.search(text), REF_CORE_PICTURES.search(text)
    first_held, last_guided = REF_FIRST_HELD.search(text), REF_LAST_GUIDED.search(text)
    out.update({"runs": runs, "stage1": sorted(stages["1"]), "stage2": sorted(stages["2"]),
                "text_sha256": text_match.group(2) if text_match else None,
                "ids_count": int(ids_match.group(1)) if ids_match else None, "ids_sha256": ids_match.group(2) if ids_match else None,
                "layers": [[int(rows), int(decoded)] for _, rows, decoded in RUN_LAYERS.findall(text)],
                "first_latent_sha256": first_file.group(2) if first_file else None, "last_latent_sha256": last_file.group(2) if last_file else None,
                "first_pixels_sha256": first_pixels.group(2) if first_pixels else None, "last_pixels_sha256": last_pixels.group(2) if last_pixels else None,
                "core_pictures": ({"pictures": int(core_pictures.group(1)), "activation": core_pictures.group(2), "weight_mib": int(core_pictures.group(3))}
                                  if core_pictures else None),
                "first_held": [int(first_held.group(1)), float(first_held.group(2))] if first_held else None,
                "last_guided": [int(last_guided.group(1)), float(last_guided.group(2))] if last_guided else None})
    out["ok"] = (out["verdict"] == "PASS" and runs >= 2 and len(stages["1"]) == 1 and len(stages["2"]) == 1)
    return out


# ------------------------------------------------------------------------------------------------ what the picture checks read

def read_tensors(path: Path) -> dict:
    """The tensors of a safetensors file by name: dtype, shape and the raw bytes of each."""
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + header_len])
    base = 8 + header_len
    return {name: {"dtype": info["dtype"], "shape": info["shape"], "raw": raw[base + info["data_offsets"][0]:base + info["data_offsets"][1]]}
            for name, info in header.items() if name != "__metadata__"}


def held_frame_error(latent: dict, picture: dict) -> float | None:
    """How far latent frame 0 of a stage's output latent ([channels, frames, height, width], float32) is from the staged latent of the picture the clip was held at
    ([1, channels, 1, height, width], or without the batch axis): the largest difference over the larger of the two values' magnitudes (and 1e-3), so that a
    bfloat16 rounding of the value reads as at most 2**-8 and a frame that was not held reads as large. Infinity for a value that is not a number; None when the two
    cannot be compared (a dtype, a shape, a size)."""
    if latent["dtype"] != "F32" or picture["dtype"] != "F32":
        return None
    shape, pshape = latent["shape"], picture["shape"][-4:]
    if len(shape) != 4 or len(pshape) != 4 or pshape[1] != 1 or [shape[0], shape[2], shape[3]] != [pshape[0], pshape[2], pshape[3]]:
        return None
    channels, frames, height, width = shape
    plane = height * width
    lat, pic = array("f"), array("f")
    lat.frombytes(latent["raw"])
    pic.frombytes(picture["raw"])
    if sys.byteorder == "big":
        lat.byteswap()
        pic.byteswap()
    if len(lat) != channels * frames * plane or len(pic) != channels * plane:
        return None
    worst = 0.0
    for c in range(channels):
        a = lat[c * frames * plane:c * frames * plane + plane]
        b = pic[c * plane:(c + 1) * plane]
        for x, y in zip(a, b):
            d = abs(x - y)
            if d != d:
                return math.inf
            if d:
                worst = max(worst, d / max(abs(x), abs(y), 1e-3))
    return worst


def decode_rgb(path: Path, frame: int | None = None) -> bytes | None:
    """The rgb24 pixels of frame `frame` of a clip's video stream, or of a picture file (frame None), as ffmpeg decodes them; None when it cannot."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    if frame is not None:
        cmd += ["-vf", f"select=eq(n\\,{int(frame)})", "-fps_mode", "passthrough"]
    cmd += ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 and done.stdout else None


def psnr_rgb(a: bytes | None, b: bytes | None) -> float | None:
    """PSNR in dB between two buffers of 8-bit pixels (capped at 99 for identical ones); None when either is missing, empty or the sizes differ."""
    if a is None or b is None or not a or len(a) != len(b):
        return None
    squares = sum((x - y) * (x - y) for x, y in zip(a, b))
    return 99.0 if squares == 0 else min(99.0, 10.0 * math.log10(255.0 * 255.0 / (squares / len(a))))


def encode_total_ms(value) -> float:
    """The milliseconds a picture's encode took, as the stage records them: one number, or a mapping of the two stages' encodes (stage_1, stage_2), which is summed."""
    def number(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    if isinstance(value, dict):
        return float(sum(x for x in value.values() if number(x)))
    return float(value) if number(value) else 0.0


def latent_distance(a: Path, b: Path) -> dict:
    """How far one stage latent is from another (never judged): relative L2 to b, cosine, the share of equal values. Both files hold one F32 'latent'."""
    try:
        ta, tb = read_tensors(a).get("latent"), read_tensors(b).get("latent")
        if not ta or not tb or ta["dtype"] != "F32" or tb["dtype"] != "F32" or ta["shape"] != tb["shape"]:
            return {"error": "not two F32 latents of one shape"}
        va, vb = array("f"), array("f")
        va.frombytes(ta["raw"])
        vb.frombytes(tb["raw"])
        dd = na = nb = ab = 0.0
        same = 0
        for x, y in zip(va, vb):
            d = x - y
            dd += d * d
            na += x * x
            nb += y * y
            ab += x * y
            same += x == y
        return {"rel_l2": round(math.sqrt(dd / nb), 5) if nb else None, "cosine": round(ab / math.sqrt(na * nb), 5) if na and nb else None,
                "equal_fraction": round(same / len(va), 5) if len(va) else None}
    except Exception as exc:  # noqa: BLE001 - a reading, never a verdict
        return {"error": f"{type(exc).__name__}: {exc}"}


# ------------------------------------------------------------------------------------------------ the judgement

class Verdict:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, group: int, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def failed(self) -> list[dict]:
        return [c for c in self.checks if not c["ok"]]


def judge(legs: dict, session_dir: Path, references: dict[str, dict], reference_clips: dict[str, str], repo: Path = REPO) -> tuple[Verdict, dict]:
    v = Verdict()
    readings: dict = {"jobs": []}
    baseline_path = repo / str(dig(legs, "baseline.path", ""))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    family, cell, backend = baseline.get("family"), baseline.get("cell"), baseline.get("backend")
    P = profile_of(backend, cell)
    bounds = baseline.get("bounds", {})
    jobs = legs.get("jobs", [])
    by_id = {j.get("id"): j for j in jobs}
    core = parse_core_log(session_dir / "core_stderr.log")
    minimum = "e2e_verified"
    # The text route the baseline declares: the worker's own pre-stage (the default, and every baseline before v3) or the core's Gemma 4 stage (IPC 1.4,
    # "text_route": "core"). The route table's entry is the same for both (the gateway sends token ids only to a core that advertises text.gemma4 and is
    # asked to); what differs is what a completion's receipt has to say about where the text came from.
    text_route = baseline.get("text_route", "worker")
    core_text = text_route == "core"
    # The core's own stages a baseline asks the session to earn a claim for ("stage_claims": ["ltx.first_frame", "ltx.last_frame"] for image to video; ["text.gemma4"] on a
    # cell whose text stage the repository does not claim yet: the session grants itself that claim, and the repository's own file takes its place after the receipt).
    stage_claim_names = [str(n) for n in baseline.get("stage_claims") or []]
    workloads = baseline.get("workloads") or {}
    picture_baseline = any((w or {}).get("pictures") for w in workloads.values())
    # The route a job's pictures take, which the baseline declares: "worker" (the default, and every baseline before the pixel route) is the gateway's picture stage, a worker
    # child that encodes each picture and the core holding the staged latents (ltx.first_frame, ltx.last_frame); "core" (IPC 1.7) is the gateway preparing pixels and the
    # core encoding them itself (ltx.picture_encode). The receipts of the two say different things about where the latents came from.
    picture_route = str(baseline.get("picture_route") or "worker")
    core_pictures = picture_baseline and picture_route == "core"

    # ---- 10 (first, because everything below reads the record): the record's own health
    v.add(10, "the record is this checker's version", legs.get("schema") == LEGS_SCHEMA, str(legs.get("schema")))
    v.add(10, "the record names no error", not legs.get("errors"), "; ".join(legs.get("errors") or []) or "none")
    v.add(10, "the baseline is the file the session read", bool(baseline) and sha256_file(baseline_path) == dig(legs, "baseline.sha256"),
          f"{dig(legs, 'baseline.path')}")
    v.add(10, "the baseline's backend is one this judge knows (cuda, hip)", P["known"], str(backend))
    v.add(10, "the baseline's picture route is worker or core, and only a baseline whose workloads send pictures names the core's",
          picture_route in ("worker", "core") and (picture_baseline or picture_route == "worker"), f"{picture_route!r}, pictures declared: {picture_baseline}")
    picture_stage_names = {"ltx.first_frame", "ltx.last_frame", "ltx.picture_encode"}
    v.add(10, "the stage claims the baseline asks the session to earn are its picture route's: ltx.picture_encode alone for the core route, never that one for the worker route",
          ((("ltx.picture_encode" in stage_claim_names) and not (set(stage_claim_names) & {"ltx.first_frame", "ltx.last_frame"})) if core_pictures
           else ("ltx.picture_encode" not in stage_claim_names)), f"route {picture_route!r}, claims {sorted(set(stage_claim_names) & picture_stage_names)}")
    lease = legs.get("lease") or {}
    v.add(10, "the session ran under the GPU lease and exited 0 without a timeout",
          bool(lease) and lease.get("session_exit_code") == 0 and not lease.get("timed_out"),
          f"exit {lease.get('session_exit_code')}, timed_out {lease.get('timed_out')}, task {lease.get('task')}")
    td = legs.get("teardown") or []
    v.add(10, "both process groups the session started ended (gateway, core)",
          len(td) == 2 and all(t.get("exit_code") is not None for t in td), json.dumps(td)[:200])
    for wl, ref in references.items():
        v.add(10, f"the direct-drive reference of '{wl}' was read: a passing receipt, two runs with one digest per stage",
              bool(ref.get("ok")), json.dumps({k: ref.get(k) for k in ("receipt", "verdict", "runs", "error")})[:240])
    v.add(10, "a reference was given for every workload of the plan",
          all(wl in references for wl in {j.get("workload") for j in jobs}), f"given: {sorted(references)}")

    # ---- 1. provenance
    code = legs.get("code") or {}
    commit = str(code.get("commit") or "")
    v.add(1, "the record names the commit", bool(re.fullmatch(r"[0-9a-f]{40}", commit)), commit[:12])
    v.add(1, "the tracked tree under backend/ native/ tools/ was clean before and after (and no untracked file there), and the commit did not move",
          code.get("tracked_dirty_before") == [] and code.get("tracked_dirty_after") == [] and code.get("untracked_before") == []
          and code.get("commit_after") == commit,
          f"dirty before {code.get('tracked_dirty_before')}, after {code.get('tracked_dirty_after')}, untracked {code.get('untracked_before')}")
    version = str(code.get("core_version") or "")
    m = re.search(r"git ([0-9a-f]{7,40}),? native sources clean", version)
    v.add(1, "the core binary says it was built from clean sources at that commit", bool(m) and commit.startswith(m.group(1)), version)
    ready = core["ready"]
    v.add(1, f"the core's own core_ready line names the commit and the {P['label']} backend",
          len(ready) >= 1 and commit.startswith(str(ready[0].get("commit"))) and ready[0].get("backend") == backend,
          f"{ready[0].get('commit') if ready else None} / {ready[0].get('backend') if ready else None}")
    v.add(1, f"the {P['plugin_name']} and the core binary are hashed in the record", bool(code.get("core_sha256")) and bool(code.get(P["plugin_key"])), "")

    # ---- 2. the route and the claim
    tables = legs.get("tables") or {}
    repo_table_path = repo / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    repo_table = json.loads(repo_table_path.read_text(encoding="utf-8")) if repo_table_path.is_file() else {}
    v.add(2, "the repository's route table did not change while the session ran",
          tables.get("repo_routes_sha256") == code.get("routes_sha256_after") and bool(tables.get("repo_routes_sha256")), "")
    if tables.get("source") == "repo":
        entry = next((r for r in repo_table.get("routes", []) if r.get("family") == family and r.get("capability_cell") == cell), None)
        v.add(2, "the repository's own table carries this family's entry for this cell at the minimum or above",
              bool(entry) and rank(entry.get("qualification")) >= rank(repo_table.get("minimum_qualification")) and entry.get("mode") == "hybrid"
              and entry.get("hybrid_components") == ["text_encoder"], json.dumps(entry)[:200])
        v.add(2, "the repository's entry sets the baseline's stage-2 ceiling and takes adapters exactly when the baseline says so (bounds.adapters; a baseline that does not say sends none and judges none)",
              bool(entry) and entry.get("max_stage2_tokens") == bounds.get("stage2_tokens_ceiling")
              and (bounds.get("adapters") is None or dig(entry, "accepts.adapters") is bounds.get("adapters")),
              f"{(entry or {}).get('max_stage2_tokens')} vs {bounds.get('stage2_tokens_ceiling')}, adapters {dig(entry or {}, 'accepts.adapters')}")
        v.add(2, "the repository's route table is still the file the session ran under",
              bool(tables.get("repo_routes_sha256")) and sha256_file(repo_table_path) == tables.get("repo_routes_sha256"), "")
        claim_path = repo / "native" / "qualification" / f"{family}_{P['claim_tag']}.json"
        claim = json.loads(claim_path.read_text(encoding="utf-8")) if claim_path.is_file() else {}
        v.add(2, f"the repository carries this family's claim for the {P['label']} backend and cell at the minimum or above",
              claim.get("backend") == backend and claim.get("cell") == cell and rank(claim.get("state")) >= rank(minimum), json.dumps(claim)[:160])
        if core_text:
            # the core's own stage is claimed by a file of the claims directory's stages directory (a core built before the stages never reads it)
            stage_path = repo / "native" / "qualification" / "stages" / f"text_gemma4_{P['claim_tag']}.json"
            stage = json.loads(stage_path.read_text(encoding="utf-8")) if stage_path.is_file() else {}
            v.add(2, f"the repository carries the core's text stage claim (text.gemma4, native/qualification/stages) for the {P['label']} backend and cell at the minimum or above, "
                     "which the committed claim must say for the stage to be the default",
                  stage.get("family") == "text.gemma4" and stage.get("backend") == backend and stage.get("cell") == cell and rank(stage.get("state")) >= rank(minimum)
                  and bool(stage.get("receipts")), json.dumps(stage)[:160])
        for stage_name in stage_claim_names:
            stage_file = repo / "native" / "qualification" / "stages" / f"{stage_name.replace('.', '_')}_{P['claim_tag']}.json"
            held = json.loads(stage_file.read_text(encoding="utf-8")) if stage_file.is_file() else {}
            v.add(2, f"the repository carries the core's {stage_name} stage claim (native/qualification/stages) for the {P['label']} backend and cell at the minimum or above, citing receipts",
                  held.get("family") == stage_name and held.get("backend") == backend and held.get("cell") == cell and rank(held.get("state")) >= rank(minimum)
                  and bool(held.get("receipts")), json.dumps(held)[:160])
    else:
        prov_path = Path(str(tables.get("routes_path") or ""))
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
        expected = copy.deepcopy(repo_table)
        if tables.get("added_route"):
            expected["routes"] = list(expected.get("routes", [])) + [tables["added_route"]]
        v.add(2, "the table the gateway read is the repository's plus the one entry under test, and nothing else",
              bool(prov) and prov == expected and sha256_file(prov_path) == tables.get("routes_sha256"),
              f"added: {json.dumps(tables.get('added_route'))[:160]}")
        # A session whose repository already carries this family's entry for the cell, and its claim, adds none (the route and the family's claim are committed, and a
        # stage's claim is what is under test): the entry and the claim it ran under are then the repository's own, and are judged here as the added ones would be.
        repo_entry = next((r for r in repo_table.get("routes", []) if r.get("family") == family and r.get("capability_cell") == cell), None)
        added = tables.get("added_route") or repo_entry or {}
        v.add(2, "the entry the session ran under (the one it added, or the repository's own when it added none) is this family on this cell, hybrid with the text encoder in the worker, at the minimum, adapters as the baseline says (when it says)",
              added.get("family") == family and added.get("capability_cell") == cell and added.get("mode") == "hybrid"
              and added.get("hybrid_components") == ["text_encoder"] and rank(added.get("qualification")) >= rank(minimum)
              and (bounds.get("adapters") is None or dig(added, "accepts.adapters") is bounds.get("adapters")), json.dumps(added)[:200])
        v.add(2, "the ceiling the entry sets is the baseline's", added.get("max_stage2_tokens") == bounds.get("stage2_tokens_ceiling"),
              f"{added.get('max_stage2_tokens')} vs {bounds.get('stage2_tokens_ceiling')}")
        repo_claim_path = repo / "native" / "qualification" / f"{family}_{P['claim_tag']}.json"
        repo_claim = json.loads(repo_claim_path.read_text(encoding="utf-8")) if repo_claim_path.is_file() else {}
        added_claim = tables.get("added_claim") or repo_claim
        v.add(2, f"the claim the core read for this family (the one the session added, or the repository's own when it added none) is for the {P['label']} backend and cell, at the minimum",
              added_claim.get("family") == family and added_claim.get("backend") == backend and added_claim.get("cell") == cell
              and rank(added_claim.get("state")) >= rank(minimum), json.dumps(added_claim)[:200])
        quals_dir = Path(str(tables.get("quals_dir") or ""))
        for stage_name in stage_claim_names:
            file_name = f"{stage_name.replace('.', '_')}_{P['claim_tag']}.json"
            committed_file = repo / "native" / "qualification" / "stages" / file_name
            committed_stage = json.loads(committed_file.read_text(encoding="utf-8")) if committed_file.is_file() else {}
            session_file = quals_dir / "stages" / file_name
            on_disk = json.loads(session_file.read_text(encoding="utf-8")) if session_file.is_file() else {}
            added_stage = next((c for c in tables.get("added_stage_claims") or [] if c.get("family") == stage_name), None)
            held = added_stage or committed_stage
            v.add(2, f"the {stage_name} stage claim the core was given (the one the session added when the repository carries none, else the repository's own) is this stage on this "
                     f"backend and cell, at the minimum, and is the file the core read",
                  bool(held) and bool(added_stage) != bool(committed_stage) and held.get("family") == stage_name and held.get("backend") == backend and held.get("cell") == cell
                  and rank(held.get("state")) >= rank(minimum) and on_disk == held, json.dumps(held)[:200])
    ready_quals = (ready[0].get("qualifications") if ready else None) or {}
    v.add(2, "the core loaded a claim for this family at or above the minimum", rank(ready_quals.get(family)) >= rank(minimum),
          f"{family}: {ready_quals.get(family)}")
    for stage_name in stage_claim_names:
        v.add(2, f"the core's claim for its {stage_name} stage is at or above the minimum, which is what makes the stage the product's default{' for a picture' if picture_baseline else ''}",
              rank(ready_quals.get(stage_name)) >= rank(minimum), f"{stage_name}: {ready_quals.get(stage_name)}")
    if core_text:
        env_word = (legs.get("text_route") or {}).get("env_gemma_core")
        v.add(2, "the core's claim for its text stage (text.gemma4) is at or above the minimum, which is what makes the stage the product's default; a session that forced the stage on (ZETHUS_GEMMA_CORE=1) needs none",
              env_word == "1" or rank(ready_quals.get("text.gemma4")) >= rank(minimum), f"text.gemma4: {ready_quals.get('text.gemma4')}, ZETHUS_GEMMA_CORE {env_word!r}")
    hb = legs.get("health_before") or {}
    v.add(2, "the gateway read the table the session named and its minimum", dig(hb, "native_routes.minimum_qualification") == repo_table.get("minimum_qualification"),
          f"{dig(hb, 'native_routes.manifest')}")

    # ---- 3. the plan ran
    plan = legs.get("plan") or []
    v.add(3, "the plan is the baseline's whole plan, in order", plan == baseline.get("plan") and [j.get("id") for j in jobs] == [p.get("id") for p in plan],
          f"ran {[j.get('id') for j in jobs]}")
    for item in plan:
        job = by_id.get(item["id"])
        work = (baseline.get("workloads") or {}).get(item["workload"], {})
        frozen = {k: work.get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        if work.get("loras"):     # an adapter workload: the request names the adapters (the gateway's field: a file name and a weight each)
            frozen["loras"] = work["loras"]
        got = (job or {}).get("request")
        v.add(3, f"{item['id']}: the request is the baseline's frozen '{item['workload']}' request", job is not None and got == frozen, "")
        final = (job or {}).get("final_event") or {}
        if item["kind"] == "complete":
            v.add(3, f"{item['id']}: accepted and completed", (job or {}).get("post_status") == 200 and final.get("event") == "job_completed", str(final.get("event")))
        else:
            v.add(3, f"{item['id']}: accepted and ended cancelled", (job or {}).get("post_status") == 200 and final.get("event") == "job_cancelled", str(final.get("event")))
    route_rec = legs.get("text_route") or {}
    if core_text:
        v.add(3, "the session ran the baseline's declared text route: the core's own Gemma 4 stage (ZETHUS_GEMMA_CORE unset in the stack's environment, the product's default, or 1)",
              route_rec.get("declared") == "core" and route_rec.get("env_gemma_core") in (None, "1"), json.dumps(route_rec))
    elif route_rec:   # a record that names its route (every session since the core's text stage) must not have had the opt-in on under a worker baseline
        v.add(3, "the session ran the worker's text pre-stage (ZETHUS_GEMMA_CORE was not 1 in the stack's environment)",
              route_rec.get("declared") == "worker" and route_rec.get("env_gemma_core") != "1", json.dumps(route_rec))
    if stage_claim_names:
        env_rec = legs.get("stack_env") or {}
        v.add(3, f"the stack's environment named neither picture stage (ZETHUS_FIRST_FRAME_CORE, ZETHUS_LAST_FRAME_CORE and ZETHUS_PICTURE_CORE unset): the claim of each stage is what routes {'a picture' if picture_baseline else 'the work'} to the core",
              "stack_env" in legs and all(env_rec.get(word) is None for word in ("ZETHUS_FIRST_FRAME_CORE", "ZETHUS_LAST_FRAME_CORE", "ZETHUS_PICTURE_CORE")), json.dumps(env_rec))
    v.add(3, "one core process served every job: one core_ready line, the pid the session started",
          len(ready) == 1 and ready[0].get("pid") == dig(legs, "core.pid"), f"{len(ready)} ready line(s)")
    v.add(3, "the core and the gateway were both alive at the end", dig(legs, "alive_at_end.core") is True and dig(legs, "alive_at_end.gateway") is True, json.dumps(legs.get("alive_at_end")))
    v.add(3, "nothing of the session is left running after the teardown", legs.get("leftovers") == [], json.dumps(legs.get("leftovers"))[:200])

    # ---- 4. the hybrid route on the core (the baseline's backend)
    completions = [j for j in jobs if dig(j, "final_event.event") == "job_completed"]
    for job in completions:
        res = dig(job, "final_event.result", {}) or {}
        served = (baseline.get("workloads", {}).get(job["workload"], {}) or {}).get("served", {})
        comps = res.get("component_routes") or {}
        mode = "native" if core_text else "hybrid"
        v.add(4, f"{job['id']}: ran on the zethus core, {mode}, for {family}, on the {P['label']} device",
              res.get("execution_mode") == mode and res.get("engine") == "zethus-core" and res.get("family") == family
              and dig(res, "backend.name") == backend and dig(res, "backend.vendor") == P["vendor"] and dig(res, "backend.device") is True,
              f"{res.get('execution_mode')} / {res.get('engine')} / {json.dumps(res.get('backend'))}")
        if core_text:
            v.add(4, f"{job['id']}: the text encoder on the core as well: no component left in the worker, every one native",
                  res.get("hybrid_components") == [] and comps.get("text_encoder") == "native" and len(comps) >= 5 and all(r == "native" for r in comps.values()),
                  json.dumps(comps)[:260])
        else:
            v.add(4, f"{job['id']}: the text encoder in the worker, every other component native",
                  res.get("hybrid_components") == ["text_encoder"] and comps.get("text_encoder") == "python_compatibility"
                  and len(comps) >= 5 and all(r == "native" for k, r in comps.items() if k not in HOST_SIDE_COMPONENTS), json.dumps(comps)[:260])
        v.add(4, f"{job['id']}: stamped at or above the minimum", rank(res.get("qualification")) >= rank(minimum), str(res.get("qualification")))
        v.add(4, f"{job['id']}: the clip is the baseline's geometry, frames, codec and audio",
              res.get("width_out") == served.get("width") and res.get("height_out") == served.get("height") and res.get("frames_out") == served.get("frames_out")
              and res.get("audio_sample_rate") == served.get("audio_sample_rate") and res.get("codec") == served.get("codec")
              and int(res.get("audio_samples") or 0) > 0 and res.get("produced_media") is True,
              f"{res.get('width_out')}x{res.get('height_out')} {res.get('frames_out')}f {res.get('codec')} {res.get('audio_samples')} samples")
        v.add(4, f"{job['id']}: the stage-2 token count is the workload's and inside the ceiling",
              stage2_tokens_of(res) == served.get("stage2_tokens") and (stage2_tokens_of(res) or 10 ** 9) <= bounds.get("stage2_tokens_ceiling", 0),
              f"{stage2_tokens_of(res)} tokens")
        clip = job.get("clip") or {}
        on_disk = Path(str(clip.get("path") or ""))
        v.add(4, f"{job['id']}: the clip is on disk, whole, the size the result says and the digest the record says",
              on_disk.is_file() and on_disk.stat().st_size == res.get("file_size_bytes") == clip.get("bytes") and sha256_file(on_disk) == clip.get("sha256"),
              f"{clip.get('bytes')} bytes")
        probe = clip.get("probe") or {}
        video = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "video"), {})
        audio = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "audio"), {})
        v.add(4, f"{job['id']}: the file decodes without an error, with the baseline's video (h264, size, frames) and audio (aac, rate) streams",
              probe.get("decode_exit") == 0 and probe.get("decode_stderr") == "" and video.get("codec_name") == "h264"
              and video.get("width") == served.get("width") and video.get("height") == served.get("height") and str(video.get("nb_frames")) == str(served.get("frames_out"))
              and audio.get("codec_name") == "aac" and str(audio.get("sample_rate")) == str(served.get("audio_sample_rate")) and float(audio.get("duration") or 0) > 0.5,
              f"decode exit {probe.get('decode_exit')} {probe.get('decode_stderr')!r}; video {video}; audio {audio}")
    hardware = dict(hb.get("hardware") or {})
    hardware.setdefault("gpu", hb.get("gpu"))
    derived = derive_cell(hardware, legs.get("platform"))
    v.add(4, f"the worker reported {P['card_words']}, and the cell the gateway's own function derives from its report is this cell",
          dig(hb, "hardware.vendor") == P["hardware_vendor"] and dig(hb, "hardware.backend") == P["hardware_backend"] and derived == cell, f"derived {derived} from {json.dumps(hb.get('hardware'))[:120]}")
    v.add(4, "the gateway saw a connected core, advertising the family, after every job (its probe's sessions closed)",
          all(dig(j, "health_after.native_core.connected") is True and f"model.{family}" in (dig(j, "health_after.native_core.families") or []) for j in jobs),
          f"{[dig(j, 'health_after.native_core.connected') for j in jobs]}")

    # ---- 5. the text stage: the worker's own pre-stage, or (the baseline's "text_route": "core") the core's Gemma 4 stage
    c1, c2 = by_id.get("c1"), by_id.get("c2")
    if core_text:
        for job in completions:
            res = dig(job, "final_event.result", {}) or {}
            stg = res.get("staging") or {}
            st = res.get("staged_text") or {}
            hs = st.get("hidden_states") or {}
            ref = references.get(job["workload"]) or {}
            logged = core["core_text"].get(job.get("job_id")) or {}
            v.add(5, f"{job['id']}: the text came from the core's own encoder, not from a staged file or the cache",
                  st.get("source") == "core_gemma4" and stg.get("text_stage") == "core_gemma4" and "text_hidden_states" not in stg and "text_cache" not in stg,
                  json.dumps({"source": st.get("source"), "text_stage": stg.get("text_stage"), "staging keys": sorted(stg)})[:240])
            v.add(5, f"{job['id']}: the states are finite, and the rows the encoder ran are the prompt's tokens the gateway counted and the core logged",
                  hs.get("all_finite") is True and int(hs.get("staged_rows") or 0) > 0 and st.get("encoder_tokens") == hs.get("staged_rows") == stg.get("tokens") == logged.get("tokens"),
                  f"states {json.dumps(hs)[:100]}, encoder {st.get('encoder_tokens')}, gateway {stg.get('tokens')}, core log {logged.get('tokens')}")
            v.add(5, f"{job['id']}: one prompt: the gateway's receipt, the core's receipt and log and the direct drive's give the same ids digest and count",
                  bool(ref.get("ids_sha256")) and stg.get("token_ids_sha256") == st.get("token_ids_sha256") == logged.get("ids_sha256") == ref.get("ids_sha256")
                  and ref.get("ids_count") == st.get("encoder_tokens"),
                  f"gateway {str(stg.get('token_ids_sha256'))[:12]}, core {str(st.get('token_ids_sha256'))[:12]}, log {str(logged.get('ids_sha256'))[:12]}, "
                  f"reference {str(ref.get('ids_sha256'))[:12]} ({ref.get('ids_count')} ids)")
            v.add(5, f"{job['id']}: the core's stopwatch saw an encode: weights read and uploaded, layers run, the stage's total holding both",
                  float(st.get("encoder_ms") or 0) > 300.0 and float(st.get("encoder_load_ms") or 0) > 100.0 and float(st.get("encoder_run_ms") or 0) > 0.0
                  and float(st.get("encoder_ms") or 0) >= float(st.get("encoder_load_ms") or 0) + float(st.get("encoder_run_ms") or 0),
                  json.dumps({k: st.get(k) for k in ("encoder_ms", "encoder_made_ms", "encoder_load_ms", "encoder_run_ms")}))
            # The pipeline's own clock (phase_ms.end_to_end) starts after the core's text stage, and phase_ms.text_encode is the pipeline's conditioning stage (the staged states
            # through the projection and the connector), which a staged job runs too: the stage has its own entry, and the reported prestage holds it.
            # A job whose pictures the core encodes itself (IPC 1.7) has a second stage of the core's before the pipeline, phase core_pictures, which the reported prestage holds too.
            core_ms, stage_ms = float(dig(res, "phase_ms.core_text") or -1.0), float(st.get("encoder_ms") or 0.0)
            pictures_ms = float(dig(res, "phase_ms.core_pictures") or 0.0)
            prestage_parts = core_ms + pictures_ms + float(dig(res, "phase_ms.cold_load") or 0.0) + float(dig(res, "phase_ms.text_encode") or 0.0)
            v.add(5, f"{job['id']}: the receipt's phases hold the stage: phase core_text is its time, timing.prestage_ms is core_text (+ core_pictures when the core encoded the pictures) + cold_load + text_encode, "
                     "and the job's wall holds the stage and the pipeline",
                  abs(core_ms - stage_ms) <= 0.5 and abs(float(dig(res, "timing.prestage_ms") or 0.0) - prestage_parts) <= 1.0
                  and float(job.get("wall_s") or 0.0) * 1000.0 >= float(dig(res, "phase_ms.end_to_end") or 0.0) + core_ms + pictures_ms,
                  f"core_text {core_ms}, core_pictures {pictures_ms}, encoder_ms {stage_ms}, prestage {dig(res, 'timing.prestage_ms')} vs {prestage_parts:.1f}, wall {job.get('wall_s')} s vs end_to_end {dig(res, 'phase_ms.end_to_end')} + stages")
            v.add(5, f"{job['id']}: the gateway tokenised the prompt itself (no worker encode ran)",
                  "tokenize_ms" in (dig(res, "prestage_breakdown.phases_ms") or {}) and "encode_ms" not in (dig(res, "prestage_breakdown.phases_ms") or {}),
                  json.dumps(dig(res, "prestage_breakdown.phases_ms"))[:160])
        cache_record = legs.get("text_cache") or {}
        v.add(5, "the session started from an empty text cache for the family, and this route left it empty (the core's text stage has no cache)",
              isinstance(cache_record.get("purged"), list) and cache_record.get("keys_after") == [],
              f"purged {[e.get('key') for e in cache_record.get('purged') or []]}, entries after {cache_record.get('keys_after')}")
        ids_seen = {(references.get(wl) or {}).get("ids_sha256") for wl in {j["workload"] for j in completions}}
        v.add(5, "every workload's reference was conditioned on the same prompt's ids (the baseline has one prompt)", len(ids_seen) == 1 and None not in ids_seen, f"{sorted(map(str, ids_seen))}")
    else:
        # the worker's own text pre-stage
        seen_keys: dict[str, set] = {}
        texts: dict[str, set] = {}
        for job in completions:
            res = dig(job, "final_event.result", {}) or {}
            stg = res.get("staging") or {}
            cache = stg.get("text_cache") or {}
            hs = dig(res, "staged_text.hidden_states", {}) or {}
            v.add(5, f"{job['id']}: the staged states are finite with real rows", hs.get("all_finite") is True and int(hs.get("staged_rows") or 0) > 0, json.dumps(hs)[:120])
            v.add(5, f"{job['id']}: the job's staging directory was removed", res.get("staging_cleaned") is True and dig(res, "staging_released.removed") is True, "")
            seen_keys.setdefault(job["workload"], set()).add(cache.get("key"))
            texts.setdefault(job["workload"], set()).add(dig(stg, "text_hidden_states.sha256"))
        if c1 is not None:
            r1 = dig(c1, "final_event.result", {}) or {}
            v.add(5, "c1: a text-cache miss, with an encode the stopwatch saw", dig(r1, "staging.text_cache.hit") is False and float(dig(r1, "prestage_breakdown.phases_ms.encode_ms", 0) or 0) > 1000.0,
                  f"hit {dig(r1, 'staging.text_cache.hit')}, encode {dig(r1, 'prestage_breakdown.phases_ms.encode_ms')} ms")
        if c1 is not None and c2 is not None:
            r1, r2 = (dig(c1, "final_event.result", {}) or {}), (dig(c2, "final_event.result", {}) or {})
            v.add(5, "c2: a text-cache hit on the entry c1 made", dig(r2, "staging.text_cache.hit") is True and dig(r2, "staging.text_cache.key") == dig(r1, "staging.text_cache.key"),
                  f"hit {dig(r2, 'staging.text_cache.hit')}, key {dig(r2, 'staging.text_cache.key')} vs {dig(r1, 'staging.text_cache.key')}")
        cache_record = legs.get("text_cache") or {}
        keys_made = sorted({k for ks in seen_keys.values() for k in ks if k})
        v.add(5, "the session started from an empty text cache for the family, and the plan's prompt left exactly its own entry in it",
              isinstance(cache_record.get("purged"), list) and bool(keys_made) and cache_record.get("keys_after") == keys_made,
              f"purged {[e.get('key') for e in cache_record.get('purged') or []]}, entries after {cache_record.get('keys_after')}, keys the jobs used {keys_made}")
        for wl, hashes in texts.items():
            ref = references.get(wl) or {}
            v.add(5, f"'{wl}': every job staged the same text bytes, and they are the bytes the direct drive was given",
                  len(hashes) == 1 and None not in hashes and ref.get("text_sha256") in hashes, f"{sorted(map(str, hashes))} vs reference {ref.get('text_sha256')}")

    # ---- 6. the results
    for wl in sorted({j["workload"] for j in completions}):
        group = [j for j in completions if j["workload"] == wl]
        ref = references.get(wl) or {}
        digests: dict[str, set] = {"stage1": set(), "stage2": set(), "clip": set()}
        for job in group:
            res = dig(job, "final_event.result", {}) or {}
            for stage in ("stage1", "stage2"):
                info = dig(res, f"latents.{stage}", {}) or {}
                digests[stage].add(info.get("sha256"))
                path = Path(str(info.get("file") or ""))
                facts = read_latent(path) if path.is_file() else {"error": "missing"}
                v.add(6, f"{job['id']} {stage}: on disk, the digest the result says, F32, finite, not all zero, the extents the result says",
                      path.is_file() and sha256_file(path) == info.get("sha256") and facts.get("dtype") == "F32" and facts.get("finite") is True
                      and facts.get("nonzero") is True and facts.get("shape") == info.get("shape") and path.stat().st_size == info.get("bytes"),
                      f"{info.get('sha256', '')[:12]} {facts if 'error' in facts else ''}")
            digests["clip"].add(dig(job, "clip.sha256"))
        v.add(6, f"'{wl}': every completion left byte-identical stage latents and a byte-identical clip",
              all(len(s) == 1 and None not in s for s in digests.values()), f"{ {k: len(s) for k, s in digests.items()} } over {[j['id'] for j in group]}")
        if (workloads.get(wl) or {}).get("adapter_role") == "effect":
            # an adapter at weight: its bytes are not the adapter-less drive's (the reference is given for the prompt's ids): both stages differ from it
            v.add(6, f"'{wl}': the stage latents are not the direct-drive reference's bytes (the adapter changed both stages)",
                  bool(ref.get("stage1")) and bool(ref.get("stage2")) and digests["stage1"].isdisjoint(ref["stage1"]) and digests["stage2"].isdisjoint(ref["stage2"]),
                  f"{sorted(map(str, digests['stage1']))[0][:12]}/{sorted(map(str, digests['stage2']))[0][:12]} vs {[d[:12] for d in ref.get('stage1', [])]}/{[d[:12] for d in ref.get('stage2', [])]}")
        else:
            v.add(6, f"'{wl}': the stage latents are the direct-drive reference's bytes",
                  digests["stage1"] == set(ref.get("stage1") or [None]) and digests["stage2"] == set(ref.get("stage2") or [None]),
                  f"{sorted(map(str, digests['stage1']))[0][:12]}/{sorted(map(str, digests['stage2']))[0][:12]} vs {[d[:12] for d in ref.get('stage1', [])]}/{[d[:12] for d in ref.get('stage2', [])]}")
        clip_ref = reference_clips.get(wl)
        if clip_ref:
            v.add(6, f"'{wl}': the clip is the direct-drive reference's bytes", digests["clip"] == {sha256_file(Path(clip_ref))}, str(clip_ref))
    first_by_wl: dict[str, dict] = {}
    for job in completions:
        first_by_wl.setdefault(job["workload"], job)
    c5 = by_id.get("c5")
    if c1 is not None and c5 is not None and dig(c5, "final_event.event") == "job_completed" and dig(c1, "final_event.event") == "job_completed":
        v.add(6, "c5 (after the cancel) is c1's bytes: latents and clip",
              dig(c5, "final_event.result.latents.stage1.sha256") == dig(c1, "final_event.result.latents.stage1.sha256")
              and dig(c5, "final_event.result.latents.stage2.sha256") == dig(c1, "final_event.result.latents.stage2.sha256")
              and dig(c5, "clip.sha256") == dig(c1, "clip.sha256"), "")

    # ---- 7. the memory bar
    cap = float(dig(hb, "hardware.vram_cap_mb") or dig(hb, "limits.vram_dedicated_cap_mb") or 0)
    v.add(7, "the worker reported the card's cap, from the card", cap > 0 and dig(hb, "limits.vram_cap_source") == "card", f"cap {cap} MB ({dig(hb, 'limits.vram_cap_source')})")
    v.add(7, "the worker's shared-memory limit is 0.0", dig(hb, "limits.vram_shared_limit_mb") == 0.0, str(dig(hb, "limits.vram_shared_limit_mb")))
    if P["has_fdinfo"]:
        accounting = {k: dig(hb, f"limits.{k}") for k in ("vram_shared_accounting", "vram_shared_floor_mb", "vram_shared_allowance_mb")}
        v.add(7, "the gateway judges the spill by evicted VRAM on this host: its health names that rule, with no floor and no allowance (the shared-GPU-memory formula is Windows's)",
              accounting == {"vram_shared_accounting": "evicted", "vram_shared_floor_mb": 0.0, "vram_shared_allowance_mb": 0.0}, json.dumps(accounting))
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        vram = job.get("vram_events") or {}
        board = job.get("board") or {}
        if dig(job, "final_event.event") == "job_completed":
            peak = res.get("vram_dedicated_peak_mb")
            v.add(7, f"{job['id']}: the core's counted peak is under the cap", isinstance(peak, (int, float)) and 0 < peak <= cap, f"{peak} MB of {cap}")
        rise = (board.get("peak_mib") or 0) - (board.get("before_mib") or 0)
        v.add(7, f"{job['id']}: the board's rise during the job is inside the cap, and the board was sampled", (board.get("samples") or 0) >= 3 and 0 < rise <= cap,
              f"+{rise} MiB over {board.get('before_mib')} ({board.get('samples')} samples)")
        v.add(7, f"{job['id']}: no violation event, the shared reading 0.0", not vram.get("violations") and float(vram.get("shared_process_max_mb") or 0.0) == 0.0,
              f"{len(vram.get('violations') or [])} violation(s)")
        v.add(7, f"{job['id']}: the job did not fail", dig(job, "final_event.event") in ("job_completed", "job_cancelled"), str(dig(job, "final_event.event")))
        if P["has_fdinfo"]:
            # The AMD cell's spill rule (amd-evicted-vram): the VRAM amdgpu says it moved out of the card for a process, from that process's own fdinfo. The core is the
            # process under test; the worker (the gateway's child, a torch process on the same card) is held to the same figure, never to a looser one.
            procs = board.get("processes") or {}
            mine = procs.get(str(dig(legs, "core.pid"))) or {}
            v.add(7, f"{job['id']}: the core process's evicted VRAM read 0.0 on amdgpu's own counter: nothing it placed on the card was moved to host memory",
                  (mine.get("samples") or 0) >= 3 and mine.get("evicted_reported") is True and float(mine.get("evicted_peak_mib") or 0.0) == 0.0, json.dumps(mine)[:240])
            moved = {pid: info for pid, info in procs.items() if pid != str(dig(legs, "core.pid")) and float(info.get("evicted_peak_mib") or 0.0) > 0.0}
            v.add(7, f"{job['id']}: no other process of the session had VRAM evicted either", not moved, json.dumps(moved)[:240])
            # The counters above are the kernel's. These two are the gateway's own guard, the code that would have cancelled the job: it judged the same figure live (the
            # worker's events carry the figure's name, a reading, and a judged spill of 0.0), and the guard it armed on the core read the core and found it clean.
            guard = (vram.get("guard") or {}) if isinstance(vram.get("guard"), dict) else {}
            states = guard.get("states") or {}
            v.add(7, f"{job['id']}: the gateway's own guard judged the spill live, by evicted VRAM: every event that says so names amd-evicted-vram as the figure and a reading, and the worker's judged spill read 0.0",
                  guard.get("spill_figures") == ["amd-evicted-vram"] and guard.get("spill_judged") == [True] and guard.get("worker_spill_max_mb") == 0.0
                  and guard.get("evicted_unreported") == 0, json.dumps(guard)[:240])
            v.add(7, f"{job['id']}: the gateway's guard was armed on the core and read it: at least 3 verdicts, only awaiting and clean, the last one clean, no evicted byte and no excess ever counted",
                  (guard.get("events") or 0) >= 3 and bool(states) and set(states) <= {"awaiting", "clean"} and states.get("clean", 0) >= 1 and guard.get("last_state") == "clean"
                  and guard.get("core_evicted_max_mb") == 0.0 and float(guard.get("core_judged_excess_max_mb") or 0.0) == 0.0 and not guard.get("core_over_readings_max"),
                  json.dumps(guard)[:240])
    use = legs.get("host_memory_use") or {}
    sites = use.get("host_allocation_sites") or []
    v.add(7, "the plugin calls no managed-memory, host-registration or host-mapping API (no device buffer can sit in host memory)",
          use.get("forbidden_found") == [] and bool(use.get("forbidden_tokens")) and bool(use.get("scope")), f"found {use.get('forbidden_found')}")
    v.add(7, "the plugin's one host allocation is the pinned staging ring of the copy path: default flags, not mapped",
          len(sites) == 1 and sites[0].get("flags") == P["host_site_flag"] and str(sites[0].get("file", "")).endswith(P["host_site_file"]), f"{sites}")
    card = legs.get("card") or {}
    # The card is the desktop's, so a desktop app's compute context (obsidian holds one of a few tens of MiB) may be on it before the session and stay on it
    # after: the session refuses any context its --allow-proc does not name, and what has to be gone is every context that was not there at the start.
    contexts_after = card.get("contexts_after")
    started_with = {c.get("pid") for c in (card.get("contexts_before") or [])}
    left_behind = [c for c in (contexts_after or []) if c.get("pid") not in started_with]
    v.add(7, "the card is back within 300 MiB of its starting level after the session",
          card.get("used_after_mib") is not None and card["used_after_mib"] <= card.get("used_before_mib", 0) + 300 and isinstance(contexts_after, list) and not left_behind,
          f"{card.get('used_before_mib')} -> {card.get('used_after_mib')} MiB, contexts before {card.get('contexts_before')}, after {contexts_after}, left behind {left_behind}")

    # ---- 8. the cancel
    cancels = [j for j in jobs if j.get("kind") == "cancel"]
    v.add(8, "the plan carries a cancel", bool(cancels), "")
    for job in cancels:
        c = job.get("cancel") or {}
        final = job.get("final_event") or {}
        v.add(8, f"{job['id']}: the cancel went out at the requested denoise step and the gateway took it",
              bool(c) and c.get("saw_step") is not None and int(c["saw_step"]) >= int(c.get("requested_at_step") or 0) > 0 and c.get("http_status") == 200
              and dig(c, "http_body.status") == "cancelled", json.dumps({k: c.get(k) for k in ("requested_at_step", "saw_step", "http_status")}))
        v.add(8, f"{job['id']}: ended cancelled, no clip", final.get("event") == "job_cancelled" and not job.get("clip"), "")
        bound = float(bounds.get("cancel_ms", 250))
        gw = final.get("cancel_latency_ms")
        v.add(8, f"{job['id']}: the gateway's own cancel figure is inside the bound", isinstance(gw, (int, float)) and gw <= bound, f"{gw} ms against {bound}")
        exit_line = core["exit"].get(job.get("job_id"), {})
        f2r = exit_line.get("flag_to_returned_ms")
        v.add(8, f"{job['id']}: the core's own figure (flag to returned) is inside the bound, and it freed memory",
              exit_line.get("kind") == "cancelled" and isinstance(f2r, float) and f2r <= bound and float(exit_line.get("model_freed_mb", 0)) > 0,
              f"flag_to_returned {f2r} ms, freed {exit_line.get('model_freed_mb')} MB")
        later = [j for j in jobs if j.get("t_post", 0) > job.get("t_end", 0)]
        first = jobs[0] if jobs else {}
        if later:
            # the last reading before the next job's POST can be half a second old, and the gateway announces the cancel the moment the core returns:
            # what counts is that the card read as given back before the next job began to load its model (its cold_load phase)
            nxt = later[0]
            series = dig(nxt, "board.series") or []

            # The baseline is the level the card sat at between jobs once the stack was up, which is not the level at the first job's start: a long-lived CUDA
            # context comes after it (the core's, and the worker's when its text encoder is kept warm between jobs). It is the lowest reading the jobs from the
            # second up to the cancelled one took (never the job after it: its own readings are what is being judged); a plan with none falls back to the first
            # job's starting reading.
            at = next(i for i, j in enumerate(jobs) if j is nxt)
            between = [used for j in jobs[1:at] for _, used in (dig(j, "board.series") or [])]
            base = min(between) if between else (first.get("board") or {}).get("before_mib")
            cold = next((e.get("t") for e in nxt.get("step_events") or [] if e.get("phase") == "cold_load"), None)
            back = [t for t, used in series if base is not None and used <= base + 500]
            v.add(8, "the card had given the cancelled job's memory back before the job after it began to load its model",
                  bool(back) and cold is not None and back[0] < float(cold),
                  f"first reading within 500 MiB of the {base} MiB level the card sat at between jobs at +{back[0] if back else None} s; the next job's cold load began at +{cold} s; "
                  f"readings {series[:5]}")
        else:
            v.add(8, "a job followed the cancel", False, "none did")

    # ---- 9. the core's own log
    v.add(9, "the core's own log is beside the record", core["lines"] > 0, str(session_dir / "core_stderr.log"))
    v.add(9, "the core never held more than 4 control sessions at once, refused none, and none was open at the end (the gateway's probes close their sessions)",
          core["max_open_control"] <= 4 and core["refused"] == 0 and core["open_control_at_end"] == 0,
          f"max open {core['max_open_control']}, refused {core['refused']}, open at end {core['open_control_at_end']}")
    for job in jobs:
        jid = job.get("job_id")
        exit_line = core["exit"].get(jid)
        want = "completed" if job.get("kind") == "complete" else "cancelled"
        v.add(9, f"{job['id']}: a GENERATE line and an exit line of the expected kind", jid in core["generate"] and exit_line is not None and exit_line.get("kind") == want,
              f"{(exit_line or {}).get('kind')} (wanted {want})")
        mem = core["memory"].get(jid) or {}
        timeline = mem.get("timeline") or []
        times = [row[0] for row in timeline if isinstance(row, list) and row]
        phases = {row[1] for row in timeline if isinstance(row, list) and len(row) > 1}
        needed = {"cold_load", "denoise"} | ({"vae_decode", "audio_vocoder", "export"} if job.get("kind") == "complete" else set())
        v.add(9, f"{job['id']}: a counted device-memory timeline, ordered, spanning the phases",
              mem.get("counted") is True and int(mem.get("samples") or 0) > 0 and times == sorted(times) and needed <= phases and float(mem.get("peak_mb") or 0) > 0,
              f"samples {mem.get('samples')}, peak {mem.get('peak_mb')}, phases {sorted(map(str, phases))}")

    # ---- 11. the pictures: image to video on the core (a baseline whose workloads declare "pictures")
    picture_readings: list[dict] = []
    readings_encoder: list[dict] = []
    if picture_baseline:
        cache_rec = legs.get("picture_cache") or {}
        entries = {str(e.get("key")): e for e in cache_rec.get("entries_after") or [] if isinstance(e, dict)}
        v.add(11, "the record names the picture cache's entries as they lay on disk after the session", isinstance(cache_rec.get("entries_after"), list) and bool(cache_rec.get("family_dir")),
              json.dumps(cache_rec)[:200])
        roles_declared = {role for w in workloads.values() for role in (w.get("pictures") or {})}
        v.add(11, "the baseline sets a PSNR bar for the frame of each picture role it declares (first_frame_psnr_db, last_frame_psnr_db)",
              all(float(bounds.get(f"{role}_frame_psnr_db") or 0.0) > 0.0 for role in roles_declared) and bool(roles_declared), json.dumps({k: bounds.get(k) for k in bounds if "psnr" in k}))
        for wl, work in sorted(workloads.items()):
            served = work.get("served") or {}
            for role, decl in sorted((work.get("pictures") or {}).items()):
                picture_file = repo / str(decl.get("file", ""))
                v.add(11, f"'{wl}' {role} picture: the repository's file is the one the baseline declares (digest, size) and is the served size",
                      picture_file.is_file() and sha256_file(picture_file) == decl.get("sha256") and picture_file.stat().st_size == decl.get("bytes")
                      and [decl.get("width"), decl.get("height")] == [served.get("width"), served.get("height")], str(decl.get("file")))
        decoded: dict[str, bytes | None] = {}

        def picture_pixels(decl: dict) -> bytes | None:
            if decl["file"] not in decoded:
                decoded[decl["file"]] = decode_rgb(repo / decl["file"], None)
            return decoded[decl["file"]]

        def frame_checks(job: dict, role: str, decl: dict, declared: dict, want_frame: int, reading: dict) -> None:
            """The clip's first or last frame against the picture it was held or guided with: inside the baseline's bar, and nearer this picture than the other one."""
            clip_path = Path(str((job.get("clip") or {}).get("path") or ""))
            own_pixels = decode_rgb(clip_path, want_frame) if clip_path.is_file() else None
            score = psnr_rgb(own_pixels, picture_pixels(decl))
            bar = float(bounds.get(f"{role}_frame_psnr_db") or 0.0)
            v.add(11, f"{job['id']}: the clip's {'first' if role == 'first' else 'last'} frame is the {role} picture, inside the baseline's bar ({bar:g} dB PSNR)",
                  score is not None and bar > 0.0 and score >= bar, f"{None if score is None else round(score, 2)} dB")
            other = declared.get("last" if role == "first" else "first")
            cross = psnr_rgb(own_pixels, picture_pixels(other)) if other is not None else None
            if other is not None:
                v.add(11, f"{job['id']}: that frame is nearer the {role} picture than the other one (the pictures are not swapped)",
                      score is not None and cross is not None and score > cross, f"{None if score is None else round(score, 2)} dB against {None if cross is None else round(cross, 2)} dB")
            picture_readings.append({"job": job["id"], "role": role, "psnr_db": None if score is None else round(score, 2),
                                     "other_picture_psnr_db": None if cross is None else round(cross, 2), **reading})

        used: dict[tuple[str, str], str | None] = {}    # (role, the picture's digest) -> the cache key the first job to stage it saw (None: seen only by a job with no result)
        keys_used: set[str] = set()
        keys_of: dict[tuple[str, str], str] = {}
        pixel_files: dict[tuple[str, str], str] = {}    # the core route: (role, the picture's digest) -> the digest of the pixel file the first job to prepare it made
        for job in jobs:
            work = workloads.get(job.get("workload")) or {}
            declared = work.get("pictures") or {}
            served = work.get("served") or {}
            sent = job.get("pictures") or {}
            v.add(11, f"{job['id']}: the pictures the job sent are the baseline's declared files, by name, digest and size, and no others",
                  set(sent) == set(declared) and all(sent[r].get("file") == declared[r].get("file") and sent[r].get("sha256") == declared[r].get("sha256")
                                                      and sent[r].get("bytes") == declared[r].get("bytes") for r in declared),
                  json.dumps({r: str(s.get("sha256"))[:12] for r, s in sent.items()}))
            if dig(job, "final_event.event") != "job_completed":
                for role, decl in declared.items():   # a cancelled job staged its pictures before the core took the job: what it made counts as made
                    used.setdefault((role, decl["sha256"]), None)
                continue
            res = dig(job, "final_event.result", {}) or {}
            cond = res.get("conditioning") or {}
            width, height, frames_out = int(served.get("width") or 0), int(served.get("height") or 0), int(served.get("frames_out") or 0)
            ref = references.get(job["workload"]) or {}
            for role, stage_key, cond_key in (("first", "first_frame_stage", "first_frame"), ("last", "last_frame_stage", "last_frame")):
                decl = declared.get(role)
                stage_rec, held = res.get(stage_key), cond.get(cond_key)
                if decl is None:
                    v.add(11, f"{job['id']}: no {role} picture was sent, and the result records none staged and none held", stage_rec is None and held is None,
                          json.dumps({"stage": stage_rec is not None, "held": held}))
                    v.add(11, f"{job['id']}: the direct drive of '{job['workload']}' was given no {role} picture either",
                          ref.get(f"{role}_latent_sha256") is None and ref.get(f"{role}_pixels_sha256") is None
                          and ref.get("first_held" if role == "first" else "last_guided") is None, "")
                    continue
                stage_rec, held = stage_rec or {}, held or {}
                if core_pictures:
                    # The core's own picture stage (IPC 1.7): the gateway prepared the picture as pixels, the core encoded them, and nothing was staged as a latent or cached.
                    want_frame = 0 if role == "first" else frames_out - 1
                    got_frame = held.get("held_at_latent_frame") if role == "first" else held.get("guided_at_pixel_frame")
                    what = "held the clip's first frame at latent frame 0" if role == "first" else "guided the clip with the last picture at the clip's last pixel frame"
                    v.add(11, f"{job['id']}: the core {what}, at strength 1, from the latents of its own encoder (the receipt's source is core_ltx_vae)",
                          got_frame == want_frame and held.get("strength") == 1.0 and held.get("source") == "core_ltx_vae", json.dumps(held))
                    shapes = {"stage_1": [1, height // 2, width // 2, 3], "stage_2": [1, height, width, 3]}
                    tensor_bytes = 4 * sum(shape[1] * shape[2] * shape[3] for shape in shapes.values())
                    v.add(11, f"{job['id']}: the {role} frame's pre-stage prepared the picture that was sent as pixels: its digest and size, the served size, both stage sizes, float32 stages of "
                              "those shapes in a file as large as its tensors, and no worker encode (no cache entry, no encode figure, no encoder file)",
                          stage_rec.get("source") == "core_pixels" and isinstance(stage_rec.get("recipe"), int) and stage_rec.get("picture_sha256") == decl["sha256"]
                          and stage_rec.get("picture_bytes") == decl["bytes"] and stage_rec.get("served_size") == [width, height]
                          and stage_rec.get("stage_sizes") == {"stage_1": [width // 2, height // 2], "stage_2": [width, height]}
                          and stage_rec.get("dtype") == "float32" and stage_rec.get("shapes") == shapes
                          and isinstance(stage_rec.get("bytes"), int) and stage_rec["bytes"] > tensor_bytes
                          and not any(k in stage_rec for k in ("cache", "encode_ms", "encoder_load_ms", "video_vae")),
                          json.dumps({k: stage_rec.get(k) for k in ("source", "recipe", "picture_sha256", "picture_bytes", "served_size", "stage_sizes", "dtype", "shapes", "bytes")})[:400])
                    pixel_digest = stage_rec.get("sha256")
                    v.add(11, f"{job['id']}: the {role} pixel file's digest is a digest; the same picture of the same role gives the same file in every job (the preparation is "
                              "deterministic) and another picture or role gives another",
                          isinstance(pixel_digest, str) and re.fullmatch(r"[0-9a-f]{64}", pixel_digest) is not None
                          and pixel_files.setdefault((role, decl["sha256"]), pixel_digest) == pixel_digest
                          and all(other_digest != pixel_digest for pair, other_digest in pixel_files.items() if pair != (role, decl["sha256"])), str(pixel_digest))
                    v.add(11, f"{job['id']}: the direct drive of '{job['workload']}' was given these pixels (digest), no staged latent beside them, and held them at the same frame and strength",
                          ref.get(f"{role}_pixels_sha256") == pixel_digest and ref.get(f"{role}_latent_sha256") is None
                          and ref.get("first_held" if role == "first" else "last_guided") == [want_frame, 1.0],
                          f"session {str(pixel_digest)[:12]}, reference {str(ref.get(f'{role}_pixels_sha256'))[:12]}, {ref.get('first_held' if role == 'first' else 'last_guided')}")
                    frame_ms = (cond.get("encoder") or {}).get(cond_key) or {}
                    v.add(11, f"{job['id']}: the core's stopwatch saw the {role} picture encoded at both stages",
                          float(frame_ms.get("stage_1_ms") or 0.0) > 0.0 and float(frame_ms.get("stage_2_ms") or 0.0) > 0.0, json.dumps(frame_ms))
                    frame_checks(job, role, decl, declared, want_frame, {"route": "core", "prepare_ms": stage_rec.get("prepare_ms"), "encoded_ms": frame_ms})
                    continue
                cache = stage_rec.get("cache") or {}
                key = cache.get("key")
                want_frame = 0 if role == "first" else frames_out - 1
                got_frame = held.get("held_at_latent_frame") if role == "first" else held.get("guided_at_pixel_frame")
                what = "held the clip's first frame at latent frame 0" if role == "first" else "guided the clip with the last picture at the clip's last pixel frame"
                v.add(11, f"{job['id']}: the core {what}, at strength 1", got_frame == want_frame and held.get("strength") == 1.0, json.dumps(held))
                v.add(11, f"{job['id']}: the {role} frame's stage staged the picture that was sent: its digest and size, the served size, both stage sizes, the encoder's weights file",
                      stage_rec.get("picture_sha256") == decl["sha256"] and stage_rec.get("picture_bytes") == decl["bytes"] and stage_rec.get("served_size") == [width, height]
                      and stage_rec.get("stage_sizes") == {"stage_1": [width // 2, height // 2], "stage_2": [width, height]} and bool(stage_rec.get("video_vae")),
                      json.dumps({k: stage_rec.get(k) for k in ("picture_sha256", "picture_bytes", "served_size", "stage_sizes", "video_vae")})[:300])
                v.add(11, f"{job['id']}: the {role} frame's cache key is a key, and the same picture of the same role has the same key in every job",
                      isinstance(key, str) and re.fullmatch(r"[0-9a-f]{16}", key) is not None and keys_of.setdefault((role, decl["sha256"]), key) == key
                      and all(other != key for pair, other in keys_of.items() if pair != (role, decl["sha256"])), str(key))
                if isinstance(key, str):
                    keys_used.add(key)
                prior = used.get((role, decl["sha256"]), "unseen")
                if prior == "unseen":
                    v.add(11, f"{job['id']}: the {role} picture's first use is a cache miss with an encode the stopwatch saw",
                          cache.get("hit") is False and encode_total_ms(stage_rec.get("encode_ms")) > 100.0, json.dumps({"hit": cache.get("hit"), "encode_ms": stage_rec.get("encode_ms")}))
                else:
                    v.add(11, f"{job['id']}: the {role} picture is a cache hit on the entry its first use made, and no encode ran",
                          cache.get("hit") is True and (prior is None or prior == key) and "encode_ms" not in stage_rec, json.dumps({"hit": cache.get("hit"), "key": key, "first use": prior}))
                used[(role, decl["sha256"])] = key if prior in ("unseen", None) else prior
                entry_file = ((entries.get(str(key)) or {}).get("files") or {}).get(f"{role}_frame_latent.safetensors") or {}
                cache_path = repo / str(cache_rec.get("family_dir") or "") / str(key) / f"{role}_frame_latent.safetensors"
                v.add(11, f"{job['id']}: the staged {role} latents are the file the cache kept under that key: its digest and size, on disk",
                      bool(entry_file) and entry_file.get("sha256") == stage_rec.get("sha256") and entry_file.get("bytes") == stage_rec.get("bytes")
                      and cache_path.is_file() and sha256_file(cache_path) == stage_rec.get("sha256"), f"{str(stage_rec.get('sha256'))[:12]} vs {str(entry_file.get('sha256'))[:12]}")
                staged = read_tensors(cache_path) if cache_path.is_file() else {}
                latent_cells = {"stage_1": (height // 64, width // 64), "stage_2": (height // 32, width // 32)}
                channels = (dig(res, "latents.stage2.shape", []) or [0])[0]
                shapes_ok = all(name in staged and staged[name]["dtype"] == "F32" and staged[name]["shape"][-4:] == [channels, 1, *latent_cells[name]] for name in ("stage_1", "stage_2"))
                v.add(11, f"{job['id']}: the staged {role} latents are float32 [channels, 1, latent height, latent width] for both stages and the shapes the stage says",
                      shapes_ok and stage_rec.get("shapes") == {name: staged[name]["shape"] for name in ("stage_1", "stage_2")} if staged else False,
                      json.dumps({n: staged[n]["shape"] for n in staged}) if staged else "the cache file is not there")
                v.add(11, f"{job['id']}: the direct drive of '{job['workload']}' was given these latents (digest) and held them at the same frame and strength",
                      ref.get(f"{role}_latent_sha256") == stage_rec.get("sha256") and ref.get("first_held" if role == "first" else "last_guided") == [want_frame, 1.0],
                      f"session {str(stage_rec.get('sha256'))[:12]}, reference {str(ref.get(f'{role}_latent_sha256'))[:12]}, {ref.get('first_held' if role == 'first' else 'last_guided')}")
                if role == "first":
                    errors = {}
                    for stage_name, out_name in (("stage_1", "stage1"), ("stage_2", "stage2")):
                        out_path = Path(str(dig(res, f"latents.{out_name}.file", "")))
                        out_t = next(iter(read_tensors(out_path).values()), None) if out_path.is_file() else None
                        errors[stage_name] = held_frame_error(out_t, staged[stage_name]) if out_t is not None and stage_name in staged else None
                    v.add(11, f"{job['id']}: frame 0 of each stage's output latent is the staged first-frame latent (within bfloat16 rounding), which a first frame that was not held is not",
                          all(e is not None and e <= 2.0 ** -7 for e in errors.values()) and len(errors) == 2, json.dumps({k: (None if e is None else round(e, 6)) for k, e in errors.items()}))
                    picture_readings.append({"job": job["id"], "role": role, "held_error": {k: (None if e is None else round(e, 6)) for k, e in errors.items()}})
                frame_checks(job, role, decl, declared, want_frame,
                             {"cache_hit": cache.get("hit"), "encode_ms": stage_rec.get("encode_ms"), "encoder_load_ms": stage_rec.get("encoder_load_ms")})
            # What the core's receipt says about its own encoder, job by job: the core route has its stage's facts (and the log line the core wrote for it), and the worker route
            # has none of them, because the worker's child encoded the pictures.
            comps_here, phases_here = res.get("component_routes") or {}, res.get("phase_ms") or {}
            if core_pictures and declared:
                enc = cond.get("encoder") or {}
                logged = core["core_pictures"].get(job.get("job_id")) or {}
                v.add(11, f"{job['id']}: the core encoded the job's {len(declared)} picture(s) itself, and its receipt and its own log line say the same: how many, in which type, at what weight",
                      enc.get("pictures") == len(declared) == logged.get("pictures") and enc.get("activation") == logged.get("activation") == "bf16"
                      and enc.get("weight_bytes") == logged.get("weight_bytes") and int(enc.get("weight_bytes") or 0) >= ENCODER_WEIGHT_FLOOR_BYTES
                      and comps_here.get("video_vae_encoder") == "native",
                      json.dumps({"receipt": {k: enc.get(k) for k in ("pictures", "activation", "weight_bytes")}, "log": logged, "route": comps_here.get("video_vae_encoder")})[:300])
                parts_ms = sum(float(((enc.get(k) or {}).get("stage_1_ms") or 0.0)) + float(((enc.get(k) or {}).get("stage_2_ms") or 0.0)) for k in ("first_frame", "last_frame"))
                v.add(11, f"{job['id']}: the stage's stopwatch holds its parts: the encoder made, then both stages of every picture, all inside the stage's total, which is the receipt's "
                          "core_pictures phase and the core's log line's",
                      float(enc.get("encoder_made_ms") or 0.0) > 0.0 and parts_ms > 0.0 and float(enc.get("encoder_ms") or 0.0) > 20.0
                      and float(enc.get("encoder_ms") or 0.0) + 1.5 >= float(enc.get("encoder_made_ms") or 0.0) + parts_ms
                      and abs(float(phases_here.get("core_pictures") if phases_here.get("core_pictures") is not None else -1.0) - float(enc.get("encoder_ms") or 0.0)) <= 0.5
                      and abs(float(enc.get("encoder_ms") or 0.0) - float(logged.get("total_s") if logged.get("total_s") is not None else -1.0) * 1000.0) <= 1.5
                      and abs(float(enc.get("encoder_made_ms") or 0.0) - float(logged.get("made_s") if logged.get("made_s") is not None else -1.0) * 1000.0) <= 1.5,
                      json.dumps({"encoder_ms": enc.get("encoder_ms"), "made_ms": enc.get("encoder_made_ms"), "parts_ms": round(parts_ms, 1), "phase": phases_here.get("core_pictures"), "log": logged})[:300])
                v.add(11, f"{job['id']}: the direct drive of '{job['workload']}' encoded the same number of pictures, in the same type, at the same weight",
                      isinstance(ref.get("core_pictures"), dict) and ref["core_pictures"].get("pictures") == len(declared) and ref["core_pictures"].get("activation") == enc.get("activation")
                      and ref["core_pictures"].get("weight_mib") == round(int(enc.get("weight_bytes") or 0) / (1 << 20)), json.dumps(ref.get("core_pictures")))
                readings_encoder.append({"job": job["id"], "encoder_ms": enc.get("encoder_ms"), "made_ms": enc.get("encoder_made_ms"), "pictures": enc.get("pictures"),
                                         "gateway_prepare_ms": {r: (res.get(f"{r}_frame_stage") or {}).get("prepare_ms") for r in declared}})
            else:
                v.add(11, f"{job['id']}: " + ("the core's receipt names no encoder of its own where the job sent no picture" if core_pictures
                                              else "the core's receipt names no encoder of its own: the worker route's picture stage encoded the pictures"),
                      "encoder" not in cond and "video_vae_encoder" not in comps_here and "core_pictures" not in phases_here and job.get("job_id") not in core["core_pictures"],
                      json.dumps({"encoder": "encoder" in cond, "route": comps_here.get("video_vae_encoder"), "phase": phases_here.get("core_pictures")}))
        if core_pictures:
            v.add(11, "the pictures went to the core as pixels and the gateway kept no latent for them: the picture cache holds no entry after the session",
                  entries == {} and not keys_used, f"entries {sorted(entries)}")
        else:
            v.add(11, "the picture cache holds exactly the entries the jobs used (a job that cancelled used the entries of the one before it)",
                  set(entries) == keys_used and len(entries) == len(keys_used), f"entries {sorted(entries)}, keys used {sorted(keys_used)}")
    else:
        v.add(11, "no job of a baseline without pictures records a picture stage or a held picture",
              all("first_frame_stage" not in (dig(j, "final_event.result", {}) or {}) and "last_frame_stage" not in (dig(j, "final_event.result", {}) or {})
                  and "conditioning" not in (dig(j, "final_event.result", {}) or {}) for j in completions), "")

    # ---- 12. the numerics: the form the transformer's linears were held in (a baseline that declares "numerics")
    numerics = baseline.get("numerics") or {}
    if numerics:
        want_form = str(numerics.get("ltx_linear") or "")
        env_rec = legs.get("stack_env") or {}
        v.add(12, "the baseline names the form of the linears it was judged under: w8a8 or w8a16", want_form in ("w8a8", "w8a16"), want_form)
        v.add(12, "the stack's environment named neither the linears' form nor the attention (ZETHUS_LTX_LINEAR and ZETHUS_LTX_ATTENTION unset): the numerics are the product's default",
              "stack_env" in legs and env_rec.get("ZETHUS_LTX_LINEAR") is None and env_rec.get("ZETHUS_LTX_ATTENTION") is None, json.dumps(env_rec))

        def holds_form(rows, decoded) -> bool:
            if not isinstance(rows, int) or not isinstance(decoded, int):
                return False
            return rows > decoded if want_form == "w8a8" else (rows == 0 and decoded > 0)
        form_words = "int8 rows (the checkpoint's rotated int8 linears, activations quantised: W8A8)" if want_form == "w8a8" else "decoded weights (W8A16)"
        for job in completions:
            layers = dig(job, "final_event.result.ltx_layers", {}) or {}
            v.add(12, f"{job['id']}: the stages held the transformer's linears as {form_words}: the result's ltx_layers counts them",
                  holds_form(layers.get("int8_rows"), layers.get("decoded")), json.dumps(layers))
        for wl in sorted({j["workload"] for j in completions}):
            ref = references.get(wl) or {}
            counted = ref.get("layers") or []
            v.add(12, f"'{wl}': every run of the direct drive held the linears that way too (its log's stage layers), from a clean tree",
                  bool(counted) and len(counted) == ref.get("runs") and all(holds_form(rows, decoded) for rows, decoded in counted) and ref.get("tree_dirty") is False,
                  f"{counted}, tree dirty {ref.get('tree_dirty')}")
        readings["numerics"] = {"ltx_linear": want_form, "stack_env": env_rec,
                                "jobs": {j["id"]: dig(j, "final_event.result.ltx_layers") for j in completions}}
    if picture_readings:
        readings["pictures"] = picture_readings
    if readings_encoder:
        readings["picture_encoder"] = {"route": picture_route, "jobs": readings_encoder}

    # ---- 13. the adapters: a LoRA named in the request (a baseline whose workloads declare "loras")
    adapter_wls = {wl: w for wl, w in workloads.items() if w.get("loras")}
    if adapter_wls or bounds.get("adapters") is not None:
        pinned = bounds.get("adapter_files") or {}
        named = {lora.get("id") for w in adapter_wls.values() for lora in w["loras"]}
        roles = {w.get("adapter_role") for w in adapter_wls.values()}
        v.add(13, "the baseline declares adapters (bounds.adapters), workloads of both roles (control, effect), and pins every adapter file it names by size, digest and layer count",
              bounds.get("adapters") is True and roles == {"control", "effect"} and bool(named) and named <= set(pinned)
              and all(re.fullmatch(r"[0-9a-f]{64}", str((pinned.get(n) or {}).get("sha256") or "")) and int((pinned.get(n) or {}).get("bytes") or 0) > 0 for n in named)
              and int(bounds.get("adapter_layers") or 0) > 0, f"roles {sorted(map(str, roles))}, named {sorted(map(str, named))}, pinned {sorted(pinned)}")
        for wl, w in sorted(adapter_wls.items()):
            plain = workloads.get(w.get("against")) or {}
            weights = [float(lora.get("weight")) for lora in w["loras"]]
            same_job = bool(plain) and not plain.get("loras") and all(plain.get(k) == w.get(k) for k in
                                                                         ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps", "served"))
            role_ok = all(x == 0.0 for x in weights) if w.get("adapter_role") == "control" else any(x != 0.0 for x in weights) and w.get("adapter_role") == "effect"
            v.add(13, f"'{wl}': the {w.get('adapter_role')} workload is the adapter-less '{w.get('against')}' workload with the adapter named, nothing else changed, and its weights say its role",
                  same_job and role_ok, f"against {w.get('against')}, weights {weights}")
        first_effect = next((i for i, item in enumerate(plan) if (workloads.get(item["workload"]) or {}).get("adapter_role") == "effect"), None)
        effect_done = [j for j in completions if (workloads.get(j["workload"]) or {}).get("adapter_role") == "effect"]
        v.add(13, "the plan holds a control (weight 0) completion, an effect workload completed at least twice, a cancel of an effect job, an adapter-less completion after the "
                  "first adapter job and an effect job at the route's ceiling",
              any((workloads.get(j["workload"]) or {}).get("adapter_role") == "control" for j in completions)
              and any(sum(1 for j in effect_done if j["workload"] == wl) >= 2 for wl in adapter_wls)
              and any(j.get("kind") == "cancel" and (workloads.get(j["workload"]) or {}).get("adapter_role") == "effect" for j in jobs)
              and first_effect is not None and any(not (workloads.get(item["workload"]) or {}).get("loras") and item["kind"] == "complete" and i > first_effect
                                                   for i, item in enumerate(plan))
              and any((workloads.get(j["workload"]) or {}).get("adapter_role") == "effect"
                      and ((workloads.get(j["workload"]) or {}).get("served") or {}).get("stage2_tokens") == bounds.get("stage2_tokens_ceiling") for j in effect_done),
              f"ran {[(j['id'], j['workload'], j.get('kind')) for j in jobs]}")
        digest_cache: dict[str, str | None] = {}

        def file_sha(path_text: str) -> str | None:
            if path_text not in digest_cache:
                digest_cache[path_text] = sha256_file(Path(path_text))
            return digest_cache[path_text]

        for job in completions:
            res = dig(job, "final_event.result", {}) or {}
            work = workloads.get(job["workload"]) or {}
            account = res.get("adapters")
            applied = dig(res, "features.loras_applied")
            if not work.get("loras"):
                v.add(13, f"{job['id']}: an adapter-less job: the engine names no adapter (result.adapters empty, features.loras_applied empty)",
                      not account and not applied, f"{json.dumps(account)[:120]} / {json.dumps(applied)[:120]}")
                continue
            wanted = work["loras"]
            rows_ok = isinstance(account, list) and len(account) == len(wanted)
            file_ok = rows_ok
            layers_ok = rows_ok
            for lora, row in zip(wanted, account if rows_ok else []):
                weight = float(lora["weight"])
                row_layers = int(row.get("modules") or 0)
                rows_ok = rows_ok and row.get("name") == lora["id"] and float(row.get("strength", -1.0)) == weight
                layers_ok = layers_ok and row_layers == int(bounds.get("adapter_layers") or -1) and int(row.get("skipped_modules", -1)) == 0 and (
                    (row.get("applied") is True and int(row.get("applied_modules", -1)) == row_layers) if weight != 0.0
                    else (row.get("applied") is False and int(row.get("applied_modules", -1)) == 0))
                pin = pinned.get(lora["id"]) or {}
                on_disk = Path(str(row.get("path") or ""))
                file_ok = file_ok and on_disk.name == lora["id"] and on_disk.is_file() and on_disk.stat().st_size == pin.get("bytes") and file_sha(str(on_disk)) == pin.get("sha256")
            v.add(13, f"{job['id']}: the engine's account names each adapter as requested (file and weight)", rows_ok, json.dumps(account)[:240])
            v.add(13, f"{job['id']}: the engine's account says every one of the file's layers was reached ({bounds.get('adapter_layers')}, none skipped) at a weight, and none at weight 0",
                  layers_ok, json.dumps(account)[:240])
            v.add(13, f"{job['id']}: the file the engine opened is the pinned one (name, size, digest)", file_ok, json.dumps([(r_.get("path"), r_.get("modules")) for r_ in account or []])[:200])
            expected_applied = [{"name": lora["id"], "strength": float(lora["weight"])} for lora in wanted if float(lora["weight"]) != 0.0]
            v.add(13, f"{job['id']}: features.loras_applied lists the adapters that had a weight and no other",
                  isinstance(applied, list) and [{"name": a.get("name"), "strength": float(a.get("strength", -1.0))} for a in applied] == expected_applied, json.dumps(applied)[:200])
            v.add(13, f"{job['id']}: the job ran natively as a whole, on the core, with the adapters' branches beside the transformer's layers (the notes say so)",
                  res.get("execution_mode") == "native" and res.get("hybrid_components") == []
                  and any("low-rank branches beside the transformer" in str(n) for n in dig(res, "features.notes", []) or []), json.dumps(dig(res, "features.notes"))[:200])

        def group_digests(wl: str) -> dict:
            group = [j for j in completions if j["workload"] == wl]
            return {"stage1": {dig(j, "final_event.result.latents.stage1.sha256") for j in group}, "stage2": {dig(j, "final_event.result.latents.stage2.sha256") for j in group},
                    "clip": {dig(j, "clip.sha256") for j in group}, "jobs": [j["id"] for j in group]}

        adapter_readings: list[dict] = []
        for wl, w in sorted(adapter_wls.items()):
            mine, plain = group_digests(wl), group_digests(str(w.get("against")))
            whole = all(len(mine[k]) == 1 and None not in mine[k] for k in ("stage1", "stage2", "clip")) and all(len(plain[k]) == 1 and None not in plain[k] for k in ("stage1", "stage2", "clip"))
            if w.get("adapter_role") == "control":
                v.add(13, f"'{wl}' (the control, weight 0) left the adapter-less '{w.get('against')}' job's bytes: both stage latents and the clip",
                      whole and mine["stage1"] == plain["stage1"] and mine["stage2"] == plain["stage2"] and mine["clip"] == plain["clip"], f"{mine['jobs']} against {plain['jobs']}")
            else:
                v.add(13, f"'{wl}' (the adapter at weight) left other bytes than the adapter-less '{w.get('against')}' job in both stage latents and in the clip",
                      whole and mine["stage1"].isdisjoint(plain["stage1"]) and mine["stage2"].isdisjoint(plain["stage2"]) and mine["clip"].isdisjoint(plain["clip"]),
                      f"{mine['jobs']} against {plain['jobs']}")
                mine_job = next((j for j in completions if j["workload"] == wl), None)
                plain_job = next((j for j in completions if j["workload"] == w.get("against")), None)
                if mine_job and plain_job:
                    reading = {"workload": wl, "job": mine_job["id"], "against_job": plain_job["id"]}
                    for stage in ("stage1", "stage2"):
                        reading[stage] = latent_distance(Path(str(dig(mine_job, f"final_event.result.latents.{stage}.file") or "")),
                                                         Path(str(dig(plain_job, f"final_event.result.latents.{stage}.file") or "")))
                    adapter_readings.append(reading)
        readings["adapters"] = adapter_readings

    # ---- readings (never judged)
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        steps = [s for s in (job.get("step_events") or []) if s.get("phase") == "denoise"]
        gaps = [b["t"] - a["t"] for a, b in zip(steps, steps[1:])] if len(steps) > 1 else []
        readings["jobs"].append({
            "id": job.get("id"), "kind": job.get("kind"), "workload": job.get("workload"), "wall_s": job.get("wall_s"),
            "prestage_ms": dig(res, "timing.prestage_ms"), "encode_ms": dig(res, "prestage_breakdown.phases_ms.encode_ms"),
            "encoder_load_ms": dig(res, "prestage_breakdown.subshares_ms.encoder_load_ms"), "cold_load_ms": dig(res, "phase_ms.cold_load"),
            "core_text_ms": dig(res, "staged_text.encoder_ms"),
            "denoise_ms": dig(res, "timing.denoise_ms"), "median_step_s": round(sorted(gaps)[len(gaps) // 2], 2) if gaps else None,
            "core_peak_mb": res.get("vram_dedicated_peak_mb"), "board_peak_mib": dig(job, "board.peak_mib"), "board_before_mib": dig(job, "board.before_mib"),
            "bank_budget_mb": res.get("resident_budget_mb"), "blocks_resident": res.get("blocks_resident"), "resident_blocks_mb": res.get("vram_resident_blocks_mb"),
            "host_mem_available_mb": [dig(job, "host_before.mem_available_mb"), dig(job, "host_after.mem_available_mb")],
            "loadavg_1m": [(dig(job, "host_before.loadavg") or [None])[0], (dig(job, "host_after.loadavg") or [None])[0]],
            "core_exit": core["exit"].get(job.get("job_id")),
        })
    readings["gateway_python"] = legs.get("gateway_python")
    readings["card"] = legs.get("card")
    readings["cap_mb"] = cap
    if P["has_fdinfo"]:
        readings["shared_gpu_memory"] = ("not a Windows shared-memory counter: the spill is amdgpu's evicted-VRAM figure of the core process, which the checks of group 7 hold at 0.0 "
                                         "and which the gateway's own guard judged live (the raw GTT figures are in each job's board record); the verdict is not memory_verified, "
                                         "which the owner ratifies")
        readings["gateway_guard"] = {j.get("id"): (j.get("vram_events") or {}).get("guard") for j in jobs}
        readings["amd_process_memory"] = legs.get("amd_process_memory")
    else:
        readings["shared_gpu_memory"] = "not measured: this platform has no counter for it (core_guard: %s); the verdict is not memory_verified" % dig(
            (jobs[0].get("vram_events") or {}) if jobs else {}, "last.core_guard", "unmeasured")
    readings["runner_host_scan"] = dig(legs, "host_paged_allocation_scan.found")
    readings["text_cache"] = legs.get("text_cache")
    return v, readings


# ------------------------------------------------------------------------------------------------ the receipt

def judge_identity(repo: Path) -> dict:
    """Which judge wrote a verdict: this file's digest, and the commit and cleanliness of the tree it ran in. A record judged again later,
    by a judge that has changed since the session, then says so in its receipt instead of passing as the session's own judge."""
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "backend", "native", "tools")
    here = Path(__file__).resolve()
    return {"file": str(here.relative_to(repo)) if here.is_relative_to(repo) else str(here), "sha256": sha256_file(here),
            "commit": git("rev-parse", "HEAD"), "tree_dirty": None if dirty is None else bool(dirty)}


def write_receipt(legs: dict, legs_path: Path, verdict: Verdict, readings: dict, references: dict, repo: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = "pass" if not verdict.failed else "fail"
    code = legs.get("code") or {}
    P = profile_of(dig(legs, "baseline.backend"), dig(legs, "baseline.cell"))
    receipt = {
        "schema": "zethus.linux_cell_check/1", "stamp": stamp, "agent": dig(legs, "lease.agent"), "task": dig(legs, "lease.task"),
        "verdict": label.upper(), "family": dig(legs, "baseline.family"), "cell": dig(legs, "baseline.cell"), "backend": dig(legs, "baseline.backend"),
        "tables": dig(legs, "tables.source"),
        "code": {"commit": code.get("commit"), "branch": code.get("branch"),
                 "tree_dirty": bool(code.get("tracked_dirty_before") or code.get("tracked_dirty_after")),
                 "core_version": code.get("core_version"), "core_sha256": code.get("core_sha256"), P["plugin_key"]: code.get(P["plugin_key"])},
        "judge": judge_identity(repo),
        "device": legs.get("card"), "gateway_python": legs.get("gateway_python"),
        "checks": {"total": len(verdict.checks), "failed": len(verdict.failed),
                   "failed_list": [f"[{c['group']}] {c['name']}: {c['detail']}" for c in verdict.failed],
                   "all": [{"group": c["group"], "name": c["name"], "ok": c["ok"], "detail": c["detail"][:300]} for c in verdict.checks]},
        "references": references, "readings": readings,
        "legs": {"path": str(legs_path.relative_to(repo)) if legs_path.is_relative_to(repo) else str(legs_path), "sha256": sha256_file(legs_path),
                 "started": legs.get("started"), "ended": legs.get("ended"), "plan": [p.get("id") for p in legs.get("plan", [])]},
    }
    out_dir = repo / "outputs" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stamp}_{P['receipt_tag']}_linux_cell_check_{label}.json"
    path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def print_report(verdict: Verdict, readings: dict) -> None:
    current = None
    for check in verdict.checks:
        if check["group"] != current:
            current = check["group"]
            print(f"\n[{current}]")
        print(f"  {'ok  ' if check['ok'] else 'FAIL'} {check['name']}" + ("" if check["ok"] else f"\n       -> {check['detail']}"))
    print("\nReadings (not judged):")
    for row in readings["jobs"]:
        print(f"  {row['id']} {row['kind']:8s} {row['workload']:5s} wall {row['wall_s']} s, prestage {row['prestage_ms']} ms (encode {row['encode_ms']}), cold load {row['cold_load_ms']} ms, "
              f"denoise {row['denoise_ms']} ms (median step {row['median_step_s']} s), core peak {row['core_peak_mb']} MB, board peak {row['board_peak_mib']} MiB, "
              f"bank {row['bank_budget_mb']} MB / {row['blocks_resident']} blocks, cancel/exit {row['core_exit']}")
    for row in readings.get("adapters") or []:
        print(f"  adapter {row['workload']} ({row['job']}) against {row['against_job']}: stage 1 {row.get('stage1')}, stage 2 {row.get('stage2')}")
    print(f"  cap {readings['cap_mb']} MB; {readings['shared_gpu_memory']}")
    print(f"  the runner's host-call list found: {readings['runner_host_scan']}")
    print(f"  gateway python: {readings['gateway_python']}")
    print(f"\n{'PASS' if not verdict.failed else 'FAIL'}: {len(verdict.checks)} checks, {len(verdict.failed)} failed")
    for c in verdict.failed:
        print(f"  FAILED [{c['group']}] {c['name']}: {c['detail']}")


# ------------------------------------------------------------------------------------------------ the self-test

# What the synthetic session's pictures decode to: (file or clip, frame) -> pixels, filled by synthetic(pictures=True) and read by self_test's stand-in for decode_rgb.
FAKE_PIXELS: dict = {}


def fake_pixels(tag: str, mask: int = 0, size: int = 4096) -> bytes:
    """Pixels of a made-up picture named `tag`, with the low bits of every value flipped by `mask` (a frame of a clip that is that picture, a little off): the PSNR
    of a mask of 0x03 against the unflipped is 41 dB, 0x0F is 29 dB, and two different tags are about 8 dB."""
    base = hashlib.shake_256(tag.encode()).digest(size)
    if not mask:
        return base
    return (int.from_bytes(base, "little") ^ int.from_bytes(bytes([mask]) * size, "little")).to_bytes(size, "little")


def synthetic(tmp: Path, text_route: str = "worker", text_env: str | None = None, text_state: str = "e2e_verified", pictures: bool = False,
              numerics: str | None = None, adapters: bool = False, backend: str = "cuda", text_stage_claim: bool = False,
              picture_route: str = "worker") -> tuple[dict, dict, dict, Path, Path]:
    """A clean synthetic session, built inside tmp: a fake repository root (the baseline, the route table), the files the jobs left, the core's log.
    text_route "core" is the session of a baseline that declares the core's own Gemma 4 stage (the receipts then say where the text came from): text_env is
    the ZETHUS_GEMMA_CORE the stack ran with (None: unset, the product's default) and text_state the claim the core's ready line says for text.gemma4.
    pictures=True is the image-to-video session (the baseline declares pictures, the core's two picture stages and its numerics; the repository already carries the
    route entry and the family's claim, so the session adds only the two stage claims) and numerics ("w8a8", "w8a16") a session whose baseline names the form of
    the transformer's linears it was judged under. adapters=True is the session of the adapters baseline (version 5: the adapter-less plan of version 4 and the jobs
    that name the official LoRA; the core's text stage and W8A8 numerics; the repository's entry takes adapters; the pinned file is a small stand-in made in tmp).
    backend "hip" is the same session on the AMD cell (linux+gfx1201): the baseline, the claims, the core's result, the
    worker's report, the card record and the amdgpu per-process figures are the AMD lane's, everything else is the one session. text_stage_claim: the baseline asks
    the session to earn the claim for the core's text stage ("stage_claims": ["text.gemma4"]): the session grants itself that claim, as on a cell whose text stage the
    repository does not claim yet. picture_route "core" (with pictures=True) is the pixel route's baseline: the gateway prepares the pictures as pixels and the core encodes
    them itself (IPC 1.7), the session earns the claim for ltx.picture_encode, and no latent is staged or cached, in place of the staged-latent route's two stage claims."""
    if pictures:
        text_route = "core"
        numerics = numerics or ("w8a16" if backend == "hip" else "w8a8")
    if adapters:
        text_route = "core"
        numerics = numerics or "w8a8"
    core_route = pictures and picture_route == "core"
    core_text = text_route == "core"
    repo = tmp / "repo"
    (repo / "tools" / "baselines").mkdir(parents=True)
    (repo / "backend" / "app" / "engine" / "ipc").mkdir(parents=True)
    session = tmp / "session"
    session.mkdir()
    base = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120.json").read_text(encoding="utf-8"))
    if backend == "hip":
        base["backend"], base["cell"] = "hip", "linux+gfx1201"
    P = profile_of(base["backend"], base["cell"])
    if core_text:
        base["text_route"] = "core"
    if numerics:
        base["numerics"] = {"ltx_linear": numerics}
    if text_stage_claim:
        base["stage_claims"] = ["text.gemma4"]
    if pictures:
        # the shipped image-to-video baseline itself (its workloads, plan, pictures and bars), so that this self-test guards the file the session will run
        shipped_name = ("ltx25_i2v_pixels_" if core_route else "ltx25_i2v_") + ("gfx1201_v1.json" if backend == "hip" else "sm120_v1.json")
        base = json.loads((REPO / "tools" / "baselines" / shipped_name).read_text(encoding="utf-8"))
        if backend == "hip":
            base["backend"], base["cell"] = "hip", "linux+gfx1201"
        for work in base["workloads"].values():
            for decl in (work.get("pictures") or {}).values():
                (repo / decl["file"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / decl["file"], repo / decl["file"])
    adapter_file = None
    if adapters:
        # the shipped adapters baseline itself (its workloads, plan, roles and bars), with the pin of its 7.6 GB adapter file made over a stand-in file of this tmp
        base = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v5_adapters.json").read_text(encoding="utf-8"))
        base["text_route"] = "core"
        adapter_dir = tmp / "adapters"
        adapter_dir.mkdir()
        adapter_name = next(iter(base["bounds"]["adapter_files"]))
        adapter_file = adapter_dir / adapter_name
        adapter_file.write_bytes(b"a made-up adapter file " * 4)
        base["bounds"]["adapter_files"][adapter_name] = {**base["bounds"]["adapter_files"][adapter_name], "bytes": adapter_file.stat().st_size, "sha256": sha256_file(adapter_file)}
    names = tuple(base["workloads"])

    def source_of(wl: str) -> str:
        """The workload whose bytes this workload leaves when the adapter does nothing: itself, or (a control) the adapter-less workload it is against."""
        work_ = base["workloads"][wl]
        return str(work_.get("against")) if work_.get("adapter_role") == "control" else wl
    ids_sha = "5a" * 32          # the prompt's token ids' digest, as the gateway, the core and the direct drive each say it
    base_path = repo / "tools" / "baselines" / "ltx25_distilled_sm120.json"
    base_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    table = {"version": 1, "minimum_qualification": "e2e_verified",
             "routes": [{"family": "ltx25_distilled", "capability_cell": "windows+gfx1100", "mode": "hybrid", "hybrid_components": ["text_encoder"],
                         "accepts": {"kind": "two_stage", "adapters": True}, "qualification": "e2e_verified", "reason": "x"}]}
    table_path = repo / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    added = {"family": "ltx25_distilled", "capability_cell": base["cell"], "mode": "hybrid", "hybrid_components": ["text_encoder"],
             "accepts": {"kind": "two_stage", "adapters": bool(adapters), **({"first_frame": True, "last_frame": True} if pictures else {})}, "qualification": "e2e_verified",
             "max_stage2_tokens": base["bounds"]["stage2_tokens_ceiling"] if (pictures or adapters) else 6656, "reason": "COMMITTED" if pictures else "SESSION-LOCAL"}
    if pictures:     # the route and the family's claim are committed; the session under test earns the two stage claims
        table["routes"].append(copy.deepcopy(added))
    table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    prov = copy.deepcopy(table)
    if not pictures:
        prov["routes"].append(added)
    prov_path = session / "native_routes.provisional.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    claim = {"schema": "zethus.qualification/1", "family": "ltx25_distilled", "state": "e2e_verified", "backend": base["backend"], "cell": base["cell"],
             "receipts": ["outputs/receipts/x.json"], "note": "COMMITTED" if pictures else "SESSION-LOCAL"}
    stage_claims_added: list[dict] = []
    if pictures:
        claim_file = repo / "native" / "qualification" / f"ltx25_distilled_{P['claim_tag']}.json"
        claim_file.parent.mkdir(parents=True)
        claim_file.write_text(json.dumps(claim, indent=2), encoding="utf-8")
        (session / "qualifications" / "stages").mkdir(parents=True)
        for stage_name in base["stage_claims"]:
            stage_claim = {"schema": "zethus.qualification/1", "family": stage_name, "state": "e2e_verified", "backend": base["backend"], "cell": base["cell"],
                           "receipts": ["outputs/receipts/session_local_unclaimed.json"], "note": "SESSION-LOCAL stage claim"}
            (session / "qualifications" / "stages" / f"{stage_name.replace('.', '_')}_{P['claim_tag']}.json").write_text(json.dumps(stage_claim, indent=2) + "\n", encoding="utf-8")
            stage_claims_added.append(stage_claim)
    elif text_stage_claim:
        (session / "qualifications" / "stages").mkdir(parents=True)
        stage_claim = {"schema": "zethus.qualification/1", "family": "text.gemma4", "state": "e2e_verified", "backend": base["backend"], "cell": base["cell"],
                       "receipts": ["outputs/receipts/session_local_unclaimed.json"], "note": "SESSION-LOCAL stage claim"}
        (session / "qualifications" / "stages" / f"text_gemma4_{P['claim_tag']}.json").write_text(json.dumps(stage_claim, indent=2) + "\n", encoding="utf-8")
        stage_claims_added.append(stage_claim)

    commit = "ab" * 20

    def latent(name: str, seed: int, count: int) -> dict:
        data = array("f", [((i * 7 + seed) % 13) / 13.0 - 0.4 for i in range(count)])
        header = json.dumps({"latent": {"dtype": "F32", "shape": [count], "data_offsets": [0, count * 4]}}).encode()
        path = session / f"{name}.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + data.tobytes())
        return {"file": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "dtype": "F32", "shape": [count]}

    # The picture stage's own files (image to video): the staged latents of each role's picture as the gateway's cache keeps them under the picture's key, and the stage
    # latents the core leaves, whose frame 0 is the staged first-frame latent where a first picture was sent.
    pic_c, pic_f = 2, 3
    pic_cells = {"stage_1": (8, 13), "stage_2": (16, 26)}
    cache_family_dir = "Temp/ipc_text_cache/ltx25_distilled"
    pic_keys = {"first": "a1" * 8, "last": "b2" * 8}
    staged_info: dict[str, dict] = {}
    if pictures and not core_route:      # the pixel route stages no latent: the core encodes the pictures itself, and the gateway's cache holds nothing
        for role, seed in (("first", 5), ("last", 6)):
            header_doc, blobs, offset, tensors = {}, [], 0, {}
            for stage_name, (h, w) in pic_cells.items():
                data = array("f", [((i * 5 + seed + (1 if stage_name == "stage_2" else 0)) % 17) / 17.0 - 0.45 for i in range(pic_c * h * w)])
                header_doc[stage_name] = {"dtype": "F32", "shape": [1, pic_c, 1, h, w], "data_offsets": [offset, offset + len(data) * 4]}
                offset += len(data) * 4
                blobs.append(data.tobytes())
                tensors[stage_name] = data
            head = json.dumps(header_doc).encode()
            entry_dir = repo / cache_family_dir / pic_keys[role]
            entry_dir.mkdir(parents=True)
            file_path = entry_dir / f"{role}_frame_latent.safetensors"
            file_path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
            staged_info[role] = {"sha256": sha256_file(file_path), "bytes": file_path.stat().st_size, "tensors": tensors,
                                 "shapes": {n: header_doc[n]["shape"] for n in header_doc}}

    def latent4(name: str, seed: int, cells: tuple[int, int], frame0) -> dict:
        h, w = cells
        values = array("f")
        for c in range(pic_c):
            for f in range(pic_f):
                if f == 0 and frame0 is not None:
                    values.extend(frame0[c * h * w:(c + 1) * h * w])
                else:
                    values.extend(((i * 7 + seed + c * 3 + f) % 13) / 13.0 - 0.4 for i in range(h * w))
        head = json.dumps({"latent": {"dtype": "F32", "shape": [pic_c, pic_f, h, w], "data_offsets": [0, len(values) * 4]}}).encode()
        out_path = session / f"{name}.safetensors"
        out_path.write_bytes(struct.pack("<Q", len(head)) + head + values.tobytes())
        return {"file": str(out_path), "sha256": sha256_file(out_path), "bytes": out_path.stat().st_size, "dtype": "F32", "shape": [pic_c, pic_f, h, w]}

    if pictures:
        stage = {}
        for n, wl in enumerate(names):
            first_staged = staged_info["first"]["tensors"] if (not core_route and "first" in base["workloads"][wl]["pictures"]) else None
            stage[wl] = {"stage1": latent4(f"p{n}a", 10 + n, pic_cells["stage_1"], first_staged["stage_1"] if first_staged else None),
                         "stage2": latent4(f"p{n}b", 20 + n, pic_cells["stage_2"], first_staged["stage_2"] if first_staged else None)}
    elif adapters:
        # one pair of files per adapter-less workload; a control is that workload's bytes, an adapter at weight is another pair
        stage = {wl: {"stage1": latent(f"s1_{source_of(wl)}", 1 + 10 * names.index(source_of(wl)), 240), "stage2": latent(f"s2_{source_of(wl)}", 2 + 10 * names.index(source_of(wl)), 960)}
                 for wl in names}
    else:
        stage = {"short": {"stage1": latent("s1", 1, 240), "stage2": latent("s2", 2, 960)},
                 "long": {"stage1": latent("l1", 3, 400), "stage2": latent("l2", 4, 1600)}}
    clips = {}
    FAKE_PIXELS.clear()
    for wl in names:
        cp = session / f"clip_{wl}.mp4"
        cp.write_bytes((source_of(wl) * 100).encode())
        sv = base["workloads"][wl]["served"]
        if pictures:
            declared_here = base["workloads"][wl]["pictures"]
            for decl in declared_here.values():
                FAKE_PIXELS[(str(repo / decl["file"]), None)] = fake_pixels(decl["file"])
            FAKE_PIXELS[(str(cp), 0)] = fake_pixels(declared_here["first"]["file"], 0x03) if "first" in declared_here else fake_pixels(f"{wl}-frame-0")
            FAKE_PIXELS[(str(cp), sv["frames_out"] - 1)] = fake_pixels(declared_here["last"]["file"], 0x0F) if "last" in declared_here else fake_pixels(f"{wl}-frame-last")
        clips[wl] = {"path": str(cp), "bytes": cp.stat().st_size, "sha256": sha256_file(cp),
                     "probe": {"streams": [{"codec_type": "video", "codec_name": "h264", "width": sv["width"], "height": sv["height"], "nb_frames": str(sv["frames_out"])},
                                           {"codec_type": "audio", "codec_name": "aac", "sample_rate": str(sv["audio_sample_rate"]), "channels": 2, "duration": "2.7"}],
                               "decode_exit": 0, "decode_stderr": ""}}
    text_sha = {wl: "11" * 32 for wl in names}
    comps = {"transformer": "native", "text_embedding_projection": "native", "video_connector": "native", "audio_connector": "native", "spatial_upscaler": "native",
             "video_vae": "native", "audio_vae": "native", "vocoder": "native", "text_encoder": "native" if core_text else "python_compatibility"}

    encoder_weight_bytes = 608 * (1 << 20) + 4096      # what the core's video VAE encoder holds in bfloat16 (the receipt's weight_mib rounds to 608)
    encoder_made_ms, encoder_stage_1_ms, encoder_stage_2_ms = 410.0, 38.5, 142.7

    def pixel_digest(role: str, decl: dict) -> str:
        """The digest of the pixel file the gateway prepared for this picture of this role: deterministic, and another picture or role gives another."""
        return hashlib.sha256(f"pixels {role} {decl['sha256']}".encode()).hexdigest()

    def pixel_encoder(wl: str) -> dict:
        """What the core's picture stage reports for a workload's pictures (the receipt's conditioning.encoder): how many it encoded, in which type, at what weight, its stopwatch."""
        declared_here = base["workloads"][wl]["pictures"]
        enc: dict = {"pictures": len(declared_here), "activation": "bf16", "weight_bytes": encoder_weight_bytes}
        parts = 0.0
        for role, name in (("first", "first_frame"), ("last", "last_frame")):
            if role in declared_here:
                enc[name] = {"stage_1_ms": encoder_stage_1_ms, "stage_2_ms": encoder_stage_2_ms}
                parts += encoder_stage_1_ms + encoder_stage_2_ms
        enc["encoder_ms"] = round(encoder_made_ms + parts + 9.4, 1)
        enc["encoder_made_ms"] = encoder_made_ms
        return enc

    def result(wl: str, job_id: str, hit: bool, uses: dict | None = None) -> dict:
        out = result_base(wl, job_id, hit)
        if numerics:
            out["ltx_layers"] = {"int8_rows": 7000, "decoded": 1400} if numerics == "w8a8" else {"int8_rows": 0, "decoded": 8400}
        served = base["workloads"][wl]["served"]
        conditioning: dict = {}
        for role, name in (("first", "first_frame"), ("last", "last_frame")):
            decl = (base["workloads"][wl].get("pictures") or {}).get(role)
            if not decl or uses is None:
                continue
            if core_route:      # the pixel route: the gateway's pre-stage prepared pixels (no encode, no cache), the core encoded them
                shapes = {"stage_1": [1, served["height"] // 2, served["width"] // 2, 3], "stage_2": [1, served["height"], served["width"], 3]}
                out[f"{name}_stage"] = {"source": "core_pixels", "recipe": 1, "picture_sha256": decl["sha256"], "picture_bytes": decl["bytes"],
                                        "picture_size": [decl["width"], decl["height"]], "served_size": [served["width"], served["height"]],
                                        "stage_sizes": {"stage_1": [served["width"] // 2, served["height"] // 2], "stage_2": [served["width"], served["height"]]},
                                        "path": str(session / f"staging_{wl}_{role}_pixels.safetensors"), "sha256": pixel_digest(role, decl),
                                        "bytes": 4 * sum(s[1] * s[2] * s[3] for s in shapes.values()) + 188, "shapes": shapes, "dtype": "float32",
                                        "prepare_ms": 61.4 if role == "first" else 58.9, "breakdown": {"phases_ms": {f"{name}_pixels": 49.8, f"{name}_write": 11.6}}}
                conditioning[name] = ({"held_at_latent_frame": 0, "strength": 1.0, "source": "core_ltx_vae"} if role == "first"
                                      else {"guided_at_pixel_frame": served["frames_out"] - 1, "strength": 1.0, "source": "core_ltx_vae"})
                continue
            info = staged_info[role]
            miss_only = {} if uses[role] else {"encode_ms": {"stage_1": 1237.7, "stage_2": 44.8}, "encoder_load_ms": 800.0, "dtype": "bfloat16"}
            out[f"{name}_stage"] = {"picture_sha256": decl["sha256"], "picture_bytes": decl["bytes"], "served_size": [served["width"], served["height"]],
                                    "stage_sizes": {"stage_1": [served["width"] // 2, served["height"] // 2], "stage_2": [served["width"], served["height"]]},
                                    "video_vae": "ltx-2.5-22b-distilled_video_vae.safetensors",
                                    "cache": {"hit": uses[role], "key": pic_keys[role], **({} if uses[role] else {"evicted": [], "cap": 1 << 30, "bytes": info["bytes"]})},
                                    "path": str(session / f"staging_{wl}_{role}.safetensors"), "sha256": info["sha256"], "bytes": info["bytes"],
                                    "shapes": copy.deepcopy(info["shapes"]), **miss_only, "breakdown": {"phases_ms": {}}}
            conditioning[name] = ({"held_at_latent_frame": 0, "strength": 1.0} if role == "first"
                                  else {"guided_at_pixel_frame": served["frames_out"] - 1, "strength": 1.0})
        if core_route and conditioning:
            enc = pixel_encoder(wl)
            conditioning["encoder"] = enc
            out["component_routes"] = {**comps, "video_vae_encoder": "native"}
            out["phase_ms"] = {**out["phase_ms"], "core_pictures": enc["encoder_ms"]}
            out["timing"] = {**out["timing"], "prestage_ms": round(out["timing"]["prestage_ms"] + enc["encoder_ms"], 1)}
        if conditioning:
            out["conditioning"] = conditioning
        work_ = base["workloads"][wl]
        if work_.get("loras"):
            layers = base["bounds"]["adapter_layers"]
            out["adapters"] = [{"name": lora["id"], "strength": lora["weight"], "path": str(adapter_file), "rank": 0, "alpha": 0, "applied": lora["weight"] != 0.0, "modules": layers,
                                "applied_modules": layers if lora["weight"] != 0.0 else 0, "skipped_modules": 0, "rank_min": 32, "rank_max": 384} for lora in work_["loras"]]
            out["features"] = {"loras_applied": [{"name": lora["id"], "strength": lora["weight"]} for lora in work_["loras"] if lora["weight"] != 0.0],
                               "notes": ["the text encoder ran in the core from the prompt's token ids; every downstream component ran natively",
                                         "1 of 1 adapter applied as low-rank branches beside the transformer's layers (the checkpoint's weights are unchanged)"]}
        elif adapters:
            out["features"] = {"loras_applied": [], "notes": ["the text encoder ran in the core from the prompt's token ids; every downstream component ran natively"]}
        return out

    def result_base(wl: str, job_id: str, hit: bool) -> dict:
        served = base["workloads"][wl]["served"]
        return {"family": "ltx25_distilled", "execution_mode": "native" if core_text else "hybrid", "engine": "zethus-core", "qualification": "e2e_verified", "produced_media": True,
                "backend": {"name": base["backend"], "vendor": P["vendor"], "version": "0.1.0", "device": True}, "component_routes": comps,
                "hybrid_components": [] if core_text else ["text_encoder"],
                "width_out": served["width"], "height_out": served["height"], "frames_out": served["frames_out"], "audio_sample_rate": 48000, "audio_samples": 129120,
                "codec": "h264+aac", "file_size_bytes": clips[wl]["bytes"], "vram_dedicated_peak_mb": 8648.4, "bank_plan": {"tokens": served["stage2_tokens"], "cap_mb": 13458.0},
                "latents": stage[wl],
                **({"staged_text": {"source": "core_gemma4", "encoder_tokens": 30, "token_ids_sha256": ids_sha, "encoder_ms": 1450.0, "encoder_made_ms": 1.3,
                                    "encoder_load_ms": 930.0, "encoder_run_ms": 250.0, "hidden_states": {"shape": [1024, 3840, 49], "staged_rows": 30, "all_finite": True}},
                   "staging": {"family": "ltx25_distilled", "text_stage": "core_gemma4", "prompt": "p", "tokens": 30, "token_ids_sha256": ids_sha},
                   "prestage_breakdown": {"phases_ms": {"tokenize_ms": 650.0, "flush_ms": 95.0}, "subshares_ms": {}},
                   "timing": {"prestage_ms": 4220.0, "denoise_ms": 24000.0}, "phase_ms": {"core_text": 1450.0, "cold_load": 1200.0, "text_encode": 1570.0, "end_to_end": 36000.0}}
                   if core_text else
                   {"staged_text": {"hidden_states": {"shape": [1024, 3840, 49], "staged_rows": 30, "all_finite": True}},
                    "staging": {"text_hidden_states": {"sha256": text_sha[wl]}, "text_cache": {"hit": hit, "key": "k1"}},
                    "prestage_breakdown": {"phases_ms": {"encode_ms": 0.0 if hit else 19932.5}, "subshares_ms": {"encoder_load_ms": 8150.0}},
                    "staging_cleaned": True, "staging_released": {"removed": True}, "timing": {"prestage_ms": 100.0, "denoise_ms": 24000.0},
                    "phase_ms": {"cold_load": 2245.0}}), "resident_budget_mb": 9253, "blocks_resident": 12, "vram_resident_blocks_mb": 4440.9}

    gpu_name, gpu_cap = ("AMD Radeon RX 9070 XT", 13858) if backend == "hip" else ("NVIDIA GeForce RTX 5070 Ti", 13458)
    health = {"capability_cell": "unknown", "gpu": gpu_name, "native_core": {"connected": True, "families": ["model.ltx25_distilled"]},
              "native_routes": {"minimum_qualification": "e2e_verified", "manifest": "native_routes.provisional.json"},
              "hardware": {"vendor": P["hardware_vendor"], "backend": P["hardware_backend"], "device": gpu_name, "vram_cap_mb": gpu_cap},
              "limits": {"vram_cap_source": "card", "vram_shared_limit_mb": 0.0, "vram_dedicated_cap_mb": gpu_cap,
                         **({"vram_shared_accounting": "evicted", "vram_shared_floor_mb": 0.0, "vram_shared_allowance_mb": 0.0} if P["has_fdinfo"] else {})}}
    jobs, core_lines, clock = [], [], 1000.0
    core_lines.append(json.dumps({"event": "core_ready", "pid": 4242, "commit": commit[:12], "backend": base["backend"],
                                  "qualifications": {"ltx25_distilled": "e2e_verified", "h3_fl2va": "build_verified", **({"text.gemma4": text_state} if core_text else {}),
                                                     **({name: "e2e_verified" for name in base["stage_claims"]} if pictures else {})}}))
    for n in (1, 3):
        core_lines.append(f"[core] control session {n} opened (peer process 4343)")
        core_lines.append(f"[core] events session {n + 1} opened (peer process 4343)")
        core_lines.append(f"[core] control session {n} closed")
        core_lines.append(f"[core] events session {n + 1} closed")
    timeline_done = [[0.1, "cold_load", 0, 0], [2.0, "text_encode", 0, 800], [4.0, "denoise", 0, 800], [8.0, "denoise", 1, 6800], [20.0, "vae_decode", 11, 1900],
                     [25.0, "audio_vocoder", 11, 1900], [28.0, "export", 11, 1900]]
    timeline_cancel = [[0.1, "cold_load", 0, 0], [2.0, "text_encode", 0, 800], [4.0, "denoise", 0, 800], [8.0, "denoise", 3, 6800]]
    seen_pics: set = set()
    for i, item in enumerate(base["plan"]):
        wl = item["workload"]
        job_id = f"zethus_job_{i}"
        work = base["workloads"][wl]
        request = {k: work.get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        if work.get("loras"):
            request["loras"] = copy.deepcopy(work["loras"])
        uses = {role: ((role, decl["sha256"]) in seen_pics) for role, decl in (work.get("pictures") or {}).items()}
        seen_pics.update((role, decl["sha256"]) for role, decl in (work.get("pictures") or {}).items())
        job = {"id": item["id"], "kind": item["kind"], "workload": wl, "request": request, "post_status": 200, "job_id": job_id, "t_post": clock, "t_end": clock + 40,
               "wall_s": 40.0, "vram_events": {"count": 5, "violations": [], "shared_process_max_mb": 0.0, "dedicated_peak_mb": 8000.0, "last": {"core_guard": "unmeasured"},
                                               **({"guard": {"events": 38, "states": {"awaiting": 1, "clean": 37}, "last_state": "clean", "core_judged_excess_max_mb": 0.0,
                                                             "core_evicted_max_mb": 0.0, "core_over_readings_max": 0, "worker_spill_max_mb": 0.0, "spill_judged": [True],
                                                             "spill_figures": ["amd-evicted-vram"], "evicted_unreported": 0}} if P["has_fdinfo"] else {})},
               "board": {"samples": 70, "peak_mib": 8900, "min_mib": 180, "before_mib": 181,
                         "series": [[0.0, 7500], [0.5, 650], [1.0, 181], [1.5, 181], [3.5, 5000], [4.0, 8900]],
                         **({"gtt_peak_mib": 20, "processes": {"4242": {"name": "zethus-core", "samples": 70, "vram_peak_mib": 8400.0, "gtt_peak_mib": 8.1,
                                                                        "evicted_peak_mib": 0.0, "evicted_reported": True},
                                                               "4350": {"name": "python3", "samples": 70, "vram_peak_mib": 380.0, "gtt_peak_mib": 2.0,
                                                                        "evicted_peak_mib": 0.0, "evicted_reported": True}}} if P["has_fdinfo"] else {})},
               "host_before": {"mem_available_mb": 50000, "loadavg": [0.5, 0.4, 0.3]},
               "host_after": {"mem_available_mb": 49000, "loadavg": [1.5, 0.7, 0.4]}, "health_after": copy.deepcopy(health),
               "step_events": [{"phase": "cold_load", "step": 0, "steps": None, "t": 3.0}]}
        if work.get("pictures"):
            job["pictures"] = {role: {"file": d["file"], "sha256": d["sha256"], "bytes": d["bytes"], "request_field": "image_b64" if role == "first" else "image_end_b64",
                                      "data_url_chars": 90000} for role, d in work["pictures"].items()}
        if item["kind"] == "complete":
            job["final_event"] = {"event": "job_completed", "job_id": job_id,
                                  "result": result(wl, job_id, hit=(item["id"] != "c1"), uses=uses if work.get("pictures") else None)}
            job["clip"] = clips[wl]
            core_lines.append(f"[core] GENERATE {job_id} model '{work['model_id']}'")
            if core_route and work.get("pictures"):      # the core's picture stage runs before its text stage, and logs its own line
                enc = pixel_encoder(wl)
                core_lines.append(f"[core] job {job_id} core_pictures pictures={enc['pictures']} activation={enc['activation']} weight_bytes={enc['weight_bytes']} "
                                  f"made_s={encoder_made_ms / 1000.0:.3f} total_s={enc['encoder_ms'] / 1000.0:.3f}")
            if core_text:
                core_lines.append(f"[core] job {job_id} core_text tokens=30 ids_sha256={ids_sha} layers_s=0.250 load_s=0.930 total_s=1.450")
            core_lines.append(f"[core] job {job_id} exit kind=completed marker_to_returned_ms=48.5 model_free_ms=15.3 model_frees=307 model_freed_mb=1923.4")
            core_lines.append(f"[core] job {job_id} device_memory " + json.dumps({"counted": True, "samples": 18, "peak_mb": 7937.7, "os": False, "timeline": timeline_done}))
        else:
            job["final_event"] = {"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 59.3}
            job["cancel"] = {"requested_at_step": 3, "saw_step": 3, "http_status": 200, "http_body": {"status": "cancelled", "latency_ms": 0.6}}
            core_lines.append(f"[core] GENERATE {job_id} model '{work['model_id']}'")
            core_lines.append(f"[core] job {job_id} exit kind=cancelled flag_to_seen_ms=27.4 seen_to_returned_ms=31.1 flag_to_returned_ms=58.5 model_free_ms=27.4 model_frees=542 model_freed_mb=6893.6")
            core_lines.append(f"[core] job {job_id} device_memory " + json.dumps({"counted": True, "samples": 6, "peak_mb": 6901.1, "os": False, "timeline": timeline_cancel}))
        jobs.append(job)
        clock += 60
    (session / "core_stderr.log").write_text("\n".join(core_lines) + "\n", encoding="utf-8")
    legs = {"schema": LEGS_SCHEMA, "platform": "linux", "started": "2026-11-03T16:30:00+00:00", "ended": "2026-11-03T16:36:00+00:00",
            "baseline": {"path": "tools/baselines/ltx25_distilled_sm120.json", "sha256": sha256_file(base_path), "family": "ltx25_distilled", "cell": base["cell"],
                         "backend": base["backend"], "bounds": base["bounds"]},
            "plan": base["plan"], "jobs": jobs, "errors": [],
            "code": {"commit": commit, "branch": "x", "tracked_dirty_before": [], "tracked_dirty_after": [], "commit_after": commit, "untracked_before": [],
                     "core_version": f"zethus-core 0.1.0 (git {commit[:12]}, native sources clean)", "core_sha256": "c" * 64, P["plugin_key"]: "d" * 64,
                     "routes_sha256_after": sha256_file(table_path)},
            "tables": {"source": "provisional", "routes_path": str(prov_path), "routes_sha256": sha256_file(prov_path), "repo_routes_sha256": sha256_file(table_path),
                       "added_route": added, "added_claim": claim, "quals_dir": str(session / "qualifications")},
            "core": {"pid": 4242}, "gateway": {"pid": 4343}, "health_before": health, "alive_at_end": {"core": True, "gateway": True},
            "teardown": [{"name": "gateway", "exit_code": 0}, {"name": "core", "exit_code": 0}], "leftovers": [],
            "lease": {"agent": "a", "task": "t", "session_exit_code": 0, "timed_out": False},
            "card": ({"vendor": "AMD", "gfx": "gfx1201", "memory_total_mib": 16304, "used_before_mib": 181, "used_after_mib": 183, "contexts_before": [], "contexts_after": []}
                     if P["has_fdinfo"] else {"name": "RTX 5070 Ti", "used_before_mib": 181, "used_after_mib": 183, "contexts_before": [], "contexts_after": []}),
            "host_paged_allocation_scan": ({"calls_searched": ["hipMallocManaged", "hipHostMalloc"], "found": ["native/backends/hip/src/hip_context.cpp: hipHostMalloc"]}
                                           if P["has_fdinfo"] else
                                           {"calls_searched": ["cudaMallocManaged", "cudaHostAlloc"], "found": ["native/backends/cuda/src/cuda_context.cpp: cudaHostAlloc"]}),
            "host_memory_use": ({"scope": ["native/backends/hip"], "forbidden_tokens": ["hipMallocManaged"], "forbidden_found": [],
                                 "host_allocation_sites": [{"file": "native/backends/hip/src/hip_context.cpp", "line": 381, "flags": "hipHostMallocDefault"}]}
                                if P["has_fdinfo"] else
                                {"scope": ["native/backends/cuda"], "forbidden_tokens": ["cudaMallocManaged"], "forbidden_found": [],
                                 "host_allocation_sites": [{"file": "native/backends/cuda/src/cuda_context.cpp", "line": 369, "flags": "cudaHostAllocDefault"}]}),
            "text_cache": ({"family_dir": "Temp/ipc_text_cache/ltx25_distilled", "purged": [], "keys_after": []} if core_text else
                           {"family_dir": "Temp/ipc_text_cache/ltx25_distilled", "purged": [{"key": "k1", "bytes": 5}], "keys_after": ["k1"]}),
            "text_route": {"declared": "core" if core_text else "worker", "env_gemma_core": text_env if core_text else "0"},
            "gateway_python": {"torch": "2.15.0"}}
    refs = {wl: {"receipt": f"ref_{wl}.json", "ok": True, "verdict": "PASS", "runs": 2, "text_sha256": None if core_text else text_sha[wl],
                 "ids_count": 30 if core_text else None, "ids_sha256": ids_sha if core_text else None,
                 "stage1": [stage[source_of(wl) if not adapters else str(base["workloads"][wl].get("against") or wl)]["stage1"]["sha256"]],
                 "stage2": [stage[source_of(wl) if not adapters else str(base["workloads"][wl].get("against") or wl)]["stage2"]["sha256"]]} for wl in names}
    if numerics:
        legs["stack_env"] = {"ZETHUS_LTX_LINEAR": None, "ZETHUS_LTX_ATTENTION": None, "ZETHUS_FIRST_FRAME_CORE": None, "ZETHUS_LAST_FRAME_CORE": None, "ZETHUS_PICTURE_CORE": None}
        for ref in refs.values():
            ref.update(layers=[[7000, 1400]] * 2 if numerics == "w8a8" else [[0, 8400]] * 2, tree_dirty=False)
    if pictures:
        legs["picture_cache"] = {"family_dir": cache_family_dir,
                                 "entries_after": [] if core_route else
                                 [{"key": pic_keys[role], "files": {f"{role}_frame_latent.safetensors": {"bytes": staged_info[role]["bytes"], "sha256": staged_info[role]["sha256"]}}}
                                  for role in ("first", "last")]}
        legs["tables"].update(added_route=None, added_claim=None, added_stage_claims=stage_claims_added)
        for wl, ref in refs.items():
            declared_here = base["workloads"][wl]["pictures"]
            frames_here = base["workloads"][wl]["served"]["frames_out"]
            if core_route:
                enc = pixel_encoder(wl)
                ref.update(first_latent_sha256=None, last_latent_sha256=None,
                           first_pixels_sha256=pixel_digest("first", declared_here["first"]) if "first" in declared_here else None,
                           last_pixels_sha256=pixel_digest("last", declared_here["last"]) if "last" in declared_here else None,
                           core_pictures={"pictures": enc["pictures"], "activation": enc["activation"], "weight_mib": round(enc["weight_bytes"] / (1 << 20))})
            else:
                ref.update(first_latent_sha256=staged_info["first"]["sha256"] if "first" in declared_here else None,
                           last_latent_sha256=staged_info["last"]["sha256"] if "last" in declared_here else None)
            ref.update(first_held=[0, 1.0] if "first" in declared_here else None, last_guided=[frames_here - 1, 1.0] if "last" in declared_here else None)
    elif text_stage_claim:
        legs["tables"].update(added_stage_claims=stage_claims_added)
    return legs, refs, {}, session, repo


REPO_ROUTES_REL = Path("backend") / "app" / "engine" / "ipc" / "native_routes.json"
REPO_CLAIM_REL = Path("native") / "qualification" / "ltx25_distilled_cuda.json"
REPO_STAGE_CLAIM_REL = Path("native") / "qualification" / "stages" / "text_gemma4_cuda.json"


def repo_mode(legs: dict, session: Path) -> None:
    """Turn the clean synthetic record into that of a session that read the repository's own tables: the entry and the claim are committed in the
    fake repository, and the record names the table by its digest."""
    repo = session.parent / "repo"
    P = profile_of(dig(legs, "baseline.backend"), dig(legs, "baseline.cell"))
    table_path = repo / REPO_ROUTES_REL
    table = json.loads(table_path.read_text(encoding="utf-8"))
    claim_path = repo / "native" / "qualification" / f"ltx25_distilled_{P['claim_tag']}.json"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    if legs["tables"].get("added_route"):       # a session that added none ran under a repository that carried the entry and the family's claim already
        table["routes"].append(copy.deepcopy(legs["tables"]["added_route"]))
        table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
        claim = copy.deepcopy(legs["tables"]["added_claim"])
        claim["note"] = "COMMITTED"
        claim_path.write_text(json.dumps(claim, indent=2), encoding="utf-8")
    else:
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
    for stage_claim in legs["tables"].get("added_stage_claims") or []:
        stage_file = repo / "native" / "qualification" / "stages" / f"{stage_claim['family'].replace('.', '_')}_{P['claim_tag']}.json"
        stage_file.parent.mkdir(parents=True, exist_ok=True)
        stage_file.write_text(json.dumps({**stage_claim, "receipts": ["outputs/receipts/example.json"], "note": "COMMITTED"}, indent=2), encoding="utf-8")
    if (legs.get("text_route") or {}).get("declared") == "core":
        stage_path = repo / "native" / "qualification" / "stages" / f"text_gemma4_{P['claim_tag']}.json"
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        stage_path.write_text(json.dumps({"schema": "zethus.qualification/1", "family": "text.gemma4", "state": "e2e_verified", "backend": claim["backend"],
                                          "cell": claim["cell"], "receipts": ["outputs/receipts/example.json"], "note": "COMMITTED"}, indent=2), encoding="utf-8")
    digest = sha256_file(table_path)
    legs["tables"] = {"source": "repo", "repo_routes_sha256": digest}
    legs["code"]["routes_sha256_after"] = digest
    legs["health_before"]["native_routes"]["manifest"] = REPO_ROUTES_REL.as_posix()


def self_test() -> int:
    failures = 0
    scratch = REPO / "Temp"
    scratch.mkdir(exist_ok=True)   # AGENTS.md rule 2: scratch lives under the tree's own Temp, never the system temp
    with tempfile.TemporaryDirectory(prefix="linux_cell_check_", dir=scratch) as tmp_name:
        tmp = Path(tmp_name)
        legs, refs, clips, session, repo = synthetic(tmp)
        verdict, _ = judge(legs, session, refs, clips, repo)
        if verdict.failed:
            print("SELF-TEST FAIL: the clean synthetic session does not pass:")
            for c in verdict.failed:
                print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            return 1
        print(f"clean session: PASS ({len(verdict.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_repo_", dir=scratch) as clean_tmp:
            legs_r, refs_r, clips_r, session_r, repo_r = synthetic(Path(clean_tmp))
            repo_mode(legs_r, session_r)
            verdict_r, _ = judge(legs_r, session_r, refs_r, clips_r, repo_r)
            if verdict_r.failed:
                print("SELF-TEST FAIL: the clean synthetic session on the repository's own tables does not pass:")
                for c in verdict_r.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the repository's own tables: PASS ({len(verdict_r.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_desktop_", dir=scratch) as desk_tmp:
            legs_d, refs_d, clips_d, session_d, repo_d = synthetic(Path(desk_tmp))
            desktop = {"pid": 396127, "name": "/snap/obsidian/72/app/obsidian --type=gpu-process --no-sandbox", "used_mib": 39}
            legs_d["card"]["contexts_before"] = [desktop]
            legs_d["card"]["contexts_after"] = [dict(desktop, used_mib=41)]       # the desktop app is on the card before the session, and after it
            verdict_d, _ = judge(legs_d, session_d, refs_d, clips_d, repo_d)
            if verdict_d.failed:
                print("SELF-TEST FAIL: the clean synthetic session beside a desktop app's compute context does not pass:")
                for c in verdict_d.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session beside a desktop app's compute context: PASS ({len(verdict_d.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_contexts_", dir=scratch) as ctx_tmp:
            legs_c, refs_c, clips_c, session_c, repo_c = synthetic(Path(ctx_tmp))
            for j_ in legs_c["jobs"][1:]:      # long-lived CUDA contexts (the core's, the worker's warm encoder's) came up with the first job and sit on the card between the others
                j_["board"]["series"] = [[0.0, 7500], [0.5, 1100], [1.0, 1050], [1.5, 1050], [3.5, 5000], [4.0, 8900]]
            verdict_c, _ = judge(legs_c, session_c, refs_c, clips_c, repo_c)
            if verdict_c.failed:
                print("SELF-TEST FAIL: the clean synthetic session whose later jobs sit above the first one's level (long-lived CUDA contexts) does not pass:")
                for c in verdict_c.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session with long-lived contexts on the card between jobs: PASS ({len(verdict_c.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_core_", dir=scratch) as core_tmp:
            legs_k, refs_k, clips_k, session_k, repo_k = synthetic(Path(core_tmp), "core")
            verdict_k, _ = judge(legs_k, session_k, refs_k, clips_k, repo_k)
            if verdict_k.failed:
                print("SELF-TEST FAIL: the clean synthetic session of a baseline that declares the core's own text stage does not pass:")
                for c in verdict_k.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage (the product's default, the stage claimed): PASS ({len(verdict_k.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_corerepo_", dir=scratch) as corerepo_tmp:
            legs_q, refs_q, clips_q, session_q, repo_q = synthetic(Path(corerepo_tmp), "core")
            repo_mode(legs_q, session_q)
            verdict_q, _ = judge(legs_q, session_q, refs_q, clips_q, repo_q)
            if verdict_q.failed:
                print("SELF-TEST FAIL: the clean synthetic core-text session on the repository's own tables (the stage's committed claim) does not pass:")
                for c in verdict_q.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage on the repository's own tables: PASS ({len(verdict_q.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_corefix_", dir=scratch) as forced_tmp:
            legs_f, refs_f, clips_f, session_f, repo_f = synthetic(Path(forced_tmp), "core", text_env="1", text_state="build_verified")
            verdict_f, _ = judge(legs_f, session_f, refs_f, clips_f, repo_f)
            if verdict_f.failed:
                print("SELF-TEST FAIL: the clean synthetic core-text session that forced the stage on (ZETHUS_GEMMA_CORE=1, the stage not yet claimed) does not pass:")
                for c in verdict_f.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage, forced on before any claim: PASS ({len(verdict_f.checks)} checks)")

        def job(legs_, jid):
            return next(j for j in legs_["jobs"] if j["id"] == jid)

        def mut_dirty(l, r, s):
            l["code"]["tracked_dirty_before"] = [" M native/x.cpp"]

        def mut_commit_moved(l, r, s):
            l["code"]["commit_after"] = "cd" * 20

        def mut_core_dirty(l, r, s):
            l["code"]["core_version"] = "zethus-core 0.1.0 (git abababababab, native sources dirty)"

        def mut_route_extra(l, r, s):
            p = Path(l["tables"]["routes_path"])
            d = json.loads(p.read_text())
            d["routes"][0]["qualification"] = "build_verified"
            p.write_text(json.dumps(d, indent=2) + "\n")

        def mut_request(l, r, s):
            job(l, "c2")["request"]["seed"] = 99

        def mut_legacy(l, r, s):
            job(l, "c1")["final_event"]["result"]["execution_mode"] = "python"

        def mut_encoder_native(l, r, s):
            job(l, "c1")["final_event"]["result"]["component_routes"]["text_encoder"] = "native"

        def mut_below_min(l, r, s):
            job(l, "c3")["final_event"]["result"]["qualification"] = "graph_verified"

        def mut_c1_hit(l, r, s):
            job(l, "c1")["final_event"]["result"]["staging"]["text_cache"]["hit"] = True

        def mut_c2_miss(l, r, s):
            job(l, "c2")["final_event"]["result"]["staging"]["text_cache"]["hit"] = False

        def mut_ref_differs(l, r, s):
            r["long"]["stage2"] = ["ff" * 32]

        def mut_latent_altered(l, r, s):
            p = Path(job(l, "c2")["final_event"]["result"]["latents"]["stage1"]["file"])
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0x7F
            p.write_bytes(bytes(raw))

        def mut_nan(l, r, s):
            p = Path(job(l, "c1")["final_event"]["result"]["latents"]["stage2"]["file"])
            raw = bytearray(p.read_bytes())
            raw[-4:] = struct.pack("<f", float("nan"))
            p.write_bytes(bytes(raw))
            for jid in ("c1", "c2", "c5"):
                info = job(l, jid)["final_event"]["result"]["latents"]["stage2"]
                info["sha256"] = sha256_file(p)

        def mut_peak(l, r, s):
            job(l, "c3")["final_event"]["result"]["vram_dedicated_peak_mb"] = 14000.0

        def mut_cancel_slow(l, r, s):
            job(l, "c4")["final_event"]["cancel_latency_ms"] = 300.0

        def mut_cancel_core_slow(l, r, s):
            lines = (s / "core_stderr.log").read_text().replace("flag_to_returned_ms=58.5", "flag_to_returned_ms=400.0")
            (s / "core_stderr.log").write_text(lines)

        def mut_cancel_clip(l, r, s):
            job(l, "c4")["clip"] = {"path": "x", "bytes": 1, "sha256": "e" * 64}

        def mut_leftover(l, r, s):
            l["leftovers"] = ["4545 python -m uvicorn app.main:app --port 31199"]

        def mut_leak(l, r, s):
            l["card"]["used_after_mib"] = 5000

        def mut_back_to_a_higher_level(l, r, s):
            for j_ in l["jobs"][1:]:           # the card sits at 1,050 MiB between the jobs (long-lived contexts) ...
                j_["board"]["series"] = [[0.0, 7500], [0.5, 1100], [1.0, 1050], [1.5, 1050], [3.5, 5000], [4.0, 8900]]
            job(l, "c5")["board"]["series"] = [[0.0, 7500], [0.5, 2300], [1.0, 2300], [1.5, 2300], [3.5, 5000], [4.0, 8900]]   # ... and the cancelled job left 1,250 MiB of it behind

        def mut_judged_against_itself(l, r, s):
            for j_ in l["jobs"][1:4]:          # the jobs before the cancel carry no board readings, so the level the card sat at is the first job's starting one ...
                j_["board"]["series"] = []
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [0.5, 8009], [1.0, 8009], [1.5, 8009], [3.5, 8009]]   # ... and the card never came back

        def mut_context_left(l, r, s):
            desktop = {"pid": 396127, "name": "obsidian --type=gpu-process", "used_mib": 39}
            l["card"]["contexts_before"] = [desktop]
            l["card"]["contexts_after"] = [desktop, {"pid": 4242, "name": "zethus-core serve", "used_mib": 300}]   # a context that was not there at the start

        def mut_contexts_unrecorded(l, r, s):
            del l["card"]["contexts_after"]

        def mut_two_cores(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            lines.insert(5, lines[0])
            (s / "core_stderr.log").write_text("\n".join(lines) + "\n")

        def mut_error(l, r, s):
            l["errors"] = ["c5 did not end as planned"]

        def mut_no_exit_line(l, r, s):
            text = (s / "core_stderr.log").read_text().splitlines()
            (s / "core_stderr.log").write_text("\n".join(x for x in text if "zethus_job_3 exit" not in x) + "\n")

        def mut_partial_plan(l, r, s):
            l["plan"] = l["plan"][:3]
            l["jobs"] = l["jobs"][:3]

        def mut_shared(l, r, s):
            job(l, "c1")["vram_events"]["shared_process_max_mb"] = 900.0

        def mut_text_differs(l, r, s):
            job(l, "c5")["final_event"]["result"]["staging"]["text_hidden_states"]["sha256"] = "22" * 32

        def mut_clip_differs(l, r, s):
            job(l, "c5")["clip"] = {**job(l, "c5")["clip"], "sha256": "33" * 32}

        def mut_host_paged(l, r, s):
            l["host_memory_use"]["forbidden_found"] = ["native/backends/cuda/src/x.cu:12: cudaMallocManaged"]

        def mut_host_mapped(l, r, s):
            l["host_memory_use"]["host_allocation_sites"][0]["flags"] = "cudaHostAllocMapped"

        def mut_host_second(l, r, s):
            l["host_memory_use"]["host_allocation_sites"].append({"file": "native/backends/cuda/src/x.cpp", "line": 9, "flags": "cudaHostAllocDefault"})

        def mut_cache_not_emptied(l, r, s):
            l["text_cache"].pop("purged")

        def mut_cache_extra(l, r, s):
            l["text_cache"]["keys_after"] = ["k1", "stranger"]

        def mut_clip_undecodable(l, r, s):
            job(l, "c2")["clip"]["probe"]["decode_exit"] = 1
            job(l, "c2")["clip"]["probe"]["decode_stderr"] = "moov atom not found"

        def mut_clip_frames(l, r, s):
            job(l, "c3")["clip"]["probe"]["streams"][0]["nb_frames"] = "60"

        def mut_clip_no_audio(l, r, s):
            job(l, "c1")["clip"]["probe"]["streams"] = job(l, "c1")["clip"]["probe"]["streams"][:1]

        def mut_card_not_back(l, r, s):
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [0.5, 8009], [1.0, 8009], [1.5, 8009], [3.5, 8009]]

        def mut_back_too_late(l, r, s):
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [1.0, 8009], [3.5, 8009], [4.0, 181]]

        def mut_timeout(l, r, s):
            l["lease"]["timed_out"] = True

        def mut_untracked(l, r, s):
            l["code"]["untracked_before"] = ["native/tools/gateway_session/new_tool.py"]

        def mut_session_leak(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            extra = [f"[core] control session {n} opened (peer process 4343)" for n in range(50, 56)]
            (s / "core_stderr.log").write_text("\n".join(lines[:5] + extra + lines[5:]) + "\n")

        def mut_refused(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            lines.insert(6, "[core] control connection refused: 8 sessions are already open")
            (s / "core_stderr.log").write_text("\n".join(lines) + "\n")

        def mut_core_not_seen(l, r, s):
            job(l, "c3")["health_after"]["native_core"]["connected"] = False

        def mut_wrong_card(l, r, s):
            l["health_before"]["hardware"]["backend"] = "rocm"

        def mut_worker_under_core_env(l, r, s):
            l["text_route"]["env_gemma_core"] = "1"      # a worker baseline whose stack had the opt-in on: its hybrid receipts would be a different route's

        mutants = [
            ("a dirty tracked tree before the session", mut_dirty, "tracked tree"), ("the commit moved during the session", mut_commit_moved, "tracked tree"),
            ("a core that says its sources were dirty", mut_core_dirty, "clean sources"), ("a route table that differs from the repository's beyond the entry", mut_route_extra, "plus the one entry"),
            ("a job that is not the frozen request", mut_request, "frozen"), ("a job that ran on the legacy route", mut_legacy, "ran on the zethus core"),
            ("a native text encoder", mut_encoder_native, "text encoder in the worker"), ("a stamp below the minimum", mut_below_min, "stamped at or above"),
            ("a cold first job that hit the cache", mut_c1_hit, "text-cache miss"), ("a second job that missed the cache", mut_c2_miss, "text-cache hit"),
            ("latents that are not the reference's", mut_ref_differs, "reference's bytes"), ("a latent file altered after the record", mut_latent_altered, "on disk, the digest"),
            ("a latent with a NaN in it", mut_nan, "on disk, the digest"), ("a peak above the cap", mut_peak, "under the cap"),
            ("a cancel the gateway reports too slow", mut_cancel_slow, "gateway's own cancel figure"), ("a cancel the core reports too slow", mut_cancel_core_slow, "core's own figure"),
            ("a cancelled job that produced a clip", mut_cancel_clip, "ended cancelled, no clip"), ("a process left running", mut_leftover, "nothing of the session is left"),
            ("a card that did not give its memory back", mut_leak, "back within 300 MiB"), ("a core that restarted", mut_two_cores, "one core process"),
            ("a cancel that gave its memory back only to a level above where the card sat between jobs", mut_back_to_a_higher_level, "given the cancelled job's memory back"),
            ("a cancel held to its own readings: the jobs before it carry none and the card never came back", mut_judged_against_itself, "given the cancelled job's memory back"),
            ("a compute context the session left on the card", mut_context_left, "back within 300 MiB"),
            ("a record without the card's contexts after the session", mut_contexts_unrecorded, "back within 300 MiB"),
            ("a recorded error", mut_error, "names no error"), ("a job with no exit line in the core's log", mut_no_exit_line, "exit line of the expected kind"),
            ("a partial plan", mut_partial_plan, "whole plan"),
            ("a shared-memory reading above zero", mut_shared, "violation event"), ("a different staged text in the last job", mut_text_differs, "same text bytes"),
            ("a different clip after the cancel", mut_clip_differs, "byte-identical"), ("a plugin that calls managed allocation", mut_host_paged, "no managed-memory"),
            ("a staging ring mapped into the device's address space", mut_host_mapped, "one host allocation"), ("a second host allocation site", mut_host_second, "one host allocation"),
            ("a session that did not empty the text cache", mut_cache_not_emptied, "empty text cache"), ("an entry in the cache the plan did not make", mut_cache_extra, "empty text cache"),
            ("a clip file that does not decode", mut_clip_undecodable, "decodes without an error"),
            ("a clip whose container holds other than the baseline's frames", mut_clip_frames, "decodes without an error"),
            ("a clip with no audio stream", mut_clip_no_audio, "decodes without an error"),
            ("a card that never gave the cancelled job's memory back", mut_card_not_back, "given the cancelled job's memory back"),
            ("a card that gave it back only after the next job began to load", mut_back_too_late, "given the cancelled job's memory back"),
            ("a session that timed out", mut_timeout, "exited 0 without a timeout"), ("an untracked source file in the tree", mut_untracked, "no untracked file"),
            ("a core that held nine control sessions at once", mut_session_leak, "never held more than 4"), ("a refused control connection", mut_refused, "refused none"),
            ("a gateway that lost the core after a job", mut_core_not_seen, "saw a connected core"), ("a worker that reports an AMD card", mut_wrong_card, "derives from its report"),
            ("a worker baseline whose stack ran with ZETHUS_GEMMA_CORE=1", mut_worker_under_core_env, "worker's text pre-stage (ZETHUS_GEMMA_CORE"),
        ]
        # The same faults, on a record of a session that read the repository's own tables (the permanent state of a promotion).
        def edit_table(l, s, edit, keep_digest=True):
            path = s.parent / "repo" / REPO_ROUTES_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(next(r for r in doc["routes"] if r["capability_cell"] == "linux+sm120+single"), doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            if keep_digest:   # as if the session had run under the edited table; the digest of an edit made later is left stale
                l["tables"]["repo_routes_sha256"] = l["code"]["routes_sha256_after"] = sha256_file(path)

        def edit_claim(s, edit):
            path = s.parent / "repo" / REPO_CLAIM_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        def mut_repo_ceiling_raised(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("max_stage2_tokens", 9000))

        def mut_repo_ceiling_gone(l, r, s):
            edit_table(l, s, lambda e, d: e.pop("max_stage2_tokens"))

        def mut_repo_entry_gone(l, r, s):
            edit_table(l, s, lambda e, d: d["routes"].remove(e))

        def mut_repo_entry_low(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("qualification", "build_verified"))

        def mut_repo_table_edited_later(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("reason", "edited after the session"), keep_digest=False)

        def mut_repo_claim_low(l, r, s):
            edit_claim(s, lambda d: d.__setitem__("state", "build_verified"))

        def mut_repo_claim_other_cell(l, r, s):
            edit_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

        def mut_repo_claim_gone(l, r, s):
            (s.parent / "repo" / REPO_CLAIM_REL).unlink()

        repo_mutants = [
            ("a repository entry whose ceiling is above the baseline's", mut_repo_ceiling_raised, "stage-2 ceiling"),
            ("a repository entry with no ceiling", mut_repo_ceiling_gone, "stage-2 ceiling"),
            ("a repository table with no entry for the cell", mut_repo_entry_gone, "carries this family's entry"),
            ("a repository entry stamped below the minimum", mut_repo_entry_low, "carries this family's entry"),
            ("a repository table edited after the session ran", mut_repo_table_edited_later, "still the file the session ran under"),
            ("a repository claim below the minimum", mut_repo_claim_low, "carries this family's claim"),
            ("a repository claim for another cell", mut_repo_claim_other_cell, "carries this family's claim"),
            ("no repository claim file", mut_repo_claim_gone, "carries this family's claim"),
        ]
        # The faults of a session of a baseline that declares the core's own text stage: each way the record would not prove that the text was the core's.
        def edit_core_log(s, edit):
            path = s / "core_stderr.log"
            path.write_text("\n".join(edit(line) for line in path.read_text().splitlines()) + "\n")

        def res_of(l, jid):
            return job(l, jid)["final_event"]["result"]

        def mut_core_mode_hybrid(l, r, s):
            res_of(l, "c1")["execution_mode"] = "hybrid"

        def mut_core_encoder_in_worker(l, r, s):
            res_of(l, "c1")["component_routes"]["text_encoder"] = "python_compatibility"

        def mut_core_component_left(l, r, s):
            res_of(l, "c3")["hybrid_components"] = ["text_encoder"]

        def mut_core_source_staged(l, r, s):
            res_of(l, "c1")["staged_text"]["source"] = "staged_file"

        def mut_core_cache_used(l, r, s):
            res_of(l, "c2")["staging"]["text_cache"] = {"hit": True, "key": "k1"}

        def mut_core_gateway_ids(l, r, s):
            res_of(l, "c5")["staging"]["token_ids_sha256"] = "77" * 32

        def mut_core_receipt_ids(l, r, s):
            res_of(l, "c5")["staged_text"]["token_ids_sha256"] = "88" * 32

        def mut_core_log_ids(l, r, s):
            edit_core_log(s, lambda line: line.replace("5a" * 32, "99" * 32) if "zethus_job_2 core_text" in line else line)

        def mut_core_reference_ids(l, r, s):
            r["long"]["ids_sha256"] = "66" * 32

        def mut_core_reference_without_ids(l, r, s):
            r["short"]["ids_sha256"], r["short"]["ids_count"] = None, None

        def mut_core_no_text_line(l, r, s):
            path = s / "core_stderr.log"
            path.write_text("\n".join(x for x in path.read_text().splitlines() if "zethus_job_1 core_text" not in x) + "\n")

        def mut_core_token_count(l, r, s):
            res_of(l, "c1")["staging"]["tokens"] = 31

        def mut_core_stub_encode(l, r, s):
            res_of(l, "c1")["staged_text"].update({"encoder_ms": 12.0, "encoder_load_ms": 1.0, "encoder_run_ms": 1.0})

        def mut_core_phase_is_not_the_stage(l, r, s):
            res_of(l, "c1")["phase_ms"]["core_text"] = 300.0

        def mut_core_prestage_without_the_stage(l, r, s):
            res_of(l, "c1")["timing"]["prestage_ms"] = 2770.0

        def mut_core_wall_too_short(l, r, s):
            job(l, "c1")["wall_s"] = 30.0          # the pipeline's own clock says 36 s, and the stage came before it

        def mut_core_worker_encoded(l, r, s):
            res_of(l, "c1")["prestage_breakdown"]["phases_ms"]["encode_ms"] = 9000.0

        def mut_core_cache_entry_made(l, r, s):
            l["text_cache"]["keys_after"] = ["k1"]

        def mut_core_cache_not_emptied(l, r, s):
            l["text_cache"].pop("purged")

        def mut_core_env_off(l, r, s):
            l["text_route"]["env_gemma_core"] = "0"

        def mut_core_declared_worker(l, r, s):
            l["text_route"]["declared"] = "worker"

        def mut_core_route_unrecorded(l, r, s):
            del l["text_route"]

        def mut_core_env_other(l, r, s):
            l["text_route"]["env_gemma_core"] = "0"

        def mut_core_claim_below(l, r, s):
            edit_core_log(s, lambda line: line.replace('"text.gemma4": "e2e_verified"', '"text.gemma4": "build_verified"'))

        def mut_core_claim_unsaid(l, r, s):
            edit_core_log(s, lambda line: line.replace(', "text.gemma4": "e2e_verified"', ""))

        def mut_core_latents_differ(l, r, s):
            r["short"]["stage1"] = ["ee" * 32]

        core_mutants = [
            ("a completion that says hybrid under a core-text baseline", mut_core_mode_hybrid, "ran on the zethus core, native"),
            ("a text encoder still in the worker", mut_core_encoder_in_worker, "text encoder on the core as well"),
            ("a component the route left in the worker", mut_core_component_left, "text encoder on the core as well"),
            ("a text that came from a staged file", mut_core_source_staged, "text came from the core's own encoder"),
            ("a text-cache block on the core's route", mut_core_cache_used, "text came from the core's own encoder"),
            ("a gateway that sent other ids than the core received", mut_core_gateway_ids, "one prompt"),
            ("a core receipt that names other ids", mut_core_receipt_ids, "one prompt"),
            ("a core log line that names other ids", mut_core_log_ids, "one prompt"),
            ("a direct-drive reference conditioned on other ids", mut_core_reference_ids, "one prompt"),
            ("a reference that does not say its ids", mut_core_reference_without_ids, "one prompt"),
            ("a job with no core_text line in the core's log", mut_core_no_text_line, "states are finite, and the rows"),
            ("a token count the gateway and the core disagree on", mut_core_token_count, "states are finite, and the rows"),
            ("a text stage the stopwatch did not see (12 ms)", mut_core_stub_encode, "stopwatch saw an encode"),
            ("a core_text phase that is not the stage's own time", mut_core_phase_is_not_the_stage, "receipt's phases hold the stage"),
            ("a prestage that leaves the stage out", mut_core_prestage_without_the_stage, "receipt's phases hold the stage"),
            ("a job whose wall is shorter than its pipeline and the stage before it", mut_core_wall_too_short, "receipt's phases hold the stage"),
            ("an encode the worker's pre-stage made", mut_core_worker_encoded, "tokenised the prompt itself"),
            ("an entry the route left in the text cache", mut_core_cache_entry_made, "left it empty"),
            ("a session that did not empty the text cache first", mut_core_cache_not_emptied, "left it empty"),
            ("a stack that ran without ZETHUS_GEMMA_CORE=1", mut_core_env_off, "declared text route"),
            ("a record that declares the worker's route under a core baseline", mut_core_declared_worker, "declared text route"),
            ("a record that names no text route", mut_core_route_unrecorded, "declared text route"),
            ("a stack that ran with ZETHUS_GEMMA_CORE=0 under a core baseline", mut_core_env_other, "declared text route"),
            ("a core whose claim for the text stage is below the minimum, the stage left to the default", mut_core_claim_below, "claim for its text stage"),
            ("a core whose ready line says nothing of the text stage, the stage left to the default", mut_core_claim_unsaid, "claim for its text stage"),
            ("latents that are not the core-text reference's", mut_core_latents_differ, "reference's bytes"),
        ]
        for name, mutate, needle in core_mutants:
            with tempfile.TemporaryDirectory(prefix="linux_cell_coremut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), "core")
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")

        def edit_stage_claim(s, edit):
            path = s.parent / "repo" / REPO_STAGE_CLAIM_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        def mut_stage_claim_low(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("state", "build_verified"))

        def mut_stage_claim_other_cell(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

        def mut_stage_claim_other_backend(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("backend", "hip"))

        def mut_stage_claim_no_receipt(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("receipts", []))

        def mut_stage_claim_gone(l, r, s):
            (s.parent / "repo" / REPO_STAGE_CLAIM_REL).unlink()

        stage_mutants = [
            ("a repository stage claim below the minimum", mut_stage_claim_low, "text stage claim"),
            ("a repository stage claim for another cell", mut_stage_claim_other_cell, "text stage claim"),
            ("a repository stage claim for another backend", mut_stage_claim_other_backend, "text stage claim"),
            ("a repository stage claim that cites no receipt", mut_stage_claim_no_receipt, "text stage claim"),
            ("no repository stage claim file", mut_stage_claim_gone, "text stage claim"),
        ]
        for name, mutate, needle in stage_mutants:
            with tempfile.TemporaryDirectory(prefix="linux_cell_stagemut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), "core")
                repo_mode(legs2, session2)
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")

        for name, mutate, needle, on_repo_tables in [(*m, False) for m in mutants] + [(*m, True) for m in repo_mutants]:
            with tempfile.TemporaryDirectory(prefix="linux_cell_mut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp))
                if on_repo_tables:
                    repo_mode(legs2, session2)
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")

        # ---- image to video and the numerics: the clean sessions, then each way the record would not prove what it claims
        extra_faults = 0
        real_decode = decode_rgb

        def fake_decode(path, frame=None):
            return FAKE_PIXELS.get((str(path), frame))

        def check_clean(label: str, build) -> bool:
            with tempfile.TemporaryDirectory(prefix="linux_cell_pic_", dir=scratch) as clean_dir:
                legs_x, refs_x, clips_x, session_x, repo_x = build(Path(clean_dir))
                verdict_x, _ = judge(legs_x, session_x, refs_x, clips_x, repo_x)
                if verdict_x.failed:
                    print(f"SELF-TEST FAIL: the clean synthetic session {label} does not pass:")
                    for c in verdict_x.failed:
                        print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                    return False
                print(f"clean session {label}: PASS ({len(verdict_x.checks)} checks)")
                return True

        def picture_repo(d):
            legs_x, refs_x, clips_x, session_x, repo_x = synthetic(d, pictures=True)
            repo_mode(legs_x, session_x)
            return legs_x, refs_x, clips_x, session_x, repo_x

        def adapters_repo(d):
            legs_x, refs_x, clips_x, session_x, repo_x = synthetic(d, adapters=True)
            repo_mode(legs_x, session_x)
            return legs_x, refs_x, clips_x, session_x, repo_x

        globals()["decode_rgb"] = fake_decode
        try:
            if not (check_clean("of image to video (the route and the family's claim committed, the two stage claims the session's own)", lambda d: synthetic(d, pictures=True))
                    and check_clean("of image to video on the repository's own tables (the stage claims committed)", picture_repo)
                    and check_clean("of the core's text stage under a baseline that names its numerics (w8a8)", lambda d: synthetic(d, "core", numerics="w8a8"))
                    and check_clean("of the worker's text stage under a baseline that names its numerics (w8a16)", lambda d: synthetic(d, numerics="w8a16"))
                    and check_clean("of the adapters baseline (version 5: the adapter-less jobs, a control, adapter jobs, a cancel, the ceiling)", lambda d: synthetic(d, adapters=True))
                    and check_clean("of the adapters baseline on the repository's own tables (the entry takes adapters)", adapters_repo)):
                return 1

            def pic_job_res(l, jid):
                return job(l, jid)["final_event"]["result"]

            def edit_picture_cache_file(s, role, edit):
                path = s.parent / "repo" / "Temp" / "ipc_text_cache" / "ltx25_distilled" / ("a1" * 8 if role == "first" else "b2" * 8) / f"{role}_frame_latent.safetensors"
                path.write_bytes(edit(path.read_bytes()))

            def mut_pic_sent_other(l, r, s):
                job(l, "c1")["pictures"]["first"]["sha256"] = "00" * 32

            def mut_pic_sent_extra(l, r, s):
                job(l, "c1")["pictures"]["last"] = dict(job(l, "c3")["pictures"]["last"])

            def mut_pic_sent_none(l, r, s):
                del job(l, "c3")["pictures"]

            def mut_pic_file_altered(l, r, s):
                (s.parent / "repo" / "tools" / "baselines" / "pictures" / "i2v_bicycle_first_832x512.jpg").write_bytes(b"not the picture")

            def mut_pic_held_at_one(l, r, s):
                pic_job_res(l, "c1")["conditioning"]["first_frame"]["held_at_latent_frame"] = 1

            def mut_pic_held_half(l, r, s):
                pic_job_res(l, "c1")["conditioning"]["first_frame"]["strength"] = 0.5

            def mut_pic_nothing_held(l, r, s):
                del pic_job_res(l, "c2")["conditioning"]

            def mut_pic_guided_elsewhere(l, r, s):
                pic_job_res(l, "c3")["conditioning"]["last_frame"]["guided_at_pixel_frame"] = 63

            def mut_pic_guided_half(l, r, s):
                pic_job_res(l, "c6")["conditioning"]["last_frame"]["strength"] = 0.25

            def mut_pic_stage_other_picture(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["picture_sha256"] = "00" * 32

            def mut_pic_stage_sizes(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["stage_sizes"]["stage_1"] = [832, 512]

            def mut_pic_stage_served_size(l, r, s):
                pic_job_res(l, "c3")["last_frame_stage"]["served_size"] = [832, 480]

            def mut_pic_stage_no_vae(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["video_vae"] = ""

            def mut_pic_key_moves(l, r, s):
                pic_job_res(l, "c2")["first_frame_stage"]["cache"]["key"] = "c3" * 8

            def mut_pic_key_shared(l, r, s):
                pic_job_res(l, "c3")["last_frame_stage"]["cache"]["key"] = "a1" * 8

            def mut_pic_first_use_hit(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["cache"]["hit"] = True

            def mut_pic_first_use_no_encode(l, r, s):
                pic_job_res(l, "c3")["last_frame_stage"]["encode_ms"] = {"stage_1": 3.0, "stage_2": 2.0}

            def mut_pic_second_use_miss(l, r, s):
                pic_job_res(l, "c2")["first_frame_stage"]["cache"]["hit"] = False

            def mut_pic_hit_with_encode(l, r, s):
                pic_job_res(l, "c5")["first_frame_stage"]["encode_ms"] = {"stage_1": 900.0, "stage_2": 40.0}

            def mut_pic_cache_digest(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["sha256"] = "00" * 32

            def mut_pic_cache_file_changed(l, r, s):
                edit_picture_cache_file(s, "last", lambda raw: raw + b"\0\0\0\0")

            def mut_pic_cache_file_gone(l, r, s):
                (s.parent / "repo" / "Temp" / "ipc_text_cache" / "ltx25_distilled" / ("a1" * 8) / "first_frame_latent.safetensors").unlink()

            def mut_pic_shapes_say(l, r, s):
                pic_job_res(l, "c1")["first_frame_stage"]["shapes"]["stage_2"] = [1, 2, 1, 16, 27]

            def mut_pic_reference_other_latents(l, r, s):
                r["first"]["first_latent_sha256"] = "00" * 32

            def mut_pic_reference_held_elsewhere(l, r, s):
                r["first"]["first_held"] = [1, 1.0]

            def mut_pic_reference_guided_elsewhere(l, r, s):
                r["last"]["last_guided"] = [63, 1.0]

            def mut_pic_reference_extra_picture(l, r, s):
                r["first"]["last_latent_sha256"] = "11" * 32

            def mut_pic_reference_no_picture(l, r, s):
                r["first_last"]["first_latent_sha256"] = None

            def mut_pic_frame_not_held(l, r, s):
                # frame 0 of the first workload's stage-2 latent is not the staged picture: the file is rewritten and every digest that names it follows
                info = pic_job_res(l, "c1")["latents"]["stage2"]
                path = Path(info["file"])
                raw = bytearray(path.read_bytes())
                (header_len,) = struct.unpack("<Q", bytes(raw[:8]))
                origin = 8 + header_len
                value = struct.unpack("<f", bytes(raw[origin:origin + 4]))[0]
                raw[origin:origin + 4] = struct.pack("<f", value + 1.0)
                path.write_bytes(bytes(raw))
                digest = sha256_file(path)
                for jid in ("c1", "c2", "c5"):
                    pic_job_res(l, jid)["latents"]["stage2"]["sha256"] = digest
                r["first"]["stage2"] = [digest]

            def mut_pic_psnr_low(l, r, s):
                FAKE_PIXELS[(job(l, "c1")["clip"]["path"], 0)] = fake_pixels("an unrelated frame")

            def mut_pic_psnr_last_low(l, r, s):
                FAKE_PIXELS[(job(l, "c6")["clip"]["path"], 64)] = fake_pixels("an unrelated last frame")

            def mut_pic_swapped(l, r, s):
                clip_path = job(l, "c3")["clip"]["path"]
                FAKE_PIXELS[(clip_path, 0)] = fake_pixels("tools/baselines/pictures/i2v_bicycle_last_832x512.jpg", 0x03)

            def mut_pic_extra_entry(l, r, s):
                l["picture_cache"]["entries_after"].append({"key": "ee" * 8, "files": {}})

            def mut_pic_entry_missing(l, r, s):
                l["picture_cache"]["entries_after"].pop()

            def mut_pic_entries_unrecorded(l, r, s):
                del l["picture_cache"]

            def mut_pic_stage_where_none_sent(l, r, s):
                pic_job_res(l, "c1")["last_frame_stage"] = copy.deepcopy(pic_job_res(l, "c3")["last_frame_stage"])

            def mut_pic_held_where_none_sent(l, r, s):
                pic_job_res(l, "c6")["conditioning"]["first_frame"] = {"held_at_latent_frame": 0, "strength": 1.0}

            def mut_pic_stage_claim_gone(l, r, s):
                (s / "qualifications" / "stages" / "ltx_last_frame_cuda.json").unlink()

            def mut_pic_stage_claim_low(l, r, s):
                path = s / "qualifications" / "stages" / "ltx_first_frame_cuda.json"
                doc = json.loads(path.read_text())
                doc["state"] = "build_verified"
                path.write_text(json.dumps(doc, indent=2))

            def mut_pic_stage_claim_not_added(l, r, s):
                l["tables"]["added_stage_claims"] = l["tables"]["added_stage_claims"][1:]

            def mut_pic_ready_unsaid(l, r, s):
                edit_core_log(s, lambda line: line.replace(', "ltx.first_frame": "e2e_verified"', ""))

            def mut_pic_ready_below(l, r, s):
                edit_core_log(s, lambda line: line.replace('"ltx.last_frame": "e2e_verified"', '"ltx.last_frame": "build_verified"'))

            def mut_pic_env_forced(l, r, s):
                l["stack_env"]["ZETHUS_FIRST_FRAME_CORE"] = "1"

            def mut_pic_env_off(l, r, s):
                l["stack_env"]["ZETHUS_LAST_FRAME_CORE"] = "0"

            def mut_pic_env_unrecorded(l, r, s):
                del l["stack_env"]

            def mut_pic_route_entry_gone(l, r, s):
                path = s.parent / "repo" / REPO_ROUTES_REL
                doc = json.loads(path.read_text())
                doc["routes"] = [e for e in doc["routes"] if e.get("capability_cell") != "linux+sm120+single"]
                path.write_text(json.dumps(doc, indent=2))
                l["tables"]["repo_routes_sha256"] = l["code"]["routes_sha256_after"] = sha256_file(path)

            def mut_num_rows_none(l, r, s):
                pic_job_res(l, "c1")["ltx_layers"] = {"int8_rows": 0, "decoded": 8400}

            def mut_num_layers_unsaid(l, r, s):
                del pic_job_res(l, "c3")["ltx_layers"]

            def mut_num_env_linear(l, r, s):
                l["stack_env"]["ZETHUS_LTX_LINEAR"] = "w8a16"

            def mut_num_env_attention(l, r, s):
                l["stack_env"]["ZETHUS_LTX_ATTENTION"] = "dense"

            def mut_num_env_unrecorded(l, r, s):
                del l["stack_env"]

            def mut_num_ref_decoded(l, r, s):
                r["first"]["layers"] = [[0, 8400], [0, 8400]]

            def mut_num_ref_dirty(l, r, s):
                r["first"]["tree_dirty"] = True

            def mut_num_ref_one_run(l, r, s):
                r["first"]["layers"] = [[7000, 1400]]

            def mut_num_ref_unsaid(l, r, s):
                r["first"]["layers"] = []

            picture_mutants = [
                ("a job that sent another picture than the baseline's", mut_pic_sent_other, "pictures the job sent"),
                ("a job that sent a last picture it did not declare", mut_pic_sent_extra, "pictures the job sent"),
                ("a job that records no picture it declared", mut_pic_sent_none, "pictures the job sent"),
                ("a repository picture that is not the declared file", mut_pic_file_altered, "repository's file is the one the baseline declares"),
                ("a first frame held at latent frame 1", mut_pic_held_at_one, "held the clip's first frame at latent frame 0"),
                ("a first frame held at half strength", mut_pic_held_half, "held the clip's first frame at latent frame 0"),
                ("a job that records no conditioning", mut_pic_nothing_held, "held the clip's first frame at latent frame 0"),
                ("a last frame guided at pixel frame 63", mut_pic_guided_elsewhere, "guided the clip with the last picture"),
                ("a last frame guided at quarter strength", mut_pic_guided_half, "guided the clip with the last picture"),
                ("a stage that staged another picture's bytes", mut_pic_stage_other_picture, "staged the picture that was sent"),
                ("a stage with the wrong stage-1 size", mut_pic_stage_sizes, "staged the picture that was sent"),
                ("a stage that served the picture at 832x480", mut_pic_stage_served_size, "staged the picture that was sent"),
                ("a stage that names no encoder weights", mut_pic_stage_no_vae, "staged the picture that was sent"),
                ("a first picture whose key changes between jobs", mut_pic_key_moves, "same key"),
                ("a last picture under the first picture's key", mut_pic_key_shared, "same key"),
                ("a first use that was a cache hit", mut_pic_first_use_hit, "first use is a cache miss"),
                ("a first use with no encode the stopwatch saw", mut_pic_first_use_no_encode, "first use is a cache miss"),
                ("a second use that missed the cache", mut_pic_second_use_miss, "is a cache hit on the entry its first use made"),
                ("a cache hit that also encoded", mut_pic_hit_with_encode, "is a cache hit on the entry its first use made"),
                ("a staged digest that is not the cache entry's", mut_pic_cache_digest, "file the cache kept under that key"),
                ("a cache entry rewritten after the session", mut_pic_cache_file_changed, "file the cache kept under that key"),
                ("a cache entry's file that is gone", mut_pic_cache_file_gone, "file the cache kept under that key"),
                ("staged shapes that are not the stage's", mut_pic_shapes_say, "latents are float32"),
                ("a direct drive given other first-frame latents", mut_pic_reference_other_latents, "was given these latents"),
                ("a direct drive that held the first frame at latent frame 1", mut_pic_reference_held_elsewhere, "was given these latents"),
                ("a direct drive that guided the last frame at pixel frame 63", mut_pic_reference_guided_elsewhere, "was given these latents"),
                ("a direct drive given a last picture the job had none of", mut_pic_reference_extra_picture, "was given no last picture"),
                ("a direct drive given no first picture where the job had one", mut_pic_reference_no_picture, "was given these latents"),
                ("a stage-2 latent whose frame 0 is not the staged first frame", mut_pic_frame_not_held, "frame 0 of each stage's output latent"),
                ("a clip whose first frame is not the picture", mut_pic_psnr_low, "inside the baseline's bar"),
                ("a clip whose last frame is not the picture", mut_pic_psnr_last_low, "inside the baseline's bar"),
                ("a clip whose first frame is the last picture (the pictures swapped)", mut_pic_swapped, "nearer the first picture"),
                ("an entry in the picture cache no job used", mut_pic_extra_entry, "holds exactly the entries the jobs used"),
                ("an entry a job used that the cache does not hold", mut_pic_entry_missing, "holds exactly the entries the jobs used"),
                ("a record that does not say what the cache held", mut_pic_entries_unrecorded, "names the picture cache's entries"),
                ("a last-frame stage on a job that sent no last picture", mut_pic_stage_where_none_sent, "no last picture was sent"),
                ("a held first frame on a job that sent no first picture", mut_pic_held_where_none_sent, "no first picture was sent"),
                ("a session whose last-frame stage claim file is gone", mut_pic_stage_claim_gone, "stage claim the core was given"),
                ("a session whose first-frame stage claim is below the minimum", mut_pic_stage_claim_low, "stage claim the core was given"),
                ("a session that says it added only one of the two stage claims", mut_pic_stage_claim_not_added, "stage claim the core was given"),
                ("a core whose ready line says nothing of ltx.first_frame", mut_pic_ready_unsaid, "ltx.first_frame stage is at or above"),
                ("a core whose ltx.last_frame claim is below the minimum", mut_pic_ready_below, "ltx.last_frame stage is at or above"),
                ("a stack that forced the first-frame stage on", mut_pic_env_forced, "named neither picture stage"),
                ("a stack that forced the last-frame stage off", mut_pic_env_off, "named neither picture stage"),
                ("a record that does not say the stack's environment", mut_pic_env_unrecorded, "named neither picture stage"),
                ("a repository with no route entry for the cell", mut_pic_route_entry_gone, "entry the session ran under"),
                ("a job whose linears were not held as int8 rows", mut_num_rows_none, "held the transformer's linears as int8 rows"),
                ("a job that does not say how its linears were held", mut_num_layers_unsaid, "held the transformer's linears as int8 rows"),
                ("a stack that forced the linears' form (ZETHUS_LTX_LINEAR=w8a16)", mut_num_env_linear, "named neither the linears' form"),
                ("a stack that forced the attention (ZETHUS_LTX_ATTENTION)", mut_num_env_attention, "named neither the linears' form"),
                ("a record that does not say the stack's environment (numerics)", mut_num_env_unrecorded, "named neither the linears' form"),
                ("a direct drive whose runs held decoded linears", mut_num_ref_decoded, "every run of the direct drive held the linears that way"),
                ("a direct drive from a dirty tree", mut_num_ref_dirty, "every run of the direct drive held the linears that way"),
                ("a direct drive whose log counts fewer runs than it made", mut_num_ref_one_run, "every run of the direct drive held the linears that way"),
                ("a direct drive whose log does not say how it held the linears", mut_num_ref_unsaid, "every run of the direct drive held the linears that way"),
            ]
            for name, mutate, needle in picture_mutants:
                with tempfile.TemporaryDirectory(prefix="linux_cell_picmut_", dir=scratch) as mut_tmp:
                    legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), pictures=True)
                    mutate(legs2, refs2, session2)
                    verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                    hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                    extra_faults += 1
                    if not verdict2.failed or not hit:
                        failures += 1
                        print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                    else:
                        print(f"  caught: {name}")

            def edit_picture_stage_claim(s, name, edit):
                path = s.parent / "repo" / "native" / "qualification" / "stages" / f"{name}_cuda.json"
                doc = json.loads(path.read_text(encoding="utf-8"))
                edit(doc)
                path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

            def mut_pic_repo_claim_low(l, r, s):
                edit_picture_stage_claim(s, "ltx_first_frame", lambda d: d.__setitem__("state", "build_verified"))

            def mut_pic_repo_claim_other_cell(l, r, s):
                edit_picture_stage_claim(s, "ltx_last_frame", lambda d: d.__setitem__("cell", "windows+gfx1100"))

            def mut_pic_repo_claim_no_receipts(l, r, s):
                edit_picture_stage_claim(s, "ltx_first_frame", lambda d: d.__setitem__("receipts", []))

            def mut_pic_repo_claim_gone(l, r, s):
                (s.parent / "repo" / "native" / "qualification" / "stages" / "ltx_last_frame_cuda.json").unlink()

            picture_repo_mutants = [
                ("a repository first-frame stage claim below the minimum", mut_pic_repo_claim_low, "carries the core's ltx.first_frame stage claim"),
                ("a repository last-frame stage claim for another cell", mut_pic_repo_claim_other_cell, "carries the core's ltx.last_frame stage claim"),
                ("a repository first-frame stage claim that cites no receipt", mut_pic_repo_claim_no_receipts, "carries the core's ltx.first_frame stage claim"),
                ("no repository last-frame stage claim file", mut_pic_repo_claim_gone, "carries the core's ltx.last_frame stage claim"),
            ]
            for name, mutate, needle in picture_repo_mutants:
                with tempfile.TemporaryDirectory(prefix="linux_cell_picrepomut_", dir=scratch) as mut_tmp:
                    legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), pictures=True)
                    repo_mode(legs2, session2)
                    mutate(legs2, refs2, session2)
                    verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                    hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                    extra_faults += 1
                    if not verdict2.failed or not hit:
                        failures += 1
                        print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                    else:
                        print(f"  caught: {name}")

            def mut_text_num_rows(l, r, s):
                res_of(l, "c1")["ltx_layers"] = {"int8_rows": 0, "decoded": 8400}

            def mut_text_num_env(l, r, s):
                l["stack_env"]["ZETHUS_LTX_LINEAR"] = "w8a8"

            def mut_text_num_ref(l, r, s):
                r["long"]["tree_dirty"] = True

            def mut_w16_rows(l, r, s):
                job(l, "c3")["final_event"]["result"]["ltx_layers"] = {"int8_rows": 7000, "decoded": 1400}

            def mut_w16_ref_rows(l, r, s):
                r["short"]["layers"] = [[7000, 1400], [7000, 1400]]

            numerics_mutants = [
                ("a core-text job whose linears were decoded under a w8a8 baseline", {"text_route": "core", "numerics": "w8a8"}, mut_text_num_rows, "held the transformer's linears as int8 rows"),
                ("a core-text stack that named the linears' form under a w8a8 baseline", {"text_route": "core", "numerics": "w8a8"}, mut_text_num_env, "named neither the linears' form"),
                ("a core-text reference from a dirty tree under a w8a8 baseline", {"text_route": "core", "numerics": "w8a8"}, mut_text_num_ref, "every run of the direct drive held the linears that way"),
                ("a job that held int8 rows under a w8a16 baseline", {"numerics": "w8a16"}, mut_w16_rows, "held the transformer's linears as decoded weights"),
                ("a direct drive that held int8 rows under a w8a16 baseline", {"numerics": "w8a16"}, mut_w16_ref_rows, "every run of the direct drive held the linears that way"),
            ]
            for name, kwargs, mutate, needle in numerics_mutants:
                with tempfile.TemporaryDirectory(prefix="linux_cell_nummut_", dir=scratch) as mut_tmp:
                    legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), **kwargs)
                    mutate(legs2, refs2, session2)
                    verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                    hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                    extra_faults += 1
                    if not verdict2.failed or not hit:
                        failures += 1
                        print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                    else:
                        print(f"  caught: {name}")

            # ---- the adapters: each way the record would not prove that a LoRA was applied, and only when it had a weight
            def ad_same_as_plain(l, r, s):
                plain = job(l, "c1")
                for jid in ("c8", "c9", "c11"):
                    job(l, jid)["final_event"]["result"]["latents"] = copy.deepcopy(plain["final_event"]["result"]["latents"])
                    job(l, jid)["clip"] = copy.deepcopy(plain["clip"])

            def ad_stage1_same(l, r, s):
                plain = job(l, "c1")["final_event"]["result"]["latents"]["stage1"]
                for jid in ("c8", "c9", "c11"):
                    job(l, jid)["final_event"]["result"]["latents"]["stage1"] = copy.deepcopy(plain)

            def ad_control_moved(l, r, s):
                job(l, "c7")["final_event"]["result"]["latents"] = copy.deepcopy(job(l, "c8")["final_event"]["result"]["latents"])
                job(l, "c7")["clip"] = copy.deepcopy(job(l, "c8")["clip"])

            def ad_plain_after_moved(l, r, s):
                job(l, "c12")["final_event"]["result"]["latents"] = copy.deepcopy(job(l, "c8")["final_event"]["result"]["latents"])
                job(l, "c12")["clip"] = copy.deepcopy(job(l, "c8")["clip"])

            def ad_not_applied(l, r, s):
                res_of(l, "c8")["adapters"][0].update(applied=False, applied_modules=0)

            def ad_layers_short(l, r, s):
                res_of(l, "c13")["adapters"][0]["applied_modules"] = 1500

            def ad_layer_skipped(l, r, s):
                res_of(l, "c14")["adapters"][0]["skipped_modules"] = 3

            def ad_wrong_strength(l, r, s):
                res_of(l, "c9")["adapters"][0]["strength"] = 0.5

            def ad_wrong_name(l, r, s):
                res_of(l, "c8")["adapters"][0]["name"] = "another-lora.safetensors"

            def ad_applied_list_empty(l, r, s):
                res_of(l, "c8")["features"]["loras_applied"] = []

            def ad_control_applied(l, r, s):
                res_of(l, "c7")["adapters"][0].update(applied=True, applied_modules=1660)

            def ad_control_listed(l, r, s):
                res_of(l, "c7")["features"]["loras_applied"] = [{"name": res_of(l, "c7")["adapters"][0]["name"], "strength": 0.0}]

            def ad_plain_names_adapter(l, r, s):
                res_of(l, "c12")["adapters"] = copy.deepcopy(res_of(l, "c8")["adapters"])

            def ad_file_changed(l, r, s):
                Path(res_of(l, "c8")["adapters"][0]["path"]).write_bytes(b"another file")

            def ad_request_lacks_loras(l, r, s):
                job(l, "c8")["request"].pop("loras")

            def ad_request_other_weight(l, r, s):
                job(l, "c8")["request"]["loras"][0]["weight"] = 0.5

            def ad_notes_gone(l, r, s):
                res_of(l, "c8")["features"]["notes"] = ["the job ran"]

            def ad_hybrid(l, r, s):
                res_of(l, "c13")["execution_mode"] = "hybrid"
                res_of(l, "c13")["hybrid_components"] = ["text_encoder"]

            def ad_entry_refuses(l, r, s):
                edit_table(l, s, lambda e, d: e["accepts"].__setitem__("adapters", False))

            def ad_plan_no_plain_after(l, r, s):
                base_file = s.parent / "repo" / "tools" / "baselines" / "ltx25_distilled_sm120.json"
                doc = json.loads(base_file.read_text(encoding="utf-8"))
                doc["plan"] = [item for item in doc["plan"] if item["id"] != "c12"]
                base_file.write_text(json.dumps(doc, indent=2), encoding="utf-8")
                l["baseline"]["sha256"] = sha256_file(base_file)
                l["plan"] = doc["plan"]
                l["jobs"] = [j for j in l["jobs"] if j["id"] != "c12"]

            def ad_baseline_unpinned(l, r, s):
                base_file = s.parent / "repo" / "tools" / "baselines" / "ltx25_distilled_sm120.json"
                doc = json.loads(base_file.read_text(encoding="utf-8"))
                doc["bounds"]["adapter_files"] = {}
                base_file.write_text(json.dumps(doc, indent=2), encoding="utf-8")
                l["baseline"]["sha256"] = sha256_file(base_file)

            adapter_mutants = [
                ("adapter jobs that left the adapter-less job's bytes (the adapter had no effect)", False, ad_same_as_plain, "left other bytes than the adapter-less"),
                ("adapter jobs whose first stage is the adapter-less job's", False, ad_stage1_same, "left other bytes than the adapter-less"),
                ("a control (weight 0) that left other bytes than the adapter-less job", False, ad_control_moved, "left the adapter-less 'short' job's bytes"),
                ("an adapter-less job after the adapter jobs that is not the reference's bytes", False, ad_plain_after_moved, "the stage latents are the direct-drive reference's bytes"),
                ("an adapter of weight 1 that the engine says it did not apply", False, ad_not_applied, "every one of the file's layers was reached"),
                ("an adapter that reached fewer layers than the file has", False, ad_layers_short, "every one of the file's layers was reached"),
                ("an adapter job that skipped layers", False, ad_layer_skipped, "every one of the file's layers was reached"),
                ("an account whose strength is not the request's", False, ad_wrong_strength, "names each adapter as requested"),
                ("an account that names another file", False, ad_wrong_name, "names each adapter as requested"),
                ("a job at weight 1 whose features.loras_applied is empty", False, ad_applied_list_empty, "features.loras_applied lists the adapters that had a weight"),
                ("a control that the engine says it applied", False, ad_control_applied, "every one of the file's layers was reached"),
                ("a control that features.loras_applied lists", False, ad_control_listed, "features.loras_applied lists the adapters that had a weight"),
                ("an adapter-less job whose result names an adapter", False, ad_plain_names_adapter, "an adapter-less job: the engine names no adapter"),
                ("an adapter file that is not the pinned one", False, ad_file_changed, "is the pinned one"),
                ("an adapter job whose request left the adapters out", False, ad_request_lacks_loras, "the request is the baseline's frozen"),
                ("an adapter job whose request carried another weight", False, ad_request_other_weight, "the request is the baseline's frozen"),
                ("an adapter job with no note of the low-rank branches", False, ad_notes_gone, "ran natively as a whole"),
                ("an adapter job that ran as a hybrid with the text encoder in the worker", False, ad_hybrid, "ran natively as a whole"),
                ("a repository entry that refuses adapters under the adapters baseline", True, ad_entry_refuses, "takes adapters exactly when the baseline says so"),
                ("a plan with no adapter-less job after the adapter jobs", False, ad_plan_no_plain_after, "the plan holds a control"),
                ("a baseline that pins no adapter file", False, ad_baseline_unpinned, "pins every adapter file it names"),
            ]
            for name, on_repo_tables, mutate, needle in adapter_mutants:
                with tempfile.TemporaryDirectory(prefix="linux_cell_admut_", dir=scratch) as mut_tmp:
                    legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), adapters=True)
                    if on_repo_tables:
                        repo_mode(legs2, session2)
                    mutate(legs2, refs2, session2)
                    verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                    hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                    extra_faults += 1
                    if not verdict2.failed or not hit:
                        failures += 1
                        print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                    else:
                        print(f"  caught: {name}")
            # ---- the pixel route (IPC 1.7: the gateway prepares each picture as pixels and the core encodes them itself): the clean sessions, then each way the record would
            # not prove that the core did, that nothing was staged, or that the direct drive was given the same pixels
            def pixel_session(d):
                return synthetic(d, pictures=True, picture_route="core")

            def pixel_repo(d):
                legs_x, refs_x, clips_x, session_x, repo_x = synthetic(d, pictures=True, picture_route="core")
                repo_mode(legs_x, session_x)
                return legs_x, refs_x, clips_x, session_x, repo_x

            if not (check_clean("of image to video on the core's own picture stage (the route and the family's claim committed, the stage claim the session's own)", pixel_session)
                    and check_clean("of image to video on the core's own picture stage, on the repository's own tables (the stage claim committed)", pixel_repo)):
                return 1

            def px_enc(l, jid):
                return res_of(l, jid)["conditioning"]["encoder"]

            def edit_baseline(l, s, edit):
                path = s.parent / "repo" / "tools" / "baselines" / "ltx25_distilled_sm120.json"
                doc = json.loads(path.read_text(encoding="utf-8"))
                edit(doc)
                path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
                l["baseline"]["sha256"] = sha256_file(path)

            def drop_core_log_line(s, marker):
                path = s / "core_stderr.log"
                path.write_text("\n".join(line for line in path.read_text().splitlines() if marker not in line) + "\n")

            def mut_px_source_staged(l, r, s):
                res_of(l, "c1")["conditioning"]["first_frame"]["source"] = "staged_latent"

            def mut_px_source_missing(l, r, s):
                del res_of(l, "c3")["conditioning"]["last_frame"]["source"]

            def mut_px_held_at_one(l, r, s):
                res_of(l, "c1")["conditioning"]["first_frame"]["held_at_latent_frame"] = 1

            def mut_px_held_half(l, r, s):
                res_of(l, "c5")["conditioning"]["first_frame"]["strength"] = 0.5

            def mut_px_guided_elsewhere(l, r, s):
                res_of(l, "c3")["conditioning"]["last_frame"]["guided_at_pixel_frame"] = 63

            def mut_px_stage_worker(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["source"] = "worker_encode"

            def mut_px_stage_other_picture(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["picture_sha256"] = "00" * 32

            def mut_px_stage_sizes(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["stage_sizes"]["stage_1"] = [832, 512]

            def mut_px_stage_served_size(l, r, s):
                res_of(l, "c3")["last_frame_stage"]["served_size"] = [832, 480]

            def mut_px_stage_dtype(l, r, s):
                res_of(l, "c3")["last_frame_stage"]["dtype"] = "bfloat16"

            def mut_px_stage_channels_first(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["shapes"]["stage_2"] = [1, 3, 512, 832]

            def mut_px_stage_file_small(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["bytes"] = 4 * (3 * 256 * 416 + 3 * 512 * 832)      # exactly the tensors: no header

            def mut_px_stage_cache(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["cache"] = {"hit": False, "key": "a1" * 8}

            def mut_px_stage_encode_ms(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["encode_ms"] = {"stage_1": 900.0, "stage_2": 40.0}

            def mut_px_stage_recipe_text(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["recipe"] = "v1"

            def mut_px_digest_unstable(l, r, s):
                res_of(l, "c2")["first_frame_stage"]["sha256"] = "ab" * 32

            def mut_px_digest_shared(l, r, s):
                res_of(l, "c3")["last_frame_stage"]["sha256"] = res_of(l, "c3")["first_frame_stage"]["sha256"]

            def mut_px_digest_not_hex(l, r, s):
                res_of(l, "c1")["first_frame_stage"]["sha256"] = "not a digest"

            def mut_px_ref_other_pixels(l, r, s):
                r["first"]["first_pixels_sha256"] = "00" * 32

            def mut_px_ref_held_elsewhere(l, r, s):
                r["first"]["first_held"] = [1, 1.0]

            def mut_px_ref_guided_elsewhere(l, r, s):
                r["last"]["last_guided"] = [63, 1.0]

            def mut_px_ref_latent_beside(l, r, s):
                r["first"]["first_latent_sha256"] = "11" * 32

            def mut_px_ref_no_pixels(l, r, s):
                r["first_last"]["first_pixels_sha256"] = None

            def mut_px_ref_extra_picture(l, r, s):
                r["first"]["last_pixels_sha256"] = "11" * 32

            def mut_px_ref_count(l, r, s):
                r["first_last"]["core_pictures"]["pictures"] = 1

            def mut_px_ref_activation(l, r, s):
                r["first"]["core_pictures"]["activation"] = "f32"

            def mut_px_ref_weight(l, r, s):
                r["first"]["core_pictures"]["weight_mib"] = 1216

            def mut_px_ref_unsaid(l, r, s):
                r["first"]["core_pictures"] = None

            def mut_px_ref_latents_differ(l, r, s):
                r["first"]["stage2"] = ["00" * 32]

            def mut_px_enc_count(l, r, s):
                px_enc(l, "c3")["pictures"] = 1

            def mut_px_enc_f32(l, r, s):
                px_enc(l, "c1")["activation"] = "f32"

            def mut_px_enc_weight_small(l, r, s):
                px_enc(l, "c1")["weight_bytes"] = 1 << 20

            def mut_px_enc_route_unsaid(l, r, s):
                res_of(l, "c1")["component_routes"].pop("video_vae_encoder")

            def mut_px_enc_route_worker(l, r, s):
                res_of(l, "c1")["component_routes"]["video_vae_encoder"] = "python_compatibility"

            def mut_px_enc_unsaid(l, r, s):
                del res_of(l, "c1")["conditioning"]["encoder"]

            def mut_px_log_unsaid(l, r, s):
                drop_core_log_line(s, "zethus_job_0 core_pictures")

            def mut_px_log_other_weight(l, r, s):
                edit_core_log(s, lambda line: re.sub(r"weight_bytes=\d+", "weight_bytes=1048576", line) if "zethus_job_2 core_pictures" in line else line)

            def mut_px_log_garbled(l, r, s):
                edit_core_log(s, lambda line: line.replace("activation=bf16", "activation=fp16") if "zethus_job_0 core_pictures" in line else line)

            def mut_px_log_other_total(l, r, s):
                edit_core_log(s, lambda line: re.sub(r"total_s=[\d.]+", "total_s=9.999", line) if "zethus_job_0 core_pictures" in line else line)

            def mut_px_total_short(l, r, s):
                px_enc(l, "c3")["encoder_ms"] = 100.0

            def mut_px_phase_missing(l, r, s):
                del res_of(l, "c1")["phase_ms"]["core_pictures"]

            def mut_px_phase_other(l, r, s):
                res_of(l, "c1")["phase_ms"]["core_pictures"] = 5000.0

            def mut_px_made_zero(l, r, s):
                px_enc(l, "c1")["encoder_made_ms"] = 0.0

            def mut_px_frame_stage_zero(l, r, s):
                px_enc(l, "c1")["first_frame"]["stage_2_ms"] = 0.0

            def mut_px_prestage_unadded(l, r, s):
                res_of(l, "c1")["timing"]["prestage_ms"] = 4220.0

            def mut_px_wall_short(l, r, s):
                job(l, "c1")["wall_s"] = 37.0

            def mut_px_psnr_low(l, r, s):
                FAKE_PIXELS[(job(l, "c1")["clip"]["path"], 0)] = fake_pixels("an unrelated frame")

            def mut_px_psnr_last_low(l, r, s):
                FAKE_PIXELS[(job(l, "c6")["clip"]["path"], 64)] = fake_pixels("an unrelated last frame")

            def mut_px_swapped(l, r, s):
                FAKE_PIXELS[(job(l, "c3")["clip"]["path"], 0)] = fake_pixels("tools/baselines/pictures/i2v_bicycle_last_832x512.jpg", 0x03)

            def mut_px_stage_where_none_sent(l, r, s):
                res_of(l, "c1")["last_frame_stage"] = copy.deepcopy(res_of(l, "c3")["last_frame_stage"])

            def mut_px_held_where_none_sent(l, r, s):
                res_of(l, "c6")["conditioning"]["first_frame"] = {"held_at_latent_frame": 0, "strength": 1.0, "source": "core_ltx_vae"}

            def mut_px_cache_entry(l, r, s):
                l["picture_cache"]["entries_after"].append({"key": "a1" * 8, "files": {}})

            def mut_px_cache_unrecorded(l, r, s):
                del l["picture_cache"]

            def mut_px_env_core_forced(l, r, s):
                l["stack_env"]["ZETHUS_PICTURE_CORE"] = "1"

            def mut_px_env_core_off(l, r, s):
                l["stack_env"]["ZETHUS_PICTURE_CORE"] = "0"

            def mut_px_env_first_forced(l, r, s):
                l["stack_env"]["ZETHUS_FIRST_FRAME_CORE"] = "1"

            def mut_px_env_unrecorded(l, r, s):
                del l["stack_env"]

            def mut_px_claim_gone(l, r, s):
                (s / "qualifications" / "stages" / "ltx_picture_encode_cuda.json").unlink()

            def mut_px_claim_low(l, r, s):
                path = s / "qualifications" / "stages" / "ltx_picture_encode_cuda.json"
                doc = json.loads(path.read_text())
                doc["state"] = "build_verified"
                path.write_text(json.dumps(doc, indent=2))

            def mut_px_claim_not_added(l, r, s):
                l["tables"]["added_stage_claims"] = []

            def mut_px_ready_unsaid(l, r, s):
                edit_core_log(s, lambda line: line.replace(', "ltx.picture_encode": "e2e_verified"', ""))

            def mut_px_ready_below(l, r, s):
                edit_core_log(s, lambda line: line.replace('"ltx.picture_encode": "e2e_verified"', '"ltx.picture_encode": "build_verified"'))

            def mut_px_route_unknown(l, r, s):
                edit_baseline(l, s, lambda d: d.__setitem__("picture_route", "gpu"))

            def mut_px_claims_both(l, r, s):
                edit_baseline(l, s, lambda d: d.__setitem__("stage_claims", ["ltx.picture_encode", "ltx.first_frame"]))

            def mut_px_claims_staged(l, r, s):
                edit_baseline(l, s, lambda d: d.__setitem__("stage_claims", ["ltx.first_frame", "ltx.last_frame"]))

            def mut_px_worker_asks_encode(l, r, s):
                edit_baseline(l, s, lambda d: d.__setitem__("stage_claims", ["ltx.first_frame", "ltx.last_frame", "ltx.picture_encode"]))

            def mut_px_worker_says_encoder(l, r, s):
                res_of(l, "c1")["conditioning"]["encoder"] = {"pictures": 1, "activation": "bf16", "weight_bytes": 1}

            def mut_px_worker_says_native(l, r, s):
                res_of(l, "c1")["component_routes"]["video_vae_encoder"] = "native"

            def mut_px_worker_says_phase(l, r, s):
                res_of(l, "c1")["phase_ms"]["core_pictures"] = 600.0

            def mut_px_text_names_core(l, r, s):
                edit_baseline(l, s, lambda d: d.__setitem__("picture_route", "core"))

            def mut_pxr_claim_low(l, r, s):
                edit_picture_stage_claim(s, "ltx_picture_encode", lambda d: d.__setitem__("state", "build_verified"))

            def mut_pxr_claim_other_cell(l, r, s):
                edit_picture_stage_claim(s, "ltx_picture_encode", lambda d: d.__setitem__("cell", "windows+gfx1100"))

            def mut_pxr_claim_no_receipts(l, r, s):
                edit_picture_stage_claim(s, "ltx_picture_encode", lambda d: d.__setitem__("receipts", []))

            def mut_pxr_claim_gone(l, r, s):
                (s.parent / "repo" / "native" / "qualification" / "stages" / "ltx_picture_encode_cuda.json").unlink()

            PX, WK, TX = {"pictures": True, "picture_route": "core"}, {"pictures": True}, {"text_route": "core", "numerics": "w8a8"}
            pixel_mutants = [
                ("a first frame whose receipt says the latents were staged", PX, mut_px_source_staged, "from the latents of its own encoder", False),
                ("a last frame whose receipt names no source", PX, mut_px_source_missing, "from the latents of its own encoder", False),
                ("a first frame held at latent frame 1 (pixel route)", PX, mut_px_held_at_one, "held the clip's first frame at latent frame 0", False),
                ("a first frame held at half strength (pixel route)", PX, mut_px_held_half, "held the clip's first frame at latent frame 0", False),
                ("a last frame guided at pixel frame 63 (pixel route)", PX, mut_px_guided_elsewhere, "guided the clip with the last picture", False),
                ("a pre-stage that says a worker encoded the picture", PX, mut_px_stage_worker, "prepared the picture that was sent as pixels", False),
                ("a pre-stage that prepared another picture's pixels", PX, mut_px_stage_other_picture, "prepared the picture that was sent as pixels", False),
                ("a pre-stage with the wrong stage-1 size", PX, mut_px_stage_sizes, "prepared the picture that was sent as pixels", False),
                ("a pre-stage that served the picture at 832x480", PX, mut_px_stage_served_size, "prepared the picture that was sent as pixels", False),
                ("pixels staged as bfloat16", PX, mut_px_stage_dtype, "prepared the picture that was sent as pixels", False),
                ("pixels staged channels first", PX, mut_px_stage_channels_first, "prepared the picture that was sent as pixels", False),
                ("a pixel file with no header (exactly its tensors)", PX, mut_px_stage_file_small, "prepared the picture that was sent as pixels", False),
                ("a pixel-route pre-stage that names a cache entry", PX, mut_px_stage_cache, "prepared the picture that was sent as pixels", False),
                ("a pixel-route pre-stage that names a worker encode", PX, mut_px_stage_encode_ms, "prepared the picture that was sent as pixels", False),
                ("a pixel-route pre-stage whose recipe is not a number", PX, mut_px_stage_recipe_text, "prepared the picture that was sent as pixels", False),
                ("the same picture preparing to another pixel file in another job", PX, mut_px_digest_unstable, "pixel file's digest", False),
                ("a last picture whose pixel file is the first picture's", PX, mut_px_digest_shared, "pixel file's digest", False),
                ("a pixel file whose digest is not a digest", PX, mut_px_digest_not_hex, "pixel file's digest", False),
                ("a direct drive given other first-frame pixels", PX, mut_px_ref_other_pixels, "was given these pixels", False),
                ("a direct drive that held the first frame at latent frame 1 (pixel route)", PX, mut_px_ref_held_elsewhere, "was given these pixels", False),
                ("a direct drive that guided the last frame at pixel frame 63 (pixel route)", PX, mut_px_ref_guided_elsewhere, "was given these pixels", False),
                ("a direct drive given a staged latent beside the pixels", PX, mut_px_ref_latent_beside, "was given these pixels", False),
                ("a direct drive given no first-frame pixels where the job had them", PX, mut_px_ref_no_pixels, "was given these pixels", False),
                ("a direct drive given a last picture the job had none of (pixel route)", PX, mut_px_ref_extra_picture, "was given no last picture", False),
                ("a direct drive that encoded one picture of two", PX, mut_px_ref_count, "encoded the same number of pictures", False),
                ("a direct drive that encoded in float32", PX, mut_px_ref_activation, "encoded the same number of pictures", False),
                ("a direct drive whose encoder held another weight", PX, mut_px_ref_weight, "encoded the same number of pictures", False),
                ("a direct drive whose log says nothing of its picture stage", PX, mut_px_ref_unsaid, "encoded the same number of pictures", False),
                ("a direct drive whose stage latents are not the job's (pixel route)", PX, mut_px_ref_latents_differ, "the stage latents are the direct-drive reference's bytes", False),
                ("a receipt that says the core encoded one picture of two", PX, mut_px_enc_count, "encoded the job's 2 picture(s) itself", False),
                ("a receipt that says the core encoded in float32 where its log says bfloat16", PX, mut_px_enc_f32, "encoded the job's 1 picture(s) itself", False),
                ("a receipt whose encoder weight is not the log's", PX, mut_px_enc_weight_small, "encoded the job's 1 picture(s) itself", False),
                ("a receipt that does not route the video encoder to the core", PX, mut_px_enc_route_unsaid, "encoded the job's 1 picture(s) itself", False),
                ("a receipt that routes the video encoder to the worker", PX, mut_px_enc_route_worker, "encoded the job's 1 picture(s) itself", False),
                ("a receipt with no encoder facts at all", PX, mut_px_enc_unsaid, "encoded the job's 1 picture(s) itself", False),
                ("a core log with no picture-stage line for a job that encoded pictures", PX, mut_px_log_unsaid, "encoded the job's 1 picture(s) itself", False),
                ("a core log line whose weight is not the receipt's", PX, mut_px_log_other_weight, "encoded the job's 2 picture(s) itself", False),
                ("a core log line that does not parse (activation fp16)", PX, mut_px_log_garbled, "encoded the job's 1 picture(s) itself", False),
                ("a core log line whose total is not the receipt's", PX, mut_px_log_other_total, "stopwatch holds its parts", False),
                ("a stage total that is less than the encoder made plus the pictures' stages", PX, mut_px_total_short, "stopwatch holds its parts", False),
                ("a receipt with no core_pictures phase", PX, mut_px_phase_missing, "stopwatch holds its parts", False),
                ("a core_pictures phase that is not the stage's total", PX, mut_px_phase_other, "stopwatch holds its parts", False),
                ("a stage whose encoder was made in no time", PX, mut_px_made_zero, "stopwatch holds its parts", False),
                ("a picture the stopwatch saw encoded at no stage", PX, mut_px_frame_stage_zero, "stopwatch saw the first picture encoded at both stages", False),
                ("a prestage that does not hold the picture stage", PX, mut_px_prestage_unadded, "receipt's phases hold the stage", False),
                ("a job whose wall is shorter than its stages and pipeline", PX, mut_px_wall_short, "receipt's phases hold the stage", False),
                ("a clip whose first frame is not the picture (pixel route)", PX, mut_px_psnr_low, "inside the baseline's bar", False),
                ("a clip whose last frame is not the picture (pixel route)", PX, mut_px_psnr_last_low, "inside the baseline's bar", False),
                ("a clip whose first frame is the last picture (pixel route)", PX, mut_px_swapped, "nearer the first picture", False),
                ("a last-frame stage on a job that sent no last picture (pixel route)", PX, mut_px_stage_where_none_sent, "no last picture was sent", False),
                ("a held first frame on a job that sent no first picture (pixel route)", PX, mut_px_held_where_none_sent, "no first picture was sent", False),
                ("an entry in the picture cache after a session that staged no latent", PX, mut_px_cache_entry, "holds no entry after the session", False),
                ("a record that does not say what the cache held (pixel route)", PX, mut_px_cache_unrecorded, "names the picture cache's entries", False),
                ("a stack that forced the picture stage on", PX, mut_px_env_core_forced, "named neither picture stage", False),
                ("a stack that forced the picture stage off", PX, mut_px_env_core_off, "named neither picture stage", False),
                ("a stack that forced the first-frame stage on (pixel route)", PX, mut_px_env_first_forced, "named neither picture stage", False),
                ("a record that does not say the stack's environment (pixel route)", PX, mut_px_env_unrecorded, "named neither picture stage", False),
                ("a session whose picture-stage claim file is gone", PX, mut_px_claim_gone, "stage claim the core was given", False),
                ("a session whose picture-stage claim is below the minimum", PX, mut_px_claim_low, "stage claim the core was given", False),
                ("a session that says it added no stage claim", PX, mut_px_claim_not_added, "stage claim the core was given", False),
                ("a core whose ready line says nothing of ltx.picture_encode", PX, mut_px_ready_unsaid, "ltx.picture_encode stage is at or above", False),
                ("a core whose ltx.picture_encode claim is below the minimum", PX, mut_px_ready_below, "ltx.picture_encode stage is at or above", False),
                ("a baseline whose picture route is neither worker nor core", PX, mut_px_route_unknown, "baseline's picture route is worker or core", False),
                ("a text baseline that names the core's picture route", TX, mut_px_text_names_core, "baseline's picture route is worker or core", False),
                ("a pixel baseline that asks for the staged-latent stages' claims as well", PX, mut_px_claims_both, "stage claims the baseline asks the session to earn", False),
                ("a pixel baseline that asks for the staged-latent stages' claims instead", PX, mut_px_claims_staged, "stage claims the baseline asks the session to earn", False),
                ("a worker-route baseline that asks for the picture-stage claim", WK, mut_px_worker_asks_encode, "stage claims the baseline asks the session to earn", False),
                ("a worker-route receipt that says the core encoded the pictures", WK, mut_px_worker_says_encoder, "names no encoder of its own", False),
                ("a worker-route receipt that routes the video encoder to the core", WK, mut_px_worker_says_native, "names no encoder of its own", False),
                ("a worker-route receipt with a core_pictures phase", WK, mut_px_worker_says_phase, "names no encoder of its own", False),
                ("a repository picture-stage claim below the minimum", PX, mut_pxr_claim_low, "carries the core's ltx.picture_encode stage claim", True),
                ("a repository picture-stage claim for another cell", PX, mut_pxr_claim_other_cell, "carries the core's ltx.picture_encode stage claim", True),
                ("a repository picture-stage claim that cites no receipt", PX, mut_pxr_claim_no_receipts, "carries the core's ltx.picture_encode stage claim", True),
                ("no repository picture-stage claim file", PX, mut_pxr_claim_gone, "carries the core's ltx.picture_encode stage claim", True),
            ]
            for name, kwargs, mutate, needle, on_repo_tables in pixel_mutants:
                with tempfile.TemporaryDirectory(prefix="linux_cell_pixmut_", dir=scratch) as mut_tmp:
                    legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), **kwargs)
                    if on_repo_tables:
                        repo_mode(legs2, session2)
                    mutate(legs2, refs2, session2)
                    verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                    hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                    extra_faults += 1
                    if not verdict2.failed or not hit:
                        failures += 1
                        print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                    else:
                        print(f"  caught: {name}")
        finally:
            globals()["decode_rgb"] = real_decode

        # ---- the helpers the picture checks stand on, against the real thing (ffmpeg's decode, a real safetensors file)
        def helper_fail(what: str) -> None:
            nonlocal failures
            failures += 1
            print(f"  HELPER FAIL: {what}")

        extra_faults += 1

        def to_bf16(value: float) -> float:
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            return struct.unpack("<f", struct.pack("<I", (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000))[0]

        all_values = array("f", [0.3 + 0.1237 * i for i in range(24)])       # a latent of 2 channels, 3 frames, 2 x 2
        exact = {"dtype": "F32", "shape": [2, 3, 2, 2], "raw": all_values.tobytes()}
        frame0 = array("f")
        for c in range(2):
            frame0.extend(all_values[c * 12:c * 12 + 4])

        def staged_of(values) -> dict:
            return {"dtype": "F32", "shape": [1, 2, 1, 2, 2], "raw": array("f", values).tobytes()}

        same = held_frame_error(exact, staged_of(frame0))
        rounded = held_frame_error(exact, staged_of([to_bf16(v) for v in frame0]))
        off = array("f", frame0)
        off[3] += 1.0
        far = held_frame_error(exact, staged_of(off))
        shape_bad = held_frame_error(exact, {"dtype": "F32", "shape": [1, 2, 1, 2, 3], "raw": array("f", [0.0] * 12).tobytes()})
        nan = array("f", frame0)
        nan[0] = float("nan")
        nan_err = held_frame_error(exact, staged_of(nan))
        if (same != 0.0 or rounded is None or not 0.0 < rounded <= 2.0 ** -8 * 1.001 or far is None or far <= 2.0 ** -7 or shape_bad is not None or nan_err != math.inf):
            helper_fail(f"held_frame_error: identical {same}, rounded to bfloat16 {rounded}, one value off by 1.0 {far}, a shape that does not fit {shape_bad}, NaN {nan_err}")
        else:
            print(f"  helper ok: held_frame_error reads identical frames as 0, a bfloat16 rounding as {rounded:.5f} (at most 2^-8), a frame that was not held as {far:.3f}, "
                  "a shape that does not fit as None, NaN as infinite")
        extra_faults += 1
        if shutil.which("ffmpeg") is None:
            print("  helper skipped: no ffmpeg on this machine (the decode helpers are not exercised)")
        else:
            with tempfile.TemporaryDirectory(prefix="linux_cell_decode_", dir=scratch) as dec_tmp:
                clip = Path(dec_tmp) / "clip.mp4"
                still = Path(dec_tmp) / "still.png"
                made = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=1", "-pix_fmt", "yuv420p", str(clip)],
                                      capture_output=True, timeout=60)
                cut = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-vf", r"select=eq(n\,3)", "-fps_mode", "passthrough", "-frames:v", "1", str(still)],
                                     capture_output=True, timeout=60)
                if made.returncode != 0 or cut.returncode != 0:
                    helper_fail(f"ffmpeg could not make the test clip: {made.stderr[:120]!r} {cut.stderr[:120]!r}")
                else:
                    picture_px, at3, at0, at4 = decode_rgb(still, None), decode_rgb(clip, 3), decode_rgb(clip, 0), decode_rgb(clip, 4)
                    same3, other0, other4 = psnr_rgb(at3, picture_px), psnr_rgb(at0, picture_px), psnr_rgb(at4, picture_px)
                    ok = (picture_px is not None and len(picture_px) == 64 * 48 * 3 and same3 is not None and same3 >= 60.0
                          and other0 is not None and other0 < 40.0 and other4 is not None and other4 < 40.0 and decode_rgb(clip, 99) is None)
                    if not ok:
                        helper_fail(f"decode_rgb / psnr_rgb: frame 3 against the still cut from frame 3: {same3}, frame 0: {other0}, frame 4: {other4}, a frame past the end: {decode_rgb(clip, 99)!r:.20}")
                    else:
                        print(f"  helper ok: decode_rgb takes frame N of a clip (frame 3 against a still cut from it {same3:.1f} dB, frames 0 and 4 {other0:.1f} / {other4:.1f} dB, none past the end)")
        # PSNR's own arithmetic
        extra_faults += 1
        if psnr_rgb(bytes([0] * 8), bytes([0] * 8)) != 99.0 or abs(psnr_rgb(bytes([0] * 4), bytes([255] * 4)) - 0.0) > 1e-9 or psnr_rgb(b"", b"") is not None or psnr_rgb(b"ab", b"abc") is not None:
            helper_fail("psnr_rgb: identical buffers, opposite buffers, empty buffers, buffers of different sizes")
        else:
            print("  helper ok: psnr_rgb is 99 for identical buffers, 0 dB for opposite ones, None for empty or unequal ones")
        # the encode's stopwatch as the stage records it: two stages' milliseconds in a mapping (what the real stage writes), or one number
        extra_faults += 1
        if (encode_total_ms({"stage_1": 1237.7, "stage_2": 44.8}) != 1282.5 or encode_total_ms(900.0) != 900.0 or encode_total_ms(None) != 0.0 or encode_total_ms({}) != 0.0
                or encode_total_ms("12") != 0.0 or encode_total_ms(True) != 0.0 or encode_total_ms({"stage_1": "x", "stage_2": 5}) != 5.0):
            helper_fail("encode_total_ms: a mapping of the two stages' milliseconds is summed, a number is itself, anything else is nothing")
        else:
            print("  helper ok: encode_total_ms sums the two stages' milliseconds of a mapping, reads a number as itself and anything else as nothing")
        # the stage-2 token count: the bank plan's when it has one, else the latent the core decoded (a family with no demand curve), else nothing
        extra_faults += 1
        if (stage2_tokens_of({"bank_plan": {"tokens": 3744}}) != 3744
                or stage2_tokens_of({"bank_plan": {"rule": "flat"}, "decode_tiling": {"latent": {"frames": 9, "height": 16, "width": 26}}}) != 3744
                or stage2_tokens_of({"bank_plan": {"rule": "flat"}}) is not None
                or stage2_tokens_of({"decode_tiling": {"latent": {"frames": 9, "height": 16}}}) is not None
                or stage2_tokens_of({"decode_tiling": {"latent": {"frames": 9.0, "height": 16, "width": 26}}}) is not None):
            helper_fail("stage2_tokens_of: the plan's count, the decoded latent's product when the plan has none, nothing when neither is readable")
        else:
            print("  helper ok: stage2_tokens_of reads the plan's token count, else the decoded latent's frames x height x width, else nothing")
        # the text baseline of version 4 is version 3 with its numerics named, and nothing else changed (the plan, the workloads, the bounds, the route)
        extra_faults += 1
        v3_doc = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v3_coretext.json").read_text(encoding="utf-8"))
        v4_doc = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v4_w8a8.json").read_text(encoding="utf-8"))

        def body(doc: dict) -> dict:
            return {k: val for k, val in doc.items() if k not in ("version", "what", "reference", "numerics")}
        if body(v3_doc) != body(v4_doc) or v4_doc.get("numerics") != {"ltx_linear": "w8a8"} or v4_doc.get("version") != 4 or "numerics" in v3_doc:
            helper_fail("baseline version 4 is not version 3 with its numerics named: it changed the plan, the workloads, the bounds or the route, or names another form")
        else:
            print("  helper ok: the text baseline of version 4 is version 3's plan, workloads, bounds and route with its numerics named (w8a8)")
        # The pixel baselines are the staged-latent baselines with the picture route changed (the route, the claim, the prose and the plan's notes) and nothing else: the workloads, the
        # plan (ids, kinds, workloads, cancel steps), the text route, the numerics, the cell and the bounds, the PSNR bars too (no clip of the new route has moved them).
        extra_faults += 1

        def pixel_body(doc: dict) -> dict:
            out = {k: val for k, val in doc.items() if k not in ("version", "what", "reference", "plan", "bounds", "stage_claims", "picture_route")}
            out["plan"] = [{k: val for k, val in item.items() if k != "note"} for item in doc["plan"]]
            out["bounds"] = {k: val for k, val in doc["bounds"].items() if k != "psnr_note"}
            return out
        drifted = []
        for staged_name, pixel_name, pixel_version in (("ltx25_i2v_sm120_v1", "ltx25_i2v_pixels_sm120_v1", 1), ("ltx25_i2v_gfx1201_v1", "ltx25_i2v_pixels_gfx1201_v1", 1),
                                                       ("ltx25_i2v_gfx1201_v2_w8a8", "ltx25_i2v_pixels_gfx1201_v2_w8a8", 2)):
            staged_doc = json.loads((REPO / "tools" / "baselines" / f"{staged_name}.json").read_text(encoding="utf-8"))
            pixel_doc = json.loads((REPO / "tools" / "baselines" / f"{pixel_name}.json").read_text(encoding="utf-8"))
            if (pixel_body(staged_doc) != pixel_body(pixel_doc) or pixel_doc.get("picture_route") != "core" or "picture_route" in staged_doc
                    or pixel_doc.get("stage_claims") != ["ltx.picture_encode"] or staged_doc.get("stage_claims") != ["ltx.first_frame", "ltx.last_frame"]
                    or pixel_doc.get("version") != pixel_version):
                drifted.append(pixel_name)
        if drifted:
            helper_fail(f"the pixel baseline(s) {drifted} are not the staged-latent baseline's workloads, plan, text route, numerics, cell and bounds with the core's picture route and its claim")
        else:
            print("  helper ok: the pixel baselines are the staged-latent baselines' workloads, plan, text route, numerics, cell and bounds (the PSNR bars too) with the picture route core and ltx.picture_encode claimed")
    # the adapters baseline of version 5 is version 4's whole plan and workloads, unchanged, and the adapter jobs after them
    extra_faults += 1
    v5_doc = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v5_adapters.json").read_text(encoding="utf-8"))
    v4_plain = {k: val for k, val in v4_doc.items() if k in ("family", "cell", "backend", "text_route", "numerics")}
    if (v5_doc.get("version") != 5 or any(v5_doc.get(k) != val for k, val in v4_plain.items()) or v5_doc["plan"][:len(v4_doc["plan"])] != v4_doc["plan"]
            or any(v5_doc["workloads"].get(wl) != work for wl, work in v4_doc["workloads"].items())
            or {k: val for k, val in v5_doc["bounds"].items() if k in v4_doc["bounds"]} != v4_doc["bounds"]):
        helper_fail("baseline version 5 is not version 4's plan, workloads and bounds with the adapter jobs added after them")
    else:
        print("  helper ok: the adapters baseline of version 5 holds version 4's plan, workloads and bounds unchanged and adds the adapter jobs after them")
    amd_tried, amd_missed = self_test_amd(scratch)
    extra_faults += amd_tried
    failures += amd_missed
    print(f"SELF-TEST {'PASS' if failures == 0 else 'FAIL'}: {len(mutants) + len(repo_mutants) + len(core_mutants) + len(stage_mutants) + extra_faults} faults, {failures} not caught")
    return 0 if failures == 0 else 1


def self_test_amd(scratch: Path) -> tuple[int, int]:
    """The AMD cell's side of the self-test: the same judge on the record of a 9070 XT session (backend hip, cell linux+gfx1201, the core's own text stage, the
    linears held as W8A16). The clean sessions must pass, on the session's own tables and on the repository's; then every way this lane's record could be wrong that
    the NVIDIA faults cannot reach must be caught: the spill rule (the core's evicted VRAM, the worker's, a reading that is absent, unreported or too short), the
    vendor strings (the core's result, its ready line, the worker's report), the plugin's hash key, the one host allocation, the claim files' names and contents.
    Returns (faults tried, faults not caught)."""
    tried, missed = 0, 0
    claim_rel = Path("native") / "qualification" / "ltx25_distilled_hip_linux_gfx1201.json"
    stage_rel = Path("native") / "qualification" / "stages" / "text_gemma4_hip_linux_gfx1201.json"

    def build(prefix: str, tmp_dir: str, on_repo_tables: bool, text_stage_claim: bool = False):
        legs, refs, clips, session, repo = synthetic(Path(tmp_dir), "core", numerics="w8a16", backend="hip", text_stage_claim=text_stage_claim)
        if on_repo_tables:
            repo_mode(legs, session)
        return legs, refs, clips, session, repo

    for label, on_repo in (("on the session's own tables", False), ("on the repository's own tables", True)):
        with tempfile.TemporaryDirectory(prefix="linux_cell_amd_", dir=scratch) as tmp:
            legs, refs, clips, session, repo = build("amd", tmp, on_repo)
            verdict, _ = judge(legs, session, refs, clips, repo)
            if verdict.failed:
                missed += 1
                print(f"SELF-TEST FAIL: the clean AMD session {label} does not pass:")
                for c in verdict.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            else:
                print(f"clean AMD session (hip, linux+gfx1201, core text, W8A16) {label}: PASS ({len(verdict.checks)} checks)")

    # The first session of the cell, the one that earns the claim for the core's text stage: the repository has none yet, the session grants itself one (and the
    # judge holds that it is the file the core read), then the same session on the repository's tables once the claim is committed.
    for label, on_repo in (("granting itself the text stage's claim", False), ("on the committed claims of both", True)):
        with tempfile.TemporaryDirectory(prefix="linux_cell_amdtext_", dir=scratch) as tmp:
            legs, refs, clips, session, repo = build("amdtext", tmp, on_repo, text_stage_claim=True)
            verdict, _ = judge(legs, session, refs, clips, repo)
            if verdict.failed:
                missed += 1
                print(f"SELF-TEST FAIL: the clean AMD session {label} does not pass:")
                for c in verdict.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            else:
                print(f"clean AMD session whose baseline earns the text stage's claim, {label}: PASS ({len(verdict.checks)} checks)")

    def job_of(legs_, jid):
        return next(j for j in legs_["jobs"] if j["id"] == jid)

    def procs(legs_, jid="c2"):
        return job_of(legs_, jid)["board"]["processes"]

    def mut_core_evicted(l, r, s):
        procs(l)["4242"]["evicted_peak_mib"] = 12.5

    def mut_last_job_evicted(l, r, s):
        procs(l, "c5")["4242"]["evicted_peak_mib"] = 0.5

    def mut_core_unreported(l, r, s):
        procs(l)["4242"]["evicted_reported"] = False       # the kernel's fdinfo had no evicted line: an absent reading is not a zero

    def mut_core_not_polled(l, r, s):
        del procs(l)["4242"]

    def mut_core_few_samples(l, r, s):
        procs(l)["4242"]["samples"] = 1

    def mut_no_process_record(l, r, s):
        del job_of(l, "c3")["board"]["processes"]

    def mut_worker_evicted(l, r, s):
        procs(l)["4350"]["evicted_peak_mib"] = 3.0

    def guard_of(legs_, jid="c2"):
        return job_of(legs_, jid)["vram_events"]["guard"]

    def mut_guard_absent(l, r, s):
        del job_of(l, "c3")["vram_events"]["guard"]            # a record from before the guard evidence existed

    def mut_guard_unmeasured(l, r, s):
        g = guard_of(l)
        g.update(states={"awaiting": 1, "unmeasured": 37}, last_state="unmeasured")     # the guard armed, never given a reading of the core

    def mut_guard_unarmed(l, r, s):
        g = guard_of(l, "c5")
        g.update(states={"unarmed": 38}, last_state="unarmed")

    def mut_guard_breach(l, r, s):
        g = guard_of(l)
        g.update(states={"awaiting": 1, "clean": 30, "over": 1, "breach": 1}, last_state="breach", core_judged_excess_max_mb=0.5, core_over_readings_max=2)

    def mut_guard_over_then_clean(l, r, s):
        g = guard_of(l)
        g.update(states={"awaiting": 1, "clean": 36, "over": 1}, core_over_readings_max=1)       # an over reading that recovered is still a reading over the bar

    def mut_guard_few(l, r, s):
        guard_of(l)["events"] = 2

    def mut_guard_never_clean(l, r, s):
        guard_of(l).update(states={"awaiting": 38}, last_state="awaiting")

    def mut_guard_last_not_clean(l, r, s):
        guard_of(l).update(last_state="awaiting")

    def mut_guard_core_evicted(l, r, s):
        guard_of(l, "c4")["core_evicted_max_mb"] = 0.5

    def mut_guard_core_unreported(l, r, s):
        guard_of(l)["core_evicted_max_mb"] = None            # no evicted figure of the core ever reached the guard

    def mut_spill_unjudged(l, r, s):
        guard_of(l)["spill_judged"] = [False, True]          # a stretch of the job in which the kernel offered no evicted line

    def mut_spill_wrong_figure(l, r, s):
        guard_of(l)["spill_figures"] = ["amd-gtt"]

    def mut_spill_no_figure(l, r, s):
        guard_of(l)["spill_figures"] = []

    def mut_worker_spill(l, r, s):
        guard_of(l)["worker_spill_max_mb"] = 0.5

    def mut_worker_spill_unread(l, r, s):
        guard_of(l)["worker_spill_max_mb"] = None

    def mut_evicted_unreported(l, r, s):
        guard_of(l)["evicted_unreported"] = 3

    def mut_accounting_pinned(l, r, s):
        l["health_before"]["limits"].update(vram_shared_accounting="pinned", vram_shared_floor_mb=256.0, vram_shared_allowance_mb=256.0)

    def mut_floor_left(l, r, s):
        l["health_before"]["limits"]["vram_shared_floor_mb"] = 256.0

    def mut_allowance_left(l, r, s):
        l["health_before"]["limits"]["vram_shared_allowance_mb"] = 256.0

    def mut_accounting_absent(l, r, s):
        del l["health_before"]["limits"]["vram_shared_accounting"]

    def mut_nvidia_report(l, r, s):
        l["health_before"]["hardware"].update(vendor="NVIDIA", backend="cuda")

    def mut_other_amd_card(l, r, s):
        l["health_before"]["hardware"].update(device="AMD Radeon RX 7900 XTX")
        l["health_before"]["gpu"] = "AMD Radeon RX 7900 XTX"

    def mut_result_vendor(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["backend"]["vendor"] = "nvidia"

    def mut_ready_cuda(l, r, s):
        log = s / "core_stderr.log"
        log.write_text(log.read_text(encoding="utf-8").replace('"backend": "hip"', '"backend": "cuda"'), encoding="utf-8")

    def mut_plugin_key(l, r, s):
        l["code"]["cuda_plugin_sha256"] = l["code"].pop("hip_plugin_sha256")

    def mut_host_mapped(l, r, s):
        l["host_memory_use"]["host_allocation_sites"][0]["flags"] = "hipHostMallocMapped"

    def mut_host_cuda_site(l, r, s):
        l["host_memory_use"]["host_allocation_sites"][0].update(file="native/backends/cuda/src/cuda_context.cpp", flags="cudaHostAllocDefault")

    def mut_host_managed(l, r, s):
        l["host_memory_use"]["forbidden_found"] = [{"file": "native/backends/hip/src/hip_context.cpp", "line": 12, "token": "hipMallocManaged"}]

    def mut_int8_rows(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["ltx_layers"] = {"int8_rows": 7000, "decoded": 1400}

    def edit_claim(s, path_rel, edit):
        path = s.parent / "repo" / path_rel
        doc = json.loads(path.read_text(encoding="utf-8"))
        edit(doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def mut_claim_gone(l, r, s):
        (s.parent / "repo" / claim_rel).unlink()

    def mut_claim_cuda(l, r, s):
        edit_claim(s, claim_rel, lambda d: d.__setitem__("backend", "cuda"))

    def mut_claim_other_cell(l, r, s):
        edit_claim(s, claim_rel, lambda d: d.__setitem__("cell", "linux+sm120+single"))

    def mut_claim_low(l, r, s):
        edit_claim(s, claim_rel, lambda d: d.__setitem__("state", "build_verified"))

    def mut_stage_gone(l, r, s):
        (s.parent / "repo" / stage_rel).unlink()

    def mut_stage_windows_cell(l, r, s):
        edit_claim(s, stage_rel, lambda d: d.__setitem__("cell", "windows+gfx1100"))

    def mut_text_claim_gone(l, r, s):
        (s / "qualifications" / "stages" / "text_gemma4_hip_linux_gfx1201.json").unlink()

    def mut_text_claim_other_cell(l, r, s):
        l["tables"]["added_stage_claims"][0]["cell"] = "windows+gfx1100"

    def mut_text_claim_unread(l, r, s):
        log = s / "core_stderr.log"
        log.write_text(log.read_text(encoding="utf-8").replace('"text.gemma4": "e2e_verified"', '"text.gemma4": "build_verified"'), encoding="utf-8")

    text_faults = [
        ("a session-granted text stage claim that is not the file the core read", mut_text_claim_gone, "text.gemma4 stage claim the core was given"),
        ("a session-granted text stage claim for the Windows cell", mut_text_claim_other_cell, "text.gemma4 stage claim the core was given"),
        ("a core that did not load the session's text stage claim", mut_text_claim_unread, "claim for its text.gemma4 stage"),
    ]
    for name, mutate, needle in text_faults:
        tried += 1
        with tempfile.TemporaryDirectory(prefix="linux_cell_amdtmut_", dir=scratch) as tmp:
            legs, refs, clips, session, repo = build("amdtmut", tmp, False, text_stage_claim=True)
            mutate(legs, refs, session)
            verdict, _ = judge(legs, session, refs, clips, repo)
            hit = [c for c in verdict.failed if needle.lower() in c["name"].lower()]
            if not verdict.failed or not hit:
                missed += 1
                print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict.failed][:4]})")
            else:
                print(f"  caught: {name}")

    faults = [
        ("a core process whose evicted VRAM read above zero", mut_core_evicted, "evicted VRAM read 0.0", False),
        ("a last job whose core process had VRAM evicted", mut_last_job_evicted, "evicted VRAM read 0.0", False),
        ("a core process whose evicted figure the kernel did not report", mut_core_unreported, "evicted VRAM read 0.0", False),
        ("a core process the poll never saw on the card", mut_core_not_polled, "evicted VRAM read 0.0", False),
        ("a core process read once (a reading too short to mean anything)", mut_core_few_samples, "evicted VRAM read 0.0", False),
        ("a job with no per-process record at all", mut_no_process_record, "evicted VRAM read 0.0", False),
        ("a worker process that had VRAM evicted", mut_worker_evicted, "no other process", False),
        ("a record with no guard evidence at all (the worker's events were not summarised)", mut_guard_absent, "gateway's own guard judged the spill live", False),
        ("a record with no guard evidence at all: the armed-on-the-core check too", mut_guard_absent, "guard was armed on the core", False),
        ("a guard that was armed and never given a reading of the core", mut_guard_unmeasured, "guard was armed on the core", False),
        ("a job the guard was never armed for", mut_guard_unarmed, "guard was armed on the core", False),
        ("a guard that breached", mut_guard_breach, "guard was armed on the core", False),
        ("a guard that saw a reading over the bar and then recovered", mut_guard_over_then_clean, "guard was armed on the core", False),
        ("a guard that spoke twice in a whole job", mut_guard_few, "guard was armed on the core", False),
        ("a guard that stayed awaiting for the whole job", mut_guard_never_clean, "guard was armed on the core", False),
        ("a guard whose last word was not clean", mut_guard_last_not_clean, "guard was armed on the core", False),
        ("a guard that saw evicted VRAM of the core", mut_guard_core_evicted, "guard was armed on the core", False),
        ("a guard that was never given an evicted figure of the core", mut_guard_core_unreported, "guard was armed on the core", False),
        ("a job in which the spill was not judged for a stretch", mut_spill_unjudged, "gateway's own guard judged the spill live", False),
        ("a worker that judged another figure (amd-gtt)", mut_spill_wrong_figure, "gateway's own guard judged the spill live", False),
        ("a worker whose events name no figure", mut_spill_no_figure, "gateway's own guard judged the spill live", False),
        ("a worker whose judged spill read above zero", mut_worker_spill, "gateway's own guard judged the spill live", False),
        ("a worker whose judged spill was never read", mut_worker_spill_unread, "gateway's own guard judged the spill live", False),
        ("a worker whose events carried an evicted figure the kernel did not report", mut_evicted_unreported, "gateway's own guard judged the spill live", False),
        ("a gateway still on the pinned shared-memory formula", mut_accounting_pinned, "judges the spill by evicted VRAM", False),
        ("a gateway that kept the 256 MiB floor", mut_floor_left, "judges the spill by evicted VRAM", False),
        ("a gateway that kept the 256 MiB allowance", mut_allowance_left, "judges the spill by evicted VRAM", False),
        ("a gateway whose health does not name the rule", mut_accounting_absent, "judges the spill by evicted VRAM", False),
        ("a worker that reports an NVIDIA CUDA card on the AMD cell", mut_nvidia_report, "derives from its report", False),
        ("a worker that reports another AMD card (gfx1100)", mut_other_amd_card, "derives from its report", False),
        ("a core result that names the nvidia vendor", mut_result_vendor, "on the HIP device", False),
        ("a core whose ready line names the cuda backend", mut_ready_cuda, "core_ready line names", False),
        ("a record that hashed the plugin under the CUDA key", mut_plugin_key, "hip plugin and the core binary", False),
        ("a staging ring mapped into the device's address space", mut_host_mapped, "one host allocation", False),
        ("a host allocation in the CUDA plugin's file", mut_host_cuda_site, "one host allocation", False),
        ("a plugin that calls managed allocation", mut_host_managed, "no managed-memory", False),
        ("a job that held int8 rows under a w8a16 baseline", mut_int8_rows, "decoded weights (W8A16)", False),
        ("no repository claim file for the AMD cell", mut_claim_gone, "carries this family's claim", True),
        ("a repository claim for the CUDA backend under the AMD cell's name", mut_claim_cuda, "carries this family's claim", True),
        ("a repository claim for another cell", mut_claim_other_cell, "carries this family's claim", True),
        ("a repository claim below the minimum", mut_claim_low, "carries this family's claim", True),
        ("no repository stage claim for the AMD cell", mut_stage_gone, "text stage claim", True),
        ("a repository stage claim for the Windows cell", mut_stage_windows_cell, "text stage claim", True),
    ]
    for name, mutate, needle, on_repo in faults:
        tried += 1
        with tempfile.TemporaryDirectory(prefix="linux_cell_amdmut_", dir=scratch) as tmp:
            legs, refs, clips, session, repo = build("amdmut", tmp, on_repo)
            mutate(legs, refs, session)
            verdict, _ = judge(legs, session, refs, clips, repo)
            hit = [c for c in verdict.failed if needle.lower() in c["name"].lower()]
            if not verdict.failed or not hit:
                missed += 1
                print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict.failed][:4]})")
            else:
                print(f"  caught: {name}")
    # ---- image to video on the AMD cell: the picture plan's own baseline file (ltx25_i2v_gfx1201_v1.json) as a synthetic session, the stage claims named for the cell. The picture checks
    # are the one set of group 11 the NVIDIA self-test guards; what this block adds is that they hold on the hip profile (the claim files' names, the cell, the numerics, the
    # amdgpu figures, the guard's verdicts) and that a stage claim that is not this cell's is refused.
    real_decode = globals()["decode_rgb"]

    def fake_decode(path, frame=None):
        return FAKE_PIXELS.get((str(path), frame))

    def pic_build(tmp_dir: str, on_repo: bool):
        legs_p, refs_p, clips_p, session_p, repo_p = synthetic(Path(tmp_dir), pictures=True, backend="hip")
        if on_repo:
            repo_mode(legs_p, session_p)
        return legs_p, refs_p, clips_p, session_p, repo_p

    def edit_pic_claim(s, name, edit):
        path = s.parent / "repo" / "native" / "qualification" / "stages" / f"{name}_hip_linux_gfx1201.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        edit(doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def mut_pic_low(l, r, s):
        edit_pic_claim(s, "ltx_first_frame", lambda d: d.__setitem__("state", "build_verified"))

    def mut_pic_other_cell(l, r, s):
        edit_pic_claim(s, "ltx_last_frame", lambda d: d.__setitem__("cell", "windows+gfx1100"))

    def mut_pic_cuda_backend(l, r, s):
        edit_pic_claim(s, "ltx_first_frame", lambda d: d.__setitem__("backend", "cuda"))

    def mut_pic_no_receipts(l, r, s):
        edit_pic_claim(s, "ltx_last_frame", lambda d: d.__setitem__("receipts", []))

    def mut_pic_gone(l, r, s):
        (s.parent / "repo" / "native" / "qualification" / "stages" / "ltx_last_frame_hip_linux_gfx1201.json").unlink()

    def mut_pic_cuda_named(l, r, s):
        stages = s.parent / "repo" / "native" / "qualification" / "stages"
        (stages / "ltx_first_frame_hip_linux_gfx1201.json").rename(stages / "ltx_first_frame_cuda.json")

    def mut_pic_session_claim_cuda_named(l, r, s):
        stages = s / "qualifications" / "stages"
        (stages / "ltx_first_frame_hip_linux_gfx1201.json").rename(stages / "ltx_first_frame_cuda.json")

    def mut_pic_ready_unsaid(l, r, s):
        log = s / "core_stderr.log"
        log.write_text(log.read_text(encoding="utf-8").replace(', "ltx.first_frame": "e2e_verified"', ""), encoding="utf-8")

    def mut_pic_held_wrong(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["conditioning"]["first_frame"]["held_at_latent_frame"] = 1

    def mut_pic_w8a8_under_w8a16(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["ltx_layers"] = {"int8_rows": 7000, "decoded": 1400}

    pic_faults = [
        ("a repository first-frame stage claim below the minimum (AMD picture session)", mut_pic_low, "carries the core's ltx.first_frame stage claim", True),
        ("a repository last-frame stage claim for the Windows cell (AMD picture session)", mut_pic_other_cell, "carries the core's ltx.last_frame stage claim", True),
        ("a repository first-frame stage claim for the CUDA backend under the AMD cell's name", mut_pic_cuda_backend, "carries the core's ltx.first_frame stage claim", True),
        ("a repository last-frame stage claim that cites no receipt (AMD picture session)", mut_pic_no_receipts, "carries the core's ltx.last_frame stage claim", True),
        ("no repository last-frame stage claim file for the AMD cell", mut_pic_gone, "carries the core's ltx.last_frame stage claim", True),
        ("a repository first-frame stage claim file named for CUDA only", mut_pic_cuda_named, "carries the core's ltx.first_frame stage claim", True),
        ("a session-local first-frame stage claim named for CUDA only", mut_pic_session_claim_cuda_named, "ltx.first_frame stage", False),
        ("a core whose ready line says nothing of ltx.first_frame (AMD picture session)", mut_pic_ready_unsaid, "ltx.first_frame stage is at or above", False),
        ("a first frame held at latent frame 1 (AMD picture session)", mut_pic_held_wrong, "latent frame 0", False),
        ("int8 rows held under the AMD picture baseline's w8a16", mut_pic_w8a8_under_w8a16, "decoded weights (W8A16)", False),
    ]
    globals()["decode_rgb"] = fake_decode
    try:
        for label, on_repo in (("the session's own stage claims", False), ("the repository's committed stage claims", True)):
            with tempfile.TemporaryDirectory(prefix="linux_cell_amdpic_", dir=scratch) as tmp:
                legs, refs, clips, session, repo = pic_build(tmp, on_repo)
                verdict, _ = judge(legs, session, refs, clips, repo)
                if verdict.failed:
                    missed += 1
                    print(f"SELF-TEST FAIL: the clean AMD image-to-video session on {label} does not pass:")
                    for c in verdict.failed:
                        print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                else:
                    print(f"clean AMD image-to-video session (hip, linux+gfx1201, the plan's eight jobs, W8A16) on {label}: PASS ({len(verdict.checks)} checks)")
        for name, mutate, needle, on_repo in pic_faults:
            tried += 1
            with tempfile.TemporaryDirectory(prefix="linux_cell_amdpicmut_", dir=scratch) as tmp:
                legs, refs, clips, session, repo = pic_build(tmp, on_repo)
                mutate(legs, refs, session)
                verdict, _ = judge(legs, session, refs, clips, repo)
                hit = [c for c in verdict.failed if needle.lower() in c["name"].lower()]
                if not verdict.failed or not hit:
                    missed += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict.failed][:4]})")
                else:
                    print(f"  caught: {name}")
    finally:
        globals()["decode_rgb"] = real_decode
    # ---- the pixel route on the AMD cell: the same plan from ltx25_i2v_pixels_gfx1201_v1.json as a synthetic session (the gateway prepares the pictures as pixels, the core's own
    # encoder encodes them and nothing is staged), the picture-stage claim named for the cell. The pixel route's group-11 checks are the ones the NVIDIA self-test guards; this block
    # adds that they hold on the hip profile and that a picture-stage claim that is not this cell's is refused.
    def pix_build(tmp_dir: str, on_repo: bool):
        legs_p, refs_p, clips_p, session_p, repo_p = synthetic(Path(tmp_dir), pictures=True, backend="hip", picture_route="core")
        if on_repo:
            repo_mode(legs_p, session_p)
        return legs_p, refs_p, clips_p, session_p, repo_p

    def edit_pix_claim(s, edit):
        path = s.parent / "repo" / "native" / "qualification" / "stages" / "ltx_picture_encode_hip_linux_gfx1201.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        edit(doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def mut_pix_low(l, r, s):
        edit_pix_claim(s, lambda d: d.__setitem__("state", "build_verified"))

    def mut_pix_other_cell(l, r, s):
        edit_pix_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

    def mut_pix_cuda_backend(l, r, s):
        edit_pix_claim(s, lambda d: d.__setitem__("backend", "cuda"))

    def mut_pix_no_receipts(l, r, s):
        edit_pix_claim(s, lambda d: d.__setitem__("receipts", []))

    def mut_pix_gone(l, r, s):
        (s.parent / "repo" / "native" / "qualification" / "stages" / "ltx_picture_encode_hip_linux_gfx1201.json").unlink()

    def mut_pix_cuda_named(l, r, s):
        stages = s.parent / "repo" / "native" / "qualification" / "stages"
        (stages / "ltx_picture_encode_hip_linux_gfx1201.json").rename(stages / "ltx_picture_encode_cuda.json")

    def mut_pix_session_claim_cuda_named(l, r, s):
        stages = s / "qualifications" / "stages"
        (stages / "ltx_picture_encode_hip_linux_gfx1201.json").rename(stages / "ltx_picture_encode_cuda.json")

    def mut_pix_ready_unsaid(l, r, s):
        log = s / "core_stderr.log"
        log.write_text(log.read_text(encoding="utf-8").replace(', "ltx.picture_encode": "e2e_verified"', ""), encoding="utf-8")

    def mut_pix_encoder_f32(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["conditioning"]["encoder"]["activation"] = "f32"

    def mut_pix_encoder_on_worker(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["component_routes"]["video_vae_encoder"] = "python_compatibility"

    def mut_pix_cache_entry(l, r, s):
        l["picture_cache"]["entries_after"].append({"key": "a1" * 8, "files": {}})

    def mut_pix_source_staged(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["conditioning"]["first_frame"]["source"] = "staged_latent"

    def mut_pix_int8_rows(l, r, s):
        job_of(l, "c1")["final_event"]["result"]["ltx_layers"] = {"int8_rows": 7000, "decoded": 1400}

    pix_faults = [
        ("a repository picture-stage claim below the minimum (AMD pixel session)", mut_pix_low, "carries the core's ltx.picture_encode stage claim", True),
        ("a repository picture-stage claim for the Windows cell (AMD pixel session)", mut_pix_other_cell, "carries the core's ltx.picture_encode stage claim", True),
        ("a repository picture-stage claim for the CUDA backend under the AMD cell's name", mut_pix_cuda_backend, "carries the core's ltx.picture_encode stage claim", True),
        ("a repository picture-stage claim that cites no receipt (AMD pixel session)", mut_pix_no_receipts, "carries the core's ltx.picture_encode stage claim", True),
        ("no repository picture-stage claim file for the AMD cell", mut_pix_gone, "carries the core's ltx.picture_encode stage claim", True),
        ("a repository picture-stage claim file named for CUDA only", mut_pix_cuda_named, "carries the core's ltx.picture_encode stage claim", True),
        ("a session-local picture-stage claim named for CUDA only", mut_pix_session_claim_cuda_named, "ltx.picture_encode stage", False),
        ("a core whose ready line says nothing of ltx.picture_encode (AMD pixel session)", mut_pix_ready_unsaid, "ltx.picture_encode stage is at or above", False),
        ("a core that encoded the pictures in float32 where its log says bfloat16 (AMD pixel session)", mut_pix_encoder_f32, "encoded the job's 1 picture(s) itself", False),
        ("a receipt that routes the video encoder to the worker (AMD pixel session)", mut_pix_encoder_on_worker, "encoded the job's 1 picture(s) itself", False),
        ("an entry in the picture cache after a pixel session (AMD)", mut_pix_cache_entry, "holds no entry after the session", False),
        ("a first frame whose receipt says the latents were staged (AMD pixel session)", mut_pix_source_staged, "from the latents of its own encoder", False),
        ("int8 rows held under the AMD pixel baseline's w8a16", mut_pix_int8_rows, "decoded weights (W8A16)", False),
    ]
    globals()["decode_rgb"] = fake_decode
    try:
        for label, on_repo in (("the session's own stage claim", False), ("the repository's committed stage claim", True)):
            with tempfile.TemporaryDirectory(prefix="linux_cell_amdpix_", dir=scratch) as tmp:
                legs, refs, clips, session, repo = pix_build(tmp, on_repo)
                verdict, _ = judge(legs, session, refs, clips, repo)
                if verdict.failed:
                    missed += 1
                    print(f"SELF-TEST FAIL: the clean AMD image-to-video session on the core's picture stage, on {label}, does not pass:")
                    for c in verdict.failed:
                        print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                else:
                    print(f"clean AMD image-to-video session on the core's picture stage (hip, linux+gfx1201, the plan's eight jobs, W8A16) on {label}: PASS ({len(verdict.checks)} checks)")
        for name, mutate, needle, on_repo in pix_faults:
            tried += 1
            with tempfile.TemporaryDirectory(prefix="linux_cell_amdpixmut_", dir=scratch) as tmp:
                legs, refs, clips, session, repo = pix_build(tmp, on_repo)
                mutate(legs, refs, session)
                verdict, _ = judge(legs, session, refs, clips, repo)
                hit = [c for c in verdict.failed if needle.lower() in c["name"].lower()]
                if not verdict.failed or not hit:
                    missed += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict.failed][:4]})")
                else:
                    print(f"  caught: {name}")
    finally:
        globals()["decode_rgb"] = real_decode
    # The AMD picture baseline is the NVIDIA picture plan's file with this cell's own backend, cell and numerics: the workloads (prompt, pictures, sizes, seed), the plan, the stage
    # claims, the text route and the bounds other than the PSNR bars (which this card's own clips set) are the same, so the two cells' picture sessions compare job for job.
    tried += 1
    pic_nv = json.loads((REPO / "tools" / "baselines" / "ltx25_i2v_sm120_v1.json").read_text(encoding="utf-8"))
    pic_amd = json.loads((REPO / "tools" / "baselines" / "ltx25_i2v_gfx1201_v1.json").read_text(encoding="utf-8"))

    def shared_pic(doc: dict) -> dict:
        out = {k: val for k, val in doc.items() if k not in ("version", "what", "reference", "numerics", "cell", "backend", "bounds")}
        out["bounds"] = {k: val for k, val in doc["bounds"].items() if k not in ("first_frame_psnr_db", "last_frame_psnr_db", "psnr_note")}
        return out
    if (shared_pic(pic_nv) != shared_pic(pic_amd) or pic_amd.get("numerics") != {"ltx_linear": "w8a16"} or pic_amd.get("cell") != "linux+gfx1201" or pic_amd.get("backend") != "hip"
            or pic_amd.get("stage_claims") != ["ltx.first_frame", "ltx.last_frame"] or pic_amd.get("text_route") != "core" or pic_amd.get("version") != 1
            or not all(isinstance((pic_amd.get("bounds") or {}).get(k), (int, float)) for k in ("first_frame_psnr_db", "last_frame_psnr_db"))):
        missed += 1
        print("  NOT CAUGHT: the AMD picture baseline is not the NVIDIA picture plan's workloads, plan, stage claims and bounds with this cell's own backend, numerics and PSNR bars")
    else:
        print("  helper ok: the AMD picture baseline is the NVIDIA picture plan's workloads, plan, stage claims and bounds, with the hip backend, the linux+gfx1201 cell, W8A16 and its own PSNR bars")
    # The AMD cell's baseline is the NVIDIA cell's version 4 on this card: the plan, the workloads, the bounds and the route are the same file's, so the two cells' sessions
    # are comparable job for job; the backend, the cell, the numerics (this card's own default) and the stage claim it earns are its own.
    tried += 1
    v4_doc = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v4_w8a8.json").read_text(encoding="utf-8"))
    amd_doc = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_gfx1201_v1.json").read_text(encoding="utf-8"))

    def shared(doc: dict) -> dict:
        return {k: val for k, val in doc.items() if k not in ("version", "what", "reference", "numerics", "cell", "backend", "stage_claims")}
    if (shared(v4_doc) != shared(amd_doc) or amd_doc.get("numerics") != {"ltx_linear": "w8a16"} or amd_doc.get("cell") != "linux+gfx1201"
            or amd_doc.get("backend") != "hip" or amd_doc.get("stage_claims") != ["text.gemma4"] or amd_doc.get("version") != 1):
        missed += 1
        print("  NOT CAUGHT: the AMD baseline is not the NVIDIA version 4's plan, workloads, bounds and route with this cell's own backend, numerics and stage claim")
    else:
        print("  helper ok: the AMD baseline is the NVIDIA version 4's plan, workloads, bounds and route, with the hip backend, the linux+gfx1201 cell, W8A16 and the text stage's claim")
    # Version 2 of the AMD cell's baseline is its version 1 with the numerics named W8A8 (what the core's Auto picks on this card since M1-021 and M1-022) and nothing else changed:
    # the plan, the workloads, the bounds, the route, the cell, the backend and the stage claim are version 1's, so the two versions' sessions compare job for job.
    tried += 1
    amd_v2 = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_gfx1201_v2_w8a8.json").read_text(encoding="utf-8"))
    if (shared(amd_v2) != shared(amd_doc) or amd_v2.get("numerics") != {"ltx_linear": "w8a8"} or amd_v2.get("version") != 2 or amd_v2.get("cell") != "linux+gfx1201"
            or amd_v2.get("backend") != "hip" or amd_v2.get("stage_claims") != ["text.gemma4"] or "numerics" not in amd_v2):
        missed += 1
        print("  NOT CAUGHT: the AMD baseline of version 2 is not version 1's plan, workloads, bounds, route, cell, backend and stage claim with its numerics named W8A8")
    else:
        print("  helper ok: the AMD baseline of version 2 is version 1's plan, workloads, bounds and route with its numerics named (w8a8)")
    # The AMD picture baselines of version 2 are their version 1 with the numerics named W8A8 and nothing else changed (the workloads, the plan, the bounds with the PSNR bars, the
    # route, the cell, the backend and the claims), so the two versions' sessions compare job for job.
    tried += 1
    pic_pairs = (("ltx25_i2v_gfx1201_v1", "ltx25_i2v_gfx1201_v2_w8a8"), ("ltx25_i2v_pixels_gfx1201_v1", "ltx25_i2v_pixels_gfx1201_v2_w8a8"))
    pic_drift = []

    def pic_body(doc: dict) -> dict:
        out = {k: val for k, val in doc.items() if k not in ("version", "what", "reference", "numerics", "bounds")}
        out["bounds"] = {k: val for k, val in doc["bounds"].items() if k != "psnr_note"}
        return out
    for v1_name, v2_name in pic_pairs:
        d1 = json.loads((REPO / "tools" / "baselines" / f"{v1_name}.json").read_text(encoding="utf-8"))
        d2 = json.loads((REPO / "tools" / "baselines" / f"{v2_name}.json").read_text(encoding="utf-8"))
        if pic_body(d1) != pic_body(d2) or d2.get("numerics") != {"ltx_linear": "w8a8"} or d1.get("numerics") != {"ltx_linear": "w8a16"} or d2.get("version") != 2:
            pic_drift.append(v2_name)
    if pic_drift:
        missed += 1
        print(f"  NOT CAUGHT: the AMD picture baseline(s) of version 2 {pic_drift} are not version 1's workloads, plan, bounds, route, cell and claims with the numerics named W8A8")
    else:
        print("  helper ok: the AMD picture baselines of version 2 are version 1's workloads, plan, bounds and route with the numerics named (w8a8)")
    # The names of the claim files are one rule in two places: the session writes the session-local ones, the judge reads the committed ones.
    tried += 1
    spec = importlib.util.spec_from_file_location("linux_cell_session_for_tags", Path(__file__).with_name("linux_cell_session.py"))
    session_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = session_module
    spec.loader.exec_module(session_module)
    tags = {(b, c): (session_module.claim_tag(b, c), profile_of(b, c)["claim_tag"]) for b, c in (("cuda", "linux+sm120+single"), ("hip", "linux+gfx1201"), ("hip", "windows+gfx1100"))}
    if any(a != b for a, b in tags.values()) or tags[("cuda", "linux+sm120+single")][0] != "cuda" or tags[("hip", "linux+gfx1201")][0] != "hip_linux_gfx1201":
        missed += 1
        print(f"  NOT CAUGHT: the session driver and the judge name the claim files differently: {tags}")
    else:
        print("  helper ok: the session driver and the judge name the claim files alike (cuda, hip_linux_gfx1201)")
    return tried, missed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs")
    ap.add_argument("--reference", action="append", default=[], help="WORKLOAD=RECEIPT of the direct-drive run (cuda_ltx25_distilled_run_test)")
    ap.add_argument("--reference-clip", action="append", default=[], help="WORKLOAD=FILE: the clip the direct-drive run kept")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is required (or --self-test)")
    legs_path = Path(args.legs).resolve()
    legs = json.loads(legs_path.read_text(encoding="utf-8"))
    pairs = [item.split("=", 1) for item in args.reference] or [[k, v] for k, v in (legs.get("references") or {}).items()]
    references = {wl: read_reference(ref, REPO) for wl, ref in pairs}
    reference_clips = dict(item.split("=", 1) for item in args.reference_clip)
    verdict, readings = judge(legs, legs_path.parent, references, reference_clips, REPO)
    print_report(verdict, readings)
    if not args.no_receipt:
        path = write_receipt(legs, legs_path, verdict, readings, references, REPO)
        print(f"\nreceipt {path.relative_to(REPO)}")
    return 0 if not verdict.failed else 1


if __name__ == "__main__":
    sys.exit(main())
