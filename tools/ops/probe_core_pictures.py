"""The gateway's half of the core's own picture stage (capability ltx.picture_encode, IPC 1.7), on the CPU with no model, no card and no core.

The core encodes a job's pictures itself (native/core: ltx25::encode_job_pictures, the video VAE encoder with the checkpoint's own padding) from prepared pixels, so the
gateway no longer starts a child that holds an encoder. What stays here is image work (``app/engine/picture_pixels.py``: upright, RGB, resized as the engine resizes,
normalised; Pillow and numpy, no torch). This probe holds the contract that makes that safe:

  A. the core's source: the capability name the gateway reads is the name the core advertises, the families that carry the stage are the families the gateway prepares
     pictures for, the tensors' names and the fields' names are the core's, and the door's rules the gateway keeps (both pictures or none, never beside a staged latent) are
     the core's own words;
  B. the preparation (no torch): shape, dtype and range of the two stages, stage 2 holding the picture's own 8-bit values, a start picture's half-size stage made of whole 8-bit
     values and an end picture's the mean of 2 x 2 blocks, a phone's rotated picture upright, every picture mode, the sizes it refuses, the file the core reads;
  C. the engine's own functions beside the module (torch, CPU): the start picture's two stages are the engine's ``load_image_conditioning`` element for element; the end picture's
     are too, but for the half-size stage's last float32 bits, which depend on torch's build and thread count and are held to one bfloat16 step; the divide-by-127.5 versus
     multiply-by-the-reciprocal difference a card makes is counted (one level of 256), not hidden;
  D. the route decision on both Linux cells: the picture stage takes first and last frames when its claim reaches the minimum or the owner asks (ZETHUS_PICTURE_CORE=1), 0 keeps
     them off it, every other input the core refuses is not taken, with its reason;
  E. who gets the pixels: an LTX 2.5 family's job with a picture, on a core that advertised the stage and is taken at the state or the word;
  F. the pre-stage: one file per picture under the job's directory, the receipt's facts, the clock folded into the job's one pre-stage breakdown, every refusal named;
  G. the dispatch through a mock core: the spec carries the pixels beside the pictures and no staged latent, no encoder child is started, the core is handed nothing for a picture the
     preparation refuses; with the stage not taken the job ends at the dispatch (the staged-latent route is gone: nothing on this side encodes a picture); the row's text
     stage is the core's own (text.gemma4: the prompt goes as token ids from a stand-in for core_text_prestage, no staged states), and a core that does not advertise it
     ends the job by name;
  H. mutants: each guard removed turns a check red.

Run:  python tools/ops/probe_core_pictures.py        (stdlib + numpy + Pillow; torch for the engine's legs C, skipped without it, as without the engine's dependencies)
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

for name in ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_LAST_FRAME_CORE", "ZETHUS_PICTURE_CORE", "ZETHUS_TEXT_CACHE", "ZETHUS_TEXT_CACHE_MB",
             "ZETHUS_GEMMA_CORE"):
    os.environ.pop(name, None)
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-corepictures-{os.getpid()}"       # the mock core's endpoints (read when the ipc package is imported)

import numpy as np                                                  # noqa: E402
from PIL import Image                                               # noqa: E402

from app.engine import engine_bridge as bridge, picture_pixels as pixels   # noqa: E402
from app.engine.ipc import routing, staging                         # noqa: E402

assert "torch" not in sys.modules, "the gateway side, and the preparation in particular, must stay torch-free"

CHECKS = {"pass": 0, "fail": 0}
LTX_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"       # resolve_family() takes the checkpoint's id, not the family's
NVIDIA = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "total_vram_mb": 16303}
AMD_9070 = {"backend": "rocm", "device": "AMD Radeon RX 9070 XT", "gpu": "AMD Radeon RX 9070 XT", "arch": "gfx1201"}
CELLS = (("NVIDIA 5070 Ti", NVIDIA, "linux+sm120+single"), ("AMD 9070 XT", AMD_9070, "linux+gfx1201"))
B64 = base64.b64encode(b"\x89PNG-probe").decode()
STAGE = routing.PICTURE_ENCODE_CAPABILITY
FAMILY_CAPS = {"model.ltx25_distilled": "e2e_verified"}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


class _Env:
    """Environment variables set to values (or removed, for None) for a block: ``_Env(ZETHUS_PICTURE_CORE="1")``."""

    def __init__(self, **values):
        self.values, self.saved = values, {}

    def __enter__(self):
        for key, value in self.values.items():
            self.saved[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def picture(width: int, height: int, seed: int = 7) -> Image.Image:
    """A picture with edges, gradients and noise: structure the resizes have something to say about."""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:height, 0:width]
    base = np.stack([(xs / width) * 255, (ys / height) * 255, ((xs + ys) / (width + height)) * 255], axis=-1)
    base += rng.normal(0, 14, base.shape)
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.ellipse((width // 5, height // 4, width // 2, height * 3 // 4), outline=(250, 250, 20), width=3)
    draw.rectangle((width // 2, height // 6, width * 9 // 10, height // 2), fill=(20, 80, 200))
    draw.line((0, height - 1, width - 1, 0), fill=(255, 255, 255), width=2)
    return image


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def bf16_round(values: np.ndarray) -> np.ndarray:
    """float32 values rounded to bfloat16 (round to nearest even) and back, in numpy: the rounding the encoder's activation type applies."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16).astype(np.uint32)
    return rounded.view(np.float32)


def _golden_tool():
    """native/tools/picture_pixels_golden.py, loaded by path (it is a tool, not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("picture_pixels_golden", ROOT / "native" / "tools" / "picture_pixels_golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_golden_check(module) -> tuple[int, str]:
    """The tool's --check: its exit code and what it said on stderr."""
    import contextlib
    said = io.StringIO()
    with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
        code = module.main(["--check"])
    return code, said.getvalue().strip()


# ------------------------------------------------------------------------------------------------ A. the core's source
def section_core_source() -> None:
    engine = read(ROOT / "native/core/src/ipc_engine.cpp")
    header = read(ROOT / "native/core/include/zethus/core/ipc/engine.hpp")
    cli = read(ROOT / "native/core/src/cli.cpp")
    stage = read(ROOT / "native/core/src/ltx25_picture_stage.cpp")
    name = re.search(r'kPictureStageName\s*=\s*"([^"]+)"', header)
    check("the capability the gateway reads is the name the core advertises and claims", bool(name) and name.group(1) == routing.PICTURE_ENCODE_CAPABILITY
          == bridge.CORE_PICTURE_CAPABILITY == "ltx.picture_encode", str(name.group(1) if name else None))
    check("the core advertises it through capabilities() and prints its state in the ready line", "kPictureStageName" in engine and "kPictureStageName" in cli)
    families = re.search(r"bool has_core_picture_stage\(std::string_view family\) \{(.*?)\n\}", engine, re.S)
    body = families.group(1) if families else ""
    check("the families that carry the stage are the LTX ones (distilled and uncensored), as core_pictures_wanted's startswith('ltx25')",
          '"ltx25_distilled"' in body and '"ltx25_uncensored"' in body and "h3" not in body, body.strip()[:140])
    check("the tensors the core reads are the names the module writes", re.findall(r'read_stage\("(stage_\d)"', stage) == list(pixels.STAGES) and pixels.STAGES == ("stage_1", "stage_2"),
          str(re.findall(r'read_stage\("(stage_\d)"', stage)))
    check("the core reads each stage at the size the module writes it: stage 1 half the served size, stage 2 the whole of it",
          'read_stage("stage_1", height / 2, width / 2)' in stage and 'read_stage("stage_2", height, width)' in stage
          and pixels.stage_sizes(832, 480) == {"stage_1": [416, 240], "stage_2": [832, 480]})
    two = engine[engine.index("std::string validate_two_stage_job"):engine.index("std::string validate_h3_job")]
    for sentence in ("a job's pictures are encoded together by one route: image_end carries prepared pixels, so image_start must carry first_frame_pixels as well",
                     "a job's pictures are encoded together by one route: image_start carries prepared pixels, so image_end must carry end_frame_pixels as well",
                     "which this job does not carry"):
        check(f"the core's own words are in validate_two_stage_job: {sentence[:70]}", sentence in two)
    check("the core takes the pixels of a picture only beside that picture's own reference (image_start / image_end)",
          'spec.first_frame_latent, "first_frame_latent", spec.image_start, "image_start"' in two and 'spec.end_frame_latent, "end_frame_latent", spec.image_end, "image_end"' in two)
    check("the module's file names are the ones the proto documents", "first_frame_pixels" in read(ROOT / "backend/app/engine/ipc/proto/zethus_ipc.proto")
          and pixels.FIRST_FRAME_PIXELS_FILE == "first_frame_pixels.safetensors" and pixels.END_FRAME_PIXELS_FILE == "end_frame_pixels.safetensors")
    shipped = json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))
    declared = {(e["family"], e.get("capability_cell")): (bool((e.get("accepts") or {}).get("first_frame")), bool((e.get("accepts") or {}).get("last_frame"))) for e in shipped["routes"]}
    check("the two Linux cells' distilled entries and the RTX 5070 Ti's uncensored entry declare both frames: the picture stage takes both pictures, so it needs both declared (no other entry does)",
          sorted(k for k, v in declared.items() if v == (True, True)) == [("ltx25_distilled", "linux+gfx1201"), ("ltx25_distilled", "linux+sm120+single"), ("ltx25_uncensored", "linux+sm120+single")]
          and not any(v != (True, True) and any(v) for v in declared.values()), str(declared))
    # the file itself: the core's reader test reads a fixture the gateway's writer made (native/tools/picture_pixels_golden.py), from the formulas the tool states
    golden = _golden_tool()
    code, said = _run_golden_check(golden)
    check("the fixture the core's reader test reads is what the gateway's writer makes now, byte for byte (native/tools/picture_pixels_golden.py --check)", code == 0, said)
    reader_test = read(ROOT / "native/tests/models/ltx25_picture_stage_test.cpp")
    check("the core's test checks the fixture against the formulas the tool wrote it from, at the tool's size",
          "(53 * y + 29 * x + 101 * c + 7) % 256" in reader_test and "(37 * y + 11 * x + 83 * c) % 256" in reader_test
          and (golden.level_1(1, 2, 1), golden.level_2(3, 5, 2)) == ((53 + 58 + 101 + 7) % 256, (111 + 55 + 166) % 256) and (golden.HEIGHT, golden.WIDTH) == (4, 6)
          and "read_staged_pixels(path, 4, 6)" in reader_test and "picture_pixels_gateway.safetensors" in reader_test)


# ------------------------------------------------------------------------------------------------ B. the preparation
def section_preparation() -> None:
    # sizes: a landscape picture whose shape is not the served shape, and a portrait one
    for label, size, served, last in (("a start picture, 768x480 at 512x320", (768, 480), (512, 320), False), ("an end picture, 768x480 at 512x320", (768, 480), (512, 320), True),
                                      ("a start picture, a portrait 500x700 at 320x512", (500, 700), (320, 512), False), ("an end picture, a portrait 500x700 at 320x512", (500, 700), (320, 512), True),
                                      ("a start picture smaller than the served size, 40x30 at 128x64", (40, 30), (128, 64), False)):
        data = png(picture(*size))
        out = pixels.prepare_picture_pixels(data, served[0], served[1], last=last)
        w, h = served
        check(f"{label}: stage 1 is float32 [1, {h // 2}, {w // 2}, 3] and stage 2 float32 [1, {h}, {w}, 3]",
              out["stage_1"].shape == (1, h // 2, w // 2, 3) and out["stage_2"].shape == (1, h, w, 3) and out["stage_1"].dtype == out["stage_2"].dtype == np.float32
              and out["stage_1"].flags["C_CONTIGUOUS"] and out["stage_2"].flags["C_CONTIGUOUS"], f"{out['stage_1'].shape} {out['stage_2'].shape}")
        check(f"{label}: every value is finite and inside [-1, 1] (the range the core's reader insists on)",
              all(bool(np.isfinite(out[s]).all()) and float(out[s].min()) >= -1.0 and float(out[s].max()) <= 1.0 for s in pixels.STAGES),
              f"{float(out['stage_2'].min())} {float(out['stage_2'].max())}")
        check(f"{label}: the receipt's facts name the picture's own size and a clock for each part",
              out["picture_size"] == list(size) and {"decode", "served", "stage_1", "normalise"} <= set(out["prepare_ms"]))
        # stage 2 is the picture resized to the served size, at its own 8-bit values (a few millionths away on the float32 scale)
        resized = np.asarray(Image.open(io.BytesIO(data)).convert("RGB").resize((w, h)))
        levels = out["stage_2"][0] * np.float32(127.5) + np.float32(127.5)
        check(f"{label}: stage 2 holds the resized picture's own 8-bit values (to within a millionth of a level)",
              bool((np.rint(levels) == resized).all()) and float(np.abs(levels - resized).max()) < 1e-3, f"{float(np.abs(levels - resized).max())}")

    # the start picture's half-size stage: whole 8-bit values from Pillow's Lanczos filter; the end picture's: the mean of each 2 x 2 block
    image = picture(768, 480)
    data = png(image)
    start = pixels.prepare_picture_pixels(data, 512, 320, last=False)
    end = pixels.prepare_picture_pixels(data, 512, 320, last=True)
    levels_start = (start["stage_1"][0] * np.float32(127.5) + np.float32(127.5)).astype(np.float64)
    check("a start picture's half-size stage is made of whole 8-bit values (the Lanczos resize runs on 8-bit values)", float(np.abs(levels_start - np.rint(levels_start)).max()) < 1e-3)
    levels_end = (end["stage_1"][0] * np.float32(127.5) + np.float32(127.5)).astype(np.float64)
    full = np.asarray(Image.open(io.BytesIO(data)).convert("RGB").resize((512, 320))).astype(np.float64)
    block_mean = full.reshape(160, 2, 256, 2, 3).mean(axis=(1, 3))
    check("an end picture's half-size stage is the mean of each 2 x 2 block of the full-size one (torch's bilinear at exactly half the size), to float32's last bits",
          float(np.abs(levels_end - block_mean).max()) < 1e-3, f"{float(np.abs(levels_end - block_mean).max())}")
    check("...which is not whole 8-bit values (the two pictures do not share a resize: the engine does not ask for the same one)",
          float(np.abs(levels_end - np.rint(levels_end)).max()) > 0.2)
    check("the two roles differ only in the half-size stage: stage 2 is the same picture either way", np.array_equal(start["stage_2"], end["stage_2"])
          and not np.array_equal(start["stage_1"], end["stage_1"]))
    again = pixels.prepare_picture_pixels(data, 512, 320, last=False)
    check("a picture prepared twice is the same bytes (nothing in the preparation is random or clocked)", all(np.array_equal(start[s], again[s]) for s in pixels.STAGES))
    flat = pixels.prepare_picture_pixels(png(Image.new("RGB", (200, 100), (10, 128, 250))), 128, 64, last=False)
    flat_end = pixels.prepare_picture_pixels(png(Image.new("RGB", (200, 100), (10, 128, 250))), 128, 64, last=True)
    check("a flat picture stays flat at both stages and both roles (no resize invents a value)",
          all(len(np.unique(v[s].reshape(-1, 3), axis=0)) == 1 for v in (flat, flat_end) for s in pixels.STAGES))

    # a phone's picture: stored sideways, tagged to be turned
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    picture(640, 360).save(buffer, "JPEG", exif=exif, quality=95)
    rotated = buffer.getvalue()
    upright = np.asarray(Image.open(io.BytesIO(rotated)).transpose(Image.Transpose.ROTATE_270).convert("RGB").resize((192, 320)))
    turned = pixels.prepare_picture_pixels(rotated, 192, 320, last=False)
    levels_turned = turned["stage_2"][0] * np.float32(127.5) + np.float32(127.5)
    check("a picture with an orientation tag is prepared upright (its size is the turned one)", turned["picture_size"] == [360, 640] and bool((np.rint(levels_turned) == upright).all()))
    sideways = np.asarray(Image.open(io.BytesIO(rotated)).convert("RGB").resize((192, 320)))
    check("...which is not the sideways picture's pixels", not bool((np.rint(levels_turned) == sideways).all()))

    # every picture mode the Studio can hand over
    base = picture(160, 96)
    for label, make in (("a grey picture", lambda: base.convert("L")), ("a palette picture", lambda: base.convert("P")),
                        ("an RGBA picture with transparency", lambda: Image.merge("RGBA", (*base.split(), Image.new("L", base.size, 90)))),
                        ("a greyscale-with-alpha picture", lambda: base.convert("LA")), ("a one-bit picture", lambda: base.convert("1"))):
        data_mode = png(make())
        got = pixels.prepare_picture_pixels(data_mode, 128, 64, last=False)
        want = np.asarray(Image.open(io.BytesIO(data_mode)).convert("RGB").resize((128, 64)))
        levels_mode = got["stage_2"][0] * np.float32(127.5) + np.float32(127.5)
        check(f"{label} is prepared as its RGB conversion, the way the worker route converts it", got["stage_2"].shape == (1, 64, 128, 3) and bool((np.rint(levels_mode) == want).all()))

    # what it refuses
    for label, size, expect in (("a width that is not a multiple of 64", (500, 320), "multiple of 64"), ("a height that is not", (512, 300), "multiple of 64"),
                                ("a zero size", (0, 0), "multiple of 64"), ("a negative size", (-64, 64), "multiple of 64")):
        try:
            pixels.prepare_picture_pixels(png(picture(64, 64)), size[0], size[1])
            said = ""
        except ValueError as exc:
            said = str(exc)
        check(f"{label} is refused by name ({size[0]}x{size[1]})", expect in said and f"{size[0]}x{size[1]}" in said, said)
    try:
        pixels.prepare_picture_pixels(b"this is not a picture" * 4, 128, 64)
        said = ""
    except Exception as exc:                                        # noqa: BLE001
        said = f"{type(exc).__name__}"
    check("bytes that are not a picture raise (Pillow's error), for the pre-stage to name", bool(said), said)

    # the file the core reads
    work = Path(tempfile.mkdtemp(prefix="core_pictures_file_", dir=os.environ.get("TMPDIR") or None))
    try:
        written = pixels.write_picture_pixels(work / "x" / pixels.FIRST_FRAME_PIXELS_FILE, start)
        head, _start = staging.read_safetensors_header(Path(written["path"]))
        back = staging.read_safetensors(Path(written["path"]))
        check("the staged file is one safetensors file of two float32 tensors, stage_1 and stage_2, shapes [1, h/2, w/2, 3] and [1, h, w, 3]",
              set(head) == {"stage_1", "stage_2"} and all(head[s]["dtype"] == "F32" for s in head) and head["stage_1"]["shape"] == [1, 160, 256, 3] and head["stage_2"]["shape"] == [1, 320, 512, 3])
        check("...whose data reads back to the arrays that were written, bit for bit", all(np.array_equal(back[s], start[s]) for s in pixels.STAGES))
        check("...and the receipt's digest is the file's", written["sha256"] == hashlib.sha256(Path(written["path"]).read_bytes()).hexdigest() and written["bytes"] == Path(written["path"]).stat().st_size)
        kept = {"stage_1": start["stage_1"], "stage_2": start["stage_2"], "other": np.zeros((1, 1, 1, 3), dtype=np.float32)}
        only = pixels.write_picture_pixels(work / "y.safetensors", kept)
        check("only the two stages are written, whatever else the dict holds", set(only["header"]) == {"stage_1", "stage_2"})
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ C. the engine's own functions beside the module
def section_engine_parity() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    try:
        import torch
    except (ImportError, OSError) as exc:                 # a library the build cannot load here is as absent as a missing module
        print(f"[SKIP] torch is needed for the engine's legs ({str(exc)[:160]}); run it with the CUDA venv's interpreter and no card visible")
        return
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.cuda.get_device_capability = lambda *a, **k: (12, 0)
    props = types.SimpleNamespace(name="NVIDIA GeForce RTX 5070 Ti", major=12, minor=0, total_memory=16303 * 2 ** 20, multi_processor_count=70)
    torch.cuda.get_device_properties = lambda *a, **k: props
    sys.path.insert(0, str(ROOT / "backend" / "engine"))
    try:
        from models.ltx2.ltx_pipelines.utils.media_io import load_image_conditioning
    except (ImportError, OSError) as exc:                 # the package's own imports (torchaudio's library, on a CPU-only build) can fail to load the same way
        print(f"[SKIP] the engine's conditioning function is not importable here ({str(exc)[:160]})")
        return

    def engine_stage(pil, width, height, stage_size, last, dtype=torch.bfloat16):
        """The engine's own answer for the picture the worker's route hands it: ``_image_tensor`` then ``load_image_conditioning`` at the stage's size, [1, 3, 1, h, w] in ``dtype``
        (bfloat16 as the encoder takes it; float32 to see the values the module writes before the core rounds them)."""
        start = bridge._image_tensor(pil, width, height, frame=False)
        with torch.no_grad():
            return load_image_conditioning(start, stage_size[0], stage_size[1], dtype=dtype, device=torch.device("cpu"), resample=None if last else "lanczos")

    def mine(array, dtype=torch.bfloat16):
        return torch.from_numpy(array[0]).permute(2, 0, 1)[None, :, None].to(dtype)

    def within_one_step(a, b):
        a, b = a.float().numpy(), b.float().numpy()
        return bool((np.abs(a - b) <= 0.0079 * np.maximum(np.abs(a), np.abs(b)) + 1e-6).all())

    def ulps(a, b):
        """The largest distance, in float32 steps, between two float32 tensors (sign flips around zero count as the distance through zero)."""
        ai = a.contiguous().view(torch.int32).numpy().astype(np.int64)
        bi = b.contiguous().view(torch.int32).numpy().astype(np.int64)
        ai = np.where(ai < 0, -(ai & 0x7FFFFFFF), ai)
        bi = np.where(bi < 0, -(bi & 0x7FFFFFFF), bi)
        return int(np.abs(ai - bi).max())

    work = Path(tempfile.mkdtemp(prefix="core_pictures_parity_", dir=os.environ.get("TMPDIR") or None))
    try:
        exif = Image.Exif()
        exif[0x0112] = 6
        phone = work / "phone.jpg"
        picture(640, 360).save(phone, "JPEG", exif=exif, quality=95)
        cases = (("a landscape picture at 512x320", picture(768, 480), 512, 320), ("a portrait picture whose shape is not the served shape, at 320x512", picture(500, 700), 320, 512),
                 ("a picture smaller than the served size, 40x30 at 128x64", picture(40, 30), 128, 64), ("a large picture, 2000x1500 at 256x192", picture(2000, 1500, seed=3), 256, 192),
                 ("a phone's rotated picture at 192x320", None, 192, 320))
        for label, pil, width, height in cases:
            if pil is None:
                data = phone.read_bytes()
            else:
                data = png(pil)
            worker_view = bridge._load_image_bytes(base64.b64encode(data).decode(), None)
            for last in (False, True):
                role = "end" if last else "start"
                out = pixels.prepare_picture_pixels(data, width, height, last=last)
                for stage, size in (("stage_2", (height, width)), ("stage_1", (height // 2, width // 2))):
                    want = engine_stage(worker_view, width, height, size, last)
                    got = mine(out[stage])
                    want32 = engine_stage(worker_view, width, height, size, last, dtype=torch.float32)
                    got32 = mine(out[stage], torch.float32)
                    if last and stage == "stage_1":
                        # torch's bilinear kernel: the last float32 bit or two depend on its build and thread count (and on the size, below a few hundred pixels a side), so the
                        # float32 values are held to two steps and the bfloat16 ones the encoder takes to one; on this machine's build, at a size a side of 256 or more with
                        # the threads fixed above, they are equal, and that is held too (it is what picked the order of the module's two sums)
                        different = int((got != want).sum())
                        big = min(width, height) >= 256
                        check(f"{label}, {role} picture, {stage}: the engine's conditioning to within two float32 steps and one bfloat16 step ({different} of {want.numel()} values one bfloat16 step apart)",
                              ulps(got32, want32) <= 2 and within_one_step(got, want) and different <= max(8, want.numel() // 2000), f"{ulps(got32, want32)} ulp, {different} of {want.numel()}")
                        if big:
                            check(f"{label}, {role} picture, {stage}: ...and equal to it element for element on this build, in float32 and in bfloat16",
                                  bool(torch.equal(got32, want32)) and bool(torch.equal(got, want)), f"{ulps(got32, want32)} ulp, {int((got32 != want32).sum())} of {want.numel()} differ")
                    else:
                        check(f"{label}, {role} picture, {stage}: the engine's conditioning element for element, in float32 as the module writes it and in bfloat16 as the encoder takes it",
                              bool(torch.equal(got32, want32)) and bool(torch.equal(got, want)),
                              f"max |d| {float((got32 - want32).abs().max()):.3e}, {int((got32 != want32).sum())} of {want.numel()} float32 values differ, {int((got != want).sum())} bfloat16")

        # the card's divide: a multiply by the reciprocal. How many of the 256 pixel levels does it move, after the rounding the encoder applies?
        level = np.arange(256, dtype=np.float32)
        inverse = np.float32(1.0) / np.float32(127.5)
        by_division = bf16_round(level / np.float32(127.5) - np.float32(1.0))
        by_reciprocal = bf16_round(level * inverse - np.float32(1.0))
        moved = int((by_division != by_reciprocal).sum())
        check(f"the card's divide by 127.5 (a multiply by the reciprocal) moves {moved} of the 256 pixel levels one bfloat16 step, never more than two of them", moved <= 2, str(moved))
        check("the numpy bfloat16 rounding here is torch's (every float32 pixel value rounds the same)",
              bool(np.array_equal(bf16_round(by_division), torch.from_numpy(by_division).to(torch.bfloat16).float().numpy())) and bool(
                  np.array_equal(bf16_round(np.linspace(-1, 1, 4097, dtype=np.float32)), torch.from_numpy(np.linspace(-1, 1, 4097, dtype=np.float32)).to(torch.bfloat16).float().numpy())))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ D. the route decision
def decide(inputs: dict | None, caps: dict, family: str = "ltx25_distilled", hardware: dict = NVIDIA, shape: dict | None = None):
    return routing.route_for(family, family, hardware=hardware, core_capabilities=caps, shape=shape,
                             inputs=None if inputs is None else routing.job_inputs(inputs))


def section_route() -> None:
    claimed = {**FAMILY_CAPS, STAGE: "e2e_verified"}
    carried = {**FAMILY_CAPS, STAGE: "build_verified"}
    both = {"image_b64": B64, "image_end_b64": B64}
    with _Env(ZETHUS_PICTURE_CORE=None):
        for cell_name, hardware, cell in CELLS:
            tag = f"{cell_name} ({cell})"
            check(f"{tag}: a first frame, a last frame and both are taken natively by a core that claims the picture stage at the minimum",
                  all(decide(p, claimed, hardware=hardware).mode == "hybrid" for p in ({"image_b64": B64}, {"image_end_b64": B64}, both)))
            check(f"{tag}: ...and the decision's own record says the route holds the frames", decide(both, claimed, hardware=hardware).as_dict().get("first_frame") is True
                  and decide(both, claimed, hardware=hardware).as_dict().get("last_frame") is True)
            unclaimed = decide(both, carried, hardware=hardware)
            check(f"{tag}: a core that carries the stage with no claim is not sent a picture, naming the way to take the stage",
                  unclaimed.mode == "legacy" and "ltx.picture_encode is build_verified, below the required e2e_verified" in unclaimed.reason.replace("the connected core's ", "")
                  and "ZETHUS_PICTURE_CORE=1" in unclaimed.reason, unclaimed.reason)
            check(f"{tag}: a core that does not advertise it is told so by name: the picture stage is the only one that takes a picture",
                  "does not advertise ltx.picture_encode" in decide(both, FAMILY_CAPS, hardware=hardware).reason
                  and decide(both, FAMILY_CAPS, hardware=hardware).mode == "legacy", decide(both, FAMILY_CAPS, hardware=hardware).reason)
            check(f"{tag}: a claim above the minimum is taken, one rung short is not",
                  decide(both, {**FAMILY_CAPS, STAGE: "production_enabled"}, hardware=hardware).mode == "hybrid"
                  and decide(both, {**FAMILY_CAPS, STAGE: "graph_verified"}, hardware=hardware).mode == "legacy"
                  and decide(both, {**FAMILY_CAPS, STAGE: ""}, hardware=hardware).mode == "legacy")
            check(f"{tag}: the stage decides with no staged-latent stage advertised at all, and the latent stages' claims alone take nothing",
                  decide(both, {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}, hardware=hardware).mode == "hybrid"
                  and decide(both, {**carried, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}, hardware=hardware).mode == "legacy"
                  and decide(both, {**carried, routing.FIRST_FRAME_CAPABILITY: "e2e_verified"}, hardware=hardware).mode == "legacy")
            for label, extra, word in (("a mask", {"mask_png": B64}, "mask"), ("a base image", {"base_image_url": "/outputs/x.png"}, "base image"), ("guide frames", {"guide_frames": [B64]}, "guide frames"),
                                       ("LoRAs", {"loras": [{"id": "a", "weight": 1}]}, "LoRAs"), ("a cfg of 3.5", {"cfg": 3.5}, "cfg")):
                got = decide({**both, **extra}, claimed, hardware=hardware)
                check(f"{tag}: {label} beside the pictures ends the job at the route, naming it", got.mode == "legacy" and word in got.reason, got.reason)
            # M1-048: a camera move follows the entry's own declaration (accepts.camera_motion): taken as words in the prompt where it says so, the worker's where it does not
            declares = bool(next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                                 if e["family"] == "ltx25_distilled" and e.get("capability_cell") == cell)["accepts"].get("camera_motion"))
            moved = decide({**both, "camera_motion": "pan_left"}, claimed, hardware=hardware)
            check(f"{tag}: a camera move beside the pictures is " + ("taken (the entry declares it)" if declares else "ended at the route, naming it (the entry does not declare it)"),
                  (moved.mode == "hybrid" and moved.camera_motion is True and moved.first_frame is True and moved.last_frame is True) if declares
                  else (moved.mode == "legacy" and "camera move" in moved.reason), moved.reason)
            check(f"{tag}: a text-to-video job is decided as before (the picture stage changes nothing for it)",
                  decide({}, claimed, hardware=hardware).mode == "hybrid" and decide({}, claimed, hardware=hardware).reason == decide(None, claimed, hardware=hardware).reason)

        # the other families and cells: a stage advertised is not a stage every entry takes
        uncensored = decide(both, claimed, family="ltx25_uncensored")
        check("a family whose entry declares nothing about the pictures is not given the stage by another family's advertisement", uncensored.mode == "legacy", uncensored.reason)
        h3 = routing.route_for("h3_fasth3_omni", "h3_fasth3_omni", hardware=NVIDIA, core_capabilities={"model.h3_fasth3_omni": "e2e_verified", STAGE: "e2e_verified"},
                               inputs=routing.job_inputs(both))
        check("an H3 job with both frames keeps its native route, as it did, whatever the core advertises", h3.mode == "hybrid", h3.reason)
        windows = next(e for e in json.loads(read(ROOT / "backend/app/engine/ipc/native_routes.json"))["routes"]
                       if e["family"] == "ltx25_distilled" and e["capability_cell"] == "windows+gfx1100")
        check("an entry that declares nothing about the frames takes none of them through the picture stage either",
              routing.first_frame_stage(windows, {**claimed}, "e2e_verified") == (False, "") and routing.last_frame_stage(windows, {**claimed}, "e2e_verified") == (False, ""))

    # the owner's word for the picture stage
    for cell_name, hardware, cell in CELLS:
        tag = f"{cell_name} ({cell})"
        with _Env(ZETHUS_PICTURE_CORE="1"):
            check(f"{tag}: ZETHUS_PICTURE_CORE=1 takes the stage whatever the core claims, so long as it advertised it",
                  decide(both, carried, hardware=hardware).mode == "hybrid" and decide(both, claimed, hardware=hardware).mode == "hybrid"
                  and decide(both, FAMILY_CAPS, hardware=hardware).mode == "legacy")
            check(f"{tag}: ...and not for what the core still refuses", decide({**both, "mask_png": B64}, carried, hardware=hardware).mode == "legacy")
        for word in ("0", "false", "No", " OFF "):
            with _Env(ZETHUS_PICTURE_CORE=word):
                off = decide(both, claimed, hardware=hardware)
                check(f"{tag}: ZETHUS_PICTURE_CORE={word!r} keeps the pictures off the stage, and the reason names the word",
                      off.mode == "legacy" and "ZETHUS_PICTURE_CORE=0" in off.reason, off.reason)
        with _Env(ZETHUS_PICTURE_CORE="0"):
            check(f"{tag}: ...and the latent stages' claims alone take nothing: with the picture stage off, no core is sent a picture",
                  decide(both, {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}, hardware=hardware).mode == "legacy")
        with _Env(ZETHUS_PICTURE_CORE="maybe"):
            check(f"{tag}: a word that is neither says nothing: the claim decides", routing.picture_encode_core_setting() is None
                  and decide(both, carried, hardware=hardware).mode == "legacy" and decide(both, claimed, hardware=hardware).mode == "hybrid")
        for word in ("1", "true", "Yes", "ON"):
            with _Env(ZETHUS_PICTURE_CORE=word):
                check(f"ZETHUS_PICTURE_CORE={word!r} reads as on", routing.picture_encode_core_setting() == "on")
    # the stage-specific words still come first
    with _Env(ZETHUS_PICTURE_CORE=None, ZETHUS_FIRST_FRAME_CORE="0"):
        off_first = decide({"image_b64": B64}, claimed)
        check("ZETHUS_FIRST_FRAME_CORE=0 keeps a start picture off the core even for a core that claims the picture stage",
              off_first.mode == "legacy" and "ZETHUS_FIRST_FRAME_CORE=0" in off_first.reason, off_first.reason)
        check("...and a job with only an end picture is still taken by it", decide({"image_end_b64": B64}, claimed).mode == "hybrid")
    with _Env(ZETHUS_PICTURE_CORE=None, ZETHUS_LAST_FRAME_CORE="0"):
        off_last = decide({"image_end_b64": B64}, claimed)
        check("ZETHUS_LAST_FRAME_CORE=0 keeps an end picture off the core even for a core that claims the picture stage",
              off_last.mode == "legacy" and "ZETHUS_LAST_FRAME_CORE=0" in off_last.reason, off_last.reason)
        check("...and a job with only a start picture is still taken by it", decide({"image_b64": B64}, claimed).mode == "hybrid")
    # the stage's own decision, on its own
    with _Env(ZETHUS_PICTURE_CORE=None):
        check("picture_encode_stage: not advertised is (False, '') so nothing is added to any other reason; advertised below the minimum says how to take it",
              routing.picture_encode_stage({}, "e2e_verified") == (False, "") and routing.picture_encode_stage(None) == (False, "")
              and routing.picture_encode_stage(carried, "e2e_verified")[0] is False and "ZETHUS_PICTURE_CORE=1" in routing.picture_encode_stage(carried, "e2e_verified")[1]
              and routing.picture_encode_stage(claimed, "e2e_verified") == (True, ""))
        check("picture_encode_stage: a state that is not a state is not taken, even when the minimum is not a state either (an unknown rank is never enough)",
              routing.picture_encode_stage({STAGE: "verified-ish"}, "not-a-minimum")[0] is False and routing.picture_encode_stage({STAGE: "verified-ish"}, "e2e_verified")[0] is False)


# ------------------------------------------------------------------------------------------------ E. who gets the pixels
def section_wanted() -> None:
    claimed = {**FAMILY_CAPS, STAGE: "e2e_verified"}
    carried = {**FAMILY_CAPS, STAGE: "build_verified"}
    start = {"image_b64": B64}
    with _Env(ZETHUS_PICTURE_CORE=None):
        check("a start picture on a core that claims the stage: pixels", bridge.core_pictures_wanted(start, "ltx25_distilled", claimed) is True)
        check("an end picture alone, the stored picture and the stored end picture are pictures too", bridge.core_pictures_wanted({"image_end_b64": B64}, "ltx25_distilled", claimed)
              and bridge.core_pictures_wanted({"image_path": "/outputs/a.png"}, "ltx25_distilled", claimed) and bridge.core_pictures_wanted({"image_end_path": "/outputs/a.png"}, "ltx25_distilled", claimed))
        check("no picture, no pixels", bridge.core_pictures_wanted({}, "ltx25_distilled", claimed) is False and bridge.core_pictures_wanted({"prompt": "x"}, "ltx25_distilled", claimed) is False)
        check("a core that carries the stage with no claim: not without the owner's word", bridge.core_pictures_wanted(start, "ltx25_distilled", carried) is False)
        check("a core that never advertised it: never (it would refuse the pixels by name)", bridge.core_pictures_wanted(start, "ltx25_distilled", FAMILY_CAPS) is False
              and bridge.core_pictures_wanted(start, "ltx25_distilled", {}) is False)
        check("a family that is not an LTX 2.5 one: never", bridge.core_pictures_wanted(start, "h3_fasth3_omni", claimed) is False and bridge.core_pictures_wanted(start, "wan22", claimed) is False)
    with _Env(ZETHUS_PICTURE_CORE="1"):
        check("ZETHUS_PICTURE_CORE=1: whatever the claim, but only from a core that advertised the stage", bridge.core_pictures_wanted(start, "ltx25_distilled", carried) is True
              and bridge.core_pictures_wanted(start, "ltx25_distilled", FAMILY_CAPS) is False)
    with _Env(ZETHUS_PICTURE_CORE="0"):
        check("ZETHUS_PICTURE_CORE=0: never", bridge.core_pictures_wanted(start, "ltx25_distilled", claimed) is False)
    # the route and the dispatch read one rule: whatever the route table takes through the picture stage, the dispatch sends as pixels (and the reverse)
    agree = True
    for caps in ({}, FAMILY_CAPS, carried, claimed, {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"},
                 {**carried, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}):
        for word in (None, "0", "1"):
            with _Env(ZETHUS_PICTURE_CORE=word):
                agree = agree and (bridge.core_pictures_wanted(start, "ltx25_distilled", caps) == routing.picture_encode_stage(caps)[0])
    check("the dispatch's rule is the route table's (one function, asked from both)", agree)


# ------------------------------------------------------------------------------------------------ F. the pre-stage
def section_prestage() -> None:
    root = Path(tempfile.mkdtemp(prefix="core_pictures_prestage_", dir=os.environ.get("TMPDIR") or None))
    try:
        data_start, data_end = png(picture(768, 480, seed=1)), png(picture(500, 700, seed=2))
        job = {"job_id": "cp_1", "model_id": LTX_ID, "resolution": "512x320", "image_b64": base64.b64encode(data_start).decode(), "image_end_b64": base64.b64encode(data_end).decode()}
        events: list = []
        first = bridge.first_frame_pixels_prestage(job, emit=events.append, staging_root=root)
        last = bridge.last_frame_pixels_prestage(job, emit=events.append, staging_root=root)
        directory = root / "Temp" / "ipc_staging" / "cp_1"
        check("each picture is staged under the job's directory in a file of its own, named as the core's contract names them",
              first["first_frame_pixels_path"] == str(directory / pixels.FIRST_FRAME_PIXELS_FILE) and last["last_frame_pixels_path"] == str(directory / pixels.END_FRAME_PIXELS_FILE)
              and Path(first["first_frame_pixels_path"]).is_file() and Path(last["last_frame_pixels_path"]).is_file())
        check("...and the keys are the staged-latent stage's (name, name_breakdown), so the dispatch folds both the same way",
              set(first) == {"first_frame_pixels_path", "first_frame", "first_frame_breakdown"} and set(last) == {"last_frame_pixels_path", "last_frame", "last_frame_breakdown"})
        want_start = pixels.prepare_picture_pixels(data_start, 512, 320, last=False)
        want_end = pixels.prepare_picture_pixels(data_end, 512, 320, last=True)
        got_start = staging.read_safetensors(Path(first["first_frame_pixels_path"]))
        got_end = staging.read_safetensors(Path(last["last_frame_pixels_path"]))
        check("the start file holds the start picture prepared as a start picture, the end file the end picture prepared as an end picture (the roles are not swapped)",
              all(np.array_equal(got_start[s], want_start[s]) for s in pixels.STAGES) and all(np.array_equal(got_end[s], want_end[s]) for s in pixels.STAGES)
              and not np.array_equal(got_start["stage_2"], got_end["stage_2"]))
        facts = first["first_frame"]
        check("the receipt's facts: where the pixels came from, the picture's digest and sizes, the file's digest and shapes, the clock of each part",
              facts.get("source") == "core_pixels" and facts["picture_sha256"] == hashlib.sha256(data_start).hexdigest() and facts["picture_bytes"] == len(data_start)
              and facts["picture_size"] == [768, 480] and facts["served_size"] == [512, 320] and facts["stage_sizes"] == {"stage_1": [256, 160], "stage_2": [512, 320]}
              and facts["shapes"] == {"stage_1": [1, 160, 256, 3], "stage_2": [1, 320, 512, 3]} and facts["dtype"] == "float32" and facts["recipe"] == pixels.RECIPE_VERSION
              and facts["sha256"] == hashlib.sha256(Path(facts["path"]).read_bytes()).hexdigest() and facts["bytes"] == Path(facts["path"]).stat().st_size
              and {"decode", "served", "stage_1", "normalise"} <= set(facts["prepare_ms"]), json.dumps(facts, default=str)[:300])
        check("the end picture's facts name its own digest and size (the portrait picture)", last["last_frame"]["picture_sha256"] == hashlib.sha256(data_end).hexdigest()
              and last["last_frame"]["picture_size"] == [500, 700])
        phases = first["first_frame_breakdown"]["phases_ms"]
        check("the stage's clock names its phases and the Pillow/numpy parts as sub-shares of the preparation, never as phases of their own",
              set(phases) == {"first_frame_pixels_ms", "first_frame_write_ms"} and {"first_frame_decode_ms", "first_frame_served_ms", "first_frame_stage_1_ms", "first_frame_normalise_ms"}
              <= set(first["first_frame_breakdown"]["subshares_ms"]), str(first["first_frame_breakdown"]))
        check("the pre-stage says what it did on the job's event stream", any("prepared as pixels for the core's encoder" in str(e.get("phase")) for e in events if e.get("event") == "model_load"))
        text = {"prestage_breakdown": {"schema": "zethus.prestage_breakdown/1", "total_ms": 100.0, "phases_ms": {"text_encode_ms": 90.0}, "subshares_ms": {}}, "staging": {"family": "ltx25_distilled"}}
        merged = bridge._with_last_frame_stage(bridge._with_first_frame_stage(text, first), last)
        check("both stages' phases fold into the job's one pre-stage breakdown beside the text stage's, and the totals add",
              {"text_encode_ms", "first_frame_pixels_ms", "first_frame_write_ms", "last_frame_pixels_ms", "last_frame_write_ms"} <= set(merged["prestage_breakdown"]["phases_ms"])
              and merged["prestage_breakdown"]["total_ms"] >= 100.0 + first["first_frame_breakdown"]["total_ms"] + last["last_frame_breakdown"]["total_ms"] - 0.2
              and merged["first_frame"] is first["first_frame"] and merged["last_frame"] is last["last_frame"])
        again = bridge.first_frame_pixels_prestage({**job, "job_id": "cp_2"}, emit=None, staging_root=root)
        check("the same picture again is prepared again, to the same bytes (nothing is cached: there is nothing worth caching) and with no event stream a stage is silent",
              again["first_frame"]["sha256"] == facts["sha256"] and again["first_frame"].get("cache") is None)
        stored = root / "stored.png"
        stored.write_bytes(data_start)
        by_path = bridge.first_frame_pixels_prestage({**{k: v for k, v in job.items() if k != "image_b64"}, "job_id": "cp_3", "image_path": str(stored)}, emit=None, staging_root=root)
        check("a stored picture (image_path) is read where the worker route reads it", by_path["first_frame"]["sha256"] == facts["sha256"])

        # the refusals, each by name and each before the core is handed anything
        def refused(label, job_in, fragment, fn=bridge.first_frame_pixels_prestage):
            try:
                fn(job_in, emit=None, staging_root=root)
                said = ""
            except bridge.HybridStagingRefused as exc:
                said = str(exc)
            check(f"{label}: refused by name", fragment in said, said)
        refused("a family that is not an LTX 2.5 one", {**job, "model_id": "wan2.2-t2v-a14b"}, "the picture stage has no video encoder")
        refused("no resolution", {k: v for k, v in job.items() if k != "resolution"}, "needs the job's size")
        refused("a size that is not a multiple of 64", {**job, "resolution": "500x300"}, "could not be prepared for the core's picture stage")
        refused("bytes that are not a picture", {**job, "image_b64": base64.b64encode(b"not a picture at all" * 3).decode()}, "could not be prepared for the core's picture stage")
        refused("a base64 that is not base64", {**job, "image_b64": "###"}, "could not be read")
        refused("a stored path that is not there", {**{k: v for k, v in job.items() if k != "image_b64"}, "image_path": str(root / "nowhere.png")}, "could not be read")
        refused("no picture at all", {k: v for k, v in job.items() if k not in ("image_b64",)}, "names a first frame that could not be read")
        refused("no end picture", {k: v for k, v in job.items() if k != "image_end_b64"}, "names a last frame that could not be read", fn=bridge.last_frame_pixels_prestage)
        check("a benchmark or strict run is not refused: the encode is the core's, the measured part, and the preparation is image work",
              bool(bridge.first_frame_pixels_prestage({**job, "job_id": "cp_4", "benchmark": True}, emit=None, staging_root=root)["first_frame_pixels_path"]))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ G. the dispatch, through a mock core
def section_dispatch() -> None:
    from app.engine.ipc import mock_core, protocol as P

    root = Path(tempfile.mkdtemp(prefix="core_pictures_dispatch_", dir=os.environ.get("TMPDIR") or None))
    data_start, data_end = png(picture(640, 384, seed=11)), png(picture(384, 640, seed=12))
    calls = {"child": [], "text": [], "latent": []}
    real = (bridge.first_frame_pixels_prestage, bridge.last_frame_pixels_prestage, bridge.core_text_prestage, bridge._flush_worker_vram, bridge._encode_picture_via_child,
            bridge.first_frame_prestage, bridge.last_frame_prestage)
    real_first_px, real_last_px, _real_text, _real_flush, _real_child, real_first_latent, real_last_latent = real
    ids = [2, 5, 11, 1]

    def text_tokens(job, *, emit, flush=None, encoder_file=None):
        """A stand-in for core_text_prestage, whose real body reads the tokenizer beside the checkpoint: the prompt as ids, nothing staged, no component kept."""
        calls["text"].append(job.get("job_id"))
        return {"text_token_ids": list(ids), "hybrid_components": [], "flush": {"policy": "injected"},
                "staging": {"family": "ltx25_distilled", "text_stage": "core_gemma4", "prompt": job.get("prompt"), "tokens": len(ids),
                            "token_ids_sha256": bridge.text_token_ids_digest(ids)}}

    def no_child(request, work, note=None, job_id=None, *, last=False):
        calls["child"].append(("last" if last else "first", job_id))
        raise bridge.HybridStagingRefused("an encoder child must not be started on the picture stage's route")

    def fake_latents(request, work, note=None):
        calls["latent"].append(request["family"])
        side = request["height"] // 32, request["width"] // 32
        half = request["height"] // 64, request["width"] // 64
        return {"stage_1": np.zeros((1, 128, 1, *half), dtype="<f4"), "stage_2": np.zeros((1, 128, 1, *side), dtype="<f4"), "family": request["family"],
                "video_vae": "x", "picture_size": [1, 1], "served_size": [request["width"], request["height"]], "encoder_load_ms": 1.0,
                "encode_ms": {"stage_1": 1.0, "stage_2": 1.0}, "dtype": "bfloat16"}

    bridge.first_frame_pixels_prestage = lambda job, *, emit, **_k: real_first_px(job, emit=emit, staging_root=root)
    bridge.last_frame_pixels_prestage = lambda job, *, emit, **_k: real_last_px(job, emit=emit, staging_root=root)
    bridge.first_frame_prestage = lambda job, *, emit, **_k: real_first_latent(job, emit=emit, encode=fake_latents, staging_root=root)
    bridge.last_frame_prestage = lambda job, *, emit, **_k: real_last_latent(job, emit=emit, encode=fake_latents, staging_root=root)
    bridge.core_text_prestage = lambda job, *, emit, **_k: text_tokens(job, emit=emit)
    bridge._encode_picture_via_child = no_child

    base = {"model_id": LTX_ID, "prompt": "a lighthouse in fog", "resolution": "640x384", "steps": 2}
    first_job = {**base, "image_b64": base64.b64encode(data_start).decode()}
    both_job = {**first_job, "image_end_b64": base64.b64encode(data_end).decode()}
    ended: list[str] = []                                       # the reason of each dispatch that ended at the route

    def run(core_caps: dict, job: dict, hardware: dict = NVIDIA, **env):
        """One job through dispatch_generate against a live mock core that advertises ``core_caps``: (result, route, events, specs)."""
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=core_caps, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)           # this core is up now: the dispatch's cached read must be of IT
        try:
            with _Env(**{"ZETHUS_PICTURE_CORE": None, **env}):
                events: list = []
                # a prompt of its own for every job (nothing is cached now); the checks below count the text stage's runs
                try:
                    result = bridge.dispatch_generate({**job, "prompt": f"{job.get('prompt', '')} [{job.get('job_id')}]"}, emit=events.append, hardware=hardware)
                except P.NativeCoreUnavailable as exc:
                    # the core is the only executor: a decision it cannot take ends the job inside the dispatch, by the route's own reason
                    result = None
                    ended.append(str(exc))
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            return result, route, events, list(mock.received_specs)
        finally:
            mock.stop()

    try:
        text = bridge.CORE_TEXT_CAPABILITY                                # text.gemma4: the row's text stage is the core's own (a stand-in tokenises here)
        claimed = {**FAMILY_CAPS, text: "e2e_verified", STAGE: "e2e_verified"}
        carried = {**FAMILY_CAPS, text: "e2e_verified", STAGE: "build_verified"}
        routing.connected_core_capabilities(refresh=True)
        for cell_name, hardware, cell in CELLS:
            tag = f"{cell_name}"
            result, route, events, specs = run({**claimed, "job": "a"}, {**both_job, "job_id": f"cp_d1_{cell[-6:]}"}, hardware)
            spec = specs[0] if specs else {}
            check(f"{tag}: a core that claims the picture stage is handed both pictures as pixels beside the pictures themselves, and no staged latent",
                  route["mode"] == "hybrid" and route["cell"] == cell and len(specs) == 1 and spec.get("image_start", {}).get("inline_bytes") == data_start
                  and spec.get("image_end", {}).get("inline_bytes") == data_end
                  and Path(spec.get("first_frame_pixels", {}).get("path", "")).name == pixels.FIRST_FRAME_PIXELS_FILE
                  and Path(spec.get("end_frame_pixels", {}).get("path", "")).name == pixels.END_FRAME_PIXELS_FILE
                  and "first_frame_latent" not in spec and "end_frame_latent" not in spec, str(sorted(spec)))
            check(f"{tag}: ...beside the prompt as ids for the core's own text encoder (the worker's staged states are gone: nothing is staged for the text), and no encoder child was started",
                  spec.get("text_token_ids") == {"inline_bytes": struct.pack(f"<{len(ids)}i", *ids)} and "text_hidden_states" not in spec
                  and "negative_text_hidden_states" not in spec and calls["text"][-1:] == [f"cp_d1_{cell[-6:]}"] and not calls["child"] and not calls["latent"], str(sorted(spec)))
            check(f"{tag}: ...and the result says every stage ran in the core: the row's label stays, the text stage is the core's, no component is kept here and no state is staged",
                  (result or {}).get("execution_mode") == "native" and (result or {}).get("hybrid_components") == []
                  and (result or {}).get("staging", {}).get("text_stage") == "core_gemma4" and "the core takes each stage, or the job ends by name" in route["reason"]
                  and not any(key in (result or {}).get("staging", {}) for key in ("text_hidden_states", "text_cache")),
                  f"{(result or {}).get('execution_mode')} {(result or {}).get('hybrid_components')} {(result or {}).get('staging')} {route['reason'][-160:]}")
            check(f"{tag}: ...and the result carries the pictures' facts under the keys the staged-latent stages use, from the pixels' source",
                  (result or {}).get("first_frame_stage", {}).get("source") == "core_pixels" and (result or {}).get("last_frame_stage", {}).get("source") == "core_pixels"
                  and (result or {}).get("first_frame_stage", {}).get("picture_sha256") == hashlib.sha256(data_start).hexdigest()
                  and (result or {}).get("last_frame_stage", {}).get("picture_sha256") == hashlib.sha256(data_end).hexdigest(), json.dumps((result or {}).get("first_frame_stage"), default=str)[:300])
            phases = ((result or {}).get("prestage_breakdown") or {}).get("phases_ms", {})
            check(f"{tag}: ...and the job's one pre-stage breakdown has both pictures' phases", {"first_frame_pixels_ms", "last_frame_pixels_ms"} <= set(phases), str(phases))

        # one picture alone
        _r, _rt, _e, only_first = run(claimed, {**first_job, "job_id": "cp_d2"})
        check("a start picture alone: its pixels, no end pixels, no latent", only_first and only_first[0].get("first_frame_pixels") and "end_frame_pixels" not in only_first[0]
              and "first_frame_latent" not in only_first[0] and "end_frame_latent" not in only_first[0], str(sorted(only_first[0])) if only_first else "no spec")
        _r, _rt, _e, only_last = run(claimed, {**base, "image_end_b64": base64.b64encode(data_end).decode(), "job_id": "cp_d3"})
        check("an end picture alone: its pixels, no start pixels, no latent", only_last and only_last[0].get("end_frame_pixels") and "first_frame_pixels" not in only_last[0]
              and "first_frame_latent" not in only_last[0] and "end_frame_latent" not in only_last[0], str(sorted(only_last[0])) if only_last else "no spec")
        _r, _rt, _e, strength = run(claimed, {**both_job, "job_id": "cp_d4", "denoising_strength": 0.6})
        check("a partial denoising strength with pictures rides the spec beside their pixels", strength and strength[0].get("denoising_strength") == 0.6 and strength[0].get("first_frame_pixels"))
        n = len(calls["text"])
        _r, route_t, _e, text_specs = run(claimed, {**base, "job_id": "cp_d5"})
        check("a text-to-video job through the same core stages no picture and sends no pixels", route_t["mode"] == "hybrid" and text_specs and "first_frame_pixels" not in text_specs[0]
              and "end_frame_pixels" not in text_specs[0] and len(calls["text"]) == n + 1)

        # not taken: the job ends at the dispatch by the route's reason, which names the way to take the stage (there is no worker to fall to)
        result_u, route_u, _e, unclaimed_specs = run(carried, {**both_job, "job_id": "cp_d6"})
        check("a core that carries the stage with no claim: the job ends at the dispatch by the route's reason, which names the way to take the stage, nothing is staged",
              result_u is None and ended[-1:] == [route_u["reason"]] and route_u["mode"] == "legacy" and "ZETHUS_PICTURE_CORE=1" in route_u["reason"] and not unclaimed_specs and not calls["child"] and not calls["latent"], route_u["reason"][:200])
        result_w, route_w, _e, word_specs = run(carried, {**both_job, "job_id": "cp_d7"}, ZETHUS_PICTURE_CORE="1")
        check("ZETHUS_PICTURE_CORE=1 on a core that carries the stage with no claim: the pixels go to it", route_w["mode"] == "hybrid" and word_specs and word_specs[0].get("first_frame_pixels")
              and word_specs[0].get("end_frame_pixels"), route_w["reason"][:160])
        result_o, route_o, _e, off_specs = run(claimed, {**both_job, "job_id": "cp_d8"}, ZETHUS_PICTURE_CORE="0")
        check("ZETHUS_PICTURE_CORE=0 on a core that claims it: the job ends at the dispatch by the route's reason",
              result_o is None and ended[-1:] == [route_o["reason"]] and route_o["mode"] == "legacy" and not off_specs and "ZETHUS_PICTURE_CORE=0" in route_o["reason"])
        latent_caps = {**claimed, STAGE: "build_verified", routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}
        before = len(calls["latent"])
        result_l, route_l, _e, latent_specs = run(latent_caps, {**both_job, "job_id": "cp_d9"})
        check("a core that claims the staged-latent stages and carries the picture stage with no claim: the latent stages' claims alone take nothing - the job "
              "ends at the dispatch by the route's reason, and no latent is staged and no pixels sent",
              result_l is None and ended[-1:] == [route_l["reason"]] and route_l["mode"] == "legacy" and not latent_specs
              and len(calls["latent"]) == before, f"{route_l['reason'][:200]} specs={len(latent_specs)}")
        both_claimed = {**claimed, routing.FIRST_FRAME_CAPABILITY: "e2e_verified", routing.LAST_FRAME_CAPABILITY: "e2e_verified"}
        before = len(calls["latent"])
        _r, _rt, _e, both_specs = run(both_claimed, {**both_job, "job_id": "cp_d10"})
        check("every stage claimed: the core's own picture stage wins, and nothing is staged as a latent", both_specs and both_specs[0].get("first_frame_pixels")
              and "first_frame_latent" not in both_specs[0] and len(calls["latent"]) == before)
        result_p, route_p, _e, off_specs = run(both_claimed, {**both_job, "job_id": "cp_d11"}, ZETHUS_PICTURE_CORE="0")
        check("ZETHUS_PICTURE_CORE=0 with every stage claimed: no stage takes the pictures (the latent stages' claims alone take nothing), so the job ends at the dispatch",
              result_p is None and ended[-1:] == [route_p["reason"]] and route_p["mode"] == "legacy" and not off_specs, route_p["reason"][:200])

        # the row's text stage is the core's own or the job ends: a core that claims the pictures but does not advertise text.gemma4 cannot run this row
        no_text = {key: value for key, value in claimed.items() if key != text}
        n = len(calls["text"])
        failure, textless_specs = "", []
        try:
            _r, _rt, _e, textless_specs = run(no_text, {**both_job, "job_id": "cp_d13"})
        except bridge.HybridStagingRefused as exc:
            failure = str(exc)
        check("a core that claims the picture stage but does not advertise text.gemma4: the job ends at the dispatch by name - nothing on this side encodes text - and nothing is staged or sent",
              "text stage (text.gemma4)" in failure and "the connected core does not advertise it" in failure and "nothing on this side encodes text" in failure
              and not textless_specs and len(calls["text"]) == n and not calls["child"], failure[:240])

        # a picture the preparation refuses ends the job here, by name, before the core is handed anything
        failure = ""
        mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=claimed, steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        routing.connected_core_capabilities(refresh=True)
        try:
            try:
                with _Env(ZETHUS_PICTURE_CORE=None):
                    bridge.dispatch_generate({**both_job, "job_id": "cp_d12", "image_end_b64": base64.b64encode(b"never prepared" * 5).decode()}, emit=lambda e: None, hardware=NVIDIA)
            except (bridge.HybridStagingRefused, P.NativeCoreUnavailable) as exc:     # a route the core cannot take ends the job there too
                failure = str(exc)
            seen = list(mock.received_specs)
        finally:
            mock.stop()
        check("a picture that cannot be prepared is the job's error by the preparation's own sentence, and the core was never handed the job",
              "last frame could not be prepared for the core's picture stage" in failure and not seen, failure)
    finally:
        (bridge.first_frame_pixels_prestage, bridge.last_frame_pixels_prestage, bridge.core_text_prestage, bridge._flush_worker_vram, bridge._encode_picture_via_child,
         bridge.first_frame_prestage, bridge.last_frame_prestage) = real
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ H. mutants
def section_mutants() -> None:
    claimed = {**FAMILY_CAPS, STAGE: "e2e_verified"}
    carried = {**FAMILY_CAPS, STAGE: "build_verified"}
    both = {"image_b64": B64, "image_end_b64": B64}
    start = {"image_b64": B64}
    with _Env(ZETHUS_PICTURE_CORE=None):
        original = routing.picture_encode_stage
        routing.picture_encode_stage = lambda caps, minimum=None: (True, "")
        always = decide(both, FAMILY_CAPS).mode
        routing.picture_encode_stage = original
        check("MUTANT: the stage always taken sends pictures to a core that never advertised it (D's check would go red)", always == "hybrid" and decide(both, FAMILY_CAPS).mode == "legacy")
        routing.picture_encode_stage = lambda caps, minimum=None: (False, "")
        never = decide(both, claimed).mode
        routing.picture_encode_stage = original
        check("MUTANT: the stage never taken ends every pictured job at the route (D's check would go red)", never == "legacy" and decide(both, claimed).mode == "hybrid")
        wanted = bridge.core_pictures_wanted
        bridge.core_pictures_wanted = lambda job, family, core_capabilities=None: True
        try:
            check("MUTANT: pixels wanted for every job would prepare a picture a text-to-video job does not have (E's check would go red)",
                  bridge.core_pictures_wanted({}, "ltx25_distilled", {}) is True and not wanted({}, "ltx25_distilled", {}))
        finally:
            bridge.core_pictures_wanted = wanted
        # the rule's two halves: the word and the claim
        with _Env(ZETHUS_PICTURE_CORE="1"):
            check("the owner's word takes an unclaimed stage; remove the word and it is not taken (the word is what decides)", routing.picture_encode_stage(carried)[0] is True)
        check("...and without the word the unclaimed stage is not taken", routing.picture_encode_stage(carried)[0] is False)
        check("a staged state that is not a state is not taken either", routing.picture_encode_stage({STAGE: "verified-ish"})[0] is False)
    # the fixture's guard: a writer that moves the bytes turns the tool's --check red (the core's test, reading the committed file, would not notice: that is this check's job)
    # (Two mutants that cannot be written are not here: the file's writer casts what it is given to float32 and sorts the tensors' names itself, so a writer handed float64 or
    # the stages in the other order makes the same bytes, and the check rightly stays green.)
    golden = _golden_tool()
    writer = pixels.write_picture_pixels

    def channels_first(path, arrays):
        return writer(path, {k: np.moveaxis(v, -1, 1) for k, v in arrays.items()})

    def drifted_recipe(path, arrays):                                                     # a recipe that is not v / 127.5 - 1 any more
        return writer(path, {k: v * np.float32(1.0001) for k, v in arrays.items()})

    def padded_header(path, arrays):                                                      # the header padded with spaces to a multiple of eight bytes, as other writers' are
        made = writer(path, arrays)
        blob = Path(path).read_bytes()
        length = int.from_bytes(blob[:8], "little")
        padded = length + (-length) % 8
        assert padded != length, "the fixture's header must be unaligned for this mutant to mean anything"
        shifted = (padded).to_bytes(8, "little") + blob[8:8 + length] + b" " * (padded - length) + blob[8 + length:]
        Path(path).write_bytes(shifted)
        return made

    for label, mutated in (("writes the pictures channels first", channels_first), ("is not the recipe's v / 127.5 - 1", drifted_recipe), ("pads its header to eight bytes", padded_header)):
        pixels.write_picture_pixels = mutated
        try:
            code, said = _run_golden_check(golden)
        except Exception as exc:                                                          # a writer that refuses the mutant's arrays is as red as one that differs
            code, said = 1, f"{type(exc).__name__}: {exc}"
        finally:
            pixels.write_picture_pixels = writer
        check(f"MUTANT: a writer that {label} fails the fixture's --check", code == 1, said[:100])
    check("...and the unmutated writer passes it again", _run_golden_check(golden)[0] == 0)


def main() -> int:
    for title, section in (("A. the core's source", section_core_source), ("B. the preparation", section_preparation), ("C. the engine's own functions beside the module", section_engine_parity),
                           ("D. the route decision", section_route), ("E. who gets the pixels", section_wanted), ("F. the pre-stage", section_prestage),
                           ("G. the dispatch, through a mock core", section_dispatch), ("H. mutants", section_mutants)):
        print(f"\n== {title}")
        section()
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
