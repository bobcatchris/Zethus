"""CPU probe: the inpaint path up to the pipeline's door (Z-022). No GPU, no torch.

  A  ``work_size``: the job is sized to the picture (its proportions, on the 32-pixel grid, within the pixel
     budget, never enlarged, never below the minimum side), over a table of real and extreme shapes.
  B  ``plan``: the guide picture has the area to replace painted red and nothing else changed; the cells the
     pipeline is told to repaint are whole 16-pixel blocks that contain every pixel the mask touches, a stroke
     thinner than a cell included.
  C  ``paste_back``: outside the mask the result is the picture's own bytes, inside it is the generated
     picture, the soft edge blends, and the result has the picture's size (a 1536 px working size for a 3000 px
     picture included).
  D  ``check``: what is refused, with the reason a person can act on (empty mask, mask of another shape, not a
     picture, a path out of the outputs folder, a URL of another host, a decompression bomb), and that a photo
     tagged as rotated is read upright, the way the mask was painted over it.
  E  the gateway: a request without a mask is untouched; a mask without a picture, a model that cannot inpaint
     (a video model, an id the catalogue does not list) and a pending model are refused (422 / 501) before the
     worker hears of them; a model that can inpaint is accepted and its job carries both pictures.
  F  the catalogue (``features.inpaint``) and the engine's own refusal for a family that cannot repaint.
  G  a large picture (the 7680 x 5120 enlargement among the outputs, when it is there): plan and paste-back stay
     inside the memory and time a person waits for.

    python tools/ops/probe_inpaint_plan.py
"""
from __future__ import annotations

import asyncio
import base64
import io
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi import HTTPException                       # noqa: E402

from app import config, inpaint                          # noqa: E402
from app import main as gateway                          # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def picture(width: int, height: int, seed: int = 7) -> Image.Image:
    """A picture with detail everywhere, so a mix-up of pixels cannot go unseen."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 255, width, dtype=np.float32)[None, :, None] * np.ones((height, 1, 3), np.float32)
    noise = rng.integers(0, 40, (height, width, 3)).astype(np.float32)
    return Image.fromarray(np.clip(ramp * 0.8 + noise, 0, 255).astype(np.uint8))


def mask_of(width: int, height: int, boxes=(), soft: float = 0.0) -> Image.Image:
    layer = Image.new("L", (width, height), 0)
    for left, top, right, bottom in boxes:
        layer.paste(255, (left, top, right, bottom))
    return layer.filter(ImageFilter.GaussianBlur(soft)) if soft else layer


# -- A. sizing -----------------------------------------------------------------------------------------
BUDGET = config.INPAINT_MAX_PIXELS
shapes = [(1024, 1024), (1280, 720), (1376, 768), (768, 576), (720, 1280), (2048, 1152), (1536, 1536),
          (2048, 2048), (3000, 2000), (4000, 3000), (7680, 5120), (8192, 2048), (2048, 8192), (300, 200), (100, 100)]
for width, height in shapes:
    work = inpaint.work_size(width, height, 32)
    on_grid = work[0] % 32 == 0 and work[1] % 32 == 0
    in_budget = work[0] * work[1] <= BUDGET
    big_enough = min(work) >= config.INPAINT_MIN_SIDE
    own = width * height
    lift = max(1.0, config.INPAINT_MIN_SIDE / min(width, height))
    aim = min(BUDGET, own * lift * lift)
    near_own = abs(work[0] * work[1] / aim - 1) <= 0.12              # about the picture's own area, bar the budget and the floor
    drift = abs((work[0] / work[1]) / (width / height) - 1)
    check(on_grid and in_budget and big_enough and near_own and drift <= 0.01,
          f"work_size {width}x{height} -> {work[0]}x{work[1]}",
          f"area {work[0] * work[1] / 1e6:.2f} MP, proportions off by {drift:.2%}")
check(inpaint.work_size(1024, 1024, 32) == (1024, 1024) and inpaint.work_size(768, 576, 32) == (768, 576),
      "a picture already on the grid keeps its own size (1024x1024, 768x576)")
check(inpaint.work_size(1280, 720, 32)[0] / inpaint.work_size(1280, 720, 32)[1] in (1312 / 736, 1248 / 704),
      "1280x720 (not on the grid) takes the neighbouring grid size that stretches it least, not the first one that fits",
      str(inpaint.work_size(1280, 720, 32)))
check(inpaint.work_size(2048, 1152, 32) == (2048, 1152), "2048x1152 is exactly the budget and is not shrunk")
check(inpaint.work_size(8192, 128, 32)[0] * inpaint.work_size(8192, 128, 32)[1] <= BUDGET,
      "a shape too extreme for the neighbouring sizes still lands inside the budget", str(inpaint.work_size(8192, 128, 32)))
check(inpaint.work_size(4000, 3000, 16)[0] % 16 == 0, "a 16-pixel grid is honoured too")
check(inpaint.output_size(7680, 5120) == (7680, 5120) and inpaint.output_size(12000, 6000) == (8192, 4096),
      "the result goes back at the picture's own size, brought down only past the longest-edge limit")

# -- B. the plan ---------------------------------------------------------------------------------------
W, H = 1280, 720
base = picture(W, H)
mask = mask_of(W, H, boxes=[(400, 200, 640, 360), (100, 500, 300, 503)])         # a block, and a stroke 3 px thin
plan = inpaint.plan(data_url(base), data_url(mask), 32)
WW, WH = plan.work
check(plan.size == (W, H) and WW % 32 == 0 and WH % 32 == 0 and abs(WW * WH / (W * H) - 1) < 0.08,
      "the plan keeps the picture's size and works at about its own size on the grid", f"size {plan.size}, work {plan.work}")
check(plan.cells.shape == (WH, WW) and set(np.unique(plan.cells)) == {0, 255}, "the repaint cells are a 0/255 picture at the working size")
blocks = plan.cells.reshape(WH // 16, 16, WW // 16, 16)
uniform = (blocks.min(axis=(1, 3)) == blocks.max(axis=(1, 3))).all()
check(bool(uniform), "every 16x16 block is all repainted or all kept (the pipeline decides per cell)")
mask_at_work = np.asarray(mask.resize(plan.work, Image.Resampling.BILINEAR))
check(bool((plan.cells[mask_at_work > inpaint.TOUCHED_LEVEL] == 255).all()),
      "every pixel the mask touches lies in a repainted cell (the 3 px stroke included)")
thin_row = int(round(501 * WH / H))
check(bool((plan.cells[thin_row, int(120 * WW / W):int(280 * WW / W)] == 255).all()), "the 3 px stroke is repainted along its whole length", f"row {thin_row}")
share = float((plan.cells > 0).mean())
check(0.03 < share < 0.2, "the repainted cells are a small part of the picture, not the picture", f"{share:.1%}")
resized = np.asarray(base.resize(plan.work, Image.Resampling.LANCZOS))
keep = plan.cells == 0
check(bool((plan.guide[keep] == resized[keep]).all()), "outside the repainted cells the guide picture is the picture, resized")
check(bool((plan.guide[~keep] == np.array(inpaint.GUIDE_FILL, np.uint8)).all()), "inside them it is red")
check(plan.guide.shape == (WH, WW, 3) and plan.guide.dtype == np.uint8, "the guide is (h, w, 3) uint8 at the working size")
check(abs(plan.coverage - float(np.asarray(mask).mean()) / 255) < 0.005, "coverage is the share of the picture the mask covers",
      f"{plan.coverage:.2%}")
check("repainted" in inpaint.describe(plan) and f"{WW}x{WH}" in inpaint.describe(plan) and f"{W}x{H}" in inpaint.describe(plan),
      "the note says what was repainted and at what size",
      inpaint.describe(plan))

# -- C. pasting back -----------------------------------------------------------------------------------
rng = np.random.default_rng(3)
generated = rng.integers(0, 256, (WH, WW, 3), dtype=np.uint8)
result = inpaint.paste_back(plan, generated)
base_arr = np.asarray(base)
hard = plan.mask == 0
check(result.shape == (720, 1280, 3) and result.dtype == np.uint8, "the result has the picture's size", str(result.shape))
check(bool((result[hard] == base_arr[hard]).all()), "outside the mask the result is the picture's own bytes",
      f"{int(hard.sum())} pixels compared")
full = plan.mask == 1
stretched = np.asarray(Image.fromarray(generated).resize((W, H), Image.Resampling.LANCZOS))
check(bool((result[full] == stretched[full]).all()) and int(full.sum()) > 0, "inside the mask it is the generated picture",
      f"{int(full.sum())} pixels compared")
soft = inpaint.plan(data_url(base), data_url(mask_of(W, H, boxes=[(400, 200, 640, 360)], soft=8)), 32)
soft_result = inpaint.paste_back(soft, generated)
edge = (soft.mask > 0.2) & (soft.mask < 0.8)
w_edge = soft.mask[edge][:, None]
expected = np.rint(base_arr[edge].astype(np.float32) * (1 - w_edge) + stretched[edge].astype(np.float32) * w_edge)
check(int(edge.sum()) > 500 and bool((np.abs(soft_result[edge].astype(np.float32) - expected) <= 1).all()),
      "the brush's soft edge is the blend between the two", f"{int(edge.sum())} edge pixels")
unchanged_far = soft.mask == 0
check(bool((soft_result[unchanged_far] == base_arr[unchanged_far]).all()), "with a soft brush the far side is still the picture, byte for byte")
# a picture larger than the working size: the generated picture is brought up to it
wide = picture(3000, 2000, seed=11)
wide_mask = mask_of(1500, 1000, boxes=[(500, 300, 900, 700)], soft=4)
wide_plan = inpaint.plan(data_url(wide), data_url(wide_mask), 32)
wide_gen = rng.integers(0, 256, (wide_plan.work[1], wide_plan.work[0], 3), dtype=np.uint8)
wide_result = inpaint.paste_back(wide_plan, wide_gen)
wide_hard = wide_plan.mask == 0
check(wide_plan.size == (3000, 2000) and wide_plan.work[0] * wide_plan.work[1] <= BUDGET and wide_plan.work != wide_plan.size,
      "a 3000x2000 picture is repainted at a smaller working size and returned at 3000x2000",
      f"work {wide_plan.work}, result {wide_result.shape[1]}x{wide_result.shape[0]}")
check(wide_result.shape == (2000, 3000, 3) and bool((wide_result[wide_hard] == np.asarray(wide)[wide_hard]).all()),
      "its unmasked 3000x2000 pixels are the picture's own bytes")

# -- D. what is refused --------------------------------------------------------------------------------
good_base, good_mask = data_url(picture(640, 360)), data_url(mask_of(640, 360, boxes=[(100, 80, 300, 200)]))
check(inpaint.check(good_base, good_mask)["size"] == (640, 360), "a matching pair is accepted and its size reported")
# a phone photo stores its pixels sideways and says so in an EXIF tag; the mask was painted over the upright picture
exif = Image.Exif()
exif[0x0112] = 6                                                         # "rotate 90 degrees clockwise to display"
tagged = io.BytesIO()
picture(360, 640).save(tagged, format="JPEG", exif=exif)                  # stored 360 wide and 640 tall: upright it is 640 x 360
tagged_url = "data:image/jpeg;base64," + base64.b64encode(tagged.getvalue()).decode()
try:
    upright = inpaint.check(tagged_url, good_mask)["size"]
    check(upright == (640, 360), "a photo tagged as rotated is read upright, the way the mask was painted over it", str(upright))
except inpaint.InpaintError as exc:
    check(False, "a photo tagged as rotated is read upright, the way the mask was painted over it", str(exc))
bomb = Image.new("L", (12000, 9000))                                      # 108 MP of zeros: a few hundred KB as a PNG
bomb_url = data_url(bomb)
del bomb
refusals = [
    ("an empty mask", good_base, data_url(mask_of(640, 360)), "empty"),
    ("a mask of another shape", good_base, data_url(mask_of(360, 640, boxes=[(10, 10, 200, 200)])), "proportions"),
    ("a picture that is not one", "data:image/png;base64,AAAA", good_mask, "could not be read"),
    ("a data URL that is not base64", "data:image/png,abc", good_mask, "base64"),
    ("a file: URL", "file:///C:/Windows/win.ini", good_mask, "data URL"),
    ("a disk path", r"C:\Windows\win.ini", good_mask, "data URL"),
    ("a path out of the outputs folder", "/outputs/../backend/app/config.py", good_mask, "leaves the outputs folder"),
    ("an output that does not exist", "/outputs/videos/not_a_real_picture.png", good_mask, "no such picture"),
    ("a URL of another host (its path is read here, nothing is fetched)", "http://example.invalid/outputs/videos/not_a_real_picture.png",
     good_mask, "no such picture"),
    ("a URL outside /outputs", "http://example.invalid/pictures/a.png", good_mask, "data URL"),
    ("a decompression bomb", bomb_url, good_mask, "megapixels"),
    ("a mask that is not a picture", good_base, "data:image/png;base64,AAAA", "could not be read"),
]
for label, base_ref, mask_ref, needle in refusals:
    try:
        inpaint.check(base_ref, mask_ref)
        check(False, f"refused: {label}")
    except inpaint.InpaintError as exc:
        check(needle in str(exc), f"refused: {label}", str(exc))

existing = sorted((config.OUTPUTS_ROOT / "videos").glob("*.png"))
existing = [p for p in existing if "_up_" not in p.name and p.stat().st_size < 4_000_000]
if existing:
    url = "/outputs/videos/" + existing[-1].name
    shape = Image.open(existing[-1]).size
    info = inpaint.check(url, data_url(mask_of(*shape, boxes=[(10, 10, 60, 60)])))
    check(info["size"] == shape, f"a picture the studio rendered is read by its /outputs/ URL ({existing[-1].name})", str(info["size"]))
    host_info = inpaint.check("http://192.168.1.20:31101" + url, data_url(mask_of(*shape, boxes=[(10, 10, 60, 60)])))
    check(host_info["size"] == shape, "and with a host in front of it (a phone on the LAN names it that way)")

# -- E. the gateway -------------------------------------------------------------------------------------
models = gateway._discover_models()
checkpoints = [m for m in models if m["role"] == "checkpoint"]
can = [m for m in checkpoints if m["features"].get("inpaint") == "ready"]
cannot = [m for m in checkpoints if m["features"].get("inpaint") != "ready"]
check(len(can) > 0 and all(m["engine_family"].startswith("qwen21") for m in can),
      "the checkpoints that can inpaint are the Qwen Image 2.1 ones", ", ".join(m["model_id"] for m in can))
video = next((m for m in cannot if m["kind"] == "video"), None)


class FakeQueue:
    def __init__(self):
        self.items: list[dict] = []

    def put(self, item):
        self.items.append(item)


worker_calls = {"n": 0}


async def worker_up() -> bool:
    worker_calls["n"] += 1
    return True


def post(model_id: str, **extra):
    return asyncio.run(gateway.generate(gateway.GenerateRequest(model_id=model_id, prompt="a wooden boat", **extra)))


def refused(model_id: str, **extra):
    state.active_job_id = None
    before = (worker_calls["n"], len(fake.items))
    try:
        post(model_id, **extra)
    except HTTPException as exc:
        return exc.status_code, str(exc.detail), (worker_calls["n"], len(fake.items)) == before
    return None, "", False


state = gateway.state
saved = (state.cmd_q, state.ensure_worker, state.active_job_id)
fake = FakeQueue()
state.cmd_q, state.ensure_worker = fake, worker_up
try:
    qwen = can[0]["model_id"]
    state.active_job_id = None
    post(qwen, resolution="1344x768")
    check(len(fake.items) == 1 and not fake.items[0]["mask_png"] and not fake.items[0]["base_image_url"],
          "a request without a mask runs as it always did")
    state.active_job_id = None
    post(video["model_id"] if video else qwen)
    check(len(fake.items) == 2, "a video model without a mask is not touched either")

    code, detail, quiet = refused(qwen, mask_png=good_mask)
    check(code == 422 and "base_image_url" in detail and quiet, "a mask with no picture: 422, the worker never hears of it", detail)
    code, detail, quiet = refused(qwen, base_image_url=good_base)
    check(code == 422 and "mask_png" in detail and quiet, "a picture with no mask: 422", detail)
    if video:
        code, detail, quiet = refused(video["model_id"], mask_png=good_mask, base_image_url=good_base)
        check(code == 422 and "cannot inpaint" in detail and can[0]["model_id"] in detail and quiet,
              f"{video['model_id']} cannot inpaint: 422 naming the models that can", detail)
    code, detail, quiet = refused("auto", mask_png=good_mask, base_image_url=good_base)
    # Z-415: the gateway refuses an id that names no checkpoint and no family before it asks what the picture
    # needs, and words that refusal from the catalogue (not "cannot inpaint"). What this check is for: a 422 that
    # names the id, with the worker never hearing of the job. The sentence is the gateway's, not the probe's,
    # and so is the quoting around the id.
    check(code == 422 and any(word.strip("'\".,;:") == "auto" for word in detail.split()) and quiet,
          "a model id the catalogue does not list is refused: 422 naming the id, the worker never hears of it", detail)
    # Krea Noct has a loader and a pending inpaint, but no weights file here: list it as if it were on disk
    pending_entry = {**eb.describe_model("KreaNoct_V4_int8_convrot", "krea"), "model_id": "KreaNoct_V4_int8_convrot"}
    real_discover = gateway._discover_models
    gateway._discover_models = lambda: real_discover() + [pending_entry]
    try:
        code, detail, quiet = refused("KreaNoct_V4_int8_convrot", mask_png=good_mask, base_image_url=good_base)
    finally:
        gateway._discover_models = real_discover
    check(pending_entry["runnable"] and pending_entry["features"]["inpaint"] == "pending" and code == 501
          and "not wired" in detail and quiet,
          "a runnable checkpoint whose inpaint is pending: 501, not wired yet, naming the models that can", detail)
    code, detail, quiet = refused(qwen, mask_png=data_url(mask_of(640, 360)), base_image_url=good_base)
    check(code == 422 and "empty" in detail and quiet, "an empty mask on a model that can inpaint: 422 before any worker", detail)
    code, detail, quiet = refused(qwen, mask_png=good_mask, base_image_url="/outputs/../backend/app/config.py")
    check(code == 422 and "outputs folder" in detail and quiet, "a path out of the outputs folder: 422", detail)

    for model in can:
        state.active_job_id = None
        before = len(fake.items)
        post(model["model_id"], mask_png=good_mask, base_image_url=good_base, resolution="832x480")
        job = fake.items[-1]
        check(len(fake.items) == before + 1 and job["mask_png"] == good_mask and job["base_image_url"] == good_base,
              f"{model['model_id']}: accepted, and the job carries both pictures")
finally:
    state.cmd_q, state.ensure_worker, state.active_job_id = saved

# -- F. the catalogue and the engine's own refusal --------------------------------------------------------
states = {m["engine_family"]: m["features"]["inpaint"] for m in checkpoints}
check(all(v == "ready" for k, v in states.items() if k.startswith("qwen21")) and
      all(v == "none" for k, v in states.items() if not k.startswith(("qwen21", "krea"))),
      "features.inpaint: ready for both Qwen Image 2.1 checkpoints, none for the video families", str(states))
check(eb.FAMILY_SPECS["krea_noct"]["features"]["inpaint"] == "pending" and eb.family_features("krea_noct")["inpaint"] == "pending",
      "Krea Noct is pending (there is no weights file to run it on)")
check(all("inpaint" in eb.describe_model(name, folder)["features"] for name, folder in
          (("qwen-image-2.1-turbo-int8-convrot", "qwen_2_1"), ("something_new", "qwen_2_1"), ("something_new", "general"))),
      "every shape describe_model returns carries the inpaint feature")
# The generator's own refusal (generate() raised "cannot inpaint" for a family without a masked call) went with the generator
# (handoff 2026-12-20). The route is the door now: a mask on a family whose core route does not define it is a decision the
# dispatch ends by name, and nothing is staged.
from app.engine.ipc import routing                              # noqa: E402

_nvidia = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "total_vram_mb": 16303}
_cell = routing.capability_cell
routing.capability_cell = lambda hardware: _cell(hardware).replace("windows+", "linux+", 1)      # the manifest's rows are the Linux cells'
try:
    ended = []
    for family, caps in (("wan22", {"model.wan22": "e2e_verified"}), ("ltx25_distilled", {"model.ltx25_distilled": "e2e_verified"})):
        decision = routing.route_for(family, family, hardware=_nvidia, core_capabilities=caps,
                                     inputs=routing.job_inputs({"model_id": family, "mask_png": good_mask, "base_image_url": good_base}))
        ended.append((family, decision.mode, "mask" in decision.reason))
    check(all(mode == "legacy" for _family, mode, _named in ended) and all(named for _f, _m, named in ended[1:]),
          "the native route refuses a mask for a family that cannot repaint, even past the gateway (wan22 has no core route at all; the LTX route names the mask)",
          str(ended)[:200])
finally:
    routing.capability_cell = _cell

# -- G. a large picture ---------------------------------------------------------------------------------
large = [p for p in (config.OUTPUTS_ROOT / "videos").glob("*_up_*.png") if Image.open(p).size == (7680, 5120)]
if large:
    url = "/outputs/videos/" + large[-1].name
    started = time.perf_counter()
    big_mask = data_url(mask_of(1536, 1024, boxes=[(600, 300, 900, 600)], soft=6))
    big = inpaint.plan(url, big_mask, 32)
    planned = time.perf_counter() - started
    gen = rng.integers(0, 256, (big.work[1], big.work[0], 3), dtype=np.uint8)
    started = time.perf_counter()
    out = inpaint.paste_back(big, gen)
    pasted = time.perf_counter() - started
    outside = big.mask == 0
    check(big.size == (7680, 5120) and big.work[0] * big.work[1] <= BUDGET and out.shape == (5120, 7680, 3),
          "the 7680x5120 enlargement is repainted at a working size within the budget and comes back at 7680x5120",
          f"work {big.work}, planned in {planned:.1f} s, pasted in {pasted:.1f} s")
    check(bool((out[outside] == big.base[outside]).all()), "its unmasked pixels are untouched", f"{int(outside.sum()) / 1e6:.1f} MP compared")
    check(planned < 20 and pasted < 20, "plan and paste-back each take well under 20 s")
else:
    print("[SKIP] no 7680x5120 enlargement among the outputs")

print(f"\n{'ALL PASS' if failures == 0 else f'{failures} FAIL'}")
sys.exit(1 if failures else 0)
