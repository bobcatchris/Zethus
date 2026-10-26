"""Probe: the fast 4x upscaler (``app.engine.mosr``) against its published weights.

  cpu   no GPU: tile cutting invariants, strict weight load and licence metadata, the author's ONNX
        export as an independent reference (numbers must agree), tiled == whole-image on a small
        picture, size limits;
  gpu   ONE process on the card: precision (fp32 / fp16 / bf16 against fp32), tile margin vs seam error,
        throughput by tile size, the shipping path through the memory profile, fidelity on a portrait
        and on typography (low-resolution input made from a known high-resolution picture), VRAM peak
        and shared-memory spill. Writes ``outputs/receipts/mosr/probe_<stamp>.json`` and sample crops.

    python tools/ops/probe_mosr.py cpu
    python tools/ops/probe_mosr.py gpu          (Rule 1: nothing else may be using the card)
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                                  # noqa: E402
from app.engine import engine_bridge                    # noqa: E402  (torch-free)

# the worker's ROCm / MIOpen flags go in before torch starts, exactly as the worker does it; measured
# without them every new convolution shape pays a tuning pass (seconds) and MIOpen logs a heuristics error
engine_bridge.set_environment_defaults()

import torch                                            # noqa: E402
from PIL import Image, ImageDraw, ImageFont             # noqa: E402

from app.engine import mosr                             # noqa: E402

TEMP = ROOT / "Temp"
REF_DIR = TEMP / "mosr_ref"
RECEIPTS = ROOT / "outputs" / "receipts" / "mosr"
ONNX = TEMP / "downloads" / "mosr" / "4xNomos2_hq_mosr_fp32.onnx"
ORT_PYTHON = TEMP / "ort-venv" / "Scripts" / "python.exe"
SAMPLES = TEMP / "mosr_samples"          # stills from earlier live generations, copied here once (outputs/ is not stable)
WEIGHTS = config.CKPTS_DIR / "upscalers" / mosr.WEIGHTS_FILE

failures = 0
skipped = 0
report: dict = {}


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def skip(label: str, why: str) -> None:
    global skipped
    skipped += 1
    print(f"[SKIP] {label}  -- {why}")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def luma(a: np.ndarray) -> np.ndarray:
    return (a[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114]))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of the luma channel, 11x11 gaussian window (sigma 1.5), the usual constants."""
    x, y = luma(a), luma(b)
    ax = np.arange(11) - 5
    g = np.exp(-(ax ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()

    def blur(img):
        t = torch.from_numpy(img)[None, None]
        k = torch.from_numpy(g)
        t = torch.nn.functional.conv2d(t, k.view(1, 1, 1, 11))
        t = torch.nn.functional.conv2d(t, k.view(1, 1, 11, 1))
        return t[0, 0].numpy()

    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))))


def laplacian_energy(a: np.ndarray) -> float:
    """Variance of the Laplacian of the luma: how much fine detail a picture carries."""
    l = luma(a)
    lap = 4 * l[1:-1, 1:-1] - l[:-2, 1:-1] - l[2:, 1:-1] - l[1:-1, :-2] - l[1:-1, 2:]
    return float(lap.var())


def bicubic(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((width, height), Image.BICUBIC))


def lowres_of(hr: np.ndarray, factor: int = 4) -> np.ndarray:
    h, w = hr.shape[:2]
    return bicubic(hr, w // factor, h // factor)


def typography_image(width: int, height: int, sizes: tuple, table_sizes: tuple) -> np.ndarray:
    """Paragraphs in three typefaces at the given pixel heights, then a table row: the high-resolution
    original of a text picture. The sizes are the ones AFTER the 4x reduction times four."""
    image = Image.new("RGB", (width, height), (250, 250, 247))
    draw = ImageDraw.Draw(image)
    fonts = Path("C:/Windows/Fonts")
    faces = [fonts / "arial.ttf", fonts / "times.ttf", fonts / "consola.ttf"]
    faces = [f for f in faces if f.is_file()]
    if not faces:
        raise SystemExit("no system fonts to draw the typography sample with")
    text = ("Invoice 2026-10-26   Total 1,284.50 EUR   Ref. ZX-0912-44   The quick brown fox jumps over the lazy dog. "
            "Pack my box with five dozen liquor jugs. 0123456789 ffi fl & @ #")
    margin = max(12, sizes[0] // 3)
    y = margin // 2
    for index, size in enumerate(sizes):
        font = ImageFont.truetype(str(faces[index % len(faces)]), size)
        line = text[: max(10, int((width - 2 * margin) / (size * 0.52)))]
        draw.text((margin, y), line, font=font, fill=(18, 18, 22))
        y += int(size * 1.5) + 4
    bar = max(2, table_sizes[0] // 8)
    draw.rectangle((margin, y + 6, width - margin, y + 6 + bar), fill=(30, 30, 30))
    step = (width - 2 * margin) // 5
    for column, label in enumerate(("QTY", "UNIT", "PRICE", "TAX", "SUM")):
        draw.text((margin + column * step, y + 16 + bar), label, font=ImageFont.truetype(str(faces[0]), table_sizes[0]), fill=(20, 20, 20))
        draw.text((margin + column * step, y + 24 + bar + table_sizes[0]), f"{(column + 3) * 17.25:.2f}",
                  font=ImageFont.truetype(str(faces[-1]), table_sizes[1]), fill=(20, 20, 20))
    return np.asarray(image)


# text heights in the 4x-reduced input: realistic = what a generated poster or sign carries (14-48 px),
# stress = fine print (2-10 px), far below what any upscaler can read back
TYPOGRAPHY = {
    "typography_14to48px": dict(width=2048, height=1152, sizes=(192, 128, 96, 72, 56), table_sizes=(64, 56)),
    "typography_2to10px_stress": dict(width=1024, height=512, sizes=(40, 28, 20, 16, 13, 11, 9), table_sizes=(15, 14)),
}


def load_sample(name: str) -> np.ndarray:
    """A real generated still as an opaque RGB array (a cut-out is composited on mid grey), or the
    realistic typography picture when the sample folder is missing."""
    path = SAMPLES / f"{name}.png"
    if not path.is_file():
        return typography_image(**TYPOGRAPHY["typography_14to48px"])
    image = Image.open(path)
    if image.mode == "RGBA":
        backdrop = Image.new("RGBA", image.size, (128, 128, 128, 255))
        image = Image.alpha_composite(backdrop, image)
    return np.array(image.convert("RGB"))


def ink_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of the dark ink of two pictures of dark text on light paper: 1.0 = the same glyph shapes."""
    ink_a, ink_b = luma(a) < 128, luma(b) < 128
    return float((ink_a & ink_b).sum() / max(1, (ink_a | ink_b).sum()))


def montage(path: Path, tiles: list, box: tuple, zoom: int = 2) -> None:
    """Crop ``box`` (x0, y0, x1, y1) of every (label, picture) and stack the crops, enlarged without smoothing."""
    from PIL import ImageDraw as _Draw
    w, h = (box[2] - box[0]) * zoom, (box[3] - box[1]) * zoom
    canvas = Image.new("RGB", (w, (h + 18) * len(tiles)), (40, 40, 40))
    pen = _Draw.Draw(canvas)
    for index, (label, picture) in enumerate(tiles):
        top = index * (h + 18)
        canvas.paste(Image.fromarray(picture).crop(box).resize((w, h), Image.NEAREST), (0, top + 18))
        pen.text((6, top + 3), label, fill=(255, 255, 255))
    canvas.save(path)


# ---------------------------------------------------------------------------------------------
def stage_cpu() -> None:
    print("== cpu: tiles, weights, independent reference ==")

    # 1. tile cutting
    rng = random.Random(7)
    bad = []
    for _ in range(4000):
        tile = rng.choice((64, 96, 128, 256, 384, 512, 640, 1024))
        margin = rng.randint(0, tile // 4)
        length = rng.randint(1, 9000)
        spans = mosr.tile_spans(length, tile, margin)
        keeps = [(k0, k1) for _s, _e, k0, k1 in spans]
        ok = keeps[0][0] == 0 and keeps[-1][1] == length
        ok &= all(keeps[i][1] == keeps[i + 1][0] for i in range(len(keeps) - 1))
        ok &= all(0 <= s <= k0 < k1 <= e <= length for s, e, k0, k1 in spans)
        ok &= all(e - s <= tile for s, e, _k0, _k1 in spans)
        ok &= all((k0 - s) >= min(margin, k0) and (e - k1) >= min(margin, length - k1) for s, e, k0, k1 in spans)
        sizes = [k1 - k0 for k0, k1 in keeps]
        ok &= max(sizes) - min(sizes) <= 1 or len(sizes) == 1
        if not ok:
            bad.append((length, tile, margin))
    check(not bad, "tile_spans: 4000 random axes are covered exactly, disjoint, within the tile, margins kept, cores balanced",
          str(bad[:3]))
    check(mosr.tile_spans(500) == [(0, 500, 0, 500)], "a picture smaller than a tile is one tile")
    check(mosr.tile_count(4000, 3000) == len(mosr.tile_spans(4000)) * len(mosr.tile_spans(3000)), "tile_count is rows x columns")

    # 2. weights
    check(WEIGHTS.is_file(), "weights are in the weight store", str(WEIGHTS))
    from safetensors import safe_open
    with safe_open(str(WEIGHTS), framework="pt") as fh:
        meta = fh.metadata() or {}
    check(meta.get("license") == "CC-BY-4.0" and meta.get("author") == mosr.MODEL_AUTHOR and meta.get("source_sha256"),
          "the licence, author and source digest travel with the weights", json.dumps(meta)[:140])
    model = mosr.load_weights(mosr.build_network(), str(WEIGHTS))
    params = sum(p.numel() for p in model.parameters())
    check(params == 4_287_600, "4,287,600 parameters, strict load", f"{params:,}")
    check(all(torch.isfinite(p).all() for p in model.parameters()), "every weight is finite")
    broken = mosr.build_network()
    state = broken.state_dict()
    state.pop("upsampler.0.bias")
    try:
        broken.load_state_dict(state, strict=True)
        check(False, "a missing tensor is refused")
    except RuntimeError:
        check(True, "a missing tensor is refused (strict load)")

    # 3. size limits
    check(mosr.fit_scale(1000, 500, 4.0) == (4000, 2000), "4x of 1000x500 is 4000x2000")
    check(mosr.fit_scale(1000, 500, 2.5) == (2500, 1250), "2.5x of 1000x500 is 2500x1250")
    check(mosr.fit_scale(3000, 2000, 4.0) == (8192, 5461), "4x of a 3000 px picture is held to 8192 px", str(mosr.fit_scale(3000, 2000, 4.0)))
    for bad_scale, text in ((1.0, "1.0"), (0.5, "0.5"), (4.01, "4.01")):
        try:
            mosr.fit_scale(100, 100, bad_scale)
            check(False, f"scale {text} is refused")
        except ValueError:
            check(True, f"scale {text} is refused")
    try:
        mosr.fit_scale(8192, 4000, 2.0)
        check(False, "a picture already at the limit is refused")
    except ValueError as exc:
        check("size limit" in str(exc), "a picture already at the limit is refused", str(exc))

    # 4. the author's ONNX export as the reference
    still = load_sample("neon_sign")
    crop = np.array(lowres_of(still)[96:144, 80:144])                     # 48 x 64 of a neon sign's edges and glow
    x = torch.from_numpy(crop).permute(2, 0, 1)[None].float() / 255.0
    with torch.inference_mode():
        mine = model(x).numpy()
    if ONNX.is_file() and ORT_PYTHON.is_file():
        REF_DIR.mkdir(parents=True, exist_ok=True)
        np.save(REF_DIR / "input.npy", x.numpy())
        run = subprocess.run([str(ORT_PYTHON), str(ROOT / "tools" / "ops" / "mosr_onnx_ref.py"), str(ONNX),
                              str(REF_DIR / "input.npy"), str(REF_DIR / "output.npy")], capture_output=True, text=True)
        if run.returncode != 0:
            check(False, "the ONNX reference ran", run.stderr[-300:])
        else:
            ref = np.load(REF_DIR / "output.npy")
            diff = np.abs(ref - mine)
            check(ref.shape == mine.shape, "same output shape as the ONNX export", f"{tuple(ref.shape)}")
            check(float(diff.max()) < 2e-3, "unclamped output equals the ONNX export",
                  f"max abs diff {diff.max():.2e}, mean {diff.mean():.2e}, range [{mine.min():.3f}, {mine.max():.3f}]")
            r8 = np.clip(ref[0].transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            m8 = np.clip(mine[0].transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            check(int(np.abs(r8.astype(int) - m8.astype(int)).max()) <= 1, "after the 8-bit rounding the pictures differ by at most 1",
                  f"max {int(np.abs(r8.astype(int) - m8.astype(int)).max())}")
            report["onnx_max_abs_diff"] = float(diff.max())
    else:
        skip("ONNX reference", f"{ONNX.name} or {ORT_PYTHON} missing")

    # 5. tiled == whole on a small picture
    small = np.array(lowres_of(still)[40:136, 60:172])                    # 96 x 112
    whole = mosr.upscale_array(model, small, device="cpu", dtype=torch.float32, tile=4096)
    tiled = mosr.upscale_array(model, small, device="cpu", dtype=torch.float32, tile=64, margin=16)
    check(whole.shape == (384, 448, 3) and tiled.shape == whole.shape, "output is 4x in both axes", str(whole.shape))
    diff = np.abs(whole.astype(int) - tiled.astype(int))
    print(f"      tiled (64 px tiles, margin 16) vs whole: max {diff.max()}, mean {diff.mean():.4f}, PSNR {psnr(whole, tiled):.1f} dB")
    check(psnr(whole, tiled) > 35.0, "a tiled result matches the whole-image result", f"{psnr(whole, tiled):.1f} dB")
    seen = []
    mosr.upscale_array(model, small[:40, :40], device="cpu", dtype=torch.float32, tile=4096,
                       progress=lambda d, t: seen.append((d, t)), check=lambda: seen.append("check"))
    check(seen == ["check", (1, 1)], "check runs before and progress after each tile", str(seen))

    class Stop(Exception):
        pass

    def stop():
        raise Stop()
    try:
        mosr.upscale_array(model, small, device="cpu", dtype=torch.float32, tile=64, margin=16, check=stop)
        check(False, "a raising check stops the loop")
    except Stop:
        check(True, "a raising check stops the loop before the first tile")
    for bad_input in (np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), np.float32)):
        try:
            mosr.upscale_array(model, bad_input, device="cpu", dtype=torch.float32)
            check(False, f"input {bad_input.shape}/{bad_input.dtype} is refused")
        except ValueError:
            check(True, f"input {bad_input.shape}/{bad_input.dtype} is refused")


# ---------------------------------------------------------------------------------------------
def gpu_run(model, image, dtype, tile=mosr.TILE, margin=mosr.MARGIN):
    torch.cuda.synchronize()
    started = time.perf_counter()
    out = mosr.upscale_array(model, image, device="cuda", dtype=dtype, tile=tile, margin=margin)
    torch.cuda.synchronize()
    return out, time.perf_counter() - started


def stage_gpu() -> None:
    from app.engine import rocm_pacing
    print("== gpu: precision, seams, speed, the shipping path, fidelity ==")
    check(torch.cuda.is_available(), "the card is visible", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    if not torch.cuda.is_available():
        return
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    free0, total0 = torch.cuda.mem_get_info()
    base_mb = (total0 - free0) / 1048576
    report["vram_before_mb"] = round(base_mb, 1)
    print(f"      dedicated VRAM in use before the probe: {base_mb:.0f} MB of {total0 / 1048576:.0f} MB")

    fp32 = mosr.load_weights(mosr.build_network(), str(WEIGHTS)).to("cuda")
    still = load_sample("dragonfly")                                       # 2048 x 2048: fine wing veins, dew, out-of-focus green

    # -- precision, on the whole picture so no tiling is involved --------------------------------
    print("-- precision (whole picture, no tiles), reference = fp32")
    sample = np.asarray(Image.fromarray(still).resize((512, 512), Image.BICUBIC))           # 512 x 512 input -> 2048 x 2048
    ref, t32 = gpu_run(fp32, sample, torch.float32, tile=4096)
    ref, t32 = gpu_run(fp32, sample, torch.float32, tile=4096)               # again, steady state
    report["precision"] = {"fp32": {"seconds": round(t32, 3)}}
    reference_dtype = {}
    for name, dtype, upcast in (("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
                                ("bf16 + float32 norm", torch.bfloat16, True)):
        mosr._LayerNorm.upcast = upcast
        net = mosr.load_weights(mosr.build_network(), str(WEIGHTS)).to("cuda", dtype)
        gpu_run(net, sample, dtype, tile=4096)                                # warm-up (kernel selection)
        out, seconds = gpu_run(net, sample, dtype, tile=4096)
        diff = np.abs(ref.astype(int) - out.astype(int)).max(axis=2)
        p, s = psnr(ref, out), ssim(ref, out)
        reference_dtype[name] = p
        report["precision"][name] = {"seconds": round(seconds, 3), "psnr_vs_fp32_db": round(p, 2), "ssim_vs_fp32": round(s, 5),
                                     "max_abs": int(diff.max()),
                                     "pixels_off_by_8_plus_pct": round(float((diff >= 8).mean()) * 100, 4),
                                     "pixels_off_by_24_plus_pct": round(float((diff >= 24).mean()) * 100, 5)}
        print(f"      {name}: {seconds:.3f} s (fp32 {t32:.3f} s), PSNR vs fp32 {p:.2f} dB, SSIM {s:.5f}, max {int(diff.max())}/255, "
              f"pixels off by >=8: {float((diff >= 8).mean()) * 100:.4f}%, >=24: {float((diff >= 24).mean()) * 100:.5f}%")
        if name == "bf16":
            heat = np.clip(diff * 8, 0, 255).astype(np.uint8)
            Image.fromarray(heat).save(RECEIPTS / "precision_bf16_error_x8.png")
        del net
    mosr._LayerNorm.upcast = False
    check(reference_dtype["bf16"] > 40.0, "bf16 (the profile's compute dtype) stays within 40 dB of fp32",
          f"{reference_dtype['bf16']:.2f} dB")
    torch.cuda.empty_cache()

    # -- tile margin vs seam error (fp32 so only the tiling differs) -----------------------------
    print("-- tile margin vs whole picture (fp32, 512 px input cut into 256 px tiles)")
    seams = {}
    for margin in (0, 8, 16, 32, 48, 64, 96):
        out, _ = gpu_run(fp32, sample, torch.float32, tile=256, margin=margin)
        diff = np.abs(ref.astype(int) - out.astype(int))
        seams[margin] = {"psnr_db": round(psnr(ref, out), 2), "max_abs": int(diff.max()), "pixels_off_by_3_plus": round(float((diff.max(axis=2) >= 3).mean()) * 100, 4)}
        print(f"      margin {margin:3d}: PSNR {seams[margin]['psnr_db']:6.2f} dB, max {seams[margin]['max_abs']:3d}, "
              f"pixels off by >=3: {seams[margin]['pixels_off_by_3_plus']}%")
    report["seams"] = seams
    check(seams[mosr.MARGIN]["psnr_db"] > 55.0, f"margin {mosr.MARGIN} tiles are invisible next to the whole picture",
          f"{seams[mosr.MARGIN]['psnr_db']} dB")

    # -- throughput ------------------------------------------------------------------------------
    print("-- throughput, bf16, whole job through the tile loop (the production dtype)")
    net16 = mosr.load_weights(mosr.build_network(), str(WEIGHTS)).to("cuda", torch.bfloat16)
    big = np.asarray(Image.fromarray(still).resize((1376, 768), Image.BICUBIC))
    speeds = {}
    for tile in (384, 512, 640, 768, 1024):
        gpu_run(net16, big, torch.bfloat16, tile=tile)                         # warm-up: every tile shape of this cut
        torch.cuda.reset_peak_memory_stats()
        out, seconds = gpu_run(net16, big, torch.bfloat16, tile=tile)
        peak = torch.cuda.max_memory_allocated() / 1048576
        speeds[tile] = {"seconds": round(seconds, 3), "tiles": mosr.tile_count(1376, 768, tile), "peak_alloc_mb": round(peak),
                        "mp_per_s": round(1376 * 768 / 1e6 / seconds, 2)}
        print(f"      tile {tile:4d}: {seconds:.3f} s for 1376x768 -> {out.shape[1]}x{out.shape[0]} "
              f"({speeds[tile]['tiles']} tiles, {speeds[tile]['mp_per_s']} input MP/s, peak {peak:.0f} MB allocated)")
    report["throughput_bf16_1376x768"] = speeds
    best_tile = min(speeds, key=lambda t: speeds[t]["seconds"])
    print(f"      fastest tile: {best_tile}")
    for name, edge in (("512x512", 512), ("1024x1024", 1024), ("2048x2048", 2048)):
        img = np.asarray(Image.fromarray(still).resize((edge, edge), Image.BICUBIC))
        gpu_run(net16, img, torch.bfloat16)
        out, seconds = gpu_run(net16, img, torch.bfloat16)
        report.setdefault("sizes_bf16", {})[name] = {"seconds": round(seconds, 3), "output": f"{out.shape[1]}x{out.shape[0]}"}
        print(f"      {name} -> {out.shape[1]}x{out.shape[0]}: {seconds:.3f} s")
        del out

    # -- fidelity: known high-resolution pictures reduced 4x, restored, compared --------------------
    print("-- fidelity against the original (input = original reduced 4x with bicubic)")
    fidelity = {}
    sets = [(label, typography_image(**spec), True) for label, spec in TYPOGRAPHY.items()]
    sets += [(name, load_sample(name), False) for name in ("neon_sign", "dragonfly", "teapot", "iron_kettle", "dragon_sticker")
             if (SAMPLES / f"{name}.png").is_file()]
    fp32_check = mosr.load_weights(mosr.build_network(), str(WEIGHTS)).to("cuda")
    for label, hr, is_text in sets:
        lr = lowres_of(hr)
        sr, _ = gpu_run(net16, lr, torch.bfloat16)
        sr32, _ = gpu_run(fp32_check, lr, torch.float32)
        h, w = hr.shape[:2]
        base = bicubic(lr, w, h)
        lanczos = np.asarray(Image.fromarray(lr).resize((w, h), Image.LANCZOS))
        row = {
            "input": f"{lr.shape[1]}x{lr.shape[0]}",
            "psnr_bicubic": round(psnr(hr, base), 2), "psnr_lanczos": round(psnr(hr, lanczos), 2), "psnr_mosr": round(psnr(hr, sr), 2),
            "ssim_bicubic": round(ssim(hr, base), 4), "ssim_mosr": round(ssim(hr, sr), 4),
            "detail_vs_original": {"bicubic": round(laplacian_energy(base) / laplacian_energy(hr), 3),
                                   "mosr": round(laplacian_energy(sr) / laplacian_energy(hr), 3)},
            "bf16_vs_fp32_psnr": round(psnr(sr32, sr), 2),
            "mean_grey_shift": {"bicubic": round(float(luma(base).mean() - luma(hr).mean()), 2),
                                "mosr": round(float(luma(sr).mean() - luma(hr).mean()), 2)},
        }
        if is_text:
            row["ink_overlap"] = {"bicubic": round(ink_overlap(hr, base), 3), "mosr": round(ink_overlap(hr, sr), 3)}
        fidelity[label] = row
        print(f"      {label} ({row['input']} in): PSNR bicubic {row['psnr_bicubic']} / lanczos {row['psnr_lanczos']} / MoSR {row['psnr_mosr']} dB; "
              f"SSIM {row['ssim_bicubic']} -> {row['ssim_mosr']}; fine detail vs original: bicubic {row['detail_vs_original']['bicubic']}, "
              f"MoSR {row['detail_vs_original']['mosr']}" + (f"; glyph ink overlap bicubic {row['ink_overlap']['bicubic']} -> MoSR "
                                                          f"{row['ink_overlap']['mosr']}" if is_text else "")
              + f"; mean grey shift MoSR {row['mean_grey_shift']['mosr']:+.2f}; bf16 vs fp32 {row['bf16_vs_fp32_psnr']} dB")
        cx, cy = w // 2 - 192, h // 2 - 96
        box = (0, 0, min(w, 520), min(h, 330)) if is_text else (max(0, cx), max(0, cy), min(w, max(0, cx) + 384), min(h, max(0, cy) + 192))
        montage(RECEIPTS / f"compare_{label}.png", [("bicubic 4x", base), ("MoSR 4x", sr), ("original", hr)], box, zoom=2)
        if label == "typography_14to48px":
            check(row["psnr_mosr"] > row["psnr_lanczos"] and row["ssim_mosr"] > row["ssim_bicubic"]
                  and row["ink_overlap"]["mosr"] > row["ink_overlap"]["bicubic"],
                  "text 14-48 px tall in the input: closer to the original than bicubic or Lanczos (PSNR, SSIM, glyph ink overlap)",
                  f"PSNR {row['psnr_lanczos']} -> {row['psnr_mosr']}, SSIM {row['ssim_bicubic']} -> {row['ssim_mosr']}, "
                  f"ink {row['ink_overlap']['bicubic']} -> {row['ink_overlap']['mosr']}")
        elif not is_text:
            # a generated still is softer than what the network was trained to produce, so PSNR / SSIM against it
            # rate the added fine detail as error. What must hold: the detail is not smoothed away, not wildly
            # exaggerated, and the picture's tone does not visibly move. The network lifts highlights a little
            # (measured -0.5 ... +3.8 of 255 on these pictures, +3.6 / +4.3 on text over white); a global shift
            # under 5 levels (2 % of full scale) is not visible, so that is the line.
            check(0.5 <= row["detail_vs_original"]["mosr"] <= 2.0 and abs(row["mean_grey_shift"]["mosr"]) < 5.0,
                  f"{label}: fine detail kept without being invented wholesale, tone unchanged",
                  f"detail x{row['detail_vs_original']['mosr']}, mean grey shift {row['mean_grey_shift']['mosr']:+.2f}")
    del fp32_check
    report["fidelity"] = fidelity

    # -- the shipping path: the memory profile ---------------------------------------------------------
    print("-- the shipping path (loaded and run through the engine's memory profile)")
    del fp32, net16
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    from app.engine import engine_bridge as eb
    model = mosr.load_weights(mosr.build_network(), str(WEIGHTS))
    started = time.perf_counter()
    offload = eb._profile_pipe({"mosr": model})
    print(f"      profile applied in {time.perf_counter() - started:.2f} s; weights now {next(model.parameters()).dtype} on {next(model.parameters()).device}")
    dtype = next(model.parameters()).dtype
    gpu_run(model, big, dtype)
    out, seconds = gpu_run(model, big, dtype)
    native = mosr.upscale_array  # noqa: F841 - the production function is the one measured above
    bf = mosr.load_weights(mosr.build_network(), str(WEIGHTS)).to("cuda", torch.bfloat16)
    expect, _ = gpu_run(bf, big, torch.bfloat16)
    p = psnr(expect, out)
    report["profile_path"] = {"dtype": str(dtype), "seconds": round(seconds, 3), "psnr_vs_plain_bf16_db": round(p, 2)}
    print(f"      1376x768 -> {out.shape[1]}x{out.shape[0]} in {seconds:.3f} s; PSNR vs the same weights run as plain bf16: {p:.2f} dB")
    check(dtype == torch.bfloat16, "the profile converts the weights to bf16 (compute dtype of the engine)", str(dtype))
    check(p > 50.0, "the profile path computes the same picture as plain bf16", f"{p:.2f} dB")
    used = torch.cuda.mem_get_info()
    used_mb = (used[1] - used[0]) / 1048576
    spill = rocm_pacing.vram_probe()[2]
    report["vram_after_mb"] = round(used_mb, 1)
    report["shared_spill_mb"] = round(spill, 3)
    print(f"      dedicated VRAM in use now {used_mb:.0f} MB, shared spill {spill:.3f} MB")
    check(used_mb <= 21280, "dedicated VRAM stays under the 20.8 GB ceiling", f"{used_mb:.0f} MB")
    check(spill <= config.VRAM_SHARED_LIMIT_MB, "shared GPU memory spill is 0.0 MB", f"{spill:.3f} MB")
    try:
        offload.release()
    except Exception:
        pass

    out_path = RECEIPTS / f"probe_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"receipt: {out_path}")


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    started = time.perf_counter()
    if stage in ("cpu", "all"):
        stage_cpu()
    if stage in ("gpu", "all"):
        stage_gpu()
    print(f"\n{'ALL PASS' if failures == 0 else str(failures) + ' FAILED'}  ({skipped} skipped, {time.perf_counter() - started:.1f} s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
