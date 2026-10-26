#!/usr/bin/env python
"""Live fast-upscale driver for the Zethus gateway.

Sends ONE fast4x upscale (a still or a clip) to a running gateway, records the telemetry stream, verifies
the file it wrote and saves a JSON proof receipt under S:\\Zethus\\outputs\\receipts\\.

    # a still from disk (travels inline), 4x
    python tools\\ops\\run_upscale_test.py --picture Temp\\mosr_samples\\neon_sign.png --tag neon
    # a clip or a still already under outputs/, 2x
    python tools\\ops\\run_upscale_test.py --input-url /outputs/receipts/mosr/e2e_clip_in.mp4 --scale 2
    # cancel part-way and check nothing is left behind
    python tools\\ops\\run_upscale_test.py --input-url /outputs/... --cancel-after 3

Rule 1 (one GPU process at a time) is enforced up front: the driver refuses to dispatch while the gateway
reports an active job. VRAM law: peak dedicated <= the gateway's cap, shared spill == 0.0 MB.

Exit code: 0 every check passed | 1 a check failed | 2 the job did not complete | 3 gateway not ready.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_generation_test import (OUTPUTS, TERMINAL, adapter_counters, collect, find_ffmpeg, get_json, http,  # noqa: E402
                                 probe_image, probe_media, summarise_vram)

CREDIT = "4xNomos2_hq_mosr"
PICTURES = (".png", ".jpg", ".jpeg", ".webp")


def read_picture(path: Path):
    """The picture as an RGB(A) array, plus whether it has any transparency."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    arr = np.asarray(rgba)
    return arr, bool(arr[..., 3].min() < 255)


def psnr(a, b) -> float:
    import numpy as np
    err = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if err == 0 else round(10.0 * float(np.log10(255.0 ** 2 / err)), 2)


async def run(args) -> int:
    base = args.base.rstrip("/")
    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws/live"

    deadline = time.time() + args.wait_ready
    health = None
    while time.time() < deadline:
        try:
            health = get_json(f"{base}/api/v1/system/health")
            if health.get("status") == "ok" and health.get("gpu") not in (None, "unknown"):
                break
        except Exception:
            pass
        await asyncio.sleep(2.0)
    else:
        print(f"[FAIL] gateway at {base} not ready after {args.wait_ready:.0f}s (last health: {health})")
        return 3
    if health.get("active_job_id"):
        print(f"[FAIL] Rule 1: gateway reports an active job ({health['active_job_id']}); refusing to dispatch")
        return 3
    cap = float(health["limits"]["vram_dedicated_cap_mb"])
    shared_limit = float(health["limits"]["vram_shared_limit_mb"])
    baseline = adapter_counters()
    print(f"[ready] {health['gpu']} | cap {cap:.0f} MB | adapter baseline (all processes): {baseline}")

    payload: dict = {"mode": "fast4x"}
    if args.scale is not None:
        payload["scale"] = args.scale
    source_file: Path | None = None
    if args.picture:
        source_file = Path(args.picture)
        raw = source_file.read_bytes()
        payload["image_b64"] = "data:image/png;base64," + base64.b64encode(raw).decode()
    else:
        payload["input_url"] = args.input_url
        url_path = OUTPUTS / args.input_url[len("/outputs/"):] if args.input_url.startswith("/outputs/") else Path(args.input_url)
        source_file = url_path if url_path.is_file() else None
    is_still = source_file is not None and source_file.suffix.lower() in PICTURES
    tag = args.tag or re.sub(r"[^A-Za-z0-9._-]+", "_", f"upscale_{(source_file.stem if source_file else 'input')}")

    ffmpeg = find_ffmpeg()
    in_media = probe_media(ffmpeg, source_file) if (ffmpeg and source_file and not is_still) else None
    in_arr, in_alpha = (read_picture(source_file) if is_still and source_file else (None, False))
    before = {p.name for p in (OUTPUTS / "videos").glob("*")} if (OUTPUTS / "videos").is_dir() else set()

    events: list = []
    ready, stop = asyncio.Event(), asyncio.Event()
    collector = asyncio.create_task(collect(ws_url, events, ready, stop))
    try:
        await asyncio.wait_for(ready.wait(), timeout=15)
    except asyncio.TimeoutError:
        print("[FAIL] telemetry socket did not open")
        stop.set()
        return 3

    t_dispatch = time.time()
    shown = {k: (f"<{len(v)} chars>" if k == "image_b64" else v) for k, v in payload.items()}
    status, _h, body = http("POST", f"{base}/api/v1/upscale", payload, timeout=120)
    if status != 200:
        print(f"[FAIL] dispatch rejected: HTTP {status} {body[:300]!r}")
        stop.set()
        return 3
    job_id = json.loads(body)["job_id"]
    print(f"[dispatch] job {job_id}: {shown}")

    terminal = None
    cancel = {"at": None, "http": None, "body": None}
    seen = 0
    while time.time() - t_dispatch < args.timeout:
        await asyncio.sleep(0.25)
        mine = [e for e in events if e.get("job_id") == job_id]
        terminal = next((e for e in mine if e["event"] in TERMINAL), None)
        if terminal:
            break
        steps = [e for e in mine if e["event"] == "step_progress"]
        for e in steps[seen:]:
            print(f"  step {e.get('step')}/{e.get('total_steps')}  {e.get('step_time_s')} s/unit  vram {e.get('vram_dedicated_mb')} MB  "
                  f"shared {e.get('vram_shared_mb')} MB")
        seen = len(steps)
        for e in mine:
            if e["event"] == "model_load" and not e.get("_shown"):
                e["_shown"] = True
                print(f"  [load] {e.get('phase')}")
        if args.cancel_after and cancel["at"] is None and len(steps) >= args.cancel_after:
            cancel["at"] = time.time()
            cancel["http"], _h, raw = http("POST", f"{base}/api/v1/cancel", {"job_id": job_id})
            cancel["body"] = raw.decode("utf-8", "replace")[:300]
            print(f"  [cancel] sent after {len(steps)} progress events: HTTP {cancel['http']} {cancel['body']}")
    t_end = time.time()
    await asyncio.sleep(2.0)
    stop.set()
    await collector

    mine = [e for e in events if e.get("job_id") == job_id]
    vram = summarise_vram(events, job_id)
    after_counters = adapter_counters()
    steps = [e for e in mine if e["event"] == "step_progress"]
    result = (terminal or {}).get("result") or {}
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    receipt: dict = {"receipt": "zethus.upscale-proof/v1", "created": datetime.now().isoformat(timespec="seconds"),
                     "base": base, "gpu": health.get("gpu"), "request": shown, "job_id": job_id,
                     "outcome": terminal["event"] if terminal else "timeout", "error": (terminal or {}).get("error"),
                     "timing": {"end_to_end_s": round(t_end - t_dispatch, 2),
                                "unit_times_s": [e.get("step_time_s") for e in steps[-3:]]},
                     "vram": {"cap_mb": cap, **vram, "adapter_before": baseline, "adapter_after": after_counters},
                     "result": result}

    if args.cancel_after:
        landed = (terminal or {}).get("_t")
        lag = round(landed - cancel["at"], 2) if landed and cancel["at"] else None
        receipt["cancel"] = {"after_events": args.cancel_after, "http": cancel["http"], "seconds_to_terminal_event": lag}
        check("job ended as cancelled", terminal is not None and terminal["event"] == "job_cancelled", receipt["outcome"])
        check("cancel landed within 30 s", lag is not None and lag <= 30.0, f"{lag} s")
        now = {p.name for p in (OUTPUTS / "videos").glob("*")} if (OUTPUTS / "videos").is_dir() else set()
        check("nothing was written", now == before, f"new files: {sorted(now - before)}")
    else:
        check("job completed", terminal is not None and terminal["event"] == "job_completed",
              receipt["outcome"] if not terminal or terminal["event"] != "job_completed" else "")
    check("vram sampled during the job", vram["samples"] > 0, f"{vram['samples']} samples")
    if vram["peak_dedicated_mb"] is not None:
        check(f"peak dedicated VRAM <= {cap:.0f} MB", vram["peak_dedicated_mb"] <= cap, f"peak {vram['peak_dedicated_mb']} MB")
        check("shared GPU memory spill == 0.0 MB", (vram["peak_shared_spill_mb"] or 0.0) <= shared_limit,
              f"peak spill {vram['peak_shared_spill_mb']} MB")
    check("no vram_violation event", not any(e["event"] == "vram_violation" for e in mine))

    if terminal and terminal["event"] == "job_completed":
        check("reported as a fast upscale", result.get("mode") == "fast4x" and result.get("family") == "fast_4x_upscale",
              f"{result.get('mode')} / {result.get('family')}")
        check("progress ran to its total", bool(steps) and steps[-1].get("step") == steps[-1].get("total_steps"),
              f"{steps[-1].get('step')}/{steps[-1].get('total_steps')}" if steps else "no progress events")
        url = result.get("video_url") or ""
        out_file = Path(result.get("output_file") or "")
        if not out_file.is_file() and url.startswith("/outputs/"):
            out_file = OUTPUTS / url[len("/outputs/"):]
        check("output on disk", out_file.is_file() and out_file.stat().st_size > 0, f"{out_file}")
        check("credit reported", CREDIT in (result.get("credit") or ""), str(result.get("credit")))
        if out_file.is_file() and out_file.suffix.lower() == ".png":
            facts = probe_image(out_file)
            receipt["media"] = facts
            check("PNG at the size the engine reported", (facts["width"], facts["height"]) == (result.get("width"), result.get("height")),
                  f"file {facts['width']}x{facts['height']} | engine {result.get('width')}x{result.get('height')}")
            from PIL import Image
            import numpy as np
            with Image.open(out_file) as im:
                comment = im.text.get("Comment", "")
                out = np.asarray(im)
            check("credit stored in the PNG", CREDIT in comment, comment)
            check("alpha kept exactly when the input had any", (facts["mode"] == "RGBA") == in_alpha,
                  f"input transparent: {in_alpha} | output mode {facts['mode']}")
            if in_arr is not None:
                h, w = in_arr.shape[:2]
                scale = args.scale or 4.0
                longest = max(w, h)
                want = scale if scale * longest <= 8192 else 8192 / longest
                check("size is the requested multiple (held to 8192)", abs(out.shape[1] - round(w * want)) <= 1 and abs(out.shape[0] - round(h * want)) <= 1,
                      f"{w}x{h} x{want:.3f} -> {out.shape[1]}x{out.shape[0]}")
                if in_alpha and out.shape[2] == 4:
                    expect = np.asarray(Image.fromarray(in_arr[..., 3]).resize((out.shape[1], out.shape[0]), Image.LANCZOS))
                    check("alpha plane is the Lanczos enlargement of the input's", int(np.abs(out[..., 3].astype(int) - expect.astype(int)).max()) == 0,
                          "exact")
                back = np.asarray(Image.fromarray(out[..., :3]).resize((w, h), Image.LANCZOS))
                roundtrip = psnr(in_arr[..., :3], back)
                receipt["roundtrip_psnr_db"] = roundtrip
                check("shrinking the result back reproduces the input (sanity, > 22 dB)", roundtrip > 22.0, f"{roundtrip} dB")
        elif out_file.is_file() and ffmpeg:
            media = probe_media(ffmpeg, out_file)
            receipt["media"] = media
            video = media["video"] or {}
            check("clip at the size the engine reported", (video.get("width"), video.get("height")) == (result.get("width"), result.get("height")),
                  f"file {video.get('width')}x{video.get('height')} | engine {result.get('width')}x{result.get('height')}")
            if in_media:
                check("same frame count as the input", media["frames_decoded"] == in_media["frames_decoded"],
                      f"{media['frames_decoded']} vs {in_media['frames_decoded']}")
                check("same frame rate as the input", abs((video.get("fps") or 0) - ((in_media["video"] or {}).get("fps") or 0)) < 0.01,
                      f"{video.get('fps')} vs {(in_media['video'] or {}).get('fps')}")
            check("decode is clean", not media["decode_errors"], "; ".join(media["decode_errors"]))
            import subprocess
            head = subprocess.run([ffmpeg, "-hide_banner", "-i", str(out_file)], capture_output=True, text=True, errors="replace").stderr
            check("credit stored in the clip's comment tag", CREDIT in head, "")
        if url:
            st, hd, _ = http("GET", base + url, read=False)
            st_rng, hd_rng, body_rng = http("GET", base + url, headers={"Range": "bytes=0-1023"})
            check("served by the gateway: GET 200 + Range 206", st == 200 and st_rng == 206, f"GET {st} | Range {st_rng} {hd_rng.get('content-range')}")

    receipt["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
    receipt["verdict"] = "PASS" if checks and all(ok for _n, ok, _d in checks) else "FAIL"
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print(f"\n  end-to-end {receipt['timing']['end_to_end_s']} s | peak dedicated {vram['peak_dedicated_mb']} MB | "
          f"peak shared spill {vram['peak_shared_spill_mb']} MB | adapter after {after_counters}")
    if receipt["error"]:
        print(f"  error: {receipt['error']}")
    receipts_dir = OUTPUTS / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    path = receipts_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}_{receipt['verdict'].lower()}.json"
    path.write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    print(f"  receipt: {path}")
    print(f"[VERDICT: {receipt['verdict']}]")
    if receipt["outcome"] != "job_completed" and not args.cancel_after:
        return 2
    return 0 if receipt["verdict"] == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:31100")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--picture", help="a picture file on disk, sent inline (a still)")
    source.add_argument("--input-url", help="a still or clip the gateway reads itself: /outputs/... or an absolute path")
    ap.add_argument("--scale", type=float, default=None, help="result size as a multiple of the input (default 4)")
    ap.add_argument("--cancel-after", type=int, default=0, metavar="N", help="cancel after N progress events and verify nothing is left behind")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--wait-ready", type=float, default=240.0)
    ap.add_argument("--tag", default="")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
