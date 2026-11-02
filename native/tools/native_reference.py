#!/usr/bin/env python
"""Option (N) evidence for the Z-094 Phase 2 close-out: the native reference for a frozen job.

The gate form the Lead Coordinator and QA approved is (N): the native chain's own output for the frozen
job is the reference. It is judged two ways, and this tool produces the numbers for both.

  byte identity     Two runs of the same job on the same cell must leave the same bytes: the stage-1 and
                    stage-2 latents, the decoded frames and the audio. This is the regression anchor. A
                    change that moves a single float breaks it, which is the point.
  statistical bounds  A cell that cannot promise byte identity (another card, another reduction order) is
                    held to windows around the reference instead: finite latents, a latent mean and spread,
                    frame-to-frame coherence, a picture that is not flat, an audio level that is not silence.
                    `windows` in the output states them; `--against` checks a job against such a file.

It reads the job directories the core leaves under outputs/jobs/<job_id>/ (latent_stage1.safetensors,
latent_stage2.safetensors, frames.rgb24, audio.s16le) and the MP4 under outputs/videos/. It never touches a
GPU, a gateway or a core, so it may run at any time, lease or no lease.

Since Z-334 the core deletes frames.rgb24 and audio.s16le once the mux has succeeded (they are the biggest
files a job leaves and nothing reads them after the MP4 exists). A job that is to be measured here is run
with ZETHUS_KEEP_JOB_FRAMES=1 in the core's environment (set before the gateway starts: the worker and the
core inherit it); a job without them is refused with that sentence.

  python native/tools/native_reference.py --job JOB_A --job JOB_B --tag z094_native_reference
  python native/tools/native_reference.py --job JOB --against outputs/receipts/<stamp>_z094_native_reference.json
  python native/tools/native_reference.py --self-test

Statistics are computed in float64 from the stored float32 and 8/16-bit data. Nothing here is a comparison
with the legacy engine: the legacy run is a separate, non-gating arm (the native noise generator does not
reproduce the engine's device generator, so the two share no noise and no bytes).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - the message is the point
    sys.exit("native_reference.py needs numpy (run it with the project venv, backend/.venv, which has it)")

SCHEMA = "zethus.native-reference/1"
REPO = Path(__file__).resolve().parents[2]
(REPO / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive
SAMPLE_RATE = 48000
CHANNELS = 2
WINDOW_S = 0.020          # audio activity is judged in 20 ms windows
SILENCE_DBFS = -60.0

# Window widths. A cell inside these is "the same chain, a little different arithmetic"; a broken chain
# (NaN, a flat frame, silence, a latent that collapsed or exploded) falls far outside them.
LATENT_MEAN_SHIFT_OF_STD = 0.05     # |mean - ref mean| <= 5 % of the reference spread
LATENT_STD_RATIO = (0.90, 1.10)
LATENT_COHERENCE_DROP = 0.05        # adjacent-frame cosine may not fall more than this below the reference
FRAME_PSNR_DB = 3.0                 # frame-to-frame PSNR within +/- 3 dB of the reference mean
LUMA_STD_RATIO = (0.80, 1.25)
AUDIO_LEVEL_DB = 3.0                # RMS within +/- 3 dB
AUDIO_ACTIVE_DROP = 0.10            # the fraction of non-silent windows may not drop more than this


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_latent(path: Path) -> tuple[np.ndarray, str]:
    """One float32 tensor from a safetensors file, plus the sha256 of its data bytes alone."""
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + header_len])
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if len(entries) != 1:
        raise ValueError(f"{path.name}: expected one tensor, found {sorted(entries)}")
    (name, info), = entries.items()
    if info["dtype"] != "F32":
        raise ValueError(f"{path.name}: tensor '{name}' is {info['dtype']}, expected F32")
    begin, end = info["data_offsets"]
    data = raw[8 + header_len + begin: 8 + header_len + end]
    array = np.frombuffer(data, dtype="<f4").reshape(info["shape"])
    return array, hashlib.sha256(data).hexdigest()


def rnd(x: float, digits: int = 6) -> float:
    return float(f"{x:.{digits}g}")


def latent_stats(array: np.ndarray, tensor_sha: str, file_sha: str) -> dict:
    """[C, T, H, W] float32. Coherence is the cosine of adjacent latent frames along T."""
    finite = bool(np.isfinite(array).all())
    a = array.astype(np.float64)
    out = {
        "shape": list(array.shape),
        "file_sha256": file_sha,
        "tensor_sha256": tensor_sha,
        "finite": finite,
    }
    if not finite:
        return out
    out.update(mean=rnd(a.mean()), std=rnd(a.std()), min=rnd(a.min()), max=rnd(a.max()),
               rms=rnd(math.sqrt((a * a).mean())))
    cosines = []
    for t in range(a.shape[1] - 1):
        u, v = a[:, t].ravel(), a[:, t + 1].ravel()
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        cosines.append(float(u @ v) / denom if denom > 0 else 0.0)
    out["adjacent_frame_cosine"] = [rnd(c) for c in cosines]
    out["adjacent_frame_cosine_min"] = rnd(min(cosines)) if cosines else None
    return out


def video_stats(path: Path, width: int, height: int, frames: int) -> dict:
    expected = width * height * 3 * frames
    size = path.stat().st_size
    out = {"file_sha256": sha256_file(path), "bytes": size, "width": width, "height": height,
           "frames": frames, "size_matches": size == expected}
    if size != expected:
        return out
    v = np.fromfile(path, dtype=np.uint8).reshape(frames, height, width, 3)
    luma = (0.299 * v[..., 0] + 0.587 * v[..., 1] + 0.114 * v[..., 2]).astype(np.float64)
    per_frame_mean = luma.mean(axis=(1, 2))
    per_frame_std = luma.std(axis=(1, 2))
    psnrs = []
    for i in range(frames - 1):
        d = v[i + 1].astype(np.int16) - v[i].astype(np.int16)
        mse = float((d.astype(np.float64) ** 2).mean())
        psnrs.append(99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse))
    gradient = float(np.abs(np.diff(luma, axis=2)).mean() + np.abs(np.diff(luma, axis=1)).mean())
    spread = (v.max(axis=3).astype(np.int16) - v.min(axis=3).astype(np.int16)).mean()
    out.update(
        luma_mean=rnd(per_frame_mean.mean()), luma_std=rnd(per_frame_std.mean()),
        luma_mean_per_frame_range=[rnd(per_frame_mean.min()), rnd(per_frame_mean.max())],
        frame_to_frame_psnr_db={"min": rnd(min(psnrs)), "mean": rnd(sum(psnrs) / len(psnrs)), "max": rnd(max(psnrs))},
        gradient_energy=rnd(gradient), channel_spread=rnd(float(spread)),
        clipped_fraction=rnd(float(((v == 0) | (v == 255)).mean())),
    )
    return out


def audio_stats(path: Path) -> dict:
    out = {"file_sha256": sha256_file(path), "bytes": path.stat().st_size,
           "sample_rate": SAMPLE_RATE, "channels": CHANNELS}
    raw = np.fromfile(path, dtype="<i2")
    if raw.size == 0 or raw.size % CHANNELS:
        out["usable"] = False
        return out
    x = raw.reshape(-1, CHANNELS).astype(np.float64) / 32768.0
    window = int(SAMPLE_RATE * WINDOW_S)
    usable = (x.shape[0] // window) * window
    windows = x[:usable].reshape(-1, window, CHANNELS)
    window_rms = np.sqrt((windows ** 2).mean(axis=(1, 2)))
    peak = float(np.abs(x).max())
    rms = float(math.sqrt((x ** 2).mean()))

    def db(value: float) -> float:
        return -120.0 if value <= 0 else 20.0 * math.log10(value)

    out.update(usable=True, samples=int(x.shape[0]), duration_s=rnd(x.shape[0] / SAMPLE_RATE),
               peak_dbfs=rnd(db(peak)), rms_dbfs=rnd(db(rms)), dc_offset=rnd(float(x.mean())),
               active_window_fraction=rnd(float((window_rms > 10 ** (SILENCE_DBFS / 20.0)).mean())),
               clipped_samples=int((np.abs(raw) >= 32767).sum()))
    return out


def measure_job(jobs_dir: Path, job_id: str, width: int, height: int, frames: int) -> dict:
    root = jobs_dir / job_id
    if not root.is_dir():
        raise SystemExit(f"no job directory {root}")
    out = {"job_id": job_id, "directory": str(root)}
    for stage in ("latent_stage1", "latent_stage2"):
        p = root / f"{stage}.safetensors"
        if not p.is_file():
            raise SystemExit(f"{root} has no {p.name}")
        array, tensor_sha = read_latent(p)
        out[stage] = latent_stats(array, tensor_sha, sha256_file(p))
    for name, fn in (("video", lambda p: video_stats(p, width, height, frames)), ("audio", audio_stats)):
        p = root / ("frames.rgb24" if name == "video" else "audio.s16le")
        if not p.is_file():
            raise SystemExit(f"{root} has no {p.name}: the core deletes the mux's two input streams once the mux has succeeded (Z-334); "
                             "run the job to be measured with ZETHUS_KEEP_JOB_FRAMES=1 to keep them")
        out[name] = fn(p)
    mp4 = jobs_dir.parent / "videos" / f"{job_id}.mp4"
    out["mp4"] = {"path": str(mp4), "sha256": sha256_file(mp4), "bytes": mp4.stat().st_size} if mp4.is_file() else None
    return out


def compare(a: dict, b: dict) -> dict:
    """Byte identity between two measured jobs. The MP4 is reported but not judged: a muxer may stamp it."""
    keys = {
        "latent_stage1_identical": (a["latent_stage1"]["file_sha256"], b["latent_stage1"]["file_sha256"]),
        "latent_stage2_identical": (a["latent_stage2"]["file_sha256"], b["latent_stage2"]["file_sha256"]),
        "frames_identical": (a["video"]["file_sha256"], b["video"]["file_sha256"]),
        "audio_identical": (a["audio"]["file_sha256"], b["audio"]["file_sha256"]),
    }
    out = {"a": a["job_id"], "b": b["job_id"], **{k: x == y for k, (x, y) in keys.items()}}
    out["byte_identical"] = all(out[k] for k in keys)
    if a.get("mp4") and b.get("mp4"):
        out["mp4_identical"] = a["mp4"]["sha256"] == b["mp4"]["sha256"]
    return out


def windows_from(ref: dict) -> dict:
    """The tolerance windows a non-identical cell is held to, stated as numbers around the reference."""
    w = {"widths": {
        "latent_mean_shift_of_std": LATENT_MEAN_SHIFT_OF_STD, "latent_std_ratio": list(LATENT_STD_RATIO),
        "latent_coherence_drop": LATENT_COHERENCE_DROP, "frame_psnr_db": FRAME_PSNR_DB,
        "luma_std_ratio": list(LUMA_STD_RATIO), "audio_level_db": AUDIO_LEVEL_DB,
        "audio_active_drop": AUDIO_ACTIVE_DROP}}
    for stage in ("latent_stage1", "latent_stage2"):
        s = ref[stage]
        w[stage] = {"mean": s["mean"], "std": s["std"], "adjacent_frame_cosine_min": s["adjacent_frame_cosine_min"]}
    v, a = ref["video"], ref["audio"]
    w["video"] = {"luma_std": v["luma_std"], "frame_to_frame_psnr_mean_db": v["frame_to_frame_psnr_db"]["mean"],
                  "gradient_energy": v["gradient_energy"]}
    w["audio"] = {"rms_dbfs": a["rms_dbfs"], "active_window_fraction": a["active_window_fraction"]}
    return w


def check_windows(job: dict, ref_windows: dict) -> list[dict]:
    wd = ref_windows["widths"]
    checks: list[dict] = []

    def add(name: str, ok: bool, value, rule: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "value": value, "rule": rule})

    for stage in ("latent_stage1", "latent_stage2"):
        s, r = job[stage], ref_windows[stage]
        add(f"{stage}.finite", s["finite"], s["finite"], "every element finite")
        if not s["finite"]:
            continue
        add(f"{stage}.mean", abs(s["mean"] - r["mean"]) <= wd["latent_mean_shift_of_std"] * r["std"], s["mean"],
            f"within {wd['latent_mean_shift_of_std']} x reference std of {r['mean']}")
        ratio = s["std"] / r["std"] if r["std"] else float("inf")
        add(f"{stage}.std", wd["latent_std_ratio"][0] <= ratio <= wd["latent_std_ratio"][1], rnd(ratio),
            f"std ratio to the reference within {wd['latent_std_ratio']}")
        add(f"{stage}.coherence", s["adjacent_frame_cosine_min"] >= r["adjacent_frame_cosine_min"] - wd["latent_coherence_drop"],
            s["adjacent_frame_cosine_min"], f"adjacent-frame cosine >= {rnd(r['adjacent_frame_cosine_min'] - wd['latent_coherence_drop'])}")
    v, rv = job["video"], ref_windows["video"]
    add("video.size", v["size_matches"], v["bytes"], "frames.rgb24 holds exactly frames x height x width x 3 bytes")
    if v["size_matches"]:
        add("video.picture_not_flat", v["luma_std"] > 1.0, v["luma_std"], "mean per-frame luma spread above 1.0")
        ratio = v["luma_std"] / rv["luma_std"] if rv["luma_std"] else float("inf")
        add("video.luma_std", wd["luma_std_ratio"][0] <= ratio <= wd["luma_std_ratio"][1], rnd(ratio),
            f"luma spread ratio to the reference within {wd['luma_std_ratio']}")
        add("video.frame_psnr", abs(v["frame_to_frame_psnr_db"]["mean"] - rv["frame_to_frame_psnr_mean_db"]) <= wd["frame_psnr_db"],
            v["frame_to_frame_psnr_db"]["mean"], f"mean frame-to-frame PSNR within {wd['frame_psnr_db']} dB of {rv['frame_to_frame_psnr_mean_db']}")
        add("video.not_frozen", v["frame_to_frame_psnr_db"]["max"] < 99.0, v["frame_to_frame_psnr_db"]["max"],
            "no pair of adjacent frames is bit-identical")
    a, ra = job["audio"], ref_windows["audio"]
    add("audio.usable", a.get("usable", False), a.get("samples"), "whole stereo samples")
    if a.get("usable"):
        add("audio.rms", abs(a["rms_dbfs"] - ra["rms_dbfs"]) <= wd["audio_level_db"], a["rms_dbfs"],
            f"RMS within {wd['audio_level_db']} dB of {ra['rms_dbfs']} dBFS")
        add("audio.not_silent", a["active_window_fraction"] >= ra["active_window_fraction"] - wd["audio_active_drop"],
            a["active_window_fraction"], f"non-silent 20 ms windows >= {rnd(ra['active_window_fraction'] - wd['audio_active_drop'])}")
    return checks


def self_test() -> int:
    rng = np.random.default_rng(7)
    fails = 0

    def expect(name: str, cond: bool) -> None:
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    def write_latent(path: Path, array: np.ndarray) -> None:
        data = array.astype("<f4").tobytes()
        header = json.dumps({"latent": {"dtype": "F32", "shape": list(array.shape), "data_offsets": [0, len(data)]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + data)

    def make_job(root: Path, job: str, scale: float = 1.0, nan: bool = False) -> None:
        d = root / "jobs" / job
        d.mkdir(parents=True)
        base = rng.standard_normal((8, 3, 4, 5)).astype(np.float32)
        base[:, 1] = base[:, 0] * 0.9 + base[:, 1] * 0.1          # adjacent frames correlate
        for stage in ("latent_stage1", "latent_stage2"):
            lat = base * scale
            if nan:
                lat = lat.copy()
                lat[0, 0, 0, 0] = np.nan
            write_latent(d / f"{stage}.safetensors", lat)
        yy, xx = np.mgrid[0:12, 0:16]
        frames = np.stack([np.stack([(yy * 9 + xx * 5 + 3 * f) % 256, (yy * 3 + 40 * f) % 256, (xx * 11) % 256], axis=-1)
                           for f in range(4)]).astype(np.uint8)
        (d / "frames.rgb24").write_bytes(frames.tobytes())
        t = np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE
        tone = (np.sin(2 * np.pi * 440 * t) * 8000 * scale).astype("<i2")
        (d / "audio.s16le").write_bytes(np.stack([tone, tone], axis=1).tobytes())

    with tempfile.TemporaryDirectory(dir=str(REPO / "Temp")) as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(7)
        make_job(root, "a")
        rng = np.random.default_rng(7)
        make_job(root, "b")
        rng = np.random.default_rng(8)
        make_job(root, "c")
        rng = np.random.default_rng(7)
        make_job(root, "nan", nan=True)
        rng = np.random.default_rng(7)
        make_job(root, "loud", scale=4.0)
        jobs = root / "jobs"
        m = {j: measure_job(jobs, j, 16, 12, 4) for j in ("a", "b", "c", "nan", "loud")}
        expect("the same seed twice is byte identical", compare(m["a"], m["b"])["byte_identical"])
        expect("another seed is not byte identical", not compare(m["a"], m["c"])["byte_identical"])
        expect("a NaN latent is reported not finite", m["nan"]["latent_stage1"]["finite"] is False)
        ref = windows_from(m["a"])
        expect("the reference passes its own windows", all(c["ok"] for c in check_windows(m["a"], ref)))
        expect("a four-times-louder, wider job fails the windows",
               not all(c["ok"] for c in check_windows(m["loud"], ref)))
        expect("a NaN job fails the windows", not all(c["ok"] for c in check_windows(m["nan"], ref)))
        a_cos = m["a"]["latent_stage1"]["adjacent_frame_cosine"]
        expect("adjacent-frame cosine is measured per pair", len(a_cos) == 2 and a_cos[0] > 0.5)
        # a job the core has tidied (Z-334): the two streams are gone, and the refusal says how to keep them
        rng = np.random.default_rng(7)
        make_job(root, "tidied")
        (jobs / "tidied" / "frames.rgb24").unlink()
        (jobs / "tidied" / "audio.s16le").unlink()
        try:
            measure_job(jobs, "tidied", 16, 12, 4)
            said = ""
        except SystemExit as refused:
            said = str(refused)
        expect("a job whose streams the core deleted is refused, naming the file and ZETHUS_KEEP_JOB_FRAMES=1",
               "frames.rgb24" in said and "ZETHUS_KEEP_JOB_FRAMES=1" in said)
    print("native_reference self-test:", "GREEN" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", action="append", default=[], help="job id under outputs/jobs/ (repeat; the first is the subject)")
    ap.add_argument("--jobs-dir", default=str(REPO / "outputs" / "jobs"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--against", default="", metavar="RECEIPT", help="a native-reference receipt whose windows judge the subject")
    ap.add_argument("--tag", default="z094_native_reference")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="", help="receipt path (default outputs/receipts/<stamp>_<tag>.json)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.job:
        ap.error("--job is required")

    jobs_dir = Path(args.jobs_dir)
    measured = [measure_job(jobs_dir, j, args.width, args.height, args.frames) for j in args.job]
    subject = measured[0]
    comparisons = [compare(subject, other) for other in measured[1:]]
    receipt = {
        "receipt": SCHEMA,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "tag": args.tag,
        "note": args.note,
        "subject": subject["job_id"],
        "geometry": {"width": args.width, "height": args.height, "frames": args.frames},
        "jobs": {m["job_id"]: m for m in measured},
        "determinism": comparisons,
        "windows": windows_from(subject),
    }
    verdict = all(c["byte_identical"] for c in comparisons) if comparisons else None
    if args.against:
        ref = json.loads(Path(args.against).read_text(encoding="utf-8"))
        if ref.get("receipt") != SCHEMA:
            raise SystemExit(f"{args.against} is not a {SCHEMA} receipt")
        checks = check_windows(subject, ref["windows"])
        receipt["against"] = {"reference": args.against, "reference_subject": ref["subject"], "checks": checks,
                              "within_windows": all(c["ok"] for c in checks)}
        ref_job = ref["jobs"][ref["subject"]]
        receipt["against"]["byte_identical_to_reference"] = compare(subject, ref_job)["byte_identical"]
    receipt["verdict"] = {
        "byte_identical_runs": verdict,
        "latents_finite": all(subject[s]["finite"] for s in ("latent_stage1", "latent_stage2")),
        "within_reference_windows": receipt.get("against", {}).get("within_windows"),
    }

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else REPO / "outputs" / "receipts" / f"{stamp}_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"receipt: {out}")
    print(json.dumps({"subject": subject["job_id"], "verdict": receipt["verdict"],
                      "determinism": [{k: v for k, v in c.items() if k.endswith("identical")} for c in comparisons]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
