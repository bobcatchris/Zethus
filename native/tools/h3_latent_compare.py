#!/usr/bin/env python
"""Measure how close the native MiniMax-H3 run's final latents are to the Z-143 legacy anchor, and say it in the shape the gate reads.

Why this exists. `tools/ops/probe_phase3_gate.py` passes the Z-147 anchor arm when the receipt's latents are byte-identical to the
Z-143 dump OR the receipt carries a measured `quality.tensor` comparison inside the ruled Option (N) bounds (Lead ruling 2026-10-29
19:52: `latent_cosine >= 0.95`, std within `0.4%` of the anchor's, abs_max within `7.4%`). Nothing in the repo
WROTE those numbers before this tool: it reads the two latents the core leaves on disk after the run and the Z-143 dump, and reports the
measurement unrounded:

    quality.tensor.latent_cosine                the smaller of the two (the number the gate compares to the floor)
    quality.tensor.latent_cosine_video / _audio each latent's own cosine, so a gate failure says which one failed
    quality.tensor.latent_rel_l2_*              ||candidate - anchor|| / ||anchor||
    quality.tensor.latent_max_abs_*             the largest absolute difference
    quality.tensor.digest_equal_video / _audio  sha256 of the float32 bytes (the digest the hybrid receipt and the anchor use)
    quality.tensor.latent_stats_video / _audio  the candidate's mean/std/abs_max next to the anchor's, with the relative
                                                deviations the gate holds to the ruled bounds (a scale error shows up
                                                in std/abs-max before a cosine does)

plus, as diagnostics that no gate reads, the video cosine per latent frame (a divergence that starts at a frame and spreads shows up
there).

What it compares. The candidate is the pair of safetensors the core writes as `output_video_latent` and `output_audio_latent`
(tensors `video_latent` [1, 24, 7, 30, 52] and `audio_latent` [1, 32, 2, 42] for the h3-short job; a file with a single tensor needs no
name). The anchor is the Z-143 dump (`Temp/golden/h3_short_legacy_latents.pt`, a torch dict {"video", "audio"}, F32 CPU, written by the
engine's own pipeline through WGP_H3_DUMP_LATENTS) or an equivalent safetensors. Shapes are compared with their leading 1s dropped.

What it does not do. It does not decide anything: it measures and records. The ruled bounds (Lead ruling 2026-10-29 19:52, Option (N)
ratified) are recorded next to the measurement so the merged receipt is self-describing; the gate is what enforces them. The exit
code is 0 whenever the measurement was made; `--require-floor` turns "below the floor" into exit 1 for a script that wants that.
The original receipt given to `--merge-into` is never modified: the merged copy goes to `--out`.

    python native/tools/h3_latent_compare.py --video <output_video_latent> --audio <output_audio_latent> [--out compare.json]
    python native/tools/h3_latent_compare.py ... --merge-into outputs/receipts/<stamp>_z147_h3_short_exit.json --out merged.json
    python native/tools/h3_latent_compare.py ... --merge-into <completion receipt> --cancel-receipt <cancel receipt> --out merged.json
                                                                   # the pair's cancel unwind rides the merged receipt as cancel_latency_ms
    python native/tools/h3_latent_compare.py --candidate <another WGP_H3_DUMP_LATENTS dump> [--anchor <the dump to compare it with>]
    python native/tools/h3_latent_compare.py --self-check          # the tool against the dump itself and a perturbed copy

`.pt` anchors need torch (the engine interpreter, G:\\1ai\\Wan2GP\\wan2gp-env\\Scripts\\python.exe); everything else needs numpy and safetensors.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ANCHOR = REPO / "Temp" / "golden" / "h3_short_legacy_latents.pt"
SCHEMA = "zethus.native.h3_latent_compare/1"
# The ruled bounds of the Z-147 anchor arm (Lead ruling 2026-10-29 19:52, MAILBOX 2bc772c, Option (N) ratified):
# the floor of tools/baselines/h3_short.json (tensor.latent_cosine_min) and the statistical parity windows against
# the Z-143 anchor (std within 0.4%, abs_max within 7.4%), recorded here and enforced by probe_phase3_gate.py.
COSINE_FLOOR = 0.95
STD_REL_DEV_BOUND = 0.004
ABS_MAX_REL_DEV_BOUND = 0.074
NAMES = {"video": ("video_latent", "video", "latent", "output_video_latent"), "audio": ("audio_latent", "audio", "latent", "output_audio_latent")}


def sha256_of(array: np.ndarray) -> str:
    """The digest the hybrid receipt and the Z-143 anchor carry: sha256 over the C-order float32 bytes."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def read_safetensors(path: Path, kind: str, tensor: str | None) -> tuple[np.ndarray, str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as handle:
        keys = list(handle.keys())
        if tensor is None:
            if len(keys) == 1:
                tensor = keys[0]
            else:
                tensor = next((name for name in NAMES[kind] if name in keys), None)
        if tensor is None or tensor not in handle.keys():
            raise SystemExit(f"{path}: no {kind} tensor (it holds {keys}); name it as FILE:TENSOR")
        return handle.get_tensor(tensor), tensor


def read_anchor(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".pt":
        try:
            import torch
        except ImportError as error:  # the anchor is a torch file
            raise SystemExit(f"{path} is a torch file and torch is not importable here ({error}); run this with the engine interpreter "
                             r"(G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe) or convert the anchor to safetensors")
        dump = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(dump, dict) or "video" not in dump or "audio" not in dump:
            raise SystemExit(f"{path}: expected a dict with 'video' and 'audio' tensors, found {type(dump).__name__}")
        return {kind: dump[kind].detach().to("cpu").float().contiguous().numpy() for kind in ("video", "audio")}
    return {kind: read_safetensors(path, kind, None)[0] for kind in ("video", "audio")}


def squeeze_leading_ones(array: np.ndarray) -> tuple[int, ...]:
    shape = list(array.shape)
    while len(shape) > 1 and shape[0] == 1:
        shape.pop(0)
    return tuple(shape)


def stats(array: np.ndarray) -> dict:
    flat = array.astype(np.float64).ravel()
    return {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": sha256_of(array), "finite": bool(np.isfinite(flat).all()),
            "abs_max": float(np.abs(flat).max()) if flat.size else 0.0, "mean": float(flat.mean()) if flat.size else 0.0,
            "std": float(flat.std()) if flat.size else 0.0}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the two tensors flattened, in float64. Zero-norm inputs have no direction: that is NaN, never a pass.

    The quotient of float64 sums can land at 1 + 2e-16 for two vectors that are the same; a cosine is never above 1, so the result is
    clamped to [-1, 1], and vectors that are element for element equal are exactly 1 (that is what "byte-identical" means here)."""
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        return float("nan")
    if np.array_equal(x, y):
        return 1.0
    return float(min(1.0, max(-1.0, np.dot(x, y) / (nx * ny))))


def compare_pair(candidate: np.ndarray, anchor: np.ndarray, kind: str) -> dict:
    """The measurements of one latent. The two must hold the same number of values in the same order."""
    if squeeze_leading_ones(candidate) != squeeze_leading_ones(anchor):
        raise SystemExit(f"the {kind} latents differ in shape: candidate {list(candidate.shape)}, anchor {list(anchor.shape)}")
    c = candidate.astype(np.float64)
    a = anchor.astype(np.float64)
    norm_a = float(np.linalg.norm(a.ravel()))
    difference = c - a
    out = {
        "cosine": cosine(c, a),
        "rel_l2": float(np.linalg.norm(difference.ravel()) / norm_a) if norm_a > 0.0 else float("nan"),
        "max_abs": float(np.abs(difference).max()) if difference.size else 0.0,
        "digest_equal": sha256_of(candidate) == sha256_of(anchor),
    }
    if kind == "video" and anchor.ndim >= 3:
        # [1, C, frames, H, W] (or without the batch): the time axis is the one before height and width
        time_axis = anchor.ndim - 3
        out["cosine_by_frame"] = [cosine(np.take(c, i, axis=time_axis), np.take(a, i, axis=time_axis)) for i in range(anchor.shape[time_axis])]
    return out


def rel_dev(cand: dict, anch: dict, key: str) -> float:
    """|candidate - anchor| / anchor for one statistic; a zero anchor base has no meaningful ratio (NaN)."""
    base = float(anch[key])
    return abs(float(cand[key]) - base) / base if base else float("nan")


def measure(video: np.ndarray, audio: np.ndarray, anchor: dict[str, np.ndarray]) -> dict:
    v = compare_pair(video, anchor["video"], "video")
    a = compare_pair(audio, anchor["audio"], "audio")
    cosines = [v["cosine"], a["cosine"]]
    worst = float("nan") if any(math.isnan(c) for c in cosines) else min(cosines)
    v_cand, a_cand = stats(video), stats(audio)
    v_anch, a_anch = stats(anchor["video"]), stats(anchor["audio"])
    std_dev = max(rel_dev(v_cand, v_anch, "std"), rel_dev(a_cand, a_anch, "std"))
    abs_dev = max(rel_dev(v_cand, v_anch, "abs_max"), rel_dev(a_cand, a_anch, "abs_max"))

    def stats_block(cand: dict, anch: dict) -> dict:
        return {**cand, "anchor_mean": anch["mean"], "anchor_std": anch["std"], "anchor_abs_max": anch["abs_max"],
                "std_rel_dev": rel_dev(cand, anch, "std"), "abs_max_rel_dev": rel_dev(cand, anch, "abs_max")}

    tensor = {
        "latent_cosine": worst,
        "latent_cosine_video": v["cosine"],
        "latent_cosine_audio": a["cosine"],
        "latent_rel_l2_video": v["rel_l2"],
        "latent_rel_l2_audio": a["rel_l2"],
        "latent_max_abs_video": v["max_abs"],
        "latent_max_abs_audio": a["max_abs"],
        "digest_equal_video": v["digest_equal"],
        "digest_equal_audio": a["digest_equal"],
        "latent_stats_video": stats_block(v_cand, v_anch),
        "latent_stats_audio": stats_block(a_cand, a_anch),
        "latent_std_rel_dev": std_dev,
        "latent_abs_max_rel_dev": abs_dev,
        "latent_cosine_floor": COSINE_FLOOR,
        "latent_std_rel_dev_bound": STD_REL_DEV_BOUND,
        "latent_abs_max_rel_dev_bound": ABS_MAX_REL_DEV_BOUND,
        "meets_floor": bool(not math.isnan(worst) and worst >= COSINE_FLOOR),
        "meets_statistical_bounds": bool(not math.isnan(std_dev) and not math.isnan(abs_dev)
                                        and std_dev <= STD_REL_DEV_BOUND and abs_dev <= ABS_MAX_REL_DEV_BOUND),
    }
    if "cosine_by_frame" in v:
        tensor["latent_cosine_video_by_frame"] = v["cosine_by_frame"]
    return tensor


def describe(tensor: dict) -> str:
    def fmt(x: float) -> str:
        return f"{x:.9g}" if isinstance(x, float) else str(x)

    lines = [
        f"latent_cosine        {fmt(tensor['latent_cosine'])}  (floor {tensor['latent_cosine_floor']}: {'MET' if tensor['meets_floor'] else 'NOT MET'})",
        f"  video              cosine {fmt(tensor['latent_cosine_video'])}  rel_l2 {fmt(tensor['latent_rel_l2_video'])}  max_abs {fmt(tensor['latent_max_abs_video'])}"
        f"  digest {'equal' if tensor['digest_equal_video'] else 'different'}",
        f"  audio              cosine {fmt(tensor['latent_cosine_audio'])}  rel_l2 {fmt(tensor['latent_rel_l2_audio'])}  max_abs {fmt(tensor['latent_max_abs_audio'])}"
        f"  digest {'equal' if tensor['digest_equal_audio'] else 'different'}",
        f"  statistical bounds std rel dev {fmt(tensor['latent_std_rel_dev'])} (bound {tensor['latent_std_rel_dev_bound']})  "
        f"abs_max rel dev {fmt(tensor['latent_abs_max_rel_dev'])} (bound {tensor['latent_abs_max_rel_dev_bound']})"
        f"  {'MET' if tensor['meets_statistical_bounds'] else 'NOT MET'}",
    ]
    if "latent_cosine_video_by_frame" in tensor:
        lines.append("  video by frame     " + "  ".join(fmt(c) for c in tensor["latent_cosine_video_by_frame"]))
    return "\n".join(lines)


def parse_source(text: str) -> tuple[Path, str | None]:
    """FILE or FILE:TENSOR (a drive letter's colon is not a separator)."""
    head, sep, tail = text.rpartition(":")
    if sep and len(head) > 1 and not tail.startswith(("\\", "/")):
        return Path(head), tail
    return Path(text), None


def self_check(anchor_path: Path) -> int:
    """The tool against the dump itself (cosine exactly 1, digests equal, the digests the Z-143 summary pins) and against a perturbed copy."""
    anchor = read_anchor(anchor_path)
    same = measure(anchor["video"].copy(), anchor["audio"].copy(), anchor)
    print("the dump against itself:\n" + describe(same))
    ok = same["latent_cosine"] == 1.0 and same["digest_equal_video"] and same["digest_equal_audio"] and same["meets_floor"] \
        and same["meets_statistical_bounds"] and same["latent_std_rel_dev"] == 0.0 and same["latent_abs_max_rel_dev"] == 0.0
    stats_path = anchor_path.with_name(anchor_path.stem + "_stats.json")
    if stats_path.is_file():
        pinned = json.loads(stats_path.read_text(encoding="utf-8"))
        for kind in ("video", "audio"):
            matches = pinned.get(kind, {}).get("sha256") == sha256_of(anchor[kind])
            print(f"  {kind} digest {sha256_of(anchor[kind])[:16]}... {'matches' if matches else 'DIFFERS FROM'} {stats_path.name}")
            ok = ok and matches
    rng = np.random.default_rng(20261029)
    # a perturbation of 1e-3 of each latent's own standard deviation: cosine just under 1, both digests different
    noisy = {kind: (anchor[kind] + 1e-3 * anchor[kind].std() * rng.standard_normal(anchor[kind].shape)).astype(np.float32) for kind in anchor}
    near = measure(noisy["video"], noisy["audio"], anchor)
    print("a copy perturbed by 1e-3 of its standard deviation:\n" + describe(near))
    ok = ok and 0.99999 < near["latent_cosine"] < 1.0 and not near["digest_equal_video"] and not near["digest_equal_audio"] \
        and near["meets_floor"] and near["meets_statistical_bounds"]
    # a different video (the audio kept): the cosine must fall far under the floor and name the video
    shuffled = {"video": np.roll(anchor["video"], 3, axis=-1), "audio": anchor["audio"].copy()}
    far = measure(shuffled["video"], shuffled["audio"], anchor)
    print("the video shifted by three columns (audio untouched):\n" + describe(far))
    ok = ok and not far["meets_floor"] and far["latent_cosine"] == far["latent_cosine_video"] and far["latent_cosine_audio"] == 1.0
    print("self-check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", help="the core's output_video_latent safetensors (FILE or FILE:TENSOR)")
    parser.add_argument("--audio", help="the core's output_audio_latent safetensors (FILE or FILE:TENSOR)")
    parser.add_argument("--candidate", help="instead of --video/--audio: a dump with 'video' and 'audio' (a .pt like the Z-143 one, or a safetensors "
                                            "with both), so two engine runs can be set against each other")
    parser.add_argument("--anchor", default=str(DEFAULT_ANCHOR), help="the Z-143 dump (.pt with 'video' and 'audio') or an equivalent safetensors")
    parser.add_argument("--anchor-video", help="instead of --anchor: the anchor's video latent as its own safetensors (FILE or FILE:TENSOR), "
                                               "with --anchor-audio; for setting two native runs against each other")
    parser.add_argument("--anchor-audio", help="the anchor's audio latent (see --anchor-video)")
    parser.add_argument("--out", help="write the measurement (or the merged receipt) here")
    parser.add_argument("--merge-into", help="a receipt to copy into --out with quality.tensor filled in (the original is not modified)")
    parser.add_argument("--cancel-receipt", help="with --merge-into: the cancel run's receipt (run_generation_test.py --cancel-at); its unwind, the seconds from "
                                                 "the cancel request to the terminal event, is copied into the merged receipt as cancel_latency_ms, so the "
                                                 "pair's two measurements ride one receipt")
    parser.add_argument("--require-floor", action="store_true", help="exit 1 when the cosine is below the floor (the default exits 0 once measured)")
    parser.add_argument("--self-check", action="store_true", help="check the tool against the anchor itself and exit")
    options = parser.parse_args()

    anchor_path = Path(options.anchor)
    if options.self_check:
        return self_check(anchor_path)
    if options.candidate and (options.video or options.audio):
        parser.error("--candidate replaces --video and --audio; give one or the other")
    if not options.candidate and (not options.video or not options.audio):
        parser.error("--video and --audio are required (or --candidate, or --self-check)")
    if options.merge_into and not options.out:
        parser.error("--merge-into needs --out: the original receipt is never overwritten")

    if bool(options.anchor_video) != bool(options.anchor_audio):
        parser.error("--anchor-video and --anchor-audio go together")
    if options.anchor_video:
        anchor_path, anchor_video_name = parse_source(options.anchor_video)
        anchor_audio_path, anchor_audio_name = parse_source(options.anchor_audio)
        anchor = {"video": read_safetensors(anchor_path, "video", anchor_video_name)[0],
                  "audio": read_safetensors(anchor_audio_path, "audio", anchor_audio_name)[0]}
    else:
        anchor = read_anchor(anchor_path)
    if options.candidate:
        video_path = audio_path = Path(options.candidate)
        dump = read_anchor(video_path)
        video, video_tensor = dump["video"], "video"
        audio, audio_tensor = dump["audio"], "audio"
    else:
        video_path, video_name = parse_source(options.video)
        audio_path, audio_name = parse_source(options.audio)
        video, video_tensor = read_safetensors(video_path, "video", video_name)
        audio, audio_tensor = read_safetensors(audio_path, "audio", audio_name)
    tensor = measure(video, audio, anchor)

    record = {
        "schema": SCHEMA,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "anchor": {"path": str(anchor_path), "video": stats(anchor["video"]), "audio": stats(anchor["audio"])},
        "candidate": {"video": {"path": str(video_path), "tensor": video_tensor, **stats(video)},
                      "audio": {"path": str(audio_path), "tensor": audio_tensor, **stats(audio)}},
        "quality": {"tensor": tensor},
    }
    print(describe(tensor))
    for kind in ("video", "audio"):
        c, a = record["candidate"][kind], record["anchor"][kind]
        print(f"  {kind}: mean {c['mean']:+.6f} vs {a['mean']:+.6f}, std {c['std']:.6f} vs {a['std']:.6f}, abs_max {c['abs_max']:.4f} vs {a['abs_max']:.4f}"
              + ("" if c["finite"] else "  NOT FINITE"))

    if options.merge_into:
        receipt = json.loads(Path(options.merge_into).read_text(encoding="utf-8"))
        quality = receipt.setdefault("quality", {})
        quality.setdefault("tensor", {}).update(tensor)
        receipt["latent_compare"] = {"schema": SCHEMA, "anchor": record["anchor"]["path"], "candidate": record["candidate"], "created": record["created"]}
        if options.cancel_receipt:
            cancel = json.loads(Path(options.cancel_receipt).read_text(encoding="utf-8"))
            requested = cancel.get("cancel") or {}
            seconds = requested.get("seconds_to_terminal_event")
            if cancel.get("outcome") != "job_cancelled" or seconds is None:
                print(f"{options.cancel_receipt} is not a finished cancel run (outcome {cancel.get('outcome')!r}, "
                      f"seconds_to_terminal_event {seconds!r}); cancel_latency_ms left out", file=sys.stderr)
                return 1
            receipt["cancel_latency_ms"] = round(float(seconds) * 1000.0, 1)
            receipt["cancel_receipt"] = {"path": options.cancel_receipt, "outcome": cancel.get("outcome"),
                                         "requested": requested.get("requested"), "trigger": requested.get("trigger")}
            print(f"  cancel: {receipt['cancel_latency_ms']} ms from the request to the terminal event ({options.cancel_receipt})")
        record = receipt
    elif options.cancel_receipt:
        parser.error("--cancel-receipt goes with --merge-into")
    if options.out:
        out = Path(options.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    if options.require_floor and not tensor["meets_floor"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
