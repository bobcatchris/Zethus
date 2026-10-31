"""Z-189 probe (OpenCode, Lead QA): the D3 sparse-attention gate — thresholds, registry, frame boundary.

CPU only, no torch, no GPU. ZCode-2's half landed the enforcement (`config.attention_for(family, frames)`,
688c6eb, `probe_z189_lifecycle` 33/0 re-verified by QA); this probe is OpenCode's gate half:

  A. the frame boundary, executed against `config.attention_for`: under `auto` a sparse resolution
     (veda/vsa) stands only at >= SPARSE_MIN_FRAMES (100) *and* with a recorded gate pass; 99 frames,
     100 frames without a pass, and 124 frames without a pass all land dense; a recorded pass flips
     100/124 back to the family's sparse mode; `frames=None` keeps the pre-D3 answer; a dense family
     is never promoted; an explicit studio choice is never overruled
  B. the registry contract: `SPARSE_ATTENTION_GATES[family] = {"passed", "receipts", "passed_at"}`,
     empty today (every auto resolution lands dense — the ruling's conservative start), and
     `sparse_gate_passed` answers False for anything unrecorded
  C. the §9.1 metric set, computed here on synthetic latents/frames (the arithmetic lease-held
     gate runs will use): per-frame cosine mean >= 0.99 and min >= 0.97, SSIM >= 0.95,
     PSNR >= 30 dB — identical inputs pass, a perturbed set fails on the metric that moved

Recording a real family pass needs paired dense/sparse lease-held runs; this probe deliberately
records none. Run:  python tools/ops/probe_sparse_gate.py
Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_sparse_gate.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app import config                                      # noqa: E402

assert "torch" not in sys.modules, "config must stay torch-free"

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []

COSINE_MEAN_MIN, COSINE_FRAME_MIN, SSIM_MIN, PSNR_MIN_DB = 0.99, 0.97, 0.95, 30.0


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def frame_cosines(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean and minimum per-frame cosine of two [frames, ...] latent sets."""
    af = a.reshape(a.shape[0], -1).astype(np.float64)
    bf = b.reshape(b.shape[0], -1).astype(np.float64)
    dots = np.einsum("ij,ij->i", af, bf)
    norms = np.linalg.norm(af, axis=1) * np.linalg.norm(bf, axis=1)
    cos = np.where(norms > 0, dots / np.maximum(norms, 1e-12), 1.0)
    return float(cos.mean()), float(cos.min())


def psnr_db(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(peak * peak / mse)


def ssim_global(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    """Global SSIM (single window — the structural floor of the §9.1 set, not a perceptual score)."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cxy = float(((x - mx) * (y - my)).mean())
    return float(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2)))


def gate_verdict(ref_lat: np.ndarray, got_lat: np.ndarray, ref_img: np.ndarray, got_img: np.ndarray) -> dict:
    mean_cos, min_cos = frame_cosines(ref_lat, got_lat)
    verdict = {"cosine_mean": round(mean_cos, 4), "cosine_frame_min": round(min_cos, 4),
               "ssim": round(ssim_global(ref_img, got_img), 4), "psnr_db": round(psnr_db(ref_img, got_img), 2)}
    verdict["passed"] = (mean_cos >= COSINE_MEAN_MIN and min_cos >= COSINE_FRAME_MIN
                         and verdict["ssim"] >= SSIM_MIN and verdict["psnr_db"] >= PSNR_MIN_DB)
    return verdict


def main() -> int:
    started = time.time()
    print("== Z-189 sparse-attention gate probe (D3, plan §9.1) ==")
    saved_gates = dict(config.SPARSE_ATTENTION_GATES)
    saved_mode = config.attention_mode()
    saved_platform = config._PLATFORM_ATTENTION
    try:
        config.set_platform_attention("flash")
        config.set_attention_mode("auto")

        print("-- A. the frame boundary (executed, config.attention_for)")
        check("the gate opens at 100 frames, not below", config.SPARSE_MIN_FRAMES == 100,
              str(config.SPARSE_MIN_FRAMES))
        check("99 frames under auto lands dense even for a sparse family",
              config.attention_for("h3_fl2va", frames=99) == "flash", config.attention_for("h3_fl2va", frames=99))
        check("100 frames without a recorded pass still lands dense (registry is the second lock)",
              config.attention_for("h3_fl2va", frames=100) == "flash")
        check("124 frames without a recorded pass still lands dense",
              config.attention_for("h3_fl2va", frames=124) == "flash")
        check("frames=None keeps the pre-D3 answer (callers that cannot know yet are byte-stable)",
              config.attention_for("h3_fl2va") == "veda" and config.attention_for("h3_fasth3_omni") == "vsa")
        check("a dense family is never promoted by frames",
              config.attention_for("wan22", frames=500) == "flash" and config.attention_for("wan22", frames=10) == "flash")
        config.SPARSE_ATTENTION_GATES["h3_fl2va"] = {"passed": True, "receipts": ["synthetic"], "passed_at": "probe"}
        check("a recorded pass flips 100 and 124 frames back to the family's sparse mode",
              config.attention_for("h3_fl2va", frames=100) == "veda" and config.attention_for("h3_fl2va", frames=124) == "veda")
        check("...but never below 100 frames (the pass does not repeal the boundary)",
              config.attention_for("h3_fl2va", frames=99) == "flash")
        check("an unrecorded family stays dense at any length",
              config.attention_for("h3_fasth3_omni", frames=243) == "flash")
        config.set_attention_mode("veda")
        check("an explicit studio choice is never overruled by the gate",
              config.attention_for("h3_fl2va", frames=10) == "veda" and config.attention_for("wan22", frames=10) == "veda")
        config.set_attention_mode("auto")
        try:
            config.set_attention_mode("bogus")
            check("an unknown attention mode is refused", False, "no error")
        except ValueError:
            check("an unknown attention mode is refused", True)

        print("-- B. the registry contract")
        src = (BACKEND / "app" / "config.py").read_text(encoding="utf-8")
        check("the source registry starts empty (passes are recorded, never assumed)",
              "SPARSE_ATTENTION_GATES: dict = {}" in src)
        check("no family has a recorded pass in this process beyond the probe's synthetic entry",
              set(config.SPARSE_ATTENTION_GATES) <= {"h3_fl2va"} and saved_gates == {},
              json.dumps(saved_gates))
        check("sparse_gate_passed answers False for anything unrecorded",
              config.sparse_gate_passed("ltx25_distilled") is False and config.sparse_gate_passed("nope") is False)
        check("a well-formed entry is {passed, receipts, passed_at} and flips the answer",
              set(config.SPARSE_ATTENTION_GATES["h3_fl2va"]) == {"passed", "receipts", "passed_at"}
              and config.sparse_gate_passed("h3_fl2va") is True)

        print("-- C. the §9.1 metric set (synthetic, executed)")
        rng = np.random.default_rng(7)
        ref_lat = rng.normal(size=(24, 64)).astype(np.float32)
        ref_img = rng.random((64, 64)).astype(np.float32)
        same = gate_verdict(ref_lat, ref_lat.copy(), ref_img, ref_img.copy())
        check("identical sparse/dense outputs pass every threshold", same["passed"] is True, json.dumps(same))
        near_lat = (ref_lat + rng.normal(scale=0.02, size=ref_lat.shape)).astype(np.float32)
        near_img = np.clip(ref_img + rng.normal(scale=0.01, size=ref_img.shape), 0, 1).astype(np.float32)
        near = gate_verdict(ref_lat, near_lat, ref_img, near_img)
        check("a faithful sparse approximation passes (the gate has a pass case, not only refusals)",
              near["passed"] is True, json.dumps(near))
        bad_lat = rng.normal(size=ref_lat.shape).astype(np.float32)
        bad = gate_verdict(ref_lat, bad_lat, ref_img, ref_img.copy())
        check("an unrelated latent set fails on cosine, mean and per-frame min alike",
              bad["passed"] is False and bad["cosine_mean"] < COSINE_MEAN_MIN and bad["cosine_frame_min"] < COSINE_FRAME_MIN,
              json.dumps(bad))
        flat_img = np.full_like(ref_img, 0.5)
        flat = gate_verdict(ref_lat, ref_lat.copy(), ref_img, flat_img)
        check("a structurally wrong decode fails on SSIM/PSNR even with perfect latents",
              flat["passed"] is False and flat["ssim"] < SSIM_MIN, json.dumps(flat))
        check("the thresholds are the plan's (cosine 0.99/0.97, SSIM 0.95, PSNR 30 dB) — tightened only by ruling",
              (COSINE_MEAN_MIN, COSINE_FRAME_MIN, SSIM_MIN, PSNR_MIN_DB) == (0.99, 0.97, 0.95, 30.0))
    finally:
        config.SPARSE_ATTENTION_GATES.clear()
        config.SPARSE_ATTENTION_GATES.update(saved_gates)
        config.set_attention_mode(saved_mode)
        config.set_platform_attention(saved_platform)

    failed = [r for r in RESULTS if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt = RECEIPTS / f"{time.strftime('%Y%m%d-%H%M%S')}_sparse_gate.json"
    receipt.write_text(json.dumps({
        "task": "Z-189", "probe": "probe_sparse_gate", "agent": "OpenCode: Agent-Lead-QA",
        "verdict": "PASS" if not failed else "FAIL", "checks": len(RESULTS), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": RESULTS}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
