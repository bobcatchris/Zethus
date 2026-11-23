"""Compare the native qwen9b prefill against the REAL-engine Prompt+ oracle (Z-845, item 5).

The oracle (tools/ops/capture_prompt_enhancer_oracle.py) captured, from inside the real
generation path (generate_prompt -> llm.step, the lmgp engine), the prefill's

  - input_ids                 [27]       the exact tokens the engine ran
  - lm_hidden                 [1,27,4096] the post-output_norm hidden states compute_logits got
  - lm_logits                 [1,248320]  the tied lm head's logits for the last prefill token

This script (a) extracts those into the plain f32/id files the native test reads, and
(b) compares the native dumps (Temp/q9b_prefill_hidden.bin / _logits.bin, produced by the
ORACLE_prefill_matches_the_real_engine test via ZETHUS_QWEN9B_DUMP_PREFILL_AT) against them:

  backend/.venv/Scripts/python.exe tools/ops/compare_prompt_enhancer_oracle.py --extract
  ZETHUS_QWEN9B_ORACLE=1 ... run qwen9b_text_test ...
  backend/.venv/Scripts/python.exe tools/ops/compare_prompt_enhancer_oracle.py

With Temp/q9b_layer_*.bin present (ZETHUS_QWEN9B_DUMP_LAYERS + _AT) and an oracle layer capture
at Temp/prompt_enhancer_oracle_layers.npz, --layers correlates every layer's residual stream.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / "Temp"

NPZ = TEMP / "prompt_enhancer_oracle.npz"
IDS_OUT = TEMP / "q9b_oracle_ids.txt"
HIDDEN_REF = TEMP / "q9b_oracle_hidden_ref.f32"
LOGITS_REF = TEMP / "q9b_oracle_logits_ref.f32"

NATIVE_HIDDEN = TEMP / "q9b_prefill_hidden.bin"
NATIVE_LOGITS = TEMP / "q9b_prefill_logits.bin"
NATIVE_PRENORM = TEMP / "q9b_prefill_hidden_prenorm.bin"
LAYER_ORACLE = TEMP / "prompt_enhancer_oracle_layers.npz"


def extract() -> int:
    import numpy as np

    if not NPZ.exists():
        print(f"[extract] FAIL: {NPZ} is missing (run capture_prompt_enhancer_oracle.py first)")
        return 1
    z = np.load(NPZ)
    ids = z["input_ids"].astype(np.int64).ravel()
    hidden = z["lm_hidden"].astype(np.float32)  # [1, seq, 4096], post output_norm
    logits = z["lm_logits"].astype(np.float32).ravel()  # [vocab] for the last prefill token
    seq = hidden.shape[1]
    IDS_OUT.write_text("\n".join(str(int(i)) for i in ids) + "\n", encoding="utf-8")
    hidden[0, seq - 1].tofile(HIDDEN_REF)
    logits.tofile(LOGITS_REF)
    print(f"[extract] {seq} ids -> {IDS_OUT.name}")
    print(f"[extract] last-token post-norm hidden [{hidden.shape[2]}] -> {HIDDEN_REF.name}")
    print(f"[extract] logits [{logits.size}] -> {LOGITS_REF.name} (argmax {int(logits.argmax())})")
    return 0


def _top(v, k: int = 10):
    idx = v.argsort()[::-1][:k]
    return " ".join(f"{int(i)}:{float(v[i]):.3f}" for i in idx)


def _cos(a, b) -> float:
    import numpy as np

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def compare() -> int:
    import numpy as np

    if not HIDDEN_REF.exists() or not LOGITS_REF.exists():
        print("[compare] no extracted refs; run with --extract first")
        return 1
    ref_h = np.fromfile(HIDDEN_REF, dtype=np.float32)
    ref_l = np.fromfile(LOGITS_REF, dtype=np.float32)
    print(f"[oracle] hidden[{ref_h.size}] absmax {np.abs(ref_h).max():.3f}  logits[{ref_l.size}] argmax {int(ref_l.argmax())}")
    print(f"[oracle] top10: {_top(ref_l)}")

    if not NATIVE_HIDDEN.exists() or not NATIVE_LOGITS.exists():
        print("[compare] no native dumps (Temp/q9b_prefill_hidden.bin / _logits.bin);")
        print("          run the ORACLE_prefill_matches_the_real_engine test first")
        return 1
    nat_h = np.fromfile(NATIVE_HIDDEN, dtype=np.float32)
    nat_l = np.fromfile(NATIVE_LOGITS, dtype=np.float32)
    if nat_h.size != ref_h.size or nat_l.size != ref_l.size:
        print(f"[compare] FAIL size mismatch: hidden {nat_h.size} vs {ref_h.size}, logits {nat_l.size} vs {ref_l.size}")
        return 1
    cos_h = _cos(nat_h, ref_h)
    cos_l = _cos(nat_l, ref_l)
    print(f"[native] hidden cos {cos_h:.6f}  max|diff| {np.abs(nat_h - ref_h).max():.4f}  absmax {np.abs(nat_h).max():.3f}")
    print(f"[native] logits cos {cos_l:.6f}  max|diff| {np.abs(nat_l - ref_l).max():.4f}  argmax {int(nat_l.argmax())}")
    print(f"[native] top10: {_top(nat_l)}")
    if NATIVE_PRENORM.exists():
        print(f"[native] pre-norm hidden absmax {np.abs(np.fromfile(NATIVE_PRENORM, dtype=np.float32)).max():.3f}")

    if LAYER_ORACLE.exists():
        zo = np.load(LAYER_ORACLE)
        # [layers, seq, hidden] from the capture; correlate the LAST prefill token per layer.
        ref_layers = zo["hidden_by_layer"].astype(np.float32)
        seq = ref_layers.shape[1]
        first_bad = None
        for l in range(ref_layers.shape[0]):
            p = TEMP / f"q9b_layer_{l}.bin"
            ref = ref_layers[l, seq - 1]
            if "embedding" in zo:
                emb = zo["embedding"][seq - 1].astype(np.float32)
                pe = TEMP / "q9b_prefill_embed.bin"
                if pe.exists():
                    nat_e = np.fromfile(pe, dtype=np.float32)
                    if nat_e.size == emb.size:
                        print(f"[layers] embedding : cos {_cos(nat_e, emb):.6f}  max|diff| {np.abs(nat_e - emb).max():.5f}")
            if not p.exists():
                continue
            nat = np.fromfile(p, dtype=np.float32)
            if nat.size == ref.size:
                c = _cos(nat, ref)
                if first_bad is None and c < 0.99:
                    first_bad = l
                print(f"[layers] layer {l:2d}: cos {c:.6f}  max|diff| {np.abs(nat - ref).max():.4f}")
        if first_bad is not None:
            print(f"[layers] first layer below 0.99: {first_bad}")

    ok = cos_h > 0.99 and int(nat_l.argmax()) == int(ref_l.argmax())
    print(f"[compare] {'PASS' if ok else 'FAIL'} (bar: hidden cos > 0.99 and same argmax)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extract", action="store_true", help="only extract the npz into ref files")
    args = ap.parse_args()
    if args.extract:
        return extract()
    rc = extract()
    return compare() if rc == 0 else rc


if __name__ == "__main__":
    sys.exit(main())
