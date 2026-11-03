"""Z-392: the conditioning video reaches the frame formatter in the shape it expects.

The owner's two FastH3 jobs died with `permute(sparse_coo): number of dimensions in the tensor input
does not match the length of the desired ordering i.e. input.dim() = 5 is not equal to len(dims) = 4`.
The chain is `h3_hybrid.py`'s conditioning builder -> `_qwen_frames` -> `guide_to_float(video)
.permute(1, 2, 3, 0)`, and the cause is visible two lines above the call: `video` is built as
`frame.unsqueeze(1).unsqueeze(0)`, the **5-D** `(1, C, T, H, W)` batch the VAE wants, while the frame
formatter is a **4-D** `(C, T, H, W)` permute.

`_frames_view` drops the batch dimension and densifies a sparse tensor, because `permute` on
`sparse_coo` raises the same sentence for a different reason.

The probe is a shape test and needs no card: torch on the CPU builds both forms and runs the same
permute the formatter runs.

  A  the old call (5-D straight into the 4-D permute) RAISES - the defect, reproduced
  B  the fixed call (5-D through _frames_view) does not raise, and gives one frame of H x W x C
  C  a SPARSE 5-D tensor is densified and formatted, which is the traceback's own case
  D  a 4-D input passes through unchanged, so a caller that already has the frame form keeps working

    python tools/ops/probe_fasth3_frames.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    import torch
    from app.engine.h3_hybrid import _frames_view

    frame = torch.rand(3, 96, 128)                    # (C, H, W) from the image loader
    video = frame.unsqueeze(1).unsqueeze(0)           # (1, C, 1, H, W): what the VAE is given
    formatter = lambda t: t.permute(1, 2, 3, 0)       # the 4-D permute _qwen_frames performs

    # A. the defect, reproduced without a card
    raised = ""
    try:
        formatter(video)
    except RuntimeError as exc:
        raised = str(exc)
    check("A. the OLD call raises the owner's sentence (5-D into a 4-D permute)",
          "does not match the length" in raised and "5" in raised, raised[:110])

    # B. the fix
    view = _frames_view(video)
    shaped = formatter(view)
    check("B. through _frames_view the permute runs and gives one H x W x C frame",
          tuple(shaped.shape) == (96, 128, 1, 3) or tuple(shaped.shape)[-3:] == (96, 128, 3),
          str(tuple(shaped.shape)))
    check("B2. the batch dimension is the one that was dropped", view.dim() == 4, str(view.shape))

    # C. the traceback's own case: a sparse 5-D tensor
    sparse = video.to_sparse()
    dense_view = _frames_view(sparse)
    formatted = formatter(dense_view)
    check("C. a sparse 5-D tensor is densified and formatted rather than raising",
          (not dense_view.is_sparse) and tuple(formatted.shape) == (1, 96, 128, 3),
          f"sparse in, dense out {tuple(dense_view.shape)}, formatted {tuple(formatted.shape)}")

    # D. a 4-D caller is untouched
    already = torch.rand(3, 1, 96, 128)
    check("D. a 4-D input passes through unchanged",
          tuple(_frames_view(already).shape) == tuple(already.shape), str(already.shape))

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z392_fasth3_frames.json"
    receipt.write_text(json.dumps({"task": "Z-392 the conditioning video's frame shape",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
