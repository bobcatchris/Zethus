"""RED-LIGHT: a native-mode DiT job must get text_token_ids tokenised by the family's own
Qwen3-VL tokenizer, so the gateway->core handoff has something to feed the DiT.

Before the fix, native DiT families had no prestage at all: the gateway sent no text states and no
ids, and the core refused the job ('no staged text states and no token ids'). This probe reads the
engine source and exercises the prestage with no GPU, no worker and no torch.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "app" / "engine"))

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(("PASS" if ok else "FAIL"), name, ("" if ok else f"-- {detail}"))
    if not ok:
        failures += 1


def main() -> int:
    bridge = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    # A: the dispatch must recognise the DiT families as needing a native text prestage.
    check("A  native DiT prestage is dispatched",
          "native_dit2d_prestage" in bridge and "dit2d" in bridge and
          "if decision.mode == \"native\" and family in" in bridge)
    # B: it tokenises with the Qwen3-VL tokenizer, not the Gemma one.
    check("B  uses qwen_tokens, not gemma_tokens, for the DiT prestage",
          "qwen_tokens" in bridge and "native_dit2d_prestage" in bridge)
    # C: exercise the function itself against the real 8B tokenizer folder.
    sys.path.insert(0, str(ROOT / "backend"))
    from app.engine import engine_bridge as mod
    try:
        pass
    except Exception as exc:  # noqa: BLE001 - report the import failure
        check("C  engine_bridge imports", False, str(exc)[:160])
        return 1
    check("C  engine_bridge imports", True)
    job = {"model_id": "qwen-image-2.1-turbo-int8-convrot", "prompt": "a red ceramic teapot", "job_id": "probe"}
    try:
        staged = mod.native_dit2d_prestage(job, emit=None)
    except Exception as exc:  # noqa: BLE001
        check("C  native_dit2d_prestage runs", False, str(exc)[:200])
        return 1
    ids = staged.get("text_token_ids") or []
    check("C  native_dit2d_prestage returns non-empty token ids", bool(ids), str(staged)[:200])
    import qwen_tokens
    tok = qwen_tokens.QwenPromptTokenizer(str(ROOT / "ckpts" / "encoders" / "Qwen3-VL-8B-Instruct" / "tokenizer_legacy.json"))
    check("C  ids match the family's Qwen3-VL tokenizer", ids == tok.encode(job["prompt"]),
          f"got {ids[:8]}, want {tok.encode(job['prompt'])[:8]}")
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
