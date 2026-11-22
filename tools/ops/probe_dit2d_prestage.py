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
    # Z-843: the ids are the reference t2i conditioning (system template + user prompt + assistant
    # turn), not the bare prompt - QwenImage21Pipeline.prompt_template_t2i - and the core drops the
    # 14 system rows the reference's _drop_idx slices off.
    check("C  ids match the family's Qwen3-VL tokenizer as the reference t2i template",
          ids == tok.encode_qwen21_conditioning(job["prompt"]),
          f"got {ids[:8]}, want {tok.encode_qwen21_conditioning(job['prompt'])[:8]}")
    check("C  the qwen21 system prefix is exactly the reference's 14 tokens",
          len(tok.tokens(tok.QWEN21_CONDITION_PREFIX)) == qwen_tokens.QwenPromptTokenizer.QWEN21_PREFIX_TOKENS)
    # the core drops that prefix BY VALUE (a caller that sends bare tokens keeps every row); the
    # constant it matches against must be these very ids, or the two sides drift apart silently
    pipe_src = (ROOT / "native" / "core" / "src" / "dit2d_pipeline.cpp").read_text(encoding="utf-8")
    want_ids = ", ".join(str(i) for i in tok.tokens(tok.QWEN21_CONDITION_PREFIX))
    import re
    pipe_flat = re.sub(r"\s+", " ", pipe_src)
    check("C  the core's pinned system prefix is the tokenizer's own ids",
          want_ids in pipe_flat, f"want [{want_ids}] in dit2d_pipeline.cpp's kQwen21System")
    # D: a Krea job must carry the full conditioned sequence: 541 padded prefix+prompt rows plus
    # the 5 assistant suffix rows (546 ids); the core drops the 34 template-prefix rows.
    kjob = {"model_id": "Krea2Turbo_quanto_bf16_int8", "prompt": "a red ceramic teapot", "job_id": "probe"}
    kstaged = mod.native_dit2d_prestage(kjob, emit=None)
    kids = kstaged.get("text_token_ids") or []
    check("D  Krea prestage is flagged krea_cond", kstaged.get("staging", {}).get("conditioning") == "krea_cond")
    ktok = qwen_tokens.QwenPromptTokenizer(str(ROOT / "ckpts" / "encoders" / "Qwen3-VL-4B-Instruct" / "tokenizer.json"))
    expected = 34 + len(ktok.tokens(kjob["prompt"])) + 5
    check("D  Krea prestage emits prefix+prompt+suffix (no pad rows)", len(kids) == expected, f"got {len(kids)}, want {expected}")
    check("D  Krea conditioned ids carry no masked padding rows", qwen_tokens.TEXT_PAD not in kids[34:-5])
    check("D  Krea ids match encode_krea_conditioning", kids == ktok.encode_krea_conditioning(kjob["prompt"]))
    check("D  prefix is 34 tokens, suffix is 5", len(ktok.tokens(ktok.KREA_CONDITION_PREFIX)) == 34 and
          len(ktok.tokens(ktok.KREA_CONDITION_SUFFIX)) == 5)
    # E: the native side must actually run that conditioned sequence through the device encoder
    # (Z-843): the pipeline hands the ids to h3::encode_text_from_ids - the H3 text encoder, whose
    # CheckpointTextSource reads the plain bf16 / quanto int8 exports - and captures the 4B's
    # mid-layer stack. The host-scalar Qwen3VLRunner that used to fake this is gone by name.
    pipe = (ROOT / "native" / "core" / "src" / "dit2d_pipeline.cpp").read_text(encoding="utf-8")
    runner_src = (ROOT / "native" / "core" / "src" / "qwen_vl.cpp").read_text(encoding="utf-8")
    check("E  native pipeline encodes through the device text encoder",
          "h3::encode_text_from_ids" in pipe and "capture" in pipe)
    check("E  the Krea stack is the encoder's captured mid layers, prefix dropped",
          "kSelect" in pipe and ".out" in pipe and "kPrefix" in pipe)
    check("E  the host-scalar runner's implementation is gone, the mrope helper stays",
          "mid_states" not in runner_src and "capture_slot" not in runner_src and
          "weight._data" not in runner_src and "compute_mrope_cos_sin" in runner_src)
    print("ALL PASSED" if failures == 0 else f"{failures} FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
