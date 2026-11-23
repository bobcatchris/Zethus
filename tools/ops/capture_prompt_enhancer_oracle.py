"""Capture the Prompt+ oracle from the REAL engine path (Z-845, item 5a).

The handoff's rule (docs/HANDOFF_2026-11-22.md section 1): the Python reference that matters is
the vLLM-style engine behind ``prompt_plus.rewrite`` — ``llm.step()`` with its own KV-block
scheduler, MMGP graph stages and the raw recurrent kernel — NOT the chunked-GDN
``model(input_ids, past_key_values=..)`` path the previous comparison harness used. Several native
fixes were validated against that wrong oracle (hidden-state correlation stuck at 0.0376).

This is the correct harness. It:

  1. loads the enhancer exactly as ``prompt_plus._load`` does (same assets, same Profile 4);
  2. builds the real engine (``_get_or_create_vllm_engine(usage_mode="text")``) and drives ONE
     generation through ``generate_prompt`` — the real decode path, ``llm.step()``;
  3. captures at the seams that ALWAYS execute in Python even under MMGP graph replay:
        - ``compute_logits`` (hidden -> logits, every step): the prefill's final hidden state
          (the exact tensor the lm head multiplies) and its logits;
        - ``lm_engine_graph_forward`` (the model's graph stage), best effort: the first Python
          execution of it hands over the whole prefill sequence's hidden states;
  4. writes everything to ``Temp/prompt_enhancer_oracle.npz`` with a JSON manifest naming the
     ids and the capture point.

The native decoder is compared against this with the same ids and its ZETHUS_QWEN9B_* dumps.

  python tools/ops/capture_prompt_enhancer_oracle.py            (GPU: loads the 9B - under the lease)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

OUT = ROOT / "Temp" / "prompt_enhancer_oracle.npz"
MANIFEST = ROOT / "Temp" / "prompt_enhancer_oracle.json"

# The pinned conditioning: the Qwen3.5 chat template for one short user message, thinking on.
PROMPT = "You are a prompt engineering assistant. Improve the prompt: a fox in the snow."
SEED = 1234


def main() -> int:
    import numpy as np
    import torch

    from app.engine import prompt_plus
    from shared.prompt_enhancer.qwen35_text import _build_chat_prompt, _get_or_create_vllm_engine
    from shared.prompt_enhancer.qwen35_prompt_decode import generate_prompt
    from shared.llm_engines.lmgp.sampling_params import SamplingParams

    print("[oracle] loading the enhancer (the real _load path)...")
    model, _manager, _caption = prompt_plus._load(with_vision=False, thinking_max_tokens=128)
    # the capture must read tensors inside the forward: CUDA-graph replay forbids that, and the
    # replay is only an optimization - the numerics the oracle is captured for are the same
    model._prompt_enhancer_enable_cudagraph = False

    engine = _get_or_create_vllm_engine(model, usage_mode="text")
    engine._ensure_llm()
    llm = engine._llm
    # generate_prompt's first act is llm._refresh_int8_backend(), which may SWAP model_runner.model
    # for a fresh instance: do the refresh once here, then pin the instance (a no-op refresh).
    llm._refresh_int8_backend()
    llm.model_runner.ensure_runtime_ready()
    llm._refresh_int8_backend = lambda: None
    qwen = llm.model_runner.model

    chat = _build_chat_prompt(tokenizer=model._prompt_enhancer_tokenizer,
                               message=[{"role": "user", "content": PROMPT}], enable_thinking=True)
    prompt_token_ids = [int(i) for i in model._prompt_enhancer_tokenizer.encode(chat)]
    print(f"[oracle] chat prompt tokenized: {len(prompt_token_ids)} ids")

    stash: dict[str, object] = {}
    state = {"logits_calls": 0, "forwards": 0}

    orig_compute_logits = qwen.compute_logits

    def compute_logits_hook(hidden_states):
        logits = orig_compute_logits(hidden_states)
        state["logits_calls"] += 1
        if state["logits_calls"] == 1:  # the prefill's final hidden state and its logits
            if isinstance(hidden_states, torch.Tensor):
                stash["lm_hidden"] = hidden_states.detach().clone()
            if isinstance(logits, torch.Tensor):
                stash["lm_logits"] = logits.detach().clone()
        return logits

    qwen.compute_logits = compute_logits_hook

    orig_graph_forward = qwen.lm_engine_graph_forward

    def graph_forward_hook(input_ids, positions, outputs, draft_features=None):
        result = orig_graph_forward(input_ids, positions, outputs, draft_features)
        state["forwards"] += 1
        if state["forwards"] == 1 and isinstance(outputs, torch.Tensor):
            stash["forward_hidden_all"] = outputs.detach().clone()
            if isinstance(input_ids, torch.Tensor):
                stash["forward_ids"] = input_ids.detach().clone()
        return result

    qwen.lm_engine_graph_forward = graph_forward_hook

    try:
        # the lmgp engine forbids greedy (a Qwen3.5 guard); sampling does not touch the capture
        params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=8, seed=SEED, ignore_eos=True)
        print("[oracle] running the real generate_prompt (llm.step)...")
        response = generate_prompt(llm, chat, params,
                                   stop_token_ids=model._prompt_enhancer_stop_token_ids,
                                   close_think_token_id=model._prompt_enhancer_close_think_token_id,
                                   max_thinking_tokens=128)
        print(f"[oracle] stop_reason={response['stop_reason']} tokens={len(response['output_token_ids'])}")
    finally:
        qwen.compute_logits = orig_compute_logits
        qwen.lm_engine_graph_forward = orig_graph_forward

    captured = {"input_ids": np.asarray(prompt_token_ids, dtype=np.int64)}
    for key, value in stash.items():
        captured[key] = value.float().cpu().numpy() if isinstance(value, torch.Tensor) else value
    if "lm_hidden" not in captured or "lm_logits" not in captured:
        print("[oracle] FAIL: the prefill never reached compute_logits (nothing captured)")
        return 1

    np.savez(OUT, **captured)
    MANIFEST.write_text(json.dumps({
        "prompt": PROMPT, "input_ids": prompt_token_ids, "seed": SEED,
        "logits_calls_seen": state["logits_calls"], "forwards_seen": state["forwards"],
        "note": "captured from the REAL engine path: generate_prompt -> llm.step() (lmgp engine), at compute_logits (the state the lm head multiplies)",
    }, indent=2), encoding="utf-8")
    print(f"[oracle] captured: {sorted(captured)}")
    print(f"[oracle] lm_hidden shape={captured['lm_hidden'].shape} logits shape={captured['lm_logits'].shape}")
    print(f"[oracle] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
