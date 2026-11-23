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

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

OUT = ROOT / "Temp" / "prompt_enhancer_oracle.npz"
MANIFEST = ROOT / "Temp" / "prompt_enhancer_oracle.json"
LAYERS_OUT = ROOT / "Temp" / "prompt_enhancer_oracle_layers.npz"

# The pinned conditioning: the Qwen3.5 chat template for one short user message, thinking on.
PROMPT = "You are a prompt engineering assistant. Improve the prompt: a fox in the snow."
SEED = 1234


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", action="store_true",
                    help="also capture every layer's residual stream (hidden+residual) for the "
                         "prefill forward into prompt_enhancer_oracle_layers.npz")
    args = ap.parse_args()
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

    layers_hook_state = {"by_layer": [], "embedding": None}
    orig_block_forwards = []

    def make_block_hook(layer_idx, orig_forward):
        def block_forward_hook(*args, **kwargs):
            result = orig_forward(*args, **kwargs)
            try:
                hidden, residual = result[0], result[1]
                by_layer = layers_hook_state["by_layer"]
                if isinstance(hidden, torch.Tensor) and hidden.ndim == 3 and by_layer is not None:
                    if layer_idx < len(by_layer):
                        pass  # a later forward (decode steps): the prefill tower is already recorded
                    elif layer_idx == len(by_layer) and hidden.shape[1] > 1:
                        stream = (hidden.float() + residual.float()).detach().cpu().numpy()  # [1, seq, hidden]
                        layers_hook_state["by_layer"].append(stream)
                    else:
                        layers_hook_state["by_layer"] = None  # unexpected call pattern: give up honestly
            except Exception as exc:  # the capture must never break the run
                print(f"[oracle][layers] hook gave up: {exc}")
                layers_hook_state["by_layer"] = None
            return result
        return block_forward_hook

    if args.layers:
        # The blocks, not _run_block: MMGP binds a span's step at warmup, before any patch here
        # could apply, so only a per-block forward hook is guaranteed to run for the eager prefill.
        for layer_idx, blk in enumerate(qwen.blk):
            orig_block_forwards.append((blk, blk.forward))
            blk.forward = make_block_hook(layer_idx, blk.forward)
        # And the block graphs must be off for the prefill, or the spans replay without Python.
        # The replay is only an optimization - the eager run computes the same values, which is
        # what the layers oracle records (the logits oracle keeps its own capture either way).
        from mmgp import cuda_graphs as _cuda_graphs
        graphs_mgr = _cuda_graphs._graphs(qwen)
        if graphs_mgr is not None:
            graphs_disabled_before = graphs_mgr.disabled
            graphs_mgr.disabled = "oracle layers capture (eager prefill)"

    orig_graph_forward = qwen.lm_engine_graph_forward
    graphs_mgr = None
    graphs_disabled_before = None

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
        for blk, orig_forward in orig_block_forwards:
            blk.forward = orig_forward
        if graphs_mgr is not None and args.layers:
            graphs_mgr.disabled = graphs_disabled_before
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

    if args.layers:
        by_layer = layers_hook_state["by_layer"]
        if not by_layer or len(by_layer) != len(qwen.blk):
            print(f"[oracle][layers] FAIL: captured {0 if not by_layer else len(by_layer)} of {len(qwen.blk)} "
                  "layers (the blocks did not run through the Python seam for the whole prefill)")
            return 1
        seq = by_layer[0].shape[1]
        embedding = None
        try:
            ids_t = torch.tensor(prompt_token_ids, device=next(qwen.parameters()).device).unsqueeze(0)
            embedding = qwen.token_embd(ids_t).float().cpu().numpy()  # [1, seq, hidden]
        except Exception as exc:
            print(f"[oracle][layers] embedding capture failed: {exc}")
        npz = {"input_ids": np.asarray(prompt_token_ids, dtype=np.int64),
               "hidden_by_layer": np.stack(by_layer, axis=1)[0].astype(np.float32)}  # [seq, layers, hidden]
        if embedding is not None:
            npz["embedding"] = embedding[0].astype(np.float32)
        np.savez(LAYERS_OUT, **npz)
        print(f"[oracle][layers] wrote {LAYERS_OUT}: hidden_by_layer {npz['hidden_by_layer'].shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
