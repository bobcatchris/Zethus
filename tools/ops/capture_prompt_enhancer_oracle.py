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
TRACE_OUT = ROOT / "Temp" / "prompt_enhancer_oracle_trace.npz"

# The pinned conditioning: the Qwen3.5 chat template for one short user message, thinking on.
PROMPT = "You are a prompt engineering assistant. Improve the prompt: a fox in the snow."
SEED = 1234


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", action="store_true",
                    help="also capture every layer's residual stream (hidden+residual) for the "
                         "prefill forward into prompt_enhancer_oracle_layers.npz")
    ap.add_argument("--trace", action="store_true",
                    help="capture layer 0's exact GDN intermediates (every submodule call) into "
                         "prompt_enhancer_oracle_trace.npz, for the stage-by-stage native diff")
    ap.add_argument("--trace-layer", type=int, default=0, metavar="N",
                    help="the layer whose submodules the --trace hooks follow (0: GDN, 3: full attention)")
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

    # ---- layer-0 GDN trace: every submodule's exact inputs/outputs for the first (prefill) pass
    trace_stash: dict[str, list] = {}
    trace_state = {"on": args.trace}
    trace_unpatches: list = []

    def tstore(key, value):
        if not trace_state["on"] or not isinstance(value, torch.Tensor):
            return
        trace_stash.setdefault(key, []).append(value.detach().float().cpu().numpy())

    def patch_module_forward(module, key):
        orig = module.forward

        def hook(*a, **k):
            result = orig(*a, **k)
            tstore(key, result if isinstance(result, torch.Tensor) else (result[0] if result else None))
            return result
        module.forward = hook
        trace_unpatches.append((module, "forward", orig))

    if args.trace:
        import shared.llm_engines.lmgp.models.qwen3_5 as _q35
        blk0 = qwen.blk[args.trace_layer]
        patch_module_forward(blk0.attn_norm, "xn")
        if getattr(blk0, "attn_qkv", None) is not None:
            patch_module_forward(blk0.attn_qkv, "qkv")
        if getattr(blk0, "attn_gate", None) is not None:
            patch_module_forward(blk0.attn_gate, "z_raw")
        if getattr(blk0, "ssm_alpha", None) is not None:
            patch_module_forward(blk0.ssm_alpha, "a_raw")
        if getattr(blk0, "ssm_beta", None) is not None:
            patch_module_forward(blk0.ssm_beta, "b_raw")
        if getattr(blk0, "attn_gate_ab", None) is not None:  # the fused z|a|b projection (this GGUF)
            patch_module_forward(blk0.attn_gate_ab, "gate_ab")
        if getattr(blk0, "ssm_conv1d", None) is not None:
            patch_module_forward(blk0.ssm_conv1d, "conv_out")

        # the full-attention submodules (used when --trace-layer points at one, e.g. 3)
        if getattr(blk0, "attn_q", None) is not None:
            patch_module_forward(blk0.attn_q, "qg")
        if getattr(blk0, "attn_k", None) is not None:
            patch_module_forward(blk0.attn_k, "k_raw")
        if getattr(blk0, "attn_v", None) is not None:
            patch_module_forward(blk0.attn_v, "v_raw")
        if getattr(blk0, "attn_q_norm", None) is not None:
            patch_module_forward(blk0.attn_q_norm, "qn")
        if getattr(blk0, "attn_k_norm", None) is not None:
            patch_module_forward(blk0.attn_k_norm, "kn")
        if getattr(blk0, "attn_output", None) is not None:
            patch_module_forward(blk0.attn_output, "ssmout")
        if getattr(blk0, "attn", None) is not None and hasattr(blk0.attn, "forward_list"):
            patch_module_forward(blk0.attn, "attncore")

        orig_apply_rope = _q35.apply_rotary_pos_emb

        def rope_hook(qk_list, cos, sin):
            q, k = orig_apply_rope(qk_list, cos, sin)
            tstore("rope_cos", cos)
            tstore("qroped", q)
            tstore("kroped", k)
            return q, k
        _q35.apply_rotary_pos_emb = rope_hook
        trace_unpatches.append((_q35, "apply_rotary_pos_emb", orig_apply_rope))

        def patch_kernel(attr_name, key):
            kernel = getattr(blk0, attr_name, None)
            if kernel is None:
                return

            def kernel_hook(*a, **k):
                result = kernel(*a, **k)
                tstore(key + "_q", a[0] if a else k.get("query"))
                tstore(key + "_k", a[1] if len(a) > 1 else k.get("key"))
                tstore(key + "_v", a[2] if len(a) > 2 else k.get("value"))
                tstore(key + "_g", k.get("g"))
                tstore(key + "_beta", k.get("beta"))
                tstore(key + "_out", result[0] if isinstance(result, tuple) else result)
                return result
            setattr(blk0, attr_name, kernel_hook)
            trace_unpatches.append((blk0, attr_name, kernel))

        patch_kernel("_fast_chunk_gated_delta_rule", "chunk")
        patch_kernel("_fast_recurrent_gated_delta_rule", "rec")

        # the pure-torch fallbacks are module globals here (no triton kernels wired): wrap them too
        for fn_name, key in (("torch_chunk_gated_delta_rule", "tchunk"),
                             ("torch_recurrent_gated_delta_rule", "trec")):
            orig_fn = getattr(_q35, fn_name, None)
            if orig_fn is None:
                continue

            def make_fn_hook(orig_fn, key):
                def fn_hook(*a, **k):
                    result = orig_fn(*a, **k)
                    tstore(key + "_q", a[0] if a else k.get("query"))
                    tstore(key + "_k", a[1] if len(a) > 1 else k.get("key"))
                    tstore(key + "_v", a[2] if len(a) > 2 else k.get("value"))
                    tstore(key + "_g", k.get("g"))
                    tstore(key + "_beta", k.get("beta"))
                    tstore(key + "_out", result[0] if isinstance(result, tuple) else result)
                    return result
                return fn_hook
            setattr(_q35, fn_name, make_fn_hook(orig_fn, key))
            trace_unpatches.append((_q35, fn_name, orig_fn))

        orig_gated_norm_fn = _q35._forward_gated_norm_list

        def gated_norm_hook(norm, state_list):
            result = orig_gated_norm_fn(norm, state_list)
            tstore("gated", result)
            return result
        _q35._forward_gated_norm_list = gated_norm_hook

        orig_ssm_out_forward = None
        if getattr(blk0, "ssm_out", None) is not None:
            orig_ssm_out_forward = blk0.ssm_out.forward

            def ssm_out_hook(*a, **k):
                result = orig_ssm_out_forward(*a, **k)
                if a and isinstance(a[0], torch.Tensor):
                    tstore("gated_tiled", a[0])
                tstore("ssmout", result)
                trace_state["on"] = False  # layer 0 complete: nothing more is ours
                return result
            blk0.ssm_out.forward = ssm_out_hook

        # the full-attention path ends at attn_output: switch the trace off there instead
        if getattr(blk0, "attn_output", None) is not None and orig_ssm_out_forward is None:
            orig_attn_output_forward = blk0.attn_output.forward

            def attn_output_hook(*a, **k):
                result = orig_attn_output_forward(*a, **k)
                tstore("ssmout", result)
                trace_state["on"] = False  # the traced layer is complete
                return result
            blk0.attn_output.forward = attn_output_hook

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
        for module, attr, orig in trace_unpatches:
            setattr(module, attr, orig)
        if args.trace:
            import shared.llm_engines.lmgp.models.qwen3_5 as _q35
            _q35._forward_gated_norm_list = orig_gated_norm_fn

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

    if args.trace:
        flat = {key: [np.asarray(v, dtype=np.float32) for v in vals] for key, vals in trace_stash.items()}
        counts = {key: len(vals) for key, vals in flat.items()}
        out = {key: vals[0] for key, vals in flat.items() if vals}
        # layers before the traced one legitimately re-fire the shared hooks (e.g. its GDN
        # predecessors); only the traced layer's own keys must be present.
        if not out:
            print(f"[oracle][trace] FAIL: nothing captured")
            return 1
        out["input_ids"] = np.asarray(prompt_token_ids, dtype=np.int64)
        np.savez(TRACE_OUT, **out)
        print(f"[oracle][trace] wrote {TRACE_OUT}: {sorted(k for k in out if k != 'input_ids')} counts={counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
