# Native Prompt+ (Qwen3.5 9B) port — status 2026-11-22

## Bottom line
**Not working / not advertised.** Prompt+ still runs in the Python worker for every family
(image and video). The native core does not advertise `enhance_prompt`, so nothing changes for
H3/LTX/Wan/Krea/Qwen video models.

## What is real and committed
- Q4_K dequantization added to `native/formats/gguf.cpp` alongside the untouched Q6_K path, with
  per-position oracle, hand-computed, bf16/f16 rounding, malformed-input and real-file tests.
  The real Prompt+ GGUF parses: 442 tensors (223 Q4_K + 35 Q6_K).
- `Qwen9bEngine::load` loads `Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf`, finds the HF tokenizer
  beside it, and `encode_ids` dequantizes real embedding rows.
- A native tokenizer `decode` maps ids back through the ByteLevel vocabulary.
- A hybrid decoder runs the real layer stack: Gated DeltaNet recurrence with conv state, full
  attention with GQA / QK-norm / partial RoPE / output gate, SwiGLU MLP, top-p sampling.
  `native/tests/core/qwen9b_text_test.cpp` proves the layers execute (cancel-after-4 test), not a PRNG.

## Bugs found and fixed during the port
1. Full attention was missing partial RoPE (first 64 of 256 head dims, theta 1e7).
2. The GDN conv1d state was a 3-tap kernel instead of 4.
3. The gated value norm uses `silu(z)`, not `sigmoid(z)`.
4. The hand-built chat prompt omitted the `<think>\n\n</think>\n` block the tokenizer template emits.
5. The GGUF stores **final norm scales** (~1), not HF's zero-init `(1 + weight)` deltas. An
   earlier `(1+weight)` change doubled every scale and was reverted.
6. `Qwen3_5RMSNormGated` normalizes **each 128-dim head separately**; the code normalized all 4096
   values at once, collapsing the recurrent output ~158x. Layer-0 comparison then matched Python
   to 0.009 max diff.
7. GGUF value heads and SSM params are stored **tiled** (`[v0,v16,v1,v17,...]`). The recurrent
   kernel needs them grouped, then the output converted back to tiled before `ssm_out`.
8. A comparison mistake: `model(...)` returns hidden states, not logits — `compute_logits()` is
   required. Corrected Python logits give top token `A`, matching the real enhancer.

Diagnostic env hooks (`ZETHUS_QWEN9B_DUMP_TOKENS`, `_DUMP_LOGITS`, `_DUMP_LAYERS`, `_DUMP_L0`,
`_DUMP_EMBED`, `GENERATE_CHECK`, `MAX_TOKENS`) are gated and inert unless set.

## Why it is still not done
A 4-token generation takes ~19 minutes on host float loops, and the output remains incoherent.
The working Python enhancer does not use the raw `model(input_ids)` path — it runs a full
vLLM-style engine (`llm.step()`, KV-cache blocks, its own runtime and tokenizer). Even Python's raw
forward with the correct prompt emits the same garbage tokens, so that is not a valid numeric
oracle. Establishing equivalence requires either instrumenting the real Python engine path or a
careful layer-by-layer comparison with a correctly configured reference.

Moving matmuls to the GPU additionally needs a Q4_K device-dequant op: the ABI has `DEQUANT_Q6_K`
but no Q4_K equivalent, and the Prompt+ GGUF is mostly Q4_K. That is a separate
ABI + validation + HIP-kernel change.

## Final numeric status (2026-11-22)
Despite the fixes above, the decoder is **still not numerically equivalent** to the Python
enhancer. With the identical 95-token prompt:
- final hidden state correlation ~0.04 (Python vs native)
- logits correlation ~0.02; argmax 32 (`A`) in Python vs an unrelated token in native
- generated text remains incoherent

Additional bugs found and fixed during this pass:
9. `attn_q` emits interleaved `[q0,g0,q1,g1,...]` per head; the code split it into two flat halves.
10. QK-norm (like the gated norm) is per 256-dim head, not over the whole projection.
11. The reference runtime ties the LM head to `token_embd.weight` despite a separate Q6_K
    `output.weight` in the GGUF.

The Python reference that matters is the vLLM-style engine (`llm.step()`) used by
`prompt_plus.rewrite`; the raw `model(...)` path with a `DynamicCache` is a different execution
path (chunked GDN, no tiled layout), so it is not a valid oracle for the real kernel layout.
Building a comparison harness against the actual engine runtime is a separate large task.

## Decision
Keep Prompt+ on the Python worker until native output is validated against the real engine.
Do not advertise `enhance_prompt`. The guard probe `probe_prompt_enhancer_native.py` pins that.
`native_suite.py` 27/0 and `ci_check.py` GREEN at commit `0cc8a089f`.
