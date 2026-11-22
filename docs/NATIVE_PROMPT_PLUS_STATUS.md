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
1. Qwen3.5 RMSNorm applies `(1 + weight)`; the code used the raw (≈0) weight, collapsing the signal.
2. Full attention was missing partial RoPE (first 64 of 256 head dims, theta 1e7).
3. The GDN conv1d state was a 3-tap kernel instead of 4.
4. The gated value norm uses `silu(z)`, not `sigmoid(z)`.
5. The hand-built chat prompt omitted the `<think>\n\n</think>\n` block the tokenizer template emits.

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

## Decision
Keep Prompt+ on the Python worker until native output is validated against the real engine.
Do not advertise `enhance_prompt`. The guard probe `probe_prompt_enhancer_native.py` pins that.
