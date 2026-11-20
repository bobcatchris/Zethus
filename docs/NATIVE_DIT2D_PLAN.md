# Plan: native Krea 2 and Qwen-Image-2.1 (and their LoRAs)

Owner direction (2026-11-19): **native only**, no Python worker, no hybrid route, and no
qualification ceremony blocking the work. The ChatR/Qwen2.1 LoRAs are only useful once the
Qwen2.1 native lane exists. This is the tracked feature plan; each stage is independently
testable and lands on its own commit.

## Why this is a feature, not a config change

`native/core/src/dit2d_pipeline.cpp` is a stub: it plans dimensions, then writes a SplitMix64
random gradient as a PNG. `native/qualification/qwen21_*.json` says `build_verified`,
`receipts: []`, "executes no model and writes no image — returns Errc::Unsupported rather than
fabricating an outcome." Flipping the route to `native` today would be fabrication and is
forbidden by the repo's own rules. There is no implementation to port in `Temp/ds/tip`.

Already present and reusable:
- `native/models/src/dit2d.cpp` — plan law, 6 families, step counts, 32 px grid.
- `native/models/src/adapter_file.cpp` — reads PEFT `lora_A`/`lora_B` (incl. `.default.`),
  down/up, alpha; host tests in `native/tests/models/adapter_file_test.cpp` already green.
- `native/core/src/qwen_vl.cpp` — Qwen3-VL text/vision encoder (4B used by Krea/H3, 8B by Qwen21).
- `native/core/src/h3_block.cpp` and the HIP kernels (`hip.gemm`, `hip.ops`, `hip.flash`) —
  an AdaLN-modulated transformer with int8 ConvRot/W8A8 linears and resident weight sets.
- `native/media` — PNG encode, resize; `zethus-core generate` CLI for direct-drive tests.

## Stages

### A. Checkpoint map (host, no GPU) — START HERE
1. Dump the tensor index of `ckpts/qwen_2_1/qwen-image-2.1-turbo-int8-convrot.safetensors`,
   `qwen_image_21_7B_int8_convrot.safetensors`, `ckpts/krea/KreaNoct_V4_int8_convrot.safetensors`
   (names, dims, dtype). Record the block prefix, attention/MLP linear names, final layer and
   VAE/text-encoder tensors in `docs/native_dit2d_tensor_map.md`.
2. Compare against `H3Block`'s `LinearSlot` table. Produce a mapping table: native slot ← checkpoint
   tensor name. This decides whether `H3Block` can be parameterized or needs a sibling class.
3. Acceptance: a host test that opens each real checkpoint and asserts every expected module name
   resolves to the expected shape; no GPU, no worker.

### B. Native DiT block + model
4. Add a `dit2d::Transformer` using the native linear layer type (int8 ConvRot rows + scales,
   W8A8 GEMM) and the mappings from A. Reuse `H3Block` where the arithmetic matches; add a
   sibling block for differences (QK-norm, separate text cross-attention, no audio/PDD heads).
5. Weight loading from the real checkpoint at job start, with the q6k/resident cache budget
   already used by the image families (Profile 1, pinnedMemory=False; 0.0 MB judged spill).
6. Acceptance: `dit2d_transformer_test` on the mock backend — one deterministic block forward;
   real weights load and shapes match on host.

### C. Text + VAE + sampler
7. Text stage: feed Qwen3-VL 4B (Krea) / 8B (Qwen21) hidden states to the DiT; host golden test
   against the reference encoder's token ids (the gateway already pins ids in baselines).
8. VAE decode: native image VAE for `qwen_vae.safetensors` / Krea VAE; PNG export via `native/media`.
9. Flow-match Euler sampler using each family's sigma ladder from `dit2d.cpp`
   (Krea 8 steps CFG 1; Qwen21 turbo 8, base 40, noctq 25).
10. Acceptance: `dit2d_pipeline_test` with real files on the mock backend — a finite image,
    no fabricated noise, steps_executed matches the ladder.

### D. Native LoRA application
11. Bind PEFT factors from `adapter_file.cpp` through the existing `adapter_stack`/`adapter_binding`
    path to `dit2d::Transformer` linear slots (rank/alpha folding: ΔW = B·A·alpha/rank).
12. Add key rules + adapter manifests for `qwen21_base/turbo/noctq`, `krea2_turbo/raw`, `krea_noct`;
    include them in `adapter_naming_known` so a job with adapters is judged at the core door.
13. Acceptance: host test with the repo's synthetic PEFT fixture — adapter at strength 0 matches
    the adapter-less forward; strength 1 differs and stays finite; stacked adapters compose.

### E. Wire the route (last)
14. `ipc_engine.cpp`: pass `job.adapters` and the family into the `dit2d` pipeline job.
15. Set the native route entries from `build_verified` to actually native when stages A–D pass on
    hardware; remove the "supervised Python worker" reason from the three qwen21 and three krea
    route entries. No receipt ceremony per owner direction, but **no fake output**.
16. Delete the worker loader entries once nothing routes to them.

## Rules held throughout
- Gateway, `backend/app/main.py` and `backend/app/ws/` stay torch-free.
- GPU memory: Profile 1 for stills, `pinnedMemory=False`, 0.0 MB judged shared spill; the H3
  image regression (commit `2b4d89e2a`) is the cautionary example — a resident copy that does not
  fit must fall back to streaming, not page into shared memory.
- No scratch on C:; temp under `S:\Zethus\Temp\`.
- Native-only: a job never silently routes to the worker; a missing capability is a loud refusal.
- Work on a dedicated branch/worktree; host tests first, GPU windows under the lease.

## Progress

- Stage A (landed): `docs/native_dit2d_tensor_map.md` and
  `tools/ops/probe_native_dit2d_shapes.py` — real checkpoint header facts, 3 checked / 0 failed.
- Stage B0 (landed): `native/core/src/dit2d_weights.cpp` + `dit2d_weights.hpp` — the family
  dimension table, the checkpoint tensor-name builder, and pre-allocation validation of every
  I8 linear + F32 row scale. `native/tests/core/dit2d_weights_test.cpp` — 6/6 host tests,
  miniature synthetic files, no GPU/worker. No behaviour change yet; the native route stays
  `build_verified` until stage C/E are real.
- Stage B1 (landed, `84339ad19`): `native/core/src/dit2d_block.cpp` — the Qwen21-style
  DiT block on top of the public `H3Block`: separate to_q/to_k/to_v -> qkv_proj,
  img_mlp.gate_layer + proj -> fc1, out -> fc2, norm_q/norm_k -> QNorm/KNorm, no AdaLN or
  gate (the slot table asserts in `native/tests/models/dit2d_weights_test.cpp`).
  `native/tests/models/dit2d_block_test.cpp` — `dit2d_block.qwen21_block_runs_finite`:
  the block runs on the mock backend; output is finite, shaped, non-zero. (The numerical
  golden vs the H3Block reference is aspirational: H3Block runs the same graph through
  the backend's int8/W8A8 products, whose per-op rounding on the mock differs from the
  float64 reference by enough that the check would test the mock, not the block.)
  All product math goes through `StageOps` — the same path H3Block runs.
- Stage B2 (landed): `native/core/src/dit2d_krea_block.cpp` + `native/core/src/dit2d_krea_block.hpp` —
  the native DiT block for Krea 2 on top of the public `H3Block`: GQA expansion of
  wk/wv ([1536, 6144] -> [48 heads, 6144]) in `KreaSource`, the attention gate
  (`attn.gate` -> `LinearSlot::Gate`, applied by a `KreaAttentionProvider` as the
  per-channel `2 * sigmoid(gate)` product in `Attention::Provided` mode), pre/post norms
  (`prenorm.scale`/`postnorm.scale` -> H3Block's Norm1/Norm2), wq -> Qkv, mlp.gate+mlp.up ->
  Fc1, mlp.down -> Fc2, attn.wo -> Out, norm_q/norm_k -> QNorm/KNorm; no AdaLN
  (`mod.lin` is the per-token modulation row the no-AdaLN path brings).
  `native/tests/models/dit2d_krea_block_test.cpp` — `dit2d_krea.block_runs_finite`: the
  block runs on the mock backend; output is shaped, finite and non-zero. (Same honesty
  note as B1: the gate product and the GQA expansion are documented, not numerically
  verified, this turn — no golden for them yet.) `is_krea` in `dit2d_weights.cpp` now
  accepts the table's family `"krea"` (it listed the product names before).
- Next: stage B3-for-Qwen21 — the pipeline (text encode via `qwen_vl.cpp`: Qwen3-VL 8B,
  flow-match Euler with the family sigma ladders, VAE decode via `qwen_vae.safetensors`
  + the Krea VAE), wiring `DitBlock` into `dit2d_pipeline.cpp`; and/or the native LoRA fold
  (H3Block's `add_branches`/`refill_branches`: ΔW = B·A·α/r; key rules + manifests for
  `qwen21_base/turbo/noctq`, `krea2_turbo/raw`; adapter_naming_known for the six DiT
  families).
