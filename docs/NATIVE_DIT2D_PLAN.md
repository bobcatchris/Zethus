# Plan: native Krea 2 and Qwen-Image-2.1 (and their LoRAs)

> Closing work is tracked in [`NATIVE_DIT2D_COMPLETION_PLAN.md`](NATIVE_DIT2D_COMPLETION_PLAN.md):
> the remaining four family checkpoints, their GPU receipts, text-encode/CFG/LoRA/fidelity
> verification, and worker retirement. This document keeps the stage-by-stage history.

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
  per-channel `sigmoid(gate)` product in `Attention::Provided` mode), pre/post norms
  (`prenorm.scale`/`postnorm.scale` -> H3Block's Norm1/Norm2), wq -> Qkv, mlp.gate+mlp.up ->
  Fc1, mlp.down -> Fc2, attn.wo -> Out, norm_q/norm_k -> QNorm/KNorm; no AdaLN
  (`mod.lin` is the per-token modulation row the no-AdaLN path brings).
  `native/tests/models/dit2d_krea_block_test.cpp` — `dit2d_krea.block_runs_finite`: the
  block runs on the mock backend; output is shaped, finite and non-zero. (Same honesty
  note as B1: the gate product and the GQA expansion are documented, not numerically
  verified, this turn — no golden for them yet.) `is_krea` in `dit2d_weights.cpp` now
  accepts the table's family `"krea"` (it listed the product names before).
  Correction (B3-B): the first native cut applied `2 * sigmoid(gate)`; the worker's
  `krea2_mmdit.py` Attention.forward calls `ops.sigmoid_gate_`, which is
  `out *= sigmoid(gate)` — no factor of two. Fixed in the provider, and
  `dit2d_krea.gate_is_sigmoid` pins the product (it fails against the first cut).
- Stage B3-A (landed): `native/models/src/dit2d.cpp` — the flow-match ladders + the Euler
  update, ported from the workers: `qwen21_turbo_sigmas()` (schedulers.py's 8 hardcoded
  sigmas + the trailing 0), `flowmatch_ladder(steps)` (the diffusers
  FlowMatchEulerDiscreteScheduler formula the Qwen21 base/noctq run, shift 1.0),
  `krea2_ladder(seq_len, steps, x1, x2, ...)` (the worker's `_timesteps`: linspace(1, 0,
  steps + 1) bent by the piecewise line into ts = exp(mu)/(exp(mu) + (1/ts - 1)^sigma)),
  and `euler_update(x, v, sigma, sigma_next)` (the worker's step: x += (tprev - tcurr) * v).
  `native/tests/models/dit2d_ladder_test.cpp` — the turbo ladder is the shipped table;
  the flowmatch ladder starts at 1 and ends at 0; the K2 ladder (seq_len 4096, steps 8,
  x1 = 256, x2 = 6400) is monotone and ends at 0. `native_suite.py`: `dit2d_ladder_test`.
- Stage B3-B (landed): `native/core/src/dit2d_k2_dit.cpp` + `native/core/include/zethus/core/dit2d_k2_dit.hpp`
  — the native Krea 2 DiT forward, `K2DiT`. All DiT-level pieces are host math on the real
  checkpoint: `first` (Linear(64, 6144, bias)), `txtfusion` (2 layerwise + 2 refiner
  TextFusionBlocks: prenorm, qknorm, sigmoid gate, no rope, SwiGLU; the layerwise blocks
  attend over the 12 layer tokens, the refiner blocks over the L positions) + the 12 -> 1
  projector, `txtmlp` (RMSNorm(2560) + 2560 -> 6144 + GELU(tanh) + 6144 -> 6144), `tmlp` /
  `tproj` (`temb(t, 256)`, two linears, then Linear(6144, 36864)), and `last` (RMSNorm(6144)
  + SimpleModulation, scale/shift = `tmlp(t)` + `last.modulation.lin`, + Linear(6144, 64)).
  The native K2 blocks (B2) run with the worker's `DoubleSharedModulation`: the per-block
  row is `tvec + blocks.N.mod.lin` (elementwise), chunked 6 and mapped to H3Block's
  `[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]` as
  `preshift, prescale, pregate, postshift, postscale, postgate`; `DitBlockIO::modulation_row`
  is the broadcast hook (`dit2d_block.cpp`). `native/tests/models/dit2d_k2_dit_test.cpp` —
  `dit2d_k2_dit.run_finite_on_the_mock_backend`: the real checkpoint, the DiT pieces + one
  native K2 block (a host-sized pretend device; one block is about 2 GB as float32 on the
  mock), the forward is shaped, finite and non-zero. `create(..., block_count)` exists so a
  host test can ask for a block prefix; the pipeline will ask for all 28.
  Honesty note: this is a wiring/shape test, not a pixel golden. The real K2 interleaved 3-axis
  rope (axes 116/6/6, theta 1e3) is now built by `krea2_rope_table` and applied by H3Block on
  the device through `RopeMode::Interleaved` when `run` is given the target patch grid; the
  smoke test still calls the grid-less identity path. The key-padding mask for sequences padded
  to a multiple of 256 is not ported yet (all-valid tokens in the smoke run).
  are not ported yet, so the native K2 blocks still run the identity rope and the values are
  not the worker's.
- Stage B3-C (landed): `native/core/src/dit2d_qwen21_block.cpp` +
  `native/core/include/zethus/core/dit2d_qwen21_block.hpp` and
  `native/core/src/dit2d_qwen21_dit.cpp` + `dit2d_qwen21_dit.hpp` — the native Qwen-Image-2.1
  DiT forward, `Qwen21DiT`. Two pieces H3Block cannot express are providers: the block's
  `img_norm1/img_norm2` are mean-centred `LayerNorm(elementwise_affine=False, eps=1e-6)` (the
  plugin ABI's ROW_NORM is RMS or none, as in `ltx25_model.cpp`, so `Qwen21NormProvider` does
  them on the host in float32 with the run's per-segment modulation), and the joint attention
  (`Qwen21AttentionProvider`) applies the real interleaved 3-axis complex rope (axes 16/56/56,
  theta 1e4, 8192 positive + 1024 negative table slots) with the prefix causal and the target
  full. `H3Block` gained a `NormProvider` hook (`BlockInputs::norm_provider`) that replaces
  only its two modulated norms; every other model keeps the RMS path untouched. B1's Qwen21
  block now runs `Attention::Provided` through the new provider.
  The DiT-level pieces are host math on the real checkpoint: `img_in`, `txt_in` (zero-centre
  RMSNorm + two linears + GELU), `time_text_embed` + `modulation`, `norm_out`, `proj_out`.
  The worker appends a t=0 modulation row: prefix tokens `[0, L)` use it, target tokens
  `[L, L+T)` the step row, as two `Segment`s; the row is mapped to H3Block's chunk order
  `[shift=0, scale, gate, shift=0, scale, gate]` with the worker's `tanh` folded into each
  gate. `native/tests/models/dit2d_qwen21_dit_test.cpp` pins the rope table and the
  mean-centred norm with host cases and runs one block of the real turbo checkpoint on the
  mock backend — the velocity is shaped, finite and non-zero (`native_suite.py`:
  `dit2d_qwen21_dit_test`). `create(..., block_count)` exists so the host test can load a
  prefix; the pipeline will ask for all 32.
  Also fixed: the family `BlockDims` table now carries `norm_eps` (Qwen21 1e-6, Krea 1e-5),
  and both block factories use it — B1 had hardcoded 1e-5 for Qwen21's per-head QK RMS.
  The red-light test is `dit2d_weights.the_family_table_matches_the_real_checkpoint_headers`.
  Device attention (follow-up on the same stage): the real interleaved rope is no longer formed
  on the host. `RopeMode::Interleaved` in `RopeTables` changes only the +-1 swap matrix and
  the channels the expanded cos/sin are written to, so `H3Block` applies Qwen21's complex rope
  with the device's existing GEMM/MUL/ADD composition (the ABI 1.11 fused `HEAD_ROPE` is split
  half and is skipped for interleaved tables). The target tokens' attention also runs entirely on
  the card now: `Qwen21AttentionProvider` uses batched score GEMMs, `SOFTMAX_ROWS`, value GEMMs
  and `HEADS_MERGE`, with chunked query rows; only the few-hundred-token causal prefix is handled
  on the host. `dit2d_qwen21_dit.target_attention_matches_a_float64_reference` pins both regions
  against the attention definition (F32 mock), and
  `rope_layout_rotates_adjacent_channels_on_the_device_path` pins the two rope conventions.
  No q/k/v download for the target tokens; no ABI change.
  Honesty note: the DiT-level host pieces still work in float32 rather than the worker's
  BF16-cast stream, and the provider split (host prefix / device target) follows the worker's
  KV-cache split but is not bit-matched to its Triton kernels. No worker, route promotion or GPU
  verification is implied.
- Stage B3-D (landed): `native/core/src/dit2d_qwen_vae.cpp` +
  `native/core/include/zethus/core/dit2d_qwen_vae.hpp` — the native Qwen-Image-2.1 image VAE
  decoder. The 242 MB BF16 `qwen_vae.safetensors` is the Wan 2.1 causal 3D VAE under diffusers
  names: `load_qwen_vae_decoder` maps `post_quant_conv`, `decoder.conv_in`, the four up stages,
  the mid Res/Attention/Res and `norm_out`/`conv_out` onto the native `VaeDecoderWeights`, and
  `QwenVaeDecoder` drives the existing `Wan22VaeDecoder` with Qwen's 16-channel latents_mean/std.
  The DiT's `[tokens, 64]` output is the 16 latent channels in a 2x2 pixel patch; the wrapper
  unpatchifies it to `[16, 1, 2 * grid_h, 2 * grid_w]` before the bottleneck convolution.
  `native/tests/models/dit2d_qwen_vae_test.cpp` loads the real checkpoint, pins the mapped
  shapes and decodes one 2x2 grid on the mock backend — finite, shaped RGB
  (`native_suite.py`: `dit2d_qwen_vae_test`). `zethus_dit2d` now links `zethus_wan22_block`.
  Honesty note: a wire/shape test, not a pixel golden; the Krea 2 handler uses a Qwen VAE 1.5
  variant and the repo has no separate Krea VAE checkpoint, so that variant's decode stays
  unverified until a checkpoint is present.
- Stage C (landed, honest scope): `native/core/src/dit2d_pipeline.cpp` no longer fabricates a
  random gradient PNG. It now refuses by name when it has no staged text states, no backend plugin
  or no VAE checkpoint, and for the Krea families whose native pipeline is not wired yet. For
  Qwen21 with staged `[text_tokens, 4096]` states it runs the real path on the configured plugin:
  `torch_randn_f32` latent, the family's flow-match ladder, the native `Qwen21DiT`, `euler_update`,
  the native `QwenVaeDecoder` and a real PNG; `steps_executed` and the peak device bytes are the
  run's own numbers. `PipelineFiles` carries the plugin directory/backend and the VAE path (the
  IPC route fills them from its config); `PipelineJob` carries the staged states and a
  `block_count` hook for host-sized tests. `dit2d_pipeline.a_job_without_text_states_refuses_and_writes_nothing`
  is the red-light pin against the old stub, and `renders_a_real_image_from_staged_text_on_the_mock`
  drives the whole path with a 32x32 latent, 1 block and 2 steps on the mock.
  Text seam: `PipelineJob` also accepts the gateway's `text_token_ids`; when staged states are
  absent the pipeline runs them through `h3::encode_text_from_ids` over the family's Qwen3-VL
  checkpoint (the IPC route fills the ids from the job's inline payload). With neither states nor
  ids, or ids without a configured encoder checkpoint, it refuses by name. The red-light pin is
  `dit2d_pipeline.token_ids_without_an_encoder_are_refused_not_fabricated`.
  Honesty note: the encoder path is wired but a real 8B encode is not exercised on the host (too
  large a checkpoint for the mock); GPU-window verification remains outstanding. The Krea
  pipeline and CFG/negative branch are not wired. No route promotion.

- Stage D (landed, first increment): the six DiT families now have a ported adapter naming
  (`adapter_naming_known`, `adapter_component`, a DiT name normaliser that keeps to_q/to_k/to_v,
  and the family's transformer path), an `adapters` declaration in each of their manifests, and
  the matching UI allow-list. `H3Block::set_adapters` attaches unmerged low-rank branches beside a
  layer through the existing StageOps branch path; `DitBlock::set_adapters` maps the checkpoint
  module names of a one-to-one slot (`attn.to_out.0`/`mlp.down`, plus Krea's `attn.gate`) and
  refuses a fused slot by name. `Qwen21DiT::create` and `K2DiT::create` take an optional
  `models::AdapterStack` and bind each block's modules. The red-light/green-light test is
  `dit2d_adapter`: strength 0 matches the adapter-less forward bit for bit, strength 1 differs and
  stays finite, and a fused `attn.to_q` adapter is refused.
  Honesty note: only one-to-one slots are folded (fused qkv/ffn adapters, common in real LoRAs, are
  refused rather than half-applied), and the IPC door does not yet pass `job.adapters` into the
  pipeline - that is stage E. No GPU verification or route promotion.

- Streaming DiT path (2026-11-21): each DiT now keeps only ONE block's weights resident and
  streams the rest with `H3Block::reload`/`reload_with` - Qwen21 uses `DitBlock::reload`, Krea uses
  `krea2_reload_block` - re-binding the low-rank adapters on every block swap. The owner-ratified
  W8A16 numerics on gfx1100 are unchanged. A new lease-gated `dit2d_gpu_test` re-ran a full real
  generate for both families on the HIP plugin with all 32/28 blocks and the real checkpoints:
  Qwen21 `native_gpu_gemm_check_20261121-001146.json` (PASS, PNG, dedicated 1.55 GB, shared 40.5 MB,
  `memory_verdict: within_floor`), Krea `...-001236.json` (PASS, PNG, dedicated 2.69 GB, shared
  40.5 MB, `within_floor`). The earlier 6.8/32.8 GB shared spill is gone with no numerics change.
  The earlier 2026-11-20 non-streaming receipts remain on disk as the record of that bug.

- Stage E (wiring done, promotion deliberately not done): the IPC route now passes the family's
  `loras`, checkpoint root, backend/plugin dir and VAE path into the pipeline, and the pipeline
  opens an `AdapterStack` against the family and hands it to the DiT factory. The six
  `native/qualification/qwen21_*.json` / `krea*.json` notes were corrected: the native path is real
  and host/mock-tested, but their `state` stays `build_verified` and `receipts` stays empty.
  Promotion to `native` and retirement of the worker loader entries are **blocked on a
  GPU-window run on cell windows+gfx1100** for each family; flipping them now would claim a
  hardware verification that has not happened. No worker entry has been deleted.

- Next (the depth of B3 — the native pipelines themselves):
  * Then the pipelines (`dit2d_pipeline.cpp`: text encode via the native
    `Qwen3VLRunner`, the ladder, the denoise loop, the decode, PNG write), C, D and E
    (route promotion to `native`, worker retirements, loader deletions).
  * And honest end-to-end verification: the pipelines need GPU-window runs against the
    real checkpoints to prove the pieces (the H3 goldens verified the blocks, not a full
    generate).
