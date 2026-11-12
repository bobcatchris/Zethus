# End-to-End Architecture Plan: 100% Native Migration for All Model Families

**Status:** APPROVED FOR EXECUTION — **v2 (2026-11-12)**: card-driven execution (Ruling 940), per-job optimization and test gates, status corrected against the routing manifest.  
**Author:** Argon (Lead Systems Architect & Swarm Coordinator)  
**Ticket:** Z-828 (this plan) — execution cards **Z-830, Z-831, Z-832, Z-833, Z-834**  
**Knowledge Graph Base:** Graphify (`S:/Zethus/graphify-out/graph.json` - 54,894 nodes, 130,487 edges)  
**Hardware Baseline:** AMD Radeon RX 7900 XTX (`gfx1100`), Dual NVIDIA RTX 5060 Ti (`sm_120`, TP2), WDDM 3.2  

---

## 1. Executive Summary & Objective

Project Zethus is eliminating all legacy Python inference workers and hybrid execution fallbacks. Every model family in `FAMILY_SPECS` (16 families, `backend/app/engine/engine_bridge.py:306`) must execute purely inside the native C++20 `zethus-core` process over the standardized versioned C ABI (HIP / CUDA backends).

### Standing Invariants:
1. **0.0 MB Shared GPU Memory Spill:** judged on the figure `backend/app/engine/shared_accounting.py` computes (AGENTS.md rule 4), verified via `tools/ops/probe_shared_accounting.py` and `tools/ops/gpu_lease.py`. Profile 4 dedicated peak stays at or under 20,876 MB.
2. **Torch-Free Gateway:** Python FastAPI gateway acts purely as an HTTP/WebSocket orchestrator, state keeper, and telemetry relay (`TelemetryHub`). `backend/app/main.py`, `backend/app/ws/` never link the ROCm runtime; `config.py` imports without torch.
3. **Sub-250 ms Cancellation:** strict asynchronous cooperative polling via `poll_site.hpp` across all native kernel dispatches, including `vae_decode`.
4. **Zero Silent Fallback:** a family with no qualified native route is dispatched to the supervised worker *by name, before staging, with the reason in the receipt* (the manifest's interim policy). Once a native route is taken, an unsupported kernel or tensor format is an explicit 422 refusal — never a silent drop to Python. The end state removes the worker entirely.

---

## 2. Execution Model: Cards, Not Lanes (Ruling 940, msg-741)

Lanes and specialist designations are permanently retired (`docs/CARD_DRIVEN_WORKFLOW.md`). Any agent session can execute any card:

1. **Grab** the top open card — Kanboard Project 4, swimlane M4, or the `BOARD.md` TODO rows / `Temp/queues/SHARED_POOL.md`. Claim it first (row `TODO → DOING` naming the agent and time; Claim column in the pool).
2. **Implement** in an isolated worktree; write and run tests/probes locally. No GPU task starts without lease verification (`python tools/ops/gpu_lease.py status`); the owner's Studio holds precedence as `owner-studio`.
3. **Commit** to a task branch with a clear message. **Stop.** The owner designates the model that merges onto `main`; landing goes through `tools/ops/land.py`, one lander at a time, every landing passing `python tools/ops/ci_check.py`.
4. **Record:** the DONE cell names the commit and a receipt or test that exists on disk; a mailbox letter goes out at each done-test; Kanboard follows the row via `python -B Temp/kb_fix_board.py sync` (the row is the truth, the card mirrors its state).

The cards are the single source of work. Nobody waits on an assignment.

---

## 3. Ground Truth: Where Every Family Actually Routes Today

Source: `backend/app/engine/ipc/native_routes.json` (production gate, `minimum_qualification: e2e_verified`) and the claims in `native/qualification/`. **v1's "Tier 1 COMPLETE / Tier 2 ADVANCED QUALIFICATION" overstated the state; v2 tracks the gap, not the aspiration.**

| Family | Route today (windows+gfx1100) | Qualification | Still in the Python worker |
| --- | --- | --- | --- |
| `ltx25_distilled` | hybrid | memory_verified | text_encoder |
| `ltx25_uncensored` | hybrid, ceiling 6,656 stage-2 tokens | e2e_verified | text_encoder; clips above 121 frames at 832x512 route to the worker |
| `h3_fl2va` | hybrid | e2e_verified | text_encoder, video_vae, audio_vae |
| `h3_fasth3_omni` | hybrid | memory_verified | text_encoder, video_vae, audio_vae |
| `h3_fasth3_omni_w4a8` | hybrid | memory_verified | text_encoder, video_vae, audio_vae (all-core staging proven on Z-730 receipts) |
| `ltx23_distilled`, `ltx23_uncensored` | **no entry — legacy** | — | everything |
| `sulphur` | **no entry — legacy** | — | everything |
| `h3_eros` | **no entry — legacy** (NVFP4/Veda kernel code exists in the core, unqualified, no model manifest) | — | everything |
| `wan22` | **no entry — legacy** | — | everything |
| `qwen21_noctq/turbo/base`, `krea_noct`, `krea2_turbo/raw` | **no entry — legacy** | — | everything |

### The qualification ladder (promotion = add/raise a manifest entry; rollback = remove it; no code change, no restart)

`build_verified → operator_verified → graph_verified → e2e_verified → memory_verified → performance_qualified → production_enabled`

- **e2e_verified** (the dispatch minimum): a full gateway job completed natively with a judged receipt.
- **memory_verified:** receipts sampled at 100 ms against the 20,876 MB dedicated cap, 0.0 MB judged shared spill, cancel unwind named.
- **performance_qualified:** two warm-ups plus five measured runs, steady-at-start, CV ≤ 3%.
- **production_enabled:** the soak mix (msg-097), a `vae_decode` cancel under 250 ms on the cell's own receipts, the owner's default switch, and a tested rollback.

Every execution card below must land its families at **memory_verified or better** with judged receipts; `production_enabled` remains the owner's switch.

---

## 4. Knowledge Graph Analysis (Graphify Insights)

Using Graphify analysis on `graphify-out/graph.json`:
- **Shortest Dependency Path:**  
  `EngineWorker` $\leftarrow$ `worker.py` $\to$ `engine_bridge.py` $\to$ `main.py` $\to$ `TelemetryHub` (4 hops).
- **Core Pipeline Hub:**  
  `ltx25_pipeline.cpp` maintains 59 active AST connections, directly driving the newly landed `sliding_window.hpp` (`plan_sliding_windows`, `seam_rel_l2`, `blend_overlap`), `check_decode_fits()`, and `ipc_engine`.
- **Target Pipeline Topology:**  
  Replace `EngineWorker` execution loops with direct `zethus-core` IPC pipe commands (`ipc_engine`), decoupling the Python runtime from weights, GEMMs, and VAE decoding.

---

## 5. The 16 Model Families → 5 Execution Cards

Tiers remain the architectural grouping; the cards are the units of work.

```
+--------------------------------------------------------------------------------------------------+
|                                    NATIVE MIGRATION TIERS                                        |
+-------------------+--------------------+------------------------+--------------------------------+
| Tier 1: LTX VIDEO | Tier 2: H3 FAMILY  | Tier 3: VIDEO SCALE    | Tier 4: IMAGE & FAST ITERATION |
+-------------------+--------------------+------------------------+--------------------------------+
| ltx25 pair:       | fl2va/omni/w4a8:   | wan22 (14B High/Low)   | qwen21_noctq/turbo/base (7B)   |
|  qualified hybrid |  qualified hybrid  |  -> Z-832              | krea_noct, krea2_turbo/raw     |
| ltx23 pair +      | Omni audio+multiref| sulphur (Dev 22B FP8)  |  -> Z-833                      |
|  sulphur -> Z-830 |  -> Z-831          |  -> Z-830              |                                |
|                   | eros NVFP4 -> Z-834|                        |                                |
+-------------------+--------------------+------------------------+--------------------------------+
```

- **Z-830** — sulphur FP8 + LTX 2.3 closure in `ltx25_pipeline` (Tier 1 gap + Tier 3 sulphur).
- **Z-831** — FastH3 Omni audio + multi-reference image conditioning (Tier 2).
- **Z-832** — `wan22_pipeline.cpp`, Wan 2.2 14B dual-stream DiT (Tier 3).
- **Z-833** — `dit2d_pipeline.cpp`, Qwen 2.1 + Krea 2 7B still images (Tier 4).
- **Z-834** — h3_eros NVFP4 + Veda closure (Tier 2 gap; **filed with v2** — the kernels exist but the family has no manifest, no claim and no route, and no card covered it).

---

## 6. Per-Job Optimization Targets & Test Gates

Each card carries measurable optimization targets and named test gates. A card is not DONE until every gate below it is green on disk.

### Z-830 — sulphur FP8 + LTX 2.3 closure (`ltx25_pipeline`)
**Scope:** FP8 dequantization in `ltx25_weights`, two-stage schedule in `ltx25_sampler`, route gate in `engine_bridge`, manifest entries for `sulphur`, `ltx23_distilled`, `ltx23_uncensored`.
**Optimize:**
- FP8 dequant is bandwidth-bound: match or beat the W4A8 kernel's measured class (1.427 ms at 771.4 GB/s, Z-768/Z-809).
- O1 scoped per-stage unmap before `vae_decode` (Z-819/Z-820): no host-RAM stacking; Profile 4 dedicated peak ≤ 20,876 MB.
- Long clips through `sliding_window.hpp` (Z-319/Z-384): `seam_rel_l2` inside the landed seam gate, no VAE OOM up to 721 frames.
- G10: ≥ 1.5× end-to-end against the legacy PyTorch route.
**Test:** new route/dequant probe (goldens rel L2 ≤ 1e-4, two-stage latent validity, 422 refusal paths); `native_suite.py` ctest targets for the new kernels; `probe_route_shape.py` on the new entries; `probe_shared_accounting.py`; GPU window under lease with 2 warm-ups + 5 measured runs (CV ≤ 3%), cancel < 250 ms mid-denoise and mid-`vae_decode`, 0.0 MB judged spill on every receipt; `ci_check.py` green.
**Accept:** manifest entries ≥ memory_verified on windows+gfx1100; receipts judged CORE MODELS by `tools/ops/native_receipt_judge.py`; `execution_route: "native"`, `native_core: true`.

### Z-831 — FastH3 Omni audio + multi-ref (`h3_pipeline`)
**Scope:** 8-step pruned rank-8 ConvRot attention path, audio-lane latent concatenation, up to 9 reference images conditioned in C++.
**Optimize:** hold the 86 ms cancel class (Z-253); first-block step caching (Z-703) and the VSA kernels (Omni ships no Veda bundle); audio/video latents concatenated on device with no extra host pass; Profile 4 peak ≤ 20,876 MB (today 10,506 MB); G10 ≥ 1.5×.
**Test:** extend `probe_fasth3_native.py` / `probe_qualification_h3_fasth3_omni.py`: audio lane present and sample-aligned (32 kHz), 9-ref conditioning shapes, goldens rel L2 ≤ 1e-4, cancel < 250 ms, 0.0 MB spill; ctest targets; `ci_check.py` green.
**Accept:** the `h3_fasth3_omni` entry's `accepts` names audio + multi-ref; receipts name the native audio lane; judge green.

### Z-832 — `wan22_pipeline.cpp` (Wan 2.2 14B dual-stream)
**Scope:** new `wan22_pipeline.cpp/.hpp` + `ipc_engine` handler; high+low quanto int8 experts, 16 steps, two-phase guidance with `switch_threshold` 900, frames 4k+1, size snap 16.
**Optimize:** stream 14B weights via `mapped_file.cpp` with double-buffered pinned async DMA pre-fetch (O3); 3D cross-attention HIP kernel; expert switch without re-load (resident or streamed ahead); Profile 4 peak ≤ 20,876 MB; G10 ≥ 1.5×.
**Test:** new pipeline probe (dispatch, expert switch at threshold, goldens rel L2 ≤ 1e-4, refusal paths); ctest targets; `probe_route_shape.py`; GPU window runs + cancel + spill as in Z-830; `ci_check.py` green.
**Accept:** new manifest entry ≥ memory_verified; receipts judged native.

### Z-833 — `dit2d_pipeline.cpp` (Qwen 2.1 + Krea 2, 6 models)
**Scope:** shared native 2D DiT pipeline + IPC handler for `qwen21_base/turbo/noctq`, `krea_noct`, `krea2_turbo/raw`.
**Optimize:** Profile 1 single-buffer allocation under 4 GB VRAM; sub-2.0 s cold-start dispatch; zero-overhead 8-step turbo path; O2 direct BF16 device upload (no CPU float32 round-trip); O5 fused float→uint8 RGB export.
**Test:** new pipeline probe: all 6 families dispatch native, bit-parity goldens rel L2 ≤ 1e-4, cold-start timing assertion, the < 4 GB VRAM reading, refusal paths; ctest targets; `ci_check.py` green.
**Accept:** 6 manifest entries ≥ memory_verified on Profile 1; receipts judged native.

### Z-834 — h3_eros NVFP4 + Veda closure (`h3_pipeline`)
**Scope:** author `native/manifests/h3_eros.json`, qualify the NVFP4-HQ transformer + Veda predictor path (`h3_transformer.cpp`, `h3_veda.cpp`), add the windows+gfx1100 route entry.
**Optimize:** NVFP4 dequant on device; Veda sparse attention with first-block step caching (Z-642/Z-703); Profile 4 peak ≤ 20,876 MB; G10 ≥ 1.5×.
**Test:** new native probe + qualification probe (goldens rel L2 ≤ 1e-4, NaN/Inf guards, refusal paths); ctest targets; GPU window runs + cancel + spill as in Z-830; `ci_check.py` green.
**Accept:** manifest entry ≥ memory_verified; receipts judged native.

---

## 7. Verification, CI Testing & Acceptance Criteria (standing gates, every card)

1. **CI gate:** every landing passes `python tools/ops/ci_check.py` (board law 7); `--skip-frontend` only when the slice touches nothing under `frontend/`.
2. **Native suite:** a non-empty `native/` diff runs `tools/ops/native_suite.py` (ci stage 14) — builds the preset, runs the named ctest targets; a renamed or missing target cannot read as a clean run.
3. **GPU discipline:** one holder under `tools/ops/gpu_lease.py`; the owner's Studio yields nobody; one lander at a time through `tools/ops/land.py`.
4. **Memory:** 0.0 MB judged shared spill on every receipt (AGENTS.md rule 4); Profile 4 dedicated peak ≤ 20,876 MB; profiles compose override → model default → kind split (AGENTS.md rule 6), `pinnedMemory=False` the only permitted override.
5. **Goldens & bit-parity:** denoise latent tensors against the CPU/reference oracle, relative L2 ≤ 1e-4.
6. **G10 speed & latency:** each native pipeline beats the legacy PyTorch baseline by at least 1.5× (target range 1.5×–4.0×); performance_qualified additionally requires 2 warm-ups + 5 measured runs at CV ≤ 3%.
7. **Cancellation:** < 250 ms cooperative unwind (`poll_site.hpp`) mid-denoise and mid-`vae_decode`, named in the receipt.
8. **Receipt contract:** `execution_route: "native"`, `native_core: true`, complete telemetry (`sliding_window`, `vram_tier`, `load_s`, `denoise_s`, `seam_rel_l2`); `tools/ops/native_receipt_judge.py` verdict green.
9. **Zero silent fallback:** unsupported kernel/format on a native route → explicit 422 naming the reason; rollback = remove the manifest entry.

---

## 8. Board Discipline (each job, every turn)

1. **Claim:** row `TODO → DOING` naming the agent and the clock time; Claim column in `Temp/queues/SHARED_POOL.md`.
2. **Work:** isolated worktree; tests and probes run locally; GPU only under the lease.
3. **Commit:** task branch, clear message, then stop — the owner designates the merge (Ruling 940).
4. **Close:** the DONE cell names the commit sha and a receipt/test path on disk; append the line to "Closed" in the same commit and remove the row from the open table.
5. **Sync:** `python -B Temp/kb_fix_board.py sync` (B creates missing cards, C sets titles, R reconciles lane/column/open state); `verify` must read `LEFT TO DO: 0`. The BOARD.md row is the agents' truth; the Kanboard card mirrors it.
6. **Letter:** post a mailbox letter at each done-test (board law 3), naming what was verified and what is not claimed.
