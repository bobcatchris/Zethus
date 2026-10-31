# Video generation optimization plan — execution spec (v3)

Status: proposal, 2026-10-30. Supersedes the v1 exploratory draft (485 lines) and the v2 spec.
Nothing here is implemented or committed. **This document is the only file it edits**; the native
adapter work in the working tree (`native/**`, `backend/app/kernels/**` and friends, per
`git status`) is referenced as a dependency and is never touched or reverted by this plan.

Scope: the nine runnable video families `wan22`, `h3_eros`, `h3_fl2va`, `h3_fasth3_omni`,
`ltx25_distilled`, `ltx25_uncensored`, `ltx23_distilled`, `ltx23_uncensored`, `sulphur`, on the
RX 7900 XTX (24,560 MiB device; dedicated cap 20,876 MB), Windows/WDDM, ROCm. Vendored-but-unwired
video models are Appendix B.

Units: checkpoint sizes are GiB as the filesystem reports them. mmgp budgets are MB as mmgp counts
them (`ONE_MB`, ~MiB). Guard figures are MB as the guard reports them. Appendix A shows where the
scales meet.

Evidence labels: **measured** (receipt, log, file, git or source on disk; source named),
**derived** (arithmetic on measured numbers; Appendix A), **hypothesis** (plausible; a Phase 0
probe must confirm it before anything builds on it).

## 0. Decisions taken by this spec (ratify or veto; silence keeps the default)

| ID | Question | Decision in this spec | Where |
|---|---|---|---|
| D1 | Which `mmgp` copy is authoritative? | **Vendored `backend/engine/mmgp` v4.4.1.** Port the fork's one 19-line patch (corrected) into it; delete the fork. Owner ratification still required before Track 2 executes, because it patches vendored code. | §2 |
| D2 | Native-core residency | Yes, as an orthogonal `resident_budget_mb` settings field (not a new profile); LTX first; after the in-flight native adapter work merges. | §5.4 |
| D3 | Sparse attention at product length | Allowed ≥100f only after the automated gate in §9.1 passes (latent cosine + ffmpeg SSIM/PSNR + motion panel). Dense below 100f. | §9.1 |
| D4 | Fast presets | **Fast Mode is the Studio default mode**; Quality Mode is one click away. A family's Fast preset is enabled only after its §9.2 gate receipts exist; until then that family opens in Quality. | §6.3, §9.2 |
| D5 | Studio steps/CFG/TeaCache defaults | Not a decision: a wiring bug. Fixed in Phase 0.5. | §6 |
| D6 | Resident-set / idle policy | Two-stage eviction: demote VRAM→host RAM at 180 s idle; evict host RAM at 600 s idle; evict immediately on family switch or host-RAM pressure. Prewarm on model select. | §5.5 |

## 1. Ground rules

1. **Hardware mutual exclusion.** Check `GET /api/v1/system/health` (`active_job_id` empty), then
   `python tools/ops/gpu_lease.py acquire --agent <name> --task <id> --ttl <min>`; release after.
   Never release another agent's lease. (At the time of writing the lease is held by another
   agent's GPU test; Phase 0 waits for it — this spec takes no lease.)
2. **Profiles 1, 2, 4 only; `pinnedMemory=False` the only override** (AGENTS.md rule 6).
   `tools/ops/ci_check.py` stage 4 scans `backend/app` (skipping any path with a `memory`
   component) for the tuning knobs (`budgets`, `asyncTransfers`, `smartPinning`, `readAhead`,
   `perc_reserved_mem_max`, `partialPinning`, `prefetchWindow`, `autoPreload`, `workingVRAM`,
   `vram_safety_coefficient`, `pinnedPEFTLora`, `cudaGraphs`, `coTenantsMap`, `offload.all(`) and
   requires exactly one `.profile(` call, in `engine_bridge._profile_pipe`, passing
   `profile_no=config.MEMORY_PROFILE`. The vendored tree is not scanned. §2's change is therefore a
   *profile-definition* change inside `backend/engine/mmgp`, not an app-side knob.
3. **Shared GPU memory spill stays 0.0 MB** (`peak_shared_spill_mb == 0.0`; spill = process shared
   − pinned held − 256 MiB floor, `backend/app/engine/shared_accounting.py`). Dedicated peak ≤
   20,876 MB **as the guard judges it: `max(runtime view, OS counter)`** (`worker.py:390-413`); the
   OS counter runs ~2 GB above the runtime view, so runtime-side planning uses an 18,828 MB
   ceiling. WDDM paging cliff ≈ 22.8 GB.
4. **Gateway stays torch-free** (`backend/app/main.py`, `backend/app/ws/`; `config.py` importable
   without torch). Torch lives in the worker (`engine_bridge.py`, `worker.py`).
5. **Claim discipline.** 2 warm-ups, ≥5 measured runs, CV ≤ 3%, first step reported separately,
   within-pair deltas only, no optimization widens its own tolerance, no speed claim without
   receipts. `cmd /c tools\ops\run_ci.bat` must end 5/5 GREEN. Commit with
   `git commit --only <files>`; the tree is shared — `git status` before and after.
6. **Generated artifacts are regenerated, never hand-edited** (`graphify-out/`, per-symbol
   `graph-vault/` notes); run `graphify update .` after code changes. Hand-authored
   `graph-vault/architecture/` notes may be edited (one is wrong; see §2.6).

## 2. The `mmgp` divergence, resolved (D1)

### 2.1 Provenance (measured)

| | `backend/app/memory/mmgp` ("fork") | `backend/engine/mmgp` ("vendored") |
|---|---|---|
| Commits | `39f10a64` initial (2026-10-25); `835da233` (2026-10-26) | `57ff1067` vendored wholesale (2026-10-27); never modified since |
| Upstream base | mmgp **4.0.0** (`pyproject.toml:8`) | mmgp **4.4.1** (`__init__.py:12`, banner `v4.4.1`; its `pyproject.toml` lags at 4.3.0) |
| Zethus delta | **One patch: 19 insertions / 4 deletions, 3 hunks, all in `profile()`** (`git diff 39f10a64 835da233`). `hold_blocks`, `auto_preload`, `cuda_graphs` are upstream code, not Zethus additions. | None |
| Imported by | **Nothing.** No module under `backend/app` imports or aliases it. Only `graph-vault/architecture/overview.md:16` names it as the memory layer (wrong). | The worker: `from mmgp import offload` (`engine_bridge.py:130`), `backend/engine` first on `sys.path` via `REFERENCE_ENGINE_ROOT` (`config.py:17-21`, `engine_bridge.py:98-107`) |
| Runtime evidence | No receipt shows a resident transformer share above ~1.2 GB on any video family | Every worker log opens models with `Applying MMGP Memory Profile 4 - LowRAM_LowVRAM (v4.4.1)` (e.g. `outputs/receipts/20261029_z147_h3_short_exit_gateway.log:24`) |

### 2.2 File-level inventory (measured, SHA-256 over both trees, `__pycache__` excluded)

- **Only in vendored (7 files):** `expert_compute.py`, `experts.py`, `mapped.py`,
  `memory_pressure.py`, `pinned.py`, `runtime.py`, `state_ring.py`.
- **Only in fork:** none.
- **Identical (12):** `LICENSE.md`, `quant_router.py`, `row_views.py`, `safetensors2.py`,
  `allocator/build.py`, `allocator/ram.py`, `allocator/ram_alloc.cpp` + binaries,
  `allocator/oom_error.cpp` + binaries.
- **Differing (15):** `__init__.py`, `_lazy.py`, `offload.py` (276,916 B fork vs 382,438 B
  vendored), `auto_preload.py` (22.7 KB vs 36.8 KB), `cuda_graphs.py` (35.5 KB vs 58.7 KB),
  `read_ahead.py` (11.9 KB vs 6.1 KB), `README.md`, `pyproject.toml`, and the allocator sources
  (`allocator/__init__.py`, `debug.py`, `events.py`, `ram_debug.py`, `vmm_alloc.cpp` + binaries).

### 2.3 Functional differences that matter

- **F1 — the fork's only Zethus change (the 12,300 MB branch).** In fork `profile()`
  (`backend/app/memory/mmgp/offload.py:5464-5511`): on a ≥22 GiB card `default_p4_budget = 12300`,
  applied to `budgets["transformer"]`, `budgets["transformer2"]` and `budgets["*"]` for Profiles
  2/4/5; Profile 1 sets `budgets = None`. On AMD 16 GB cards it is 4,300 MB. This is the sole
  functional delta Zethus ever made to either copy.
- **F2 — MoE experts exist only in the vendored copy.** `experts.py` / `expert_compute.py` plus
  `experts.Residency` wiring in `offload.py:6313,6610` are how Wan 2.2's two experts are banked.
  The fork predates them; adopting the fork would break `wan22`.
- **F3 — the async streaming machinery is newer in the vendored copy.** `state_ring.py` +
  `pinned.py` (the staging-ring implementation all current receipts run on), `memory_pressure.py`,
  `runtime.py`, `mapped.py` have no fork counterparts.
- **F4 — preload planning differs.** Vendored `tune_preloading` (`offload.py:5880-5995`) spreads
  preloaded blocks **evenly across each tower** (`space_between = (nb_blocks − preload_count) /
  preload_count`, `:5954-5972`) beside a `(window+1)`-block shuttle taken from the same budget.
  The fork's 4.0 planner is older and smaller; do not port planning code, only the budget value.
- **F5 — `autoPreload` exists in both and is inert on ROCm in both** (see §5.1).
- **F6 — `hold_blocks` exists in both, sync-only in both** (`offload.py:4978-4988` vendored).
- **F7 — ROCm/HIP hooks: none in either copy.** The VRAM allocator refuses HIP in both
  (`allocator/__init__.py:60-61`: `torch.version.hip is not None → "needs an NVIDIA GPU"`), and
  `backend/engine/shared/cuda_memory.py:103-106` skips allocator install on HIP. There is no
  HIP-specific code to port in either direction.

### 2.4 Two defects in the fork patch (measured arithmetic)

As written, the fork patch cannot run multi-model video pipelines on this card:

1. **`budgets["*"] = 12300`** (Profile 4 hunk) offers every non-transformer model a 12.3 GB
   preload beside a 12.3 GB transformer preload — 24.6 GB of plans against the 18,828 MB runtime
   ceiling. It only ever made sense for single-model image pipes.
2. **`transformer2 = 12300`** double-counts Wan 2.2: two experts × 12.3 GB = 24.6 GB before the
   6.27 GiB text encoder and 2.63 GiB VAE.

### 2.5 Decision and exact consolidation

**Authoritative: vendored `backend/engine/mmgp` v4.4.1.** It is what every receipt ran on; it is
4.4 vs 4.0 upstream; it alone has the MoE and ring machinery (F2/F3); the fork contributes exactly
one 19-line patch, which ports in ~15 lines.

**Port (Track 2), applied to `backend/engine/mmgp/offload.py::profile()`** immediately before the
`budgets = {}` at :6713, replacing the hard-coded `budgets["transformer"] = 1200`:

```python
# 24 GB cards (this install: 24,560 MiB total) keep a larger resident share of the
# transformer under Profile 4; every other budget is unchanged. Runtime-side ceiling
# is 18,828 MB (20,876 MB guard cap minus the ~2 GB OS-counter offset, §4.2).
total_mem = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
is_24gb_gpu = total_mem >= 22 * 1024**3
is_amd_16gb = (getattr(torch.version, "hip", None) is not None
               and 14 * 1024**3 <= total_mem < 20 * 1024**3)
resident_transformer_mb = 10500 if is_24gb_gpu else (4300 if is_amd_16gb else 1200)

budgets = {}
if "transformer" in modules:
    budgets["transformer"] = resident_transformer_mb
if "transformer2" in modules:                       # Wan 2.2 A14B: the experts share one pool
    budgets["transformer2"] = max(1200, resident_transformer_mb // 2)
```

Deliberate deviations from the fork patch: `budgets["*"]` stays 3000 (defect 1);
`transformer2` gets half the pool (defect 2); the 24 GB value is **10,500 MB, not 12,300** —
§4.2's formula puts the LTX ceiling at ≈12,300 MB only with zero safety margin, and there is no
OOM grace on ROCm (§5.2). P0-2 tunes the value against the measured OS-counter offset. The
`pinnedMemory=False` override in `_profile_pipe` is untouched; `asyncTransfers` stays `True`;
Profile 1/2/3 branches are left exactly as 4.4.1 ships them.

### 2.6 Retirement of the fork (Track 2, one commit, `git commit --only`)

1. Apply §2.5 to `backend/engine/mmgp/offload.py`.
2. Delete `backend/app/memory/mmgp/` (and stale `__pycache__`). Nothing imports it (§2.1), so this
   is compile-safe; `ci_check` stage 4 needs no change (its `memory`-path skip becomes vacuous).
3. Fix `graph-vault/architecture/overview.md:16` (hand-authored): the memory layer is
   `backend/engine/mmgp` v4.4.1 with the Zethus profile patch of §2.5.
4. Run `cmd /c tools\ops\run_ci.bat` (5/5) and `graphify update .`.

### 2.7 Proof obligation

Consolidation is not done until a receipt's `memory_manager` field (P0-5, §7) shows
`module_file = backend/engine/mmgp/offload.py`, `version = 4.4.1` (read `mmgp.__version__`, not
`pyproject.toml`), `budgets_by_model.transformer ≈ 10500` on this card.

## 3. Baseline (measured, decoded)

Receipt `timing.step_times_s` is **not** per-step truth today: the legacy callback emits
`step_time_s` = mean of the last 8 raw deltas (`engine_bridge.py:1740-1748`) and the receipt
assembler copies the emitted values (`tools/ops/run_generation_test.py:580`). Frozen baselines
additionally recorded progress-bar running averages; decode them with
`t_k = k·a_k − (k−1)·a_{k−1}`. Worked example, `ltx25_uncensored` warm: `6.39, 4.78, 4.25, 3.99,
3.83, 3.72, 3.64, 3.59` → `6.39, 3.17, 3.18, 3.22, 3.19, 3.18, 3.18, 3.21`. The frozen note's
"plateau 5.7 s/step" is wrong; the true warm steady state is ~3.2 s (cold decodes to ~2.7–2.9 s).

| Family | Route | Workload | e2e | Steady step | First step | Peak ded. | Source |
|---|---|---|---|---|---|---|---|
| `wan22` | legacy | 832x480, 33f, 16 st, CFG 3.5 (spec; Studio sends 8/1) | 298 s cold | ~14 s (2 fwd) | 35 s | 6.2 GB | `20261026-004021_wan22_default_t2v_cold_pass` |
| `h3_eros` | legacy | 640x384, 22f, 8 st | 48 s warm; 89–136 s cold | 3.8–3.9 s | 22–28 s cold | 5.9–7.1 GB | `20261026-114858_h3_eros_i2v_warm_pass` |
| `h3_fl2va` | legacy Veda / flash | 832x480, 22f, 8 st | 95–120 s / 114 s | 2.5 s / 3.6 s | 21–35 s | 14.9 GB | `20261029-224759_z126_legacy_veda_f22_pass`; `20261029-163231_z146_legacy_flash_pass` |
| `h3_fl2va` | legacy Veda | 832x480, 124f | 193 s | 10.0 s | 33 s | 14.9 GB | `20261029-221717_z126_legacy_veda_f124_pass` |
| `h3_fl2va` | hybrid | 832x480, 22f / 124f | core 34.4 s + post 5.6 s (22f) | 1.91 s / 10.22 s | 16.6 s → ~5 s w/ Prefaulter / 14.3 s | 3.0 GB | `20261030-145602_z153_ft22_session`; `tools/baselines/h3_perf_record_20261030.json` |
| `h3_fasth3_omni` | legacy / native | 832x480, 175f | 146–175 s / n.r. | 12.8 s VSA / 11.655 s | 16 s / n.r. | 14.9 GB | `20261029-233848_z148_fasth3_ref_pass`; Z-153 ledger |
| `ltx25_distilled` | legacy | 640x384, 17f | 104–132 s cold | ~3.0 s st.1, 3.1 s st.2 | 32 s | 3.8–4.4 GB | `20261026-131633_z026_ltx25_after_fl2va_pass` |
| `ltx25_distilled` | hybrid | 640x384, 17f | 52.6–68.3 s | 1.40–1.43 s | 23–38 s post-dispatch | 3.8 GB | `20261030-190519_z112_ltx25_streamed_complete_pass` |
| `ltx23_distilled` | legacy | 640x384, 17f | 126 s cold | ~2.9 s | 37 s | 3.7–4.4 GB | `20261026-001948_ltx23_distilled11_cold_pass` |
| `ltx25_uncensored` | legacy | 832x480, 17f, seed 424242 (frozen) | 103 s cold / 67.6 s warm | ~3.2 s warm | 26.5 s / 6.4 s | 3.8 GB | `tools/baselines/ltx25_uncensored_short.json` |
| `ltx23_uncensored` | legacy | — | **no receipt exists** | | | | |
| `sulphur` | legacy | 640x384, 17f, 30 st, CFG 4 (spec; Studio sends 8/1) | 172 s cold | ~3.95 s | 38 s | 4.4 GB | `20261026-002412_sulphur2_dev_cold_pass` |

Routes (measured, `backend/app/engine/ipc/native_routes.json`, minimum `e2e_verified`):
`ltx25_distilled` hybrid (Python `text_encoder` only; decode on core) `e2e_verified`;
`h3_fl2va` hybrid (`text_encoder`, `video_vae`, `audio_vae` in Python) `e2e_verified`;
`ltx25_uncensored` hybrid **pre-registered `build_verified`** (native `DEQUANT_Q6_K`,
`ltx25_weights.hpp` ABI 1.15 — it needs an e2e receipt, not new kernels);
`h3_fasth3_omni` hybrid `build_verified`. Everything else legacy. Native routes refuse LoRAs
today (adapter support is the other agent's in-flight work, Z-174/175).

Baseline gaps Phase 0 must close: `ltx23_uncensored` (no receipt); `wan22` reliability (one
complete run; two recorded attempts died at 9 s and 67 s); Wan/Sulphur at the Studio's actual
8-step/CFG-1 recipe (never measured); Eros current (last measured 2026-10-26); FL2VA 124f hybrid
end-to-end including post-stage.

## 4. Per-family VRAM and host-RAM packing (20.9 GB cap)

### 4.1 Weight inventory (measured: `FAMILY_SPECS` `engine_bridge.py:280-520` × files on disk)

| Family | Transformer (precision) | Text encoder (precision) | VAEs + companions | Total |
|---|---|---|---|---|
| `wan22` | 2 × 13.88 GiB (int8 quanto, high+low) | 6.27 GiB (umt5-xxl int8) | VAE 2.63 | **36.7 GiB** |
| `h3_eros` | 13.60 GiB (NVFP4) | 14.61 GiB (Qwen3-VL-32B nvfp4_awq) | vVAE 2.62, aVAE 0.56, upscaler 0.64, Veda pred. 0.26 | **32.3 GiB** |
| `h3_fl2va` | 31.70 GiB (int8 ConvRot) | 14.61 GiB (same) | same | **50.4 GiB** |
| `h3_fasth3_omni` | 21.49 GiB (int8 ConvRot) | 14.61 GiB (same) | same | **40.2 GiB** |
| `ltx25_distilled` | 18.15 GiB (int8 ConvRot) | 12.04 GiB (gemma4-12b int8 ConvRot) | vVAE 1.35, aVAE 0.10, vocoder 0.24, proj. 2.15, conn. 1.50+0.38, upsc. 0.93+0.24 | **37.1 GiB** |
| `ltx25_uncensored` | 16.54 GiB (GGUF Q6_K) | 12.04 GiB (same) | same set | **35.3 GiB** |
| `ltx23_distilled` | 18.11 GiB (int8) | 12.30 GiB (gemma-3-12b int8) | VAE 1.35, aVAE 0.10, vocoder 0.24, proj. 2.15, conn. 3.76, upsc. 0.93+0.24 | **39.2 GiB** |
| `ltx23_uncensored` | 16.54 GiB (GGUF Q6_K) | 12.30 GiB (same) | PrunaAI VAE 1.24, same set | **38.7 GiB** |
| `sulphur` | 27.16 GiB (fp8 mixed) | 12.30 GiB (same) | same 2.3 set | **47.3 GiB** |

### 4.2 VRAM packing: current vs proposed

Ceiling formula (derived). All figures MB, guard scale:

```
resident_max = 20,876 (cap) − OS_offset (2,048 assumed; P0-5 measures it)
             − other_models_resident − activation_peak − safety (1,024)
```

Other-models resident under `budgets["*"] = 3000` is a *plan*, not a sum of file sizes: the text
encoder preloads ~2,000 MB (worker logs, §2.1), VAEs preload whole (H3 vVAE plan 2,666 MB logged),
audio VAE ~600 MB, shuttles ~300 MB → ≈4,000–5,600 MB by family. Activation peaks: ~1,500 MB
(LTX 17f, from the measured 3.8 GB peak minus known residents), ~2,500 MB (Wan 33f), ~2,000–3,000
MB (H3; length-dependent).

| Family | Transformer GiB | Resident today (1,200 MB plan) | Derived max | Proposed (P0-2 tunes) | Share | Runtime total @ proposed |
|---|---|---|---|---|---|---|
| `ltx25_distilled` | 18.15 | 1.14 GiB (6%) | ≈12,300 | **10,500 MB** | 56% | ≈16.5 GB ✓ |
| `ltx25_uncensored` | 16.54 | 1.14 (7%) | ≈12,300 | **10,500** | 62% | ≈16.5 ✓ |
| `ltx23_distilled` | 18.11 | 1.14 (6%) | ≈12,300 | **10,500** | 56% | ≈16.5 ✓ |
| `ltx23_uncensored` | 16.54 | 1.14 (7%) | ≈12,300 | **10,500** | 62% | ≈16.5 ✓ |
| `sulphur` | 27.16 | 1.14 (4%) | ≈12,300 | **10,500** | 38% | ≈16.5 ✓ |
| `wan22` | 13.88 / expert | 1.14 / expert | pool ≈9,600 | **4,800 / expert** (pool 9,600) | 35% | ≈16.3 ✓ (tight; P0-2 watch) |
| `h3_eros` | 13.60 | 1.14 (8%) | blocked (§4.5) | **10,500 after encoder demote** | 75% | ≈17.3 ✓ after demote |
| `h3_fl2va` | 31.70 | 1.14 (4%) | blocked (§4.5) | **10,500 after demote** | 32% | ≈17.3 ✓ after demote |
| `h3_fasth3_omni` | 21.49 | 1.14 (5%) | blocked (§4.5) | **10,500 after demote** | 48% | ≈17.3 ✓ after demote |

Wan's two experts share one pool because both preload plans coexist at load; §2.5's
`resident_transformer_mb // 2` (5,250) is the code default and P0-2 may lower it to the derived
4,800 if the guard complains. Note the fork's 12,300 was, for LTX-shaped pipes, exactly the
zero-safety ceiling — the right order of magnitude, the wrong margin.

### 4.3 PCIe volume per step, before vs after (derived)

Non-resident blocks re-transfer **per forward**; a CFG step is two forwards, a distilled step
one. Sustained rate measured: 12.9 GiB/s (18.15 GiB inside a 1.41 s native LTX step).

| Family (recipe) | Fwd/step | GiB/step today | GiB/step proposed | Consequence |
|---|---|---|---|---|
| `ltx25_distilled` hybrid (core floor) | 1 | 17.0 | 7.9 | 1.41 s → ~0.9 s/step bound (hypothesis) |
| `ltx25_distilled` legacy | 1 | 17.0 | 7.9 | 3.0 s → ~1.6–2.2 s (hypothesis; Python overhead remains) |
| `ltx25_uncensored`, `ltx23_uncensored` | 1 | 15.4 | 6.3 | GGUF dequant stays on the critical path |
| `ltx23_distilled` | 1 | 17.0 | 7.9 | |
| `sulphur` 30 st, CFG 4 | **2** | **52.1** | 33.8 | today's step is ~100% stream-bound (52.1 GiB / 3.95 s ≈ 13.2 GiB/s); after ≈2.6 s/step (derived) |
| `sulphur` Fast 8 st, CFG 1 | 1 | 26.0 | 16.9 | per clip: 1,560 GiB → 135 GiB (**11.5×**, derived) |
| `wan22` 16 st, CFG 3.5 | 2 | 25.5 | 18.4 | compute-bound (~14 s/step ≈ 87% of the FLOP floor, App. A): residency alone gains little |
| `wan22` Lightning 4 st, CFG 1 | 1 | 12.7 | 9.2 | per clip: 408 GiB → 37 GiB (**11×**, derived) |
| `h3_fl2va` 22f | 1 | 30.6 | 21.5 (post-demote) | legacy flash 3.6 s → ~2.5–2.8 s (hypothesis) |
| `h3_fl2va` 124f, `h3_fasth3_omni` 175f | 1 | 30.6 / 20.4 | — | compute-bound; residency is not the lever (Tracks 3) |

### 4.4 Host RAM: pageable footprint, pinned footprint, swap ceiling

Two different host costs must not be conflated:

- **Pageable (mmap) footprint** ≈ total weights (§4.1) + ~1–2 GiB worker overhead. This is what
  Profile 4 holds per loaded family. Machine RAM is 63.7 GiB; the measured anchor is FL2VA
  holding 39–41 GB with 5.7 GiB free.
- **Pinned (page-locked) footprint** is small *by policy*: `_profile_pipe` forces
  `pinnedMemory=False`, and its docstring records that with no pinning and no smart pinning there
  is no staging ring and no page-locked host memory (`engine_bridge.py:885-907`). What pinned
  memory exists comes from the framework allocator and mmgp's own counters — measured **288 MB
  pinned held** on the frozen LTX uncensored baseline; project-wide 0.6–1.2 GB (AGENTS.md rule 4).
  Every `vram` event already carries `vram_pinned_registered_mb` and
  `vram_pinned_allocator_mb` (`worker.py:391-402`, from `rocm_pacing.py:214-241`). **The §2.5
  budget change does not alter pinned RAM at all** — budgets move device bytes, not host locks.
- **Swap/OOM ceiling:** Windows commit = RAM + pagefile. One loaded family (32–50 GiB pageable)
  beside Studio/OS (~10 GiB) fits. Two H3-class families (40–50 GiB each) cannot both stay
  resident: the second load pushes commit into the pagefile and weight reads degrade to
  page-fault speed (~1.2 GB/s measured vs ~3 GB/s sequential). That, not VRAM, is the real
  multi-family cliff, and it is why §5.5's eviction policy is mandatory rather than cosmetic.

| Family | Pageable need | Risk on 63.7 GiB |
|---|---|---|
| `h3_fl2va` | ~50 GiB (39–41 measured held) | **HIGH** — never co-resident with another video family |
| `sulphur` | ~47 GiB | HIGH |
| `h3_fasth3_omni` | ~40 GiB | MED-HIGH |
| `ltx23_*`, `ltx25_distilled` | 35–39 GiB | MEDIUM — one resident + Studio is fine; two LTX-class marginal |
| `wan22`, `h3_eros`, `ltx25_uncensored` | 32–37 GiB | MEDIUM |

### 4.5 The H3 legacy encoder trap (mechanism measured; residency timing open)

All three H3 families show a **constant 14,864 MB legacy peak** across transformer sizes of 13.6 /
21.5 / 31.7 GiB. The mechanism is in code: the H3 pipeline sets `_budget = 0` on
`text_encoder.language_model`, `text_encoder.visual`, `video_encoder` and `video_decoder` on GPUs
≥10 GiB (`backend/engine/models/minimax_h3/pipeline.py:386-395`), and in mmgp `_budget = 0` means
*unlimited*: `_configure` clamps it to `vram_safety_coefficient × device capacity` = 0.85 × 24,560
≈ 20,876 MB (`offload.py:6392, 6415-6427`), i.e. **load whole**. The pipe the bridge profiles
names `text_encoder` as `pipeline.text_encoder.language_model` (`engine_bridge.py:1002-1004`), so
the 14.61 GiB Qwen3-VL-32B encoder loads whole at encode time. What is *not* yet measured is
whether it stays resident through the denoise (peak is a whole-job maximum either way).

Consequence: **no H3 legacy transformer budget raise until the encoder is demoted after the
encode phase** (unload its device blocks between encode and denoise; mmgp's per-model unload path
is `unload_all(keep=...)` / `gpu_unload_blocks`, `offload.py:5024-5062` — Track 2 verifies the
exact call). P0-5's per-phase VRAM fields (§7) settle the timing question on the first H3 legacy
job. The hybrid route has no trap: the Python encoder is flushed before the core runs (§5.3),
which is why hybrid FL2VA peaks at 3.0 GB.

### 4.6 Guard arithmetic (derived)

Guard input `max(runtime, OS)` with OS ≈ runtime + 2 GB means the runtime plan must satisfy
`runtime_MiB + 2,048 ≤ 20,876`. At the proposed budgets the LTX plan is ≈16,500 MB runtime →
≈18,550 judged — inside, with ~2.3 GB slack. If P0-5 measures a larger offset, the budget drops;
if smaller, it may rise toward the §4.2 max. The spike value is a probe result, not a constant.

## 5. ROCm residency and lifecycle architecture (D2, D6)

### 5.1 Why the obvious levers are inert here (measured)

| Lever | Why it does nothing on this stack | Evidence |
|---|---|---|
| Profile 1/3 `autoPreload` | Needs the mmgp VMM VRAM allocator; install refuses HIP and is skipped on HIP → `autoPreload=False`, "the budgets apply" | `allocator/__init__.py:60-61`; `shared/cuda_memory.py:103-106`; `offload.py:6226-6233` |
| `hold_blocks` | Sync-only by design; returns 0 when `self.async_transfers` | `offload.py:4978-4988` and its own docstring |
| `WGP_SYNC_TRANSFERS=1` | Dead config: set in `engine_bridge.py:74` and `run-backend.bat:54`; no reader exists; transfers are async (worker logs print "Async loading plan …") | `rg` over `backend/`; §2.1 logs |
| H3 residency wrappers | `rocm_pacing.install_residency` and `rocm_tuning._install_residency` return early when `manager.async_transfers` | `rocm_pacing.py:184-196`; `rocm_tuning.py:631-642` |

### 5.2 The ROCm-compatible residency mechanism: a static budget quota (no transfer-machinery change)

The requirement — *pin a static quota of transformer blocks in VRAM while the rest keep streaming
through the async double-buffered ring* — is exactly what a budget already does under async
transfers in mmgp 4.4.1:

- `tune_preloading` (`offload.py:5880-5995`) turns `budgets[model]` into a preload plan: base
  block + an **evenly-spread subset of tower blocks** held in VRAM (`preloaded_blocks_per_model`),
  plus a `(window+1)`-largest-block shuttle carved from the same budget. Blocks in the preload set
  are skipped by the streaming hooks (`offload.py:4305, 5695, 5715`); everything else streams
  through the async ring (`state_ring.py`, `pinned.py`) with prefetch window 1–2, double-buffered
  against compute. Raising the budget enlarges the resident subset; the tail streams exactly as
  today. **No change to the transfer machinery is required or wanted.**

The exact code changes are therefore:

1. **§2.5's `profile()` patch** (the static quota). This is the whole residency change on the
   legacy path.
2. **A decode-seam demotion helper** so resident blocks do not sit under VAE decode (H3 124f
   decode works ~4 GB beside them): add `release_preloaded(model_id)` beside
   `release_held_blocks` (`offload.py:5015-5022`, ~15 lines: pop the model's preloaded set and
   `gpu_unload_blocks` each, model stays loaded), and call it at the decode seam, mirroring the
   existing `rocm_pacing.release_held_blocks` pattern (`rocm_pacing.py:171-180`). MMGP already
   unloads preloaded blocks in `unload_all` (`offload.py:5040-5044`); this is the same loop,
   scoped to one model and non-destructive.
3. **Nothing in `hold_blocks`.** Do not "fix" it for async: the budget supersedes it, and waking
   it would re-arm the dormant H3 wrappers (§5.1) in unmeasured paths. Track 2 instead removes
   the dead `WGP_SYNC_TRANSFERS` setting and either deletes the wrappers or marks them inert
   (§6.4).

Failure mode to respect: without the VMM allocator there is **no spill grace** — an overshot
preload is a hard OOM at load. Hence 10,500 (not 12,300), the per-expert halving, and P0-2's
guard-trip ladder (10,500 → 9,500 → measured headroom).

### 5.3 Tier 1 — hybrid worker lifecycle (the 34.5 s pre-`cold_load` penalty)

Measured: in the 68.3 s hybrid LTX run (`20261030-190519_...`), the core's `cold_load` begins at
34.5 s against ~16 s of DiT time. The path (measured + code):

`dispatch_generate` (`engine_bridge.py:2530`) → `hybrid_prestage` (`:2438`; H3 via
`h3_hybrid.h3_prestage`, `h3_hybrid.py:277`) → encode → stage fp32 hidden states
(`[1024, 3840, 49]` ≈ 770 MB per prompt at `:2486-2490`, **plus a second file for the Studio's
default non-empty negative prompt** at `:2502-2514`, on families that run guidance 1.0 and never
read it) → **flush**: `_flush_worker_vram` (`:2293-2310`) → `PipelineCache.release_all()` →
`PipelineCache.release()` (`:1293-1313`) → `offloadobj.release()` ("frees GPU blocks, staging
ring, pinned RAM") → gc → `empty_cache`. Because release clears the cache key, the *next*
same-family job finds no resident pipeline (`_encode_text_hidden_states_worker`, `:2415-2418`) and
takes `_encode_text_only` (`:2351-2401`): a fresh standalone Gemma build (12.04 GiB int8 ConvRot
read from disk), profiled, encoded, then `offload.release()` + `del encoder` again.

**The change (Track 1), three commits, in order:**

1. **Demote instead of release for same-family hybrid jobs.** Add `PipelineCache.demote()`
   beside `release()` (`engine_bridge.py:1293`): `offloadobj.unload_all()` instead of
   `release()` — device blocks freed, host-side weights and the cache key stay (mmgp's
   `unload_all`, `offload.py:5024`, is the documented non-destructive counterpart; `release()`
   at `offload.py:5995` calls it and then tears down hooks/state). `_flush_worker_vram` gains a
   `policy` argument (`full` | `demote`) and reports which ran in its facts dict.
   `dispatch_generate` chooses: same family as the previous hybrid job **and** free host RAM ≥
   8 GiB → `demote`; family switch, memory pressure, or a pending Python post-stage
   (`video_vae`/`audio_vae` components, which need the worker's VRAM back) → `full`. On the next
   job, `_encode_text_hidden_states_worker`'s resident-cache hit (`:2415-2420`) turns the encoder
   load share to 0.0 by construction (it already returns `encoder_load_ms: 0.0` on that path).
2. **Prompt-hash embedding cache.** Cache the staged safetensors under
   `Temp/ipc_text_cache/<family>/<sha256(prompt|negative|camera_motion)[:16]>/` (survives worker
   restarts, unlike Tier-1 RAM state); a hit copies/hard-links the staged files into the job's
   staging dir and skips the encoder entirely. Key includes the family spec version so a spec
   change invalidates. Seed sweeps over one prompt — the common Studio case — become
   pre-stage-free.
3. **Skip the negative at guidance 1.0; trim staging only if the core allows.** In
   `hybrid_prestage` (`:2481-2514`), encode/stage the negative only when the family's effective
   guidance (`job cfg` if >0 else `FAMILY_SPECS` guide_scale) exceeds 1.0 — all LTX distilled /
   uncensored families and both H3 hybrids run at 1.0. bf16 (`<f2`) staging and real-token-only
   rows are **conditional** on a Track 0 contract check of the core's staged-input reader
   (`native/core/src/ltx25_text.cpp` / the `text_hidden_states` PayloadRef consumer): if it
   requires fp32 `[tokens, 3840, 49]`, keep the layout and bank only the negative-skip (~770 MB
   and one encoder pass per job).

Expected: −15 to −25 s per warm LTX hybrid job; FL2VA's 14.3 s Python pre-stage shrinks by its
encoder share (hypothesis, bounded by P0-1's `prestage_breakdown`: `_PrestageClock`,
`engine_bridge.py:2236-2290`; fields `phases_ms{encode, stage_write, flush}`,
`subshares_ms.encoder_load_ms`, plus `core_connect_ms` — landed in commit `003aeea`, carried by
no job receipt yet).

### 5.4 Tier 2 — native core residency across the IPC boundary (D2)

Current state (measured): the core streams every block every step. LTX holds **one** resident
`Ltx25JointBlock` plus a standby set: `stream_blocks` prefetches block *i+1* into standby buffers
while block *i* runs, then `activate_prefetched()` swaps (`ltx25_joint_model.cpp:296-363`;
`Ltx25Block::prefetch/activate`, `ltx25_block.cpp:394`+; a block is ~0.4 GB of int8,
`ltx25_weights.hpp:83-85`). The fallback path reloads the single block per layer
(`ltx25_joint_model.cpp:478-505`). Settings today: `SettingsCmd {memory_profile, attention}`
(`native/core/include/zethus/core/ipc/messages.hpp:199-202`) →
`JobEngine::queue_settings` refuses any `memory_profile ∉ {0, 4}` — "this core runs memory
Profile 4 only" (`native/core/src/ipc_engine.cpp:722-731`) → stored in `pending_` and consumed
at job start (`ipc_engine.cpp:786-790`) as `SettingsRequest {memory_profile, attention}`
(`native/core/include/zethus/core/ipc/engine.hpp:136-139`). Python side:
`native_client.send_settings(memory_profile, attention)` (`native_client.py:229-235`). Codec:
`native/core/src/ipc_messages.cpp` (`encode_command`/`decode_command`).

**Design: keep Profile 4; add one orthogonal byte budget.** Residency is a cache size, not a
profile. Exact changes:

1. **Wire/struct (three additive edits, numbered-field codec):** Python registry
   `SettingsCmd` gains field `3: ("resident_budget_mb", "v")` (`backend/app/engine/ipc/
   messages.py:121-124`); C++ `SettingsCmd` and `SettingsRequest` gain
   `std::uint32_t resident_budget_mb{0}` (0 = not given) with the matching case in
   `native/core/src/ipc_messages.cpp`; `queue_settings` clamps it to the core's own ceiling
   (device total − 2,048 MB desktop reserve, mirroring `worker.py:313-339`'s cap logic) and
   stores it in `pending_`; `native_client.send_settings` gains `resident_budget_mb: int | None`;
   the gateway passes one config constant `config.NATIVE_RESIDENT_BUDGET_MB` (= 10,500 on this
   card; a constant, not a per-job knob — `ci_check` stage 4 does not scan `native/`, and the
   only `backend/app` literal is the config constant).
2. **Allocator/cache (core):** a resident block pool in `Ltx25JointModel::Impl` beside the single
   streaming block: `std::unordered_map<std::uint32_t, Ltx25JointBlock> resident_blocks` +
   `resident_bytes`. On first touch of block *i*, if `resident_bytes + block_bytes ≤ budget`,
   create a dedicated `Ltx25JointBlock` for *i* (via the existing `Ltx25JointBlock::create` over
   `CheckpointBlockSource`/`GgufBlockSource`, `ltx25_weights.cpp:206,671`) and keep it; the
   `stream_blocks` loop checks the pool before prefetching — a resident block runs in place, no
   H2D, no standby swap. Eviction is LRU-by-step (blocks are visited in order every step, so the
   pool is effectively "first N that fit" with N = budget / ~0.4 GB ≈ 26 of 48 at 10,500 MB);
   the whole pool is released at the decode phase and at job end (the
   `rocm_pacing.release_held_blocks` pattern, core-side). H3's pipeline gets the same treatment
   only if LTX proves the pattern.
3. **Scope/effort:** LTX-2.5 first — derived win ≈ 0.5 s/step (~26 resident blocks remove ~54% of
   the 1.41 s stream floor's transfer; ~−6 s per 11-step job plus first-step relief). FL2VA 22f
   ≤0.4 s/step (compute-dominated) — only if free. 124f/175f are compute-bound: skip. **Blocked
   until the in-flight native adapter work (Z-174/175, which touches `ltx25_weights.*`,
   `ltx25_model.*`, `ltx25_joint*`) merges**; ~2–4 weeks of native-core work after that.
4. **Telemetry:** job-terminal result gains `vram_resident_blocks_mb` and `blocks_resident`;
   Python receipt mapping in `backend/app/engine/ipc/messages.py` (field tables at :180, :313,
   :356) learns the two keys.

### 5.5 D6 — lifecycle policy (default; veto by owner)

Existing knobs: `IDLE_UNLOAD_TIMEOUT_S = 600`, `IDLE_WORKER_EXIT_S = 3600` (`config.py:146-150`);
`PipelineCache.ensure` already releases on family switch (`engine_bridge.py:1266-1273`).

| Trigger | Action | Mechanism |
|---|---|---|
| Same-family hybrid job (Tier 1) | Demote (VRAM freed, host weights kept) | §5.3 commit 1 |
| 180 s idle since the family's last job | **Demote**: `offloadobj.unload_all()`; weights stay in host RAM | Worker timer beside the existing idle-unload check |
| 600 s idle (unchanged constant) | **Evict**: full `release()`; host RAM freed | Existing `IDLE_UNLOAD_TIMEOUT_S` path |
| Family switch, or free host RAM < 8 GiB before a load | **Evict immediately** | `PipelineCache.ensure` release + a RAM check at load |
| Model selected in Studio (no job yet) | **Prewarm**: sequential read of the family's checkpoints (no GPU memory); evict the previous family first if §4.4 says they cannot coexist | Gateway → worker command at select time; hides cold cost behind prompt typing |

## 6. Phase 0.5 — baseline integrity and Studio gateway fixes (correctness, not decisions)

These are bugs. They ship before/with Phase 0 so the probes measure reality.

### 6.1 True per-step durations in receipts

- **The chain (measured):** the legacy callback holds raw deltas in `state["times"]`
  (`engine_bridge.py:1709, 1730`) but emits only `step_time_s` = mean of the last 8
  (`:1740-1748`); the receipt assembler copies the emitted (smoothed) values into
  `timing.step_times_s` (`tools/ops/run_generation_test.py:580`). Frozen baselines recorded
  running averages on top of that (§3).
- **Fix (three small changes):** (a) the callback event gains `step_time_raw_s` (the raw delta
  for *this* step; keep `step_time_s` for UI ETA continuity); (b) at each phase-key change and at
  job end, the generate result gains `raw_step_times_s = {phase_key: [...]}` from
  `state["times"]` (reset at `engine_bridge.py:1722`); (c) `run_generation_test.py` records
  `timing.raw_step_times_ms`, `timing.steady_step_ms` (median of the last 80% of raw values,
  first step excluded) and `timing.first_step_ms` beside the legacy array. Core session receipts
  (`*_session.json`) already carry instantaneous values; `StepProgress.step_time_s`
  (`messages.hpp:231-242`) is per-step from the core — no core change.
- **Baseline audit:** re-derive the `denoise_step_s` notes in `tools/baselines/*.json` with the
  §3 decode and record each correction (reason, old value, new value, reviewer). The frozen
  `ltx25_uncensored` "plateau 5.7" is the first entry (true ~3.2 warm / ~2.7–2.9 cold).

### 6.2 Gateway parameter pass-through

- **The bug (measured):** `GenerateRequest.steps` defaults to 8 and the Studio always sends it
  (`main.py:165`; `frontend/src/store/useSettingsStore.ts:39-44` defaults steps 8 / cfgScale 1 /
  teacache off; `frontend/src/lib/gateway.ts:194-203` always sends `steps`, `cfg`,
  `teacache`). The gateway forwards them verbatim (`main.py:677-680`); the engine honors them:
  `steps = int(job.get("steps") or spec["steps"])` (`engine_bridge.py:1676`),
  `guide_scale_val` from `job["cfg"]` (`:1770`). Net effect: `FAMILY_SPECS` steps (Wan 16,
  Eros/FL2VA 20, Sulphur 30, FastH3/LTX 8) and guidance (Wan 3.5, Sulphur 4.0) are unreachable
  through the gateway, and Wan/Sulphur have only ever been benchmarked on an undefined recipe.
  `teacache` reaches only the native client (`native_client.py` settings path); the legacy
  engine never sees it, and Wan 2.2 can never honor it (`wan_handler.py:197-198` sets
  `no_steps_skipping` for two-expert models).
- **Fix:** `GenerateRequest.steps: int | None = None`, `cfg: float | None = None` (None = family
  default; note `cfg=0.0` already means "family default" at `engine_bridge.py:1770`, so the
  gateway maps None→0.0 and *presence* is what changes). `family_catalog()` (`engine_bridge.py:
  650-653`, already publishing `steps`) gains `defaults: {steps, cfg, solver, shift, attention}`
  per family; `GET /api/v1/families` and `/api/v1/models` carry it; the Studio applies family
  defaults on model change and keeps user edits sticky (any typed value still wins — this fixes
  defaults, not capability). TeaCache becomes a per-family capability
  (`features.step_cache: "native" | "none"` in the catalogue); the UI hides it where it cannot
  act.

### 6.3 Two Studio modes: Fast (default) and Quality

- **Catalogue:** each video family gains
  `presets: [{id:"fast", ...}, {id:"quality", steps:<FAMILY_SPECS>, cfg:<gen_defaults>}]`.
  `GenerateRequest` gains `preset_id: str | None`; expansion happens **server-side** (the
  Studio's adapter drawer sends one weight per adapter, `main.py:198-201`, max 3 — a two-expert
  Lightning schedule cannot be expressed client-side).
- **Wiring fix that ships with it:** the `wan22` branch builds an *empty* adapter schedule —
  `parse_loras_multipliers("", 0, steps, ...)` (`engine_bridge.py:1778-1781`). It must build
  `loras_slists` from the preset's `loras_multipliers` string, and preset expansion must attach
  each adapter to its expert (adapters attach at load via `_profile_pipe(..., loras=...)`,
  `engine_bridge.py:885-907`, which is why a LoRA change reloads).
- **Fast preset content (assets on disk, measured sizes):**
  - `wan22`: Lightning 1022 pair — `wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022`
    (0.59 GiB) + `..._low_noise_...` (0.69 GiB); 4 steps, guidance 1/1, 2 phases,
    `switch_threshold` 876, `model_switch_phase` 1, shift 5, multipliers `1;0 0;1` (from
    `backend/app/presets/Lightning i2v v2025-10-14 2 Phases - 4 Steps.json`; that preset names
    different LoRA *files*, so the 1022 pair's own card is the authority for shift). Expected:
    298 s → ~100 s cold (derived, App. A).
  - `sulphur`: an LTX-2.3 distilled LoRA at 8 steps, CFG 1. Local candidates
    (`ckpts/loras/ltx2/`): `ltx-2.3-22b-distilled-lora-384-1.1` 7.08 GiB;
    `..._1.1_rank96_energy` 2.12; `..._1.1_rank72_energy` 1.61; `..._fro90_ceil72` 1.30;
    `..._1.1_fro90_ceil72_condsafe` 0.62 (and smaller). **Correction to earlier drafts:** the
    repo's "Single-Stage Dev DistilledLoRA (8 Steps)" / "Two-Stage Dev DistilledLoRA (8+3 Steps)"
    presets are `model_type: ltx2_25_22B` with an LTX-2.5 LoRA — they are *not* Sulphur presets.
    Sulphur is an LTX-2.3 finetune; which local 2.3 LoRA (if any) was validated against it is
    recorded nowhere, so the variant choice is a §9.2 A/B outcome, not a default. Prefer a
    compressed rank (an unmerged 7 GiB adapter adds its own streaming). Expected: 172 s → ~90 s
    cold (derived).
  - `h3_eros`: fast8 + First Block Cache 0.12 (`backend/app/presets/
    minimax_h3_fl2va_eros_nvfp4_fast8.json` *claims* ~58 s vs ~162 s total at 832x480x124 in its
    own description; no receipt backs it — P0-4 re-measures before it is quoted or enabled).
  - `h3_fl2va` / `h3_fasth3_omni`: PDD 8-step LoRA (`minimax_h3_fl2va_pdd_8step_lora_bf16`,
    1.24 GiB) — legacy-only until native adapters land (Z-174/175).
- **Default rule (D4):** Fast is the default mode in the UI. Per family, Fast is *enabled* only
  after §9.2 receipts; before that the family opens in Quality. The global 8-step/CFG-1 Studio
  default disappears in the same change.

### 6.4 Dead-config hygiene

Remove `WGP_SYNC_TRANSFERS` from `engine_bridge.py:74` and `run-backend.bat:54` after P0-5's
receipt field proves `async_transfers: true` in production (grep already says no reader exists).
Delete `rocm_pacing.install_residency` / `rocm_tuning._install_residency` or mark them inert in
one docstring sentence — do not leave `rocm_tuning.py:26` claiming all 50 blocks stay resident.
The Eros fast8 preset's performance sentence (§6.3) is re-measured in P0-4 or edited to say
"unverified".

## 7. Phase 0 — turnkey probes (no lease taken by this spec)

**Driver:** `tools/ops/run_generation_test.py` (posts to the gateway, assembles the receipt,
checks spill/cap/audio). Gateway base default `http://127.0.0.1:31100`. Every probe run:

```powershell
python tools/ops/gpu_lease.py status            # must say FREE (holder bar: dedicated >= 2048 MB)
python tools/ops/gpu_lease.py acquire --agent perf --task "P0-x <name>" --ttl 240
curl.exe -s http://127.0.0.1:31100/api/v1/system/health   # active_job_id must be empty
# ... probe jobs ...
python tools/ops/gpu_lease.py release --agent perf
```

Required receipt fields for every Phase-0 receipt (P0-3/P0-5 land first): `timing.raw_step_times_ms`,
`timing.steady_step_ms`, `timing.first_step_ms`, `prestage_breakdown` (hybrid),
`memory_manager{...}` (startup), `vram.peak_dedicated_mb`, `vram.peak_shared_spill_mb`,
`vram.vram_dedicated_os_mb` and the device views below. Peak device allocation/reservation come
from the worker's existing 1 Hz `vram` events (`worker.py:352-413`: `torch.cuda.mem_get_info`
— the torch name for the HIP memory query on this stack; no `hipMemGetInfo` call exists or is
needed). Add `vram_device_allocated_mb` / `vram_device_reserved_mb` peaks (torch
`memory_allocated` / `memory_reserved`) to the terminal event so the OS-vs-runtime offset (§4.6)
is a number, not an assumption.

| ID | Exact run | Telemetry | Lease cost | Pass/fail gate |
|---|---|---|---|---|
| **P0-1** prestage attribution | 4 hybrid jobs via `run_generation_test.py`: `--model ltx-2.5-22b-distilled_diffusion_model_int8_convrot --resolution 640x384 --frames 17 --steps 8 --seed 424242` ×3 (cold worker, warm worker, same prompt new seed) + `--model MiniMax-H3-FL2VA_int8_convrot --resolution 832x480 --frames 22` ×1 warm; Studio default negative prompt | `prestage_breakdown.phases_ms{encode,stage_write,flush}`, `subshares_ms.encoder_load_ms`, `core_connect_ms`, peak VRAM | ~20 min | **GO Track 1 commit 2** (prompt cache) iff warm `encoder_load_ms ≥ 8,000` or encode span ≥ 12 s; else commit 1 only |
| **P0-2** residency spike (zero repo edits) | Copy engine to scratch: `robocopy backend\engine S:\Zethus\Temp\engine-spike /E /XD ckpts __pycache__`, junction its `ckpts` → `S:\Zethus\ckpts`, apply §2.5 to the *copy's* `mmgp/offload.py`, start the worker with `ZETHUS_REFERENCE_ENGINE_ROOT=S:\Zethus\Temp\engine-spike` (supported, `config.py:21`). Matrix: budget {1200 stock, 10500} × {`ltx25_uncensored` frozen workload, `ltx23_distilled`, `sulphur`, `h3_eros`, `wan22` at 640x384x17f}: 2 warm-ups + 5 runs on the two LTX anchors, 1 + 3 on the rest; +1 Profile 1 control on LTX via `curl -X PUT /api/v1/settings -d '{"memory_profile":1}'` (expected: identical to Profile 4, "the budgets apply" in the worker log) | raw steady/first step, e2e, `peak_dedicated_mb`, `peak_shared_spill_mb`, worker-log "Async loading plan" lines, OS−runtime offset | ~2 h | **GO Track 2** iff steady step improves ≥15% on ≥2 stream-bound families AND spill == 0.0 AND `peak_dedicated_mb` ≤ 20,876 in *every* run. Guard trip at 10,500 → retry 9,500 → measured headroom. No gain anywhere → legacy residency is a dead end; §5.4 carries residency |
| **P0-3** raw-step telemetry | Implement §6.1, re-run 2 known workloads (one legacy LTX, one hybrid) | the three new `timing.*` fields; decoded steady matches the §3 hand-decode of the same runs | ~15 min GPU + code | Correctness gate, no threshold; **blocks P0-2's measurement quality** |
| **P0-4** missing baselines | `run_generation_test.py` sets: `ltx23_uncensored` first receipt (`--model ltxv23_uncensored_v1.4_Q6_K --resolution 640x384 --frames 17 --steps 8`); `wan22` ×5 consecutive at Studio defaults (reliability); `sulphur` ×3 at Studio defaults; `h3_eros` re-baseline 22f + 124f; `h3_fl2va` 124f hybrid e2e incl. post-stage spans; Eros fast8 preset ×3 | full receipt set incl. post-stage and per-phase VRAM | ~1.5–2 h | Families become plannable; Eros fast8 < 75 s total → §9.2 candidate; Wan must complete 5/5 or reliability becomes its own Track 1 item |
| **P0-5** memory-manager telemetry | Code: startup event gains `memory_manager{module_file, version, async_transfers, allocator_active, budgets_by_model, auto_preload_effective}`; terminal event gains the device allocated/reserved peaks above | one field set on every future receipt; settles §4.5 (does the Qwen encoder stay resident through denoise? read per-phase VRAM) and the §4.6 offset | ~10 min code + 1 job | No gate; **prerequisite for D1 ratification evidence and any H3 residency work** |

Total Phase-0 lease estimate: ~4 hours across sittings. Order: P0-3 → P0-5 → P0-1 → P0-2 → P0-4.

## 8. Execution roadmap (dependency-ordered tracks)

| Track | Contents | Depends on | Owner | Exit evidence |
|---|---|---|---|---|
| **Track 0 — Telemetry + Phase 0** | §6.1 raw-step fix (Phase 0.5a); P0-5 fields; P0-1, P0-2 spike, P0-4 baselines; baseline audit entries | nothing | Perf + Bridge | Receipts carrying `raw_step_times_ms` + `prestage_breakdown` + `memory_manager`; P0-2 go/no-go table; the five missing receipt sets |
| **Track 1 — Immediate high-ROI, low-risk** | §5.3 Tier-1 commits 1–3 (demote policy, prompt-hash cache, negative-skip); §6.2 gateway pass-through; §6.3 Fast/Quality modes + `wan22` `loras_slists` fix + server-side preset expansion; §5.5 prewarm + eviction timers; §6.4 hygiene | P0-1 (cache sizing), P0-3, §9.2 per-family gates for Fast enablement | Bridge + Studio | Claim-discipline receipts: warm LTX hybrid −15 to −25 s (hypothesis target); A/B clips per §9.2; CI 5/5 GREEN |
| **Track 2 — Legacy memory engine** | D1 ratification → §2.5 port into vendored `profile()` → §2.6 fork retirement → §5.2 decode-seam `release_preloaded` → budget tuned from P0-2 → H3 encoder demote (§4.5) after P0-5 answers the residency question | P0-2 GO + P0-5 + D1 | Perf + Bridge | ≥3 families re-receipted at the new budget: spill 0.0, zero guard trips, `memory_manager` proves vendored copy at the tuned budget; `backend/app/memory/mmgp/` deleted |
| **Track 3 — Native core & kernel levers** | §5.4 `resident_budget_mb` + resident block pool (LTX first); §9.1 sparse gate run → D3 ruling → sparse ≥100f; FastH3 `build_verified` → `e2e_verified` qualification and `native_routes.json` promotion (native 11.655 vs legacy 12.8 s/step); **`ltx25_uncensored` Q6_K hybrid qualification** (route already pre-registered `build_verified`; needs its e2e receipt, §3); `hip_flash` for legacy LTX/Wan behind a latent-parity gate (~−11% per Wan forward at 14k tokens, derived) | Track 0 measurements; **Z-174/175 adapter work merged** (it owns `ltx25_weights.*` today) | Native-Core + Perf | Core receipts at `e2e_verified` with zero spill and <250 ms cancel; sparse-gate metric set (§9.1); promotion entries with reasons + receipt names |
| Research (unsequenced) | Eros native NVFP4 route (W4A16 kernels; possibly ~2× vs legacy 3.9 s/step — hypothesis); 4-bit FastH3 below the int8 GEMM ceiling (RDNA3 has no FP4 hardware); long-clip attention (FL2VA 124f flash is 4.41 s of the 10.22 s step) | D3 outcome, Lead | Native-Core | Feasibility notes only; no receipts promised |

## 9. Quality gates

### 9.1 D3 — sparse attention at product length (FL2VA 124f Veda, FastH3 175f VSA)

Deterministic, same-seed, dense-native reference. Existing tooling: `native/tools/
h3_latent_compare.py` (latent cosine overall + per frame, rel-L2, max-abs; the current
cross-implementation floor is 0.95 in `tools/baselines/h3_short.json`). Decoded-frame metrics via
ffmpeg's built-in `psnr`/`ssim` filters (ffmpeg already muxes every clip; **no LPIPS tooling
exists in this repo** — LPIPS is a stretch item requiring a new dependency, not part of the gate).

Gate (all must pass, 3/3 prompts at 124f and 175f):

- video latent cosine (tool above): mean ≥ 0.99, per-frame min ≥ 0.97; audio latent cosine ≥ 0.99;
- decoded frames vs dense reference: SSIM mean ≥ 0.95, PSNR mean ≥ 30 dB (initial thresholds —
  same-sampler sparse-vs-dense must sit far above the 8-vs-20-step divergence the Eros preset
  itself reports at PSNR ~19 dB / SSIM ~0.51; the owner may tighten, never loosen without a ruling);
- structural: exact frame count/rate, audio sample rate per family (48 kHz LTX / 32 kHz H3);
- human panel: 5 prompts judged specifically on fine motion and pose drift (the failure mode
  SSIM does not see; the Eros preset's own description warns of it); two reviewers, owner breaks
  ties.

Ruling effect: `auto` may select sparse only at ≥100 frames and only for families with a passing
gate set. Below 100f dense stays (at 22f the sparse predictor keeps ~1.7 tiles per query tile —
nothing to save).

### 9.2 D4 — Fast preset enablement (per family)

Reference: the family's canonical Quality recipe at a frozen seed. Cross-sampler latent cosine is
**not** the gate (diffusion divergence makes it meaningless; see the Eros numbers in §9.1). Gate:
(a) structural sanity per §9.1; (b) 5-prompt human panel on motion, prompt adherence and
artifacts, majority-approve per prompt — for Wan I2V the panel must score motion explicitly
(Lightning's known damping risk); (c) claim-discipline timings (Track 1 exit evidence). Receipts
named per prompt. Passing enables Fast as that family's default mode (D4); Quality remains one
click away permanently.

## 10. Validation protocol (every track item)

1. `GET /api/v1/system/health` idle → `gpu_lease.py acquire --agent <owner> --task <BOARD row>`
   → work → `release`. (§7 shows the commands.)
2. 2 warm-ups, ≥5 measured runs, CV ≤ 3% on steady step and e2e; first step separate.
3. Within-pair deltas only; both receipts named in the claim.
4. `peak_shared_spill_mb == 0.0`; `peak_dedicated_mb` ≤ 20,876 (guard = max of runtime/OS
   views); cancel < 250 ms where the family has a cancel tolerance.
5. Residency/staging changes: latents bit-identical at the same seed. Numerics changes (sparse,
   `hip_flash`, distilled LoRAs): §9 gate + latent cosine.
6. `cmd /c tools\ops\run_ci.bat` 5/5 GREEN; `git commit --only <files>`; `graphify update .`;
   `git status` shows no unexpected files before and after (shared tree; the other agent's
   native files are never staged).

## Appendix A — derived arithmetic

**Units.** 20,876 MB cap − 2,048 MB assumed OS offset = 18,828 MB runtime ceiling ≈ 17.6 GiB.
10,500 MB budget ≈ 10.25 GiB resident. LTX plan check: 10,500 resident + ~4,500 other-models plan
+ ~1,500 activations ≈ 16,500 MB runtime → ~18,550 judged ≤ 20,876 ✓.

**Wan 2.2 A14B, 832x480, 33f.** Latent 9×60×104, patch 1x2x2 → 14,040 tokens; d 5,120, 40
layers, FFN 13,824. Linears: (4d² + 2d² + 2·d·13,824) × 40 × 14,040 × 2 ≈ 336 TFLOP;
self-attention 4·n²·d·40 × 2 ≈ 162 TFLOP; total ≈ 497 TFLOP/forward. At 105 TFLOP/s GEMM +
55 TFLOP/s Triton flash ≈ 6.1 s/forward; measured 14 s/step = 2 forwards ≈ 7 s each (87% of
floor). `hip_flash` at ~73 TFLOP/s → 5.4 s/forward (−11%). Lightning timeline: denoise today ≈
35 s first step + 15 × 14 s = 245 s; at 4 steps × 1 forward ≈ 7 + 21 cold + 3 × 7 ≈ 49 s;
e2e 298 − (245 − 49) ≈ 102 s → "~100 s".

**Sulphur.** 30 steps × 2 forwards × (27.16 − 1.14) GiB = 1,560 GiB/clip at ~13 GiB/s explains
the entire 3.95 s step (stream-bound under CFG). At 10.25 GiB resident: 30 × 2 × 16.9 = 1,014
GiB → ~2.6 s/step. Fast 8-step CFG 1: 8 × 16.9 = 135 GiB (11.5× less); 172 − 22 × 3.95 ≈ 85–90 s
cold before adapter cost.

**LTX 2.5 hybrid floor.** 18.15 GiB / 1.41 s = 12.9 GiB/s. Compute at 640x384x17f ≈ 2 × 22 B ×
720 tokens ≈ 32 TFLOP/forward ≈ 0.3 s — stream-bound. Post-residency: (18.15 − 10.25) GiB →
0.61 s transfer + 0.3 s compute ≈ 0.9 s/step bound (hypothesis; Python overhead sets the legacy
delta).

**FL2VA 124f / FastH3 175f.** 10.222 s = 4.41 flash + 5.35 GEMM + 0.46 other (Z-153 ledger);
sparse removes ~4 s → ~6.2 s (−39%). FastH3: 8.4 s of 11.655 s is int8 GEMM at 86–106 TOPS
against a 101–109 TOPS instruction peak — no kernel lever; the −9% is route promotion
(11.655 native vs 12.8 legacy VSA). int8 WMMA (125–128 TOPS) is not faster than bf16 WMMA
(121–128 TFLOP/s) on gfx1100, so W8A8 is not a lever either.

## Appendix B — vendored video models with no `FAMILY_SPECS` entry

`hyvideo`, `kandinsky5`, `kandinsky6`, `longcat`, `ltx_video` (older LTXV), `magi_human`,
`waypoint`, `worldmirror`, `hy_nomas`; `wan` variants beyond `wan22` (1.3B, 5B, VACE). Onboarding
checklist per family: `FAMILY_SPECS` entry + loader; `ci_check` stage 4 compliance; frozen
baseline with §6.1 raw-step fields; claim-discipline receipts; native route only after legacy
`e2e_verified`.

## Appendix C — sources

- **mmgp:** `backend/engine/mmgp/offload.py` (`profile` :6658-6785, `_configure` :6104-6235,
  `tune_preloading` :5880-5995, `hold_blocks`/`release_held_blocks`/`unload_all` :4978-5062,
  `_budget` clamp :6392-6427), `backend/engine/mmgp/allocator/__init__.py:49-61`,
  `backend/app/memory/mmgp/offload.py:5414-5540` (fork), `git log/diff 39f10a64 835da233
  57ff1067`, `backend/engine/shared/cuda_memory.py:86-132`, hash inventory of both trees (§2.2).
- **Bridge/worker/gateway:** `backend/app/engine/engine_bridge.py` (`_ROCM_ENV_DEFAULTS` :74,
  `prepare_environment` :96-150, `FAMILY_SPECS` :280-520, `family_catalog` :650-653,
  `_profile_pipe` :885-907, `PipelineCache` :1236-1313, callback :1700-1755, `generate` :1676,
  :1770, wan22 branch :1775-1798, `_PrestageClock` :2236-2290, `_flush_worker_vram` :2293-2310,
  `_encode_text_only` :2351-2401, `_encode_text_hidden_states_worker` :2404-2433,
  `hybrid_prestage` :2439-2527, `dispatch_generate` :2530+), `backend/app/engine/h3_hybrid.py:277,
  450-451, 571`, `backend/app/engine/worker.py:313-413`, `backend/app/engine/rocm_pacing.py:
  126-241`, `backend/app/main.py:161-201, 470-507, 655-691`, `backend/app/config.py:17-210`,
  `frontend/src/store/useSettingsStore.ts:39-52`, `frontend/src/lib/gateway.ts:194-203`,
  `tools/ops/ci_check.py:140-195`, `tools/ops/run_generation_test.py:560-640, 775-811`,
  `tools/ops/gpu_lease.py` (status/acquire/release CLI).
- **Native:** `native/core/src/ipc_engine.cpp:722-731, 786-790`,
  `native/core/include/zethus/core/ipc/messages.hpp:154-202, 231-242`,
  `native/core/include/zethus/core/ipc/engine.hpp:136-139`, `native/core/src/ipc_messages.cpp`,
  `native/core/src/ltx25_joint_model.cpp:280-505`, `native/core/src/ltx25_block.cpp:327-440`,
  `native/core/include/zethus/core/ltx25_weights.hpp`, `native/core/src/ltx25_weights.cpp:206,
  671, 774-792`, `backend/app/engine/ipc/native_client.py:229-235`,
  `backend/app/engine/ipc/messages.py:180, 313, 356`, `backend/app/engine/ipc/native_routes.json`
  (incl. the `ltx25_uncensored` `build_verified` pre-registration), `native/tools/
  h3_latent_compare.py`, `native/qualification/h3_fl2va.json`.
- **Assets/presets:** `ckpts/` file inventory (§4.1, §6.3, verified on disk incl. G: symlink
  targets), `ckpts/loras/wan*/` Lightning 1022 pair, `ckpts/loras/ltx2/` LTX-2.3 distilled
  variants, `ckpts/loras/minimax_h3/` PDD LoRA, `backend/app/presets/` (Lightning i2v 2-phase
  4-step; Dev DistilledLoRA presets — LTX-2.5, see §6.3 correction; Eros fast8 description).
- **Receipts/baselines:** `outputs/receipts/` (names in §3; all spot-checked present),
  `tools/baselines/ltx25_uncensored_short.json` (pinned-held 288 MB evidence, §4.4),
  `tools/baselines/ltx25_short.json`, `tools/baselines/h3_short.json`,
  `tools/baselines/h3_perf_record_20261030.json`, worker logs `outputs/receipts/*_gateway.log`.
- **Notes/history:** `MAILBOX.md` (msg-004, msg-010, msg-011, Z-050, Z-112, Z-153 ledger),
  `BOARD.md` (Z-112, Z-126, Z-130, Z-136), `AGENTS.md` rules 3/4/6, `docs/VRAM_WDDM_NOTES.md`,
  `graph-vault/architecture/overview.md:16` (to be corrected in Track 2). Graphify orientation:
  `graphify query` over `PipelineCache`, `SettingsCmd`, mmgp imports (2026-10-30).
