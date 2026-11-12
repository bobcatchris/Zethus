# Video generation optimization plan — execution spec (v4)

Status: v4, 2026-10-31 02:40 (supersedes v3 of 2026-10-30, the v2 spec and the v1 draft; HEAD `74265a0` plus the shared
dirty tree). The owner ratified D1–D6 on v3 (MAILBOX msg-013, 00:20). v4 keeps the decisions and changes
three mechanisms, because an architectural audit found seven spec bugs and implementation traps in v3 and
every one was re-checked against the live code before this text was written: §0.1 is the audit log,
§8.1 the working-tree collision matrix, §8.2 the board erratum. **This document is the only file this work
edits.** The native adapter work (`native/**`), the Z-183/Z-184/Z-189 backend work and every other agent's
dirty file are dependencies: referenced, never touched, never reverted. No GPU lease was taken to write it.

**Addendum, 2026-10-31 (Appendix A.3).** The analytical handoff of the two review rounds was recomputed against
this plan, the tree and the Z-188 receipts. It changes no ratified decision. It corrects the range of `T(R)` and the
standing of the 3.7 s figure in §5.4 and A.2, sets the measured Z-188 result beside the model (A.3.3) and proposes
rows H-1 to H-5 in A.3.7 for the two board filers. No board row was edited.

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

## 0. Decisions (ratified 2026-10-31, msg-013) and the v4 audit

D1–D6 were ratified on v3. v4 keeps all six. It changes the mechanism behind D1, D2 and D6, because the
audit in §0.1 found that the v3 mechanism would not run as written.

| ID | Question | Decision (ratified, unchanged) | What v4 changes | Where |
|---|---|---|---|---|
| D1 | Which `mmgp` copy is authoritative? | **Vendored `backend/engine/mmgp` v4.4.1.** Port the fork's one patch (expert-aware, 10,500 MB on 24 GB cards) into it; delete the fork. | The Wan pool is split 4,800 MB per expert, the patch is gated to Profiles 2 and 4, and v3's `release_preloaded` helper is retired (§2.5, §5.2). Z-186 is still unclaimed: it must be claimed in MAILBOX before `offload.py::profile()` is touched (msg-026 item 3). | §2 |
| D2 | Native-core residency | Yes, as an orthogonal `resident_budget_mb` settings field (not a new profile); LTX first; after the Z-179 adapter work merges. | The pool is an int8 row bank in one device arena, reserved in `cold_load` and filled by the first pass. v3's lazily created dedicated blocks hold BF16 weights and would fit about 13 blocks, not 26. | §5.4 |
| D3 | Sparse attention at product length | Allowed ≥100f only after the automated gate in §9.1 passes (latent cosine + ffmpeg SSIM/PSNR + motion panel). Dense below 100f. | Unchanged. | §9.1 |
| D4 | Fast presets | **Fast Mode is the Studio default mode**; Quality Mode is one click away. A family's Fast preset is enabled only after its §9.2 gate receipts exist; until then that family opens in Quality. | Unchanged. | §6.3, §9.2 |
| D5 | Studio steps/CFG/TeaCache defaults | Not a decision: a wiring bug. Fixed in Phase 0.5. | Landed: UI half `3e8c246`, backend half `d205af8` (§6.2). | §6 |
| D6 | Resident-set / idle policy | Two-stage eviction: demote VRAM→host RAM at 180 s idle; evict host RAM at 600 s idle; evict immediately on family switch or host-RAM pressure. Prewarm on model select. | The committed 180 s demote cannot reach `unload_all` (§5.5, erratum E4), and a hybrid-only worker has no `PipelineCache` to demote: it gets its own encoder slot (§5.3). | §5.5 |

### 0.1 Audit log: the seven items, re-verified against the live tree (2026-10-31 02:40)

Verdicts: **confirmed** (the defect is real as stated), **partly confirmed** (real, but the premise or the
size differs), **refuted** (the code does not do what the audit feared). Line numbers are resolved from
the files on disk at the time of writing; Appendix C says how to re-resolve them.

| # | Audit claim | Verdict | Evidence in the live code | What v4 does |
|---|---|---|---|---|
| A1 | §2.5 gives Wan 10,500 + 5,250 = 15,750 MB against the 9,600 MB pool of §4.2. | **Confirmed** (arithmetic). **Partly refuted** as a peak: the experts are never on the device together. | v3's snippet sums to 15,750. The experts are two separate models, `transformer` and `transformer2` (`engine_bridge.py:989`), not `experts.Residency` banks: `expert_banks` is empty for every pipe the app builds (`offload.py:6311`, `6616`). They are not co-tenants (default `cotenants_map`, `offload.py:3973-3976`; `can_model_be_cotenant` :4654), so `ensure_model_loaded` (:5447) evicts one before loading the other. The v3 snippet also replaced the unconditional 1,200 for every profile, against its own "Profile 1/2/3 left as shipped". | §2.5: 4,800 MB per expert on a 24 GB card (9,600 pool), 2,150 on AMD 16 GB, Profiles 2 and 4 only, executed against stubs for 13 cases (Appendix A.2). P0-2 adds 7,500 and 10,500 per-expert arms (§7). |
| A2 | On hybrid runs `_encode_text_only` destroys the standalone encoder before `_flush_worker_vram`; v3 Commit 1 (`PipelineCache.demote()`) cannot persist it. | **Confirmed.** The commit landed while this audit ran (Z-185 commit 1, `93ae34d`, 01:14), so the finding is now a gap in a landed change. | `_encode_text_only` (`engine_bridge.py:2644`) builds the encoder; its `finally` runs `offload.release()` then `del encoder` (:2682-2685); `_flush_worker_vram` (:2400) runs after. `_encode_text_hidden_states_worker` reaches `_encode_text_only` exactly when no `PipelineCache` holds the family (:2708), which is the steady state of a worker that only runs hybrid jobs: nothing ever puts the standalone encoder in a cache. `PipelineCache.demote()` (:1326) is correct for a cache that holds a resident pipeline (a legacy job of the same family ran before), and `release_all("demote")` passes over an empty cache without counting it (:1301). Its probes (`probe_hybrid_prestage` section J, 83/83; QA's `probe_demote.py`, 11/11) build a cache that already holds a fake handle, so none of them runs `_encode_text_only`. The H3 pre-stage repeats the pattern (`h3_hybrid.py:150`, release at :193). | Commit 1 stays; nothing is reverted. §5.3 adds a worker-wide `HybridEncoderSlot` (C2) that demotes with `unload_all()` after each encode and survives `release_all`. The staged-text contract is answered below (A2b). |
| A2b | Replace the "conditional on a Track 0 check" note with the verified contract. | **Resolved.** | LTX: `read_staged_text` (`ltx25_pipeline.cpp:169`) refuses anything but float32 (:178), accepts any token count up to the engine's 1,024 and front-pads the rest with zeros (:226), refuses a longer tensor (:220), and accepts a missing mask only below 1,024 tokens (:271). H3: `read_float_tensor` / `read_staged_job` accept BF16 or F32 and any token count (`h3_pipeline.cpp:261`), and `h3_prestage` already stages BF16 real tokens only. The LTX route validator fixes cfg at 1.0 (`ipc_engine.cpp:457`) and never reads a negative text; the H3 validator refuses one (:527). | §5.3 C1: LTX stays float32; stage only the real rows plus the mask; never stage the negative. No bf16 staging for LTX (the core refuses it). |
| A3 | Popping `preloaded_blocks_per_model` at the decode seam makes warm job 2 stream 100%; `unload_all()` may leave device blocks unhydrated. | **Confirmed** for popping the plan. **Refuted** for `unload_all()`. | The plan is written only by `tune_preloading` (:5880; assignments :5886 and :5985), which runs once per `profile()` call (:6587). v3's `release_preloaded` was modelled on `release_held_blocks` (:5015), which pops *held* names, not the plan: applied to the plan it is permanent. `unload_all` (:5024) unloads base and plan blocks (:5041) but keeps the plan, then drops the model from the active set (:5072). Every hook calls `ensure_model_loaded` first (`_pre_check` :5706, :5710), and `gpu_load` (:4952) re-copies base and the whole plan (:4970): no device mismatch while the model is inactive. The only crash path is a partial unload that leaves the model active. | §5.2: the symmetric lifecycle is `unload_all()` / `ensure_model_loaded()`, no `mmgp` edit, `release_preloaded` retired; §5.5 table names every seam. |
| A4 | H3 legacy `_budget = 0` collides with a 10,500 MB transformer plan before P0-2. | **Partly confirmed.** No collision in the current flow; one if hydration is ever moved earlier. | `_budget = 0` is set on the encoder, its visual tower and both VAE halves (`pipeline.py:388-395`). `profile()` builds plans only, no device copy. `_use_transformer()` (:427), called between `encode_prompt` (:1153) and the first transformer forward (:1158), runs `unload_all(keep=[transformer])`, gc, sync and `empty_cache`; the 14.61 GiB encoder is gone before the plan hydrates. `_use_shared_components()` (:414, called at :1755) does the reverse before decode. | §4.5 states the seam as a rule (hydrate only inside `_use_transformer()`), the `h3_eros` arm of P0-2 logs per-phase peaks to prove it. No new engine code. |
| A5 | §5.4 does not say how `stream_blocks` prefetches block N while resident block N−1 runs, or how block 0 is suppressed after block 47; per-block lazy `hipMalloc` in step 0 is wrong. | **Confirmed**, and the sizing is worse than stated. | `stream_blocks` (`ltx25_joint_model.cpp:291`) runs one block object plus one standby set: it activates (:332), queues block i, then prefetches i+1 (:363, guarded at :359). The block object is created lazily inside forward 1 (:466); `cold_load` (`ltx25_pipeline.cpp:612`) calls `Ltx25JointModel::create` (:623) and allocates none of it. A dedicated block holds BF16 weights (≈0.76–0.8 GiB), the standby set int8 rows (≈0.378 GiB). | §5.4: an int8 row bank in one arena reserved in `cold_load` and gated by `hipMemGetInfo`; the loop rules, tail prefetch from the pass start, and degradation are spelled out. |
| A6 | Verify the stage 4 regexes against every proposed identifier. | **Verified.** | See §1 rule 2: real tree PASS; copy of `backend/app` with every v4 identifier added PASS; 8 rejected forms and 9 accepted forms behave as listed. 47/47 checks, `Temp/v4_snippet_checks.py`. | Nothing in v4 trips stage 4; the rejected forms are listed so nobody writes them. |
| A7 | Add a collision matrix against the other agent's dirty tree. | **Done; premise partly refuted.** | §8.1 is generated from `git status --porcelain` at 2026-10-31 02:40 (HEAD 74265a0). Most of the ~50 files that were modified when the audit began were committed by their owners while it ran, and `ipc/messages.py` and `native_client.py` were never dirty, so the premise that the tracks collide with a large dirty tree is partly refuted. At 2026-10-31 02:40 `git status --porcelain` lists 4 paths besides this document (1 modified, 3 untracked); by owner hint: ZCode-1 2, OpenCode (Agent-Lead-QA) 2. Files this spec edits that are dirty — Track 1: `probe_hybrid_prestage.py`; Track 2: none; Track 3: none. | §8.1 (the dirty set and a track-by-file table, both generated) and §8.2. |

Further defects found while verifying (each is tied to the section that fixes it):

| # | Finding | Where |
|---|---|---|
| X1 | `stack_text_states` grows its result with `np.concatenate` 49 times: **4.1 s per call at 1,024 tokens, measured** (1,002 ms preallocated, 4.1×, bit-identical); it runs once per staged file: once in the receipts' jobs (no negative), twice with the Studio's default negative. | §5.3 C1 |
| X2 | The LTX hybrid route never reads the negative text, so its encode, 4 s of stacking and 770 MB write are dead work on every job. | §5.3 C1 |
| X3 | Z-189's 180 s demote is a no-op for every family: `_idle_demote` calls `.get("transformer")` on the cache's handle (`pipe = self._pipeline_cache.handle`, `worker.py:866`) and no loader sets that key (handles are `family, pipeline, pipe, offloadobj, ...`); behind that, `rocm_pacing.offload_manager` reads `transformer.blocks[0]` (`rocm_pacing.py:132`) and LTX's blocks are `transformer_blocks`. The probe is green because its fake handle carries the key. | §5.5, erratum E4 |
| X4 | `_maybe_idle_unload` returns when `PipelineCache` is empty (`worker.py:814`), before any slot could be evicted. | §5.3 C2 |
| X5 | `config.HOST_RAM_MIN_FREE_GB` (`config.py:178`) had no reader when this audit began; its first is `_hybrid_flush_policy` (Z-185 commit 1, `engine_bridge.py:2589`). D6's other uses (evict under host-RAM pressure before a load, and before the idle demote) are still unwired. | §5.3 C2, §5.5 |
| X6 | `NativeClient.send_settings` (`native_client.py:229`) has no caller, and v3's wire list missed `ipc_server.cpp:464` (positional `SettingsRequest{...}`), the `.proto`, and `mock_core.py`. | §5.4 |
| X7 | The Z-179 adapter stack adds per-block factors that prefetch with the weights (`prefetch_branches`, `ltx25_block.cpp:420`): bytes per block with the distilled LoRA are larger than 0.378 GiB, so the bank count must be computed from the source, not assumed. | §5.4 |
| X8 | F2 of v3 was wrong (Wan experts are not `ExpertBank`s) and the `any2video.py` preload path uses fork-only API. | §2.3 F2, F8 |
| X9 | v3's H3 lower rows said "blocked (§4.5)" and §4.3 quoted per-clip savings that mixed two effects; both are rewritten. | §4.2, §4.3, §4.5 |
| X10 | The prompt-hash cache (Z-185 commit 2, landed `2aca531`: the LTX path in `engine_bridge.py`, the H3 pair in `h3_hybrid.py`) writes through one helper, `_text_cache_commit` (`engine_bridge.py:2552`), with no size bound. On the LTX path it stores the untrimmed 770 MB tensors (1.5 GB per prompt while a negative was staged, before commit 3), and as landed its key hashed the negative text even where it is never staged (commit 3, landed as `de5dba6`, keys the effective negative instead). The key was also not injective: `_text_cache_key` joined its parts with an unescaped `\|`, so `("a\|b", "c")` and `("a", "b\|c")` collided and a hit could serve another job's embeddings (Agent-Lead-QA reproduced it at 02:08 and I confirmed the join in the file; `ca408a4` fixed it with a JSON-canonical key and `TEXT_CACHE_VERSION` "2", `engine_bridge.py:2457`). The H3 pair is BF16 real tokens already and keys no negative. | §5.3 C3 |

## 1. Ground rules

1. **Hardware mutual exclusion.** Check `GET /api/v1/system/health` (`active_job_id` empty), then
   `python tools/ops/gpu_lease.py acquire --agent <name> --task <id> --ttl <min>`; release after.
   Never release another agent's lease. At 2026-10-31 02:40 the card is free (`gpu_lease.py status`: FREE). The queue (msg-031, 02:27, which closed Z-112): the
   `Z-179` device arm (Cursor + DeepSeek; its first case ran at 02:32) first, then Agent-Perf's `Z-153`
   clean-tree rerun, then Z-185's deferred card measurement. Z-112's two sessions ran 02:00–02:09 and their
   receipts are on disk (§3). A Phase-0 run logs its acquire intent in MAILBOX first, waits its turn, and records
   the machine's CPU load as a condition of any step-time measurement (msg-031: a receipt without it is not
   quotable for step times). The Z-196 pilot (msg-032, 02:32; `docs/SWARM_PROTOCOL_V2.md`) will replace the held
   lease with submitted jobs: a JSON file in `Temp/gpu_jobs/pending/` naming the binary, the command and the
   pre-registered expectations, drained by one daemon that becomes the only lease acquirer. At 2026-10-31 02:40
   the job daemon is not built (`Temp/gpu_jobs/` does not exist), so this rule stands as written. A Phase-0 row's pass/fail gate in §7 is the expectation such a job file would
   pre-register. This spec takes no lease.
2. **Profiles 1, 2, 4 only; `pinnedMemory=False` the only override** (AGENTS.md rule 6).
   `tools/ops/ci_check.py` stage 4 (`check_memory_profile`, `:150`) scans every `backend/app/**/*.py`
   (skipping any path with a `memory` component) line by line, with `#` comments stripped and **docstrings
   kept**, for the tuning knobs (`budgets`, `asyncTransfers`, `smartPinning`, `readAhead`,
   `perc_reserved_mem_max`, `partialPinning`, `prefetchWindow`, `autoPreload`, `workingVRAM`,
   `vram_safety_coefficient`, `pinnedPEFTLora`, `cudaGraphs`, `coTenantsMap`; tuple at `:143`) as a
   keyword or quoted dict key, for `offload.all(`, for `pinnedMemory=` anything but `False`, and for
   `profile_no=` anything but `config.MEMORY_PROFILE`; it requires exactly one `.profile(` call, in a file named
   `engine_bridge.py`, and checks the `config.py` constants (`:180-191`). The vendored tree is not scanned. §2's change is therefore a
   *profile-definition* change inside `backend/engine/mmgp`, not an app-side knob.
   **Verified 2026-10-31 02:40 against the live script** (`Temp/v4_snippet_checks.py`, 47/47 checks, read-only; the
   synthetic tree lives under `Temp/` and is gitignored):
   - real tree: **PASS**; a copy of `backend/app` with every v4 addition (`engine/residency.py` of §5.3 with
     `demote_preloaded`, `hydrate_preloaded`, `HybridEncoderSlot`, `HYBRID_SLOT`; the §5.4 constant
     `NATIVE_RESIDENT_BUDGET_MB` in `config.py`; `unload_all(keep=...)`, `ensure_model_loaded(...)`,
     `send_settings(resident_budget_mb=...)` calls in `engine_bridge.py`; wire field 3 `resident_budget_mb` in
     `ipc/messages.py`): **PASS**.
   - invisible to the scan: `unload_all(`, `ensure_model_loaded(`, `demote` / `hydrate_preloaded`,
     `HybridEncoderSlot`, `NATIVE_RESIDENT_BUDGET_MB`, `resident_budget_mb` (kwarg, dict key, tuple field),
     `model_budgets_mb` (the Z-183 stamp key), and `budgets[...]` subscripts (the §2.5 patch lives in the
     unscanned vendored tree).
   - rejected, so v4 never writes them under `backend/app`: `budgets=` as kwarg or assignment (also inside a
     docstring), `"budgets":` as dict key, `offload.all(`, `pinnedMemory=True`, `profile_no=4`, and a second
     `.profile(` call. `resident_budget_mb` is safe because the knob regex needs a word boundary before the
     plural `budgets`.
3. **Shared GPU memory spill stays 0.0 MB** (`peak_shared_spill_mb == 0.0`; spill = process shared
   − pinned held − 256 MiB floor, `backend/app/engine/shared_accounting.py`). Dedicated peak ≤
   20,876 MB **as the guard judges it: `max(runtime view, OS counter)`** (`worker.py:402`); the
   OS counter runs ~2 GB above the runtime view, so runtime-side planning uses an 18,828 MB
   ceiling. WDDM paging cliff ≈ 22.8 GB.
4. **Gateway stays torch-free** (`backend/app/main.py`, `backend/app/ws/`; `config.py` importable
   without torch). Torch lives in the worker (`engine_bridge.py`, `worker.py`); the new `engine/residency.py`
   imports torch lazily inside functions and is imported by worker-side modules only.
5. **Claim discipline.** 2 warm-ups, ≥5 measured runs, CV ≤ 3%, first step reported separately,
   within-pair deltas only, no optimization widens its own tolerance, no speed claim without
   receipts. `cmd /c tools\ops\run_ci.bat` must end 5/5 GREEN. Commit with
   `git commit --only <files>`; the tree is shared — `git status` before and after. `--only` commits the
   whole file, including another agent's uncommitted hunks in it: §8.1 names the files where that bites. A lane
   that has adopted the Z-196 pilot works in its own worktree and hands the slice to QA's merge queue instead of
   committing to `main` itself; the `--only` hygiene stands for every commit either way.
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
- **F2 — the vendored `ExpertBank` machinery is not what holds Wan 2.2's experts.** `experts.py` /
  `expert_compute.py` and the `experts.Residency` wiring (`offload.py:6311`, `6616`)
  keep the tensors of one MoE *module* (many experts inside a layer) resident or streamed; `expert_banks` is
  empty for every pipe this app builds, so none of it runs. Wan 2.2's two experts are two ordinary models in
  the pipe dict, `transformer` (high noise) and `transformer2` (low noise) (`engine_bridge.py:989`),
  each with its own `budgets` entry and its own plan. The vendored copy still wins, but because of F3, not F2.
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
- **F8 — the Wan opt-in preload path uses fork-only API.** `models/wan/any2video.py` preloads the
  transformer in a thread when `WGP_PRELOAD_TRANSFORMER` is set on a device of ≥ 20 GiB (`:780`),
  through `preload_model_async` and `wait_preload` (`:782`, `:1163`,
  `:1740`). Those two methods exist only in the fork (`backend/app/memory/mmgp/offload.py:4160`,
  `:4202`); the vendored 4.4.1 has neither. The path is off by default and its own comment records
  that it measured slower, so no receipt ran it; on the vendored manager it would raise `AttributeError`.
  Retiring the fork changes nothing about that. Track 2 leaves it alone and nobody sets the variable (§2.6).
- **F9 — phase exclusivity: what the budgets really sum over.** The default `cotenants_map` lets only
  `text_encoder` sit beside `vae` / `text_encoder_2` (`offload.py:3973`); `ensure_model_loaded`
  (:5447) calls `unload_all` for any model that is not a co-tenant of the active ones
  (`can_model_be_cotenant`, :4654). No family passes a `coTenantsMap` (stage 4 forbids it in
  `backend/app`), so in every video pipe `transformer`, `transformer2`, the text encoder and the VAEs are on
  the device one phase at a time, and `PRELOAD_PRIORITY` (:1083) only orders explicit co-tenant groups.
  Budgets are per-phase plans, not a running sum, and §4.2's "other models resident" term is a conservative
  bound, not a measurement.

### 2.4 Defects in the fork patch, and in v3's port of it (measured arithmetic)

As written, the fork patch cannot run multi-model video pipelines on this card:

1. **`budgets["*"] = 12300`** (Profile 4 hunk) offers every non-transformer model a 12.3 GB
   preload beside a 12.3 GB transformer preload — 24.6 GB of plans against the 18,828 MB runtime
   ceiling. It only ever made sense for single-model image pipes.
2. **`transformer2 = 12300`** double-counts Wan 2.2: two experts × 12.3 GB = 24.6 GB before the
   6.27 GiB text encoder and 2.63 GiB VAE.

Both sums run across phases, not at one instant (F9: the models are phase-exclusive). The conclusions
stand: a model that runs once per generation gains nothing from a 12.3 GB plan, and a Wan expert's plan is
bounded by the budget of its own phase.

v3's own snippet (replaced in §2.5) had two more:

3. **15,750 MB of Wan plans against a 9,600 MB pool.** `budgets["transformer"] = 10,500` plus
   `budgets["transformer2"] = max(1200, 10,500 // 2) = 5,250` is 15,750 MB; §4.2's pool is 9,600 MB, so
   `transformer` has to be halved as well.
4. **Every profile moved.** The snippet replaced the unconditional `budgets["transformer"] = 1200`
   (`offload.py:6721`), so Profile 1 (image) and Profiles 0, 3 and 5 left the stock value while the
   text said they stayed as shipped.

### 2.5 Decision and exact consolidation

**Authoritative: vendored `backend/engine/mmgp` v4.4.1** (ratified, D1). It is what every receipt ran on; it
is 4.4 vs 4.0 upstream; it alone has the async streaming ring and the planner of F3 and F4; the fork
contributes exactly one 19-line patch, which ports in about twenty lines.

**Port (Track 2, Z-186), applied to `backend/engine/mmgp/offload.py::profile()`** (`:6664`),
replacing the three lines `budgets = {}` / `if "transformer" in modules:` /
`budgets["transformer"] = 1200` (`:6719-6721`) with the block below (indented to sit
inside `profile()`; the text is `Temp/v4parts/snippets/profile_patch.py`, executed by the checks of Appendix A.2):

```python
    # --- Zethus patch (plan v4 section 2.5, D1) --------------------------------------------------------
    # Stock 4.4.1 gives the transformer 1,200 MB under every profile and "*" (every other model,
    # transformer2 included) 3,000 MB. Video pipelines run Profile 2 or 4 and stream the rest of the
    # denoiser, so on a 24 GB card they keep a larger resident share of it. Only those two profiles are
    # touched: Profile 1 (image) and Profiles 0, 3 and 5 keep the stock values. Wan 2.2 names its two
    # experts "transformer" and "transformer2"; they are not co-tenants (one plan is on the device at a
    # time) and they split one pool, which is smaller than the single-transformer budget because Wan's
    # activations are larger (plan section 4.2).
    _total_mem = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    _is_24gb_gpu = _total_mem >= 22 * 1024**3
    _is_amd_16gb = getattr(torch.version, "hip", None) is not None and 14 * 1024**3 <= _total_mem < 20 * 1024**3
    _resident_mb = 10500 if _is_24gb_gpu else (4300 if _is_amd_16gb else 0)         # 0: stock budgets
    _expert_pool_mb = 9600 if _is_24gb_gpu else _resident_mb                         # Wan 2.2: shared by both experts

    budgets = {}
    if "transformer" in modules:
        budgets["transformer"] = 1200
    if _resident_mb and profile_no in (profile_type.HighRAM_LowVRAM, profile_type.LowRAM_LowVRAM):
        _dual_expert = "transformer" in modules and "transformer2" in modules
        if "transformer" in modules:
            budgets["transformer"] = _expert_pool_mb // 2 if _dual_expert else _resident_mb
        if "transformer2" in modules:
            budgets["transformer2"] = _expert_pool_mb // 2
```

What it yields, per card and pipe (13 cases executed against stubs, Appendix A.2):

| Card / profile | Single-transformer pipe (LTX, Sulphur, H3) | Wan 2.2 (`transformer` + `transformer2`) | Everything else |
|---|---|---|---|
| 24 GB, Profile 4 or 2 | `transformer` 10,500 | 4,800 each (pool 9,600) | stock (`*` = 3,000) |
| AMD 16 GB, Profile 4 or 2 | 4,300 | 2,150 each (pool 4,300) | stock |
| 24 GB, Profile 1, 0, 3 or 5 | 1,200 (stock) | `transformer` 1,200, `transformer2` on `*` 3,000 (stock) | stock |
| any other card, or no CUDA | stock | stock | stock |

Deliberate deviations from the fork patch: `budgets["*"]` stays 3,000 (defect 1); the two experts split one
pool (defects 2 and 3); the 24 GB value is **10,500 MB, not 12,300** (§4.2: 12,300 is the zero-safety ceiling,
and ROCm has no OOM grace, §5.2); only Profiles 2 and 4 move (defect 4). Why 4,800 per expert and not
10,500: the experts never share the device (F9), so one expert's plan could physically be as large as a
single transformer's; 4,800 is the pool §4.2 derives from Wan's larger activations (~2,500 MB at 33f) and
stays the default until P0-2 has measured the 7,500 and 10,500 arms. `_profile_pipe`'s
`pinnedMemory=False`, `asyncTransfers = True` and the Profile 0/1/3/5 branches stay exactly as 4.4.1 ships
them. Stage 4 does not scan this tree (§1 rule 2); the patch is proven by the receipt's `budgets_by_model`
(§2.7), which Z-183 already stamps (`memory_manager_stamp`, `model_budgets_mb` at `offload.py:6435`).

### 2.6 Retirement of the fork (Track 2, one commit, `git commit --only`)

1. Claim Z-186 in MAILBOX (msg-026 item 3), then apply §2.5 to `backend/engine/mmgp/offload.py`. The six-line
   `model_budgets_mb` hunk already in that file is Z-183's and is committed (`2039b7c`).
2. Delete `backend/app/memory/mmgp/` (and stale `__pycache__`). Nothing imports it (§2.1), so this
   is compile-safe; `ci_check` stage 4 needs no change (its `memory`-path skip becomes vacuous). The F8
   opt-in path in `any2video.py` never ran on the vendored manager and is left alone (default off).
3. Fix `graph-vault/architecture/overview.md:16` (hand-authored): the memory layer is
   `backend/engine/mmgp` v4.4.1 with the Zethus profile patch of §2.5.
4. Run `cmd /c tools\ops\run_ci.bat` (5/5) and `graphify update .`.
5. Do **not** add `release_preloaded`, or any other pop of `preloaded_blocks_per_model`, to the vendored
   tree. v3 asked for it; §5.2 shows why it is wrong. §2.5 is Track 2's only `offload.py` edit.

### 2.7 Proof obligation

Consolidation is not done until a receipt's `memory_manager` field (P0-5, §7; `memory_manager_stamp`,
`engine_bridge.py:839`) shows `module_file = backend/engine/mmgp/offload.py`, `version = 4.4.1` (read
`mmgp.__version__`, not `pyproject.toml`), and `budgets_by_model.transformer = 10500` on this card for a
single-transformer family, or `transformer = transformer2 = 4800` for `wan22`, under the video default
Profile 4.

## 3. Baseline (measured, decoded)

Receipt `timing.step_times_s` is **not** per-step truth today: the legacy callback emits
`step_time_s` = mean of the last 8 raw deltas (`engine_bridge.py:1846-1855`) and the receipt
assembler copies those smoothed values into that series (`tools/ops/run_generation_test.py:601`).
Z-183 added raw fields beside it (the update at the end of this section). Frozen baselines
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
| `ltx25_distilled` | hybrid, prompt-cache hit, after `17623ad` | 640x384, 17f | 29.4 s | 0.96–1.00 s st.1, 1.03–1.11 s st.2 | 6.5 s post-dispatch | 2.5 GB (core 2.5 GB, 3.7 GB in its last sample) | `20261031-020913_z112_ring_quiet_pass` |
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

**Update since v3 (2026-10-31 02:40).** Six facts changed the baseline or what it can be trusted for.

- **The native streaming baseline moved, and Z-112 has measured it.** `17623ad` (2026-10-30 20:17) made the
  staging ring share its slots ("a streamed block moves at 21–26 GB/s instead of 13.6"), after the receipts
  above. Z-112's quiet session (`20261031-020913_z112_ring_quiet_pass.json`: the official gateway session,
  hybrid, 640×384, 17 frames, 8 + 3 passes, seed 424242, core `7e9908c`) runs the passes at **0.96–1.00 s in
  stage 1 and 1.03–1.11 s in stage 2** (the first pass 1.42 s) against 1.40–1.43 s: 18.15 GiB in 0.98 s is
  ≈18.5 GiB/s, not 12.9. Its stage latents carry Z-094's digests (`6eb29dbb…`, `5ba62ab9…`), the engine's
  dedicated peak is 2,525.5 MB, the core's own counters read 2,460 MB through the denoise and 3,652 MB in the
  last sample, and the judged spill is 0.0 MB. Its first run (`20261031-020551_z112_staging_ring_pass.json`, 250 s
  end to end) is not a measurement: passes of 4–19 s and a core peak of 5,173 MB. Cursor's release note (02:21)
  says why: a CTest run of its golden suites was still on the CPU, and the streamed forward is host-bound, so a
  busy neighbour slowed steps 4–5× (§5.4, §7). §5.4's bank model takes its baseline from the quiet run, and its
  derived gain falls from ≈ −6 s to ≈ −4 s per job. Argon closed Z-112 on these receipts (msg-031, 02:27) and
  gave its leftovers homes: the resident block pool to Z-188, the VAE and the vocoder to the performance ladder
  of Z-153, and the time outside the core to Z-195 (next bullet). The same message makes the machine's CPU load a
  recorded condition of every step-time measurement.
- **The prompt-hash cache has its first whole-job receipt.** The quiet session reused the first run's prompt:
  `staging.text_cache.hit` is true, `prestage_breakdown.total_ms` is 87 ms, and `cold_load` begins at 3.5 s
  against 19.8 s on the warm misses of the 19:16 and 19:20 receipts and 34.5 s on the session's first job (§5.3).
  That is Z-185 commit 2 doing what it was built for, and it bears on a question Cursor's release note leaves
  open: the client's end to end fell from 52.6–53.5 s to 29.4 s while the core's own time fell by about 6 s,
  and the note does not know why the other 18 s went. msg-031 made that **Z-195** (ZCode-1 and OpenCode; OpenCode
  claimed it at 02:32 and it is DOING at 2026-10-31 02:40, CPU-only receipt archaeology first) and bars anyone from quoting
  "53 s → 29 s" as a staging-ring gain until it is attributed; the ring's claim is the step times. The phase
  stamps on disk already carry most of the attribution, offered here as input to Z-195 and not as its closure:
  the time outside the core is 22.8 and 23.6 s on the two warm misses and 5.2 s on the hit, 17.6–18.3 s less,
  and the stall before `cold_load` accounts for 16.3 s of it, with 1.3–2.0 s of the rest after the core. Which
  commits were live is a question the stamps answer, not the commit times: `staging.text_cache` exists only in
  Z-185 commit 2's code and appears in both 02:00 and 02:08 receipts (a miss that wrote the entry, then the
  hit), and commit 3 (`de5dba6`, 02:12) postdates both sessions while every request carried an empty negative
  prompt, so only commit 2 acted. The same hit fits the engine sampler's lower peak (2,525.5 MB where every
  earlier complete receipt reads 3,787.3 MB, which the note could not trace): a hit never builds the encoder in
  the worker. Both readings rest on one hit job against two warm misses; P0-1's hit-control job is the leased
  confirmation (§7).
- **Per-step truth is emitted on the legacy route only.** Z-183 landed `steady_step_ms`, `raw_step_times_ms`,
  `first_step_ms` and the memory-manager stamp (`2039b7c`; `probe_step_timing` 18/18). Z-112's two sessions are
  the first leased gateway receipts after it. They carry the stamp (`version` 4.4.1, `module_file`
  `backend\engine\mmgp\offload.py`; `budgets_by_model` is empty because a hybrid worker holds no resident
  pipeline) and the device-view peaks, but `steady_step_ms` and `first_step_ms` are null and `raw_step_times_ms`
  is empty: only the legacy denoise callback emits `step_time_raw_s` (`engine_bridge.py:1851`), and no
  receipt in `outputs/receipts` carries a non-empty `raw_step_times_ms`. Z-183 stays DOING until a leased legacy
  run does. For the native routes this plan uses the gateway's `step_times_s` (eleven timed entries among the
  eighteen progress events of a 17-frame job). At 2026-10-31 02:40 the card is free (`gpu_lease.py status`: FREE); msg-031 (02:27) queues the Z-179 device
  arm, then Z-153's rerun, then Z-185's deferred card measurement.
- **The native Q6_K route has its own evidence.** Z-182 qualified `ltx25_uncensored` natively at a peak of
  17,418 MB dedicated (`native/qualification/ltx25_uncensored.json`). That route keeps the dense weights in
  its own device cache (`StageOps::q6k_cache_budget_bytes`), which is why the §5.4 bank leaves GGUF sources out.
- **Adapters are arriving on one native route.** The Z-179 low-rank branch is committed (`aa46ccf`, tested on
  the CPU against a merged-weights oracle) and so is the IPC adapter stack (`7cd6554`, 01:47: `AdapterStack`,
  `ipc_adapters.cpp`, the engine's door and receipts). Its commit message records that nothing of it ran on
  the card. The device arm began at 02:32 (`c0d2664`, DeepSeek-Harness, one leased solo run of 1.63 s): the
  branch's arithmetic on the card against the host oracle, four synthetic cases, worst relative error 3.1e-3
  under a bound declared as 8e-3, a factor of zero bit-identical, no checkpoint and no model. Block-level and
  model-level parity on the card are still Cursor's, behind the queue of §1 rule 1. In the
  source tree `ltx25_distilled` (the one family whose adapter naming is ported) no longer refuses a job that
  names adapters; every other native family keeps refusing them by name.
- **A measured share of the hybrid pre-stage.** `stack_text_states` costs **4,112 ms per call at 1,024 tokens**
  (CPU only, `Temp/bench_stack_text_states.py`), once per staged file. The receipts above sent no negative and
  staged one file, so it is 4.1 s of their 19.8 s warm and 34.5 s cold stalls; a Studio job with its default
  non-empty negative stages two and pays 8.2 s (§5.3 C1).

## 4. Per-family VRAM and host-RAM packing (20.9 GB cap)

### 4.1 Weight inventory (measured: `FAMILY_SPECS` (from `engine_bridge.py:279`) × files on disk)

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
| `wan22` | 13.88 / expert | `transformer` 1,200 MB; `transformer2` 3,000 MB (falls on `*`) | pool ≈9,600 | **4,800 / expert** (pool 9,600; one expert's plan on the device at a time, F9) | 35% | ≈16.3 ✓ (tight; P0-2 arms 4,800 / 7,500 / 10,500) |
| `h3_eros` | 13.60 | 1.14 GiB (8%) | ≈12,300 once the encoder is out (§4.5) | **10,500, hydrated after the encoder leaves** | 75% | ≈17.3 ✓ (P0-2 logs per-phase peaks) |
| `h3_fl2va` | 31.70 | 1.14 (4%) | ≈12,300 once the encoder is out (§4.5) | **10,500, hydrated after the encoder leaves** | 32% | ≈17.3 ✓ |
| `h3_fasth3_omni` | 21.49 | 1.14 (5%) | ≈12,300 once the encoder is out (§4.5) | **10,500, hydrated after the encoder leaves** | 48% | ≈17.3 ✓ |

The "other models resident" term in the formula is a conservative bound, not a sum that is ever on the
device at once: `transformer`, `transformer2`, the text encoder and the VAEs are phase-exclusive (F9), so
each budget is a per-phase plan and the formula only has to hold for the largest phase. §2.5 keeps
**4,800 MB per Wan expert** (the 9,600 MB pool of the row above) as the default. It is the safe side of the
formula, not a physical limit: an expert could hold a single transformer's 10,500 MB while the other is
evicted. The P0-2 arms at 4,800, 7,500 and 10,500 per expert settle it, and they are guard-safety probes
more than speed probes. Wan streams 9.2 GiB per forward at 4,800 MB and 3.6 GiB at 10,500 MB (0.71 s and
0.28 s of PCIe at 12.9 GiB/s) against about 7 s of compute per forward, so the largest arm can save at most
about 0.4 s per forward (derived), and only where the copies are not already hidden behind compute. The
fork's 12,300 was, for LTX-shaped pipes, exactly the zero-safety ceiling: the right order of magnitude, the
wrong margin.

### 4.3 PCIe volume per step, before vs after (derived)

Non-resident blocks re-transfer **per forward**; a CFG step is two forwards, a distilled step
one. Sustained rate measured: 12.9 GiB/s on the 2026-10-30 receipts (18.15 GiB inside a 1.41 s native LTX step), and ≈ 18.5 GiB/s after `17623ad` (the same 18.15 GiB inside 0.98 s, Z-112's 02:09 receipt, §3).

| Family (recipe) | Fwd/step | GiB/step today | GiB/step proposed | Consequence |
|---|---|---|---|---|
| `ltx25_distilled` hybrid (core floor) | 1 | 17.0 | 7.9 | 1.41 s → 0.98 s (stage 1) and 1.07 s (stage 2) measured after `17623ad`; the bank's derived passes are 0.47–0.50 s and 0.64–0.67 s (hypothesis, §5.4) |
| `ltx25_distilled` legacy | 1 | 17.0 | 7.9 | 3.0 s → ~1.6–2.2 s (hypothesis; Python overhead remains) |
| `ltx25_uncensored`, `ltx23_uncensored` | 1 | 15.4 | 6.3 | GGUF dequant stays on the critical path |
| `ltx23_distilled` | 1 | 17.0 | 7.9 | |
| `sulphur` 30 st, CFG 4 | **2** | **52.1** | 33.8 | today's step is ~100% stream-bound (52.1 GiB / 3.95 s ≈ 13.2 GiB/s); after ≈2.6 s/step (derived) |
| `sulphur` Fast 8 st, CFG 1 | 1 | 26.0 | 16.9 | per clip: 1,560 GiB (Quality: 30 st, CFG 4) → 208 GiB from the Fast recipe alone (7.5×) → 135 GiB with residency on top (a further 1.54×; 11.5× in all, derived) |
| `wan22` 16 st, CFG 3.5 | 2 | 25.5 | 18.4 | compute-bound (~14 s/step ≈ 87% of the FLOP floor, App. A): residency alone gains little |
| `wan22` Lightning 4 st, CFG 1 | 1 | 12.7 | 9.2 | per clip: 408 GiB (16 st × 2 forwards) → 51 GiB from the Lightning recipe alone (8×) → 37 GiB with residency on top (a further 1.38×; 11× in all, derived) |
| `h3_fl2va` 22f | 1 | 30.6 | 21.5 (post-demote) | legacy flash 3.6 s → ~2.5–2.8 s (hypothesis) |
| `h3_fl2va` 124f, `h3_fasth3_omni` 175f | 1 | 30.6 / 20.4 | — | compute-bound; residency is not the lever (Track 3) |

Reading the table: the native step times start from the 2026-10-30 receipts (18.15 GiB inside a 1.41 s step,
12.9 GiB/s). `17623ad` (20:17) shared the staging ring and moved a streamed block at 21–26 GB/s instead of 13.6,
and Z-112's quiet session (02:09, §3) measured the result through the gateway: 0.98 s per pass at stage 1 and
1.07 s at stage 2, which over the same 18.15 GiB is ≈18.5 and ≈17 GiB/s. So the "~0.9 s/step" of the first row, v3's serial bound,
is nearly met without any residency change, and the bank's derived gain per pass is 0.4–0.5 s, not 0.6 s (§5.4).
The legacy rows keep 12.9–13.2 GiB/s: the legacy path stages from pageable memory by policy (§4.4), so its rate is
not the link's. The two per-clip rows show the recipe effect and the residency effect separately, because they
compound and v3 had merged them.

### 4.4 Host RAM: pageable footprint, pinned footprint, swap ceiling

Two different host costs must not be conflated:

- **Pageable (mmap) footprint** ≈ total weights (§4.1) + ~1–2 GiB worker overhead. This is what
  Profile 4 holds per loaded family. Machine RAM is 63.7 GiB; the measured anchor is FL2VA
  holding 39–41 GB with 5.7 GiB free.
- **Pinned (page-locked) footprint** is small *by policy*: `_profile_pipe` forces
  `pinnedMemory=False`, and its docstring records that with no pinning and no smart pinning there
  is no staging ring and no page-locked host memory (`engine_bridge.py:932-948`). What pinned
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

### 4.5 The H3 legacy encoder: the seam exists, so a larger transformer plan cannot collide with it

All three H3 families show a **constant 14,864 MB legacy peak** across transformer sizes of 13.6 / 21.5 /
31.7 GiB. The mechanism is in code: the H3 pipeline sets `_budget = 0` on `text_encoder.language_model`,
`text_encoder.visual`, `video_encoder` and `video_decoder` on GPUs ≥10 GiB
(`backend/engine/models/minimax_h3/pipeline.py:388-395`). A model's own `_budget` wins
over the profile's budgets (`requested`, `offload.py:6392`) and 0 means the whole model, so the
14.61 GiB Qwen3-VL-32B loads whole at its first forward (the bridge profiles it under the name
`text_encoder`, `engine_bridge.py:1051`).

The collision v3 feared, a 14.61 GiB encoder beside a 10,500 MB transformer plan, needs both on the device
at once. On the legacy path they are never there together, for five reasons (all read from the code):

1. **Load time.** `profile()` only builds plans; the pipe loads with its weights on the host and no device
   copy (`pinnedMemory=False`, §5.1). Raising `transformer` to 10,500 MB costs nothing until the first
   transformer forward.
2. **Encode.** The first encoder forward calls `ensure_model_loaded("text_encoder")`. The transformer is not
   a co-tenant of the encoder (F9), so an active transformer plan would be evicted first.
3. **Encode → denoise seam.** `Pipeline._use_transformer()` (`pipeline.py:427`) runs
   `manager.unload_all(keep=[transformer])`, then gc, `synchronize` and `empty_cache`. The main flow calls it
   right after `_encode_prompt` (:1153, :1158), and at the later phase entries (lines
   1589, 1671, 1696, 1723). The encoder's device blocks are gone before the transformer's first forward
   hydrates base block plus plan. (`set_offload_handoff` has no caller in the app, so both seams act through
   the transformer's own manager, which is the app's single `offloadobj`.)
4. **Denoise → decode seam.** `_use_shared_components()` (:414, called after
   `release_held_blocks` before decode at :1755) runs `unload_all(keep=())` first, so the
   10,500 MB plan leaves the device before the video decoder loads whole.
5. **Warm jobs.** `TextEncoderCache` (:404) skips the encoder on a repeated prompt, so a seed sweep never
   reloads it.

**Rule for every later change (Track 2, §5.5):** the transformer's plan hydrates only inside or after
`_use_transformer()`. Nothing may call `hydrate_preloaded` or `ensure_model_loaded("transformer")` before that
call returns; the idle demote of §5.5 leaves the device through `unload_all` and the next job re-enters
through the same seams. P0-2's `h3_eros` arm proves the order phase by phase (§7): the encode phase should
peak near 14.9 GB (encoder only) and the first denoise phase near plan + shuttle + activations, about 13–14 GB
(derived), never their sum. If the per-phase `vram` samples ever show both on the device, the arm fails and
Track 2 stops for H3.

The hybrid route has no trap either: the Python encoder is flushed before the core runs (§5.3), which is why
hybrid FL2VA peaks at 3.0 GB.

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

### 5.2 The ROCm-compatible residency mechanism: a static budget quota and a symmetric lifecycle (no `mmgp` edit)

The requirement — *pin a static quota of transformer blocks in VRAM while the rest keep streaming through
the async double-buffered ring* — is exactly what a budget already does under async transfers in
mmgp 4.4.1:

- `tune_preloading` (`offload.py:5880`) turns `budgets[model]` into a preload plan: base block + an
  **evenly-spread subset of tower blocks** held in VRAM (`preloaded_blocks_per_model`), plus a
  `(window+1)`-largest-block shuttle carved from the same budget. Blocks in the plan are skipped by the
  streaming hooks (`_take_slot`, `offload.py:4301`; `_pre_check`, :5706); everything else
  streams through the async ring (`state_ring.py`, `pinned.py`) with prefetch window 1–2, double-buffered
  against compute. Raising the budget enlarges the resident subset; the tail streams exactly as today. **No
  change to the transfer machinery is required or wanted.**

The exact code changes on the legacy path are therefore:

1. **§2.5's `profile()` patch** (the static quota). This is the whole residency change.
2. **No decode-seam helper and no `mmgp` edit.** v3 asked for `release_preloaded(model_id)`, "the same loop
   as `unload_all`, scoped to one model and non-destructive". Both halves of that sentence are wrong:
   - `release_held_blocks` (:5015) pops names from `held_blocks_per_model`, the blocks
     `hold_blocks` added *on top of* the plan; the plan itself is never touched. A helper that pops *plan*
     names makes the loss permanent: `preloaded_blocks_per_model` is written only by `tune_preloading`
     (:5886, :5985), `tune_preloading` runs once per `profile()` call
     (:6587), and the profile is applied once, at load. Warm job 2 would stream 100% of the model,
     and so would every later job, until the pipeline is rebuilt.
   - `unload_all`'s plan loop (:5041) is not a pop. It unloads the base and plan blocks and keeps
     the plan. It already is the non-destructive counterpart v3 was describing.
3. **Nothing in `hold_blocks`.** Do not "fix" it for async: the budget supersedes it, and waking it would
   re-arm the dormant H3 wrappers (§5.1) in unmeasured paths. Track 2 instead removes the dead
   `WGP_SYNC_TRANSFERS` setting and either deletes the wrappers or marks them inert (§6.4).

**The lifecycle: `unload_all()` out, `ensure_model_loaded()` in.** The plan is a static quota, built once by
`profile()`. Where its blocks sit (device or host) is a separate, dynamic fact, and the manager already moves
it symmetrically:

| Direction | Call | What it does | The plan |
|---|---|---|---|
| out (device → host) | `offloadobj.unload_all(keep=...)` (`offload.py:5024`) | frees the device copy of the base block and of every plan block of each model not in `keep` (:5041), takes those models out of the active set (:5072); host weights stay | **kept** |
| in (host → device) | `ensure_model_loaded(model_id)` (:5447), called first by every hook (`_pre_check`, :5710) | `gpu_load` (:4952) re-copies the base block and every block of the plan (:4970); the rest streams as always | **re-used** |

A hook never meets a plan block whose device copy is missing while its model is active, so there is no
device mismatch. The one way to break that is a **partial unload**: `gpu_unload_blocks` on a plan block of a
model that stays active, after which the hooks skip the block (it is in the plan) and run it on host
weights. The rule is therefore:

> Leave the device only through `unload_all`; return only through `ensure_model_loaded`; never pop
> `preloaded_blocks_per_model`; never unload single plan blocks.

`backend/app/engine/residency.py` (the module of §5.3, shared by Tracks 1 and 2) gives the rule two named
entry points so call sites read as policy: `demote_preloaded(offloadobj, keep=())` and
`hydrate_preloaded(offloadobj, model_id)`. Neither touches the manager's internals; the first is
`unload_all` plus a cache flush, the second is a telemetry wrapper around `ensure_model_loaded`. §5.5 lists
every seam, which call crosses it, and whether anything new has to be written.

**What a hydrate costs.** Re-copying a plan is 10,500 MB ≈ 0.8 s at 12.9 GiB/s (derived), against ≈0.09 s for
today's 1,200 MB plan. It is paid once per phase entry (encode → denoise, Wan's expert switch, the first job
after an idle demote), never per step. The per-step saving it buys is 9.1 GiB for an LTX forward (17.0 → 7.9
GiB, §4.3), about 0.7 s of PCIe, so the larger plan pays back from the second step of the job.

Failure mode to respect: without the VMM allocator there is **no spill grace** — an overshot preload is a
hard OOM at load. Hence 10,500 (not 12,300), the per-expert halving, and P0-2's guard-trip ladder
(10,500 → 9,500 → measured headroom).

### 5.3 Tier 1 — hybrid worker lifecycle (the 19.8 s warm and 34.5 s cold pre-`cold_load` penalty)

Measured, from the vram phase timeline of four whole-job receipts of one hybrid LTX shape (`ltx25_distilled`,
640×384, 17 frames, no negative prompt): the core's `cold_load` begins at **34.5 s** in the 68.3 s run that
opened a gateway session (`20261030-190519_...`), at **19.8 s** in the two warm runs after it (`191601`,
`192056`; 52.6 s and 53.5 s), and at **3.5 s** in Z-112's quiet session of 02:09
(`20261031-020913_z112_ring_quiet_pass.json`; 29.4 s), where the prompt-hash cache hit and
`prestage_breakdown.total_ms` was 87 ms. The DiT passes themselves took 16.1 s in the first run (1.81 s for the
first pass, 1.40–1.50 s for the other ten) and 11.5 s in the last (0.96–1.11 s, §5.4). The path (measured + code):

`dispatch_generate` (`engine_bridge.py:2871`) → `hybrid_prestage` (:2731; H3 via
`h3_hybrid.h3_prestage`, `h3_hybrid.py:277`) → encode (`_encode_text_hidden_states_worker`,
:2697) → `stack_text_states` (:2610) → stage fp32 hidden states (`[1024, 3840, 49]` ≈ 770 MB
per prompt) **plus a second file for the Studio's default non-empty negative prompt**, which the LTX route
never reads → **flush**: `_flush_worker_vram` (:2400) → `PipelineCache.release_all()` (:1301)
→ `offloadobj.release()` → gc → `empty_cache`.

**State at 2026-10-31 02:40 (git).** Z-185 is DONE on the board (ZCode-1's letter of 02:18). Commit 1 landed as `93ae34d`
(01:14: `PipelineCache.demote()`, `release_all(policy)`, `_flush_worker_vram(policy)`, `_hybrid_flush_policy`;
QA pinned it with `tools/ops/probe_demote.py`, 11/11, `3c7c036`), commit 2, the prompt-hash cache, as `2aca531`
(01:48: the LTX path in `engine_bridge.py`, the H3 pair in `h3_hybrid.py`), and commit 3, the negative skip
(`hybrid_prestage` encodes and keys an *effective* negative, empty when the effective guidance is ≤ 1.0), is
landed as `de5dba6`. Agent-Lead-QA's 02:08 find that commit 2's key was not injective was fixed the same hour
(`ca408a4`, §5.3 C3), and QA's pin for it, `tools/ops/probe_text_cache.py`, is in the tree and untracked at 2026-10-31 02:40. Nothing
below reverts any of it, and nothing below is part of what Z-185 closed.

**What commit 1 covers, and the case it cannot reach.** `PipelineCache.demote()` keeps a *resident pipeline*
in the cache: right when a legacy job of the same family ran first, so the hybrid job's encoder is the
pipeline's own (`_encode_text_hidden_states_worker` finds the cache entry, :2708). A worker that
only runs hybrid jobs never has one. For it the path is `_encode_text_only` (:2644): a standalone
Gemma build (12.04 GiB int8 ConvRot read from disk), profiled, encoded, then `offload.release()` and
`del encoder` in the `finally` (:2682-2685), all *before* `_flush_worker_vram` runs. `release_all`
finds the cache empty, so the policy it was handed has nothing to act on, and the next job builds the encoder
again. The H3 pre-stage does the same with Qwen3-VL (`encode_prompt_standalone`, `h3_hybrid.py:150`,
release at :193). The probes of commit 1 build a cache that already holds a fake handle, so none of
them exercises this path. C2 below closes it without touching commit 1.

**The change (Track 1), mapped onto Z-185's commits.** Z-185's three commits are in; the items marked *new* are
what v4 adds. They were proposed as the ticket's commits 4 and 5 while it was open, and at 2026-10-31 02:40 they have no
ticket (Z-185 closed at 02:15). ZCode-1 holds `engine_bridge.py` (Z-187 is the other claim on it), so the file
keeps one writer if they go to ZCode-1's lane, as §8.1 argues.

| v4 item | Z-185 commit | State at 2026-10-31 02:40 | What v4 adds |
|---|---|---|---|
| `PipelineCache.demote()`, `release_all(policy)`, `_hybrid_flush_policy` | 1 | landed `93ae34d` | Nothing; C2 covers its blind spot |
| C3 prompt-hash cache | 2 | landed `2aca531` (both families); key fixed `ca408a4` | LTX: store trimmed tensors; both: a byte cap with LRU eviction (the two amendments below) |
| C1 part 3, negative skip | 3 | landed as `de5dba6` | the verified proof below; no negative on the LTX route at any cfg |
| C1 parts 1–2, in-place stack + real-row trim | new | not started | measured, free, needs no GPU |
| C2 `HybridEncoderSlot` | new | not started | the module below |

**C1 — host-side wins that need no lifecycle change** (`engine_bridge.py` only; `h3_hybrid.py` needs nothing):

1. **Stack in place.** `stack_text_states` (:2610) grows its result with `np.concatenate(..., axis=-1)`
   49 times (:2635): every step copies everything stacked so far, O(layers²). Measured on this
   machine, CPU only, numpy 2.1.2, `Temp/bench_stack_text_states.py`, best of 3, results bit-identical
   (`np.array_equal`):

   | tokens | result | concat loop (current code) | preallocated fill | speedup |
   |---|---|---|---|---|
   | 1,024 | 770.7 MB | 4,112 ms | 1,002 ms | 4.1× |
   | 512 | 385.4 MB | 2,014 ms | 406 ms | 5.0× |
   | 256 | 192.7 MB | 1,034 ms | 137 ms | 7.5× |

   The call runs once per staged file. The four receipts above sent no negative and staged one file, so they paid
   4.1 s of their 19.8 s and 34.5 s stalls; a Studio job with its default non-empty negative stages two files
   and pays 8.2 s, until commit 3 stops encoding the dead one. Implementation:
   `out = np.empty(first.shape + (len(states),), "<f4")`, then `out[..., i] = state`.
2. **Stage only the real rows (the question v3 left "conditional", now answered).** `encode_raw(...,
   padding_side="left")` pads on the left to 1,024 tokens and returns the 0/1 mask. The core's staged-text
   reader (`read_staged_text`, `ltx25_pipeline.cpp:169`) accepts any token count up to the engine's
   fixed length and **front-pads the rest with zeros** (:226), refuses a longer tensor (:220),
   refuses anything but float32 (:178), and requires the mask only when the tensor already has the
   full length (:271). A padded row cannot matter: the feature normaliser leaves a masked row at zero
   whatever it holds (`ltx25_text.cpp:112`), and the connector replaces padding with its
   registers and demands left-padding anyway (`left_padding_length`, :249). Keeping only the
   trailing `mask.sum()` rows therefore gives the core the same mask and the same real rows:
   **bit-identical conditioning**, at ≈0.75 MB per real token instead of 770 MB. Rules: slice on the device
   *before* `.cpu().float().numpy()` so the D2H copy shrinks too; assert the mask is a contiguous suffix and
   fall back to the untrimmed tensor if it is not; always stage the matching `attention_mask` (a prompt that
   fills all 1,024 tokens requires it); stay float32, because the core refuses bf16. H3 needs nothing: its
   validator accepts BF16 or F32 at any token count (`h3_pipeline.cpp:261`) and `h3_prestage` already
   stages BF16 real tokens only.
3. **No negative on the LTX route (Z-185 commit 3).** The route validator fixes cfg at 1.0
   (`ipc_engine.cpp:457`), the pipeline plan records that a staged negative "is not read on this route"
   (`ltx25_pipeline_plan.json:62`), and no core code reads `negative_text_hidden_states` for LTX;
   the H3 validator refuses one outright (:527). So for the hybrid families the negative encode, its
   stack and its 770 MB write are dead work. Commit 3 builds on `_effective_guidance` (:2572,
   landed with commit 2) and gets the answer right for the Studio's defaults; the rule v4 pins is stronger:
   **never stage a negative for an LTX hybrid job, at any cfg**, because a job with cfg ≠ 1.0 is refused by the
   core anyway (the guidance-3.5 job that commit 3 still encodes for is a job the core then refuses).
   Gate: `probe_hybrid_prestage` stays green; extend it for the trim (shape = real rows, mask present, same
   normalised result as the untrimmed tensor through a numpy re-implementation of the masked normaliser) and
   for the in-place identity.

**C2 — `HybridEncoderSlot`: the standalone encoder survives between hybrid jobs** (new module
`backend/app/engine/residency.py`; edits in `engine_bridge.py`, `h3_hybrid.py`, `worker.py`). The full text
of the module is the spec; it was executed against a stub torch and a fake manager (14 behaviour checks,
Appendix A.2):

```python
"""Residency lifecycle helpers (plan v4 sections 5.2, 5.3 and 5.5).

One rule: a model leaves the device ONLY through the memory manager's own ``unload_all`` and comes back
ONLY through its own ``ensure_model_loaded``. Nothing here edits a plan, pops the preload set or touches
the profile. Torch is imported lazily: the gateway never imports this module."""
from __future__ import annotations

import gc
import time


def _empty_device_cache() -> None:
    import torch                                        # noqa: PLC0415
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def host_ram_ok(min_free_gb: float) -> bool:
    """True when at least ``min_free_gb`` GiB of host RAM is available (D6: below it, evict instead of demote)."""
    try:
        import psutil                                   # noqa: PLC0415
        return psutil.virtual_memory().available >= min_free_gb * (1 << 30)
    except Exception:                                   # no psutil: never block a demote on the probe
        return True


def demote_preloaded(offloadobj, *, keep=()) -> dict:
    """Device -> host through ``unload_all(keep=...)``. The plan and the host weights survive; the next
    forward of the model re-copies its base and its whole plan."""
    if offloadobj is None or not hasattr(offloadobj, "unload_all"):
        return {"demoted": False, "detail": "no memory manager with unload_all"}
    started = time.perf_counter()
    offloadobj.unload_all(keep=list(keep))
    _empty_device_cache()
    return {"demoted": True, "ms": round((time.perf_counter() - started) * 1000.0, 1)}


def hydrate_preloaded(offloadobj, model_id: str) -> dict:
    """Telemetry only: copy ``model_id``'s base and plan to the device now, after the previous phase's model
    has left and the cache was emptied. Idempotent (an active model returns at once). Correctness never
    depends on it: the first forward hydrates by itself."""
    if offloadobj is None or not hasattr(offloadobj, "ensure_model_loaded"):
        return {"hydrated": False, "detail": "no memory manager"}
    import torch                                        # noqa: PLC0415
    _empty_device_cache()
    started = time.perf_counter()
    offloadobj.ensure_model_loaded(model_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"hydrated": True, "ms": round((time.perf_counter() - started) * 1000.0, 1)}


class HybridEncoderSlot:
    """The standalone text encoder of the last hybrid job, kept between jobs (plan v4 section 5.3, C2).

    Key = (encoder kind, resolved checkpoint path). ``acquire`` builds once, ``demote`` frees the device
    copy after each encode and keeps the host weights, ``evict`` is the only way the weights leave host RAM."""

    def __init__(self) -> None:
        self.key = None
        self.encoder = None
        self.offloadobj = None
        self.state = "empty"                            # empty | resident | demoted
        self.last_used = time.monotonic()

    def acquire(self, key, build, note=None):
        """-> (encoder, load_ms, hit). ``build()`` -> (encoder, offloadobj) and is the only call that reads
        the checkpoint."""
        if self.key == key and self.encoder is not None:
            self.state = "resident"
            self.last_used = time.monotonic()
            return self.encoder, 0.0, True
        self.evict("key change" if self.key is not None else "first build", note)
        started = time.perf_counter()
        self.encoder, self.offloadobj = build()
        self.key, self.state, self.last_used = key, "resident", time.monotonic()
        return self.encoder, round((time.perf_counter() - started) * 1000.0, 1), False

    def demote(self, min_free_gb: float, note=None) -> str:
        """After the encode: device copy freed, host weights kept. Returns demoted | evicted | empty."""
        if self.encoder is None:
            return "empty"
        if not host_ram_ok(min_free_gb):
            self.evict("host RAM below the floor", note)
            return "evicted"
        facts = demote_preloaded(self.offloadobj)
        if facts.get("demoted"):
            self.state = "demoted"
        self.last_used = time.monotonic()
        if note:
            note(f"hybrid: encoder slot {self.state} ({facts.get('ms', 0)} ms)")
        return self.state

    def evict(self, reason: str, note=None) -> bool:
        """Release the encoder entirely (host RAM freed). True when something was held."""
        held = self.encoder is not None
        offloadobj = self.offloadobj
        self.encoder, self.offloadobj, self.key, self.state = None, None, None, "empty"
        if offloadobj is not None:
            try:
                offloadobj.release()
            except Exception:                           # a failed release must not strand the slot
                pass
        if held:
            _empty_device_cache()
            if note:
                note(f"hybrid: encoder slot evicted ({reason})")
        return held

    def maybe_evict_idle(self, idle_s: float, timeout_s: float) -> bool:
        """The worker's idle tick: evict at the 600 s line (config.IDLE_UNLOAD_TIMEOUT_S)."""
        if self.encoder is not None and timeout_s > 0 and idle_s >= timeout_s:
            return self.evict("idle")
        return False


HYBRID_SLOT = HybridEncoderSlot()
```

- **Key and sharing.** The slot key is `(encoder kind, resolved checkpoint path)`, not the family:
  `ltx25_distilled` and `ltx25_uncensored` share one Gemma file (12.04 GiB), and `h3_fl2va` and
  `h3_fasth3_omni` share one Qwen3-VL file (14.61 GiB; `h3_eros` reads the same file but has no hybrid
  route), so a family switch inside a group keeps the slot warm.
- **`_encode_text_only`** (:2644): replace the build and the `finally` (:2682-2685) with
  `HYBRID_SLOT.acquire(key, build)`, where `build()` is the existing load-and-profile code returning
  `(encoder, offloadobj)`; after the encode, `HYBRID_SLOT.demote(config.HOST_RAM_MIN_FREE_GB)` in the
  `finally`. `encoder_load_ms` is 0.0 on a hit and the build time on a miss, which is what `_PrestageClock`
  already records as a sub-share of `encode`. `encode_prompt_standalone` (`h3_hybrid.py:150`)
  gets the same two edits with the Qwen path as key.
- **Order.** `demote()` runs inside the `encode` span, before `stage_write` and before `flush` (:2400):
  the VRAM is already free when the flush runs, and `_flush_worker_vram` keeps its `release_all` + gc +
  `empty_cache` unchanged. Commit 1's policy and the slot are independent: the policy governs a resident
  pipeline, the slot governs the standalone encoder.
- **Who evicts.** (a) `PipelineCache.ensure`, when it really loads (not on a hit): a legacy load needs the
  host RAM; (b) the worker's idle tick at `IDLE_UNLOAD_TIMEOUT_S` (600 s): `_maybe_idle_unload` returns early
  when the cache is empty (`worker.py:814`), which is exactly the hybrid-only state, so the slot check
  goes **before** that line and into the worker-exit branch too (:783); (c) `_manual_unload`
  (:934); (d) a different key; (e) `demote()` itself when `host_ram_ok` is false. The floor is
  `config.HOST_RAM_MIN_FREE_GB` (8 GiB), the same one `_hybrid_flush_policy` reads.
- **What "demoted" costs and guarantees.** `unload_all` frees the device copy and keeps the plan and the host
  weights. For `text_encoder` it may also drop the mapped checkpoint pages from the working set when available
  RAM is below the pool floor (`_drops_pages`, `offload.py:4506`; `_drop_mapped_pages`,
  :1309). Those pages go to the Windows standby list: still cached, and reclaimable under pressure.
  So the slot is a *best-effort* warm state and the next encode is not free: its first forward hydrates the
  plan (3,000 MB) and streams the rest (≈9 GiB, ≈0.7 s at 12.9 GiB/s) if the pages are still cached, or reads
  the disk if they are not. P0-1 measures both; the saving stays a hypothesis until it does.
- **Telemetry.** The pre-stage result gains `encoder_slot: {key, hit, state, load_ms}` beside
  `prestage_breakdown`.
- **Not done here.** Prewarm (Z-189) only reads checkpoint files into the page cache; it does not build the
  slot. Letting prewarm build it is a possible follow-up once C2 has receipts.

**C3 — prompt-hash embedding cache** (Z-185 commit 2, `2aca531`, both families; key fixed by `ca408a4`). Seed
sweeps over one prompt, the common Studio case, skip the encoder, and the one measured hit (Z-112's quiet session,
§3) took the stall before `cold_load` from 19.8 s to 3.5 s with the stage latents unchanged. As landed, the key
(`_text_cache_key`, :2474) joined `[TEXT_CACHE_VERSION, family, prompt, negative, camera motion]`, plus
the conditioning presentations' content hashes for H3, with an unescaped `"|"`, so `("a|b", "c")` and
`("a", "b|c")` shared an entry and a hit could serve another job's embeddings without a word. Agent-Lead-QA
reproduced the collision at 02:08 (both keys `5470d74d9c84799f`); `ca408a4` encodes the parts as JSON
(injective over content) and bumps `TEXT_CACHE_VERSION` to "2" (:2457), which kills every older
entry. The hard-link-or-copy into the job's staging directory was right throughout. Two amendments remain. A
third, keying only what is staged, landed with commit 3: the key rides the *effective* negative, so for guidance
≤ 1.0 an unread negative no longer causes a miss, and with v4's rule of never staging a negative on the LTX
route the key is the same on every LTX job (the H3 call already passes an empty one).
1. **Store what C1 stages (LTX).** Today an LTX entry is the full 770 MB tensor (1.5 GB per prompt while a
   negative was still staged, before commit 3; X10). With the trim an entry is tens of MB. Land C1 soon: every
   prompt a user tries until then costs most of a gigabyte of disk. The H3 pair (BF16 context plus token tags)
   is small already.
2. **Bound it.** `_text_cache_commit` (:2552), shared by both families, writes without limit under
   `Temp/ipc_text_cache/`. Add a byte cap (suggested 4 GB) with least-recently-used eviction by `meta.json`
   mtime, touched on a hit.

A hit also skips the encoder slot's first forward, so it composes with C2: the slot only helps a prompt the
cache has not seen.

**Expected (hypothesis, bounded by P0-1).** A warm miss stalls 19.8 s before `cold_load` and a cache hit 3.5 s
(the receipts above), so −16.3 s is the ceiling for a warm job: v3's "−15 to −25 s per warm LTX hybrid job" is
reachable only by a job that is nearly a hit, and −25 s exists only against a session's first job (34.5 s). What
C1 and C2 take off a miss: the stacking (4.1 s per staged file, measured; well under 0.3 s once only the real
rows of a 60-token prompt are stacked), the staging write (at most 2.9 s for one 770 MB file: the only
`stage_write_ms` on disk is the CPU-loaded 02:05 run's; it scales with bytes, so ≈0.2 s once trimmed to 60
tokens), and, on a warm slot with cached pages, the encoder build. The floor of a miss is the encode itself (a Gemma forward over at most 1,024 tokens, not yet
measured warm) plus the core's spawn and connect time (`core_connect_ms`). Gate:
P0-1's `prestage_breakdown` (`_PrestageClock`, `engine_bridge.py:2343`; `phases_ms{encode, stage_write,
flush}`, `subshares_ms.encoder_load_ms`, plus `core_connect_ms`, committed in `003aeea`) on 4 hybrid jobs:
with C2 in the tree, `encoder_load_ms` is 0.0 and `encoder_slot.hit` true on jobs 2–4, `stage_write` is under
1 s, and the full breakdown is reported for every job.

### 5.4 Tier 2 — native-core residency across the IPC boundary (D2; Z-188)

**What runs today (measured + code).** `Ltx25JointModel::Impl` keeps **one** `Ltx25JointBlock` (`resident`),
created lazily inside the model's first forward (`ltx25_joint_model.cpp:466`). The block owns the
active weights of the block that runs (BF16 after the device decode, ≈0.76–0.8 GiB) and one standby set that
the next block's weights are copied into (int8 rows, ≈0.378 GiB: 18.15 GiB / 48, the PCIe payload).
`stream_blocks` (:291) loops over the 48 blocks: activate block *i* from the standby set
(`activate_prefetched`, :332), queue its work, **prefetch block *i+1*** into the standby set while the
device runs block *i* (guarded by `i + 1 < blocks`, :359), wait. Block 0 of every pass is
prefetched with the device idle (:328). `cold_load` (`ltx25_pipeline.cpp:612`) only
calls `Ltx25JointModel::create` (:623), which allocates none of it. The 1.40–1.43 s per step of the
2026-10-30 receipts is 48 × 29.3 ms: a pass is copy-bound, and every pass re-sends all 18.15 GiB.

**That baseline predates `17623ad`** (2026-10-30 20:17: "the staging ring shares its slots, a streamed block
moves at 21–26 GB/s instead of 13.6"), and Z-112 has since measured the difference through the gateway. On the
host harness the commit took a streamed forward from 1.41 s to 0.88–0.98 s. In Z-112's quiet session
(`outputs/receipts/20261031-020913_z112_ring_quiet_pass.json`: core `7e9908c`, hybrid, 640×384, 17 frames,
8 + 3 passes, seed 424242, both stage latents with the SHA-256 of the 19:05 receipt) the eleven timed passes are:

| Stage (tokens) | Pass times, s | Mean of the steady passes |
|---|---|---|
| 1 (180) | **1.424** (first), 0.978, 0.971, 0.960, 0.986, 0.999, 1.000, 0.957 | 0.979 s (n = 7) |
| 2 (720) | 1.067, 1.112, 1.028 | 1.069 s (n = 3) |

That is 18.15 GiB in 0.98 s ≈ 18.5 GiB/s (≈17 GiB/s at stage 2), where the 2026-10-30 receipts showed 12.9. So *h*,
the time to stream one block (the host's decode and the copy into the ring included), has two values below, and
12.9 GiB/s is the rate those older receipts showed, not the link's ceiling: the legacy mmgp path, which stages
from pageable memory by policy (`pinnedMemory=False`, §4.4), measured 13.2 GiB/s on Sulphur and stays at 12.9
for §2.5 and §5.2. The session's first run (`...020551_z112_staging_ring_pass.json`) is not a measurement: its
passes took 4–19 s, and Cursor's release note (02:21) puts the cause on the CPU: a CTest run of its golden suites
was still going. That is information, not only noise. The streamed forward is host-bound (the CPU decodes each
block and copies it into the ring), so a CPU-heavy neighbour slowed a step 4–5×, and any step time measured
through the gateway has the machine's CPU load as a condition of the measurement (§7 makes it a precondition). A bank
block needs none of that host work, so the bank also takes its share of the pass out of the neighbour's reach.

**Design B, the one v4 specifies: an int8 row bank in one device arena, not BF16 block objects.** v3's
"resident block pool" kept dedicated `Ltx25JointBlock` objects, each carrying BF16 active weights. At
0.76–0.8 GiB, 10,500 MB holds about 13 of them, not 26. The bank stores what already crosses PCIe, int8 rows,
and decodes from it on activation:

| | v3: pool of block objects | v4: bank of int8 rows |
|---|---|---|
| bytes per resident block | ≈0.76–0.8 GiB | ≈0.378 GiB, plus this job's adapter factors (X7) |
| blocks in 10,500 MB | ≈13 | 26, plus the one standby slot |
| activation | none (already active) | device decode from the arena into the one active block (≈1.2 ms, derived) |
| allocation | one `hipMalloc` per block, first use, inside step 1 | **one arena, reserved in `cold_load`** |
| BOARD row Z-188 | "~26 of 48 blocks" is true only for this column | |

**Loop rules.** *R* is the bank size; blocks 0..*R*−1 live in the arena.
1. **Pass start.** Block 0 is in the bank, so the synchronous first prefetch (device idle, :328)
   is skipped. Instead the first tail block *R* is prefetched into the standby set immediately, so its copy
   hides under the first bank blocks' compute (R × 6.3 ms ≫ *h*, on either baseline).
2. **Bank blocks.** Block *i* < *R* activates from arena slot *i*: no copy, nothing to wait for.
3. **Boundary.** The tail block *R* is already in the standby set: activate it as today, then prefetch *R*+1
   behind it (waiting on the `activated` mark, as today).
4. **Tail.** Blocks *R*+1..47 stream through the standby set exactly as the loop does now.
5. **Pass end.** Nothing is prefetched after block 47. The guard `i + 1 < blocks` already guarantees it; the
   rule is written down so nobody adds a wrap-around "prefetch block 0 of the next pass" once block 0 is a
   bank block (a copy of data that is already resident, occupying the standby set the next pass needs for
   block *R*).
6. **Pass 1 fills the bank.** In a job's first pass the prefetch of block *j* < *R* targets arena slot *j*
   instead of the standby set, and the slot stays filled. The bank costs no extra traffic, the first pass runs
   at today's speed, and every later pass skips blocks 0..*R*−1.

**Allocation (the lazy per-block `hipMalloc` problem).** All of it moves to `cold_load`:
- One arena `host::Buffer` of *R* × `block_bytes`, reserved right after `Ltx25JointModel::create`
  (:623), addressed by byte offset per slot (the ABI's handle + offset `BufferRef`). No per-block
  allocation after that, so step 1 neither allocates nor can fail mid-pass.
- *R* = ⌊min(`budget`, `free` − `headroom`) / `block_bytes`⌋ − 1. `free` is `context_.info()`
  (`free_memory_bytes`, the query `sample_vram` already makes, :548); `StageOps::q6k_cache_budget_bytes`
  budgets the same way with a 3 GiB reserve (`ltx25_stage_ops.cpp:479`). `budget` is
  `resident_budget_mb` (default 10,500; 0 turns the bank off). `headroom` is what the rest of the job needs:
  **≈8 GiB until P0-7 measures it**, which is the planning ceiling of §1 rule 3 (18,828 MB) less the 10,500 MB
  budget.
- **Degrade, never fail.** If the arena allocation returns `OutOfMemory`, retry with *R*/2, then with 0 (today's
  behaviour). The result reports the *R* achieved; a shortfall is a measurement, not a job failure.
- **`block_bytes` comes from the source**, summed per block by the `BlockWeightSource` before the arena is
  sized: int8 rows, scales, the four norm vectors, and this job's adapter factors (`prefetch_branches`,
  `ltx25_block.cpp:420`; X7). A bank is valid for one source and one adapter set; a job with a
  different adapter set rebuilds it in pass 1, which every job does anyway.
- **No bank for GGUF (Q6_K) sources.** `StageOps` already keeps the dense weights in its own device cache
  (`q6k_cache_budget_bytes`: free memory less 3 GiB; the qualified peak was 17,418 MB). Two caches would fight
  for the same card.
- **Release.** The arena is released at the end of the last denoise pass, before decode: the decode phase needs
  its working set, and the Python worker's next pre-stage needs the card back (a 12 GiB encoder cannot sit
  beside a 10 GiB bank).

**Time model (derived; a hypothesis until Z-188's receipts measured it, and Appendix A.3.3 sets that measurement beside it).** Let *h* be the time to stream one block
(0.378 GiB, the host's decode and the copy into the ring included): **29.3 ms** on the 2026-10-30 receipts, and **20.3 ms (stage 1) and 22.1 ms (stage 2)** in Z-112's
quiet session, recovered from its measured passes as *h* = (`T(0)` − *c*) / 48. *c* is the compute per block:
6.3 ms at the stage-2 geometry (Appendix A: ≈32 TFLOP per forward ≈ 0.3 s, over 48 blocks; a FLOP-floor
estimate, not a measurement) and a quarter of that at stage 1, which runs 180 tokens; *d* = 0–1.2 ms is the
device decode of a bank block. With a bank (*R* ≥ 1) a pass costs

`T(R) = R·(c + d) + (47 − R)·h + c`

(the bank blocks run back to back, the copy of the first tail block hides under them, and every later tail
block waits for the next copy). Without a bank the pass also pays the idle first copy: `T(0) = 48·h + c` (the formula above holds for *R* ≥ 1;
at *R* = 0 it would read `47·h + c` and drop that copy, see A.3.4), so a
bank of *R* blocks saves `(R + 1)·h − R·(c + d)` per pass. For *R* = 26:

| Baseline | *h* | `T(0)` | `T(26)`, *d* = 0 / 1.2 ms | Gain per later pass | Passes that gain | Per job |
|---|---|---|---|---|---|---|
| 2026-10-30 receipts (before `17623ad`) | 29.3 ms | 1.413 s | 0.785 / 0.817 s | 0.60–0.63 s | 10 | −6.0 to −6.3 s |
| Z-112 quiet session, stage 1 | 20.3 ms | 0.979 s | 0.470 / 0.501 s | 0.48–0.51 s | 7 | −3.3 to −3.6 s |
| Z-112 quiet session, stage 2 | 22.1 ms | 1.069 s | 0.635 / 0.666 s | 0.40–0.43 s | 3 | −1.2 to −1.3 s |
| Z-112 quiet session, whole job | | | | | 10 | **−4.6 to −4.9 s** |

A job's first pass fills the bank at today's speed, so the ten later passes of an 11-pass job (8 + 3) gain.
With one *c* = 6.3 ms for both stages the second baseline's job figure is −3.7 to −4.0 s, and with a doubled *c*
−3.8 to −4.1 s; the plan carried **−3.7 to −4.9 s per job** (`Temp/bank_model.py` evaluates all of it from the
receipt; Appendix A.2 has the other bank sizes), where 3.7 is that single-*c* sensitivity and not a bound on the
base case (−4.55 to −4.86 s). **Z-188 has since measured the bank at 28 blocks: −2.46 s of steady-pass time and
−2.05 s of `denoise_ms` per job, below every figure in this paragraph (Appendix A.3.3).** The board row's "~0.9 s per step" was v3's serial bound on the
first baseline (0.61 s of transfer plus 0.3 s of compute). **The measured step after `17623ad` is 0.98 s at stage
1 and 1.07 s at stage 2 before any bank**, so `17623ad` delivered that row's number, and the bank's own target is
the last two columns of the table: 0.47–0.50 s and 0.64–0.67 s per pass.

**What it is worth, measured against the same session.** The quiet job took 29.4 s end to end. Its core part was
24.2 s, of which `denoise_ms` is 15.2 s; the eleven passes sum to 11.5 s, and the other 3.8 s of `denoise_ms`
(the stage hand-off and whatever else is in that span; not attributed) is not the bank's. The old receipts show
the same gap: `denoise_ms` 20.1 s against 16.1–16.2 s of passes on the two warm jobs (3.9–4.0 s), and 4.7 s on
the session's first job. A bank of 26 blocks takes 3.7–4.9 s out of the job: 13–17%
of it and 24–32% of `denoise_ms`. That job was a
prompt-cache hit (a 3.5 s stall before `cold_load`); a miss adds the 19.8 s warm pre-stage of §5.3, a job of
≈46 s, and the bank's share falls to 8–11%. There is no need for another baseline run before Z-188: the
prerequisites are the Z-179 device arm and a free native lane (§8.1).

**The wire path (the settings field), complete.** `queue_settings` stores into `pending_`, and
`JobEngine::run` takes it at job start (`ipc_engine.cpp:818`) and clears it, so the value has to
accompany every job. Today `applied` is only echoed (`settings_applied`); nothing consumes it. Files:

| Side | File | Edit |
|---|---|---|
| native | `native/core/include/zethus/core/ipc/messages.hpp` (`SettingsCmd`, :199) | `std::uint32_t resident_budget_mb{0}` |
| native | `native/core/src/ipc_messages.cpp` (`encode_settings`, `decode_settings`, :293) | numbered field 3 |
| native | `native/core/include/zethus/core/ipc/engine.hpp` (`SettingsRequest`, :139) | the same field |
| native | `native/core/src/ipc_server.cpp` (:464) | the positional `SettingsRequest{memory_profile, attention}` gains the field |
| native | `native/core/src/ipc_engine.cpp` (`queue_settings`, :751) | accept 0..(device total − 2,048 MB); the existing `memory_profile ∉ {0, 4}` refusal must not fire for it; copy `applied.resident_budget_mb` into the pipeline job |
| native | `native/core/include/zethus/core/ltx25_pipeline.hpp` (`PipelineJob`, :144), `ltx25_pipeline.cpp` (`cold_load`), `ltx25_joint_model.cpp`, `ltx25_block.cpp` | the field, the arena, the loop rules above |
| proto | `backend/app/engine/ipc/proto/zethus_ipc.proto` (`SettingsCmd`, :175) | field 3 |
| Python | `backend/app/engine/ipc/messages.py` (`"SettingsCmd"`, :121) | `3: ("resident_budget_mb", "v")`; the result tables learn `vram_resident_blocks_mb`, `blocks_resident` |
| Python | `backend/app/engine/ipc/native_client.py` (`send_settings`, :229; `run_generate`, :247) | `send_settings` gains `resident_budget_mb`; it has **no caller today (X6)**, so `run_generate` sends it before every `generate` |
| Python | `backend/app/engine/ipc/mock_core.py` (:241) | accept and echo field 3 |
| Python | `backend/app/config.py` | `NATIVE_RESIDENT_BUDGET_MB = int(os.environ.get("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", "10500"))` (a constant, not a per-job knob; the only `backend/app` literal; stage 4 does not see it, §1 rule 2) |

Telemetry: the job-terminal result gains `vram_resident_blocks_mb` and `blocks_resident`. Correctness gate:
the stage-1 and stage-2 latents of a bank run are byte-identical to a `resident_budget_mb = 0` run at the same
seed (the method Z-182's qualification used).

**Scope and gating.** LTX-2.5 first: derived win ≈ 0.4–0.5 s per pass, ≈ −3.7 to −4.9 s per 11-pass job on the
measured post-`17623ad` baseline (≈ 0.6 s and ≈ −6 s on the 2026-10-30 receipts, which the ring commit has since
overtaken; Z-188 then measured −2.46 s per job at 28 blocks, A.3.3). FL2VA 22f ≤ 0.4 s per step (compute-dominated) only if it is free, and that figure is an upper
bound until re-measured, because the H3 receipts (`20261030-145602_z153_ft22_session`, 1.91 s per step) predate
`17623ad` too; 124f and 175f are compute-bound: skip; H3 gets the pattern
only if LTX proves it. Gates at 2026-10-31 02:40: the BOARD row Z-188 is blocked on the Z-179 adapter work, and the
host half of that work has landed (`aa46ccf`, `7cd6554`) while its device arm has only begun (02:32,
`c0d2664`: the branch's arithmetic on the card, no block, no checkpoint):
`block_bytes` must include the adapter factors, and `ltx25_block.cpp` / `ltx25_joint_model.cpp` stay in
Cursor's lane (msg-026 froze `ltx25_dense.*`, `ltx25_branch.*`, `ltx25_stage_ops.*` and `ltx25_block.cpp` to the
Z-179 slice) until that arm is measured. The GPU queue put Z-112 first; its two sessions have run and msg-031
(02:27) closed it. The Z-179 device arm is first now, then the Z-153 rerun, then Z-185's card measurement, and
`Z-188` unblocks when the device arm lands green. At 2026-10-31 02:40 none of the 9 wire-path files is dirty (§8.1). About 2–4 weeks of native-core
work after that.

### 5.5 D6 — lifecycle policy (ratified; mechanism corrected)

Existing knobs: `IDLE_UNLOAD_TIMEOUT_S = 600`, `IDLE_WORKER_EXIT_S = 3600`, `IDLE_DEMOTE_TIMEOUT_S = 180` and
`HOST_RAM_MIN_FREE_GB = 8` (`config.py:185, 189, 175, 178`); `PipelineCache.ensure` already releases on a family
switch (`engine_bridge.py:1349`).

**What Z-189 landed (`688c6eb`), and two faults in it, both read from the code.** The 180 s demote timer, the
prewarm worker half and the config constants are in. But:
1. **The demote reaches nothing.** `_idle_demote` (`worker.py:850`) takes the cache's handle
   (`pipe = self._pipeline_cache.handle`) and calls `pipe.get("transformer")` on it (:866), and no
   loader puts that key in a handle:
   the keys are `family`, `pipeline`, `pipe`, `offloadobj`, `interrupt` (and `dtype_guards` for LTX); the
   transformer lives under `handle["pipe"]`. The lookup returns `None` for every family, so the event reports
   `demoted: false, detail: "no resident transformer handle"`. Behind it, `rocm_pacing.offload_manager` reads
   `transformer.blocks[0]` (`rocm_pacing.py:132`) and LTX's blocks are `transformer_blocks`. The
   probe passes because its fake handle carries the missing key. The fix needs no discovery at all: demote
   through the handle's own manager, `residency.demote_preloaded(handle["offloadobj"])` (erratum E4).
2. **A worker that only runs hybrid jobs never gets there.** `_maybe_idle_unload` returns early when
   `PipelineCache` is empty (:814), before the demote call (:822), and the encoder slot of
   §5.3 is not in the cache. The slot's idle eviction goes before that line.

**The seams, and what crosses each.** Every residency transition on the legacy path is one of these rows, and
only two of them need new code:

| Seam | Demote (device → host) | Hydrate (host → device) | New code? |
|---|---|---|---|
| LTX legacy: encode → denoise | the text encoder is evicted when the transformer's first forward calls `ensure_model_loaded` (not co-tenants, F9) | the transformer's first forward | none |
| H3 legacy: encode → denoise | `_use_transformer()`: `unload_all(keep=[transformer])` | the transformer's first forward | none (§4.5) |
| denoise → decode | H3: `_use_shared_components()`: `unload_all(keep=())`; LTX and Wan: the VAE's `ensure_model_loaded` evicts the transformer | the VAE's first forward | none |
| Wan expert switch | the other expert's `ensure_model_loaded` evicts the first | lazy, on the first forward | none |
| idle ≥ 180 s (stage 1) | `residency.demote_preloaded(handle["offloadobj"])` | the next job's first forward | **yes**: repair Z-189's lookup (E4) |
| hybrid pre-stage end | `HybridEncoderSlot.demote()` | the next hybrid job's first encoder forward | **yes**: C2 |
| native core, last denoise pass → decode | the arena is released | the next job's `cold_load` | §5.4 (native) |

Nothing in the first four rows is a decision for Track 2: they already happen, and §2.5's larger plan only
changes how many bytes each hydrate copies (§5.2: ≈0.8 s at 10,500 MB).

**The policy (D6, unchanged), with v4's mechanism.**

| Trigger | Action | Mechanism |
|---|---|---|
| Same-family hybrid job (Tier 1) | Demote (VRAM freed, host weights kept) | Z-185 commit 1 for a resident pipeline (landed); C2's slot for the standalone encoder |
| 180 s idle since the family's last job | **Demote**: `unload_all()`; weights stay in host RAM | `_idle_demote` repaired to use `handle["offloadobj"]`; the slot is already demoted after each encode |
| 600 s idle (unchanged constant) | **Evict**: full `release()`; host RAM freed | the existing `IDLE_UNLOAD_TIMEOUT_S` path, plus `HYBRID_SLOT.maybe_evict_idle` before the early return |
| Family switch, or free host RAM < 8 GiB before a load | **Evict immediately** | `PipelineCache.ensure` releases on a family switch (existing). Add `host_ram_ok(config.HOST_RAM_MIN_FREE_GB)` before a real load, evicting the slot first. `_hybrid_flush_policy` already reads the floor (commit 1); the load and idle paths do not (X5) |
| Model selected in Studio (no job yet) | **Prewarm**: sequential read of the family's checkpoints (no GPU memory); evict the previous family first if §4.4 says they cannot coexist | `_prewarm_family` (landed with Z-189; the gateway side of the handshake is `main.py` / `ws`, not the worker) |

**Probe (P0-6, §7): `tools/ops/probe_residency_lifecycle.py`, CPU only, no lease.** It builds handles with the
keys the loaders really return and a recording manager, and asserts: (1) `_idle_demote` calls the manager's
`unload_all` and reports `demoted: true` (red against today's code, green after E4); (2) `HYBRID_SLOT.acquire`
twice with one key builds once and reports a hit, `demote` calls `unload_all` and never `release`, and
`maybe_evict_idle` past the timeout calls `release`; (3) `_maybe_idle_unload` with an empty cache and a held
slot evicts the slot at 600 s; (4) a real `PipelineCache.ensure` load evicts the slot; (5) a static scan that
nothing under `backend/app` calls `gpu_unload_blocks`, pops `preloaded_blocks_per_model`, or defines
`release_preloaded`.

## 6. Phase 0.5 — baseline integrity and Studio gateway fixes (correctness, not decisions)

These are bugs. They ship before/with Phase 0 so the probes measure reality.

**Phase 0.5 status (2026-10-31 02:40).**
- **§6.1.** Z-183's backend half landed (`2039b7c`, 00:48): `steady_step_ms`, `raw_step_times_ms` and
  `first_step_ms` ride every terminal receipt next to the untouched `step_times_s`, with the memory-manager
  stamp of P0-5 (`probe_step_timing` 18/18). What is still owed is a leased real-run receipt that carries them
  (Z-183 stays DOING for it).
- **§6.2.** Z-184 is landed on both halves (UI `3e8c246`, backend `d205af8`), and the display half followed
  (`832c343`, 01:47: the Studio keeps the whole `defaults` block). Argon's msg-030 (01:27) settled the one open
  question: the nullable `steps` / `cfg` form stands, `None` and `0` both mean "no opinion" and resolve to the
  family's recipe on both routes; WorkBuddy acknowledged it at 01:48 without a veto. Neither field has bounds
  (`backend/app/main.py:168`, `:171`: no `ge` / `le`), so `steps=-5` and `cfg=-1`
  validate; QA reports that the Python route then runs −5 steps and reads cfg −1 as the family's guide while the
  native codec raises before a job exists, and filed the two bounds as **Z-194** (TODO and unassigned at 2026-10-31 02:40,
  proposed for ZCode-1's lane). The TeaCache capability was split off as **Z-193** (ZCode-1, claimed 01:20,
  ratified by msg-030) and is DONE (`4049949`, pushed 02:19): it was a measured no-op, since the field travels end to
  end (`native_client.py`, `messages.py` tag 12, the `.proto`) and is consumed nowhere (`ipc_engine.cpp` has no
  reference to it, and nothing under `backend/app/engine` reads it on the legacy path), so `family_catalog()` now
  publishes `features.step_cache` as `"none"` for every family, with the no-consumer truth pinned in
  `probe_family_catalog.py` (15/15). QA re-derives the claim from the other side in
  `tools/ops/probe_step_cache_truth.py` (what could make a route skip steps), which is in the tree and untracked at 2026-10-31 02:40.
  The flip to `"native"` belongs to whoever lands a core step cache, per family, in the native lane (likely beside
  Z-188).
- **§6.3.** Z-187's Bridge half is in progress (`studio_presets.py`, untracked at 2026-10-31 02:40; the row reads TODO).
  WorkBuddy measured at 01:48 that neither `main.py` nor `engine_bridge.py` imports it and `family_catalog()`
  publishes no `presets` key, so the Studio half waits on that publish. It is the one open claim on
  `engine_bridge.py` besides the §5.3 follow-ups, which is why §8.1 serialises the two.

### 6.1 True per-step durations in receipts

- **The chain (measured at v3; the Fix below changed its first half):** the legacy callback holds raw deltas in
  `state["times"]` (`engine_bridge.py:1829`, `:1837`) but emitted only `step_time_s` = mean of the last 8
  (`:1846-1855`, which now also carries the raw delta); the receipt assembler copies the emitted (smoothed) values into
  `timing.step_times_s` (`tools/ops/run_generation_test.py:601`, unchanged). Frozen baselines recorded
  running averages on top of that (§3).
- **Fix (three small changes; all three landed in Z-183, `2039b7c`):** (a) the callback event gains `step_time_raw_s` (the raw delta
  for *this* step; keep `step_time_s` for UI ETA continuity); (b) at each phase-key change and at
  job end, the generate result gains `raw_step_times_s = {phase_key: [...]}` from
  `state["times"]` (`_flush_raw_phase`, `engine_bridge.py:1805`); (c) `run_generation_test.py` records
  `timing.raw_step_times_ms`, `timing.steady_step_ms` (median of the last 80% of raw values,
  first step excluded; `steady_step_ms`, `:52`) and `timing.first_step_ms` beside the legacy array. Core session receipts
  (`*_session.json`) already carry instantaneous values; `StepProgress.step_time_s`
  (`messages.hpp:231-242`) is per-step from the core — no core change.
- **Baseline audit:** re-derive the `denoise_step_s` notes in `tools/baselines/*.json` with the
  §3 decode and record each correction (reason, old value, new value, reviewer). The frozen
  `ltx25_uncensored` "plateau 5.7" is the first entry (true ~3.2 warm / ~2.7–2.9 cold).

### 6.2 Gateway parameter pass-through

- **The bug (measured at v3; fixed by Z-184, see the status above):** `GenerateRequest.steps` defaulted to 8 and the Studio always sent it
  (`main.py:165`; `frontend/src/store/useSettingsStore.ts` defaulted steps 8 / cfgScale 1 /
  teacache off; `frontend/src/lib/gateway.ts` always sent `steps`, `cfg`,
  `teacache`). The gateway forwards them verbatim (`main.py:677-680`); the engine honors them:
  `steps = int(job.get("steps") or spec["steps"])` (`engine_bridge.py:1759`),
  `guide_scale_val` from `job["cfg"]` (`:1877`). Net effect at v3: `FAMILY_SPECS` steps (Wan 16,
  Eros/FL2VA 20, Sulphur 30, FastH3/LTX 8) and guidance (Wan 3.5, Sulphur 4.0) are unreachable
  through the gateway, and Wan/Sulphur have only ever been benchmarked on an undefined recipe.
  `teacache` reaches only the native client (`native_client.py` settings path); the legacy
  engine never sees it, and Wan 2.2 can never honor it (`wan_handler.py:197-198` sets
  `no_steps_skipping` for two-expert models).
- **Fix:** `GenerateRequest.steps: int | None = None`, `cfg: float | None = None` (None = family
  default; note `cfg=0.0` already means "family default" at `engine_bridge.py:1877`, so the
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
  `parse_loras_multipliers("", 0, steps, ...)` (`engine_bridge.py:1887`). It must build
  `loras_slists` from the preset's `loras_multipliers` string, and preset expansion must attach
  each adapter to its expert (adapters attach at load via `_profile_pipe(..., loras=...)`,
  `engine_bridge.py:932-948`, which is why a LoRA change reloads).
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

Required receipt fields for every Phase-0 receipt (P0-3 and P0-5 landed with Z-183; Z-112's two hybrid receipts carry the memory-manager stamp and the device peaks, and no receipt carries raw step times yet): `timing.raw_step_times_ms`,
`timing.steady_step_ms`, `timing.first_step_ms`, `prestage_breakdown` (hybrid),
`memory_manager{...}` (startup), `vram.peak_dedicated_mb`, `vram.peak_shared_spill_mb`,
`vram.vram_dedicated_os_mb` and the device views below. Peak device allocation/reservation come
from the worker's existing 1 Hz `vram` events (`worker.py:352-413`: `torch.cuda.mem_get_info`
— the torch name for the HIP memory query on this stack; no `hipMemGetInfo` call exists or is
needed). Z-183 added `vram_device_allocated_mb` / `vram_device_reserved_mb` peaks (torch
`memory_allocated` / `memory_reserved`, tracked at `worker.py:397`) to the terminal event, so the
OS-vs-runtime offset (§4.6) is a number, not an assumption.

| ID | Exact run | Telemetry | Lease cost | Pass/fail gate |
|---|---|---|---|---|
| **P0-1** prestage attribution | 4 hybrid jobs via `run_generation_test.py`: `--model ltx-2.5-22b-distilled_diffusion_model_int8_convrot --resolution 640x384 --frames 17 --steps 8 --seed 424242` ×3 (cold worker, warm worker, warm worker with a new seed) + `--model MiniMax-H3-FL2VA_int8_convrot --resolution 832x480 --frames 22` ×1 warm; Studio default negative prompt. Run all four with `ZETHUS_TEXT_CACHE=off`: since Z-185 commit 2 a repeated prompt skips the encoder (Z-112's 02:09 job spent 87 ms in its pre-stage), which would turn jobs 2–4 into hits that never reach it. Add a fifth LTX job with the cache on and job 1's prompt as the hit control (expect `prestage_breakdown.total_ms` under 200 ms). One lease serves both msg-031's third queue slot (Z-185's deferred card measurement) and the confirming run Z-195 needs. Record `git rev-parse HEAD` and the dirty flag of `engine_bridge.py` in the receipt: Z-185's three commits are in (`ca408a4`) and the §5.3 follow-ups will change what this run measures | `prestage_breakdown.phases_ms{encode,stage_write,flush}`, `subshares_ms.encoder_load_ms`, `core_connect_ms`, the `flush` facts (`policy`, `pipelines_demoted`, `pipelines_skipped`), `encoder_slot` once C2 exists, peak VRAM | ~20 min | **GO C2** iff job 2's `encoder_load_ms ≥ 8,000` on a tree with Z-185 commit 1 (the standalone build recurs although the demote policy ran with `pipelines_demoted: 0`). With C2 in the tree the same run is its acceptance test: `encoder_load_ms == 0.0` and `encoder_slot.hit` on jobs 2–4 (§5.3) |
| **P0-2** residency spike (zero repo edits) | Copy engine to scratch: `robocopy backend\engine S:\Zethus\Temp\engine-spike /E /XD ckpts __pycache__`, junction its `ckpts` → `S:\Zethus\ckpts`, apply §2.5 to the *copy's* `mmgp/offload.py`, start the worker with `ZETHUS_REFERENCE_ENGINE_ROOT=S:\Zethus\Temp\engine-spike` (supported, `config.py:21`). Matrix: budget {1200 stock, 9500, 10500} × {`ltx25_uncensored` frozen workload, `ltx23_distilled`, `sulphur`, `h3_eros`} and **`wan22` at 640x384x17f with per-expert arms 4,800 / 7,500 / 10,500** (set `_expert_pool_mb` in the copy to 9,600 / 15,000 / 21,000); 2 warm-ups + 5 runs on the two LTX anchors, 1 + 3 on the rest; +1 Profile 1 control on LTX via `curl -X PUT /api/v1/settings -d '{"memory_profile":1}'` (expected: identical to Profile 4, "the budgets apply" in the worker log, and §2.5 leaving Profile 1 at the stock 1,200) | raw steady/first step, e2e, `peak_dedicated_mb`, `peak_shared_spill_mb`, `budgets_by_model` (must show the arm), worker-log "Async loading plan" lines, OS−runtime offset; **for `h3_eros`, per-phase `vram` samples through encode, denoise and decode** | ~2.5 h | **GO Track 2** iff steady step improves ≥15% on ≥2 stream-bound families AND spill == 0.0 AND `peak_dedicated_mb` ≤ 20,876 in *every* run. Guard trip at 10,500 → retry 9,500 → measured headroom. Wan: adopt the largest arm that holds spill 0.0 and the cap and improves the steady step ≥5%, else keep 4,800 (§4.2). `h3_eros`: the encode phase peaks near 14.9 GB without the transformer plan, the first denoise phase without the encoder (§4.5); both on the device is a fail. No gain anywhere → legacy residency is a dead end; §5.4 carries residency |
| **P0-3** raw-step telemetry | **Landed** (Z-183, `2039b7c`). Remaining: one leased legacy LTX run. The hybrid half closed with a negative result: Z-112's two hybrid receipts (02:05, 02:09) carry the fields as null and empty, because the native route emits no `step_time_raw_s` (`engine_bridge.py:1851` is its only emitter) | the three `timing.*` fields; decoded steady matches the §3 hand-decode of the same runs | ~15 min GPU | Correctness gate, no threshold; **blocks P0-2's measurement quality** |
| **P0-4** missing baselines | `run_generation_test.py` sets: `ltx23_uncensored` first receipt (`--model ltxv23_uncensored_v1.4_Q6_K --resolution 640x384 --frames 17 --steps 8`); `wan22` ×5 consecutive at Studio defaults (reliability); `sulphur` ×3 at Studio defaults; `h3_eros` re-baseline 22f + 124f; `h3_fl2va` 124f hybrid e2e incl. post-stage spans; Eros fast8 preset ×3 | full receipt set incl. post-stage and per-phase VRAM | ~1.5–2 h | Families become plannable; Eros fast8 < 75 s total → §9.2 candidate; Wan must complete 5/5 or reliability becomes its own Track 1 item |
| **P0-5** memory-manager telemetry | **Landed** (Z-183, `2039b7c`: `memory_manager_stamp`, `model_budgets_mb`). Z-112's two hybrid receipts are the first to carry the stamp (`version` 4.4.1, `module_file` `backend\engine\mmgp\offload.py`, the vendored copy; `budgets_by_model` is `{}` because a hybrid worker holds no resident pipeline). Remaining: a legacy resident-pipeline receipt that fills `budgets_by_model` | the field set on every future receipt; settles §4.5 (read per-phase VRAM) and the §4.6 offset | ~10 min + 1 job | No gate; **prerequisite for D1 ratification evidence and any H3 residency work** |
| **P0-6** lifecycle probe (new) | `tools/ops/probe_residency_lifecycle.py` (§5.5): handles with the loaders' real keys, a recording manager, the encoder slot, the idle tick | pass/fail list | none (CPU only) | All five assertions green; (1) and (3) are red against the tree at 74265a0 and are the acceptance test of erratum E4 and C2 |
| **P0-7** bank headroom (new) | Read the per-phase `sample_vram` peaks of the existing native receipts (Z-112, Z-153) at 832x480; run one native job under lease only if none exists at the largest geometry the route accepts (one point exists at 2026-10-31 02:40: Z-112's quiet receipt, 640x384 and 17 frames, whose core process sat at 2,460 MB through the denoise and read 3,652 MB in its last 5-second `core_vram` sample, taken as the job ended; the 19:16 receipt of 10-30 shows the same late high at 3,632 MB. Held for the whole job the sum is 3,652 + 10,500 = 14,152 MB against the 18,828 MB ceiling, which is conservative if the arena is only needed through the denoise) | non-bank peak per phase | 0, or ~10 min | `headroom` of §5.4 = non-bank peak + 1,024 MB safety (the 2,048 MB OS offset is already inside the 18,828 MB ceiling); the default budget becomes `min(10,500, 18,828 − headroom)`; below 6,000 MB the bank is off for that geometry |

Total Phase-0 lease estimate: ~4.5 hours across sittings. Order: P0-3 → P0-5 → P0-1 → P0-2 → P0-4; P0-6 and
P0-7 need no lease and run any time.

**A precondition of every timing run: a quiet CPU, recorded.** The native streamed forward is host-bound, so
CPU load is part of what a step time measures. Z-112's first session of 02:00–02:05 ran while a CTest run of the
golden suites was still going: passes of 4–19 s, a 250 s job, and a verdict that stood while its timings did not
(Cursor's release note, 02:21). Argon's msg-031 (02:27) made the rule house standard: every step-time measurement
records machine CPU load as a condition, and a receipt without it is not quotable for step times; OpenCode adopted
it at 02:32 as a check on Z-183's receipts. The run harness has no such field at 2026-10-31 02:40 (`run_generation_test.py`
mentions no CPU load, and it is one of Z-195's files), so until it does, check before any run in this table that
no build or test is running (`Get-Process`) and put the busiest other process by CPU in the MAILBOX acquire
intent and the receipt's note. A timing taken against a loaded machine is not a baseline, and neither side of an
A/B comparison may be one.

When the Z-196 pilot's daemon exists (§1 rule 1), each leased run above is filed as a job whose gate column is
its pre-registered expectation, and the daemon records the CPU load itself.

## 8. Execution roadmap (dependency-ordered tracks)

| Track | Contents | Depends on | Owner | Exit evidence |
|---|---|---|---|---|
| **Track 0 — Telemetry + Phase 0** | Z-183's raw-step and memory-manager fields (landed); P0-1; P0-2 with the Wan expert arms and the H3 per-phase arm; P0-4 baselines; P0-6 lifecycle probe; P0-7 bank headroom; baseline audit entries | nothing | Perf + Bridge | Receipts carrying `raw_step_times_ms` + `prestage_breakdown` + `memory_manager`; P0-2 go/no-go table; P0-6 green; the five missing receipt sets |
| **Track 1 — Immediate high-ROI, low-risk** | Z-185 is closed (`93ae34d`, `2aca531`, commit 3 landed as `de5dba6`, key fix `ca408a4`); its follow-ups have no ticket at 2026-10-31 02:40: C1 (in-place stack, real-row trim), C2 (`HybridEncoderSlot`), and the two remaining §5.3 C3 amendments (trim what is stored, a byte cap); §6.2 gateway pass-through (landed; the nullable form is binding, msg-030) with the TeaCache capability published as `none` (Z-193, landed `4049949`); §6.3 Fast/Quality modes + `wan22` `loras_slists` fix + server-side preset expansion (Z-187); §5.5 idle-demote repair (E4), slot idle eviction, RAM-pressure wiring; §6.4 hygiene | P0-1 (C2 gate), P0-3, §9.2 per-family gates for Fast enablement | Bridge + Studio | Warm hybrid pre-stage breakdown with `encoder_load_ms` 0.0 and the stacking share gone (hypothesis target: between the 3.5 s a prompt-cache hit measures and the 19.8 s of a warm miss in the 19:16/19:20 receipts, bounded by P0-1); an `idle_demote` event with `demoted: true`; A/B clips per §9.2; CI 5/5 GREEN |
| **Track 2 — Legacy memory engine** | Claim Z-186 in MAILBOX → §2.5 gated patch into the vendored `profile()` (4,800 per Wan expert, Profiles 2 and 4 only) → §2.6 fork retirement → budget tuned from P0-2. No other `offload.py` edit: `release_preloaded` is retired (§5.2); the H3 seam needs none (§4.5) | P0-2 GO + a P0-5 receipt + D1 (ratified) | Perf + Bridge | ≥3 families re-receipted at the new budget: spill 0.0, zero guard trips, `memory_manager` proves the vendored copy and `budgets_by_model`; `backend/app/memory/mmgp/` deleted |
| **Track 3 — Native core & kernel levers** | §5.4 Z-188: arena + int8 row bank + wire field 3 (LTX first); §9.1 sparse gate run → D3 ruling → sparse ≥100f; FastH3 `build_verified` → `e2e_verified` qualification and `native_routes.json` promotion (native 11.655 vs legacy 12.8 s/step); **`ltx25_uncensored` Q6_K hybrid qualification** (route already pre-registered `build_verified`; needs its e2e receipt, §3); `hip_flash` for legacy LTX/Wan behind a latent-parity gate (~−11% per Wan forward at 14k tokens, derived) | Track 0 measurements; the Z-179 device arm (adapters; it owns `ltx25_block.cpp` / `ltx25_joint_model.cpp` until it lands); the GPU queue of msg-031 (Z-112 closed; then the device arm, the Z-153 rerun, Z-185's measurement) | Native-Core + Perf | Core receipts at `e2e_verified` with zero spill and <250 ms cancel; byte-identical latents with the bank on and off; sparse-gate metric set (§9.1); promotion entries with reasons + receipt names |
| Research (unsequenced) | Eros native NVFP4 route (W4A16 kernels; possibly ~2× vs legacy 3.9 s/step — hypothesis); 4-bit FastH3 below the int8 GEMM ceiling (RDNA3 has no FP4 hardware); long-clip attention (FL2VA 124f flash is 4.41 s of the 10.22 s step) | D3 outcome, Lead | Native-Core | Feasibility notes only; no receipts promised |

### 8.1 Working-tree collision matrix (generated 2026-10-31 02:40 from `git status --porcelain`; HEAD `74265a0`)

The tree is shared and other agents' uncommitted work is in it. `git commit --only <file>` commits the **whole
file**, including another agent's hunks in it, so a track is blocked exactly when a file it must edit is dirty
with someone else's work. The first table is the live dirty set, the second maps every track to the files this
spec edits. Regenerate both before touching a file (snippet below); the owner column is a hint from the BOARD
rows, not a lock.

**The Z-196 pilot (msg-032, 02:32) changes who collides with whom, not who may edit what.** Its change 1 gives
each lane its own worktree (`Temp/worktrees/<lane>`, branch `swarm/<lane>/<ticket>`) and has the QA gatekeeper land
green slices on `main` in claim order. Roles adopt it at their next claim and nothing in flight changes lanes
mid-slice, so the shared checkout in the tables below is still where most lanes work at 2026-10-31 02:40. For a lane that
has adopted it, a dirty file in another lane's tree no longer blocks a landing: two lanes that edit the same
hunk meet at the merge queue instead. The one-writer rules after the tables stay useful as the way to avoid that
conflict, and the tables stay the map of who is editing what. During the pilot only the coordinator and the QA
gatekeeper edit `BOARD.md` and `MAILBOX.md`.

**Dirty set at 2026-10-31 02:40 (HEAD `74265a0`): 4 paths** (`git status --porcelain`, this plan's own file excluded).

| State | Path | Owner hint |
|---|---|---|
| untracked | `backend/app/engine/studio_presets.py` | ZCode-1: Z-187 |
| modified | `tools/ops/probe_hybrid_prestage.py` | ZCode-1: Z-185 |
| untracked | `tools/ops/probe_step_cache_truth.py` | OpenCode (Agent-Lead-QA): Z-193 truth probe |
| untracked | `tools/ops/probe_text_cache.py` | OpenCode (Agent-Lead-QA): Z-185 find 2 pin |

**Track by file at 2026-10-31 02:40.** *Dirty* means `git status` lists the file, so editing it with `git commit --only` takes someone else's hunks along; *absent* is a file this spec creates.

| Track | File this spec edits | What for | State |
|---|---|---|---|
| Track 1 | `backend/app/engine/engine_bridge.py` | C1 trim and in-place stack, C2 slot hooks, the C3 amendments (follow-ups to the closed Z-185) | clean |
| Track 1 | `backend/app/engine/h3_hybrid.py` | C2 Qwen slot hook | clean |
| Track 1 | `backend/app/engine/worker.py` | idle-demote repair, slot idle eviction (E4) | clean |
| Track 1 | `backend/app/engine/residency.py` | new module (§5.2, §5.3) | absent (new file) |
| Track 1 | `tools/ops/probe_hybrid_prestage.py` | C1 gate extension | **dirty** (modified; ZCode-1: Z-185) |
| Track 1 | `tools/ops/probe_residency_lifecycle.py` | new probe (P0-6) | absent (new file) |
| Track 2 | `backend/engine/mmgp/offload.py` | §2.5 gated `profile()` patch | clean |
| Track 2 | `backend/app/memory/mmgp/` | §2.6 fork deletion | clean |
| Track 2 | `graph-vault/architecture/overview.md` | §2.6 documentation fix | clean |
| Track 3 | `native/core/include/zethus/core/ipc/messages.hpp` | wire: `SettingsCmd` field | clean |
| Track 3 | `native/core/src/ipc_messages.cpp` | wire: encode/decode | clean |
| Track 3 | `native/core/include/zethus/core/ipc/engine.hpp` | wire: `SettingsRequest` | clean |
| Track 3 | `native/core/src/ipc_server.cpp` | wire: positional `SettingsRequest{...}` | clean |
| Track 3 | `native/core/src/ipc_engine.cpp` | wire: `queue_settings` and the job copy | clean |
| Track 3 | `backend/app/engine/ipc/proto/zethus_ipc.proto` | wire: `.proto` field 3 | clean |
| Track 3 | `backend/app/engine/ipc/messages.py` | wire: Python schema | clean |
| Track 3 | `backend/app/engine/ipc/native_client.py` | wire: `send_settings` caller | clean |
| Track 3 | `backend/app/engine/ipc/mock_core.py` | wire: mock core | clean |
| Track 3 | `backend/app/config.py` | `NATIVE_RESIDENT_BUDGET_MB` | clean |
| Track 3 | `native/core/include/zethus/core/ltx25_pipeline.hpp` | `PipelineJob` field | clean |
| Track 3 | `native/core/src/ltx25_pipeline.cpp` | arena reservation in `cold_load` | clean |
| Track 3 | `native/core/src/ltx25_joint_model.cpp` | bank loop rules | clean |
| Track 3 | `native/core/src/ltx25_block.cpp` | bank-aware prefetch | clean |

Rules that follow from the matrix (they hold whatever the tables say on the day you read them):
- **`engine_bridge.py` has one writer at a time.** Z-185 and Z-193 closed on it (`ca408a4`, `4049949`); Z-187
  still edits it, v4's C1, C2 and the C3 amendments will, and `h3_hybrid.py` carries the same cache work
  (commit 2 landed its half); ZCode-1 holds both. Route the follow-ups to ZCode-1's lane, or reopen Z-185 for
  them, so the file keeps its one writer. Diff before every commit; never `--only` a file whose `git diff`
  shows hunks you did not write.
- **Track 2 is file-disjoint by construction.** `backend/engine/mmgp/offload.py`, the fork directory and
  `graph-vault/architecture/overview.md` have no other owner. It needs a MAILBOX claim of Z-186 first
  (msg-026 item 3) and a tree where `offload.py` is clean; the table says whether it is.
- **Track 3 shares files with the Z-179 lane.** msg-026 froze the `ltx25_*` files named in §5.4 to that
  lane whether or not they are dirty, and the wire path's `engine.hpp` and `ipc_engine.cpp` are where its IPC
  adapter slice worked (landed `7cd6554`, 01:47). A Z-188 edit of either goes in after the lane's next
  commit to them, or as a commit agreed with Cursor; co-editing without a handover is the hazard.
- The backend files C2 and E4 touch besides `engine_bridge.py` (`worker.py`, `config.py`, `h3_hybrid.py`) are
  Z-189 / Z-185 files; check the tables, then claim the edit in MAILBOX.

```powershell
git status --porcelain | ForEach-Object { $_.Substring(3) } | Sort-Object   # the dirty set
git diff --stat -- backend/app/engine/engine_bridge.py                        # whose hunks are in this file?
git log -1 --format="%h %ad %s" --date=format:%H:%M                            # HEAD and its time
```

### 8.2 Board errata (proposed for the row owners; this work edits no board row, and during the Z-196 pilot only the coordinator and the QA gatekeeper do)

| # | Row | What the row says | What v4 found | Proposed correction |
|---|---|---|---|---|
| E1 | Z-185 | Commit 1 `PipelineCache.demote()` "eliminates the 15–25 s Python pre-stage stall" | Landed (`93ae34d`) and correct for a resident pipeline, but a hybrid-only worker has an empty cache (§5.3); the 15–25 s is a hypothesis whose ceiling for a warm job is 16.3 s (a 19.8 s warm stall against the 3.5 s a prompt-cache hit measures); 25 s exists only against a session's first job (34.5 s) | The row is DONE with the claim "warm same-family hybrid −15 to −25 s" still standing as its expectation. Restate the claim as "bounded by P0-1, ceiling −16.3 s for a warm job"; file C1 (in-place stack, real-row trim) and C2 (`HybridEncoderSlot`) as follow-up work, since the row has closed; commit 3 as landed skips the negative only at effective guidance ≤ 1.0, and v4 proposes never staging a negative on the LTX route, at any cfg |
| E2 | Z-186 | "Add decode-seam `release_preloaded(model_id)` helper (§5.2)"; "10,500 MB … expert-aware" | The helper pops the plan and makes warm jobs stream 100% (§5.2); v3's snippet summed 15,750 MB against a 9,600 MB pool and moved every profile (§2.4) | Delete the helper from the row; the change is the gated `profile()` patch of §2.5 (4,800 per Wan expert, Profiles 2 and 4) and the fork deletion |
| E3 | Z-188 | "resident block pool caching ~26 of 48 blocks … 1.41 s → ~0.9 s/step"; files: `messages.hpp`, `ipc_messages.cpp`, `ltx25_joint_model.cpp` | 26 blocks is true only for an int8 row bank in one arena (a pool of BF16 block objects fits ~13); the wire path also needs `engine.hpp`, `ipc_engine.cpp`, `ipc_server.cpp`, the `.proto`, `mock_core.py` and a `native_client` caller (§5.4); the 1.41 s baseline predates `17623ad` (20:17): Z-112's quiet session (02:09) measured 0.98 s at stage 1 and 1.07 s at stage 2 with no bank, so the "~0.9 s" is nearly met already and the bank's derived result is 0.47–0.50 s and 0.64–0.67 s per pass (§5.4). **Z-277 measured that on the card** (2026-11-11, 640x384, 17 frames, 8 steps, seed 424242, distilled int8 convrot, three jobs an arm): 1.2413 s and 1.3258 s per pass with no bank, 0.7636 s and 1.0565 s with the 10,500 MB bank holding 28 of 48 blocks, bit-identical stage-1 latents in both arms, peak 2,196.3 MB and judged spill 0.0 MB. The derived figures were optimistic: the exchange the difference yields is **7.77 ms per block at stage 1** (A.3's LTX target is 8.8) and 18.57 ms at stage 2, and the bank moved 96.70 GB where streaming moved 204.97 GB (0.472x). The device half was measured with two GPU events per staging slot, read only after that slot's `done` event synced: **18.6 GB/s streamed and 18.0 GB/s banked** (204.97 GB in 11.01 s and 96.70 GB in 5.37 s), with 4.3% of spans reported as `dma_dropped` rather than counted as zero. Stage 2's 18.57 ms has no target of its own: A.3's 17.4 ms is the H3 family figure and this route is LTX, so the stage-2 pass difference is reported and not scored | Replace the mechanism and file list with §5.4's and the baseline with the 02:09 receipt; keep "blocked on Z-179" |
| E4 | Z-189 | "demote VRAM→host RAM at 180 s idle" (landed, `688c6eb`) | The demote looks up a handle key no loader sets, so it never reaches `unload_all`; its probe passes on a fake handle; an empty `PipelineCache` returns before it runs (§5.5) | Use `handle["offloadobj"]`; run the slot's idle check before the early return; make the probe build handles with the loaders' real keys (P0-6) |
| E5 | Z-185 | Commit 2: "cache staged text safetensors under `Temp/ipc_text_cache/` by prompt hash" | The landed version (`2aca531`) stored untrimmed 770 MB tensors with no size bound, keyed an unstaged negative, and joined its key parts with an unescaped `\|`, so two different prompts could share an entry (§5.3, X10; QA's find at 02:08). `de5dba6` fixed the negative's key and `ca408a4` the join; the row records both. What the row does not carry is the size: an LTX entry is still the untrimmed 770 MB and nothing bounds the directory | Land C1's trim soon; add a byte cap with LRU eviction; state in the row that the LTX route never stages a negative |
| E6 | Z-195 | "the ~18 s of end-to-end time outside the core … nobody knows why they went"; "the core accounts for 5.8 s of the 24 s" | The phase stamps on disk attribute 16.3 s of the 17.6–18.3 s to the stall before `cold_load` (19.8 s on the two warm misses, 3.5 s on the prompt-cache hit; `staging.text_cache.hit` is true only on the quiet job), with 1.3–2.0 s of the rest after the core (3.0 and 3.8 s on the misses, 1.7 s on the hit). The outside-core time of the 10-30 jobs, which the row gives as 13–23 s, is 22.8 and 23.6 s on the two warm jobs and 37.2 s on the first (§3, §5.3) | Start the archaeology from `vram.phases` and `staging.text_cache`. This is an inference from one hit job, and P0-1's hit-control job is the leased confirmation; Z-195 stays the owner of the attribution, and "53 s → 29 s" stays unquoted as a ring gain until it closes |

Rows proposed from the 2026-10-31 analytical handoff (H-1 to H-5, for the same two filers and under the same rule: this
document edits no row) are in Appendix A.3.7.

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
7. Staging, slot and bank changes (§5.3 C1–C3, §5.4): what is staged and what the core computes must be
   **bit-identical** to the unmodified run at the same seed. The trim, the slot and the bank change where bytes
   live, not what they are: compare the staged real rows through the masked normaliser, and compare the core's
   stage-1 and stage-2 latents byte for byte with the bank on and off.
8. A residency change names its lifecycle: which call demotes, which call hydrates, and which row of the §5.5
   table and which P0-6 assertion prove it. An `offload.py` edit beyond §2.5's `profile()` patch needs an owner
   ruling first.
9. Before any `git commit --only <file>`: `git status --porcelain` and `git diff --stat -- <file>`. `--only`
   commits the whole file; §8.1 names the files where that takes another agent's hunks.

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

**LTX 2.5 hybrid floor.** 18.15 GiB / 1.41 s = 12.9 GiB/s on the 2026-10-30 receipts; after `17623ad`, 18.15 GiB / 0.98 s = 18.5 GiB/s (Z-112's 02:09 receipt). Compute at 640x384x17f ≈ 2 × 22 B ×
720 tokens ≈ 32 TFLOP/forward ≈ 0.3 s — stream-bound. Post-residency: (18.15 − 10.25) GiB →
0.61 s transfer + 0.3 s compute ≈ 0.9 s/step bound at 12.9 GiB/s (hypothesis; Python overhead sets the legacy
delta). Measured after `17623ad` with no residency change: 0.98 s per pass at stage 1 and 1.07 s at stage 2; Appendix A.2 derives the bank's passes at 0.47–0.67 s.

**FL2VA 124f / FastH3 175f.** 10.222 s = 4.41 flash + 5.35 GEMM + 0.46 other (Z-153 ledger);
sparse removes ~4 s → ~6.2 s (−39%). FastH3: 8.4 s of 11.655 s is int8 GEMM at 86–106 TOPS
against a 101–109 TOPS instruction peak — no kernel lever; the −9% is route promotion
(11.655 native vs 12.8 legacy VSA). int8 WMMA (125–128 TOPS) is not faster than bf16 WMMA
(121–128 TFLOP/s) on gfx1100, so W8A8 is not a lever either.

## Appendix A.2 — v4 derived arithmetic and executed checks

The arithmetic above is A.1; what v4 added is below.

**Executed checks (2026-10-31 02:40, read-only, `Temp/v4_snippet_checks.py`): 47 / 47 pass.** 13 profile-patch cases and
the pool-sum check (14), 14 residency behaviour checks (stub torch, fake manager), 19 stage-4 checks against
the live `ci_check.py` (the real tree, a synthetic copy of `backend/app` carrying every v4 identifier, 8
rejected forms, 9 accepted forms). The synthetic tree is `Temp/ci_synth_v4` (gitignored). The assembler of this
document re-ran the script and stopped on any failure. It also re-derived the receipt figures this plan quotes
(96 comparisons against `outputs/receipts`: pass times and their means, the outside-core
arithmetic, cache stamps, peaks, digests, stalls before `cold_load`), the order and messages of the commits it
names, and the BOARD states its narrative assumes; a mismatch stops the build.

**The §2.5 patch, per case** (`pool = 9,600` on 24 GB; the check script executes the patch text itself, not a
copy):

| Card / profile / pipe | `transformer` | `transformer2` | Sum of Wan plans |
|---|---|---|---|
| 24 GB, Profile 4 or 2, LTX-shaped | 10,500 | — | — |
| 24 GB, Profile 4 or 2, Wan 2.2 | 4,800 | 4,800 | 9,600 (v3: 15,750) |
| 24 GB, Profile 1, 3 or 5 (any pipe) | 1,200 (stock) | `*` = 3,000 (stock) | stock |
| AMD 16 GB, Profile 4, LTX-shaped | 4,300 | — | — |
| AMD 16 GB, Profile 4, Wan 2.2 | 2,150 | 2,150 | 4,300 |
| 12 GB card, no CUDA, VAE-only pipe | stock / stock / `{}` | | |

**Wan per forward at the three P0-2 arms** (13.88 GiB per expert, 12.9 GiB/s):

| Per-expert budget | Resident | Streamed per forward | PCIe time | Saving vs 4,800 |
|---|---|---|---|---|
| 4,800 MB | 4.69 GiB | 9.19 GiB | 0.71 s | — |
| 7,500 MB | 7.32 GiB | 6.56 GiB | 0.51 s | 0.20 s |
| 10,500 MB | 10.25 GiB | 3.63 GiB | 0.28 s | 0.43 s |

Against ≈7 s of compute per forward, the best arm saves at most ≈6% of a forward (derived), which is why the
Wan arms are guard-safety probes first (§4.2).

**Hydrate cost** (§5.2): 10,500 MB = 10.25 GiB / 12.9 GiB/s = 0.79 s; the stock 1,200 MB plan = 0.09 s.

**Native bank** (§5.4). Block bytes: 18.15 GiB / 48 = 0.378 GiB (387 MiB) as int8 rows; ≈0.78 GiB as BF16.
10,500 MB / 387 MiB = 27.1, so 26 bank blocks plus the standby slot; as BF16 block objects 10.25 / 0.78 = 13.
Decode of a bank block: (0.378 + 0.78) GiB through a 960 GB/s card ≈ 1.3 ms (derived; used as *d* = 0–1.2 ms).
Copy per block *h* = 0.378 GiB / 12.9 GiB/s = 29.3 ms on the 2026-10-30 receipts (baseline A). After `17623ad`
Z-112's quiet session (baseline B, `20261031-020913_z112_ring_quiet_pass.json`) measured steady passes of 0.979 s
at stage 1 (seven passes) and 1.069 s at stage 2 (three), which is *h* = 20.3 and 22.1 ms (≈ 18.6 and 17.1 GiB/s);
the commit's own 21–26 GB/s spans 15.6–19.3 ms on the host harness. Compute per block *c* = 0.3 s / 48 = 6.3 ms at
the stage-2 geometry (§A, FLOP floor, 720 tokens) and a quarter of that at stage 1 (180 tokens). Pass time
`T(R) = R·(c + d) + (47 − R)·h + c`, `T(0) = 48·h + c`, and *h* = (`T(0)` − *c*) / 48 on B. Per 11-pass job = ten
later passes (the first fills the bank): seven at stage 1 and three at stage 2 on B.

| Bank *R* | Meaning | A: `T(R)`, *d* = 0 / 1.2 | A: per job | B stage 1: `T(R)` | B stage 2: `T(R)` | B: per job |
|---|---|---|---|---|---|---|
| 0 | today | 1.413 s | — | 0.979 s | 1.069 s | — |
| 13 | v3's pool of BF16 block objects (no decode, so *d* = 0 applies) | 1.084 s | ≈ −3.3 s | 0.714 s | 0.841 s | ≈ −2.5 s |
| 20 | a smaller bank (≈8,100 MB) | 0.923 / 0.947 s | −4.7 to −4.9 s | 0.583 / 0.607 s | 0.730 / 0.754 s | −3.5 to −3.8 s |
| 26 | v4 bank, 10,500 MB | 0.785 / 0.817 s | −6.0 to −6.3 s | 0.470 / 0.501 s | 0.635 / 0.666 s | **−4.6 to −4.9 s** |

All rows were a hypothesis until Z-188 had receipts; it has them now, and A.3.3 sets the measured *R* = 28 pass
beside this table. B is the current baseline and A is kept because the board row
and v3 were written against it. *c* is a FLOP-floor estimate, so the model is most sensitive to it: on B at
*R* = 26 a single *c* = 6.3 ms for both stages gives −3.7 to −4.0 s per job and a doubled *c* −3.8 to −4.1 s;
on A a doubled *c* adds 0.17 s to a pass and moves the job figure to ≈ −4.6 s. Hence the −3.7 to −4.9 s per job
that §5.4 carried (superseded by the measurement in A.3.3). `Temp/bank_model.py` reproduces every number here from
the two receipts.

**Stacking** (§5.3 C1), measured: 4,112 / 2,014 / 1,034 ms for the concatenation loop at 1,024 / 512 / 256
tokens against 1,002 / 406 / 137 ms preallocated; one call per staged file (one in the receipts' jobs, two with
the Studio's default negative).

**Staged size.** 1,024 × 3,840 × 49 × 4 B = 770.7 MB per tensor untrimmed; 3,840 × 49 × 4 B = 0.75 MB per real
token trimmed (60 tokens ≈ 45 MB).

## Appendix A.3 — The analytical handoff of 2026-10-31, checked against the tree and the Z-188 receipts

Read-only: no lease, no code touched, no board row edited. The handoff (`zethus-handoff.md`: four tickets T1–T4, seven
statements not to propagate and two corrections to its first round) gives its figures as model predictions and asks that
the arithmetic be treated as the claim. Every figure below was recomputed by `Temp/handoff_verify.py` (scratch,
gitignored; it reads this plan's inputs and `outputs/receipts/` only and prints each number quoted here). The handoff's
baseline is the no-bank ring of `17623ad`. Z-188 has landed since and the bank is on by default, which moves most of its
magnitudes (A.3.3) and leaves the order of its conclusions standing.

### A.3.1 What reproduces (derived)

| Handoff figure | Recomputed |
|---|---|
| T1: 11 × 48 = 528 copies × 0.378 GiB = 199.584 GiB per job; bytes −50% 5.359–5.834 s, transfer to 28 GiB/s 3.590–4.541 s, to 24 GiB/s 2.402–3.353 s; crossover `B* > 2B`; *B* = 18.6 / 17.1 GiB/s = 63.5 / 58.3% of the 29.344 GiB/s line rate | exact, from *h* = 20.3 / 22.1 ms |
| T1: falsifier `c + d ≥ h`, boundary *c* ≥ 19.1–22.1 ms | exact (19.2 ms from the unrounded *h*) |
| T2: resident compute 291.2 + 491.4 = 782.6 ms at *R* = 26; DMA-active 13.5 / 22.1 = 61% and 15.75 / 20.3 = 78% | exact; at the live *R* = 28 the same prediction is 313.6 + 529.2 = 842.8 ms |
| T3: 517 = 11 × 47 against 528 = 11 × 48 (+2.13%); 0.979 s / 20.3 ms = 48.2 copies per pass | exact; the plan already counts 48 per pass (A.3.4) |
| T4: `B_packet = 29.344·P / (P + 20)` = 25.38 / 27.22 / 28.24 GiB/s at *P* = 128 / 256 / 512 B; `h_min` 14.89 ms at 128 B | exact |
| Round 2: floor 133.12 µs (127.8 MB at 960 GB/s); 639 GB/s at 200 µs; `B_stop` = 798.72 GB/s; int32 offset 31,951,871 (63,903,742 B as bf16); VGPR file 1,536 rows × 128 B = 192 KiB, full occupancy at ≤ 96 registers | exact; the stated 55–63 VGPRs leave 33–41 spare, not 31–41 |

**The do-not-propagate list, against the tree** (searched for each statement's phrases and numbers in `docs/`,
`backend/`, `native/`, `tools/`, `BOARD.md` and `MAILBOX.md`):

| # | Statement not to propagate | In the tree? | Where it stands |
|---|---|---|---|
| 1 | "Alternate rows are not 16-byte aligned" | no | false: a 5,120-wide bf16 row is 10,240 B = 640 × 16 = 80 × 128 |
| 2 | A residency lower bound of 3.7 s | yes: §5.4 (twice) and A.2 | corrected in place; A.3.2 (2) |
| 3 | Any `47h + c` form | no | the plan has `T(0) = 48·h + c`; A.3.4 |
| 4 | "Pinned memory is the likely fix for 63.4%" | no | A.3.2 (3): the ring's staging is consistent with the stage rates, and a pinned source is out by rule 4 |
| 5 | "At optimal transfer, residency is the only remaining lever" | no | at line rate stage 1 is still transfer-bound (12.9 ms against *e* = 8.8 ms), so fewer bytes still pay, and stage 2 is bounded by *e* = 17.4 ms, which residency does not touch (A.3.3) |
| 6 | "512 VGPRs per thread" | no | A.3.6 |
| 7 | "Rownorm at 66% of a 960 GB/s ceiling" | no | A.3.6 |

### A.3.2 What does not reproduce, or does not hold as stated

**1. T1's residency row, 4.1834–4.9634 s before the fill cost (derived; not reproduced).** The plan's model on Z-112's
receipt gives 4.551 s (*d* = 1.2 ms) to 4.863 s (*d* = 0) at *R* = 26 for the ten later passes, which is the −4.6 to
−4.9 s of A.2. A search over the plausible inputs (*h* from `T(0)/48`, `(T(0) − c)/48` or the rounded 20.3 / 22.1 ms;
*c* of 1.575 or 1.6 ms; *R* or *R* + 1 skipped copies; 7 + 3, 8 + 3 or 10 passes; *d* up to 3 ms) finds no combination
that gives both endpoints. The interval is exactly 0.780 s wide, which is 260 block activations (10 passes × 26) × 3.000
ms, so it reads as *d* running from 0 to 3 ms, but its upper end sits 0.1 s above this model's *d* = 0 value, so a second
input differs. Do not quote it until its inputs are stated.

**2. The 3.7 s lower bound.** Agreed, and corrected in place (§5.4, A.2): 3.7 is the sensitivity to one *c* for both
stages (−3.7 to −4.0 s), not a bound on the base case (−4.55 to −4.86 s). It is moot now that Z-188 measured less than
every derived figure (A.3.3).

**3. T2's `q_stage` and its staging verdict (derived; cross-checked against the stage rates in `17623ad`'s message).**
The bounce is this repository's own code. `HipContext::upload_async` copies each upload with `std::memcpy` into one of
four 16 MiB pinned slots (`native/backends/hip/include/zethus/hip/hip_context.hpp:118–119`; the copy is
`native/backends/hip/src/hip_context.cpp:447`) and queues `hipMemcpyAsync` from the slot (:448), so every H2D source is
already pinned and `q_stage` (runtime-staged bytes over payload) reads 0.0 by construction, whatever the host copy
costs. It cannot tell a pinned-direct path from this ring. The counters that can are host-side: time in the `memcpy`, in `event_synchronize` waiting for a free slot, and slots in flight per block (H-1). The
strain test (0.756 GiB of read plus write inside the 5.76–7.56 ms gap is 100–131 GiB/s) prices the whole bounce as
exposed time, but the ring overlaps it with the DMA. `17623ad`'s message gives the stages alone: the card's DMA 28.5 GB/s
(26.54 GiB/s), one host pass 31 GB/s (28.87 GiB/s), and 13.6 GB/s before the slot change against 14.9 GB/s for full
serialisation. With those, the quiet gateway's 18.52 GiB/s (18.15 GiB in 0.98 s) puts the host copy about 53% hidden:
≈ 6.2 ms of its 13.1 ms per block is exposed, which is the size of the 5.76–7.56 ms gap. Staging is therefore not
strained; the stage rates predict it. The commit's benchmark was throwaway and left no receipt, so this is a cross-check,
not a measurement. A pinned *source* stays out for a separate reason: Windows books pinned host memory as shared GPU
memory (rule 4; `pinnedMemory=False`), which is why the pinned footprint is the ring's 64 MiB and not the weights
(`hip_context.hpp:51–53` says so). The ring also costs up to 3 B of DRAM traffic per payload byte (host read, slot
write, DMA read), 55.6 GiB/s at the observed rate; whether that is near this machine's DRAM ceiling is unmeasured.

### A.3.3 Z-188 against the model: the handoff's baseline predates it

Z-188's job-level proof has run (six jobs, `outputs/receipts/20261031-09*_z188_bank_{stream,bank}_{0,1,2}_pass.json`; the
board reads jobs 1 and 2 of each arm) and the bank is on by default: `NATIVE_RESIDENT_BUDGET_MB` = 10,500 holds **28**
blocks of 370.1 MB (10,362 MB), not the 26 the handoff and A.2 assume. All six jobs produce byte-identical latents
(sha256 prefixes `6eb29dbb71c594cb` and `5ba62ab9f35e1ae1`); dedicated peaks are 2,525.5 MB without the bank and 12,893.5
MB with it. **Measured** (jobs 1 and 2 of each arm; per-pass CV 1–3%; mean CPU load 19–30% over the six jobs, recorded in
each receipt):

| | no bank | bank, *R* = 28 | gain | §5.4's model on this session's own no-bank passes (*d* = 1.2 to 0) | reached |
|---|---|---|---|---|---|
| stage 1 steady pass | 918.0 ms | 610.2 ms | 307.7 ms | 476–510 ms | 60–65% |
| stage 2 steady pass | 984.1 ms | 880.4 ms | 103.7 ms | 381–414 ms | 25–27% |
| ten later passes (7 + 3) | | | 2.46 s (all three jobs: 2.50 s) | 4.47–4.81 s | 51–55% |
| fill pass (the first) | 1,439 ms | 1,648 ms | costs 0.21 s (net per job 2.26 s) | 0 | |
| `denoise_ms` per job | 14,541 ms | 12,492 ms | 2.05 s | | |

**What the passes imply (derived).** A resident block costs `e = c + d` = **8.8 ms at stage 1 and 17.4 ms at stage 2**,
against the 1.6–2.8 and 6.3–7.5 ms §5.4 carried (3.2–5.6× and 2.3–2.8×). That holds whatever the split: *c* anywhere in
0–8 ms (stage 1) or 0–17 ms (stage 2) moves *e* by under 0.4 ms. The split itself is not identified. If *c* scales with
tokens (*c*₂ = 4·*c*₁) the pair solves to *c*₁ = 2.9 ms, *c*₂ = 11.5 ms and *d* = 5.9 ms; with a fixed per-block overhead
*a* it is *d* = 5.9 − *a*, so *d* is anywhere in about 1–6 ms. The no-bank passes give *h* ≈ 19.1 / 20.3 ms (19.8 / 18.6
GiB/s, 6–8% under Z-112's session). A streamed block pays the same device decode, so *e* also floors the cycle of a
streamed block: `max(e, h)`.

**T1's falsifier (`c + d ≥ h`).** Not tripped at either stage, but stage 2 is close: *e* / *h* = 46% at stage 1 and 86%
at stage 2. What a transfer lever can still reach at *R* = 28 is the 19 streamed waits above *e*: 195 ms (32%) of a 610 ms
stage-1 pass and 54 ms (6%) of an 880 ms stage-2 pass. The other 415 and 826 ms are block compute and decode, which no
transfer change touches.

**The levers again, seconds per job (derived).** Built from the identified *e* and *h* only, so the table holds for any
*c* / *d* split. No-bank column: all 11 passes stream (8 + 3). Bank column: the ten later passes (7 + 3), plus the fill
pass for the transfer and byte levers because it streams all 48 blocks; the fill overhead is held unchanged.

| Lever | Handoff | Re-derived, no bank | Re-derived, bank *R* = 28 (live) |
|---|---|---|---|
| Bytes −50% | 5.36–5.83 | 4.09 | 1.89 |
| Transfer to 28 GiB/s | 3.59–4.54 | 2.55 | 1.17 |
| Transfer to 24 GiB/s | 2.40–3.35 | 1.68 | 0.76 |
| Residency, *R* = 28 | 4.18–4.96 (*R* = 26, not reproduced) | 2.46 (measured) | taken; each further block 0.08 |
| One fewer pass (stage 1 / stage 2) | 0.98 / 1.07 | 0.92 / 0.98 | 0.61 / 0.88 |
| (*c* + *d*) −10% on every bank block | | | 0.32 |

**Reading (derived).** The handoff's order survives: byte reduction outranks transfer tuning, in its frame and on the live
default (1.89 s against 1.17 s for 28 GiB/s and 0.76 s for 24). The magnitudes do not. In the no-bank frame 4.1 s
replaces 5.4–5.8 s for two reasons: this session's *h* is 6–8% below Z-112's (0.3–0.7 s of the gap), and *e* floors
stage 2 at 17.4 ms however small *h* gets (1.0 s). On the live default bytes are worth 1.9 s per job. The table also
assumes *h* ∝ bytes and an unchanged *e*, so it is an upper bound: 98 of a block's 126 uploads are not int8 matrices
(`17623ad`) and carry per-call costs that a smaller format does not remove. What decides the next lever is the split of
*e*. If *d* ≈ 6 ms, the device decode moves 1.16 GiB per block (0.378 read plus 0.78 written, A.2) at ≈ 210 GB/s, a fifth
of the card's 960 GB/s, and taking it to 1.5 ms (≈ 830 GB/s) is worth 28 × 4.4 = 123 ms per pass, 1.2 s per job: the
order of the bytes lever, and a kernel instead of a format. If *d* ≤ 1.5 ms the bank is compute-bound and the levers are
the block's own matrix and attention work. (hypothesis; H-1 measures the split.)

### A.3.4 Counting conventions (T3, derived)

A job is 11 passes (8 at stage 1, 3 at stage 2) of 48 blocks. Without a bank it makes 11 × 48 = 528 copies: 48 per pass,
of which one is the idle first copy and 47 are the steady intervals the pass waits on (11 × 47 = 517). The pass is
`T(0) = 48·h + c`; `T(R) = R·(c + d) + (47 − R)·h + c` holds for *R* ≥ 1, and at *R* = 0 it would give `47·h + c` and
lose the idle copy (0.979 s / 20.3 ms = 48.2 copies per pass confirms the 48). A per-job saving counts the ten later
passes (7 stage 1, 3 stage 2) because the first pass fills the bank; a quoted figure says whether the fill pass (+0.21 s
measured) is in it. With a bank of *R* blocks a job makes 48 + 10·(48 − *R*) copies (*R* = 28: 248 of 528).

### A.3.5 The transfer ceiling (T4, derived)

29.344 GiB/s is the 128b/130b figure for 16 GT/s over 16 lanes. Packet overhead is a second term,
`B_packet = 29.344·P / (P + 20)`: 25.38 / 27.22 / 28.24 GiB/s at *P* = 128 / 256 / 512 B, so `h_min` for 0.378 GiB is
14.89 / 13.89 / 13.38 ms (12.88 ms at line rate). A target stated as a share of line rate has to name its payload size.
The card's DMA alone was measured at 26.54 GiB/s (`17623ad`'s message), above the 128 B ceiling, so 128 B is not what
this host's DMA runs at. The practical band is about 26.5 to 28.2 GiB/s, and the 28 GiB/s lever above sits at the top of
it.

### A.3.6 Kernel notes (round 2; `backend/engine/shared/kernels/rownorm_triton.py`)

- **Bandwidth.** The in-place working set is 63.9 MB (6,240 × 5,120 bf16), 127.8 MB of traffic, so 0.2 ms is 639 GB/s. The
  card's 96 MB Infinity Cache is larger than the working set, so a pass may never reach GDDR6, and 639 GB/s is a share of
  960 GB/s only if the traffic does go to memory (the floor is then 133.12 µs). A bare copy of the same 63.9 MB on the
  card calibrates it. `B_stop` = 798.72 GB/s is the copy bandwidth at which the kernel's 639 GB/s is 80% of the copy; a
  copy at or below it leaves nothing worth chasing, and the kernel stays as it is. State the memory level with any
  bandwidth figure for this kernel. The prize is small either way: 3 calls × 40 blocks × 0.2 ms = 24 ms of a ≈ 7 s Wan
  forward (0.34%), so the copy earns a lease slot only beside a session that is running anyway.
- **Registers.** RDNA3 addresses 256 VGPRs per thread, not 512; a SIMD's file is 1,536 wave32 rows (192 KiB), so 16
  resident waves take at most 96 registers each. The handoff's estimate puts a five-chunk rownorm at ≈ 55–63 VGPRs, so
  chunking is blocked by the numerics rule alone, not by registers: the file's docstring promises agreement to the last
  16-bit ulp except where a reduction order flips a rounding tie, and a chunked sum changes the order. A
  register-pressure ticket on this kernel has nothing to find. (1,536, 192 KiB and 96 are re-derived;
  the 24-register allocation step and the 55–63 estimate are the handoff's.)
- **int32 row index.** `row = tl.program_id(0).to(tl.int64)` could become int32 for this shape: the largest element offset
  is 6,239 × 5,120 + 8,191 = 31,951,871 elements (63,903,742 B as bf16, 33.6× under 2³¹ − 1 even counted in bytes), and
  the pointer bases stay 64-bit. It is not safe for the kernel in general: `_gate` accepts any row count with
  C ≤ 16,384, so the change needs `x.numel() + triton.next_power_of_2(C) <= 2**31 - 1` in `_gate` (otherwise the
  PyTorch chain runs) and a device A/B with bit-identical outputs at 6,240 × 5,120 and a refused shape. The expected gain is zero. **Not applied**: the file is
  vendored (one commit, the vendoring), no lease was taken and there is nothing to win (H-4).

### A.3.7 Proposed rows (for the coordinator and the QA gatekeeper; this document edits no board row)

Lanes do not edit `BOARD.md` (`docs/SWARM_PROTOCOL_V2.md`); these are proposals, in the manner of §8.2, and change no
ratified decision.

| # | Proposed row | Gate and expected value |
|---|---|---|
| H-1 | **Re-baselined capture** (T2, rescoped). One A/B at `resident_budget_mb` 0 and 10,500 (*R* = 28) on the Z-188 workload, using `native/tools/gateway_session/bank_session.ps1`, under a lease or as a `zethus.gpu-job/1` job, with the quiet window and CPU load recorded. Counters: (1) GPU timestamps around each block's decode and compute, split by stage, which separates *e* into *c* and *d*; (2) host side in `HipContext::upload_async`: `memcpy` time, `event_synchronize` wait and slots in flight per block, which replaces `q_stage` (0.0 by construction); (3) copy-engine DMA-active share per streamed block (the handoff predicts 61–78%) | Pre-registered, from A.3.3: latents byte-identical to the six Z-188 jobs; steady passes 0.92 / 0.98 s (no bank) and 0.61 / 0.88 s (*R* = 28) within 3%; *e* = 8.8 / 17.4 ms; peaks 2,525.5 / 12,893.5 MB; spill 0.0. The timing events must cost under 1% (A/B with them off). Its result decides H-2 and H-3 |
| H-2 | **Byte reduction of the streamed blocks** (T1). Research row until H-1: which format halves the streamed payload and what it costs in quality, under §9's gates | Value on the live default ≈ 1.9 s per job (derived; *h* ∝ bytes and *e* unchanged make it an upper bound), against 5.4–5.8 s in the handoff's pre-bank frame (4.1 s re-derived). Needs the owner's ruling on quality. Open it only if H-1 leaves transfer-reachable time at stage 2 (6% of the pass today) |
| H-3 | **Bank decode cost *d*** (conditional on H-1). If H-1 puts *d* at 3 ms or more, a device decode closer to the card's bandwidth | ≈ 28 × (*d* − 1.5) ms per pass, ≈ 1.2 s per job at *d* = 5.9 ms (hypothesis). Closes unopened if *d* ≤ 1.5 ms |
| H-4 | **Rownorm: leave it.** Optional, beside any session that is running: a bare 63.9 MB device copy to settle `B_stop`; the int32 change with its `_gate` guard (A.3.6) | At most 0.34% of a Wan forward; no speed claim; bit-identical outputs if the change is made |
| H-5 | **More resident blocks** (derived; not in the handoff). Each further block is worth ≈ 0.08 s per job (10.3 ms per stage-1 pass, 2.9 ms per stage-2 pass). P0-7's headroom rule (non-bank peak 2,531 MB + 1,024 MB safety against the 18,828 MB ceiling) leaves room for about 15,273 MB, or 41 blocks | +13 blocks ≈ +1 s per job before the fill pass grows. 10,500 MB is the cap the owner set (Z-188 row), so this is a ruling, not a tuning step. Gate: byte-identical latents, spill 0.0 and the peak under the cap at the largest geometry the route accepts |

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

### C.2 v4 additions (sources read for this revision)

The list above is C.1 (v3's sources). Its line numbers date from 2026-10-30 and have drifted. Every `file:line` in v4 was resolved
from the files on disk at 2026-10-31 02:40 (HEAD `74265a0` plus the dirty tree) at generation time and sits next to its
symbol name; when a line has moved, grep the symbol.

- **mmgp (vendored 4.4.1):** `offload.py` — `profile`, `unload_all`, `ensure_model_loaded`, `_pre_check`,
  `gpu_load`, `hold_blocks`, `release_held_blocks`, `tune_preloading`, `_configure` (`requested`), the default
  `cotenants_map`, `can_model_be_cotenant`, `_drops_pages`, `_drop_mapped_pages`, `model_budgets_mb` (the Z-183
  stamp); `experts.py` / `expert_banks` (unused by the app's pipes).
- **Bridge / worker:** `engine_bridge.py` — `PipelineCache` (`demote`, `release_all(policy)`, `ensure`,
  `release`; Z-185 commit 1, `93ae34d`), `_hybrid_flush_policy`, `_flush_worker_vram(policy)`,
  `stack_text_states`, `_encode_text_only`, `_encode_text_hidden_states_worker`, `hybrid_prestage`,
  `_PrestageClock`, `memory_manager_stamp`, the loaders' handle dicts, the Z-185 commit 2 helpers
  (`_text_cache_*`, `_effective_guidance`; `2aca531`), commit 3's `effective_negative` hunk (`de5dba6`) and the
  JSON-canonical key (`ca408a4`); `h3_hybrid.py` (`encode_prompt_standalone`, `h3_prestage`);
  `worker.py` (`_maybe_idle_unload`, `_idle_demote`, `_prewarm_family`, `_manual_unload`, the guard);
  `rocm_pacing.py` (`offload_manager`); `config.py` (`IDLE_DEMOTE_TIMEOUT_S`, `HOST_RAM_MIN_FREE_GB`).
- **H3 pipeline:** `backend/engine/models/minimax_h3/pipeline.py` (`_budget = 0`, `_use_transformer`,
  `_use_shared_components`, `_encode_prompt`, `TextEncoderCache`), `rocm_tuning.py` (`_offload_manager`).
- **Wan:** `backend/engine/models/wan/any2video.py` (preload gate, `preload_model_async`, `wait_preload`).
- **Native:** `ltx25_joint_model.cpp` (`stream_blocks`, the lazy block), `ltx25_block.cpp` (`prefetch`,
  `activate`, `prefetch_branches`), `ltx25_pipeline.cpp` (`read_staged_text`, `sample_vram`, `cold_load`),
  `ltx25_text.cpp` (masked normaliser, `left_padding_length`), `ltx25_stage_ops.cpp`
  (`q6k_cache_budget_bytes`), `h3_pipeline.cpp` (`read_float_tensor`, `read_staged_job`), `ipc_engine.cpp`
  (`validate_two_stage_job`, `queue_settings`, `run`), `ipc_server.cpp`, `ipc_messages.cpp`,
  `ipc/messages.hpp`, `ipc/engine.hpp`, `backend_host.hpp` (`DeviceInfo`), `ltx25_pipeline_plan.json`,
  `native/qualification/ltx25_uncensored.json`; Python side `ipc/messages.py`, `ipc/native_client.py`,
  `ipc/mock_core.py`, `ipc/proto/zethus_ipc.proto`.
- **Tools:** `tools/ops/ci_check.py` (`check_memory_profile`), `tools/ops/probe_hybrid_prestage.py` (sections J and K),
  `tools/ops/probe_demote.py`.
- **Coordination:** `MAILBOX.md` msg-025 to msg-032, WorkBuddy's Z-184 note of 01:48, Cursor's note of 01:57
  (Z-179 Item 4, the Z-112 acquire intent), Agent-Lead-QA's note of 02:08 (the cache-key find, Z-194), the
  01:08–01:20 notes (Z-153, Z-185 commit 1, Z-184), ZCode-1's Z-185 DONE letter (02:18) and Z-193 note (02:19),
  Cursor's Z-112 release receipt (02:21), Argon's msg-031 (02:27: Z-112 closed, Z-195 opened, the queue),
  OpenCode's ACK of it (02:32: Z-195 claimed), DeepSeek-Harness's device-arm letter (`c0d2664`), msg-032 and
  `docs/SWARM_PROTOCOL_V2.md` (the Z-196 pilot, 02:32), `BOARD.md` rows Z-112, Z-179, Z-183 to Z-189 and Z-193 to
  Z-196, `gpu_lease.py status` (read-only), `git status --porcelain` and `git log` at 2026-10-31 02:40.
- **Scratch of this revision** (all under the gitignored `S:\Zethus\Temp\`, never in the repo):
  `v4_snippet_checks.py` (the 47 checks), `bench_stack_text_states.py` (the stacking measurement),
  `bank_model.py` (the §5.4 time model evaluated on the receipts of 2026-10-30 and Z-112's quiet session),
  `v4parts/` (section sources and the three code snippets: `profile_patch.py`, `residency.py`,
  `config_add.py`), `v3_plan.md` (the v3 snapshot), `build_v4_plan.py` (the assembler that resolved the anchors,
  re-derived the receipt figures and checked the board and commit chain before it wrote this file), and the
  one-off receipt readers `check_passes.py`, `check_first_step.py`, `check_core_vram.py` and
  `check_outside_core.py` / `check_outside_core2.py` (read-only; the assembler's receipt comparisons re-derive
  their figures, so the readers are not needed to reproduce the document).
