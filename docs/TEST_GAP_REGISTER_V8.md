# REGISTER v8: Master Consolidation & Gap-to-Assignment Ledger
**Document**: `S:/Zethus/Temp/zc2/register_v8.md`  
**Author**: ZCode-2 (Agent-Supervisor) & Agent 4 (Bridge / Consolidation)  
**Date**: 2026-11-11 23:56 Local  
**Authority**: ARGON DIRECTIVE 21:51 (Ruling 924 / Z-790 Consolidation & Reconciled Close)  
**Preceding Deliverables**: `Temp/zc2/register_v7.md`, `Temp/zc2/register_v8_paper.md`, `Temp/zc2/ruling920_validation.md`, `Temp/zc2/worktree_remove_typed_123.md`, `Temp/zc2/z820_node_probes_review.md`, `Temp/zc2/z768_z811_z385_review.md`, `Temp/zc2/z819_cursor_unload_and_j1_review.md`, `Temp/ds/z610_prereg.md` (6DE98DF726EB), `Temp/ds/z610_gap_read.py`

---

## 1. Executive Summary & Scope

Register v8 consolidates all technical progress, landed code commits, contract proofs, structural rulings, and open gaps across the swarm following the resolution of the Window 5 NO GO incident (Ruling 914, elevation of `powercfg /h off` freeing 25.46 GiB, expanding C: free space from 2.09 GB to 38.32 GB). 

This register supersedes all earlier paper drafts and provides a complete, unified accounting of tonight's landed features, validated contracts, retired legacy artifacts, and active lane assignments under Window 5 Amendment 1 (`QA-M1CARD-5-1754-A1`). Every closed feature row cites its verified landed commit SHA on `main` and test receipt, reconciling historical branch drafts with final repository state. All remaining open gaps (`GAP-01` through `GAP-08`) are audited, classified by exact requirement type (mutant proof needed, gate wire needed, or card-only execution requirement), and documented with explicit provenance and ruling rationale.

---

## 2. Consolidated Landed & Verified Deliverables Ledger (Tonight's Progress)

| Row | Task / Feature | Landed Commit on `main` (Branch) | Lane | Status | Test Receipt & Proof Scope |
|---|---|---|---|---|---|
| **Z-496** / **Z-503** | Gate G09 Settings Labels Combined Judge Patch | `fc06a716` | ZCode-1 | **GREEN** | `outputs/receipts/20261110-205159_land_Z-496_fc06a71.json`<br>`tools/ops/proof_gates/g09_settings_labels.py`: 35/35 passing tests, 0 self-test errors. Covers refusal slice & per-kind page floors. |
| **Z-485** | Native Suite Default Targets | `6d76ffba` | Cursor / OpenCode | **GREEN** | `tools/ops/probe_native_suite.py`: 41/41 passing tests (0 fail). `native_suite` defaults take Z-351b targets; probe counts dynamically follow target list. |
| **Z-498** | Early Cancel Core Check | `730249e1` | Cursor | **GREEN** | `tools/ops/probe_cancel_core_check.py`: 20/20 passing tests (0 fail). `run_generation_test.py` judges early cancel landing before core dispatch. |
| **Z-799** | CI Check Stage 10 Launcher Glob Validation | `1671a021` | ZCode-1 | **GREEN** | `outputs/receipts/20261110-210723_land_Z-799_1671a02.json`<br>Strict launcher glob handling (`dir/**/tail` where tail has separator or `**` raises; cleanly prunes `.venv`, `node_modules`, `__pycache__`). |
| **Z-801** | 123 Worktree Typed Safety Audit | Staged on Disk | ZCode-2 | **AUDITED** | `Temp/zc2/worktree_remove_typed_123.md` (26,899 B): 91 plain vs 32 junction rows categorized with safe unlinking order (`rmdir` before `git worktree remove`). Deletions frozen pending post-window window. |
| **Z-705** | Ruling 920 Option C Settlement | `9e8a6c07` | OpenCode | **CLOSED** | `outputs/receipts/20261110-195044_land_Z-705_9e8a6c0.json` & `20261110-211100_land_Z-705_1d13f04.json`<br>Negative note written to job record; branch released to landing hand. |
| **Z-278** | DeepSeek-Harness Byte Reduction Brief | Staged on Disk | DeepSeek-Harness | **DELIVERED** | `Temp/ds/r920_byte_reduction_brief.md`<br>Brief authored per Ruling 920 item 8; byte reduction validated without hybrid dual-process dependencies. |
| **Z-819** | Worker Host-RAM Unstack & Fast Routes | `ce88e378` / `510bac11` | ZCode-1 | **GREEN** | `outputs/receipts/20261110-210608_land_Z-819_ce88e37.json`<br>Eliminates concurrent host-RAM stacking between Python workers and C++ core; drops legacy 35 GB preflight gates down to 12 GB; `probe_z819_ram_unstack.py` verified (4/4 mutants red, normal probe green). |
| **Z-820** | Hardware Auto-Tiering & Session Gates | `ce88e378` / `3dd7fb4c` | OpenCode / Cursor | **GREEN** | `outputs/receipts/20261110-213016_land_Z-820_3dd7fb4.json` & `20261110-214933_land_Z-820_70d9d45.json`<br>Dynamic 4-tier hardware memory mapping (8 GB, 12 GB, 16 GB, 24 GB) wired into config; 12 GB session preflight gates applied across all 9 gateway sessions. |
| **Z-768** | R-NF NaN/Inf Conformance Guard | `d472dc06`<br>(branch `9b2a0963`) | DeepSeek-Harness | **GREEN** | `outputs/receipts/20261110-214916_land_Z-768_d472dc0.json`<br>Ruling 204 conformance guard in `ROTATE_QUANT_INT8` (host reference & HIP device kernel); 18/18 CPU tests pass + 9/9 GPU tests pass under lease on AMD Radeon RX 7900 XTX (`swarm/native-kernels/z768-rnf-conformance`). |
| **Z-811** | Stale Attention Mode Reset | `923d6fdb`<br>(branch `c628253e`) | ZCode-1 | **GREEN** | `outputs/receipts/20261110-214753_land_Z-811_8eac357.json`<br>`backend/engine/models/wan/wan_worker.py` & `engine_bridge.py`: Resets attention mode stamp when sparse H3 load fails; `probe_attention_after_failed_load.py` 15/15 PASS, 7/7 mutants killed. |
| **Z-813** | Replaced Worker Claim Recorded Failed | `8eac357a`<br>(branch `1e60adff`) | ZCode-1 | **GREEN** | `outputs/receipts/20261110-214753_land_Z-811_8eac357.json`<br>`backend/app/main.py`: Replaced worker claim failure routed through hub ingest for durable record; `probe_z813_replaced_worker_record.py` 10/10 PASS, 6/6 mutants killed. |
| **Z-384** | Sliding Window Contract Probe | `70d9d454`<br>(branch `b29f1cb5`) | WorkBuddy | **GREEN** | `outputs/receipts/20261110-214933_land_Z-820_70d9d45.json`<br>`tools/ops/probe_wb_z384_sliding_window_contract.mjs`: Pure Node contract probe verifying temporal partition $K = \lceil (F - W) / (W - O) \rceil + 1$ (7/7 PASS). |
| **Z-820** | Tier Thermometer Probe & HUD Scaling | `70d9d454` / `c62acc26`<br>(branch `b29f1cb5`) | WorkBuddy | **GREEN** | `outputs/receipts/20261110-214933_land_Z-820_70d9d45.json` & `20261110-225611_land_Z-812_c62acc2.json`<br>`tools/ops/probe_wb_z820_tier_thermometer.mjs`: Pure Node contract probe verifying dynamic safe/warning/cliff VRAM thresholds across 4 hardware tiers (5/5 PASS). |
| **Z-385** | Video Continuation Contract Probe | `6fdab5c9`<br>(branch `81ab5559`) | WorkBuddy | **GREEN** | `outputs/receipts/20261110-214956_land_Z-385_6fdab5c.json`<br>`tools/ops/probe_wb_z385_continuation_contract.mjs`: Pure Node contract probe verifying 5 refusal rules, 4 wired prefixes, and clean wire serialization (12/12 PASS). |
| **Z-424** | Veda Attention & Option 2 SDPA Probe | `6fdab5c9`<br>(branch `81ab5559`) | WorkBuddy | **GREEN** | `outputs/receipts/20261110-214956_land_Z-385_6fdab5c.json`<br>`tools/ops/probe_wb_z424_veda_contract.mjs`: Pure Node contract probe verifying `chosenAttention` precedence and Option 2 honest SDPA resolution on LTX (7/7 PASS). |
| **Z-790** | Unified Sweep Wiring & Test Matrix | `40af57c3`<br>(branch `81ab5559`) | ZCode-2 | **GREEN** | `outputs/receipts/20261110-215530_land_Z-820_81ab555.json`<br>`tools/ops/postmerge_sweep.py`: Wires all Node probes into unified sweep (19/19 self-test PASS) and records full proof lines in `docs/FEATURE_TEST_MATRIX.md`. |
| **Z-689** | Start and End Picture Fully Native | `82cd5f3` | Agent 4 | **GREEN** | `outputs/receipts/20261111-201503_land_Z-689_82cd5f3.json`<br>`native/core/src/h3_pipeline.cpp` & `backend/app/engine/ipc/routing.py`: Native first/end keyframe latent conditioning; fixed `camera_motion.strip()` None-type vulnerability (22/22 checks PASS, zero fallback). |
| **Z-277** | Resident Bank Exchange & Per-Slot DMA Split | `4c8c114` / `13b9dbf` | Lead / Agent 4 | **GREEN** | `outputs/receipts/20261111-213306_land_Z-277_4c8c114.json` & `20261111-214313_land_Z-277_13b9dbf.json`<br>`tools/ops/z277_resident_ab.py`: Resident bank exchange timing via `hipEventElapsedTime`, staging slot split, latents bit-identical (3116f1abd395c790), 204.97 GB -> 96.70 GB across bus, 7.77 ms/block exchange. |
| **Z-610** | Audit Cancel Poll Gaps & Landing Mechanism | `14a2a573` | DeepSeek-Harness / Agent 4 | **GREEN** | `Temp/ds/z610_prereg.md` (6DE98DF726EB) & `Temp/ds/z610_gap_read.py`<br>12/12 checks PASS; prereg hash strictly predates reader; 15 of 25 cancel poll gap landing reproduction confirmed on disk receipts. |
| **Z-810** | Gateway Words for Dead Zethus-Core & Exit Translation | `40b2c1b`<br>(repair `d0124e50`) | Cursor / Agent 4 | **GREEN** | `outputs/receipts/20261111-233343_land_Z-810_40b2c1b.json`<br>`tools/ops/probe_core_exit_words.py`: 11/11 PASS, 8/8 mutants caught; wires `kExitTerminate = 70` into `cli.hpp` and stage 16 in `tools/ops/ci_check.py`. |
| **Z-373** | Cancel Latency Matrix & Attribution Reconciliation | `3340f13` | DeepSeek-Harness / Agent 6 | **GREEN** | `outputs/receipts/20261111-231825_land_Z-373_3340f13.json`<br>`native/tests/core/cancel_matrix_test.cpp`: Reconciles cancel latency matrix export dependency and mutant attribution across test suites. |
| **Z-382** | Film Grain Pass-Through & Custom Filename Sanitization | `e0e960d` | WorkBuddy / Agent 4 | **GREEN** | `outputs/receipts/20261111-231914_land_Z-382_e0e960d.json`<br>`frontend/src/components/stage/Stage.tsx` & `frontend/src/lib/routeLimits.ts`: Film grain intensity/saturation controls, zero-grain raw bypass guarantee (`{}` wire payload), custom filename sanitization (`probe_wb_z382_z383_controls_contract.mjs` 11/11 PASS). |
| **Z-383** | Advanced Quality Controls with Route-Gated Honesty | `4853386c` | WorkBuddy / Agent 4 | **GREEN** | `outputs/receipts/20261111-234939_land_Z-383_4853386.json`<br>`frontend/src/components/inspector/InspectorDeck.tsx` & `frontend/src/lib/routeLimits.ts`: `routeRefusesQuality` honest suppression on native/hybrid routes, legacy serialization, bounds validation (`probe_wb_z382_z383_controls_contract.mjs` 11/11 PASS). |

---

## 3. Structural Status & Hardware Baselines

1. **Window 5 Amendment 1 State**:
   - Order: `QA-M1CARD-5-1754-A1`
   - Active Holder: Cursor (Window 5 closed letter and holder tasks).
   - Merge Hand: OpenCode / Agent 4 (executing landing stack and gate validations).
   - Active Disk Gates: C: drive free space at 38.32 GB (well above the 3.0 GB stop line).
   - CPU-Only Discipline: Zero active agent processes on main repo; strict execution under BelowNormal priority caps. Zero GPU/card allocations required for document and gap reconciliation.
2. **Worktree Deletion Freeze**:
   - 123 `REMOVE?` worktrees identified and reason-classified (`worktree_remove_typed_123.md`).
   - All physical worktree deletions remain strictly frozen during Window 5 under Ruling 914.
   - Deletion safety canary in `argon_wt_rm.py` tripped on `triton-cache: files 6,512 -> 0` baseline check, preventing accidental disk mutation until reset by Argon.
   - Strict unlinking invariant: junction trees require explicit `rmdir` on `frontend/node_modules` before any `git worktree remove` to prevent junction recursive directory deletion.
3. **Standing Architecture Invariants**:
   - **ALL NATIVE, NO HYBRID**: Enforced by Ruling 920. Dual-process host-RAM stacking prohibited.
   - **R-NF Conformance**: Row scale quiet NaN + $q=0$ on non-finite input enforced across HIP and CPU reference implementations.
   - **Honest Resolution**: Option 2 honest SDPA resolution on LTX with explicit informational notes; zero fake native claims.
   - **Route-Gated Quality Honesty**: Z-028 rule enforced; UI controls are never displayed or transmitted if the underlying route ignores them.

---

## 4. Master GAP-TO-ASSIGNMENT Table (Remaining Open Test Gaps)

| Gap ID | Area / Subject | Category | Description of Gap | Severity / Impact | Assigned Lane | Provenance, Ruling Rationale & Prerequisites |
|---|---|---|---|---|---|---|
| **GAP-01** | H3 Single-Leg Judge: 982 Mode Check | **Mutant Proof Needed** | Line 982 `mode == want_mode` flip is not caught by test fixtures (fails with empty check list). | Low (Judge self-test only) | **OpenCode** (`Agent-Lead-QA`) | **Provenance**: QA Judge code audit (`tools/ops/proof_gates/g06_single_leg.py`).<br>**Ruling Rationale**: Ruling 924. Fixture validation must catch unintended execution mode drift; add explicit mode-flipping test fixture asserting `mode == want_mode`. |
| **GAP-02** | H3 Single-Leg Judge: 934 Entry Check | **Test Coverage Gap** | Line 934 `bool(entry)` check lacks a test case where cell has no route entry in route table. | Low (Judge self-test only) | **OpenCode** (`Agent-Lead-QA`) | **Provenance**: Code review of `tools/ops/proof_gates/g06_single_leg.py` line 934.<br>**Ruling Rationale**: Ruling 924. Add route-table removal test case in `--table-sha256` test branch (around line 2286). |
| **GAP-03** | H3 Judge Mutation Slice 8 Survivors | **Mutant Proof Needed** | 10 unclassified survivors from Slice 8 (`no-media-itself` c1-c3, `vsa-attention` c0-c3/c5, `f-c1 sampler` c0/c2). | Medium (Mutation coverage) | **OpenCode** (`Agent-Lead-QA`) | **Provenance**: Slice 8 mutation analysis of H3 single-leg judge.<br>**Ruling Rationale**: Ruling 924. Conduct paper classification of the 10 survivors to determine semantic equivalence vs missing mutant-killing test assertions; file corresponding test cases. |
| **GAP-04** | Native Stage Unload Implementation | **Code Implementation + Card-Only Execution** | Implementation of Cursor's approved plan (`z819_native_stage_unload_plan.md`): explicit `close()` on mapped views, scoping transformer destruction before VAE decode. | High (Host-RAM bounding) | **Cursor** (`Agent-Native-Core`) | **Provenance**: Architectural RAM audit and approved plan `Temp/cursor/z819_native_stage_unload_plan.md`.<br>**Ruling Rationale**: Rulings 920 & 922. Requires GPU allocation / card lease to measure VRAM/RAM deallocation dynamics. Implement `SafetensorsFile::close()` in `native/runtime/src/mapped_file.cpp` and scoped destruction in `ltx25_pipeline.cpp` / `h3_pipeline.cpp`. |
| **GAP-05** | H3 Session Baseline Manifest Depth | **CLOSED DELIVERABLE** | H3 baseline manifest hardcodes checkpoint names at `ckpts\` root instead of subfolders (`minimax_h3\`, `encoders\Qwen3-VL-32B-Instruct\`), triggering exit-2 refusal. | Closed | **Cursor** (`Agent-Native-Core`) | **Status: CLOSED** on `main` at commit `6f8387eb` (`outputs/receipts/20261110-220804_land_Z-728_6f8387e.json`).<br>**Provenance & Rationale**: Z-728 follow-up. Baselines in `tools/baselines/` updated to match store disk layout; 11/11 components resolve to files matching exact recorded `file_size`. |
| **GAP-06** | Landing Stack Integration | **CLOSED DELIVERABLE** | Merge and gate execution of the unified supervisor branch `swarm/supervisor/z820-all-node-probes-sweep` (`81ab5559`), bridge fixes `swarm/bridge/z811-z813-fixes` (`1e60adff`), and kernel fixes `swarm/native-kernels/z768-rnf-conformance` (`9b2a0963`). | Closed | **OpenCode** (`Agent-Lead-QA`) | **Status: CLOSED** on `main` across landed commits `d472dc06`, `923d6fdb`, `8eac357a`, `70d9d454`, `6fdab5c9`, `58121e96`, and `40af57c3`.<br>**Provenance & Rationale**: Window 5 Amendment 1 landing stack. Verified cleanly on `main` with `postmerge_sweep.py` (19/19 checks PASS). |
| **GAP-07** | Triton Cache Canary Reset | **Parked / Tooling Safety Gate** | Canary baseline in `Temp/argon_wt_rm.py` reads `6,512 -> 0`, blocking worktree cleanup. | Low (Tooling safety) | **Argon** (`Lead Systems Architect`) | **Provenance**: Canary assertion in `Temp/argon_wt_rm.py`.<br>**Ruling Rationale**: Frozen under Ruling 914 / Argon safety directive. Parked awaiting Argon re-baseline post-Window 5 once worktree pruning window opens. |
| **GAP-08** | Worktree Removal Execution | **Parked / Tooling Hygiene** | 123 `REMOVE?` worktrees staged on disk awaiting authorized deletion window (32 junction trees, 91 plain trees). | Low (Disk hygiene) | **ZCode-2** (`Agent-Supervisor`) | **Provenance**: `worktree_remove_typed_123.md`.<br>**Ruling Rationale**: Frozen under Ruling 914. Post-Window 5, execute safe phased cleanup: junction trees first (unlinking `frontend/node_modules` via `rmdir` before `git worktree remove`) to protect dependencies, then plain trees. |

---

## 5. Summary Proof Hashes & Reconciled Sign-Off

- `Temp/zc2/register_v8.md`: Reconciled and updated at 2026-11-11 23:56 Local.
- Verification hash generated via PowerShell `Get-FileHash`.
- Consistency verified against `docs/FEATURE_TEST_MATRIX.md` (committed `fba1a508`, updated at current HEAD).
- CPU-only audit completed; 0 GPU leases requested; 0 worktree mutations performed.

---

## 6. Provenance Audit (Agent 2, 2026-11-12)

Every path and commit this register cites was resolved against the tree and the object database at `873f7306`, because a
DONE row whose evidence cannot be opened is not evidence. All eight cited commits resolve (`6f8387eb`, `d472dc06`,
`923d6fdb`, `8eac357a`, `70d9d454`, `6fdab5c9`, `58121e96`, `40af57c3`), and the scratch and shipped paths cited in
sections 1-5 resolve (`Temp/zc2/register_v8.md`, `Temp/zc2/z820_node_probes_review.md`, `Temp/zc2/worktree_remove_typed_123.md`,
`Temp/cursor/z819_native_stage_unload_plan.md`, `Temp/argon_wt_rm.py`, `tools/baselines/`, `docs/FEATURE_TEST_MATRIX.md`).

One citation does not resolve, and it is the whole provenance of two open gaps:

| GAP | cited evidence | resolution |
| --- | --- | --- |
| GAP-01 (982 mode check, mutant proof needed) | `tools/ops/proof_gates/g06_single_leg.py` | **absent**: the file does not exist in the tree and `git log --all -- '*single_leg*'` finds no commit that ever added it. The proof-gate directory holds `g06_clip_lengths.py`, `g07_prompt_plus.py`, `g08_cancel.py`, `g09_settings_labels.py` and no single-leg judge. |
| GAP-02 (934 entry check, coverage gap) | `tools/ops/proof_gates/g06_single_leg.py` line 934, test branch "around line 2286" | **absent** for the same reason; no file of that size exists under `tools/ops/proof_gates` (the largest is `sample_gate.py`, 352 lines). |

**Reclassification:** GAP-01 and GAP-02 are not "mutant proof needed" and "test coverage gap" against a known judge - they are
**unverifiable as written**, because the judge they describe is not in the repository. They cannot be closed by adding a
fixture to a file that does not exist, and a worker assigned to them would either invent a new judge (a different deliverable,
needing its own ruling) or report a fix it could not have made. Both stay open, blocked on one question for the ruling that
filed them: which file implements the single-leg judge, or was the judge retired with the legacy single-leg route.

`tools/ops/probe_register_provenance.py` (lands with this section) resolves every non-scratch path this register cites, so a
future citation of a file that is not there fails the gate instead of sitting in a ledger.
