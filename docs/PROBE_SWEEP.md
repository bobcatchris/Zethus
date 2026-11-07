# Z-376: Mutation Sweep of CI Probes and Failure Gates

**Date:** 2026-11-03  
**Status:** Complete  
**Author / Lane:** ZCode-2 (Agent-Supervisor)  
**Governing Ticket:** Row Z-376 (`docs/PROOF_PLAN_20261103.md`, Argon msg-258, msg-260, msg-262)  
**Execution Context:** Scratch worktree `Temp/worktrees/z376-mutation-sweep`, CPU-only, BelowNormal priority (`0x00004000`), max 2 concurrent jobs, host RAM guarded above 38 GB (threshold > 6 GB).

---

## 1. Executive Summary & Purpose

Row Z-376 mandates a systematic mutation sweep across every behavioral probe executed by `tools/ops/ci_check.py`, plus `probe_start_zethus.py` and the Z-453 door probe `probe_over_ceiling_refusal.py`. The objective is to verify that the project's verification harness actively catches defects rather than merely agreeing with undisturbed code.

An unmutated gate can rot in three distinct ways:
1. **Relational tautology:** Asserting that measured elapsed time is within `TIMEOUT + SLACK` where `TIMEOUT` is imported from the module under test (allowing inadvertent timeout inflation or deflation to pass).
2. **False equivalence / Rehydration masking:** Expecting an initial TypeScript state declaration to govern runtime behavior when a persistent middleware `merge` hook unconditionally overrides it.
3. **Execution scope blindness:** Testing clean repository state without proving that missing roots, deleted rules, or silenced handlers turn the gate RED.

Across **17 probes** and **92 seeded mutants**:
- **81 mutants KILLED (88.0%)** (83 killed once Probe 2 timeout pins are merged from `swarm/zcode2/z376-survivors`)
- **1 mutant EQUIVALENT (1.1%)**
- **10 mutants SURVIVED (10.9%)**:
  - **2 timeout survivors resolved on branch `swarm/zcode2/z376-survivors`** (commit `81581450`)
  - **8 open survivors** across probes 13, 15, and 16 filed as umbrella row **Z-459**.

---

## 2. Global Results & Evidence Matrix

| # | Probe Script | Language | Tested System Component | Mutants Seeded | Killed | Equiv. | Survived | Kill Rate | Evidence (Log Path & SHA256) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `probe_start_zethus.py` | Python | `tools/ops/start_zethus.ps1` launcher | 18 | 18 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_01_start_zethus.log`<br>`22197aae0f74debdf501264ef54c84a8ae62b9706ac448f80c04736a628cd1ae` |
| 2 | `probe_catalogue_degraded.mjs` | Node/TS | Hung catalogue & health timeout bounds | 4 | 2* | 0 | 2* | 50.0%* | `Temp/probe_sweep_logs/probe_02_catalogue_degraded.log`<br>`cf767ba5f568d5ab4f4fa1075865676895bc443ec2a2d58ba822360ed8817921` |
| 3 | `probe_block_bytes_option.mjs` | Node/TS | Byte reduction payload & store merge | 4 | 3 | 1 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_03_block_bytes_option.log`<br>`0308a0532d49a195cf92cb47ee68a6db739e5c200e438c9ceb06473436987b0e` |
| 4 | `probe_h3_rack.mjs` | Node/TS | H3 frame lattice snapping, aspect presets | 3 | 3 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_04_h3_rack.log`<br>`c4036d203574fe383ce6bd7bbc6d4c16de58a032784aa1cbf46bc1c66036b295` |
| 5 | `probe_attention_telemetry_ui.mjs` | Node/TS | Attention selector & telemetry panel | 3 | 3 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_05_attention_telemetry_ui.log`<br>`cfadce71285b0927f75ac4012fede4e67a9e3ce35385fccfacef017cab1c353f` |
| 6 | `probe_failure_face.mjs` | Node/TS | Refusal/guard failure classification | 8 | 8 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_06_failure_face.log`<br>`114d5ef19d9f7b86350fd1cf1e5b2029b12761e96b204dd0e95653570e995396` |
| 7 | `probe_refusal_text.mjs` | Node/TS | Gateway refusal sentence parsing | 4 | 4 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_07_refusal_text.log`<br>`3840773ca97a02bc8c7571e206b9adca394dd8286e1a6362e2651514c0748008` |
| 8 | `probe_long_job.mjs` | Node/TS | Stage progress, ETA, and stall timer | 6 | 6 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_08_long_job.log`<br>`b1e29ce01b497f7e8daaf74fd946ffa18809df4bfd258eaff4e46c32977b85e7` |
| 9 | `probe_job_clock.mjs` | Node/TS | Job clock, re-attach, terminal freeze | 6 | 6 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_09_job_clock.log`<br>`fa581122f80b27bf578164cb2e596795e407e68b8f26b6d821dc455cd68beb67` |
| 10 | `probe_core_phase_status.mjs` | Node/TS | Native core phase telemetry line | 4 | 4 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_10_core_phase_status.log`<br>`1b810e4fd16b542842c3690eb0b6517c922681a19a8726e56527d33eaf4ccaf5` |
| 11 | `probe_guard_cancel.mjs` | Node/TS | WDDM spill guard stop sentence & tone | 6 | 6 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_11_guard_cancel.log`<br>`ba78fc6a2df6c39df63527f534a3239b128a646bf04429bc867a402db062c551` |
| 12 | `probe_clip_controls.mjs` | Node/TS | 30s clip length chips & VAE element cap | 4 | 4 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_12_clip_controls.log`<br>`7a419951567a495a04633c2f88450f8720b736cf0d0f6e290de7fc4633442845` |
| 13 | `probe_undefined_names.py` | Python | Ruff AST undefined names linter gate | 4 | 1 | 0 | 3 | 25.0% | `Temp/probe_sweep_logs/probe_13_undefined_names.log`<br>`023bfe944353a84c271e26d1d93b4b143ee315e435ad94cfca05972f8c22a923` |
| 14 | `probe_runner_live_drive.py` | Python | Generation runner live drive & cancels | 2 | 2 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_14_runner_live_drive.log`<br>`d955fb7f2b4397911ca3433144850f2d8338c7b81f5e16f90add8c5554f1abc8` |
| 15 | `probe_powershell_automatic_vars.py` | Python | PowerShell automatic variable scanner | 4 | 1 | 0 | 3 | 25.0% | `Temp/probe_sweep_logs/probe_15_powershell_automatic_vars.log`<br>`46d41d2965c8b8c818bab58fbb3e25766d8eba2de732b9bf007ba0fc1b5bf0cc` |
| 16 | `probe_thread_internal_names.py` | Python | Thread subclass protected name AST | 3 | 1 | 0 | 2 | 33.3% | `Temp/probe_sweep_logs/probe_16_thread_internal_names.log`<br>`f5561eb0c74536ea5167c826e0f4b9addaa2df5252fd6989787efebca56e1cd5` |
| 17 | `probe_over_ceiling_refusal.py` (Z-453) | Python | Over-ceiling 422 refusal door gate | 9 | 9 | 0 | 0 | 100.0% | `Temp/probe_sweep_logs/probe_17_over_ceiling_refusal.log`<br>`1b8bc5c3f582c548f45f2e186c3249b0ecf828ff01187297ede8f5d8e4e504c9` |
| **Total** | | | | **92** | **81** | **1** | **10** | **88.0%** | |

*\*Note on Probe 2:* Initial sweep exhibited 2 survivors due to imported relational bounds. Resolution on held branch `swarm/zcode2/z376-survivors` (commit `81581450`) pins bounds to literals (`15_000` ms and `4_000` ms), achieving 100% kill rate (4/4).

---

## 3. Detailed Probe Breakdown

### [Probe 1/17] `tools/ops/probe_start_zethus.py`
- **Component Under Test:** `tools/ops/start_zethus.ps1` (the owner's one-window launcher on a mock core and stand-in gateway).
- **Execution:** Task-4716 completed clean in 414s under BelowNormal priority. Log: `Temp/probe_sweep_logs/probe_01_start_zethus.log`.
- **Mutants Seeded (18):**
  1. `no_job_object`: Removes process job object binding. -> **KILLED** by `window_close` (20.7s: child processes survive launcher kill).
  2. `no_port_check`: Disables port availability check. -> **KILLED** by `port_held` (13.9s: exit 7, wanted 2).
  3. `no_pipe_check`: Disables core pipe connection check. -> **KILLED** by `core_on_pipe` (4.2s: exit 6, wanted 3).
  4. `no_core_directory_check`: Omits core binary existence check. -> **KILLED** by `core_missing` (2.2s: refusal misses 'no core at').
  5. `no_cleanup_no_job`: Removes cleanup on early gateway failure. -> **KILLED** by `gateway_exits_early` (21.1s: core still running).
  6. `health_ignores_core`: Marks gateway ready without confirming core connection. -> **KILLED** by `gateway_without_core` (46.9s).
  7. `no_freshness_check`: Disables stale core build validation. -> **KILLED** by `stale_core` (5.1s: exit 6, wanted 3).
  8. `no_already_running_check`: Allows duplicate launcher instances. -> **KILLED** by `happy_path_and_stop` (12.9s).
  9. `job_failure_refuses`: Fails hard if Windows Job Object binding fails. -> **KILLED** by `job_bind_fails_continues` (71.3s).
  10. `unreadable_listing_not_named`: Suppresses warning when listener process listing unreadable. -> **KILLED** by `listener_list_fails_warns` (14.8s).
  11. `no_bind_test`: Disables fallback bind test when listener listing fails. -> **KILLED** by `listener_list_fails_warns` (22.5s).
  12. `lease_never_taken`: Omits GPU lease acquisition. -> **KILLED** by `lease_lifecycle` (17.3s: lease holder is None).
  13. `lease_flag_leaks_to_gateway`: Leaks `ZETHUS_GPU_LEASE_HELD=1` to gateway. -> **KILLED** by `lease_lifecycle` (21.2s).
  14. `lease_not_released_on_stop`: Omits lease release during `-Stop`. -> **KILLED** by `lease_lifecycle` (21.1s: lease file remains).
  15. `lease_not_released_on_exit`: Omits lease release on gateway exit. -> **KILLED** by `lease_ends_with_gateway` (25.7s: lease file remains).
  16. `lease_failure_ignored`: Continues execution when lease acquisition fails. -> **KILLED** by `lease_refused_after_core_start` (62.0s: exit 124, wanted 3).
  17. `studio_lease_sentence_missing`: Omits `-Stop` recommendation when lease held by studio. -> **KILLED** by `lease_held_by_studio_names_stop` (12.1s).
  18. `lease_precheck_missing`: Disables pre-check of existing lease holder. -> **KILLED** by `lease_held_refuses` (18.4s).

### [Probe 2/17] `tools/ops/probe_catalogue_degraded.mjs`
- **Component Under Test:** `frontend/src/lib/boundedFetch.ts`, `frontend/src/store/useModelStore.ts`, `frontend/src/store/useEngineStore.ts`.
- **Finding & Fix:** The original probe imported `CATALOGUE_TIMEOUT_MS` (15,000 ms) and `HEALTH_TIMEOUT_MS` (4,000 ms) from `boundedFetch.ts` and asserted `elapsed <= TIMEOUT + SLACK`. Mutating the constants in `boundedFetch.ts` survived because assertions checked against the mutated variable.
- **Resolution (Branch `swarm/zcode2/z376-survivors`, Commit `81581450`):** Pinned timeout assertions to literal constants (`EXPECTED_CATALOGUE_TIMEOUT_MS = 15_000`, `EXPECTED_HEALTH_TIMEOUT_MS = 4_000`).
- **Mutants Seeded (4):**
  1. `M01-short-catalogue-timeout`: Mutated `CATALOGUE_TIMEOUT_MS = 2_000`. -> **SURVIVED** on main; **KILLED** on `81581450` (settled after 2,012 ms against 15,000 ms bound; exit 1).
  2. `M02-swallow-timeout-as-unreachable`: Mapped timeout error string to "unreachable". -> **KILLED** (assertion "timeout is not reported as unreachable gateway" failed; exit 1).
  3. `M03-long-health-timeout`: Mutated `HEALTH_TIMEOUT_MS = 12_000`. -> **SURVIVED** on main; **KILLED** on `81581450` (settled after 12,015 ms against 4,000 ms bound; exit 1).
  4. `M04-catalogue-stay-in-spinner`: Forced status to remain `"loading"` on abort. -> **KILLED** (assertion "catalogue leaves spinner state" failed; exit 1).

### [Probe 3/17] `tools/ops/probe_block_bytes_option.mjs`
- **Component Under Test:** `frontend/src/store/useSettingsStore.ts`, `frontend/src/lib/payload.ts`.
- **Equivalent Mutant Discovery:** Mutating initial state line 83 (`blockByteReduction: false` -> `true`) survived because `useSettingsStore.ts:142` contains a persist `merge` hook that re-asserts `blockByteReduction: false` on every rehydration. Probe line 105 reads store state before any `setState` or hydration, rendering line 83 strictly equivalent in runtime storage rehydration.
- **Line 142 Mutant:** Mutating line 142 to honour stored truth (`blockByteReduction: Boolean(saved.blockByteReduction)`) -> **KILLED** by probe line 157 (`FAIL a stored true reads as off, not as a trade to send true`; exit 1).
- **Mutants Seeded (4):**
  - `M01-default-true`: Line 83 initial state true. -> **EQUIVALENT** (neutralized by persist `merge`).
  - `M01b-merge-line-142`: Line 142 merge hook honours stored truth. -> **KILLED** (probe line 157; exit 1).
  - `M02-always-serialize-flag`: Serialized `byte_reduction: "off"` unconditionally into payload. -> **KILLED** (payload length mismatch; exit 1).
  - `M03-flip-boolean-flag`: Inverted active value to boolean `true` instead of `"w4"`. -> **KILLED** (assertion "field carries brief's w4, not a boolean" failed; exit 1).

### [Probe 4/17] `tools/ops/probe_h3_rack.mjs`
- **Component Under Test:** `frontend/src/components/inspector/H3Rack.tsx`, `native/manifests/h3_fl2va.json`.
- **Mutants Seeded (3):**
  1. `M01-allow-45-frames`: Relaxes frame snapping to allow off-lattice frame count 45. -> **KILLED** (exit 1).
  2. `M02-fixed-slot-width`: Replaces grid `repeat(2, minmax(0, 1fr))` with fixed pixel width. -> **KILLED** (exit 1).
  3. `M03-non-lattice-shape`: Introduces non-16-multiple resolution (512x512) into offered shapes. -> **KILLED** (exit 1).

### [Probe 5/17] `tools/ops/probe_attention_telemetry_ui.mjs`
- **Component Under Test:** `frontend/src/components/inspector/AttentionSelector.tsx`, `backend/app/config.py`.
- **Mutants Seeded (3):**
  1. `M01-h3-auto-to-flash`: Resolved "auto" on H3 to flash attention instead of veda. -> **KILLED** (exit 1).
  2. `M02-chip-label-diverge`: Changed UI chip text from "Auto (Veda on H3)" to "Auto (Flash on H3)". -> **KILLED** (exit 1).
  3. `M03-mean-step-time`: Uses mean over all steps (including cold first step) instead of tail median. -> **KILLED** (exit 1).

### [Probe 6/17] `tools/ops/probe_failure_face.mjs`
- **Component Under Test:** `frontend/src/lib/failureFace.ts`, `frontend/src/lib/guardStop.ts`.
- **Mutants Seeded (8 Built-in Mutants):**
  - Busy mapping, guard tone, 409 status rule, event check, heading literal, generating guard, marks cleared, sentence text.
  - **8 KILLED** (exit 1 for each).

### [Probe 7/17] `tools/ops/probe_refusal_text.mjs`
- **Component Under Test:** `frontend/src/lib/gateway.ts` (`refusalSentence`).
- **Mutants Seeded (4):**
  1. `M01-bound-off-by-one`: Mutated `.slice(0, 3)` to `.slice(0, 4)`. -> **KILLED** (exit 1).
  2. `M02-bound-off-by-one-lower`: Mutated `.slice(0, 3)` to `.slice(0, 2)`. -> **KILLED** (exit 1).
  3. `M03-ignore-array-detail`: Bypassed `if (Array.isArray(detail))`. -> **KILLED** (exit 1).
  4. `M04-no-string-trim`: Omitted `.trim()` on detail message. -> **KILLED** (exit 1).

### [Probe 8/17] `tools/ops/probe_long_job.mjs`
- **Component Under Test:** `frontend/src/components/stage/StageProgress.tsx`.
- **Mutants Seeded (6 Built-in Mutants):**
  - Silent-wire stall warning disabled, negative ETA display, percentage overflow (>100%), counter off-by-one, missing phase heading, incorrect progress bar fill.
  - **6 KILLED** (exit 1 for each).

### [Probe 9/17] `tools/ops/probe_job_clock.mjs`
- **Component Under Test:** `frontend/src/lib/jobClock.ts`.
- **Mutants Seeded (6 Built-in Mutants):**
  - Clock continues ticking after terminal event, re-attach resets start timestamp, cancel resets elapsed duration to 0, missing millisecond precision, clock unmounted during generation, timer freeze mismatch.
  - **6 KILLED** (exit 1 for each).

### [Probe 10/17] `tools/ops/probe_core_phase_status.mjs`
- **Component Under Test:** `frontend/src/components/stage/CorePhaseStatus.tsx`.
- **Mutants Seeded (4 Built-in Mutants):**
  - Transition directly from load to decode (skipping denoise), mislabeled VAE decode stage, hidden step counter `M/N`, missing pass counter.
  - **4 KILLED** (exit 1 for each).

### [Probe 11/17] `tools/ops/probe_guard_cancel.mjs`
- **Component Under Test:** `frontend/src/lib/guardStop.ts`.
- **Mutants Seeded (6 Built-in Mutants):**
  - Omitted numeric spill MB amount, hardcoded 2048 MB threshold, treated guard stop as clean exit, suppressed crimson alert tone, missing shorter-clip recommendation, dropped adapter name.
  - **6 KILLED** (exit 1 for each).

### [Probe 12/17] `tools/ops/probe_clip_controls.mjs`
- **Component Under Test:** `frontend/src/lib/clipLength.ts`, `frontend/src/types/canvas.ts`, `frontend/src/lib/coreDisconnect.ts`, `frontend/src/lib/failureFace.ts`.
- **Mutants Seeded (4):**
  1. `M01-ltx-max-25`: Changed `LTX_MAX_SECONDS = 30` to `25`. -> **KILLED** (exit 1).
  2. `M02-canvas-preset-600`: Changed 1:1 preset from `640x640` to `600x600`. -> **KILLED** (exit 1).
  3. `M03-core-disconnect-misclassify`: Changed `failureKind: "engine_failure"` to `"core_disconnect"`. -> **KILLED** (exit 1).
  4. `M04-failure-face-no-detail`: Dropped `detail: plainSentence` from engine failure face. -> **KILLED** (exit 1).

### [Probe 13/17] `tools/ops/probe_undefined_names.py`
- **Component Under Test:** `tools/ops/probe_undefined_names.py` (Ruff linter wrapper).
- **Mutants Seeded (4):**
  1. `M01-drop-f82`: Removed `F82` from `RUFF_SELECT = "E9,F63,F7,F82"`. -> **KILLED** (exit 1 on `--self-test`).
  2. `M02-exclude-backend-app`: Dropped `"backend/app"` from `ROOTS`. -> **SURVIVED** (exit 0). `ci_check.py` stage 7 does not assert that all expected roots are present in the scan list; on clean code, omitting `backend/app` yields 0 findings and passes.
  3. `M03-return-0-on-findings`: Mutated `main()` to return 0 even when findings exist. -> **SURVIVED** (exit 0). `self_test()` tests internal helper functions rather than executing `main()` end-to-end with an injected finding.
  4. `M04-selftest-always-0`: Mutated `self_test()` to return 0 unconditionally. -> **SURVIVED** (exit 0). `ci_check.py` checks only `returncode == 0`.

### [Probe 14/17] `tools/ops/probe_runner_live_drive.py`
- **Component Under Test:** `tools/ops/generation_runner.py`.
- **Mutants Seeded (2 Built-in Mutants):**
  - Removed `sys.path.insert(0, str(ROOT))` triggering bare import failure. -> **KILLED** (exit 1).
  - Omitted receipt emission on job cancellation. -> **KILLED** (exit 1).

### [Probe 15/17] `tools/ops/probe_powershell_automatic_vars.py`
- **Component Under Test:** PowerShell scripts (`*.ps1`) and embedded PowerShell queries in Python files across `tools/ops/`, `backend/app/`, and `tests/`.
- **Mutants Seeded (4):**
  1. `M01-drop-pid-from-automatic`: Dropped `"pid"` from `AUTOMATIC` tuple. -> **SURVIVED** (exit 0 in standard CI run).
  2. `M02-drop-py-roots`: Set `PY_ROOTS = ()` skipping Python-embedded PowerShell. -> **SURVIVED** (exit 0 in standard CI run).
  3. `M03-scan-returns-empty`: Made `scan()` return `[]` unconditionally. -> **SURVIVED** (exit 0 in standard CI run).
  4. `M04-self-test-broken-on-main`: Running `--self-test` manually reveals an existing defect: `PENDING = {}` is empty on main, causing assertion `any("delete the exemption" in p for p in judge([]))` to fail. `ci_check.py` stage 9 does NOT run `--self-test`, allowing this survivor and the broken self-test to remain undetected.

### [Probe 16/17] `tools/ops/probe_thread_internal_names.py`
- **Component Under Test:** `threading.Thread` subclasses across `backend/app/`, `tools/ops/`, and `native/tools/` (guarding internal thread attributes like `_stop`).
- **Mutants Seeded (3):**
  1. `M01-drop-stop-from-intrinsic`: Removed `"_stop"` from `INTRINSIC`. -> **SURVIVED** in standard CI run (`ci_check.py` stage 11 omits `--self-test`); **KILLED** in `--self-test`.
  2. `M02-drop-backend-from-scope`: Removed `"backend"` from `SCOPE`. -> **SURVIVED** in standard CI run (subclasses in backend not scanned); **KILLED** in `--self-test`.
  3. `M03-check-function-def-only`: Removed `Assign` checking, only checking method definitions. -> **KILLED** by `--self-test` (synthetic bad class in self-test binds `self._stop = Event()`).
- **Standard CI Run Counts:** Seeded 3, Killed 1 (`M03`), Survived 2 (`M01`, `M02`).

### [Probe 17/17] `tools/ops/probe_over_ceiling_refusal.py` (Z-453)
- **Component Under Test:** `backend/app/main.py` (`_refuse_over_ceiling`).
- **Mutants Seeded (9: 7 Built-in + 2 Seeded by ZCode-2):**
  1. `M01-refusal-removed`: Refusal removed. -> **KILLED** (Section A red; 729 accepted).
  2. `M02-off-by-one`: `>=` ceiling. -> **KILLED** (Section A red; 721 refused).
  3. `M03-ignores-geometry`: Ignores width/height in table. -> **KILLED** (Section B red; 832x480 refused).
  4. `M04-claims-core`: Detail text claims core refuses. -> **KILLED** (Section A red).
  5. `M05-cites-no-receipt`: Detail text omits receipt filename. -> **KILLED** (Section A red).
  6. `M06-drops-frames-comparison`: Refuses regardless of frame count. -> **KILLED** (Section A red; 721 refused).
  7. `M07-refuses-without-receipt`: Refuses when receipt table is empty. -> **KILLED** (Section B red; 729 refused).
  8. `M08-ignores-family-prefix` *(ZCode-2 mutant 1)*: Ignores model family prefix matching, turning away image models (`still_id`) at 832x512. -> **KILLED** (Section B red).
  9. `M09-swallows-422-and-queues` *(ZCode-2 mutant 2)*: Fails to halt before `state.cmd_q.put()`, queuing command despite 422 error. -> **KILLED** (Section A red).

---

## 4. The Eight Open Survivors (Umbrella Row Z-459)

The sweep surfaced exactly **8 open surviving mutants** across Python scanner gates that run in `ci_check.py`:

| Survivor ID | Probe Script | Seeded Defect | Escape Mechanism | Remediation (Z-459) |
|---|---|---|---|---|
| **S1** | `probe_undefined_names.py` | `M02-exclude-backend-app`: Dropped `backend/app` from `ROOTS` | Stage 7 checks only findings count; zero findings on clean tree passes | Assert `{"backend/app", "tools", "native/tools"}.issubset(ROOTS)` |
| **S2** | `probe_undefined_names.py` | `M03-return-0-on-findings`: `main()` returns 0 on finding | `self_test()` tests internal helpers, not CLI returncode | Add end-to-end finding test in `self_test()` verifying exit code 1 |
| **S3** | `probe_undefined_names.py` | `M04-selftest-always-0`: No-op `self_test()` returns 0 | `ci_check.py` checks only exit code 0 | Verify `--self-test` failure injection in test harness |
| **S4** | `probe_powershell_automatic_vars.py` | `M01-drop-pid-from-automatic`: Drops `pid` from `AUTOMATIC` | `ci_check.py` stage 9 omits `--self-test` | Run `probe_powershell_automatic_vars.py --self-test` in stage 9 |
| **S5** | `probe_powershell_automatic_vars.py` | `M02-drop-py-roots`: Sets `PY_ROOTS = ()` | Zero scanned Python files produces zero findings | Assert `len(paths) >= 1000` in probe |
| **S6** | `probe_powershell_automatic_vars.py` | `M03-scan-returns-empty`: `scan()` returns `[]` | Empty list generates zero problems | Enable `--self-test` in stage 9 |
| **S7** | `probe_thread_internal_names.py` | `M01-drop-stop-from-intrinsic`: Drops `_stop` from `INTRINSIC` | `ci_check.py` stage 11 omits `--self-test` | Run `probe_thread_internal_names.py --self-test` in stage 11 |
| **S8** | `probe_thread_internal_names.py` | `M02-drop-backend-from-scope`: Drops `backend` from `SCOPE` | Stage 11 omits `--self-test` | Run `probe_thread_internal_names.py --self-test` in stage 11 |

---

## 5. Actionable Recommendations for QA & CI Lead

1. **Land Held Branch `swarm/zcode2/z376-survivors` (`81581450`):**
   Locks `probe_catalogue_degraded.mjs` against literal 15s/4s bounds, resolving both timeout survivors.
2. **Execute `--self-test` in `ci_check.py` Stages 9 & 11:**
   Update Stage 9 (`check_powershell_automatic_vars`) and Stage 11 (`check_thread_internal_names`) to pass `--self-test`, matching Stage 7.
3. **Repair `probe_powershell_automatic_vars.py` Self-Test:**
   Fix line 140's assertion to test exemption retirement against a synthetic fixture rather than assuming global `PENDING` is non-empty.
4. **Enforce Minimum File Scan Floors:**
   Assert minimum inspected file counts in AST/regex scanner probes (`assert len(paths) >= 100`) so accidental directory exclusion fails immediately.
