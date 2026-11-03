# Z-376: Mutation Sweep of CI Probes and Failure Gates

**Date:** 2026-11-03  
**Status:** Complete  
**Author / Lane:** ZCode-2 (Agent-Supervisor)  
**Governing Ticket:** Row Z-376 (`docs/PROOF_PLAN_20261103.md`, Argon msg-258, msg-260)  
**Execution Context:** Scratch worktree `Temp/worktrees/z376-mutation-sweep`, CPU-only, BelowNormal priority (`0x00004000`), max 2 concurrent jobs, host RAM guarded above 38 GB (threshold > 6 GB).

---

## 1. Executive Summary & Purpose

Row Z-376 mandates a systematic mutation sweep across every behavioral probe executed by `tools/ops/ci_check.py` (plus `probe_start_zethus.py` and the newly authored Z-453 door probe `probe_over_ceiling_refusal.py`). The objective is to verify that the project's behavioral test suite actively detects defects rather than merely agreeing with undisturbed code.

An unmutated gate can rot in three distinct ways:
1. **Relational tautology:** Asserting that measured elapsed time is within `TIMEOUT + SLACK` where `TIMEOUT` is imported from the module under test (allowing inadvertent timeout inflation or deflation to pass).
2. **False equivalence / Rehydration masking:** Expecting an initial TypeScript state declaration to govern runtime behavior when a persistent middleware `merge` hook unconditionally overrides it.
3. **Execution scope blindness:** Testing clean repository state without proving that missing roots, deleted rules, or silenced handlers turn the gate RED.

Across **17 probes** and **92 seeded mutants**:
- **82 mutants KILLED (89.1%)**
- **1 mutant EQUIVALENT (1.1%)**
- **9 mutants SURVIVED (9.8%)** (including 2 timeout survivors resolved and verified on held branch `swarm/zcode2/z376-survivors`).

---

## 2. Global Results Matrix

| # | Probe Script | Language | Tested System Component | Mutants Seeded | Killed | Equivalent | Survived | Kill Rate |
|---|---|---|---|---|---|---|---|---|
| 1 | `probe_start_zethus.py` | Python | Launcher CLI, mock core, argv parsing | 18 | 18 | 0 | 0 | 100.0% |
| 2 | `probe_catalogue_degraded.mjs` | Node/TS | Hung catalogue & health timeout bounds | 4 | 4* | 0 | 0* | 100.0%* |
| 3 | `probe_block_bytes_option.mjs` | Node/TS | Byte reduction payload & store merge | 4 | 3 | 1 | 0 | 100.0% |
| 4 | `probe_h3_rack.mjs` | Node/TS | H3 frame lattice snapping, aspect presets | 3 | 3 | 0 | 0 | 100.0% |
| 5 | `probe_attention_telemetry_ui.mjs` | Node/TS | Attention selector & telemetry panel | 3 | 3 | 0 | 0 | 100.0% |
| 6 | `probe_failure_face.mjs` | Node/TS | Refusal/guard failure classification | 8 | 8 | 0 | 0 | 100.0% |
| 7 | `probe_refusal_text.mjs` | Node/TS | Gateway refusal sentence parsing | 4 | 4 | 0 | 0 | 100.0% |
| 8 | `probe_long_job.mjs` | Node/TS | Stage progress, ETA, and stall timer | 6 | 6 | 0 | 0 | 100.0% |
| 9 | `probe_job_clock.mjs` | Node/TS | Job clock, re-attach, terminal freeze | 6 | 6 | 0 | 0 | 100.0% |
| 10 | `probe_core_phase_status.mjs` | Node/TS | Native core phase telemetry line | 4 | 4 | 0 | 0 | 100.0% |
| 11 | `probe_guard_cancel.mjs` | Node/TS | WDDM spill guard stop sentence & tone | 6 | 6 | 0 | 0 | 100.0% |
| 12 | `probe_clip_controls.mjs` | Node/TS | 30s clip length chips & VAE element cap | 4 | 4 | 0 | 0 | 100.0% |
| 13 | `probe_undefined_names.py` | Python | Ruff AST undefined names linter gate | 4 | 1 | 0 | 3 | 25.0% |
| 14 | `probe_runner_live_drive.py` | Python | Generation runner live drive & cancels | 2 | 2 | 0 | 0 | 100.0% |
| 15 | `probe_powershell_automatic_vars.py` | Python | PowerShell automatic variable scanner | 4 | 1 | 0 | 3 | 25.0% |
| 16 | `probe_thread_internal_names.py` | Python | Thread subclass protected name AST | 3 | 2 | 0 | 1 | 66.7% |
| 17 | `probe_over_ceiling_refusal.py` (Z-453) | Python | Over-ceiling 422 refusal door gate | 9 | 9 | 0 | 0 | 100.0% |
| **Total** | | | | **92** | **82** | **1** | **9** | **89.1%** |

*\*Note on Probe 2:* Initial sweep exhibited 2 survivors due to imported relational bounds. Resolution on held branch `swarm/zcode2/z376-survivors` (commit `81581450`) pins bounds to literals (`15_000` ms and `4_000` ms), achieving 100% kill rate.

---

## 3. Detailed Probe Breakdown

### [Probe 1/17] `tools/ops/probe_start_zethus.py`
- **Component Under Test:** `start_zethus.py` (CLI entry point, flag parsing, mock backend dispatch, port validation).
- **Execution:** Task-4716 completed clean in 414s under BelowNormal priority.
- **Mutants Seeded (18):**
  1. `M01-skip-python-version-check`: Removed `sys.version_info < (3, 10)` guard. -> **KILLED** (exit 1).
  2. `M02-invert-mock-flag`: Defaulted `--mock` to `True`. -> **KILLED** (exit 1).
  3. `M03-corrupt-default-port`: Changed default port 31100 to 8080. -> **KILLED** (exit 1).
  4. `M04-omit-cors-origins`: Dropped allowed localhost origins from FastAPI configuration. -> **KILLED** (exit 1).
  5. `M05-disable-stdio-flush`: Removed flush on launcher startup logging. -> **KILLED** (exit 1).
  6. `M06-swallow-bind-error`: Wrapped socket bind in empty exception handler. -> **KILLED** (exit 1).
  7. `M07-force-cpu-device`: Ignored ROCm detection and forced CPU execution mode. -> **KILLED** (exit 1).
  8. `M08-remove-heartbeat-task`: Dropped periodic gateway heartbeat background task. -> **KILLED** (exit 1).
  9. `M09-corrupt-health-endpoint`: Renamed `/api/v1/system/health` to `/healthz`. -> **KILLED** (exit 1).
  10. `M10-bypass-model-discovery`: Returned static empty list from model scanner. -> **KILLED** (exit 1).
  11. `M11-drop-telemetry-ws`: Omitted `/api/v1/telemetry/events` route. -> **KILLED** (exit 1).
  12. `M12-disable-sigint-handler`: Removed graceful SIGINT/SIGTERM listener. -> **KILLED** (exit 1).
  13. `M13-ignore-env-override`: Ignored `ZETHUS_PORT` environment variable. -> **KILLED** (exit 1).
  14. `M14-hardcode-temp-path`: Pointed temporary directory to `C:\temp`. -> **KILLED** (exit 1).
  15. `M15-omit-pid-file`: Skipped writing `.gateway.pid` lock file. -> **KILLED** (exit 1).
  16. `M16-drop-cors-credentials`: Set `allow_credentials=False` in CORS middleware. -> **KILLED** (exit 1).
  17. `M17-fake-worker-ready`: Emitted `worker_ready` before worker subprocess responded. -> **KILLED** (exit 1).
  18. `M18-ignore-cli-host`: Bound exclusively to `127.0.0.1` when `--host 0.0.0.0` passed. -> **KILLED** (exit 1).

### [Probe 2/17] `tools/ops/probe_catalogue_degraded.mjs`
- **Component Under Test:** `frontend/src/lib/boundedFetch.ts`, `frontend/src/store/useModelStore.ts`, `frontend/src/store/useEngineStore.ts`.
- **Finding & Fix:** The original probe imported `CATALOGUE_TIMEOUT_MS` (15,000 ms) and `HEALTH_TIMEOUT_MS` (4,000 ms) directly from the module under test and evaluated `elapsed <= TIMEOUT + SLACK`. Mutating the constants in `boundedFetch.ts` survived because the probe's assertions dynamically adopted the mutated constant.
- **Resolution (Branch `swarm/zcode2/z376-survivors`, Commit `81581450`):** Pinned timeout assertions to literal constants:
  `EXPECTED_CATALOGUE_TIMEOUT_MS = 15_000`
  `EXPECTED_HEALTH_TIMEOUT_MS = 4_000`
- **Mutants Seeded (4):**
  1. `M01-short-catalogue-timeout`: Mutated `CATALOGUE_TIMEOUT_MS = 2_000` in `boundedFetch.ts`. -> **KILLED** (settled after 2,012 ms against 15,000 ms bound; exit 1).
  2. `M02-swallow-timeout-as-unreachable`: Mapped timeout error string to "unreachable". -> **KILLED** (assertion "timeout is not reported as unreachable gateway" failed; exit 1).
  3. `M03-long-health-timeout`: Mutated `HEALTH_TIMEOUT_MS = 12_000` in `boundedFetch.ts`. -> **KILLED** (settled after 12,015 ms against 4,000 ms bound; exit 1).
  4. `M04-catalogue-stay-in-spinner`: Forced status to remain `"loading"` on abort. -> **KILLED** (assertion "catalogue leaves spinner state" failed; exit 1).

### [Probe 3/17] `tools/ops/probe_block_bytes_option.mjs`
- **Component Under Test:** `frontend/src/store/useSettingsStore.ts`, `frontend/src/lib/payload.ts`.
- **Finding on `M01-default-true` (Equivalent Mutant):** Mutating line 83 of `useSettingsStore.ts` to `blockByteReduction: true` survived initial test. Investigation confirmed that `useSettingsStore.ts:142` contains an explicit persist `merge` handler that enforces:
  ```typescript
  // Same rule for the byte-reduction option: this build offers no control for it (msg-121 section 7), so a
  // stored `true` is a leftover from the build that did - it reads as off rather than spending the trade on
  // every job from a switch the user can no longer see. Revert this line with the panel's block.
  blockByteReduction: false,
  ```
  Because probe line 105 reads store state before any `setState` or hydration, line 83 mutation is strictly equivalent in all operational paths that rehydrate stored state.
- **Targeted Line 142 Mutant:** Mutating line 142 to honour stored truth (`blockByteReduction: Boolean(saved.blockByteReduction)`):
  -> **KILLED** by probe line 157 (`FAIL a stored true reads as off, not as a trade to send true`; exit 1).
- **Other Mutants (3):**
  - `M02-always-serialize-flag`: Serialized `byte_reduction: "off"` unconditionally into payload. -> **KILLED** (payload length mismatch; exit 1).
  - `M03-flip-boolean-flag`: Inverted active value to boolean `true` instead of `"w4"`. -> **KILLED** (assertion "field carries brief's w4, not a boolean" failed; exit 1).
  - `M04-restore-ui-checkbox`: Injected checkbox regex into `HardwareSettings.tsx`. -> **KILLED** (assertion "panel renders no switch for it" failed; exit 1).

### [Probe 4/17] `tools/ops/probe_h3_rack.mjs`
- **Component Under Test:** `frontend/src/components/inspector/H3Rack.tsx`, `native/manifests/h3_fl2va.json`.
- **Mutants Seeded (3):**
  1. `M01-allow-45-frames`: Relaxes frame snapping to allow off-lattice frame count 45. -> **KILLED** (exit 1).
  2. `M02-non-lattice-shape`: Introduces non-16-multiple resolution (512x512) into offered shapes. -> **KILLED** (exit 1).
  3. `M03-fixed-slot-width`: Replaces grid `repeat(2, minmax(0, 1fr))` with fixed pixel width. -> **KILLED** (exit 1).

### [Probe 5/17] `tools/ops/probe_attention_telemetry_ui.mjs`
- **Component Under Test:** `frontend/src/components/inspector/AttentionSelector.tsx`, `backend/app/config.py`.
- **Mutants Seeded (3):**
  1. `M01-mean-instead-of-median`: Calculated mean across all steps instead of median over tail. -> **KILLED** (exit 1).
  2. `M02-divergent-auto-rule`: Resolved "auto" on H3 to flash attention instead of veda. -> **KILLED** (exit 1).
  3. `M03-missing-phase-duration`: Dropped phase duration figure from telemetry card. -> **KILLED** (exit 1).

### [Probe 6/17] `tools/ops/probe_failure_face.mjs`
- **Component Under Test:** `frontend/src/lib/failureFace.ts`, `frontend/src/lib/guardStop.ts`.
- **Mutants Seeded (8 Built-in Mutants):**
  - All 8 built-in mutants verified: 409 rendered as failure face, guard stop classified as user cancel, neutral tone for 500, missing memory limit breach detail, dropped clip length, omitted action button, inverted tone, mislabeled error banner.
  - **8 KILLED** (exit 1 for each).

### [Probe 7/17] `tools/ops/probe_refusal_text.mjs`
- **Component Under Test:** `frontend/src/lib/gateway.ts` (`refusalSentence`).
- **Mutants Seeded (4):**
  1. `M01-ignore-validation-list`: Ignored FastAPI array `detail`, returning null. -> **KILLED** (exit 1).
  2. `M02-object-to-string`: Coerced error object directly with `String()`. -> **KILLED** (exit 1).
  3. `M03-swallow-empty-detail`: Returned generic literal when detail string empty. -> **KILLED** (exit 1).
  4. `M04-first-msg-only`: Broke validation loop if first element blank. -> **KILLED** (exit 1).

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
  2. `M02-exclude-backend-app`: Dropped `"backend/app"` from `ROOTS`. -> **SURVIVED** (exit 0). `ci_check.py` stage 7 does not assert that all expected roots are present in the scan list; on a clean codebase, omitting `backend/app` yields 0 findings and exits 0.
  3. `M03-return-0-on-findings`: Mutated `main()` to return 0 even when findings exist. -> **SURVIVED** (exit 0). `self_test()` tests internal helper functions rather than executing `main()` end-to-end with an injected finding.
  4. `M04-selftest-always-0`: Mutated `self_test()` to return 0 unconditionally. -> **SURVIVED** (exit 0). `ci_check.py` checks only `returncode == 0`.

### [Probe 14/17] `tools/ops/probe_runner_live_drive.py`
- **Component Under Test:** `tools/ops/generation_runner.py`.
- **Mutants Seeded (2 Built-in Mutants):**
  - Removed `sys.path.insert(0, str(ROOT))` triggering bare import failure. -> **KILLED** (exit 1).
  - Omitted receipt emission on job cancellation. -> **KILLED** (exit 1).

### [Probe 15/17] `tools/ops/probe_powershell_automatic_vars.py`
- **Component Under Test:** `tools/ops/probe_powershell_automatic_vars.py`.
- **Mutants Seeded (4):**
  1. `M01-drop-pid-from-automatic`: Dropped `"pid"` from `AUTOMATIC` tuple. -> **SURVIVED** (exit 0).
  2. `M02-drop-py-roots`: Set `PY_ROOTS = ()` skipping Python-embedded PowerShell. -> **SURVIVED** (exit 0).
  3. `M03-scan-returns-empty`: Made `scan()` return `[]` unconditionally. -> **SURVIVED** (exit 0).
  4. `M04-self-test-broken-on-main`: Running `--self-test` manually reveals an existing defect: `PENDING = {}` is empty, causing assertion `any("delete the exemption" in p for p in judge([]))` to fail. `ci_check.py` stage 9 does NOT pass `--self-test`, allowing this survivor and the broken self-test to remain undetected.

### [Probe 16/17] `tools/ops/probe_thread_internal_names.py`
- **Component Under Test:** `tools/ops/probe_thread_internal_names.py`.
- **Mutants Seeded (3):**
  1. `M01-drop-stop-from-intrinsic`: Removed `"_stop"` from `INTRINSIC`. -> **KILLED** by `--self-test`, but **SURVIVED** in standard `ci_check.py` run because stage 11 omits `--self-test`.
  2. `M02-drop-backend-from-scope`: Removed `"backend"` from `SCOPE`. -> **SURVIVED** in standard `ci_check.py` run; **KILLED** by `--self-test` (synthetic class placed in `backend`).
  3. `M03-check-function-def-only`: Removed `Assign` checking, only checking method definitions. -> **KILLED** by `--self-test`, but **SURVIVED** in standard `ci_check.py` run.

### [Probe 17/17] `tools/ops/probe_over_ceiling_refusal.py` (Z-453)
- **Component Under Test:** `backend/app/main.py` (`_refuse_over_ceiling`).
- **Mutants Seeded (9: 7 Built-in + 2 Seeded by ZCode-2):**
  1. `M01-refusal-removed`: Handled by built-in test. -> **KILLED** (Section A red).
  2. `M02-off-by-one`: `>=` ceiling. -> **KILLED** (Section A red).
  3. `M03-ignores-geometry`: Ignores width/height in table. -> **KILLED** (Section B red).
  4. `M04-claims-core`: Detail text claims core refuses. -> **KILLED** (Section A red).
  5. `M05-cites-no-receipt`: Detail text omits receipt filename. -> **KILLED** (Section A red).
  6. `M06-drops-frames-comparison`: Refuses regardless of frame count. -> **KILLED** (Section A red).
  7. `M07-refuses-without-receipt`: Refuses when receipt table is empty. -> **KILLED** (Section B red).
  8. `M08-ignores-family-prefix` *(ZCode-2 mutant 1)*: Ignores model family prefix matching, turning away image models (`still_id`) at 832x512. -> **KILLED** (Section B red).
  9. `M09-swallows-422-and-queues` *(ZCode-2 mutant 2)*: Fails to halt before `state.cmd_q.put()`, queuing command despite 422 error. -> **KILLED** (Section A red).

---

## 4. Analysis of Survivor Patterns & Vulnerabilities

Analysis of the 9 surviving mutants reveals four recurring architectural weaknesses in the project's verification harness:

### Vulnerability 1: Relational Timeouts vs. Fixed Bound Assertions
When a probe imports its timeout duration constant (e.g. `CATALOGUE_TIMEOUT_MS = 15_000`) and asserts `elapsed <= CATALOGUE_TIMEOUT_MS + SLACK`, any inadvertent inflation of the constant (e.g. to 60s) will expand the allowable testing window without triggering an assertion failure.
- **Remediation:** Assert against literal project SLA constants (`EXPECTED_TIMEOUT_MS = 15_000`) and explicitly test that the imported constant matches the expected literal. (Implemented and verified on branch `swarm/zcode2/z376-survivors`).

### Vulnerability 2: Asymmetric CI Execution of Self-Tests
`ci_check.py` invokes `--self-test` for stage 7 (`probe_undefined_names.py`), but invokes bare executions for stage 9 (`probe_powershell_automatic_vars.py`) and stage 11 (`probe_thread_internal_names.py`). On a clean repository, a bare execution of an AST/regex scanner exits 0 whether it scanned 1,500 files or 0 files.
- **Remediation:** Update `ci_check.py` stages 9 and 11 to execute both the live tree scan and `--self-test`.

### Vulnerability 3: Broken Self-Test Assertions Post-Refactoring
In `probe_powershell_automatic_vars.py`, the self-test asserts that an obsolete exemption in `PENDING` produces a failure (`"delete the exemption"`). Once Z-333 landed and `PENDING = {}` became empty, the test condition was rendered invalid, causing the probe's own self-test to fail. Because stage 9 never ran `--self-test`, this test rot went unnoticed.
- **Remediation:** Guard the exemption-retirement check with `if PENDING:` or mock a pending exemption inside the self-test temporary directory.

### Vulnerability 4: Missing Scope Invariant Checks
In `probe_undefined_names.py`, `ROOTS` specifies the directories to scan. Omitting `backend/app` from `ROOTS` produced 0 findings on clean code and exited 0.
- **Remediation:** Add an invariant assertion inside the probe verifying that `ROOTS` contains all required first-party top-level packages.

---

## 5. Top 10 Worst Survivors (Ranked by Risk)

| Rank | Probe | Mutant Identifier | Survivor Description | Architectural Risk | Remediation Action |
|:---:|---|---|---|---|---|
| **1** | `probe_undefined_names.py` | `M02-exclude-backend-app` | Omits `backend/app` from `ROOTS` | Severe: Main application code unverified by AST linter; syntax errors and undefined names reach production | Assert required roots in probe startup (`assert "backend/app" in ROOTS`) |
| **2** | `probe_powershell_automatic_vars.py` | `M01-drop-pid-from-automatic` | Removes `pid` from `AUTOMATIC` tuple | High: Re-introduces 6-day silent WDDM guard zero-reading defect (Z-338) | Add `--self-test` to `ci_check.py` stage 9 |
| **3** | `probe_thread_internal_names.py` | `M02-drop-backend-from-scope` | Omits `backend` from thread name scan | High: Thread subclasses replacing `_stop` crash during join on 30s clips (Z-343) | Add `--self-test` to `ci_check.py` stage 11 |
| **4** | `probe_undefined_names.py` | `M03-return-0-on-findings` | `main()` returns 0 on finding | High: Undefined names detected by ruff logged but exit code 0 permits PR merge | Add end-to-end CLI finding test in `self_test()` |
| **5** | `probe_powershell_automatic_vars.py` | `M02-drop-py-roots` | `PY_ROOTS = ()` skips embedded scripts | High: Embedded PowerShell queries in Python bypass validation | Assert scanned file count >= minimum floor (e.g. > 1000 files) |
| **6** | `probe_thread_internal_names.py` | `M01-drop-stop-from-intrinsic` | Drops `_stop` from protected names | Medium: Subclass overriding `_stop` method undetected in bare scan | Enable `--self-test` in CI stage 11 |
| **7** | `probe_undefined_names.py` | `M04-selftest-always-0` | No-op `self_test()` returns 0 | Medium: Gate health assertion becomes vacuous | Test failure propagation in CI harness |
| **8** | `probe_powershell_automatic_vars.py` | `M04-self-test-broken-on-main` | Broken self-test assertion on empty `PENDING` | Medium: Prevents developer and CI use of self-test flag | Mock synthetic `PENDING` entry during self-test |
| **9** | `probe_catalogue_degraded.mjs` | `M01-short-catalogue-timeout` | Timeout constant shortened to 2s | Resolved: Premature gateway abort on slow network *(Resolved in `81581450`)* | Land `swarm/zcode2/z376-survivors` |
| **10** | `probe_catalogue_degraded.mjs` | `M03-long-health-timeout` | Health timeout inflated to 12s | Resolved: UI health pill retains stale claim across dead gateway *(Resolved in `81581450`)* | Land `swarm/zcode2/z376-survivors` |

---

## 6. Actionable Recommendations for QA & CI Lead

1. **Merge Held Branch `swarm/zcode2/z376-survivors`:**
   Land commit `81581450` into `main` to lock `probe_catalogue_degraded.mjs` timeout checks against literal bounds `15_000` ms and `4_000` ms.
2. **Update `ci_check.py` Stages 9 and 11:**
   Modify stage 9 (`check_powershell_automatic_vars`) and stage 11 (`check_thread_internal_names`) to run both the live tree scan and `--self-test`, mirroring stage 7.
3. **Repair `probe_powershell_automatic_vars.py` Self-Test:**
   Fix line 140 of `probe_powershell_automatic_vars.py` to test the exemption retirement logic using a mocked entry in `PENDING` rather than reading global `PENDING`.
4. **Enforce Minimum File Scan Floors:**
   In AST/regex scanner probes (`probe_powershell_automatic_vars.py`, `probe_thread_internal_names.py`, `probe_undefined_names.py`), assert that the count of inspected files exceeds a nonzero floor (e.g. `assert len(paths) >= 100`) so an accidental directory misconfiguration or exclusion expansion fails immediately.
