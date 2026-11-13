# Quality Assurance & Testing Standards

## Core Principles

1. **Every Feature Requires CI Tests (Regression Prevention)**
   - All new features, route entries, pipeline extensions, and UI controls must add automated tests integrated into the CI test suite (`tools/ops/ci_check.py`, backend pytest, or native test suites).
   - Tests must guard behavior against future regressions across all supported hardware configurations (e.g., RTX 5070 Ti, RX 9070 XT).

2. **Test-Driven Bug Resolution (Red-to-Green Anti-Regression Cycle)**
   - **Step 1 (Red / Failing Test):** Whenever a bug or defect is discovered, author an automated anti-regression test that specifically reproduces the failure. The test MUST fail before any fix is applied, proving the bug's presence.
   - **Step 2 (Implementation):** Implement the fix resolving the root cause.
   - **Step 3 (Green / Passing Test):** Re-run the reproducing test to verify it passes cleanly.
   - **Step 4 (Anti-Regression Retention):** The anti-regression test must be committed into the test suite and remain part of continuous testing to prevent the issue from ever recurring.

3. **Invariable Project Guardrails**
   - **Gateway Isolation:** `backend/app/main.py` and `backend/app/ws/` remain completely torch-free.
   - **Shared GPU Memory at 0.0 MB:** Any paging into host RAM over PCIe is considered a failure.
   - **Standard Memory Profiles:** All jobs strictly honor the designated profile policy (Profile 1 for still-images, Profile 4 for video) with zero unauthorized overrides.

---

## The Red-to-Green Workflow

When resolving any defect:

```text
[Bug Identified]
       │
       ▼
[Write Reproducing Test] ───> Run Test ───> Must FAIL (RED)
                                                  │
       ┌──────────────────────────────────────────┘
       ▼
[Implement Solution]
       │
       ▼
[Run Test Again] ───────────> Must PASS (GREEN)
       │
       ▼
[Run Full CI Suite] ────────> All stages GREEN
       │
       ▼
[Commit & Push] ────────────> Document card ID, red/green proof, and receipts
```

### 1. Authoring the Failing (Red) Test
- Create an isolated test or probe that exercises the failing code path.
- In native C++/CUDA components: Add a test case in the relevant test binary (e.g., `mock_backend_test`, `h3_pipeline_test`, `cuda_lora_branch_test`, etc.).
- In Python / API / Engine bridge: Add pytest test cases under `backend/tests/` or relevant tool probes.
- Validate the failure explicitly (non-finite output, mismatched latent SHA, exception, or bad state).

### 2. Implementation
- Apply minimal, targeted changes to address the underlying fault.
- Ensure compliance with all repository invariants and performance requirements.

### 3. Verification & CI Run
- Run the focused test to confirm the transition from RED to GREEN.
- Execute full repository CI validation:
  ```bash
  python tools/ops/ci_check.py
  ```
- Where native test suites are involved, ensure required toolchains (e.g., Ninja, CUDA / ROCm compiler) are on PATH and native test targets pass cleanly.

---

## Hardware Target Verification

Zethus targets dual-vendor hardware acceleration:
- **NVIDIA:** RTX 5070 Ti (CUDA, native W4A8 / W8A8 kernels, FP4 paths).
- **AMD:** RX 9070 XT (ROCm, native kernels, HIP paths).
- **Mock / CPU Fallback:** When validating mechanisms independent of specific GPU silicon, utilize the mock backend (`mock_backend.cpp`, `h3_pipeline_test`) with exact bit-level accounting and synchronous verification.

When testing generation quality or card-level behavior:
- Compare internal latent SHA256 hashes rather than raw container bytes (e.g., encoded MP4 bytes can be noisy or non-deterministic across encoder runs).
- Use true numerical types (e.g., true BF16 bit representations for LoRA probes).
- Track and report card execution receipts in task comments and commit messages.

---

## Kanboard & Task Tracking

- Any active work must be bound to a Kanboard task card (`tools/kb/kb.py`).
- Card status transitions must reflect reality:
  - `todo` -> `doing` when actively picked up.
  - Comment with precise technical findings, Red-to-Green proofs, and commit hashes.
  - `landing` or `done` once CI passes and verification is complete.
