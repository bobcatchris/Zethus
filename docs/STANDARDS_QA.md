# Quality Assurance & CI Standards

This document establishes the mandatory Quality Assurance and Testing protocols for Zethus.

---

## 1. Native-Only Architecture Policy

* **Legacy & Hybrid Backends are Deprecated:** We no longer support or build for the legacy PyTorch worker backend or hybrid routes.
* **Native Core Focus:** All active models, adapters, quantizations, and pipelines run natively on the C++/CUDA/HIP `zethus-core` runtime.
* Gateway and configuration remain strictly torch-free (`AGENTS.md` Rule 3).

---

## 2. Red-Light / Green-Light Bug Fix Protocol

Every bug report or defect must follow a strict, demonstrable Test-Driven Development (TDD) lifecycle:

```
[ Defect Reported ]
         │
         ▼
[ Step 1: Write Reproducing Test ]  ──> Run Test ──> MUST FAIL (RED LIGHT)
         │                                            (Proves bug is real & captured)
         ▼
[ Step 2: Implement Fix ]
         │
         ▼
[ Step 3: Re-run Test & CI ]        ──> Run Test ──> MUST PASS (GREEN LIGHT)
         │                                            (Proves fix works & no regression)
         ▼
[ Ready for Landing ]
```

### Invariant:
**The owner must NEVER encounter the same bug twice.** If a defect slips through without a red/green regression test, the task is considered incomplete.

---

## 3. Mandatory CI Coverage for New Features

Every new capability, route, model quant, or UI control must land with automated CI assertions:
* Backend/Gateway changes: Add dedicated verification in `tools/ops/probe_<feature>.py`.
* Native Core changes: Add unit/integration tests in `native/tests/`.
* Frontend / Studio changes: Add static and wire assertions in `tools/ops/probe_<feature>.mjs`.

---

## 4. Running the Test Suites (How to Run CI)

The project CI is split into distinct layers. Run them in the following order before declaring any work ready to land:

### Layer 1: Unified 15-Stage Local CI
Enforces repository hygiene, static types, imports, memory limits, and route pins:
```bash
python tools/ops/ci_check.py
```
*Must return: `[VERDICT: GREEN] All local CI checks passed`.*

### Layer 2: Frontend Production Build & Probes
Ensures TypeScript strictness, JSX packaging, and client-side wire invariants:
```bash
# 1. Typecheck & bundle build
cd frontend && npm run build && cd ..

# 2. Targeted frontend probes (Node.js)
node tools/ops/probe_camera_motion.mjs
node tools/ops/probe_h3_feedback_fixes.mjs
node tools/ops/probe_user_presets.mjs
node tools/ops/probe_route_limits.mjs
```

### Layer 3: Native Core C++ Test Suite
Compiles and verifies C++ model bindings, memory layouts, and kernel bridges:
```bash
# Run the complete native suite runner:
python tools/ops/native_suite.py

# Or run specific test binaries directly:
./Temp/build/linux-gcc-cuda-release/bin/adapter_binding_test
./Temp/build/linux-gcc-cuda-release/bin/h3_adapters_test
./Temp/build/linux-gcc-cuda-release/bin/ipc_engine_test
```

### Layer 4: Full Probe Sweep (Before Merging to Main)
```bash
python tools/ops/probe_sweep.py
```
Runs every active Python and Node probe across all components.
