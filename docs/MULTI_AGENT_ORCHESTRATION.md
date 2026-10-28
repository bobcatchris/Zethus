# Multi-Agent Orchestration Protocol for Project Zethus

**Scope:** Coordinating multiple autonomous coding agents operating across different IDEs and tools (**Cursor**, **ZCode**, **WorkBuddy**, **DeepSeek / Antigravity**) simultaneously on `https://github.com/chrisconcepcion/Zethus`.

---

## 1. The 4 Fundamental Failure Modes to Prevent

When multiple agents work in parallel across different applications, projects fail for four specific reasons:
1. **File Overwrite Collisions:** Two agents editing the same file concurrently, creating merge conflicts.
2. **Hardware Thrashing (OOM / System Crash):** Two agents launching GPU workloads or Python benchmarks simultaneously.
3. **Task Collision:** Two agents solving the same bug or rewriting the same component differently.
4. **Premise Drift:** An agent operating on stale assumptions because it didn't pull before starting.

---

## 2. Pillar 1: Subsystem Domain Partitioning (Zero File Collisions)

Each agent must be assigned to an **exclusive subsystem boundary**. Agents must **never** edit files outside their designated domain:

| Domain | Assigned Role | Directory Boundary | Files Owned Exclusively |
|---|---|---|---|
| **Domain 1: Native C++ Core** | `Agent-Native` (Cursor) | `src-core/` / `native/` | C++20 engine, CMake, HIP/CUDA plugins, vendor GEMM runners |
| **Domain 2: Gateway & IPC Bridge** | `Agent-Bridge` (ZCode) | `backend/app/` | `engine_bridge.py`, `worker.py`, `main.py`, IPC protobuf client |
| **Domain 3: Studio UI & WebSockets** | `Agent-UI` (WorkBuddy) | `frontend/` | `frontend/src/` (Stage, Inspector Deck, Composer, Zustand stores) |
| **Domain 4: Verification, Ops & CI** | `Agent-Lead` (Antigravity/DeepSeek) | `tools/ops/`, `docs/` | `ci_check.py`, benchmarks, test receipts, `BOARD.md` management |

> [!IMPORTANT]
> **Strict Rule:** If Agent-Native needs a change in the frontend or gateway, it does **not** edit those files. It writes the requirement in `MAILBOX.md` or defines the protobuf schema, and assigns the task to Agent-UI or Agent-Bridge.

---

## 3. Pillar 2: Task Claiming via `BOARD.md` (Atomic Locking)

Before any agent writes a single line of code:
1. **Pull Latest:** Run `git pull --rebase origin main`.
2. **Inspect `BOARD.md`:** Check the Active Board table.
3. **Atomic Claim Commit:**
   - Change the task row in `BOARD.md` from `TODO` to `DOING [Agent-Name: App]`.
   - Commit and push immediately:
     ```bash
     git commit -am "chore(board): claim Z-054 by Agent-Native (Cursor)"
     git push origin main
     ```
4. **Collision Rule:** If the push is rejected because another agent claimed it first, `git pull --rebase`, accept that the task is claimed, and pick another unassigned `TODO` row.

---

## 4. Pillar 3: Hardware Lease Protocol (Strict Operating Law 1)

Only **one process** may touch the AMD Radeon RX 7900 XTX or NVIDIA GPU at any time.

1. **Before Launching ANY GPU Process (Python, benchmark, or native C++ run):**
   - Check if `Temp/gpu.lock` exists.
   - If `Temp/gpu.lock` exists: **DO NOT PROCEED**. Wait or work on non-GPU code (compilation, typechecking, frontend tests).
   - Verify no orphaned GPU processes exist:
     ```powershell
     Get-Process python, zethus-core -ErrorAction SilentlyContinue
     ```
2. **Acquiring the Lease:**
   - Create `Temp/gpu.lock` containing:
     ```json
     { "agent": "Agent-Native", "app": "Cursor", "task": "Z-054", "start": "2026-10-27T20:15:00" }
     ```
3. **Releasing the Lease:**
   - Immediately upon benchmark completion or failure, delete `Temp/gpu.lock`.
   - Never leave an orphan process holding VRAM.

---

## 5. Pillar 4: Git Branching & Merging Strategy

- **Feature Branches:** Agents work on dedicated feature branches:
  * `feat/native-core-ltx`
  * `feat/ipc-protocol`
  * `feat/studio-polish`
- **Verification Gate Before Merge:**
  Before any branch is merged into `main`, it must pass the local CI checklist:
  * Frontend: `cd frontend && npm run build` (zero errors)
  * Backend: `python tools/ops/ci_check.py` (all 5 stages GREEN)
  * Hardware check: 0.0 MB shared GPU memory spill
- **Merge & Proof:**
  * Merge with rebase or PR: `git checkout main && git merge feat/...`
  * Update `BOARD.md` to `DONE` with the commit hash and proof receipt path in `outputs/receipts/`.

---

## 6. Daily Agent Prompt Template

Paste this to any agent in Cursor, ZCode, WorkBuddy, or DeepSeek when starting a session:

```markdown
You are an autonomous engineering agent on Project Zethus (https://github.com/chrisconcepcion/Zethus).
You are collaborating with other agents working simultaneously in other IDEs.

Your Operating Rules:
1. Always run `git pull --rebase origin main` before reading files or starting work.
2. Read `BOARD.md` and `MAILBOX.md` first. Never work on a task marked DOING by another agent.
3. Stay strictly within your assigned domain boundary:
   - Do not edit files outside your assigned subsystem.
4. Respect Operating Law 1: Never launch a GPU process if `Temp/gpu.lock` exists.
5. Every completed task must be verified with `tools/ops/ci_check.py` and recorded in `BOARD.md`.
```
