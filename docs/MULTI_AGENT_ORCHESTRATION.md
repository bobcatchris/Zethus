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
| **Domain 1: Native C++ Core** | `Agent-Native-Core` (Cursor) | `native/` | C++20 engine, CMake, HIP/CUDA plugins, vendor GEMM runners |
| **Domain 2: Gateway & IPC Bridge** | `Agent-Bridge` (ZCode) | `backend/app/` | `engine_bridge.py`, `worker.py`, `main.py`, IPC protobuf client |
| **Domain 3: Studio UI & WebSockets** | `Agent-UI` (WorkBuddy) | `frontend/` | `frontend/src/` (Stage, Inspector Deck, Composer, Zustand stores) |
| **Domain 4: Verification, Ops & CI** | `Agent-Lead-QA` (DeepSeek / Antigravity) | `tools/ops/`, `docs/`, `outputs/receipts/` | `ci_check.py`, hardware lease, probes, receipts, `BOARD.md` / `MAILBOX.md` ownership |

> [!IMPORTANT]
> **Strict Rule:** If Agent-Native needs a change in the frontend or gateway, it does **not** edit those files. It writes the requirement in `MAILBOX.md` or defines the protobuf schema, and assigns the task to Agent-UI or Agent-Bridge.
>
> **QA exception:** a red CI gate blocks every domain. The QA lead may make the smallest possible repair
> anywhere in the tree to restore the gate (for example a brand-purity string), and says so in
> `MAILBOX.md` in the same commit. It does not take over the owning agent's feature work.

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

Only **one process** may touch the AMD Radeon RX 7900 XTX or NVIDIA GPU at any time. `Temp/gpu.lock` is
the authority on whether the card is free; checking it by hand is not enough.

1. **Check before launching ANY GPU process (Python, benchmark, native C++ run):**
   ```powershell
   python tools/ops/gpu_lease.py status
   ```
   The tool (QA domain, no GPU context of its own) reports:
   - `free` — no live lease and no process holding meaningful GPU memory: proceed;
   - `held` — a live holder: do not proceed; work on host code, frontend, docs or probes;
   - `stale` — the recorded PID is gone: clear it (`release --stale`) after checking that no GPU process
     is alive, then acquire normally.

2. **Acquire the lease:**
   ```powershell
   python tools/ops/gpu_lease.py acquire --agent Agent-Native --task Z-054
   ```
   It refuses when a live lease exists or any other process already holds dedicated or shared GPU memory
   above the threshold, writes `Temp/gpu.lock` (agent, task, PID, start, GPU snapshot) and appends a
   receipt under `outputs/receipts/`.

3. **While holding:** exactly one GPU job or batch. No second process, worker, benchmark or second
   backend beside it. One job at a time, even if it fails.

4. **Release:** `python tools/ops/gpu_lease.py release --agent <name>` immediately on success or failure.
   Never leave an orphan process holding VRAM. A lock whose PID is dead is stale and may be cleared by
   the QA lead.

5. **External holders count too.** An application outside this repo (a reference app, a browser tab doing
   GPU work, a game) is a holder. If `status` reports a non-lease process above the threshold, wait; the
   QA lead records the hold rather than overriding it.

> A laptop-lid close, a crash or a killed terminal can leave the lock behind. Treat `stale` as a normal
> state: verify with `Get-Process`, then clear it. Never delete a lock whose PID is alive.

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
  * Hardware check: 0.0 MB shared GPU memory spill for any run that touched the card
- **Red main is a stop-the-line event.** When `ci_check.py` is RED on `main`, the QA lead posts the failing
  stage and the offending file/line in `BOARD.md` and `MAILBOX.md`, repairs it or assigns it to the
  owning agent, and re-runs the gate. Only claim commits (a `BOARD.md` row change) may land while the gate
  is red; feature commits wait for GREEN.
- **Merge & Proof:**
  * Merge with rebase or PR: `git checkout main && git merge feat/...`
  * Update `BOARD.md` to `DONE` with the commit hash and proof receipt path in `outputs/receipts/`.

---

## 7. Verification receipts (`outputs/receipts/`)

Every claim that reaches a `DONE` row names a receipt that exists on disk. The QA domain owns the format.

- **Name:** `YYYYMMDD-HHMMSS_<task>_<what>_<verdict>.json` for timed runs
  (`20261026-154514_z022_final_turbo_balloon_pass.json`), or `YYYYMMDD-z<NNN>_<what>.json` for a
  same-day static/CPU check (`20261026-z021_model_list.json`).
- **Required fields:** `task` (the Z-id and words), `date`, `commit` (the tree the check ran on),
  `verdict` (`PASS`/`FAIL`), and the measured values the claim rests on. A GPU receipt also carries
  `profile`, peak dedicated MB, raw shared MB, pinned-held MB, allowance used, spill and the output path.
- **Mutants and probes:** a probe run records its count (`N PASS / M FAIL`) and the probe file name, so a
  reviewer can re-run it.
- **Sweep:** `python tools/ops/run_probes.py` runs every CPU probe in its own process and writes
  `outputs/receipts/<stamp>_probe_sweep.json`. Probes that open a GPU context are skipped (`--include-torch`
  runs the CPU-side torch ones; `probe_int8_kernels` and `probe_prompt_plus` are never run by it), and the
  runner exits 1 if any selected probe is red, so one command is the sweep a reviewer repeats.
- **Never** write a receipt for a run that did not happen, and never edit one after the fact; a correction
  is a new receipt that names the old one.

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
