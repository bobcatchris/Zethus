# AGENTS.md — permanent working rules for this repo

## 1. 3-Layer Context Navigation (Graphify + Obsidian Memory)

When exploring, planning, or debugging, query in three layers — do not start by
reading whole directories:

1. **Graphify** — `graphify-out/graph.json` (or `graphify-out/GRAPH_REPORT.md`) for
   code structure, call chains, and module boundaries. Use it to find *who calls
   what* and *which subsystem owns a behavior* without grepping.
2. **Obsidian vault** — `graph-vault/architecture/` for invariants and design
   decisions, `graph-vault/logs/` for session continuity. These are hand-written and
   survive regeneration; the per-symbol notes at the vault root are generated and are
   overwritten on every export.
3. **Raw source** — `backend/...` / `frontend/src/...` only once you are actively
   reading or editing the target implementation.

Refresh commands and current graph stats: [`docs/GRAPHIFY.md`](docs/GRAPHIFY.md).

```powershell
$GF = "S:\Zethus\Temp\graphify-venv\Scripts\graphify.exe"
& $GF query "how does the vram pool cap allocations"
& $GF explain EngineWorker
& $GF affected offload      # reverse traversal: what breaks if this changes
```

## 2. Never write scratch to the system drive (C:)

C: is small and shared. Every tool temp/cache/venv artifact for this repo is pinned
under `S:\Zethus\Temp\` (gitignored). Run long extractions with
`TEMP`/`TMP`/`TMPDIR` pointed at `S:\Zethus\Temp`.

## 3. The gateway stays torch-free

`backend/app/main.py` and `backend/app/ws/` must never link the ROCm runtime.
Heavy work goes through `backend/app/engine/engine_bridge.py` into the worker
subprocess. Keep `backend/app/config.py` importable without torch.

## 4. Shared GPU memory must stay at 0.0 MB

`VRAM_SHARED_LIMIT_MB = 0.0`. Any nonzero value means Windows started paging
allocations into host RAM over PCIe — the performance cliff this project exists to
avoid. Treat a nonzero reading as a bug, not a tuning knob.

The reading the guard judges is the *spill*, not the raw "Shared Usage" counter (owner decision,
`MAILBOX.md` msg-007, Z-026): the process's shared GPU memory minus the pinned host memory its own
staged transfers hold (the framework's pinned allocator plus the memory manager's locked RAM) and a
256 MiB floor for the runtime (`backend/app/engine/shared_accounting.py`, `config.VRAM_SHARED_FLOOR_MB`).
Profile 4 stages blocks through pinned host slots on purpose and Windows books them as shared GPU memory
(0.6 to 1.2 GB across the families); that is not paging. A GPU allocation placed in shared memory is not
pinned host memory, so it counts in full and the guard cancels the job. `ZETHUS_SHARED_ALLOWANCE_MB` is a
diagnostic override, not a setting. The raw figure, the pinned figures and the allowance used ride on every
`vram` event. `python tools/ops/probe_shared_accounting.py` checks the arithmetic.

## 5. Generated graph artifacts are regenerated, not hand-edited

`graphify-out/` and the per-symbol notes in `graph-vault/` are build products
(both gitignored). Edit the source, then re-run the three-step refresh in
`docs/GRAPHIFY.md`. Only `graph-vault/architecture/`, `logs/`, `inbox/`,
`permanent/`, and `templates/` are hand-authored.

## 6. One memory profile: Profile 4

The engine runs every family, generation and test on the memory manager's Profile 4
(`LowRAM_LowVRAM`), exactly as shipped (owner rule, `MAILBOX.md` msg-004). Never switch to
another profile, never fall back, and never re-tune its offload layout, weight budgets or
layer streaming. `config.MEMORY_PROFILE` holds the number and `engine_bridge._profile_pipe`
is the only place that applies it. The single permitted override is `pinnedMemory=False`,
because Windows books pinned host RAM as shared GPU memory (rule 4).
`python tools/ops/ci_check.py` enforces this statically (stage 4).
