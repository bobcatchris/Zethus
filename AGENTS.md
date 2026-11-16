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

## 6. Profiles are the memory manager's own: override, then model, then kind (split image 1, video 4)

The engine runs every family on the memory manager's own profiles, never a re-tuned layout.
Precedence: a user override chosen in Studio Settings, applied at the next job start; then, while
the model layer is on, the model's own stated default from its vendored model default; then the
per-kind split (image 1, video 4). One switch, `config`'s model-layer setting, turns the model
layer off and restores the kind split exactly; the stated defaults live in one table, and a job's
record names the layer that decided its profile. `config.MEMORY_PROFILES`,
`MEMORY_PROFILE_IMAGE_DEFAULT` and `MEMORY_PROFILE_VIDEO_DEFAULT` hold the kind split,
`config.set_profile_for_kind` composes the layers, and `engine_bridge._profile_pipe` is the only
place that applies the result. The single permitted override remains `pinnedMemory=False`.
Profile 1 is `HighRAM_HighVRAM` and Profile 4 is `LowRAM_LowVRAM`; `python tools/ops/ci_check.py`
enforces this statically (stage 4), and the `pinnedMemory=False` override exists because Windows
books pinned host RAM as shared GPU memory (rule 4).

## 7. Adding a model family means adding files, not editing shared registration lists

Register a new family by dropping files into globbed locations, so parallel lanes stop colliding
on a central list and `land.py` can auto-replay instead of forcing a manual rebase (the churn
Z-832/833/834 hit on `native/tests/CMakeLists.txt`):

- **Native model source** — `native/models/src/<family>.cpp`; `native/models/CMakeLists.txt` globs
  `src/*.cpp` (`CONFIGURE_DEPENDS`). Never hand-edit a source list.
- **Family host test** — `native/tests/families/<family>.cmake`, one `zethus_add_test` call with
  `SOURCES` relative to `native/tests/`; `native/tests/CMakeLists.txt` globs and includes
  `families/*.cmake` at its foot. Only homogeneous per-family host tests are fragments; the
  heterogeneous suite (GPU, sanitizer, fault, real-file benches) stays central.
- **Manifest** — `native/manifests/<family>.json` (already per-family).

## 8. M4 Host Exclusivity: Only touch items in the M4 lane

This host is machine **M4** (`windows+gfx1100`, AMD Radeon RX 7900 XTX 24 GB, `m4-agent`).
Agents working on this machine must **only** claim, move, or modify Kanboard cards and tasks assigned to the **M4** lane. Never touch, claim, or advance cards belonging to other machine lanes (`M1`, `M2`, `M3`, etc.).

- **Studio attention table** — auto-generated from `native/manifests/*.json` into
  `frontend/src/lib/declaredAttention.generated.ts` (`CORE_DECLARED_ATTENTION`) via
  `npm run codegen` (`frontend/scripts/generate_declared_attention.mjs`, verified with `--check`
  and `probe_attention_telemetry_ui.mjs`). Never hand-edit `declaredAttention.generated.ts`.
