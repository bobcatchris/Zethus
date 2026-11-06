# Graphify — code + docs knowledge graph (installed 2026-10-25)

Graphify turns this repo into a queryable knowledge graph (`graphify-out/graph.json`)
with an Obsidian vault projection (`graph-vault/`). Code is parsed locally with
tree-sitter — **no LLM, no API key, no token cost** in `--code-only` mode.

Companion setup in `S:/game` for reference; this mirrors it.

- Tool: `graphifyy` on PyPI (double-y — the bare `graphify` name is a different,
  unrelated npm package), CLI `graphify`. Installed **v0.9.95**.
- Installed **isolated, nothing on C:**: `S:/Zethus/Temp/graphify-venv` (Python venv;
  delete that one folder to uninstall). Pip cache pinned to `S:/Zethus/Temp/pip-cache`.
- Obsidian desktop already installed (`C:\Program Files\Obsidian`).

## Refresh (copy-paste)

```powershell
$GF = "S:\Zethus\Temp\graphify-venv\Scripts\graphify.exe"
$env:TEMP="S:\Zethus\Temp"; $env:TMP="S:\Zethus\Temp"; $env:TMPDIR="S:\Zethus\Temp"  # keep caches off C:

# 1. index code (incremental: only changed files re-parse; add --force after deleting code)
& $GF extract S:\Zethus --out S:\Zethus --code-only

# 2. regenerate the report + communities (--no-label keeps it offline; drop it to LLM-name)
& $GF cluster-only S:\Zethus --no-label --no-viz

# 3. re-export the Obsidian vault
& $GF export obsidian --dir S:\Zethus\graph-vault

# 4. re-export the standalone HTML graph
& $GF export html
```

Scope is controlled by `S:/Zethus/.graphifyignore` (`.gitignore` is still inherited).
Query without Obsidian:

```powershell
& $GF query "how does the vram pool cap allocations"
& $GF god-nodes --top 20
& $GF explain EngineWorker
& $GF path TelemetryHub Stage
& $GF affected offload          # reverse traversal: what breaks if this changes
```

## Current state (refreshed 2026-11-06 13:41 to 13:47 by ZCode-1, Z-659; first run 2026-10-25)

| | value |
|---|---|
| files in scope | 2,765 (2,733 cached or unchanged, 32 re-extracted, 0 deleted), code pass only (docs not yet in graph); the first run had 140 code and 8 docs |
| nodes | **54,894** (2,277 at the first run) |
| edges | **130,487** (4,580 at the first run); 92% EXTRACTED, 8% INFERRED |
| communities | 1,295 (125 at the first run) |
| vault notes | 55,692 (2,402 at the first run); the export pruned 513 notes for nodes that left the graph and skipped 497 pre-existing notes that its manifest does not own, so those 497 keep their older text (Z-659) |
| top hubs | first run only: `Device` 114, `offload` 63, `Pool` 39, `cn()` 35, `_configure()` 32, `CUstream` 27, `EngineWorker` 23, `SafeTensorFile` 23, `AutoPreload` 21, `TelemetryHub` 20; the refreshed list is in `graphify-out/GRAPH_REPORT.md` (built on main at commit `4bdbc3e4`, the last code landing before the refresh) |

The tuned Obsidian view (filters, groups, repel and link distances) is not in `graph-vault/.obsidian/graph.json` after the export; the export rewrites that file, so re-apply it by hand in the Filters panel (Z-659, not yet done).

Checked 2026-11-04 (Argon, Z-520): `graphify explain desktop_dedicated_mb` returns the node (`rocm_pacing.py` L362, degree 5, called by `_bank_desktop_mb` at `engine_bridge.py` L3473). `graphify affected rocm_pacing` with the bare name answers "No unique node match" because the name matches both the file and its community; use `graphify affected rocm_pacing.py`.

Excluded by `.graphifyignore`: `ckpts/` (150 GB of weights), the vendored
`kokon_bench/rocm/` + `kokon_bench/vulkan/` binary bundles (24 DLLs, EXEs, HIP
`.so`/`.pyd` builds), `kokon_ref/` (upstream reference checkout), `node_modules/`,
`outputs/`, `Temp/`, `BOARD.md`, `MAILBOX.md`.

The `.hip`/`.cpp` kernel **sources** do stay in scope; only their compiled output is
excluded.

## Obsidian caveats

- `graphify export obsidian` **owns `.obsidian/graph.json`** and rewrites it on every
  export, wiping the tuned graph view. Re-apply via the Filters panel (Groups) or by
  pasting into `.obsidian/graph.json`'s `colorGroups`.
  Current groups (regex, because the vault is FLAT — one note per symbol at the root,
  so `path:` groups never match, and Obsidian's `[property:value]` search is an EXACT
  match, so only the regex form does a substring match on the `source_file:`
  frontmatter):
  - `/source_file: "backend/` — green
  - `/source_file: "frontend/` — blue
  - `/source_file: "docs/` — yellow

  Plus `showOrphans: false`, `hideUnresolved: true`, `repelStrength: 12`,
  `linkDistance: 180`.
- The vault is 54,977 notes (2,402 at the first run) — the note list is noisy (one note per symbol). Use the
  **graph view** and the Canvas (`graph.canvas`) rather than browsing files.
- Hand-written vault folders that exports do **not** touch: `architecture/`,
  `logs/`, `inbox/`, `permanent/`, `templates/`.
- Vault lives on S: (`graph-vault/`, gitignored). Only Obsidian's own app cache lives
  on C: (`%APPDATA%/obsidian`).

## Docs (markdown) pass — NOT YET DONE

`--code-only` deliberately skips the markdown docs (ZETHUS_PRD.md,
ZETHUS_ARCHITECTURE_SPEC.md, ZETHUS_DESIGN_SYSTEM.md, `frontend/README.md`, ...).
8 docs are currently outside the graph.

The built-in semantic pass needs an LLM backend and **graphify reads no API key of
its own** — `GEMINI_API_KEY`/`GOOGLE_API_KEY` are unset on this machine. The `S:/game`
run solved this by having session-model agents read the docs directly and emit one
fragment JSON per doc against a node-id contract, then splicing them into
`graphify-out/graph.json` at the JSON level. That recipe is in
`S:/game/docs/GRAPHIFY.md` and `S:/game/docs/graphify-docs-pass/` — reuse it verbatim
if the docs need to be in the graph.
