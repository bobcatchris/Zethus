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

# 3. re-export the Obsidian vault (delete the view file first - step 4 restores the tuned one)
Remove-Item S:\Zethus\graph-vault\.obsidian\graph.json -Force -ErrorAction SilentlyContinue
& $GF export obsidian --dir S:\Zethus\graph-vault

# 4. re-apply the tuned graph view (source-tree groups + forces) and hand the file back
python tools\ops\graph_view.py

# 5. re-export the standalone HTML graph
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

## Current state (refreshed 2026-11-12 00:26 to 00:33 by Z-659; first run 2026-10-25)

| | value |
|---|---|
| files in scope | last full-corpus report (2026-11-09): **2,873 files**, ~5,024,752 words, **97 unclassified** (code pass only, docs not yet in graph; first run had 140 code and 8 docs); the 2026-11-12 refresh was incremental (255 re-extracted, 2,640 cached/unchanged, 19 deleted) |
| nodes | **57,290** (55,487 at the 2026-11-09 refresh; 2,277 at the first run) |
| edges | **135,563** (131,761 at the 2026-11-09 refresh; 4,580 at the first run); 92% EXTRACTED, 8% INFERRED (avg confidence 0.89; 11,178 INFERRED edges) |
| communities | **1,352** (1,387 at the 2026-11-09 refresh; 125 at the first run; 1,034 shown, 318 thin omitted) |
| vault notes | **58,062** written by the final export of this refresh (the vault holds **58,855** .md notes excluding `.obsidian/`; 2,402 at the first run); the export pruned **518** notes for nodes that left the graph and skipped **580** pre-existing notes it does not own on the final pass (**829** at the 2026-11-06 refresh), so those keep their older text (Z-659) |
| token cost | 0 input / 0 output (AST-only `--code-only` pass; the docs markdown pass is still NOT YET DONE) |

The corpus is current with `main`: `graphify-out/graph.json` was written at 2026-11-12
00:26 to 00:28 from commit `e68331a32a1883e7919ed17e3178078b5ad437b8` (`e68331a3`) - run
`git rev-parse HEAD` and compare to check if the graph is stale. Run
`graphify update .` after code changes (no API cost).

The tuned Obsidian view (source-tree groups, filters, repel and link distances) is now
durable: the refresh recipe deletes `graph-vault/.obsidian/graph.json` before the export
(so the export writes fresh community colour groups) and then runs
`python tools/ops/graph_view.py`, which prepends the source-tree groups, keeps the
community groups behind them, applies the view settings and releases the view file from
the export manifest so the next export leaves it alone.

| top hubs | first run only: `Device` 114, `offload` 63, `Pool` 39, `cn()` 35, `_configure()` 32, `CUstream` 27, `EngineWorker` 23, `SafeTensorFile` 23, `AutoPreload` 21, `TelemetryHub` 20; the refreshed list is in `graphify-out/GRAPH_REPORT.md` (built on main at commit `e68331a3`, the close of the 2026-11-12 refresh) |

Checked 2026-11-04 (Argon, Z-520): `graphify explain desktop_dedicated_mb` returns the node (`rocm_pacing.py` L362, degree 5, called by `_bank_desktop_mb` at `engine_bridge.py` L3473). `graphify affected rocm_pacing` with the bare name answers "No unique node match" because the name matches both the file and its community; use `graphify affected rocm_pacing.py`.

Excluded by `.graphifyignore`: `ckpts/` (150 GB of weights), the vendored
`kokon_bench/rocm/` + `kokon_bench/vulkan/` binary bundles (24 DLLs, EXEs, HIP
`.so`/`.pyd` builds), `kokon_ref/` (upstream reference checkout), `node_modules/`,
`outputs/`, `Temp/`, `BOARD.md`, `MAILBOX.md`.

The `.hip`/`.cpp` kernel **sources** do stay in scope; only their compiled output is
excluded.

## Obsidian caveats

- `graphify export obsidian` **writes** `.obsidian/graph.json` with one generated
  `tag:#community/...` colour group per community and nothing else; it rewrites that file
  on every export while the vault manifest (`graph-vault/.graphify_obsidian_manifest.json`)
  lists it as owned, which wiped the tuned graph view. The refresh recipe therefore removes
  the file before exporting (step 3) and runs `python tools/ops/graph_view.py` after it
  (step 4), which drops any source-tree group a previous run added, prepends the tuned
  source-tree groups, applies the view settings and releases the view file from the
  manifest, so the next export leaves the tuned file alone. `python tools/ops/graph_view.py
  --check` verifies the tuned view without writing.

  Tuned groups (regex, because the vault is FLAT — one note per symbol at the root, so
  `path:` groups never match, and Obsidian's `[property:value]` search is an EXACT
  match, so only the regex form does a substring match on the `source_file:`
  frontmatter):
  - `/source_file: "backend/` — green
  - `/source_file: "frontend/` — blue
  - `/source_file: "docs/` — yellow

  Plus `showOrphans: false`, `hideUnresolved: true`, `repelStrength: 12`,
  `linkDistance: 180`.

  The source-tree groups sit first, so they take precedence over the community colour
  groups the tool keeps behind them; nodes outside those three trees keep their community
  colour.
- The vault is **58,062 notes** written by the export (the vault holds **58,855** .md notes
  excluding `.obsidian/`; 2,402 at the first run) — the note list is noisy (one note per
  symbol). Use the
  **graph view** and the Canvas (`graph.canvas`) rather than browsing files.
- Hand-written vault folders that exports do **not** touch: `architecture/`,
  `logs/`, `inbox/`, `permanent/`, `templates/`, plus the pre-existing root notes the
  export skipped (580 on the final pass of this refresh, 829 on its first pass; 497 at the
  2026-11-06 refresh) keep their older text.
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
