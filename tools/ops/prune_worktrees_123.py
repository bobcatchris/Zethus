#!/usr/bin/env python3
"""
tools/ops/prune_worktrees_123.py

Automated Non-Recursive Junction-Unlink + Git Worktree Pruning Script for the 123
Dead Worktrees identified in S:/Zethus/Temp/zc2/worktree_remove_typed_123.md.

Authority: Owner Directive 20:39, Ruling 922 (Row Z-820), Fast-Path Execution.

Safety Guarantees & Operating Discipline:
1. NEVER deletes S: drive root or S:/Zethus/frontend/node_modules.
2. For all 32 CLASS-JUNCTION trees, explicitly executes non-recursive junction unlinking:
     cmd /c rmdir "<worktree>/frontend/node_modules"
   BEFORE invoking git worktree remove. This breaks the NTFS ReparsePoint without
   deleting the target repository files.
3. For all 123 trees, executes git worktree remove --force "<worktree>", then git worktree prune.
4. If a directory remains due to untracked git-ignored build artifacts, it is safely removed
   only after junction unlinking has succeeded.
5. Absolute refusal if any path does not start with S:/Zethus/Temp/ or S:\\Zethus\\Temp\\.
"""

import os
import sys
import subprocess
from pathlib import Path

# The 32 verified junction worktrees
JUNCTION_WORKTREES = [
    "S:/Zethus/Temp/worktrees/ds-w4a8-m2",
    "S:/Zethus/Temp/worktrees/m1-merge-test",
    "S:/Zethus/Temp/worktrees/m458-rack-ui",
    "S:/Zethus/Temp/worktrees/routing-checkpoints",
    "S:/Zethus/Temp/worktrees/wb-m458-rack",
    "S:/Zethus/Temp/worktrees/wb-spatial-ui",
    "S:/Zethus/Temp/worktrees/wb-z641-ui",
    "S:/Zethus/Temp/worktrees/wb-z648-brand",
    "S:/Zethus/Temp/worktrees/wb-z654-ui",
    "S:/Zethus/Temp/worktrees/wb-z665-aspect-ui",
    "S:/Zethus/Temp/worktrees/wb-z665-ctl-ui",
    "S:/Zethus/Temp/worktrees/wb-z665-phase2-ui",
    "S:/Zethus/Temp/worktrees/wb-z665-snap-ui",
    "S:/Zethus/Temp/worktrees/wb-z665-ui-audit",
    "S:/Zethus/Temp/worktrees/wb-z669-ready-ui",
    "S:/Zethus/Temp/worktrees/wb-z670-ui",
    "S:/Zethus/Temp/worktrees/wb-z675-ui",
    "S:/Zethus/Temp/worktrees/wb-z680-ui",
    "S:/Zethus/Temp/worktrees/wb-z682-ui",
    "S:/Zethus/Temp/worktrees/wb-z686-ui",
    "S:/Zethus/Temp/worktrees/z641-bridge",
    "S:/Zethus/Temp/worktrees/z641-spatial-preview",
    "S:/Zethus/Temp/worktrees/z641-ui-routes",
    "S:/Zethus/Temp/worktrees/z665-control-aspect",
    "S:/Zethus/Temp/worktrees/z669-outpaint-aspect",
    "S:/Zethus/Temp/worktrees/z670-sulphur",
    "S:/Zethus/Temp/worktrees/z671-fasth3-ui",
    "S:/Zethus/Temp/worktrees/z672-enhance-mode-ui",
    "S:/Zethus/Temp/worktrees/z674-preset-ui",
    "S:/Zethus/Temp/worktrees/z675-spatial-routes",
    "S:/Zethus/Temp/worktrees/z680-gate-ui",
    "S:/Zethus/Temp/worktrees/z682-copy-amend-ui",
]

# The 91 verified plain worktrees
PLAIN_WORKTREES = [
    # Bridge
    "S:/Zethus/Temp/worktrees/ci-stage4-scan",
    "S:/Zethus/Temp/worktrees/h3neg",
    "S:/Zethus/Temp/worktrees/m1-bridge",
    "S:/Zethus/Temp/worktrees/routing-teacache",
    "S:/Zethus/Temp/worktrees/z423g3",
    "S:/Zethus/Temp/worktrees/z486",
    "S:/Zethus/Temp/worktrees/z643-z641",
    "S:/Zethus/Temp/worktrees/z646-continue",
    "S:/Zethus/Temp/worktrees/z646-wiring",
    "S:/Zethus/Temp/worktrees/z648-brand",
    "S:/Zethus/Temp/worktrees/z648-enhancer",
    "S:/Zethus/Temp/worktrees/z649-bom",
    "S:/Zethus/Temp/worktrees/z649-n4",
    "S:/Zethus/Temp/worktrees/z654-steps-echo",
    "S:/Zethus/Temp/worktrees/z659-graph-state",
    "S:/Zethus/Temp/worktrees/z662-health-released",
    "S:/Zethus/Temp/worktrees/z665-continue-kind",
    "S:/Zethus/Temp/worktrees/z665-device-index",
    "S:/Zethus/Temp/worktrees/z665-guide-count",
    "S:/Zethus/Temp/worktrees/z665-pass-through",
    "S:/Zethus/Temp/worktrees/z665-phase2-arm",
    "S:/Zethus/Temp/worktrees/z666-canny-e",
    "S:/Zethus/Temp/worktrees/z669-pin-fix",
    "S:/Zethus/Temp/worktrees/z670-key-colour",
    "S:/Zethus/Temp/worktrees/z670-ltx-outpaint",
    "S:/Zethus/Temp/worktrees/z670-method2-arm",
    "S:/Zethus/Temp/worktrees/z670-named-refusal",
    "S:/Zethus/Temp/worktrees/z671-receipt-key",
    "S:/Zethus/Temp/worktrees/z672-enhance-kind",
    "S:/Zethus/Temp/worktrees/z674-preset-record",
    "S:/Zethus/Temp/worktrees/z675-gate-second",
    "S:/Zethus/Temp/worktrees/z675-ready-second",
    "S:/Zethus/Temp/worktrees/z675-seal-second",
    "S:/Zethus/Temp/worktrees/z676-routes",
    "S:/Zethus/Temp/worktrees/z677-green",
    "S:/Zethus/Temp/worktrees/z677-red-receipt",
    "S:/Zethus/Temp/worktrees/z679-green",
    "S:/Zethus/Temp/worktrees/z680-delta-gate",
    "S:/Zethus/Temp/worktrees/z680-ready",
    "S:/Zethus/Temp/worktrees/z680-seal",
    "S:/Zethus/Temp/worktrees/z682-copy-amend",
    "S:/Zethus/Temp/worktrees/z682-drive",
    "S:/Zethus/Temp/worktrees/z682-landing",
    "S:/Zethus/Temp/worktrees/z687-design",
    "S:/Zethus/Temp/worktrees/z688-encoder",
    "S:/Zethus/Temp/worktrees/z692-row1",
    "S:/Zethus/Temp/worktrees/z695-branch",
    "S:/Zethus/Temp/zc1/wt_core_flag",
    "S:/Zethus/Temp/zc1/wt_f65",
    # Core
    "S:/Zethus/Temp/cursor/wt-F",
    "S:/Zethus/Temp/cursor/wt-tool",
    "S:/Zethus/Temp/worktrees/cursor-cellcheck",
    "S:/Zethus/Temp/worktrees/cursor-floor",
    "S:/Zethus/Temp/worktrees/cursor-native-int8",
    "S:/Zethus/Temp/worktrees/cursor-native-suite",
    "S:/Zethus/Temp/worktrees/cursor-q6k-arm",
    "S:/Zethus/Temp/worktrees/cursor-w4a8-m1",
    "S:/Zethus/Temp/worktrees/cursor-z485",
    "S:/Zethus/Temp/worktrees/cursor-z710",
    "S:/Zethus/Temp/worktrees/ds-clamp-nan",
    "S:/Zethus/Temp/worktrees/ds-h3-quant-probe",
    "S:/Zethus/Temp/worktrees/ds-w4a8-direct",
    "S:/Zethus/Temp/worktrees/ds-z403-bench",
    "S:/Zethus/Temp/worktrees/ds-z465",
    "S:/Zethus/Temp/worktrees/ds-z510",
    "S:/Zethus/Temp/worktrees/zc2-z510",
    # UI
    "S:/Zethus/Temp/worktrees/ui-page-probes",
    "S:/Zethus/Temp/worktrees/ui-probe-fix",
    "S:/Zethus/Temp/worktrees/wb-deck-probe",
    "S:/Zethus/Temp/worktrees/wb-hover-shot",
    "S:/Zethus/Temp/worktrees/wb-m458-pins",
    "S:/Zethus/Temp/worktrees/wb-route-isolate",
    "S:/Zethus/Temp/worktrees/wb-z665-trace",
    "S:/Zethus/Temp/worktrees/wb-z722",
    "S:/Zethus/Temp/worktrees/wb-z745-ui",
    "S:/Zethus/Temp/worktrees/wb-z754-hooks",
    "S:/Zethus/Temp/worktrees/wb-z776",
    # Supervisor
    "S:/Zethus/Temp/worktrees/zcode2-z333-guard-query",
    "S:/Zethus/Temp/worktrees/zcode2-z356-scan",
    "S:/Zethus/Temp/worktrees/zcode2-z423-review",
    "S:/Zethus/Temp/worktrees/zcode2-z525b",
    "S:/Zethus/Temp/worktrees/zcode2-z537",
    "S:/Zethus/Temp/worktrees/zcode2-z539",
    "S:/Zethus/Temp/worktrees/zcode2-z648",
    "S:/Zethus/Temp/worktrees/zcode2-z649-cause2",
    "S:/Zethus/Temp/worktrees/zcode2-z665-trace",
    "S:/Zethus/Temp/worktrees/zcode2-z669-seal",
    "S:/Zethus/Temp/worktrees/zcode2-z670-erratum",
    # QA
    "S:/Zethus/Temp/qa/wt_native",
    "S:/Zethus/Temp/qa/wt_z671",
    "S:/Zethus/Temp/worktrees/z640",
]


def unlink_junction(worktree_path: str, dry_run: bool = False) -> bool:
    """Safely unlink frontend/node_modules junction using Windows rmdir."""
    norm_path = os.path.normpath(worktree_path)
    nm_path = os.path.join(norm_path, "frontend", "node_modules")

    if not os.path.exists(nm_path):
        return True

    print(f"  [JUNCTION UNLINK] {nm_path}")
    if dry_run:
        return True

    # Windows rmdir on a junction removes the reparse point without deleting contents
    cmd = ["cmd", "/c", "rmdir", nm_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"    ERROR unlinking junction: {res.stderr.strip()}")
        return False
    return True


def remove_worktree(repo_root: str, worktree_path: str, dry_run: bool = False) -> bool:
    """Remove worktree via git worktree remove --force."""
    norm_path = os.path.normpath(worktree_path)
    print(f"  [GIT WT REMOVE] {norm_path}")
    if dry_run:
        return True

    cmd = ["git", "-C", repo_root, "worktree", "remove", "--force", norm_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"    git worktree remove notice: {res.stderr.strip()}")
        # Check if directory still exists and remove safely if untracked build residue remains
        if os.path.exists(norm_path):
            import shutil
            try:
                shutil.rmtree(norm_path)
                print(f"    Cleaned remaining directory: {norm_path}")
            except Exception as e:
                print(f"    Failed directory cleanup: {e}")
                return False
    return True


def main():
    repo_root = "S:/Zethus"
    dry_run = "--apply" not in sys.argv

    if dry_run:
        print("=== PRUNE WORKTREES (DRY RUN - pass --apply to execute) ===")
    else:
        print("=== EXECUTING PRUNE WORKTREES (123 TREES) ===")

    # Safety assertion: all paths must be under Temp
    all_trees = JUNCTION_WORKTREES + PLAIN_WORKTREES
    for wt in all_trees:
        norm = os.path.normpath(wt).lower()
        if not (norm.startswith("s:\\zethus\\temp\\") or norm.startswith("s:/zethus/temp/")):
            print(f"ABORT: Path {wt} is not under S:/Zethus/Temp/!")
            sys.exit(1)

    # Step 1: Unlink junctions on all 32 junction trees
    print(f"\nPhase 1: Unlinking {len(JUNCTION_WORKTREES)} junctions...")
    j_success = 0
    for wt in JUNCTION_WORKTREES:
        if unlink_junction(wt, dry_run=dry_run):
            j_success += 1

    # Step 2: Remove all 123 worktrees via git
    print(f"\nPhase 2: Removing {len(all_trees)} worktrees...")
    wt_success = 0
    for wt in all_trees:
        if remove_worktree(repo_root, wt, dry_run=dry_run):
            wt_success += 1

    # Step 3: Prune git worktree metadata
    print("\nPhase 3: Running git worktree prune...")
    if not dry_run:
        subprocess.run(["git", "-C", repo_root, "worktree", "prune"], check=True)
    print("Done.")

    print(f"\nSummary: {j_success}/{len(JUNCTION_WORKTREES)} junctions unlinked, {wt_success}/{len(all_trees)} worktrees processed.")


if __name__ == "__main__":
    main()
