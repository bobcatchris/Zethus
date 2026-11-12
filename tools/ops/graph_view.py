"""Restore the tuned Obsidian graph view after a vault export (Z-659).

``graphify export obsidian`` writes ``.obsidian/graph.json`` with one generated
``tag:#community/...`` colour group per community and nothing else, so every
export wipes the view tuned by hand (source-tree groups, forces, orphan filter).
The export only rewrites that file while the vault manifest
(``.graphify_obsidian_manifest.json``) lists it as graphify-owned; a
``.obsidian/graph.json`` the manifest does not own is skipped and left alone
(``export.py`` ``_owned_write``).

This step makes the tuned view durable:

1. drops the source-tree groups added by a previous run (idempotent re-runs);
2. prepends the three source-tree groups, keeping the export's fresh community
   groups behind them (Obsidian colours a node by the first matching group);
3. applies the view settings ``showOrphans=false``, ``hideUnresolved=true``,
   ``repelStrength=12``, ``linkDistance=180``;
4. removes ``.obsidian/graph.json`` from the export manifest so the next
   export treats the file as the user's and never overwrites it.

Run it after step 3 of the refresh recipe in ``docs/GRAPHIFY.md``:

    python tools/ops/graph_view.py            # apply (writes graph-vault/)
    python tools/ops/graph_view.py --check    # verify only, exit 1 if drifted

CPU only: reads and writes two JSON files, no graph build, no GPU, no network.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
VAULT = ROOT / "graph-vault"
VIEW = Path(".obsidian") / "graph.json"
MANIFEST = ".graphify_obsidian_manifest.json"

# The tuned groups, first match wins in Obsidian's graph view. Queries are
# regexes: the vault is FLAT (one note per symbol at the root), so `path:`
# groups never match, and `[source_file:value]` is an exact match while each
# note carries a full path. `/regex/` on the note body does the substring match.
SOURCE_MARKER = '/source_file: "'
GROUPS = [
    (f'{SOURCE_MARKER}backend/', 0x4CAF50),    # green
    (f'{SOURCE_MARKER}frontend/', 0x2196F3),   # blue
    (f'{SOURCE_MARKER}docs/', 0xFBC02D),       # yellow
]
SETTINGS = {
    "showOrphans": False,
    "hideUnresolved": True,
    "repelStrength": 12,
    "linkDistance": 180,
}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data) -> bool:
    """Write JSON atomically, skipping the write when the bytes are unchanged."""
    text = json.dumps(data, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return True


def apply_view(vault: Path, check: bool) -> list:
    view_path = vault / VIEW
    manifest_path = vault / MANIFEST
    problems = []

    if not view_path.exists():
        raise SystemExit(f"{view_path} does not exist - run `graphify export obsidian` first")

    view = _read_json(view_path)
    groups = view.get("colorGroups") or []
    kept = [g for g in groups if not str(g.get("query", "")).startswith(SOURCE_MARKER)]
    tuned = [{"query": q, "color": {"a": 1, "rgb": rgb}} for q, rgb in GROUPS]
    want_groups = tuned + kept

    # --check judges the file against the tuned view, not against what this run
    # would write, so a drifted file fails without touching disk.
    if check:
        have = {str(g.get("query")) for g in groups}
        missing = [q for q, _ in GROUPS if q not in have]
        if missing:
            problems.append(f"missing colour group(s): {', '.join(missing)}")
        if groups[: len(tuned)] != tuned:
            problems.append("the tuned groups are not first (community colours would win)")
        for key, value in SETTINGS.items():
            if view.get(key) != value:
                problems.append(f"{key}={view.get(key)!r}, want {value!r}")
        owned = False
        if manifest_path.exists():
            owned = VIEW.as_posix() in (_read_json(manifest_path).get("files") or [])
        if owned:
            problems.append(f"{MANIFEST} still claims {VIEW.as_posix()} - the next export would wipe the view")
        return problems

    view["colorGroups"] = want_groups
    view.update(SETTINGS)
    wrote_view = _write_json(view_path, view)

    removed = False
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        files = manifest.get("files") or []
        if VIEW.as_posix() in files:
            manifest["files"] = [f for f in files if f != VIEW.as_posix()]
            _write_json(manifest_path, manifest)
            removed = True

    print(
        f"graph view: {len(tuned)} source group(s) + {len(kept)} community group(s), "
        f"{len(SETTINGS)} setting(s); {'written' if wrote_view else 'unchanged'}"
    )
    print(f"manifest: {'released ' + VIEW.as_posix() if removed else 'already does not claim ' + VIEW.as_posix()}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply the tuned Obsidian graph view to graph-vault/ (Z-659).")
    ap.add_argument("--vault", type=Path, default=VAULT, help=f"vault directory (default: {VAULT})")
    ap.add_argument("--check", action="store_true", help="verify the tuned view without writing; exit 1 on drift")
    args = ap.parse_args()

    problems = apply_view(args.vault, args.check)
    if not args.check:
        return 0
    for problem in problems:
        print(f"FAIL {problem}")
    print("graph view: OK" if not problems else f"graph view: {len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
