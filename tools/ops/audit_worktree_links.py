"""Z-535: audit every registered worktree for reparse points (read only).

Follows no link. A Windows junction is reported by Python as a plain directory, so the
test is the reparse attribute (FILE_ATTRIBUTE_REPARSE_POINT, 0x400), not os.path.islink.
Writes one JSON record: per tree, its path, HEAD, branch, cleanliness, and each reparse
point with its target and whether the target is inside the tree or outside.

Run: python tools/ops/audit_worktree_links.py [--write]
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATTRIB_REPARSE = 0x400


def run(args, cwd=ROOT):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def registered_worktrees():
    out = run(["git", "worktree", "list", "--porcelain"]).stdout
    trees, cur = [], {}
    for line in out.splitlines() + [""]:
        if not line.strip():
            if cur.get("worktree"):
                trees.append(cur)
            cur = {}
            continue
        key, _, value = line.partition(" ")
        cur[key] = value
    return trees


def reparse_points(tree_path):
    found = []
    for root, dirs, files in os.walk(tree_path, followlinks=False):
        # do not descend into .git: git owns it and its links are not a delete hazard
        if ".git" in dirs:
            dirs.remove(".git")
        for name in list(dirs) + list(files):
            path = os.path.join(root, name)
            try:
                attrs = os.stat(path, follow_symlinks=False).st_file_attributes
            except (OSError, AttributeError):
                continue
            if not attrs & ATTRIB_REPARSE:
                continue
            target = None
            if os.path.islink(path):
                target = os.readlink(path)
            found.append({"path": path, "name": name, "target": target})
            if name in dirs:
                dirs.remove(name)   # never walk through it
    return found


def main(argv):
    trees = registered_worktrees()
    records = []
    for t in trees:
        path = t["worktree"]
        if not os.path.isdir(path):
            records.append({"path": path, "missing": True})
            continue
        points = reparse_points(path)
        status = run(["git", "-C", path, "status", "--porcelain"]).stdout.strip()
        rec = {
            "path": path,
            "head": t.get("HEAD", ""),
            "branch": t.get("branch", "(detached)"),
            "clean": not status,
            "dirty_lines": len(status.splitlines()) if status else 0,
            "reparse": points,
            "reparse_outside": [p for p in points if p.get("target") and not p["target"].startswith(os.path.dirname(path))],
        }
        records.append(rec)

    with_points = [r for r in records if r.get("reparse")]
    outside = [r for r in records if r.get("reparse_outside")]
    dirty = [r for r in with_points if not r.get("clean")]

    print(f"registered trees: {len(records)}")
    print(f"trees holding at least one reparse point: {len(with_points)}")
    print(f"trees whose link points OUTSIDE itself (the Z-534 hazard): {len(outside)}")
    print(f"of those, trees that are dirty (not removable without the owner's word): {len(dirty)}")
    kinds = {}
    for r in with_points:
        for p in r["reparse"]:
            key = os.path.basename(p["name"]) if p["name"] != "node_modules" else "node_modules"
            kinds[key] = kinds.get(key, 0) + 1
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")

    if "--write" in argv:
        out = os.path.join(ROOT, "Temp", "audit_worktree_links.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"trees": records}, f, indent=1)
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))