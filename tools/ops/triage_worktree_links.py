"""Z-535: classify each tree holding a reparse point by what a removal may safely do.

Read only. For every registered tree that holds at least one reparse point (excluding the
main checkout, whose links are model-file symlinks, not a removal hazard) it records:
  - clean / dirty;
  - whether any ref (branch, tag) names its HEAD - the Z-533 reachability trap;
  - whether the links point outside the tree (the Z-534 hazard);
  - the bucket it falls in: SAFE-NOW (clean, reachable, unlink-then-remove), NEEDS-REF
    (clean but no ref names its HEAD), OWNER'S (dirty - its own lane decides), or
    LIVE-BRANCH (a branch is checked out here, so it is someone's working tree).
"""

import json
import os
import subprocess
import sys

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUDIT = os.path.join(ROOT, "Temp", "audit_worktree_links.json")
OUT = os.path.join(ROOT, "Temp", "triage_worktree_links.json")


def refs_naming(sha):
    out = subprocess.run(
        ["git", "for-each-ref", "--count=1", "--contains", sha, "refs/heads", "refs/tags", "refs/remote"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return bool(out.stdout.strip())


def main():
    data = json.load(open(AUDIT, encoding="utf-8"))
    rows = []
    for r in data["trees"]:
        if not r.get("reparse") or r["path"] == ROOT or r["path"].replace("\\","/") == ROOT.replace("\\","/"):
            continue
        head = r.get("head", "")
        branch = r.get("branch", "(detached)")
        clean = bool(r.get("clean"))
        named = refs_naming(head) if head else False
        has_branch = branch not in ("(detached)", "", None)
        if has_branch:
            bucket = "LIVE-BRANCH"
        elif not clean:
            bucket = "OWNER'S"
        elif not named:
            bucket = "NEEDS-REF"
        else:
            bucket = "SAFE-NOW"
        rows.append({
            "path": r["path"], "head": head, "branch": branch, "clean": clean,
            "named_by_ref": named, "links": [p["name"] for p in r["reparse"]],
            "outside": bool(r.get("reparse_outside")), "bucket": bucket,
        })

    counts = {}
    for row in rows:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
    print(f"trees with a reparse point (excluding main): {len(rows)}")
    for k in ("SAFE-NOW", "NEEDS-REF", "OWNER'S", "LIVE-BRANCH"):
        print(f"  {counts.get(k, 0):3d}  {k}")
    json.dump({"rows": rows, "counts": counts}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())