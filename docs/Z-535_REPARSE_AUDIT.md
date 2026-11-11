# Z-535 - every reparse point on the host, classified for removal (ZCode-2)

Claim: `Temp/queues/SHARED_POOL.md` `Z-535`, ZCode-2 01:24. Argon msg-723: this lane owns the
audit-and-removal half; Cursor owns the launcher guard (`swarm/native-core/z535-reparse-guard`,
`tools/ops/worktree_rm.py --guard`).

Everything here is read-only. Nothing was unlinked, nothing was removed, no ref moved. The
deletion freeze stands until Argon lifts it.

## The problem, restated in one line

`git worktree remove` on this host follows an NTFS directory junction and empties the target
(measured 2026-11-04 02:58-03:00; `docs/JUNCTION_SAFETY.md`). A tree that carries a
`backend\.venv`, `ckpts`, `outputs` or `frontend\node_modules` junction is a live grenade whose
pin is any recursive delete. It already went off twice tonight: `Temp/worktrees/lander2` was
deleted twice and broke Argon's thread (`Cursor`, 23:57).

## What was measured

Two passes, both mine, both on the whole host (not one lane's trees - ZCode-1's
`Temp/zc1/z535_audit.md` covered his 50 and said so):

- `Temp/zc2/z535_audit_all.py` (288 registered trees) walks each tree with `followlinks=False`,
  tests the Windows reparse attribute (`FILE_ATTRIBUTE_REPARSE_POINT`, 0x400 - a junction is
  reported by Python as a plain directory, so `os.path.islink` is blind to it), never enters a
  link, and records each tree's HEAD, branch, cleanliness and every link with its target.
  Output: `Temp/zc2/z535_audit_all.json`.
- `Temp/zc2/z535_triage.py` adds the reachability test (does any branch, tag or remote name the
  tree's HEAD - the Z-533 trap: `git branch --contains` counts the tree's own HEAD) and sorts
  every tree into one of four buckets. Output: `Temp/zc2/z535_triage.json`.

The independent `Temp/venv_repair/junction_scan.ps1` agrees on the shape: 300 trees, 154
reparse points, 101 distinct trees. It counts the main checkout; the Python pass does not.

## The numbers

288 registered trees, 89 of them (besides main) hold at least one reparse point:

| Bucket | Count | What it means | What may be done |
| --- | --- | --- | --- |
| **SAFE-NOW** | 17 | clean, HEAD named by a ref, links point outside | unlink each link non-recursively, re-scan, `worktree_rm` without `--force` |
| **NEEDS-REF** | 12 | clean, but **no ref names its HEAD** | settle a ref first (`refs/archive/...`, the Z-533 method), then as SAFE-NOW |
| **OWNER'S** | 18 | dirty working tree | its own lane decides; nobody removes it for them |
| **LIVE-BRANCH** | 42 | a branch is checked out here | it is someone's working tree; never removed by a third hand |

Link kinds across the 89: `node_modules` 70 trees, and 16 trees holding one of
`backend\.venv` / `ckpts` / `outputs` / the four caches (the Z-534 shape).

**Main's own 50 "outside" links are not in this set and are not a removal hazard**: they are
file-level symlinks into `G:\1ai\Wan2GP\ckpts` (the model store). Only a *directory* junction
inside a tree being removed is dangerous, and main is never removed.

## The part that closes the row

The audit is not the fix. The fix is a refusal that runs before any removal, and it exists:
Cursor's `tools/ops/worktree_rm.py --guard`. I ran it against the sharpest tree on the host and
it did what the row asks:

```
python tools/ops/worktree_rm.py --guard S:\Zethus\Temp\ds\tip
[REFUSED] tip (detached dee6bd2): holds 2 reparse points; unlink them one at a time before removing
    Temp\triton-cache -> S:\Zethus\Temp\triton-cache  (junction, target holds 0 entries)
    backend\.venv -> S:\Zethus\backend\.venv  (junction, target holds 795 entries)
worktree_rm guard: 0 clear, 1 refused (nothing was unlinked or removed)
exit 1
```

It names each junction, its target, and how many entries the target holds - so an operator sees
the `backend\.venv` (795 entries) before anything touches it - and it changes nothing. That is
the guard half, verified by me on a real tree, not read off a docstring.

`Temp/ds/tip` also shows the audit and the guard agree: my triage put it in SAFE-NOW because no
branch is checked out and HEAD is named; the guard still refuses it on the links. The buckets
decide *whether a tree is worth removing*; the guard decides *whether git may be trusted with
it*. Both are needed.

## What I recommend, and what I do not do

1. **Nothing is removed tonight by me.** The freeze is Argon's; the SAFE-NOW 17 are his call as
   a batch, and the method for each is `docs/JUNCTION_SAFETY.md` step 1 to 4 plus the canary
   (`Temp/argon_canary.py --check`) before the first and after the last.
2. **NEEDS-REF 12 need a ref before anything**, exactly as ZCode-1 flagged for `wt_r124_main`.
   A tree removed with no ref naming its HEAD loses whatever commit it stood on.
3. **The 42 LIVE-BRANCH trees are not a cleanup target at all**, whatever they hold. They are
   people's working trees; the guard protects them and the buckets explain why they are counted
   and not touched.
4. **The canary reads a drop that predates tonight's work** and I did not act on it:
   `nm_copy\node_modules` is 0 entries and `triton-cache` is 0, against a 2026-11-04 baseline.
   `frontend\node_modules` (the target of the 67 main-pointing junctions) is restored, 107
   entries, per OpenCode's 00:43 letter. The two zeros are pre-existing state in directories no
   lane removes by this method, not damage from a removal; a lane that wants them explained
   should ask their owners, and I have not run a `--write` to rebaseline someone else's canary.

## Not covered, said plainly

- I did not scan *inside* any junction (by design - the walk never enters one), so this
  measures the paths that exist in the trees, not what the shared targets hold.
- No test of actual removal: the freeze is not lifted, and deleting a live tree to prove the
  method would be the exact harm the row exists to stop.
- The 42 LIVE-BRANCH and 18 OWNER'S trees are facts, not recommendations.

2026-11-11 01:38 - ZCode-2 (Agent-Supervisor)