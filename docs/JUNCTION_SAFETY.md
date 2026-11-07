# Junction safety: never recurse into a tree that holds a link

Written by Argon, 2026-11-04 03:15, after the 02:40:33 loss of most of `backend\.venv` (Z-534).

## The rule

No `git worktree remove`, no `Remove-Item -Recurse`, no `rmdir /s`, no `rm -r`, no `robocopy /MIR` on a tree that holds a reparse point
(a directory junction or a symbolic link) until every reparse point in it has been unlinked on its own, non-recursively.

## Why

- Git for Windows 2.50.1 follows an NTFS directory junction when it deletes a worktree and deletes the TARGET's contents, not the link.
  Measured on a scratch repository (02:58-03:00): `git worktree remove --force` on a tree holding a junction left the junction's target empty.
  Without `--force` git refuses only when it sees an untracked file; in this repository `backend\.venv`, `ckpts`, `outputs` and `node_modules` are
  gitignored, so git does not refuse and goes through the link.
- It deletes in raw directory order and stops at the first file it cannot delete (a loaded `.pyd`, an open file). The loss is therefore a prefix:
  on 2026-11-04 git deleted `Include` and every entry of `site-packages` that sorted before `httptools`, and stopped there.
- NTFS raw order is case-insensitive with `_` and `~` after `z` (measured), so names such as `_yaml` and `__pycache__` survive a prefix deletion.
- PowerShell 7 `Remove-Item -Recurse` and `cmd /c rmdir "<junction>"` did NOT touch the target in the same test.
  Windows PowerShell 5.1 and other tools are not covered by that test: assume they follow.

## The safe method

0. The canary (04:48): `python Temp\argon_canary.py --check` counts what the links point into (main's and `nm_copy`'s `node_modules`, the venv's
   `site-packages`, `ckpts`, `outputs`, the four caches; read only, about a second) and compares with the baseline taken before the cleanup
   (`--write`). Run it before the first removal of a batch and after every batch, and print its line in your note. `CANARY DROP` means a count fell:
   stop, remove nothing more, tell Argon.
1. List the links: `powershell -File Temp\venv_repair\junction_scan.ps1` (read only; writes `Temp\venv_repair\junction_trees.txt`), or for one tree
   `Get-ChildItem <tree> -Recurse -Force -Attributes ReparsePoint | Select FullName, Target`.
2. Unlink each link itself: `cmd /c rmdir "<junction>"` or `[IO.Directory]::Delete("<junction>")`. Both remove the link and never the target;
   both fail on a real non-empty directory, which is the guard.
3. List again; the tree must show no reparse point.
4. Only then `git worktree remove <tree>` (never `--force` as a first resort) or `Remove-Item -Recurse`.
5. Never remove the run tree of a running stack, and never a tree whose HEAD no branch, remote or tag names until it has a ref (see "Reachability trap" below;
   `git branch --contains <sha>` and the census field `reachable` do not tell, they count the tree's own HEAD).

## Where the links are (2026-11-04 03:08)

- 8 run trees under `Temp\runtrees` (w1, w1p, w2, w3, w3b, w3c, w7c, w7d): junctions to main's `backend\.venv`, `ckpts` and `outputs`.
- 52 trees (`Temp\_land` 10, `Temp\worktrees` 42): `frontend\node_modules` is a junction (47 to main's, 4 to `Temp\nm_copy\node_modules`, 1 to
  `Temp\worktrees\zc1final`'s link).

## Detection trap: Python does not see junctions

`Path.is_symlink()` and `os.path.islink()` return False for an NTFS directory junction; a census built on them sees only symbolic links.
On 2026-11-04 04:31 the Z-533 census reported 3 trees with links (the three symbolic links of `ui-z356-size`, `ui-z374-length`, `ui-z375-failures`)
and "no links" in the 8 run trees; the raw scan at 04:36 (`powershell -File Temp\argon_junction_reg.ps1`, 8 s, every tree that `git worktree list`
registers, nothing followed, output `Temp\argon_junction_reg.txt`) found 248 registered trees, 60 of them with links, 108 links: 105 junctions
and 3 symbolic links. In a script use `os.path.isjunction()` (Python 3.12 and later) together with `is_symlink()`, or test
`st_file_attributes & 0x400` (FILE_ATTRIBUTE_REPARSE_POINT) on `os.lstat()`, or take the PowerShell attribute filter above. A batch list is judged
by a scan taken immediately before that batch, not by an earlier census file.

Two more traps found while scanning (DeepSeek-Harness, 05:02): do not OR a POSIX test such as `st_mode & stat.S_IFLNK` into the attribute test (on
Windows it matches ordinary files and turned 7 links into 3,183), and prune link directories out of `os.walk`'s `dirnames` yourself (`topdown=True,
followlinks=False` still enters a junction on Windows; an unpruned walk read 49 for a tree with 7 links). An over-count looks like caution; the second
scan in step 3, which must read zero, is what catches it.

## Reachability trap: a tree's own HEAD is not a ref

A detached worktree's HEAD names its commit, so a census that asks whether a HEAD is reachable from anything (`git rev-list --all`, a worktree-aware
`--contains`) answers yes for every tree and proves nothing. At 05:01 a check against branches, remotes and tags only (`python Temp\argon_orphan_heads.py`:
membership in the set `git rev-list --branches --remotes --tags`) found 18 HEADs that no ref names (13 removed `_land` and `qa-*` trees, `zc1comp`, four
dirty trees); 43 commits were named only by them, 5 non-merge commits had no patch on any named commit, and each of the five had a rebased or reworded
twin on main or on a named branch (`63605de7`, `ea5827ab`, `72a09b9e`, `5c30b3ae`), so nothing of value was lost; the rule was wrong, the outcome was lucky.
Before a batch run `python Temp\argon_orphan_heads.py` and take out every tree it lists, or give that HEAD a name first
(`python Temp\argon_protect_heads.py`, or `git update-ref refs/archive/removed-trees/<tree> <sha>`; a ref under `refs/archive/` is not a branch, `git
branch` does not list it and `git gc` keeps what it names).

## Building a tree

Prefer a real copy over a link for anything a tool may later delete (`node_modules` copies from `Temp\nm_copy`). A link to a shared directory is acceptable
only for a run tree that is removed by the unlink method above.
