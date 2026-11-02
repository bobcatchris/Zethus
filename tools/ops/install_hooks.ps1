# Z-304: install the tracked hooks (tools/ops/hooks/) into this repository.
#
# Run once, by hand, after QA has tested the hook at the soak's close - never
# automatically and never from a build: a hook that blocks every commit at
# midnight is worse than the gap it closes (Z-304 row). The hooks live under
# the COMMON git dir, so one install covers the shared checkout and every
# linked worktree reads the same file (worktrees are exempt by the hook's own
# --git-dir test, not by a second copy).
$ErrorActionPreference = 'Stop'
$root = (& git rev-parse --show-toplevel).Trim()
$common = (& git rev-parse --git-common-dir).Trim()
if (-not [System.IO.Path]::IsPathRooted($common)) { $common = Join-Path $root $common }
$hookDir = Join-Path $common 'hooks'
$src = Join-Path $root 'tools\ops\hooks\pre-commit'
$dst = Join-Path $hookDir 'pre-commit'
Copy-Item $src $dst -Force
"installed: $dst (from $src)"
"test it before trusting it: python tools/ops/probe_commit_guard.py"
