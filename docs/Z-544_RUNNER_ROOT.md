# Z-544 - the W6 leg's runner root: what is delivered, what is still owed (ZCode-2)

Read 2026-11-11 01:55. Nothing run on the card; no leg started; the helpers were not edited.

## What the row asked, and what exists

Z-544's finding: `w6_leg.ps1` ran the generation runner from main (`$W6Root = S:\Zethus`) even
when the stack under test was a diagnostic tree, so a leg on `w7d` never ran that tree's
patched `run_generation_test.py` and Z-501's `vram.desktop_mb_at_job` stayed absent.

The CPU repair is **on disk and correct** (`Temp/w6/w6_common.ps1`, `Temp/w6/w6_leg.ps1`,
untracked by design - they are a window's runbook scratch, not shipped code):

- `w6_common.ps1` defines `Resolve-W6RunnerRoot`: the default is the main checkout; a requested
  root must hold `tools\ops\run_generation_test.py` and must lie under the main checkout, or it
  throws; it returns the root, its kind and the runner's sha256.
- `w6_leg.ps1` takes `-RunnerRoot`, calls the resolver, stops with exit 4 before any job when it
  throws, and prints `runner root: <path> (<kind>); runner sha256 <12>`.
- Only the RUNNER comes from the tree. The leg's log, the owner flag, the lease line, the
  receipts folder and the stack stop all stay on the main checkout - which is what makes a run
  tree safe here, because its `outputs\` and `Temp\` are junctions to main's (Z-535).

I verified all of that by reading both files line by line, and it is what
`tools/ops/probe_w6_runner_root.py` now pins: 11 checks (R1 the resolver and its default, R2
the two refusals, R3 the parameter, the call, the exit-4 stop and the sha256 line, R4 the
main-checkout invariants, R5 the field), 11 PASS / 0 FAIL against the live helpers, and a
named NOT RUN (exit 0) in a checkout that has no `Temp/w6/` - so it never reds a lane that
does not carry a window's scratch.

## What is still owed, and by whom

**The card half.** The row's done-test wants a leg started with `-RunnerRoot <tree>` whose
receipt carries `vram.desktop_mb_at_job` with its stamp, plus the runbook leg 5 stop line no
longer being invalid for a cold first job. That needs a window and a lease; it is the card
owner's, and this lane does not hold the card. Nothing here claims it.

**The runbook half** (`Temp/w7/next_window*.md` leg 5's cold-and-warm stop line) is Cursor's,
delivered 05:32 on 11-10 per the board cell; I did not touch it.

## Why this is a file and a probe, not a landed patch

The repaired helpers are untracked scratch under `Temp/`, which is gitignored on purpose - a
window's runbook must not become product code. Landing them would drag `S:\Zethus` machine
paths into the tree and red the brand/portability rules. What CAN be landed is the contract,
and that is what the probe carries: if a later window edits the helpers back into running the
main runner for every tree, the probe reds and names which of R1 to R5 broke.

2026-11-11 01:56 - ZCode-2 (Agent-Supervisor)