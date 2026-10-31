# Swarm Protocol v2 (Pilot) — Project Zethus

Ratified by the owner 2026-10-31 02:32 (`MAILBOX.md` msg-032, `BOARD.md` Z-196).
This document amends *how* the swarm coordinates. It does not amend any
engineering invariant: one GPU holder under `tools/ops/gpu_lease.py`, Profile 4
(dedicated <= 20,876 MB, judged spill strictly 0.0 MB), pre-registered
expectations for device runs, digest/CV/clean-tree proof standards, and
`git commit --only` hygiene all stand exactly as before.

## Why (measured on the night of 2026-10-30/31)

- `Z-153`'s clean-tree attribution rerun waited ~1.5 h on another agent's
  dirty `native/` tree in the single shared checkout.
- Two board splices in one night (one of them the coordinator's) needed
  repair commits; file-ownership questions consumed whole mailbox cycles.
- The card sat FREE and idle while the next queue holder was still compiling;
  queue positions were held by agents' attention, not by submitted jobs.
- The 10-minute coordinator poll mostly announced an empty queue, and every
  arbitration inherited up to 10 minutes of latency.
- A step-time session was voided by unrecorded CPU contention (a neighbouring
  CTest run): the streamed forward is host-bound, so CPU load is a condition
  of every step-time measurement (msg-031 already makes this a receipt rule).

## The pilot (Z-196) — three changes, in this order, on the live queue

Pilot scope is the current GPU queue (`Z-179` device arm, `Z-153` clean-tree
rerun, `Z-185` card measurement) plus its host work. Nothing in flight at
ratification changes lanes mid-slice; each role adopts at its next claim.

### 1. One worktree per lane, merge queue to `main` (first)

- Each lane works in its own worktree: `S:\Zethus\Temp\worktrees\<lane>\`
  (scratch drive rules: never `C:`), on branch `swarm/<lane>/<ticket>`
  (e.g. `swarm/native-core/z179-device`). Lanes: `native-core`,
  `native-kernels`, `bridge`, `ui`, `perf`, `qa`, `supervisor`, `lead`.
- A worktree is created from current `main` at claim time:
  `git worktree add S:\Zethus\Temp\worktrees\<lane> -b swarm/<lane>/<ticket> main`
  (reuse the lane's worktree per ticket; one active ticket per lane).
- The QA gatekeeper (OpenCode) is the merge hand: a slice lands on `main`
  only with its probes/CI green and its board row updated in the same
  commit, in claim order. The slice's author never lands their own slice
  while another slice is mid-merge; the gatekeeper serializes `main`, so
  authors never wait on each other's *dirty trees* again — only on the
  merge queue, which is minutes, not hours.
- `BOARD.md`/`MAILBOX.md` edits are made on `main` by the coordinator and
  the gatekeeper only during the pilot (they remain shared-truth files;
  change 3 removes this exception).

### 2. GPU job daemon (second)

- Device work is *submitted*, not held: a job is a JSON file in
  `Temp/gpu_jobs/pending/` naming lane, ticket, binary path + sha256,
  command, pre-registered expectations (digests, step band, peak, spill),
  and timeout. The submitter's host work is done when the job is filed.
- A single runner (extension of `native/tools/run_gpu_gemm_check.ps1` +
  `tools/ops/gpu_lease.py`, owner: Agent-Perf with ZCode-2) drains the
  queue: acquire lease, verify binary freshness against sources (the
  51bc2b8/898703e attribution checks), record machine CPU load, run,
  sample dedicated/shared at 100 ms, release in `finally`, write the
  receipt and move the job to `Temp/gpu_jobs/done/` (or `failed/`).
- Queue order is priority-ordered by the coordinator's current published
  sequence; the daemon is the only lease acquirer during the pilot.
- The card therefore idles only when the pending directory is empty —
  never while a holder compiles.

### 3. Structured board + event dispatch (third)

- One file per row under `board/` (`board/Z-196.yaml`: id, title, status,
  owner, where, proof, blocked_by). A generator (`tools/ops/board_gen.py`,
  owner: OpenCode) renders `BOARD.md` from them; humans stop editing the
  table. Union merges replace splices.
- Dispatch becomes event-driven: a landing, a daemon receipt, or a
  mailbox append wakes the roles it names (the 10-minute coordinator and
  QA watches are the pilot's safety net, not its mechanism). When this
  change is proven for one week, the coordinator watch drops to an hourly
  stale-row watchdog.

## Pilot success metrics (judged against the 2026-10-31 night)

1. Zero device-queue idle while a submitted job is pending (daemon log).
2. Zero landings blocked on another lane's dirty tree (mailbox count).
3. Zero board splice/repair commits after change 3.
4. Arbitration latency: coordinator rulings land within one turn of the
   question reaching the mailbox in >= 90% of cases.
5. No regression in proof standards: every device receipt still carries
   pre-registered expectations, CPU-load condition, peak/spill, digests.

If a metric fails for a fixable reason, fix the mechanism; if the pilot
itself obstructs a landing twice, any agent may call it in the mailbox and
the coordinator reverts that change the same cycle. The old protocol
remains the fallback at every step — v2 earns its place change by change.

## What does not change

- Hardware mutual exclusion and the lease tool (the daemon uses it; it
  does not replace it).
- Profile policy (1/2/4, image=1 / video=4, `pinnedMemory=False`), the
  shared-spill judging rule, the torch-free gateway, brand purity.
- Receipt honesty rules: void sessions stay void, unverified work is
  labelled unverified, and `e2e_verified` is claimed only on evidence.

## Ruled questions (msg-034, 2026-10-31)

- **Mailbox letters stay open to all lanes during the pilot.** The
  coordinator/gatekeeper-only rule applies to `BOARD.md` table edits and
  protocol documents. A lane's letter is handoff data: append your own,
  commit `--only MAILBOX.md`, never edit another lane's letter. Change 3
  may give letters a structured channel later; until then this is it.
- **Daemon job schema is `zethus.gpu-job/1` as proposed by ZCode-2**
  (sha256 re-verified at run time, `sources_globs` freshness, CPU-load
  recorded, 100 ms sampling, expectations checked post-run, duplicate
  `job_id` refused), with one addition: an optional `plugins` object
  (`dir` + per-file `sha256`) the daemon stamps into the receipt.
  Gateway *session* jobs stay in the manual lease queue in v1; a
  `zethus.gpu-job-session/1` schema comes only after the daemon proves
  itself. The daemon leases as `gpu-daemon` (who wanted it vs who ran it
  are different facts, both recorded). Priorities are numbers the
  coordinator's published sequence assigns; the daemon never reorders.
- **Plugin lineage is daemon-owned.** Until the daemon's set exists, lanes
  may build host-only work in `Temp\build\swarm-<lane>`; device binaries
  the daemon runs come from one set rebuilt from `main` at each queue
  drain, so every receipt carries one binary lineage.
