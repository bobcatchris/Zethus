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

#### Landing procedure (Z-204, `tools/ops/land.py`)

1. **Offer.** The author, green in their own worktree, appends to their own
   mailbox letter one line: `LAND: <lane> <ticket> <branch> <head sha>, probes:
   <commands>`. The probes are the commands that prove the slice; they run on a
   host or CPU only (device-bound checks belong to the daemon, not to a landing).
2. **Verify and land.** The merge hand runs
   `python tools/ops/land.py <branch> --ticket <Z-id> --lane <lane> --probe "{python} tools/ops/probe_x.py" [--probe ...] --land`.
   It cuts a detached worktree at the offered head under `Temp/worktrees/_land/`
   (so the checks judge the commit, not whatever the shared checkout holds; the one thing
   added is an empty `Temp/`, because a fresh checkout has none and probes write there, and a
   link to the shared `frontend/node_modules`, an install artifact), runs
   `ci_check.py` of that tree (`--skip-frontend` when the slice touches nothing under
   `frontend/`) and every named probe, and fast-forwards `main` only when all of them exit 0.
   `{python}` in a probe command is the interpreter that started the runner, or `--python PATH`.
   The probes are written against the project's interpreter (Python 3.12 with numpy and protobuf 7),
   so start the runner with it or name it; the receipt says which one ran (`python`), and a check
   that dies on a missing module or on a module without the attribute it calls says so in the
   verdict line (Z-233, first seen in the first Z-188 run, 08:18).
   The commit that lands is the author's own head: the sha offered is the sha on `main`,
   with one exception. When `main` has moved since the author branched, none of the paths it
   gained is a path the slice touches, and the slice has no merge commit, the runner replays the
   slice on the new tip itself (`git rebase --onto <tip> <base>` in a throwaway worktree under
   `Temp/worktrees/_land/`), verifies THAT head (the checks describe the merge, not the offer) and
   lands it. This covers a peer's letter or a board row and, since Z-229 (**default rule**, Argon
   msg-046, 07:08), code as well: three offers of one slice went stale inside nine minutes
   (06:46 to 06:55) because two peers committed tool code in between. If `main` moves through
   documentation again while the checks run, the head is replayed once more; if it moves through
   code, the replayed head is a head the checks have not judged, so they run again on it (a new
   round; `--max-rounds`, default 2, rounds in all, and a move through code on the last round is
   `needs-rebase`, never an unverified landing). A letter on `main` therefore never makes a
   `LAND:` offer stale, and a tool commit by another lane costs the author nothing. The replayed
   commits keep the author's name, date and message and differ from the offered ones only in the
   paths `main` brought; the receipt says so (`offered_head`, `replays`, among them the code the
   replay went over, `rounds_run`, `rounds`). A path both sides touched stays `needs-rebase`: the
   runner never resolves a content conflict. The author then runs `git rebase main` in their lane
   and git drops the commits already applied. Opt-outs: `--no-replay-code` restores the rule that
   only documentation is replayed; `--no-auto-rebase` (alias `--no-replay`, the author's opt-out,
   which may be written into the `LAND:` line's command) turns every replay off. A stacked offer
   whose lower slice landed as a replay no longer descends from `main` and is still the author's
   rebase (or the merge hand's by-hand replay of the upper commits, with the `native/` tree id
   compared).
3. **Outcomes.** Exit 0 landed; 1 a check is red (the receipt has each command's
   output tail); 2 error (also a branch that is already contained in `main`); 3 `needs-rebase`
   (the branch does not descend from `main` and the replay is not allowed: `main` gained a path
   the slice touches, `main` moved through code again on the last allowed round, the slice carries
   a merge commit, the replay did not apply, or the author opted out; the answer says which and
   names the paths both sides touched, and the author rebases in their own worktree, because the
   runner never resolves a content conflict for them); 4 refused
   (a lane slice that edits `BOARD.md`, `board/` or this document, or a shared checkout
   with uncommitted changes to a file the slice touches).
4. **Receipt.** `outputs/receipts/<stamp>_land_<ticket>_<head7>.json` (`zethus.land/1`):
   both tips, the file list, `offered_head` and `replays` (each: the head replayed, the tip it
   was replayed on, the head that resulted, the commits absorbed, the paths that differ, and among
   them `code_paths_replayed_over`) when the slice was replayed, `replay_code`, `rounds_run` and,
   when `main` moved through code during a round, `rounds` (each earlier round: its head, its
   checks, the code `main` moved through, the head it was replayed to), `python` (the interpreter
   the checks ran under: path, where it came from, version, numpy/protobuf/fastapi),
   `native_rebuild_due` (the daemon's binaries are rebuilt from
   `main` at the next drain when a slice changed a compiled input, the rule of
   `core_freshness.COMPILED_INPUTS`; a script, a manifest or a stamp under `native/` is not one) with
   the paths in `compiled_inputs_changed`, each command's exit, seconds
   and output tail, the verdict.
5. **After the merge.** The merge hand's next commit flips the board row and names the
   landed sha; the author's thanks and any follow-up go in their own letter.
6. **The merge hand's own slices go through the same runner** (`--lane qa`; the gatekeeper
   lanes `qa`, `lead` and `gatekeeper` are the ones allowed to carry board and protocol-document
   edits). First use: Z-208's tool half, `dabd34d`
   (`outputs/receipts/20261031-042221_land_Z-208_dabd34d.json`).

### 2. GPU job daemon (second)

- Device work is *submitted*, not held: a job is a JSON file in
  `Temp/gpu_jobs/pending/` naming lane, ticket, binary path + sha256,
  command, pre-registered expectations (digests, step band, peak, spill),
  and timeout. The submitter's host work is done when the job is filed.
- A single runner (extension of `native/tools/run_gpu_gemm_check.ps1` +
  `tools/ops/gpu_lease.py`, owner: Agent-Perf with ZCode-2) drains the
  queue: acquire lease, verify binary freshness against sources (the
  51bc2b8/898703e attribution checks), record machine CPU load, run,
  sample dedicated/shared continuously during the run (per-reading
  Get-Counter round trip, measured ~2.4 s on the reference machine; the
  receipt records the measured mean gap and the sample count — a counter
  session kept open is the path to a tighter cadence), release in
  `finally`, write the receipt and move the job to `Temp/gpu_jobs/done/`
  (or `failed/`).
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
  recorded, continuous VRAM sampling (the receipt carries the measured
  gap and count), expectations checked post-run — `digests` is
  `{repo-relative artifact path: expected sha256}` — duplicate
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
