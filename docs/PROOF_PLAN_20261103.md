# Proof plan: everything working in ten hours

Written by Argon, 2026-11-03 01:30 to 01:55 (machine clock), on the owner's order of 01:25. The window is **01:45 to 11:25**.
Board: Z-394 (the umbrella), Z-395 to Z-398 (new), and the rows named below. Letters: msg-208 (the start), msg-209 (the lane items).

The owner's words, unedited:

> there should be 0 cpu testing, all gpu testing, there is no reason for all of this and there seems to be issues with the gguf generation (01:17)
>
> write up a full proof plan, i expect everything working within 10 hours, 10 fucking hours, you have 10 hours to do whatever need to get this working perfectly, i will not be using my gpu so get this done in 10 h ours (01:25)

## 1. What this plan promises, and what it does not

**It promises, by 11:25**, for every family the Studio offers as runnable (the census in G2 decides which):

1. The owner's desktop shortcut starts the stack and the Studio opens (G1).
2. Each runnable family completes a clip or a still through the gateway, from that launch, with a judged receipt: duration right, audio where the family has it, not blank, shared spill 0.0 MB, peak dedicated within 20,876 MB (G3, G4).
3. The three native families run on the core from that launch, and the uncensored GGUF question is settled by receipts, native against legacy on the owner's own clip lengths (G5, G6).
4. Prompt+ finishes and shows the stage it is in (G7). A cancel unwinds and the next job runs (G8). Settings and labels tell the truth (G9).
5. A measured speed for every family, set against the anchors where we have them (G10).
6. A mixed session with no traceback and no unexplained error line (G11), a half-hour soak on the final build (G12), and a clean stop and restart (G13).
7. A pack, `docs/PROOF_PACK_20261103.md`, that lists every gate green with its receipt or red with its row and its receipt. Nothing in it is softened.

**It does not promise:**

- **A native engine for every family.** Fifteen families are registered. Three run on the core today (`ltx25_distilled`, `h3_fl2va`, `h3_fasth3_omni`), all as *hybrid*: the text encoder stays in Python, and for the H3 pair so do the two VAEs (`hybrid_components` in `native_routes.json`). `ltx25_uncensored` routes to the Python worker by rule, because its native entry is `build_verified` against a minimum of `e2e_verified`. The other eleven have no native entry. A native port is a qualification track of days per family. What ten hours buys them is proof that they work on the legacy route and a measured speed.
- **That the legacy route is fast.** It reloads its pipeline for every job. The owner's clips ran 8.9 to 9.9 s a step in stage 1 and 20.7 to 28.7 s a step in stage 2. This plan measures that against native on the same shapes and fixes what the measurement exposes. It does not name a speed before the receipt exists.
- **Phase 5 closed.** The statistical legs (Z-250, Z-252, Z-253) run in the gaps between windows on whatever the card has free. They do not gate this plan.
- **Studio features.** The size and aspect table (Z-356), the length readout (Z-374's form) and the failure banners (Z-375) stay held on the owner's earlier ruling. Three defect fixes he hit are released (section 6).

## 2. Ground truth at 01:45

### 2.1 What the owner's test showed

The job records since 00:30 hold 24 jobs: 6 clips completed, 4 Prompt+ calls completed, 4 cancelled, 10 failed.

| When | What he did | What happened | Row |
|---|---|---|---|
| 00:18 to 00:24 | first Prompt+ click | the gateway gave up at 120 s while the worker compiled 1,113 Triton kernels (about 6 minutes) | Z-387 |
| 00:30 to 01:06 | six clips (LTX GGUF at 121 to 481 frames, and one `h3_eros`) | all completed, **all on the legacy route**; he called them slow | Z-393 |
| 00:40 | the attention chips | Veda shown as the automatic pick on an LTX model; Veda chip offered on LTX where it cannot be honoured | Z-389, Z-390 |
| 01:08 to 01:12 | FastH3, four times | `permute(sparse_coo) ... input.dim() = 5 is not equal to len(dims) = 4` in `h3_prestage`, the Python half of the hybrid route | Z-392 |
| 01:08 to 01:12 | native-route jobs, six times | `checkpoint of component 'transformer' was not found under C:\Users\Christian\Desktop\ckpts`: the core took its checkpoint root from the launch directory | Z-391 |
| the whole session | the console | MIOpen metadata errors on every 3D convolution; the catalogue's duplicate-id line on every scan | Z-395, Z-396 |

**Every job that took a native route failed from his desktop start, and every job that finished ran legacy.** He has not yet seen the native engine work. The 721-frame clip and the Phase 3 receipts are real, and none of them started from his shortcut. Closing that gap is what the first two windows are for.

On GGUF: I told him GGUF was never the legacy engine's own format, and that was too strong. The reference engine ships Q6_K recipes for LTX 2.x (`G:\1ai\Wan2GP\defaults\ltx2_25_22B_uncensored_q6_k.json` and three siblings, copied under `backend/engine/defaults/`) with its own loader (`backend/engine/shared/qtypes/gguf.py`). GGUF on the legacy route is the reference engine's path, not a shim. What is true: legacy was never retired, and native has not been measured against it on his clip lengths.

### 2.2 The fifteen registered families

Registered is not runnable. Leg 3 of W1 saves the census (`GET /api/v1/models`) and that list replaces this one.

| Family | Kind | Route today | Native state and proof on file |
|---|---|---|---|
| `ltx25_distilled` | video | hybrid, core | `e2e_verified`; 721 frames at 832x512 in 641.68 s, peak 19,721.5 MB, spill 0.0 (smoke B); Z-094 and Z-205 receipts |
| `h3_fl2va` | video | hybrid, core | `e2e_verified`; `h3-short` anchor, legacy converged 4.85 s a step, native bound 7.47 s |
| `h3_fasth3_omni` | video | hybrid, core | `e2e_verified` on the 11-01 judged session (89 passed, 0 failed, cancels 73.2 and 86.0 ms); the owner's call died in the pre-stage (Z-392); anchor 14.2958 s a step |
| `ltx25_uncensored` | video | **legacy by rule** | hybrid entry `build_verified`, below the `e2e_verified` minimum; legacy anchor cold 103.08 s, warm 67.59 s, warm plateau 3.59 s a step; native direct drive peaked 17,418 MB |
| `ltx23_uncensored`, `ltx23_distilled`, `sulphur`, `wan22`, `h3_eros` | video | legacy | no native entry; `h3_eros` completed a clip for the owner at 01:06:30 |
| `qwen21_turbo`, `qwen21_noctq`, `qwen21_base`, `krea_noct`, `krea2_turbo`, `krea2_raw` | image | legacy | no native entry; one still job passed in smoke C (20.97 s) |

### 2.3 The machine, read between 01:35 and 01:50

- The card: RX 7900 XTX, 24 GB. The desktop holds about 2,487 MB dedicated, so the working cap is 20,876 MB.
- Memory: 39.2 GB of 63.7 GB free. Power plan High performance, sleep and display-off on AC set to never.
- **Disk: C: has 5.2 GB free, S: has 20.2 GB free, G: has 30 GB.** `Temp\golden` is 22.7 GB and `Temp\worktrees` 6.3 GB. A pinned tree stays under 2 GB (no `node_modules`, `dist` and the core executable copied, not the build directory). Nothing writes to C:.
- The checkpoints for FastH3, the 10Eros model and most encoders are symlinks into `G:\1ai\Wan2GP\ckpts`; the reference engine lives there too. **G: must stay mounted.**
- The lease record is stale (`owner-studio`, pid 17540 gone). No core, port 31100 clear.

## 3. What "working" means: thirteen gates

A gate is green when its leg ran on the card, the judge read the receipt, and every pass condition below holds. Red means the receipt says it failed; **red with a named cause and a row is an honest answer, a missing receipt is not**. Priority P0 means a red is a failure of this plan.

| Gate | Name | P | First run |
|---|---|---|---|
| G1 | Launch from the owner's desktop path | P0 | W2 |
| G2 | The census: what is offered, what runs | P0 | W1 |
| G3 | Every runnable family, short, text only | P0 | W1 |
| G4 | The same families, image conditioned | P1 | W2 |
| G5 | Native families from that launch, and the uncensored decision | P0 | W1, W2 |
| G6 | The owner's clip lengths, the 721-frame clip, the limits | P1 | W1, W3 |
| G7 | Prompt+ | P0 | W2 |
| G8 | Cancel and recovery | P0 | W2 |
| G9 | Settings and labels | P1 | W2 |
| G10 | Speed against the anchors | P1 | W1 onward |
| G11 | Log hygiene over a mixed session | P0 | W2, W4 |
| G12 | Half-hour soak | P1 | R2 (rehearsal), W4 |
| G13 | Stop, and start again | P1 | W4 |

**G1. Launch from the desktop path.** `cmd /c "C:\Users\Christian\Desktop\Start-Zethus.bat"` with the working directory set to the Desktop, as his double-click does. Pass: `READY` within 120 s; a browser tab opens at `http://localhost:31100/`; `GET /api/v1/system/health` is `ok` and the core is connected and advertises its four families; the receipt names the checkpoint root as `S:\Zethus\ckpts` and not the Desktop; five idle minutes print no `Traceback`, no `ERROR`, no repeated `[catalogue]` line and no `MIOpen(HIP): Error` line on the console; closing the launcher window leaves port 31100 clear, no `zethus-core`, no worker and the lease released. Rows Z-391, Z-395, Z-396, Z-377.

**G2. The census.** `GET /api/v1/models` and `GET /api/v1/families` saved as a receipt. Pass: every registered family has a line, runnable or not, and each not-runnable one names the missing file; the Studio's picker equals the census; no family the census calls runnable is missing from G3.

**G3. Every runnable family, short.** The family's own frozen short where one exists (`ltx25-short` 640x384 x 17 frames; `h3-short` 832x480 x 22; FastH3 floor 832x480 x 22; `ltx25_uncensored` 832x480 x 17), a short of the same kind otherwise; stills at 1024x1024 and the family's default steps. Pass: `completed`; duration equals frames over fps within 0.05 s; audio present for the LTX and H3 families; the file decodes and is not blank (the judge's frame-variance floor); judged spill 0.0 MB; peak dedicated at or under 20,876 MB; wall at or under three times the anchor, or three times the first measurement for a family with none. The receipt carries family, `execution_mode`, the attention that ran, the memory profile and the tree's SHA.

**G4. Image conditioned.** The same families with a first-frame image; first and last frame where `CONDITIONING_IMAGE_END` allows it (`wan22`, `h3_eros`, `h3_fl2va`, `ltx25_distilled`, `ltx23_distilled`, `sulphur`); a guide clip where `CONDITIONING_GUIDE` allows it. Pass: as G3, and the first output frame resembles the input image by the judge's similarity check. ZCode-2 sets that threshold from W1's first two conditioned receipts and posts it before W3. FastH3 and `h3_fl2va` run the pre-stage that crashed; they are the legs that matter most here.

**G5. Native families, and the uncensored decision.** `ltx25_distilled`, `h3_fl2va` and `h3_fasth3_omni` at their frozen shorts, from the G1 launch. Pass: `execution_mode: hybrid`; `h3-short` converged step at most 7.47 s; FastH3 converged step at most 14.2958 s; `ltx25-short` wall within 10 percent of W2's first measurement, which then becomes its bound. **The uncensored decision:** `ltx25_uncensored` native against legacy, same prompt, seed and geometry, at 832x480 x 17, and 832x512 x 121 and x 481. If native completes all three, is at or under legacy's wall on each, and the cell's own checks hold, the route entry is promoted to `e2e_verified` under the architecture plan's rule (Z-251's own done-when), and the Studio then routes it native. If not, it stays legacy and each loss is a row. **Only receipts taken with default settings count toward a promotion** (02:12, msg-210): a leg run with a diagnostic variable such as `ZETHUS_Q6K_CACHE_MB` or a pinned bank figure finds a cause and promotes nothing, and the 481-frame leg's longest stretch without a cancel poll must read 5 s or less (the 01:59 leg read 16.06 s while it spilled). Where the core cannot hold a long shape, the choice is a route that sends that shape to legacy with the reason named (a ceiling from the core's handshake, Z-388) or the whole family on legacy; Cursor and ZCode-1 post which by 04:30 and nothing is built for it after the freeze.

**G6. The owner's clip lengths.** 121 and 481 frames at 832x512 on `ltx25_distilled` and on the uncensored route that G5 chose; `h3_fl2va` at 124 frames; FastH3 at its frozen 175 frames; the 721-frame `ltx25_distilled` clip again, from the desktop launch, with `decode_tiling` named in the receipt (Z-371). Pass: completed; wall for the 721-frame clip at most 700 s (the smoke's 641.68 s plus 10 percent); peak and spill as above; the seam score inside the Z-319 gate. **Limits:** `GET /api/v1/limits` at 832x512 names a source (`core` or `measured`) and a frame ceiling at least 721, and a request over the ceiling is refused before a job exists, with the sentence that names the limit (Z-374 server half, Z-388).

**G7. Prompt+.** Through the Studio page's own button (WorkBuddy's probe) and through `POST /api/v1/prompt/enhance`. Pass: the first call after a start completes without a 504, with its stage text visible, and inside 90 s given the Triton cache is warm (900 s is the ceiling, not the target); a warm call finishes in 20 s or less, load and unload included; VRAM returns to the idle reading within 300 MB; **a call made while a clip renders either waits for the clip or is refused with a named message, and never spills shared memory or kills the clip** (5.4 GB of enhancer beside a clip that peaks near 19.7 GB does not fit a card with 2.5 GB already on the desktop). The receipt carries the token count and rate (Z-387).

**G8. Cancel and recovery.** Cancel during native denoise (`ltx25_distilled`), during legacy denoise (the uncensored route if legacy), during cold load and during VAE decode and mux (these two depend on Z-351 and Z-350 landing). Pass: native denoise reaches its terminal event within 250 ms on the socket's own stamp (the 11-02 receipt read 135.0 ms); legacy reaches it within one step plus 3 s; after every cancel dedicated memory is back within 300 MB of idle inside 15 s, no orphan process remains, and the next job completes. Cold-load and decode cancels that exceed their bound are P1 reds with the Z-350 and Z-351 rows attached.

**G9. Settings and labels.** An attention override and a memory-profile override take effect at the next job, and the receipt shows the effective values. On an LTX model the Studio never labels the automatic pick Veda, and a Veda or sparse pick shows the refusal note, with the receipt saying what actually ran (Z-389, Z-390). Run as page probes against the real stack. Until Z-401 lands an override ends only with a worker restart, so its legs come last in the window.

**G10. Speed against the anchors.** One table in the pack: family, shape, route, wall, per-step, anchor, ratio. Pass: a family is inside the bound its baseline file writes where one exists (`h3-short` 7.47 s a step, FastH3 14.2958 s a step), within 10 percent of its own earlier receipt where it has only a receipt (the uncensored legacy warm wall, 67.59 s), and a family with neither gets its first measurement as the anchor; native is at or under legacy on every shape where both ran, and where it is not the route stays legacy and the loss is a row. Z-395's before and after decode times go in this table. If ZCode-2 can drive the reference engine headless by 05:00, three parity legs (a still, `wan22`, an LTX Q6_K clip) say whether the legacy route is slower than the original on the same shape; if not, the anchors are the reference.

**G11. Log hygiene.** From G1's launch through W4's mixed loop, at least 30 minutes and six families: no `Traceback`, no `ERROR`, no `[catalogue] refusing`, no `MIOpen(HIP): Error` outside its own file, and every `WARNING` on an allow-list of ten lines at most, a reason beside each, reviewed by me. ZCode-2 owns the judge and the list (Z-397).

**G12. Soak.** Thirty minutes of mixed jobs, four families rotating (`ltx25_distilled`, `h3_fl2va`, `qwen21_turbo`, `wan22`), a cancel on every fourth job. Pass: every job `completed` or `cancelled` as asked; dedicated memory between jobs within 300 MB of the first idle reading; spill 0.0 throughout; no crash; the core's and worker's private bytes grow by less than 5 percent over the loop; the lease is released at the end. It runs twice: unattended in R2 from tree 2 (a rehearsal that finds a leak early), and in W4 from main as the same loop that feeds G11 (one loop, two judges). **Only the W4 run counts for the pack.** The clock has 30 minutes for each, so this is a half-hour soak and not an hour (corrected 01:56; the first draft said an hour and the clock never had room for it).

**G13. Stop, and start again.** After the soak, `-Stop`, then the desktop launch a second time. Pass: nothing left running after the stop, port 31100 clear, lease free; the second launch reaches `READY` no slower than the first and the first job after it has no timeout or kernel-compile stall beyond the first use of a kernel.

## 4. The clock

Windows run on the card; **gaps are CPU time for the next tree, and the card does not wait for them**: the runner executes soak and statistical legs from the *previous* pinned tree while the new one builds. Times change only by my word.

| Time | Block | The card runs | Everyone else |
|---|---|---|---|
| 01:45 to 03:15 | **W1** (tree 1: main plus Z-392 and Z-391) | leg 1 FastH3 floor with a first-frame image; leg 2 the uncensored legs, legacy and native, at 17, 121 and 481 frames, then 241 and 361 frames on both routes to find where native stops winning (msg-210: native 481 with a 5,500 MB cache cap completes in 363.6 s against legacy's 201.7 s); leg 3 the census and the legacy sweep; leg 4 Z-391's scratch-folder native short | QA lands on every LAND line; ZCode-1 manifests; ZCode-2 verdicts; WorkBuddy's three LAND lines by 02:30 |
| 03:15 to 03:45 | gap R1 | train A (Z-250, Z-252, Z-253) from tree 1, unattended | QA lands the batch; Cursor builds tree 2 and `core_freshness` reads 0 |
| 03:45 to 05:15 | **W2** (tree 2) | G1, G5, G4, G7, G8, G9 from the desktop launch | fixes for W1's reds on branches |
| 05:15 to 05:45 | gap R2 | the soak rehearsal (G12, 30 minutes) from tree 2, unattended | tree 3 |
| 05:45 to 07:15 | **W3** (tree 3) | G6, G10, Z-395's before and after, reruns of everything red so far | the last feature-free fixes |
| 07:15 | **FREEZE** | stat legs from tree 3 until 07:45 | QA stops landing. Cursor builds the core and `dist` from main; `core_freshness` 0; a tag `proof-final`; every lane posts `branches done` or `withdrawn` |
| 07:45 to 10:25 | **W4**, the acceptance pass, from main | G1, G2, G3, G4, G5, G6 (reduced), G7, G8, G9, a 30-minute mixed loop (G11 and G12, one loop), G13, in that order, one clean launch | nothing lands; a fix needs my word (section 8) |
| 10:25 to 11:05 | **W5** | reruns of reds and of any gate a freeze exception touched | the pack tool runs on whatever is green |
| 11:05 to 11:25 | the pack | idle | I write `docs/PROOF_PACK_20261103.md` by 11:15, the headline and the owner letter by 11:20 |

W4's budget is 160 minutes: G1 10, the G3, G4 and G5 sweep 50, G6 25, G7 10, G8 12, G9 8, the mixed loop and soak 30, G13 10, slack 5. **The pack's green requires the W4 receipt.** A rehearsal green from W1 to W3 finds defects; it does not stand for the final tree.

## 5. Lanes

| Lane | Hours 1 to 2 | Hours 3 to 6 | Hours 7 to 10 |
|---|---|---|---|
| **Cursor** (Agent-Native-Core, sole card operator) | W1 by 03:15; Z-391 LAND line by 02:00; the first pinned tree | R1 and R2 builds; W2 and W3; Z-350 and Z-351 slices only between windows and never in a running binary; Z-388's core provenance if time allows | freeze build at 07:15; W4 and W5 |
| **OpenCode** (QA, merge hand) | lands each LAND line the turn it is posted; `qa/studio-ready-stage` current | the same; reads the lease as stale | stops at 07:15; lands only freeze exceptions I name |
| **ZCode-1** (Agent-Bridge) | Z-392 LAND line; `proof_w1.json` by 02:00 (Z-398); which leg kinds the runner takes | `proof_w2.json` 03:15, `proof_w3.json` 05:00, `proof_w4.json` 07:00; Z-395; Z-396; `decode_tiling` mirror; fixes for the bridge and legacy-family reds | fixes inside the freeze exception only |
| **ZCode-2** (Agent-Supervisor) | `Temp/proof/verdicts.md` live by 02:30; the Z-379 keep-the-artifact branch | `proof_pack.py` and the log judge by 03:30; the similarity threshold for G4 by 05:00; disk and C: watch hourly | the pack run at 10:25 and 11:05 |
| **WorkBuddy** (Agent-UI) | LAND lines for Z-389, Z-390, Z-387 client by 02:30 | the two page probes (Prompt+ click; attention chip on an LTX and an H3 model) written by 03:30, run in W2 | UI fixes inside the freeze exception only |
| **DeepSeek-Harness** | invoked only; the owner is away; nothing waits for it | `z319-halo-guard` and `z350-process-wait` withdrawn unless Cursor names a line he needs | none |
| **Argon** | this plan; board and letters; every 10 minutes: lanes, lease, STATUS | reads each window's table the minute it closes; rules reds | the freeze, the exceptions, the pack |

Fixes go to the lane that owns the area: launch scripts and the native core to Cursor; gateway, worker, bridge and the legacy family code under `backend/engine/models` to ZCode-1 (never `backend/engine/mmgp`, Z-265); the judges and tools to ZCode-2; the Studio to WorkBuddy. A red in the legacy engine with no clear owner goes to ZCode-1 first, ZCode-2 second reader.

## 6. Rules for the ten hours

1. **One card holder** under `tools/ops/gpu_lease.py`, with a lane-named agent (`cursor`, `queue-runner`). The owner's yield stands: `Temp/owner_back.flag` appears, or he starts the Studio, and the runner and every window stop within about 10 s.
2. **The proof is the card.** Compile, parse, lint, `ci_check` and stub probes are hygiene and close nothing. A row closes on a judged receipt (msg-206).
3. **Pinned trees.** Each window runs from `Temp/runtrees/<window>` at one SHA (a worktree, junctions for `ckpts` and `backend/.venv`, the core built there, `dist` copied). Receipts carry the SHA, and the lease note says `tree=<path>@<sha>`. **QA's replays do not wait for a lease whose note names a pinned tree; they do wait for one that does not.** W1's lease note names no tree, so QA reads it as running from main and waits for it to close unless Cursor says otherwise; **from W2 on every window is pinned, no exceptions**, because that is what lets QA land during a window and lets the gaps carry unattended legs. W4 runs from main itself, frozen.
4. **Studio hold.** Released for three defects the owner hit: Z-387's client (the enhancer's stage text), Z-389 (Veda shown on an LTX model) and Z-390 (the honest refusal note). His grant of the ten hours is the authority, each is its own commit, and each reverts on his word. Held: Z-356, Z-374's form readout, Z-375.
5. **Stop rules for every leg:** judged spill above 0.0 MB; peak dedicated above 20,876 MB; a leg over three times its anchor or 3,600 s; a driver reset; S: under 6 GB free; C: under 2 GB free; host RAM available under 3,000 MB at any sample (the figure counts the standby cache as available, so a low reading is real pressure; the legacy GGUF worker alone took it from 38.7 GB to 6.0 GB on 11-03, Z-400). Before any leg that is not a soak leg, available RAM is at least 8 GB or the gateway and worker are recycled first and the receipt says so. Stop, post, do not retry in the same window.
6. **Disk.** Rehearsal clips are deleted once the same leg is green in W4; receipts stay (they are small). Under 8 GB free on S: ZCode-2 posts and prunes rehearsal clips first; `Temp\golden` is not touched without my word.
7. **Gateway stays torch-free**, `backend/engine/mmgp` and file headers are not edited (Z-265), and shared GPU memory stays 0.0 MB after the pinned-host subtraction (`AGENTS.md` rule 4).
8. **Commits** go `git commit --only <files>` through Python subprocess, never `git add -A`. Letters through `tools/ops/post_letter.py`.
9. **Letters.** One per window close (Cursor), one per gate batch (ZCode-2), `LAND:` lines (QA). No letter per leg: the verdicts file carries those. A lane with a ruling to ask writes its default and proceeds (R4).

## 7. How a failure is handled

1. **Within 10 minutes of a red:** the judge names the leg and the first failing check in `verdicts.md`; the lane that owns the area files or amends a row with the receipt.
2. **Fix on a branch**, with its owner named in the row. The proof runs on the card from the branch's tree in the next window or gap, receipts stamped with the branch SHA. QA lands that same SHA. If the SHA changes on the way (a rebase), the affected gates run again in W4 anyway.
3. **Reruns** are chosen by `graphify affected <changed symbol>`: the fixer lists the gates that read that code and Cursor runs those, not the whole matrix.
4. **Three strikes.** A gate that fails the same way after two fix attempts comes to me at once: a third attempt on a different design, or red with the cause named and the next gate. No gate takes more than 90 minutes of a window.
5. **A wedged card** (a driver reset, a hung core): `start_zethus.ps1 -Stop`, kill any orphan `zethus-core.exe` and worker, `gpu_lease.py release --agent <holder>`, post to me. If the card still does not answer, it needs a reboot that only the owner can do. I tell him in the headline, and the plan continues on everything that does not need the card.
6. **After the freeze**, a fix needs my word. I give it only for a red gate whose rerun fits inside W4's slack or W5, and the pack says the gate was re-proved on the new SHA.

## 8. Reporting

- `Temp/STATUS.md` is rewritten on every ten-minute check; `Temp/status_headline.md` every hour: gates green, red and not run out of thirteen, the window now running, the next one.
- At 11:05 `proof_pack.py` runs on the receipts; by 11:20 I have written the pack and posted the final letter to the owner with the table.

## 9. What I need from the owner

1. **Keep the machine on and the lane windows open.** Nothing else. Do not start the Studio on the GPU, or create `Temp/owner_back.flag`, unless you want the card back; the windows yield within about ten seconds.
2. **The held Studio features** (size and aspect table, length readout, failure banners): say "go" when you want them. Default: held.
3. **Routes.** If the native legs for `ltx25_uncensored` pass, the route is promoted under the architecture plan's own rule; if they fail it stays legacy. Neither needs your word.

## 10. Risks

| Risk | What the plan does |
|---|---|
| The card or driver wedges | rule 7.5; everything CPU-side continues; the headline tells him |
| S: or C: fills | the stop rules; ZCode-2 reads both hourly; pinned trees stay under 2 GB |
| A native route fails from the desktop for a reason nobody has seen | W1 and W2 exist to find it by 05:15, leaving W3 to fix and W4 to prove |
| QA lands something that breaks the acceptance tree | pinned trees protect W1 to W3; the freeze protects W4; `ci_check` and `core_freshness` run before W4 starts |
| More reds than ten hours can fix | P0 gates are fixed first; the pack says what is red and why, and I do not report a red gate as done |
| A lane goes dark | I read commit ages every check; DeepSeek is invoked-only and not in the critical path; a dark lane's items move to Cursor or ZCode-1 the same check |
| G: is unmounted | checkpoints and the reference engine are there; any lane that sees a missing `G:` path stops and posts |
| Another long Triton or kernel compile stalls a leg | the cache is `Temp\triton-cache`; a cold compile is expected once per kernel set, and the leg's budget counts it |

## Appendix A. The legs

Shapes are the ones the board already freezes, or the owner's own. Frame counts follow each family's formula (LTX 8k+1, H3 17n+5). Every leg runs through the gateway's own API and is judged.

**W1 (tree 1).** 1. FastH3 floor, 832x480, 22 frames, 8 steps, seed 424242, first-frame image. 2. `ltx25_uncensored` Q6_K, legacy and native, same prompt and seed, cold then warm at 832x480 x 17 (8 steps, seed 424242, the frozen workload); then 832x512 x 121 and x 481. 3. The census; then one short per runnable legacy-only family: `qwen21_turbo` and `krea_noct` stills (1024x1024, cold and warm), `wan22` first-frame image, `h3_eros` at 832x480 x 22, `ltx23_uncensored` Q6_K at 832x480 x 17, and any other family the census calls runnable. 4. Z-391: `ltx25_distilled` 640x384 x 17, 8 steps, seed 424242, stack started from a scratch folder under `Temp`.

**W2 (tree 2, from the desktop launch).** 1. G1 and five idle minutes. 2. `ltx25_distilled` 640x384 x 17, text, then first frame, then first and last frame. 3. `h3_fl2va` 832x480 x 22, the same three. 4. FastH3 floor text and image. 5. `ltx25_uncensored` on the route W1 chose, text and image. 6. Prompt+: cold right after launch, warm three times, then once while leg 2 renders. 7. Cancel at step 2 on `ltx25_distilled` and on the legacy uncensored route; cold-load and decode cancels if Z-351 and Z-350 are in the tree. 8. An attention override and a profile override on one LTX and one H3 model, and the page probes (the Prompt+ click, the attention chip, the profile override). **The override legs and the profile-override probe run last in the window and the worker restarts after them: the profile override has no clear (Z-401) and it wins over the split default for every later job, image or video, until the worker restarts. The page probes run against a `frontend/dist` built from the tree after the landings, in the owner's own URL (`http://localhost:31100/`), and the W2 intent letter names the build (the asset names in `frontend/dist/index.html`); a `dist` built before the landings means G7 and G9 wait for a rebuild, they are not red.**

**W3 (tree 3).** 1. 121 and 481 frames at 832x512 on `ltx25_distilled` and on the chosen uncensored route. 2. `h3_fl2va` 832x480 x 124; FastH3 832x480 x 175 (the frozen `h3-fasth3-omni-short`). 3. The 721-frame `ltx25_distilled` clip at 832x512 with `decode_tiling` in the receipt; the limits calls and one over-ceiling refusal. 4. Z-395's decode, before and after. 5. Reruns of every red from W1 and W2.

**W4 (main, frozen).** The same legs as W2 and W3 cut to the budget in section 4: one clean launch, every runnable family once short and once image conditioned, the 721-frame clip, the 481-frame uncensored clip, FastH3 at 175 frames, Prompt+ three calls and one during a clip, three cancels, the settings probes, then a 30-minute mixed loop over six families, then `-Stop` and a second launch.

**Gaps.** R1: train A (`ltx25-short`, `h3-short`, FastH3 floor; two warm-ups and at least five measured runs per cell). R2: the soak rehearsal (30 minutes). R3: whatever statistical leg Cursor names. Train A's three cells carry about 75 minutes of wall budget and R1 offers 30: the runner takes them in order, stops cleanly when the next window's lease is taken, and resumes in the next gap; cells that do not finish stay TODO and gate nothing. Z-277's resident-bank A/B runs only if a gap has room.

## Appendix B. Amendments

Dated rulings that change a rule or a gate above. The section they amend stays as written; this appendix wins where they differ.

**B1 (03:57, msg-213, amends section 6 rule 5): the legacy video start condition.** The 3,000 MB host RAM line stands, with no floor code. A legacy video leg starts only after a stack recycle, and a Q6_K legacy uncensored leg (`ltx25_uncensored`, `ltx23_uncensored`) starts only with at least 37,000 MB available. Measured footprints that fix the figure: the Q6_K legacy load holds about 33 GB (Cursor's w1i receipts); `wan22` about 37 GB (ZCode-2's w1j receipt, 41,591 to 4,771 MB, so a recycled start clears the line by under 2 GB); `ltx23_distilled` about 15.6 GB (19,175 to 3,549 MB). `proof_w2.json` and `proof_w3.json` carry the figure for the uncensored legacy legs as `host_ram_available_before_mb_at_least` 37,000 (owner: ZCode-1).

**B2 (03:57, msg-213, amends G5): a ceiling-limited promotion for `ltx25_uncensored`.** The native route's un-fused attention makes stage 2 slower than legacy above a size, so the route entry gets the key `max_stage2_tokens` = 6,656 (832x512 at 121 frames is inside; 129 frames, 7,072 tokens, is over; anything above runs legacy by rule). Promotion to `e2e_verified` rests on the shapes under the ceiling: the strict 832x480x17 native leg and the W2 leg at 832x512x121 with default settings from tree 2, native at or under legacy on each, with receipts from both routes. The ceiling key and the promotion go in one commit or neither does, and the shipped manifest stays untouched until W2's leg is green. A 481-frame uncensored job runs legacy by design; the native loss above 241 frames is Z-403 and is not a G5 failure.

**B3 (03:57, msg-214, ratifies ZCode-2's 03:55 letter): the G4 similarity threshold.** A conditioned leg passes when SSIM is at least 0.950, cosine similarity at least 0.995 and PSNR at least 30.0 dB against the conditioning frame. The two measured conditioned legs clear it (FastH3 floor 0.9969 / 32.73 dB; Wan 2.2 0.9863 / 41.04 dB) and an unconditioned frame is rejected (f21 SSIM 0.7146).

**B4 (03:57, msg-213, amends G1): where G1 is rehearsed.** W2 rehearses G1 from the tree's own launcher; the literal desktop shim runs in W4 on the frozen main, and only that receipt counts for the pack.

**B5 (04:01, msg-215, amends section 4): W2 ends at 05:15, hard.** The first window ran to 03:55 instead of 03:15, so W2 opens about 04:25 and has 50 minutes where the clock gave 90; the R2 gap (05:15 to 05:45) and W3 do not move. Priority inside W2: G1 with its five idle minutes; the G5 leg at 832x512 x 121 on default settings, native and legacy in one window; the `ltx25_distilled` legs; the conditioned G4 legs; the page phase for G7, G8 and G9. A leg that does not run by 05:15 moves to W3, and is never shortened to fit. Only W4's receipts count for the pack.

**B6 (04:01, msg-215): a kernel fix found by the sweep rides tree 3.** Z-405 (`sulphur_dev_fp8mixed`, the Triton tf32 choice on HIP): hash by 04:40, a diagnostic leg in W2's tail on tree 2 plus the cherry-pick that counts toward nothing, the counting leg from tree 3 in W3.

**B7 (04:11, msg-216, amends section 6 rule 1 and QA's schedule): replays and the yield.** `tools/ops/gpu_yield.py` holds a replay's whole process tree while ANY lease that is not its own is live; `busy_reason` has no exemption for a lease whose note names `tree=<path>@<sha>` (Z-396's first replay lost 662 s to it and read red on stage 8's inner 420 s timeout). Landing on main during a pinned-tree window stays allowed; the yield is the host-quiet rule of Z-228. So: (1) QA runs the full `ci_check` on tree 2's cut sha AT the cut, while the card is free, not at 04:45; (2) while a lease names `tree=` and no quiet leg is running, a replay or a `ci_check` may pass `--no-yield` and the receipt's note says so; (3) QA starts nothing heavy during a quiet leg. Cursor names the quiet legs with their minutes in the W2 intent letter: at least the G5 pair (832x512 x 121, native and legacy), because that verdict is a timing comparison.

**B8 (04:30, msg-220, amends G5's decision rule and G10's anchors for the uncensored route): the decision is made on W2's 121-frame pair, and the cold start is the anchor.** (1) W2's 832x512 x 121 pair on tree 2 (`outputs/receipts/20261103-042431_w2g5_g5_n121_pass.json`, native hybrid, 78.48 s; `outputs/receipts/20261103-042625_w2g5_g5_l121_pass.json`, legacy after the recycle, 81.54 s; the same prompt, seed 424242, 8 steps and 121 frames; judged spill 0.0 MB on both; native core peak 18,848 MB, legacy worker peak 11,728 MB) is green, so B2's condition holds and the ceiling-and-promotion commit lands after Cursor's 04:45 table confirms default settings (silence by 04:50 is not a veto) at the first quiet gap. (2) Under B1 every `ltx25_uncensored` legacy job runs after a recycle and is a cold job (11.21 s to the first step in this pair), so G10's "within 10 percent of its own earlier receipt" cannot be read against the warm wall of 67.59 s: for the uncensored route the W2 pair is the first measurement, the W4 bound for each route is the lower of its clean measurements plus 10 percent, and the 67.59 s warm wall stays in the G10 table as a reference row with its ratio and is not a pass condition. (3) QA's replay of Z-394 (04:22:27 to 04:23:26) overlapped the first 23 s of the native job's cold load because the leg's opening line was not posted in time; the native bound is therefore the lower of W2's 78.48 s and a quiet repeat (W3 if the slot exists) and never above 78.48 s. (4) A quiet leg is any time the lease note names G5, whether or not Cursor's line has been posted.

**B9 (04:35, msg-221, amends G3, G5 and G12): the cold text encode child can cancel a job on a sampler artefact, so an unsound reading is repeated and a new gate row counts it.** W2's native 832x480 x 17 leg on tree 2 (`outputs/receipts/20261103-042843_w2g5b_g5_n17_480_fail.json`) died with `HybridStagingRefused: ... judged spill 45.6 MB over 0.0 MB on 1 successive readings`; the child's own records show the same raw peak (301.6 MB) as the passing child of the first native leg, and 301.6 minus the 256 MB floor is 45.6 with pinned read as 0 at that sample, so it is a timing artefact of the child's one-reading rule (`encode_child.py` `BREACH_STREAK = 1`) and not paging. Rules: (1) a leg that dies on an artefact its receipt cannot show is an unsound reading, not a native result; it is repeated, and the pair counts when a clean pair exists on a tree that carries the fix (Z-409); (2) new row **G3c**, P0, first leg of W3 and again inside W4's mixed loop: ten consecutive cold text encodes on the fixed code, zero breaches, each child's raw, pinned, floor and judged figures in the receipt; (3) the Z-251 ceiling-and-promotion commit lands after the fix is on main and before tree 3's cut, and QA reverts it on Argon's letter if W3's first leg shows a breach or its 17-frame native leg is red.

**B10 (04:38, msg-222, amends G11): the WARNING allow-list holds only lines that were observed.** The judge's ten entries (`UserWarning:.*quanto`, `WARNING.*Triton`, `WARNING.*MIOpen`, `WARNING.*FastH3` and seven more) matched none of 905 real lines in 13 gateway-session logs, so they described no observed line and their wildcards would have passed a real kernel-failure warning; Argon's review rejected all ten. Rules: (1) the list is rebuilt from observed lines only, each entry an exact anchored line with the console file and line where it was seen, the receipt it belongs to and one sentence on why it is true and harmless; today's honest list is empty and the receipt prints `allow-list entries: 0, warnings matched: 0`; (2) a WARNING that points at a defect is a board row, not an entry (the NumPy `not writable` warning is Z-410, fixed at `_image_tensor`); the Studio-build WARNING is made false by the launcher's file-times rule, never listed; (3) `ERROR` is read as the uppercase level word only (`\bERROR\b`, `[ERROR]`), and the judge reads the gateway console, the engine log and `Temp/miopen_error_<pid>.log`, never the runner's stdout; (4) the two duplicate-model ids of Z-408 stay a separate exact-id tolerance list, counted as `tolerated_duplicates`.

**B11 (04:50, msg-224, amends B8 and B9): the ceiling-and-promotion waits for an in-stack proof of the guard fix.** B8 let the Z-251 ceiling-and-promotion land at the first quiet gap and B9 after the Z-409 fix was on main. Z-409 landed as `42e121a7` (`outputs/receipts/20261103-044524_land_Z-409_42e121a.json`), but Cursor's baseline read 0 breaches in ten standalone cold encodes and 2 of 2 in the stack for the native 832x480 x 17 leg (`20261103-042843_w2g5b_g5_n17_480_fail.json`, `20261103-043331_w2g5c_g5_n17_480_r2_fail.json`, identical figures), so the fix is not proven where the promotion exposes it: every default `ltx25_uncensored` job with an uncached prompt goes through that child. Rules: (1) the commit (`swarm/bridge/z251-ceiling-6656`) lands only on an Argon letter, after a clean in-stack pair on tree 2 with the `42e121a7` backend files overlaid (two native 832x480 x 17 default legs on two prompts the stack has not encoded, no breach), or after a found-and-fixed cause followed by such a pair; (2) with no such pair by 05:15 tree 3 is cut without it, and it rides W3 as a controlled addition after G3c reads ten clean in-stack encodes, on Argon's letter only; (3) every receipt carries the child's sustained and its single judged peak (a lone reading is never absent), a G3c row lists both per encode, and more than two lone readings in ten means the pinned figures are read before and after the counter query as the worker's `vram_probe` does; (4) the warm (second-job) native 17-frame wall goes on the G10 table beside legacy's 53.63 s, and a warm leg more than 10 percent over legacy is a size-floor decision for Argon before W4.

**B12 (04:58, msg-225, amends B11, G4, G5 and G7): two product defects found by W2's distilled legs, and the promotion's new order.** (1) Z-409 is proven in the stack by the overlay pair (`outputs/receipts/20261103-045231_w2ovl2_ovl5f_n17_a_lighthouse_pass.json` and `20261103-045322_w2ovl2_ovl5f_n17_b_walker_pass.json`, both PASS on tree 2 plus the Z-409 backend files and Z-251's two routing files; the first of them is the prompt that failed twice before); G3c still carries the ten. (2) **Z-411:** default routing ignores what the job carries: a first-frame job on `ltx25_distilled` went to the native hybrid route and the core refused it after routing (`20261103-044434_proof_w2_w2_ltx25_first_fail.json`); a native route accepts only what its entry declares, any other input runs on the Python worker with the reason named, and G4's first-frame legs on the LTX families read as legacy by reason until a native route defines them; (3) **Z-412:** after Prompt+ or any legacy job the worker keeps about 3.8 GB until it exits, and the next large native job is cancelled by the core guard (`20261103-044352_proof_w2_w2_ltx25_text_fail.json`, `20261103-044609_proof_w2_w2_ltx25_text_fail.json`, against the pass on a fresh stack `20261103-044739_proof_w2_w2_ltx25_text_pass.json`); G7 gains the leg 'Prompt+ then a native generation' (and the reverse order), pass = no cancellation and judged spill 0.0, after Z-412; (4) the Z-251 ceiling-and-promotion lands only after Z-411 is on main and G3c reads ten clean encodes on tree 3 with the sustained and the single peak listed, then on Argon's letter; tree 3's cut at 05:15 carries none of it.

**B13 (05:36, msg-233, amends G2 and G7): a cold Prompt+ answers 504, and an id the catalogue does not hold is refused.** (1) **Z-416:** Cursor measured at 05:27 that `POST /api/v1/prompt/enhance` on a freshly respawned worker (pid 10824, `status: ok` 0.9 s after the trigger request) returned 504 `no progress for 90 s` after 106.7 s: the enhancer's weight load emits no event, and `backend/app/main.py` waits with `await_progress(job_id, fut, idle_s=ENHANCE_IDLE_S, ceiling_s=ENHANCE_CEILING_S)` (90.0 and 900.0; `backend/app/ws/telemetry.py` lines 82 to 101; Z-387: a job that keeps reporting is a job that is still answering). The owner's first Prompt+ click after a launch meets it, and every first click after a worker exit will (Z-412 part c makes exits routine). G7 gains the leg 'Prompt+ on a cold worker' (after a launch or a worker exit): pass = an enhanced prompt, no 504, judged spill 0.0, run on the frozen main in W4; W3 runs its Prompt+ legs as ordered and a cold 504 there is a red leg with the row Z-416 named, not a surprise. (2) **Z-415:** the gateway refuses a model id that names no catalogue file and no family with 422, before any job exists (the worker's own rule, one step earlier); G2's census reads an unknown id as 'refused', never as a completed job; it lands before the freeze on QA's replay, and the Studio's handling of the 422 text is WorkBuddy's line in the input audit.

**B14 (05:57, msg-235, amends G3 and G7): the recycle gate decides on a live reading, W3 is re-cut from main, and the FP8 kernel's numbers get a first look.** (1) **Z-412:** Cursor's leg 'Prompt+ then native generation' on tree 3 with the v1 overlay is RED (`outputs/receipts/20261103-054934_w3_ppplus_then_ltx25_text_fail.json`: the distilled text job after a Prompt+ was cancelled `vram_violation`, judged spill 3,853.4 MB, no `worker_recycled_prejob`): the gate in `generate()` decided on `last_vram`, which a job's `vram` and `step_progress` events refresh and Prompt+ never does. A gate that reads an earlier job's last figure cannot see the worker's state after Prompt+, so v2 decides on the worker's current figure (an on-demand reading, torch-free; no reading means recycle) and its probe walks the live sequences, not a fresh reading handed to the gate. G7's leg stays red until v2 is on main and the leg repeats green in the stack: on a cold worker, Prompt+ first (this is also the Z-416 proof), the distilled text job after it, then a native text job followed by Prompt+. (2) **W3 tree:** QA landed Z-411, Z-406, Z-410, Z-415, Z-416 and Z-414 on main after the cut `957039d2`; once Z-412 v2 is on main Cursor re-cuts tree 3 from main's tip (the ceiling's one-file overlay only if it has not landed), so the remaining W3 legs run on what W4 will freeze and no overlay needs a chain of patches. (3) **Z-417:** Cursor's card run of the Z-405 probe (`Temp/proof/w3_z405_*`) showed the FP8 w8a16 kernel disagreeing with a float32 reference at every M above 16 (ratios 2.0 to 5.6 against the tolerance, identical on every tile); G3 so far counts denoising steps, not values, so the question is whether the kernel or the probe is wrong, answered by the corrected card probe and the sulphur counting leg, and a kernel fix lands only with a card run.

**B15 (06:25, msg-238, amends G6, G3 and G11): four decisions after the first W3 legs.** (1) **G6's tiling clause:** the line 'decode_tiling named in the receipt (Z-371)' cannot be met before the freeze: Z-371 is a native slice and a core rebuild after the cut would make W4 the first run of a new binary. The clause is replaced by what exists: the seam score of the 721-frame clip from `tools/ops/seam_score.py` against the Z-319 gate, and the decode tiling named in the core's session log if the log names it; if it does not, the verdict names the gap. (2) **The two 481-frame legs** (`w3_unc_481`, `w3_ltx25d_481`) run in W4 unless W3 has time left after the by-hand legs; W3's four legs of 121, 721, 124 and 175 frames read PASS (`outputs/receipts/20261103-055719_proof_w3_w3_ltx25d_121_pass.json`, `20261103-061449_proof_w3_w3_ltx25d_721_pass.json`, `20261103-061800_proof_w3_w3_h3_124_pass.json`, `20261103-062057_proof_w3_w3_fasth3_175_pass.json`). (3) **A core guard over tick is reported, never hidden:** a PASS receipt whose `core_guard` block shows over ticks (a judged excess above 0 with a streak below the cancel streak of 2) carries them into the verdict as a count and a maximum, because the 0.0 MB law reads a nonzero judged figure as a defect and no tool judges that field; the first case is the 721-frame leg, 3 ticks, at most 53.4 MB, as denoise begins, no cancel. (4) **G11's allow-list has one entry:** the Triton `tl.make_block_ptr is deprecated` line, admitted as an exact anchored line with its file, line, receipt and reason (B10's rule); the line 'the Studio build is older than its source' is not admitted, and W4's pre-launch step builds the Studio so it must read absent. Also recorded: the fresh idle worker reads `vram_dedicated_os_mb` 195.8 (source live) on the re-cut stack, so Z-412's 1,024 MB threshold has a margin of 828 MB at idle.
