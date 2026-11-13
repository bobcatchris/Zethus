# Handoff — Z-832 native Wan 2.2 14B

## Find this chat thread

- **Qoder Desktop session ID:** `20fb4c4a-1c40-4de2-b251-e38d9d8490f5`
- **Workspace:** `S:\Zethus` (open this workspace in Qoder Desktop; the session appears in its chat/history list under that ID).
- **Full transcript on disk (JSONL, one message per line):**
  `C:\Users\Christian\.qoder\projects\S--Zethus\20fb4c4a-1c40-4de2-b251-e38d9d8490f5.jsonl`
- **Project memory (persists across sessions):**
  `C:\Users\Christian\.qoder\projects\S--Zethus\memory\` (index: `MEMORY.md`).

To resume: open the `S:\Zethus` workspace in Qoder Desktop and reopen session
`20fb4c4a-1c40-4de2-b251-e38d9d8490f5`, or read the JSONL transcript above for the
complete history. The transcript is the authoritative record of decisions and receipts.

## Current state (snapshot at handoff)

- **Card:** Z-832 — native Wan 2.2 Image2Video 14B high/low dual-expert pipeline. **Still in progress, not done.**
- **Branch:** `main`, last landed commit `2eb98e96` (local only — never pushed).
- **In flight:** resident-int8 device cache increment (8 uncommitted files). A leased
  full-14B GPU window with `ZETHUS_HIP_COPY_STATS=1` was launched to measure step times
  against the **≤93.67 s** speed gate; its result was pending at handoff. Read the window
  log before judging: `S:\Zethus\Temp\z832_resident_gpu_window.log`.

### The 8 uncommitted files (resident cache increment)
- `native/core/include/zethus/core/wan22_block.hpp`
- `native/core/include/zethus/core/wan22_transformer.hpp`
- `native/core/include/zethus/core/wan22_pipeline.hpp`
- `native/core/src/wan22_block.cpp`
- `native/core/src/wan22_transformer.cpp`
- `native/core/src/wan22_pipeline.cpp`
- `native/tests/models/wan22_transformer_test.cpp`
- `native/tests/core/wan22_pipeline_real_test.cpp`

Mock suites 17/17 green and HIP build OK at handoff. Do **not** commit until the GPU
window is judged, full CI passes, and the receipt + BOARD row are written.

## Where the authoritative state lives

- **Board:** `S:\Zethus\BOARD.md` (rows are exactly five cells / six pipes).
- **Mailbox:** `S:\Zethus\MAILBOX.md` (owner decisions and inter-agent letters).
- **Receipts:** `S:\Zethus\outputs\receipts\` (hash-validated against landing commits).
- **GPU windows:** `S:\Zethus\outputs\receipts\native_gpu_gemm_check_*.json`.
- **Working rules:** `S:\Zethus\AGENTS.md` (read first).
- **Kanboard sync:** `python tools/kb/kb.py --project Zethus` (Now/Number/Next comment per increment).

## Z-832 DONE gates (all must pass; route stays CLOSED until qualified)

- Pure zethus-core high+low 14B, all 40 blocks; Profile 4 mapped raw weights, double-buffered pinned DMA.
- Expert switch before evaluation at t≤900; genuine native 16-step video.
- Dedicated peak ≤20,876 MB; judged spill 0.0 MB.
- Golden rel L2 ≤1e-4; cancel <250 ms; end-to-end ≤93.67 s (≥1.5× vs legacy 140.51 s).
- Manifest ≥memory_verified; receipts judged native.

## Standing constraints (do not violate)

- Reply in English only.
- No subagents. No push to origin. Local commits only.
- Never write scratch to `C:` — pin under `S:\Zethus\Temp\`.
- GPU work only under `gpu_lease.py` (acquire `--min-dedicated-mb 3000`, release `--agent Argon`).
- Nobody stops a process by name.
- DONE requires a real commit + receipt/test on disk; never fabricate GPU receipts.
- Every landing passes `ci_check`. Don't touch other agents' uncommitted files.
- Do not rerun a passing GPU window. Do not close Z-832 early.
- Do not fix the pre-existing `h3_fasth3_omni_w4a8` adapter gap (out of scope).
- Kanboard login file (`~/.config/starlight-kb.json`) never goes into a repo, card, letter, or log.
- URL rule: any URL-bearing tool call must match the current task goal; never substitute a
  temporary proxy (e.g. routify); re-verify target and URL source on every call.