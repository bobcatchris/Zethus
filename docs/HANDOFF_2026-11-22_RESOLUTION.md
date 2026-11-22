# HANDOFF 2026-11-22 — RESOLUTION — worked 2026-11-22 (branch `fix/nw1-silent-death-and-load-wedge`)

What this document is: the answer to `docs/HANDOFF_2026-11-22.md`, card by card, with what was
measured, what changed, and what is still open. Everything below was verified on this host (M4,
7900 XTX) under the GPU lease unless it says otherwise.

## NW-1 — generation produced nothing; the stack "died" — FIXED (Z-843)

Two findings, one real defect and one measurement artifact.

### The real defect: the dit2d text seam was a host-scalar loop with no attention

Reproduced live (Temp/nw1_repro): submit Krea2Raw → `mmgp banner ×2` → `core_guard armed` →
`first core reading 252.5 MB` → nothing, VRAM flat, worker blocked in
`ZethusCoreClient.pump_until` waiting for the core's first event, the core busy-spinning one
thread at 100 % CPU streaming the encoder's weights into host RAM.

Root cause, in `native/core/src/qwen_vl.cpp` (`Qwen3VLRunner`, commit `37b07a750`'s seam):
every layer was read from the mmap and converted bf16→f32 element-by-element on the host, every
product was a per-token scalar loop — and the attention stage did not compute
softmax(QKᵀ)·V at all (K and V were computed and discarded; `o_proj` multiplied the raw RoPE'd
queries). No QK-norms either. Three tokens took 169 s; a gateway conditioning (300+ tokens)
never finishes. The "PASS" receipt of 2026-11-21 was this path squeaking under the 900 s
timeout with three tokens — numerically wrong by construction.

The fix (commits on the branch): the seam now runs through the H3 device text encoder
(`h3_text.cpp`) — real GQA attention, QK-norms, interleaved MRoPE, per-layer streaming:
- `CheckpointTextSource` reads plain HF-style exports beside the NVFP4 one: `language_model.` /
  `model.` prefixes, bf16 weights uploaded as the file's own bytes, quanto int8
  (`weight._data` + `weight._scale`) dequantized on the device (`DEQUANT_INT8`);
- `read_text_dims` falls back to `config_legacy.json` (the 8B layout) and defaults `rope_theta`
  to 5e6 (the vendored `Qwen3VLTextConfig` default; the 4B's config omits it);
- `encode_text_from_ids` exposes the per-layer post-block captures (`L<i>.out`) the Krea stack
  needs; krea captures layers 1,4,…,34 and drops the 34-row template prefix; qwen21 takes the
  last layer's states with NO final norm (the reference disables the norm with a forward hook)
  and drops the 14-row system prefix by value;
- the gateway prestage sends the reference's t2i conditioning template for qwen21
  (`encode_qwen21_conditioning`), as it already did for krea;
- the scalar runner is deleted (`qwen_vl.cpp` keeps only `compute_mrope_cos_sin`, which ph3
  uses).

Measured, lease-held, `benchmarks/7900 XTX/2026-11-22-z843-native-text-encode-seam.md`:
- 8B encode of a 32-token conditioning: 104.6 s (first device port, f32 detour) → **2.6 s**
  (raw bf16 uploads); the scalar baseline was 169 s for **three** tokens;
- 4B quanto encode of 49 tokens with 12/12 mid-layer captures: **0.8 s**;
- `dit2d_gpu` suite 9/9 in 724.6 s (six staged families unchanged, both real-prompt encodes new);
- the exact QA repro — gateway `POST /generate` for `Krea2Raw_quanto_bf16_int8` — now
  **completes**: 1280×704 PNG on disk (2.5 MB), dedicated peak 14.4 GB, first shared reading
  23.1 MB (inside the floor), Profile 4 / model layer, and the core returns its memory at the end.

Tests: `h3_text` 19/19 (new: plain-bf16 and quanto-int8 synthetic exports held to the float64
definition; capture parity; the config fallback), `dit2d_pipeline` 9/9, `dit2d_gpu` 9/9 on the
card, `native_suite` 27 passed, `ci_check` GREEN in the branch worktree (73 stages).

### The "silent whole-stack deaths" — the QA harness reaping, not the engine

The launcher's own log proves it: `start_zethus.ps1` always prints "the gateway exited (code N);
stopping the core" when it observes a gateway death — that line is absent from boots #2/#4/#5
(the launcher itself vanished mid-health-poll). The launcher binds the whole tree into a Windows
job object (kill-on-close), and the QA harness ran each launcher as a bash task it reaped after a
few minutes; the reap killed the launcher and the job object took the core and gateway with it.
Boot #1 was different: a real gateway exit code 1, observed and reported by the launcher.

Actionable parts that remain: the core still runs with **no output capture of its own** (a
detached hidden window), so core-side faults leave no trace. That diagnosability gap is noted on
the card; it was half the cost of finding this bug.

## NW-2 — roster/UI mismatch — FIXED (Z-844)

Three models, three different truths:
- `wan2.2_image2video_14B_low_quanto_mbf16_int8` — the family's own files load BOTH experts on
  every job; listing the low expert as RAW + disabled was wrong. It is a checkpoint now.
- `p-h3-image_bf16` — a 15-byte **"Entry not found" placeholder** written where weights should
  have been, listed as a selectable 0.0 GB model. The catalogue refuses unreadable files now.
- `p-h3-image_bf16_pruna` — a real 40 GB alternate export **no loader reads** (the core loads the
  manifest's `p-h3-image_w4a16` for every ph3 job). It stays RAW on purpose: claiming it native
  would be the lie. If the owner wants these selectable, each needs its own manifest route first.

Red/green: `tools/ops/probe_nw2_roster.py` (red on main: the low expert is RAW there), gated as
its own ci_check stage.

## NW-3 / NW-4 / NW-5 / S-2 / S-4 / S-5 — FIXED (Z-844)

- NW-5: a seed outside 0…2³¹−1 clamps into the range and the row **says so** ("Seeds run 0 to
  2,147,483,647: -5 was clamped to 0."). `frontend/src/lib/seedInput.ts` is the shared parse.
- NW-4/S-5: an empty prompt is refused in words — the hint line says "Type a prompt first" and
  the button's tooltip says why.
- NW-3/S-4: preset Save can no longer fail silently — `onSave` catches what it calls and puts the
  failure in the panel's error line. (The store itself was sound; a silent handler death was the
  only path that matched the sweep's "no note, no error, no write" — see S-3 below.)
- S-2: Escape closes the Hardware Diagnostics flyout.

Red/green: `tools/ops/probe_studio_qa_fixes.mjs` (16 checks; exits 1 on the base tree), in the
ci_check node-probe rotation. Frontend builds clean.

## NW-1's neighbours still open

- **S-3 — the renderer wedge.** The sweep's NW-3 click-no-op and NW-4 "a job started from an
  empty prompt" both fit a stale React tree after the once-observed blank paint (the button is
  disabled for an empty prompt in the code, and the save path writes when it runs). The wrapped
  handlers bound the blast radius; the wedge itself needs a browser-instrumented session and is
  the first S-item to chase next.
- **S-1** (core-connected as visible text), **S-6** (state-aware stop copy), **S-7/S-8** (LoRA
  status lines / neutral picker state), **S-9** (1280×720 overflow audit), **S-10** (cancel
  latency on a real render) — unchanged, still queued behind a browser pass.
- **Prompt+ (section 1 of the handoff)** — deliberately untouched, as the handoff instructs:
  `enhance_prompt` stays unadvertised until the native decoder matches the real vLLM-style engine
  path (build that comparison harness first; do not trust the cached-model path as an oracle).
- **The generation-dependent QA columns** (C2–C9, D) — unblocked by the NW-1 fix, unrun. The
  next browser sweep should start there.

## Where things are

- Branch `fix/nw1-silent-death-and-load-wedge`, worktree `Temp/worktrees/nw1-z843`, three commits
  (Z-843 ×2, Z-844), never pushed (the project does not push).
- The launcher core at `Temp/cores/hip-main` is the branch build (`aa2a361e5e0c` + PDB) — the
  owner's `start_zethus.ps1` runs it. The gateway/frontend changes ride the branch: to test the
  full stack, run the launcher from the worktree (or merge to main first).
- Evidence: `Temp/nw1_repro/` (engine logs, stacks, timings, job record),
  `benchmarks/7900 XTX/2026-11-22-z843-native-text-encode-seam.md`.
- Board: Z-843 and Z-844 in the M4 lane carry the Now/Number/Next trail.
