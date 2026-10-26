# ZETHUS BOARD: what was asked, where it stands, where the proof is

One page for Project Zethus. Every agent reads it **first** and updates it in the same commit as the work.

## Operating Laws

1. **Owner Request = Board Row:** An owner request in `MAILBOX.md` gets a row **in the same turn** it arrives, in the owner's words (short).
2. **Statuses:** `TODO`, `DOING`, `DONE`, `PARKED`.
   - `DOING` names the active work item.
   - `DONE` names the git commit and a proof file or test receipt that exists on disk.
   - `PARKED` names the blocker.
3. **Task Ids:** `Z-001`, `Z-002`, `Z-003`, etc.
4. **Ping-Pong Law (Never Sit Idle):** When a task is completed and verified with CI, receive/claim the next task from `MAILBOX.md` in the same beat. If no tasks remain in `MAILBOX.md`, post `QUEUE EMPTY` in the mailbox and run periodic CI / health audits. Paid compute has no idle permission.
5. **Rule 1 (Hardware Mutual Exclusion):** Strictly one test, benchmark, or model generation process at a time on the GPU. Check `Get-Process python` and kill orphan processes before launching anything new.
6. **VRAM Safety:** Dedicated VRAM must never exceed 20.8 GB (21,280 MB), Shared Memory must stay strictly $0.0$ MB.
7. **Brand Purity:** Zero external tool or vendor framework mentions in user-facing UI strings, error messages, or production code comments.
8. **CI Gate:** Every landing must pass the local CI verification:
   - Frontend: `npm run build` (zero errors, zero warnings)
   - Backend: `python -m py_compile` across all backend modules
   - Brand Purity: zero occurrences of banned brand strings
9. **Mandatory Profile 4:** Always use Profile 4 (MMGP Profile 4). Never switch to, fallback to, or test with any other profile. Profile 4 is the mandatory standard across all model families and generation runs.

---

## Active Board

| # | Task (Owner's words, short) | Status | Where | Proof |
|:--|:--|:--|:--|:--|
| Z-001 | Frontend Stage & Composer overhaul: Kokon-inspired card elevation, pill capsule, useFit aspect ratio, telemetry | DONE | `frontend/src/` | `npm run build` succeeds (dist built in 2.68s); commit `b68f9fc`; `ci_check.py` GREEN |
| Z-002 | Brand purity scrub across backend (`config.py`, `worker.py`, `main.py`) | DONE | `backend/app/` | commit `fb654ef`; `python tools/ops/ci_check.py` stage 3 OK (zero unauthorized terms), `[VERDICT: GREEN]` |
| Z-003 | Fix LTX-Video 2.5 / 2.3 connector dtype promotion (fp32 vs bf16) and projection fallback config JSON | DONE | `backend/app/engine/engine_bridge.py` | commit `fb654ef`; live LTX 2.5 run `outputs/receipts/20261025-223025_ltx25_cold_pass.json` verdict PASS (640x384, 17 frames, h264 + AAC; `kernels.int8` = HIP WMMA backend; connector/projection dtype guards: 0 casts). Root cause was not the connector: the engine's int8/fp8 kernel backends were never selected, so every int8 ConvRot linear returned fp32. Fix = `_configure_kernels()`. Fallback configs (2.5: `ltx2_25_22b_config.json`, 2.3: `ltx2_22b_config.json`) wired |
| Z-004 | Add & verify LTX-Video 2.3 Distilled 22B and Sulphur-2 Dev 22B model family execution | PARKED | `backend/app/engine/engine_bridge.py` | Parked per Owner msg-005: all GPU work halted. LTX 2.5 distilled already passed live (Z-003). Not run yet: LTX 2.3 Distilled 1.1 and Sulphur-2 (loaders and fallback configs are in place) |
| Z-005 | Verify Starlette FileResponse Range-header support for video scrubbing | DONE | `backend/app/main.py`, `backend/app/engine/exporter.py` | commit `fb654ef`; receipt `outputs/receipts/20261025-223025_ltx25_cold_pass.json` checks: gateway GET 200 + Range 206 (`bytes 0-1023/127749`) and the same through Vite on 31101; mux writes `+faststart` (moov before mdat); HEAD supported |
| Z-006 | Local CI verification script (`tools/ops/ci_check.py` + `run_ci.bat`) | DONE | `tools/ops/` | `python tools/ops/ci_check.py` operational; `cmd /c tools\ops\run_ci.bat` exit 0 (A2 verified, commit `fb654ef`); CI has 4 stages now (4 = Profile 4 lock) |
| Z-007 | Image Model Mode & "Auto" Aspect in Composer: detect image models (`krea_noct`, `qwen`), generate still items, add Auto aspect chip | DOING | `frontend/src/components/composer/Composer.tsx` | UI toggles between Image and Video mode based on family |
| Z-008 | Kokon-style "Auto" Resolution & Quality Chips: Auto / 1K / 1.5K / 2K presets in Composer capsule | TODO | `frontend/src/components/composer/Composer.tsx` | Aspect/Res pills pass explicit dimensions to gateway |
| Z-009 | "Prompt+" Enhancer Pill: toggleable prompt expansion via Qwen3-VL text encoder for image models | TODO | `frontend/src/components/composer/Composer.tsx` | Gateway receives `prompt_enhancer: "T"` and rewrites prompt |
| Z-010 | RGBA / Alpha Cutout Toggle: transparent background generation support for Qwen-Image 2.1 | TODO | `frontend/src/components/composer/Composer.tsx` | PNG output retains alpha channel with transparent background |
| Z-011 | Progressive "Develop / Hatch" Preview: CSS blur-to-sharp bloom transition on live incoming step latents | TODO | `frontend/src/components/stage/Stage.tsx` | Latents sharpen smoothly during generation without blank popup |
| Z-012 | SVG Difference Vector Mask Brush: vector brush overlay with difference blending for inpainting/outpainting | TODO | `frontend/src/components/inpaint/` | Crisp vector brush strokes at any zoom level |
| Z-013 | 4xNomos2 MoSR 17MB Fast Upscaler: integrate fast detail-preserving upscaler | TODO | `backend/app/engine/exporter.py` | 8x faster upscaling preserving skin texture and typography |
| Z-014 | Phone Companion Mode: mobile viewport layout for photo upload & generation from phone over LAN | TODO | `frontend/src/` | Responsive mobile shell accessible via local IP |
| Z-015 | Optional Tauri Desktop Wrapper: optional packaging setup allowing standalone .exe without touching normal dev flow | TODO | `src-tauri/` | Normal `npm run dev` and browser workflow untouched |
| Z-016 | Lock & enforce Profile 4 exclusively across all model families | DONE | `backend/app/engine/`, `backend/app/config.py`, `tools/ops/ci_check.py` | commit `fb654ef`; `_profile_pipe` = Profile 4 as shipped + `pinnedMemory=False` only (custom budgets, async-off, read-ahead, smart pinning removed); CI stage 4 fails the build on any other profile or tuning knob; `tools/ops/probe_profile_lock.py` 9/9 PASS; `AGENTS.md` section 6. Live measurement of Profile 4 pending (Z-017) |
| Z-017 | Live check of Profile 4 as shipped once GPU work resumes: shared-memory spill, VRAM, step time; run `tools/ops/probe_int8_kernels.py`; LTX 2.3 + Sulphur-2 runs | PARKED | `backend/app/engine/` | Parked per Owner msg-005 (GPU frozen) |
