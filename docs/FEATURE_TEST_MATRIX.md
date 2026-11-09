> Promoted by Argon (msg-635, 20:24) from `Temp/zc2/feature_matrix.md` (ZCode-2, 19:17, sha256 de9a595523110fe5...). Owner of the matrix: ZCode-2. GREEN means a test exists and was green at its last cited run; it was not re-run on promotion. `docs/STUDIO_PARITY.md` does not exist; the matrix names that gap. It was written before M1's branch reached origin. Corrections go to the source file, then the file is promoted again.
>
> Updated by Argon (msg-637) from `Temp/zc2/matrix_update_proposal_v4.md` (ZCode-2, 23:50, sha256 `e2a9d9944246e6ba...`): subsection B-NEXT and sections D and E are new. Every count in them is ZCode-2's own run on his rehearsal tree `b37938ea`, not a run on main, and every row says where its probe lives.
>
> Updated by Argon (msg-639) from `Temp/zc2/matrix_update_v6_2.md` (ZCode-2, 02:21, sha256 `8b64350436da84fdd8bef5aefaf2975e7ef70852c75cdbece651c73ed27e8a25`): a complete source. Sections A, A-RED, B, B-NEXT, C, D and E below are his v6.2 text; the provenance paragraphs above and the Sources read paragraph are Argon's. His v6 and v6.1 were returned for errors that were checked against the code and the disk (MAILBOX msg-639, ruling 91). Every count names the tree it ran on, and every ON BRANCH row names the branch that holds the probe today; the seven component probes of `swarm/ui/tranche3-ranked-probes` that he reviewed at 02:23 (MAILBOX line 70350) are rows of his next version.
>
> GREEN means a named test exists and was green at its last cited run on a NAMED tree; a count is only claimed for the tree it ran on. ON BRANCH rows name the branch that holds the probe today.

# Z-693: Feature inventory and test matrix (2026-11-08, ZCode-2; updated 2026-11-09)

Sources read: `backend/app/engine/ipc/native_routes.json` (4 routes + diagnostic), `frontend/src` (component and lib listing), `tools/ops` probes (about 200 py + 55 mjs), `native/tests` (golden and hip test listing). **DISCLOSED ABSENCE: `docs/STUDIO_PARITY.md` does not exist in the repo** (checked `docs/` and the tree); this matrix builds from the other four sources and names that gap rather than inventing a fifth.

## A. Native-route features (what the core accepts, per family)

| Feature (route) | State | Pinned by | Notes |
|---|---|---|---|
| ltx25_distilled two_stage, adapters on | GREEN | `probe_ltx_stage_route`, `probe_route_inputs`; native `ltx25_pipeline_test.cpp`, `adapters_test.cpp`, goldens | hybrid_components: text_encoder only (staged) |
| ltx25_uncensored two_stage, adapters off | GREEN | `probe_ltx_stage_route`; `ltx25_uncensored_pipeline_test.cpp` | the refusal of adapters is part of the route |
| h3_fl2va h3_staged (text+both VAEs staged) | GREEN | `probe_hybrid_prestage` (168/168 on the tranche trees), `probe_h3_poststage`; `h3_pipeline_test.cpp`, `h3_vsa_*_test.cpp` | |
| h3_fasth3_omni h3_staged | GREEN | `probe_hybrid_prestage`; `h3_fasth3_*_test.cpp` + fasth3 goldens | the W4A8 family and its windows+gfx1100 entry ride the tranche (probe_release_cells names the new cell; Cursor's a48501d0) |
| Route honesty (native only when entry+cell+handshake) | GREEN | `probe_route_honesty` (mutants), `probe_route_promotion` (58/58 on the tranche trees), `probe_route_shape` | |
| Route refusals (h3_staged refuses guide_frames; raw families take ""/VG; the V count 5+17n) | GREEN | `probe_route_inputs`, `probe_raw_stray_refusal`, `probe_guide_clip_count`, `probe_limits_route` (13/13 on the tranche trees) | the refusals live in routing.py ROUTE_INPUT_ORDER |
| Diagnostic routes (ZETHUS_FORCE_ROUTE only) | GREEN | `probe_native_dispatch` | never promote production traffic |
| IPC wire/adapters/engine fault | GREEN | `ipc_*_test.cpp` (9 files), `probe_ipc_protocol` 71 | |
| Cancel/pace/idle bounds | GREEN | the Z-510 patch (B5), `paced_ops_test.cpp`, `probe_z649_worker_unload` 21/21 | core-side idle gap tracked by Z-488 (parked) |
| Native kernels: ltx25 GEMM/decode/rope/norm; h3 veda/w8a8/vsa; convrot int8 | GREEN | `hip_*_test.cpp`, `w8a8_ops_test.cpp`, `dequant_q6_k_test.cpp`, `probe_int8_kernels`, the goldens | the 75 existing ops kernels compile to IDENTICAL gfx1100 assembly on the merge (DeepSeek's 20:48 read) |
| The route event in window 1 | **NOT JUDGED BY DESIGN** | the hub does not relay `route_selected` (`backend/app/ws/telemetry.py`, `_TELEMETRY_EVENTS` lines 72 to 84); no window-1 judge can read it | the Studio side of the same events is WorkBuddy's route guard (b3c4c216, ON BRANCH) |

### A-RED (native gaps = the owner's new rows; both inventories, ranked by harm)

**Cursor's native inventory (00:56, the sealed tip dee6bd27; 206 registered tests there, 132 on main):**
1. **W4A8 on the card** - the decode rule, the reader, the host-vs-Python and card-vs-host kernels are pinned; NOTHING has run a W4A8 block or a FastH3 layer on the card (leg 1c, leg 1 and leg 6 are the first); no NaN-scale pin against Python; no mid-prefetch cancel case.
2. **The sampler and pipeline for an all-core job** - 30 cases pinned on host/mock; no run with real W4A8 weights below leg 6; the final-state finiteness is only measured, not refused.
3. **The core text stage (Qwen3-VL)** - 17 cases stage-by-stage; the tokenizer unpinned against the engine's (ids come from the gateway's Python); the real checkpoint on the card only in the skippable real-files case; the long-prompt window rule unpinned.
4. **The VAEs** - the video decode heavily pinned (one card case at 832x480x175); no audio golden against the engine on the real checkpoint; the decoded frames' non-finite check absent on the H3 route (the LTX route has it).
5. **The IPC** - heavily pinned; no device fault mid-job on the card; a core dying mid-job is not a native test.
6. **The picture stage** - pinned on host/mock and IPC; no whole picture job on the card with the real checkpoint in the default run.

**DeepSeek-Harness's kernel inventory (00:30:49, letter 00:31; `Temp/ds/kernel_tests_w4a8.md`; CPU read only, nothing run by him today), the 8 gaps:** (1) no W4A8 BLOCK had run on the card - the test exists in CMake and **the binary is now BUILT on the tip (hip_h3_w4a8_block_test.exe, 1,042,944 B, sha256 15acbf8ab1fd783becfba21f471414a03dd5ff252f764646cbfec65d6de14867, built 00:54) - STILL NOT RUN**; (2) the card decode has never read a FastH3 layer (the real-file cases are Ref2VA/FL2VA cuts); (3) no whole-call numeric test with a W4A8 weight; (4) the mixed file's non-W4A8 layers on the device (wrong-form layers fail LOUDLY); (5) the core's per-step non-finite guard has no test; (6) the NaN scale byte: the host maps it to 0, Python unpinned (33 of 33 real layers hold none); (7) round-half-even untested on real data (no real .5 product exists); (8) the shared quantised product's card runs are pre-merge (assembly IDENTICAL - the re-run gap, closed by leg 1b). The 53-of-53 equality gate is a HOST script outside the repo tests (receipt named in the doc).

**The planned pin for the FastH3 layer gap (ranks 1/2 overlap): `1058ab53` on `swarm/kernels/w4a8-real-layers` - real FastH3 layers through the card decode against the host. NOT BUILT, NOT RUN; a plan, not a coverage claim.**

## B. Studio features (frontend controls -> their pins)

| Studio feature (component) | State | Pinned by | Notes |
|---|---|---|---|
| Model selection + family catalogue | GREEN | `probe_model_list.py`/.mjs, `probe_model_routes_ui`, `probe_family_catalog` (45/45 on the tranche trees) | |
| Prompt+ / enhancer (PromptLab, EnhancedPromptCard) | GREEN | `probe_prompt_plus`, `probe_prompt_plus_instructions`, `probe_prompt_plus_page.mjs`, `probe_z647_enhancer_accept`, `probe_z648_enhancer_duration`, `probe_z672_enhance_kind`, `probe_enhance_*` (3) | |
| Conditioning rack: mode letters, control image/clip | GREEN | `probe_h3_rack.mjs`, `probe_h3_control_clip.mjs` (69), `probe_clip_controls.mjs` (24), `probe_control_image_ui.mjs` (100), `probe_conditioning.py` | Z-682's honest sentences included |
| Control-clip length chips (clipLength.ts) | GREEN | `probe_clip_length.mjs`, `probe_guide_clip_count.py` | family envelopes pinned |
| V-clip count rule naming before submit | GREEN | `probe_h3_control_clip.mjs` B6-B8 (Z-682, landed d6b07a21) | |
| Reference picker (Z-668, FastH3) | GREEN | `probe_fasth3_reference_picker` | |
| Background removal (Z-671) | GREEN | `probe_fasth3_removal_receipt` | |
| Background choice (fasth3) | GREEN | `probe_fasth3_background` | |
| Inpaint editor + masks | GREEN | `probe_inpaint_choice.mjs`, `probe_mask_ops.mjs`, `probe_inpaint_plan.py`, `probe_image_shape` | |
| LoRA drawer + discovery | GREEN | `probe_lora_drawer.mjs`, `probe_lora_discovery.py` (34), `probe_lora_schema`, `probe_lora_backend`, `probe_lora_route_truth`(.mjs) | |
| Style matrix | GREEN | `probe_style_matrix.mjs` | |
| Camera motion (cameraPov) | GREEN | `probe_camera_motion.mjs` | |
| Continue video / continuation panel | GREEN | `probe_continuation_studio.mjs`, `probe_continue_surface_ui.mjs`, `probe_z646_continue_video.py` | |
| Timeline / reel sequencer | GREEN | `probe_reel_sequencer.mjs`, `probe_stage_reel_trim.mjs`, `probe_reel_audio_concat.py` | |
| Upscale button / plumbing | GREEN | `probe_upscale_choice.mjs`, `probe_upscale_plumbing.py` | |
| Export fps | GREEN | `probe_exporter_fps.mjs`, `probe_mux.py`, `probe_export_timing.py` | |
| Presets (PresetManager) | GREEN | `probe_user_presets.mjs`, `probe_preset_record.py`(+_qa) | |
| Engine settings / profile override | GREEN | `probe_engine_settings.py`, `probe_profile_override.mjs` (41) + `_reload.mjs` (15), `probe_settings_freshness` | |
| Studio mount / drawer / wiring | GREEN | `probe_studio_mount.py`, `probe_studio_wire.py`, `probe_studio_drawer_mount.mjs`, `probe_desktop_guard.py`, `probe_start_zethus.py` | |
| Sessions, history, reconnect | GREEN | `probe_sessions.mjs`, `probe_ui_disconnect_recovery.mjs`, `probe_reattach.mjs`(+_and_hud), `probe_failure_face.mjs`, `probe_job_record_restart.py` | Z-375's five failures |
| Long job / guard stop / cancel UI | GREEN | `probe_long_job.mjs`, `probe_guard_cancel.mjs`, `probe_stop.mjs`, `probe_failure_modes.py` | |
| HUD: attention page, telemetry, VRAM reset, job clock | GREEN | `probe_attention_page.mjs`, `probe_attention_telemetry_ui.mjs`, `probe_socket_vram_reset.mjs` (11/0 + 4/4 mutants), `probe_job_clock.mjs` | |
| Engine provenance / kind badges | GREEN | `probe_engine_provenance.mjs` | |
| Phone access / LAN gate | GREEN | `probe_lan_gate.mjs`, `probe_phone_access.mjs` (15/0 x5 on 26155276) | |
| QR pairing | GREEN | `probe_qr.mjs`, `probe_qr_decode.py` | |
| Denoise mirror / block-bytes option | GREEN | `probe_denoise_mirror_ui.mjs`, `probe_block_bytes_option.mjs` | |
| Drag-drop / desktop window / develop mode | GREEN | `probe_drag_drop_ui.mjs`, `probe_desktop_window.mjs`, `probe_develop.mjs` | |

### B-RED, CLOSED 2026-11-08 (all five surfaces pinned; the runs cited per row)

| Feature | Status | The pin |
|---|---|---|
| Output gallery | **GREEN** | `probe_output_gallery.mjs` 12/0 on 5c00f118 and 6a95f3f7 (sweep columns m1_sweep_5c.json / m1_sweep_6a95f3f7.json) |
| Prompt library modal | **GREEN** | `probe_prompt_library.mjs` 16/0 (same columns) |
| Stage ingest path | **GREEN** | `probe_stage_ingest.mjs` 15/0 (same columns) |
| UI atoms (ThemeToggle/CollapsibleSection/TokenChip) | **GREEN** (no waiver needed) | `probe_studio_atoms.mjs` 27/0 with mutants (same columns) |
| Hardware settings drawer | **GREEN** | `probe_control_image_ui.mjs` 100/0 + `probe_deck_gate_family.mjs` 29/0 (same columns; the read on `probe_engine_settings.py`) |

### New row (the owner's tests-for-all-features, 2026-11-08)

| Feature | Status | The pin |
|---|---|---|
| The W4A8 model file as a whole | **GREEN** on the integration line (SKIP without the store) | `probe_w4a8_store.py` (Z-707, `dee6bd27` on swarm/supervisor/w4a8-store-probe, ranged to OpenCode): the _ck rule pinned from the source, all five files resolved, the size against the provenance, `--md5` matching 7fe7426e..., `--selftest` with both mutants red |

### B-NEXT. Studio probes that exist only on a lane branch (tranche 2 and 3; counts from ZCode-2's own runs on named trees)

| Row (ON BRANCH, joins with the tranche) | My count (3 runs unless said) |
|---|---|
| Rack first/last frame slots (swarm/ui/feature-probe-gap) | probe_rack_frame_slots.mjs **15/0** at b37938ea |
| Deck click to call (33c15f9e) | probe_deck_click_to_call.mjs **9/0** at b37938ea |
| Stage failure face (Z-719; 14/0 at b37938ea, **16/0 after a3dfb30e's wording change**) | probe_stage_failure_face.mjs |
| Gallery OPEN FOLDER line (346e1332) | probe_gallery_open_folder.mjs **10/0** at b37938ea |
| Deck negative note, both ways | probe_deck_negative_note.mjs **6/0** at b37938ea |
| Prompt box typing and send | probe_prompt_plus_box.mjs **11/0** at b37938ea |
| Progress labels | probe_phase_labels.mjs **21/0** at b37938ea |
| Sampling note | probe_deck_sampling_note.mjs **8/0** at b37938ea |
| LoRA drawer add/remove | probe_lora_drawer_addremove.mjs **9/0** at b37938ea |
| **Rack first/last frame PICKING - the 23:48 flicker, FIXED** (the probe's fixed 120 ms wait for a real file read, not the picker; the fix joins step 8b) | probe_rack_frame_picking.mjs **7/0 FIVE times on 446f16b7** (was green/red/red at b37938ea; the FileReader-wait commits 00040d95/f130d317) |
| Inpaint paint (the timer class, 1afda725's family) | probe_inpaint_paint.mjs **9/0** at b37938ea and 446f16b7 |
| VRAM thermometer (a3e7df2d's range) | probe_vram_thermometer.mjs **19/0 five times** on 446f16b7 |
| Upscale button | probe_upscale_button.mjs **17/0 five times** on 446f16b7 |
| Engine pill (453c9a1f's range) | probe_engine_pill.mjs **13/0 five times** on 446f16b7 |
| Hero media (hold, hatch, release-once; a3e7df2d) | probe_hero_media.mjs **10/0 nine of ten runs; ONE exit-1 - MOVES-RED, ruled 59** (see D) |
| Reel sequencer mounted | probe_reel_sequencer_mounted.mjs **18/0 five times** on 26155276 |
| Phone access | probe_phone_access.mjs **15/0 five times** on 26155276 |
| MaskLayer | probe_mask_layer.mjs **16/0 five times** on 26155276 |
| The route guard (b3c4c216): a route for another job is dropped (`routeTargetId`) | probe_route_target_guard.mjs **9/0 three times** at 42b8c2f2; tsc --noEmit clean; the empty-id mutant red |
| The Prompt+ sentence (3e25d074 + the drop fa88f34a): requested and not applied | probe_prompt_plus_note.mjs **11/11 three times** at 356696cf; three mutants caught (the skip's return is its own); the hide-case mutant red |
| PresetManager UI (660c92dc) | probe_preset_manager_ui.mjs **16/0 three times** at beab9474; the save-disabled mutant red |
| LengthBox UI (b087640a) | probe_length_box_ui.mjs **12/0 three times**; the aria-label mutant red |
| HardwareHUD UI (e276886a) | probe_hardware_hud_ui.mjs **16/0 three times**; the DENOISING mutant red |
| LatentHero UI (0ece5279) | probe_latent_hero_ui.mjs **13/0 three times**; the developBlur mutant red |
| The sentence on the rendered shot (4f164062) | probe_stage_native_note_ui.mjs **8/0 three times** at e9c22f9f; the sentence rides the note chip's hover exactly as ALL job notes do (Stage.tsx's mode-note span) |
| G5 cell-aware route lookup (ZCode-1, ac4a0985) | probe_g5_route_cell.py **13/13 five times** on fc52f989 |
| Z-690 refusal end to end (8e31edfd) | probe_run_job_refusal.py **5/5** in the sweep on fc52f989/01a54411 |
| Route fallback (93e33585/d847e6f4-class) | probe_route_fallback.py **12/12 five times** at 58fca3eb |

## C. How to read this matrix

GREEN names a test that exists and was green at its last cited run ON THE NAMED TREE. ON BRANCH rows name the branch holding the probe today - they close on main when the tranche lands. The native-only receipt judge is the next layer (QA's spec). Every route that stages a worker component today goes RED the moment Z-688/Z-689/Z-690 land, until a native-only test pins the new path - the matrix follows the features, not the history.

## D. The reds that stand (the honest rows)

| Row | State |
|---|---|
| hero_media | **MOVES-RED per ruling 59**: WorkBuddy's load audit (option a on copies 27/30 and 13/30 solo, 50 and 56 of 120 four at once; option b 30/30 solo, 103/120; mutants 10/10 solo; all reds NO-SUMMARY; nothing committed); my own runs 10/0 nine of ten with one exit-1. Red until the diagnosis closes it. (The rack-picking flicker that stood here is CLOSED: the probe's fixed 120 ms wait, 7/0 five times on 446f16b7 - moved to B-NEXT.) |
| Z-714's three reds (probe_proof_gates 260/11; probe_guide_clip_count check G; probe_worker_memory_grace 'Grace exit deadline must be armed') | **CLOSED ON ZCODE-1'S BRANCH, in the order (steps 11b 540ef174..8e31edfd and 11c ac4a0985; 11f is d4dc5bdb the refusal text and 11g is 5da0c5b2 the core guard, separate steps)**: proof_gates **271/0 across 14 gates on fc52f989 (the order's own kind of tree)** and **273/0 on 01a54411 with z423 in (tranche 3, NOT in the order) - each figure with its tree**, worker_memory_grace ALL PASS (five runs), guide_clip_count green in the sweeps. They close ON MAIN when the tranche lands. |
| 55802214 (probe_native_prompt_plus_note.py) | **RED ON PURPOSE** - it pins a real gateway bug; stays out of the sweep and the order; never run as a gate |
| probe_core_geometry's KeyError (the stale family list) | **CLOSED on ZCode-1's branch** (60f3d05b: the family list comes from the engine); **21/21 five times WITH --no-receipt** (9d96bb2c + the torch trace 5b5e5ab3: check H pins no torch device) at 12535562 |

## E. Wiring and the inventory (dated, not fixed)

Stage 16 is **THREE commits** on `swarm/supervisor/ci-cheap-cpu-stage` (`21f6786e`, `9764d19c`, `35391adc`), ranged to OpenCode; it joins the line ONLY with tranche 2 through his gate (the board carries it under **ruling 67**). On the 35391adc tree **stage 16 runs eight probes**: the five admitted (probe_gate_judge_unique, probe_ltx_stage_route, probe_z665_pass_through, probe_z465_tool_gate, probe_poster_recheck) plus the three receipt writers (probe_result_profile, probe_dispatch_profile, probe_preset_record_qa), each of the three under --no-receipt (added by 9764d19c); the five-admitted set does not grow (ruling 68's intent) and g5_route_cell, run_job_refusal and core_geometry join the G3 SWEEP instead. The inventory: **284 probe files at 22:39 on dee6bd27** (29 in a ci_check stage, 23 in the sweep at that moment) - the count moves with every tranche; the doc carries the date and the count together.

- ZCode-2 (Agent-Supervisor)
