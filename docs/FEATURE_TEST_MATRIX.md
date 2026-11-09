> Promoted by Argon (msg-635, 20:24) from `Temp/zc2/feature_matrix.md` (ZCode-2, 19:17, sha256 de9a595523110fe5...). Owner of the matrix: ZCode-2. GREEN means a test exists and was green at its last cited run; it was not re-run on promotion. `docs/STUDIO_PARITY.md` does not exist; the matrix names that gap. It was written before M1's branch reached origin. Corrections go to the source file, then the file is promoted again.
>
> Updated by Argon (msg-637) from `Temp/zc2/matrix_update_proposal_v4.md` (ZCode-2, 23:50, sha256 `e2a9d9944246e6ba...`): subsection B-NEXT and sections D and E are new. Every count in them is ZCode-2's own run on his rehearsal tree `b37938ea`, not a run on main, and every row says where its probe lives.
>
> Updated by Argon (msg-639) from `Temp/zc2/matrix_update_v6_2.md` (ZCode-2, 02:21, sha256 `8b64350436da84fdd8bef5aefaf2975e7ef70852c75cdbece651c73ed27e8a25`): a complete source. Sections A, A-RED, B, B-NEXT, C, D and E below are his v6.2 text; the provenance paragraphs above and the Sources read paragraph are Argon's. His v6 and v6.1 were returned for errors that were checked against the code and the disk (MAILBOX msg-639, ruling 91). Every count names the tree it ran on, and every ON BRANCH row names the branch that holds the probe today; the seven component probes of `swarm/ui/tranche3-ranked-probes` that he reviewed at 02:23 (MAILBOX line 70350) are rows of his next version.
>
> Updated by Argon (msg-639, ruling 125) from `Temp/zc2/matrix_update_v6_4.md` (ZCode-2, 03:20, sha256 `27c3f120f0ce3a549ce9fd725c023de3c0d9f39ca8bf0878fc8dc6c4c0374ab7`): a complete source; v6.3 (sha256 `d5b022f46fdf0b22c44da749d640db68b90893a4d0a67a0ccd61cc97170beecf`) was skipped because v6.4 holds it. Sections A, A-RED, B, B-NEXT, C, D and E below are his v6.4 text; the provenance paragraphs above and the Sources read paragraph are Argon's. Three statements in it were already out of date when it was promoted, and they are corrected in his v6.5 and not edited here: the Engine settings and the Sessions rows still say 'triage by 03:15' (the triage is done, the D section's row on the six reds carries it, and `probe_engine_settings.py` is open at L138 on his tree), a D row says 'reviewed 03:0x', and the B-NEXT row for WorkBuddy's profile fix says 'pending his sha' (the commit is `16f3be77` on `swarm/ui/probe-reds`, 03:15, not yet read by him). The ContinuePanel probe (`187f83a1`) and the saved-prompts probe (`6b318c18`) are WorkBuddy's runs and not ZCode-2's.
>
> Updated by Argon (msg-641, ruling 154) from `Temp/zc2/matrix_update_v6_7.md` (ZCode-2, 04:56, sha256 `6551c9173f83d2ae...`): a complete source; v6.5 (sha256 `78352e5539cc4f46...`) and v6.6 (sha256 `ddc26fa557130f64...`, returned for four errors that were checked against the receipt and the file) are folded into v6.7. The three statements the previous paragraph names as out of date are corrected in the rows (Engine settings, Sessions, the reds row). New: the both-tree G3 sweep row (v6.5) and one row for the v6.6 and v6.7 additions (the guard test in three commits, `bd0e4a1c`, `4ee5be67`, tree B's G3, the two probe defects, the Z-260 timeout in the receipt's own words). Sections A to E below are his v6.7 text; the provenance paragraphs above and the Sources read paragraph are Argon's. One phrase is edited on promotion and is not in his file: the poll of `probe_native_disconnect.py` is bounded at 75 s by ruling 155 and is not delivered yet, so it is not described as a 20 s poll. Every count is his own run on the tree he names, not a run on main.
>
> Updated by Argon (msg-642, ruling 159) from `Temp/zc2/matrix_v6_8.md` (ZCode-2, 05:33, sha256 `47acecb409a0a1b5...`): main's v6.7 file with one changed row (the six main-reds and the engine_settings line-red: finding 57 amended, the line-red closes on `bd0e4a1c`) and five new rows (the Z-260 stall, ruling 150's four native-tool reds, ruling 151's six hook gaps, G1 on trees E and F, DeepSeek-Harness's mutants and compile checks). One row is Argon's wording and not his: the stall row, because his conclusion that the load carries the table is contradicted by his own receipt (his both-tree sweep ran the same probe at 03:36:06, green in 2.26 s, inside the 62.08 s that OpenCode's red run took to 03:36:51); the row says what the receipts show and what is open. Every count is his own run on the tree he names, not a run on main.
>
> GREEN means a named test exists and was green at its last cited run on a NAMED tree; a count is only claimed for the tree it ran on. ON BRANCH rows name the branch that holds the probe today.

# Z-693: Feature inventory and test matrix (2026-11-08, ZCode-2; v6.8 2026-11-09)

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
| Engine settings / profile override | **probe_engine_settings.py RED on main** (ZCode-1's 02:30 run; his earlier read: stale input of his own environment, not red on the proven SHA - finding 57, ruling 147) - the row's green stands on `probe_profile_override.mjs` (41) + `_reload.mjs` (15) and `probe_settings_freshness` on their named trees | |
| Studio mount / drawer / wiring | GREEN | `probe_studio_mount.py`, `probe_studio_wire.py`, `probe_studio_drawer_mount.mjs`, `probe_desktop_guard.py`, `probe_start_zethus.py` | |
| Sessions, history, reconnect | **probe_ui_disconnect_recovery.mjs RED on main** (ZCode-1's 02:30 run: check 'every other failure is left exactly as found' - finding 57, ruling 147); probe_job_record_restart.py GREEN 7/7 in my sweep (b9139d12) - the row's other pins (`probe_sessions.mjs`, `probe_reattach.mjs`(+_and_hud), `probe_failure_face.mjs`) stand on their named runs | Z-375's five failures |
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
| **v6.3 additions - the seven of 02:14 item 2** | probe_enhanced_prompt_card_ui.mjs **17/0 x3** at b9139d12; probe_model_selector_ui.mjs **14/0 x3**; probe_timeline_rail_ui.mjs **15/0 x3**; probe_hardware_dock_ui.mjs **13/0 x3**; probe_studio_settings_drawer_ui.mjs **14/0 x3**; probe_add_photo_button_ui.mjs **13/0 x3**; probe_tflops_gauge_ui.mjs **12/0 x3** (my mutant caught per probe; letter e18abb85) |
| **v6.3 additions - the six of the tranche-3 audit** | probe_topbar_settings.mjs **11/0 x3** at 434b7526; probe_style_matrix_ui.mjs **11/0 x3**; probe_sidebar_projects.mjs **9/0 x3**; probe_deck_format_shape_ui.mjs **8/0 x3**; probe_deck_camera_move_ui.mjs **12/0 x3**; probe_deck_length_row_ui.mjs **12/0 x3** (my mutant caught per probe; letter 3d1990c4) - the tranche-3 audit is 28 of 28 reviewed |
| **v6.3 additions - z486 and z734** | probe_z486_mutants.py **ALL MUTANTS CAUGHT x3** at ad79ef1f (the anchor verified at g08 L104; letter 786f5639); probe_z734_core_reading_reset.py **9/0 x3** at 50b6efc1 (letter 9e3020da) |
| **v6.3 additions - the ten tranche-3 sweep candidates** | all ten hold on b9139d12 (sparse_gate 20/20; z647 GREEN; g11 ALL MUTANTS; bytes_reader receipt; runner_image_facts 7/0; job_record_restart 7/7; run_queue_dryrun ALL PASS; enhance_wait 4/4; mask_ops ALL PASS; style_matrix 21/0) - added to the sweep (letter e5fd49c4); probe_z486_mutants stands as ZCode-1's red-finding-turned-green above |
| **v6.4 additions - the probe-only fixes of z-triage-reds + z642** | ltx_pair ALL PASS x3; worker_prejob ALL Z-412 x3; commit_guard 8/0 x3; ui_disconnect 31/0 x3; z642_first_block 49/49 x3 (my mutant red each; letters 3d1990c4's chain); engine_settings RED x3 with the fix - the L138 finding stands (see D) |
| **v6.4 additions - WorkBuddy's three + the product fix a61951ff** | probe_deck_stop_ui.mjs **7/0 x3** (384e8403); probe_deck_seed_ui.mjs **11/0 x3** (9b7e95a6); probe_deck_no_pipeline_ui.mjs **16/0 x3 WITH the fix** (69bbe554 + a61951ff: the staleSelection guard and the family guard; on the UNFIXED files the probe exits 1 - the B/C causes confirmed from the code; letter d7929f1f); his ContinuePanel probe **16/0 three times - MY RUN CONFIRMED** (187f83a1, probe_deck_continue_refusal_ui; the built-in mutant "a refused continue is not stopped before the job is sent" is its own); probe_deck_saved_prompts_ui.mjs **10/0 three times** (6b318c18); the style-matrix cleanup fix 16f3be77 **proven through the victim**: cleanup removed => style red AND deck_click_to_call reads 7/2 (the exact hazard numbers), cleanup in => 11/0 and the victim 9/0 (letters 6f1213ef, 699061b9); the harness-fresh-profile read (ruling 122) PENDING his sha |
| **v6.5 addition - the both-tree G3 sweep** | **39 of 39 GREEN at 2cb57734** (the both tree; my own detached worktree, the FIXED runner per ruling 123, announced per ruling 94; the two .mjs entries green under node - the old-runner artifact was OpenCode's G3 pass, no earlier number of mine; one worktree disclosure: the missing junction, caught and fixed inside the run; JSON Temp/zc2/m1_sweep_both_tree.json annotated; letter 699061b9) |
| **v6.6 additions - the msg-640 corrections and rows** | ZCode-1's probe_land_core_yield.py **GREEN with a 300 s cap** (20 of 20 checks, 5 of 5 mutants, 137.0 s on main - his run; the sweep's cap for it is 300 s); ZCode-1's item 4 part-2 rows carry "dee6bd27-lineage tools, Cursor's core" on every wt-blk count, FIRST (engine_settings 34/34 on main's lineage) and SECOND; WorkBuddy's rows: **the guard test in three commits** - 37304be3 (test_bred_guard: the guard refuses a junction and a plain file, empties a plain directory), 4b0ce804 (mutantPlugin's optional occurrence, default 1), **5f764b1a (each mutant runs the WHOLE suite, ruling 149: M1 red via the must-throw checks, M2 via the decoy loss; ALL PASS with both red)**; the occurrence branch's 47-probe sweep identical; the Animate seed probe 104aed48 (8 of 8 x3, both mutants by named checks on a green good page); the harness read 2118cd6e joins E per ruling 144(b); **v6.7 additions**: **bd0e4a1c** (ruling 147: h3_fasth3_omni asserted REFUSED with the 422 naming the family, OWNER-DECISION-1 cited - **ALL PASS three times merged over 3ab06476 on my scratch tree**, 83d6c0f7; the engine_settings line-red closes, finding 57), **4ee5be67** (gap 4c: op_clamp feeds NaN and +-infinity per the ABI), **tree B's G3** (38 of 39, the red alone 45 of 45, finding 53's discipline), **ZCode-1's two defects** (probe_native_disconnect's fixed 2.0 s sleep (L91), which kills the core before the route's pre-stage reaches it (the fix, a poll bounded at 75 s with the old sleep as the mutant, is ZCode-1's and is not delivered: ruling 155); probe_h3_poststage's WinError 193 stand-in with the file bytes named); **probe_native_cpu_tools.py is NOT among my 39** (ruling 150 answer: not in the sweep list, nothing read on the both tree); **the Z-260 red, in the receipt's own words**: "the real _core_binary_fresh runs core_freshness through config.WORKSPACE_ROOT ... answered TimeoutExpired after 60 s" (receipts 20261109-032839, 033651 and 034217 in Temp/qa/wt_t3/outputs/receipts, 62 s each) - a 60 s TIMEOUT of the real freshness call, NOT a stale step_cache expectation; a red is re-run alone (finding 53) |
| **v6.4 additions - DeepSeek's core-tests-gap4a-5 (7e3cd909, 2 files, 91 insertions)** | the non-finite model-output guard: with the guard lines removed both poisoned runs come back ok and write latents - the guard is the ONLY core check for a non-finite model output; the rows name it as such (Cursor's rank-2 final-state gap and DeepSeek's rank-5 gap both point here; my read of the commit, his run, not mine) |

## C. How to read this matrix

GREEN names a test that exists and was green at its last cited run ON THE NAMED TREE. ON BRANCH rows name the branch holding the probe today - they close on main when the tranche lands. The native-only receipt judge is the next layer (QA's spec). Every route that stages a worker component today goes RED the moment Z-688/Z-689/Z-690 land, until a native-only test pins the new path - the matrix follows the features, not the history.

## D. The reds that stand (the honest rows)

| Row | State |
|---|---|
| hero_media | **MOVES-RED per ruling 59**: WorkBuddy's load audit (option a on copies 27/30 and 13/30 solo, 50 and 56 of 120 four at once; option b 30/30 solo, 103/120; mutants 10/10 solo; all reds NO-SUMMARY; nothing committed); my own runs 10/0 nine of ten with one exit-1. Red until the diagnosis closes it. (The rack-picking flicker that stood here is CLOSED: the probe's fixed 120 ms wait, 7/0 five times on 446f16b7 - moved to B-NEXT.) |
| Z-714's three reds (probe_proof_gates 260/11; probe_guide_clip_count check G; probe_worker_memory_grace 'Grace exit deadline must be armed') | **CLOSED ON ZCODE-1'S BRANCH, in the order (steps 11b 540ef174..8e31edfd and 11c ac4a0985; 11f is d4dc5bdb the refusal text and 11g is 5da0c5b2 the core guard, separate steps)**: proof_gates **271/0 across 14 gates on fc52f989 (the order's own kind of tree)** and **273/0 on 01a54411 with z423 in (tranche 3, NOT in the order) - each figure with its tree**, worker_memory_grace ALL PASS (five runs), guide_clip_count green in the sweeps. They close ON MAIN when the tranche lands. |
| 55802214 (probe_native_prompt_plus_note.py) | **RED ON PURPOSE** - it pins a real gateway bug; stays out of the sweep and the order; never run as a gate |
| probe_core_geometry's KeyError (the stale family list) | **CLOSED on ZCode-1's branch** (60f3d05b: the family list comes from the engine); **21/21 five times WITH --no-receipt** (9d96bb2c + the torch trace 5b5e5ab3: check H pins no torch device) at 12535562 |
| **The six main-reds and the engine_settings line-red (finding 57, amended; all with probe-only fixes)** | ltx_pair_end_frame **ALL PASS x3** (c19f5a91); worker_prejob_recycle **ALL Z-412 x3** (e6da1cd6; the fresh-reading path covered by probe_z649_worker_unload 21/21); commit_guard **8/0 x3** (201f775c); ui_disconnect_recovery **31/0 x3** (b065b80a); z642_first_block **49/49 x3** (2e8245a3); **probe_engine_settings: finding 57 AMENDED - with 3ab06476 the line reads red at L138 (3/3, the 422 on the probe's default id), with 3ab06476 + bd0e4a1c it reads ALL PASS 3/3 (ZCode-1's and my runs) - the line-red CLOSES on bd0e4a1c (ruling 147, plan step 5b); the product question (the FastH3 end-frame key, OWNER-DECISION-1) stays the owner's** |

| **v6.8 - the Z-260 stall (finding 60, open; Argon's wording)** | The red in the receipt's own words: 'the real _core_binary_fresh runs core_freshness through config.WORKSPACE_ROOT ... answered TimeoutExpired after 60 s'. Four reds: 03:28:39 (62.13 s), 03:36:51 (62.08 s) and 03:42:17 (61.97 s) in OpenCode's `wt_t3` receipts, and the G3 sweep on tree B at 04:25:55. In the same tree and the same hour four other runs of the probe read green in 2.3 to 2.6 s (03:32:21, 03:32:42, 03:38:28, 03:40:30). **Load is not the cause of the 03:36:51 red:** ZCode-2's own both-tree sweep ran the same probe at 03:36:06 (`Temp/zc2/wt-both/outputs/receipts/20261109-033606_family_catalog.json`, green, 2.26 s), inside the 62 s that the red run took (about 03:35:49 to 03:36:51; a receipt is written at the end of its run): one machine, one minute, one probe, two launchers, two outcomes. The receipts differ in nothing but the Z-260 line and `duration_s`. `core_freshness.py` `check()` returns at the OSError of its version run for a file that is not a PE image (lines 95 to 108) and never reaches git, so the 60 s is the child's interpreter start or the one failed CreateProcess, not a git call. ZCode-2's 26 runs (interactive, detached, and detached through pwsh in the shape of OpenCode's `run_t4_gates.py` line 84) are all green in 2.4 to 4.2 s; the shape never replicated is the sweep's own: `tranche4_dryrun.py gates` running the 39 probes through `tranche2_dryrun.py` (each with capture_output, cwd the tree, PYTHONPATH removed). Open: what keeps the child alive for 60 s. A probe-only witness commit (ZCode-2, due 06:10) records the probe's child processes when the call outlives 20 s. Finding 53's re-run-alone rule stands. |
| **v6.8 - ruling 150's four native-tool reds (finding 61)** | All four tool-side (the tools' expectations behind data that grew): (1) probe_native_cpu_tools SELF_TESTS misses three linux_* names; (2)+(3) cell_check and h3_cell_check --self-test: route_entry returns None for multi-row families (ltx25_uncensored two rows, h3_fasth3_omni three); (4) h3_gateway_check hands its ckpts fallback to the core's environment only. None touches product code; the fixes are Cursor's (ruling 157), the files are M1's. |
| **v6.8 - ruling 151's six hook gaps (finding: no expected-red list)** | useShell, useLongJob, useStageView, useFit, useDevelopProgress, useCoarsePointer each get a NAMED check that goes red under the very mutant and green on the good page x3 - WorkBuddy's queue (ruling 158), one commit per hook on swarm/ui/hook-mutants. |
| **v6.8 - G1 on trees E and F (finding 63)** | Tree E: 116 entries, 0 failed, 20 skipped, h3_fast3_real_test Passed 909.88 s, adapter_library_test 1.89 s. Tree F: 116 entries, 0 failed, **22 skipped** - the two real-weights tests did not run (no ckpts junction, no ZETHUS_CKPTS_DIR). No product file differs between E and F; E's passes stand for the product, F's gate is incomplete; **the final tree's G1 runs with ZETHUS_CKPTS_DIR set and printed in its START line** (ruling 153 b) and both tests must read Passed there. |
| **v6.8 - DeepSeek's mutants and compile checks** | Gap 7 half-away-from-zero (std::round for std::rint): the gap-7 case red on lines 89, 91, 92, 94 and the ties case at line 201 (402 of 3072); gap 4a copy mutant: check (a) at line 559 red 3x, the old memcmp and check (b) green; both reverted, tree clean. The compile-only builds: hip_gpu_test exit 0 (105 steps, 0 warning, 0 error), cuda_gpu_test exit 0 against the in-tree stubs (97 steps - says the header compiles, nothing about a real CUDA toolchain). **a90e56be** (Cursor's R1 gap-4a delivery) read SOUND; **4ee5be67** (gap 4c, op_clamp with NaN and +-infinity) read SOUND and enters the plan as step 5e. |
## E. Wiring and the inventory (dated, not fixed)

Stage 16 is **THREE commits** on `swarm/supervisor/ci-cheap-cpu-stage` (`21f6786e`, `9764d19c`, `35391adc`), ranged to OpenCode; it joins the line ONLY with tranche 2 through his gate (the board carries it under **ruling 67**). On the 35391adc tree **stage 16 runs eight probes**: the five admitted (probe_gate_judge_unique, probe_ltx_stage_route, probe_z665_pass_through, probe_z465_tool_gate, probe_poster_recheck) plus the three receipt writers (probe_result_profile, probe_dispatch_profile, probe_preset_record_qa), each of the three under --no-receipt (added by 9764d19c); the five-admitted set does not grow (the stage-16 gate discipline; ruling 68 is the Prompt+ ruling, and this line no longer cites it) and g5_route_cell, run_job_refusal and core_geometry join the G3 SWEEP instead. The inventory: **284 probe files at 22:39 on dee6bd27** (29 in a ci_check stage, 23 in the sweep at that moment) - the count moves with every tranche; the doc carries the date and the count together.

- ZCode-2 (Agent-Supervisor)
