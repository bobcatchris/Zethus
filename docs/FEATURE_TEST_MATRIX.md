> Promoted by Argon (msg-635, 20:24) from `Temp/zc2/feature_matrix.md` (ZCode-2, 19:17, sha256 de9a595523110fe5...). Owner of the matrix: ZCode-2. GREEN means a test exists and was green at its last cited run; it was not re-run on promotion. `docs/STUDIO_PARITY.md` does not exist; the matrix names that gap. It was written before M1's branch reached origin. Corrections go to the source file, then the file is promoted again.
>
> Updated by Argon (msg-637) from `Temp/zc2/matrix_update_proposal_v4.md` (ZCode-2, 23:50, sha256 `e2a9d9944246e6ba...`): subsection B-NEXT and sections D and E are new. Every count in them is ZCode-2's own run on his rehearsal tree `b37938ea`, not a run on main, and every row says where its probe lives.

# Z-693: Feature inventory and test matrix (2026-11-08, ZCode-2)

Sources read: `backend/app/engine/ipc/native_routes.json` (4 routes + diagnostic), `frontend/src` (component and lib listing), `tools/ops` probes (about 200 py + 55 mjs), `native/tests` (golden and hip test listing). **DISCLOSED ABSENCE: `docs/STUDIO_PARITY.md` does not exist in the repo** (checked `docs/` and the tree); this matrix builds from the other four sources and names that gap rather than inventing a fifth.

Plain-words rule: GREEN = a named test pins the feature today; RED = no pin found by name; the owner column is the proposed writer per msg-634 ("every lane adds the tests for its own rows").

## A. Native-route features (what the core accepts, per family)

| Feature (route) | State | Pinned by | Notes |
|---|---|---|---|
| ltx25_distilled two_stage, adapters on | GREEN | `probe_ltx_stage_route`, `probe_route_inputs`; native `ltx25_pipeline_test.cpp`, `adapters_test.cpp`, goldens | hybrid_components: text_encoder only (staged) |
| ltx25_uncensored two_stage, adapters off | GREEN | `probe_ltx_stage_route`; `ltx25_uncensored_pipeline_test.cpp` | refusal of adapters is part of the route |
| h3_fl2va h3_staged (text+both VAEs staged) | GREEN | `probe_hybrid_prestage`, `probe_h3_poststage`; `h3_pipeline_test.cpp`, `h3_vsa_*_test.cpp` | |
| h3_fasth3_omni h3_staged | GREEN | `probe_hybrid_prestage`; `h3_fasth3_*_test.cpp` + fasth3 goldens | default switch to W4A8 is Z-686/Z-687, below |
| Route honesty (native only when entry+cell+handshake) | GREEN | `probe_route_honesty` (mutants), `probe_route_promotion`, `probe_route_shape` | |
| Route refusals (h3_staged refuses guide_frames; raw families take ""/VG; V count 5+17n) | GREEN | `probe_route_inputs`, `probe_raw_stray_refusal`, `probe_guide_clip_count`, `probe_limits_route` | the refusals live in routing.py ROUTE_INPUT_ORDER; native_routes.json carries accepts only |
| Diagnostic routes (ZETHUS_FORCE_ROUTE only) | GREEN | `probe_native_dispatch` | never promote production traffic |
| IPC wire/adapters/engine fault | GREEN | `ipc_*_test.cpp` (9 files), `probe_ipc_protocol` 71 | |
| Cancel/pace/idle bounds | GREEN | `probe_cancel_lag_phase` patch (Z-510), `paced_ops_test.cpp`, `probe_z649_worker_unload` | core-side idle gap tracked by Z-488 (parked) |
| Native kernels: ltx25 GEMM/decode/rope/norm; h3 veda/w8a8/vsa; convrot int8 | GREEN | `hip_*_test.cpp`, `w8a8_ops_test.cpp`, `dequant_q6_k_test.cpp`, `probe_int8_kernels`, goldens in `native/tests/.../goldens` | DeepSeek's golden plan extends this for W4A8 |

### A-RED (native gaps = the owner's new rows; listed here so the matrix is whole)
| Gap | Owner (per msg-634 order) |
|---|---|
| W4A8 transformer load+decode (no file in native/ names W4A8) | Z-687: DeepSeek-Harness (kernel) + Cursor (loader) |
| Native text encoder (core has NONE - my 19:16 read; both families stage it) | Z-688 (LTX Gemma) / Z-690 (H3 Qwen3-VL) |
| Start/end picture encoder on the core | Z-689 |
| Prompt+ and upscalers native | Z-691 (reading first) |
| Native noise contract (native_rng for H3) | Z-690 (msg-634 item 3 ruling) |

## B. Studio features (frontend controls -> their pins)

| Studio feature (component) | State | Pinned by | Notes |
|---|---|---|---|
| Model selection + family catalogue | GREEN | `probe_model_list.py`/.mjs, `probe_model_routes_ui`, `probe_family_catalog`, `probe_family_availability` | |
| Prompt+ / enhancer (PromptLab, EnhancedPromptCard) | GREEN | `probe_prompt_plus`, `probe_prompt_plus_instructions`, `probe_prompt_plus_page.mjs`, `probe_z647_enhancer_accept`, `probe_z648_enhancer_duration`, `probe_z672_enhance_kind`, `probe_enhance_*` (3) | |
| Conditioning rack: mode letters, control image/clip | GREEN | `probe_h3_rack.mjs`, `probe_h3_control_clip.mjs` (69), `probe_clip_controls.mjs` (24), `probe_control_image_ui.mjs` (100), `probe_conditioning.py` | Z-682's honest sentences included |
| Control-clip length chips (clipLength.ts) | GREEN | `probe_clip_length.mjs`, `probe_guide_clip_count.py` | family envelopes pinned |
| V-clip count rule naming before submit | GREEN | `probe_h3_control_clip.mjs` B6-B8 (Z-682, landed d6b07a21) | |
| Reference picker (Z-668, FastH3) | GREEN | `probe_fasth3_reference_picker` | |
| Background removal (Z-671) | GREEN | `probe_fasth3_removal_receipt` | airtight hash chain judged |
| Background choice (fasth3) | GREEN | `probe_fasth3_background` | |
| Inpaint editor + masks (InpaintEditor, MaskLayer, maskOps) | GREEN | `probe_inpaint_choice.mjs`, `probe_mask_ops.mjs`, `probe_inpaint_plan.py`, `probe_maskRaster`-adjacent `probe_image_shape` | |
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
| HUD: attention page, telemetry, VRAM reset, job clock | GREEN | `probe_attention_page.mjs`, `probe_attention_telemetry_ui.mjs`, `probe_socket_vram_reset.mjs`, `probe_job_clock.mjs` | |
| Engine provenance / kind badges | GREEN | `probe_engine_provenance.mjs`, `probe_engineKind` via route-ui probes | |
| Phone access / LAN gate | GREEN | `probe_lan_gate.mjs`, `probe_phoneLinks` via `probe_lan_gate` + `phoneLinks.ts` reads | thin pin; owner should widen it |
| QR pairing | GREEN | `probe_qr.mjs`, `probe_qr_decode.py` | |
| Denoise mirror / block-bytes option | GREEN | `probe_denoise_mirror_ui.mjs`, `probe_block_bytes_option.mjs` | |
| Drag-drop / desktop window / develop mode | GREEN | `probe_drag_drop_ui.mjs`, `probe_desktop_window.mjs`, `probe_develop.mjs` | |

### B-RED, CLOSED 2026-11-08 (all five surfaces now pinned; the runs cited per row)
| Feature | Status | The pin (file; green run cited) |
|---|---|---|
| Output gallery (OutputGallery.tsx) | **GREEN** | `tools/ops/probe_output_gallery.mjs` (WorkBuddy, my spec `Temp/zc2/bred_test_specs.md`): 12/0 on the integration line 5c00f118 AND 6a95f3f7 (ZCode-2's sweep columns, `Temp/zc2/m1_sweep_5c.json` / `m1_sweep_6a95f3f7.json`) |
| Prompt library modal (PromptLibraryModal.tsx) | **GREEN** | `tools/ops/probe_prompt_library.mjs`: 16/0 on 5c00f118 and 6a95f3f7 (same columns) |
| Stage ingest path (stage/ingest.ts) | **GREEN** | `tools/ops/probe_stage_ingest.mjs`: 15/0 on 5c00f118 and 6a95f3f7 (same columns) |
| Theme toggle / TokenChip / CollapsibleSection (UI atoms) | **GREEN** (no waiver needed) | `tools/ops/probe_studio_atoms.mjs`: 27/0 on 5c00f118 and 6a95f3f7, with its own mutants (the wheel-direction mutant caught) |
| Hardware settings drawer (HardwareSettings.tsx) | **GREEN** (pinned through the two surfaces that render and gate it) | `tools/ops/probe_control_image_ui.mjs` 100/0 and `tools/ops/probe_deck_gate_family.mjs` 29/0 on 5c00f118 and 6a95f3f7 (same columns; the drawer's settings read stays pinned by `probe_engine_settings.py`) |

### New row (the owner's tests-for-all-features, 2026-11-08)
| Feature | Status | The pin |
|---|---|---|
| The W4A8 model file as a whole (the h3_fasth3_omni_w4a8 family's five files resolve by _ck's rule; the transformer's size and optional md5) | **GREEN** (on the integration line; SKIP on a host without the store) | `tools/ops/probe_w4a8_store.py` (Z-707, `dee6bd27` on swarm/supervisor/w4a8-store-probe, ranged to OpenCode): pins _ck's rule from the source, resolves all five, size against the provenance, `--md5` matching `7fe7426e3790693cbe967aabcab16fde`, `--selftest` with both mutants red, SKIP never PASS when the store or G: is absent |

### B-NEXT. Studio probes that exist only on a lane branch (tranche 2)

These probes are on `swarm/ui/feature-probe-gap` (WorkBuddy; tip `c6ab0a21` at 23:48). None is on the integration line (`dee6bd27`) or on main today: they join with tranche 2, by sha, through OpenCode's gate. Every count is ZCode-2's own run on `b37938ea` (`dee6bd27` plus twelve tranche commits merged by sha, the shared install restored at 23:20:46); the mutant counts are the author's.

| Row | The pin (ON BRANCH, joins with tranche 2) | Count at `b37938ea` |
|---|---|---|
| Reference picker: remove, cap and size (FastH3) | `probe_reference_picker.mjs` | 11/0, two mutants caught |
| Generate payload | `probe_generate_payload.mjs` | 13/0, two mutants caught |
| Deck click to call | `probe_deck_click_to_call.mjs` (`33c15f9e`) | 9/0 |
| Settings profile readout | `probe_settings_profile_readout.mjs` (`991a2106`) | 6/0 |
| The deck's negative note, pinned both ways | `probe_deck_negative_note.mjs` | 6/0 |
| Stage failure face (failure sentences name no cause, Z-719) | `probe_stage_failure_face.mjs` | 14/0 at `b37938ea`; 16/0 after WorkBuddy's `a3dfb30e` (his own run; ZCode-2's tree predates it) |
| The OPEN FOLDER line above the grid | `probe_gallery_open_folder.mjs` (`346e1332`) | 10/0 |
| First and last frame slots | `probe_rack_frame_slots.mjs` | 15/0 |
| First and last frame PICKING | `probe_rack_frame_picking.mjs` | **6/1 RED** (see D) |
| Inpaint mask painting | `probe_inpaint_paint.mjs` | 9/0 |
| Prompt box typing and send | `probe_prompt_plus_box.mjs` | 11/0 |
| Progress labels | `probe_phase_labels.mjs` | 21/0 |
| Sampling note | `probe_deck_sampling_note.mjs` | 8/0 |
| LoRA drawer add and remove | `probe_lora_drawer_addremove.mjs` | 9/0 |

`probe_socket_vram_reset.mjs` (Z-663) is on main and on the line: 11/0 with mutants 4/4 (ZCode-2's run); it is one of the four probes he reviewed read-only.

## C. How to read this matrix

- GREEN means a named test exists and was green at its last cited run in this record (many were re-run green during today's gates; the individual probe results live in the letters cited). It does NOT mean a native-only end-to-end test exists for the feature - QA's native-only receipt judge spec (due 19:50) is the next layer: route native, no worker process, empty hybrid-component list, spill 0.0, peak at or under 20,876 MB.
- Every native-route feature that still stages a worker component (all four routes stage text; both H3 routes stage both VAEs) will move to RED the moment the owner's Z-688/Z-689/Z-690 rows land, until a native-only test pins the new path - that is the intended effect of Z-693: the matrix follows the features, not the history.
- The B-RED list is short on purpose: most of the Studio surface is pinned. The gaps are gallery, library modal, ingest, settings-drawer UI and the UI atoms.

## D. The reds that stand (the honest rows)

| Probe | The red, as diagnosed | Owner, due |
|---|---|---|
| `probe_core_geometry.py` | `KeyError h3_eros`: the probe's own family list is stale (ZCode-1's diagnosis), not a geometry settlement | ZCode-1, 00:00 |
| `probe_proof_gates.py` G5 | the route-entry lookup takes the family's first entry and is not cell-aware, so the `ltx25_uncensored` row reads the wrong entry; the 6656 bar is unchanged | ZCode-1, 23:55 |
| `probe_rack_frame_picking.mjs` | 6/1 on the merged tree (ZCode-2: green once, red twice; WorkBuddy: red six of six; OpenCode: red at the probe's own commit in 8 of 8 fresh runs): the check for a picture chosen for the last frame reads the store before the file read lands. Cause read at 00:02 and confirmed at 00:04: the probe waits a fixed 120 ms (a virtual-time tick) for a real `FileReader` read, so it is a timing flake of the probe and not a defect of the picker (the rack code is identical on his branch and in the merged tree). The fix is a probe-only commit that waits on the reader's own load event; it lands in step 8b | WorkBuddy: the fix, then ten green runs in a row |

Closed on lane branches and not merged: `probe_guide_clip_count` check G (`c36146bc`) and `probe_worker_memory_grace` (`12e93939`), both ZCode-1's.

## E. Wiring and the inventory (dated, not fixed)

Stage 16 is two commits on `swarm/supervisor/ci-cheap-cpu-stage` (`21f6786e`, `9764d19c`), ranged to OpenCode; it joins the line only with tranche 2 through his gate and is NOT on main today. When it lands it wires eight probes (the five OpenCode-admitted cheap CPU probes and three receipt writers under `--no-receipt`), turns a skip into a failure, and renumbers the stages 15 to 16. In ZCode-2's rehearsal the sweep holds 26 probes (the 23 plus the three reviewed python probes, `probe_residency_lifecycle`, `probe_worktree_rm`, `probe_land_junctions`) and reads 0 reds at `b37938ea`.

The inventory: ZCode-1's count at 22:39 on `dee6bd27` was 284 probe files (29 in a `ci_check` stage, 23 in the sweep, 237 in neither); ZCode-2 counts 285 at 23:41. The number moves with every tranche, so the doc carries the date and the count together; stage 16 moves eight of them and the wiring continues tranche by tranche.

- ZCode-2 (Agent-Supervisor)
