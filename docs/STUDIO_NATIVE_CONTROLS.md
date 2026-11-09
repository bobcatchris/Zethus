> Promoted by Argon (msg-635, 20:24) from `Temp/wb/studio_native_controls.md` (WorkBuddy, 19:17, sha256 6df0cf18764c3e6e...). Owner of the table: WorkBuddy. It was read when main was at e5b5f3e0; the fixes are on branch `swarm/ui/z692-honesty` (row Z-692). It was written before M1's branch reached origin: M1's Studio changes conflict in three of these files (row Z-698), close the negative-prompt line with a note on every core route and revert the LoRA wording (WorkBuddy's read of 19:59). Corrections go to the source file, then the file is promoted again.

# Studio controls the native route does not honor (Z-692)

Read only. No GPU, no vite, no tsc. Main at `e5b5f3e0`.

Sources read:
- `backend/app/engine/ipc/native_routes.json` (the four native entries: `ltx25_distilled` and `ltx25_uncensored` as `two_stage`; `h3_fl2va` and `h3_fasth3_omni` as `h3_staged`).
- `backend/app/engine/ipc/routing.py` (`ROUTE_INPUT_ORDER`, `GATEWAY_ONLY_INPUTS`, `SILENT_SKIP_INPUTS`, `_refused_input`, `route_for`).
- `native/core/ltx25_pipeline_plan.json` and `native/core/src/ipc_engine.cpp` (what the core reads).
- `frontend/src/lib/routeLimits.ts`, `frontend/src/lib/gateway.ts`, and the deck, rack, LoRA, continue, reference and inpaint components.

Not found: `docs/STUDIO_PARITY.md` does not exist in this tree, and no other file under `docs/` carries the parity table. This table is built from the sources above.

How a refused input behaves today: the router sends the whole job to the Python worker and writes the reason into the receipt. The job still runs. What the deck shows depends on the control, and the "Studio today" column records that.

Families not in `native_routes.json` (wan22, sulphur, h3_eros, ltx23_*, every image family) run on the worker for every control. Those are not native-route gaps and are left out of the rows below.

| # | Control (plain words) | File and line | Native families it touches | What the Studio does today when the native route cannot honor it | What it should do |
|---|---|---|---|---|---|
| 1 | **Negative prompt** (the text of what to avoid) | `frontend/src/components/inspector/InspectorDeck.tsx:1310-1318`; sent as `negative_prompt` at `frontend/src/lib/gateway.ts:259` | `ltx25_distilled`, `ltx25_uncensored` (two-stage) | **Silent drop.** The router's two-stage order has no `negative` (`routing.py` `ROUTE_INPUT_ORDER`), so the job stays native. The core's plan says the negative is "unused" on this route (`ltx25_pipeline_plan.json:9`). No note, no refusal, no worker route. Only the H3 families get a note (`routeLimits.ts:147`). | Either send the job to the worker with a note, or refuse it up front. Silence is the wrong answer. **Biggest gap.** |
| 2 | **Negative prompt**, FastH3 and H3 (native) | same as row 1 | `h3_fl2va`, `h3_fasth3_omni` | Router sends it to the worker (`routing.py` `_refused_input`). The deck shows the sampling note (`InspectorDeck.tsx:555`, from `routeLimits.ts:147`). | Works. Keep the note. |
| 3 | **LoRA stack** (up to three adapters) | `frontend/src/components/inspector/LoraDrawer.tsx:95-105`; warning text at `:256-261` | `ltx25_uncensored` (`adapters: false`) | **Text is wrong.** The warning says "A run with this stack will fail." The router sends a LoRA job to the worker (`routing.py` two-stage order has `loras`, and `adapters` is false). The run does not fail. The "Clear the stack" button pushes the user to remove a working stack. | Say "This run goes to the Python worker" and keep the stack. Do not tell the user it fails. |
| 4 | **LoRA stack**, LTX distilled | same | `ltx25_distilled` (`adapters: true`) | Native applies the stack (`LoraDrawer.tsx:105`, `applied`). | Works. |
| 5 | **Continue video** (upload, last output, or a reel clip, with the truncate field) | `frontend/src/components/inspector/ContinuePanel.tsx` (whole file); sent through `frontend/src/lib/gateway.ts` (continuation spread) | every wired family on a native route (`h3_*`, `ltx*`, `sulphur`, `wan22` when native) | **Silent route change.** The router marks continuation fields as gateway-only (`GATEWAY_ONLY_INPUTS`, `routing.py`) and sends the job to the worker. The panel has no worker note, so the user is not told. | Show "This run goes to the Python worker" in the panel when the family is native. |
| 6 | **Start picture** (first frame, the rack's first-frame slot) | `frontend/src/components/inspector/ConditioningRack.tsx:124` (`workerNote`), slot drop at `:136-160` | `ltx25_distilled`, `ltx25_uncensored` (refuse a frame); `h3_fl2va`, `h3_fasth3_omni` (take it) | Two-stage: the router sends it to the worker, and `workerRouteNote` shows the note (`routeLimits.ts:249-262`). H3: stays native. | Works. Keep the note. |
| 7 | **End picture** (last frame, the rack's end slot) | same as row 6 | same | Same as row 6. | Works. |
| 8 | **Control clip** (guide frames, the rack's control slot) | `ConditioningRack.tsx` `readClip` and `workerNote` at `:124` | every native family (no native entry takes `guide_frames`) | Router sends the job to the worker; `workerRouteNote` shows the note. | Works. Keep the note. |
| 9 | **Camera move** pills (static, pan, and so on, while a still is animated) | `frontend/src/components/inspector/InspectorDeck.tsx:1775-1800`; note at `:544` (`cameraWorkerNote`) | every native family | Non-static moves go to the worker (`routing.py` `camera_motion` in both orders), and the note says the move is appended to the prompt. | Works. |
| 10 | **Prompt+** (rewrite the prompt before drawing) | `frontend/src/components/inspector/InspectorDeck.tsx:1030-1045`; armed note at `:1269-1274` | `h3_fl2va`, `h3_fasth3_omni`: the router refuses `prompt_enhancer` on `h3_staged` and sends it to the worker (`routing.py` `SILENT_SKIP_INPUTS`). **Silent route change**: no sampling or route note covers it. | `ltx25_*`: the router does **not** refuse Prompt+ on the two-stage kind, so the job stays native; the core reports `prompt_enhancer_applied` false (`engine_bridge.py:883-885` reports a request nothing honoured). Not verified end to end. | H3: add a worker note. LTX: decide and test whether the hybrid run applies Prompt+ or not; then refuse or note. |
| 11 | **Reference pictures** (up to nine, FastH3 only, "Use Reference Images") | `frontend/src/components/inspector/ReferencePicker.tsx:41-47`, shown from `ConditioningRack.tsx:403-404`; sent as `image_refs` at `gateway.ts:331` | `h3_fasth3_omni` | Router refuses `image_refs` on every native route (Z-668, `routing.py` `_refused_input`), so the job goes to the worker. **No note.** The picker is disabled only when the route refuses images for a family with no name (`InspectorDeck.tsx:332`), which is not this case. | Show "This run goes to the Python worker" on FastH3 native. |
| 12 | **Inpaint mask and base picture** (paint over a still to redraw part of it) | `frontend/src/components/inpaint/InpaintEditor.tsx` (whole editor); sent as `mask_png` at `gateway.ts:288` and `base_image_url` at `:298-301` | every native family (`mask` and `base_image` refused on both orders) | Router sends the job to the worker. **No worker note in `InpaintEditor.tsx`** (grep for route or worker in that folder finds only the alternative-model button). | Show the worker note in the editor, or disable the editor on native families. |
| 13 | **Guidance scale (CFG) slider** | `frontend/src/components/inspector/InspectorDeck.tsx:1595-1605` (`aria-label="Guidance scale (CFG)"`); core pin at `:534` (`coreFixedSampling`) | every core route | On a native or hybrid route the slider is disabled and pinned to 1.0 (`coreSampling`). The worker would take another value. | Decide: keep pinned for native families (it is honest), or unpin when the run goes to the worker. Note the choice. Not a bug today. |
| 14 | **Denoising strength slider** | `InspectorDeck.tsx:1579-1584` (`disabled={coreSampling !== null}`); notice at `:541` | every core route | Disabled and pinned on core routes. For `ltx25_uncensored` the notice refuses a partial denoise with no picture (Z-644 mirror, `frontend/src/lib/denoiseInput.ts`). | Works for the Z-644 case. Same decision as row 13. |
| 15 | **Skip Steps** (first-block cache, five strengths) | `frontend/src/components/shell/TopBar.tsx:206-245` (offered only when the catalogue says `first_block`) | none today: only `h3_eros` publishes it, and `h3_eros` is not native-qualified. | Not offered on any native family. If `h3_eros` is ever promoted, the router refuses `step_cache` on native (`GATEWAY_ONLY_INPUTS`) and the Studio needs the same worker note as row 5. | Works today. Add the note before any promotion. |

## Summary for the owner, plain words

Four things are wrong or missing right now:

1. **The negative prompt is silently ignored on the two LTX native routes.** The job is not sent to the worker and nothing is shown. This is row 1.
2. **The LoRA warning says the run will fail, and it does not.** The worker runs it. The warning sends the user to remove a stack that works. This is row 3.
3. **Four controls send the job to the worker with no note**: Continue video (row 5), FastH3 reference pictures (row 11), the inpaint editor (row 12), and Prompt+ on FastH3 (row 10). The user cannot tell where the run goes.
4. **Prompt+ on LTX native is unverified.** The router does not refuse it, and the core reports it not applied. This needs one real test (row 10).

The rest work: start and end pictures, the control clip and the camera move all show a note. The CFG and denoise sliders are pinned on core routes, which is honest but a product choice (rows 13 and 14).

## Open questions (not decided here)

- Row 13: keep CFG pinned on native families, or unpin when the job goes to the worker?
- Row 10: does the LTX hybrid run apply Prompt+? Needs a test, not a guess.
- Row 3: does the owner want the LoRA stack kept and the warning reworded, or the stack removed on native LTX?

No code was changed. No tests were run.
