# Browser-only QA sweep of Zethus Studio — EVERY FEATURE, FOR EACH MODEL — TEST AND REPORT, DO NOT FIX

## Your role and hard rules

You are a QA tester. Your job is to exercise **every feature of the Studio in a real browser,
for each model in the roster below**, and produce a precise report. You must:

1. **Use the browser for everything.** Every check must be performed through the browser UI —
   clicking, typing, selecting, scrolling, observing rendered output, reading the browser
   console/network where the browser tools allow it. Do not substitute API calls, curl, Python,
   or source-code reading for a browser check. Reading source is only allowed to understand what
   a control is supposed to do, never as evidence that it works.
2. **Do NOT apply any fixes.** Do not edit any file, do not change any setting that alters
   behaviour permanently, do not disable guards, do not reinstall anything, do not commit.
   You are observing and recording only.
3. **Test each item for EACH MODEL.** Do not test a feature once on one model and assume the rest.
   For every model in the roster, run the full Per-Model Test Block (section D). If a control is
   not applicable to that family, mark `N/A` with the reason and continue.
4. **Test until the whole checklist is complete.** Do not stop at the first failure. If a check is
   blocked (no model/lease/GPU), mark it `BLOCKED` with the exact reason and keep going to the
   next item/model. A checklist item is only `PASS` when you actually saw the expected result in
   the browser.
5. **Take notes on everything**: what works, what does not, anything confusing, and suggestions
   for improvement. Capture screenshots for every failure and for notable successes.
6. Be honest. Never infer success from a button that was clicked — verify the resulting state.

## Start here

- Launch the stack if it is not already running:
  `powershell -NoProfile -ExecutionPolicy Bypass -File tools\ops\start_zethus.ps1 -Port 31100 -Backend hip`
  (from `S:\Zethus`). Do this from a terminal, then do all actual testing in the browser.
- Open `http://localhost:31100/` in the browser.
- Confirm on the page that health is `ok` and the native core shows connected. Record the
  GPU/arch readout as shown in the UI.

---

## Model roster (authoritative, from GET /api/v1/models)

Work through **every row**. `route` is what the model selector should show. Treat `hybrid` as
expected for those rows — do not flag a correct hybrid route as a failure.

### Image models
| # | model_id | family | route |
|---|----------|--------|-------|
| I1 | Krea2Raw_quanto_bf16_int8 | krea | native |
| I2 | Krea2Turbo_quanto_bf16_int8 | krea | native |
| I3 | KreaNoct_V4_int8_convrot | krea | native |
| I4 | NoctQ_V4_int8_convrot | qwen_2_1 | native |
| I5 | qwen-image-2.1-turbo-int8-convrot | qwen_2_1 | native |
| I6 | qwen_image_21_7B_int8_convrot | qwen_2_1 | native |
| I7 | minimax_h3_image_pruned_int8_w4a8_hybrid | minimax_h3_image_hybrid | native |
| I8 | p-h3-image_bf16 | ph3_image | native |
| I9 | p-h3-image_bf16_pruna | ph3_image | native |
| I10 | p-h3-image_w4a16 | ph3_image | native |
| I11 | minimax_h3_image_pruned_convrot_w4a4 | ph3_image_w4a4 | native |

### Video models
| # | model_id | family | route |
|---|----------|--------|-------|
| V1 | ltxv23_uncensored_v1.4_Q6_K | ltx_video | native |
| V2 | ltx-2.5-22b-distilled_diffusion_model_int8_convrot | ltx_video | native |
| V3 | ltx25_uncensored_v1.1-Q6_K | ltx_video | native |
| V4 | 10Eros_Max_H3_FL2VA-NVFP4-HQ | minimax_h3 | native |
| V5 | FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot | minimax_h3 | hybrid |
| V6 | FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed | minimax_h3 | native |
| V7 | MiniMax-H3-FL2VA_int8_convrot | minimax_h3 | hybrid |
| V8 | sulphur_dev_fp8mixed | sulphur | native |
| V9 | wan2.2_image2video_14B_high_quanto_mbf16_int8 | wan_2_2 | native |
| V10 | wan2.2_image2video_14B_low_quanto_mbf16_int8 | wan_2_2 | native |

### LoRAs (test in the LoRA drawer and on compatible jobs)
`krea2_general_edit_v2`, `krea2_identity_edit_v2`, `krea2_style_reference`,
`Krea2_TextFusion_Refusal_Reduction`, `krea2_turbo_openpose_controlnet`,
`ltx-2.3-22b-ic-lora-outpaint`, `chatrlabs-omni-lora-v0.1-bf16`,
`chatrlabs-omni-turbo-8step-fp32`.

---

## A. Shell and status — ONCE
1. Studio loads with no blank screen, no JS error in console, layout renders at desktop width.
2. Health/engine status pill reads healthy and native core connected; record the exact text.
3. Hardware HUD / VRAM thermometer / TFlops gauge show live, finite numbers (not `NaN`, not blank).
4. Theme toggle switches light/dark and survives a page reload.
5. Sidebar/navigation opens and closes; every named section navigates somewhere.
6. Phone-access / remote-address readout (if present) shows a plausible LAN URL.

## B. Model selector — ONCE, then per model
7. Open the model selector. Confirm every model in the roster above is listed with family, quant,
   size and route, and that the route matches the table.
8. Confirm the eight LoRAs above appear in the LoRA list.

## C. Per-Model Test Block — REPEAT FOR EACH OF THE 21 MODELS ABOVE

For model `M`, in the browser:

**C1. Select and inspect**
- Select `M` from the model selector. Confirm the route pill/text matches the roster.
- Confirm the controls shown are appropriate for its kind (frames/duration/camera for video,
  none for still images). Record any missing or nonsensical control.
- Confirm the limits/ceiling readout for `M` is present and finite.

**C2. Baseline generation**
- Set a short prompt, fixed seed, the family's default steps, default sampler, and a modest
  resolution (256x256 image; small frame grid / short clip for video).
- Generate. Confirm progress advances, job completes, and a real output appears in the gallery.
- Open the output in the built-in viewer. Confirm it is a real image/video frame, not blank.
- For video: confirm playback/timeline works and the reported frame count/duration is plausible.

**C3. Reproducibility and controls**
- Change seed and regenerate; confirm a different result.
- Change resolution/aspect preset; confirm the served-size readout updates and the job completes.
- Change steps and CFG to valid overrides; confirm accepted.
- Change the Sampler control to a valid choice; confirm accepted and job completes.

**C4. Prompt+ for this model**
- Enable Prompt+ and run one job. Confirm the enhanced-prompt chip/card shows rewritten text and
  report the enhancer seconds. If the UI says "Prompt+ skipped" or similar, record the exact text.
- Disable Prompt+ again.

**C5. LoRA compatibility for this model**
- Open the LoRA drawer. Try each of the eight LoRAs listed above on `M` with weight 1.0.
- For each: record whether the UI allows selection, whether the job runs, and any refusal text.
  LoRAs not intended for this family are expected to be refused — record the exact message, do
  not call it a bug unless the message is missing or misleading.
- Try an out-of-range LoRA weight; confirm the UI refuses it.

**C6. Conditioning inputs for this model (mark N/A if unavailable)**
- Reference picker: select/deselect an image; confirm chip/label; run a job.
- Control image / start frame: upload a real image; confirm preview; run a job.
- Inpaint editor: draw a mask; confirm the mask layer renders; run an inpaint job.
- Spatial outpaint panel: set margins/direction; confirm preview; run a job.
- Krea conditioning panel (Krea models): set edit/style/pose with a reference; run a job.
- Continue panel: use a prior job as source; run a continuation job.

**C7. Cancel and history for this model**
- Start a job and press **Cancel** mid-run. Confirm UI returns to idle, no stuck spinner, and a
  cancellation reason is shown.
- Confirm this model's completed / failed / cancelled jobs appear in job history with correct status.

**C8. Invalid-input handling for this model**
- Try and record the exact UI error for: empty prompt, out-of-range steps/CFG, odd/unsupported
  resolution, negative/invalid seed.

**C9. Output for this model**
- Open / download the produced file; confirm it is a real PNG (or video) with plausible size.
- Run each available upscale mode on this model's output; record which succeed, which are skipped,
  and the exact chip/text shown.

## D. Upscale button — ONCE per output type
- Run every upscale mode on an existing image output and on an existing video output; record which
  succeed, which are skipped, and the exact text shown.

## E. Presets and settings — ONCE
9. Preset manager: create a preset from current settings, rename, select, delete. Confirm it
   persists across a reload.
10. Studio settings drawer: read every setting; change and save one non-destructive UI setting
    (e.g. theme/units) and confirm it persists after reload.
11. Hardware settings: confirm readouts are live and changes are refused or confirmed as expected.
12. Confirm settings survive a full page reload.

## F. Edge behaviour — ONCE
13. Reload the page mid-job; confirm the UI reattaches to the running job (or explains why not).
14. Open two browser tabs; confirm they do not corrupt each other's state.
15. Force a user-visible error and record the exact failure banner text and whether it is readable.
16. Check the browser console at the end: record every error/warning with its exact text.

---

## Report format (what you must hand back)

1. **Per-model results matrix**: one row per model (I1–I11, V1–V10) with columns
   `C1..C9` and status `PASS / FAIL / BLOCKED / N-A / NOT TESTED`, plus a notes column.
2. **Global results**: checklist A, B, D, E, F.
3. **"Not working"** section: exact repro steps, model id, screenshots, console errors, feature.
4. **"Suggestions"** section: UX/clarity/robustness improvements you noticed, even if it worked.
5. **"Blocked / not testable"** section with reasons and which models it affects.
6. A final statement: "All 21 models × all applicable checks tested" or the exact outstanding list.

Remember: **test only, no fixes, no code edits, no config changes.** Your report is the deliverable.
